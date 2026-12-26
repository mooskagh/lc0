/*
  This file is part of Leela Chess Zero.
  Copyright (C) 2026 The LCZero Authors

  Leela Chess is free software: you can redistribute it and/or modify
  it under the terms of the GNU General Public License as published by
  the Free Software Foundation, either version 3 of the License, or
  (at your option) any later version.

  Leela Chess is distributed in the hope that it will be useful,
  but WITHOUT ANY WARRANTY; without even the implied warranty of
  MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
  GNU General Public License for more details.

  You should have received a copy of the GNU General Public License
  along with Leela Chess.  If not, see <http://www.gnu.org/licenses/>.

  Additional permission under GNU GPL version 3 section 7

  If you modify this Program, or any covered work, by linking or
  combining it with NVIDIA Corporation's libraries from the NVIDIA CUDA
  Toolkit and the NVIDIA CUDA Deep Neural Network library (or a
  modified version of those libraries), containing parts covered by the
  terms of the respective license agreement, the licensors of this
  Program grant you additional permission to convey the resulting work.
*/

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <string_view>

#include "search/lc5/graph/graph.h"
#include "search/lc5/graph/value.h"
#include "search/lc5/policies/policy_algorithm.h"
#include "search/lc5/policies/puct.h"
#include "search/lc5/policies/registry.h"

namespace lczero::lc5 {
namespace {

// PUCT over a graph whose transpositions share their value: an edge caches its
// child's current value (from the last visit through it) instead of averaging
// the samples that went through it, and a node's value is the visit-weighted
// mean of its own samples and its edges' cached values. Every node sends its
// current value to its parent, so a parent sees everything its child learned,
// also through other parents.
//
// When an edge enters an already-evaluated or diverged transposed child,
// GetDivergentChildBackup refreshes the parent edge in place without an NN
// evaluation. Repetition draws are path-dependent, so they blend as a single
// incremental visit instead of retroactively replacing prior visits on a
// shared edge.
struct PuctDag : PuctPolicy<PuctDag> {
  static constexpr std::string_view kName = "puct-dag";

  // Sent to the parent during backprop: the node's current mean and bounds, or
  // its exact proven outcome when StickyEndgames is enabled.
  static BackupValue MakeCurrentBackup(const Node<PuctDag>& node,
                                       const Params& params,
                                       bool is_repetition = false) {
    const ValueStats& stats = node.stats;
    if (params.sticky_endgames && stats.bounds.Proven()) {
      const VisitValue proven{.q = static_cast<float>(stats.bounds.lower),
                              .d = stats.bounds.lower == 0 ? 1.0f : 0.0f,
                              .m = static_cast<float>(stats.bounds.plies)};
      return {.value = proven.Parent(),
              .bounds = stats.bounds.Parent(),
              .child_visits_count = std::numeric_limits<uint32_t>::max(),
              .is_repetition = false};
    }
    return {
        .value =
            VisitValue{.q = stats.Q(), .d = stats.D(), .m = stats.M()}.Parent(),
        .bounds = stats.bounds.Parent(),
        .child_visits_count = is_repetition ? 0u : stats.visits,
        .is_repetition = is_repetition};
  }

  // Short-circuits descent at a transposed child whose stats or bounds have
  // diverged from the parent's cached `incoming_edge_stats` (matching
  // dag_classic's ShouldStopPickingHere), refreshing the parent edge without
  // descending to a leaf or paying an NN evaluation. Bounds divergence triggers
  // only when the child carries strictly tighter bounds than the edge (so an
  // evicted and re-materialized child with looser bounds never short-circuits
  // or spins).
  static std::optional<BackupValue> GetDivergentChildBackup(
      const Node<PuctDag>& node, const EdgeStats& incoming_edge_stats,
      const Params& params) {
    constexpr float kQDiffLimit = 0.01f;
    constexpr float kDDiffLimit = 0.01f;
    constexpr float kMDiffLimit = 2.0f;

    if (node.stats.visits == 0) return std::nullopt;
    const BackupValue current = MakeCurrentBackup(node, params);
    const bool more_visits = node.stats.visits > incoming_edge_stats.visits;
    const bool tighter_bounds =
        (node.stats.bounds.Proven() || more_visits) &&
        incoming_edge_stats.bounds.Tighten(current.bounds) !=
            incoming_edge_stats.bounds;
    const bool diverged_value =
        more_visits &&
        (std::abs(current.value.q - incoming_edge_stats.Q()) >= kQDiffLimit ||
         std::abs(current.value.d - incoming_edge_stats.D()) >= kDDiffLimit ||
         std::abs(current.value.m - incoming_edge_stats.M()) >= kMDiffLimit);
    if (incoming_edge_stats.visits == 0 || tighter_bounds || diverged_value) {
      return current;
    }
    return std::nullopt;
  }

  static BackupValue BackupLeaf(Node<PuctDag>& node, const BackupValue& backup,
                                const Params& params) {
    BackupLeafNode(node, backup);
    return MakeCurrentBackup(node, params, backup.is_repetition);
  }

  // Folds `backup` into the node and the edge the visit took, and returns the
  // node's current value and bounds. For normal materialized-child backups (or
  // exact proven bounds with StickyEndgames), the node's mean swaps the edge's
  // old contribution (n visits at its cached value) for the new one (n + 1
  // visits at the child's value). Repetition draws and skip/stale backups
  // (`child_visits_count == 0`, e.g. newly re-materialized or evicted children)
  // blend as a single incremental visit instead without locking subsequent
  // normal visits out of DAG updates.
  static BackupValue BackupThroughEdge(Node<PuctDag>& node,
                                       TriedEdge<PuctDag>& edge,
                                       const BackupValue& backup,
                                       const Params& params) {
    ValueStats& stats = node.stats;
    ValueStats& edge_stats = edge.stats;
    const VisitValue& value = backup.value;
    const bool is_exact_proven = params.sticky_endgames &&
                                 !backup.is_repetition &&
                                 backup.bounds.Proven();
    if (backup.is_repetition ||
        (!is_exact_proven && backup.child_visits_count == 0)) {
      stats.Add(value);
      edge_stats.Add(value);
    } else {
      const double edge_visits_count = static_cast<double>(edge_stats.visits++);
      const double total_visits_count = static_cast<double>(++stats.visits);
      stats.q = std::clamp(
          static_cast<float>(
              stats.q + (edge_visits_count *
                             (static_cast<double>(value.q) - edge_stats.q) +
                         (static_cast<double>(value.q) - stats.q)) /
                            total_visits_count),
          -1.0f, 1.0f);
      stats.d = std::clamp(
          static_cast<float>(
              stats.d + (edge_visits_count *
                             (static_cast<double>(value.d) - edge_stats.d) +
                         (static_cast<double>(value.d) - stats.d)) /
                            total_visits_count),
          0.0f, 1.0f);
      stats.m = std::max(
          0.0f,
          static_cast<float>(
              stats.m + (edge_visits_count *
                             (static_cast<double>(value.m) - edge_stats.m) +
                         (static_cast<double>(value.m) - stats.m)) /
                            total_visits_count));
      edge_stats.q = value.q;
      edge_stats.d = value.d;
      edge_stats.m = value.m;
    }
    UpdateEdgeBounds(node, edge, edge_stats.bounds.Tighten(backup.bounds));
    return MakeCurrentBackup(node, params);
  }
};
static_assert(sizeof(TriedEdge<PuctDag>) <= 24);
static_assert(sizeof(Node<PuctDag>) == 64);

}  // namespace

// The default policy.
REGISTER_LC5_POLICY(PuctDag, 100)

}  // namespace lczero::lc5

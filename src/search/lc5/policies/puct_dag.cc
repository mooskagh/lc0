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

  // Current node value: exact proven value when proven under StickyEndgames,
  // otherwise the raw running mean (never clamping unproven partial bounds).
  static VisitValue CurrentNodeValue(const ValueStats& stats,
                                     const Params& params) {
    if (params.sticky_endgames && stats.bounds.Proven()) {
      return ProvenVisitValue(stats.bounds);
    }
    return {.q = stats.Q(), .d = stats.D(), .m = stats.M()};
  }

  // Sent to the parent during backprop: the node's current value and bounds.
  static BackupValue MakeCurrentBackup(const Node<PuctDag>& node,
                                       const Params& params,
                                       bool is_repetition = false) {
    const ValueStats& stats = node.stats;
    return {.value = CurrentNodeValue(stats, params).Parent(),
            .bounds = stats.bounds.Parent(),
            .child_visits = stats.visits,
            .is_repetition = is_repetition};
  }

  // Short-circuits descent at a transposed child whose stats or bounds have
  // diverged from the parent's cached `incoming_edge_stats` (matching
  // dag_classic's ShouldStopPickingHere), refreshing the parent edge without
  // descending to a leaf or paying an NN evaluation. Bounds divergence triggers
  // only when the child carries strictly tighter bounds than the edge (so an
  // evicted and re-materialized child with looser bounds never short-circuits
  // or spins). Already-proven edges under StickyEndgames only refresh on
  // strictly tighter bounds (e.g. shorter mate) and ignore looser Q/D/M drift.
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
    const bool is_edge_already_proven =
        params.sticky_endgames && incoming_edge_stats.bounds.Proven();
    const bool diverged_value =
        !is_edge_already_proven && more_visits &&
        (std::abs(current.value.q - incoming_edge_stats.Q()) >= kQDiffLimit ||
         std::abs(current.value.d - incoming_edge_stats.D()) >= kDDiffLimit ||
         std::abs(current.value.m - incoming_edge_stats.M()) >= kMDiffLimit);
    if (incoming_edge_stats.visits == 0 || tighter_bounds || diverged_value) {
      return current;
    }
    return std::nullopt;
  }

  static BackupValue MakeLeafParentBackup(const Node<PuctDag>& node,
                                          const VisitValue& /*value*/,
                                          bool is_repetition,
                                          const Params& params) {
    return MakeCurrentBackup(node, params, is_repetition);
  }

  // Folds `backup` into the node and the edge the visit took, and returns the
  // node's current value and bounds. The node's mean swaps the edge's old
  // contribution (n visits at its cached value) for the new one (n + 1 visits
  // at the child's value). Under StickyEndgames, proven edges always swap to
  // their exact proven value (matching classic/dag_classic AdjustForTerminal in
  // O(1) and protecting already-proven edges from late non-proven in-flight
  // backups), and newly proven nodes snap their stats to the exact proven
  // value. Unproven repetition draws, rule50-threshold crossings, and freshly
  // re-materialized evicted children (child_visits <= max(1, edge visits / 2))
  // blend incrementally instead of overwriting prior edge visits.
  static BackupValue BackupThroughEdge(Node<PuctDag>& node,
                                       TriedEdge<PuctDag>& edge,
                                       const BackupValue& backup,
                                       const Params& params) {
    const GameResultBounds new_edge_bounds =
        edge.stats.bounds.Tighten(backup.bounds);
    const bool is_proven_edge =
        params.sticky_endgames && new_edge_bounds.Proven();
    const VisitValue effective_value =
        is_proven_edge ? ProvenVisitValue(new_edge_bounds) : backup.value;

    if (!is_proven_edge &&
        (backup.is_repetition || backup.is_rule50_crossing ||
         (edge.stats.visits > 0 &&
          backup.child_visits <=
              std::max<uint32_t>(1, edge.stats.visits / 2)))) {
      node.stats.Add(effective_value);
      edge.stats.Add(effective_value);
    } else {
      ValueStats& stats = node.stats;
      ValueStats& edge_stats = edge.stats;
      const double n = static_cast<double>(edge_stats.visits++);
      const double total = static_cast<double>(++stats.visits);
      const auto update_mean = [n, total](float current, float old_edge,
                                          float new_value) {
        const double delta = (n * (static_cast<double>(new_value) - old_edge) +
                              (static_cast<double>(new_value) - current)) /
                             total;
        return static_cast<float>(static_cast<double>(current) + delta);
      };
      // Against float drift.
      stats.q =
          std::clamp(update_mean(stats.q, edge_stats.q, effective_value.q),
                     -1.0f, 1.0f);
      stats.d =
          std::clamp(update_mean(stats.d, edge_stats.d, effective_value.d),
                     0.0f, 1.0f);
      stats.m = std::max(
          0.0f, update_mean(stats.m, edge_stats.m, effective_value.m));
      edge_stats.q = effective_value.q;
      edge_stats.d = effective_value.d;
      edge_stats.m = effective_value.m;
    }
    TightenEdgeBounds(node, edge, backup.bounds);
    if (params.sticky_endgames && node.stats.bounds.Proven()) {
      SnapProvenStats(node.stats);
    }
    return MakeCurrentBackup(node, params);
  }
};
static_assert(sizeof(TriedEdge<PuctDag>) <= 24);
static_assert(sizeof(Node<PuctDag>) == 56);
static_assert(sizeof(std::pair<const NodeKey, Node<PuctDag>>) == 64);

}  // namespace

// The default policy.
REGISTER_LC5_POLICY(PuctDag, 100)

}  // namespace lczero::lc5

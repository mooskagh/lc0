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
// Edges inside an in-search two-fold repetition cycle mark `has_path_dependent`
// and average instead of replacing or short-circuiting on divergence, while
// ancestors at and above the cycle's top node resume full DAG sharing.
struct PuctDag : PuctPolicy<PuctDag> {
  static constexpr std::string_view kName = "puct-dag";

  // Sent to the parent during backprop: the node's current mean (or exact
  // proven value) and bounds.
  static BackupValue MakeCurrentBackup(const Node<PuctDag>& node) {
    const ValueStats& stats = node.stats;
    const VisitValue value =
        stats.bounds.Proven()
            ? ProvenValue(stats.bounds)
            : VisitValue{.q = stats.Q(), .d = stats.D(), .m = stats.M()};
    return {.value = value.Parent(),
            .bounds = stats.bounds.Parent(),
            .child_visits = stats.visits};
  }

  // Short-circuits descent at a transposed child whose stats or bounds have
  // diverged from the parent's cached `incoming_edge_stats` (matching
  // dag_classic's ShouldStopPickingHere), refreshing the parent edge without
  // descending to a leaf or paying an NN evaluation.
  static std::optional<BackupValue> GetDivergentChildBackup(
      const Node<PuctDag>& node, const EdgeStats& incoming_edge_stats,
      const Params& /*params*/) {
    constexpr double kWlDiffLimit = 0.01;
    constexpr double kDDiffLimit = 0.01;
    constexpr float kMDiffLimit = 2.0f;

    const ValueStats& stats = node.stats;
    if (stats.visits == 0 || incoming_edge_stats.has_path_dependent) {
      return std::nullopt;
    }
    if (incoming_edge_stats.visits == 0) return MakeCurrentBackup(node);
    if ((stats.bounds.Proven() || stats.visits > incoming_edge_stats.visits) &&
        stats.bounds.Parent() != incoming_edge_stats.bounds) {
      return MakeCurrentBackup(node);
    }
    // Only short-circuit for value divergence when the child has more visits
    // than this edge (i.e. another parent updated the child). Never
    // short-circuit on an evicted & re-materialized child where
    // BackupThroughEdge averages instead of replacing.
    if (stats.visits <= incoming_edge_stats.visits) return std::nullopt;

    const double wl_diff = std::abs(stats.q + incoming_edge_stats.q);
    const double d_diff = std::abs(stats.d - incoming_edge_stats.d);
    const float m_diff = std::abs(stats.m + 1.0f - incoming_edge_stats.m);
    if (wl_diff >= kWlDiffLimit || d_diff >= kDDiffLimit ||
        m_diff >= kMDiffLimit) {
      return MakeCurrentBackup(node);
    }
    return std::nullopt;
  }

  static BackupValue BackupLeaf(Node<PuctDag>& node,
                                const BackupValue& backup) {
    BackupLeafNode(node, backup);
    return MakeCurrentBackup(node);
  }

  // Folds `backup` into the node and the edge the visit took, and returns the
  // node's current value and bounds. Normally, the node's mean swaps the edge's
  // old contribution (n visits at its cached value) for the new one (n + 1
  // visits at the child's value). Edges inside an in-search 2-fold repetition
  // cycle and freshly re-materialized children with fewer visits than the edge
  // average in a single visit instead; at and above the repeated top of a
  // self-contained cycle, full MakeCurrentBackup DAG sharing resumes.
  static BackupValue BackupThroughEdge(Node<PuctDag>& node,
                                       TriedEdge<PuctDag>& edge,
                                       const BackupValue& backup) {
    ValueStats& stats = node.stats;
    ValueStats& edge_stats = edge.stats;
    const VisitValue& value = backup.value;
    if (backup.path_dependent_plies > 0) {
      edge_stats.has_path_dependent = true;
    }
    const int remaining_cycle_plies =
        std::max(0, backup.path_dependent_plies - 1);
    const bool average_only =
        backup.path_dependent_plies > 0 || edge_stats.has_path_dependent ||
        (backup.child_visits > 0 && backup.child_visits <= edge_stats.visits &&
         !backup.bounds.Proven());
    if (average_only) {
      if (stats.bounds.Proven()) {
        ++stats.visits;
        stats.SetExact(ProvenValue(stats.bounds));
        if (edge_stats.bounds.Proven()) {
          ++edge_stats.visits;
          edge_stats.SetExact(ProvenValue(edge_stats.bounds));
        } else {
          edge_stats.Add(value);
        }
        return MakeCurrentBackup(node);
      }
      stats.Add(value);
      edge_stats.Add(value);
      UpdateEdgeBounds(node, edge, backup.bounds);
      if (edge_stats.bounds.Proven()) {
        edge_stats.SetExact(ProvenValue(edge_stats.bounds));
      }
      if (stats.bounds.Proven()) {
        stats.SetExact(ProvenValue(stats.bounds));
        return MakeCurrentBackup(node);
      }
      if (remaining_cycle_plies > 0) {
        return {.value = value.Parent(),
                .bounds = stats.bounds.Parent(),
                .path_dependent_plies = remaining_cycle_plies};
      }
      return MakeCurrentBackup(node);
    }

    const double n = static_cast<double>(edge_stats.visits++);
    const double total = static_cast<double>(++stats.visits);
    stats.q += ((n + 1.0) * value.q - n * edge_stats.q - stats.q) / total;
    stats.d += ((n + 1.0) * value.d - n * edge_stats.d - stats.d) / total;
    stats.m += static_cast<float>(
        ((n + 1.0) * value.m - n * edge_stats.m - stats.m) / total);
    // Against floating-point drift.
    stats.q = std::clamp(stats.q, -1.0, 1.0);
    stats.d = std::clamp(stats.d, 0.0, 1.0);
    stats.m = std::max(0.0f, stats.m);
    edge_stats.q = static_cast<double>(value.q);
    edge_stats.d = static_cast<double>(value.d);
    edge_stats.m = value.m;
    UpdateEdgeBounds(node, edge, backup.bounds);
    if (edge_stats.bounds.Proven()) {
      edge_stats.SetExact(ProvenValue(edge_stats.bounds));
    }
    if (stats.bounds.Proven()) {
      stats.SetExact(ProvenValue(stats.bounds));
    }
    return MakeCurrentBackup(node);
  }
};
static_assert(sizeof(TriedEdge<PuctDag>) == 32);
static_assert(sizeof(Node<PuctDag>) == 80);

}  // namespace

// The default policy.
REGISTER_LC5_POLICY(PuctDag, 100)

}  // namespace lczero::lc5

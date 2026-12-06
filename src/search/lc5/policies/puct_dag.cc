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
// A cached value refreshes only when a visit goes through that edge. A
// two-fold draw is cached by the edge that reached it and reaches ancestors
// only through the nodes' values. With a short HistoryKeyLength, more positions
// share a node and its value.
struct PuctDag : PuctPolicy<PuctDag> {
  static constexpr std::string_view kName = "puct-dag";
  static constexpr bool kNeedsChildValueOnRevert = true;

  // Sent to the parent during backprop: the node's current mean and bounds.
  static BackupValue MakeCurrentBackup(const Node<PuctDag>& node) {
    const ValueStats& stats = node.stats;
    return {VisitValue{.q = stats.Q(), .d = stats.D(), .m = stats.M()}.Parent(),
            stats.bounds.Parent()};
  }

  static VisitValue MakeChildValueForParent(const Node<PuctDag>& child) {
    return MakeCurrentBackup(child).value;
  }

  static BackupValue BackupLeaf(Node<PuctDag>& node,
                                const BackupValue& backup) {
    BackupLeafNode(node, backup);
    return MakeCurrentBackup(node);
  }

  // Folds `backup` into the node and the edge the visit took, and returns the
  // node's current value and bounds. The node's mean swaps the edge's old
  // contribution (n visits at its cached value) for the new one (n + 1 visits
  // at the child's value).
  static BackupValue BackupThroughEdge(Node<PuctDag>& node,
                                       TriedEdge<PuctDag>& edge,
                                       const BackupValue& backup) {
    ValueStats& stats = node.stats;
    ValueStats& edge_stats = edge.stats;
    const VisitValue& value = backup.value;
    const float n = static_cast<float>(edge_stats.visits++);
    const float total = static_cast<float>(++stats.visits);
    stats.q += ((n + 1.0f) * value.q - n * edge_stats.q - stats.q) / total;
    stats.d += ((n + 1.0f) * value.d - n * edge_stats.d - stats.d) / total;
    stats.m += ((n + 1.0f) * value.m - n * edge_stats.m - stats.m) / total;
    // Against float drift.
    stats.q = std::clamp(stats.q, -1.0f, 1.0f);
    stats.d = std::clamp(stats.d, 0.0f, 1.0f);
    edge_stats.q = value.q;
    edge_stats.d = value.d;
    edge_stats.m = value.m;
    UpdateEdgeBounds(node, edge, backup.bounds);
    return MakeCurrentBackup(node);
  }

  static void RevertThroughEdge(Node<PuctDag>& node, TriedEdge<PuctDag>& edge,
                                uint32_t count,
                                const VisitValue& /*removed_mean*/,
                                std::optional<VisitValue> updated_child_value) {
    if (count == 0) return;
    ValueStats& stats = node.stats;
    ValueStats& edge_stats = edge.stats;
    const uint32_t removed_edge = std::min(count, edge_stats.visits);
    const double old_edge_n = static_cast<double>(edge_stats.visits);
    const uint32_t new_edge_visits = edge_stats.visits - removed_edge;
    const double new_edge_n = static_cast<double>(new_edge_visits);
    const VisitValue new_edge_value =
        new_edge_visits == 0
            ? VisitValue{}
            : updated_child_value.value_or(VisitValue{
                  .q = edge_stats.q, .d = edge_stats.d, .m = edge_stats.m});
    if (removed_edge >= stats.visits) {
      stats.visits = 0;
      stats.q = 0.0f;
      stats.d = 0.0f;
      stats.m = 0.0f;
    } else {
      const double old_total = static_cast<double>(stats.visits);
      const double new_total = static_cast<double>(stats.visits - removed_edge);
      stats.q = static_cast<float>(
          std::clamp((old_total * stats.q - old_edge_n * edge_stats.q +
                      new_edge_n * new_edge_value.q) /
                         new_total,
                     -1.0, 1.0));
      stats.d = static_cast<float>(
          std::clamp((old_total * stats.d - old_edge_n * edge_stats.d +
                      new_edge_n * new_edge_value.d) /
                         new_total,
                     0.0, 1.0));
      stats.m = static_cast<float>(
          std::max(0.0, (old_total * stats.m - old_edge_n * edge_stats.m +
                         new_edge_n * new_edge_value.m) /
                            new_total));
      stats.visits -= removed_edge;
    }
    edge_stats.visits = new_edge_visits;
    edge_stats.q = new_edge_value.q;
    edge_stats.d = new_edge_value.d;
    edge_stats.m = new_edge_value.m;
  }
};
static_assert(sizeof(TriedEdge<PuctDag>) <= 24);
static_assert(sizeof(Node<PuctDag>) == 64);

}  // namespace

REGISTER_LC5_POLICY(PuctDag, 90)

}  // namespace lczero::lc5

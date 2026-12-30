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
#include "search/lc5/policies/cusum.h"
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
  using Context = HotChangePointTable;
  using PuctPolicy<PuctDag>::PickEdgesForBatch;

  static void PickEdgesForBatch(const Node<PuctDag>& node, NodeKey key,
                                const Params& params, int visits_to_distribute,
                                int& max_limit_io, uint64_t remaining_playouts,
                                std::vector<BatchEdgePick>& picks_out,
                                const HotChangePointTable* table) {
    const HotChangePointState* hot_state = nullptr;
    if (params.cusum.IsActive() && table != nullptr &&
        node.stats.visits >= static_cast<uint32_t>(params.cusum.hot_visits)) {
      hot_state = table->Find(key);
    }
    PuctPolicy<PuctDag>::PickEdgesForBatch(
        node, params, visits_to_distribute, max_limit_io, remaining_playouts,
        picks_out, hot_state);
  }

  // Sent to the parent during backprop: the node's current mean and bounds.
  static BackupValue MakeCurrentBackup(const Node<PuctDag>& node,
                                       bool is_repetition = false) {
    const ValueStats& stats = node.stats;
    return {
        .value =
            VisitValue{.q = stats.Q(), .d = stats.D(), .m = stats.M()}.Parent(),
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
  // or spins).
  static std::optional<BackupValue> GetDivergentChildBackup(
      const Node<PuctDag>& node, const EdgeStats& incoming_edge_stats,
      const Params& /*params*/) {
    constexpr float kQDiffLimit = 0.01f;
    constexpr float kDDiffLimit = 0.01f;
    constexpr float kMDiffLimit = 2.0f;

    if (node.stats.visits == 0) return std::nullopt;
    const BackupValue current = MakeCurrentBackup(node);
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

  static BackupValue MakeLeafParentBackup(const Node<PuctDag>& node,
                                          const VisitValue& /*value*/,
                                          bool is_repetition) {
    return MakeCurrentBackup(node, is_repetition);
  }

  // Folds `backup` into the node and the edge the visit took, and returns the
  // node's current value and bounds. The node's mean swaps the edge's old
  // contribution (n visits at its cached value) for the new one (n + 1 visits
  // at the child's value). Repetition draws and freshly re-materialized evicted
  // children (child_visits <= max(1, edge visits / 2)) blend incrementally
  // instead of overwriting prior edge visits, while still allowing DAG swaps to
  // resume cleanly after repetition splits or once a re-materialized child is
  // re-searched.
  static BackupValue BackupThroughEdge(Node<PuctDag>& node,
                                       EdgeStats& edge_stats,
                                       const BackupValue& backup) {
    if (backup.is_repetition ||
        (edge_stats.visits > 0 &&
         backup.child_visits <= std::max<uint32_t>(1, edge_stats.visits / 2))) {
      node.stats.Add(backup.value);
      edge_stats.Add(backup.value);
    } else {
      ValueStats& stats = node.stats;
      const VisitValue& value = backup.value;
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
      stats.q = std::clamp(update_mean(stats.q, edge_stats.q, value.q), -1.0f,
                           1.0f);
      stats.d = std::clamp(update_mean(stats.d, edge_stats.d, value.d), 0.0f,
                           1.0f);
      stats.m = std::max(0.0f, update_mean(stats.m, edge_stats.m, value.m));
      edge_stats.q = value.q;
      edge_stats.d = value.d;
      edge_stats.m = value.m;
    }
    TightenEdgeBounds(node, edge_stats, backup.bounds);
    return MakeCurrentBackup(node);
  }

  static BackupValue BackupThroughEdge(Node<PuctDag>& node, uint16_t edge_index,
                                       const BackupValue& backup, NodeKey key,
                                       const Params& params,
                                       HotChangePointTable& table) {
    EdgeStats& edge_stats = node.tried_stats(edge_index);
    const float old_edge_q = edge_stats.Q();
    const uint32_t old_edge_visits_count = edge_stats.visits;
    const float old_node_q = node.stats.Q();
    const bool is_incremental =
        backup.is_repetition ||
        (old_edge_visits_count > 0 &&
         backup.child_visits <=
             std::max<uint32_t>(1, old_edge_visits_count / 2));

    BackupValue result = BackupThroughEdge(node, edge_stats, backup);
    if (!params.cusum.IsActive() || backup.is_repetition ||
        node.stats.visits < static_cast<uint32_t>(params.cusum.hot_visits)) {
      return result;
    }

    const float q_new =
        std::clamp(backup.q_recent.value_or(backup.value.q), -1.0f, 1.0f);
    HotChangePointState& state =
        table.FindOrCreate(key, old_node_q, node.stats.visits);
    const auto tried = node.tried();
    if (state.lead_edge_index >= tried.size()) {
      uint32_t best_visits_count = 0;
      uint16_t best_index = edge_index;
      for (size_t i = 0; i < tried.size(); ++i) {
        if (tried[i].stats.visits > best_visits_count) {
          best_visits_count = tried[i].stats.visits;
          best_index = static_cast<uint16_t>(i);
        }
      }
      state.lead_edge_index = best_index;
    } else if (edge_stats.visits >
               tried[state.lead_edge_index].stats.visits) {
      state.lead_edge_index = edge_index;
    }
    const bool is_leader_edge = (edge_index == state.lead_edge_index);
    HotChangePointTable::UpdateState(
        state,
        {.edge_index = edge_index,
         .old_edge_visits_count = old_edge_visits_count,
         .new_edge_visits_count = edge_stats.visits,
         .old_edge_q = old_edge_q,
         .incoming_q = q_new,
         .is_leader_edge = is_leader_edge,
         .is_incremental = is_incremental,
         .is_child_alarm = backup.q_recent.has_value()},
        params.cusum);
    if (state.alarm_ttl > 0) {
      result.q_recent = -state.q_eff;
    }
    return result;
  }
};
static_assert(sizeof(TriedEdge<PuctDag>) <= 24);
static_assert(sizeof(Node<PuctDag>) == 56);
static_assert(sizeof(std::pair<const NodeKey, Node<PuctDag>>) == 64);

}  // namespace

// The default policy.
REGISTER_LC5_POLICY(PuctDag, 100)

}  // namespace lczero::lc5

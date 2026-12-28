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

  // Clamps a regularized value to `bounds` under `sticky_endgames` while
  // keeping WDL valid (`|q| + d <= 1`).
  static VisitValue ClampToStickyBounds(const VisitValue& value,
                                        const GameResultBounds& bounds,
                                        const Params& params) {
    if (!params.sticky_endgames) return value;
    const float q = std::clamp<float>(value.q, bounds.lower, bounds.upper);
    const float max_d = std::max(0.0f, 1.0f - std::abs(q));
    return {.q = q, .d = std::clamp(value.d, 0.0f, max_d), .m = value.m};
  }

  // Node value under the current PUCT equilibrium allocation (pi-bar
  // regularized pruned backup, RPB): edges whose completed visits exceed what
  // PUCT would allocate at the current water level `alpha*` are capped to that
  // target weight (`w_e = min(N_e, n_e(alpha*))`). Returns the exact raw mean
  // when disabled (`backup_prune_strength <= 0`), below `min_visits`, with
  // fewer than 2 visited edges, or already in PUCT equilibrium.
  static VisitValue ComputeRegularizedValue(const Node<PuctDag>& node,
                                            const Params& params) {
    const ValueStats& stats = node.stats;
    const VisitValue mean{.q = stats.Q(), .d = stats.D(), .m = stats.M()};
    if (params.backup_prune_strength <= 0.0f) return mean;
    if (params.sticky_endgames && stats.bounds.Proven()) {
      return *GetProvenNodeValue(node, params);
    }
    if (stats.visits < params.backup_prune_min_visits ||
        node.tried().size() < 2) {
      return ClampToStickyBounds(mean, stats.bounds, params);
    }

    WaterLevelInput input;
    if (!BuildWaterLevelInput(node, params, input) ||
        stats.visits < input.children_visits_count) {
      return ClampToStickyBounds(mean, stats.bounds, params);
    }

    const std::optional<double> alpha = SolveWaterLevel(input);
    if (!alpha) return ClampToStickyBounds(mean, stats.bounds, params);

    const auto tried = node.tried();
    double raw_edges_q_sum = 0.0;
    double raw_edges_d_sum = 0.0;
    double raw_edges_m_sum = 0.0;
    double pruned_weight_sum = 0.0;
    double pruned_edges_q_sum = 0.0;
    double pruned_edges_d_sum = 0.0;
    double pruned_edges_m_sum = 0.0;
    double removed_visits = 0.0;

    for (size_t j = 0; j < input.visited_edges_count; ++j) {
      const ValueStats& edge_stats = tried[input.edge_index[j]].stats;
      const double edge_visits = static_cast<double>(edge_stats.visits);
      const double gap = *alpha - input.edge_q[j];
      const double kp = input.edge_kp[j];
      const double target = kp > gap ? (kp / gap - 1.0) : 0.0;
      const double weight = std::min(edge_visits, target);
      const double edge_q = static_cast<double>(edge_stats.Q());
      const double edge_d = static_cast<double>(edge_stats.D());
      const double edge_m = static_cast<double>(edge_stats.M());
      raw_edges_q_sum += edge_visits * edge_q;
      raw_edges_d_sum += edge_visits * edge_d;
      raw_edges_m_sum += edge_visits * edge_m;
      pruned_weight_sum += weight;
      pruned_edges_q_sum += weight * edge_q;
      pruned_edges_d_sum += weight * edge_d;
      pruned_edges_m_sum += weight * edge_m;
      removed_visits += edge_visits - weight;
    }

    if (removed_visits <= 1e-6) {
      return ClampToStickyBounds(mean, stats.bounds, params);
    }

    const uint64_t self_visits_count =
        stats.visits - input.children_visits_count;
    const double denom =
        static_cast<double>(self_visits_count) + pruned_weight_sum;
    if (!(denom >= 1.0) || !std::isfinite(denom)) {
      return ClampToStickyBounds(mean, stats.bounds, params);
    }

    // Reconstruct the implicit non-edge sample `v_0` via `N_n * q_n = v_0 +
    // sum(N_e * c_e)` and clamp it to valid WDL bounds so float32 rounding
    // drift at high N cannot push the convex combination out of range.
    double total_q = pruned_edges_q_sum;
    double total_d = pruned_edges_d_sum;
    double total_m = pruned_edges_m_sum;
    if (self_visits_count > 0) {
      const double inv_self = 1.0 / static_cast<double>(self_visits_count);
      const double total_visits = static_cast<double>(stats.visits);
      const double v0_q = std::clamp(
          (total_visits * static_cast<double>(stats.Q()) - raw_edges_q_sum) *
              inv_self,
          -1.0, 1.0);
      const double v0_d = std::clamp(
          (total_visits * static_cast<double>(stats.D()) - raw_edges_d_sum) *
              inv_self,
          0.0, 1.0 - std::abs(v0_q));
      const double v0_m = std::max(
          0.0,
          (total_visits * static_cast<double>(stats.M()) - raw_edges_m_sum) *
              inv_self);
      total_q += static_cast<double>(self_visits_count) * v0_q;
      total_d += static_cast<double>(self_visits_count) * v0_d;
      total_m += static_cast<double>(self_visits_count) * v0_m;
    }

    const double inv_denom = 1.0 / denom;
    float q = std::clamp(static_cast<float>(total_q * inv_denom), -1.0f, 1.0f);
    if (params.sticky_endgames) {
      q = std::clamp<float>(q, stats.bounds.lower, stats.bounds.upper);
    }
    const float max_d = std::max(0.0f, 1.0f - std::abs(q));
    const float d =
        std::clamp(static_cast<float>(total_d * inv_denom), 0.0f, max_d);
    const float m = std::max(0.0f, static_cast<float>(total_m * inv_denom));
    if (!std::isfinite(q) || !std::isfinite(d) || !std::isfinite(m)) {
      return ClampToStickyBounds(mean, stats.bounds, params);
    }
    return {.q = q, .d = d, .m = m};
  }

  static VisitValue DisplayNodeValue(const Node<PuctDag>& node,
                                     const Params& params) {
    return ComputeRegularizedValue(node, params);
  }

  // Sent to the parent during backprop: the node's current regularized value
  // and bounds.
  static BackupValue MakeCurrentBackup(const Node<PuctDag>& node,
                                       const Params& params,
                                       bool is_repetition = false) {
    const ValueStats& stats = node.stats;
    return {.value = ComputeRegularizedValue(node, params).Parent(),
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
      const Params& params) {
    constexpr float kQDiffLimit = 0.01f;
    constexpr float kDDiffLimit = 0.01f;
    constexpr float kMDiffLimit = 2.0f;

    if (node.stats.visits == 0) return std::nullopt;
    const bool is_unvisited_edge = incoming_edge_stats.visits == 0;
    const bool is_more_visits = node.stats.visits > incoming_edge_stats.visits;
    const GameResultBounds parent_bounds = node.stats.bounds.Parent();
    const bool is_tighter_bounds =
        (node.stats.bounds.Proven() || is_more_visits) &&
        incoming_edge_stats.bounds.Tighten(parent_bounds) !=
            incoming_edge_stats.bounds;
    if (!is_unvisited_edge && !is_more_visits && !is_tighter_bounds) {
      return std::nullopt;
    }
    const BackupValue current = MakeCurrentBackup(node, params);
    if (is_unvisited_edge || is_tighter_bounds) return current;
    const bool is_diverged_value =
        std::abs(current.value.q - incoming_edge_stats.Q()) >= kQDiffLimit ||
        std::abs(current.value.d - incoming_edge_stats.D()) >= kDDiffLimit ||
        std::abs(current.value.m - incoming_edge_stats.M()) >= kMDiffLimit;
    if (is_diverged_value) return current;
    return std::nullopt;
  }

  // Reached only for terminal leaves (no outgoing edges), so RPB is a no-op.
  static BackupValue MakeLeafParentBackup(const Node<PuctDag>& node,
                                          const VisitValue& /*value*/,
                                          bool is_repetition) {
    const ValueStats& stats = node.stats;
    return {
        .value =
            VisitValue{.q = stats.Q(), .d = stats.D(), .m = stats.M()}.Parent(),
        .bounds = stats.bounds.Parent(),
        .child_visits = stats.visits,
        .is_repetition = is_repetition};
  }

  static BackupValue MakeProvenParentBackup(const Node<PuctDag>& node,
                                            const VisitValue& /*value*/,
                                            const Params& params) {
    return MakeCurrentBackup(node, params, /*is_repetition=*/false);
  }

  // Folds `backup` into the node and the edge the visit took, and returns the
  // node's current regularized value and bounds. The node's mean swaps the
  // edge's old contribution (n visits at its cached value) for the new one
  // (n + 1 visits at the child's value). Repetition draws and freshly
  // re-materialized evicted children (child_visits <= max(1, edge visits / 2))
  // blend incrementally instead of overwriting prior edge visits, while still
  // allowing DAG swaps to resume cleanly after repetition splits or once a
  // re-materialized child is re-searched.
  static BackupValue BackupThroughEdge(Node<PuctDag>& node,
                                       TriedEdge<PuctDag>& edge,
                                       const BackupValue& backup,
                                       const Params& params) {
    if (backup.is_repetition ||
        (edge.stats.visits > 0 &&
         backup.child_visits <= std::max<uint32_t>(1, edge.stats.visits / 2))) {
      node.stats.Add(backup.value);
      edge.stats.Add(backup.value);
    } else {
      ValueStats& stats = node.stats;
      ValueStats& edge_stats = edge.stats;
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
    TightenEdgeBounds(node, edge, backup.bounds);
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

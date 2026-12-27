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

#include <absl/algorithm/container.h>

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
  static constexpr bool kSupportsImplicitMinimax = true;

  // Sent to the parent during backprop: the node's current mean, bounds, and
  // confidence-gated implicit-minimax value (negated into parent's frame).
  static BackupValue MakeCurrentBackup(const Node<PuctDag>& node,
                                       float weight = 1.0f,
                                       bool is_repetition = false) {
    const ValueStats& stats = node.stats;
    return {
        .value =
            VisitValue{.q = stats.Q(), .d = stats.D(), .m = stats.M()}.Parent(),
        .bounds = stats.bounds.Parent(),
        .child_visits = stats.visits,
        .weight = weight,
        .minimax_q = -stats.MinimaxQ(),
        .is_repetition = is_repetition};
  }

  // Computes the node's confidence-gated implicit-minimax value in the node's
  // own frame over eligible children (`visits >= min_visits`, excluding proven
  // losses when a non-lost edge exists). Children are ranked by LCB
  // `M_i - lcb_z * sqrt(max(0, 1 - D_i - Q_i^2) / N_i)` to prevent noisy
  // low-visit upper-tail samples from hijacking `Q_mm`, while backing up the
  // winning child's unbiased `M_i` so shallow nodes do not inject systematic
  // negamax sign bias. Falls back to `stats.Q()` when no child is eligible.
  static float ComputeNodeMinimaxQ(const Node<PuctDag>& node,
                                   const Params& params) {
    const ValueStats& stats = node.stats;
    if (params.sticky_endgames && stats.bounds.Proven()) {
      return static_cast<float>(stats.bounds.lower);
    }
    const auto clamp_to_bounds = [&](float q) {
      return params.sticky_endgames
                 ? std::clamp<float>(q, stats.bounds.lower, stats.bounds.upper)
                 : q;
    };
    const uint32_t min_visits =
        static_cast<uint32_t>(std::max(1, params.implicit_minimax.min_visits));
    // Fast path: `stats.visits` includes the node's initial leaf visit, so no
    // child edge can have `>= min_visits` while `stats.visits <= min_visits`.
    if (stats.visits <= min_visits) {
      return clamp_to_bounds(stats.Q());
    }

    const auto tried = node.tried();
    const bool exclude_proven_losses =
        params.sticky_endgames &&
        (tried.size() < node.edges().size() ||
         absl::c_any_of(tried, [&](const TriedEdge<PuctDag>& edge) {
           return !IsProvenLoss(edge.stats, params);
         }));

    const float lcb_z = params.implicit_minimax.lcb_z;
    bool has_eligible = false;
    float best_lcb = -std::numeric_limits<float>::infinity();
    float best_minimax_q = stats.Q();

    for (const TriedEdge<PuctDag>& edge : tried) {
      const EdgeStats& es = edge.stats;
      if (es.visits == 0) continue;
      if (exclude_proven_losses && IsProvenLoss(es, params)) continue;
      if (params.sticky_endgames && es.bounds.Proven() &&
          es.bounds.lower == 1) {
        return 1.0f;
      }
      if (es.visits < min_visits) continue;

      const float mm_q = StickyMinimaxQ(es, params);
      float lcb = mm_q;
      if (lcb_z > 0.0f) {
        const float q = es.Q();
        const float var = std::max(0.0f, 1.0f - es.D() - q * q);
        lcb -= lcb_z * std::sqrt(var / static_cast<float>(es.visits));
      }
      if (!has_eligible || lcb > best_lcb ||
          (lcb == best_lcb && mm_q > best_minimax_q)) {
        has_eligible = true;
        best_lcb = lcb;
        best_minimax_q = mm_q;
      }
    }
    return clamp_to_bounds(has_eligible ? best_minimax_q : stats.Q());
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
    // Two quantized int8 steps (~0.0157 Q) so quantization rounding never
    // causes spurious divergence refreshes.
    constexpr int kMinimaxPackedDiffLimit = 2;

    if (node.stats.visits == 0) return std::nullopt;
    const float refresh_weight =
        params.uncertainty_weighting.enabled
            ? std::max(1e-6f, std::min(node.stats.EffectiveWeight(true),
                                       params.uncertainty_weighting.cap))
            : 1.0f;
    const BackupValue current = MakeCurrentBackup(node, refresh_weight);
    const bool more_visits = node.stats.visits > incoming_edge_stats.visits;
    const bool tighter_bounds =
        (node.stats.bounds.Proven() || more_visits) &&
        incoming_edge_stats.bounds.Tighten(current.bounds) !=
            incoming_edge_stats.bounds;
    const bool diverged_minimax =
        params.implicit_minimax.alpha > 0.0f && more_visits &&
        std::abs(static_cast<int>(PackMinimaxQ(current.minimax_q)) -
                 static_cast<int>(incoming_edge_stats.minimax_q_packed)) >=
            kMinimaxPackedDiffLimit;
    const bool diverged_value =
        more_visits &&
        (std::abs(current.value.q - incoming_edge_stats.Q()) >= kQDiffLimit ||
         std::abs(current.value.d - incoming_edge_stats.D()) >= kDDiffLimit ||
         std::abs(current.value.m - incoming_edge_stats.M()) >= kMDiffLimit);
    if (incoming_edge_stats.visits == 0 || tighter_bounds || diverged_value ||
        diverged_minimax) {
      return current;
    }
    return std::nullopt;
  }

  static BackupValue MakeLeafParentBackup(const Node<PuctDag>& node,
                                          const VisitValue& /*value*/,
                                          float sample_weight,
                                          bool is_repetition) {
    return MakeCurrentBackup(node, sample_weight, is_repetition);
  }

  // Folds `backup` into the node and the edge the visit took, and returns the
  // node's current value and bounds. The node's mean swaps the edge's old
  // contribution (w_edge at its cached value) for the new one (w_edge + w_add
  // at the child's value). Repetition draws and freshly re-materialized evicted
  // children (child_visits <= max(1, edge visits / 2)) blend incrementally
  // instead of overwriting prior edge visits, while still allowing DAG swaps to
  // resume cleanly after repetition splits or once a re-materialized child is
  // re-searched.
  static BackupValue BackupThroughEdge(Node<PuctDag>& node,
                                       EdgeStats& edge_stats,
                                       const BackupValue& backup,
                                       const Params& params) {
    const bool is_uw_enabled = params.uncertainty_weighting.enabled;
    const bool is_minimax_enabled = params.implicit_minimax.alpha > 0.0f;
    if (backup.is_repetition || backup.is_rule50_crossing ||
        (edge_stats.visits > 0 &&
         backup.child_visits <= std::max<uint32_t>(1, edge_stats.visits / 2))) {
      if (is_uw_enabled) {
        node.stats.AddWeighted(backup.value, backup.weight);
        edge_stats.AddWeighted(backup.value, backup.weight);
      } else {
        node.stats.Add(backup.value);
        edge_stats.Add(backup.value);
      }
      if (is_minimax_enabled) {
        if (edge_stats.visits == 1) {
          edge_stats.SetMinimaxQ(backup.minimax_q);
        } else {
          const float old_mm = edge_stats.MinimaxQ();
          const float frac =
              is_uw_enabled
                  ? std::min(1.0f, std::max(1e-6f, backup.weight) /
                                       std::max(1e-6f,
                                                edge_stats.EffectiveWeight(
                                                    true)))
                  : 1.0f / static_cast<float>(edge_stats.visits);
          edge_stats.SetMinimaxQ(old_mm + (backup.minimax_q - old_mm) * frac);
        }
      }
    } else if (!is_uw_enabled) {
      ValueStats& stats = node.stats;
      const VisitValue& value = backup.value;
      const double n = static_cast<double>(edge_stats.visits++);
      const double total = static_cast<double>(++stats.visits);
      edge_stats.weight = static_cast<float>(edge_stats.visits);
      stats.weight = static_cast<float>(stats.visits);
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
      if (is_minimax_enabled) {
        edge_stats.SetMinimaxQ(backup.minimax_q);
      }
    } else {
      ValueStats& stats = node.stats;
      const VisitValue& value = backup.value;
      const double old_edge_weight =
          static_cast<double>(edge_stats.EffectiveWeight(true));
      const double old_node_weight =
          static_cast<double>(stats.EffectiveWeight(true));
      const double added_weight =
          std::max(1e-6, static_cast<double>(backup.weight));
      ++edge_stats.visits;
      ++stats.visits;
      edge_stats.weight = static_cast<float>(old_edge_weight + added_weight);
      const double total_weight = old_node_weight + added_weight;
      stats.weight = static_cast<float>(total_weight);
      const auto update_mean = [old_edge_weight, added_weight, total_weight](
                                   float current, float old_edge,
                                   float new_value) {
        const double delta =
            (old_edge_weight * (static_cast<double>(new_value) - old_edge) +
             added_weight * (static_cast<double>(new_value) - current)) /
            total_weight;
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
      if (is_minimax_enabled) {
        edge_stats.SetMinimaxQ(backup.minimax_q);
      }
    }
    TightenEdgeBounds(node, edge_stats, backup.bounds);
    if (is_minimax_enabled) {
      node.stats.SetMinimaxQ(ComputeNodeMinimaxQ(node, params));
    }
    return MakeCurrentBackup(node, backup.weight);
  }
};
static_assert(sizeof(TriedEdge<PuctDag>) <= 28);
static_assert(sizeof(Node<PuctDag>) == 56);
static_assert(sizeof(std::pair<const NodeKey, Node<PuctDag>>) == 64);

}  // namespace

// The default policy.
REGISTER_LC5_POLICY(PuctDag, 100)

}  // namespace lczero::lc5

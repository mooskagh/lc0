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

#pragma once

#include <absl/algorithm/container.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <tuple>
#include <vector>

#include "chess/callbacks.h"
#include "neural/backend.h"
#include "search/lc5/graph/graph.h"
#include "search/lc5/graph/node.h"
#include "search/lc5/graph/value.h"
#include "search/lc5/search_algorithm.h"
#include "utils/fastmath.h"
#include "utils/optionsdict.h"
#include "utils/optionsparser.h"

namespace lczero::lc5 {

enum class FpuStrategy { kAbsolute, kReduction };

// The parameters of PUCT selection, shared by all PUCT policies (which
// therefore share their options).
struct PuctParams {
  float cpuct = 1.745f;
  float cpuct_base = 38739.0f;
  float cpuct_factor = 3.894f;
  FpuStrategy fpu_strategy = FpuStrategy::kReduction;
  float fpu_value = 0.33f;
  // Moves-left utility: in clearly decided nodes, prefer edges that shorten
  // a win or lengthen a loss. Needs a network with a moves-left head.
  struct MovesLeft {
    bool enabled = true;
    float max_effect = 0.0345f;
    float threshold = 0.8f;
    float slope = 0.0027f;
    float constant_factor = 0.0f;
    float scaled_factor = 1.6521f;
    float quadratic_factor = -0.6521f;

    bool ActiveAt(float node_q) const {
      return enabled && std::abs(node_q) > threshold;
    }
    // A bonus for a winning edge whose child has fewer moves left than the
    // node, or a losing one whose child has more; scaled by the edge's |Q|
    // above `threshold`.
    float Utility(float child_m, float node_m, float q) const;
  };
  MovesLeft moves_left = {};
  // Use proven bounds in selection, the move choice, early stopping and
  // mate scores. Bounds are tracked either way.
  bool sticky_endgames = false;
  // Exponential prior damping for confirmed suboptimal edges whose Q trails
  // the most-visited sibling by more than `margin`.
  struct PriorDamping {
    float beta = 8.0f;
    float margin = 0.08f;
    int min_visits = 8;
    float ramp_k = 24.0f;
    float floor = 0.05f;
  };
  PriorDamping prior_damping = {};
  // Uncertainty weighting (lc0#2412): converts the network's value error
  // estimate into a per-visit weight via a logistic curve, affecting both
  // value backpropagation and PUCT selection.
  struct UncertaintyWeighting {
    bool enabled = true;
    float mid_point = 0.2086f;
    float minus_exponent = 51.34f;
    float scale = 0.6523f;
    float base = 0.5388f;
    float cap = 1.216f;

    float LeafWeight(float error) const {
      if (!enabled) return 1.0f;
      const float clamped_error =
          std::isfinite(error) ? std::clamp(error, 0.0f, 1.0f) : 0.0f;
      const float e = std::sqrt(clamped_error);
      const float exponent = minus_exponent * (e - mid_point);
      const float scaled = exponent < -20.0f ? scale
                           : exponent > 20.0f
                               ? 0.0f
                               : scale / (1.0f + FastExp(exponent));
      return std::max(1e-6f, std::min(base + scaled, cap));
    }
    float TerminalWeight() const {
      return enabled ? std::max(1e-6f, cap) : 1.0f;
    }
  };
  UncertaintyWeighting uncertainty_weighting = {};
  // Confidence-gated implicit-minimax dual-track selection (Lanctot et al.
  // 2014): maintains an LCB-gated minimax value alongside the MC mean and
  // blends it into selection utility `u = (1 - alpha) * Q + alpha * Q_mm`.
  // Set `alpha = 0` to disable (bit-identical to pure mean selection).
  struct ImplicitMinimax {
    float alpha = 0.10f;
    int min_visits = 16;
    float lcb_z = 1.5f;
  };
  ImplicitMinimax implicit_minimax = {};

  static void Populate(OptionsParser* options);
  // Moves-left stays off if the backend has no moves-left head.
  static PuctParams FromOptions(const OptionsDict& options,
                                const BackendAttributes& backend);
};

// The WDL and centipawn score that FillThinkingInfo reports for a value.
ThinkingInfo::WDL WdlFromValue(float q, float d);
int CentipawnsFromQ(float q);

// PUCT selection, move choice, bounds and reporting over ValueStats nodes and
// edges. `Self` supplies kName, MakeLeafParentBackup (what the parent receives
// after a leaf visit updates the node) and BackupThroughEdge (how a backup
// updates a node and the edge it came through). Nodes and edges keep value
// means and bounds, and BackupValue always holds a value and bounds in the
// receiving parent's frame.
template <typename Self>
struct PuctPolicy {
  using Params = PuctParams;

  static constexpr bool kSupportsImplicitMinimax = false;

  // Node stats are from the node's side to move, edge stats from the edge's
  // parent's.
  using NodeStats = ValueStats;
  using EdgeStats = ValueStats;
  struct BackupValue {
    VisitValue value{};
    GameResultBounds bounds = {};
    uint32_t child_visits = 0;
    float weight = 1.0f;
    float minimax_q = 0.0f;
    bool is_repetition = false;
    bool is_rule50_crossing = false;
  };

  // Builds a newly materialized node's initial statistics and bounds from
  // `eval`.
  static NodeStats MakeNodeStats(const NodeEval& eval, const Params& params) {
    NodeStats stats;
    if (params.uncertainty_weighting.enabled) {
      const float weight = eval.terminal == TerminalKind::kNonTerminal
                               ? params.uncertainty_weighting.LeafWeight(eval.error)
                               : params.uncertainty_weighting.TerminalWeight();
      stats.AddWeighted(eval.leaf, weight);
    } else {
      stats.Add(eval.leaf);
    }
    stats.SetMinimaxQ(eval.leaf.q);
    if (IsExact(eval.terminal)) {
      stats.bounds = GameResultBounds::Exact(eval.leaf.q, eval.leaf.m);
    }
    return stats;
  }

  // Parent-frame backup for a newly inserted leaf whose first visit was already
  // counted by MakeNodeStats. Exact terminals set proven bounds; repetition
  // draws mark `is_repetition` so DAG policies blend incrementally.
  static BackupValue MakeInsertedLeafBackup(const NodeEval& eval,
                                            const Params& params) {
    const float weight =
        !params.uncertainty_weighting.enabled
            ? 1.0f
            : (eval.terminal == TerminalKind::kNonTerminal
                   ? params.uncertainty_weighting.LeafWeight(eval.error)
                   : params.uncertainty_weighting.TerminalWeight());
    return {.value = eval.leaf.Parent(),
            .bounds = IsExact(eval.terminal)
                          ? GameResultBounds::Exact(eval.leaf.q, eval.leaf.m)
                                .Parent()
                          : GameResultBounds{},
            .child_visits = 1,
            .weight = weight,
            .minimax_q = -eval.leaf.q,
            .is_repetition = eval.terminal == TerminalKind::kRepetition};
  }
  // Updates a materialized terminal node with one visit and returns the
  // parent-frame backup.
  static BackupValue BackupTerminal(Node<Self>& node, const Params& params) {
    const TerminalKind terminal = node.terminal();
    const VisitValue value = TerminalValue(terminal);
    assert(!IsExact(terminal) ||
           node.stats.bounds == GameResultBounds::Exact(value.q, value.m));
    return BackupLeaf(node, value, params.uncertainty_weighting.TerminalWeight(),
                      terminal == TerminalKind::kRepetition, params);
  }
  // If `node` is proven under StickyEndgames, updates it with one visit of its
  // proven value and returns the parent-frame backup.
  static std::optional<BackupValue> TryBackupProven(Node<Self>& node,
                                                    const Params& params) {
    const auto value = GetProvenNodeValue(node, params);
    if (!value) return std::nullopt;
    return BackupLeaf(node, *value, params.uncertainty_weighting.TerminalWeight(),
                      /*is_repetition=*/false, params);
  }
  // Substitutes a parent-frame repetition draw when stepping past an in-search
  // two-fold repetition, unless `backup` is already proven under
  // StickyEndgames. Returns true if `backup` was replaced.
  static bool ApplyTwoFoldRepetition(BackupValue& backup,
                                     float parent_moves_left,
                                     const Params& params) {
    if (params.sticky_endgames && backup.bounds.Proven()) return false;
    const float weight = backup.weight;
    backup = {.value = {.q = 0.0f, .d = 1.0f, .m = parent_moves_left},
              .bounds = {},
              .child_visits = 0,
              .weight = weight,
              .minimax_q = 0.0f,
              .is_repetition = true};
    return true;
  }
  // Clears rule50-dependent bounds (draw/partial bounds that could originate
  // from kRule50) and marks the backup incremental when stepping from an
  // exact-keyed child (`rule50 >= threshold`) into a merged parent
  // (`rule50 < threshold`). Proven mate bounds (`{1, 1}` / `{-1, -1}`) are
  // rule50-independent and remain valid at all lower rule50 plies.
  static void ApplyRule50ThresholdCrossing(BackupValue& backup) {
    if (!backup.bounds.Proven() || backup.bounds.lower == 0) {
      backup.bounds = {};
    }
    backup.is_rule50_crossing = true;
  }

  using BatchEdgePick = lc5::BatchEdgePick<Self>;

  // Pure read-only edge selection: distributes `visits_to_distribute` visits
  // across `node`'s edges using completed visits only for `puct_mult` and
  // `visited_policy` (matching dag_classic). `GameGraph` applies `tried_`
  // growth, `in_flight` reservations, and `incoming_edge_stats` snapshots
  // afterward. Updates `max_limit_io` with the minimum
  // `estimated_visits_to_change_best` along the path (restoring parent's limit
  // on a pure collision that consumes all visits). Populates `picks_out` sorted
  // by descending `visit_count`.
  static void PickEdgesForBatch(const Node<Self>& node, const Params& params,
                                int visits_to_distribute, int& max_limit_io,
                                uint64_t remaining_playouts,
                                std::vector<BatchEdgePick>& picks_out);
  // The exact value of a proven node, which a visit backs up instead of
  // descending; nullopt if the node is not proven or StickyEndgames is off.
  static std::optional<VisitValue> GetProvenNodeValue(const Node<Self>& node,
                                                      const Params& params);
  // Optional DAG short-circuit: returns a parent-frame backup if `node` can
  // refresh `incoming_edge_stats` without descending further.
  static std::optional<BackupValue> GetDivergentChildBackup(
      const Node<Self>& /*node*/, const EdgeStats& /*incoming_edge_stats*/,
      const Params& /*params*/) {
    return std::nullopt;
  }
  // The PV and bestmove move (`node` has edges): most visits, then best Q,
  // then PreferOnTie. With StickyEndgames, a proven win comes first (shortest
  // first) and a proven loss last (longest first).
  static Move GetBestMove(const Node<Self>& node, const Params& params) {
    return node.edges()[GetBestMoveIndex(node, params)].move;
  }
  // Fills the score (or mate) and WDL of `info` if the node has visits; with
  // StickyEndgames, uses the proven outcome when the node is proven.
  static void FillThinkingInfo(const Node<Self>& node, const Params& params,
                               ThinkingInfo& info);
  // Summarizes a materialized node for search limits, info output, and smart
  // pruning.
  static NodeSummary MakeNodeSummary(const Node<Self>& node,
                                     const Params& params);

 protected:
  // Tightens `edge_stats`'s bounds with `bounds` and, if they changed,
  // recomputes `node`'s bounds from its edges.
  static void TightenEdgeBounds(Node<Self>& node, EdgeStats& edge_stats,
                                const GameResultBounds& bounds) {
    assert(!node.edges().empty());
    const GameResultBounds tightened = edge_stats.bounds.Tighten(bounds);
    if (edge_stats.bounds != tightened) {
      edge_stats.bounds = tightened;
      node.stats.bounds = ComputeBoundsFromEdges(node);
    }
  }

  // Clamps `stats.Q()` to `[bounds.lower, bounds.upper]` when StickyEndgames is
  // enabled (for proven nodes `lower == upper`, returning the exact outcome).
  static float StickyQ(const ValueStats& stats, const Params& params) {
    return params.sticky_endgames
               ? std::clamp<float>(stats.Q(), stats.bounds.lower,
                                   stats.bounds.upper)
               : stats.Q();
  }
  static float StickyMinimaxQ(const ValueStats& stats, const Params& params) {
    return params.sticky_endgames
               ? std::clamp<float>(stats.MinimaxQ(), stats.bounds.lower,
                                   stats.bounds.upper)
               : stats.MinimaxQ();
  }
  static bool IsProvenLoss(const ValueStats& stats, const Params& params) {
    return params.sticky_endgames && stats.bounds.Proven() &&
           stats.bounds.lower < 0;
  }

 private:
  // Adds a leaf visit directly to `node` (no outgoing edge) and returns what
  // the parent receives. Exact terminal bounds are already set by
  // MakeNodeStats at insertion, and non-terminal nodes keep the bounds from
  // their edges.
  static BackupValue BackupLeaf(Node<Self>& node, const VisitValue& value,
                                float sample_weight, bool is_repetition,
                                const Params& params) {
    if (params.uncertainty_weighting.enabled) {
      node.stats.AddWeighted(value, sample_weight);
    } else {
      node.stats.Add(value);
    }
    node.stats.SetMinimaxQ(value.q);
    return Self::MakeLeafParentBackup(std::as_const(node), value, sample_weight,
                                      is_repetition);
  }
  // The index of the best move in `node.edges`.
  static size_t GetBestMoveIndex(const Node<Self>& node, const Params& params);
  // The node's bounds from its edges' bounds, which are in the node's frame.
  // An untried edge is unknown.
  static GameResultBounds ComputeBoundsFromEdges(const Node<Self>& node);
};

template <typename Self>
void PuctPolicy<Self>::PickEdgesForBatch(
    const Node<Self>& node, const Params& params, int visits_to_distribute,
    int& max_limit_io, uint64_t remaining_playouts,
    std::vector<BatchEdgePick>& picks_out) {
  constexpr uint8_t kUnpicked = std::numeric_limits<uint8_t>::max();
  static_assert(kMaxEdges <= kUnpicked);
  const auto edges = node.edges();
  const size_t edge_count = edges.size();
  assert(edge_count > 0 && edge_count <= kMaxEdges);
  assert(visits_to_distribute > 0);
  picks_out.clear();

  const NodeStats& stats = node.stats;
  const auto tried = node.tried();
  const size_t tried_count = tried.size();

  // Match dag_classic: use completed visits (or weights when uncertainty
  // weighting is enabled) only for `puct_mult` and `visited_policy`. Safe
  // because unvisited edges cap `in_flight` at 1.
  const bool is_uw_enabled = params.uncertainty_weighting.enabled;
  uint64_t completed_children_visits = 0;
  double completed_children_weight = 0.0;
  float visited_policy = 0.0f;
  uint32_t leader_visits_count = 0;
  float leader_q = -2.0f;
  for (size_t i = 0; i < tried_count; ++i) {
    const uint32_t visits = tried[i].stats.visits;
    if (visits > 0) {
      completed_children_visits += visits;
      if (is_uw_enabled) {
        completed_children_weight +=
            static_cast<double>(tried[i].stats.EffectiveWeight(true));
      }
      visited_policy += static_cast<float>(edges[i].prior);
      if (!IsProvenLoss(tried[i].stats, params)) {
        const float q = StickyQ(tried[i].stats, params);
        if (visits > leader_visits_count ||
            (visits == leader_visits_count && q > leader_q)) {
          leader_visits_count = visits;
          leader_q = q;
        }
      }
    }
  }

  std::array<float, kMaxEdges> edge_prior_scale;
  bool is_prior_damped = false;
  const auto& damp = params.prior_damping;
  const uint32_t damp_min_visits = static_cast<uint32_t>(damp.min_visits);
  if (damp.beta > 0.0f && stats.visits >= 2 * damp_min_visits &&
      leader_visits_count > damp_min_visits) {
    float damped_mass = 0.0f;
    for (size_t i = 0; i < tried_count; ++i) {
      const uint32_t child_visits = tried[i].stats.visits;
      if (child_visits <= damp_min_visits) continue;
      const float dq_eff =
          (leader_q - StickyQ(tried[i].stats, params)) - damp.margin;
      if (dq_eff > 0.0f) {
        const float excess_visits =
            static_cast<float>(child_visits - damp_min_visits);
        const float ramp = damp.ramp_k > 0.0f
                               ? excess_visits / (excess_visits + damp.ramp_k)
                               : 1.0f;
        const float mult =
            damp.floor +
            (1.0f - damp.floor) *
                FastExp(std::max(-20.0f, -damp.beta * ramp * dq_eff));
        damped_mass += static_cast<float>(edges[i].prior) * (1.0f - mult);
        if (!is_prior_damped) {
          std::fill_n(edge_prior_scale.begin(), tried_count, 1.0f);
          is_prior_damped = true;
        }
        edge_prior_scale[i] = mult;
      }
    }
    if (is_prior_damped && damped_mass > 1e-4f) {
      const float renorm =
          std::min(2.5f, 1.0f / std::max(1e-6f, 1.0f - damped_mass));
      for (size_t i = 0; i < tried_count; ++i) {
        if (tried[i].stats.visits >= damp_min_visits) {
          edge_prior_scale[i] *= renorm;
        }
      }
    }
  }

  const float node_n = is_uw_enabled ? stats.EffectiveWeight(true)
                                     : static_cast<float>(stats.visits);
  const float cpuct =
      params.cpuct +
      params.cpuct_factor *
          std::log((node_n + params.cpuct_base) / params.cpuct_base);
  const float children_n =
      is_uw_enabled
          ? std::max(1.0f, static_cast<float>(completed_children_weight))
          : static_cast<float>(std::max<uint64_t>(1, completed_children_visits));
  const float puct_mult = cpuct * std::sqrt(children_n);
  const float fpu =
      params.fpu_strategy == FpuStrategy::kAbsolute
          ? params.fpu_value
          : stats.Q() - params.fpu_value * std::sqrt(visited_policy);
  const bool is_moves_left_active = params.moves_left.ActiveAt(stats.Q());

  const float minimax_alpha =
      Self::kSupportsImplicitMinimax ? params.implicit_minimax.alpha : 0.0f;
  const auto edge_utility = [&](const TriedEdge<Self>& edge) -> float {
    if (edge.stats.visits == 0) return fpu;
    const float q = StickyQ(edge.stats, params);
    if (params.sticky_endgames && edge.stats.bounds.Proven()) return q;
    const float blended_q =
        minimax_alpha > 0.0f
            ? (1.0f - minimax_alpha) * q +
                  minimax_alpha * StickyMinimaxQ(edge.stats, params)
            : q;
    return is_moves_left_active
               ? blended_q + params.moves_left.Utility(edge.stats.M() - 1.0f,
                                                       stats.M(), q)
               : blended_q;
  };
  const auto started_weight = [&](const TriedEdge<Self>& edge) -> float {
    return is_uw_enabled
               ? edge.stats.EffectiveWeight(true) +
                     static_cast<float>(edge.in_flight())
               : static_cast<float>(edge.stats.visits + edge.in_flight());
  };

  // Per-edge root smart pruning: skip edges that cannot catch the current best
  // move within `remaining_playouts`. Always keep `protected_best_index`.
  uint64_t min_visits_required = 0;
  float min_weight_required = 0.0f;
  size_t protected_best_index = edge_count;
  if (remaining_playouts < std::numeric_limits<uint64_t>::max() &&
      tried_count > 0) {
    protected_best_index = GetBestMoveIndex(node, params);
    if (is_uw_enabled) {
      const float best_weight =
          protected_best_index < tried_count
              ? tried[protected_best_index].stats.EffectiveWeight(true)
              : 0.0f;
      const float max_catchup =
          static_cast<float>(remaining_playouts) *
          std::max(1.0f, params.uncertainty_weighting.cap);
      if (best_weight > max_catchup) {
        min_weight_required = best_weight - max_catchup;
      }
    } else {
      const uint64_t best_visits =
          protected_best_index < tried_count
              ? tried[protected_best_index].stats.visits
              : 0;
      if (best_visits > remaining_playouts) {
        min_visits_required = best_visits - remaining_playouts;
      }
    }
  }

  std::array<float, kMaxEdges> edge_util;
  std::array<float, kMaxEdges> edge_score;
  std::array<float, kMaxEdges> edge_started_weight;
  std::array<uint8_t, kMaxEdges> edge_pick_index;

  const auto effective_prior = [&](size_t index) -> float {
    const float prior = static_cast<float>(edges[index].prior);
    return (is_prior_damped && index < tried_count)
               ? prior * edge_prior_scale[index]
               : prior;
  };
  const auto compute_score = [&](size_t index) -> float {
    return edge_util[index] +
           puct_mult * effective_prior(index) /
               (1.0f + edge_started_weight[index]);
  };

  // Under StickyEndgames, skip proven-lost edges whenever at least one non-lost
  // edge exists (visiting a proven-lost edge short-circuits at its proven-won
  // child and cannot improve bounds or overtake a non-lost best move).
  const bool exclude_proven_losses =
      params.sticky_endgames &&
      (tried_count < edge_count ||
       absl::c_any_of(tried, [&](const TriedEdge<Self>& edge) {
         return !IsProvenLoss(edge.stats, params);
       }));

  // Edges beyond `tried_count` start with visits == 0 and util == fpu in
  // descending prior order.
  const size_t scan_limit =
      (min_visits_required > 0 || min_weight_required > 0.0f) ? tried_count
                                                              : edge_count;

  size_t cached_edge_count = 0;
  const int parent_max_limit = max_limit_io;
  int cur_limit = visits_to_distribute;

  while (cur_limit > 0) {
    float best_score = -std::numeric_limits<float>::infinity();
    size_t best_index = edge_count;
    float best_without_u = -std::numeric_limits<float>::infinity();
    float second_best_score = -std::numeric_limits<float>::infinity();
    size_t second_best_index = edge_count;
    int untried_zero_seen_count = 0;

    for (size_t i = 0; i < scan_limit; ++i) {
      if ((i != protected_best_index &&
           ((min_visits_required > 0 &&
             tried[i].stats.visits < min_visits_required) ||
            (min_weight_required > 0.0f &&
             tried[i].stats.EffectiveWeight(true) < min_weight_required))) ||
          (exclude_proven_losses && i < tried_count &&
           IsProvenLoss(tried[i].stats, params))) {
        continue;
      }

      if (i >= cached_edge_count) {
        if (i < tried_count) {
          edge_util[i] = edge_utility(tried[i]);
          edge_started_weight[i] = started_weight(tried[i]);
        } else {
          edge_util[i] = fpu;
          edge_started_weight[i] = 0.0f;
        }
        edge_score[i] = compute_score(i);
        edge_pick_index[i] = kUnpicked;
        cached_edge_count = i + 1;
      }

      const float score = edge_score[i];
      if (best_index == edge_count || score > best_score) {
        second_best_score = best_score;
        second_best_index = best_index;
        best_score = score;
        best_index = i;
        best_without_u = edge_util[i];
      } else if (second_best_index == edge_count || score > second_best_score) {
        second_best_score = score;
        second_best_index = i;
      }

      // Untried edges share `fpu` and are sorted by PreferOnTie; once we have
      // seen two unstarted untried edges, no later edge can beat second_best.
      if (i >= tried_count && edge_started_weight[i] == 0.0f) {
        if (++untried_zero_seen_count >= 2) break;
      }
    }
    assert(best_index < edge_count);

    int new_visits = cur_limit;
    if (second_best_index < edge_count) {
      int estimated_visits_to_change_best = std::numeric_limits<int>::max();
      if (best_without_u < second_best_score) {
        const float n1 = edge_started_weight[best_index] + 1.0f;
        const float prior = effective_prior(best_index);
        const float raw =
            prior * puct_mult / (second_best_score - best_without_u) - n1 +
            1.0f;
        estimated_visits_to_change_best =
            static_cast<int>(std::max(1.0f, std::min(raw, 1.0e9f)));
      }
      max_limit_io = std::min(max_limit_io, estimated_visits_to_change_best);
      new_visits = std::min(cur_limit, estimated_visits_to_change_best);
    }

    cur_limit -= new_visits;

    uint8_t& pick_index = edge_pick_index[best_index];
    uint32_t started_delta = 0;
    if (pick_index != kUnpicked) {
      BatchEdgePick& pick = picks_out[pick_index];
      pick.visit_count += new_visits;
      if (pick.kind != BatchPickKind::kDescend) {
        // Collision on an unvisited edge we already claimed in this loop:
        // absorb all remaining visits rather than spraying weak siblings.
        pick.visit_count += cur_limit;
        cur_limit = 0;
      } else {
        started_delta = static_cast<uint32_t>(new_visits);
      }
    } else {
      const bool is_visited =
          best_index < tried_count && tried[best_index].stats.visits > 0;
      const bool is_unstarted =
          best_index >= tried_count || tried[best_index].in_flight() == 0;
      BatchPickKind kind = BatchPickKind::kDescend;
      int visit_count = new_visits;
      if (is_visited) {
        started_delta = static_cast<uint32_t>(new_visits);
      } else if (is_unstarted) {
        // Unvisited edge, not yet in flight: GameGraph reserves 1 for the leaf;
        // remaining `new_visits - 1` convert into a collision on ancestors.
        kind = BatchPickKind::kVisitUnvisited;
        started_delta = 1;
      } else {
        // Unvisited edge already in flight: absorb all remaining visits as a
        // collision without adding in_flight to this edge.
        kind = BatchPickKind::kCollision;
        visit_count += cur_limit;
        cur_limit = 0;
        if (visit_count == visits_to_distribute) {
          max_limit_io = parent_max_limit;
        }
      }
      pick_index = static_cast<uint8_t>(picks_out.size());
      picks_out.push_back(BatchEdgePick{
          .edge_index = static_cast<uint16_t>(best_index),
          .move = edges[best_index].move,
          .visit_count = visit_count,
          .kind = kind,
      });
    }

    if (cur_limit > 0) {
      edge_started_weight[best_index] += static_cast<float>(started_delta);
      edge_score[best_index] = compute_score(best_index);
    }
  }

  if (picks_out.size() > 1) {
    absl::c_sort(picks_out, [](const BatchEdgePick& a, const BatchEdgePick& b) {
      if (a.visit_count != b.visit_count) return a.visit_count > b.visit_count;
      return a.edge_index < b.edge_index;
    });
  }
}

template <typename Self>
std::optional<VisitValue> PuctPolicy<Self>::GetProvenNodeValue(
    const Node<Self>& node, const Params& params) {
  const GameResultBounds& bounds = node.stats.bounds;
  if (!params.sticky_endgames || !bounds.Proven()) return std::nullopt;
  return VisitValue{.q = static_cast<float>(bounds.lower),
                    .d = bounds.lower == 0 ? 1.0f : 0.0f,
                    .m = static_cast<float>(bounds.plies)};
}

template <typename Self>
size_t PuctPolicy<Self>::GetBestMoveIndex(const Node<Self>& node,
                                          const Params& params) {
  const auto edges = node.edges();
  const auto tried = node.tried();
  assert(!edges.empty());
  const auto rank = [&](const LegalEdge& edge) {
    const size_t i = static_cast<size_t>(&edge - edges.data());
    const EdgeStats s = i < tried.size() && tried[i].stats.visits > 0
                            ? tried[i].stats
                            : EdgeStats{};
    const int outcome =
        params.sticky_endgames && s.bounds.Proven() ? s.bounds.lower : 0;
    if (params.uncertainty_weighting.enabled) {
      return std::tuple(outcome, -outcome * s.bounds.plies, uint32_t{0},
                        s.EffectiveWeight(true), StickyQ(s, params));
    }
    return std::tuple(outcome, -outcome * s.bounds.plies, s.visits, 0.0f,
                      StickyQ(s, params));
  };
  // Untried edges share empty stats and are sorted by PreferOnTie, so the first
  // one ties all later ones and wins the tie.
  const auto candidates = edges.first(std::min(tried.size() + 1, edges.size()));
  return static_cast<size_t>(
      absl::c_max_element(candidates,
                          [&](const LegalEdge& a, const LegalEdge& b) {
                            return rank(a) < rank(b);
                          }) -
      candidates.begin());
}

template <typename Self>
void PuctPolicy<Self>::FillThinkingInfo(const Node<Self>& node,
                                        const Params& params,
                                        ThinkingInfo& info) {
  const NodeStats& stats = node.stats;
  if (!stats.visits) {
    info.score.reset();
    info.mate.reset();
    info.wdl.reset();
    return;
  }
  const std::optional<VisitValue> proven = GetProvenNodeValue(node, params);
  const float q = StickyQ(stats, params);
  const float d = proven ? proven->d : stats.D();
  info.wdl = WdlFromValue(q, d);
  const GameResultBounds& bounds = stats.bounds;
  // A terminal root (0 plies) has no move to show a mate for.
  if (proven && bounds.lower != 0 && bounds.plies > 0) {
    // UCI counts mates in moves, negative when the side to move is mated.
    info.mate =
        bounds.lower == 1 ? (bounds.plies + 1) / 2 : -(bounds.plies / 2);
    info.score.reset();
  } else {
    info.mate.reset();
    info.score = CentipawnsFromQ(q);
  }
}

template <typename Self>
NodeSummary PuctPolicy<Self>::MakeNodeSummary(const Node<Self>& node,
                                              const Params& params) {
  const auto edges = node.edges();
  const auto tried = node.tried();
  NodeSummary summary{
      .materialized = true,
      .visits = node.stats.visits,
      .edges = edges.size(),
      .decided = params.sticky_endgames && node.stats.bounds.Proven(),
  };
  if (edges.empty()) return summary;

  const size_t best_index = GetBestMoveIndex(node, params);
  summary.best_move = edges[best_index].move;
  summary.best_edge_visits =
      best_index < tried.size() ? tried[best_index].stats.visits : 0;

  // Under StickyEndgames, proven-lost edges cannot overtake a non-lost best
  // move by gaining visits, so exclude them from smart-pruning contention.
  const auto is_proven_loss = [&](size_t index) {
    return index < tried.size() && IsProvenLoss(tried[index].stats, params);
  };
  const bool exclude_proven_losses = !is_proven_loss(best_index);
  float second_edge_weight = 0.0f;
  for (size_t i = 0; i < tried.size(); ++i) {
    if (i == best_index || (exclude_proven_losses && is_proven_loss(i))) {
      continue;
    }
    summary.second_edge_visits =
        std::max<uint64_t>(summary.second_edge_visits, tried[i].stats.visits);
    if (params.uncertainty_weighting.enabled) {
      second_edge_weight =
          std::max(second_edge_weight, tried[i].stats.EffectiveWeight(true));
    }
  }
  if (params.uncertainty_weighting.enabled) {
    const float best_edge_weight =
        best_index < tried.size() ? tried[best_index].stats.EffectiveWeight(true)
                                  : 0.0f;
    if (best_edge_weight > second_edge_weight) {
      const double gap = static_cast<double>(best_edge_weight) -
                         static_cast<double>(second_edge_weight);
      const double max_per_playout =
          static_cast<double>(std::max(1.0f, params.uncertainty_weighting.cap));
      summary.min_playouts_to_overtake_best = static_cast<uint64_t>(std::min(
          std::ceil(gap / max_per_playout),
          static_cast<double>(std::numeric_limits<uint64_t>::max() / 2)));
    }
  } else if (summary.best_edge_visits > summary.second_edge_visits) {
    summary.min_playouts_to_overtake_best =
        summary.best_edge_visits - summary.second_edge_visits;
  }
  const bool is_minimax_active =
      Self::kSupportsImplicitMinimax && params.implicit_minimax.alpha > 0.0f;
  summary.tried_edges.reserve(tried.size());
  for (const auto& edge : tried) {
    const float wl = StickyQ(edge.stats, params);
    const float d = params.sticky_endgames && edge.stats.bounds.Proven()
                        ? (edge.stats.bounds.lower == 0 ? 1.0f : 0.0f)
                        : edge.stats.D();
    const bool has_mm_wl = is_minimax_active && edge.stats.visits > 0;
    const float mm_wl = has_mm_wl ? StickyMinimaxQ(edge.stats, params) : wl;
    summary.tried_edges.push_back({.visits = edge.stats.visits,
                                   .wl = wl,
                                   .d = d,
                                   .mm_wl = mm_wl,
                                   .has_mm_wl = has_mm_wl});
  }
  return summary;
}

template <typename Self>
GameResultBounds PuctPolicy<Self>::ComputeBoundsFromEdges(
    const Node<Self>& node) {
  const auto tried_edges = node.tried();
  GameResultBounds bounds{
      .lower = -1,
      .upper = static_cast<int8_t>(
          tried_edges.size() < node.edges().size() ? 1 : -1)};
  for (const auto& tried : tried_edges) {
    bounds.lower = std::max(bounds.lower, tried.stats.bounds.lower);
    bounds.upper = std::max(bounds.upper, tried.stats.bounds.upper);
  }
  if (bounds.lower == 1) {
    // A win takes the shortest winning edge.
    bounds.plies = 255;
    for (const auto& tried : tried_edges) {
      if (tried.stats.bounds.lower == 1) {
        bounds.plies = std::min(bounds.plies, tried.stats.bounds.plies);
      }
    }
  } else if (bounds.upper == -1) {
    // A loss takes the longest one.
    for (const auto& tried : tried_edges) {
      bounds.plies = std::max(bounds.plies, tried.stats.bounds.plies);
    }
  }
  return bounds;
}

}  // namespace lczero::lc5

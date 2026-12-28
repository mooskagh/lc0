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
  // Pi-bar regularized pruned backup (RPB) strength for puct-dag. 0 disables
  // pruning (bit-identical to raw visit-weighted mean); 1 prunes to lc5's own
  // current PUCT equilibrium; > 1 prunes harder.
  float backup_prune_strength = 1.0f;
  // Minimum completed node visits before RPB activates (CPU guard).
  uint32_t backup_prune_min_visits = 32;
  // Rank root/PV move choices by pruned equilibrium visit weight instead of raw
  // completed visits (requires backup_prune_strength > 0).
  bool pruned_visits_move_selection = false;

  float CpuctAt(uint32_t visits) const {
    return cpuct + cpuct_factor * std::log((visits + cpuct_base) / cpuct_base);
  }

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

  // Node stats are from the node's side to move, edge stats from the edge's
  // parent's.
  using NodeStats = ValueStats;
  using EdgeStats = ValueStats;
  struct BackupValue {
    VisitValue value{};
    GameResultBounds bounds = {};
    uint32_t child_visits = 0;
    bool is_repetition = false;
  };

  // Builds a newly materialized node's initial statistics and bounds from
  // `eval`.
  static NodeStats MakeNodeStats(const NodeEval& eval) {
    NodeStats stats;
    stats.Add(eval.leaf);
    if (IsExact(eval.terminal)) {
      stats.bounds = GameResultBounds::Exact(eval.leaf.q, eval.leaf.m);
    }
    return stats;
  }

  // Parent-frame backup for a newly inserted leaf whose first visit was already
  // counted by MakeNodeStats. Exact terminals set proven bounds; repetition
  // draws mark `is_repetition` so DAG policies blend incrementally.
  static BackupValue MakeInsertedLeafBackup(const VisitValue& value,
                                            TerminalKind terminal) {
    return {.value = value.Parent(),
            .bounds = IsExact(terminal)
                          ? GameResultBounds::Exact(value.q, value.m).Parent()
                          : GameResultBounds{},
            .child_visits = 1,
            .is_repetition = terminal == TerminalKind::kRepetition};
  }
  // Updates a materialized terminal node with one visit and returns the
  // parent-frame backup.
  static BackupValue BackupTerminal(Node<Self>& node) {
    const TerminalKind terminal = node.terminal();
    const VisitValue value = TerminalValue(terminal);
    assert(!IsExact(terminal) ||
           node.stats.bounds == GameResultBounds::Exact(value.q, value.m));
    return BackupLeaf(node, value, terminal == TerminalKind::kRepetition);
  }
  // If `node` is proven under StickyEndgames, updates it with one visit of its
  // proven value and returns the parent-frame backup.
  static std::optional<BackupValue> TryBackupProven(Node<Self>& node,
                                                    const Params& params) {
    const auto value = GetProvenNodeValue(node, params);
    if (!value) return std::nullopt;
    node.stats.Add(*value);
    return Self::MakeProvenParentBackup(std::as_const(node), *value, params);
  }
  // Substitutes a parent-frame repetition draw when stepping past an in-search
  // two-fold repetition, unless `backup` is already proven under
  // StickyEndgames. Returns true if `backup` was replaced.
  static bool ApplyTwoFoldRepetition(BackupValue& backup,
                                     float parent_moves_left,
                                     const Params& params) {
    if (params.sticky_endgames && backup.bounds.Proven()) return false;
    backup = {.value = {.q = 0.0f, .d = 1.0f, .m = parent_moves_left},
              .bounds = {},
              .child_visits = 0,
              .is_repetition = true};
    return true;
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
  // Snapshot of visited edges needed to solve the current PUCT water level
  // `alpha*` for RPB and pruned-visit move selection. Arrays are left
  // uninitialized; only indices `[0, visited_edges_count)` are written/read.
  struct WaterLevelInput {
    std::array<double, kMaxEdges> edge_q;
    std::array<double, kMaxEdges> edge_kp;
    std::array<uint32_t, kMaxEdges> edge_visits;
    std::array<uint8_t, kMaxEdges> edge_index;
    size_t visited_edges_count = 0;
    uint64_t children_visits_count = 0;
    double q_max = -2.0;
    double alpha_lo = 0.0;
    double alpha_hi = -2.0;
  };

  // Clamps `stats.Q()` to `[bounds.lower, bounds.upper]` when StickyEndgames is
  // enabled (for proven nodes `lower == upper`, returning the exact outcome).
  static float StickyQ(const ValueStats& stats, const Params& params) {
    return params.sticky_endgames
               ? std::clamp<float>(stats.Q(), stats.bounds.lower,
                                   stats.bounds.upper)
               : stats.Q();
  }

  // Value reported by `FillThinkingInfo` for a non-proven node; policies such
  // as `PuctDag` may override to report their regularized node value.
  static VisitValue DisplayNodeValue(const Node<Self>& node,
                                     const Params& /*params*/) {
    return {.q = node.stats.Q(), .d = node.stats.D(), .m = node.stats.M()};
  }

  // Parent-frame backup after `TryBackupProven` updates a proven node; defaults
  // to `MakeLeafParentBackup`.
  static BackupValue MakeProvenParentBackup(const Node<Self>& node,
                                            const VisitValue& value,
                                            const Params& /*params*/) {
    return Self::MakeLeafParentBackup(node, value, /*is_repetition=*/false);
  }

  // Populates `input` from `node`'s visited edges; returns false if fewer than
  // 2 visited edges exist or any parameter/input is degenerate.
  static bool BuildWaterLevelInput(const Node<Self>& node, const Params& params,
                                   WaterLevelInput& input);

  // Solves `sum_e max(0, K * P_e / (alpha - c_e) - 1) == N_c` via safeguarded
  // Newton/geometric-bisection on `[alpha_lo, alpha_hi]`. Returns `nullopt` if
  // the node is already at equilibrium (`f(alpha_hi) >= -1e-6`) or degenerate.
  static std::optional<double> SolveWaterLevel(const WaterLevelInput& input);

  // Tightens `edge`'s bounds with `bounds` and, if they changed, recomputes
  // `node`'s bounds from its edges.
  static void TightenEdgeBounds(Node<Self>& node, TriedEdge<Self>& edge,
                                const GameResultBounds& bounds) {
    assert(!node.edges().empty());
    const GameResultBounds tightened = edge.stats.bounds.Tighten(bounds);
    if (edge.stats.bounds != tightened) {
      edge.stats.bounds = tightened;
      node.stats.bounds = ComputeBoundsFromEdges(node);
    }
  }

 private:
  // Adds a leaf visit directly to `node` (no outgoing edge) and returns what
  // the parent receives. Exact terminal bounds are already set by
  // MakeNodeStats at insertion, and non-terminal nodes keep the bounds from
  // their edges.
  static BackupValue BackupLeaf(Node<Self>& node, const VisitValue& value,
                                bool is_repetition) {
    node.stats.Add(value);
    return Self::MakeLeafParentBackup(std::as_const(node), value,
                                      is_repetition);
  }
  static bool IsProvenLoss(const ValueStats& stats, const Params& params) {
    return params.sticky_endgames && stats.bounds.Proven() &&
           stats.bounds.lower < 0;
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

  // Match dag_classic: use completed visits only for `puct_mult` and
  // `visited_policy`. Safe because unvisited edges cap `in_flight` at 1.
  uint64_t completed_children_visits = 0;
  float visited_policy = 0.0f;
  for (size_t i = 0; i < tried_count; ++i) {
    const uint32_t visits = tried[i].stats.visits;
    if (visits > 0) {
      completed_children_visits += visits;
      visited_policy += static_cast<float>(edges[i].prior);
    }
  }

  const float cpuct = params.CpuctAt(stats.visits);
  const float puct_mult =
      cpuct * std::sqrt(static_cast<float>(
                  std::max<uint64_t>(1, completed_children_visits)));
  const float fpu =
      params.fpu_strategy == FpuStrategy::kAbsolute
          ? params.fpu_value
          : stats.Q() - params.fpu_value * std::sqrt(visited_policy);
  const bool is_moves_left_active = params.moves_left.ActiveAt(stats.Q());

  const auto edge_utility = [&](const TriedEdge<Self>& edge) -> float {
    if (edge.stats.visits == 0) return fpu;
    const float q = StickyQ(edge.stats, params);
    if (params.sticky_endgames && edge.stats.bounds.Proven()) return q;
    return is_moves_left_active ? q + params.moves_left.Utility(
                                          edge.stats.M() - 1.0f, stats.M(), q)
                                : q;
  };
  const auto visits_started = [](const TriedEdge<Self>& edge) -> uint32_t {
    return edge.stats.visits + edge.in_flight();
  };

  // Per-edge root smart pruning: skip edges that cannot catch the current best
  // move within `remaining_playouts`. Always keep `protected_best_index`.
  uint64_t min_visits_required = 0;
  size_t protected_best_index = edge_count;
  if (remaining_playouts < std::numeric_limits<uint64_t>::max() &&
      tried_count > 0) {
    protected_best_index = GetBestMoveIndex(node, params);
    const uint64_t best_visits = protected_best_index < tried_count
                                     ? tried[protected_best_index].stats.visits
                                     : 0;
    if (best_visits > remaining_playouts) {
      min_visits_required = best_visits - remaining_playouts;
    }
  }

  std::array<float, kMaxEdges> edge_util;
  std::array<float, kMaxEdges> edge_score;
  std::array<uint32_t, kMaxEdges> edge_started_count;
  std::array<uint8_t, kMaxEdges> edge_pick_index;

  const auto compute_score = [&](size_t index) -> float {
    return edge_util[index] +
           puct_mult * static_cast<float>(edges[index].prior) /
               (1.0f + static_cast<float>(edge_started_count[index]));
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
  const size_t scan_limit = min_visits_required > 0 ? tried_count : edge_count;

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
      if ((min_visits_required > 0 && i != protected_best_index &&
           tried[i].stats.visits < min_visits_required) ||
          (exclude_proven_losses && i < tried_count &&
           IsProvenLoss(tried[i].stats, params))) {
        continue;
      }

      if (i >= cached_edge_count) {
        if (i < tried_count) {
          edge_util[i] = edge_utility(tried[i]);
          edge_started_count[i] = visits_started(tried[i]);
        } else {
          edge_util[i] = fpu;
          edge_started_count[i] = 0;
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
      if (i >= tried_count && edge_started_count[i] == 0) {
        if (++untried_zero_seen_count >= 2) break;
      }
    }
    assert(best_index < edge_count);

    int new_visits = cur_limit;
    if (second_best_index < edge_count) {
      int estimated_visits_to_change_best = std::numeric_limits<int>::max();
      if (best_without_u < second_best_score) {
        const float n1 =
            static_cast<float>(edge_started_count[best_index]) + 1.0f;
        const float prior = static_cast<float>(edges[best_index].prior);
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
      edge_started_count[best_index] += started_delta;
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
bool PuctPolicy<Self>::BuildWaterLevelInput(const Node<Self>& node,
                                            const Params& params,
                                            WaterLevelInput& input) {
  const auto edges = node.edges();
  const auto tried = node.tried();
  if (tried.size() < 2) return false;

  // Floor zero/underflowed priors strictly positive so `f(alpha) -> +inf` as
  // `alpha -> q_max+` even if the max-Q edge had a zero FP16 prior. Decode
  // PackedPrior into float32 first (hardware F16C) to avoid GCC emitting soft
  // `__extendhfdf2` calls on direct `_Float16 -> double` casts.
  constexpr float kMinPrior = 1e-7f;
  std::array<float, kMaxEdges> edge_prior;
  size_t visited_edges_count = 0;
  uint64_t children_visits_count = 0;
  double q_max = -std::numeric_limits<double>::infinity();
  for (size_t i = 0; i < tried.size(); ++i) {
    const uint32_t visits = tried[i].stats.visits;
    if (visits == 0) continue;
    const double q = static_cast<double>(StickyQ(tried[i].stats, params));
    if (!std::isfinite(q)) return false;
    const float raw_prior = static_cast<float>(edges[i].prior);
    edge_prior[visited_edges_count] =
        (std::isfinite(raw_prior) && raw_prior > kMinPrior) ? raw_prior
                                                            : kMinPrior;
    input.edge_index[visited_edges_count] = static_cast<uint8_t>(i);
    input.edge_q[visited_edges_count] = q;
    input.edge_visits[visited_edges_count] = visits;
    children_visits_count += visits;
    if (q > q_max) q_max = q;
    ++visited_edges_count;
  }
  if (visited_edges_count < 2 || children_visits_count == 0) return false;

  const double k = static_cast<double>(params.CpuctAt(node.stats.visits)) *
                   std::sqrt(static_cast<double>(children_visits_count)) /
                   static_cast<double>(params.backup_prune_strength);
  if (!(k > 0.0) || !std::isfinite(k)) return false;

  double q_max_kp_sum = 0.0;
  size_t q_max_edges_count = 0;
  double alpha_hi = -std::numeric_limits<double>::infinity();
  for (size_t j = 0; j < visited_edges_count; ++j) {
    const double kp = k * static_cast<double>(edge_prior[j]);
    input.edge_kp[j] = kp;
    const double edge_alpha =
        input.edge_q[j] +
        kp / (1.0 + static_cast<double>(input.edge_visits[j]));
    if (edge_alpha > alpha_hi) alpha_hi = edge_alpha;
    if (input.edge_q[j] == q_max) {
      q_max_kp_sum += kp;
      ++q_max_edges_count;
    }
  }

  double alpha_lo = q_max + q_max_kp_sum /
                                (static_cast<double>(q_max_edges_count) +
                                 static_cast<double>(children_visits_count));
  if (alpha_lo > alpha_hi) alpha_lo = alpha_hi;
  if (!(alpha_lo > q_max) || !std::isfinite(alpha_lo) ||
      !std::isfinite(alpha_hi)) {
    return false;
  }

  input.visited_edges_count = visited_edges_count;
  input.children_visits_count = children_visits_count;
  input.q_max = q_max;
  input.alpha_lo = alpha_lo;
  input.alpha_hi = alpha_hi;
  return true;
}

template <typename Self>
std::optional<double> PuctPolicy<Self>::SolveWaterLevel(
    const WaterLevelInput& input) {
  const size_t visited_edges_count = input.visited_edges_count;
  const double target_total = static_cast<double>(input.children_visits_count);

  // Fast-path: at `alpha_hi = max_e(c_e + K * P_e / (1 + N_e))`, every edge
  // satisfies `n_e(alpha_hi) <= N_e`, so `-f(alpha_hi)` upper-bounds the total
  // visits that could be pruned at `alpha* <= alpha_hi`. Evaluate `df_hi` in
  // the same pass so near-equilibrium nodes converge in 1 Newton step from
  // `alpha_hi`.
  double sum_hi = 0.0;
  double df_hi = 0.0;
  for (size_t j = 0; j < visited_edges_count; ++j) {
    const double inv_gap = 1.0 / (input.alpha_hi - input.edge_q[j]);
    const double ratio = input.edge_kp[j] * inv_gap;
    const bool is_active = ratio > 1.0;
    sum_hi += is_active ? (ratio - 1.0) : 0.0;
    df_hi -= is_active ? (ratio * inv_gap) : 0.0;
  }
  const double f_hi = sum_hi - target_total;
  if (!std::isfinite(f_hi) || f_hi >= -1e-6) return std::nullopt;
  const double f_tol = std::clamp(1e-4 * target_total, 1e-4, 0.25);
  if (f_hi >= -f_tol) return input.alpha_hi;

  double lo = input.alpha_lo;
  double hi = input.alpha_hi;
  double alpha = lo;
  double prev_abs_f = std::abs(f_hi);
  bool is_last_step_newton = false;
  if (df_hi < 0.0 && std::isfinite(df_hi)) {
    const double candidate = hi - f_hi / df_hi;
    if (candidate > lo && candidate < hi) {
      alpha = candidate;
      is_last_step_newton = true;
    }
  }

  constexpr int kMaxIterations = 12;
  for (int iter = 0; iter < kMaxIterations; ++iter) {
    double sum = 0.0;
    double df = 0.0;
    for (size_t j = 0; j < visited_edges_count; ++j) {
      const double inv_gap = 1.0 / (alpha - input.edge_q[j]);
      const double ratio = input.edge_kp[j] * inv_gap;
      const bool is_active = ratio > 1.0;
      sum += is_active ? (ratio - 1.0) : 0.0;
      df -= is_active ? (ratio * inv_gap) : 0.0;
    }
    const double f = sum - target_total;
    if (!std::isfinite(f) || !std::isfinite(df)) break;
    if (std::abs(f) <= f_tol) return alpha;

    if (f > 0.0) {
      lo = alpha;
    } else {
      hi = alpha;
    }
    if (hi - lo <= 1e-13 * (1.0 + std::abs(alpha))) {
      return 0.5 * (lo + hi);
    }

    double next = std::numeric_limits<double>::quiet_NaN();
    const bool should_try_newton =
        df < 0.0 && (!is_last_step_newton || std::abs(f) <= 0.4 * prev_abs_f);
    if (should_try_newton) {
      const double candidate = alpha - f / df;
      if (candidate > lo && candidate < hi) {
        next = candidate;
        is_last_step_newton = true;
      }
    }
    if (!std::isfinite(next)) {
      const double d_lo = lo - input.q_max;
      const double d_hi = hi - input.q_max;
      const double geometric_mid = input.q_max + std::sqrt(d_lo * d_hi);
      if (geometric_mid > lo && geometric_mid < hi) {
        next = geometric_mid;
      } else {
        next = 0.5 * (lo + hi);
        if (!(next > lo && next < hi)) return hi;
      }
      is_last_step_newton = false;
    }
    prev_abs_f = std::abs(f);
    alpha = next;
  }
  return 0.5 * (lo + hi);
}

template <typename Self>
size_t PuctPolicy<Self>::GetBestMoveIndex(const Node<Self>& node,
                                          const Params& params) {
  const auto edges = node.edges();
  const auto tried = node.tried();
  assert(!edges.empty());
  if (params.pruned_visits_move_selection &&
      params.backup_prune_strength > 0.0f &&
      node.stats.visits >= params.backup_prune_min_visits &&
      tried.size() >= 2) {
    WaterLevelInput input;
    if (BuildWaterLevelInput(node, params, input)) {
      if (const std::optional<double> alpha = SolveWaterLevel(input)) {
        std::array<double, kMaxEdges> pruned_visits;
        const size_t candidate_count = std::min(tried.size() + 1, edges.size());
        std::fill_n(pruned_visits.begin(), candidate_count, 0.0);
        for (size_t j = 0; j < input.visited_edges_count; ++j) {
          const uint8_t edge_index = input.edge_index[j];
          const double gap = *alpha - input.edge_q[j];
          const double kp = input.edge_kp[j];
          const double target = kp > gap ? (kp / gap - 1.0) : 0.0;
          pruned_visits[edge_index] =
              std::min<double>(input.edge_visits[j], target);
        }
        const auto rank = [&](const LegalEdge& edge) {
          const size_t i = static_cast<size_t>(&edge - edges.data());
          const EdgeStats s = i < tried.size() && tried[i].stats.visits > 0
                                  ? tried[i].stats
                                  : EdgeStats{};
          const int outcome =
              params.sticky_endgames && s.bounds.Proven() ? s.bounds.lower : 0;
          return std::tuple(outcome, -outcome * s.bounds.plies,
                            pruned_visits[i], StickyQ(s, params));
        };
        const std::span candidates(edges.data(),
                                   std::min(tried.size() + 1, edges.size()));
        return static_cast<size_t>(
            absl::c_max_element(candidates,
                                [&](const LegalEdge& a, const LegalEdge& b) {
                                  return rank(a) < rank(b);
                                }) -
            candidates.begin());
      }
    }
  }
  const auto rank = [&](const LegalEdge& edge) {
    const size_t i = static_cast<size_t>(&edge - edges.data());
    const EdgeStats s = i < tried.size() && tried[i].stats.visits > 0
                            ? tried[i].stats
                            : EdgeStats{};
    const int outcome =
        params.sticky_endgames && s.bounds.Proven() ? s.bounds.lower : 0;
    return std::tuple(outcome, -outcome * s.bounds.plies, s.visits,
                      StickyQ(s, params));
  };
  // Untried edges share empty stats and are sorted by PreferOnTie, so the first
  // one ties all later ones and wins the tie.
  const std::span candidates(edges.data(),
                             std::min(tried.size() + 1, edges.size()));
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
  if (!stats.visits) return;
  const std::optional<VisitValue> proven = GetProvenNodeValue(node, params);
  const VisitValue display =
      proven ? *proven : Self::DisplayNodeValue(node, params);
  const float q =
      proven ? proven->q
      : params.sticky_endgames
          ? std::clamp<float>(display.q, stats.bounds.lower, stats.bounds.upper)
          : display.q;
  const float d = proven ? proven->d : display.d;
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
  for (size_t i = 0; i < tried.size(); ++i) {
    if (i == best_index || (exclude_proven_losses && is_proven_loss(i))) {
      continue;
    }
    summary.second_edge_visits =
        std::max<uint64_t>(summary.second_edge_visits, tried[i].stats.visits);
  }
  summary.tried_edges.reserve(tried.size());
  for (const auto& edge : tried) {
    const float wl = StickyQ(edge.stats, params);
    const float d = params.sticky_endgames && edge.stats.bounds.Proven()
                        ? (edge.stats.bounds.lower == 0 ? 1.0f : 0.0f)
                        : edge.stats.D();
    summary.tried_edges.push_back(
        {.visits = edge.stats.visits, .wl = wl, .d = d});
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

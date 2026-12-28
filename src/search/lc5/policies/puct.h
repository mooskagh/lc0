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
  // Root-only WDL Lower Confidence Bound (LCB) move selection: number of
  // standard deviations subtracted from Q (`0` disables LCB and uses
  // visit-count selection).
  float root_lcb_stdevs = 2.0f;
  // Minimum fraction of the most-visited non-lost root edge's visits required
  // for a root edge to compete on LCB (edges below fall back to visit order).
  float root_lcb_min_visit_proportion = 0.10f;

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
    return BackupLeaf(node, *value, /*is_repetition=*/false);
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
  // then PreferOnTie. At the root when `params.root_lcb_stdevs > 0`, edges
  // meeting `root_lcb_min_visit_proportion` are ranked by WDL-LCB before
  // visits. With StickyEndgames, a proven win always comes first (shortest
  // first) and a proven loss always comes last (longest first).
  static Move GetBestMove(const Node<Self>& node, const Params& params,
                          bool is_root = false) {
    return node.edges()[GetBestMoveIndex(node, params, is_root)].move;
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
  // Clamps `stats.Q()` to `[bounds.lower, bounds.upper]` when StickyEndgames is
  // enabled (for proven nodes `lower == upper`, returning the exact outcome).
  static float StickyQ(const ValueStats& stats, const Params& params) {
    return params.sticky_endgames
               ? std::clamp<float>(stats.Q(), stats.bounds.lower,
                                   stats.bounds.upper)
               : stats.Q();
  }
  static float StickyD(const ValueStats& stats, const Params& params) {
    return params.sticky_endgames && stats.bounds.Proven()
               ? (stats.bounds.lower == 0 ? 1.0f : 0.0f)
               : stats.D();
  }
  static bool IsProvenLoss(const ValueStats& stats, const Params& params) {
    return params.sticky_endgames && stats.bounds.Proven() &&
           stats.bounds.lower < 0;
  }
  // Resolved root WDL-LCB state for a root node, shared between move selection
  // and smart-pruning overtake checks.
  struct RootLcbContext {
    bool is_active = false;
    uint32_t min_visits_count = 0;
    double best_lcb = 0.0;
  };
  // Exact zero-state WDL-LCB evaluated at `visits_count` visits: for outcomes
  // in {-1, 0, +1} with E[X] = q and E[X^2] = 1 - d, Var(X) = 1 - d - q^2.
  static double EdgeWdlLcbAtVisits(const ValueStats& stats,
                                   uint64_t visits_count,
                                   const Params& params) {
    assert(visits_count > 0);
    const double q =
        std::clamp(static_cast<double>(StickyQ(stats, params)), -1.0, 1.0);
    const double d =
        std::clamp(static_cast<double>(StickyD(stats, params)), 0.0, 1.0);
    const double variance = std::max(0.0, 1.0 - d - q * q);
    return q - static_cast<double>(params.root_lcb_stdevs) *
                   std::sqrt(variance / static_cast<double>(visits_count));
  }
  // Minimum visits required for a non-lost root edge to compete on LCB, or 0
  // when root LCB is disabled, inapplicable (e.g. a proven win exists), or no
  // non-lost edge has reached 2 visits.
  static uint32_t ComputeRootLcbMinVisitsCount(const Node<Self>& node,
                                               const Params& params) {
    if (params.root_lcb_stdevs <= 0.0f) return 0;
    const auto tried = node.tried();
    uint32_t max_visits_count = 0;
    for (const auto& edge : tried) {
      if (edge.stats.visits == 0) continue;
      const int outcome = params.sticky_endgames && edge.stats.bounds.Proven()
                              ? edge.stats.bounds.lower
                              : 0;
      if (outcome > 0) return 0;
      if (outcome == 0) {
        max_visits_count = std::max(max_visits_count, edge.stats.visits);
      }
    }
    if (max_visits_count < 2) return 0;
    const float proportion =
        std::clamp(params.root_lcb_min_visit_proportion, 0.0f, 1.0f);
    if (proportion >= 1.0f) return max_visits_count;
    // Compensate for float32 decimal drift (e.g. 0.10f * 1000 > 100.0).
    constexpr double kFloatRoundingTol = 1e-7;
    const double scaled =
        static_cast<double>(proportion) * static_cast<double>(max_visits_count);
    return static_cast<uint32_t>(std::clamp<uint64_t>(
        static_cast<uint64_t>(std::ceil(scaled * (1.0 - kFloatRoundingTol))),
        2u, max_visits_count));
  }
  // Minimum additional visits a rival edge needs to overtake the current best
  // move either by catching its visit count or (under active root LCB) by
  // reaching `lcb_ctx.min_visits_count` and raising its WDL-LCB to `best_lcb`
  // at its current (Q, D).
  static uint64_t VisitsNeededToOvertakeBest(const ValueStats& rival_stats,
                                             uint64_t best_visits_count,
                                             const RootLcbContext& lcb_ctx,
                                             const Params& params) {
    const uint64_t visit_needed_count =
        best_visits_count > rival_stats.visits
            ? best_visits_count - rival_stats.visits
            : 0;
    if (!lcb_ctx.is_active || rival_stats.visits == 0 ||
        visit_needed_count == 0) {
      return visit_needed_count;
    }
    const double q = std::clamp(
        static_cast<double>(StickyQ(rival_stats, params)), -1.0, 1.0);
    if (q <= lcb_ctx.best_lcb) return visit_needed_count;
    const double d = std::clamp(
        static_cast<double>(StickyD(rival_stats, params)), 0.0, 1.0);
    const double variance = std::max(0.0, 1.0 - d - q * q);
    const double gap = q - lcb_ctx.best_lcb;
    const double stdevs = static_cast<double>(params.root_lcb_stdevs);
    const double raw_n = (stdevs * stdevs * variance) / (gap * gap);
    if (!(raw_n < static_cast<double>(best_visits_count))) {
      return visit_needed_count;
    }
    uint64_t lcb_target_visits_count =
        std::max<uint64_t>(1u, static_cast<uint64_t>(std::ceil(raw_n)));
    if (lcb_target_visits_count > 1 &&
        EdgeWdlLcbAtVisits(rival_stats, lcb_target_visits_count - 1, params) >=
            lcb_ctx.best_lcb) {
      --lcb_target_visits_count;
    } else if (lcb_target_visits_count < best_visits_count &&
               EdgeWdlLcbAtVisits(rival_stats, lcb_target_visits_count,
                                  params) < lcb_ctx.best_lcb) {
      ++lcb_target_visits_count;
    }
    const uint64_t target_visits_count =
        std::max<uint64_t>(lcb_ctx.min_visits_count, lcb_target_visits_count);
    const uint64_t lcb_needed_count =
        target_visits_count > rival_stats.visits
            ? target_visits_count - rival_stats.visits
            : 0;
    return std::min(visit_needed_count, lcb_needed_count);
  }
  // The index of the best move in `node.edges`.
  static size_t GetBestMoveIndex(const Node<Self>& node, const Params& params,
                                 bool is_root = false,
                                 RootLcbContext* lcb_ctx_out = nullptr);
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

  const float cpuct =
      params.cpuct +
      params.cpuct_factor *
          std::log((stats.visits + params.cpuct_base) / params.cpuct_base);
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
  // move within `remaining_playouts` (respecting WDL-LCB overtake potential
  // when root LCB is active). Always keep `protected_best_index`.
  uint64_t min_visits_required = 0;
  size_t protected_best_index = edge_count;
  uint64_t protected_best_visits_count = 0;
  RootLcbContext root_lcb_ctx;
  if (remaining_playouts < std::numeric_limits<uint64_t>::max() &&
      tried_count > 0) {
    protected_best_index =
        GetBestMoveIndex(node, params, /*is_root=*/true, &root_lcb_ctx);
    protected_best_visits_count =
        protected_best_index < tried_count
            ? tried[protected_best_index].stats.visits
            : 0;
    if (protected_best_visits_count > remaining_playouts) {
      min_visits_required = protected_best_visits_count - remaining_playouts;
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

  const auto is_smart_pruned = [&](size_t index) -> bool {
    if (min_visits_required == 0 || index == protected_best_index) return false;
    if (index >= tried_count) return true;
    if (tried[index].stats.visits >= min_visits_required) return false;
    if (!root_lcb_ctx.is_active) return true;
    return VisitsNeededToOvertakeBest(tried[index].stats,
                                      protected_best_visits_count, root_lcb_ctx,
                                      params) > remaining_playouts;
  };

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
      if (is_smart_pruned(i) ||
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
size_t PuctPolicy<Self>::GetBestMoveIndex(const Node<Self>& node,
                                          const Params& params, bool is_root,
                                          RootLcbContext* lcb_ctx_out) {
  const auto edges = node.edges();
  const auto tried = node.tried();
  assert(!edges.empty());
  const uint32_t min_lcb_visits_count =
      is_root ? ComputeRootLcbMinVisitsCount(node, params) : 0;
  const bool is_lcb_active = min_lcb_visits_count > 0;
  const auto rank = [&](const LegalEdge& edge) {
    const size_t i = static_cast<size_t>(&edge - edges.data());
    const EdgeStats s = i < tried.size() && tried[i].stats.visits > 0
                            ? tried[i].stats
                            : EdgeStats{};
    const int outcome =
        params.sticky_endgames && s.bounds.Proven() ? s.bounds.lower : 0;
    const bool is_lcb_eligible =
        is_lcb_active && outcome == 0 && s.visits >= min_lcb_visits_count;
    const double lcb =
        is_lcb_eligible ? EdgeWdlLcbAtVisits(s, s.visits, params) : 0.0;
    return std::tuple(outcome, -outcome * s.bounds.plies, is_lcb_eligible, lcb,
                      s.visits, StickyQ(s, params));
  };
  // Untried edges share empty stats and are sorted by PreferOnTie, so the first
  // one ties all later ones and wins the tie.
  const std::span candidates(edges.data(),
                             std::min(tried.size() + 1, edges.size()));
  const size_t best_index = static_cast<size_t>(
      absl::c_max_element(candidates,
                          [&](const LegalEdge& a, const LegalEdge& b) {
                            return rank(a) < rank(b);
                          }) -
      candidates.begin());
  if (lcb_ctx_out != nullptr && is_lcb_active && best_index < tried.size()) {
    const EdgeStats& best_stats = tried[best_index].stats;
    const int best_outcome =
        params.sticky_endgames && best_stats.bounds.Proven()
            ? best_stats.bounds.lower
            : 0;
    if (best_outcome == 0 && best_stats.visits >= min_lcb_visits_count) {
      *lcb_ctx_out = {
          .is_active = true,
          .min_visits_count = min_lcb_visits_count,
          .best_lcb =
              EdgeWdlLcbAtVisits(best_stats, best_stats.visits, params),
      };
    }
  }
  return best_index;
}

template <typename Self>
void PuctPolicy<Self>::FillThinkingInfo(const Node<Self>& node,
                                        const Params& params,
                                        ThinkingInfo& info) {
  const NodeStats& stats = node.stats;
  if (!stats.visits) return;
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

  RootLcbContext root_lcb_ctx;
  const size_t best_index =
      GetBestMoveIndex(node, params, /*is_root=*/true, &root_lcb_ctx);
  summary.best_move = edges[best_index].move;
  summary.best_edge_visits =
      best_index < tried.size() ? tried[best_index].stats.visits : 0;

  // Under StickyEndgames, proven-lost edges cannot overtake a non-lost best
  // move by gaining visits, so exclude them from smart-pruning contention.
  const auto is_proven_loss = [&](size_t index) {
    return index < tried.size() && IsProvenLoss(tried[index].stats, params);
  };
  const bool exclude_proven_losses = !is_proven_loss(best_index);
  uint64_t min_overtake_visits_count =
      edges.size() >= 2 ? summary.best_edge_visits : 0;
  for (size_t i = 0; i < tried.size(); ++i) {
    if (i == best_index || (exclude_proven_losses && is_proven_loss(i))) {
      continue;
    }
    summary.second_edge_visits =
        std::max<uint64_t>(summary.second_edge_visits, tried[i].stats.visits);
    if (edges.size() >= 2) {
      min_overtake_visits_count = std::min(
          min_overtake_visits_count,
          VisitsNeededToOvertakeBest(tried[i].stats, summary.best_edge_visits,
                                     root_lcb_ctx, params));
    }
  }
  summary.min_overtake_visits_count = min_overtake_visits_count;
  summary.tried_edges.reserve(tried.size());
  for (const auto& edge : tried) {
    summary.tried_edges.push_back({.visits = edge.stats.visits,
                                   .wl = StickyQ(edge.stats, params),
                                   .d = StickyD(edge.stats, params)});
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

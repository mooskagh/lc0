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
#include <utility>
#include <vector>

#include "chess/callbacks.h"
#include "neural/backend.h"
#include "search/lc5/graph/node.h"
#include "search/lc5/graph/value.h"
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
  bool sticky_endgames = true;

  static void Populate(OptionsParser* options);
  // Moves-left stays off if the backend has no moves-left head.
  static PuctParams FromOptions(const OptionsDict& options,
                                const BackendAttributes& backend);
};

// The WDL and centipawn score that FillThinkingInfo reports for a value.
ThinkingInfo::WDL WdlFromValue(float q, float d);
int CentipawnsFromQ(float q);

// PUCT selection, move choice, bounds and reporting over ValueStats nodes and
// edges. `Self` supplies kName, BackupLeaf and BackupThroughEdge: how a backup
// updates a leaf node or a node and the edge it came through, and what the
// parent receives. Nodes and edges keep value means and bounds, and BackupValue
// holds a value and bounds from the side to move at the node.
template <typename Self>
struct PuctPolicy {
  using Params = PuctParams;

  // Node stats are from the node's side to move, edge stats from the edge's
  // parent's.
  using NodeStats = ValueStats;
  using EdgeStats = ValueStats;
  struct BackupValue {
    PreciseVisitValue value{};
    GameResultBounds bounds = {};
    uint32_t child_visits_count = 0;
    bool is_repetition = false;
  };

  // Seeds a newly materialized node's statistics and bounds from `eval`.
  static void InitNodeStats(Node<Self>& node, const NodeEval& eval) {
    node.stats.Add(eval.leaf);
    if (IsExact(eval.terminal)) {
      node.stats.bounds = GameResultBounds::Exact(eval.leaf.q, eval.leaf.m);
    }
  }

  // Starts backprop from a leaf; `exact` (non-repetition terminals, proven
  // nodes) sets proven bounds. `is_repetition` marks a path-dependent
  // repetition draw so DAG policies do not overwrite shared edge stats.
  static BackupValue MakeLeafBackup(const VisitValue& value, bool exact,
                                    bool is_repetition = false) {
    return {.value = value,
            .bounds = exact ? GameResultBounds::Exact(value.q, value.m)
                            : GameResultBounds{},
            .child_visits_count = is_repetition ? 0u : 1u,
            .is_repetition = is_repetition};
  }
  // Sent to the parent during backprop when skipping a node update (e.g. a
  // leaf already counted at install).
  static BackupValue MakeSkipBackup(const BackupValue& backup) {
    return {.value = backup.value.Parent(),
            .bounds = backup.bounds.Parent(),
            .child_visits_count = 0,
            .is_repetition = backup.is_repetition};
  }
  // Sent to the parent during backprop when a node is missing from the graph
  // (evicted before backup): forwards the flipped value without bounds.
  static BackupValue MakeStaleBackup(const BackupValue& backup) {
    return {.value = backup.value.Parent(),
            .bounds = GameResultBounds{},
            .child_visits_count = 0,
            .is_repetition = backup.is_repetition};
  }
  // Parent-frame draw backup substituted when stepping past an in-search
  // two-fold repetition.
  static BackupValue MakeRepetitionBackup(float parent_moves_left) {
    return {.value = {.q = 0.0f, .d = 1.0f, .m = parent_moves_left},
            .bounds = {},
            .child_visits_count = 0,
            .is_repetition = true};
  }

  // The edge index to visit next; `node` is materialized, non-terminal, with
  // edges. When `remaining_playouts` is finite (at the root), edges that cannot
  // catch the current best move's visit count are skipped.
  static size_t PickEdgeToVisit(
      const Node<Self>& node, const Params& params,
      uint64_t remaining_playouts = std::numeric_limits<uint64_t>::max());

  // One edge chosen during a multivisit batch-gather pass at a node.
  struct BatchEdgePick {
    uint16_t edge_index = 0;
    Move move{};
    int visit_count = 0;
    // True when descent stops at this edge's child (unvisited edge claimed for
    // 1 leaf, or unvisited edge already in flight).
    bool is_stop_picking = false;
    // True when `is_stop_picking` is true and 1 in_flight reservation was
    // claimed on this edge for a real visit; false means pure collision (0
    // added to this edge's in_flight).
    bool is_visit_child = false;
    // Edge stats prior to this reservation, populated only when this edge had
    // in_flight == 0 before being reserved (enables DAG divergence refresh).
    std::optional<EdgeStats> incoming_edge_stats{};
  };

  // Distributes `visits_to_distribute` visits across `node`'s edges using
  // completed visits only for `puct_mult` and `visited_policy` (matching
  // dag_classic), reserving `in_flight` on selected edges in place. Updates
  // `max_limit_io` with the minimum `estimated_visits_to_change_best` along the
  // path (restoring parent's limit on a pure collision that consumes all
  // visits). Populates `picks_out` sorted by descending `visit_count`.
  static void PickEdgesForBatch(
      Node<Self>& node, const Params& params, int visits_to_distribute,
      int& max_limit_io, uint64_t remaining_playouts,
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
  // Whether the node's result is proven and StickyEndgames is on.
  static bool IsNodeDecided(const Node<Self>& node, const Params& params) {
    return params.sticky_endgames && node.stats.bounds.Proven();
  }
  // The index of the best move in `node.edges`.
  static size_t GetBestMoveIndex(const Node<Self>& node, const Params& params);
  // The PV and bestmove move (`node` has edges): most visits, then best Q,
  // then PreferOnTie. With StickyEndgames, a proven win comes first (shortest
  // first) and a proven loss last (longest first).
  static Move GetBestMove(const Node<Self>& node, const Params& params) {
    return node.edges[GetBestMoveIndex(node, params)].move;
  }
  // Top two contending edge visit counts for smart pruning; excludes proven
  // losses when StickyEndgames is enabled and the node is not decided.
  static std::pair<uint64_t, uint64_t> GetTopEdgeVisits(const Node<Self>& node,
                                                        const Params& params);
  // Fills the score and WDL of `info` if the node has visits; with
  // StickyEndgames, a proven win or loss as a mate score instead.
  static void FillThinkingInfo(const Node<Self>& node, const Params& params,
                               ThinkingInfo& info);

 protected:
  // Adds a leaf visit directly to `node` (no outgoing edge). A terminal node
  // takes the leaf's bounds; a non-terminal node keeps the bounds from its
  // edges.
  static void BackupLeafNode(Node<Self>& node, const BackupValue& backup) {
    node.stats.Add(backup.value);
    if (node.edges.empty()) node.stats.bounds = backup.bounds;
  }

  // Updates `edge`'s bounds and, if they changed, recomputes `node`'s bounds
  // from its edges.
  static void UpdateEdgeBounds(Node<Self>& node, TriedEdge<Self>& edge,
                               const GameResultBounds& bounds) {
    assert(!node.edges.empty());
    if (edge.stats.bounds != bounds) {
      edge.stats.bounds = bounds;
      node.stats.bounds = ComputeBoundsFromEdges(node);
    }
  }

 private:
  // The node's bounds from its edges' bounds, which are in the node's frame.
  // An untried edge is unknown.
  static GameResultBounds ComputeBoundsFromEdges(const Node<Self>& node);
};

template <typename Self>
size_t PuctPolicy<Self>::PickEdgeToVisit(const Node<Self>& node,
                                         const Params& params,
                                         uint64_t remaining_playouts) {
  assert(!node.edges.empty());
  const NodeStats& stats = node.stats;

  const auto is_proven_loss = [&](const TriedEdge<Self>& tried) {
    return params.sticky_endgames && tried.stats.bounds.Proven() &&
           tried.stats.bounds.lower == -1;
  };

  // Started visits (completed plus in flight) count in the parent's totals,
  // sqrt(N) and the FPU visited policy, as well as in the edge's own U.
  // Proven losses contribute zero policy so they neither depress FPU nor
  // receive exploration visits (matching dag_classic's SetP(0)).
  uint64_t children_visits_started = 0;
  float visited_policy = 0.0f;
  for (size_t i = 0; i < node.tried.size(); ++i) {
    const uint32_t n = node.tried[i].VisitsStarted();
    children_visits_started += n;
    if (n > 0 && !is_proven_loss(node.tried[i])) {
      visited_policy += node.edges[i].prior;
    }
  }

  const float cpuct =
      params.cpuct +
      params.cpuct_factor *
          std::log((stats.visits + params.cpuct_base) / params.cpuct_base);
  const float puct_mult =
      cpuct * std::sqrt(static_cast<float>(
                  std::max<uint64_t>(1, children_visits_started)));
  const float fpu =
      params.fpu_strategy == FpuStrategy::kAbsolute
          ? params.fpu_value
          : stats.Q() - params.fpu_value * std::sqrt(visited_policy);
  const bool use_m = params.moves_left.ActiveAt(stats.Q());

  // With StickyEndgames, a proven edge scores its exact value without a
  // moves-left term, and an unproven one stays within its bounds.
  const auto utility = [&](const TriedEdge<Self>& tried) -> float {
    if (tried.stats.visits == 0) return fpu;
    const GameResultBounds& bounds = tried.stats.bounds;
    if (params.sticky_endgames && bounds.Proven()) return bounds.lower;
    const float q =
        params.sticky_endgames
            ? std::clamp<float>(tried.stats.Q(), bounds.lower, bounds.upper)
            : tried.stats.Q();
    // The edge's M is one ply longer than the child's.
    return use_m ? q + params.moves_left.Utility(tried.stats.M() - 1.0f,
                                                 stats.M(), q)
                 : q;
  };

  // Untried edges get neither bounds nor a moves-left term, so they share one
  // score apart from the prior.
  const auto score = [&](size_t i) {
    const float prior = node.edges[i].prior;
    if (i >= node.tried.size()) return fpu + puct_mult * prior;
    const auto& tried = node.tried[i];
    const float effective_prior = is_proven_loss(tried) ? 0.0f : prior;
    return utility(tried) +
           puct_mult * effective_prior / (1.0f + tried.VisitsStarted());
  };

  // Per-edge root smart pruning: skip edges that cannot catch the current best
  // move within `remaining_playouts` (matching classic).
  uint64_t min_visits = 0;
  if (remaining_playouts < std::numeric_limits<uint64_t>::max() &&
      !node.tried.empty()) {
    const size_t best_index = GetBestMoveIndex(node, params);
    const uint64_t best_visits = best_index < node.tried.size()
                                     ? node.tried[best_index].stats.visits
                                     : 0;
    if (best_visits > remaining_playouts) {
      min_visits = best_visits - remaining_playouts;
    }
  }

  const auto pick_best = [&](size_t count) {
    size_t best = node.edges.size();
    bool is_best_non_loss = false;
    float best_score = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < count; ++i) {
      if (min_visits > 0 &&
          (i >= node.tried.size() || node.tried[i].stats.visits < min_visits)) {
        continue;
      }
      const bool is_non_loss =
          i >= node.tried.size() || !is_proven_loss(node.tried[i]);
      if (is_best_non_loss && !is_non_loss) continue;
      // Non-losing edges strictly outrank proven losses even when reduction FPU
      // dips below -1; ties keep the lower index, which PreferOnTie prefers.
      if (const float s = score(i); best == node.edges.size() ||
                                    (is_non_loss && !is_best_non_loss) ||
                                    s > best_score) {
        best = i;
        is_best_non_loss = is_non_loss;
        best_score = s;
      }
    }
    assert(best < node.edges.size());
    return best;
  };

  // Untried edges share the FPU (and 0 visits for pruning) and are sorted by
  // PreferOnTie, so the first one beats or ties all later ones and wins the
  // tie.
  const size_t best =
      pick_best(std::min(node.tried.size() + 1, node.edges.size()));
  assert(pick_best(node.edges.size()) == best);
  return best;
}

template <typename Self>
void PuctPolicy<Self>::PickEdgesForBatch(
    Node<Self>& node, const Params& params, int visits_to_distribute,
    int& max_limit_io, uint64_t remaining_playouts,
    std::vector<BatchEdgePick>& picks_out) {
  constexpr size_t kMaxEdges = 256;
  const size_t edge_count = node.edges.size();
  assert(edge_count > 0 && edge_count <= kMaxEdges);
  assert(visits_to_distribute > 0);
  picks_out.clear();

  const NodeStats& stats = node.stats;

  const auto is_proven_loss = [&](const TriedEdge<Self>& tried) {
    return params.sticky_endgames && tried.stats.bounds.Proven() &&
           tried.stats.bounds.lower == -1;
  };

  // Match dag_classic: use completed visits only for `puct_mult` and
  // `visited_policy`, and exclude proven losses from `visited_policy` and
  // exploration prior (SetP(0)).
  uint64_t completed_children_visits = 0;
  float visited_policy = 0.0f;
  for (size_t i = 0; i < node.tried.size(); ++i) {
    const uint32_t visits = node.tried[i].stats.visits;
    if (visits > 0) {
      completed_children_visits += visits;
      if (!is_proven_loss(node.tried[i])) {
        visited_policy += static_cast<float>(node.edges[i].prior);
      }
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

  const auto edge_utility = [&](const TriedEdge<Self>& tried) -> float {
    if (tried.stats.visits == 0) return fpu;
    const GameResultBounds& bounds = tried.stats.bounds;
    if (params.sticky_endgames && bounds.Proven()) return bounds.lower;
    const float q =
        params.sticky_endgames
            ? std::clamp<float>(tried.stats.Q(), bounds.lower, bounds.upper)
            : tried.stats.Q();
    return is_moves_left_active
               ? q + params.moves_left.Utility(tried.stats.M() - 1.0f,
                                               stats.M(), q)
               : q;
  };

  // Per-edge root smart pruning: skip edges that cannot catch the current best
  // move within `remaining_playouts`. Always keep `protected_best_index`.
  uint64_t min_visits_required = 0;
  size_t protected_best_index = edge_count;
  if (remaining_playouts < std::numeric_limits<uint64_t>::max() &&
      !node.tried.empty()) {
    protected_best_index = GetBestMoveIndex(node, params);
    const uint64_t best_visits =
        protected_best_index < node.tried.size()
            ? node.tried[protected_best_index].stats.visits
            : 0;
    if (best_visits > remaining_playouts) {
      min_visits_required = best_visits - remaining_playouts;
    }
  }

  std::array<float, kMaxEdges> edge_util;
  std::array<float, kMaxEdges> edge_score;
  std::array<float, kMaxEdges> edge_effective_prior;
  std::array<bool, kMaxEdges> edge_is_non_loss;
  std::array<uint32_t, kMaxEdges> edge_n_started;
  std::array<int, kMaxEdges> picked_visits;
  std::array<bool, kMaxEdges> picked_is_stop;
  std::array<bool, kMaxEdges> picked_is_visit_child;
  std::array<std::optional<EdgeStats>, kMaxEdges> picked_edge_stats;

  // Snapshot original tried size before reserving new edges; edges beyond this
  // index start with visits == 0 and util == fpu in descending prior order.
  const size_t initial_tried_count = node.tried.size();
  const size_t scan_limit =
      min_visits_required > 0 ? initial_tried_count : edge_count;

  int cache_filled_index = -1;
  int highest_picked_index = -1;
  const int parent_max_limit = max_limit_io;
  const int initial_limit = visits_to_distribute;
  int cur_limit = visits_to_distribute;

  const auto is_better_candidate = [](bool cand_non_loss, float cand_score,
                                      bool cur_non_loss, float cur_score) {
    if (cand_non_loss != cur_non_loss) return cand_non_loss;
    return cand_score > cur_score;
  };

  while (cur_limit > 0) {
    float best_score = -std::numeric_limits<float>::infinity();
    bool is_best_non_loss = false;
    size_t best_index = edge_count;
    float best_without_u = -std::numeric_limits<float>::infinity();
    float second_best_score = -std::numeric_limits<float>::infinity();
    bool is_second_best_non_loss = false;
    size_t second_best_index = edge_count;
    int untried_zero_seen_count = 0;

    for (size_t i = 0; i < scan_limit; ++i) {
      if (static_cast<int>(i) > cache_filled_index) {
        const float prior = static_cast<float>(node.edges[i].prior);
        if (i < initial_tried_count) {
          const auto& tried = node.tried[i];
          const bool is_loss = is_proven_loss(tried);
          edge_is_non_loss[i] = !is_loss;
          edge_effective_prior[i] = is_loss ? 0.0f : prior;
          edge_util[i] = edge_utility(tried);
          edge_n_started[i] = tried.VisitsStarted();
        } else {
          edge_is_non_loss[i] = true;
          edge_effective_prior[i] = prior;
          edge_util[i] = fpu;
          edge_n_started[i] = 0;
        }
        edge_score[i] =
            edge_util[i] +
            puct_mult * edge_effective_prior[i] /
                (1.0f + static_cast<float>(edge_n_started[i]));
        picked_visits[i] = 0;
        picked_is_stop[i] = false;
        picked_is_visit_child[i] = false;
        picked_edge_stats[i].reset();
        cache_filled_index = static_cast<int>(i);
      }

      if (min_visits_required > 0 && i != protected_best_index &&
          node.tried[i].stats.visits < min_visits_required) {
        continue;
      }

      const bool is_non_loss = edge_is_non_loss[i];
      const float score = edge_score[i];
      if (best_index == edge_count ||
          is_better_candidate(is_non_loss, score, is_best_non_loss,
                              best_score)) {
        second_best_score = best_score;
        is_second_best_non_loss = is_best_non_loss;
        second_best_index = best_index;
        best_score = score;
        is_best_non_loss = is_non_loss;
        best_index = i;
        best_without_u = edge_util[i];
      } else if (second_best_index == edge_count ||
                 is_better_candidate(is_non_loss, score,
                                     is_second_best_non_loss,
                                     second_best_score)) {
        second_best_score = score;
        is_second_best_non_loss = is_non_loss;
        second_best_index = i;
      }

      // Untried edges share `fpu` and are sorted by PreferOnTie; once we have
      // seen two unstarted untried edges, no later edge can beat second_best.
      if (i >= initial_tried_count && edge_n_started[i] == 0) {
        if (++untried_zero_seen_count >= 2) break;
      }
    }
    assert(best_index < edge_count);

    int new_visits = cur_limit;
    if (second_best_index < edge_count &&
        is_best_non_loss == is_second_best_non_loss) {
      int estimated_visits_to_change_best = std::numeric_limits<int>::max();
      if (best_without_u < second_best_score) {
        const float n1 = static_cast<float>(edge_n_started[best_index]) + 1.0f;
        const float prior = edge_effective_prior[best_index];
        const float raw =
            prior * puct_mult / (second_best_score - best_without_u) - n1 +
            1.0f;
        estimated_visits_to_change_best =
            static_cast<int>(std::max(1.0f, std::min(raw, 1.0e9f)));
      }
      max_limit_io = std::min(max_limit_io, estimated_visits_to_change_best);
      new_visits = std::min(cur_limit, estimated_visits_to_change_best);
    }

    const bool is_already_picked = picked_visits[best_index] > 0;
    picked_visits[best_index] += new_visits;
    cur_limit -= new_visits;
    if (static_cast<int>(best_index) > highest_picked_index) {
      highest_picked_index = static_cast<int>(best_index);
    }

    if (is_already_picked) {
      if (picked_is_stop[best_index]) {
        // Collision on an unvisited edge we already claimed in this loop:
        // absorb all remaining visits rather than spraying weak siblings.
        picked_visits[best_index] += cur_limit;
        cur_limit = 0;
        continue;
      }
      assert(best_index < node.tried.size());
      node.tried[best_index].in_flight += static_cast<uint32_t>(new_visits);
      node.in_flight += static_cast<uint32_t>(new_visits);
      edge_n_started[best_index] += static_cast<uint32_t>(new_visits);
      edge_score[best_index] =
          edge_util[best_index] +
          puct_mult * edge_effective_prior[best_index] /
              (1.0f + static_cast<float>(edge_n_started[best_index]));
      continue;
    }

    if (best_index >= node.tried.size()) {
      node.tried.resize(best_index + 1);
    }
    auto& tried = node.tried[best_index];
    if (tried.stats.visits > 0) {
      if (tried.in_flight == 0) {
        picked_edge_stats[best_index] = tried.stats;
      }
      tried.in_flight += static_cast<uint32_t>(new_visits);
      node.in_flight += static_cast<uint32_t>(new_visits);
      edge_n_started[best_index] += static_cast<uint32_t>(new_visits);
      edge_score[best_index] =
          edge_util[best_index] +
          puct_mult * edge_effective_prior[best_index] /
              (1.0f + static_cast<float>(edge_n_started[best_index]));
    } else if (tried.in_flight == 0) {
      // Unvisited edge, not yet in flight: reserve exactly 1 for the leaf;
      // remaining `new_visits - 1` convert into a collision on ancestors.
      picked_edge_stats[best_index] = tried.stats;
      tried.in_flight = 1;
      node.in_flight += 1;
      edge_n_started[best_index] += 1;
      picked_is_visit_child[best_index] = true;
      picked_is_stop[best_index] = true;
      edge_score[best_index] =
          edge_util[best_index] +
          puct_mult * edge_effective_prior[best_index] /
              (1.0f + static_cast<float>(edge_n_started[best_index]));
    } else {
      // Unvisited edge already in flight: absorb all remaining visits as a
      // collision without adding in_flight to this edge.
      picked_visits[best_index] += cur_limit;
      picked_is_stop[best_index] = true;
      picked_is_visit_child[best_index] = false;
      cur_limit = 0;
      if (picked_visits[best_index] == initial_limit) {
        max_limit_io = parent_max_limit;
      }
    }
  }

  for (int i = 0; i <= highest_picked_index; ++i) {
    if (picked_visits[i] > 0) {
      picks_out.push_back(BatchEdgePick{
          .edge_index = static_cast<uint16_t>(i),
          .move = node.edges[i].move,
          .visit_count = picked_visits[i],
          .is_stop_picking = picked_is_stop[i],
          .is_visit_child = picked_is_visit_child[i],
          .incoming_edge_stats = picked_edge_stats[i],
      });
    }
  }
  absl::c_sort(picks_out, [](const BatchEdgePick& a, const BatchEdgePick& b) {
    if (a.visit_count != b.visit_count) return a.visit_count > b.visit_count;
    return a.edge_index < b.edge_index;
  });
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
  assert(!node.edges.empty());
  const bool is_node_unable_to_win =
      params.sticky_endgames && node.stats.bounds.upper <= 0;
  const auto rank = [&](const LegalEdge& edge) {
    const size_t i = static_cast<size_t>(&edge - node.edges.data());
    const EdgeStats s = i < node.tried.size() && node.tried[i].stats.visits > 0
                            ? node.tried[i].stats
                            : EdgeStats{};
    int outcome = 0;
    int plies_rank = 0;
    if (params.sticky_endgames && s.bounds.Proven()) {
      if (s.bounds.lower == 1) {
        outcome = 2;
        plies_rank = -static_cast<int>(s.bounds.plies);
      } else if (s.bounds.lower == -1) {
        outcome = -1;
        plies_rank = static_cast<int>(s.bounds.plies);
      } else if (is_node_unable_to_win) {
        outcome = 1;
      }
    }
    return std::tuple(outcome, plies_rank, s.visits, s.Q());
  };
  // Untried edges share empty stats and are sorted by PreferOnTie, so the first
  // one ties all later ones and wins the tie.
  const std::span candidates(
      node.edges.data(), std::min(node.tried.size() + 1, node.edges.size()));
  return static_cast<size_t>(
      absl::c_max_element(candidates,
                          [&](const LegalEdge& a, const LegalEdge& b) {
                            return rank(a) < rank(b);
                          }) -
      candidates.begin());
}

template <typename Self>
std::pair<uint64_t, uint64_t> PuctPolicy<Self>::GetTopEdgeVisits(
    const Node<Self>& node, const Params& params) {
  const bool exclude_proven_losses =
      params.sticky_endgames && !node.stats.bounds.Proven();
  uint64_t best_visits = 0;
  uint64_t second_visits = 0;
  for (const auto& tried : node.tried) {
    if (exclude_proven_losses && tried.stats.bounds.Proven() &&
        tried.stats.bounds.lower == -1) {
      continue;
    }
    const uint64_t visits = tried.stats.visits;
    if (visits > best_visits) {
      second_visits = std::exchange(best_visits, visits);
    } else {
      second_visits = std::max(second_visits, visits);
    }
  }
  return {best_visits, second_visits};
}

template <typename Self>
void PuctPolicy<Self>::FillThinkingInfo(const Node<Self>& node,
                                        const Params& params,
                                        ThinkingInfo& info) {
  const NodeStats& stats = node.stats;
  if (!stats.visits) return;
  const GameResultBounds& bounds = stats.bounds;
  const bool is_proven = params.sticky_endgames && bounds.Proven();
  const float q = is_proven ? static_cast<float>(bounds.lower) : stats.Q();
  const float d = is_proven ? (bounds.lower == 0 ? 1.0f : 0.0f) : stats.D();
  info.score = CentipawnsFromQ(q);
  info.wdl = WdlFromValue(q, d);
  // A terminal root (0 plies) has no move to show a mate for.
  if (is_proven && bounds.lower != 0 && bounds.plies > 0) {
    // UCI counts mates in moves, negative when the side to move is mated.
    info.mate =
        bounds.lower == 1 ? (bounds.plies + 1) / 2 : -(bounds.plies / 2);
    info.score.reset();
  }
}

template <typename Self>
GameResultBounds PuctPolicy<Self>::ComputeBoundsFromEdges(
    const Node<Self>& node) {
  GameResultBounds bounds{.lower = -1,
                          .upper = static_cast<int8_t>(
                              node.tried.size() < node.edges.size() ? 1 : -1)};
  for (const auto& tried : node.tried) {
    bounds.lower = std::max(bounds.lower, tried.stats.bounds.lower);
    bounds.upper = std::max(bounds.upper, tried.stats.bounds.upper);
  }
  if (bounds.lower == 1) {
    // A win takes the shortest winning edge.
    bounds.plies = 255;
    for (const auto& tried : node.tried) {
      if (tried.stats.bounds.lower == 1) {
        bounds.plies = std::min(bounds.plies, tried.stats.bounds.plies);
      }
    }
  } else if (bounds.upper == -1) {
    // A loss takes the longest one.
    for (const auto& tried : node.tried) {
      bounds.plies = std::max(bounds.plies, tried.stats.bounds.plies);
    }
  }
  return bounds;
}

}  // namespace lczero::lc5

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
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <tuple>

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
  bool sticky_endgames = false;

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
    VisitValue value;
    GameResultBounds bounds = {};
  };

  // Seeds a newly materialized node's statistics and bounds from `eval`.
  static void InitNodeStats(Node<Self>& node, const NodeEval& eval) {
    node.stats.Add(eval.leaf);
    if (IsExact(eval.terminal)) {
      node.stats.bounds = GameResultBounds::Exact(eval.leaf.q, eval.leaf.m);
    }
  }

  // Starts backprop from a leaf; `exact` (non-repetition terminals, proven
  // nodes) sets proven bounds.
  static BackupValue MakeLeafBackup(const VisitValue& value, bool exact) {
    return {value, exact ? GameResultBounds::Exact(value.q, value.m)
                         : GameResultBounds{}};
  }
  // Sent to the parent during backprop when skipping a node update (an
  // in-search repetition leaf, or a leaf already counted at install).
  static BackupValue MakeSkipBackup(const BackupValue& backup) {
    return {backup.value.Parent(), backup.bounds.Parent()};
  }
  // Sent to the parent during backprop when a node is missing from the graph
  // (evicted before backup): forwards the flipped value without bounds.
  static BackupValue MakeStaleBackup(const BackupValue& backup) {
    return {backup.value.Parent(), GameResultBounds{}};
  }

  struct EdgePick {
    size_t edge_index = 0;
    int estimated_visits_to_change_best = std::numeric_limits<int>::max();
  };

  // The edge index to visit next and the estimated extra visits needed on it
  // before a sibling overtakes its PUCT score. `node` is materialized,
  // non-terminal, with edges. When `remaining_playouts` is finite (at the
  // root), edges that cannot catch the current best move's visit count are
  // skipped.
  static EdgePick PickEdgeWithChangeEstimate(
      const Node<Self>& node, const Params& params,
      uint64_t remaining_playouts = std::numeric_limits<uint64_t>::max());

  // Convenience wrapper returning only the selected edge index.
  static size_t PickEdgeToVisit(
      const Node<Self>& node, const Params& params,
      uint64_t remaining_playouts = std::numeric_limits<uint64_t>::max()) {
    return PickEdgeWithChangeEstimate(node, params, remaining_playouts)
        .edge_index;
  }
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
typename PuctPolicy<Self>::EdgePick
PuctPolicy<Self>::PickEdgeWithChangeEstimate(const Node<Self>& node,
                                             const Params& params,
                                             uint64_t remaining_playouts) {
  assert(!node.edges.empty());
  const NodeStats& stats = node.stats;

  // Completed visits only count in sqrt(N) and the FPU visited policy (matching
  // classic/dag_classic), so temporary ancestor collision virtual loss on one
  // edge does not inflate the exploration term or distort FPU for siblings.
  // Started visits (completed + in_flight) still enter each edge's U divider.
  // When `remaining_playouts` is finite (root smart pruning), also track the
  // best tried move in the same single pass to avoid a second scan.
  const bool is_root_pruning_enabled =
      remaining_playouts < std::numeric_limits<uint64_t>::max() &&
      !node.tried.empty();
  uint64_t completed_children_visits = 0;
  float visited_policy = 0.0f;
  size_t best_move_index = 0;
  auto best_move_rank = std::tuple(0, 0, uint32_t{0}, 0.0f);
  bool has_best_move_rank = false;
  for (size_t i = 0; i < node.tried.size(); ++i) {
    const auto& tried = node.tried[i];
    if (tried.stats.visits > 0) {
      completed_children_visits += tried.stats.visits;
      visited_policy += node.edges[i].prior;
    }
    if (is_root_pruning_enabled) {
      const EdgeStats s = tried.stats.visits > 0 ? tried.stats : EdgeStats{};
      const int outcome =
          params.sticky_endgames && s.bounds.Proven() ? s.bounds.lower : 0;
      const auto rank =
          std::tuple(outcome, -outcome * static_cast<int>(s.bounds.plies),
                     s.visits, s.Q());
      if (!has_best_move_rank || best_move_rank < rank) {
        best_move_rank = rank;
        best_move_index = i;
        has_best_move_rank = true;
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

  // Per-edge root smart pruning: skip edges that cannot catch the current best
  // move within `remaining_playouts` (matching classic).
  uint64_t min_visits = 0;
  if (is_root_pruning_enabled) {
    // If an untried edge would beat all tried edges (e.g. every tried edge is a
    // proven loss), best_visits is 0 so no edge is pruned.
    const bool untried_beats_best =
        node.tried.size() < node.edges.size() &&
        best_move_rank < std::tuple(0, 0, uint32_t{0}, 0.0f);
    const uint64_t best_visits =
        untried_beats_best ? 0 : node.tried[best_move_index].stats.visits;
    if (best_visits > remaining_playouts) {
      min_visits = best_visits - remaining_playouts;
    }
  }

  const auto pick_best = [&](size_t count) {
    size_t best_index = node.edges.size();
    float best_score = -std::numeric_limits<float>::infinity();
    float best_without_u = -std::numeric_limits<float>::infinity();
    uint32_t best_visits_started = 0;
    float best_prior = 0.0f;
    float second_best_score = -std::numeric_limits<float>::infinity();
    bool has_second_best = false;

    for (size_t i = 0; i < count; ++i) {
      if (min_visits > 0 &&
          (i >= node.tried.size() || node.tried[i].stats.visits < min_visits)) {
        continue;
      }
      const float prior = node.edges[i].prior;
      const bool is_tried = i < node.tried.size();
      const float util = is_tried ? utility(node.tried[i]) : fpu;
      const uint32_t visits_started =
          is_tried ? node.tried[i].VisitsStarted() : 0;
      const float s = util + puct_mult * prior / (1.0f + visits_started);
      // Ties keep the lower index, which PreferOnTie prefers.
      if (best_index == node.edges.size() || s > best_score) {
        if (best_index != node.edges.size()) {
          second_best_score = best_score;
          has_second_best = true;
        }
        best_index = i;
        best_score = s;
        best_without_u = util;
        best_visits_started = visits_started;
        best_prior = prior;
      } else if (!has_second_best || s > second_best_score) {
        second_best_score = s;
        has_second_best = true;
      }
    }
    assert(best_index < node.edges.size());

    int estimated_visits_to_change_best = std::numeric_limits<int>::max();
    if (has_second_best && best_without_u < second_best_score) {
      const float n1 = static_cast<float>(best_visits_started) + 1.0f;
      const float raw =
          best_prior * puct_mult / (second_best_score - best_without_u) - n1 +
          1.0f;
      estimated_visits_to_change_best =
          static_cast<int>(std::clamp(raw, 1.0f, 1e9f));
    }
    return EdgePick{
        .edge_index = best_index,
        .estimated_visits_to_change_best = estimated_visits_to_change_best};
  };

  // Untried edges share the FPU (and 0 visits for pruning) and are sorted by
  // PreferOnTie, so inspecting up to two untried edges suffices to find both
  // the best and the second-best scores accurately.
  const EdgePick pick =
      pick_best(std::min(node.tried.size() + 2, node.edges.size()));
  assert(pick_best(node.edges.size()).edge_index == pick.edge_index);
  return pick;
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
  const auto rank = [&](const LegalEdge& edge) {
    const size_t i = static_cast<size_t>(&edge - node.edges.data());
    const EdgeStats s = i < node.tried.size() && node.tried[i].stats.visits > 0
                            ? node.tried[i].stats
                            : EdgeStats{};
    const int outcome =
        params.sticky_endgames && s.bounds.Proven() ? s.bounds.lower : 0;
    return std::tuple(outcome, -outcome * s.bounds.plies, s.visits, s.Q());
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
void PuctPolicy<Self>::FillThinkingInfo(const Node<Self>& node,
                                        const Params& params,
                                        ThinkingInfo& info) {
  const NodeStats& stats = node.stats;
  if (!stats.visits) return;
  info.score = CentipawnsFromQ(stats.Q());
  info.wdl = WdlFromValue(stats.Q(), stats.D());
  const GameResultBounds& bounds = stats.bounds;
  // A terminal root (0 plies) has no move to show a mate for.
  if (params.sticky_endgames && bounds.Proven() && bounds.lower != 0 &&
      bounds.plies > 0) {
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

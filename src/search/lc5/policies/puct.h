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
#include <utility>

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
  struct TerminalAdjustment {
    VisitValue delta{};
    uint32_t visits = 0;
    TerminalAdjustment Parent() const {
      return {{-delta.q, delta.d, delta.m}, visits};
    }
  };
  struct BackupValue {
    VisitValue value;
    GameResultBounds bounds = {};
    TerminalAdjustment adjustment = {};
    // True for path-dependent outcomes (in-search 2-fold repetitions, stale
    // evicted leaves) that must not overwrite shared DAG parent statistics.
    bool path_dependent = false;
    // Non-zero when forwarded from a materialized child node (used by PuctDag
    // to detect eviction + re-materialization).
    uint32_t child_visits = 0;
  };

  // Exact value corresponding to proven `bounds`.
  static VisitValue ProvenValue(const GameResultBounds& bounds) {
    assert(bounds.Proven());
    return {.q = static_cast<float>(bounds.lower),
            .d = bounds.lower == 0 ? 1.0f : 0.0f,
            .m = static_cast<float>(bounds.plies)};
  }

  // Seeds a newly materialized node's statistics and bounds from `eval`.
  static void InitNodeStats(Node<Self>& node, const NodeEval& eval) {
    node.stats.Add(eval.leaf);
    if (IsExact(eval.terminal)) {
      node.stats.bounds = GameResultBounds::Exact(eval.leaf.q, eval.leaf.m);
    }
  }

  // Starts backprop from a leaf; `exact` (non-repetition terminals, proven
  // nodes) sets proven bounds.
  static BackupValue MakeLeafBackup(const VisitValue& value, bool exact,
                                    bool path_dependent = false) {
    return {.value = value,
            .bounds = exact ? GameResultBounds::Exact(value.q, value.m)
                            : GameResultBounds{},
            .path_dependent = path_dependent};
  }
  // Sent to the parent during backprop when skipping a node update (an
  // in-search repetition leaf, or a leaf already counted at install).
  static BackupValue MakeSkipBackup(const BackupValue& backup) {
    return {.value = backup.value.Parent(),
            .bounds = backup.bounds.Parent(),
            .adjustment = backup.adjustment.Parent(),
            .path_dependent = backup.path_dependent};
  }
  // Sent to the parent during backprop when a node is missing from the graph
  // (evicted before backup): forwards the flipped value without bounds.
  static BackupValue MakeStaleBackup(const BackupValue& backup) {
    return {.value = backup.value.Parent(),
            .bounds = GameResultBounds{},
            .path_dependent = true};
  }

  // The edge index to visit next; `node` is materialized, non-terminal, with
  // edges. When `remaining_playouts` is finite (at the root), edges that cannot
  // catch the current best move's visit count are skipped.
  static size_t PickEdgeToVisit(
      const Node<Self>& node, const Params& params,
      uint64_t remaining_playouts = std::numeric_limits<uint64_t>::max());
  // The exact value of a proven node, which a visit backs up instead of
  // descending; nullopt if the node is not proven or StickyEndgames is off.
  static std::optional<VisitValue> GetProvenNodeValue(const Node<Self>& node,
                                                      const Params& params);
  // Optional DAG divergence short-circuit: returns a parent-frame backup if
  // `node` has diverged from the parent's cached `incoming_edge_stats`.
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
  static std::pair<uint64_t, uint64_t> GetTopEdgeVisits(
      const Node<Self>& node, const Params& params);
  // True when a lower-visit visited edge has strictly higher utility (Q + M)
  // than the most-visited edge (matching classic's kNeedMoreTime guard).
  static bool IsBestEdgeBeingOvertaken(const Node<Self>& node,
                                       const Params& params);
  // Fills the score and WDL of `info` if the node has visits (using the best
  // visited child's Q/D when available); with StickyEndgames, a proven win or
  // loss as a mate score instead.
  static void FillThinkingInfo(const Node<Self>& node, const Params& params,
                               ThinkingInfo& info);

 protected:
  // Adds a leaf visit directly to `node` (no outgoing edge). A terminal node
  // takes the leaf's bounds; a non-terminal node keeps the bounds from its
  // edges. Proven nodes keep their exact proven value.
  static void BackupLeafNode(Node<Self>& node, const BackupValue& backup) {
    if (node.edges.empty()) node.stats.bounds = backup.bounds;
    if (node.stats.bounds.Proven()) {
      ++node.stats.visits;
      node.stats.SetExact(ProvenValue(node.stats.bounds));
    } else {
      node.stats.Add(backup.value);
    }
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

  // Match classic/dag_classic: parent sqrt(N) and FPU visited_policy use
  // completed visits only (not in-flight visits), and proven losses contribute
  // zero prior so they neither depress FPU nor waste exploration visits.
  uint64_t children_visits_completed = 0;
  float visited_policy = 0.0f;
  for (size_t i = 0; i < node.tried.size(); ++i) {
    const uint32_t n = node.tried[i].stats.visits;
    children_visits_completed += n;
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
                  std::max<uint64_t>(1, children_visits_completed)));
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
    const float exploration =
        is_proven_loss(tried)
            ? 0.0f
            : puct_mult * prior / (1.0f + tried.VisitsStarted());
    return utility(tried) + exploration;
  };

  // Per-edge root smart pruning: skip edges that cannot catch the current best
  // move within `remaining_playouts`, unless a lower-visit edge has strictly
  // higher utility (overtaking the current best move). Always keep the current
  // best move.
  const bool prune_unwinnable =
      remaining_playouts < std::numeric_limits<uint64_t>::max() &&
      !node.tried.empty() && !IsBestEdgeBeingOvertaken(node, params);
  const size_t current_best_index =
      prune_unwinnable ? GetBestMoveIndex(node, params) : 0;
  const uint64_t current_best_visits =
      prune_unwinnable && current_best_index < node.tried.size()
          ? node.tried[current_best_index].stats.visits
          : 0;
  const auto is_pruned = [&](size_t i) {
    if (!prune_unwinnable || i == current_best_index) return false;
    const uint64_t edge_visits =
        i < node.tried.size() ? node.tried[i].stats.visits : 0;
    return current_best_visits > edge_visits &&
           remaining_playouts < current_best_visits - edge_visits;
  };

  const auto pick_best = [&](size_t count) {
    size_t best = node.edges.size();
    float best_score = -std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < count; ++i) {
      if (is_pruned(i)) continue;
      // Ties keep the lower index, which PreferOnTie prefers.
      if (const float s = score(i);
          best == node.edges.size() || s > best_score) {
        best = i;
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
std::optional<VisitValue> PuctPolicy<Self>::GetProvenNodeValue(
    const Node<Self>& node, const Params& params) {
  const GameResultBounds& bounds = node.stats.bounds;
  if (!params.sticky_endgames || !bounds.Proven()) return std::nullopt;
  return ProvenValue(bounds);
}

template <typename Self>
size_t PuctPolicy<Self>::GetBestMoveIndex(const Node<Self>& node,
                                          const Params& params) {
  assert(!node.edges.empty());
  const auto rank = [&](const LegalEdge& edge) {
    const size_t i = &edge - node.edges.data();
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
std::pair<uint64_t, uint64_t> PuctPolicy<Self>::GetTopEdgeVisits(
    const Node<Self>& node, const Params& params) {
  if (node.tried.empty()) return {0, 0};
  if (params.sticky_endgames && node.stats.bounds.Proven()) {
    const size_t best_index = GetBestMoveIndex(node, params);
    const uint64_t best_visits =
        best_index < node.tried.size() ? node.tried[best_index].stats.visits : 0;
    return {best_visits, 0};
  }
  uint64_t best_visits = 0;
  uint64_t second_visits = 0;
  for (const auto& tried : node.tried) {
    if (params.sticky_endgames && tried.stats.bounds.Proven() &&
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
bool PuctPolicy<Self>::IsBestEdgeBeingOvertaken(const Node<Self>& node,
                                                const Params& params) {
  if (node.tried.empty() ||
      (params.sticky_endgames && node.stats.bounds.Proven())) {
    return false;
  }
  const bool use_m = params.moves_left.ActiveAt(node.stats.Q());
  uint32_t max_visits = 0;
  float max_utility = -std::numeric_limits<float>::infinity();
  bool max_visits_has_max_utility = true;
  for (const auto& tried : node.tried) {
    const uint32_t visits = tried.stats.visits;
    if (visits == 0) continue;
    const GameResultBounds& bounds = tried.stats.bounds;
    if (params.sticky_endgames && bounds.Proven() && bounds.lower == -1) {
      continue;
    }
    float edge_utility;
    if (params.sticky_endgames && bounds.Proven()) {
      edge_utility = static_cast<float>(bounds.lower);
    } else {
      const float q =
          params.sticky_endgames
              ? std::clamp<float>(tried.stats.Q(), bounds.lower, bounds.upper)
              : tried.stats.Q();
      edge_utility = use_m ? q + params.moves_left.Utility(
                                     tried.stats.M() - 1.0f, node.stats.M(), q)
                           : q;
    }
    if (visits > max_visits) {
      max_visits = visits;
      max_visits_has_max_utility = (edge_utility >= max_utility);
    } else if (visits == max_visits && edge_utility >= max_utility) {
      max_visits_has_max_utility = true;
    }
    if (edge_utility > max_utility) {
      max_visits_has_max_utility = (visits == max_visits);
      max_utility = edge_utility;
    }
  }
  return max_visits > 0 && !max_visits_has_max_utility;
}

template <typename Self>
void PuctPolicy<Self>::FillThinkingInfo(const Node<Self>& node,
                                        const Params& params,
                                        ThinkingInfo& info) {
  const NodeStats& stats = node.stats;
  if (!stats.visits) return;
  float q = stats.Q();
  float d = stats.D();
  if (!node.edges.empty()) {
    const size_t best_index = GetBestMoveIndex(node, params);
    if (best_index < node.tried.size() &&
        node.tried[best_index].stats.visits > 0) {
      q = node.tried[best_index].stats.Q();
      d = node.tried[best_index].stats.D();
    }
  }
  info.score = CentipawnsFromQ(q);
  info.wdl = WdlFromValue(q, d);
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

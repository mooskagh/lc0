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
#include <absl/types/span.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

#include "chess/position.h"
#include "search/lc5/graph/key.h"
#include "search/lc5/graph/node_eval.h"
#include "search/lc5/graph/prior.h"
#include "search/lc5/visit.h"

namespace lczero::lc5 {

// Parameters controlling a single GatherBatch pass (matching dag_classic's
// collision scaling and out-of-order evaluation budget).
struct BatchGatherConfig {
  size_t target_batch_size = 1;
  // Maximum inline out-of-order completions per batch (clamped to >= 1 so
  // terminal, proven, and cached subtrees cannot stall).
  size_t max_out_of_order_count = 1;
  // Remaining total visit budget (NN leaves + OOO completions) allowed for this
  // batch.
  uint64_t visit_budget_remaining = std::numeric_limits<uint64_t>::max();
  // Remaining playouts estimate (from time manager / node limit) used by
  // CalculateCollisionsLeft and root edge pruning.
  uint64_t remaining_playouts = std::numeric_limits<uint64_t>::max();

  int max_collision_visits = 80000;
  int max_collision_visits_scaling_start = 28;
  int max_collision_visits_scaling_end = 145000;
  float max_collision_visits_scaling_power = 1.25f;
};

// Summary counters returned by SearchAlgorithm::GatherBatch.
struct BatchGatherStats {
  size_t out_of_order_completed_count = 0;
  size_t collision_events_count = 0;
  size_t collision_visits_count = 0;
};

// Unmaterialized non-terminal leaf handed from SearchAlgorithm::GatherBatch to
// LeafSink::SubmitLeaf. Views (`path`, `history`) are valid only for the
// duration of the SubmitLeaf call.
struct PendingLeaf {
  NodeKey key{};
  absl::Span<const PathStep> path{};
  const PositionHistory* history = nullptr;
  bool is_root = false;
  // Path depth (`path.size()`) of the first in-search two-fold repetition
  // encountered along `path`.
  std::optional<size_t> first_two_fold_step_index{};
  int two_fold_cycle_plies = 0;
};

enum class LeafSubmitResult : uint8_t {
  kQueued,    // Enqueued for async NN evaluation (now in flight).
  kCacheHit,  // Resolved immediately from cache (`eval` populated).
  kStopped,   // Caller is stopping; leaf was not enqueued.
};

// Session-owned boundary called by SearchAlgorithm::GatherBatch to coordinate
// early stopping, cross-batch in-flight keys, and leaf evaluation/batching
// without exposing Backend or EvalWorkerPool to SearchAlgorithm.
class LeafSink {
 public:
  virtual ~LeafSink() = default;

  // Checked between DFS rounds (e.g. session stopping, or eval workers idle
  // with leaves already queued).
  virtual bool ShouldStopGathering() const { return false; }

  // True if `key` already has an NN evaluation in flight in this or an
  // overlapping batch.
  virtual bool IsInFlight(NodeKey /*key*/) const { return false; }

  // Submits a non-terminal unmaterialized leaf (`eval.moves` populated).
  // - kQueued: sink took ownership of `eval` and enqueued the leaf.
  // - kCacheHit: sink populated `eval.leaf` and `eval.priors` immediately.
  // - kStopped: caller is stopping; leaf was not queued.
  virtual LeafSubmitResult SubmitLeaf(const PendingLeaf& leaf,
                                      NodeEval& eval) = 0;
};

// Exact dag_classic power-law collision budget curve: 1 visit at or below
// `scaling_start`, ramping smoothly to `max_collision_visits` at `scaling_end`.
inline int CalculateCollisionsLeft(int64_t nodes,
                                   const BatchGatherConfig& config) {
  if (nodes >= config.max_collision_visits_scaling_end) {
    return std::max(1, config.max_collision_visits);
  }
  if (nodes <= config.max_collision_visits_scaling_start) {
    return 1;
  }
  const float span = static_cast<float>(
      config.max_collision_visits_scaling_end -
      config.max_collision_visits_scaling_start);
  const float ratio =
      std::pow(static_cast<float>(nodes -
                                  config.max_collision_visits_scaling_start) /
                   span,
               config.max_collision_visits_scaling_power);
  return std::max(
      1, static_cast<int>(std::round(
             1.0f + static_cast<float>(config.max_collision_visits - 1) *
                        ratio)));
}

// Returns a terminal evaluation, or a nonterminal one populated with legal
// moves. Draws by rule still have legal moves and are only short-circuited
// below the root, so the root always has moves to search and play.
inline NodeEval DetectTerminal(std::span<const Position> positions,
                               bool is_root) {
  NodeEval eval;
  const Position& position = positions.back();
  const ChessBoard& board = position.GetBoard();
  const auto legal = board.GenerateLegalMoves();
  if (legal.empty()) {
    eval.terminal = board.IsUnderCheck() ? TerminalKind::kCheckmate
                                         : TerminalKind::kStalemate;
  } else if (!is_root && !board.HasMatingMaterial()) {
    eval.terminal = TerminalKind::kInsufficientMaterial;
  } else if (!is_root && position.GetRule50Ply() >= 100) {
    eval.terminal = TerminalKind::kRule50;
  } else if (!is_root && position.GetRepetitions() >= 2) {
    eval.terminal = TerminalKind::kRepetition;
  } else {
    eval.moves.assign(legal.begin(), legal.end());
    return eval;
  }
  eval.leaf = TerminalValue(eval.terminal);
  return eval;
}

// Rounds priors to the precision the graph stores them in, then orders edges
// by descending prior, ties by move encoding.
inline void SortByPrior(NodeEval& eval) {
  std::vector<std::pair<float, Move>> edges;
  edges.reserve(eval.moves.size());
  for (size_t i = 0; i < eval.moves.size(); ++i) {
    edges.emplace_back(PackedPrior(eval.priors[i]), eval.moves[i]);
  }
  absl::c_sort(edges, [](const auto& a, const auto& b) {
    if (a.first != b.first) return a.first > b.first;
    return a.second.raw_data() < b.second.raw_data();
  });
  for (size_t i = 0; i < edges.size(); ++i) {
    std::tie(eval.priors[i], eval.moves[i]) = edges[i];
  }
}

}  // namespace lczero::lc5

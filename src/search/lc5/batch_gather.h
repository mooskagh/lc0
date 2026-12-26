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
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>
#include <tuple>
#include <utility>
#include <vector>

#include "chess/position.h"
#include "neural/backend.h"
#include "search/lc5/graph/key.h"
#include "search/lc5/graph/node_eval.h"
#include "search/lc5/graph/prior.h"
#include "search/lc5/visit.h"

namespace lczero::lc5 {

// Parameters controlling a single bundled BatchGatherer pass (matching
// dag_classic's collision scaling and out-of-order evaluation budget).
struct BatchGatherConfig {
  size_t target_batch_size = 1;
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

  // When true (eval_threads > 1), exit gather early once NN leaves > 0 and no
  // backend evaluation is currently active.
  bool is_early_exit_on_idle_eval = false;
  const std::atomic<size_t>* active_eval_batches_count = nullptr;
  const std::atomic<bool>* is_stopping = nullptr;
  // When true, missing leaves are returned as kPending so SearchSession can
  // batch-load them from NodeStore before DetectTerminal / NN evaluation.
  bool has_node_store = false;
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
  return static_cast<int>(
      std::round(1.0f + static_cast<float>(config.max_collision_visits - 1) *
                            ratio));
}

// One unmaterialized leaf gathered for NodeStore lookup or NN evaluation.
// Stores the last 8 positions inline (zero heap allocation per leaf); both
// NN encoding and terminal/cache checks only read at most the last 8 positions.
struct GatheredLeaf {
  static constexpr size_t kMaxRecentPositions = 8;

  enum class State : uint8_t {
    kPending,    // Needs NodeStore lookup or NN AddInput.
    kStoreHit,   // `record` loaded from NodeStore.
    kStoreMiss,  // Missed NodeStore; needs DetectTerminal / NN eval.
    kQueued,     // Added to BackendComputation; awaiting ComputeBlocking.
    kEvaluated,  // `eval` holds the completed NN evaluation.
  };

  NodeKey key{};
  std::vector<PathStep> path{};
  std::array<Position, kMaxRecentPositions> recent_positions{};
  uint8_t recent_positions_count = 0;
  bool is_root = false;
  // Path depth (`path.size()`) of the first in-search two-fold repetition
  // encountered along `path`, matching Visit's two-fold descent semantics.
  std::optional<size_t> first_two_fold_step_index{};
  int two_fold_cycle_plies = 0;
  NodeEval eval{};
  std::vector<uint8_t> record{};
  State state = State::kPending;

  std::span<const Position> recent_position_span() const {
    return std::span<const Position>(recent_positions.data(),
                                     recent_positions_count);
  }
};

// Whole batch produced by SearchAlgorithm::GatherBatch and executed directly
// by EvalWorkerPool (or StoreWorker when NodeStore is enabled).
// `leaves` is pre-reserved to `target_batch_size` before any `AddInput` so
// `EvalPosition` and `EvalResultPtr` references stay valid until `computation`
// is destroyed.
struct GatheredBatch {
  std::vector<GatheredLeaf> leaves{};
  std::unique_ptr<BackendComputation> computation{};
  size_t out_of_order_completed_count = 0;
  size_t collision_events_count = 0;
  size_t collision_visits_count = 0;
};

// Copies up to the last 8 positions of `history` into `out` and returns the
// number of positions copied.
inline uint8_t CopyRecentPositions(
    const PositionHistory& history,
    std::array<Position, GatheredLeaf::kMaxRecentPositions>& out) {
  const auto positions = history.GetPositions();
  const size_t count =
      std::min(positions.size(), GatheredLeaf::kMaxRecentPositions);
  const size_t start = positions.size() - count;
  for (size_t i = 0; i < count; ++i) {
    out[i] = positions[start + i];
  }
  return static_cast<uint8_t>(count);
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

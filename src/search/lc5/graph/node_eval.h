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

#include <cassert>
#include <cstdint>
#include <utility>
#include <vector>

#include "chess/position.h"
#include "chess/types.h"
#include "search/lc5/graph/value.h"

namespace lczero::lc5 {

enum class TerminalKind : uint8_t {
  kNonTerminal,
  kCheckmate,
  kStalemate,
  kRule50,
  kRepetition,
  kInsufficientMaterial,
};

// Value of a terminal position for its side to move.
inline VisitValue TerminalValue(TerminalKind terminal) {
  assert(terminal != TerminalKind::kNonTerminal);
  return terminal == TerminalKind::kCheckmate
             ? VisitValue{.q = -1.0f, .d = 0.0f, .m = 0.0f}
             : VisitValue{.q = 0.0f, .d = 1.0f, .m = 0.0f};
}

// Whether a terminal's value holds wherever its node is reached. A
// repetition depends on the history before the node, so it is not exact.
inline bool IsExact(TerminalKind terminal) {
  return terminal != TerminalKind::kNonTerminal &&
         terminal != TerminalKind::kRepetition;
}

// Whether a terminal still has legal moves on the board, so at the search root
// it must be expanded instead of short-circuited.
inline bool IsDrawByRule(TerminalKind terminal) {
  return terminal == TerminalKind::kRule50 ||
         terminal == TerminalKind::kRepetition ||
         terminal == TerminalKind::kInsufficientMaterial;
}

// Immutable result of evaluating a node: either a terminal kind, or legal moves
// with priors, the network's leaf value, and optional value error estimate.
struct NodeEval {
  TerminalKind terminal = TerminalKind::kNonTerminal;
  VisitValue leaf{};
  float error = 0.0f;
  std::vector<Move> moves;
  std::vector<float> priors;
};

// Populates `eval_out` with a terminal evaluation, or a non-terminal one with
// legal moves, reusing `eval_out`'s vector capacities. Draws by rule still have
// legal moves and are only short-circuited below the root, so the root always
// has moves to search and play.
inline void DetectTerminal(const Position& position, bool is_root,
                           NodeEval& eval_out) {
  eval_out.terminal = TerminalKind::kNonTerminal;
  eval_out.leaf = {};
  eval_out.error = 0.0f;
  eval_out.moves.clear();
  eval_out.priors.clear();
  const ChessBoard& board = position.GetBoard();
  MoveList legal = board.GenerateLegalMoves();
  if (legal.empty()) {
    eval_out.terminal = board.IsUnderCheck() ? TerminalKind::kCheckmate
                                             : TerminalKind::kStalemate;
  } else if (!is_root) {
    if (!board.HasMatingMaterial()) {
      eval_out.terminal = TerminalKind::kInsufficientMaterial;
    } else if (position.GetRule50Ply() >= 100) {
      eval_out.terminal = TerminalKind::kRule50;
    } else if (position.GetRepetitions() >= 2) {
      eval_out.terminal = TerminalKind::kRepetition;
    }
  }
  if (eval_out.terminal == TerminalKind::kNonTerminal) {
    eval_out.moves = std::move(legal);
  } else {
    eval_out.leaf = TerminalValue(eval_out.terminal);
  }
}

// Returns a terminal evaluation, or a non-terminal one populated with legal
// moves.
inline NodeEval DetectTerminal(const Position& position, bool is_root) {
  NodeEval eval;
  DetectTerminal(position, is_root, eval);
  return eval;
}

}  // namespace lczero::lc5

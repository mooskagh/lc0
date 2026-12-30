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
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <type_traits>
#include <utility>

#include "chess/types.h"
#include "search/lc5/graph/key.h"
#include "search/lc5/graph/node_eval.h"
#include "search/lc5/graph/prior.h"

namespace lczero::lc5 {

// Maximum number of outgoing edges stored by a Node (matches `edges_count_`).
inline constexpr size_t kMaxEdges = std::numeric_limits<uint8_t>::max();

// A legal move and its prior.
struct LegalEdge {
  Move move;
  PackedPrior prior;
};
static_assert(sizeof(LegalEdge) == 4);

template <typename P>
struct Node;

// Statistics and active reservations of an edge tried at least once.
// Policy `P` owns `stats`; `Node<P>` owns `in_flight_` so node and edge
// reservation totals always stay in sync.
template <typename P>
struct TriedEdge {
  uint32_t in_flight() const { return in_flight_; }

  typename P::EdgeStats stats{};

 private:
  friend struct Node<P>;

  // Active reservations (in-flight leaves plus temporary gather-time collision
  // visits). Widened to uint32_t so large multivisit collision budgets cannot
  // overflow.
  uint32_t in_flight_ = 0;
};

// Tie-break order for edges: descending prior, then ascending move encoding.
inline bool PreferOnTie(const LegalEdge& a, const LegalEdge& b) {
  if (a.prior != b.prior) return a.prior > b.prior;
  return a.move.raw_data() < b.move.raw_data();
}

// Returns whether legal `move` on `board` is tactically forcing (capture,
// promotion, or gives check).
inline bool IsForcingMove(const ChessBoard& board, Move move) {
  if (move.is_promotion() || move.is_en_passant() ||
      (!move.is_castling() && board.theirs().get(move.to()))) {
    return true;
  }
  ChessBoard next = board;
  next.ApplyMove(move);
  next.Mirror();
  return next.IsUnderCheck();
}

// Compact 56-byte node so `pair<const NodeKey, Node<P>>` fits in 64 bytes.
// Policy `P` owns `stats`; structural fields (`terminal`, `reachability_fp`,
// sorted `edges`) are immutable after construction, and reservation fields are
// mutated only through invariant-preserving methods.
template <typename P>
struct Node {
  explicit Node(const NodeEval& eval,
                uint64_t reachability_fp = kWildcardReachabilityFp)
      : stats(P::MakeNodeStats(eval)),
        reachability_fp_(reachability_fp),
        terminal_(eval.terminal) {
    assert(eval.moves.size() == eval.priors.size());
    assert((eval.terminal == TerminalKind::kNonTerminal) ==
           !eval.moves.empty());
    assert(eval.moves.size() <= kMaxEdges);
    if (!eval.moves.empty()) {
      edges_count_ = static_cast<uint8_t>(eval.moves.size());
      edges_data_ = std::make_unique<LegalEdge[]>(edges_count_);
      std::span<LegalEdge> edges(edges_data_.get(), edges_count_);
      for (size_t i = 0; i < edges.size(); ++i) {
        edges[i] = {.move = eval.moves[i], .prior = eval.priors[i]};
      }
      absl::c_sort(edges, PreferOnTie);
    }
  }
  ~Node() = default;
  Node(const Node&) = delete;
  Node& operator=(const Node&) = delete;
  Node(Node&& other) noexcept(
      std::is_nothrow_move_constructible_v<typename P::NodeStats>)
      : stats(std::move(other.stats)),
        in_flight_(std::exchange(other.in_flight_, 0)),
        reachability_fp_(other.reachability_fp_),
        terminal_(other.terminal_),
        edges_count_(std::exchange(other.edges_count_, 0)),
        tried_count_(std::exchange(other.tried_count_, 0)),
        tried_capacity_(std::exchange(other.tried_capacity_, 0)),
        is_forcing_marked_(std::exchange(other.is_forcing_marked_, false)),
        edges_data_(std::move(other.edges_data_)),
        tried_data_(std::move(other.tried_data_)) {}
  Node& operator=(Node&& other) noexcept(
      std::is_nothrow_move_assignable_v<typename P::NodeStats>) {
    if (this == &other) return *this;
    stats = std::move(other.stats);
    in_flight_ = std::exchange(other.in_flight_, 0);
    reachability_fp_ = other.reachability_fp_;
    terminal_ = other.terminal_;
    edges_count_ = std::exchange(other.edges_count_, 0);
    tried_count_ = std::exchange(other.tried_count_, 0);
    tried_capacity_ = std::exchange(other.tried_capacity_, 0);
    is_forcing_marked_ = std::exchange(other.is_forcing_marked_, false);
    edges_data_ = std::move(other.edges_data_);
    tried_data_ = std::move(other.tried_data_);
    return *this;
  }

  uint32_t in_flight() const { return in_flight_; }
  uint64_t reachability_fp() const { return reachability_fp_; }
  TerminalKind terminal() const { return terminal_; }
  bool is_forcing_marked() const { return is_forcing_marked_; }

  // Lazily marks forcing legal moves (captures, promotions, checks) into the
  // unused sign bit of each edge's PackedPrior. Idempotent once marked.
  void MarkForcingEdges(const ChessBoard& board) {
    if (is_forcing_marked_) return;
    for (size_t i = 0; i < edges_count_; ++i) {
      edges_data_[i].prior.set_forcing(
          IsForcingMove(board, edges_data_[i].move));
    }
    is_forcing_marked_ = true;
  }

  std::span<const LegalEdge> edges() const {
    return {edges_data_.get(), edges_count_};
  }
  std::span<const TriedEdge<P>> tried() const noexcept {
    return {tried_data_.get(), tried_count_};
  }
  typename P::EdgeStats& tried_stats(size_t edge_index) noexcept {
    assert(edge_index < tried_count_);
    return tried_data_[edge_index].stats;
  }

  // Monotonically grows `tried_` to at least `min_count` (<= edges().size()).
  // Spare slots `[tried_count_, tried_capacity_)` remain value-initialized from
  // allocation, so exposing them requires no extra fill.
  void GrowTried(size_t min_count) {
    assert(min_count <= edges_count_);
    if (min_count <= tried_count_) return;
    if (min_count > tried_capacity_) {
      const size_t new_capacity = std::min<size_t>(
          edges_count_, std::max(min_count, tried_capacity_ == 0
                                                ? size_t{2}
                                                : size_t{tried_capacity_} * 2));
      auto next = std::make_unique<TriedEdge<P>[]>(new_capacity);
      absl::c_move(std::span(tried_data_.get(), tried_count_), next.get());
      tried_data_ = std::move(next);
      tried_capacity_ = static_cast<uint8_t>(new_capacity);
    }
    tried_count_ = static_cast<uint8_t>(min_count);
  }

  // Adds `delta` in-flight reservations to `edge_index`, maintaining
  // `in_flight_ == sum(tried_[i].in_flight_)`.
  void ReserveEdge(size_t edge_index, uint32_t delta) {
    assert(edge_index < tried_count_);
    assert(tried_data_[edge_index].in_flight_ <=
           std::numeric_limits<uint32_t>::max() - delta);
    assert(in_flight_ <= std::numeric_limits<uint32_t>::max() - delta);
    tried_data_[edge_index].in_flight_ += delta;
    in_flight_ += delta;
  }

  // Releases `delta` in-flight reservations from `edge_index`, maintaining
  // `in_flight_ == sum(tried_[i].in_flight_)`.
  void ReleaseEdge(size_t edge_index, uint32_t delta) {
    assert(edge_index < tried_count_);
    assert(tried_data_[edge_index].in_flight_ >= delta);
    assert(in_flight_ >= delta);
    tried_data_[edge_index].in_flight_ -= delta;
    in_flight_ -= delta;
  }

  typename P::NodeStats stats{};

 private:
  uint32_t in_flight_ = 0;  // Total active reservations across `tried_`.
  uint64_t reachability_fp_ = kWildcardReachabilityFp;
  TerminalKind terminal_ = TerminalKind::kNonTerminal;
  uint8_t edges_count_ = 0;
  uint8_t tried_count_ = 0;
  uint8_t tried_capacity_ = 0;
  bool is_forcing_marked_ = false;
  std::unique_ptr<LegalEdge[]> edges_data_;     // Sorted by PreferOnTie.
  std::unique_ptr<TriedEdge<P>[]> tried_data_;  // Prefix tried at least once.
};

}  // namespace lczero::lc5

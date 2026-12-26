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

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <utility>

#include "chess/types.h"
#include "search/lc5/graph/key.h"
#include "search/lc5/graph/node_eval.h"
#include "search/lc5/graph/prior.h"

namespace lczero::lc5 {

// Maximum live visits, bounded by TriedEdge::in_flight.
inline constexpr int kMaxActiveVisitsLimit =
    std::numeric_limits<uint16_t>::max();

// A legal move and its prior.
struct LegalEdge {
  Move move;
  PackedPrior prior;
};
static_assert(sizeof(LegalEdge) == 4);

// Statistics and active reservations of an edge tried at least once.
template <typename P>
struct TriedEdge {
  typename P::EdgeStats stats{};
  // Virtual loss (real in-flight leaves plus temporary gather-time collision
  // visits, which can reach MaxCollisionVisits). Fits in existing 4-byte
  // padding of TriedEdge<PuctDag> (sizeof remains 24).
  uint32_t in_flight = 0;

  uint32_t VisitsStarted() const { return stats.visits + in_flight; }
};

// Tie-break order for edges: descending prior, then ascending move encoding.
inline bool PreferOnTie(const LegalEdge& a, const LegalEdge& b) {
  if (a.prior != b.prior) return a.prior > b.prior;
  return a.move.raw_data() < b.move.raw_data();
}

// Compact 56-byte node so `pair<const NodeKey, Node<P>>` fits in 64 bytes.
template <typename P>
struct Node {
  Node() = default;
  Node(const Node& other) { *this = other; }
  Node(Node&& other) noexcept { *this = std::move(other); }
  Node& operator=(const Node& other) {
    if (this == &other) return *this;
    stats = other.stats;
    in_flight = other.in_flight;
    reachability_fp = other.reachability_fp;
    wave_clock = other.wave_clock;
    terminal = other.terminal;
    if (auto dst = AllocateEdges(other.edges_count_); !dst.empty()) {
      std::copy_n(other.edges_data_.get(), dst.size(), dst.data());
    }
    tried_data_ = other.tried_count_
                      ? std::make_unique<TriedEdge<P>[]>(other.tried_count_)
                      : nullptr;
    tried_count_ = tried_capacity_ = other.tried_count_;
    if (tried_count_ > 0) {
      std::copy_n(other.tried_data_.get(), tried_count_, tried_data_.get());
    }
    return *this;
  }
  Node& operator=(Node&& other) noexcept {
    if (this == &other) return *this;
    stats = other.stats;
    in_flight = other.in_flight;
    reachability_fp = other.reachability_fp;
    wave_clock = other.wave_clock;
    terminal = other.terminal;
    edges_count_ = std::exchange(other.edges_count_, 0);
    tried_count_ = std::exchange(other.tried_count_, 0);
    tried_capacity_ = std::exchange(other.tried_capacity_, 0);
    edges_data_ = std::move(other.edges_data_);
    tried_data_ = std::move(other.tried_data_);
    return *this;
  }

  std::span<LegalEdge> edges() { return {edges_data_.get(), edges_count_}; }
  std::span<const LegalEdge> edges() const {
    return {edges_data_.get(), edges_count_};
  }
  std::span<TriedEdge<P>> tried() { return {tried_data_.get(), tried_count_}; }
  std::span<const TriedEdge<P>> tried() const {
    return {tried_data_.get(), tried_count_};
  }

  std::span<LegalEdge> AllocateEdges(size_t count) {
    assert(count <= std::numeric_limits<uint8_t>::max());
    edges_data_ = count ? std::make_unique<LegalEdge[]>(count) : nullptr;
    edges_count_ = static_cast<uint8_t>(count);
    return edges();
  }

  void ResizeTried(size_t new_count) {
    assert(new_count <= std::numeric_limits<uint8_t>::max());
    if (new_count > tried_capacity_) {
      const size_t new_cap = std::min<size_t>(
          std::numeric_limits<uint8_t>::max(),
          std::max(new_count, tried_capacity_ == 0
                                  ? size_t{2}
                                  : size_t{tried_capacity_} * 2));
      auto next = std::make_unique<TriedEdge<P>[]>(new_cap);
      if (tried_count_ > 0) {
        std::copy_n(tried_data_.get(), tried_count_, next.get());
      }
      tried_data_ = std::move(next);
      tried_capacity_ = static_cast<uint8_t>(new_cap);
    }
    if (new_count > tried_count_) {
      std::fill_n(tried_data_.get() + tried_count_, new_count - tried_count_,
                  TriedEdge<P>{});
    }
    tried_count_ = static_cast<uint8_t>(new_count);
  }

  typename P::NodeStats stats{};
  uint32_t in_flight = 0;  // Total active reservations across `tried`.
  uint64_t reachability_fp = kWildcardReachabilityFp;
  uint16_t wave_clock = 0;  // Search wave when last inserted or touched.
  TerminalKind terminal = TerminalKind::kNonTerminal;

 private:
  uint8_t edges_count_ = 0;
  uint8_t tried_count_ = 0;
  uint8_t tried_capacity_ = 0;
  std::unique_ptr<LegalEdge[]> edges_data_;     // Sorted by PreferOnTie.
  std::unique_ptr<TriedEdge<P>[]> tried_data_;  // Prefix tried at least once.
};

}  // namespace lczero::lc5

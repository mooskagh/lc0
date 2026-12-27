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
#include <bit>
#include <compare>
#include <cstddef>
#include <cstdint>
#include <utility>

#include "chess/board.h"
#include "chess/position.h"
#include "utils/hashcat.h"

namespace lczero::lc5 {

struct NodeKey {
  uint64_t hash = 0;
  auto operator<=>(const NodeKey&) const = default;

  template <typename H>
  friend H AbslHashValue(H state, const NodeKey& key) {
    return H::combine(std::move(state), key.hash);
  }
};

// Keys the last position plus `history_key_length` preceding ones. When
// `rule50_key_threshold > 0`, rule50 plies strictly below the threshold are
// normalized to 0 so transpositions with small rule50 differences merge into
// the same graph node; `rule50_key_threshold == 0` matches `HashLast` exactly.
// Clamped at 100 so `kRule50` positions (`rule50 >= 100`) never merge with
// non-terminal rule50 plies.
inline NodeKey MakeNodeKey(const PositionHistory& history,
                           int history_key_length,
                           int rule50_key_threshold = 0) {
  const int effective_threshold = std::clamp(rule50_key_threshold, 0, 100);
  if (effective_threshold == 0) {
    return NodeKey{history.HashLast(history_key_length + 1)};
  }
  const int positions_count = history_key_length + 1;
  uint64_t hash = static_cast<uint64_t>(positions_count);
  const auto positions = history.GetPositions();
  int remaining = positions_count;
  for (auto iter = positions.rbegin(); iter != positions.rend(); ++iter) {
    if (!remaining--) break;
    hash = HashCat(hash, iter->Hash());
  }
  const int rule50_ply = history.Last().GetRule50Ply();
  const int rule50_key = rule50_ply < effective_threshold ? 0 : rule50_ply;
  return NodeKey{HashCat(hash, static_cast<uint64_t>(rule50_key))};
}

// Sentinel fingerprint that is conservatively reachable from/to any position
// (used for non-standard FENs exceeding standard chess piece/pawn caps).
inline constexpr uint64_t kWildcardReachabilityFp = ~uint64_t{0};

// 64-bit monotone chess reachability fingerprint (zero false negatives on all
// legal chess/Chess960 moves, sound on general/cyclic graphs):
// clang-format off
//   [0..5]   w_inv_prog (6b): 48 - (6*(8 - p_W) + sum(adv_W))
//   [6..11]  b_inv_prog (6b): 48 - (6*(8 - p_B) + sum(adv_B))
//   [12..15] w_pieces   (4b): N_W - 1
//   [16..19] b_pieces   (4b): N_B - 1
//   [20..23] w_pawns    (4b): p_W (0 triggers White pawnless mode)
//   [24..27] b_pawns    (4b): p_B (0 triggers Black pawnless mode)
//   [28..31] w_majors   (4b): q_W + r_W + p_W
//   [32..35] b_majors   (4b): q_B + r_B + p_B
//   [36..39] castling   (4b): canonical W_OO, W_OOO, B_OO, B_OOO (1->0 mask)
//   [40..47] w_r2_or_pl (8b): W rank-2 pawns, or unary [Q:2,R:2,N:2,BL:1,BD:1]
//   [48..55] b_r7_or_pl (8b): B rank-7 pawns, or unary [Q:2,R:2,N:2,BL:1,BD:1]
//   [56..59] h_w        (4b): Zobrist tie-breaker for (W pawns, W material)
//   [60..63] h_b        (4b): Zobrist tie-breaker for (B pawns, B material)
// clang-format on
inline uint64_t MakeReachabilityFingerprint(const ChessBoard& board) {
  ChessBoard b = board;
  if (b.flipped()) b.Mirror();

  constexpr uint64_t kLightSquares = 0x55AA55AA55AA55AAull;
  struct Side {
    uint64_t inv_prog = 0;
    uint64_t pieces = 0;
    uint64_t pawns = 0;
    uint64_t majors = 0;
    uint64_t r_or_pl = 0;
    uint64_t tie_hash = 0;
    bool is_valid = false;
  };
  const auto encode_side = [&](BitBoard side, bool is_white) -> Side {
    const uint32_t pieces_count = static_cast<uint32_t>(side.count());
    const uint64_t pawns_bb = (b.pawns() & side).as_int();
    const uint32_t pawns_count = static_cast<uint32_t>(std::popcount(pawns_bb));
    const uint32_t q = static_cast<uint32_t>((b.queens() & side).count());
    const uint32_t r = static_cast<uint32_t>((b.rooks() & side).count());
    const uint32_t majors = q + r + pawns_count;
    if (pieces_count == 0 || pieces_count > 16 || pawns_count > 8 ||
        majors > 15) {
      return {};
    }
    uint32_t adv = 0;
    for (uint32_t d = 1; d <= 5; ++d) {
      const uint32_t rank_shift = (is_white ? d + 1 : 6 - d) * 8;
      adv += d * static_cast<uint32_t>(
                     std::popcount((pawns_bb >> rank_shift) & 0xFFu));
    }
    const uint32_t n = static_cast<uint32_t>((b.knights() & side).count());
    const BitBoard side_bishops = b.bishops() & side;
    const uint32_t bl =
        static_cast<uint32_t>((side_bishops & BitBoard(kLightSquares)).count());
    const uint32_t bd = static_cast<uint32_t>(
        (side_bishops & BitBoard(~kLightSquares)).count());
    const auto unary2 = [](uint32_t c) -> uint64_t {
      return c == 0 ? 0u : (c == 1 ? 1u : 3u);
    };
    const uint64_t r_or_pl =
        pawns_count > 0 ? ((pawns_bb >> (is_white ? 8 : 48)) & 0xFFull)
                        : (unary2(q) | (unary2(r) << 2) | (unary2(n) << 4) |
                           (uint64_t{bl > 0} << 6) | (uint64_t{bd > 0} << 7));
    const uint64_t mat = uint64_t{q} | (uint64_t{r} << 4) | (uint64_t{n} << 8) |
                         (uint64_t{bl} << 12) | (uint64_t{bd} << 16);
    return {.inv_prog = 48u - (6u * (8u - pawns_count) + adv),
            .pieces = pieces_count - 1,
            .pawns = pawns_count,
            .majors = majors,
            .r_or_pl = r_or_pl,
            .tie_hash = HashCat({pawns_bb, mat}) >> 60,
            .is_valid = true};
  };

  const Side w = encode_side(b.ours(), /*is_white=*/true);
  const Side bl = encode_side(b.theirs(), /*is_white=*/false);
  if (!w.is_valid || !bl.is_valid) return kWildcardReachabilityFp;
  const uint64_t castling = b.castlings().as_int() & 0xFull;
  return w.inv_prog | (bl.inv_prog << 6) | (w.pieces << 12) |
         (bl.pieces << 16) | (w.pawns << 20) | (bl.pawns << 24) |
         (w.majors << 28) | (bl.majors << 32) | (castling << 36) |
         (w.r_or_pl << 40) | (bl.r_or_pl << 48) | (w.tie_hash << 56) |
         (bl.tie_hash << 60);
}

// Returns false only if `node_fp` is provably unreachable from `root_fp` by any
// legal chess move sequence. Branchless even/odd SWAR check.
inline bool MayReach(uint64_t root_fp, uint64_t node_fp) {
  if (root_fp == kWildcardReachabilityFp ||
      node_fp == kWildcardReachabilityFp) {
    return true;
  }
  constexpr uint64_t kEvenMask = 0x00000000F0F0F03Full;
  constexpr uint64_t kEvenGuard = 0x0000000101010040ull;
  constexpr uint64_t kOddMask = 0x0000000F0F0F0FC0ull;
  constexpr uint64_t kOddGuard = 0x0000001010101000ull;
  constexpr uint64_t kSubsetMask = 0x00FFFFF000000000ull;
  constexpr uint64_t kWR2Mask = 0x0000FF0000000000ull;
  constexpr uint64_t kBR7Mask = 0x00FF000000000000ull;
  constexpr uint64_t kWPawnsMask = 0x0000000000F00000ull;
  constexpr uint64_t kBPawnsMask = 0x000000000F000000ull;
  constexpr uint64_t kMWMask = 0x000000000000F03Full;
  constexpr uint64_t kMBMask = 0x00000000000F0FC0ull;
  constexpr uint64_t kHWMask = 0x0F00000000000000ull;
  constexpr uint64_t kHBMask = 0xF000000000000000ull;

  const uint64_t even_diff =
      ((root_fp & kEvenMask) | kEvenGuard) - (node_fp & kEvenMask);
  const uint64_t odd_diff =
      ((root_fp & kOddMask) | kOddGuard) - (node_fp & kOddMask);
  const uint64_t scalar_fail =
      ((~even_diff) & kEvenGuard) | ((~odd_diff) & kOddGuard);

  // Cross-mode guard: if root has pawns and node is pawnless, node's true
  // rank-2/7 mask is 0 (always a subset of root's), so skip overloaded bits.
  uint64_t subset_mask = kSubsetMask;
  if ((root_fp & kWPawnsMask) != 0 && (node_fp & kWPawnsMask) == 0) {
    subset_mask &= ~kWR2Mask;
  }
  if ((root_fp & kBPawnsMask) != 0 && (node_fp & kBPawnsMask) == 0) {
    subset_mask &= ~kBR7Mask;
  }
  const uint64_t subset_fail = (node_fp & ~root_fp) & subset_mask;

  const uint64_t diff = root_fp ^ node_fp;
  const uint64_t hw_fail = (diff & kMWMask) == 0 ? (diff & kHWMask) : 0;
  const uint64_t hb_fail = (diff & kMBMask) == 0 ? (diff & kHBMask) : 0;

  return (scalar_fail | subset_fail | hw_fail | hb_fail) == 0;
}

// Outcome of a single unreachable-node eviction sweep.
struct EvictionResult {
  size_t evicted_count = 0;
  bool is_completed = false;
};

}  // namespace lczero::lc5

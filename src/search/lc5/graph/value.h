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
#include <cstdint>

namespace lczero::lc5 {

// A value sample from the perspective of the side to move at its node.
struct VisitValue {
  float q = 0.0f;
  float d = 0.0f;
  float m = 0.0f;
  VisitValue Parent() const { return {-q, d, m + 1.0f}; }
};

// Game-theoretic bounds on a value from the side to move: -1 loss, 0 draw,
// 1 win. Proven when lower == upper; `plies` is then the distance to the end
// of the game.
struct GameResultBounds {
  int8_t lower = -1;
  int8_t upper = 1;
  uint8_t plies = 0;  // Saturates at 255.

  bool Proven() const { return lower == upper; }
  // The bounds one ply up, for the other side; plies count only when proven.
  GameResultBounds Parent() const {
    return {static_cast<int8_t>(-upper), static_cast<int8_t>(-lower),
            static_cast<uint8_t>(Proven() ? std::min(255, plies + 1) : 0)};
  }
  // The proven bounds of an exact value, such as a checkmate or a draw.
  static GameResultBounds Exact(float q, float m) {
    const int8_t result = q > 0.5f ? 1 : q < -0.5f ? -1 : 0;
    return {result, result, static_cast<uint8_t>(std::clamp(m, 0.0f, 255.0f))};
  }
  // Monotonically intersects `*this` with `incoming`; returns `*this` unchanged
  // if `incoming` is looser or inconsistent with a prior proven bound.
  GameResultBounds Tighten(GameResultBounds incoming) const {
    const int8_t lo = std::max(lower, incoming.lower);
    const int8_t hi = std::min(upper, incoming.upper);
    if (lo > hi) return *this;
    uint8_t p = 0;
    if (lo == hi) {
      p = Proven() && incoming.Proven() ? std::min(plies, incoming.plies)
          : Proven()                    ? plies
                                        : incoming.plies;
    }
    return {lo, hi, p};
  }
  bool operator==(const GameResultBounds&) const = default;
};

// Symmetrically quantizes a minimax Q value in [-1, 1] into [-127, 127]
// (~0.0079 step) so `PackMinimaxQ(-q) == -PackMinimaxQ(q)` and endpoints
// {-1, 0, +1} round-trip exactly. Non-finite NaN maps safely to 0.
inline int8_t PackMinimaxQ(float q) {
  if (!(q > -1.0f)) return q <= -1.0f ? int8_t{-127} : int8_t{0};
  if (q >= 1.0f) return int8_t{127};
  const float scaled = q * 127.0f;
  return static_cast<int8_t>(scaled >= 0.0f ? scaled + 0.5f : scaled - 0.5f);
}

inline float UnpackMinimaxQ(int8_t packed) {
  return static_cast<float>(packed) * (1.0f / 127.0f);
}

// Running means, as in classic: each Add moves the mean towards the sample.
struct ValueStats {
  uint32_t visits = 0;
  float q = 0.0f;
  float d = 0.0f;
  float m = 0.0f;
  // Maintained by the policy during backup; Add leaves them alone.
  GameResultBounds bounds{};
  // Implicit-minimax Q value quantized to [-127, 127], occupying the existing
  // 1-byte tail padding so sizeof(ValueStats) stays 20 bytes.
  int8_t minimax_q_packed = 0;

  float Q() const { return q; }
  float D() const { return d; }
  float M() const { return m; }
  float MinimaxQ() const { return UnpackMinimaxQ(minimax_q_packed); }
  void SetMinimaxQ(float value) { minimax_q_packed = PackMinimaxQ(value); }
  void Add(const VisitValue& value) {
    ++visits;
    const float n = static_cast<float>(visits);
    q += (value.q - q) / n;
    d += (value.d - d) / n;
    m += (value.m - m) / n;
  }
};
static_assert(sizeof(ValueStats) == 20);

}  // namespace lczero::lc5

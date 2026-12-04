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
  bool operator==(const GameResultBounds&) const = default;
};

// Running means, as in classic: each Add moves the mean towards the sample.
// Uses double precision for q and d to avoid 32-bit float cancellation drift
// in PuctDag's edge-replacement updates.
struct ValueStats {
  double q = 0.0;
  double d = 0.0;
  float m = 0.0f;
  uint32_t visits = 0;
  // Maintained by the policy during backup; Add leaves them alone.
  GameResultBounds bounds{};
  // True on an edge that lies inside an in-search 2-fold repetition cycle,
  // suppressing DAG divergence short-circuiting and value replacement.
  bool has_path_dependent = false;

  float Q() const { return static_cast<float>(q); }
  float D() const { return static_cast<float>(d); }
  float M() const { return m; }
  void Add(const VisitValue& value) {
    ++visits;
    const double n = static_cast<double>(visits);
    q += (static_cast<double>(value.q) - q) / n;
    d += (static_cast<double>(value.d) - d) / n;
    m += (value.m - m) / static_cast<float>(visits);
  }
  // Retroactively shifts `count` prior visits by `delta` (e.g. when a subtree
  // becomes proven and its pre-proof visits should reflect the exact outcome).
  void Adjust(const VisitValue& delta, uint32_t count) {
    if (count == 0 || visits == 0) return;
    const double scale =
        static_cast<double>(count) / static_cast<double>(visits);
    q = std::clamp(q + scale * delta.q, -1.0, 1.0);
    d = std::clamp(d + scale * delta.d, 0.0, 1.0);
    m = std::max(0.0f, m + static_cast<float>(scale * delta.m));
  }
  void SetExact(const VisitValue& value) {
    q = static_cast<double>(value.q);
    d = static_cast<double>(value.d);
    m = value.m;
  }
};
static_assert(sizeof(ValueStats) == 32);

}  // namespace lczero::lc5

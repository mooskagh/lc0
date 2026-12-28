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
#include <cmath>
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

// Running means, as in classic: each Add moves the mean towards the sample.
struct ValueStats {
  uint32_t visits = 0;
  float q = 0.0f;
  float d = 0.0f;
  float m = 0.0f;
  // Maintained by the policy during backup; Add leaves them alone.
  GameResultBounds bounds{};
  // Quantized within-subtree Q standard deviation in [0, 1] (step 1/255),
  // occupying the tail padding byte so sizeof(ValueStats) remains 20 bytes.
  uint8_t q_stdev = 0;

  static uint8_t QuantizeQStdev(double stdev) {
    const double clamped = std::clamp(stdev, 0.0, 1.0);
    return static_cast<uint8_t>(std::lround(clamped * 255.0));
  }
  static double DequantizeQStdev(uint8_t quantized_stdev) {
    return static_cast<double>(quantized_stdev) / 255.0;
  }
  static double SecondMomentFromQAndStdev(float q_val,
                                          uint8_t quantized_stdev) {
    const double dq = static_cast<double>(q_val);
    const double stdev = DequantizeQStdev(quantized_stdev);
    return std::min(1.0, dq * dq + stdev * stdev);
  }

  float Q() const { return q; }
  float D() const { return d; }
  float M() const { return m; }
  float QStdev() const { return static_cast<float>(DequantizeQStdev(q_stdev)); }
  // Second moment E[Q^2] implied by `q` and quantized `q_stdev`, clamped to
  // [0, 1]. Used by DAG edge swaps so subtracting an edge's old contribution
  // matches what was previously added bit-for-bit.
  double QSecondMoment() const { return SecondMomentFromQAndStdev(q, q_stdev); }
  void Add(const VisitValue& value) {
    ++visits;
    const float n = static_cast<float>(visits);
    q += (value.q - q) / n;
    d += (value.d - d) / n;
    m += (value.m - m) / n;
  }
  // Incremental update that also blends the implied second moment into
  // `q_stdev` (used by DAG incremental backups for repetitions / evicted
  // children).
  void AddWithSecondMoment(const VisitValue& value, double sample_q_sq) {
    const double old_n = static_cast<double>(visits);
    const double old_q_sq = QSecondMoment();
    Add(value);
    const double new_n = static_cast<double>(visits);
    const double new_q_sq = (old_n * old_q_sq + sample_q_sq) / new_n;
    const double dq = static_cast<double>(q);
    const double new_var = std::max(0.0, new_q_sq - dq * dq);
    q_stdev = QuantizeQStdev(std::sqrt(new_var));
  }
};
static_assert(sizeof(ValueStats) == 20);

// Node-level statistics extending ValueStats with a full-precision running
// second moment E[Q^2] (`q_sq`) so high-visit nodes accumulate utility variance
// without quantization stalling. Fits in the existing 4-byte padding of
// Node<P> so Node stays 56 bytes.
struct NodeValueStats {
  uint32_t visits = 0;
  float q = 0.0f;
  float d = 0.0f;
  float m = 0.0f;
  float q_sq = 0.0f;
  // Maintained by the policy during backup; Add leaves them alone.
  GameResultBounds bounds{};

  float Q() const { return q; }
  float D() const { return d; }
  float M() const { return m; }
  float QSecondMoment() const { return q_sq; }
  // Empirical population variance E[Q^2] - E[Q]^2, clamped >= 0.
  double QVariance() const {
    if (visits <= 1) return 0.0;
    const double dq = static_cast<double>(q);
    return std::max(0.0, static_cast<double>(q_sq) - dq * dq);
  }
  double QStdev() const { return std::sqrt(QVariance()); }

  void Add(const VisitValue& value, double sample_q_sq) {
    ++visits;
    const float n = static_cast<float>(visits);
    q += (value.q - q) / n;
    d += (value.d - d) / n;
    m += (value.m - m) / n;
    const double dn = static_cast<double>(visits);
    const double next_q_sq = static_cast<double>(q_sq) +
                             (sample_q_sq - static_cast<double>(q_sq)) / dn;
    const float min_q_sq = std::min(1.0f, q * q);
    q_sq = std::clamp(static_cast<float>(next_q_sq), min_q_sq, 1.0f);
  }
  void Add(const VisitValue& value) {
    const double dq = static_cast<double>(value.q);
    Add(value, std::min(1.0, dq * dq));
  }
};
static_assert(sizeof(NodeValueStats) == 24);

}  // namespace lczero::lc5

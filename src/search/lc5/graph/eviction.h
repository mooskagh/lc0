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
#include <array>
#include <compare>
#include <cstddef>
#include <cstdint>

namespace lczero::lc5 {

inline constexpr double kMinEvictFraction = 0.1;

inline uint16_t EpochAge(uint16_t current_epoch, uint16_t node_epoch) {
  return static_cast<uint16_t>(current_epoch - node_epoch);
}

// Eviction rank (smaller ranks evict first): oldest epoch first, then fewest
// visits within the same epoch.
struct EvictionRank {
  uint16_t inv_age;  // ~age (older first).
  uint32_t visits;   // Fewest visits first.
  auto operator<=>(const EvictionRank&) const = default;
};

inline EvictionRank MakeEvictionRank(uint16_t node_epoch, uint32_t visits,
                                     uint16_t current_epoch) {
  return {
      .inv_age = static_cast<uint16_t>(~EpochAge(current_epoch, node_epoch)),
      .visits = visits};
}

inline double EvictFraction(size_t size, size_t max) {
  return std::clamp(static_cast<double>(max) / size, kMinEvictFraction, 1.0);
}

// Tracks per-move tree reuse ratios r_j = R_before_j / R_after_j so we can
// compute the exact global epoch age cutoff whose eviction keeps live-node
// recall >= min_recall:
//   prod_{j=0..age-1} r_{t-j} <= 1 - min_recall.
class ReuseHistory {
 public:
  static constexpr size_t kMaxHistory = 64;

  uint16_t current_epoch() const { return static_cast<uint16_t>(epoch_); }

  void Reset() { *this = {}; }

  // Records the finishing epoch's reuse ratio (for epoch >= 1) and advances to
  // the next epoch.
  void Advance(uint32_t prev_root_visits_after, uint32_t new_root_visits) {
    if (epoch_ > 0) {
      history_[epoch_ % kMaxHistory] = static_cast<float>(
          ReuseRatio(root_visits_before_, prev_root_visits_after));
    }
    ++epoch_;
    root_visits_before_ = new_root_visits;
  }

  // Returns the smallest age >= 1 (bounded by elapsed epochs and history) whose
  // eviction keeps live-node recall >= min_recall, or 0 if disabled or no
  // cutoff is reached.
  uint16_t StaleAgeCutoff(uint32_t current_root_visits,
                          float min_recall) const {
    if (epoch_ == 0 || min_recall <= 0.0f || min_recall >= 1.0f ||
        current_root_visits == 0) {
      return 0;
    }
    const double max_miss = 1.0 - static_cast<double>(min_recall);
    double live_share = ReuseRatio(root_visits_before_, current_root_visits);
    if (live_share <= max_miss) return 1;
    const size_t stored = std::min(epoch_ - 1, kMaxHistory);
    for (size_t i = 0; i < stored; ++i) {
      live_share *= history_[(epoch_ - 1 - i) % kMaxHistory];
      if (live_share <= max_miss) return static_cast<uint16_t>(i + 2);
    }
    return 0;
  }

 private:
  static double ReuseRatio(uint32_t before, uint32_t after) {
    return after > 0 ? std::min(1.0, static_cast<double>(before) / after) : 1.0;
  }

  size_t epoch_ = 0;
  uint32_t root_visits_before_ = 0;
  std::array<float, kMaxHistory> history_{};
};

}  // namespace lczero::lc5

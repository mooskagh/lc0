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
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>

#include "search/lc5/graph/key.h"

namespace lczero::lc5 {

inline constexpr uint16_t kCusumNoEdgeIndex =
    std::numeric_limits<uint16_t>::max();
inline constexpr uint16_t kCusumAlarmDuration = 256;
inline constexpr uint16_t kCusumCooldownVisits = 64;
inline constexpr uint32_t kCusumPostResetVisits = 16;
inline constexpr uint32_t kCusumMaxPostVisits = 500;
inline constexpr float kCusumResetWeight = 0.5f;
inline constexpr float kCusumMinAlpha = 0.002f;
inline constexpr float kCusumSlowAlpha = 0.005f;
inline constexpr float kCusumMinEdgeDelta = 0.015f;
inline constexpr uint32_t kCusumRivalMinVisits = 16;

// Parameters for two-timescale CUSUM change-point reshaping on hot `PuctDag`
// nodes. Setting `enabled = false` or `threshold <= 0.0f` disables CUSUM
// completely (100% bit-identical to baseline).
struct CusumParams {
  bool enabled = true;
  int hot_visits = 256;
  float drift = 0.06f;
  float threshold = 0.40f;
  float leader_swap_threshold = 0.15f;
  float alarm_cpuct_boost = 0.50f;

  bool IsActive() const { return enabled && threshold > 0.0f; }
};

// Per-hot-node CUSUM state stored in the fixed-size gatherer-local side table
// (0 bytes added to Node<P>, TriedEdge<P>, or ValueStats).
struct alignas(64) HotChangePointState {
  NodeKey key{};
  float q_slow = 0.0f;
  float q_eff = 0.0f;
  float cusum_pos = 0.0f;
  float cusum_neg = 0.0f;
  float last_alarm_edge_q_eff = 0.0f;
  uint32_t visits_post_count = 0;
  uint32_t last_seen_gen = 0;
  uint16_t alarm_ttl = 0;
  uint16_t cooldown_ttl = 0;
  uint16_t lead_edge_index = kCusumNoEdgeIndex;
  uint16_t last_alarm_edge_index = kCusumNoEdgeIndex;
  bool is_occupied = false;
};
static_assert(sizeof(HotChangePointState) == 64);

// Inputs for a single non-repetition backup step into a hot node's CUSUM state.
struct CusumBackupInput {
  uint16_t edge_index = 0;
  uint32_t old_edge_visits_count = 0;
  uint32_t new_edge_visits_count = 0;
  float old_edge_q = 0.0f;
  float incoming_q = 0.0f;
  bool is_leader_edge = false;
  bool is_incremental = false;
  bool is_child_alarm = false;
};

// Lock-free fixed-size open-addressed side table (~1 MB when allocated) for
// tracking hot-node CUSUM change-point state on the gatherer thread.
class HotChangePointTable {
 public:
  static constexpr size_t kCapacity = 16384;
  static constexpr size_t kMask = kCapacity - 1;
  static constexpr size_t kProbeWindow = 8;
  static_assert((kCapacity & kMask) == 0);

  void Clear() {
    entries_.reset();
    generation_ = 0;
  }

  const HotChangePointState* Find(NodeKey key) const {
    if (!entries_) return nullptr;
    const size_t base = BucketIndex(key);
    for (size_t offset = 0; offset < kProbeWindow; ++offset) {
      const HotChangePointState& entry = entries_[(base + offset) & kMask];
      if (entry.is_occupied && entry.key == key) return &entry;
    }
    return nullptr;
  }

  HotChangePointState& FindOrCreate(NodeKey key, float initial_q,
                                    uint32_t node_visits_count) {
    if (!entries_) {
      entries_ = std::make_unique<HotChangePointState[]>(kCapacity);
    }
    ++generation_;
    const size_t base = BucketIndex(key);
    size_t empty_slot = kCapacity;
    size_t victim_slot = base;
    bool is_victim_alarming = true;
    uint32_t max_victim_age = 0;

    for (size_t offset = 0; offset < kProbeWindow; ++offset) {
      const size_t slot = (base + offset) & kMask;
      HotChangePointState& entry = entries_[slot];
      if (entry.is_occupied) {
        if (entry.key == key) {
          entry.last_seen_gen = generation_;
          return entry;
        }
        const bool is_entry_alarming = entry.alarm_ttl > 0;
        const uint32_t age = generation_ - entry.last_seen_gen;
        if (offset == 0 ||
            (!is_entry_alarming && is_victim_alarming) ||
            (is_entry_alarming == is_victim_alarming && age > max_victim_age)) {
          victim_slot = slot;
          is_victim_alarming = is_entry_alarming;
          max_victim_age = age;
        }
      } else if (empty_slot == kCapacity) {
        empty_slot = slot;
      }
    }

    const size_t target_slot =
        empty_slot != kCapacity ? empty_slot : victim_slot;
    HotChangePointState& entry = entries_[target_slot];
    const float clamped_q = std::clamp(initial_q, -1.0f, 1.0f);
    entry = HotChangePointState{
        .key = key,
        .q_slow = clamped_q,
        .q_eff = clamped_q,
        .cusum_pos = 0.0f,
        .cusum_neg = 0.0f,
        .last_alarm_edge_q_eff = 0.0f,
        .visits_post_count =
            std::min<uint32_t>(node_visits_count, kCusumMaxPostVisits),
        .last_seen_gen = generation_,
        .alarm_ttl = 0,
        .cooldown_ttl = 0,
        .lead_edge_index = kCusumNoEdgeIndex,
        .last_alarm_edge_index = kCusumNoEdgeIndex,
        .is_occupied = true,
    };
    return entry;
  }

  // Updates `state` from one non-repetition backup step. Returns true if a
  // change-point alarm fired on this step.
  static bool UpdateState(HotChangePointState& state,
                          const CusumBackupInput& input,
                          const CusumParams& params) {
    const float q_new = std::clamp(input.incoming_q, -1.0f, 1.0f);
    const float edge_delta_q = std::abs(q_new - input.old_edge_q);
    // At a MAX node, discovering a bad non-leader move never lowers the node's
    // value: only the visit leader can trigger downward collapse (cusum_neg) or
    // pull q_eff downward, while an upward breakthrough (cusum_pos) requires
    // either the leader or a mature rival (visits >= kCusumRivalMinVisits).
    const bool is_mature_rival =
        !input.is_leader_edge &&
        input.new_edge_visits_count >= kCusumRivalMinVisits;
    const bool can_trigger_up = input.is_leader_edge || is_mature_rival;
    const bool can_trigger_down = input.is_leader_edge;
    const bool is_meaningful =
        (can_trigger_up && edge_delta_q >= kCusumMinEdgeDelta) ||
        (input.is_leader_edge &&
         input.new_edge_visits_count >= kCusumRivalMinVisits) ||
        (input.is_child_alarm && can_trigger_up);

    bool is_alarm_triggered = false;
    if (is_meaningful && state.cooldown_ttl == 0) {
      const float innovation = q_new - state.q_slow;
      if (can_trigger_up) {
        state.cusum_pos =
            std::max(0.0f, state.cusum_pos + innovation - params.drift);
      }
      if (can_trigger_down) {
        state.cusum_neg =
            std::max(0.0f, state.cusum_neg - innovation - params.drift);
      }

      const bool is_cusum_fired =
          (can_trigger_up && state.cusum_pos > params.threshold) ||
          (can_trigger_down && state.cusum_neg > params.threshold);
      const bool is_leader_swap_fired =
          input.is_leader_edge && !input.is_incremental &&
          input.old_edge_visits_count > 0 &&
          params.leader_swap_threshold > 0.0f &&
          edge_delta_q >= params.leader_swap_threshold;

      if (is_cusum_fired || is_leader_swap_fired) {
        is_alarm_triggered = true;
      }
    }

    if (is_alarm_triggered) {
      state.q_eff = std::clamp((1.0f - kCusumResetWeight) * state.q_eff +
                                   kCusumResetWeight * q_new,
                               -1.0f, 1.0f);
      state.visits_post_count = kCusumPostResetVisits;
      state.q_slow = state.q_eff;
      state.cusum_pos = 0.0f;
      state.cusum_neg = 0.0f;
      state.alarm_ttl = kCusumAlarmDuration;
      state.cooldown_ttl = kCusumCooldownVisits;
      state.last_alarm_edge_index = input.edge_index;
      state.last_alarm_edge_q_eff = q_new;
      return true;
    }

    if (input.is_leader_edge || (is_mature_rival && q_new > state.q_eff)) {
      const float alpha = std::max(
          kCusumMinAlpha,
          1.0f / (1.0f + static_cast<float>(state.visits_post_count)));
      state.q_eff =
          std::clamp(state.q_eff + alpha * (q_new - state.q_eff), -1.0f, 1.0f);
      if (state.visits_post_count < kCusumMaxPostVisits) {
        ++state.visits_post_count;
      }
      const float slow_alpha =
          state.alarm_ttl > 0 ? 0.05f : kCusumSlowAlpha;
      state.q_slow = std::clamp(
          state.q_slow + slow_alpha * (state.q_eff - state.q_slow), -1.0f,
          1.0f);
    }
    if (state.alarm_ttl > 0) {
      --state.alarm_ttl;
      if (state.alarm_ttl == 0) {
        state.last_alarm_edge_index = kCusumNoEdgeIndex;
      } else if (input.edge_index == state.last_alarm_edge_index) {
        state.last_alarm_edge_q_eff = q_new;
      }
    }
    if (state.cooldown_ttl > 0) {
      --state.cooldown_ttl;
    }
    return false;
  }

 private:
  static constexpr size_t BucketIndex(NodeKey key) {
    return static_cast<size_t>((key.hash * 11400714819323198485ull) >> 50);
  }

  std::unique_ptr<HotChangePointState[]> entries_;
  uint32_t generation_ = 0;
};

}  // namespace lczero::lc5

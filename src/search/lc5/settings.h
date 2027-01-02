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

#include <cstdint>

#include "neural/backend.h"
#include "utils/optionsdict.h"
#include "utils/optionsparser.h"

namespace lczero::lc5 {

class Settings {
 public:
  // Power-law collision budget curve (matching dag_classic): 1 visit at or
  // below `scaling_start`, ramping smoothly to `max_visits` at `scaling_end`
  // (`scaling_end <= 0` disables scaling).
  struct CollisionScaling {
    int max_visits = 80'000;
    int scaling_start = 28;
    int scaling_end = 145'000;
    float scaling_power = 1.25f;

    int MaxVisitsFor(uint64_t nodes_count) const;
  };

  struct Resolved {
    int eval_threads;    // Concurrent evaluators.
    int minibatch_size;  // Target NN batch size.
    CollisionScaling collision_scaling;
    float max_out_of_order_evals_factor;
  };

  explicit Settings(const OptionsDict& options);
  static void Populate(OptionsParser* options);
  // Fills automatic (zero) sizes from the backend and validates them.
  Resolved Resolve(const BackendAttributes& backend) const;

  // Earlier positions hashed into a NodeKey.
  int history_key_length() const { return history_key_length_; }
  // Rule50 plies strictly below this threshold normalize to 0 in a NodeKey.
  int rule50_key_threshold() const { return rule50_key_threshold_; }
  int64_t move_overhead_ms() const { return move_overhead_ms_; }
  float smart_pruning_factor() const { return smart_pruning_factor_; }
  bool is_tm_vigilance_enabled() const { return is_tm_vigilance_enabled_; }
  float tm_minimax_alarm_weight() const { return tm_minimax_alarm_weight_; }
  float tm_falling_eval_weight() const { return tm_falling_eval_weight_; }
  float tm_dead_draw_discount() const { return tm_dead_draw_discount_; }
  float tm_decisive_win_q() const { return tm_decisive_win_q_; }
  bool is_abort_round_on_ooo() const { return is_abort_round_on_ooo_; }

 private:
  Resolved configured_;  // As set by the user; zero sizes are automatic.
  int history_key_length_;
  int rule50_key_threshold_;
  int64_t move_overhead_ms_;
  float smart_pruning_factor_;
  bool is_tm_vigilance_enabled_;
  float tm_minimax_alarm_weight_;
  float tm_falling_eval_weight_;
  float tm_dead_draw_discount_;
  float tm_decisive_win_q_;
  bool is_abort_round_on_ooo_;
};

}  // namespace lczero::lc5

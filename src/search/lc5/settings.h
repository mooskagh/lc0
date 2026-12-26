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

#include <cstddef>
#include <cstdint>

#include "neural/backend.h"
#include "search/lc5/store/node_store.h"
#include "search/lc5/time_manager.h"
#include "utils/optionsdict.h"
#include "utils/optionsparser.h"

namespace lczero::lc5 {

class Settings {
 public:
  struct Resolved {
    int threads;                // Visit worker threads.
    int eval_threads;           // Concurrent evaluators (and store threads).
    int minibatch_size;         // Target NN batch size.
    int max_active_visits;      // VisitPool capacity: live visits, hard cap.
    int max_batch_delay_ms;     // Longest wait to fill a partial batch.
    // Retained for CLI compatibility (unused; collisions use MaxCollision*).
    float active_visits_ratio;
    // Maximum temporary ancestor collision visits allowed between completions.
    int max_collision_visits;
    // Maximum collision events allowed between completions.
    int max_collision_events;
    // Tree size where max collision visits starts scaling up from 1.
    int max_collision_visits_scaling_start;
    // Tree size where max collision visits reaches max_collision_visits (0
    // disables scaling).
    int max_collision_visits_scaling_end;
    // Curve exponent for collision visit scaling between start and end.
    float max_collision_visits_scaling_power;
    // Maximum out-of-order completions per batch (as a multiple of
    // minibatch_size) before flushing queued leaves and resetting collisions.
    float max_out_of_order_evals_factor;
    // Graph nodes kept in RAM; 0 means unlimited.
    size_t graph_node_limit;
    // Minimum live-node recall to maintain during proactive idle eviction below
    // the hard limit; 1.0 disables proactive stale eviction.
    float eviction_min_recall;
    // Cold-tier node store kind.
    NodeStoreKind node_store;
  };

  explicit Settings(const OptionsDict& options);
  static void Populate(OptionsParser* options);
  // Fills automatic (zero) sizes from the backend and validates them.
  Resolved Resolve(const BackendAttributes& backend) const;

  // Earlier positions hashed into a NodeKey.
  int history_key_length() const { return history_key_length_; }
  const TimeManager::Config& time_management() const {
    return time_management_;
  }

 private:
  Resolved configured_;  // As set by the user; zero sizes are automatic.
  int history_key_length_;
  TimeManager::Config time_management_;
};

// Computes the scaled collision visit budget for `tree_visits` matching
// classic/dag_classic's scaling curve.
int CalculateCollisionsLeft(uint64_t tree_visits,
                            const Settings::Resolved& settings);

}  // namespace lczero::lc5

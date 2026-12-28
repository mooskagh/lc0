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

#include <atomic>
#include <cstdint>
#include <string>

namespace lczero::lc5 {

// Counters for one search run. A "high water" metric is the largest value the
// quantity ever reached during the run (see RaiseHighWater), not a current
// value or a sum.
struct Metrics {
  std::atomic<uint64_t> visits_completed{0};
  std::atomic<uint64_t> batches_completed{0};
  std::atomic<uint64_t> terminal_visits{0};
  // Visits that backed up a proven node's value (StickyEndgames).
  std::atomic<uint64_t> proven_visits{0};
  // Visits that ended at a two-fold repetition inside the search.
  std::atomic<uint64_t> two_fold_visits{0};
  std::atomic<uint64_t> selection_node_steps{0};
  std::atomic<uint64_t> backup_node_steps{0};
  std::atomic<uint64_t> graph_nodes_created{0};
  std::atomic<uint64_t> cache_hits{0};
  std::atomic<uint64_t> nn_evaluations{0};
  std::atomic<uint64_t> evaluation_batches{0};
  // NN batches run below the minibatch size (e.g. idle-eval early exit,
  // collision/OOO budget exhaustion, or search start/end).
  std::atomic<uint64_t> partial_batches_count{0};
  // Longest path of a completed visit (UCI depth) and of any selection (UCI
  // seldepth).
  std::atomic<uint64_t> max_depth{0};
  std::atomic<uint64_t> max_selected_depth{0};
  // Eval batches in flight across all workers.
  std::atomic<uint64_t> batches_in_flight_high_water{0};
  // Leaf insertions skipped because the node was already materialized.
  std::atomic<uint64_t> publications_rejected{0};
  // Bundled batch-gatherer collision and out-of-order statistics.
  std::atomic<uint64_t> collision_events{0};
  std::atomic<uint64_t> collision_visits{0};
  std::atomic<uint64_t> out_of_order_visits{0};
  // Root selection steps and those with active horizon-parity drift credit.
  std::atomic<uint64_t> root_selections{0};
  std::atomic<uint64_t> root_drift_active_selections{0};

  std::string Format(size_t graph_nodes_count, size_t active_leaves_count,
                     size_t queued_batches_count) const;
};

template <typename T, typename U>
void RaiseHighWater(std::atomic<T>& target, U value) {
  T old = target.load(std::memory_order_relaxed);
  while (old < static_cast<T>(value)) {
    if (target.compare_exchange_weak(old, static_cast<T>(value),
                                     std::memory_order_relaxed)) {
      return;
    }
  }
}

// Non-atomic per-batch accumulator flushed once per batch to `Metrics` to
// avoid per-visit atomic RMW instructions on the hot path. Depth high-waters
// (`max_depth`, `max_selected_depth`) are cached locally and published to the
// target immediately only when a new record is reached so live UCI info updates
// promptly during long batches.
class LocalMetrics {
 public:
  explicit LocalMetrics(Metrics& target)
      : target_(target),
        max_depth_(target.max_depth.load(std::memory_order_relaxed)),
        max_selected_depth_(
            target.max_selected_depth.load(std::memory_order_relaxed)) {}
  ~LocalMetrics() { Flush(); }

  LocalMetrics(const LocalMetrics&) = delete;
  LocalMetrics& operator=(const LocalMetrics&) = delete;

  void RecordDepth(size_t depth) {
    if (depth > max_depth_) {
      max_depth_ = depth;
      RaiseHighWater(target_.max_depth, depth);
    }
  }

  void RecordSelectedDepth(size_t depth) {
    if (depth > max_selected_depth_) {
      max_selected_depth_ = depth;
      RaiseHighWater(target_.max_selected_depth, depth);
    }
  }

  void Flush() {
    const auto flush = [](std::atomic<uint64_t>& dst, uint64_t& delta) {
      if (delta > 0) {
        dst.fetch_add(delta, std::memory_order_relaxed);
        delta = 0;
      }
    };
    flush(target_.terminal_visits, terminal_visits_count);
    flush(target_.proven_visits, proven_visits_count);
    flush(target_.two_fold_visits, two_fold_visits_count);
    flush(target_.selection_node_steps, selection_node_steps_count);
    flush(target_.backup_node_steps, backup_node_steps_count);
    flush(target_.graph_nodes_created, graph_nodes_created_count);
    flush(target_.publications_rejected, publications_rejected_count);
    flush(target_.collision_events, collision_events_count);
    flush(target_.collision_visits, collision_visits_count);
    flush(target_.out_of_order_visits, out_of_order_visits_count);
    flush(target_.root_selections, root_selections_count);
    flush(target_.root_drift_active_selections,
          root_drift_active_selections_count);
  }

  uint64_t terminal_visits_count = 0;
  uint64_t proven_visits_count = 0;
  uint64_t two_fold_visits_count = 0;
  uint64_t selection_node_steps_count = 0;
  uint64_t backup_node_steps_count = 0;
  uint64_t graph_nodes_created_count = 0;
  uint64_t publications_rejected_count = 0;
  uint64_t collision_events_count = 0;
  uint64_t collision_visits_count = 0;
  uint64_t out_of_order_visits_count = 0;
  uint64_t root_selections_count = 0;
  uint64_t root_drift_active_selections_count = 0;

 private:
  Metrics& target_;
  uint64_t max_depth_ = 0;
  uint64_t max_selected_depth_ = 0;
};

}  // namespace lczero::lc5

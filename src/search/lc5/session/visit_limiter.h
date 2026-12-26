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

#include <absl/synchronization/mutex.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <vector>

#include "search/lc5/metrics.h"

namespace lczero::lc5 {

// Admission control for one search session: grants visit permits up to the
// node budget and hard in-flight cap, supports budget refunds for collided
// visits, and coordinates wakeups for both slot-limited and collision-paused
// workers across threads.
class VisitLimiter {
 public:
  struct Config {
    size_t workers;
    // Maximum visits in flight at once (at most the visit pool's capacity).
    size_t max_active_visits;
    // Admissions allowed in total: the node budget.
    uint64_t node_limit;
  };
  VisitLimiter(const Config& config, Metrics& metrics);
  uint64_t node_limit() const { return node_limit_.load(); }
  // Lowers node_limit() (currently only to 1 until the root is materialized).
  void CapNodeLimit(uint64_t limit);

  bool IsStopping() const { return stopping_.load(); }
  const std::atomic<bool>& stopping() const { return stopping_; }
  // Sets IsStopping() to cancel in-flight work and close visit admission.
  void Stop();

  // Monotonic counter incremented on every non-refund visit release or
  // NotifyProgress() call (and Stop()). Used by PauseForProgress to avoid lost
  // wakeups when a worker pauses after exhausting its collision budget.
  uint64_t completion_epoch() const {
    return completion_epoch_.load(std::memory_order_acquire);
  }

  // Grants up to `count` in-flight visit permits; if 0 are granted due to the
  // in-flight or budget limit, marks `worker` as waiting for a slot.
  size_t TryAcquireVisits(size_t worker, size_t count);
  // If `!IsStopping()` and `completion_epoch()` still equals `observed_epoch`,
  // marks `worker` as waiting for progress and returns true; otherwise returns
  // false so the caller immediately resets collisions and retries.
  bool PauseForProgress(size_t worker, uint64_t observed_epoch);
  // Returns `count` in-flight visit permits previously granted by
  // TryAcquireVisits. When `is_refund_budget` is true (collided visit), also
  // refunds `count` to the node budget without advancing `completion_epoch_`;
  // otherwise advances `completion_epoch_`. Returns the resulting
  // `completion_epoch_`.
  uint64_t ReleaseVisits(size_t count, bool is_refund_budget = false);
  // True when all visits allowed by `node_limit_` have already been admitted.
  bool IsBudgetExhausted() const;
  // Advances `completion_epoch_` when graph progress occurs without releasing
  // a visit (e.g. a node restored from the cold store).
  void NotifyProgress();
  // Returns waiting workers to wake (all progress-waiting workers when
  // `is_progress_made` is true, plus slot-waiting workers up to available
  // capacity in round-robin order) and clears their waiting flags.
  std::vector<size_t> TakeWorkersToWake(bool is_progress_made = true);

 private:
  bool IsAdmissionClosedLocked() const ABSL_EXCLUSIVE_LOCKS_REQUIRED(mutex_);

  const Config config_;
  Metrics& metrics_;

  // Guards admission, stop, and completion epoch handshakes together.
  mutable absl::Mutex mutex_;
  // Written under mutex_, read anywhere.
  std::atomic<uint64_t> node_limit_;
  // All non-refunded visits admitted in this session.
  uint64_t total_admitted_count_ ABSL_GUARDED_BY(mutex_) = 0;
  // Currently held in-flight visit permits.
  std::atomic<size_t> active_visits_{0};
  // Incremented under mutex_ on every non-refund completion, restore, or Stop.
  std::atomic<uint64_t> completion_epoch_{0};
  // Per worker: waiting for a pool slot or refunded budget permit.
  std::vector<bool> worker_waiting_for_slot_ ABSL_GUARDED_BY(mutex_);
  // Per worker: paused after exhausting its collision budget until progress.
  std::vector<bool> worker_waiting_for_progress_ ABSL_GUARDED_BY(mutex_);
  // Where TakeWorkersToWake starts its round-robin scan for slot waiters.
  size_t next_worker_to_wake_ ABSL_GUARDED_BY(mutex_) = 0;
  // Written under mutex_, read anywhere.
  std::atomic<bool> stopping_{false};
};

}  // namespace lczero::lc5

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
// node budget and in-flight limit, and tracks workers waiting for capacity.
class VisitLimiter {
 public:
  struct Config {
    size_t workers;
    // Maximum visits in flight at once (at most the visit pool's capacity).
    size_t max_active_visits;
    // Maximum non-waiter visits in flight at once; 0 defaults to
    // max_active_visits.
    size_t max_active_leaves = 0;
    // Admissions allowed in total: the node budget.
    uint64_t node_limit;
    // Root visits before the search, for GetWaiterLimit.
    uint64_t root_visits_at_start;
    float active_visits_ratio;
  };
  VisitLimiter(const Config& config, Metrics& metrics);
  uint64_t node_limit() const { return node_limit_.load(); }
  uint64_t root_visits_at_start() const { return config_.root_visits_at_start; }
  // Lowers node_limit() to at most `limit` (e.g. 1 when stopping before the
  // root is materialized).
  void CapNodeLimit(uint64_t limit);

  // Lock-free; for the hot path.
  bool IsStopping() const { return stopping_.load(); }
  const std::atomic<bool>& stopping() const { return stopping_; }
  // Closes admission of new visits.
  void Stop();

  // Grants up to `count` in-flight visit permits; if blocked by the in-flight
  // or waiter limit, marks `worker` as waiting for TakeWorkersToWake.
  size_t TryAcquireVisits(size_t worker, size_t count);
  // Returns `count` in-flight visit permits previously granted by
  // TryAcquireVisits.
  void ReleaseVisits(size_t count);
  // Cancels `count` previously admitted visits without consuming node budget,
  // returning both their in-flight and total-admission permits.
  void CancelAdmittedVisits(size_t count);
  // Tracks visits parked as collision waiters on in-flight materializations.
  void AddWaiters(size_t count);
  void ReleaseWaiters(size_t count);
  // Returns waiting workers to wake (up to one per free in-flight slot,
  // round-robin) and clears their waiting flag.
  std::vector<size_t> TakeWorkersToWake();

 private:
  // Tree size up to which at most 1 collision waiter is allowed, matching
  // classic's MaxCollisionVisitsScalingStart.
  static constexpr uint64_t kWaiterScalingStartVisits = 28;

  // Returns the max number of collision waiters allowed now. Grows with the
  // tree size (as classic grows its collision limit), so forced lines flush
  // promptly without starving non-colliding leaf batches on small trees.
  size_t GetWaiterLimit() const;
  size_t GetAvailableInFlightSlots(size_t active_visits,
                                   size_t active_waiters) const;
  bool IsAdmissionClosedLocked() const ABSL_EXCLUSIVE_LOCKS_REQUIRED(mutex_);

  const Config config_;
  Metrics& metrics_;

  // Guards admission and stop together: no visit is admitted after a stop.
  absl::Mutex mutex_;
  // Written under mutex_, read anywhere.
  std::atomic<uint64_t> node_limit_;
  // All visits admitted in this session (not just in flight).
  uint64_t total_admitted_count_ ABSL_GUARDED_BY(mutex_) = 0;
  // Currently held in-flight visit permits.
  std::atomic<size_t> active_visits_{0};
  // Currently parked collision waiters across open materializations.
  std::atomic<size_t> active_waiters_{0};
  // Per worker: whether it is waiting for an in-flight or waiter slot.
  std::vector<bool> worker_waiting_ ABSL_GUARDED_BY(mutex_);
  // Where TakeWorkersToWake starts its round-robin scan.
  size_t next_worker_to_wake_ ABSL_GUARDED_BY(mutex_) = 0;
  // Written under mutex_, read anywhere.
  std::atomic<bool> stopping_{false};
};

}  // namespace lczero::lc5

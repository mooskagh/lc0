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

#include "search/lc5/session/visit_limiter.h"

#include <algorithm>
#include <cassert>

namespace lczero::lc5 {

VisitLimiter::VisitLimiter(const Config& config, Metrics& metrics)
    : config_(config),
      metrics_(metrics),
      node_limit_(config.node_limit),
      worker_waiting_for_slot_(config.workers, false),
      worker_waiting_for_progress_(config.workers, false) {}

void VisitLimiter::CapNodeLimit(uint64_t limit) {
  absl::MutexLock lock(mutex_);
  node_limit_.store(std::min(node_limit_.load(), limit));
}

void VisitLimiter::Stop() {
  absl::MutexLock lock(mutex_);
  stopping_.store(true);
  completion_epoch_.fetch_add(1, std::memory_order_release);
}

size_t VisitLimiter::TryAcquireVisits(size_t worker, size_t count) {
  absl::MutexLock lock(mutex_);
  worker_waiting_for_slot_[worker] = false;
  if (IsStopping() || count == 0) return 0;

  const size_t active_visits = active_visits_.load();
  const size_t available_visit_slots =
      active_visits < config_.max_active_visits
          ? config_.max_active_visits - active_visits
          : 0;
  const uint64_t limit = node_limit_.load();
  const uint64_t remaining_budget =
      total_admitted_count_ < limit ? limit - total_admitted_count_ : 0;
  const size_t granted = static_cast<size_t>(
      std::min<uint64_t>({count, available_visit_slots, remaining_budget}));

  if (granted > 0) {
    const size_t new_active = active_visits_.fetch_add(granted) + granted;
    total_admitted_count_ += granted;
    metrics_.visits_admitted.fetch_add(granted);
    RaiseHighWater(metrics_.active_visits_high_water, new_active);
  } else if (!IsStopping()) {
    // Shares mutex_ with TakeWorkersToWake, so it cannot miss a release or
    // budget refund.
    worker_waiting_for_slot_[worker] = true;
  }
  return granted;
}

bool VisitLimiter::PauseForProgress(size_t worker, uint64_t observed_epoch) {
  absl::MutexLock lock(mutex_);
  if (IsStopping() ||
      completion_epoch_.load(std::memory_order_relaxed) != observed_epoch) {
    return false;
  }
  worker_waiting_for_progress_[worker] = true;
  return true;
}

uint64_t VisitLimiter::ReleaseVisits(size_t count, bool is_refund_budget) {
  absl::MutexLock lock(mutex_);
  const size_t prev = active_visits_.fetch_sub(count);
  assert(prev >= count);
  (void)prev;
  if (is_refund_budget) {
    assert(total_admitted_count_ >= count);
    total_admitted_count_ -= count;
    metrics_.visits_admitted.fetch_sub(count);
    return completion_epoch_.load(std::memory_order_relaxed);
  }
  return completion_epoch_.fetch_add(1, std::memory_order_release) + 1;
}

bool VisitLimiter::IsBudgetExhausted() const {
  absl::MutexLock lock(mutex_);
  return total_admitted_count_ >= node_limit_.load();
}

void VisitLimiter::NotifyProgress() {
  absl::MutexLock lock(mutex_);
  completion_epoch_.fetch_add(1, std::memory_order_release);
}

std::vector<size_t> VisitLimiter::TakeWorkersToWake(bool is_progress_made) {
  absl::MutexLock lock(mutex_);
  if (IsStopping()) return {};

  std::vector<size_t> wake;
  if (is_progress_made) {
    for (size_t w = 0; w < config_.workers; ++w) {
      if (worker_waiting_for_progress_[w]) {
        worker_waiting_for_progress_[w] = false;
        worker_waiting_for_slot_[w] = false;
        wake.push_back(w);
      }
    }
  }

  const size_t active_visits = active_visits_.load();
  if (!IsAdmissionClosedLocked() && active_visits < config_.max_active_visits) {
    const size_t max_slot_wakes = config_.max_active_visits - active_visits;
    size_t slot_wakes_count = 0;
    for (size_t i = 0, w = next_worker_to_wake_;
         i < config_.workers && slot_wakes_count < max_slot_wakes;
         ++i, w = (w + 1) % config_.workers) {
      if (worker_waiting_for_slot_[w]) {
        worker_waiting_for_slot_[w] = false;
        wake.push_back(w);
        ++slot_wakes_count;
        next_worker_to_wake_ = (w + 1) % config_.workers;
      }
    }
  }
  return wake;
}

bool VisitLimiter::IsAdmissionClosedLocked() const {
  return IsStopping() || total_admitted_count_ >= node_limit_.load();
}

}  // namespace lczero::lc5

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
#include <cmath>

namespace lczero::lc5 {

VisitLimiter::VisitLimiter(const Config& config, Metrics& metrics)
    : config_(config),
      metrics_(metrics),
      node_limit_(config.node_limit),
      worker_waiting_(config.workers, false) {}

void VisitLimiter::CapNodeLimit(uint64_t limit) {
  absl::MutexLock lock(mutex_);
  node_limit_.store(std::min(node_limit_.load(), limit));
}

void VisitLimiter::Stop() {
  absl::MutexLock lock(mutex_);
  stopping_.store(true);
}

size_t VisitLimiter::GetActiveVisitLimit() const {
  if (config_.active_visits_ratio <= 0.0f) return config_.max_active_visits;
  const double tree = static_cast<double>(config_.root_visits_at_start +
                                          metrics_.visits_completed.load());
  // Keep parallelism conservative on small trees (<= 1000 visits) to avoid
  // spraying visits across suboptimal moves, then ramp faster above 1000
  // visits so mid-sized STC trees (2k-6k visits) saturate multi-stream GPUs.
  constexpr double kRampKnee = 1'000.0;
  constexpr double kHighTreeRatioMultiplier = 4.0;
  double scaled = tree * config_.active_visits_ratio;
  if (tree > kRampKnee) {
    scaled += (tree - kRampKnee) * config_.active_visits_ratio *
              (kHighTreeRatioMultiplier - 1.0);
  }
  return std::min(config_.max_active_visits,
                  kMinActiveVisits + static_cast<size_t>(scaled));
}

size_t VisitLimiter::GetCollisionWaiterLimit() const {
  if (config_.active_visits_ratio <= 0.0f) return config_.max_active_visits;
  constexpr double kCollisionScalingStart = 28.0;
  constexpr double kCollisionScalingEnd = 145'000.0;
  constexpr double kCollisionScalingPower = 1.5;
  constexpr double kMaxCollisionWaiters = 80'000.0;
  const double tree = static_cast<double>(config_.root_visits_at_start +
                                          metrics_.visits_completed.load());
  if (tree <= kCollisionScalingStart) return 1;
  if (tree >= kCollisionScalingEnd) return config_.max_active_visits;
  const double ratio =
      (tree - kCollisionScalingStart) /
      (kCollisionScalingEnd - kCollisionScalingStart);
  const size_t scaled =
      1 + static_cast<size_t>(std::pow(ratio, kCollisionScalingPower) *
                              kMaxCollisionWaiters);
  return std::min(config_.max_active_visits, scaled);
}

size_t VisitLimiter::TryAcquireVisits(size_t worker, size_t count) {
  absl::MutexLock lock(mutex_);
  worker_waiting_[worker] = false;
  if (IsAdmissionClosedLocked() || count == 0) return 0;

  const size_t limit = GetActiveVisitLimit();
  const size_t active = active_.load();
  const size_t collision_limit = GetCollisionWaiterLimit();
  const int64_t raw_waiters =
      active_collision_waiters_.load(std::memory_order_acquire);
  const size_t active_waiters =
      raw_waiters > 0 ? static_cast<size_t>(raw_waiters) : 0;
  const size_t collision_headroom =
      active_waiters < collision_limit ? collision_limit - active_waiters : 0;
  const size_t available_slots =
      active < limit ? std::min(limit - active, collision_headroom) : 0;
  const uint64_t remaining_budget = node_limit_.load() - total_admitted_count_;
  const size_t granted = static_cast<size_t>(
      std::min<uint64_t>({count, available_slots, remaining_budget}));

  if (granted > 0) {
    const size_t new_active = active_.fetch_add(granted) + granted;
    total_admitted_count_ += granted;
    metrics_.visits_admitted.fetch_add(granted);
    RaiseHighWater(metrics_.active_visits_high_water, new_active);
  }
  if (granted < count && !IsAdmissionClosedLocked()) {
    // Shares the mutex with the capacity check in TakeWorkersToWake, so
    // it cannot miss a release.
    worker_waiting_[worker] = true;
  }
  return granted;
}

void VisitLimiter::ReleaseVisits(size_t count) {
  const size_t prev = active_.fetch_sub(count);
  assert(prev >= count);
  (void)prev;
}

void VisitLimiter::RecordCollisionWaiterAdded() {
  active_collision_waiters_.fetch_add(1, std::memory_order_acq_rel);
}

void VisitLimiter::RecordCollisionWaitersReleased(size_t count) {
  if (count == 0) return;
  active_collision_waiters_.fetch_sub(static_cast<int64_t>(count),
                                      std::memory_order_acq_rel);
}

std::vector<size_t> VisitLimiter::TakeWorkersToWake() {
  absl::MutexLock lock(mutex_);
  const size_t limit = GetActiveVisitLimit();
  const size_t active = active_.load();
  const size_t collision_limit = GetCollisionWaiterLimit();
  const int64_t raw_waiters =
      active_collision_waiters_.load(std::memory_order_acquire);
  const size_t active_waiters =
      raw_waiters > 0 ? static_cast<size_t>(raw_waiters) : 0;
  if (IsAdmissionClosedLocked() || active >= limit ||
      active_waiters >= collision_limit) {
    return {};
  }

  const size_t wake_budget =
      std::min(limit - active, collision_limit - active_waiters);
  std::vector<size_t> wake;
  for (size_t i = 0, w = next_worker_to_wake_;
       i < config_.workers && wake.size() < wake_budget;
       ++i, w = (w + 1) % config_.workers) {
    if (worker_waiting_[w]) {
      worker_waiting_[w] = false;
      wake.push_back(w);
      next_worker_to_wake_ = (w + 1) % config_.workers;
    }
  }
  return wake;
}

bool VisitLimiter::IsAdmissionClosedLocked() const {
  return IsStopping() || total_admitted_count_ >= node_limit_.load();
}

}  // namespace lczero::lc5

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
#include <limits>

#include "utils/math.h"

namespace lczero::lc5 {
namespace {

VisitLimiter::Config NormalizeConfig(VisitLimiter::Config config) {
  if (config.max_active_leaves == 0 ||
      config.max_active_leaves > config.max_active_visits) {
    config.max_active_leaves = config.max_active_visits;
  }
  return config;
}

}  // namespace

VisitLimiter::VisitLimiter(const Config& config, Metrics& metrics)
    : config_(NormalizeConfig(config)),
      metrics_(metrics),
      node_limit_(config_.node_limit),
      worker_waiting_(config_.workers, false) {}

void VisitLimiter::CapNodeLimit(uint64_t limit) {
  absl::MutexLock lock(mutex_);
  node_limit_.store(std::min(node_limit_.load(), limit));
}

void VisitLimiter::SetRemainingPlayouts(
    std::optional<uint64_t> remaining_playouts) {
  remaining_playouts_.store(
      remaining_playouts.value_or(std::numeric_limits<uint64_t>::max()),
      std::memory_order_relaxed);
}

void VisitLimiter::Stop() {
  absl::MutexLock lock(mutex_);
  stopping_.store(true);
}

size_t VisitLimiter::GetWaiterLimit(uint64_t remaining_budget) const {
  if (config_.active_visits_ratio <= 0.0f) return config_.max_active_visits;
  const size_t max_waiters =
      config_.max_active_visits > config_.max_active_leaves
          ? config_.max_active_visits - config_.max_active_leaves
          : config_.max_active_visits;
  const uint64_t tree_visits =
      config_.root_visits_at_start + metrics_.visits_completed.load();
  const uint64_t remaining_playouts =
      remaining_playouts_.load(std::memory_order_relaxed);
  const uint64_t effective_visits =
      std::min({tree_visits, remaining_budget, remaining_playouts});
  if (effective_visits <= kWaiterScalingStartVisits) {
    return std::min<size_t>(max_waiters, 1);
  }
  const double limit =
      1.0 + std::round(static_cast<double>(effective_visits -
                                           kWaiterScalingStartVisits) *
                       static_cast<double>(config_.active_visits_ratio));
  return static_cast<size_t>(std::min<double>(max_waiters, limit));
}

size_t VisitLimiter::GetAvailableInFlightSlots(size_t active_visits,
                                               size_t active_waiters) const {
  const size_t available_visit_slots =
      active_visits < config_.max_active_visits
          ? config_.max_active_visits - active_visits
          : 0;
  const size_t active_leaves =
      active_visits > active_waiters ? active_visits - active_waiters : 0;
  const size_t available_leaf_slots =
      active_leaves < config_.max_active_leaves
          ? config_.max_active_leaves - active_leaves
          : 0;
  return std::min(available_visit_slots, available_leaf_slots);
}

size_t VisitLimiter::TryAcquireVisits(size_t worker, size_t count) {
  absl::MutexLock lock(mutex_);
  worker_waiting_[worker] = false;
  if (IsStopping() || count == 0) return 0;
  if (IsEvalPipelineFullLocked()) {
    worker_waiting_[worker] = true;
    return 0;
  }

  const size_t active_visits = active_visits_.load();
  const size_t active_waiters = active_waiters_.load();
  const size_t available_in_flight_slots =
      GetAvailableInFlightSlots(active_visits, active_waiters);
  const uint64_t limit = node_limit_.load();
  const uint64_t remaining_budget =
      total_admitted_count_ < limit ? limit - total_admitted_count_ : 0;
  const size_t waiter_limit = GetWaiterLimit(remaining_budget);
  size_t waiter_slack = config_.max_active_visits;
  if (config_.active_visits_ratio > 0.0f) {
    waiter_slack = active_waiters < waiter_limit
                       ? CeilDiv(waiter_limit - active_waiters,
                                 std::max<size_t>(1, config_.workers))
                       : 0;
  }
  const size_t granted = static_cast<size_t>(std::min<uint64_t>(
      {count, available_in_flight_slots, waiter_slack, remaining_budget}));

  if (granted > 0) {
    const size_t new_active = active_visits_.fetch_add(granted) + granted;
    total_admitted_count_ += granted;
    metrics_.visits_admitted.fetch_add(granted);
    RaiseHighWater(metrics_.active_visits_high_water, new_active);
  }
  const bool blocked_on_capacity_or_budget =
      granted == available_in_flight_slots || waiter_slack == 0 ||
      granted == remaining_budget;
  if (granted < count && blocked_on_capacity_or_budget && !IsStopping()) {
    // Shares the mutex with CancelAdmittedVisits, OnEvalBatchFinished, and
    // TakeWorkersToWake, so it cannot miss a release or returned permit.
    worker_waiting_[worker] = true;
  }
  return granted;
}

void VisitLimiter::ReleaseVisits(size_t count) {
  const size_t prev = active_visits_.fetch_sub(count);
  assert(prev >= count);
  (void)prev;
}

void VisitLimiter::CancelAdmittedVisits(size_t count) {
  absl::MutexLock lock(mutex_);
  assert(total_admitted_count_ >= count);
  total_admitted_count_ -= std::min<uint64_t>(total_admitted_count_, count);
  const size_t prev = active_visits_.fetch_sub(count);
  assert(prev >= count);
  (void)prev;
}

void VisitLimiter::AddWaiters(size_t count) {
  active_waiters_.fetch_add(count);
}

void VisitLimiter::ReleaseWaiters(size_t count) {
  const size_t prev = active_waiters_.fetch_sub(count);
  assert(prev >= count);
  (void)prev;
}

void VisitLimiter::OnEvalBatchStarted() {
  absl::MutexLock lock(mutex_);
  ++eval_batches_in_flight_;
}

void VisitLimiter::OnEvalBatchFinished(size_t count) {
  absl::MutexLock lock(mutex_);
  assert(eval_batches_in_flight_ >= count);
  eval_batches_in_flight_ -= std::min(eval_batches_in_flight_, count);
}

std::vector<size_t> VisitLimiter::TakeWorkersToWake() {
  absl::MutexLock lock(mutex_);
  if (IsAdmissionClosedLocked() || IsEvalPipelineFullLocked()) {
    return {};
  }
  const size_t active_visits = active_visits_.load();
  const size_t active_waiters = active_waiters_.load();
  const size_t available_in_flight_slots =
      GetAvailableInFlightSlots(active_visits, active_waiters);
  const uint64_t limit = node_limit_.load();
  const uint64_t remaining_budget =
      total_admitted_count_ < limit ? limit - total_admitted_count_ : 0;
  if (available_in_flight_slots == 0 ||
      active_waiters >= GetWaiterLimit(remaining_budget)) {
    return {};
  }
  const size_t available_slots = static_cast<size_t>(
      std::min<uint64_t>(available_in_flight_slots, remaining_budget));

  std::vector<size_t> wake;
  for (size_t i = 0, w = next_worker_to_wake_;
       i < config_.workers && wake.size() < available_slots;
       ++i, w = (w + 1) % config_.workers) {
    if (worker_waiting_[w]) {
      worker_waiting_[w] = false;
      wake.push_back(w);
      next_worker_to_wake_ = (w + 1) % config_.workers;
    }
  }
  return wake;
}

bool VisitLimiter::IsEvalPipelineFullLocked() const {
  return config_.max_eval_batches_in_flight > 0 &&
         eval_batches_in_flight_ >= config_.max_eval_batches_in_flight;
}

bool VisitLimiter::IsAdmissionClosedLocked() const {
  return IsStopping() || total_admitted_count_ >= node_limit_.load();
}

}  // namespace lczero::lc5

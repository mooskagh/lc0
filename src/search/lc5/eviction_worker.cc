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

#include "search/lc5/eviction_worker.h"

#include <absl/time/time.h>

#include <algorithm>
#include <cstddef>

namespace lczero::lc5 {
namespace {

constexpr size_t kMaxEvictionBatch = 16'384;
constexpr absl::Duration kStallBackoff = absl::Milliseconds(10);

bool HasStaleLimit(const EvictionWorker::Target& target) {
  return target.min_recall > 0.0f && target.min_recall < 1.0f;
}

}  // namespace

EvictionWorker::EvictionWorker(Target target) : target_(target) {}

EvictionWorker::~EvictionWorker() {
  {
    absl::MutexLock lock(mutex_);
    shutdown_ = true;
  }
  if (thread_.joinable()) thread_.join();
}

void EvictionWorker::Start() {
  if (thread_.joinable() || target_.algorithm == nullptr ||
      (target_.max_graph_size == 0 && !HasStaleLimit(target_))) {
    return;
  }
  thread_ = std::thread(&EvictionWorker::RunBlocking, this);
}

void EvictionWorker::SetSearchInactive() {
  absl::MutexLock lock(mutex_);
  is_search_active_ = false;
  if (in_flight_ && target_.metrics != nullptr) {
    const auto done = [&] {
      mutex_.AssertReaderHeld();
      return !in_flight_;
    };
    mutex_.Await(absl::Condition(&done));
  }
}

void EvictionWorker::Notify() {
  if (!wake_armed_.load(std::memory_order_seq_cst) ||
      !wake_armed_.exchange(false, std::memory_order_acq_rel)) {
    return;
  }
  absl::MutexLock lock(mutex_);
  wake_pending_ = true;
}

void EvictionWorker::RunBlocking() {
  RunActiveLoop();
  RunIdleEviction();
}

void EvictionWorker::RunActiveLoop() {
  const size_t high = target_.max_graph_size;
  const size_t low = high - high / 10;
  bool is_draining = false;

  for (;;) {
    size_t nodes_to_drain = 0;
    {
      absl::MutexLock lock(mutex_);
      const auto wake = [&] {
        mutex_.AssertReaderHeld();
        return shutdown_ || !is_search_active_ || wake_pending_;
      };
      const auto plan = [&] {
        if (high == 0) return false;
        const size_t size = target_.algorithm->GetGraphSize();
        if (size > low && (is_draining || size > high)) {
          is_draining = true;
          nodes_to_drain = size - low;
          return true;
        }
        is_draining = false;
        return false;
      };

      for (;;) {
        if (shutdown_ || !is_search_active_) return;
        wake_pending_ = false;
        if (plan()) break;

        wake_armed_.store(true, std::memory_order_seq_cst);
        const bool ready = plan();
        if (!ready) mutex_.Await(absl::Condition(&wake));
        wake_armed_.store(false, std::memory_order_relaxed);
        if (ready) break;
      }
      in_flight_ = true;
    }

    const size_t evicted = target_.algorithm->Evict(
        target_.store, std::min(nodes_to_drain, kMaxEvictionBatch),
        target_.keep, target_.metrics);
    if (evicted == 0 || evicted >= nodes_to_drain) is_draining = false;

    {
      absl::MutexLock lock(mutex_);
      in_flight_ = false;
      if (evicted == 0) {
        const auto stop = [&] {
          mutex_.AssertReaderHeld();
          return shutdown_ || !is_search_active_;
        };
        mutex_.AwaitWithTimeout(absl::Condition(&stop), kStallBackoff);
      }
    }
  }
}

void EvictionWorker::RunIdleEviction() {
  const auto is_shutdown = [&] {
    absl::MutexLock lock(mutex_);
    return shutdown_;
  };

  if (const size_t limit = target_.max_graph_size; limit > 0) {
    const size_t target_size = limit - limit / 5;
    while (!is_shutdown()) {
      const size_t size = target_.algorithm->GetGraphSize();
      if (size <= target_size) break;
      const size_t batch = std::min(size - target_size, kMaxEvictionBatch);
      if (target_.algorithm->Evict(target_.store, batch, target_.keep,
                                   /*metrics=*/nullptr) == 0) {
        return;
      }
    }
  }

  if (HasStaleLimit(target_)) {
    while (!is_shutdown()) {
      if (target_.algorithm->EvictStale(target_.store, kMaxEvictionBatch,
                                        target_.keep, target_.min_recall,
                                        /*metrics=*/nullptr) == 0) {
        return;
      }
    }
  }
}

}  // namespace lczero::lc5

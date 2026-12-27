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
#include <atomic>
#include <cstddef>

namespace lczero::lc5 {
namespace {

constexpr size_t kMaxEvictionBatch = 16'384;
constexpr absl::Duration kStallBackoff = absl::Milliseconds(10);

}  // namespace

EvictionWorker::EvictionWorker(Target target) : target_(target) {}

EvictionWorker::~EvictionWorker() { Stop(); }

void EvictionWorker::Stop() {
  {
    absl::MutexLock lock(mutex_);
    is_stopping_.store(true, std::memory_order_release);
  }
  if (thread_.joinable()) thread_.join();
}

void EvictionWorker::StartActiveSearchEviction() {
  Stop();
  if (target_.algorithm == nullptr || target_.max_graph_size == 0) return;
  {
    absl::MutexLock lock(mutex_);
    is_stopping_.store(false, std::memory_order_release);
    notified_ = false;
  }
  thread_ = std::thread(&EvictionWorker::RunActiveLoop, this);
}

void EvictionWorker::StartIdleEviction() {
  Stop();
  if (target_.algorithm == nullptr ||
      (target_.max_graph_size == 0 &&
       target_.root_fp == kWildcardReachabilityFp)) {
    return;
  }
  {
    absl::MutexLock lock(mutex_);
    is_stopping_.store(false, std::memory_order_release);
  }
  thread_ = std::thread(&EvictionWorker::RunIdleEviction, this);
}

void EvictionWorker::Notify() {
  // Dekker handshake with RunActiveLoop: order the caller's prior relaxed
  // graph-size increment (e.g. GameGraph::InsertNode's `size_.fetch_add`)
  // before reading `is_waiting_`. Paired with the seq_cst fence in
  // RunActiveLoop between `is_waiting_.store(true)` and `plan()`.
  std::atomic_thread_fence(std::memory_order_seq_cst);
  if (!is_waiting_.load(std::memory_order_relaxed) ||
      !is_waiting_.exchange(false, std::memory_order_acq_rel)) {
    return;
  }
  absl::MutexLock lock(mutex_);
  notified_ = true;
}

void EvictionWorker::RunActiveLoop() {
  const auto is_stopped = [&] {
    mutex_.AssertReaderHeld();
    return is_stopping_.load(std::memory_order_relaxed);
  };
  const auto should_wake = [&] {
    mutex_.AssertReaderHeld();
    return is_stopping_.load(std::memory_order_relaxed) || notified_;
  };

  const size_t high = target_.max_graph_size;
  const size_t low = high - high / 10;
  bool is_draining = false;

  for (;;) {
    size_t nodes_to_drain = 0;
    {
      absl::MutexLock lock(mutex_);
      const auto plan = [&]() -> size_t {
        const size_t size = target_.algorithm->GetGraphSize();
        if (size > high || (is_draining && size > low)) {
          is_draining = true;
          return size - low;
        }
        is_draining = false;
        return 0;
      };

      for (;;) {
        if (is_stopping_.load(std::memory_order_relaxed)) return;
        notified_ = false;
        nodes_to_drain = plan();
        if (nodes_to_drain > 0) break;

        is_waiting_.store(true, std::memory_order_relaxed);
        // Dekker handshake with Notify(): order publishing `is_waiting_`
        // before re-reading the relaxed graph size inside `plan()`.
        std::atomic_thread_fence(std::memory_order_seq_cst);
        nodes_to_drain = plan();
        if (nodes_to_drain == 0) mutex_.Await(absl::Condition(&should_wake));
        is_waiting_.store(false, std::memory_order_relaxed);
        if (nodes_to_drain > 0) break;
      }
    }

    const size_t evicted = target_.algorithm->Evict(
        std::min(nodes_to_drain, kMaxEvictionBatch), target_.keep,
        target_.root_fp, target_.metrics);
    if (evicted == 0 || evicted >= nodes_to_drain) is_draining = false;

    if (evicted == 0) {
      absl::MutexLock lock(mutex_);
      mutex_.AwaitWithTimeout(absl::Condition(&is_stopped), kStallBackoff);
    }
  }
}

void EvictionWorker::RunIdleEviction() {
  const auto is_stopped = [&] {
    return is_stopping_.load(std::memory_order_acquire);
  };

  // Drop provably unreachable nodes (and compact sparse shards) first so dead
  // subtrees never force eviction of live nodes during the 80% size trim.
  if (target_.root_fp != kWildcardReachabilityFp) {
    while (!is_stopped()) {
      if (target_.algorithm->EvictUnreachable(
              kMaxEvictionBatch, target_.keep, target_.root_fp,
              /*metrics=*/nullptr, is_stopping_) == 0) {
        break;
      }
    }
  }

  if (const size_t limit = target_.max_graph_size; limit > 0) {
    const size_t target_size = limit - limit / 5;
    while (!is_stopped()) {
      const size_t size = target_.algorithm->GetGraphSize();
      if (size <= target_size) break;
      const size_t batch = std::min(size - target_size, kMaxEvictionBatch);
      if (target_.algorithm->Evict(batch, target_.keep, target_.root_fp,
                                   /*metrics=*/nullptr) == 0) {
        return;
      }
    }
  }
}

}  // namespace lczero::lc5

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

#include <atomic>

#include "search/lc5/search_algorithm.h"

namespace lczero::lc5 {

EvictionWorker::EvictionWorker()
    : thread_(&EvictionWorker::RunLoopBlocking, this) {}

EvictionWorker::~EvictionWorker() {
  {
    absl::MutexLock lock(mutex_);
    is_stopping_ = true;
    target_ = {};
    is_interrupt_requested_.store(true, std::memory_order_release);
  }
  if (thread_.joinable()) thread_.join();
}

void EvictionWorker::SetTarget(Target target) {
  absl::MutexLock lock(mutex_);
  if (target == target_) return;
  PauseLocked();
  target_ = target;
  if (target_.algorithm == nullptr) return;
  if (target_.root_fp == kWildcardReachabilityFp) {
    swept_ = {};
    return;
  }
  const SweepKey key{target_.algorithm, target_.root_fp};
  if (key == swept_) return;
  // An empty graph has no unreachable nodes, and subsequent search insertions
  // under `target_` are all reachable from `target_.root_fp`.
  swept_ = target_.algorithm->GetGraphSize() == 0 ? key : SweepKey{};
}

void EvictionWorker::Pause() {
  absl::MutexLock lock(mutex_);
  PauseLocked();
}

void EvictionWorker::Reset() {
  absl::MutexLock lock(mutex_);
  PauseLocked();
  swept_ = {};
}

bool EvictionWorker::HasPendingWorkLocked() const {
  return target_.algorithm != nullptr &&
         target_.root_fp != kWildcardReachabilityFp &&
         SweepKey{target_.algorithm, target_.root_fp} != swept_;
}

void EvictionWorker::PauseLocked() {
  target_ = {};
  is_interrupt_requested_.store(true, std::memory_order_release);
  const auto is_idle = [this] {
    mutex_.AssertHeld();
    return !is_sweeping_;
  };
  mutex_.Await(absl::Condition(&is_idle));
}

void EvictionWorker::RunLoopBlocking() {
  const auto has_work_or_stop = [this] {
    mutex_.AssertHeld();
    return is_stopping_ || HasPendingWorkLocked();
  };

  for (;;) {
    Target target{};
    {
      absl::MutexLock lock(mutex_);
      mutex_.Await(absl::Condition(&has_work_or_stop));
      if (is_stopping_) return;
      target = target_;
      is_sweeping_ = true;
      is_interrupt_requested_.store(false, std::memory_order_relaxed);
    }

    target.algorithm->EvictUnreachable(target.keep, target.root_fp,
                                       is_interrupt_requested_);

    {
      absl::MutexLock lock(mutex_);
      is_sweeping_ = false;
      if (!is_interrupt_requested_.load(std::memory_order_relaxed)) {
        swept_ = {target.algorithm, target.root_fp};
      }
    }
  }
}

}  // namespace lczero::lc5

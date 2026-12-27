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

#include <absl/base/thread_annotations.h>
#include <absl/synchronization/mutex.h>

#include <atomic>
#include <cstdint>
#include <thread>

#include "search/lc5/graph/key.h"
#include "search/lc5/search_algorithm.h"

namespace lczero::lc5 {

// Persistent background worker that sweeps provably unreachable nodes from the
// search graph whenever the search root's reachability fingerprint advances.
class EvictionWorker {
 public:
  struct Target {
    SearchAlgorithm* algorithm = nullptr;
    NodeKey keep{};                              // Protected root key.
    uint64_t root_fp = kWildcardReachabilityFp;  // Root reachability FP.

    bool operator==(const Target&) const = default;
  };

  EvictionWorker();
  ~EvictionWorker();

  EvictionWorker(const EvictionWorker&) = delete;
  EvictionWorker& operator=(const EvictionWorker&) = delete;

  // Sets the active eviction target. If `target` differs from the current
  // target, interrupts and waits for any in-progress sweep before returning.
  void SetTarget(Target target);
  // Clears the active target and waits for any in-progress sweep to finish,
  // preserving the record of the last completed sweep.
  void Pause();
  // Like Pause(), and also forgets the last completed sweep (call before
  // clearing or replacing the graph).
  void Reset();

 private:
  struct SweepKey {
    SearchAlgorithm* algorithm = nullptr;
    uint64_t root_fp = kWildcardReachabilityFp;

    bool operator==(const SweepKey&) const = default;
  };

  bool HasPendingWorkLocked() const ABSL_EXCLUSIVE_LOCKS_REQUIRED(mutex_);
  void PauseLocked() ABSL_EXCLUSIVE_LOCKS_REQUIRED(mutex_);
  void RunLoopBlocking();

  absl::Mutex mutex_;
  Target target_ ABSL_GUARDED_BY(mutex_){};
  SweepKey swept_ ABSL_GUARDED_BY(mutex_){};
  bool is_sweeping_ ABSL_GUARDED_BY(mutex_) = false;
  bool is_stopping_ ABSL_GUARDED_BY(mutex_) = false;
  std::atomic<bool> is_interrupt_requested_{false};
  std::thread thread_;
};

}  // namespace lczero::lc5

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
#include <absl/time/time.h>

#include <cassert>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <span>
#include <utility>
#include <vector>

#include "neural/backend.h"
#include "search/lc5/graph/key.h"
#include "search/lc5/graph/node_eval.h"
#include "search/lc5/search_algorithm.h"

namespace lczero::lc5 {

// One unmaterialized leaf queued by SearchSession for NN evaluation.
// Path steps are stored contiguously in GatheredBatch::path_steps and indexed
// by (path_offset, path_length) to avoid per-leaf path heap allocations.
struct GatheredLeaf {
  NodeEval eval{};
  NodeKey key{};
  uint64_t reachability_fp = kWildcardReachabilityFp;
  TwoFoldContext two_fold{};
  uint32_t path_offset = 0;
  uint32_t path_length = 0;
  bool is_root = false;
};

// Whole batch collected by SearchSession and executed by EvalWorkerPool.
// Recycled across gather iterations to keep `leaf_slots_` (including each
// slot's `eval.priors` capacity) and `path_steps` storage warm. `leaf_slots_`
// is sized before the first `AddInput` so `EvalResultPtr` targets stay valid
// until `computation` is destroyed.
struct GatheredBatch {
 private:
  std::vector<GatheredLeaf> leaf_slots_{};
  size_t leaves_count_ = 0;

 public:
  std::vector<PathStep> path_steps{};
  // Declared after `leaf_slots_` so ~GatheredBatch destroys `computation` while
  // `EvalResultPtr` targets inside `leaf_slots_` remain valid.
  std::unique_ptr<BackendComputation> computation{};
  bool is_evaluated = false;

  void ReserveForLeaves(size_t max_leaves_count) {
    assert(!computation && leaves_count_ == 0);
    if (leaf_slots_.size() < max_leaves_count) {
      leaf_slots_.resize(max_leaves_count);
    }
  }

  bool HasLeaves() const { return leaves_count_ > 0; }
  size_t leaves_count() const { return leaves_count_; }

  std::span<const GatheredLeaf> Leaves() const {
    return std::span(leaf_slots_).first(leaves_count_);
  }

  GatheredLeaf& AcquireLeafSlot() {
    assert(leaves_count_ < leaf_slots_.size());
    return leaf_slots_[leaves_count_++];
  }

  void PopLastLeafSlot() {
    assert(leaves_count_ > 0);
    --leaves_count_;
  }

  std::span<const PathStep> PathFor(const GatheredLeaf& leaf) const {
    return std::span(path_steps).subspan(leaf.path_offset, leaf.path_length);
  }

  void Reset() {
    // Destroy computation before reusing leaf slots (`AddInput` borrows
    // pointers into `leaf_slots_` via `EvalResultPtr`). Keep `leaf_slots_`
    // alive so inner `eval.priors` capacities stay warm across batches.
    computation.reset();
    leaves_count_ = 0;
    path_steps.clear();
    is_evaluated = false;
  }
};

// Thread-safe FIFO for completed GatheredBatches returned from EvalWorkerPool
// back to the gatherer thread.
class BatchCompletionQueue {
 public:
  void Push(std::unique_ptr<GatheredBatch> batch) {
    absl::MutexLock lock(mutex_);
    batches_.push_back(std::move(batch));
  }

  void DrainReady(std::vector<std::unique_ptr<GatheredBatch>>& out) {
    absl::MutexLock lock(mutex_);
    while (!batches_.empty()) {
      out.push_back(std::move(batches_.front()));
      batches_.pop_front();
    }
  }

  void WaitAndDrain(std::vector<std::unique_ptr<GatheredBatch>>& out) {
    absl::MutexLock lock(mutex_);
    const auto is_ready = [&] {
      mutex_.AssertReaderHeld();
      return !batches_.empty();
    };
    mutex_.Await(absl::Condition(&is_ready));
    while (!batches_.empty()) {
      out.push_back(std::move(batches_.front()));
      batches_.pop_front();
    }
  }

 private:
  absl::Mutex mutex_;
  std::deque<std::unique_ptr<GatheredBatch>> batches_ ABSL_GUARDED_BY(mutex_);
};

// Generation-counted signal used by workers to wake the controller thread.
// The controller reads `generation()` before checking its conditions and waits
// for it to advance, avoiding lost wakeups.
class ControllerSignal {
 public:
  void Notify() {
    absl::MutexLock lock(mutex_);
    ++generation_;
  }
  uint64_t generation() {
    absl::MutexLock lock(mutex_);
    return generation_;
  }
  // Blocks until `Notify()` is called after `generation`, or until `deadline`.
  void WaitUntil(uint64_t generation,
                 std::chrono::steady_clock::time_point deadline) {
    absl::MutexLock lock(mutex_);
    const auto notified = [&] {
      mutex_.AssertReaderHeld();
      return generation_ != generation;
    };
    mutex_.AwaitWithTimeout(
        absl::Condition(&notified),
        absl::FromChrono(deadline - std::chrono::steady_clock::now()));
  }

 private:
  absl::Mutex mutex_;
  uint64_t generation_ ABSL_GUARDED_BY(mutex_) = 0;
};

}  // namespace lczero::lc5

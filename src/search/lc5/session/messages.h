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

#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <optional>
#include <span>
#include <utility>
#include <vector>

#include "chess/position.h"
#include "neural/backend.h"
#include "search/lc5/graph/key.h"
#include "search/lc5/graph/node_eval.h"
#include "search/lc5/search_algorithm.h"

namespace lczero::lc5 {

// One unmaterialized leaf queued by SearchSession for NN evaluation.
// Stores the last 8 positions inline (zero heap allocation per leaf); both
// NN encoding and cache lookups only read at most the last 8 positions.
struct GatheredLeaf {
  static constexpr size_t kMaxRecentPositions = 8;

  NodeKey key{};
  std::vector<PathStep> path{};
  std::array<Position, kMaxRecentPositions> recent_positions{};
  uint8_t recent_positions_count = 0;
  bool is_root = false;
  // Path depth (`path.size()`) of the first in-search two-fold repetition
  // encountered along `path`.
  std::optional<size_t> first_two_fold_step_index{};
  int two_fold_cycle_plies = 0;
  NodeEval eval{};

  std::span<const Position> recent_position_span() const {
    return std::span<const Position>(recent_positions.data(),
                                     recent_positions_count);
  }
};

// Whole batch collected by SearchSession and executed by EvalWorkerPool.
// `leaves` is pre-reserved before any `AddInput` so `EvalPosition` and
// `EvalResultPtr` references stay valid until `computation` is destroyed.
struct GatheredBatch {
  std::vector<GatheredLeaf> leaves{};
  std::unique_ptr<BackendComputation> computation{};
  bool is_evaluated = false;
};

// Copies up to the last 8 positions of `history` into `out` and returns the
// number of positions copied.
inline uint8_t CopyRecentPositions(
    const PositionHistory& history,
    std::array<Position, GatheredLeaf::kMaxRecentPositions>& out) {
  const auto positions = history.GetPositions();
  const size_t count =
      std::min(positions.size(), GatheredLeaf::kMaxRecentPositions);
  const size_t start = positions.size() - count;
  for (size_t i = 0; i < count; ++i) {
    out[i] = positions[start + i];
  }
  return static_cast<uint8_t>(count);
}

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

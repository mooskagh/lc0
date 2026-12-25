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

#include <atomic>
#include <cstddef>
#include <memory>
#include <thread>
#include <vector>

#include "neural/backend.h"
#include "search/lc5/batch_gather.h"
#include "search/lc5/metrics.h"
#include "search/lc5/session/messages.h"
#include "search/lc5/session/work_queue.h"
#include "search/lc5/settings.h"

namespace lczero::lc5 {

// Pool of evaluator threads: executes whole GatheredBatches directly on the
// backend (enabling multi-stream GPU overlap) and returns each completed batch
// to the gatherer's completion queue.
class EvalWorkerPool {
 public:
  struct Context {
    Backend& backend;
    const Settings::Resolved& settings;
    const std::atomic<bool>& is_stopping;
    Metrics& metrics;
    BatchCompletionQueue& completed_batches;
  };
  explicit EvalWorkerPool(const Context& context);

  // Spawns the evaluator threads and returns immediately.
  void Start();
  void NotifyStop() { queued_batches_.NotifyPredicateChanged(); }
  void Join();

  // Enqueues a whole gathered batch for backend evaluation.
  void PushBatch(std::unique_ptr<GatheredBatch> batch);
  size_t queue_size() const { return queued_batches_.Size(); }
  const std::atomic<size_t>& active_eval_batches_count() const {
    return pending_or_active_eval_batches_count_;
  }

 private:
  void RunBlocking();
  void EvaluateBatch(std::unique_ptr<GatheredBatch> batch);
  bool IsStopping() const {
    return context_.is_stopping.load(std::memory_order_acquire);
  }

  const Context context_;
  WorkQueue<std::unique_ptr<GatheredBatch>> queued_batches_;
  // Incremented inside PushBatch() and decremented after ComputeBlocking()
  // finishes, eliminating any wakeup race when checking whether the backend
  // is idle during GatherBatch().
  std::atomic<size_t> pending_or_active_eval_batches_count_{0};
  std::vector<std::thread> threads_;
};

}  // namespace lczero::lc5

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

#include "search/lc5/session/eval_worker_pool.h"

#include <utility>

namespace lczero::lc5 {

EvalWorkerPool::EvalWorkerPool(const Context& context) : context_(context) {}

void EvalWorkerPool::Start() {
  for (int i = 0; i < context_.settings.eval_threads; ++i) {
    threads_.emplace_back(&EvalWorkerPool::RunBlocking, this);
  }
}

void EvalWorkerPool::Join() {
  queued_batches_.Close();
  for (auto& thread : threads_) {
    if (thread.joinable()) thread.join();
  }
}

void EvalWorkerPool::PushBatch(std::unique_ptr<GatheredBatch> batch) {
  pending_or_active_eval_batches_count_.fetch_add(1, std::memory_order_relaxed);
  queued_batches_.Push(std::move(batch));
}

void EvalWorkerPool::RunBlocking() {
  std::unique_ptr<GatheredBatch> batch;
  while (queued_batches_.Pop(&batch)) {
    EvaluateBatch(std::move(batch));
  }
}

void EvalWorkerPool::EvaluateBatch(std::unique_ptr<GatheredBatch> batch) {
  if (!IsStopping() && batch->computation) {
    const size_t used = batch->computation->UsedBatchSize();
    if (used > 0) {
      batch->computation->ComputeBlocking();
      const size_t target_leaves_count =
          batch->target_leaves_count > 0
              ? batch->target_leaves_count
              : static_cast<size_t>(context_.settings.minibatch_size);
      if (used < target_leaves_count) {
        context_.metrics.partial_batches_count.fetch_add(
            1, std::memory_order_relaxed);
      }
      context_.metrics.evaluation_batches_count.fetch_add(
          1, std::memory_order_relaxed);
      context_.metrics.nn_evaluations_count.fetch_add(
          used, std::memory_order_relaxed);
      batch->is_evaluated = true;
    }
  }
  pending_or_active_eval_batches_count_.fetch_sub(1, std::memory_order_relaxed);
  // Destroy the computation while the batch's leaves are still alive.
  batch->computation.reset();
  context_.completed_batches.Push(std::move(batch));
}

}  // namespace lczero::lc5

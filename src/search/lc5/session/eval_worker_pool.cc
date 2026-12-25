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
  RaiseHighWater(context_.metrics.ready_eval_high_water,
                 queued_batches_.Size());
}

void EvalWorkerPool::RunBlocking() {
  std::unique_ptr<GatheredBatch> batch;
  while (queued_batches_.Pop(&batch)) {
    EvaluateBatch(std::move(batch));
  }
}

void EvalWorkerPool::EvaluateBatch(std::unique_ptr<GatheredBatch> batch) {
  if (!IsStopping()) {
    // Store-miss follow-up batches arrive without a pre-populated computation;
    // create the computation and enqueue inputs here.
    if (!batch->computation) {
      batch->computation = context_.backend.CreateComputation();
      for (auto& leaf : batch->leaves) {
        if (IsStopping()) break;
        if (leaf.state != GatheredLeaf::State::kPending) continue;
        const auto add_result = batch->computation->AddInput(
            EvalPosition{.pos = leaf.recent_position_span(),
                         .legal_moves = leaf.eval.moves},
            EvalResultPtr{.q = &leaf.eval.leaf.q,
                          .d = &leaf.eval.leaf.d,
                          .m = &leaf.eval.leaf.m,
                          .p = leaf.eval.priors});
        if (add_result == BackendComputation::FETCHED_IMMEDIATELY) {
          leaf.state = GatheredLeaf::State::kEvaluated;
          context_.metrics.cache_hits.fetch_add(1, std::memory_order_relaxed);
        } else {
          leaf.state = GatheredLeaf::State::kQueued;
        }
      }
    }

    const size_t used =
        batch->computation ? batch->computation->UsedBatchSize() : 0;
    if (used > 0 && !IsStopping()) {
      if (used < static_cast<size_t>(context_.settings.minibatch_size)) {
        context_.metrics.partial_starvation_flushes.fetch_add(
            1, std::memory_order_relaxed);
      }
      context_.metrics.evaluation_batches.fetch_add(1,
                                                    std::memory_order_relaxed);
      context_.metrics.nn_evaluations.fetch_add(used,
                                                std::memory_order_relaxed);
      batch->computation->ComputeBlocking();
      for (auto& leaf : batch->leaves) {
        if (leaf.state == GatheredLeaf::State::kQueued) {
          leaf.state = GatheredLeaf::State::kEvaluated;
        }
      }
    }
  }
  pending_or_active_eval_batches_count_.fetch_sub(1, std::memory_order_relaxed);
  // Destroy the computation while the batch's leaves are still alive.
  batch->computation.reset();
  context_.completed_batches.Push(std::move(batch));
}

}  // namespace lczero::lc5

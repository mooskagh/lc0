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

#include <absl/cleanup/cleanup.h>
#include <absl/synchronization/mutex.h>

#include <cassert>
#include <chrono>
#include <cstddef>
#include <iterator>
#include <utility>

namespace lczero::lc5 {

EvalWorkerPool::EvalWorkerPool(const Context& context)
    : context_(context),
      producing_workers_(context.visit_worker_inboxes.size()) {}

void EvalWorkerPool::Start() {
  for (int i = 0; i < context_.settings.eval_threads; ++i) {
    threads_.emplace_back(&EvalWorkerPool::RunBlocking, this);
  }
}

void EvalWorkerPool::Join() {
  queued_jobs_.Close();
  for (auto& thread : threads_) {
    if (thread.joinable()) thread.join();
  }
}

bool EvalWorkerPool::TryEvaluateCached(Materialization& materialization) {
  auto cached = context_.backend.GetCachedEvaluation(
      EvalPosition{.pos = materialization.history.GetPositions(),
                   .legal_moves = materialization.eval.moves});
  if (!cached) return false;
  assert(cached->p.size() == materialization.eval.moves.size());
  materialization.eval.leaf = {.q = cached->q, .d = cached->d, .m = cached->m};
  materialization.eval.priors = std::move(cached->p);
  context_.metrics.cache_hits.fetch_add(1);
  return true;
}

void EvalWorkerPool::PushJob(std::unique_ptr<AsyncJob> job) {
  queued_jobs_.Push(std::move(job));
  RaiseHighWater(context_.metrics.ready_eval_high_water, queued_jobs_.Size());
}

void EvalWorkerPool::OnProducerActive() {
  // Only disables the starvation predicate, so it needs no handshake.
  producing_workers_.fetch_add(1);
}

void EvalWorkerPool::OnProducerBlocked() {
  if (producing_workers_.fetch_sub(1) == 1) {
    queued_jobs_.NotifyPredicateChanged();
  }
}

void EvalWorkerPool::RunBlocking() {
  while (auto batch = CollectBatch()) EvaluateBatch(std::move(*batch));
}

std::optional<EvalWorkerPool::Batch> EvalWorkerPool::CollectBatch() {
  absl::MutexLock collection_lock(collection_mutex_);
  std::unique_ptr<AsyncJob> job;
  for (;;) {
    if (!queued_jobs_.Pop(&job)) return std::nullopt;
    if (!IsStopping()) break;
    SendJobCompletion(std::move(job));
  }
  jobs_in_collection_.fetch_add(1);
  const size_t target = context_.settings.minibatch_size;
  const auto deadline =
      context_.settings.max_batch_delay_ms == 0
          ? std::chrono::steady_clock::time_point::max()
          : job->queued_at +
                std::chrono::milliseconds(context_.settings.max_batch_delay_ms);
  Batch batch{.computation = context_.backend.CreateComputation()};
  for (;;) {
    const bool is_flush_batch = job->is_flush_batch;
    AddJobInputs(*batch.computation, *job);
    batch.jobs.push_back(std::move(job));
    const size_t used = batch.computation->UsedBatchSize();
    if (used >= target || IsStopping() || (is_flush_batch && used > 0)) break;
    const size_t remaining_capacity = target - used;
    // Take the front job if it fits; otherwise split off `remaining_capacity`
    // items from its tail so the batch fills cleanly to `target` without
    // head-of-line fragmentation.
    using Queue = WorkQueue<std::unique_ptr<AsyncJob>>;
    const auto take_up_to = [&](std::unique_ptr<AsyncJob>& front,
                                std::unique_ptr<AsyncJob>* out) {
      if (IsStopping()) return Queue::TakeAction::kNone;
      if (front->materializations.size() <= remaining_capacity) {
        *out = std::move(front);
        return Queue::TakeAction::kPopped;
      }
      auto split = std::make_unique<AsyncJob>(AsyncJob{
          .worker = front->worker,
          .queued_at = front->queued_at,
          .materializations = {},
          .is_store_load = false,
          .is_flush_batch = false,
          .is_split_job = true,
      });
      split->materializations.reserve(remaining_capacity);
      auto& src = front->materializations;
      const auto split_begin =
          src.end() - static_cast<std::ptrdiff_t>(remaining_capacity);
      split->materializations.insert(split->materializations.end(),
                                     std::make_move_iterator(split_begin),
                                     std::make_move_iterator(src.end()));
      src.erase(split_begin, src.end());
      context_.jobs_in_flight.fetch_add(1);
      *out = std::move(split);
      return Queue::TakeAction::kSplit;
    };
    // Consume already-ready jobs first, even past the deadline, rather than
    // fragmenting an accumulated backlog into single-job batches.
    if (!queued_jobs_.TryTakeFront(&job, take_up_to)) {
      // Immediate-only batches return their jobs instead of waiting on
      // producers that need those cache results. The oldest job's deadline is
      // absolute; zero disables it, but dependency starvation still flushes.
      if (used == 0 || IsStopping()) break;
      queued_jobs_.NotifyPredicateChanged();
      if (!queued_jobs_.TakeFrontUntil(
              &job, deadline,
              [&] { return IsStopping() || AreVisitWorkersStarved(); },
              take_up_to)) {
        batch.collection_timed_out =
            std::chrono::steady_clock::now() >= deadline;
        break;
      }
    }
    jobs_in_collection_.fetch_add(1);
  }
  // Count this batch as active before releasing collection_mutex_ and
  // jobs_in_collection_ so the next collector sees active_eval_batches_count_
  // without a handoff window.
  if (batch.computation->UsedBatchSize() > 0 && !IsStopping()) {
    active_eval_batches_count_.fetch_add(1, std::memory_order_acq_rel);
    batch.is_counted_active = true;
  }
  // Decreasing jobs_in_collection_ only disables the starvation predicate; the
  // increment before PopUntil above is the enabling handshake.
  jobs_in_collection_.fetch_sub(batch.jobs.size());
  return batch;
}

void EvalWorkerPool::AddJobInputs(BackendComputation& computation,
                                  AsyncJob& job) {
  for (auto& materialization : job.materializations) {
    if (IsStopping()) break;
    auto& eval = materialization.eval;
    const auto result = computation.AddInput(
        EvalPosition{.pos = materialization.history.GetPositions(),
                     .legal_moves = eval.moves},
        EvalResultPtr{.q = &eval.leaf.q,
                      .d = &eval.leaf.d,
                      .m = &eval.leaf.m,
                      .p = eval.priors});
    if (result == BackendComputation::FETCHED_IMMEDIATELY) {
      materialization.state = Materialization::State::kEvaluated;
      context_.metrics.cache_hits.fetch_add(1);
    } else {
      materialization.state = Materialization::State::kQueued;
    }
  }
}

void EvalWorkerPool::EvaluateBatch(Batch batch) {
  const absl::Cleanup release_active = [&] {
    if (batch.is_counted_active) {
      const size_t prev_active =
          active_eval_batches_count_.fetch_sub(1, std::memory_order_acq_rel);
      if (prev_active == 1) queued_jobs_.NotifyPredicateChanged();
    }
  };
  const size_t used = batch.computation->UsedBatchSize();
  if (used > 0 && !IsStopping()) {
    if (used < static_cast<size_t>(context_.settings.minibatch_size)) {
      (batch.collection_timed_out ? context_.metrics.partial_timeout_flushes
                                  : context_.metrics.partial_starvation_flushes)
          .fetch_add(1);
    }
    context_.metrics.evaluation_batches.fetch_add(1);
    context_.metrics.nn_evaluations.fetch_add(used);
    batch.computation->ComputeBlocking();
    for (auto& job : batch.jobs) {
      for (auto& materialization : job->materializations) {
        if (materialization.state == Materialization::State::kQueued) {
          materialization.state = Materialization::State::kEvaluated;
        }
      }
    }
  }
  // Destroy the computation while the jobs it references are still alive.
  batch.computation.reset();
  for (auto& job : batch.jobs) SendJobCompletion(std::move(job));
}

bool EvalWorkerPool::AreVisitWorkersStarved() const {
  // Executing eval/store jobs or returned completions can still unblock a visit
  // worker. Flush early when no visit worker is producing and either:
  // (a) max_batch_delay_ms == 0,
  // (b) every in-flight job is sitting in batch collection (hard deadlock), or
  // (c) no backend batch and no store load are executing (prevents dual-stream
  //     collectors from stalling on the batch timer while the GPU is idle).
  if (producing_workers_.load() != 0) return false;
  if (context_.settings.max_batch_delay_ms == 0 ||
      context_.jobs_in_flight.load() <= jobs_in_collection_.load()) {
    return true;
  }
  return active_eval_batches_count_.load(std::memory_order_acquire) == 0 &&
         context_.store_jobs_in_flight.load(std::memory_order_acquire) == 0 &&
         queued_jobs_.Size() == 0;
}

void EvalWorkerPool::SendJobCompletion(std::unique_ptr<AsyncJob> job) {
  context_.visit_worker_inboxes[job->worker].AddCompletion(std::move(job));
  context_.metrics.inbox_notifications.fetch_add(1);
}

}  // namespace lczero::lc5

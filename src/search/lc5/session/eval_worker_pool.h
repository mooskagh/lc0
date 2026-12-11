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

#include <atomic>
#include <cstddef>
#include <memory>
#include <optional>
#include <span>
#include <thread>
#include <vector>

#include "neural/backend.h"
#include "search/lc5/metrics.h"
#include "search/lc5/session/materialization_table.h"
#include "search/lc5/session/messages.h"
#include "search/lc5/session/visit_limiter.h"
#include "search/lc5/session/work_queue.h"
#include "search/lc5/settings.h"

namespace lczero::lc5 {

// Pool of eval threads: collects visit workers' eval jobs into NN batches,
// evaluates them on the backend, and returns the completed jobs to the workers'
// inboxes.
//
// A partial batch waits for more jobs until the oldest job's deadline, or until
// all visit workers are blocked and no other jobs are in flight to unblock
// them.
class EvalWorkerPool {
 public:
  struct Context {
    Backend& backend;
    const Settings::Resolved& settings;
    VisitLimiter& limiter;
    MaterializationTable& materializations;
    Metrics& metrics;
    // Every visit worker's inbox, by worker index; jobs go back there.
    std::span<VisitWorkerInbox> visit_worker_inboxes;
    // All workers' AsyncJobs sent and not yet finished.
    const std::atomic<size_t>& jobs_in_flight;
  };
  explicit EvalWorkerPool(const Context& context);

  // Lifecycle (called by SearchSession).
  // Spawns the evaluator threads and returns immediately (non-blocking).
  void Start();
  // Wakes eval threads waiting to fill a partial batch so they notice
  // IsStopping().
  void NotifyStop() { queued_jobs_.NotifyPredicateChanged(); }
  void Join();

  // Enqueues an eval job to be batched and evaluated; returns immediately.
  void PushJob(std::unique_ptr<AsyncJob> job);
  // Updates `inbox.is_producing` under `inbox.mutex` and adjusts the active
  // producer count atomically so partial-batch starvation detection cannot
  // observe a stale zero count across thread handoffs.
  void SetInboxProducingLocked(VisitWorkerInbox& inbox, bool is_producing)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(inbox.mutex);
  size_t queue_size() const { return queued_jobs_.Size(); }

 private:
  struct Batch {
    std::unique_ptr<BackendComputation> computation;
    std::vector<std::unique_ptr<AsyncJob>> jobs{};  // Whose inputs it has.
    bool collection_timed_out = false;
  };

  // Thread loop and batching.
  void RunBlocking();
  // Waits for queued jobs and groups them into a batch up to minibatch_size.
  // Returns std::nullopt when the queue is closed (returning any jobs popped
  // after stop directly to their workers).
  std::optional<Batch> CollectBatch();
  void AddJobInputs(BackendComputation& computation, AsyncJob& job);
  // Drains collision waiters accumulated during this batch's collection and
  // wakes their owning visit workers to cancel their virtual-loss paths before
  // ComputeBlocking() and the next batch's collection proceed.
  void CancelBatchCollisions();
  // Runs the NN computation (filling each job's results in place) and returns
  // the completed AsyncJobs to their visit workers' inboxes.
  void EvaluateBatch(Batch batch);
  void SendJobCompletion(std::unique_ptr<AsyncJob> job);
  void OnProducerActive();
  void OnProducerBlocked();

  // Predicates.
  bool IsStopping() const { return context_.limiter.IsStopping(); }
  bool AreVisitWorkersStarved() const;

  const Context context_;

  // Serializes batch collection so concurrent eval threads fill one batch at a
  // time while overlapping ComputeBlocking().
  absl::Mutex collection_mutex_;
  // Eval jobs waiting to be picked up by an eval thread.
  WorkQueue<std::unique_ptr<AsyncJob>> queued_jobs_;
  // Jobs currently held in partially-filled batches waiting for more jobs (not
  // yet submitted to the backend). If every in-flight job is held here and no
  // visit workers are active, we must flush a partial batch to avoid deadlock.
  std::atomic<size_t> jobs_in_collection_{0};
  // Number of visit workers currently active (not blocked waiting for jobs to
  // return).
  std::atomic<size_t> producing_workers_;

  std::vector<std::thread> threads_;
};

}  // namespace lczero::lc5

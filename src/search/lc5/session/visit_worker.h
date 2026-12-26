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

#include <absl/types/span.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <span>
#include <thread>
#include <vector>

#include "search/lc5/eviction_worker.h"
#include "search/lc5/metrics.h"
#include "search/lc5/search_algorithm.h"
#include "search/lc5/session/eval_worker_pool.h"
#include "search/lc5/session/materialization_table.h"
#include "search/lc5/session/messages.h"
#include "search/lc5/session/visit_limiter.h"
#include "search/lc5/session/visit_pool.h"
#include "search/lc5/session/work_queue.h"
#include "search/lc5/settings.h"

namespace lczero::lc5 {

// One visit thread: admits visits from the root, steps them through the
// graph, opens and closes the materializations of the leaves they reach, and
// sends those leaves to the store and the evaluators in jobs.
//
// Everything below is touched only by this worker's thread, except through
// its inbox (other threads post to it) and IsDrained.
class VisitWorker {
 public:
  // What a visit worker shares with the rest of the session.
  struct Context {
    SearchAlgorithm& algorithm;
    const NodeStore* store;
    const Settings::Resolved& settings;
    const VisitOrigin& root;
    uint64_t root_visits_at_start;
    const std::atomic<uint64_t>& remaining_playouts;
    VisitPool& visit_pool;
    Metrics& metrics;
    VisitLimiter& limiter;
    MaterializationTable& materializations;
    // Every visit worker's inbox, by worker index.
    std::span<VisitWorkerInbox> visit_worker_inboxes;
    EvalWorkerPool& eval_workers;
    WorkQueue<std::unique_ptr<AsyncJob>>& store_jobs;
    // All workers' AsyncJobs sent and not yet finished.
    std::atomic<size_t>& jobs_in_flight;
    // Store load AsyncJobs currently in flight across all workers.
    std::atomic<size_t>& store_jobs_in_flight;
    ControllerSignal& controller_signal;
    EvictionWorker* eviction_worker;
  };

  VisitWorker(size_t worker_id, const Context& context);

  void Start() { thread_ = std::thread(&VisitWorker::RunBlocking, this); }
  void Join() {
    if (thread_.joinable()) thread_.join();
  }
  // After a stop: no visits, materializations or jobs are left, and nothing
  // waits in the inbox.
  bool IsDrained();

 private:
  // In one pass of its loop, a worker advances at most this many visits and
  // admits at most this many new ones, then checks its inbox again.
  static constexpr size_t kVisitsPerPass = 32;

  bool IsStopping() const { return context_.limiter.IsStopping(); }
  bool IsSingleWorker() const {
    return context_.visit_worker_inboxes.size() == 1;
  }
  bool IsBatchPipelineFull() const {
    return IsSingleWorker() &&
           jobs_in_flight_count_ >=
               static_cast<size_t>(context_.settings.eval_threads);
  }
  bool HasReachedBatchTarget() const {
    return queued_loads_.size() + queued_evals_.size() >=
           static_cast<size_t>(context_.settings.minibatch_size);
  }
  bool HasReachedOooLimit() const;
  bool IsBackendIdle() const;

  // The thread body: runs until the inbox gets shut down.
  void RunBlocking();
  void ProcessInbox();
  // Processes all buffered local_wakeups_ for this worker's own visits.
  void DrainLocalWakeups();
  void FlushNotifications();
  bool HasReadyWork() const;
  bool HasQueuedIo() const {
    return !queued_loads_.empty() || !queued_evals_.empty();
  }

  struct ActiveCollision {
    std::vector<PathStep> path;
    uint32_t in_flight_count = 0;
  };

  // Admission and wakeups.
  // Admits new visits from the root, up to kVisitsPerPass and this worker's
  // share of the pool. Returns true if at least one visit was admitted.
  bool AdmitNewRootVisits();
  void WakeAdmissionWaiters(bool is_progress_made);
  void DeliverWakeup(const VisitWakeup& wakeup);

  // Visit steps and completion-reset ancestor collisions.
  void AdvanceVisit(VisitId id);
  void HandleWakeup(const VisitWakeup& wakeup);
  void HandleCollision(Visit& visit);
  void ReleaseActiveCollisions();
  void ResetCollisions();
  void RefundUnstartedReadyVisits();
  void CancelVisit(Visit& visit);
  void ReleaseVisit(VisitId id, bool completed);
  void ReleaseCollisionVisit(VisitId id);

  // Materializations.
  // Attempts to open a materialization for `visit.tip_node_key`. Returns false
  // if the node is already materialized (caller continues descending); handles
  // `kAlreadyOpen` as a collision and returns true; opens and suspends `visit`
  // on `kOpened` and returns true.
  bool SuspendOrCollideVisit(Visit& visit);
  // Resolves a materialization by evaluation: cancels if stopping, publishes
  // immediately if terminal or cached, or enqueues for async NN evaluation.
  void EvaluateMaterialization(Materialization materialization);
  MaterializationTable::Owner CloseMaterialization(NodeKey key);
  void PublishMaterialization(NodeKey key, NodeEval eval);
  // Publishes a node restored from the store; returns false, with the
  // materialization still open, if the record was rejected.
  bool TryRestoreMaterialization(NodeKey key, absl::Span<const uint8_t> record);
  void CancelMaterialization(NodeKey key);
  void MaybeRequestEviction();

  // AsyncJobs. A store thread or an evaluator runs a job and returns it to
  // the inbox; FinishJob finishes it.
  void SendJobs();
  bool CanSendJob() const;
  size_t MaxItemsInFlight() const;
  void ReportProducingStatus(bool producing);
  void FinishJob(std::unique_ptr<AsyncJob> job);
  PositionHistory AcquireHistory(const PositionHistory& source);
  void RecycleHistory(PositionHistory&& history);

  // Session context and configuration, fixed for the worker's lifetime.
  const size_t worker_id_;
  const Context context_;
  VisitWorkerInbox& inbox_;  // This worker's own
                             // (`context_.visit_worker_inboxes[worker_id_]`).

  // Visits and wakeups.
  std::deque<VisitId> ready_visits_;
  // Owned visits: ready or waiting on an open materialization.
  size_t active_visits_ = 0;
  // Temporary ancestor collision virtual losses held until the next batch
  // flush or completion/restore resets them.
  std::vector<ActiveCollision> active_collisions_;
  int remaining_collision_visits_count_ = 1;
  int remaining_collision_events_count_ = 1;
  uint64_t collision_epoch_ = 0;
  bool is_collision_paused_ = false;
  // Per-batch gather state reset on every batch flush or ResetCollisions().
  size_t ooo_visits_since_flush_count_ = 0;
  bool is_collision_seen_since_flush_ = false;
  bool is_cannot_admit_ = false;
  // Wakeups for this worker's own visits (e.g. from a terminal or cached leaf
  // closed during AdvanceVisit), drained via DrainLocalWakeups.
  std::vector<VisitWakeup> local_wakeups_;

  // Materializations and in-flight jobs.
  static constexpr size_t kMaxRecycledHistoriesCount = 512;
  std::deque<Materialization> queued_loads_;
  std::deque<Materialization> queued_evals_;
  std::vector<PositionHistory> free_histories_;
  size_t materializations_in_flight_ = 0;  // Materializations in those jobs.
  size_t jobs_in_flight_count_ = 0;  // Non-split AsyncJobs sent, not finished.
  // Whether this worker has local work that can send more eval jobs without
  // first receiving an inbox completion. Mirrored to `context_.eval_workers`
  // (which starts with all workers counted as producing) so it knows when to
  // flush a partial batch.
  bool producing_ = true;

  // Per-pass notifications and shutdown/drain state.
  // Set during a pass and flushed once in FlushNotifications.
  bool notify_slot_waiters_ = false;
  bool notify_progress_waiters_ = false;
  bool notify_controller_ = false;
  // Set once ready visits are drained on stop; prevents re-waking on stop and
  // gates `drained_`.
  bool visits_cancelled_ = false;
  bool shutdown_ = false;  // Seen in the inbox; exit after this pass.
  std::atomic<bool> drained_{false};
  std::thread thread_;
};

}  // namespace lczero::lc5

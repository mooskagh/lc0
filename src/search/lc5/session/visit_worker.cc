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

#include "search/lc5/session/visit_worker.h"

#include <absl/algorithm/container.h>
#include <absl/synchronization/mutex.h>

#include <algorithm>
#include <cassert>
#include <chrono>
#include <utility>

#include "search/lc5/graph/prior.h"
#include "utils/math.h"

namespace lczero::lc5 {
namespace {

// Returns a terminal evaluation, or a nonterminal one with the legal moves.
// Draws by rule still have legal moves and are only short-circuited below the
// root, so the root always has moves to search and play.
NodeEval DetectTerminal(const PositionHistory& history, bool is_root) {
  NodeEval eval;
  const Position& position = history.Last();
  const ChessBoard& board = position.GetBoard();
  const auto legal = board.GenerateLegalMoves();
  if (legal.empty()) {
    eval.terminal = board.IsUnderCheck() ? TerminalKind::kCheckmate
                                         : TerminalKind::kStalemate;
  } else if (!is_root && !board.HasMatingMaterial()) {
    eval.terminal = TerminalKind::kInsufficientMaterial;
  } else if (!is_root && position.GetRule50Ply() >= 100) {
    eval.terminal = TerminalKind::kRule50;
  } else if (!is_root && position.GetRepetitions() >= 2) {
    eval.terminal = TerminalKind::kRepetition;
  } else {
    eval.moves.assign(legal.begin(), legal.end());
    return eval;
  }
  eval.leaf = TerminalValue(eval.terminal);
  return eval;
}

// Rounds priors to the precision the graph stores them in, then orders edges
// by descending prior, ties by move encoding. Sorting the rounded values keeps
// the order the graph relies on even when rounding makes two priors equal.
void SortByPrior(NodeEval& eval) {
  std::vector<std::pair<float, Move>> edges;
  edges.reserve(eval.moves.size());
  for (size_t i = 0; i < eval.moves.size(); ++i) {
    edges.emplace_back(PackedPrior(eval.priors[i]), eval.moves[i]);
  }
  absl::c_sort(edges, [](const auto& a, const auto& b) {
    if (a.first != b.first) return a.first > b.first;
    return a.second.raw_data() < b.second.raw_data();
  });
  for (size_t i = 0; i < edges.size(); ++i) {
    std::tie(eval.priors[i], eval.moves[i]) = edges[i];
  }
}

}  // namespace

VisitWorker::VisitWorker(size_t worker_id, const Context& context)
    : worker_id_(worker_id),
      context_(context),
      inbox_(context.visit_worker_inboxes[worker_id]),
      outgoing_wakeups_(context.visit_worker_inboxes.size()) {}

bool VisitWorker::IsDrained() {
  absl::MutexLock lock(inbox_.mutex);
  return inbox_.wakeups.empty() && inbox_.completions.empty() &&
         drained_.load();
}

//////////////////////////////////////////////////////////////////////////////
// Visits: admission, the worker loop and each visit's steps.
//////////////////////////////////////////////////////////////////////////////

void VisitWorker::AdmitNewRootVisits() {
  // A modest per-worker share prevents one worker from monopolizing the pool.
  const size_t share = CeilDiv(context_.visit_pool.capacity(),
                               context_.visit_worker_inboxes.size());
  const size_t count =
      std::min(kVisitsPerPass, share - std::min(share, active_visits_));
  const size_t granted = context_.limiter.TryAcquireVisits(worker_id_, count);
  for (size_t i = 0; i < granted; ++i) {
    Visit* visit = context_.visit_pool.Allocate();
    assert(visit != nullptr);
    visit->tip_node_history = context_.root.history;
    visit->tip_node_key = context_.root.key;
    ready_visits_.push_back(visit->id);
  }
  active_visits_ += granted;
  RaiseHighWater(context_.metrics.visits_ready_high_water,
                 ready_visits_.size());
}

void VisitWorker::WakeAdmissionWaiters() {
  for (size_t index : context_.limiter.TakeWorkersToWake()) {
    auto& inbox = context_.visit_worker_inboxes[index];
    absl::MutexLock lock(inbox.mutex);
    inbox.admission_ready = true;
    if (!inbox.shutdown && !IsStopping()) {
      context_.eval_workers.SetInboxProducingLocked(inbox, true);
    }
  }
}

void VisitWorker::SendVisitWakeups(size_t to, std::vector<VisitWakeup>& batch) {
  if (batch.empty()) return;
  {
    auto& inbox = context_.visit_worker_inboxes[to];
    absl::MutexLock lock(inbox.mutex);
    inbox.wakeups.insert(inbox.wakeups.end(), batch.begin(), batch.end());
    if (!inbox.shutdown && !IsStopping()) {
      context_.eval_workers.SetInboxProducingLocked(inbox, true);
    }
  }
  batch.clear();
  context_.metrics.inbox_notifications.fetch_add(1);
}

void VisitWorker::DeliverWakeup(const VisitWakeup& wakeup) {
  (wakeup.worker == worker_id_ ? local_wakeups_
                               : outgoing_wakeups_[wakeup.worker])
      .push_back(wakeup);
}

void VisitWorker::HandleWakeup(const VisitWakeup& wakeup) {
  // Each suspended visit waits on one materialization and is woken once.
  Visit& visit = context_.visit_pool.Get(wakeup.id);
  // Even on stop, visits that already have a leaf value to back up may finish.
  if (wakeup.kind == VisitWakeup::Kind::kBackup) {
    assert(!wakeup.is_waiter);
    context_.algorithm.BackupVisit(visit, wakeup.value, context_.metrics,
                                   wakeup.terminal);
    ReleaseVisit(visit.id, /*completed=*/true);
    return;
  }
  if (wakeup.kind == VisitWakeup::Kind::kCancel || IsStopping()) {
    context_.algorithm.CancelVisit(visit);
    if (wakeup.is_waiter) context_.limiter.ReleaseWaiters(1);
    ReleaseVisit(visit.id, /*completed=*/false);
    return;
  }
  if (wakeup.kind == VisitWakeup::Kind::kRestartAtRoot) {
    context_.algorithm.CancelVisit(visit);
    visit.path.clear();
    --active_visits_;
    // Free the pool slot before returning waiter/visit permits so any worker
    // acquiring the freed permit immediately finds an available VisitPool slot.
    context_.visit_pool.Release(wakeup.id);
    // Decrement active_waiters_ before active_visits_ so active_visits -
    // active_waiters never transiently under-counts active leaves.
    if (wakeup.is_waiter) context_.limiter.ReleaseWaiters(1);
    context_.limiter.CancelAdmittedVisits(1);
    context_.metrics.visits_cancelled.fetch_add(1);
    notify_admission_waiters_ = true;
    return;
  }
  if (wakeup.is_waiter) context_.limiter.ReleaseWaiters(1);
  context_.metrics.visits_resumed.fetch_add(1);
  ready_visits_.push_back(wakeup.id);
}

void VisitWorker::RunBlocking() {
  for (;;) {
    ProcessInbox();  // Ingest finished store/eval jobs and visit wakeups.
    const bool stopping = IsStopping();
    if (stopping) visits_cancelled_ = true;
    // Step ready visits (up to kVisitsPerPass, or drain all when stopping),
    // admitting from the root on demand so collision waiter limits apply
    // before excess visits pile onto in-flight leaves.
    for (size_t i = 0;; ++i) {
      DrainLocalWakeups();
      if (ready_visits_.empty() && !IsStopping()) {
        AdmitNewRootVisits();
      }
      if (ready_visits_.empty() || (!stopping && i == kVisitsPerPass)) break;
      const VisitId id = ready_visits_.front();
      ready_visits_.pop_front();
      AdvanceVisit(id);
    }
    SendJobs();  // Dispatch queued store loads and NN evals as AsyncJobs.
    for (size_t i = 0; i < context_.visit_worker_inboxes.size(); ++i) {
      SendVisitWakeups(i, outgoing_wakeups_[i]);  // Wake peers' waiting visits.
    }
    FlushNotifications();  // Signal controller, admission waiters, evaluator.
    if (shutdown_) break;
    if (HasReadyWork()) continue;  // Start next pass without locking inbox_.
    // Sleep until new inbox work, admission capacity, or stop/shutdown arrives.
    absl::MutexLock lock(inbox_.mutex);
    const auto ready = [&] {
      inbox_.mutex.AssertReaderHeld();
      return inbox_.shutdown || inbox_.admission_ready ||
             !inbox_.wakeups.empty() || !inbox_.completions.empty() ||
             (!visits_cancelled_ && IsStopping());
    };
    if (!ready()) {
      context_.eval_workers.SetInboxProducingLocked(inbox_, false);
      inbox_.mutex.Await(absl::Condition(&ready));
    }
    if (!inbox_.shutdown && !IsStopping()) {
      context_.eval_workers.SetInboxProducingLocked(inbox_, true);
    } else {
      context_.eval_workers.SetInboxProducingLocked(inbox_, false);
    }
  }
}

void VisitWorker::ProcessInbox() {
  std::vector<VisitWakeup> wakeups;
  std::vector<std::unique_ptr<AsyncJob>> completions;
  bool admission_ready;
  {
    absl::MutexLock lock(inbox_.mutex);
    wakeups.swap(inbox_.wakeups);
    completions.swap(inbox_.completions);
    admission_ready = std::exchange(inbox_.admission_ready, false);
    shutdown_ = inbox_.shutdown;
    if (shutdown_ || IsStopping()) {
      context_.eval_workers.SetInboxProducingLocked(inbox_, false);
    } else if (admission_ready || !wakeups.empty() || !completions.empty()) {
      context_.eval_workers.SetInboxProducingLocked(inbox_, true);
    }
  }
  if (admission_ready || !wakeups.empty() || !completions.empty()) {
    // Mark not drained while processing swapped-out inbox items.
    if (drained_.exchange(false)) notify_controller_ = true;
  }
  std::vector<std::shared_ptr<EvalBatchCompletion>> batch_completions;
  batch_completions.reserve(completions.size());
  for (const auto& wakeup : wakeups) HandleWakeup(wakeup);
  for (auto& job : completions) {
    if (job->eval_batch_completion) {
      batch_completions.push_back(std::move(job->eval_batch_completion));
    }
    FinishJob(std::move(job));
  }
  DrainLocalWakeups();
  size_t finished_eval_batches = 0;
  for (const auto& batch_completion : batch_completions) {
    if (batch_completion->remaining_jobs.fetch_sub(
            1, std::memory_order_acq_rel) == 1) {
      ++finished_eval_batches;
    }
  }
  if (finished_eval_batches > 0) {
    context_.limiter.OnEvalBatchFinished(finished_eval_batches);
    WakeAdmissionWaiters();
  }
}

void VisitWorker::DrainLocalWakeups() {
  while (!local_wakeups_.empty()) {
    std::vector<VisitWakeup> local;
    local.swap(local_wakeups_);
    for (const auto& wakeup : local) HandleWakeup(wakeup);
  }
}

void VisitWorker::FlushNotifications() {
  const bool drained = visits_cancelled_ && active_visits_ == 0 &&
                       jobs_in_flight_ == 0 && !HasQueuedIo() &&
                       local_wakeups_.empty();
  if (drained_.exchange(drained) != drained) notify_controller_ = true;
  if (std::exchange(notify_admission_waiters_, false)) WakeAdmissionWaiters();
  if (std::exchange(notify_controller_, false)) {
    context_.controller_signal.Notify();
  }
}

bool VisitWorker::HasReadyWork() const {
  return !local_wakeups_.empty() || (!IsStopping() && !ready_visits_.empty()) ||
         (CanSendJob() && HasQueuedIo());
}

void VisitWorker::AdvanceVisit(VisitId id) {
  Visit& visit = context_.visit_pool.Get(id);
  for (;;) {
    if (IsStopping()) {
      CancelVisit(visit);
      return;
    }
    if (context_.algorithm.RunVisit(visit, context_.metrics,
                                    /*reselect_at_parent=*/false) ==
        SearchAlgorithm::RunResult::kCompleted) {
      ReleaseVisit(visit.id, /*completed=*/true);
      return;
    }
    // If the node happens to have appeared meanwhile, SuspendVisit will return
    // false we continue the descent.
    if (SuspendVisit(visit)) return;
  }
}

void VisitWorker::CancelVisit(Visit& visit) {
  context_.algorithm.CancelVisit(visit);
  ReleaseVisit(visit.id, /*completed=*/false);
}

void VisitWorker::ReleaseVisit(VisitId id, bool completed) {
  --active_visits_;
  // Release the pool slot before returning the permit and signalling completion
  // or stop, so both the next acquirer and the controller's final info see the
  // released slot.
  context_.visit_pool.Release(id);
  context_.limiter.ReleaseVisits(1);
  if (completed) {
    const uint64_t count = context_.metrics.visits_completed.fetch_add(1) + 1;
    if (count >= context_.limiter.node_limit()) {
      context_.limiter.Stop();
      notify_controller_ = true;
    } else if (count == 1) {
      notify_controller_ = true;
    }
  } else {
    context_.metrics.visits_cancelled.fetch_add(1);
  }
  // Admission and the controller are signalled once per pass, not per visit.
  notify_admission_waiters_ = true;
}

//////////////////////////////////////////////////////////////////////////////
// Materialization: waiters, materializations and jobs.
//////////////////////////////////////////////////////////////////////////////

bool VisitWorker::SuspendVisit(const Visit& visit) {
  const auto [status, waiters] = context_.materializations.OpenOrSubscribe(
      visit.tip_node_key, visit.id, worker_id_,
      [&] { return !context_.algorithm.ContainsNode(visit.tip_node_key); },
      [&] { context_.limiter.AddWaiters(1); });
  if (status == MaterializationTable::OpenStatus::kNotNeeded) return false;

  context_.metrics.visits_suspended.fetch_add(1);
  if (status == MaterializationTable::OpenStatus::kSubscribed) {
    context_.metrics.materialization_waiters.fetch_add(1);
    RaiseHighWater(context_.metrics.maximum_waiters_per_materialization,
                   waiters);
    notify_admission_waiters_ = true;
    return true;
  }

  context_.metrics.materializations_started.fetch_add(1);
  MaybeRequestEviction();
  Materialization materialization{.key = visit.tip_node_key,
                                  .history = visit.tip_node_history};
  // A stored node may hold statistics, even if terminal: look it up first.
  if (context_.store) {
    queued_loads_.push_back(std::move(materialization));
  } else {
    EvaluateMaterialization(std::move(materialization));
  }
  return true;
}

void VisitWorker::EvaluateMaterialization(Materialization materialization) {
  if (IsStopping()) {
    CancelMaterialization(materialization.key);
    return;
  }
  materialization.eval = DetectTerminal(
      materialization.history, materialization.key == context_.root.key);
  if (materialization.eval.terminal != TerminalKind::kNonTerminal) {
    PublishMaterialization(materialization.key,
                           std::move(materialization.eval));
    return;
  }
  if (auto cached = context_.backend.GetCachedEvaluation(
          EvalPosition{.pos = materialization.history.GetPositions(),
                       .legal_moves = materialization.eval.moves})) {
    assert(cached->p.size() == materialization.eval.moves.size());
    materialization.eval.leaf = {
        .q = cached->q, .d = cached->d, .m = cached->m};
    materialization.eval.priors = std::move(cached->p);
    SortByPrior(materialization.eval);
    context_.metrics.eval_requests.fetch_add(1);
    context_.metrics.cache_hits.fetch_add(1);
    PublishMaterialization(materialization.key,
                           std::move(materialization.eval));
    return;
  }
  materialization.eval.priors.resize(materialization.eval.moves.size());
  materialization.state = Materialization::State::kPending;
  context_.metrics.eval_requests.fetch_add(1);
  queued_evals_.push_back(std::move(materialization));
}

MaterializationTable::Waiters VisitWorker::CloseMaterialization(NodeKey key) {
  return context_.materializations.Close(key);
}

void VisitWorker::PublishMaterialization(NodeKey key, NodeEval eval) {
  const bool accepted = context_.algorithm.InsertNode(key, eval);
  const auto waiters = CloseMaterialization(key);
  if (key == context_.root.key && accepted) notify_controller_ = true;
  assert(waiters.owner.worker == worker_id_);
  if (accepted) {
    context_.metrics.graph_nodes_created.fetch_add(1);
    RaiseHighWater(context_.metrics.graph_size_high_water,
                   context_.algorithm.GetGraphSize());
    MaybeRequestEviction();
  } else {
    context_.metrics.publications_rejected.fetch_add(1);
  }
  // The owner backs up the new leaf value; any remaining waiters release their
  // stale paths and return their permits so selection restarts from the root. A
  // rejected publication restarts everyone from the root.
  const auto wake = [&](MaterializationTable::Waiter waiter, bool owner) {
    DeliverWakeup(accepted && owner
                      ? VisitWakeup{.id = waiter.id,
                                    .worker = waiter.worker,
                                    .kind = VisitWakeup::Kind::kBackup,
                                    .is_waiter = false,
                                    .terminal = eval.terminal,
                                    .value = eval.leaf}
                      : VisitWakeup{.id = waiter.id,
                                    .worker = waiter.worker,
                                    .kind = VisitWakeup::Kind::kRestartAtRoot,
                                    .is_waiter = !owner});
  };
  // Wake the owner first so ProcessInbox backs it up before any waiter resumes.
  wake(waiters.owner, true);
  for (const auto& waiter : waiters.waiters) wake(waiter, false);
}

bool VisitWorker::TryRestoreMaterialization(NodeKey key,
                                            absl::Span<const uint8_t> record) {
  const bool is_root = key == context_.root.key;
  if (!context_.algorithm.RestoreNode(key, record, is_root)) return false;
  const auto waiters = CloseMaterialization(key);
  if (is_root) notify_controller_ = true;
  assert(waiters.owner.worker == worker_id_);
  context_.metrics.nodes_restored.fetch_add(1);
  RaiseHighWater(context_.metrics.graph_size_high_water,
                 context_.algorithm.GetGraphSize());
  MaybeRequestEviction();
  // The node has its statistics back and nothing new to back up, so the owner
  // and any remaining waiters select below it.
  const auto wake = [&](MaterializationTable::Waiter waiter, bool is_waiter) {
    DeliverWakeup({.id = waiter.id,
                   .worker = waiter.worker,
                   .kind = VisitWakeup::Kind::kRestored,
                   .is_waiter = is_waiter});
  };
  wake(waiters.owner, false);
  for (const auto& waiter : waiters.waiters) wake(waiter, true);
  return true;
}

void VisitWorker::CancelMaterialization(NodeKey key) {
  // Only called on stop, for evaluations that will never be computed. The
  // owner and any remaining waiters are still alive and must be woken to
  // cancel.
  const auto waiters = CloseMaterialization(key);
  assert(waiters.owner.worker == worker_id_);
  const auto wake = [&](MaterializationTable::Waiter waiter, bool is_waiter) {
    DeliverWakeup({.id = waiter.id,
                   .worker = waiter.worker,
                   .kind = VisitWakeup::Kind::kCancel,
                   .is_waiter = is_waiter});
  };
  wake(waiters.owner, false);
  for (const auto& waiter : waiters.waiters) wake(waiter, true);
}

void VisitWorker::MaybeRequestEviction() {
  // Wakes the eviction worker once the graph outgrows its limit.
  if (context_.eviction_worker && context_.settings.graph_node_limit > 0 &&
      context_.algorithm.GetGraphSize() > context_.settings.graph_node_limit) {
    context_.eviction_worker->Notify();
  }
}

size_t VisitWorker::MaxItemsInFlight() const {
  return kMaxItemsInFlightBatches *
         static_cast<size_t>(context_.settings.minibatch_size);
}

bool VisitWorker::CanSendJob() const {
  return jobs_in_flight_ < kMaxJobsInFlight &&
         materializations_in_flight_ < MaxItemsInFlight();
}

void VisitWorker::SendJobs() {
  // Small whole jobs leave room to collect more cache misses without exceeding
  // the backend batch. The materializations-in-flight cap bounds loads and
  // evaluations.
  const size_t max_job_items =
      CeilDiv(static_cast<size_t>(context_.settings.minibatch_size),
              kJobsPerBatch);
  const size_t max_in_flight = MaxItemsInFlight();
  const auto take_front = [&](std::deque<Materialization>& from) {
    const size_t count = std::min({from.size(), max_job_items,
                                   max_in_flight - materializations_in_flight_});
    std::vector<Materialization> out;
    out.reserve(count);
    for (size_t i = 0; i < count; ++i) {
      out.push_back(std::move(from.front()));
      from.pop_front();
    }
    return out;
  };

  while (!IsStopping() && CanSendJob() && HasQueuedIo()) {
    const bool is_load = !queued_loads_.empty();
    auto job = std::make_unique<AsyncJob>(AsyncJob{
        .worker = worker_id_,
        .queued_at = std::chrono::steady_clock::now(),
        .materializations =
            take_front(is_load ? queued_loads_ : queued_evals_),
    });

    ++jobs_in_flight_;
    materializations_in_flight_ += job->items();
    RaiseHighWater(context_.metrics.io_jobs_high_water,
                   context_.jobs_in_flight.fetch_add(1) + 1);
    if (is_load) {
      assert(context_.store);
      context_.store_jobs.Push(std::move(job));
    } else {
      context_.eval_workers.PushJob(std::move(job));
    }
  }
  if (!IsStopping()) return;
  // Cancel queued materializations that will not be sent.
  for (auto* materializations : {&queued_loads_, &queued_evals_}) {
    for (const auto& materialization : *materializations) {
      CancelMaterialization(materialization.key);
    }
    materializations->clear();
  }
}

void VisitWorker::FinishJob(std::unique_ptr<AsyncJob> job) {
  assert(jobs_in_flight_ > 0);
  for (auto& materialization : job->materializations) {
    switch (materialization.state) {
      case Materialization::State::kEvaluated:
        SortByPrior(materialization.eval);
        PublishMaterialization(materialization.key,
                               std::move(materialization.eval));
        break;
      case Materialization::State::kStoreHit:
        context_.metrics.node_store_hits.fetch_add(1);
        if (!TryRestoreMaterialization(materialization.key,
                                       materialization.record)) {
          // Rejected record: evaluate the node instead.
          context_.metrics.restores_rejected.fetch_add(1);
          materialization.record.clear();
          EvaluateMaterialization(std::move(materialization));
        }
        break;
      case Materialization::State::kStoreMiss:
        context_.metrics.node_store_misses.fetch_add(1);
        EvaluateMaterialization(std::move(materialization));
        break;
      case Materialization::State::kPending:
      case Materialization::State::kQueued:
        CancelMaterialization(materialization.key);
        break;
    }
  }
  --jobs_in_flight_;
  assert(materializations_in_flight_ >= job->items());
  materializations_in_flight_ -= job->items();
  // Decrement last: publication is part of the job.
  context_.jobs_in_flight.fetch_sub(1);
}

}  // namespace lczero::lc5

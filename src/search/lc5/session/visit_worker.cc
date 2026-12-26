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
      inbox_(context.visit_worker_inboxes[worker_id]) {
  ResetCollisions();
}

bool VisitWorker::IsDrained() {
  absl::MutexLock lock(inbox_.mutex);
  return inbox_.wakeups.empty() && inbox_.completions.empty() &&
         drained_.load();
}

//////////////////////////////////////////////////////////////////////////////
// Visits: admission, the worker loop and each visit's steps.
//////////////////////////////////////////////////////////////////////////////

bool VisitWorker::AdmitNewRootVisits() {
  // A modest per-worker share prevents one worker from monopolizing the pool.
  // Cap the burst by `remaining_collision_visits_count_` so small trees
  // (remaining_collision_visits_count_ == 1) pause immediately after a root
  // collision without over-admitting visits, and in single-worker mode by the
  // remaining capacity in the current batch so we never over-admit past a
  // batch boundary.
  const size_t share = CeilDiv(context_.visit_pool.capacity(),
                               context_.visit_worker_inboxes.size());
  size_t max_burst = std::min<size_t>(
      kVisitsPerPass,
      static_cast<size_t>(std::max(1, remaining_collision_visits_count_)));
  if (IsSingleWorker()) {
    const size_t target_batch_size =
        static_cast<size_t>(context_.settings.minibatch_size);
    const size_t queued_count = queued_loads_.size() + queued_evals_.size();
    if (queued_count < target_batch_size) {
      max_burst = std::min(max_burst, target_batch_size - queued_count);
    }
  }
  const size_t count =
      std::min(max_burst, share - std::min(share, active_visits_));
  const size_t granted = context_.limiter.TryAcquireVisits(worker_id_, count);
  for (size_t i = 0; i < granted; ++i) {
    Visit* visit = context_.visit_pool.Allocate();
    assert(visit != nullptr);
    visit->tip_node_history.Reserve(context_.root.history.GetLength() + 64);
    visit->tip_node_history = context_.root.history;
    visit->tip_node_key = context_.root.key;
    ready_visits_.push_back(visit->id);
  }
  active_visits_ += granted;
  RaiseHighWater(context_.metrics.visits_ready_high_water,
                 ready_visits_.size());
  return granted > 0;
}

void VisitWorker::WakeAdmissionWaiters(bool is_progress_made) {
  for (size_t index : context_.limiter.TakeWorkersToWake(is_progress_made)) {
    auto& inbox = context_.visit_worker_inboxes[index];
    absl::MutexLock lock(inbox.mutex);
    inbox.admission_ready = true;
  }
}

void VisitWorker::DeliverWakeup(const VisitWakeup& wakeup) {
  assert(wakeup.worker == worker_id_);
  local_wakeups_.push_back(wakeup);
}

void VisitWorker::HandleWakeup(const VisitWakeup& wakeup) {
  Visit& visit = context_.visit_pool.Get(wakeup.id);
  // Even on stop, visits that already have a leaf value to back up may finish.
  if (wakeup.kind == VisitWakeup::Kind::kBackup) {
    context_.algorithm.BackupVisit(visit, wakeup.value, context_.metrics,
                                   wakeup.terminal);
    ReleaseVisit(visit.id, /*completed=*/true);
    return;
  }
  if (wakeup.kind == VisitWakeup::Kind::kCancel || IsStopping()) {
    CancelVisit(visit);
    return;
  }
  context_.metrics.visits_resumed.fetch_add(1);
  ready_visits_.push_back(wakeup.id);
}

void VisitWorker::RunBlocking() {
  for (;;) {
    ProcessInbox();  // Ingest finished store/eval jobs and visit wakeups.
    const bool stopping = IsStopping();
    if (stopping) {
      visits_cancelled_ = true;
      ResetCollisions();
    }
    // Step up to kVisitsPerPass visits (or cancel all remaining visits when
    // stopping). Admit new root visits only when ready_visits_ is empty and
    // collision admission is not paused.
    is_cannot_admit_ = false;
    for (size_t i = 0;; ++i) {
      // Process wakeups queued for this worker's own visits (e.g. synchronous
      // terminal/cached leaf completions from AdvanceVisit).
      DrainLocalWakeups();
      if (ready_visits_.empty() && !IsStopping() && !is_collision_paused_ &&
          !IsBatchPipelineFull()) {
        if (!AdmitNewRootVisits()) {
          is_cannot_admit_ = true;
          break;
        }
      }
      if (ready_visits_.empty() || (!stopping && i == kVisitsPerPass)) break;
      const VisitId id = ready_visits_.front();
      ready_visits_.pop_front();
      AdvanceVisit(id);
      if (!stopping && (is_collision_paused_ || HasReachedBatchTarget() ||
                        HasReachedOooLimit())) {
        break;
      }
    }
    DrainLocalWakeups();
    SendJobs();  // Dispatch queued store loads and NN evals as whole batches.
    FlushNotifications();  // Signal controller, admission waiters, evaluator.
    if (shutdown_) break;
    if (HasReadyWork()) continue;  // Start next pass without locking inbox_.
    if (is_collision_paused_ && !IsStopping()) {
      if (IsSingleWorker()) {
        if (materializations_in_flight_ == 0) {
          ResetCollisions();
          ReportProducingStatus(true);
          continue;
        }
      } else if (!context_.limiter.PauseForProgress(worker_id_,
                                                    collision_epoch_)) {
        ResetCollisions();
        ReportProducingStatus(true);
        continue;
      }
    }
    // Sleep until new inbox work, admission/progress wakeup, or stop/shutdown.
    absl::MutexLock lock(inbox_.mutex);
    const auto ready = [&] {
      inbox_.mutex.AssertReaderHeld();
      return inbox_.shutdown || inbox_.admission_ready ||
             !inbox_.wakeups.empty() || !inbox_.completions.empty() ||
             (!visits_cancelled_ && IsStopping());
    };
    inbox_.mutex.Await(absl::Condition(&ready));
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
  }
  if (admission_ready || !wakeups.empty() || !completions.empty()) {
    // Evaluator needs to know when workers are stuck to flush partial batch.
    ReportProducingStatus(true);
    // Mark not drained while processing swapped-out inbox items.
    if (drained_.exchange(false)) notify_controller_ = true;
  }
  for (const auto& wakeup : wakeups) HandleWakeup(wakeup);
  for (auto& job : completions) FinishJob(std::move(job));
  DrainLocalWakeups();
  const bool is_epoch_advanced =
      collision_epoch_ != context_.limiter.completion_epoch();
  if (!completions.empty() ||
      (!IsSingleWorker() && is_epoch_advanced &&
       (is_collision_paused_ || !active_collisions_.empty()))) {
    ResetCollisions();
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
  const bool drained =
      visits_cancelled_ && active_visits_ == 0 && active_collisions_.empty() &&
      materializations_in_flight_ == 0 && jobs_in_flight_count_ == 0 &&
      !HasQueuedIo() && local_wakeups_.empty();
  if (drained_.exchange(drained) != drained) notify_controller_ = true;
  const bool is_progress_made = std::exchange(notify_progress_waiters_, false);
  const bool is_slot_freed = std::exchange(notify_slot_waiters_, false);
  if (is_progress_made || is_slot_freed) {
    WakeAdmissionWaiters(is_progress_made);
  }
  if (std::exchange(notify_controller_, false)) {
    context_.controller_signal.Notify();
  }
  ReportProducingStatus(CanSendJob() && HasReadyWork());
}

bool VisitWorker::HasReadyWork() const {
  if (!local_wakeups_.empty()) return true;
  if (IsStopping()) return false;
  if (!ready_visits_.empty()) return true;
  if (is_collision_paused_ || is_cannot_admit_ || IsBatchPipelineFull()) {
    return false;
  }
  return !HasQueuedIo() || CanSendJob();
}

bool VisitWorker::HasReachedOooLimit() const {
  if (context_.settings.max_out_of_order_evals_factor <= 0.0f) return false;
  const size_t max_ooo_visits_count =
      static_cast<size_t>(context_.settings.max_out_of_order_evals_factor *
                          static_cast<float>(context_.settings.minibatch_size));
  return max_ooo_visits_count > 0 &&
         ooo_visits_since_flush_count_ >= max_ooo_visits_count;
}

bool VisitWorker::IsBackendIdle() const {
  if (IsSingleWorker()) return materializations_in_flight_ == 0;
  return context_.eval_workers.IsIdle() &&
         context_.store_jobs_in_flight.load(std::memory_order_acquire) == 0;
}

void VisitWorker::AdvanceVisit(VisitId id) {
  Visit& visit = context_.visit_pool.Get(id);
  for (;;) {
    if (IsStopping()) {
      CancelVisit(visit);
      return;
    }
    const auto result = context_.algorithm.RunVisit(visit, context_.metrics);
    if (result == SearchAlgorithm::RunResult::kCompleted) {
      ++ooo_visits_since_flush_count_;
      ReleaseVisit(visit.id, /*completed=*/true);
      return;
    }
    if (result == SearchAlgorithm::RunResult::kCollision) {
      HandleCollision(visit);
      return;
    }
    // If the node happens to have appeared meanwhile, SuspendOrCollideVisit
    // returns false and we continue descending.
    if (SuspendOrCollideVisit(visit)) return;
  }
}

void VisitWorker::HandleCollision(Visit& visit) {
  is_collision_seen_since_flush_ = true;
  if (visit.path.empty()) {
    // Root selected an unvisited edge already in flight (or root itself is
    // already open); no ancestors exist to upsize, so pause admission until a
    // completion arrives (matching dag_classic).
    remaining_collision_visits_count_ = 0;
    is_collision_paused_ = true;
    context_.metrics.collision_events.fetch_add(1);
    ReleaseCollisionVisit(visit.id);
    RefundUnstartedReadyVisits();
    return;
  }
  if (remaining_collision_visits_count_ <= 0 ||
      remaining_collision_events_count_ <= 0) {
    context_.algorithm.CancelVisit(visit);
    is_collision_paused_ = true;
    ReleaseCollisionVisit(visit.id);
    RefundUnstartedReadyVisits();
    return;
  }
  const int extra_in_flight_count = std::clamp(
      visit.min_visits_to_change, 1, remaining_collision_visits_count_);
  // `visit.path` already holds 1 tentative `in_flight` on each edge; add the
  // remaining `extra_in_flight_count - 1` so ancestors divert in one collision
  // event.
  if (extra_in_flight_count > 1) {
    context_.algorithm.AddPathInFlight(
        visit.path, static_cast<uint32_t>(extra_in_flight_count - 1));
  }
  active_collisions_.push_back(
      {.path = std::move(visit.path),
       .in_flight_count = static_cast<uint32_t>(extra_in_flight_count)});
  remaining_collision_visits_count_ -= extra_in_flight_count;
  --remaining_collision_events_count_;
  context_.metrics.collision_events.fetch_add(1);
  context_.metrics.collision_visits.fetch_add(
      static_cast<uint64_t>(extra_in_flight_count));
  ReleaseCollisionVisit(visit.id);
  if (remaining_collision_visits_count_ <= 0 ||
      remaining_collision_events_count_ <= 0) {
    is_collision_paused_ = true;
    RefundUnstartedReadyVisits();
  }
}

void VisitWorker::ReleaseActiveCollisions() {
  for (const ActiveCollision& collision : active_collisions_) {
    context_.algorithm.ReleasePathInFlight(collision.path,
                                           collision.in_flight_count);
  }
  active_collisions_.clear();
}

void VisitWorker::ResetCollisions() {
  ReleaseActiveCollisions();
  const uint64_t completed_visits =
      context_.metrics.visits_completed.load(std::memory_order_relaxed);
  const uint64_t tree_visits = context_.root_visits_at_start + completed_visits;
  const uint64_t node_limit = context_.limiter.node_limit();
  const uint64_t remaining_node_budget =
      completed_visits < node_limit ? node_limit - completed_visits : 0;
  const uint64_t remaining_playouts =
      std::min(remaining_node_budget,
               context_.remaining_playouts.load(std::memory_order_relaxed));
  remaining_collision_visits_count_ = CalculateCollisionsLeft(
      std::min(tree_visits, remaining_playouts), context_.settings);
  remaining_collision_events_count_ = context_.settings.max_collision_events;
  collision_epoch_ = context_.limiter.completion_epoch();
  is_collision_paused_ = false;
  ooo_visits_since_flush_count_ = 0;
  is_collision_seen_since_flush_ = false;
}

void VisitWorker::RefundUnstartedReadyVisits() {
  std::deque<VisitId> remaining;
  while (!ready_visits_.empty()) {
    const VisitId id = ready_visits_.front();
    ready_visits_.pop_front();
    Visit& visit = context_.visit_pool.Get(id);
    if (visit.path.empty()) {
      ReleaseCollisionVisit(id);
    } else {
      remaining.push_back(id);
    }
  }
  ready_visits_.swap(remaining);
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
  const uint64_t new_epoch =
      context_.limiter.ReleaseVisits(1, /*is_refund_budget=*/false);
  // Advance collision_epoch_ on our own OOO completions so ProcessInbox does
  // not mistake local cache/terminal completions for a peer batch completion
  // and wipe active_collisions_ mid-batch.
  if (!is_collision_paused_ && new_epoch == collision_epoch_ + 1) {
    collision_epoch_ = new_epoch;
  }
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
  notify_progress_waiters_ = true;
}

void VisitWorker::ReleaseCollisionVisit(VisitId id) {
  --active_visits_;
  context_.visit_pool.Release(id);
  context_.limiter.ReleaseVisits(1, /*is_refund_budget=*/true);
  notify_slot_waiters_ = true;
}

//////////////////////////////////////////////////////////////////////////////
// Materialization: opening, closing and jobs.
//////////////////////////////////////////////////////////////////////////////

bool VisitWorker::SuspendOrCollideVisit(Visit& visit) {
  const MaterializationTable::OpenStatus status =
      context_.materializations.TryOpen(
          visit.tip_node_key, visit.id, worker_id_,
          [&] { return !context_.algorithm.ContainsNode(visit.tip_node_key); });
  if (status == MaterializationTable::OpenStatus::kNotNeeded) return false;

  if (status == MaterializationTable::OpenStatus::kAlreadyOpen) {
    HandleCollision(visit);
    return true;
  }

  context_.metrics.visits_suspended.fetch_add(1);
  context_.metrics.materializations_started.fetch_add(1);
  MaybeRequestEviction();
  Materialization materialization{
      .key = visit.tip_node_key,
      .history = AcquireHistory(visit.tip_node_history)};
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
    RecycleHistory(std::move(materialization.history));
    return;
  }
  materialization.eval = DetectTerminal(
      materialization.history, materialization.key == context_.root.key);
  if (materialization.eval.terminal != TerminalKind::kNonTerminal) {
    ++ooo_visits_since_flush_count_;
    PublishMaterialization(materialization.key,
                           std::move(materialization.eval));
    RecycleHistory(std::move(materialization.history));
    return;
  }
  context_.metrics.eval_requests.fetch_add(1);
  if (context_.eval_workers.TryEvaluateCached(materialization)) {
    ++ooo_visits_since_flush_count_;
    SortByPrior(materialization.eval);
    PublishMaterialization(materialization.key,
                           std::move(materialization.eval));
    RecycleHistory(std::move(materialization.history));
    return;
  }
  materialization.eval.priors.resize(materialization.eval.moves.size());
  materialization.state = Materialization::State::kPending;
  queued_evals_.push_back(std::move(materialization));
}

MaterializationTable::Owner VisitWorker::CloseMaterialization(NodeKey key) {
  return context_.materializations.Close(key);
}

void VisitWorker::PublishMaterialization(NodeKey key, NodeEval eval) {
  const bool accepted = context_.algorithm.InsertNode(key, eval);
  const auto owner = CloseMaterialization(key);
  if (key == context_.root.key && accepted) notify_controller_ = true;
  assert(owner.worker == worker_id_);
  if (accepted) {
    context_.metrics.graph_nodes_created.fetch_add(1);
    RaiseHighWater(context_.metrics.graph_size_high_water,
                   context_.algorithm.GetGraphSize());
    MaybeRequestEviction();
  } else {
    context_.metrics.publications_rejected.fetch_add(1);
  }
  DeliverWakeup(accepted ? VisitWakeup{.id = owner.id,
                                       .worker = owner.worker,
                                       .kind = VisitWakeup::Kind::kBackup,
                                       .terminal = eval.terminal,
                                       .value = eval.leaf}
                         : VisitWakeup{.id = owner.id,
                                       .worker = owner.worker,
                                       .kind = VisitWakeup::Kind::kRestored});
}

bool VisitWorker::TryRestoreMaterialization(NodeKey key,
                                            absl::Span<const uint8_t> record) {
  const bool is_root = key == context_.root.key;
  if (!context_.algorithm.RestoreNode(key, record, is_root)) return false;
  const auto owner = CloseMaterialization(key);
  if (is_root) notify_controller_ = true;
  assert(owner.worker == worker_id_);
  context_.metrics.nodes_restored.fetch_add(1);
  RaiseHighWater(context_.metrics.graph_size_high_water,
                 context_.algorithm.GetGraphSize());
  MaybeRequestEviction();
  context_.limiter.NotifyProgress();
  notify_progress_waiters_ = true;
  DeliverWakeup({.id = owner.id,
                 .worker = owner.worker,
                 .kind = VisitWakeup::Kind::kRestored});
  return true;
}

void VisitWorker::CancelMaterialization(NodeKey key) {
  // Only called on stop, for evaluations that will never be computed. The
  // owner is still alive and must be woken to cancel.
  const auto owner = CloseMaterialization(key);
  assert(owner.worker == worker_id_);
  DeliverWakeup({.id = owner.id,
                 .worker = owner.worker,
                 .kind = VisitWakeup::Kind::kCancel});
}

void VisitWorker::MaybeRequestEviction() {
  // Wakes the eviction worker once the graph outgrows its limit.
  if (context_.eviction_worker && context_.settings.graph_node_limit > 0 &&
      context_.algorithm.GetGraphSize() > context_.settings.graph_node_limit) {
    context_.eviction_worker->Notify();
  }
}

size_t VisitWorker::MaxItemsInFlight() const {
  return static_cast<size_t>(std::max(2, context_.settings.eval_threads)) *
         static_cast<size_t>(context_.settings.minibatch_size);
}

bool VisitWorker::CanSendJob() const {
  return materializations_in_flight_ < MaxItemsInFlight();
}

PositionHistory VisitWorker::AcquireHistory(const PositionHistory& source) {
  PositionHistory history;
  if (!free_histories_.empty()) {
    history = std::move(free_histories_.back());
    free_histories_.pop_back();
  } else {
    history.Reserve(context_.root.history.GetLength() + 64);
  }
  history = source;
  return history;
}

void VisitWorker::RecycleHistory(PositionHistory&& history) {
  if (free_histories_.size() >= kMaxRecycledHistoriesCount) return;
  history.Trim(0);
  free_histories_.push_back(std::move(history));
}

void VisitWorker::ReportProducingStatus(bool producing) {
  if (producing_ == producing) return;
  producing_ = producing;
  if (producing) {
    context_.eval_workers.OnProducerActive();
  } else {
    context_.eval_workers.OnProducerBlocked();
  }
}

void VisitWorker::SendJobs() {
  if (IsStopping()) {
    // Cancel queued materializations that will not be sent.
    for (auto* materializations : {&queued_loads_, &queued_evals_}) {
      for (auto& materialization : *materializations) {
        CancelMaterialization(materialization.key);
        RecycleHistory(std::move(materialization.history));
      }
      materializations->clear();
    }
    return;
  }

  const bool is_single_worker = IsSingleWorker();
  const bool is_ooo_limit_reached = HasReachedOooLimit();
  const bool is_batch_target_reached = HasReachedBatchTarget();
  const bool is_idle_gpu_early_flush =
      is_single_worker && context_.settings.eval_threads > 1 &&
      is_collision_seen_since_flush_ && HasQueuedIo() && IsBackendIdle();
  const bool is_end_of_search_flush =
      is_cannot_admit_ && (materializations_in_flight_ == 0 ||
                           context_.limiter.IsBudgetExhausted());
  const bool is_batch_ready_to_flush =
      !is_single_worker || is_batch_target_reached || is_collision_paused_ ||
      is_ooo_limit_reached || is_idle_gpu_early_flush || is_end_of_search_flush;

  if (!is_batch_ready_to_flush) return;

  // Send whole batches (up to minibatch_size per AsyncJob) so each GPU
  // evaluation completes atomically in one FinishJob call without mid-batch
  // ResetCollisions thrashing.
  const size_t target_batch_size =
      static_cast<size_t>(context_.settings.minibatch_size);
  const size_t max_in_flight = MaxItemsInFlight();
  const auto take_front = [&](std::deque<Materialization>& from) {
    const size_t count =
        std::min({from.size(), target_batch_size,
                  max_in_flight - materializations_in_flight_});
    std::vector<Materialization> out;
    out.reserve(count);
    for (size_t i = 0; i < count; ++i) {
      out.push_back(std::move(from.front()));
      from.pop_front();
    }
    return out;
  };

  bool is_batch_flushed = false;
  while (CanSendJob() && HasQueuedIo() && !IsBatchPipelineFull()) {
    const bool is_load = !queued_loads_.empty();
    auto job = std::make_unique<AsyncJob>(AsyncJob{
        .worker = worker_id_,
        .queued_at = std::chrono::steady_clock::now(),
        .materializations = take_front(is_load ? queued_loads_ : queued_evals_),
        .is_store_load = is_load,
        .is_flush_batch = is_single_worker,
    });

    materializations_in_flight_ += job->items();
    ++jobs_in_flight_count_;
    RaiseHighWater(context_.metrics.io_jobs_high_water,
                   context_.jobs_in_flight.fetch_add(1) + 1);
    if (is_load) {
      assert(context_.store);
      context_.store_jobs_in_flight.fetch_add(1, std::memory_order_acq_rel);
      context_.store_jobs.Push(std::move(job));
    } else {
      context_.eval_workers.PushJob(std::move(job));
    }
    is_batch_flushed = true;
  }

  // Cancel temporary ancestor collision VL at every batch boundary (or OOO
  // limit) so the next batch gathers cleanly without stale collision VL from
  // the batch just sent.
  if (is_batch_flushed || is_ooo_limit_reached) {
    if (is_collision_paused_) {
      if (is_single_worker) ReleaseActiveCollisions();
      ooo_visits_since_flush_count_ = 0;
      is_collision_seen_since_flush_ = false;
    } else if (is_single_worker || is_ooo_limit_reached ||
               is_batch_target_reached) {
      ResetCollisions();
    }
  }
}

void VisitWorker::FinishJob(std::unique_ptr<AsyncJob> job) {
  for (auto& materialization : job->materializations) {
    switch (materialization.state) {
      case Materialization::State::kEvaluated:
        SortByPrior(materialization.eval);
        PublishMaterialization(materialization.key,
                               std::move(materialization.eval));
        RecycleHistory(std::move(materialization.history));
        break;
      case Materialization::State::kStoreHit:
        context_.metrics.node_store_hits.fetch_add(1);
        if (!TryRestoreMaterialization(materialization.key,
                                       materialization.record)) {
          // Rejected record: evaluate the node instead.
          context_.metrics.restores_rejected.fetch_add(1);
          materialization.record.clear();
          EvaluateMaterialization(std::move(materialization));
        } else {
          RecycleHistory(std::move(materialization.history));
        }
        break;
      case Materialization::State::kStoreMiss:
        context_.metrics.node_store_misses.fetch_add(1);
        EvaluateMaterialization(std::move(materialization));
        break;
      case Materialization::State::kPending:
      case Materialization::State::kQueued:
        CancelMaterialization(materialization.key);
        RecycleHistory(std::move(materialization.history));
        break;
    }
  }
  assert(materializations_in_flight_ >= job->items());
  materializations_in_flight_ -= job->items();
  if (!job->is_split_job) {
    assert(jobs_in_flight_count_ > 0);
    --jobs_in_flight_count_;
  }
  if (job->is_store_load) {
    context_.store_jobs_in_flight.fetch_sub(1, std::memory_order_acq_rel);
  }
  // Decrement last: publication is part of the job.
  context_.jobs_in_flight.fetch_sub(1);
}

}  // namespace lczero::lc5

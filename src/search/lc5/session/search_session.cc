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

#include "search/lc5/session/search_session.h"

#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "search/lc5/batch_gather.h"

namespace lczero::lc5 {
namespace {

using std::chrono::steady_clock;
constexpr auto kInfoInterval = std::chrono::seconds(1);
// How often the controller polls for info changes and smart pruning.
constexpr auto kControllerInterval = std::chrono::milliseconds(10);
// Root visits are counted in uint32_t; classic caps a search the same way.
constexpr uint64_t kMaxRootVisits = 4'000'000'000;

// Visits a search may complete: `go nodes`, if given and not pondering, but
// never so many that the root's visit count would overflow, and at least one if
// the root is not yet materialized.
uint64_t GetNodeLimit(const GoParams& go_params, const NodeSummary& root) {
  uint64_t limit = kMaxRootVisits - std::min(root.visits, kMaxRootVisits);
  if (!go_params.ponder && go_params.nodes && *go_params.nodes >= 0) {
    limit = std::min(limit, static_cast<uint64_t>(*go_params.nodes));
  }
  if (!root.materialized) limit = std::max<uint64_t>(limit, 1);
  return limit;
}

// Always-illegal move ("h1h1q", distinct from Move{} "a1a1") emitted when the
// root has no PV so any missing-move bug is caught immediately.
constexpr Move kInvalidMove =
    Move::WhitePromotion(kSquareH1, kSquareH1, kQueen);

// Session-owned LeafSink bridging SearchAlgorithm::GatherBatch with Backend,
// lazy BackendComputation creation, in_flight_keys_, stop, and idle-eval state.
class SessionLeafSink final : public LeafSink {
 public:
  SessionLeafSink(Backend* backend, GatheredBatch& batch,
                  absl::flat_hash_set<NodeKey>& in_flight_keys,
                  const std::atomic<bool>& is_stopping,
                  const std::atomic<size_t>* active_eval_batches_count,
                  size_t max_leaves_count, Metrics& metrics)
      : backend_(backend),
        batch_(batch),
        in_flight_keys_(in_flight_keys),
        is_stopping_(is_stopping),
        active_eval_batches_count_(active_eval_batches_count),
        metrics_(metrics) {
    // Pre-reserve so BackendComputation::AddInput pointers into
    // `batch_.leaves[i]` never invalidate due to vector reallocation.
    batch_.leaves.reserve(max_leaves_count);
  }

  bool ShouldStopGathering() const override {
    if (is_stopping_.load(std::memory_order_relaxed)) return true;
    return active_eval_batches_count_ != nullptr && !batch_.leaves.empty() &&
           active_eval_batches_count_->load(std::memory_order_relaxed) == 0;
  }

  bool IsInFlight(NodeKey key) const override {
    return in_flight_keys_.contains(key);
  }

  LeafSubmitResult SubmitLeaf(const PendingLeaf& pending,
                              NodeEval& eval) override {
    if (is_stopping_.load(std::memory_order_relaxed)) {
      return LeafSubmitResult::kStopped;
    }
    metrics_.eval_requests.fetch_add(1, std::memory_order_relaxed);

    assert(batch_.leaves.size() < batch_.leaves.capacity());
    auto& leaf = batch_.leaves.emplace_back();
    leaf.recent_positions_count =
        CopyRecentPositions(*pending.history, leaf.recent_positions);

    // Probe Backend::GetCachedEvaluation before creating a BackendComputation
    // so batches consisting entirely of cache hits allocate no computation.
    if (!batch_.computation) {
      if (auto cached = backend_->GetCachedEvaluation(EvalPosition{
              .pos = leaf.recent_position_span(), .legal_moves = eval.moves})) {
        assert(eval.moves.empty() || cached->p.size() == eval.moves.size());
        eval.leaf = {.q = cached->q, .d = cached->d, .m = cached->m};
        eval.priors = std::move(cached->p);
        batch_.leaves.pop_back();
        metrics_.cache_hits.fetch_add(1, std::memory_order_relaxed);
        return LeafSubmitResult::kCacheHit;
      }
      batch_.computation = backend_->CreateComputation();
    }

    leaf.eval = std::move(eval);
    leaf.eval.priors.resize(leaf.eval.moves.size());
    const auto add_result = batch_.computation->AddInput(
        EvalPosition{.pos = leaf.recent_position_span(),
                     .legal_moves = leaf.eval.moves},
        EvalResultPtr{.q = &leaf.eval.leaf.q,
                      .d = &leaf.eval.leaf.d,
                      .m = &leaf.eval.leaf.m,
                      .p = leaf.eval.priors});
    if (add_result == BackendComputation::FETCHED_IMMEDIATELY) {
      eval = std::move(leaf.eval);
      batch_.leaves.pop_back();
      metrics_.cache_hits.fetch_add(1, std::memory_order_relaxed);
      return LeafSubmitResult::kCacheHit;
    }

    leaf.key = pending.key;
    leaf.path.assign(pending.path.begin(), pending.path.end());
    leaf.is_root = pending.is_root;
    leaf.first_two_fold_step_index = pending.first_two_fold_step_index;
    leaf.two_fold_cycle_plies = pending.two_fold_cycle_plies;
    in_flight_keys_.insert(pending.key);
    return LeafSubmitResult::kQueued;
  }

 private:
  Backend* const backend_;
  GatheredBatch& batch_;
  absl::flat_hash_set<NodeKey>& in_flight_keys_;
  const std::atomic<bool>& is_stopping_;
  const std::atomic<size_t>* const active_eval_batches_count_;
  Metrics& metrics_;
};

}  // namespace

SearchSession::SearchSession(SearchAlgorithm* algorithm, Backend* backend,
                             UciResponder* responder,
                             Settings::Resolved settings,
                             TimeManager::MoveBudget time_budget,
                             VisitOrigin root, GoParams go_params,
                             steady_clock::time_point start_time)
    : algorithm_(algorithm),
      backend_(backend),
      responder_(responder),
      settings_(settings),
      root_(std::move(root)),
      start_time_(start_time),
      time_budget_(std::move(time_budget)),
      may_stop_early_(!go_params.infinite && !go_params.ponder),
      root_visits_at_start_([&] {
        algorithm_->PrepareRoot(root_.key);
        return algorithm_->GetNodeSummary(root_.key).visits;
      }()),
      scratch_history_(root_.history),
      eval_workers_({.settings = settings_,
                     .is_stopping = is_stopping_,
                     .metrics = metrics_,
                     .completed_batches = completed_batches_}),
      eviction_worker_({
          .algorithm = algorithm_,
          .keep = root_.key,
          .root_fp =
              MakeReachabilityFingerprint(root_.history.Last().GetBoard()),
          .max_graph_size = settings_.graph_node_limit,
          .metrics = &metrics_,
      }) {
  const NodeSummary root_summary = algorithm_->GetNodeSummary(root_.key);
  node_limit_.store(GetNodeLimit(go_params, root_summary),
                    std::memory_order_relaxed);
  scratch_history_.Reserve(root_.history.GetLength() + 256);
}

SearchSession::~SearchSession() {
  Abort();
  Wait();
}

void SearchSession::Start() {
  if (is_started_.exchange(true)) return;
  if (node_limit_.load(std::memory_order_relaxed) == 0 ||
      time_budget_.ShouldStop(steady_clock::now())) {
    Stop();
  }
  if (!IsStopping()) {
    eviction_worker_.StartActiveSearchEviction();
    eval_workers_.Start();
  }
  gatherer_thread_ = std::thread(&SearchSession::RunGathererLoopBlocking, this);
  controller_thread_ =
      std::thread(&SearchSession::RunControllerWorkerBlocking, this);
}

void SearchSession::RequestStop() {
  is_stopping_.store(true, std::memory_order_release);
}

void SearchSession::CapNodeLimit(uint64_t cap) {
  uint64_t current = node_limit_.load(std::memory_order_relaxed);
  while (current > cap && !node_limit_.compare_exchange_weak(
                              current, cap, std::memory_order_acq_rel)) {
  }
}

void SearchSession::Stop() {
  is_stop_requested_.store(true, std::memory_order_release);
  if (algorithm_->GetNodeSummary(root_.key).materialized &&
      (root_visits_at_start_ > 0 || metrics_.visits_completed.load() > 0)) {
    RequestStop();
  } else {
    CapNodeLimit(1);
  }
  controller_signal_.Notify();
}

void SearchSession::Abort() {
  is_aborted_.store(true, std::memory_order_release);
  RequestStop();
  controller_signal_.Notify();
}

void SearchSession::Wait() {
  if (controller_thread_.joinable()) controller_thread_.join();
}

//////////////////////////////////////////////////////////////////////////////
// Controller thread: time/node limits, UCI output, and orderly shutdown.
//////////////////////////////////////////////////////////////////////////////

void SearchSession::RunControllerWorkerBlocking() {
  auto next_info = steady_clock::now() + kInfoInterval;
  bool is_responded = false;
  for (;;) {
    const uint64_t generation = controller_signal_.generation();
    const auto now = steady_clock::now();
    if (!first_visit_time_ && metrics_.visits_completed.load() > 0) {
      first_visit_time_ = now;
    }

    if (!IsStopping() && (is_stop_requested_.load(std::memory_order_acquire) ||
                          time_budget_.ShouldStop(now))) {
      CapNodeLimit(1);
    }
    if (!IsStopping()) {
      const auto remaining_visits =
          first_visit_time_
              ? time_budget_.EstimateRemainingVisits(
                    metrics_.visits_completed.load(), *first_visit_time_, now)
              : std::nullopt;
      if (ShouldStop(now, remaining_visits)) {
        RequestStop();
      } else {
        estimated_remaining_playouts_.store(
            remaining_visits.value_or(kUnlimitedPlayouts),
            std::memory_order_relaxed);
        MaybeOutputInfo(now, next_info);
      }
    }
    if (IsStopping() && !is_responded) {
      RespondBestMove();
      is_responded = true;
    }
    if (is_responded && IsFullyDrained()) break;

    controller_signal_.WaitUntil(generation, NextWakeup(now, next_info));
  }

  // Join all worker threads before stopping/switching eviction.
  if (gatherer_thread_.joinable()) gatherer_thread_.join();
  eval_workers_.Join();
  if (is_aborted_.load(std::memory_order_acquire)) {
    eviction_worker_.Stop();
  } else {
    eviction_worker_.StartIdleEviction();
  }
}

void SearchSession::MaybeOutputInfo(steady_clock::time_point now,
                                    steady_clock::time_point& next_info) {
  const NodeSummary root = algorithm_->GetNodeSummary(root_.key);
  const int depth = static_cast<int>(metrics_.max_depth.load());
  const int seldepth = static_cast<int>(metrics_.max_selected_depth.load());
  const bool is_changed = root.materialized && (depth > 0 || seldepth > 0) &&
                          (depth != last_depth_ || seldepth != last_seldepth_ ||
                           root.best_move != last_best_move_);
  if (!is_changed && now < next_info) return;

  std::vector<ThinkingInfo> infos{BuildThinkingInfo(/*is_final=*/false)};
  last_depth_ = infos.front().depth;
  last_seldepth_ = infos.front().seldepth;
  last_best_move_ = root.best_move;
  responder_->OutputThinkingInfo(&infos);
  next_info = now + kInfoInterval;
}

bool SearchSession::ShouldStop(steady_clock::time_point now,
                               std::optional<uint64_t> remaining_visits) const {
  const NodeSummary root = algorithm_->GetNodeSummary(root_.key);
  if (!root.materialized) return false;
  if (root_visits_at_start_ == 0 && metrics_.visits_completed.load() == 0) {
    return false;
  }
  if (is_stop_requested_.load(std::memory_order_acquire) ||
      time_budget_.ShouldStop(now) ||
      metrics_.visits_completed.load() >=
          node_limit_.load(std::memory_order_acquire)) {
    return true;
  }
  if (may_stop_early_ && (root.decided || root.edges == 1)) {
    return true;
  }
  return remaining_visits &&
         root.best_edge_visits > root.second_edge_visits &&
         root.best_edge_visits - root.second_edge_visits > *remaining_visits;
}

steady_clock::time_point SearchSession::NextWakeup(
    steady_clock::time_point now, steady_clock::time_point next_info) const {
  if (IsStopping()) return steady_clock::time_point::max();
  auto wake_at = std::min(next_info, now + kControllerInterval);
  if (const auto deadline = time_budget_.deadline();
      deadline && *deadline > now) {
    wake_at = std::min(wake_at, *deadline);
  }
  return wake_at;
}

void SearchSession::RespondBestMove() {
  if (is_aborted_.load(std::memory_order_acquire)) return;
  const auto finish_time = steady_clock::now();
  std::vector<ThinkingInfo> infos{BuildThinkingInfo(/*is_final=*/true)};
  const auto& pv = infos.front().pv;
  BestMoveInfo best(pv.empty() ? kInvalidMove : pv.front(),
                    pv.size() > 1 ? pv[1] : Move{});
  if (!is_aborted_.load(std::memory_order_acquire)) {
    time_budget_.Finish(finish_time);
    responder_->OutputThinkingInfo(&infos);
    responder_->OutputBestMove(&best);
  }
}

bool SearchSession::IsFullyDrained() const {
  return is_gatherer_drained_.load(std::memory_order_acquire);
}

ThinkingInfo SearchSession::BuildThinkingInfo(bool is_final) const {
  const int64_t ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                         steady_clock::now() - start_time_)
                         .count();
  const uint64_t nodes = metrics_.visits_completed.load();
  const uint64_t evals = metrics_.nn_evaluations.load();
  ThinkingInfo info;
  info.time = ms;
  info.nodes = root_visits_at_start_ + nodes;
  info.nps = ms > 0 ? static_cast<int>(nodes * 1000 / ms) : 0;
  info.eps = ms > 0 ? static_cast<int>(evals * 1000 / ms) : 0;
  info.depth = static_cast<int>(metrics_.max_depth.load());
  info.seldepth = static_cast<int>(metrics_.max_selected_depth.load());
  algorithm_->FillThinkingInfo(root_, info);
  info.comment =
      metrics_.Format(algorithm_->GetGraphSize(),
                      leaves_in_flight_count_.load(std::memory_order_relaxed),
                      eval_workers_.queue_size());
  if (is_final) info.comment += " final";
  return info;
}

//////////////////////////////////////////////////////////////////////////////
// Bundled BatchGatherer loop (double-buffered across EvalWorkerPool streams).
//////////////////////////////////////////////////////////////////////////////

void SearchSession::RunGathererLoopBlocking() {
  const size_t max_batches_in_flight =
      static_cast<size_t>(std::max(1, settings_.eval_threads));
  const size_t max_ooo =
      static_cast<size_t>(settings_.max_out_of_order_evals_factor *
                          static_cast<float>(settings_.minibatch_size));

  for (;;) {
    // Always ingest completed batches first so freshly evaluated subtrees
    // update the graph before we gather the next batch.
    DrainCompletedBatches(/*is_blocking=*/false);

    if (IsStopping()) {
      if (batches_in_flight_count_ == 0) break;
      DrainCompletedBatches(/*is_blocking=*/true);
      continue;
    }

    const uint64_t node_limit = node_limit_.load(std::memory_order_acquire);
    const size_t in_flight_leaves =
        leaves_in_flight_count_.load(std::memory_order_relaxed);
    const uint64_t committed_and_in_flight =
        visits_completed_local_ + in_flight_leaves;
    const bool is_root_in_flight = in_flight_keys_.contains(root_.key);
    const bool can_gather_more =
        batches_in_flight_count_ < max_batches_in_flight &&
        committed_and_in_flight < node_limit && !is_root_in_flight;

    if (!can_gather_more) {
      if (batches_in_flight_count_ == 0) {
        RequestStop();
        controller_signal_.Notify();
        break;
      }
      DrainCompletedBatches(/*is_blocking=*/true);
      continue;
    }

    const uint64_t visit_budget_remaining =
        node_limit - committed_and_in_flight;
    const uint64_t remaining_playouts =
        std::min(visit_budget_remaining,
                 estimated_remaining_playouts_.load(std::memory_order_relaxed));

    const BatchGatherConfig gather_config{
        .target_batch_size = static_cast<size_t>(settings_.minibatch_size),
        .max_out_of_order_count = max_ooo,
        .visit_budget_remaining = visit_budget_remaining,
        .remaining_playouts = remaining_playouts,
        .max_collision_visits = settings_.max_collision_visits,
        .max_collision_visits_scaling_start =
            settings_.max_collision_visits_scaling_start,
        .max_collision_visits_scaling_end =
            settings_.max_collision_visits_scaling_end,
        .max_collision_visits_scaling_power =
            settings_.max_collision_visits_scaling_power,
    };

    const size_t max_leaves_count = static_cast<size_t>(std::min<uint64_t>(
        gather_config.target_batch_size, gather_config.visit_budget_remaining));
    auto batch = std::make_unique<GatheredBatch>();
    SessionLeafSink leaf_sink(
        backend_, *batch, in_flight_keys_, is_stopping_,
        settings_.eval_threads > 1 ? &eval_workers_.active_eval_batches_count()
                                   : nullptr,
        max_leaves_count, metrics_);
    const BatchGatherStats gather_stats = algorithm_->GatherBatch(
        root_, gather_config, scratch_history_, leaf_sink, metrics_);

    if (gather_stats.out_of_order_completed_count > 0) {
      RecordCompletedVisits(gather_stats.out_of_order_completed_count);
      MaybeRequestEviction();
    }

    if (batch->leaves.empty()) {
      if (IsStopping()) continue;
      if (gather_stats.out_of_order_completed_count == 0) {
        if (batches_in_flight_count_ > 0) {
          DrainCompletedBatches(/*is_blocking=*/true);
        } else {
          RequestStop();
          controller_signal_.Notify();
          break;
        }
      }
      continue;
    }

    if (IsStopping()) {
      CancelBatchLeaves(*batch);
      continue;
    }

    ++batches_in_flight_count_;
    const size_t new_in_flight =
        leaves_in_flight_count_.fetch_add(batch->leaves.size(),
                                          std::memory_order_relaxed) +
        batch->leaves.size();
    RaiseHighWater(metrics_.io_jobs_high_water, batches_in_flight_count_);
    RaiseHighWater(metrics_.active_visits_high_water, new_in_flight);
    eval_workers_.PushBatch(std::move(batch));
  }

  assert(batches_in_flight_count_ == 0);
  assert(leaves_in_flight_count_.load() == 0);
  assert(in_flight_keys_.empty());
  is_gatherer_drained_.store(true, std::memory_order_release);
  controller_signal_.Notify();
}

void SearchSession::DrainCompletedBatches(bool is_blocking) {
  drained_batches_scratch_.clear();
  if (is_blocking) {
    completed_batches_.WaitAndDrain(drained_batches_scratch_);
  } else {
    completed_batches_.DrainReady(drained_batches_scratch_);
  }
  for (auto& batch : drained_batches_scratch_) {
    FinishCompletedBatch(std::move(batch));
  }
  drained_batches_scratch_.clear();
}

void SearchSession::FinishCompletedBatch(std::unique_ptr<GatheredBatch> batch) {
  assert(batches_in_flight_count_ > 0);
  --batches_in_flight_count_;
  leaves_in_flight_count_.fetch_sub(batch->leaves.size(),
                                    std::memory_order_relaxed);

  if (!batch->is_evaluated) {
    CancelBatchLeaves(*batch);
    return;
  }

  uint64_t completed_count = 0;
  bool is_root_materialized = false;
  for (auto& leaf : batch->leaves) {
    in_flight_keys_.erase(leaf.key);
    const uint64_t reachability_fp = MakeReachabilityFingerprint(
        leaf.recent_position_span().back().GetBoard());
    if (PublishEvaluatedLeaf(*algorithm_, leaf.key, leaf.eval, reachability_fp,
                             leaf.path, leaf.first_two_fold_step_index,
                             leaf.two_fold_cycle_plies, metrics_)) {
      if (leaf.is_root) is_root_materialized = true;
      ++completed_count;
    }
  }

  if (is_root_materialized) controller_signal_.Notify();
  if (completed_count > 0) {
    RecordCompletedVisits(completed_count);
    MaybeRequestEviction();
  }
}

void SearchSession::CancelBatchLeaves(GatheredBatch& batch) {
  batch.computation.reset();
  for (const auto& leaf : batch.leaves) {
    in_flight_keys_.erase(leaf.key);
    algorithm_->CancelPath(leaf.path);
  }
  batch.leaves.clear();
}

void SearchSession::RecordCompletedVisits(uint64_t delta_count) {
  const uint64_t prev = visits_completed_local_;
  visits_completed_local_ += delta_count;
  const uint64_t total = metrics_.visits_completed.fetch_add(
                             delta_count, std::memory_order_acq_rel) +
                         delta_count;
  if (total >= node_limit_.load(std::memory_order_acquire)) {
    RequestStop();
    controller_signal_.Notify();
  } else if (prev == 0) {
    controller_signal_.Notify();
  }
}

void SearchSession::MaybeRequestEviction() {
  if (settings_.graph_node_limit > 0 &&
      algorithm_->GetGraphSize() > settings_.graph_node_limit) {
    eviction_worker_.Notify();
  }
}

}  // namespace lczero::lc5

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
#include <span>
#include <utility>
#include <vector>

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
  if (!go_params.ponder && go_params.nodes) {
    limit = std::min(
        limit, static_cast<uint64_t>(std::max<int64_t>(0, *go_params.nodes)));
  }
  if (!root.materialized) limit = std::max<uint64_t>(limit, 1);
  return limit;
}

// Always-illegal move ("h1h1q", distinct from Move{} "a1a1") emitted when the
// root has no PV so any missing-move bug is caught immediately.
constexpr Move kInvalidMove =
    Move::WhitePromotion(kSquareH1, kSquareH1, kQueen);

// Returns up to the last 8 positions of `history` without copying; both NN
// encoding and cache lookups only read at most the last 8 positions.
std::span<const Position> RecentPositions(const PositionHistory& history) {
  constexpr size_t kMaxRecentPositions = 8;
  const auto positions = history.GetPositions();
  return positions.last(std::min(positions.size(), kMaxRecentPositions));
}

// Session-owned LeafSink bridging BatchGatherer::GatherBatch with Backend,
// lazy BackendComputation creation, in_flight_keys_, stop, and idle-eval state.
class SessionLeafSink final : public LeafSink {
 public:
  SessionLeafSink(Backend* backend, GatheredBatch& batch,
                  absl::flat_hash_set<NodeKey>& in_flight_keys,
                  const std::atomic<bool>& is_stopping,
                  const std::atomic<size_t>* active_eval_batches_count,
                  size_t max_leaves_count, size_t min_idle_flush_leaves_count,
                  Metrics& metrics)
      : backend_(backend),
        batch_(batch),
        in_flight_keys_(in_flight_keys),
        is_stopping_(is_stopping),
        active_eval_batches_count_(active_eval_batches_count),
        max_leaves_count_(max_leaves_count),
        min_idle_flush_leaves_count_(min_idle_flush_leaves_count),
        metrics_(metrics) {}

  ~SessionLeafSink() override {
    if (cache_hits_count_ > 0) {
      metrics_.cache_hits_count.fetch_add(cache_hits_count_,
                                          std::memory_order_relaxed);
    }
  }

  bool ShouldStopGathering() const override {
    if (is_stopping_.load(std::memory_order_relaxed)) return true;
    return active_eval_batches_count_ != nullptr &&
           batch_.leaves.size() >= min_idle_flush_leaves_count_ &&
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

    const std::span<const Position> recent_positions =
        RecentPositions(*pending.history);

    // Probe Backend::GetCachedEvaluation before reserving leaf storage or
    // creating a BackendComputation so all-cached batches allocate neither.
    if (!batch_.computation) {
      if (auto cached = backend_->GetCachedEvaluation(EvalPosition{
              .pos = recent_positions, .legal_moves = eval.moves})) {
        assert(eval.moves.empty() || cached->p.size() == eval.moves.size());
        eval.leaf = {.q = cached->q, .d = cached->d, .m = cached->m};
        eval.priors = std::move(cached->p);
        ++cache_hits_count_;
        return LeafSubmitResult::kCacheHit;
      }
      batch_.ReserveForLeaves(max_leaves_count_);
      batch_.computation = backend_->CreateComputation();
    }

    assert(batch_.leaves.size() < batch_.leaves.capacity());
    auto& leaf = batch_.leaves.emplace_back();
    leaf.eval.terminal = eval.terminal;
    leaf.eval.leaf = eval.leaf;
    leaf.eval.priors.resize(eval.moves.size());
    const auto add_result = batch_.computation->AddInput(
        EvalPosition{.pos = recent_positions, .legal_moves = eval.moves},
        EvalResultPtr{.q = &leaf.eval.leaf.q,
                      .d = &leaf.eval.leaf.d,
                      .m = &leaf.eval.leaf.m,
                      .p = leaf.eval.priors});
    if (add_result == BackendComputation::FETCHED_IMMEDIATELY) {
      eval.leaf = leaf.eval.leaf;
      eval.priors = std::move(leaf.eval.priors);
      batch_.leaves.pop_back();
      ++cache_hits_count_;
      return LeafSubmitResult::kCacheHit;
    }

    leaf.eval.moves = std::move(eval.moves);
    leaf.key = pending.key;
    leaf.reachability_fp =
        MakeReachabilityFingerprint(pending.history->Last().GetBoard());
    leaf.path_offset = static_cast<uint32_t>(batch_.path_steps.size());
    leaf.path_length = static_cast<uint32_t>(pending.path.size());
    batch_.path_steps.insert(batch_.path_steps.end(), pending.path.begin(),
                             pending.path.end());
    leaf.is_root = pending.is_root;
    leaf.two_fold = pending.two_fold;
    in_flight_keys_.insert(pending.key);
    return LeafSubmitResult::kQueued;
  }

 private:
  Backend* const backend_;
  GatheredBatch& batch_;
  absl::flat_hash_set<NodeKey>& in_flight_keys_;
  const std::atomic<bool>& is_stopping_;
  const std::atomic<size_t>* const active_eval_batches_count_;
  const size_t max_leaves_count_;
  const size_t min_idle_flush_leaves_count_;
  Metrics& metrics_;
  uint64_t cache_hits_count_ = 0;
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
      gatherer_(algorithm_->CreateBatchGatherer(root_)),
      eval_workers_({.settings = settings_,
                     .is_stopping = is_stopping_,
                     .metrics = metrics_,
                     .completed_batches = completed_batches_}) {
  algorithm_->PrepareRoot(root_.key);
  const NodeSummary root_summary = algorithm_->GetNodeSummary(root_.key);
  root_visits_at_start_ = root_summary.visits;
  is_root_early_stop_at_start_ =
      may_stop_early_ && root_summary.materialized &&
      (root_summary.decided || root_summary.edges == 1);
  node_limit_.store(GetNodeLimit(go_params, root_summary),
                    std::memory_order_relaxed);
}

SearchSession::~SearchSession() {
  Abort();
  Wait();
}

void SearchSession::Start() {
  if (is_started_.exchange(true)) return;
  if (node_limit_.load(std::memory_order_relaxed) == 0 ||
      is_root_early_stop_at_start_ ||
      time_budget_.ShouldStop(steady_clock::now())) {
    Stop();
  }
  if (!IsStopping()) {
    eval_workers_.Start();
    gatherer_thread_ =
        std::thread(&SearchSession::RunGathererLoopBlocking, this);
  }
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
  if ((root_visits_at_start_ > 0 ||
       metrics_.visits_completed_count.load() > 0) &&
      algorithm_->GetNodeSummary(root_.key).materialized) {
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
  std::vector<TimeManager::RootEdgeSummary> root_edges;
  for (;;) {
    const uint64_t generation = controller_signal_.generation();
    if (IsStopping()) break;

    const auto now = steady_clock::now();
    const uint64_t visits_completed_count =
        metrics_.visits_completed_count.load(std::memory_order_acquire);
    const uint64_t batches_completed_count =
        metrics_.batches_completed_count.load(std::memory_order_relaxed);
    const NodeSummary root = algorithm_->GetNodeSummary(root_.key);
    root_edges.clear();
    root_edges.reserve(root.tried_edges.size());
    for (const NodeSummary::Edge& edge : root.tried_edges) {
      root_edges.push_back({.visits = edge.visits, .wl = edge.wl, .d = edge.d});
    }
    const TimeManager::BudgetUpdate budget_update =
        time_budget_.Update({.reused_root_visits_count = root_visits_at_start_,
                             .visits_completed_count = visits_completed_count,
                             .batches_completed_count = batches_completed_count,
                             .root_edges_count = root.edges,
                             .tried_edges = root_edges},
                            now);
    if (is_stop_requested_.load(std::memory_order_acquire) ||
        budget_update.is_time_up) {
      CapNodeLimit(1);
    }
    if (ShouldStop(root, visits_completed_count, budget_update)) {
      RequestStop();
      break;
    }
    estimated_remaining_playouts_.store(
        budget_update.remaining_visits_estimate.value_or(kUnlimitedPlayouts),
        std::memory_order_relaxed);
    MaybeOutputInfo(root, now, next_info);

    controller_signal_.WaitUntil(
        generation, NextWakeup(now, next_info, budget_update.next_deadline));
  }

  RespondBestMove();

  // Join all worker threads before exiting.
  if (gatherer_thread_.joinable()) gatherer_thread_.join();
  eval_workers_.Join();
}

void SearchSession::MaybeOutputInfo(const NodeSummary& root,
                                    steady_clock::time_point now,
                                    steady_clock::time_point& next_info) {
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

bool SearchSession::ShouldStop(
    const NodeSummary& root, uint64_t visits_completed_count,
    const TimeManager::BudgetUpdate& budget_update) const {
  if (!root.materialized) return false;
  if (root_visits_at_start_ == 0 && visits_completed_count == 0) {
    return false;
  }
  if (is_stop_requested_.load(std::memory_order_acquire) ||
      budget_update.is_time_up ||
      visits_completed_count >= node_limit_.load(std::memory_order_acquire)) {
    return true;
  }
  if (may_stop_early_ && (root.decided || root.edges == 1)) {
    return true;
  }
  return budget_update.remaining_visits_estimate &&
         root.best_edge_visits > root.second_edge_visits &&
         root.best_edge_visits - root.second_edge_visits >
             *budget_update.remaining_visits_estimate;
}

steady_clock::time_point SearchSession::NextWakeup(
    steady_clock::time_point now, steady_clock::time_point next_info,
    const std::optional<steady_clock::time_point>& next_deadline) const {
  auto wake_at = std::min(next_info, now + kControllerInterval);
  if (next_deadline && *next_deadline > now) {
    wake_at = std::min(wake_at, *next_deadline);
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
    time_budget_.Finish(finish_time, metrics_.visits_completed_count.load(
                                         std::memory_order_acquire));
    responder_->OutputThinkingInfo(&infos);
    responder_->OutputBestMove(&best);
  }
}

ThinkingInfo SearchSession::BuildThinkingInfo(bool is_final) const {
  const int64_t ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                         steady_clock::now() - start_time_)
                         .count();
  const uint64_t nodes = metrics_.visits_completed_count.load();
  const uint64_t evals = metrics_.nn_evaluations_count.load();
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
// Gatherer loop (double-buffered across EvalWorkerPool streams).
//////////////////////////////////////////////////////////////////////////////

void SearchSession::RunGathererLoopBlocking() {
  const size_t max_batches_in_flight =
      static_cast<size_t>(std::max(1, settings_.eval_threads));
  const size_t max_ooo =
      static_cast<size_t>(settings_.max_out_of_order_evals_factor *
                          static_cast<float>(settings_.minibatch_size));
  std::unique_ptr<GatheredBatch> staging_batch;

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
    const uint64_t root_visits_count =
        root_visits_at_start_ + visits_completed_local_;
    const uint64_t effective_nodes =
        std::min(root_visits_count, remaining_playouts);
    const size_t target_batch_size = static_cast<size_t>(
        settings_.minibatch_scaling.TargetSizeFor(settings_.minibatch_size,
                                                  root_visits_count));

    const BatchGatherConfig gather_config{
        .target_batch_size = target_batch_size,
        .max_out_of_order_count = max_ooo,
        .visit_budget_remaining = visit_budget_remaining,
        .remaining_playouts = remaining_playouts,
        .max_collision_visits_count =
            settings_.collision_scaling.MaxVisitsFor(effective_nodes),
    };

    const size_t max_leaves_count = static_cast<size_t>(std::min<uint64_t>(
        gather_config.target_batch_size, gather_config.visit_budget_remaining));
    const size_t min_idle_flush_leaves_count = std::min(
        max_leaves_count,
        std::max<size_t>(1, static_cast<size_t>(
                                std::max(0, settings_.idling_minimum_work))));
    if (!staging_batch) staging_batch = AcquireBatch();
    staging_batch->target_leaves_count = gather_config.target_batch_size;
    BatchGatherStats gather_stats;
    {
      // Scope `leaf_sink` tightly around GatherBatch so
      // `metrics_.cache_hits_count` is flushed before RecordCompletedVisits() /
      // RequestStop() can wake the controller thread.
      SessionLeafSink leaf_sink(backend_, *staging_batch, in_flight_keys_,
                                is_stopping_,
                                settings_.eval_threads > 1
                                    ? &eval_workers_.active_eval_batches_count()
                                    : nullptr,
                                max_leaves_count, min_idle_flush_leaves_count,
                                metrics_);
      gather_stats = gatherer_->GatherBatch(gather_config, leaf_sink, metrics_);
    }

    if (gather_stats.out_of_order_completed_count > 0) {
      RecordCompletedVisits(
          gather_stats.out_of_order_completed_count,
          /*is_batch_complete=*/staging_batch->leaves.empty());
    }

    if (staging_batch->leaves.empty()) {
      // Drop any computation created for FETCHED_IMMEDIATELY-only leaves while
      // keeping `staging_batch` (and its warm capacity) for reuse.
      staging_batch->Reset();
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
      CancelBatchLeaves(*staging_batch);
      continue;
    }

    ++batches_in_flight_count_;
    leaves_in_flight_count_.fetch_add(staging_batch->leaves.size(),
                                      std::memory_order_relaxed);
    RaiseHighWater(metrics_.batches_in_flight_high_water,
                   batches_in_flight_count_);
    eval_workers_.PushBatch(std::move(staging_batch));
  }

  assert(batches_in_flight_count_ == 0);
  assert(leaves_in_flight_count_.load() == 0);
  assert(in_flight_keys_.empty());
}

std::unique_ptr<GatheredBatch> SearchSession::AcquireBatch() {
  if (!recycled_batches_.empty()) {
    auto batch = std::move(recycled_batches_.back());
    recycled_batches_.pop_back();
    assert(!batch->computation && batch->leaves.empty() &&
           batch->path_steps.empty() && !batch->is_evaluated);
    return batch;
  }
  return std::make_unique<GatheredBatch>();
}

void SearchSession::DrainCompletedBatches(bool is_blocking) {
  drained_batches_scratch_.clear();
  if (is_blocking) {
    completed_batches_.WaitAndDrain(drained_batches_scratch_);
  } else {
    completed_batches_.DrainReady(drained_batches_scratch_);
  }
  for (auto& batch : drained_batches_scratch_) {
    FinishCompletedBatch(*batch);
    batch->Reset();
    recycled_batches_.push_back(std::move(batch));
  }
  drained_batches_scratch_.clear();
}

void SearchSession::FinishCompletedBatch(GatheredBatch& batch) {
  assert(batches_in_flight_count_ > 0);
  --batches_in_flight_count_;
  leaves_in_flight_count_.fetch_sub(batch.leaves.size(),
                                    std::memory_order_relaxed);

  if (!batch.is_evaluated) {
    CancelBatchLeaves(batch);
    return;
  }

  uint64_t completed_count = 0;
  bool is_root_materialized = false;
  LocalMetrics batch_metrics(metrics_);
  for (const auto& leaf : batch.leaves) {
    in_flight_keys_.erase(leaf.key);
    if (algorithm_->PublishEvaluatedLeaf(
            {.key = leaf.key,
             .path = batch.PathFor(leaf),
             .reachability_fp = leaf.reachability_fp,
             .two_fold = leaf.two_fold},
            leaf.eval, batch_metrics)) {
      if (leaf.is_root) is_root_materialized = true;
      ++completed_count;
    }
  }
  batch_metrics.Flush();

  if (is_root_materialized) controller_signal_.Notify();
  if (completed_count > 0) {
    RecordCompletedVisits(completed_count, /*is_batch_complete=*/true);
  }
}

void SearchSession::CancelBatchLeaves(GatheredBatch& batch) {
  for (const auto& leaf : batch.leaves) {
    in_flight_keys_.erase(leaf.key);
    algorithm_->CancelPath(batch.PathFor(leaf));
  }
  batch.Reset();
}

void SearchSession::RecordCompletedVisits(uint64_t delta_count,
                                          bool is_batch_complete) {
  const uint64_t prev = visits_completed_local_;
  visits_completed_local_ += delta_count;
  if (is_batch_complete) {
    metrics_.batches_completed_count.fetch_add(1, std::memory_order_relaxed);
  }
  const uint64_t total = metrics_.visits_completed_count.fetch_add(
                             delta_count, std::memory_order_acq_rel) +
                         delta_count;
  if (total >= node_limit_.load(std::memory_order_acquire)) {
    RequestStop();
    controller_signal_.Notify();
  } else if (prev == 0) {
    controller_signal_.Notify();
  }
}

}  // namespace lczero::lc5

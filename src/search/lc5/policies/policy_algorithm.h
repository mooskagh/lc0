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

#include <absl/algorithm/container.h>
#include <absl/cleanup/cleanup.h>
#include <absl/container/flat_hash_set.h>
#include <absl/types/span.h>

#include <algorithm>
#include <atomic>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <utility>
#include <vector>

#include "search/lc5/graph/graph.h"
#include "search/lc5/search_algorithm.h"
#include "search/lc5/settings.h"

namespace lczero::lc5 {

// Contract required of a policy `P` used with `PolicyAlgorithm<P>`.
template <typename P>
concept SearchPolicy =
    GraphPolicy<P> &&
    requires(const Node<P>& node, const typename P::Params& params,
             typename P::BackupValue& backup, const VisitValue& value,
             TerminalKind terminal, float parent_moves_left, ThinkingInfo& info,
             const OptionsDict& options, const BackendAttributes& backend) {
      {
        P::Params::FromOptions(options, backend)
      } -> std::same_as<typename P::Params>;
      {
        P::MakeInsertedLeafBackup(value, terminal)
      } -> std::same_as<typename P::BackupValue>;
      {
        P::ApplyTwoFoldRepetition(backup, parent_moves_left, params)
      } -> std::same_as<bool>;
      { P::GetBestMove(node, params) } -> std::same_as<Move>;
      { P::FillThinkingInfo(node, params, info) } -> std::same_as<void>;
      { P::MakeNodeSummary(node, params) } -> std::same_as<NodeSummary>;
    };

// SearchAlgorithm backed by a GameGraph<P>, delegating node/edge statistics,
// selection, and backup to policy P (see PuctPolicy in puct.h).
template <SearchPolicy P>
class PolicyAlgorithm final : public SearchAlgorithm {
 public:
  void Configure(const OptionsDict& options,
                 const BackendAttributes& backend) override {
    params_ = P::Params::FromOptions(options, backend);
    const Settings settings(options);
    is_bypass_forced_moves_ = settings.is_bypass_forced_moves();
    const int new_history_key_length = settings.history_key_length();
    if (std::exchange(history_key_length_, new_history_key_length) !=
            new_history_key_length &&
        graph_.Size() > 0) {
      Clear();
    }
  }

  void Clear() override { graph_.Clear(); }

  std::unique_ptr<BatchGatherer> CreateBatchGatherer(
      const VisitOrigin& root) override;

  void BackupPath(
      absl::Span<const PathStep> path, const VisitValue& value,
      LocalMetrics& metrics, TerminalKind terminal,
      std::optional<size_t> first_two_fold_step_index = std::nullopt,
      int two_fold_cycle_plies = 0) override {
    if (terminal != TerminalKind::kNonTerminal) {
      ++metrics.terminal_visits_count;
    }
    BackupPathSteps(path, P::MakeInsertedLeafBackup(value, terminal),
                    /*leaf_steps_count=*/0,
                    {.first_step_index = first_two_fold_step_index,
                     .cycle_plies = two_fold_cycle_plies},
                    metrics);
  }

  void CancelPath(absl::Span<const PathStep> path) override {
    ReleasePathInFlight(path, /*visit_count=*/1);
  }

  void FillThinkingInfo(const VisitOrigin& root,
                        ThinkingInfo& info) const override {
    info.pv.clear();
    const auto best_move_if_expandable =
        [&](const Node<P>& node) -> std::optional<Move> {
      if (node.terminal() != TerminalKind::kNonTerminal) {
        return std::nullopt;
      }
      return P::GetBestMove(node, params_);
    };

    std::optional<Move> next_move =
        graph_
            .ReadNode(root.key,
                      [&](const Node<P>& node) {
                        P::FillThinkingInfo(node, params_, info);
                        return best_move_if_expandable(node);
                      })
            .value_or(std::nullopt);
    if (!next_move) return;

    PositionHistory history = root.history;
    absl::flat_hash_set<NodeKey> seen{root.key};
    while (next_move) {
      Move uci_move = *next_move;
      // Graph moves are from the side-to-move's perspective; UCI is not.
      if (history.IsBlackToMove()) uci_move.Flip();
      info.pv.push_back(uci_move);
      if (info.pv.size() >= kMaxPvLength) break;
      history.Append(*next_move);
      const NodeKey key = MakeNodeKey(history, history_key_length_);
      if (!seen.insert(key).second) break;
      next_move =
          graph_.ReadNode(key, best_move_if_expandable).value_or(std::nullopt);
    }
  }

  NodeSummary GetNodeSummary(NodeKey key) const override {
    return graph_
        .ReadNode(key,
                  [&](const Node<P>& node) {
                    return P::MakeNodeSummary(node, params_);
                  })
        .value_or(NodeSummary{});
  }

  size_t GetGraphSize() const override { return graph_.Size(); }

  void PrepareRoot(NodeKey root) override { graph_.EraseDrawByRuleNode(root); }

  bool InsertNode(NodeKey key, const NodeEval& eval,
                  uint64_t reachability_fp = kWildcardReachabilityFp) override {
    return graph_.InsertNode(key, eval, reachability_fp);
  }

  size_t EvictUnreachable(NodeKey keep, uint64_t root_fp,
                          const std::atomic<bool>& is_stopping) override {
    if (graph_.Size() == 0) return 0;
    return graph_.EvictUnreachableNodes(keep, root_fp, is_stopping);
  }

 private:
  struct TwoFoldContext {
    std::optional<size_t> first_step_index{};
    int cycle_plies = 0;
  };
  class PolicyBatchGatherer;

  static constexpr size_t kMaxPvLength = 256;
  static constexpr uint64_t kUnlimitedPlayouts =
      std::numeric_limits<uint64_t>::max();

  void BackupPathSteps(absl::Span<const PathStep> path,
                       typename P::BackupValue backup, size_t leaf_steps_count,
                       TwoFoldContext two_fold, LocalMetrics& metrics) {
    metrics.RecordDepth(path.size() + 1);
    metrics.backup_node_steps_count += path.size() + leaf_steps_count;
    for (size_t step_index = path.size(); step_index-- > 0;) {
      if (two_fold.first_step_index &&
          step_index + 1 == *two_fold.first_step_index &&
          P::ApplyTwoFoldRepetition(
              backup, static_cast<float>(two_fold.cycle_plies) + 1.0f,
              params_)) {
        ++metrics.two_fold_visits_count;
      }
      const PathStep& step = path[step_index];
      backup =
          graph_.BackupThroughEdgeByIndex(step.key, step.edge_index, backup);
    }
  }

  void AddPathInFlight(absl::Span<const PathStep> path, uint32_t visit_count) {
    if (visit_count == 0) return;
    for (const PathStep& step : path) {
      graph_.AddEdgeInFlight(step.key, step.edge_index, visit_count);
    }
  }

  void ReleasePathInFlight(absl::Span<const PathStep> path,
                           uint32_t visit_count) {
    if (visit_count == 0) return;
    for (const PathStep& step : path) {
      graph_.ReleaseEdgeInFlight(step.key, step.edge_index, visit_count);
    }
  }

  GameGraph<P> graph_;
  typename P::Params params_{};
  int history_key_length_ = 0;  // Preceding positions hashed into a NodeKey.
  bool is_bypass_forced_moves_ = true;
};

// Reusable per-root multivisit DFS batch gatherer.
//
// Owns `scratch_history_` and the DFS/collision buffers so steady-state
// `GatherBatch` calls perform zero heap allocations while retaining capacity
// across batches for the same search.
//
// Uniform Path Reservation Invariant:
// When any `DfsFrame` is popped and its `incoming_step` (if any) is appended to
// `full_path_`:
//   1. Every step in `full_path_` holds `frame.visit_count` in-flight
//      reservations owned by this frame (0 steps at root).
//   2. `frame.max_limit` bounds total visits that may be upsized along
//      `full_path_` (capped at 1 once any unvisited edge is traversed so
//      unvisited edges never exceed `in_flight == 1`).
//
// On every `GatherBatch` exit path (normal return, early stop, or exception),
// RAII cleanup releases remaining stack frames and all active collisions,
// clears the scratch buffers while keeping capacity, trims `scratch_history_`
// back to `root_history_length_`, and flushes `LocalMetrics`.
template <SearchPolicy P>
class PolicyAlgorithm<P>::PolicyBatchGatherer final : public BatchGatherer {
 public:
  PolicyBatchGatherer(PolicyAlgorithm& algorithm, const VisitOrigin& root)
      : algorithm_(algorithm),
        root_key_(root.key),
        root_history_length_(root.history.GetLength()),
        scratch_history_(root.history) {
    scratch_history_.Reserve(root_history_length_ + kReservedSearchPlies);
  }

  BatchGatherStats GatherBatch(const BatchGatherConfig& config,
                               LeafSink& leaf_sink, Metrics& metrics) override {
    if (config.target_batch_size == 0 || config.visit_budget_remaining == 0) {
      return {};
    }
    assert(dfs_stack_.empty() && full_path_.empty() && picked_edges_.empty() &&
           collisions_.empty() && collision_paths_.empty());
    assert(scratch_history_.GetLength() == root_history_length_);

    BatchState state{
        .config = config,
        .leaf_sink = leaf_sink,
        .local_metrics = LocalMetrics(metrics),
    };
    absl::Cleanup finish_batch = [&] {
      if (state.active_visits_count > 0) {
        algorithm_.ReleasePathInFlight(
            full_path_, static_cast<uint32_t>(state.active_visits_count));
      }
      ReleaseRemainingFrames();
      for (const CollisionRecord& collision : collisions_) {
        algorithm_.ReleasePathInFlight(
            CollisionPath(collision),
            static_cast<uint32_t>(collision.visit_count));
      }
      dfs_stack_.clear();
      full_path_.clear();
      picked_edges_.clear();
      collisions_.clear();
      collision_paths_.clear();
      scratch_history_.Trim(root_history_length_);
      state.local_metrics.out_of_order_visits_count =
          state.stats.out_of_order_completed_count;
    };

    const size_t max_leaves_count = static_cast<size_t>(std::min<uint64_t>(
        config.target_batch_size, config.visit_budget_remaining));
    const size_t max_out_of_order_count = static_cast<size_t>(
        std::min<uint64_t>(std::max<size_t>(1, config.max_out_of_order_count),
                           config.visit_budget_remaining));
    int collisions_left_count = std::max(1, config.max_collision_visits_count);

    while (state.queued_leaves_count < max_leaves_count &&
           state.stats.out_of_order_completed_count < max_out_of_order_count &&
           state.budget_used_count < config.visit_budget_remaining &&
           collisions_left_count > 0 && !state.is_root_queued &&
           !leaf_sink.IsInFlight(root_key_) &&
           !leaf_sink.ShouldStopGathering()) {
      state.round_limit = static_cast<int>(std::min<uint64_t>({
          static_cast<uint64_t>(collisions_left_count),
          static_cast<uint64_t>(max_leaves_count - state.queued_leaves_count),
          static_cast<uint64_t>(max_out_of_order_count -
                                state.stats.out_of_order_completed_count),
          config.visit_budget_remaining - state.budget_used_count,
      }));
      if (state.round_limit <= 0) break;

      const size_t collisions_before_count = collisions_.size();
      const size_t ooo_before_count = state.stats.out_of_order_completed_count;
      state.round_rejections_count = 0;

      dfs_stack_.clear();
      dfs_stack_.push_back(DfsFrame{.visit_count = state.round_limit});
      while (!dfs_stack_.empty()) {
        const DfsFrame frame = dfs_stack_.back();
        full_path_.resize(frame.parent_depth);
        scratch_history_.Trim(root_history_length_ +
                              static_cast<int>(frame.parent_depth));
        if (frame.incoming_step) {
          // Pre-reserve before popping so a bad_alloc leaves `frame` on
          // `dfs_stack_` for ReleaseRemainingFrames().
          full_path_.reserve(frame.parent_depth + 1);
          scratch_history_.Reserve(root_history_length_ +
                                   static_cast<int>(frame.parent_depth) + 1);
        }
        dfs_stack_.pop_back();
        if (frame.incoming_step) {
          full_path_.push_back(*frame.incoming_step);
          scratch_history_.Append(frame.incoming_step->move);
        }
        state.active_visits_count = frame.visit_count;
        StepFrame(frame, state);
        if (state.is_stopped) return state.stats;
        assert(state.active_visits_count == 0);
      }

      // Match dag_classic: if any OOO visit completed, revert this round's
      // collisions so the next round sees the updated tree; otherwise upsize
      // single-path collisions onto ancestor in_flight and deduct from budget.
      if (state.stats.out_of_order_completed_count > ooo_before_count) {
        for (const CollisionRecord& collision :
             absl::MakeConstSpan(collisions_)
                 .subspan(collisions_before_count)) {
          algorithm_.ReleasePathInFlight(
              CollisionPath(collision),
              static_cast<uint32_t>(collision.visit_count));
        }
        if (collisions_before_count < collisions_.size()) {
          collision_paths_.resize(
              collisions_[collisions_before_count].path_offset);
          collisions_.resize(collisions_before_count);
        }
      } else {
        for (CollisionRecord& collision :
             absl::MakeSpan(collisions_).subspan(collisions_before_count)) {
          const int extra_visits_count =
              std::min(collision.max_visit_count, collisions_left_count) -
              collision.visit_count;
          if (extra_visits_count > 0) {
            collision.visit_count += extra_visits_count;
            algorithm_.AddPathInFlight(
                CollisionPath(collision),
                static_cast<uint32_t>(extra_visits_count));
          }
          ++state.local_metrics.collision_events_count;
          state.local_metrics.collision_visits_count +=
              static_cast<uint64_t>(collision.visit_count);
          collisions_left_count -= collision.visit_count;
        }
        collisions_left_count -= static_cast<int>(state.round_rejections_count);
      }
    }
    return state.stats;
  }

 private:
  static constexpr int kReservedSearchPlies = 256;
  static constexpr uint8_t kMaxForcedChainLength = 16;

  struct DfsFrame {
    size_t parent_depth = 0;
    std::optional<PathStep> incoming_step{};
    int visit_count = 0;
    int max_limit = std::numeric_limits<int>::max();
    std::optional<typename P::EdgeStats> incoming_edge_stats{};
    TwoFoldContext two_fold{};
    uint8_t forced_chain_length = 0;
  };

  struct CollisionRecord {
    size_t path_offset = 0;
    size_t path_length = 0;
    int visit_count = 0;
    int max_visit_count = 0;
  };

  // Stack-local per-batch state; freshly constructed per `GatherBatch` so
  // counters and flags cannot leak across batches.
  struct BatchState {
    const BatchGatherConfig& config;
    LeafSink& leaf_sink;
    LocalMetrics local_metrics;
    BatchGatherStats stats{};
    int round_limit = 0;
    int active_visits_count = 0;  // Uncommitted reservations on `full_path_`.
    size_t queued_leaves_count = 0;
    uint64_t budget_used_count = 0;
    size_t round_rejections_count = 0;
    bool is_root_queued = false;
    bool is_stopped = false;
  };

  static int UpsizeLimit(int visit_count, int max_limit, int round_limit) {
    return (visit_count == round_limit && max_limit > visit_count) ? max_limit
                                                                   : 0;
  }

  static void RecordSelectedDepth(size_t path_length, BatchState& state) {
    state.local_metrics.RecordSelectedDepth(path_length + 1);
  }

  absl::Span<const PathStep> CollisionPath(
      const CollisionRecord& record) const {
    return absl::MakeConstSpan(collision_paths_)
        .subspan(record.path_offset, record.path_length);
  }

  void RecordCollision(absl::Span<const PathStep> path, int visit_count,
                       int max_visit_count = 0) {
    collision_paths_.reserve(collision_paths_.size() + path.size());
    collisions_.reserve(collisions_.size() + 1);
    const size_t path_offset = collision_paths_.size();
    collision_paths_.insert(collision_paths_.end(), path.begin(), path.end());
    collisions_.push_back({.path_offset = path_offset,
                           .path_length = path.size(),
                           .visit_count = visit_count,
                           .max_visit_count = max_visit_count});
  }

  void ReleaseRemainingFrames() {
    while (!dfs_stack_.empty()) {
      const DfsFrame frame = dfs_stack_.back();
      dfs_stack_.pop_back();
      assert(frame.parent_depth <= full_path_.size());
      algorithm_.ReleasePathInFlight(
          absl::MakeConstSpan(full_path_).first(frame.parent_depth),
          static_cast<uint32_t>(frame.visit_count));
      if (frame.incoming_step) {
        algorithm_.graph_.ReleaseEdgeInFlight(
            frame.incoming_step->key, frame.incoming_step->edge_index,
            static_cast<uint32_t>(frame.visit_count));
      }
    }
  }

  void CompleteOutOfOrder(int visit_count, typename P::BackupValue backup,
                          size_t leaf_steps_count, TwoFoldContext two_fold,
                          BatchState& state) {
    RecordSelectedDepth(full_path_.size(), state);
    if (!full_path_.empty() && visit_count > 1) {
      RecordCollision(full_path_, visit_count - 1);
      state.active_visits_count = 1;
    }
    algorithm_.BackupPathSteps(full_path_, backup, leaf_steps_count, two_fold,
                               state.local_metrics);
    state.active_visits_count = 0;
    ++state.stats.out_of_order_completed_count;
    ++state.budget_used_count;
  }

  void StepFrame(const DfsFrame& frame, BatchState& state) {
    const bool is_root = !frame.incoming_step.has_value();
    const NodeKey node_key =
        is_root ? root_key_
                : MakeNodeKey(scratch_history_, algorithm_.history_key_length_);

    TwoFoldContext two_fold = frame.two_fold;
    std::optional<typename P::EdgeStats> incoming_edge_stats =
        frame.incoming_edge_stats;
    if (!is_root) {
      const Position& pos = scratch_history_.Last();
      const int search_plies = static_cast<int>(full_path_.size());
      if (!two_fold.first_step_index && pos.GetRepetitions() == 1 &&
          search_plies >= 4 &&
          search_plies >= pos.GetPliesSincePrevRepetition()) {
        two_fold.first_step_index = full_path_.size();
        two_fold.cycle_plies = pos.GetPliesSincePrevRepetition();
      }
      if (two_fold.first_step_index &&
          full_path_.size() == *two_fold.first_step_index) {
        incoming_edge_stats.reset();
      }
    }

    ++state.local_metrics.selection_node_steps_count;
    int node_max_limit = frame.max_limit;
    auto selection = algorithm_.graph_.SelectEdgesForBatch(
        node_key, algorithm_.params_, /*is_stop_at_proven=*/!is_root,
        incoming_edge_stats,
        is_root ? state.config.remaining_playouts : kUnlimitedPlayouts,
        frame.visit_count, node_max_limit, picked_edges_);

    switch (selection.status) {
      case BatchSelectResult<P>::kNodeMissing:
        HandleMissingNode(node_key, is_root, frame, two_fold, state);
        return;
      case BatchSelectResult<P>::kNodeTerminal:
        ++state.local_metrics.terminal_visits_count;
        CompleteOutOfOrder(frame.visit_count, std::move(selection.backup),
                           /*leaf_steps_count=*/1, two_fold, state);
        return;
      case BatchSelectResult<P>::kNodeProven:
        ++state.local_metrics.proven_visits_count;
        CompleteOutOfOrder(frame.visit_count, std::move(selection.backup),
                           /*leaf_steps_count=*/1, two_fold, state);
        return;
      case BatchSelectResult<P>::kNodeDiverged:
        assert(!is_root);
        CompleteOutOfOrder(frame.visit_count, std::move(selection.backup),
                           /*leaf_steps_count=*/0, two_fold, state);
        return;
      case BatchSelectResult<P>::kEdgesPicked:
        PushPickedChildren(node_key, node_max_limit, two_fold, state);
        return;
    }
  }

  void HandleMissingNode(NodeKey node_key, bool is_root, const DfsFrame& frame,
                         TwoFoldContext two_fold, BatchState& state) {
    RecordSelectedDepth(full_path_.size(), state);
    if (state.leaf_sink.IsInFlight(node_key)) {
      if (is_root) {
        // Concurrent gatherers sharing a LeafSink may race on an unmaterialized
        // root: stop cleanly without recording a phantom collision.
        state.is_root_queued = true;
        state.active_visits_count = 0;
        return;
      }
      RecordCollision(
          full_path_, frame.visit_count,
          UpsizeLimit(frame.visit_count, frame.max_limit, state.round_limit));
      state.active_visits_count = 0;
      return;
    }
    if (!full_path_.empty() && frame.visit_count > 1) {
      RecordCollision(full_path_, frame.visit_count - 1);
      state.active_visits_count = 1;
    }

    NodeEval eval = DetectTerminal(scratch_history_.Last(), is_root);
    if (algorithm_.is_bypass_forced_moves_ && !is_root &&
        eval.terminal == TerminalKind::kNonTerminal && eval.moves.size() == 1 &&
        !two_fold.first_step_index &&
        frame.forced_chain_length < kMaxForcedChainLength &&
        TryBypassForcedNode(node_key, eval.moves[0], frame, two_fold, state)) {
      return;
    }
    if (eval.terminal == TerminalKind::kNonTerminal) {
      const PendingLeaf pending{
          .key = node_key,
          .path = full_path_,
          .history = &scratch_history_,
          .is_root = is_root,
          .first_two_fold_step_index = two_fold.first_step_index,
          .two_fold_cycle_plies = two_fold.cycle_plies,
      };
      const LeafSubmitResult result = state.leaf_sink.SubmitLeaf(pending, eval);

      if (result == LeafSubmitResult::kQueued) {
        state.active_visits_count = 0;
        ++state.queued_leaves_count;
        ++state.budget_used_count;
        if (is_root) state.is_root_queued = true;
        return;
      }
      if (result == LeafSubmitResult::kStopped) {
        state.is_stopped = true;
        return;
      }
      assert(result == LeafSubmitResult::kCacheHit);
    }

    const bool is_published = PublishEvaluatedLeaf(
        algorithm_, node_key, eval,
        MakeReachabilityFingerprint(scratch_history_.Last().GetBoard()),
        full_path_, two_fold.first_step_index, two_fold.cycle_plies,
        state.local_metrics);
    state.active_visits_count = 0;
    if (is_published) {
      ++state.stats.out_of_order_completed_count;
      ++state.budget_used_count;
    } else {
      ++state.round_rejections_count;
    }
  }

  // Attempts to materialize a non-root single-legal-move node without an NN
  // evaluation and push a child frame to continue descending through its sole
  // legal move. Returns true if the frame was handled (descended, collided on
  // an in-flight child, or rejected on concurrent insertion), or false to fall
  // back to normal NN evaluation (e.g. a cycle back onto an active path key).
  bool TryBypassForcedNode(NodeKey node_key, Move only_move,
                           const DfsFrame& frame, TwoFoldContext two_fold,
                           BatchState& state) {
    const uint64_t reachability_fp =
        MakeReachabilityFingerprint(scratch_history_.Last().GetBoard());
    const int current_history_length = scratch_history_.GetLength();
    scratch_history_.Reserve(current_history_length + 1);
    scratch_history_.Append(only_move);
    const NodeKey child_key =
        MakeNodeKey(scratch_history_, algorithm_.history_key_length_);
    scratch_history_.Trim(current_history_length);

    // Never bypass into a cycle back onto the active path.
    if (child_key == node_key ||
        absl::c_any_of(full_path_, [child_key](const PathStep& step) {
          return step.key == child_key;
        })) {
      return false;
    }

    // If the sole child already has an NN eval in flight, collide cleanly on
    // `full_path_` without creating an unvisited forced node.
    if (state.leaf_sink.IsInFlight(child_key)) {
      RecordCollision(full_path_, /*visit_count=*/1,
                      frame.visit_count == 1
                          ? UpsizeLimit(frame.visit_count, frame.max_limit,
                                        state.round_limit)
                          : 0);
      state.active_visits_count = 0;
      return true;
    }

    // Pre-reserve before inserting so a bad_alloc cannot leak the edge-0
    // reservation committed by InsertForcedNodeAndReserve.
    dfs_stack_.reserve(dfs_stack_.size() + 1);
    if (!algorithm_.graph_.InsertForcedNodeAndReserve(
            node_key, only_move, reachability_fp, /*reserve_visits_count=*/1)) {
      ++state.local_metrics.publications_rejected_count;
      algorithm_.CancelPath(full_path_);
      state.active_visits_count = 0;
      ++state.round_rejections_count;
      return true;
    }

    ++state.local_metrics.graph_nodes_created_count;
    ++state.local_metrics.forced_moves_bypassed_count;
    dfs_stack_.push_back(DfsFrame{
        .parent_depth = full_path_.size(),
        .incoming_step =
            PathStep{.key = node_key, .move = only_move, .edge_index = 0},
        .visit_count = 1,
        .max_limit = 1,
        .incoming_edge_stats = typename P::EdgeStats{},
        .two_fold = two_fold,
        .forced_chain_length =
            static_cast<uint8_t>(frame.forced_chain_length + 1),
    });
    state.active_visits_count = 0;
    return true;
  }

  void PushPickedChildren(NodeKey node_key, int node_max_limit,
                          TwoFoldContext two_fold, BatchState& state) {
    assert(!picked_edges_.empty());
    size_t extra_frames_count = 0;
    size_t extra_collisions_count = 0;
    for (const auto& pick : picked_edges_) {
      if (pick.kind == BatchPickKind::kCollision) {
        ++extra_collisions_count;
      } else {
        ++extra_frames_count;
        if (pick.kind == BatchPickKind::kVisitUnvisited &&
            pick.visit_count > 1) {
          ++extra_collisions_count;
        }
      }
    }
    // Pre-reserve before transferring ownership so an allocation failure cannot
    // leak child edge reservations committed by SelectEdgesForBatch.
    absl::Cleanup release_child_edges_on_throw = [&] {
      for (const auto& pick : picked_edges_) {
        algorithm_.graph_.ReleaseEdgeInFlight(node_key, pick.edge_index,
                                              pick.ReservedVisitsCount());
      }
    };
    dfs_stack_.reserve(dfs_stack_.size() + extra_frames_count);
    collisions_.reserve(collisions_.size() + extra_collisions_count);
    collision_paths_.reserve(collision_paths_.size() +
                             extra_collisions_count * full_path_.size());
    std::move(release_child_edges_on_throw).Cancel();
    state.active_visits_count = 0;

    // Push in reverse so the highest-visit_count pick (index 0) is popped
    // first.
    for (auto it = picked_edges_.rbegin(); it != picked_edges_.rend(); ++it) {
      const auto& pick = *it;
      int child_visit_count = pick.visit_count;
      int child_max_limit = node_max_limit;
      switch (pick.kind) {
        case BatchPickKind::kCollision:
          RecordSelectedDepth(full_path_.size() + 1, state);
          RecordCollision(
              full_path_, pick.visit_count,
              UpsizeLimit(pick.visit_count, node_max_limit, state.round_limit));
          continue;
        case BatchPickKind::kVisitUnvisited:
          // Unvisited edge: GameGraph reserved only 1 in_flight on
          // `pick.edge_index`. Peel extra visits onto `full_path_` and cap
          // `max_limit` at 1 so this edge can never be upsized above 1.
          if (pick.visit_count > 1) {
            RecordCollision(full_path_, pick.visit_count - 1);
          }
          child_visit_count = 1;
          child_max_limit = 1;
          break;
        case BatchPickKind::kDescend:
          break;
      }

      dfs_stack_.push_back(DfsFrame{
          .parent_depth = full_path_.size(),
          .incoming_step = PathStep{.key = node_key,
                                    .move = pick.move,
                                    .edge_index = pick.edge_index},
          .visit_count = child_visit_count,
          .max_limit = child_max_limit,
          .incoming_edge_stats = pick.incoming_edge_stats,
          .two_fold = two_fold,
      });
    }
  }

  PolicyAlgorithm& algorithm_;
  const NodeKey root_key_;
  const int root_history_length_;
  PositionHistory scratch_history_;

  std::vector<DfsFrame> dfs_stack_;
  std::vector<PathStep> full_path_;
  std::vector<BatchEdgePick<P>> picked_edges_;
  std::vector<CollisionRecord> collisions_;
  std::vector<PathStep> collision_paths_;
};

template <SearchPolicy P>
std::unique_ptr<BatchGatherer> PolicyAlgorithm<P>::CreateBatchGatherer(
    const VisitOrigin& root) {
  return std::make_unique<PolicyBatchGatherer>(*this, root);
}

}  // namespace lczero::lc5

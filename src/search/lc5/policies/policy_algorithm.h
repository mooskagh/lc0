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
             typename P::BackupValue& backup,
             const typename P::BackupValue& const_backup,
             const VisitValue& value, bool is_exact, bool is_repetition,
             float parent_moves_left, ThinkingInfo& info,
             const OptionsDict& options, const BackendAttributes& backend) {
      {
        P::Params::FromOptions(options, backend)
      } -> std::same_as<typename P::Params>;
      {
        P::MakeLeafBackup(value, is_exact, is_repetition)
      } -> std::same_as<typename P::BackupValue>;
      {
        P::MakeSkipBackup(const_backup)
      } -> std::same_as<typename P::BackupValue>;
      {
        P::MakeStaleBackup(const_backup)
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
    const int new_history_key_length = Settings(options).history_key_length();
    if (std::exchange(history_key_length_, new_history_key_length) !=
            new_history_key_length &&
        graph_.Size() > 0) {
      Clear();
    }
  }

  void Clear() override {
    graph_.Clear();
    wave_clock_.store(0, std::memory_order_relaxed);
    wave_visits_count_.store(0, std::memory_order_relaxed);
    last_root_key_.reset();
  }

  BatchGatherStats GatherBatch(const VisitOrigin& root,
                               const BatchGatherConfig& config,
                               PositionHistory& scratch_history,
                               LeafSink& leaf_sink, Metrics& metrics) override;

  void BackupPath(
      absl::Span<const PathStep> path, const VisitValue& value,
      Metrics& metrics, TerminalKind terminal,
      std::optional<size_t> first_two_fold_step_index = std::nullopt,
      int two_fold_cycle_plies = 0) override {
    if (terminal != TerminalKind::kNonTerminal) {
      metrics.terminal_visits.fetch_add(1, std::memory_order_relaxed);
    }
    const bool is_repetition = terminal == TerminalKind::kRepetition;
    const auto leaf = P::MakeLeafBackup(value, IsExact(terminal), is_repetition);
    BackupPathSteps(path, P::MakeSkipBackup(leaf), /*leaf_steps_count=*/0,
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
      if (node.terminal() != TerminalKind::kNonTerminal ||
          node.edges().empty()) {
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

  void PrepareRoot(NodeKey root) override {
    graph_.EraseDrawByRuleNode(root);
    if (last_root_key_ && *last_root_key_ != root) {
      wave_clock_.fetch_add(1, std::memory_order_relaxed);
      wave_visits_count_.store(0, std::memory_order_relaxed);
    }
    last_root_key_ = root;
    graph_.TouchNode(root, wave_clock_.load(std::memory_order_relaxed));
  }

  bool InsertNode(NodeKey key, const NodeEval& eval,
                  uint64_t reachability_fp = kWildcardReachabilityFp) override {
    return graph_.InsertNode(key, eval,
                             wave_clock_.load(std::memory_order_relaxed),
                             reachability_fp);
  }

  size_t Evict(size_t max, NodeKey keep, uint64_t root_fp,
               Metrics* metrics) override {
    const size_t size = graph_.Size();
    if (size == 0 || max == 0) return 0;
    constexpr double kMinEvictFraction = 0.02;
    const double fraction =
        std::clamp(static_cast<double>(max) / size, kMinEvictFraction, 1.0);
    const size_t evicted = graph_.EvictNodes(
        max, fraction, wave_clock_.load(std::memory_order_relaxed), root_fp,
        keep);
    if (metrics && evicted > 0) metrics->nodes_evicted.fetch_add(evicted);
    return evicted;
  }

  size_t EvictUnreachable(size_t max, NodeKey keep, uint64_t root_fp,
                          Metrics* metrics,
                          const std::atomic<bool>& is_stopping) override {
    if (graph_.Size() == 0 || max == 0) return 0;
    const size_t evicted =
        graph_.EvictUnreachableNodes(max, root_fp, keep, is_stopping);
    if (metrics && evicted > 0) metrics->nodes_evicted.fetch_add(evicted);
    return evicted;
  }

 private:
  struct TwoFoldContext {
    std::optional<size_t> first_step_index{};
    int cycle_plies = 0;
  };
  class BatchGatherer;

  static constexpr size_t kMaxPvLength = 256;
  static constexpr uint64_t kUnlimitedPlayouts =
      std::numeric_limits<uint64_t>::max();
  static constexpr uint64_t kWaveVisitInterval = 32'768;

  void TickWaveVisit() {
    if ((wave_visits_count_.fetch_add(1, std::memory_order_relaxed) + 1) %
            kWaveVisitInterval ==
        0) {
      wave_clock_.fetch_add(1, std::memory_order_relaxed);
    }
  }

  void BackupPathSteps(absl::Span<const PathStep> path,
                       typename P::BackupValue backup, size_t leaf_steps_count,
                       TwoFoldContext two_fold, Metrics& metrics) {
    RaiseHighWater(metrics.max_depth, path.size() + 1);
    metrics.backup_node_steps.fetch_add(path.size() + leaf_steps_count,
                                        std::memory_order_relaxed);
    TickWaveVisit();
    for (size_t step_index = path.size(); step_index-- > 0;) {
      if (two_fold.first_step_index &&
          step_index + 1 == *two_fold.first_step_index &&
          P::ApplyTwoFoldRepetition(
              backup, static_cast<float>(two_fold.cycle_plies) + 1.0f,
              params_)) {
        metrics.two_fold_visits.fetch_add(1, std::memory_order_relaxed);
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
  std::atomic<uint16_t> wave_clock_{0};
  std::atomic<uint64_t> wave_visits_count_{0};
  std::optional<NodeKey> last_root_key_;
};

// Single-batch multivisit DFS gatherer.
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
// `~BatchGatherer()` releases any remaining stack frames and all un-reverted
// collisions so only queued leaves retain `in_flight == 1` on exit.
template <SearchPolicy P>
class PolicyAlgorithm<P>::BatchGatherer {
 public:
  BatchGatherer(PolicyAlgorithm& algorithm, const VisitOrigin& root,
                const BatchGatherConfig& config,
                PositionHistory& scratch_history, LeafSink& leaf_sink,
                Metrics& metrics)
      : algorithm_(algorithm),
        root_(root),
        config_(config),
        scratch_history_(scratch_history),
        leaf_sink_(leaf_sink),
        metrics_(metrics),
        max_selected_depth_(static_cast<size_t>(
            metrics.max_selected_depth.load(std::memory_order_relaxed))) {
    dfs_stack_.reserve(128);
    full_path_.reserve(128);
    picked_edges_.reserve(32);
    collision_paths_.reserve(256);
  }

  ~BatchGatherer() {
    ReleaseRemainingFrames();
    for (const auto& col : collisions_) {
      algorithm_.ReleasePathInFlight(CollisionPath(col),
                                     static_cast<uint32_t>(col.visit_count));
    }
    scratch_history_.Trim(root_.history.GetLength());
    const auto add_metric = [](std::atomic<uint64_t>& metric, size_t delta) {
      if (delta > 0) metric.fetch_add(delta, std::memory_order_relaxed);
    };
    add_metric(metrics_.selection_node_steps, selection_steps_count_);
    add_metric(metrics_.out_of_order_visits,
               stats_.out_of_order_completed_count);
    add_metric(metrics_.collision_events, stats_.collision_events_count);
    add_metric(metrics_.collision_visits, stats_.collision_visits_count);
  }

  BatchGatherStats Run() {
    const size_t max_leaves_count = static_cast<size_t>(std::min<uint64_t>(
        config_.target_batch_size, config_.visit_budget_remaining));
    const size_t max_out_of_order_count = static_cast<size_t>(
        std::min<uint64_t>(std::max<size_t>(1, config_.max_out_of_order_count),
                           config_.visit_budget_remaining));
    const uint64_t effective_nodes = std::min<uint64_t>(
        algorithm_.graph_.GetNodeVisits(root_.key), config_.remaining_playouts);
    int collisions_left =
        CalculateCollisionsLeft(static_cast<int64_t>(effective_nodes), config_);

    while (queued_leaves_count_ < max_leaves_count &&
           stats_.out_of_order_completed_count < max_out_of_order_count &&
           budget_used_count_ < config_.visit_budget_remaining &&
           collisions_left > 0 && !is_root_queued_ &&
           !leaf_sink_.IsInFlight(root_.key) &&
           !leaf_sink_.ShouldStopGathering()) {
      const int round_limit = static_cast<int>(std::min<uint64_t>({
          static_cast<uint64_t>(collisions_left),
          static_cast<uint64_t>(max_leaves_count - queued_leaves_count_),
          static_cast<uint64_t>(max_out_of_order_count -
                                stats_.out_of_order_completed_count),
          config_.visit_budget_remaining - budget_used_count_,
      }));
      if (round_limit <= 0) break;

      const size_t collisions_before = collisions_.size();
      const size_t paths_before = collision_paths_.size();
      const size_t ooo_before = stats_.out_of_order_completed_count;
      round_rejections_count_ = 0;

      dfs_stack_.clear();
      dfs_stack_.push_back(DfsFrame{.visit_count = round_limit});
      while (!dfs_stack_.empty()) {
        const DfsFrame frame = dfs_stack_.back();
        dfs_stack_.pop_back();
        StepFrame(frame, round_limit);
        if (is_stopped_) {
          ReleaseRemainingFrames();
          return stats_;
        }
      }

      // Match dag_classic: if any OOO visit completed, revert this round's
      // collisions so the next round sees the updated tree; otherwise upsize
      // single-path collisions onto ancestor in_flight and deduct from budget.
      if (stats_.out_of_order_completed_count > ooo_before) {
        for (size_t i = collisions_before; i < collisions_.size(); ++i) {
          algorithm_.ReleasePathInFlight(
              CollisionPath(collisions_[i]),
              static_cast<uint32_t>(collisions_[i].visit_count));
        }
        collisions_.resize(collisions_before);
        collision_paths_.resize(paths_before);
      } else {
        for (size_t i = collisions_before; i < collisions_.size(); ++i) {
          auto& col = collisions_[i];
          const int extra =
              std::min(col.max_visit_count, collisions_left) - col.visit_count;
          if (extra > 0) {
            col.visit_count += extra;
            algorithm_.AddPathInFlight(CollisionPath(col),
                                       static_cast<uint32_t>(extra));
          }
          ++stats_.collision_events_count;
          stats_.collision_visits_count += static_cast<size_t>(col.visit_count);
          collisions_left -= col.visit_count;
        }
        collisions_left -= static_cast<int>(round_rejections_count_);
      }
    }
    return stats_;
  }

 private:
  struct DfsFrame {
    size_t parent_depth = 0;
    std::optional<PathStep> incoming_step{};
    int visit_count = 0;
    int max_limit = std::numeric_limits<int>::max();
    std::optional<typename P::EdgeStats> incoming_edge_stats{};
    TwoFoldContext two_fold{};
  };

  struct CollisionRecord {
    size_t path_offset = 0;
    size_t path_length = 0;
    int visit_count = 0;
    int max_visit_count = 0;
  };

  static int UpsizeLimit(int visit_count, int max_limit, int round_limit) {
    return (visit_count == round_limit && max_limit > visit_count) ? max_limit
                                                                   : 0;
  }

  void RecordDepth(size_t path_length) {
    const size_t depth = path_length + 1;
    if (depth > max_selected_depth_) {
      max_selected_depth_ = depth;
      RaiseHighWater(metrics_.max_selected_depth, depth);
    }
  }

  absl::Span<const PathStep> CollisionPath(const CollisionRecord& col) const {
    return absl::MakeConstSpan(collision_paths_)
        .subspan(col.path_offset, col.path_length);
  }

  void RecordCollision(absl::Span<const PathStep> path, int visit_count,
                       int max_visit_count = 0) {
    const size_t offset = collision_paths_.size();
    collision_paths_.insert(collision_paths_.end(), path.begin(), path.end());
    collisions_.push_back({.path_offset = offset,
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
                          size_t leaf_steps_count, TwoFoldContext two_fold) {
    RecordDepth(full_path_.size());
    if (!full_path_.empty() && visit_count > 1) {
      RecordCollision(full_path_, visit_count - 1);
    }
    algorithm_.BackupPathSteps(full_path_, backup, leaf_steps_count, two_fold,
                               metrics_);
    ++stats_.out_of_order_completed_count;
    ++budget_used_count_;
  }

  void StepFrame(const DfsFrame& frame, int round_limit) {
    full_path_.resize(frame.parent_depth);
    scratch_history_.Trim(root_.history.GetLength() +
                          static_cast<int>(frame.parent_depth));
    const bool is_root = !frame.incoming_step.has_value();
    if (frame.incoming_step) {
      full_path_.push_back(*frame.incoming_step);
      scratch_history_.Append(frame.incoming_step->move);
    }

    const NodeKey node_key =
        is_root ? root_.key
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

    ++selection_steps_count_;
    int node_max_limit = frame.max_limit;
    const auto selection = algorithm_.graph_.SelectEdgesForBatch(
        node_key, algorithm_.params_, /*is_stop_at_proven=*/!is_root,
        algorithm_.wave_clock_.load(std::memory_order_relaxed),
        incoming_edge_stats,
        is_root ? config_.remaining_playouts : kUnlimitedPlayouts,
        frame.visit_count, node_max_limit, picked_edges_);

    switch (selection.status) {
      case BatchSelectResult<P>::kNodeMissing:
        HandleMissingNode(node_key, is_root, frame, round_limit, two_fold);
        return;
      case BatchSelectResult<P>::kNodeTerminal: {
        metrics_.terminal_visits.fetch_add(1, std::memory_order_relaxed);
        const auto leaf = P::MakeLeafBackup(
            TerminalValue(selection.terminal), IsExact(selection.terminal),
            selection.terminal == TerminalKind::kRepetition);
        CompleteOutOfOrder(frame.visit_count,
                           algorithm_.graph_.BackupLeaf(node_key, leaf)
                               .value_or(P::MakeStaleBackup(leaf)),
                           /*leaf_steps_count=*/1, two_fold);
        return;
      }
      case BatchSelectResult<P>::kNodeProven: {
        metrics_.proven_visits.fetch_add(1, std::memory_order_relaxed);
        const auto leaf = P::MakeLeafBackup(selection.value, /*exact=*/true);
        CompleteOutOfOrder(frame.visit_count,
                           algorithm_.graph_.BackupLeaf(node_key, leaf)
                               .value_or(P::MakeStaleBackup(leaf)),
                           /*leaf_steps_count=*/1, two_fold);
        return;
      }
      case BatchSelectResult<P>::kNodeDiverged:
        assert(!is_root);
        CompleteOutOfOrder(frame.visit_count, selection.diverged_backup,
                           /*leaf_steps_count=*/0, two_fold);
        return;
      case BatchSelectResult<P>::kEdgesPicked:
        PushPickedChildren(node_key, node_max_limit, round_limit, two_fold);
        return;
    }
  }

  void HandleMissingNode(NodeKey node_key, bool is_root, const DfsFrame& frame,
                         int round_limit, TwoFoldContext two_fold) {
    RecordDepth(full_path_.size());
    if (leaf_sink_.IsInFlight(node_key)) {
      assert(!is_root);  // Outer loop stops once root is in flight.
      RecordCollision(
          full_path_, frame.visit_count,
          UpsizeLimit(frame.visit_count, frame.max_limit, round_limit));
      return;
    }
    if (frame.visit_count > 1) {
      RecordCollision(full_path_, frame.visit_count - 1);
    }

    NodeEval eval = DetectTerminal(scratch_history_.Last(), is_root);
    if (eval.terminal == TerminalKind::kNonTerminal) {
      const PendingLeaf pending{
          .key = node_key,
          .path = full_path_,
          .history = &scratch_history_,
          .is_root = is_root,
          .first_two_fold_step_index = two_fold.first_step_index,
          .two_fold_cycle_plies = two_fold.cycle_plies,
      };
      absl::Cleanup release_on_throw = [&] {
        algorithm_.ReleasePathInFlight(full_path_, /*visit_count=*/1);
      };
      const LeafSubmitResult result = leaf_sink_.SubmitLeaf(pending, eval);
      std::move(release_on_throw).Cancel();

      if (result == LeafSubmitResult::kQueued) {
        ++queued_leaves_count_;
        ++budget_used_count_;
        if (is_root) is_root_queued_ = true;
        return;
      }
      if (result == LeafSubmitResult::kStopped) {
        algorithm_.ReleasePathInFlight(full_path_, /*visit_count=*/1);
        is_stopped_ = true;
        return;
      }
      assert(result == LeafSubmitResult::kCacheHit);
    }

    if (PublishEvaluatedLeaf(
            algorithm_, node_key, eval,
            MakeReachabilityFingerprint(scratch_history_.Last().GetBoard()),
            full_path_, two_fold.first_step_index, two_fold.cycle_plies,
            metrics_)) {
      ++stats_.out_of_order_completed_count;
      ++budget_used_count_;
    } else {
      ++round_rejections_count_;
    }
  }

  void PushPickedChildren(NodeKey node_key, int node_max_limit, int round_limit,
                          TwoFoldContext two_fold) {
    assert(!picked_edges_.empty());
    // Push in reverse so the highest-visit_count pick (index 0) is popped
    // first.
    for (auto it = picked_edges_.rbegin(); it != picked_edges_.rend(); ++it) {
      const auto& pick = *it;
      int child_visit_count = pick.visit_count;
      int child_max_limit = node_max_limit;
      switch (pick.kind) {
        case BatchPickKind::kCollision:
          RecordDepth(full_path_.size() + 1);
          RecordCollision(
              full_path_, pick.visit_count,
              UpsizeLimit(pick.visit_count, node_max_limit, round_limit));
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
  const VisitOrigin& root_;
  const BatchGatherConfig& config_;
  PositionHistory& scratch_history_;
  LeafSink& leaf_sink_;
  Metrics& metrics_;

  std::vector<DfsFrame> dfs_stack_;
  std::vector<PathStep> full_path_;
  std::vector<BatchEdgePick<P>> picked_edges_;
  std::vector<CollisionRecord> collisions_;
  std::vector<PathStep> collision_paths_;

  BatchGatherStats stats_{};
  size_t queued_leaves_count_ = 0;
  uint64_t budget_used_count_ = 0;
  size_t round_rejections_count_ = 0;
  size_t selection_steps_count_ = 0;
  size_t max_selected_depth_ = 0;
  bool is_root_queued_ = false;
  bool is_stopped_ = false;
};

template <SearchPolicy P>
BatchGatherStats PolicyAlgorithm<P>::GatherBatch(
    const VisitOrigin& root, const BatchGatherConfig& config,
    PositionHistory& scratch_history, LeafSink& leaf_sink, Metrics& metrics) {
  if (config.target_batch_size == 0 || config.visit_budget_remaining == 0) {
    return {};
  }
  BatchGatherer gatherer(*this, root, config, scratch_history, leaf_sink,
                         metrics);
  return gatherer.Run();
}

}  // namespace lczero::lc5

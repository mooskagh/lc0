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
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

#include "search/lc5/graph/graph.h"
#include "search/lc5/policies/node_serialization.h"
#include "search/lc5/search_algorithm.h"
#include "search/lc5/settings.h"

namespace lczero::lc5 {

// Tracks per-move tree reuse ratios r_j = R_before_j / R_after_j so we can
// compute the exact global epoch age cutoff whose eviction keeps live-node
// recall >= min_recall:
//   prod_{j=0..age-1} r_{t-j} <= 1 - min_recall.
class ReuseHistory {
 public:
  static constexpr size_t kMaxHistory = 64;

  uint16_t current_epoch() const { return static_cast<uint16_t>(epoch_); }

  void Reset() { *this = {}; }

  // Records the finishing epoch's reuse ratio (for epoch >= 1) and advances to
  // the next epoch.
  void Advance(uint32_t prev_root_visits_after, uint32_t new_root_visits) {
    if (epoch_ > 0) {
      history_[epoch_ % kMaxHistory] = static_cast<float>(
          ReuseRatio(root_visits_before_, prev_root_visits_after));
    }
    ++epoch_;
    root_visits_before_ = new_root_visits;
  }

  // Returns the smallest age >= 1 (bounded by elapsed epochs and history) whose
  // eviction keeps live-node recall >= min_recall, or 0 if disabled or no
  // cutoff is reached.
  uint16_t StaleAgeCutoff(uint32_t current_root_visits,
                          float min_recall) const {
    if (epoch_ == 0 || min_recall <= 0.0f || min_recall >= 1.0f ||
        current_root_visits == 0) {
      return 0;
    }
    const double max_miss = 1.0 - static_cast<double>(min_recall);
    double live_share = ReuseRatio(root_visits_before_, current_root_visits);
    if (live_share <= max_miss) return 1;
    const size_t stored = std::min(epoch_ - 1, kMaxHistory);
    for (size_t i = 0; i < stored; ++i) {
      live_share *= history_[(epoch_ - 1 - i) % kMaxHistory];
      if (live_share <= max_miss) return static_cast<uint16_t>(i + 2);
    }
    return 0;
  }

 private:
  static double ReuseRatio(uint32_t before, uint32_t after) {
    return after > 0 ? std::min(1.0, static_cast<double>(before) / after) : 1.0;
  }

  size_t epoch_ = 0;
  uint32_t root_visits_before_ = 0;
  std::array<float, kMaxHistory> history_{};
};

// SearchAlgorithm backed by a GameGraph<P>, delegating node/edge statistics,
// selection, and backup to policy P (see PuctPolicy in puct.h).
template <typename P>
class PolicyAlgorithm final : public SearchAlgorithm {
 public:
  void Configure(const OptionsDict& options,
                 const BackendAttributes& backend) override {
    params_ = P::Params::FromOptions(options, backend);
    history_key_length_ = Settings(options).history_key_length();
  }
  void Clear() override {
    graph_.Clear();
    reuse_history_.Reset();
    last_root_key_.reset();
    remaining_playouts_.store(kUnlimitedPlayouts, std::memory_order_relaxed);
  }

  RunResult RunVisit(Visit& visit, Metrics& metrics,
                     bool reselect_at_parent) override;
  void BackupVisit(const Visit& visit, const VisitValue& value,
                   Metrics& metrics, TerminalKind terminal) override;
  void CancelVisit(const Visit& visit) override;
  void GatherBatch(const VisitOrigin& root, const BatchGatherConfig& config,
                   Backend* backend, PositionHistory& scratch_history,
                   absl::flat_hash_set<NodeKey>& in_flight_keys,
                   GatheredBatch& batch_out, Metrics& metrics) override;
  void BackupPath(
      absl::Span<const PathStep> path, const VisitValue& value,
      Metrics& metrics, TerminalKind terminal,
      std::optional<size_t> first_two_fold_step_index = std::nullopt,
      int two_fold_cycle_plies = 0) override;
  void CancelPath(absl::Span<const PathStep> path) override;
  void FillThinkingInfo(const VisitOrigin& root,
                        ThinkingInfo& info) const override;
  NodeSummary GetNodeSummary(NodeKey key) const override;
  void SetRemainingPlayouts(
      std::optional<uint64_t> remaining_playouts) override {
    remaining_playouts_.store(remaining_playouts.value_or(kUnlimitedPlayouts),
                              std::memory_order_relaxed);
  }

  size_t GetGraphSize() const override { return graph_.Size(); }
  bool ContainsNode(NodeKey key) const override {
    return graph_.ContainsNode(key);
  }
  void PrepareRoot(NodeKey root) override {
    remaining_playouts_.store(kUnlimitedPlayouts, std::memory_order_relaxed);
    graph_.EraseDrawByRuleNode(root);
    if (last_root_key_ && *last_root_key_ != root) {
      reuse_history_.Advance(graph_.GetNodeVisits(*last_root_key_),
                     graph_.GetNodeVisits(root));
    }
    last_root_key_ = root;
    graph_.TouchNode(root, reuse_history_.current_epoch());
  }
  bool InsertNode(NodeKey key, const NodeEval& eval) override {
    return graph_.InsertNode(key, eval, reuse_history_.current_epoch());
  }
  bool RestoreNode(NodeKey key, absl::Span<const uint8_t> record,
                   bool is_root) override {
    Node<P> node = DeserializeNode<P>(record);
    if (is_root && IsDrawByRule(node.terminal)) return false;
    return graph_.InsertNode(key, std::move(node), reuse_history_.current_epoch());
  }
  size_t Evict(NodeStore* store, size_t max, NodeKey keep,
               Metrics* metrics) override;
  size_t EvictStale(NodeStore* store, size_t max, NodeKey keep,
                    float min_recall, Metrics* metrics,
                    const std::atomic<bool>& is_stopping) override;

 private:
  using SelectResult = typename GameGraph<P>::SelectResult;
  static constexpr size_t kMaxPvLength = 256;
  static constexpr uint64_t kUnlimitedPlayouts =
      std::numeric_limits<uint64_t>::max();

  size_t FinishEvict(NodeStore* store,
                     typename GameGraph<P>::EvictScanResult scan,
                     Metrics* metrics);
  void Backup(const Visit& visit, const VisitValue& value, bool exact,
              bool update_leaf, bool is_repetition, Metrics& metrics);
  void BackupPath(const Visit& visit, typename P::BackupValue backup,
                  size_t leaf_steps, Metrics& metrics);
  void BackupIndexedPath(absl::Span<const PathStep> path,
                         typename P::BackupValue backup, size_t leaf_steps,
                         std::optional<size_t> first_two_fold_step_index,
                         int two_fold_cycle_plies, Metrics& metrics);
  void AddCollisionPath(absl::Span<const PathStep> ancestor_path,
                        int multivisit);
  void CancelCollisionPath(absl::Span<const PathStep> ancestor_path,
                           int multivisit);

  GameGraph<P> graph_;
  typename P::Params params_{};
  int history_key_length_ = 0;  // Preceding positions hashed into a NodeKey.
  ReuseHistory reuse_history_;
  std::optional<NodeKey> last_root_key_;
  std::atomic<uint64_t> remaining_playouts_{kUnlimitedPlayouts};
};

template <typename P>
SearchAlgorithm::RunResult PolicyAlgorithm<P>::RunVisit(
    Visit& visit, Metrics& metrics, bool reselect_at_parent) {
  const auto step_edge = [&](Move move) {
    visit.path.push_back({.key = visit.tip_node_key, .move = move});
    visit.tip_node_history.Append(move);
    visit.tip_node_key =
        MakeNodeKey(visit.tip_node_history, history_key_length_);
  };
  const auto remaining_playouts = [&](bool is_root) {
    return is_root ? remaining_playouts_.load(std::memory_order_relaxed)
                   : kUnlimitedPlayouts;
  };
  // At the origin there is no parent edge to reselect.
  if (reselect_at_parent && !visit.path.empty()) {
    const PathStep parent = visit.path.back();
    // The leaf's owner has already backed up, so the parent edge holds its
    // value.
    const Move reselected = graph_.ReselectAndReserveEdge(
        parent.key, parent.move, params_,
        remaining_playouts(visit.path.size() == 1));
    if (reselected != parent.move) {
      metrics.visits_reselected.fetch_add(1);
      visit.tip_node_key = parent.key;
      visit.path.pop_back();
      visit.tip_node_history.Pop();
      if (visit.first_two_fold_step_index &&
          *visit.first_two_fold_step_index > visit.path.size()) {
        visit.first_two_fold_step_index.reset();
        visit.two_fold_cycle_plies = 0;
      }
      step_edge(reselected);
    }
  }
  size_t selection_steps = 0;
  const absl::Cleanup flush_metrics = [&] {
    RaiseHighWater(metrics.max_selected_depth, visit.path.size() + 1);
    if (selection_steps > 0) {
      metrics.selection_node_steps.fetch_add(selection_steps);
    }
  };
  std::optional<typename P::EdgeStats> incoming_edge_stats;
  for (;;) {
    // Record the first in-search two-fold repetition and continue descending to
    // a real leaf so the subtree below it still deepens; BackupPath substitutes
    // a path-local draw when stepping past this node.
    const Position& pos = visit.tip_node_history.Last();
    const int search_plies = static_cast<int>(visit.path.size());
    if (!visit.first_two_fold_step_index && pos.GetRepetitions() == 1 &&
        search_plies >= 4 &&
        search_plies >= pos.GetPliesSincePrevRepetition()) {
      visit.first_two_fold_step_index = visit.path.size();
      visit.two_fold_cycle_plies = pos.GetPliesSincePrevRepetition();
    }
    // Suppress divergence short-circuit at the first two-fold node: BackupPath
    // substitutes a draw into its incoming edge regardless of the child's own
    // stats, so short-circuiting here would spin without descending.
    if (visit.first_two_fold_step_index &&
        visit.path.size() == *visit.first_two_fold_step_index) {
      incoming_edge_stats.reset();
    }
    ++selection_steps;
    // Keep selecting at the origin even when proven so its PV still deepens.
    const SelectResult selection = graph_.SelectAndReserveEdge(
        visit.tip_node_key, params_, /*stop_at_proven=*/!visit.path.empty(),
        reuse_history_.current_epoch(), incoming_edge_stats,
        remaining_playouts(visit.path.empty()));
    switch (selection.status) {
      case SelectResult::kNodeMissing:
        return RunResult::kNeedsMaterialization;
      case SelectResult::kNodeTerminal:
        metrics.terminal_visits.fetch_add(1);
        Backup(
            visit, TerminalValue(selection.terminal),
            IsExact(selection.terminal), /*update_leaf=*/true,
            /*is_repetition=*/selection.terminal == TerminalKind::kRepetition,
            metrics);
        return RunResult::kCompleted;
      case SelectResult::kNodeProven:
        metrics.proven_visits.fetch_add(1);
        Backup(visit, selection.value, /*exact=*/true, /*update_leaf=*/true,
               /*is_repetition=*/false, metrics);
        return RunResult::kCompleted;
      case SelectResult::kNodeDiverged:
        assert(!visit.path.empty());
        BackupPath(visit, selection.diverged_backup, /*leaf_steps=*/0, metrics);
        return RunResult::kCompleted;
      case SelectResult::kEdgeSelected:
        incoming_edge_stats = selection.edge_stats;
        break;
    }
    step_edge(selection.move);
  }
}

template <typename P>
void PolicyAlgorithm<P>::BackupVisit(const Visit& visit,
                                     const VisitValue& value, Metrics& metrics,
                                     TerminalKind terminal) {
  if (terminal != TerminalKind::kNonTerminal) {
    metrics.terminal_visits.fetch_add(1);
  }
  Backup(visit, value, IsExact(terminal), /*update_leaf=*/false,
         /*is_repetition=*/terminal == TerminalKind::kRepetition, metrics);
}

template <typename P>
void PolicyAlgorithm<P>::CancelVisit(const Visit& visit) {
  for (const PathStep& step : visit.path) {
    graph_.ReleaseEdge(step.key, step.move);
  }
}

template <typename P>
void PolicyAlgorithm<P>::BackupPath(
    absl::Span<const PathStep> path, const VisitValue& value, Metrics& metrics,
    TerminalKind terminal, std::optional<size_t> first_two_fold_step_index,
    int two_fold_cycle_plies) {
  if (terminal != TerminalKind::kNonTerminal) {
    metrics.terminal_visits.fetch_add(1, std::memory_order_relaxed);
  }
  const bool is_repetition = terminal == TerminalKind::kRepetition;
  const auto leaf = P::MakeLeafBackup(value, IsExact(terminal), is_repetition);
  BackupIndexedPath(path, P::MakeSkipBackup(leaf), /*leaf_steps=*/0,
                    first_two_fold_step_index, two_fold_cycle_plies, metrics);
}

template <typename P>
void PolicyAlgorithm<P>::CancelPath(absl::Span<const PathStep> path) {
  for (const PathStep& step : path) {
    graph_.ReleaseEdgeInFlight(step.key, step.edge_index, 1);
  }
}

template <typename P>
void PolicyAlgorithm<P>::AddCollisionPath(
    absl::Span<const PathStep> ancestor_path, int multivisit) {
  if (multivisit <= 0) return;
  for (const PathStep& step : ancestor_path) {
    graph_.AddEdgeInFlight(step.key, step.edge_index,
                           static_cast<uint32_t>(multivisit));
  }
}

template <typename P>
void PolicyAlgorithm<P>::CancelCollisionPath(
    absl::Span<const PathStep> ancestor_path, int multivisit) {
  if (multivisit <= 0) return;
  for (const PathStep& step : ancestor_path) {
    graph_.ReleaseEdgeInFlight(step.key, step.edge_index,
                               static_cast<uint32_t>(multivisit));
  }
}

template <typename P>
void PolicyAlgorithm<P>::GatherBatch(
    const VisitOrigin& root, const BatchGatherConfig& config, Backend* backend,
    PositionHistory& scratch_history,
    absl::flat_hash_set<NodeKey>& in_flight_keys, GatheredBatch& batch_out,
    Metrics& metrics) {
  batch_out.leaves.clear();
  batch_out.computation.reset();
  batch_out.out_of_order_completed_count = 0;
  batch_out.collision_events_count = 0;
  batch_out.collision_visits_count = 0;

  if (config.target_batch_size == 0 || config.visit_budget_remaining == 0) {
    return;
  }

  const size_t max_leaves = static_cast<size_t>(
      std::min<uint64_t>(config.target_batch_size,
                         config.visit_budget_remaining));
  const size_t max_ooo = static_cast<size_t>(
      std::min<uint64_t>(std::max<size_t>(1, config.max_out_of_order_count),
                         config.visit_budget_remaining));
  // Pre-reserve so BackendComputation::AddInput pointers into `leaves[i]` never
  // invalidate due to vector reallocation.
  batch_out.leaves.reserve(max_leaves);

  const int root_history_length = root.history.GetLength();
  const auto is_stopping = [&]() {
    return config.is_stopping != nullptr &&
           config.is_stopping->load(std::memory_order_relaxed);
  };

  struct CollisionRecord {
    std::vector<PathStep> ancestor_path;
    int multivisit = 0;
    int max_visit = 0;
  };
  std::vector<CollisionRecord> collisions;
  size_t selection_steps_local = 0;
  size_t max_selected_depth_local = 0;

  // Always cancel every gather-time collision BEFORE returning the batch for
  // GPU evaluation so only real leaves hold in_flight == 1 during eval.
  const absl::Cleanup cleanup = [&] {
    for (const auto& collision : collisions) {
      CancelCollisionPath(collision.ancestor_path, collision.multivisit);
    }
    if (selection_steps_local > 0) {
      metrics.selection_node_steps.fetch_add(selection_steps_local,
                                             std::memory_order_relaxed);
    }
    if (max_selected_depth_local > 0) {
      RaiseHighWater(metrics.max_selected_depth, max_selected_depth_local);
    }
    if (batch_out.out_of_order_completed_count > 0) {
      metrics.out_of_order_visits.fetch_add(
          batch_out.out_of_order_completed_count, std::memory_order_relaxed);
    }
    if (batch_out.collision_events_count > 0) {
      metrics.collision_events.fetch_add(batch_out.collision_events_count,
                                         std::memory_order_relaxed);
    }
    if (batch_out.collision_visits_count > 0) {
      metrics.collision_visits.fetch_add(batch_out.collision_visits_count,
                                         std::memory_order_relaxed);
    }
  };

  const uint32_t root_visits = graph_.GetNodeVisits(root.key);
  const uint64_t effective_nodes =
      std::min<uint64_t>(root_visits, config.remaining_playouts);
  int collisions_left = CalculateCollisionsLeft(
      static_cast<int64_t>(effective_nodes), config);
  const uint64_t root_remaining_playouts = std::min(
      config.remaining_playouts,
      remaining_playouts_.load(std::memory_order_relaxed));

  // Reusable DFS workspace across gather rounds. Each frame stores the parent's
  // path depth and incoming step so `full_path` and `scratch_history` stay
  // strictly synchronized on pop without manual backtrack bookkeeping.
  struct DfsFrame {
    size_t parent_depth = 0;
    bool has_step = false;
    PathStep incoming_step{};
    int visit_count = 0;
    int max_limit = std::numeric_limits<int>::max();
    bool is_stop_picking = false;
    bool is_visit_child = false;
    std::optional<size_t> first_two_fold_step_index{};
    int two_fold_cycle_plies = 0;
    std::optional<typename P::EdgeStats> incoming_edge_stats{};
  };
  std::vector<DfsFrame> dfs_stack;
  dfs_stack.reserve(128);
  std::vector<PathStep> full_path;
  full_path.reserve(128);
  std::vector<typename P::BatchEdgePick> picked_edges;
  picked_edges.reserve(32);

  size_t ooo_count = 0;
  uint64_t total_budget_used = 0;

  const auto record_depth = [&](size_t path_size) {
    const size_t depth = path_size + 1;
    if (depth > max_selected_depth_local) {
      max_selected_depth_local = depth;
      RaiseHighWater(metrics.max_selected_depth, depth);
    }
  };

  // Helper: materialize a missing leaf (either root or child) with 1 reserved
  // visit along `full_path`. Returns true if an OOO completion happened.
  const auto materialize_missing_leaf =
      [&](NodeKey leaf_key, bool is_root_leaf,
          std::optional<size_t> first_two_fold_step_index,
          int two_fold_cycle_plies) -> bool {
    record_depth(full_path.size());
    if (is_stopping()) {
      if (!full_path.empty()) {
        collisions.push_back({.ancestor_path = full_path,
                              .multivisit = 1,
                              .max_visit = 0});
      }
      return false;
    }
    if (in_flight_keys.contains(leaf_key)) {
      collisions.push_back(
          {.ancestor_path = full_path,
           .multivisit = 1,
           .max_visit = is_root_leaf ? std::numeric_limits<int>::max() : 0});
      return false;
    }

    if (config.has_node_store) {
      assert(batch_out.leaves.size() < batch_out.leaves.capacity());
      auto& leaf = batch_out.leaves.emplace_back();
      leaf.key = leaf_key;
      leaf.path = full_path;
      leaf.recent_positions_count =
          CopyRecentPositions(scratch_history, leaf.recent_positions);
      leaf.is_root = is_root_leaf;
      leaf.first_two_fold_step_index = first_two_fold_step_index;
      leaf.two_fold_cycle_plies = two_fold_cycle_plies;
      leaf.state = GatheredLeaf::State::kPending;
      in_flight_keys.insert(leaf_key);
      ++total_budget_used;
      return false;
    }

    NodeEval eval = DetectTerminal(scratch_history.GetPositions(), is_root_leaf);
    if (eval.terminal != TerminalKind::kNonTerminal) {
      const bool is_accepted = InsertNode(leaf_key, eval);
      if (is_accepted) {
        metrics.graph_nodes_created.fetch_add(1, std::memory_order_relaxed);
        RaiseHighWater(metrics.graph_size_high_water, graph_.Size());
      }
      metrics.terminal_visits.fetch_add(1, std::memory_order_relaxed);
      const bool is_repetition = eval.terminal == TerminalKind::kRepetition;
      const auto leaf_backup = P::MakeLeafBackup(
          eval.leaf, IsExact(eval.terminal), is_repetition);
      const auto backup =
          is_accepted ? P::MakeSkipBackup(leaf_backup)
                      : graph_.BackupLeaf(leaf_key, leaf_backup, params_)
                            .value_or(P::MakeStaleBackup(leaf_backup));
      BackupIndexedPath(full_path, backup, is_accepted ? 0 : 1,
                        first_two_fold_step_index, two_fold_cycle_plies,
                        metrics);
      ++ooo_count;
      ++total_budget_used;
      return true;
    }

    metrics.eval_requests.fetch_add(1, std::memory_order_relaxed);
    assert(batch_out.leaves.size() < batch_out.leaves.capacity());
    auto& leaf = batch_out.leaves.emplace_back();
    leaf.key = leaf_key;
    leaf.path = full_path;
    leaf.recent_positions_count =
        CopyRecentPositions(scratch_history, leaf.recent_positions);
    leaf.is_root = is_root_leaf;
    leaf.first_two_fold_step_index = first_two_fold_step_index;
    leaf.two_fold_cycle_plies = two_fold_cycle_plies;
    leaf.eval = std::move(eval);
    leaf.eval.priors.resize(leaf.eval.moves.size());

    if (backend == nullptr) {
      leaf.state = GatheredLeaf::State::kPending;
      in_flight_keys.insert(leaf_key);
      ++total_budget_used;
      return false;
    }

    if (!batch_out.computation) {
      batch_out.computation = backend->CreateComputation();
    }
    const auto add_result = batch_out.computation->AddInput(
        EvalPosition{.pos = leaf.recent_position_span(),
                     .legal_moves = leaf.eval.moves},
        EvalResultPtr{.q = &leaf.eval.leaf.q,
                      .d = &leaf.eval.leaf.d,
                      .m = &leaf.eval.leaf.m,
                      .p = leaf.eval.priors});
    if (add_result == BackendComputation::FETCHED_IMMEDIATELY) {
      NodeEval cached_eval = std::move(leaf.eval);
      batch_out.leaves.pop_back();
      metrics.cache_hits.fetch_add(1, std::memory_order_relaxed);
      SortByPrior(cached_eval);
      const bool is_accepted = InsertNode(leaf_key, cached_eval);
      if (is_accepted) {
        metrics.graph_nodes_created.fetch_add(1, std::memory_order_relaxed);
        RaiseHighWater(metrics.graph_size_high_water, graph_.Size());
      }
      const auto leaf_backup =
          P::MakeLeafBackup(cached_eval.leaf, /*exact=*/false);
      const auto backup =
          is_accepted ? P::MakeSkipBackup(leaf_backup)
                      : graph_.BackupLeaf(leaf_key, leaf_backup, params_)
                            .value_or(P::MakeStaleBackup(leaf_backup));
      BackupIndexedPath(full_path, backup, is_accepted ? 0 : 1,
                        first_two_fold_step_index, two_fold_cycle_plies,
                        metrics);
      ++ooo_count;
      ++total_budget_used;
      return true;
    }

    leaf.state = GatheredLeaf::State::kQueued;
    in_flight_keys.insert(leaf_key);
    ++total_budget_used;
    return false;
  };

  while (batch_out.leaves.size() < max_leaves && ooo_count < max_ooo &&
         total_budget_used < config.visit_budget_remaining &&
         collisions_left > 0) {
    if (is_stopping()) break;

    const size_t nn_leaves = batch_out.leaves.size();
    if (config.is_early_exit_on_idle_eval && nn_leaves > 0 &&
        config.active_eval_batches_count != nullptr &&
        config.active_eval_batches_count->load(std::memory_order_relaxed) ==
            0) {
      break;
    }

    const int round_limit = static_cast<int>(std::min<uint64_t>({
        static_cast<uint64_t>(collisions_left),
        static_cast<uint64_t>(max_leaves - nn_leaves),
        static_cast<uint64_t>(max_ooo - ooo_count),
        config.visit_budget_remaining - total_budget_used,
    }));
    if (round_limit <= 0) break;

    const size_t collisions_before_round = collisions.size();
    const size_t ooo_before_round = ooo_count;

    dfs_stack.clear();
    dfs_stack.push_back(DfsFrame{
        .parent_depth = 0,
        .has_step = false,
        .visit_count = round_limit,
        .max_limit = std::numeric_limits<int>::max(),
        .is_stop_picking = false,
        .is_visit_child = false,
        .incoming_edge_stats = std::nullopt,
    });

    while (!dfs_stack.empty()) {
      const DfsFrame frame = dfs_stack.back();
      dfs_stack.pop_back();

      full_path.resize(frame.parent_depth);
      scratch_history.Trim(root_history_length +
                           static_cast<int>(frame.parent_depth));
      if (frame.has_step) {
        full_path.push_back(frame.incoming_step);
        scratch_history.Append(frame.incoming_step.move);
      }
      const NodeKey node_key =
          frame.has_step ? MakeNodeKey(scratch_history, history_key_length_)
                         : root.key;

      // Record the first in-search two-fold repetition and continue descending
      // to a real leaf so the subtree below it still deepens; BackupIndexedPath
      // substitutes a path-local draw when stepping past this node.
      std::optional<size_t> two_fold_step_index =
          frame.first_two_fold_step_index;
      int two_fold_cycle_plies = frame.two_fold_cycle_plies;
      if (frame.has_step && !two_fold_step_index) {
        const Position& pos = scratch_history.Last();
        const int search_plies = static_cast<int>(full_path.size());
        if (pos.GetRepetitions() == 1 && search_plies >= 4 &&
            search_plies >= pos.GetPliesSincePrevRepetition()) {
          two_fold_step_index = full_path.size();
          two_fold_cycle_plies = pos.GetPliesSincePrevRepetition();
        }
      }
      // Suppress divergence short-circuit at the first two-fold node: backup
      // substitutes a draw into its incoming edge regardless of the child's own
      // stats, so short-circuiting here would spin without descending.
      auto effective_incoming_edge_stats = frame.incoming_edge_stats;
      if (two_fold_step_index && full_path.size() == *two_fold_step_index) {
        effective_incoming_edge_stats.reset();
      }

      // Case 1: Stop-picking child emitted by parent's PickEdgesForBatch for an
      // unvisited edge (in_flight == 1 reserved on `full_path.back()`).
      if (frame.is_stop_picking) {
        assert(frame.is_visit_child && frame.has_step);
        if (frame.visit_count > 1) {
          std::vector<PathStep> ancestors(full_path.begin(),
                                          full_path.end() - 1);
          collisions.push_back({.ancestor_path = std::move(ancestors),
                                .multivisit = frame.visit_count - 1,
                                .max_visit = 0});
        }

        // Check if this unvisited edge transposes into an already-materialized
        // graph node.
        ++selection_steps_local;
        int child_max_limit = frame.max_limit;
        const auto selection = graph_.SelectEdgesForBatch(
            node_key, params_, /*is_stop_at_proven=*/true,
            reuse_history_.current_epoch(), effective_incoming_edge_stats,
            kUnlimitedPlayouts, /*visits_to_distribute=*/1, child_max_limit,
            picked_edges);
        switch (selection.status) {
          case BatchSelectResult<P>::kNodeMissing:
            materialize_missing_leaf(node_key, /*is_root_leaf=*/false,
                                     two_fold_step_index, two_fold_cycle_plies);
            break;
          case BatchSelectResult<P>::kNodeTerminal: {
            record_depth(full_path.size());
            metrics.terminal_visits.fetch_add(1, std::memory_order_relaxed);
            const bool is_repetition =
                selection.terminal == TerminalKind::kRepetition;
            const auto leaf_backup = P::MakeLeafBackup(
                TerminalValue(selection.terminal), IsExact(selection.terminal),
                is_repetition);
            const auto backup =
                graph_.BackupLeaf(node_key, leaf_backup, params_)
                    .value_or(P::MakeStaleBackup(leaf_backup));
            BackupIndexedPath(full_path, backup, /*leaf_steps=*/1,
                              two_fold_step_index, two_fold_cycle_plies,
                              metrics);
            ++ooo_count;
            ++total_budget_used;
            break;
          }
          case BatchSelectResult<P>::kNodeProven: {
            record_depth(full_path.size());
            metrics.proven_visits.fetch_add(1, std::memory_order_relaxed);
            const auto leaf_backup = P::MakeLeafBackup(
                selection.value, /*exact=*/true, /*is_repetition=*/false);
            const auto backup =
                graph_.BackupLeaf(node_key, leaf_backup, params_)
                    .value_or(P::MakeStaleBackup(leaf_backup));
            BackupIndexedPath(full_path, backup, /*leaf_steps=*/1,
                              two_fold_step_index, two_fold_cycle_plies,
                              metrics);
            ++ooo_count;
            ++total_budget_used;
            break;
          }
          case BatchSelectResult<P>::kNodeDiverged: {
            record_depth(full_path.size());
            BackupIndexedPath(full_path, selection.diverged_backup,
                              /*leaf_steps=*/0, two_fold_step_index,
                              two_fold_cycle_plies, metrics);
            ++ooo_count;
            ++total_budget_used;
            break;
          }
          case BatchSelectResult<P>::kEdgesPicked: {
            // Transposed into an already-materialized non-terminal node (e.g.
            // two-fold repetition or non-DAG policy): continue descending with
            // this 1 visit.
            assert(picked_edges.size() == 1);
            const auto& pick = picked_edges[0];
            if (pick.is_stop_picking && !pick.is_visit_child) {
              record_depth(full_path.size() + 1);
              collisions.push_back({.ancestor_path = full_path,
                                    .multivisit = 1,
                                    .max_visit = 0});
            } else {
              dfs_stack.push_back(DfsFrame{
                  .parent_depth = full_path.size(),
                  .has_step = true,
                  .incoming_step = {.key = node_key,
                                    .move = pick.move,
                                    .edge_index = pick.edge_index},
                  .visit_count = 1,
                  .max_limit = child_max_limit,
                  .is_stop_picking = pick.is_stop_picking,
                  .is_visit_child = pick.is_visit_child,
                  .first_two_fold_step_index = two_fold_step_index,
                  .two_fold_cycle_plies = two_fold_cycle_plies,
                  .incoming_edge_stats = pick.incoming_edge_stats,
              });
            }
            break;
          }
        }
        continue;
      }

      // Case 2: Non-stop frame (root, or already-visited edge where `full_path`
      // has `frame.visit_count` reserved on every step).
      const bool is_root_node = !frame.has_step;
      ++selection_steps_local;
      int node_max_limit = frame.max_limit;
      const auto selection = graph_.SelectEdgesForBatch(
          node_key, params_, /*is_stop_at_proven=*/!is_root_node,
          reuse_history_.current_epoch(), effective_incoming_edge_stats,
          is_root_node ? root_remaining_playouts : kUnlimitedPlayouts,
          frame.visit_count, node_max_limit, picked_edges);

      switch (selection.status) {
        case BatchSelectResult<P>::kNodeMissing: {
          if (is_root_node) {
            materialize_missing_leaf(node_key, /*is_root_leaf=*/true,
                                     two_fold_step_index, two_fold_cycle_plies);
            if (frame.visit_count > 1) {
              collisions.push_back({.ancestor_path = {},
                                    .multivisit = frame.visit_count - 1,
                                    .max_visit = 0});
            }
          } else if (in_flight_keys.contains(node_key)) {
            record_depth(full_path.size());
            const int max_visit =
                (frame.visit_count == round_limit &&
                 frame.max_limit > frame.visit_count)
                    ? frame.max_limit
                    : 0;
            collisions.push_back({.ancestor_path = full_path,
                                  .multivisit = frame.visit_count,
                                  .max_visit = max_visit});
          } else {
            if (frame.visit_count > 1) {
              collisions.push_back({.ancestor_path = full_path,
                                    .multivisit = frame.visit_count - 1,
                                    .max_visit = 0});
            }
            materialize_missing_leaf(node_key, /*is_root_leaf=*/false,
                                     two_fold_step_index, two_fold_cycle_plies);
          }
          break;
        }
        case BatchSelectResult<P>::kNodeTerminal: {
          record_depth(full_path.size());
          if (!is_root_node && frame.visit_count > 1) {
            collisions.push_back({.ancestor_path = full_path,
                                  .multivisit = frame.visit_count - 1,
                                  .max_visit = 0});
          }
          metrics.terminal_visits.fetch_add(1, std::memory_order_relaxed);
          const bool is_repetition =
              selection.terminal == TerminalKind::kRepetition;
          const auto leaf_backup = P::MakeLeafBackup(
              TerminalValue(selection.terminal), IsExact(selection.terminal),
              is_repetition);
          const auto backup = graph_.BackupLeaf(node_key, leaf_backup, params_)
                                  .value_or(P::MakeStaleBackup(leaf_backup));
          BackupIndexedPath(full_path, backup, /*leaf_steps=*/1,
                            two_fold_step_index, two_fold_cycle_plies, metrics);
          ++ooo_count;
          ++total_budget_used;
          break;
        }
        case BatchSelectResult<P>::kNodeProven: {
          record_depth(full_path.size());
          if (!is_root_node && frame.visit_count > 1) {
            collisions.push_back({.ancestor_path = full_path,
                                  .multivisit = frame.visit_count - 1,
                                  .max_visit = 0});
          }
          metrics.proven_visits.fetch_add(1, std::memory_order_relaxed);
          const auto leaf_backup = P::MakeLeafBackup(
              selection.value, /*exact=*/true, /*is_repetition=*/false);
          const auto backup = graph_.BackupLeaf(node_key, leaf_backup, params_)
                                  .value_or(P::MakeStaleBackup(leaf_backup));
          BackupIndexedPath(full_path, backup, /*leaf_steps=*/1,
                            two_fold_step_index, two_fold_cycle_plies, metrics);
          ++ooo_count;
          ++total_budget_used;
          break;
        }
        case BatchSelectResult<P>::kNodeDiverged: {
          assert(!is_root_node);
          record_depth(full_path.size());
          if (frame.visit_count > 1) {
            collisions.push_back({.ancestor_path = full_path,
                                  .multivisit = frame.visit_count - 1,
                                  .max_visit = 0});
          }
          BackupIndexedPath(full_path, selection.diverged_backup,
                            /*leaf_steps=*/0, two_fold_step_index,
                            two_fold_cycle_plies, metrics);
          ++ooo_count;
          ++total_budget_used;
          break;
        }
        case BatchSelectResult<P>::kEdgesPicked: {
          assert(!picked_edges.empty());
          // Push children in reverse order so the highest-visit_count child
          // (index 0) is popped and processed first. Pure collisions are
          // recorded directly against `full_path` (all ancestors above this
          // node, excluding the colliding edge which took 0 in_flight).
          for (auto it = picked_edges.rbegin(); it != picked_edges.rend();
               ++it) {
            const auto& pick = *it;
            if (pick.is_stop_picking && !pick.is_visit_child) {
              record_depth(full_path.size() + 1);
              const int max_visit =
                  (pick.visit_count == round_limit &&
                   node_max_limit > pick.visit_count)
                      ? node_max_limit
                      : 0;
              collisions.push_back({.ancestor_path = full_path,
                                    .multivisit = pick.visit_count,
                                    .max_visit = max_visit});
            } else {
              dfs_stack.push_back(DfsFrame{
                  .parent_depth = full_path.size(),
                  .has_step = true,
                  .incoming_step = {.key = node_key,
                                    .move = pick.move,
                                    .edge_index = pick.edge_index},
                  .visit_count = pick.visit_count,
                  .max_limit = node_max_limit,
                  .is_stop_picking = pick.is_stop_picking,
                  .is_visit_child = pick.is_visit_child,
                  .first_two_fold_step_index = two_fold_step_index,
                  .two_fold_cycle_plies = two_fold_cycle_plies,
                  .incoming_edge_stats = pick.incoming_edge_stats,
              });
            }
          }
          break;
        }
      }
    }

    // Match dag_classic/search.cc:1460-1502:
    // If any OOO visit completed in this round, revert all collisions added in
    // this round so the next round sees the updated tree without stale
    // collisions; otherwise upsize single-root-path collisions onto ancestor
    // in_flight and deduct from collisions_left.
    if (ooo_count > ooo_before_round) {
      for (size_t i = collisions_before_round; i < collisions.size(); ++i) {
        CancelCollisionPath(collisions[i].ancestor_path,
                            collisions[i].multivisit);
      }
      collisions.resize(collisions_before_round);
    } else {
      for (size_t i = collisions_before_round; i < collisions.size(); ++i) {
        auto& col = collisions[i];
        if (col.max_visit > 0 && collisions_left > col.multivisit) {
          const int extra =
              std::min(col.max_visit, collisions_left) - col.multivisit;
          if (extra > 0) {
            col.multivisit += extra;
            AddCollisionPath(col.ancestor_path, extra);
          }
        }
        ++batch_out.collision_events_count;
        batch_out.collision_visits_count += static_cast<size_t>(col.multivisit);
        collisions_left -= col.multivisit;
        if (collisions_left <= 0) break;
      }
    }
  }

  scratch_history.Trim(root_history_length);
  batch_out.out_of_order_completed_count = ooo_count;
}

template <typename P>
void PolicyAlgorithm<P>::FillThinkingInfo(const VisitOrigin& root,
                                          ThinkingInfo& info) const {
  info.pv.clear();
  auto node = graph_.SnapshotNode(root.key);
  if (!node) return;
  P::FillThinkingInfo(*node, params_, info);
  PositionHistory history = root.history;
  absl::flat_hash_set<NodeKey> seen{root.key};
  while (node && info.pv.size() < kMaxPvLength &&
         node->terminal == TerminalKind::kNonTerminal && !node->edges.empty()) {
    const Move move = P::GetBestMove(*node, params_);
    Move uci_move = move;
    // Graph moves are from the side-to-move's perspective; UCI is not.
    if (history.IsBlackToMove()) uci_move.Flip();
    info.pv.push_back(uci_move);
    history.Append(move);
    const NodeKey key = MakeNodeKey(history, history_key_length_);
    if (!seen.insert(key).second) break;
    node = graph_.SnapshotNode(key);
  }
}

template <typename P>
NodeSummary PolicyAlgorithm<P>::GetNodeSummary(NodeKey key) const {
  const auto node = graph_.SnapshotNode(key);
  if (!node) return {};
  const auto [best_edge_visits, second_edge_visits] =
      P::GetTopEdgeVisits(*node, params_);
  return {
      .materialized = true,
      .visits = node->stats.visits,
      .edges = node->edges.size(),
      .best_edge_visits = best_edge_visits,
      .second_edge_visits = second_edge_visits,
      .best_move =
          node->edges.empty() ? Move{} : P::GetBestMove(*node, params_),
      .decided = P::IsNodeDecided(*node, params_),
  };
}

template <typename P>
size_t PolicyAlgorithm<P>::Evict(NodeStore* store, size_t max, NodeKey keep,
                                 Metrics* metrics) {
  const size_t size = graph_.Size();
  if (size == 0 || max == 0) return 0;
  constexpr double kMinEvictFraction = 0.1;
  const double fraction =
      std::clamp(static_cast<double>(max) / size, kMinEvictFraction, 1.0);
  return FinishEvict(
      store,
      graph_.EvictNodes(max, fraction, reuse_history_.current_epoch(), keep,
                        /*collect_for_store=*/store != nullptr),
      metrics);
}

template <typename P>
size_t PolicyAlgorithm<P>::EvictStale(NodeStore* store, size_t max,
                                      NodeKey keep, float min_recall,
                                      Metrics* metrics,
                                      const std::atomic<bool>& is_stopping) {
  if (graph_.Size() == 0 || max == 0) return 0;
  const uint16_t min_age =
      reuse_history_.StaleAgeCutoff(graph_.GetNodeVisits(keep), min_recall);
  if (min_age == 0) return 0;
  return FinishEvict(store,
                     graph_.EvictStaleNodes(
                         max, reuse_history_.current_epoch(), min_age, keep,
                         /*collect_for_store=*/store != nullptr, is_stopping),
                     metrics);
}

template <typename P>
size_t PolicyAlgorithm<P>::FinishEvict(
    NodeStore* store, typename GameGraph<P>::EvictScanResult scan,
    Metrics* metrics) {
  size_t erased = scan.erased_count;
  if (scan.nodes_to_store.empty()) {
    if (metrics && erased > 0) metrics->nodes_evicted.fetch_add(erased);
    return erased;
  }

  // Store before erasing so a concurrent miss always finds the record.
  size_t total_bytes = 0;
  for (const auto& [key, node] : scan.nodes_to_store) {
    total_bytes += SerializedNodeSize(node);
  }
  std::vector<uint8_t> buffer(total_bytes);
  std::vector<StoredNode> records;
  records.reserve(scan.nodes_to_store.size());
  size_t offset = 0;
  for (const auto& [key, node] : scan.nodes_to_store) {
    const size_t record_size = SerializedNodeSize(node);
    const absl::Span<uint8_t> record =
        absl::MakeSpan(buffer).subspan(offset, record_size);
    SerializeNode(node, record);
    records.push_back({.key = key, .record = record});
    offset += record_size;
  }
  store->StoreBatch(records);

  // Modified nodes stay in the graph; stale store records are harmless
  // because the graph is checked first.
  size_t store_erased = 0;
  for (const auto& [key, node] : scan.nodes_to_store) {
    if (graph_.EraseNode(key, node.version)) ++store_erased;
  }
  erased += store_erased;
  const size_t skipped = scan.nodes_to_store.size() - store_erased;

  if (metrics) {
    metrics->node_store_evict_batches.fetch_add(1);
    metrics->nodes_stored.fetch_add(records.size());
    if (erased > 0) metrics->nodes_evicted.fetch_add(erased);
    if (skipped > 0) metrics->evictions_skipped.fetch_add(skipped);
  }
  return erased;
}

template <typename P>
void PolicyAlgorithm<P>::Backup(const Visit& visit, const VisitValue& value,
                                bool exact, bool update_leaf,
                                bool is_repetition, Metrics& metrics) {
  const auto leaf = P::MakeLeafBackup(value, exact, is_repetition);
  const auto backup = update_leaf
                          ? graph_.BackupLeaf(visit.tip_node_key, leaf, params_)
                                .value_or(P::MakeStaleBackup(leaf))
                          : P::MakeSkipBackup(leaf);
  BackupPath(visit, backup, /*leaf_steps=*/update_leaf ? 1 : 0, metrics);
}

template <typename P>
void PolicyAlgorithm<P>::BackupPath(const Visit& visit,
                                    typename P::BackupValue backup,
                                    size_t leaf_steps, Metrics& metrics) {
  RaiseHighWater(metrics.max_depth, visit.path.size() + 1);
  metrics.backup_node_steps.fetch_add(visit.path.size() + leaf_steps);
  for (size_t step_index = visit.path.size(); step_index-- > 0;) {
    if (visit.first_two_fold_step_index &&
        step_index + 1 == *visit.first_two_fold_step_index &&
        !(params_.sticky_endgames && backup.bounds.Proven())) {
      metrics.two_fold_visits.fetch_add(1);
      backup = P::MakeRepetitionBackup(
          static_cast<float>(visit.two_fold_cycle_plies) + 1.0f);
    }
    const PathStep& step = visit.path[step_index];
    backup = graph_.BackupThroughEdge(step.key, step.move, backup, params_);
  }
}

template <typename P>
void PolicyAlgorithm<P>::BackupIndexedPath(
    absl::Span<const PathStep> path, typename P::BackupValue backup,
    size_t leaf_steps, std::optional<size_t> first_two_fold_step_index,
    int two_fold_cycle_plies, Metrics& metrics) {
  RaiseHighWater(metrics.max_depth, path.size() + 1);
  metrics.backup_node_steps.fetch_add(path.size() + leaf_steps,
                                      std::memory_order_relaxed);
  for (size_t step_index = path.size(); step_index-- > 0;) {
    if (first_two_fold_step_index &&
        step_index + 1 == *first_two_fold_step_index &&
        !(params_.sticky_endgames && backup.bounds.Proven())) {
      metrics.two_fold_visits.fetch_add(1, std::memory_order_relaxed);
      backup = P::MakeRepetitionBackup(
          static_cast<float>(two_fold_cycle_plies) + 1.0f);
    }
    const PathStep& step = path[step_index];
    backup = graph_.BackupThroughEdgeByIndex(step.key, step.edge_index, backup,
                                             params_);
  }
}

}  // namespace lczero::lc5

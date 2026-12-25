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
  NodeSummary summary{
      .materialized = true,
      .visits = node->stats.visits,
      .edges = node->edges.size(),
      .best_move =
          node->edges.empty() ? Move{} : P::GetBestMove(*node, params_),
      .decided = P::IsNodeDecided(*node, params_),
  };
  for (const auto& tried : node->tried) {
    const uint64_t visits = tried.stats.visits;
    if (visits > summary.best_edge_visits) {
      summary.second_edge_visits =
          std::exchange(summary.best_edge_visits, visits);
    } else {
      summary.second_edge_visits = std::max(summary.second_edge_visits, visits);
    }
  }
  return summary;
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
  const auto backup = update_leaf ? graph_.BackupLeaf(visit.tip_node_key, leaf)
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
    backup = graph_.BackupThroughEdge(step.key, step.move, backup);
  }
}

}  // namespace lczero::lc5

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
#include <absl/container/flat_hash_map.h>
#include <absl/synchronization/mutex.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <utility>
#include <vector>

#include "search/lc5/graph/key.h"
#include "search/lc5/graph/node.h"
#include "utils/map_util.h"

namespace lczero::lc5 {

template <typename P>
struct SelectResult {
  enum class Status {
    kEdgeSelected,
    kNodeMissing,
    kNodeTerminal,
    kNodeProven,
    kNodeDiverged,
  };
  // `using enum Status;` triggers a GCC 11 ICE (tsubst_copy) in templates.
  static constexpr Status kEdgeSelected = Status::kEdgeSelected;
  static constexpr Status kNodeMissing = Status::kNodeMissing;
  static constexpr Status kNodeTerminal = Status::kNodeTerminal;
  static constexpr Status kNodeProven = Status::kNodeProven;
  static constexpr Status kNodeDiverged = Status::kNodeDiverged;

  Status status = kNodeMissing;
  Move move{};
  TerminalKind terminal = TerminalKind::kNonTerminal;
  VisitValue value{};  // The proven value, for kNodeProven.
  // Parent-frame backup when short-circuiting at a diverged DAG child.
  typename P::BackupValue diverged_backup{};
  // Selected edge stats before this visit, populated only when this visit is
  // the sole in-flight reservation on the edge (avoiding redundant refreshes).
  std::optional<typename P::EdgeStats> edge_stats{};
};

// One edge chosen during a multivisit batch-gather pass at a node.
template <typename P>
struct BatchEdgePick {
  uint16_t edge_index = 0;
  Move move{};
  int visit_count = 0;
  // True when descent stops at this edge's child (unvisited edge claimed for
  // 1 leaf, or unvisited edge already in flight).
  bool is_stop_picking = false;
  // True when `is_stop_picking` is true and 1 in_flight reservation was
  // claimed on this edge for a real visit; false means pure collision (0
  // added to this edge's in_flight).
  bool is_visit_child = false;
  // Edge stats prior to this reservation, populated only when this edge had
  // in_flight == 0 before being reserved (enables DAG divergence refresh).
  std::optional<typename P::EdgeStats> incoming_edge_stats{};
};

template <typename P>
concept HasPickEdgesForBatch = requires(
    Node<P>& node, const typename P::Params& params, int visits_to_distribute,
    int& max_limit_io, uint64_t remaining_playouts,
    std::vector<BatchEdgePick<P>>& picks_out) {
  P::PickEdgesForBatch(node, params, visits_to_distribute, max_limit_io,
                       remaining_playouts, picks_out);
};

template <typename P>
struct BatchSelectResult {
  enum class Status {
    kEdgesPicked,
    kNodeMissing,
    kNodeTerminal,
    kNodeProven,
    kNodeDiverged,
  };
  static constexpr Status kEdgesPicked = Status::kEdgesPicked;
  static constexpr Status kNodeMissing = Status::kNodeMissing;
  static constexpr Status kNodeTerminal = Status::kNodeTerminal;
  static constexpr Status kNodeProven = Status::kNodeProven;
  static constexpr Status kNodeDiverged = Status::kNodeDiverged;

  Status status = kNodeMissing;
  TerminalKind terminal = TerminalKind::kNonTerminal;
  VisitValue value{};
  typename P::BackupValue diverged_backup{};
};

// Sharded map from NodeKey to materialized node search state and outgoing
// edges. Edges do not point to children; callers derive child keys from their
// own history. The policy P owns the node and edge statistics, how a backup
// updates them and how an edge is selected.
template <typename P>
class GameGraph {
  static constexpr size_t kShardCount = 1024;
  static_assert(kShardCount > 1 && std::has_single_bit(kShardCount));

 public:
  using Node = lc5::Node<P>;
  using BackupValue = typename P::BackupValue;
  using SelectResult = lc5::SelectResult<P>;

  struct EvictScanResult {
    size_t erased_count = 0;
    std::vector<std::pair<NodeKey, Node>> nodes_to_store;
  };

  size_t Size() const { return size_.load(std::memory_order_relaxed); }
  bool ContainsNode(NodeKey key) const;
  uint32_t GetNodeVisits(NodeKey key) const;
  std::optional<Node> SnapshotNode(NodeKey key) const;
  void Clear();

  // Inserts a new node initialized from `eval` (counting `eval.leaf` as its
  // first visit) if absent; returns true if inserted, false if already present.
  bool InsertNode(NodeKey key, const NodeEval& eval, uint16_t epoch = 0);

  // Inserts `node` (e.g. restored from the store, with in_flight reset to 0) if
  // absent; returns true if inserted, false if already present.
  bool InsertNode(NodeKey key, Node node, uint16_t epoch = 0);

  // Refreshes the node's epoch to `epoch` (bumping version if changed) when
  // present.
  void TouchNode(NodeKey key, uint16_t epoch);

  // Selects and reserves an edge (in_flight += 1), or reports why the node
  // cannot be selected from (missing, terminal, proven if `stop_at_proven`, or
  // diverged from `incoming_edge_stats`).
  SelectResult SelectAndReserveEdge(
      NodeKey key, const typename P::Params& params, bool stop_at_proven,
      uint16_t epoch = 0,
      const std::optional<typename P::EdgeStats>& incoming_edge_stats =
          std::nullopt,
      uint64_t remaining_playouts = std::numeric_limits<uint64_t>::max());

  // Releases `move` (in_flight -= 1) and selects and reserves an edge
  // (in_flight += 1); returns the selected move.
  Move ReselectAndReserveEdge(
      NodeKey key, Move move, const typename P::Params& params,
      uint64_t remaining_playouts = std::numeric_limits<uint64_t>::max());

  // Updates a leaf node (no outgoing edge reservation); returns the backup
  // value for the parent, or nullopt if the node is absent.
  std::optional<BackupValue> BackupLeaf(NodeKey key, BackupValue backup);

  // Releases `move` (in_flight -= 1), updates the node and `move`'s edge, and
  // returns the backup value for the parent.
  BackupValue BackupThroughEdge(NodeKey key, Move move, BackupValue backup);

  // Releases an edge reservation (in_flight -= 1) without committing a visit.
  void ReleaseEdge(NodeKey key, Move move);

  // Multivisit batch selection under a single shard lock: checks node state
  // (missing/terminal/proven/diverged) and delegates to P::PickEdgesForBatch
  // when available, or falls back to looping P::PickEdgeToVisit.
  BatchSelectResult<P> SelectEdgesForBatch(
      NodeKey key, const typename P::Params& params, bool is_stop_at_proven,
      uint16_t epoch,
      const std::optional<typename P::EdgeStats>& incoming_edge_stats,
      uint64_t remaining_playouts, int visits_to_distribute, int& max_limit_io,
      std::vector<BatchEdgePick<P>>& picks_out);

  // O(1) indexed in-flight and backup operations for BatchGatherer paths.
  void AddEdgeInFlight(NodeKey key, uint16_t edge_index, uint32_t delta);
  void ReleaseEdgeInFlight(NodeKey key, uint16_t edge_index, uint32_t delta);
  BackupValue BackupThroughEdgeByIndex(NodeKey key, uint16_t edge_index,
                                       BackupValue backup);

  // Selects up to `max` unreserved nodes (in_flight == 0, key != keep) from
  // rolling shard windows (`fraction` of each), evicting oldest epoch first and
  // then fewest visits. Victims are erased in place when
  // `!collect_for_store || visits <= 1`, else copied into `nodes_to_store`.
  EvictScanResult EvictNodes(size_t max, double fraction,
                             uint16_t current_epoch, NodeKey keep,
                             bool collect_for_store);

  // Sweeps shards globally for up to `max` unreserved nodes (key != keep) with
  // epoch age >= `min_age`. Erases in place or copies into `nodes_to_store`
  // under the same rule as EvictNodes. Stops scanning promptly between shards
  // (and within large shards) if `is_stopping` becomes true.
  EvictScanResult EvictStaleNodes(size_t max, uint16_t current_epoch,
                                  uint16_t min_age, NodeKey keep,
                                  bool collect_for_store,
                                  const std::atomic<bool>& is_stopping);

  // Erases the node if still at `version` with no reservations (in_flight ==
  // 0); returns true if erased.
  bool EraseNode(NodeKey key, uint32_t version);

  // Erases the node if it is a draw-by-rule terminal stub with no reservations
  // (in_flight == 0); returns true if erased.
  bool EraseDrawByRuleNode(NodeKey key);

 private:
  using Tried = TriedEdge<P>;
  using Map = absl::flat_hash_map<NodeKey, Node>;

  struct Shard {
    mutable absl::Mutex mutex;
    Map nodes ABSL_GUARDED_BY(mutex);
    uint32_t version ABSL_GUARDED_BY(mutex) = 0;
  };

  // Generic fallback for policies that only implement P::PickEdgeToVisit (no
  // closed-form PickEdgesForBatch): synthesizes multivisit picks by calling
  // P::PickEdgeToVisit in a loop while capping unvisited edges at
  // in_flight == 1.
  static void PickEdgesForBatchFallback(
      Node& node, const typename P::Params& params, int visits_to_distribute,
      int& max_limit_io, uint64_t remaining_playouts,
      std::vector<BatchEdgePick<P>>& picks_out) {
    picks_out.clear();
    if (visits_to_distribute <= 0 || node.edges.empty()) return;

    int remaining_visits_count = visits_to_distribute;
    while (remaining_visits_count > 0) {
      const size_t edge_index =
          P::PickEdgeToVisit(node, params, remaining_playouts);
      assert(edge_index < node.edges.size());
      const uint16_t picked_edge_index = static_cast<uint16_t>(edge_index);
      const auto existing_it = absl::c_find_if(
          picks_out, [picked_edge_index](const BatchEdgePick<P>& pick) {
            return pick.edge_index == picked_edge_index;
          });
      const bool is_unvisited =
          edge_index >= node.tried.size() ||
          node.tried[edge_index].stats.visits == 0;
      if (is_unvisited) {
        const bool is_in_flight = edge_index < node.tried.size() &&
                                  node.tried[edge_index].in_flight > 0;
        if (is_in_flight) {
          if (existing_it != picks_out.end()) {
            existing_it->visit_count += remaining_visits_count;
          } else {
            picks_out.push_back(BatchEdgePick<P>{
                .edge_index = picked_edge_index,
                .move = node.edges[edge_index].move,
                .visit_count = remaining_visits_count,
                .is_stop_picking = true,
                .is_visit_child = false,
                .incoming_edge_stats = std::nullopt,
            });
          }
          remaining_visits_count = 0;
          break;
        }
        if (edge_index >= node.tried.size()) {
          node.tried.resize(edge_index + 1);
        }
        const typename P::EdgeStats prior_stats = node.tried[edge_index].stats;
        ++node.tried[edge_index].in_flight;
        ++node.in_flight;
        picks_out.push_back(BatchEdgePick<P>{
            .edge_index = picked_edge_index,
            .move = node.edges[edge_index].move,
            .visit_count = 1,
            .is_stop_picking = true,
            .is_visit_child = true,
            .incoming_edge_stats = prior_stats,
        });
        --remaining_visits_count;
      } else {
        if (existing_it != picks_out.end()) {
          ++existing_it->visit_count;
        } else {
          std::optional<typename P::EdgeStats> prior_stats;
          if (node.tried[edge_index].in_flight == 0) {
            prior_stats = node.tried[edge_index].stats;
          }
          picks_out.push_back(BatchEdgePick<P>{
              .edge_index = picked_edge_index,
              .move = node.edges[edge_index].move,
              .visit_count = 1,
              .is_stop_picking = false,
              .is_visit_child = false,
              .incoming_edge_stats = prior_stats,
          });
        }
        ++node.tried[edge_index].in_flight;
        ++node.in_flight;
        --remaining_visits_count;
      }
    }

    max_limit_io = std::min(max_limit_io, visits_to_distribute);
    absl::c_sort(picks_out,
                 [](const BatchEdgePick<P>& a, const BatchEdgePick<P>& b) {
                   return a.visit_count > b.visit_count;
                 });
  }

  static constexpr size_t ShardIndex(NodeKey key) {
    return (key.hash * 11400714819323198485ull) >>
           (64 - std::countr_zero(kShardCount));
  }

  Shard& ShardFor(NodeKey key) { return shards_[ShardIndex(key)]; }
  const Shard& ShardFor(NodeKey key) const { return shards_[ShardIndex(key)]; }

  static void TouchNodeLocked(Shard& shard, Node& node, uint16_t epoch)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(shard.mutex) {
    if (node.epoch != epoch) {
      node.epoch = epoch;
      node.version = ++shard.version;
    }
  }

  // The index of the edge with `move`, or edges.size() if not found.
  static size_t GetEdgeIndex(const Node& node, Move move) {
    return absl::c_find_if(
               node.edges,
               [move](const LegalEdge& edge) { return edge.move == move; }) -
           node.edges.begin();
  }

  // Reserves the edge at `index` (in_flight += 1) and returns its move.
  static Move ReserveEdgeLocked(Shard& shard, Node& node, size_t index)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(shard.mutex) {
    if (index >= node.tried.size()) node.tried.resize(index + 1);
    Tried& tried = node.tried[index];
    assert(tried.in_flight < std::numeric_limits<uint32_t>::max());
    ++tried.in_flight;
    ++node.in_flight;
    node.version = ++shard.version;
    return node.edges[index].move;
  }

  // Releases one reservation of the edge at `index` (in_flight -= 1).
  static void ReleaseEdgeLocked(Shard& shard, Node& node, size_t index)
      ABSL_EXCLUSIVE_LOCKS_REQUIRED(shard.mutex) {
    assert(index < node.tried.size());
    assert(node.tried[index].in_flight > 0);
    assert(node.in_flight > 0);
    --node.tried[index].in_flight;
    --node.in_flight;
    node.version = ++shard.version;
  }

  // Walks shards round-robin under evict_mutex_ until `max` victims are
  // selected, all shards are visited, or `is_stopping` becomes true, erasing or
  // collecting each victim.
  template <typename PickFn>
  EvictScanResult EvictFromShards(
      size_t max, bool collect_for_store, PickFn&& pick_in_shard,
      const std::atomic<bool>* is_stopping = nullptr);

  static constexpr size_t kEvictWindow = 4096;
  struct EvictCursor {
    size_t shard = 0;
    std::array<std::optional<NodeKey>, kShardCount> next_keys{};
  };

  std::array<Shard, kShardCount> shards_;
  std::atomic<size_t> size_{0};
  absl::Mutex evict_mutex_;
  EvictCursor evict_cursor_ ABSL_GUARDED_BY(evict_mutex_);
};

template <typename P>
bool GameGraph<P>::ContainsNode(NodeKey key) const {
  const auto& shard = ShardFor(key);
  absl::MutexLock lock(shard.mutex);
  return shard.nodes.contains(key);
}

template <typename P>
uint32_t GameGraph<P>::GetNodeVisits(NodeKey key) const {
  const auto& shard = ShardFor(key);
  absl::MutexLock lock(shard.mutex);
  const Node* node = FindOrNull(shard.nodes, key);
  return node ? node->stats.visits : 0;
}

template <typename P>
std::optional<Node<P>> GameGraph<P>::SnapshotNode(NodeKey key) const {
  const auto& shard = ShardFor(key);
  absl::MutexLock lock(shard.mutex);
  const Node* node = FindOrNull(shard.nodes, key);
  if (!node) return std::nullopt;
  return *node;
}

template <typename P>
void GameGraph<P>::Clear() {
  for (auto& shard : shards_) {
    absl::MutexLock lock(shard.mutex);
    // Subtract per shard to preserve concurrent insertions into shards that
    // have already been cleared.
    size_.fetch_sub(shard.nodes.size(), std::memory_order_relaxed);
    shard.nodes.clear();
  }
  absl::MutexLock lock(evict_mutex_);
  evict_cursor_ = {};
}

template <typename P>
bool GameGraph<P>::InsertNode(NodeKey key, const NodeEval& eval,
                              uint16_t epoch) {
  assert(eval.moves.size() == eval.priors.size());
  assert(eval.terminal == TerminalKind::kNonTerminal || eval.moves.empty());
  auto& shard = ShardFor(key);
  absl::MutexLock lock(shard.mutex);
  auto [it, inserted] = shard.nodes.try_emplace(key);
  if (!inserted) return false;
  size_.fetch_add(1, std::memory_order_relaxed);
  Node& node = it->second;
  node.version = ++shard.version;
  node.terminal = eval.terminal;
  node.epoch = epoch;
  node.edges.reserve(eval.moves.size());
  for (size_t i = 0; i < eval.moves.size(); ++i) {
    node.edges.push_back({.move = eval.moves[i], .prior = eval.priors[i]});
  }
  assert(absl::c_is_sorted(node.edges, PreferOnTie));
  P::InitNodeStats(node, eval);
  return true;
}

template <typename P>
bool GameGraph<P>::InsertNode(NodeKey key, Node restored, uint16_t epoch) {
  auto& shard = ShardFor(key);
  absl::MutexLock lock(shard.mutex);
  if (shard.nodes.contains(key)) return false;
  restored.version = ++shard.version;
  restored.in_flight = 0;
  restored.epoch = epoch;
  for (auto& tried : restored.tried) tried.in_flight = 0;
  shard.nodes.emplace(key, std::move(restored));
  size_.fetch_add(1, std::memory_order_relaxed);
  return true;
}

template <typename P>
void GameGraph<P>::TouchNode(NodeKey key, uint16_t epoch) {
  auto& shard = ShardFor(key);
  absl::MutexLock lock(shard.mutex);
  if (Node* node = FindOrNull(shard.nodes, key)) {
    TouchNodeLocked(shard, *node, epoch);
  }
}

template <typename P>
SelectResult<P> GameGraph<P>::SelectAndReserveEdge(
    NodeKey key, const typename P::Params& params, bool stop_at_proven,
    uint16_t epoch,
    const std::optional<typename P::EdgeStats>& incoming_edge_stats,
    uint64_t remaining_playouts) {
  auto& shard = ShardFor(key);
  absl::MutexLock lock(shard.mutex);
  Node* node = FindOrNull(shard.nodes, key);
  if (!node) return {.status = SelectResult::kNodeMissing};
  TouchNodeLocked(shard, *node, epoch);
  if (node->terminal != TerminalKind::kNonTerminal || node->edges.empty()) {
    return {.status = SelectResult::kNodeTerminal, .terminal = node->terminal};
  }
  if (stop_at_proven) {
    if (const auto value = P::GetProvenNodeValue(*node, params)) {
      return {.status = SelectResult::kNodeProven, .value = *value};
    }
  }
  if (incoming_edge_stats) {
    if (const auto diverged_backup =
            P::GetDivergentChildBackup(*node, *incoming_edge_stats, params)) {
      return {.status = SelectResult::kNodeDiverged,
              .diverged_backup = *diverged_backup};
    }
  }
  const size_t index = P::PickEdgeToVisit(*node, params, remaining_playouts);
  const Move move = ReserveEdgeLocked(shard, *node, index);
  return {.status = SelectResult::kEdgeSelected,
          .move = move,
          .edge_stats = node->tried[index].in_flight == 1
                            ? std::optional(node->tried[index].stats)
                            : std::nullopt};
}

template <typename P>
Move GameGraph<P>::ReselectAndReserveEdge(NodeKey key, Move move,
                                          const typename P::Params& params,
                                          uint64_t remaining_playouts) {
  auto& shard = ShardFor(key);
  absl::MutexLock lock(shard.mutex);
  Node& node = FindOrAssert(shard.nodes, key);
  ReleaseEdgeLocked(shard, node, GetEdgeIndex(node, move));
  return ReserveEdgeLocked(
      shard, node, P::PickEdgeToVisit(node, params, remaining_playouts));
}

template <typename P>
std::optional<typename P::BackupValue> GameGraph<P>::BackupLeaf(
    NodeKey key, BackupValue backup) {
  auto& shard = ShardFor(key);
  absl::MutexLock lock(shard.mutex);
  Node* node = FindOrNull(shard.nodes, key);
  if (!node) return std::nullopt;
  node->version = ++shard.version;
  return P::BackupLeaf(*node, backup);
}

template <typename P>
typename P::BackupValue GameGraph<P>::BackupThroughEdge(NodeKey key, Move move,
                                                        BackupValue backup) {
  auto& shard = ShardFor(key);
  absl::MutexLock lock(shard.mutex);
  Node& node = FindOrAssert(shard.nodes, key);
  const size_t index = GetEdgeIndex(node, move);
  ReleaseEdgeLocked(shard, node, index);
  return P::BackupThroughEdge(node, node.tried[index], backup);
}

template <typename P>
void GameGraph<P>::ReleaseEdge(NodeKey key, Move move) {
  auto& shard = ShardFor(key);
  absl::MutexLock lock(shard.mutex);
  Node& node = FindOrAssert(shard.nodes, key);
  ReleaseEdgeLocked(shard, node, GetEdgeIndex(node, move));
}

template <typename P>
BatchSelectResult<P> GameGraph<P>::SelectEdgesForBatch(
    NodeKey key, const typename P::Params& params, bool is_stop_at_proven,
    uint16_t epoch,
    const std::optional<typename P::EdgeStats>& incoming_edge_stats,
    uint64_t remaining_playouts, int visits_to_distribute, int& max_limit_io,
    std::vector<BatchEdgePick<P>>& picks_out) {
  auto& shard = ShardFor(key);
  absl::MutexLock lock(shard.mutex);
  Node* node = FindOrNull(shard.nodes, key);
  if (!node) return {.status = BatchSelectResult<P>::kNodeMissing};
  TouchNodeLocked(shard, *node, epoch);
  if (node->terminal != TerminalKind::kNonTerminal || node->edges.empty()) {
    return {.status = BatchSelectResult<P>::kNodeTerminal,
            .terminal = node->terminal};
  }
  if (is_stop_at_proven) {
    if (const auto value = P::GetProvenNodeValue(*node, params)) {
      return {.status = BatchSelectResult<P>::kNodeProven, .value = *value};
    }
  }
  if (incoming_edge_stats) {
    if (const auto diverged_backup =
            P::GetDivergentChildBackup(*node, *incoming_edge_stats, params)) {
      return {.status = BatchSelectResult<P>::kNodeDiverged,
              .diverged_backup = *diverged_backup};
    }
  }
  const uint32_t in_flight_before = node->in_flight;
  if constexpr (HasPickEdgesForBatch<P>) {
    P::PickEdgesForBatch(*node, params, visits_to_distribute, max_limit_io,
                         remaining_playouts, picks_out);
  } else {
    PickEdgesForBatchFallback(*node, params, visits_to_distribute, max_limit_io,
                              remaining_playouts, picks_out);
  }
  if (node->in_flight != in_flight_before) {
    node->version = ++shard.version;
  }
  return {.status = BatchSelectResult<P>::kEdgesPicked};
}

template <typename P>
void GameGraph<P>::AddEdgeInFlight(NodeKey key, uint16_t edge_index,
                                   uint32_t delta) {
  if (delta == 0) return;
  auto& shard = ShardFor(key);
  absl::MutexLock lock(shard.mutex);
  Node& node = FindOrAssert(shard.nodes, key);
  assert(edge_index < node.tried.size());
  node.tried[edge_index].in_flight += delta;
  node.in_flight += delta;
  node.version = ++shard.version;
}

template <typename P>
void GameGraph<P>::ReleaseEdgeInFlight(NodeKey key, uint16_t edge_index,
                                       uint32_t delta) {
  if (delta == 0) return;
  auto& shard = ShardFor(key);
  absl::MutexLock lock(shard.mutex);
  Node& node = FindOrAssert(shard.nodes, key);
  assert(edge_index < node.tried.size());
  assert(node.tried[edge_index].in_flight >= delta);
  assert(node.in_flight >= delta);
  node.tried[edge_index].in_flight -= delta;
  node.in_flight -= delta;
  node.version = ++shard.version;
}

template <typename P>
typename P::BackupValue GameGraph<P>::BackupThroughEdgeByIndex(
    NodeKey key, uint16_t edge_index, BackupValue backup) {
  auto& shard = ShardFor(key);
  absl::MutexLock lock(shard.mutex);
  Node& node = FindOrAssert(shard.nodes, key);
  ReleaseEdgeLocked(shard, node, edge_index);
  return P::BackupThroughEdge(node, node.tried[edge_index], backup);
}

template <typename P>
template <typename PickFn>
typename GameGraph<P>::EvictScanResult GameGraph<P>::EvictFromShards(
    size_t max, bool collect_for_store, PickFn&& pick_in_shard,
    const std::atomic<bool>* is_stopping) {
  EvictScanResult result;
  absl::MutexLock evict_lock(evict_mutex_);
  size_t selected = 0;
  for (size_t scanned = 0; scanned < kShardCount && selected < max; ++scanned) {
    if (is_stopping && is_stopping->load(std::memory_order_relaxed)) break;
    const size_t shard_index = evict_cursor_.shard;
    evict_cursor_.shard = (shard_index + 1) % kShardCount;
    Shard& shard = shards_[shard_index];
    absl::MutexLock lock(shard.mutex);
    if (shard.nodes.empty()) continue;

    size_t shard_erased = 0;
    const auto evict_node = [&](typename Map::iterator it) {
      if (!collect_for_store || it->second.stats.visits <= 1) {
        shard.nodes.erase(it);
        ++shard_erased;
      } else {
        result.nodes_to_store.emplace_back(it->first, it->second);
      }
      ++selected;
    };
    pick_in_shard(shard.nodes, evict_cursor_.next_keys[shard_index],
                  max - selected, evict_node);
    if (shard_erased > 0) {
      size_.fetch_sub(shard_erased, std::memory_order_relaxed);
      result.erased_count += shard_erased;
    }
  }
  return result;
}

template <typename P>
typename GameGraph<P>::EvictScanResult GameGraph<P>::EvictNodes(
    size_t max, double fraction, uint16_t current_epoch, NodeKey keep,
    bool collect_for_store) {
  struct Candidate {
    uint16_t inv_age;  // ~age (older first).
    uint32_t visits;   // Fewest visits first.
    typename Map::iterator it;
  };
  std::vector<Candidate> candidates;
  candidates.reserve(kEvictWindow);

  return EvictFromShards(
      max, collect_for_store,
      [&](Map& nodes, std::optional<NodeKey>& next_key, size_t remaining,
          auto& evict_node) {
        auto it = next_key ? nodes.find(*next_key) : nodes.end();
        if (it == nodes.end()) it = nodes.begin();

        candidates.clear();
        size_t window = 0;
        while (window < kEvictWindow && it != nodes.end() &&
               (candidates.size() < remaining ||
                fraction * static_cast<double>(window) <
                    static_cast<double>(remaining))) {
          if (it->second.in_flight == 0 && it->first != keep) {
            const uint16_t age =
                static_cast<uint16_t>(current_epoch - it->second.epoch);
            candidates.push_back({.inv_age = static_cast<uint16_t>(~age),
                                  .visits = it->second.stats.visits,
                                  .it = it});
          }
          ++window;
          ++it;
        }
        next_key = it == nodes.end() ? std::nullopt
                                     : std::optional<NodeKey>(it->first);
        if (candidates.empty()) return;

        const size_t wanted = std::max<size_t>(
            1, static_cast<size_t>(fraction * static_cast<double>(window) +
                                   0.5));
        const size_t take = std::min({wanted, candidates.size(), remaining});
        if (take < candidates.size()) {
          absl::c_nth_element(candidates, candidates.begin() + take,
                              [](const Candidate& a, const Candidate& b) {
                                return a.inv_age != b.inv_age
                                           ? a.inv_age < b.inv_age
                                           : a.visits < b.visits;
                              });
        }
        for (size_t i = 0; i < take; ++i) evict_node(candidates[i].it);
      });
}

template <typename P>
typename GameGraph<P>::EvictScanResult GameGraph<P>::EvictStaleNodes(
    size_t max, uint16_t current_epoch, uint16_t min_age, NodeKey keep,
    bool collect_for_store, const std::atomic<bool>& is_stopping) {
  return EvictFromShards(
      max, collect_for_store,
      [&](Map& nodes, std::optional<NodeKey>& /*next_key*/, size_t remaining,
          auto& evict_node) {
        size_t scanned_in_shard = 0;
        for (auto it = nodes.begin(); it != nodes.end() && remaining > 0;) {
          if ((++scanned_in_shard & 0xff) == 0 &&
              is_stopping.load(std::memory_order_relaxed)) {
            break;
          }
          auto cur = it++;
          const uint16_t age =
              static_cast<uint16_t>(current_epoch - cur->second.epoch);
          if (cur->second.in_flight != 0 || cur->first == keep ||
              age < min_age) {
            continue;
          }
          evict_node(cur);
          --remaining;
        }
      },
      &is_stopping);
}

template <typename P>
bool GameGraph<P>::EraseNode(NodeKey key, uint32_t version) {
  auto& shard = ShardFor(key);
  absl::MutexLock lock(shard.mutex);
  const Node* node = FindOrNull(shard.nodes, key);
  if (!node || node->version != version || node->in_flight > 0) return false;
  shard.nodes.erase(key);
  size_.fetch_sub(1, std::memory_order_relaxed);
  return true;
}

template <typename P>
bool GameGraph<P>::EraseDrawByRuleNode(NodeKey key) {
  auto& shard = ShardFor(key);
  absl::MutexLock lock(shard.mutex);
  const Node* node = FindOrNull(shard.nodes, key);
  if (!node || !IsDrawByRule(node->terminal) || node->in_flight > 0) {
    return false;
  }
  assert(node->edges.empty());
  shard.nodes.erase(key);
  size_.fetch_sub(1, std::memory_order_relaxed);
  return true;
}

}  // namespace lczero::lc5

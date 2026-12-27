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

  size_t Size() const { return size_.load(std::memory_order_relaxed); }
  uint32_t GetNodeVisits(NodeKey key) const;
  std::optional<Node> SnapshotNode(NodeKey key) const;
  void Clear();

  // Inserts a new node initialized from `eval` (counting `eval.leaf` as its
  // first visit) if absent; returns true if inserted, false if already present.
  bool InsertNode(NodeKey key, const NodeEval& eval, uint16_t wave_clock = 0,
                  uint64_t reachability_fp = kWildcardReachabilityFp);

  // Refreshes the node's wave clock to `wave_clock` when present.
  void TouchNode(NodeKey key, uint16_t wave_clock);

  // Updates a leaf node (no outgoing edge reservation); returns the backup
  // value for the parent, or nullopt if the node is absent.
  std::optional<BackupValue> BackupLeaf(NodeKey key, BackupValue backup);

  // Multivisit batch selection under a single shard lock: checks node state
  // (missing/terminal/proven/diverged) and delegates to P::PickEdgesForBatch.
  BatchSelectResult<P> SelectEdgesForBatch(
      NodeKey key, const typename P::Params& params, bool is_stop_at_proven,
      uint16_t wave_clock,
      const std::optional<typename P::EdgeStats>& incoming_edge_stats,
      uint64_t remaining_playouts, int visits_to_distribute, int& max_limit_io,
      std::vector<BatchEdgePick<P>>& picks_out);

  // O(1) indexed in-flight and backup operations for BatchGatherer paths.
  void AddEdgeInFlight(NodeKey key, uint16_t edge_index, uint32_t delta);
  void ReleaseEdgeInFlight(NodeKey key, uint16_t edge_index, uint32_t delta);
  BackupValue BackupThroughEdgeByIndex(NodeKey key, uint16_t edge_index,
                                       BackupValue backup);

  // Erases up to `max` unreserved nodes (in_flight == 0, key != keep) from
  // rolling shard windows (`fraction` of each): provably unreachable nodes
  // first, then lowest-utility reachable nodes (1-visit leaves first,
  // wave-decayed visits, protecting proven nodes).
  size_t EvictNodes(size_t max, double fraction, uint16_t current_wave,
                    uint64_t root_fp, NodeKey keep);

  // Sweeps shards globally and erases up to `max` unreserved non-`keep` nodes
  // provably unreachable from `root_fp`, shrinking sparse shards. Stops
  // promptly if `is_stopping` becomes true.
  size_t EvictUnreachableNodes(size_t max, uint64_t root_fp, NodeKey keep,
                               const std::atomic<bool>& is_stopping);

  // Erases the node if it is a draw-by-rule terminal stub with no reservations
  // (in_flight == 0); returns true if erased.
  bool EraseDrawByRuleNode(NodeKey key);

 private:
  using Tried = TriedEdge<P>;
  using Map = absl::flat_hash_map<NodeKey, Node>;

  struct Shard {
    mutable absl::Mutex mutex;
    Map nodes ABSL_GUARDED_BY(mutex);
  };

  static constexpr size_t ShardIndex(NodeKey key) {
    return (key.hash * 11400714819323198485ull) >>
           (64 - std::countr_zero(kShardCount));
  }

  Shard& ShardFor(NodeKey key) { return shards_[ShardIndex(key)]; }
  const Shard& ShardFor(NodeKey key) const { return shards_[ShardIndex(key)]; }

  static void TouchNodeLocked(Node& node, uint16_t wave_clock) {
    if (node.wave_clock != wave_clock) node.wave_clock = wave_clock;
  }

  // Releases one reservation of the edge at `index` (in_flight -= 1).
  static void ReleaseEdgeLocked(Node& node, size_t index) {
    auto tried = node.tried();
    assert(index < tried.size());
    assert(tried[index].in_flight > 0);
    assert(node.in_flight > 0);
    --tried[index].in_flight;
    --node.in_flight;
  }

  // Compacts a shard hash table after erasures when it becomes very sparse,
  // clearing `next_key` because rehashing invalidates iteration order.
  static void CompactShardIfSparse(Map& nodes,
                                   std::optional<NodeKey>& next_key) {
    if (nodes.size() * 8 < nodes.bucket_count() && nodes.bucket_count() > 64) {
      nodes.rehash(0);
      next_key = std::nullopt;
    }
  }

  static constexpr size_t kEvictWindow = 4096;
  struct EvictCursor {
    size_t shard = 0;
    std::array<std::optional<NodeKey>, kShardCount> next_keys{};
    size_t unreachable_shard = 0;
    std::optional<NodeKey> unreachable_next_key{};
  };

  // Walks shards round-robin under evict_mutex_ until `max` victims are
  // erased, all shards are visited, or `is_stopping` becomes true.
  // `pick_in_shard` returns true if the shard cursor should advance to the
  // next shard.
  template <typename PickFn>
  size_t EvictFromShards(size_t max, size_t EvictCursor::*cursor_shard,
                         PickFn&& pick_in_shard,
                         const std::atomic<bool>* is_stopping = nullptr);

  std::array<Shard, kShardCount> shards_;
  std::atomic<size_t> size_{0};
  absl::Mutex evict_mutex_;
  EvictCursor evict_cursor_ ABSL_GUARDED_BY(evict_mutex_);
};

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
                              uint16_t wave_clock, uint64_t reachability_fp) {
  assert(eval.moves.size() == eval.priors.size());
  assert(eval.terminal == TerminalKind::kNonTerminal || eval.moves.empty());
  auto& shard = ShardFor(key);
  absl::MutexLock lock(shard.mutex);
  auto [it, inserted] = shard.nodes.try_emplace(key);
  if (!inserted) return false;
  size_.fetch_add(1, std::memory_order_relaxed);
  Node& node = it->second;
  node.terminal = eval.terminal;
  node.wave_clock = wave_clock;
  node.reachability_fp = reachability_fp;
  auto edges = node.AllocateEdges(eval.moves.size());
  for (size_t i = 0; i < edges.size(); ++i) {
    edges[i] = {.move = eval.moves[i], .prior = eval.priors[i]};
  }
  assert(absl::c_is_sorted(edges, PreferOnTie));
  P::InitNodeStats(node, eval);
  return true;
}

template <typename P>
void GameGraph<P>::TouchNode(NodeKey key, uint16_t wave_clock) {
  auto& shard = ShardFor(key);
  absl::MutexLock lock(shard.mutex);
  if (Node* node = FindOrNull(shard.nodes, key)) {
    TouchNodeLocked(*node, wave_clock);
  }
}

template <typename P>
std::optional<typename P::BackupValue> GameGraph<P>::BackupLeaf(
    NodeKey key, BackupValue backup) {
  auto& shard = ShardFor(key);
  absl::MutexLock lock(shard.mutex);
  Node* node = FindOrNull(shard.nodes, key);
  if (!node) return std::nullopt;
  return P::BackupLeaf(*node, backup);
}

template <typename P>
BatchSelectResult<P> GameGraph<P>::SelectEdgesForBatch(
    NodeKey key, const typename P::Params& params, bool is_stop_at_proven,
    uint16_t wave_clock,
    const std::optional<typename P::EdgeStats>& incoming_edge_stats,
    uint64_t remaining_playouts, int visits_to_distribute, int& max_limit_io,
    std::vector<BatchEdgePick<P>>& picks_out) {
  auto& shard = ShardFor(key);
  absl::MutexLock lock(shard.mutex);
  Node* node = FindOrNull(shard.nodes, key);
  if (!node) return {.status = BatchSelectResult<P>::kNodeMissing};
  TouchNodeLocked(*node, wave_clock);
  if (node->terminal != TerminalKind::kNonTerminal || node->edges().empty()) {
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
  P::PickEdgesForBatch(*node, params, visits_to_distribute, max_limit_io,
                       remaining_playouts, picks_out);
  return {.status = BatchSelectResult<P>::kEdgesPicked};
}

template <typename P>
void GameGraph<P>::AddEdgeInFlight(NodeKey key, uint16_t edge_index,
                                   uint32_t delta) {
  if (delta == 0) return;
  auto& shard = ShardFor(key);
  absl::MutexLock lock(shard.mutex);
  Node& node = FindOrAssert(shard.nodes, key);
  auto tried = node.tried();
  assert(edge_index < tried.size());
  tried[edge_index].in_flight += delta;
  node.in_flight += delta;
}

template <typename P>
void GameGraph<P>::ReleaseEdgeInFlight(NodeKey key, uint16_t edge_index,
                                       uint32_t delta) {
  if (delta == 0) return;
  auto& shard = ShardFor(key);
  absl::MutexLock lock(shard.mutex);
  Node& node = FindOrAssert(shard.nodes, key);
  auto tried = node.tried();
  assert(edge_index < tried.size());
  assert(tried[edge_index].in_flight >= delta);
  assert(node.in_flight >= delta);
  tried[edge_index].in_flight -= delta;
  node.in_flight -= delta;
}

template <typename P>
typename P::BackupValue GameGraph<P>::BackupThroughEdgeByIndex(
    NodeKey key, uint16_t edge_index, BackupValue backup) {
  auto& shard = ShardFor(key);
  absl::MutexLock lock(shard.mutex);
  Node& node = FindOrAssert(shard.nodes, key);
  ReleaseEdgeLocked(node, edge_index);
  return P::BackupThroughEdge(node, node.tried()[edge_index], backup);
}

template <typename P>
template <typename PickFn>
size_t GameGraph<P>::EvictFromShards(size_t max,
                                     size_t EvictCursor::*cursor_shard,
                                     PickFn&& pick_in_shard,
                                     const std::atomic<bool>* is_stopping) {
  size_t erased_count = 0;
  absl::MutexLock evict_lock(evict_mutex_);
  size_t& shard_cursor = evict_cursor_.*cursor_shard;
  for (size_t scanned = 0; scanned < kShardCount && erased_count < max;
       ++scanned) {
    if (is_stopping && is_stopping->load(std::memory_order_relaxed)) break;
    const size_t shard_index = shard_cursor;
    Shard& shard = shards_[shard_index];
    bool is_shard_finished = true;
    {
      absl::MutexLock lock(shard.mutex);
      if (!shard.nodes.empty()) {
        size_t shard_erased_count = 0;
        const auto evict_node = [&](typename Map::iterator it) {
          shard.nodes.erase(it);
          ++shard_erased_count;
        };
        is_shard_finished =
            pick_in_shard(shard.nodes, evict_cursor_, shard_index,
                          max - erased_count, evict_node);
        if (shard_erased_count > 0) {
          size_.fetch_sub(shard_erased_count, std::memory_order_relaxed);
          erased_count += shard_erased_count;
        }
      }
    }
    if (is_shard_finished) {
      shard_cursor = (shard_index + 1) % kShardCount;
    }
  }
  return erased_count;
}

template <typename P>
size_t GameGraph<P>::EvictNodes(size_t max, double fraction,
                                uint16_t current_wave, uint64_t root_fp,
                                NodeKey keep) {
  struct Candidate {
    bool is_proven;
    bool is_interior;
    uint32_t decayed_visits;
    uint16_t inv_wave_age;
    uint32_t visits;
    typename Map::iterator it;

    auto Rank() const {
      return std::tie(is_proven, is_interior, decayed_visits, inv_wave_age,
                      visits);
    }
  };
  std::vector<Candidate> candidates;
  candidates.reserve(kEvictWindow);

  return EvictFromShards(
      max, &EvictCursor::shard,
      [&](Map& nodes, EvictCursor& cursor, size_t shard_index,
          size_t remaining, auto& evict_node) {
        std::optional<NodeKey>& next_key = cursor.next_keys[shard_index];
        auto it = next_key ? nodes.find(*next_key) : nodes.end();
        if (it == nodes.end()) it = nodes.begin();

        candidates.clear();
        const size_t window_limit = std::min(kEvictWindow, nodes.size());
        size_t window = 0;
        size_t unreachable_erased_count = 0;
        // Wrap around `nodes.begin()` so resuming near `nodes.end()` still
        // fills up to `window_limit` distinct nodes instead of starving on a
        // tiny tail.
        while (window < window_limit &&
               unreachable_erased_count < remaining &&
               (unreachable_erased_count + candidates.size() < remaining ||
                fraction * static_cast<double>(window) <
                    static_cast<double>(remaining))) {
          if (it == nodes.end()) it = nodes.begin();
          auto cur = it++;
          ++window;
          const Node& node = cur->second;
          if (node.in_flight != 0 || cur->first == keep) continue;
          if (!MayReach(root_fp, node.reachability_fp)) {
            evict_node(cur);
            ++unreachable_erased_count;
            continue;
          }
          // Concurrent wave ticks can stamp freshly touched nodes ahead of the
          // `current_wave` snapshot; treat negative modular deltas as age 0.
          const int16_t wave_diff = static_cast<int16_t>(
              static_cast<uint16_t>(current_wave - node.wave_clock));
          const uint16_t wave_age =
              wave_diff < 0 ? uint16_t{0} : static_cast<uint16_t>(wave_diff);
          candidates.push_back({
              .is_proven = node.stats.bounds.Proven(),
              .is_interior = !node.tried().empty() || node.stats.visits > 1,
              .decayed_visits =
                  node.stats.visits >> std::min<uint32_t>(wave_age, 31u),
              .inv_wave_age = static_cast<uint16_t>(~wave_age),
              .visits = node.stats.visits,
              .it = cur,
          });
        }
        next_key = it == nodes.end() ? std::nullopt
                                     : std::optional<NodeKey>(it->first);
        const size_t wanted = std::max<size_t>(
            1,
            static_cast<size_t>(fraction * static_cast<double>(window) + 0.5));
        if (unreachable_erased_count < wanted &&
            unreachable_erased_count < remaining && !candidates.empty()) {
          const size_t take =
              std::min({wanted - unreachable_erased_count, candidates.size(),
                        remaining - unreachable_erased_count});
          if (take < candidates.size()) {
            absl::c_nth_element(candidates, candidates.begin() + take,
                                [](const Candidate& a, const Candidate& b) {
                                  return a.Rank() < b.Rank();
                                });
          }
          for (size_t i = 0; i < take; ++i) evict_node(candidates[i].it);
        }
        CompactShardIfSparse(nodes, next_key);
        return true;
      });
}

template <typename P>
size_t GameGraph<P>::EvictUnreachableNodes(
    size_t max, uint64_t root_fp, NodeKey keep,
    const std::atomic<bool>& is_stopping) {
  if (root_fp == kWildcardReachabilityFp) return 0;
  return EvictFromShards(
      max, &EvictCursor::unreachable_shard,
      [&](Map& nodes, EvictCursor& cursor, size_t /*shard_index*/,
          size_t remaining, auto& evict_node) {
        std::optional<NodeKey>& next_key = cursor.unreachable_next_key;
        auto it = next_key ? nodes.find(*next_key) : nodes.end();
        if (it == nodes.end()) it = nodes.begin();

        size_t scanned_count = 0;
        while (it != nodes.end() && remaining > 0) {
          if ((++scanned_count & 0xff) == 0 &&
              is_stopping.load(std::memory_order_relaxed)) {
            break;
          }
          auto cur = it++;
          if (cur->second.in_flight != 0 || cur->first == keep ||
              MayReach(root_fp, cur->second.reachability_fp)) {
            continue;
          }
          evict_node(cur);
          --remaining;
        }
        const bool is_shard_finished = (it == nodes.end());
        next_key = is_shard_finished ? std::nullopt
                                     : std::optional<NodeKey>(it->first);
        CompactShardIfSparse(nodes, next_key);
        return is_shard_finished;
      },
      &is_stopping);
}

template <typename P>
bool GameGraph<P>::EraseDrawByRuleNode(NodeKey key) {
  auto& shard = ShardFor(key);
  absl::MutexLock lock(shard.mutex);
  const Node* node = FindOrNull(shard.nodes, key);
  if (!node || !IsDrawByRule(node->terminal) || node->in_flight > 0) {
    return false;
  }
  assert(node->edges().empty());
  shard.nodes.erase(key);
  size_.fetch_sub(1, std::memory_order_relaxed);
  return true;
}

}  // namespace lczero::lc5

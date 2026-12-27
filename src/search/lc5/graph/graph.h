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
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

#include "search/lc5/graph/key.h"
#include "search/lc5/graph/node.h"
#include "utils/map_util.h"

namespace lczero::lc5 {

// How a multivisit batch-gather pick reserves and descends along an edge.
enum class BatchPickKind : uint8_t {
  kDescend,         // Visited edge: reserve `visit_count`, descend with all.
  kVisitUnvisited,  // Unvisited edge, first claim: reserve 1, cap max_limit=1.
  kCollision,       // Unvisited edge already in flight: reserve 0, collision.
};

// One edge chosen during a multivisit batch-gather pass at a node.
template <typename P>
struct BatchEdgePick {
  uint16_t edge_index = 0;
  Move move{};
  int visit_count = 0;
  BatchPickKind kind = BatchPickKind::kDescend;
  // Edge stats prior to this reservation, populated by
  // `GameGraph::SelectEdgesForBatch` when this edge had `in_flight == 0`
  // before being reserved (enables DAG divergence refresh).
  std::optional<typename P::EdgeStats> incoming_edge_stats{};

  uint32_t ReservedVisitsCount() const {
    switch (kind) {
      case BatchPickKind::kDescend:
        return static_cast<uint32_t>(visit_count);
      case BatchPickKind::kVisitUnvisited:
        return 1;
      case BatchPickKind::kCollision:
        return 0;
    }
    return 0;
  }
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

// Contract required of a policy `P` used with `GameGraph<P>`.
// `Node<P>`, `TriedEdge<P>`, `BatchEdgePick<P>`, and `BatchSelectResult<P>`
// remain unconstrained so CRTP policy bases (e.g. `PuctPolicy<Self>`) can name
// them while `Self` is incomplete.
template <typename P>
concept GraphPolicy =
    std::default_initializable<typename P::Params> &&
    std::semiregular<typename P::NodeStats> &&
    std::semiregular<typename P::EdgeStats> &&
    std::default_initializable<typename P::BackupValue> &&
    std::movable<typename P::BackupValue> &&
    requires(
        const Node<P>& const_node, Node<P>& node, TriedEdge<P>& edge,
        const typename P::NodeStats& node_stats,
        const typename P::EdgeStats& edge_stats,
        const typename P::Params& params, const typename P::BackupValue& backup,
        const NodeEval& eval, int visits_to_distribute, int& max_limit_io,
        uint64_t remaining_playouts, std::vector<BatchEdgePick<P>>& picks_out) {
      { P::MakeNodeStats(eval) } -> std::same_as<typename P::NodeStats>;
      { P::GetNodeVisits(node_stats) } -> std::same_as<uint32_t>;
      { P::IsEvictionProtected(node_stats) } -> std::same_as<bool>;
      { P::BackupLeaf(node, backup) } -> std::same_as<typename P::BackupValue>;
      {
        P::BackupThroughEdge(node, edge, backup)
      } -> std::same_as<typename P::BackupValue>;
      {
        P::GetProvenNodeValue(const_node, params)
      } -> std::same_as<std::optional<VisitValue>>;
      {
        P::GetDivergentChildBackup(const_node, edge_stats, params)
      } -> std::same_as<std::optional<typename P::BackupValue>>;
      {
        P::PickEdgesForBatch(const_node, params, visits_to_distribute,
                             max_limit_io, remaining_playouts, picks_out)
      } -> std::same_as<void>;
    };

// Sharded map from NodeKey to materialized node search state and outgoing
// edges. Edges do not point to children; callers derive child keys from their
// own history. `GameGraph` owns node storage, `tried_` growth, and `in_flight`
// reservations; policy `P` owns node/edge statistics, pure read-only edge
// selection, and backup math.
template <GraphPolicy P>
class GameGraph {
  static constexpr size_t kShardCount = 1024;
  static_assert(kShardCount > 1 && std::has_single_bit(kShardCount));

 public:
  using Node = lc5::Node<P>;
  using BackupValue = typename P::BackupValue;

  size_t Size() const { return size_.load(std::memory_order_relaxed); }
  uint32_t GetNodeVisits(NodeKey key) const;

  // Invokes `fn(const Node&)` while holding the node's shard lock if `key` is
  // present. Returns `bool` (whether found) when `fn` returns `void`, or
  // `std::optional<R>` (by value; `std::nullopt` if absent) otherwise.
  //
  // `fn` must be fast, must not escape pointers or spans referencing the node,
  // and must not call back into this `GameGraph` (the shard mutex is
  // non-recursive).
  template <std::invocable<const Node&> Fn>
  auto ReadNode(NodeKey key, Fn&& fn) const {
    using R = std::remove_cvref_t<std::invoke_result_t<Fn, const Node&>>;
    const auto& shard = ShardFor(key);
    absl::MutexLock lock(shard.mutex);
    const Node* node = FindOrNull(shard.nodes, key);
    if constexpr (std::is_void_v<R>) {
      if (!node) return false;
      std::invoke(std::forward<Fn>(fn), *node);
      return true;
    } else {
      if (!node) return std::optional<R>{std::nullopt};
      return std::optional<R>{std::in_place,
                              std::invoke(std::forward<Fn>(fn), *node)};
    }
  }

  void Clear();

  // Inserts a new node initialized from `eval` (packing and sorting edges by
  // `PreferOnTie`, and counting `eval.leaf` as its first visit) if absent;
  // returns true if inserted, false if already present.
  bool InsertNode(NodeKey key, const NodeEval& eval, uint16_t wave_clock = 0,
                  uint64_t reachability_fp = kWildcardReachabilityFp);

  // Refreshes the node's wave clock to `wave_clock` when present.
  void TouchNode(NodeKey key, uint16_t wave_clock);

  // Updates a leaf node (no outgoing edge reservation); returns the backup
  // value for the parent, or nullopt if the node is absent.
  std::optional<BackupValue> BackupLeaf(NodeKey key, BackupValue backup);

  // Multivisit batch selection under a single shard lock: checks node state
  // (missing/terminal/proven/diverged), delegates read-only selection to
  // `P::PickEdgesForBatch`, and applies `tried_` growth and `in_flight`
  // reservations.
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
    if (node.wave_clock() != wave_clock) node.set_wave_clock(wave_clock);
  }

  // Grows `node.tried_` at most once, snapshots `incoming_edge_stats` for any
  // reserved edge that was idle (`in_flight == 0`), and applies reservations.
  static void ApplyBatchReservationsLocked(
      Node& node, std::vector<BatchEdgePick<P>>& picks) {
    std::optional<size_t> max_reserved_index;
    for (const auto& pick : picks) {
      assert(pick.edge_index < node.edges().size());
      assert(pick.move == node.edges()[pick.edge_index].move);
      assert(pick.visit_count > 0);
      if (pick.ReservedVisitsCount() > 0 &&
          (!max_reserved_index || pick.edge_index > *max_reserved_index)) {
        max_reserved_index = pick.edge_index;
      }
    }
    if (!max_reserved_index) return;
    node.GrowTried(*max_reserved_index + 1);
    const auto tried = node.tried();
    for (auto& pick : picks) {
      const uint32_t delta = pick.ReservedVisitsCount();
      if (delta == 0) continue;
      assert(!pick.incoming_edge_stats.has_value());
      if (pick.kind == BatchPickKind::kVisitUnvisited) {
        assert(tried[pick.edge_index].in_flight() == 0);
      }
      if (tried[pick.edge_index].in_flight() == 0) {
        pick.incoming_edge_stats = tried[pick.edge_index].stats;
      }
      node.ReserveEdge(pick.edge_index, delta);
    }
  }

  static constexpr size_t kEvictWindow = 4096;
  struct EvictCursor {
    size_t shard = 0;
    std::array<std::optional<NodeKey>, kShardCount> next_keys{};
    size_t unreachable_shard = 0;
    std::optional<NodeKey> unreachable_next_key{};
  };

  // Walks shards under evict_mutex_ until `max` victims are erased, all shards
  // are visited, or `is_stopping` becomes true. `pick_in_shard` scans from
  // `it` and returns the iterator where it stopped (or `nodes.end()`).
  template <typename PickFn>
  size_t EvictFromShards(size_t max, bool is_unreachable_sweep,
                         PickFn&& pick_in_shard,
                         const std::atomic<bool>* is_stopping = nullptr);

  std::array<Shard, kShardCount> shards_;
  std::atomic<size_t> size_{0};
  absl::Mutex evict_mutex_;
  EvictCursor evict_cursor_ ABSL_GUARDED_BY(evict_mutex_);
};

template <GraphPolicy P>
uint32_t GameGraph<P>::GetNodeVisits(NodeKey key) const {
  return ReadNode(key,
                  [](const Node& node) { return P::GetNodeVisits(node.stats); })
      .value_or(0);
}

template <GraphPolicy P>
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

template <GraphPolicy P>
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
  node.set_terminal(eval.terminal);
  node.set_wave_clock(wave_clock);
  node.set_reachability_fp(reachability_fp);
  auto edges = node.AllocateEdges(eval.moves.size());
  for (size_t i = 0; i < edges.size(); ++i) {
    edges[i] = {.move = eval.moves[i], .prior = eval.priors[i]};
  }
  absl::c_sort(edges, PreferOnTie);
  node.stats = P::MakeNodeStats(eval);
  return true;
}

template <GraphPolicy P>
void GameGraph<P>::TouchNode(NodeKey key, uint16_t wave_clock) {
  auto& shard = ShardFor(key);
  absl::MutexLock lock(shard.mutex);
  if (Node* node = FindOrNull(shard.nodes, key)) {
    TouchNodeLocked(*node, wave_clock);
  }
}

template <GraphPolicy P>
std::optional<typename P::BackupValue> GameGraph<P>::BackupLeaf(
    NodeKey key, BackupValue backup) {
  auto& shard = ShardFor(key);
  absl::MutexLock lock(shard.mutex);
  Node* node = FindOrNull(shard.nodes, key);
  if (!node) return std::nullopt;
  return P::BackupLeaf(*node, backup);
}

template <GraphPolicy P>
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
  if (node->terminal() != TerminalKind::kNonTerminal || node->edges().empty()) {
    return {.status = BatchSelectResult<P>::kNodeTerminal,
            .terminal = node->terminal()};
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
  P::PickEdgesForBatch(std::as_const(*node), params, visits_to_distribute,
                       max_limit_io, remaining_playouts, picks_out);
  ApplyBatchReservationsLocked(*node, picks_out);
  return {.status = BatchSelectResult<P>::kEdgesPicked};
}

template <GraphPolicy P>
void GameGraph<P>::AddEdgeInFlight(NodeKey key, uint16_t edge_index,
                                   uint32_t delta) {
  if (delta == 0) return;
  auto& shard = ShardFor(key);
  absl::MutexLock lock(shard.mutex);
  FindOrAssert(shard.nodes, key).ReserveEdge(edge_index, delta);
}

template <GraphPolicy P>
void GameGraph<P>::ReleaseEdgeInFlight(NodeKey key, uint16_t edge_index,
                                       uint32_t delta) {
  if (delta == 0) return;
  auto& shard = ShardFor(key);
  absl::MutexLock lock(shard.mutex);
  FindOrAssert(shard.nodes, key).ReleaseEdge(edge_index, delta);
}

template <GraphPolicy P>
typename P::BackupValue GameGraph<P>::BackupThroughEdgeByIndex(
    NodeKey key, uint16_t edge_index, BackupValue backup) {
  auto& shard = ShardFor(key);
  absl::MutexLock lock(shard.mutex);
  Node& node = FindOrAssert(shard.nodes, key);
  node.ReleaseEdge(edge_index, /*delta=*/1);
  return P::BackupThroughEdge(node, node.tried()[edge_index], backup);
}

template <GraphPolicy P>
template <typename PickFn>
size_t GameGraph<P>::EvictFromShards(size_t max, bool is_unreachable_sweep,
                                     PickFn&& pick_in_shard,
                                     const std::atomic<bool>* is_stopping) {
  size_t erased_count = 0;
  absl::MutexLock evict_lock(evict_mutex_);
  size_t& shard_cursor = is_unreachable_sweep ? evict_cursor_.unreachable_shard
                                              : evict_cursor_.shard;
  for (size_t scanned = 0; scanned < kShardCount && erased_count < max;
       ++scanned) {
    if (is_stopping && is_stopping->load(std::memory_order_relaxed)) break;
    const size_t shard_index = shard_cursor;
    Shard& shard = shards_[shard_index];
    bool is_shard_finished = true;
    {
      absl::MutexLock lock(shard.mutex);
      if (!shard.nodes.empty()) {
        std::optional<NodeKey>& next_key =
            is_unreachable_sweep ? evict_cursor_.unreachable_next_key
                                 : evict_cursor_.next_keys[shard_index];
        auto it = next_key ? shard.nodes.find(*next_key) : shard.nodes.end();
        if (it == shard.nodes.end()) it = shard.nodes.begin();

        size_t shard_erased_count = 0;
        const auto evict_node = [&](typename Map::iterator victim) {
          shard.nodes.erase(victim);
          ++shard_erased_count;
        };
        it = pick_in_shard(shard.nodes, it, max - erased_count, evict_node);
        const bool is_at_end = (it == shard.nodes.end());
        next_key =
            is_at_end ? std::nullopt : std::optional<NodeKey>(it->first);
        if (shard.nodes.size() * 8 < shard.nodes.bucket_count() &&
            shard.nodes.bucket_count() > 64) {
          shard.nodes.rehash(0);
          next_key = std::nullopt;
        }
        if (shard_erased_count > 0) {
          size_.fetch_sub(shard_erased_count, std::memory_order_relaxed);
          erased_count += shard_erased_count;
        }
        is_shard_finished = !is_unreachable_sweep || is_at_end;
      }
    }
    if (is_shard_finished) {
      shard_cursor = (shard_index + 1) % kShardCount;
    }
  }
  return erased_count;
}

template <GraphPolicy P>
size_t GameGraph<P>::EvictNodes(size_t max, double fraction,
                                uint16_t current_wave, uint64_t root_fp,
                                NodeKey keep) {
  struct Candidate {
    bool is_protected;
    bool is_interior;
    uint32_t decayed_visits;
    uint16_t inv_wave_age;
    uint32_t visits;
    typename Map::iterator it;

    auto Rank() const {
      return std::tie(is_protected, is_interior, decayed_visits, inv_wave_age,
                      visits);
    }
  };
  std::vector<Candidate> candidates;
  candidates.reserve(kEvictWindow);

  return EvictFromShards(
      max, /*is_unreachable_sweep=*/false,
      [&](Map& nodes, auto it, size_t remaining, auto& evict_node) {
        candidates.clear();
        const size_t initial_size = nodes.size();
        const size_t window_limit = std::min(kEvictWindow, initial_size);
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
          if (node.in_flight() != 0 || cur->first == keep) continue;
          if (!MayReach(root_fp, node.reachability_fp())) {
            evict_node(cur);
            ++unreachable_erased_count;
            continue;
          }
          // Concurrent wave ticks can stamp freshly touched nodes ahead of the
          // `current_wave` snapshot; treat negative modular deltas as age 0.
          const int16_t wave_diff = static_cast<int16_t>(
              static_cast<uint16_t>(current_wave - node.wave_clock()));
          const uint16_t wave_age =
              wave_diff < 0 ? uint16_t{0} : static_cast<uint16_t>(wave_diff);
          const uint32_t visits = P::GetNodeVisits(node.stats);
          candidates.push_back({
              .is_protected = P::IsEvictionProtected(node.stats),
              .is_interior = !node.tried().empty() || visits > 1,
              .decayed_visits = visits >> std::min<uint32_t>(wave_age, 31u),
              .inv_wave_age = static_cast<uint16_t>(~wave_age),
              .visits = visits,
              .it = cur,
          });
        }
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
        return window == initial_size ? nodes.end() : it;
      });
}

template <GraphPolicy P>
size_t GameGraph<P>::EvictUnreachableNodes(
    size_t max, uint64_t root_fp, NodeKey keep,
    const std::atomic<bool>& is_stopping) {
  if (root_fp == kWildcardReachabilityFp) return 0;
  return EvictFromShards(
      max, /*is_unreachable_sweep=*/true,
      [&](Map& nodes, auto it, size_t remaining, auto& evict_node) {
        size_t scanned_count = 0;
        while (it != nodes.end() && remaining > 0) {
          if ((++scanned_count & 0xff) == 0 &&
              is_stopping.load(std::memory_order_relaxed)) {
            break;
          }
          auto cur = it++;
          if (cur->second.in_flight() != 0 || cur->first == keep ||
              MayReach(root_fp, cur->second.reachability_fp())) {
            continue;
          }
          evict_node(cur);
          --remaining;
        }
        return it;
      },
      &is_stopping);
}

template <GraphPolicy P>
bool GameGraph<P>::EraseDrawByRuleNode(NodeKey key) {
  auto& shard = ShardFor(key);
  absl::MutexLock lock(shard.mutex);
  const auto it = shard.nodes.find(key);
  if (it == shard.nodes.end()) return false;
  const Node& node = it->second;
  if (!IsDrawByRule(node.terminal()) || node.in_flight() > 0) return false;
  assert(node.edges().empty());
  shard.nodes.erase(it);
  size_.fetch_sub(1, std::memory_order_relaxed);
  return true;
}

}  // namespace lczero::lc5

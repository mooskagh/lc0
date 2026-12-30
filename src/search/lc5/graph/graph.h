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

#include <array>
#include <atomic>
#include <bit>
#include <cassert>
#include <concepts>
#include <cstddef>
#include <cstdint>
#include <functional>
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

// Empty default types for policies that do not carry per-frame descent context
// or gatherer-local state (zero-sized via [[no_unique_address]]).
struct EmptyDescentContext {};
struct EmptyGathererState {};

template <typename P>
struct PolicyDescentContext {
  using type = EmptyDescentContext;
};
template <typename P>
  requires requires { typename P::DescentContext; }
struct PolicyDescentContext<P> {
  using type = typename P::DescentContext;
};
template <typename P>
using DescentContextT = typename PolicyDescentContext<P>::type;

template <typename P>
struct PolicyGathererState {
  using type = EmptyGathererState;
};
template <typename P>
  requires requires { typename P::GathererState; }
struct PolicyGathererState<P> {
  using type = typename P::GathererState;
};
template <typename P>
using GathererStateT = typename PolicyGathererState<P>::type;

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
  // Optional policy-defined context passed to the child frame on descent.
  [[no_unique_address]] DescentContextT<P> child_ctx{};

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
  enum class Status : uint8_t {
    kEdgesPicked,
    kNodeMissing,
    kNodeTerminal,
    kNodeProven,
    kNodeDiverged,
    kNodeShortCircuited,
  };
  static constexpr Status kEdgesPicked = Status::kEdgesPicked;
  static constexpr Status kNodeMissing = Status::kNodeMissing;
  static constexpr Status kNodeTerminal = Status::kNodeTerminal;
  static constexpr Status kNodeProven = Status::kNodeProven;
  static constexpr Status kNodeDiverged = Status::kNodeDiverged;
  static constexpr Status kNodeShortCircuited = Status::kNodeShortCircuited;

  Status status = kNodeMissing;
  // Parent-frame backup populated for `kNodeTerminal`, `kNodeProven`, and
  // `kNodeDiverged`.
  typename P::BackupValue backup{};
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
        const Node<P>& const_node, Node<P>& node,
        const typename P::EdgeStats& const_edge_stats,
        typename P::EdgeStats& edge_stats, const typename P::Params& params,
        const typename P::BackupValue& backup, const NodeEval& eval,
        const DescentContextT<P>& ctx, uint16_t edge_index,
        int visits_to_distribute, int& max_limit_io,
        uint64_t remaining_playouts, std::vector<BatchEdgePick<P>>& picks_out) {
      { P::MakeNodeStats(eval) } -> std::same_as<typename P::NodeStats>;
      { P::BackupTerminal(node) } -> std::same_as<typename P::BackupValue>;
      {
        P::TryBackupProven(node, params)
      } -> std::same_as<std::optional<typename P::BackupValue>>;
      {
        P::GetDivergentChildBackup(const_node, const_edge_stats, params)
      } -> std::same_as<std::optional<typename P::BackupValue>>;
      requires(
          requires {
            {
              P::PickEdgesForBatch(const_node, params, ctx,
                                   visits_to_distribute, max_limit_io,
                                   remaining_playouts, picks_out)
            } -> std::same_as<void>;
          } ||
          requires {
            {
              P::PickEdgesForBatch(const_node, params, visits_to_distribute,
                                   max_limit_io, remaining_playouts, picks_out)
            } -> std::same_as<void>;
          });
      requires(
          requires {
            {
              P::BackupThroughEdge(node, edge_index, backup, params)
            } -> std::same_as<typename P::BackupValue>;
          } ||
          requires {
            {
              P::BackupThroughEdge(node, edge_stats, backup)
            } -> std::same_as<typename P::BackupValue>;
          });
    };

// Sharded map from NodeKey to materialized node search state and outgoing
// edges. Edges do not point to children; callers derive child keys from their
// own history. `GameGraph` owns node storage, `tried_` growth, and `in_flight`
// reservations; policy `P` owns node/edge statistics, pure read-only edge
// selection, and backup math.
template <GraphPolicy P>
class GameGraph {
  static constexpr size_t kShardCount = 1024;
  static constexpr size_t kCacheLineSize = 64;
  static_assert(kShardCount > 1 && std::has_single_bit(kShardCount));

 public:
  using Node = lc5::Node<P>;
  using BackupValue = typename P::BackupValue;

  // Sum of shard node counts using relaxed loads: exact when idle,
  // approximate under concurrent mutations.
  size_t Size() const {
    size_t total_nodes_count = 0;
    for (const auto& shard : shards_) {
      total_nodes_count += shard.nodes_count.load(std::memory_order_relaxed);
    }
    return total_nodes_count;
  }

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

  // Drops the whole graph; called while idle (no concurrent mutations or active
  // reservations).
  void Clear();

  // Inserts a new node initialized from `eval` (initializing stats via
  // `P::MakeNodeStats` and packing/sorting edges by `PreferOnTie`) if absent;
  // returns true if inserted, false if already present.
  bool InsertNode(NodeKey key, const NodeEval& eval,
                  uint64_t reachability_fp = kWildcardReachabilityFp);

  // Multivisit batch selection under a single shard lock: resolves
  // missing/terminal/proven/diverged nodes (updating leaf stats in place for
  // terminal and proven nodes), or delegates read-only selection to
  // `P::PickEdgesForBatch` and applies `tried_` growth and `in_flight`
  // reservations.
  BatchSelectResult<P> SelectEdgesForBatch(
      NodeKey key, const typename P::Params& params, bool is_stop_at_proven,
      const std::optional<typename P::EdgeStats>& incoming_edge_stats,
      uint64_t remaining_playouts, int visits_to_distribute, int& max_limit_io,
      std::vector<BatchEdgePick<P>>& picks_out,
      const DescentContextT<P>& ctx = {});

  // O(1) indexed in-flight and backup operations along a gathered path.
  void AddEdgeInFlight(NodeKey key, uint16_t edge_index, uint32_t delta);
  void ReleaseEdgeInFlight(NodeKey key, uint16_t edge_index, uint32_t delta);
  BackupValue BackupThroughEdgeByIndex(NodeKey key, uint16_t edge_index,
                                       BackupValue backup,
                                       const typename P::Params& params = {});

  // Sweeps shards globally and erases unreserved non-`keep` nodes provably
  // unreachable from `root_fp`, shrinking sparse shards. Stops promptly if
  // `is_stopping` becomes true, returning `is_completed = false` when
  // interrupted before scanning all shards.
  EvictionResult EvictUnreachableNodes(NodeKey keep, uint64_t root_fp,
                                       const std::atomic<bool>& is_stopping);

  // Erases the node if it is a draw-by-rule terminal stub with no reservations
  // (in_flight == 0); returns true if erased.
  bool EraseDrawByRuleNode(NodeKey key);

 private:
  using Map = absl::flat_hash_map<NodeKey, Node>;

  struct alignas(kCacheLineSize) Shard {
    mutable absl::Mutex mutex;
    Map nodes ABSL_GUARDED_BY(mutex);
    // Mirrored under `mutex` so `Size()` can sum counts without locking shards
    // or contending on a shared global atomic.
    std::atomic<size_t> nodes_count{0};
  };

  static constexpr size_t ShardIndex(NodeKey key) {
    return (key.hash * 11400714819323198485ull) >>
           (64 - std::countr_zero(kShardCount));
  }

  Shard& ShardFor(NodeKey key) { return shards_[ShardIndex(key)]; }
  const Shard& ShardFor(NodeKey key) const { return shards_[ShardIndex(key)]; }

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

  std::array<Shard, kShardCount> shards_;
};

template <GraphPolicy P>
void GameGraph<P>::Clear() {
  for (auto& shard : shards_) {
    absl::MutexLock lock(shard.mutex);
    assert(absl::c_all_of(shard.nodes, [](const auto& entry) {
      return entry.second.in_flight() == 0;
    }));
    shard.nodes.clear();
    shard.nodes_count.store(0, std::memory_order_relaxed);
  }
}

template <GraphPolicy P>
bool GameGraph<P>::InsertNode(NodeKey key, const NodeEval& eval,
                              uint64_t reachability_fp) {
  Node node(eval, reachability_fp);
  auto& shard = ShardFor(key);
  absl::MutexLock lock(shard.mutex);
  if (!shard.nodes.try_emplace(key, std::move(node)).second) return false;
  shard.nodes_count.store(shard.nodes.size(), std::memory_order_relaxed);
  return true;
}

template <GraphPolicy P>
BatchSelectResult<P> GameGraph<P>::SelectEdgesForBatch(
    NodeKey key, const typename P::Params& params, bool is_stop_at_proven,
    const std::optional<typename P::EdgeStats>& incoming_edge_stats,
    uint64_t remaining_playouts, int visits_to_distribute, int& max_limit_io,
    std::vector<BatchEdgePick<P>>& picks_out, const DescentContextT<P>& ctx) {
  auto& shard = ShardFor(key);
  absl::MutexLock lock(shard.mutex);
  Node* node = FindOrNull(shard.nodes, key);
  if (!node) return {.status = BatchSelectResult<P>::kNodeMissing};
  if (node->terminal() != TerminalKind::kNonTerminal) {
    return {.status = BatchSelectResult<P>::kNodeTerminal,
            .backup = P::BackupTerminal(*node)};
  }
  if (is_stop_at_proven) {
    if (auto backup = P::TryBackupProven(*node, params)) {
      return {.status = BatchSelectResult<P>::kNodeProven,
              .backup = std::move(*backup)};
    }
  }
  if (incoming_edge_stats) {
    if (auto backup = P::GetDivergentChildBackup(
            std::as_const(*node), *incoming_edge_stats, params)) {
      return {.status = BatchSelectResult<P>::kNodeDiverged,
              .backup = std::move(*backup)};
    }
  }
  [[maybe_unused]] DescentContextT<P> effective_ctx = ctx;
  if constexpr (requires {
                  P::MakeRootContext(std::as_const(*node), params, ctx);
                }) {
    if (!is_stop_at_proven) {
      effective_ctx = P::MakeRootContext(std::as_const(*node), params, ctx);
    }
  }
  if constexpr (requires {
                  P::TryShortCircuit(*node, params, effective_ctx);
                }) {
    if (auto backup = P::TryShortCircuit(*node, params, effective_ctx)) {
      return {.status = BatchSelectResult<P>::kNodeShortCircuited,
              .backup = std::move(*backup)};
    }
  }
  if constexpr (requires {
                  P::PickEdgesForBatch(std::as_const(*node), params,
                                       effective_ctx, visits_to_distribute,
                                       max_limit_io, remaining_playouts,
                                       picks_out);
                }) {
    P::PickEdgesForBatch(std::as_const(*node), params, effective_ctx,
                         visits_to_distribute, max_limit_io, remaining_playouts,
                         picks_out);
  } else {
    P::PickEdgesForBatch(std::as_const(*node), params, visits_to_distribute,
                         max_limit_io, remaining_playouts, picks_out);
  }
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
    NodeKey key, uint16_t edge_index, BackupValue backup,
    const typename P::Params& params) {
  auto& shard = ShardFor(key);
  absl::MutexLock lock(shard.mutex);
  Node& node = FindOrAssert(shard.nodes, key);
  node.ReleaseEdge(edge_index, /*delta=*/1);
  if constexpr (requires {
                  P::BackupThroughEdge(node, edge_index, backup, params);
                }) {
    return P::BackupThroughEdge(node, edge_index, backup, params);
  } else {
    return P::BackupThroughEdge(node, node.tried_stats(edge_index), backup);
  }
}

template <GraphPolicy P>
EvictionResult GameGraph<P>::EvictUnreachableNodes(
    NodeKey keep, uint64_t root_fp, const std::atomic<bool>& is_stopping) {
  if (root_fp == kWildcardReachabilityFp) {
    return {.evicted_count = 0, .is_completed = true};
  }
  size_t erased_count = 0;
  for (auto& shard : shards_) {
    if (is_stopping.load(std::memory_order_acquire)) {
      return {.evicted_count = erased_count, .is_completed = false};
    }
    absl::MutexLock lock(shard.mutex);
    if (shard.nodes.empty()) {
      if (shard.nodes.bucket_count() > 64) {
        shard.nodes.rehash(0);
      }
      continue;
    }

    size_t shard_erased_count = 0;
    size_t scanned_count = 0;
    bool is_interrupted = false;
    for (auto it = shard.nodes.begin(); it != shard.nodes.end();) {
      if ((++scanned_count & 0xff) == 0 &&
          is_stopping.load(std::memory_order_acquire)) {
        is_interrupted = true;
        break;
      }
      auto cur = it++;
      if (cur->second.in_flight() != 0 || cur->first == keep ||
          MayReach(root_fp, cur->second.reachability_fp())) {
        continue;
      }
      shard.nodes.erase(cur);
      ++shard_erased_count;
    }
    if (shard_erased_count > 0) {
      shard.nodes_count.store(shard.nodes.size(), std::memory_order_relaxed);
      erased_count += shard_erased_count;
    }
    if (is_interrupted) {
      return {.evicted_count = erased_count, .is_completed = false};
    }
    if (shard.nodes.size() * 8 < shard.nodes.bucket_count() &&
        shard.nodes.bucket_count() > 64 &&
        !is_stopping.load(std::memory_order_acquire)) {
      shard.nodes.rehash(0);
    }
  }
  return {.evicted_count = erased_count, .is_completed = true};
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
  shard.nodes_count.store(shard.nodes.size(), std::memory_order_relaxed);
  return true;
}

}  // namespace lczero::lc5

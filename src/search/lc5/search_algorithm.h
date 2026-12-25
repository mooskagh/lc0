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

#include <absl/container/flat_hash_set.h>
#include <absl/types/span.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <optional>

#include "chess/callbacks.h"
#include "neural/backend.h"
#include "search/lc5/batch_gather.h"
#include "search/lc5/graph/key.h"
#include "search/lc5/graph/node_eval.h"
#include "search/lc5/metrics.h"
#include "search/lc5/store/node_store.h"
#include "search/lc5/visit.h"
#include "utils/optionsdict.h"

namespace lczero::lc5 {

// Summary of a node's search state (used for limits, info output, and early
// stopping).
struct NodeSummary {
  bool materialized = false;
  uint64_t visits = 0;  // Node visits; 0 if the node is absent.
  size_t edges = 0;
  uint64_t best_edge_visits = 0;
  uint64_t second_edge_visits = 0;
  Move best_move{};
  // The node's result is proven (and StickyEndgames is enabled).
  bool decided = false;
};

// The search-algorithm side of a visit: everything that reads or writes node
// and edge statistics, and owns the graph. SearchSession owns visits,
// materializations, batching, store threads, and evaluators. Implementations
// must be thread-safe; each call locks at most one graph shard at a time.
class SearchAlgorithm {
 public:
  virtual ~SearchAlgorithm() = default;

  // Applies policy options and backend attributes; called while idle.
  virtual void Configure(const OptionsDict& options,
                         const BackendAttributes& backend) = 0;
  // Drops the whole graph; called while idle.
  virtual void Clear() = 0;

  // Advances `visit` until it completes (backed up and unreserved) or pauses at
  // a missing `tip_node_key`. If `reselect_at_parent`, reselects at its parent.
  enum class RunResult { kCompleted, kNeedsMaterialization };
  virtual RunResult RunVisit(Visit& visit, Metrics& metrics,
                             bool reselect_at_parent) = 0;
  // Backs up `value` from `visit.tip_node_key` to root after InsertNode,
  // releasing all edge reservations.
  virtual void BackupVisit(const Visit& visit, const VisitValue& value,
                           Metrics& metrics, TerminalKind terminal) = 0;
  // Releases all edge reservations on `visit.path` without committing a visit.
  virtual void CancelVisit(const Visit& visit) = 0;

  // Gathers up to `config.target_batch_size` unmaterialized leaves into
  // `batch_out` using multivisit DFS with ancestor collision upsizing, inline
  // out-of-order completions, and batch-scoped collision cancellation before
  // returning. `scratch_history` is reused across calls via Trim().
  virtual void GatherBatch(const VisitOrigin& root,
                           const BatchGatherConfig& config, Backend* backend,
                           PositionHistory& scratch_history,
                           absl::flat_hash_set<NodeKey>& in_flight_keys,
                           GatheredBatch& batch_out, Metrics& metrics) = 0;
  // Backs up `value` along `path` after InsertNode (O(1) per ply via
  // edge_index), releasing all edge reservations. When
  // `first_two_fold_step_index` is set, real values back up below that ply and
  // a path-local repetition draw is substituted above it (unless proven under
  // StickyEndgames).
  virtual void BackupPath(
      absl::Span<const PathStep> path, const VisitValue& value,
      Metrics& metrics, TerminalKind terminal,
      std::optional<size_t> first_two_fold_step_index = std::nullopt,
      int two_fold_cycle_plies = 0) = 0;
  // Releases all edge reservations on `path` (O(1) per ply via edge_index)
  // without committing a visit.
  virtual void CancelPath(absl::Span<const PathStep> path) = 0;

  // Fills score, WDL, and PV in `info`.
  virtual void FillThinkingInfo(const VisitOrigin& root,
                                ThinkingInfo& info) const = 0;
  virtual NodeSummary GetNodeSummary(NodeKey key) const = 0;

  // Sets the estimated remaining playouts for per-edge root smart pruning.
  // Passing nullopt disables root edge pruning (e.g. infinite/ponder search).
  virtual void SetRemainingPlayouts(
      std::optional<uint64_t> remaining_playouts) = 0;

  // Graph node lifecycle and cold-tier serialization.
  virtual size_t GetGraphSize() const = 0;
  virtual bool ContainsNode(NodeKey key) const = 0;
  // Drops `root` if it is an unexpanded draw-by-rule stub; called while idle.
  virtual void PrepareRoot(NodeKey root) = 0;
  // Inserts a node from `eval` (counting `eval.leaf` as its first visit).
  // Returns false if already present.
  virtual bool InsertNode(NodeKey key, const NodeEval& eval) = 0;
  // Restores a node serialized by Evict; returns false if already present or
  // rejected (e.g. a draw-by-rule stub when `is_root`).
  virtual bool RestoreNode(NodeKey key, absl::Span<const uint8_t> record,
                           bool is_root) = 0;
  // Evicts up to `max` unreserved nodes (never `keep`), persisting multi-visit
  // nodes to `store` if non-null. `metrics` may be null. Returns count evicted.
  virtual size_t Evict(NodeStore* store, size_t max, NodeKey keep,
                       Metrics* metrics) = 0;
  // Like Evict, but only evicts stale nodes while keeping live-node recall
  // under `keep` >= `min_recall`. Stops scanning promptly if `is_stopping`
  // becomes true.
  virtual size_t EvictStale(NodeStore* store, size_t max, NodeKey keep,
                            float min_recall, Metrics* metrics,
                            const std::atomic<bool>& is_stopping) = 0;
};

}  // namespace lczero::lc5

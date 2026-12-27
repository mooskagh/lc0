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
// and edge statistics, and owns the graph. SearchSession owns batching and
// evaluators. Implementations must be thread-safe; each call locks at most one
// graph shard at a time.
class SearchAlgorithm {
 public:
  virtual ~SearchAlgorithm() = default;

  // Applies policy options and backend attributes; called while idle.
  virtual void Configure(const OptionsDict& options,
                         const BackendAttributes& backend) = 0;
  // Drops the whole graph; called while idle.
  virtual void Clear() = 0;

  // Gathers up to `config.target_batch_size` unmaterialized non-terminal leaves
  // into `leaf_sink` using multivisit DFS with ancestor collision upsizing,
  // inline out-of-order completions, and batch-scoped collision cancellation
  // before returning. `scratch_history` is reused across calls via Trim().
  virtual BatchGatherStats GatherBatch(const VisitOrigin& root,
                                       const BatchGatherConfig& config,
                                       PositionHistory& scratch_history,
                                       LeafSink& leaf_sink,
                                       Metrics& metrics) = 0;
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

  // Graph node lifecycle and eviction.
  virtual size_t GetGraphSize() const = 0;
  // Drops `root` if it is an unexpanded draw-by-rule stub and advances the
  // search wave when the root changes; called while idle.
  virtual void PrepareRoot(NodeKey root) = 0;
  // Inserts a node from `eval` (counting `eval.leaf` as its first visit).
  // Returns false if already present.
  virtual bool InsertNode(
      NodeKey key, const NodeEval& eval,
      uint64_t reachability_fp = kWildcardReachabilityFp) = 0;
  // Evicts up to `max` unreserved nodes (never `keep`), dropping nodes
  // unreachable from `root_fp` first. `metrics` may be null.
  virtual size_t Evict(size_t max, NodeKey keep, uint64_t root_fp,
                       Metrics* metrics) = 0;
  // Globally sweeps unreserved non-`keep` nodes provably unreachable from
  // `root_fp` and compacts sparse shards. Stops promptly if `is_stopping`
  // becomes true.
  virtual size_t EvictUnreachable(size_t max, NodeKey keep, uint64_t root_fp,
                                  Metrics* metrics,
                                  const std::atomic<bool>& is_stopping) = 0;
};

// Installs `eval` at `key` (sorting non-terminal priors first) and backs up
// along `path`, or records a rejected publication and cancels `path` if `key`
// is already materialized. Returns true if the node was inserted and backed up.
inline bool PublishEvaluatedLeaf(
    SearchAlgorithm& algorithm, NodeKey key, NodeEval& eval,
    uint64_t reachability_fp, absl::Span<const PathStep> path,
    std::optional<size_t> first_two_fold_step_index, int two_fold_cycle_plies,
    Metrics& metrics) {
  if (!eval.moves.empty()) SortByPrior(eval);
  if (!algorithm.InsertNode(key, eval, reachability_fp)) {
    metrics.publications_rejected.fetch_add(1, std::memory_order_relaxed);
    algorithm.CancelPath(path);
    return false;
  }
  metrics.graph_nodes_created.fetch_add(1, std::memory_order_relaxed);
  RaiseHighWater(metrics.graph_size_high_water, algorithm.GetGraphSize());
  algorithm.BackupPath(path, eval.leaf, metrics, eval.terminal,
                       first_two_fold_step_index, two_fold_cycle_plies);
  return true;
}

}  // namespace lczero::lc5

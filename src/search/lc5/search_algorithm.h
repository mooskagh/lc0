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

#include <absl/container/inlined_vector.h>
#include <absl/types/span.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>

#include "chess/callbacks.h"
#include "chess/position.h"
#include "neural/backend.h"
#include "search/lc5/graph/key.h"
#include "search/lc5/graph/node_eval.h"
#include "search/lc5/metrics.h"
#include "search/lc5/time_manager.h"
#include "utils/optionsdict.h"

namespace lczero::lc5 {

struct PathStep {
  NodeKey key;
  Move move;                // Reserved outgoing edge from `key`.
  uint16_t edge_index = 0;  // Index of `move` in `node.edges`.
  // True when stepping from a merged parent (`rule50 < threshold`) into an
  // exact-keyed child (`rule50 >= threshold`).
  bool is_rule50_threshold_crossing = false;
};

// Where a search visit starts selecting.
struct VisitOrigin {
  NodeKey key;
  PositionHistory history;
};

// Summary of a node's search state (used for limits, info output, and early
// stopping).
struct NodeSummary {
  bool materialized = false;
  uint64_t visits = 0;  // Node visits; 0 if the node is absent.
  size_t edges = 0;
  uint64_t best_edge_visits = 0;
  uint64_t second_edge_visits = 0;
  Move best_move{};
  // Under StickyEndgames, the search can stop early: a proven win, all moves
  // proven losses, or a single non-losing move that is visited and above the
  // resign threshold (matching classic/dag_classic).
  bool decided = false;
  // Tried outgoing edges in the node's immutable legal-edge index order
  // (`0 .. tried.size() - 1`). Untried edges implicitly have 0 visits.
  absl::InlinedVector<RootEdgeSummary, 64> tried_edges{};
};

// Resolved per-batch budgets controlling a single BatchGatherer::GatherBatch
// pass.
struct BatchGatherConfig {
  size_t target_batch_size = 1;
  // Maximum inline out-of-order completions per batch (clamped to >= 1 so
  // terminal, proven, and cached subtrees cannot stall).
  size_t max_out_of_order_count = 1;
  // Remaining total visit budget (NN leaves + OOO completions) allowed for this
  // batch.
  uint64_t visit_budget_remaining = std::numeric_limits<uint64_t>::max();
  // Remaining playouts estimate (from time manager / node limit) used by root
  // edge pruning.
  uint64_t remaining_playouts = std::numeric_limits<uint64_t>::max();
  // Maximum collision visits allowed for this batch (resolved by caller from
  // Settings::CollisionScaling; clamped to >= 1).
  int max_collision_visits_count = 1;
};

// Summary counter returned by BatchGatherer::GatherBatch.
struct BatchGatherStats {
  size_t out_of_order_completed_count = 0;
};

// Unmaterialized non-terminal leaf handed from BatchGatherer::GatherBatch to
// LeafSink::SubmitLeaf. Views (`path`, `history`) are valid only for the
// duration of the SubmitLeaf call.
struct PendingLeaf {
  NodeKey key{};
  absl::Span<const PathStep> path{};
  const PositionHistory* history = nullptr;
  bool is_root = false;
  // Path depth (`path.size()`) of the first in-search two-fold repetition
  // encountered along `path`.
  std::optional<size_t> first_two_fold_step_index{};
  int two_fold_cycle_plies = 0;
};

enum class LeafSubmitResult : uint8_t {
  kQueued,    // Enqueued for async NN evaluation (now in flight).
  kCacheHit,  // Resolved immediately from cache (`eval` populated).
  kStopped,   // Caller is stopping; leaf was not enqueued.
};

// Session-owned boundary called by BatchGatherer::GatherBatch to coordinate
// early stopping, cross-batch in-flight keys, and leaf evaluation/batching
// without exposing Backend or EvalWorkerPool to SearchAlgorithm.
class LeafSink {
 public:
  virtual ~LeafSink() = default;

  // Checked between DFS rounds (e.g. session stopping, or eval workers idle
  // with leaves already queued).
  virtual bool ShouldStopGathering() const { return false; }

  // True if `key` already has an NN evaluation in flight in this or an
  // overlapping batch.
  virtual bool IsInFlight(NodeKey /*key*/) const { return false; }

  // Submits a non-terminal unmaterialized leaf (`eval.moves` populated).
  // - kQueued: sink took ownership of `eval` and enqueued the leaf.
  // - kCacheHit: sink populated `eval.leaf` and `eval.priors` immediately.
  // - kStopped: caller is stopping; leaf was not queued.
  virtual LeafSubmitResult SubmitLeaf(const PendingLeaf& leaf,
                                      NodeEval& eval) = 0;
};

// Reusable move-scoped batch gatherer created by
// SearchAlgorithm::CreateBatchGatherer for a fixed search root. Reuses internal
// DFS and history scratch across GatherBatch() calls. Must not outlive the
// creating SearchAlgorithm and is invalidated if SearchAlgorithm::Configure()
// changes HistoryKeyLength or Rule50KeyThreshold.
class BatchGatherer {
 public:
  virtual ~BatchGatherer() = default;

  // Gathers up to `config.target_batch_size` unmaterialized non-terminal leaves
  // into `leaf_sink` using multivisit DFS with ancestor collision upsizing,
  // inline out-of-order completions, and batch-scoped collision cancellation
  // before returning. Single-threaded, non-reentrant; if concurrent gatherers
  // share a `LeafSink`, that `LeafSink` must be thread-safe.
  virtual BatchGatherStats GatherBatch(const BatchGatherConfig& config,
                                       LeafSink& leaf_sink,
                                       Metrics& metrics) = 0;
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

  // Creates a reusable gatherer bound to `root`. Distinct gatherers on the same
  // SearchAlgorithm may run concurrently (sharing a thread-safe `LeafSink` or
  // using separate sinks). Existing gatherers are invalidated if `Configure()`
  // changes `HistoryKeyLength` or `Rule50KeyThreshold`.
  virtual std::unique_ptr<BatchGatherer> CreateBatchGatherer(
      const VisitOrigin& root) = 0;
  // Backs up `value` along `path` after InsertNode (O(1) per ply via
  // edge_index), releasing all edge reservations. When
  // `first_two_fold_step_index` is set, real values back up below that ply and
  // a path-local repetition draw is substituted above it (unless proven under
  // StickyEndgames).
  virtual void BackupPath(
      absl::Span<const PathStep> path, const VisitValue& value,
      LocalMetrics& metrics, TerminalKind terminal,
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
  // Drops `root` if it is an unexpanded draw-by-rule stub; called while idle.
  virtual void PrepareRoot(NodeKey root) = 0;
  // Inserts a node from `eval` (counting `eval.leaf` as its first visit).
  // Returns false if already present.
  virtual bool InsertNode(
      NodeKey key, const NodeEval& eval,
      uint64_t reachability_fp = kWildcardReachabilityFp) = 0;
  // Globally sweeps unreserved non-`keep` nodes provably unreachable from
  // `root_fp` and compacts sparse shards. Stops promptly if `is_stopping`
  // becomes true.
  virtual size_t EvictUnreachable(NodeKey keep, uint64_t root_fp,
                                  const std::atomic<bool>& is_stopping) = 0;
};

// Installs `eval` at `key` and backs up along `path`, or records a rejected
// publication and cancels `path` if `key` is already materialized. Returns true
// if the node was inserted and backed up.
inline bool PublishEvaluatedLeaf(
    SearchAlgorithm& algorithm, NodeKey key, const NodeEval& eval,
    uint64_t reachability_fp, absl::Span<const PathStep> path,
    std::optional<size_t> first_two_fold_step_index, int two_fold_cycle_plies,
    LocalMetrics& metrics) {
  if (!algorithm.InsertNode(key, eval, reachability_fp)) {
    ++metrics.publications_rejected_count;
    algorithm.CancelPath(path);
    return false;
  }
  ++metrics.graph_nodes_created_count;
  algorithm.BackupPath(path, eval.leaf, metrics, eval.terminal,
                       first_two_fold_step_index, two_fold_cycle_plies);
  return true;
}

}  // namespace lczero::lc5

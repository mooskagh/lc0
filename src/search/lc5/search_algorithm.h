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

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <span>

#include "chess/callbacks.h"
#include "chess/position.h"
#include "neural/backend.h"
#include "search/lc5/graph/key.h"
#include "search/lc5/graph/node_eval.h"
#include "search/lc5/metrics.h"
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
  struct Edge {
    uint32_t visits = 0;
    // Expected win-loss in [-1, 1] (higher is better for side to move).
    float wl = 0.0f;
    float d = 0.0f;  // Draw probability in [0, 1].
    // Implicit-minimax win-loss in [-1, 1] (valid when `has_mm_wl` is true).
    float mm_wl = 0.0f;
    bool has_mm_wl = false;
  };

  bool materialized = false;
  uint64_t visits = 0;  // Node visits; 0 if the node is absent.
  size_t edges = 0;
  uint64_t best_edge_visits = 0;
  uint64_t second_edge_visits = 0;
  // Minimum additional playouts any non-best move needs to overtake the best
  // move (in visits when unweighted, or in weight / max(1, cap) under
  // uncertainty weighting). Used by smart-pruning early stop.
  uint64_t min_playouts_to_overtake_best = 0;
  Move best_move{};
  // The node's result is proven (and StickyEndgames is enabled).
  bool decided = false;
  // Tried outgoing edges in the node's immutable legal-edge index order
  // (`0 .. tried.size() - 1`). Untried edges implicitly have 0 visits.
  absl::InlinedVector<Edge, 64> tried_edges{};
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

// In-search two-fold repetition context along a selection path: when
// `first_step_index` is set, real values back up below that ply and a
// path-local repetition draw is substituted above it (unless proven under
// StickyEndgames).
struct TwoFoldContext {
  std::optional<size_t> first_step_index{};
  int cycle_plies = 0;
};

// Unmaterialized non-terminal leaf handed from BatchGatherer::GatherBatch to
// LeafSink::SubmitLeaf. Views (`path`, `history`) are valid only for the
// duration of the SubmitLeaf call.
struct PendingLeaf {
  NodeKey key{};
  std::span<const PathStep> path{};
  const PositionHistory* history = nullptr;
  bool is_root = false;
  TwoFoldContext two_fold{};
};

// Evaluated leaf metadata handed to SearchAlgorithm::PublishEvaluatedLeaf.
// `path` is empty when publishing an unparented root node.
struct EvaluatedLeaf {
  NodeKey key{};
  std::span<const PathStep> path{};
  uint64_t reachability_fp = kWildcardReachabilityFp;
  TwoFoldContext two_fold{};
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
  // Atomically installs `eval` at `leaf.key` (counting `eval.leaf` as its first
  // visit) and backs up along `leaf.path` (releasing all edge reservations), or
  // records a rejected publication and cancels `leaf.path` if `leaf.key` is
  // already materialized. Returns true if the node was inserted and backed up.
  virtual bool PublishEvaluatedLeaf(const EvaluatedLeaf& leaf,
                                    const NodeEval& eval,
                                    LocalMetrics& metrics) = 0;
  // Releases all edge reservations on `path` (O(1) per ply via edge_index)
  // without committing a visit.
  virtual void CancelPath(std::span<const PathStep> path) = 0;

  // Fills score, WDL, and PV in `info`.
  virtual void FillThinkingInfo(const VisitOrigin& root,
                                ThinkingInfo& info) const = 0;
  virtual NodeSummary GetNodeSummary(NodeKey key) const = 0;

  // Graph node lifecycle and eviction.
  virtual size_t GetGraphSize() const = 0;
  // Drops `root` if it is an unexpanded draw-by-rule stub; called while idle.
  virtual void PrepareRoot(NodeKey root) = 0;
  // Globally sweeps unreserved non-`keep` nodes provably unreachable from
  // `root_fp` and compacts sparse shards. Stops promptly if `is_stopping`
  // becomes true; `is_completed` is true only if all shards finished.
  virtual EvictionResult EvictUnreachable(
      NodeKey keep, uint64_t root_fp, const std::atomic<bool>& is_stopping) = 0;
};

}  // namespace lczero::lc5

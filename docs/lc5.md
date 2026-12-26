# Lc5 search

Lc5 is an experimental search, started with `lc0 lc5`. PUCT, FPU, collision
scaling, and their defaults match `dag_classic`; what differs is the persistent
graph representation, cold-tier node store, and clean separation between search
policies, batch gathering, and evaluation. Code is in `src/search/lc5/`.

## Differences from classic

- **A graph, not a tree.** Nodes live in a sharded hash map keyed by the
  position (plus `HistoryKeyLength` preceding ones, default 0), so
  transpositions share a node.
- **Kept for the whole game.** The graph survives from move to move. On a new
  `position` the root is simply looked up again; nothing is promoted or pruned.
  It is cleared on `ucinewgame`, a different start position, or a backend
  change. By default `Lc5GraphNodeLimit` caps the graph at 10M nodes and
  `EvictionWorker` proactively trims stale or low-visit nodes (see "Eviction
  and node store").
- **Statistics on edges.** Each edge records its own visits and value. Under
  the default `puct-dag` policy, an edge caches the child's current value so
  every parent sees the shared node's full value; with `Lc5Policy=puct`, each
  parent's edge keeps its own running mean (see "Policies"). Every legal move
  keeps only its move and prior (stored as fp16, 4 bytes in all); statistics
  exist only for the edges that have been tried, which always form a prefix of
  the prior-sorted edges.
- **Double-buffered bundled batch gathering.** `SearchSession` gathers whole
  `MinibatchSize` batches via multivisit DFS (`PolicyAlgorithm::GatherBatch`)
  and hands each completed `GatheredBatch` directly to `EvalWorkerPool`,
  keeping up to `EvalThreads` GPU batches in flight simultaneously while
  cancelling all temporary gather-time collision virtual losses before
  evaluation.

## Following one batch

Code: `session/search_session.cc`, `session/eval_worker_pool.cc`,
`policies/policy_algorithm.h`, `policies/puct.h`.

1. **Multivisit batch gathering (`GatherBatch`).** Starting from the root with a
   single reusable `PositionHistory` (trimmed back to root length between
   branches, zero heap allocations per visit), `GatherBatch` distributes visits
   down the graph via DFS up to `MinibatchSize` NN leaves, `MaxOutOfOrderEvalsFactor`
   out-of-order completions, remaining visit budget, or the collision budget
   `CalculateCollisionsLeft(min(root_visits, remaining_playouts))`:
   - At each visited node, `GameGraph::SelectEdgesForBatch` delegates to
     `P::PickEdgesForBatch` when provided (the closed-form `estimated_visits_to_change_best`
     allocator for `PuctPolicy`), or falls back automatically to looping
     `P::PickEdgeToVisit` for simpler experimental policies.
   - `PuctPolicy::PickEdgesForBatch` uses **completed visits only** for
     `puct_mult` and FPU `visited_policy` (matching `dag_classic`), skips
     hopeless root moves via `remaining_playouts`, and caps every unvisited edge
     at `in_flight == 1` so unvisited leaves never spray sibling frontiers.
   - With `MovesLeft` (needs a network with a moves-left head), in nodes whose
     `|Q|` exceeds `MovesLeftThreshold` a tried edge's Q gets a small bonus for
     shortening a win or lengthening a loss, from the edge's M against the
     node's. With `StickyEndgames`, a proven edge scores its exact value and an
     unproven one's Q is kept within its bounds.
   - When an unvisited edge is already in flight (`in_flight > 0`) or a missing
     leaf is already in `in_flight_keys`, remaining visits convert into
     ancestor collisions upsized onto ancestor `in_flight`s (up to
     `min(max_limit, collisions_left)`) to divert subsequent gather rounds at
     the highest competitive ancestor.

2. **Reaching a leaf.** Descent ends in one of five ways:
   - The node is **terminal** (mate, stalemate, insufficient material, rule 50,
     threefold): backed up immediately out-of-order.
   - With `StickyEndgames`, the node is **proven** and is not the search root:
     backed up immediately out-of-order without descending.
   - A transposed child has **diverged** from the parent edge's cached stats or
     bounds (`PuctDag::GetDivergentChildBackup`): the parent edge is refreshed
     immediately out-of-order without an NN evaluation.
   - The position is an in-search **two-fold repetition** (at least 4 plies from
     the root): descent records `first_two_fold_step_index` and **continues
     descending** to a real leaf so the subtree below it still deepens (with
     divergence short-circuiting suppressed at the two-fold ply); during backup,
     real values propagate below that ply and a path-local draw is substituted
     above it without marking the graph node terminal.
   - The node **doesn't exist yet**: if a `NodeStore` is active, queued for
     store lookup; otherwise checked for terminals, added directly to the
     batch's `BackendComputation` (using an inline 8-position slice), and either
     backed up immediately on an NN cache hit (`FETCHED_IMMEDIATELY`) or queued
     for GPU evaluation.

3. **Collision cancellation and double-buffered evaluation.** Before returning
   `GatheredBatch` to `EvalWorkerPool`, an `absl::Cleanup` cancels every
   temporary gather-time collision from ancestor `in_flight` counts, leaving
   only real NN leaves holding `in_flight = 1` during evaluation. While GPU
   evaluators execute up to `EvalThreads` batches concurrently (`ComputeBlocking`),
   the gatherer finishes any completed batches (`InsertNode` + `BackupPath`) and
   gathers the next batch. If all evaluators are idle and at least one NN leaf
   is already gathered, `GatherBatch` exits early to avoid starving the GPU.

4. **Backup.** Along each leaf's O(1)-indexed `path` (`PathStep::edge_index`),
   `BackupIndexedPath` folds the value into each node and edge and releases the
   `in_flight` reservation. Node values are from the side to move at that node;
   edge values from the parent's side to move. Each node's update returns the
   value its parent receives (perspective flipped) and the node's win/draw/loss
   bounds. A terminal's bounds are exact, except for repetitions, which depend
   on the history before the node. Each edge keeps the tightened bounds its
   child sent, and a node proves its own bounds from its edges: a win if any
   edge wins (the shortest), a loss if all edges lose (the longest), and an
   untried edge is unknown. Bounds are always tracked; only `StickyEndgames`
   uses them.

If the search stops, any pending leaves are **cancelled** (`CancelPath`): their
edge reservations are released and nothing is added.

## Collision scaling and out-of-order cap

Collision budget per batch follows `dag_classic`'s power-law curve on
`effective_nodes = min(root_visits, remaining_playouts)`:

- `1` collision visit while `effective_nodes <= MaxCollisionVisitsScalingStart`
  (default `28`), ramping with exponent `MaxCollisionVisitsScalingPower`
  (default `1.25`) up to `MaxCollisionVisits` (default `80000`) at
  `MaxCollisionVisitsScalingEnd` (default `145000`; `0` disables scaling).
- Out-of-order completions (terminals, proven nodes, DAG refreshes, NN cache
  hits) are capped per batch at `MaxOutOfOrderEvalsFactor * MinibatchSize`
  (default `2.4`), and any round with an OOO completion reverts that round's
  temporary collisions so the next round sees the updated tree immediately.

## Threads

- **Gatherer** (1 thread inside `SearchSession`): runs the double-buffered
  gather/finish loop, keeping up to `EvalThreads` whole batches in flight
  (single-threaded synchronous when `Threads=1` and `EvalThreads=1`).
- **Evaluators** (`EvalThreads` in `EvalWorkerPool`): call `ComputeBlocking()`
  on each whole `GatheredBatch` and return it to the gatherer's completion
  queue. On GPU backends, `EvalThreads` defaults to `max(2, suggested)` unless
  explicitly forced to `1` (or `Threads=1`), giving full 2-stream H2D/compute/D2H
  overlap.
- **The controller** (1 thread per search): watches the clock, updates
  remaining playouts for root smart-pruning, prints `info`, triggers
  eviction, and handles stopping.
- **Eviction worker** (`EvictionWorker`): background thread for graph eviction
  and optional `NodeStore` writes/restores.

## Eviction and node store

With `Lc5GraphNodeLimit` > 0 (default `10,000,000`), `EvictionWorker` keeps the
graph near the limit and proactively trims stale nodes from earlier search
epochs (`Lc5EvictionMinRecall`, default `0.9999`) while idle:

- **Eviction.** Picks unreserved (`in_flight == 0`) non-root nodes from rolling
  shard windows, evicting oldest epochs first and then fewest visits. When
  `Lc5NodeStore=memory` is enabled, multi-visit nodes (`visits > 1`) are
  serialized (`policies/node_serialization.h`) and written to the store in two
  phases (snapshot under shard lock, write to store, then erase only if the
  node's `version` is unchanged).
- **Restore.** When `Lc5NodeStore` is active, missing leaves are looked up in
  the store before terminal detection / NN evaluation; on a hit, the node is
  restored directly into the graph (`RestoreNode`) with `in_flight = 0` and
  counted as a restore rather than an NN evaluation.

## Time management

Under a clock, `TimeManager` estimates remaining moves from the current ply
with classic's log-logistic curve (`midpoint = 51.5`, `steepness = 7.0`),
divides the unbanked clock plus future increments over that horizon, adds the
empty-graph first-move/book-ply bonus on the first search of a game, and adds
back any time saved from earlier moves (clamped to usable clock minus
`MoveOverheadMs`). `movetime` minus `MoveOverheadMs` is used, as in classic;
`infinite` and `ponder` have no deadline.

**Early stop.** Classic-style smart pruning, checked every 10 ms against the
session's visit rate since the first completed visit (`SmartPruningFactor`,
1.33, after a warm-up of `min(200 ms, budget / 5)`), for clock budgets only.
The controller also updates `remaining_playouts` so root selection skips moves
that can no longer catch the best move. A root with a single legal move, or
with `StickyEndgames` a proven root, also stops the search (checked every 10 ms,
also under `go nodes` and `movetime`, but not in `infinite` or `ponder`).
Whatever stops a clock-budget search, the rest of its budget goes to the next
move; a search without a clock budget (ponder, infinite, movetime) passes the
saved time on untouched.

## Stopping and output

On a stop (deadline, node limit or UCI `stop`), the controller takes one
snapshot of the root and prints the final `info` and `bestmove` immediately.
It does not wait for in-flight work. After that, the gatherer cancels pending
leaves (`CancelPath`) and the session drains; any batch already sent to the GPU
finishes and drains cleanly before the graph is reused for the next search.

`abort` (e.g. a new `position` during search) suppresses `bestmove` if it
arrives before the move was printed.

Reading the `info` line:

- `nodes`/`nps`: visits completed in this search.
- `eps`: network evaluations, excluding cache hits.
- `depth` = `seldepth` = the longest path. Not comparable to classic.
- `score mate N`: with `StickyEndgames`, a root proven won (`N > 0`, moves to
  mate) or lost (`N < 0`). Then `bestmove` is the shortest proven win, and a
  proven losing move is played only if all moves lose (the longest one).
- `string lc5 ...`: debug counters (`cache`, `ooo`, `col`, `proven`, `twofold`,
  `batches`, `avg_batch`, `graph`, etc.).

## Code map

Four subdirectories: `graph/` is the node data model, `store/` is the graph's
cold tier, `session/` is the `SearchSession` / `EvalWorkerPool` machinery, and
`policies/` holds the search policies. `store/` sees only node keys and opaque
records; the graph does not include it. The root holds the engine, settings,
batch-gather types, eviction worker, time manager, and the `SearchAlgorithm`
seam between `session/` and `policies/`.

| File | What's there |
|---|---|
| `engine.h/.cc` | UCI glue: owns `SearchAlgorithm` (and its graph), `NodeStore`, `EvictionWorker`, starts a `SearchSession` per `go`, carries saved time. |
| `search_algorithm.h` | `SearchAlgorithm` interface: `GatherBatch`, `BackupPath`, `CancelPath`, `RunVisit`, eviction, reporting. |
| `batch_gather.h` | `BatchGatherConfig`, `GatheredLeaf`, `GatheredBatch`, `CalculateCollisionsLeft`, `CopyRecentPositions`. |
| `visit.h` | `PathStep` (with O(1) `edge_index`), `VisitOrigin`, `Visit`. |
| `settings.h/.cc` | Machinery options, collision scaling options, and automatic resolution. |
| `metrics.h/.cc` | Debug counters bumped by both `session/` and `policies/`. |
| `time_manager.h/.cc` | Per-move deadline, smart pruning's visit estimate, saved time. |
| `eviction_worker.h/.cc` | Background graph eviction and optional `NodeStore` persistence. |
| `session/search_session.h/.cc` | `SearchSession`: controller, early stop, `info`/`bestmove`, double-buffered gather/finish loop. |
| `session/eval_worker_pool.h/.cc` | `EvalWorkerPool`: runs whole `GatheredBatch`es concurrently across `EvalThreads`. |
| `session/messages.h` | `NodeEval` terminal/prior helpers shared by session and policies. |
| `session/work_queue.h` | Closable MPMC queue for batches. |
| `graph/graph.h` | `GameGraph<P>`: sharded node map, `BatchEdgePick<P>`, `SelectEdgesForBatch` (with generic `PickEdgeToVisit` fallback), O(1) indexed reservations/backup, rolling eviction. |
| `graph/key.h`, `graph/value.h`, `graph/prior.h` | Node keys; value stats, bounds, perspective flips; fp16 priors. |
| `graph/node.h`, `graph/node_eval.h` | Node, edge and tried-edge state; node evaluations and terminal kinds. |
| `store/node_store.h/.cc`, `store/memory_node_store.h/.cc` | Cold-tier `NodeStore` interface and in-RAM implementation. |
| `policies/node_serialization.h` | Trivially-copyable node serialization for `NodeStore`. |
| `policies/policy_algorithm.h` | `PolicyAlgorithm<P>` implements `SearchAlgorithm` on `GameGraph<P>`: multivisit `GatherBatch` DFS, collision upsizing/cancellation, backup, PV walk. |
| `policies/puct.h/.cc` | `PuctPolicy<Self>`: PUCT selection (`PickEdgeToVisit` and closed-form `PickEdgesForBatch`), PV edge, bounds, score/WDL, and PUCT options (`PuctParams`). |
| `policies/puct_averaging.cc` | `PuctAveraging` (`puct`): running-average edge/node backup. |
| `policies/puct_dag.cc` | `PuctDag` (`puct-dag`): edges cache the child's value with divergence short-circuiting; see "Policies". |
| `policies/registry.h/.cc` | `PolicyRegistry` and the `Lc5Policy` option. A policy registers itself with `REGISTER_LC5_POLICY(P, priority)`; highest priority (`puct-dag`) is default. |

## Options

| Option | Default | Meaning |
|---|---|---|
| `Threads` | auto | Controls sync (`1`) vs overlapped search (`0` or `>= 2`). |
| `EvalThreads` | auto | Concurrent backend evaluators (`max(2, suggested)` on GPU unless `Threads=1`). |
| `MinibatchSize` | backend | Target NN batch size (`0` uses backend `recommended_batch_size`). |
| `MaxCollisionVisits` | 80000 | Maximum collision visits per gathered batch. |
| `MaxCollisionVisitsScalingStart` | 28 | Tree size where collision visits start ramping up from 1. |
| `MaxCollisionVisitsScalingEnd` | 145000 | Tree size where collision visits reach `MaxCollisionVisits` (`0` disables scaling). |
| `MaxCollisionVisitsScalingPower` | 1.25 | Exponent of the collision scaling curve. |
| `MaxOutOfOrderEvalsFactor` | 2.4 | Max out-of-order completions per batch as a multiple of `MinibatchSize`. |
| `HistoryKeyLength` | 0 | Earlier positions included in node keys. |
| `MoveOverheadMs` | 200 | As classic. |
| `SmartPruningFactor` | 1.33 | Early stop aggressiveness; `0` disables. |
| `Lc5Policy` | `puct-dag` | Search policy: `puct-dag` or `puct` (see "Policies"). |
| `Lc5GraphNodeLimit` | 10000000 | Graph nodes kept in RAM (`0` keeps all nodes). |
| `Lc5EvictionMinRecall` | 0.9999 | Minimum live-node recall for idle proactive stale eviction (`1.0` disables). |
| `Lc5NodeStore` | `none` | Cold-tier node store (`none` or `memory`). |
| `MaxActiveVisits`, `ActiveVisitsRatio`, `MaxBatchDelayMs` | legacy | Retained for CLI/UCI compatibility. |

Options shared by `puct` and `puct-dag`:

| Option | Default | Meaning |
|---|---|---|
| `CPuct`, `CPuctBase`, `CPuctFactor` | 1.745, 38739, 3.894 | As classic. |
| `FpuStrategy`, `FpuValue` | `reduction`, 0.33 | As classic. |
| `MovesLeft` | `true` | Prefer shorter wins and longer losses in clearly decided nodes. Off without a moves-left head. |
| `MovesLeftMaxEffect`, `MovesLeftThreshold`, `MovesLeftSlope` | 0.0345, 0.8, 0.0027 | Largest bonus, node `|Q|` above which it applies, bonus per ply of M difference. |
| `MovesLeftConstantFactor`, `MovesLeftScaledFactor`, `MovesLeftQuadraticFactor` | 0, 1.6521, −0.6521 | Bonus scaling: `a + b*x + c*x^2`, `x` = edge `|Q|` above threshold, rescaled to `[0, 1]`. |
| `StickyEndgames` | `false` | Use proven wins, draws and losses in selection, bestmove, early stopping and mate scores. Repetition draws are not proven. |

## Policies

Both built-in policies inherit from `PuctPolicy<Self>`, which provides
closed-form `PickEdgesForBatch` for multivisit batch gathering. Experimental
policies that do not have a closed-form `visits_to_overtake` only need to
implement `PickEdgeToVisit` and `BackupLeaf`/`BackupThroughEdge`;
`GameGraph::SelectEdgesForBatch` automatically synthesizes batch picks via a
generic `PickEdgeToVisit` fallback loop while keeping unvisited `in_flight <= 1`.

- **`puct`.** An edge averages the values of the visits that went through it,
  and a node those of all visits to it. A transposed node pools its visits from
  all parents, but each parent's edge sees only its own share.
- **`puct-dag`.** An edge caches its child's current value from the last visit
  through it, and its visit count is its weight. A node's value is the
  visit-weighted mean of its own evaluation and its edges' cached values, and
  each update sends the node's current value up (not the leaf's). So a parent
  sees what the child learned through other parents too, from its next visit
  through that edge. When an incoming edge's cached stats or bounds have
  diverged from a higher-visit transposed child, `GetDivergentChildBackup`
  refreshes the parent edge out-of-order without an NN evaluation. Because
  repetition draws are path-dependent, `BackupThroughEdge` blends repetition
  backups (`is_repetition`) as a single weight-1 incremental visit instead of
  retroactively overwriting prior non-repeating visits on a shared edge.

With a short `HistoryKeyLength` more positions share a node, which matters most
for `puct-dag`. The key still includes the fifty-move counter, so the graph has
no cycles. A three-fold repetition found at a node is stored on it, so with
short keys another history reaching that node also sees the draw, whatever its
own repetitions (both policies).

## Not done yet

- Proving repetition draws, Syzygy, MultiPV, training data output, a
  memory-based limit (the limit counts nodes), an on-disk node store, and
  saving and reloading a graph.

`scripts/benchmark_lc5.py` is a speed benchmark harness.

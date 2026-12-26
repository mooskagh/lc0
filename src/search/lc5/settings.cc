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

#include "search/lc5/settings.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <thread>
#include <vector>

#include "search/lc5/graph/graph.h"
#include "utils/exception.h"

namespace lczero::lc5 {
namespace {

const OptionId kThreads{"threads", "Threads", "Lc5 visit worker threads."};
const OptionId kEvalThreads{"eval-threads", "EvalThreads",
                            "Lc5 concurrent backend evaluators."};
const OptionId kMinibatchSize{"minibatch-size", "MinibatchSize",
                              "Lc5 neural evaluation batch target."};
const OptionId kMaxActiveVisits{"max-active-visits", "MaxActiveVisits",
                                "Hard bound on live Lc5 logical visits."};
const OptionId kHistoryKeyLength{
    "history-key-length", "HistoryKeyLength",
    "History positions beyond current used in Lc5 keys; shorter keys merge "
    "more histories into the same graph node."};
const OptionId kMaxBatchDelay{"max-batch-delay-ms", "MaxBatchDelayMs",
                              "Maximum Lc5 partial-batch delay in ms."};
const OptionId kActiveVisitsRatio{
    "active-visits-ratio", "ActiveVisitsRatio",
    "Deprecated; retained for CLI compatibility. Collisions are governed by "
    "MaxCollisionVisits and MaxCollisionEvents."};
const OptionId kMaxCollisionVisits{
    "max-collision-visits", "MaxCollisionVisits",
    "Total allowed ancestor collision visits between completions."};
const OptionId kMaxCollisionEvents{
    "max-collision-events", "MaxCollisionEvents",
    "Allowed collision events between completions."};
const OptionId kMaxCollisionVisitsScalingStart{
    "max-collision-visits-scaling-start", "MaxCollisionVisitsScalingStart",
    "Tree size where max collision visits starts scaling up from 1."};
const OptionId kMaxCollisionVisitsScalingEnd{
    "max-collision-visits-scaling-end", "MaxCollisionVisitsScalingEnd",
    "Tree size where max collision visits reaches max. Set to 0 to disable "
    "scaling entirely."};
const OptionId kMaxCollisionVisitsScalingPower{
    "max-collision-visits-scaling-power", "MaxCollisionVisitsScalingPower",
    "Power to apply to the interpolation between 1 and max to make it curved."};
const OptionId kMaxOutOfOrderEvalsFactor{
    "max-out-of-order-evals-factor", "MaxOutOfOrderEvalsFactor",
    "Maximum out-of-order completions per batch as a multiple of "
    "MinibatchSize before flushing queued leaves and resetting collisions. "
    "0 disables the cap."};
const OptionId kGraphNodeLimit{
    "lc5-graph-node-limit", "Lc5GraphNodeLimit",
    "Lc5 graph nodes kept in RAM. Above it, stale and low-visit nodes are "
    "evicted (and optionally moved to a node store when Lc5NodeStore is set). "
    "0 keeps every node in the graph."};
const OptionId kEvictionMinRecall{
    "lc5-eviction-min-recall", "Lc5EvictionMinRecall",
    "Minimum live-node recall to maintain when proactively evicting stale "
    "nodes below Lc5GraphNodeLimit while idle. 1.0 disables proactive "
    "eviction."};
const OptionId kNodeStore{
    "lc5-node-store", "Lc5NodeStore",
    "Cold-tier node store for multi-visit nodes evicted from the Lc5 graph."};
const OptionId kMoveOverhead{"move-overhead", "MoveOverheadMs",
                             "Time reserved for communication overhead."};
const OptionId kSmartPruningFactor{
    "smart-pruning-factor", "SmartPruningFactor",
    "Stop early once the best root move cannot be overtaken by the remaining "
    "visits divided by this factor; the unused time is spent on the next "
    "move. 0 disables it."};

NodeStoreKind ParseNodeStoreKind(const std::string& value) {
  if (value == "memory") return NodeStoreKind::kMemory;
  return NodeStoreKind::kNone;
}

}  // namespace

void Settings::Populate(OptionsParser* options) {
  options->Add<IntOption>(kThreads, 0, 512) = 0;
  options->Add<IntOption>(kEvalThreads, 0, 128) = 0;
  // Backend maximum is only known when a run starts; Resolve validates it.
  options->Add<IntOption>(kMinibatchSize, 0, 1000000) = 0;
  options->Add<IntOption>(kMaxActiveVisits, 0, kMaxActiveVisitsLimit) = 0;
  options->Add<IntOption>(kHistoryKeyLength, 0, 7) = 0;
  options->Add<IntOption>(kMaxBatchDelay, 0, 100) = 20;
  options->Add<FloatOption>(kActiveVisitsRatio, 0.0f, 100.0f) = 0.001f;
  options->Add<IntOption>(kMaxCollisionVisits, 1, 100000000) = 80000;
  options->Add<IntOption>(kMaxCollisionEvents, 1, 65536) = 917;
  options->Add<IntOption>(kMaxCollisionVisitsScalingStart, 1, 100000) = 28;
  options->Add<IntOption>(kMaxCollisionVisitsScalingEnd, 0, 100000000) = 145000;
  options->Add<FloatOption>(kMaxCollisionVisitsScalingPower, 0.01f, 100.0f) =
      1.25f;
  options->Add<FloatOption>(kMaxOutOfOrderEvalsFactor, 0.0f, 100.0f) = 2.4f;
  options->Add<IntOption>(kGraphNodeLimit, 0, 2'000'000'000) = 10'000'000;
  options->Add<FloatOption>(kEvictionMinRecall, 0.5f, 1.0f) = 0.9999f;
  options->Add<ChoiceOption>(kNodeStore,
                             std::vector<std::string>{"none", "memory"}) =
      "none";
  options->Add<IntOption>(kMoveOverhead, 0, 100000000) = 200;
  options->Add<FloatOption>(kSmartPruningFactor, 0.0f, 10.0f) = 1.33f;
}

Settings::Settings(const OptionsDict& options)
    : configured_{.threads = options.Get<int>(kThreads),
                  .eval_threads = options.Get<int>(kEvalThreads),
                  .minibatch_size = options.Get<int>(kMinibatchSize),
                  .max_active_visits = options.Get<int>(kMaxActiveVisits),
                  .max_batch_delay_ms = options.Get<int>(kMaxBatchDelay),
                  .active_visits_ratio = options.Get<float>(kActiveVisitsRatio),
                  .max_collision_visits = options.Get<int>(kMaxCollisionVisits),
                  .max_collision_events = options.Get<int>(kMaxCollisionEvents),
                  .max_collision_visits_scaling_start =
                      options.Get<int>(kMaxCollisionVisitsScalingStart),
                  .max_collision_visits_scaling_end =
                      options.Get<int>(kMaxCollisionVisitsScalingEnd),
                  .max_collision_visits_scaling_power =
                      options.Get<float>(kMaxCollisionVisitsScalingPower),
                  .max_out_of_order_evals_factor =
                      options.Get<float>(kMaxOutOfOrderEvalsFactor),
                  .graph_node_limit =
                      static_cast<size_t>(options.Get<int>(kGraphNodeLimit)),
                  .eviction_min_recall = options.Get<float>(kEvictionMinRecall),
                  .node_store =
                      ParseNodeStoreKind(options.Get<std::string>(kNodeStore))},
      history_key_length_(options.Get<int>(kHistoryKeyLength)),
      time_management_{
          .move_overhead_ms = options.Get<int>(kMoveOverhead),
          .smart_pruning_factor = options.Get<float>(kSmartPruningFactor)} {}

Settings::Resolved Settings::Resolve(const BackendAttributes& backend) const {
  Resolved resolved = configured_;
  const int backend_max = std::max(1, backend.maximum_batch_size);
  if (resolved.minibatch_size > backend_max) {
    throw Exception("Lc5 MinibatchSize exceeds backend maximum batch size");
  }
  if (resolved.eval_threads == 0) {
    int default_eval_threads = backend.suggested_num_search_threads;
    if (!backend.runs_on_cpu && resolved.threads != 1) {
      // Overlap H2D/D2H/softmax on a second evaluator thread on GPU backends
      // even when single compute stream reports suggested_num_search_threads=1.
      default_eval_threads = std::max(2, default_eval_threads);
    }
    resolved.eval_threads = std::clamp(default_eval_threads, 1, 128);
  }
  if (resolved.minibatch_size == 0) {
    resolved.minibatch_size =
        std::clamp(backend.recommended_batch_size, 1, backend_max);
  }
  if (resolved.threads == 0 ||
      (!backend.runs_on_cpu && resolved.threads == 2)) {
    // On GPU backends, map both default (Threads=0) and classic's standard
    // GPU setting (Threads=2) to a single gatherer feeding eval_threads=2
    // concurrent streams (matching classic's MaxConcurrentSearchers=1 without
    // dual-gatherer collision racing). Explicit Threads=1 stays single-stream
    // sync, and Threads > 2 or CPU backends keep explicit worker counts.
    resolved.threads = backend.runs_on_cpu
                           ? std::max(1, backend.suggested_num_search_threads)
                           : 1;
  }
  if (resolved.max_active_visits == 0) {
    // Keep exactly `eval_threads` batches in flight (2x minibatch_size on GPU),
    // matching dag_classic's virtual-loss depth without queuing a stale 3rd
    // batch.
    resolved.max_active_visits =
        std::clamp(resolved.eval_threads * resolved.minibatch_size,
                   resolved.eval_threads, kMaxActiveVisitsLimit);
  }
  if (resolved.max_active_visits < resolved.eval_threads) {
    throw Exception(
        "Lc5 MaxActiveVisits must allow at least one visit per evaluator");
  }
  return resolved;
}

int CalculateCollisionsLeft(uint64_t tree_visits,
                            const Settings::Resolved& settings) {
  // Scaling end checked first (0 disables scaling and returns full budget).
  if (tree_visits >=
      static_cast<uint64_t>(settings.max_collision_visits_scaling_end)) {
    return settings.max_collision_visits;
  }
  if (tree_visits <=
      static_cast<uint64_t>(settings.max_collision_visits_scaling_start)) {
    return 1;
  }
  const float ratio = std::pow(
      static_cast<float>(tree_visits -
                         settings.max_collision_visits_scaling_start) /
          static_cast<float>(settings.max_collision_visits_scaling_end -
                             settings.max_collision_visits_scaling_start),
      settings.max_collision_visits_scaling_power);
  return static_cast<int>(std::round(
      1.0f + static_cast<float>(settings.max_collision_visits - 1) * ratio));
}

}  // namespace lczero::lc5

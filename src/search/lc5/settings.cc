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
#include <cstdint>

#include "utils/exception.h"

namespace lczero::lc5 {
namespace {

const OptionId kEvalThreads{"eval-threads", "EvalThreads",
                            "Lc5 concurrent backend evaluators."};
const OptionId kMinibatchSize{"minibatch-size", "MinibatchSize",
                              "Lc5 neural evaluation batch target."};
const OptionId kMinibatchSizeMin{
    "minibatch-size-min", "MinibatchSizeMin",
    "Minimum neural evaluation batch target at cold start when adaptive "
    "minibatch scaling is enabled."};
const OptionId kMinibatchRampVisits{
    "minibatch-ramp-visits", "MinibatchRampVisits",
    "Root visits at which adaptive minibatch size reaches full MinibatchSize. "
    "Set to 0 to disable adaptive minibatch scaling."};
const OptionId kIdlingMinimumWork{
    "idling-minimum-work", "IdlingMinimumWork",
    "Minimum queued leaves required before flushing a partial batch early when "
    "all evaluators are idle. Set to 0 to allow flushing after 1 leaf."};
const OptionId kHistoryKeyLength{
    "history-key-length", "HistoryKeyLength",
    "History positions beyond current used in Lc5 keys; shorter keys merge "
    "more histories into the same graph node."};
const OptionId kMaxCollisionVisits{
    "max-collision-visits", "MaxCollisionVisits",
    "Total allowed node collision visits per gathered batch."};
const OptionId kMaxCollisionVisitsScalingStart{
    "max-collision-visits-scaling-start", "MaxCollisionVisitsScalingStart",
    "Tree size where max collision visits starts scaling up from 1."};
const OptionId kMaxCollisionVisitsScalingEnd{
    "max-collision-visits-scaling-end", "MaxCollisionVisitsScalingEnd",
    "Tree size where max collision visits reaches MaxCollisionVisits. Set to 0 "
    "to disable scaling."};
const OptionId kMaxCollisionVisitsScalingPower{
    "max-collision-visits-scaling-power", "MaxCollisionVisitsScalingPower",
    "Power applied to the collision scaling interpolation curve."};
const OptionId kMaxOutOfOrderEvalsFactor{
    "max-out-of-order-evals-factor", "MaxOutOfOrderEvalsFactor",
    "Maximum out-of-order completions (terminals, proven nodes, and cache "
    "hits) per batch as a multiple of MinibatchSize (clamped to at least 1 so "
    "search cannot stall)."};
const OptionId kMoveOverhead{"move-overhead", "MoveOverheadMs",
                             "Time reserved for communication overhead."};
const OptionId kSmartPruningFactor{
    "smart-pruning-factor", "SmartPruningFactor",
    "Stop early once the best root move cannot be overtaken by the remaining "
    "visits divided by this factor. 0 disables it."};

}  // namespace

int Settings::CollisionScaling::MaxVisitsFor(uint64_t nodes_count) const {
  const int capped_max = std::max(1, max_visits);
  if (scaling_end <= 0 || nodes_count >= static_cast<uint64_t>(scaling_end)) {
    return capped_max;
  }
  const uint64_t start = static_cast<uint64_t>(std::max(0, scaling_start));
  if (nodes_count <= start || capped_max == 1) {
    return 1;
  }
  const float span =
      static_cast<float>(static_cast<uint64_t>(scaling_end) - start);
  const float ratio =
      std::pow(static_cast<float>(nodes_count - start) / span, scaling_power);
  return std::max(1, static_cast<int>(std::round(
                         1.0f + static_cast<float>(capped_max - 1) * ratio)));
}

int Settings::MinibatchScaling::TargetSizeFor(
    int max_batch_size, uint64_t root_visits_count) const {
  const int capped_max = std::max(1, max_batch_size);
  if (ramp_visits <= 0 ||
      root_visits_count >= static_cast<uint64_t>(ramp_visits)) {
    return capped_max;
  }
  const int capped_min = std::clamp(min_size, 1, capped_max);
  if (capped_min >= capped_max || root_visits_count == 0) {
    return capped_min;
  }
  const float ratio = std::sqrt(static_cast<float>(root_visits_count) /
                                static_cast<float>(ramp_visits));
  const int target =
      capped_min + static_cast<int>(std::round(
                       static_cast<float>(capped_max - capped_min) * ratio));
  return std::clamp(target, capped_min, capped_max);
}

void Settings::Populate(OptionsParser* options) {
  options->Add<IntOption>(kEvalThreads, 0, 128) = 0;
  // Backend maximum is only known when a run starts; Resolve validates it.
  options->Add<IntOption>(kMinibatchSize, 0, 1000000) = 0;
  options->Add<IntOption>(kMinibatchSizeMin, 1, 1000000) = 16;
  options->Add<IntOption>(kMinibatchRampVisits, 0, 100'000'000) = 2048;
  options->Add<IntOption>(kIdlingMinimumWork, 0, 1000000) = 16;
  options->Add<IntOption>(kHistoryKeyLength, 0, 7) = 0;
  options->Add<IntOption>(kMaxCollisionVisits, 1, 100'000'000) = 80'000;
  options->Add<IntOption>(kMaxCollisionVisitsScalingStart, 1, 100'000) = 28;
  options->Add<IntOption>(kMaxCollisionVisitsScalingEnd, 0, 100'000'000) =
      145'000;
  options->Add<FloatOption>(kMaxCollisionVisitsScalingPower, 0.01f, 100.0f) =
      1.25f;
  options->Add<FloatOption>(kMaxOutOfOrderEvalsFactor, 0.0f, 100.0f) = 2.4f;
  options->Add<IntOption>(kMoveOverhead, 0, 100000000) = 200;
  options->Add<FloatOption>(kSmartPruningFactor, 0.0f, 10.0f) = 1.33f;
}

Settings::Settings(const OptionsDict& options)
    : configured_{
          .eval_threads = options.Get<int>(kEvalThreads),
          .minibatch_size = options.Get<int>(kMinibatchSize),
          .minibatch_scaling =
              {.min_size = options.Get<int>(kMinibatchSizeMin),
               .ramp_visits = options.Get<int>(kMinibatchRampVisits)},
          .idling_minimum_work = options.Get<int>(kIdlingMinimumWork),
          .collision_scaling =
              {.max_visits = options.Get<int>(kMaxCollisionVisits),
               .scaling_start =
                   options.Get<int>(kMaxCollisionVisitsScalingStart),
               .scaling_end = options.Get<int>(kMaxCollisionVisitsScalingEnd),
               .scaling_power =
                   options.Get<float>(kMaxCollisionVisitsScalingPower)},
          .max_out_of_order_evals_factor =
              options.Get<float>(kMaxOutOfOrderEvalsFactor)},
      history_key_length_(options.Get<int>(kHistoryKeyLength)),
      move_overhead_ms_(options.Get<int>(kMoveOverhead)),
      smart_pruning_factor_(options.Get<float>(kSmartPruningFactor)) {}

Settings::Resolved Settings::Resolve(const BackendAttributes& backend) const {
  Resolved resolved = configured_;
  const int backend_max = std::max(1, backend.maximum_batch_size);
  if (resolved.minibatch_size > backend_max) {
    throw Exception("Lc5 MinibatchSize exceeds backend maximum batch size");
  }
  if (resolved.eval_threads == 0) {
    int default_eval_threads = backend.suggested_num_search_threads;
    if (!backend.runs_on_cpu) {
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
  return resolved;
}

}  // namespace lczero::lc5

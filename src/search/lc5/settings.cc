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
const OptionId kHistoryKeyLength{
    "history-key-length", "HistoryKeyLength",
    "History positions beyond current used in Lc5 keys; shorter keys merge "
    "more histories into the same graph node."};
const OptionId kRule50KeyThreshold{
    "rule50-key-threshold", "Rule50KeyThreshold",
    "Rule50 ply below which Lc5 graph keys ignore the rule50 counter so "
    "transpositions merge; 0 keys exact rule50 everywhere."};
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
const OptionId kTmVigilanceEnabled{
    "tm-vigilance-enabled", "TmVigilanceEnabled",
    "Enable tactical-vigilance time management extensions (minimax-disagreement "
    "watchdog, signed falling-eval, asymmetric conversion, and dead-draw "
    "banking)."};
const OptionId kTmMinimaxAlarmWeight{
    "tm-minimax-alarm-weight", "TmMinimaxAlarmWeight",
    "Log-multiplier weight for the root implicit-minimax disagreement alarm."};
const OptionId kTmFallingEvalWeight{
    "tm-falling-eval-weight", "TmFallingEvalWeight",
    "Log-multiplier weight for signed cross-move and in-move falling eval."};
const OptionId kTmDeadDrawDiscount{
    "tm-dead-draw-discount", "TmDeadDrawDiscount",
    "Log-multiplier discount applied on safe high-draw positions to bank clock."};
const OptionId kTmDecisiveWinQ{
    "tm-decisive-win-q", "TmDecisiveWinQ",
    "Positive WL threshold above which winning positions begin trimming time."};
const OptionId kAbortRoundOnOoo{
    "abort-round-on-ooo", "AbortRoundOnOoo",
    "Abort remaining sibling visits in the parent batch-pick round when a "
    "child stops out-of-order on a terminal, proven, or diverged node."};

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

void Settings::Populate(OptionsParser* options) {
  options->Add<IntOption>(kEvalThreads, 0, 128) = 0;
  // Backend maximum is only known when a run starts; Resolve validates it.
  options->Add<IntOption>(kMinibatchSize, 0, 1000000) = 0;
  options->Add<IntOption>(kHistoryKeyLength, 0, 7) = 0;
  options->Add<IntOption>(kRule50KeyThreshold, 0, 100) = 60;
  options->Add<IntOption>(kMaxCollisionVisits, 1, 100'000'000) = 80'000;
  options->Add<IntOption>(kMaxCollisionVisitsScalingStart, 1, 100'000) = 28;
  options->Add<IntOption>(kMaxCollisionVisitsScalingEnd, 0, 100'000'000) =
      145'000;
  options->Add<FloatOption>(kMaxCollisionVisitsScalingPower, 0.01f, 100.0f) =
      1.25f;
  options->Add<FloatOption>(kMaxOutOfOrderEvalsFactor, 0.0f, 100.0f) = 2.4f;
  options->Add<IntOption>(kMoveOverhead, 0, 100000000) = 200;
  options->Add<FloatOption>(kSmartPruningFactor, 0.0f, 10.0f) = 1.33f;
  options->Add<BoolOption>(kTmVigilanceEnabled) = true;
  options->Add<FloatOption>(kTmMinimaxAlarmWeight, 0.0f, 3.0f) = 0.50f;
  options->Add<FloatOption>(kTmFallingEvalWeight, 0.0f, 3.0f) = 0.60f;
  options->Add<FloatOption>(kTmDeadDrawDiscount, 0.0f, 2.0f) = 0.35f;
  options->Add<FloatOption>(kTmDecisiveWinQ, 0.30f, 1.0f) = 0.68f;
  options->Add<BoolOption>(kAbortRoundOnOoo) = true;
}

Settings::Settings(const OptionsDict& options)
    : configured_{
          .eval_threads = options.Get<int>(kEvalThreads),
          .minibatch_size = options.Get<int>(kMinibatchSize),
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
      rule50_key_threshold_(options.Get<int>(kRule50KeyThreshold)),
      move_overhead_ms_(options.Get<int>(kMoveOverhead)),
      smart_pruning_factor_(options.Get<float>(kSmartPruningFactor)),
      is_tm_vigilance_enabled_(options.Get<bool>(kTmVigilanceEnabled)),
      tm_minimax_alarm_weight_(options.Get<float>(kTmMinimaxAlarmWeight)),
      tm_falling_eval_weight_(options.Get<float>(kTmFallingEvalWeight)),
      tm_dead_draw_discount_(options.Get<float>(kTmDeadDrawDiscount)),
      tm_decisive_win_q_(options.Get<float>(kTmDecisiveWinQ)),
      is_abort_round_on_ooo_(options.Get<bool>(kAbortRoundOnOoo)) {}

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

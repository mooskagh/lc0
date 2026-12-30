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

#include "search/lc5/policies/puct.h"

#include <algorithm>
#include <cmath>
#include <string>
#include <vector>

#include "utils/fastmath.h"

namespace lczero::lc5 {
namespace {

const OptionId kCpuct{"cpuct", "CPuct", "Lc5 PUCT initial constant."};
const OptionId kCpuctBase{"cpuct-base", "CPuctBase", "Lc5 PUCT growth base."};
const OptionId kCpuctFactor{"cpuct-factor", "CPuctFactor",
                            "Lc5 PUCT growth multiplier."};
const OptionId kFpuStrategy{"fpu-strategy", "FpuStrategy",
                            "Lc5 first-play urgency strategy."};
const OptionId kFpuValue{"fpu-value", "FpuValue",
                         "Lc5 absolute FPU value or FPU reduction."};
const OptionId kMovesLeft{
    "moves-left", "MovesLeft",
    "Use the network's moves-left estimate to prefer shorter wins and longer "
    "losses in clearly decided positions. Needs a network with a moves-left "
    "head."};
const OptionId kMovesLeftMaxEffect{
    "moves-left-max-effect", "MovesLeftMaxEffect",
    "Largest moves-left bonus or penalty, in Q units, before Q scaling."};
const OptionId kMovesLeftThreshold{
    "moves-left-threshold", "MovesLeftThreshold",
    "Moves-left applies only in nodes whose |Q| is above this."};
const OptionId kMovesLeftSlope{
    "moves-left-slope", "MovesLeftSlope",
    "Moves-left bonus per ply of difference between the child's and the "
    "node's moves left."};
const OptionId kMovesLeftConstantFactor{
    "moves-left-constant-factor", "MovesLeftConstantFactor",
    "Constant term of the moves-left scaling by the edge's Q."};
const OptionId kMovesLeftScaledFactor{
    "moves-left-scaled-factor", "MovesLeftScaledFactor",
    "Linear term of the moves-left scaling by the edge's |Q| above the "
    "threshold."};
const OptionId kMovesLeftQuadraticFactor{
    "moves-left-quadratic-factor", "MovesLeftQuadraticFactor",
    "Quadratic term of the moves-left scaling by the edge's |Q| above the "
    "threshold."};

const OptionId kStickyEndgames{
    "sticky-endgames", "StickyEndgames",
    "Prove wins, draws and losses from terminal positions up the tree and use "
    "them in selection, the move choice, early stopping and mate scores. "
    "Repetition draws are not proven."};
const OptionId kPriorDampBeta{
    "prior-damp-beta", "PriorDampBeta",
    "Exponential prior damping strength for confirmed suboptimal edges whose "
    "Q trails the most-visited sibling by more than PriorDampMargin. Set to 0 "
    "to disable."};
const OptionId kPriorDampMargin{
    "prior-damp-margin", "PriorDampMargin",
    "Dead-zone Q gap below the most-visited sibling within which child priors "
    "are left completely untouched."};
const OptionId kPriorDampMinVisits{
    "prior-damp-min-visits", "PriorDampMinVisits",
    "Minimum visit count required on the most-visited sibling (and exceeded "
    "by a suboptimal child) before prior damping activates."};
const OptionId kPriorDampRampK{
    "prior-damp-ramp-k", "PriorDampRampK",
    "Half-saturation visit scale for the bounded maturity ramp "
    "(n - min_visits) / ((n - min_visits) + ramp_k)."};
const OptionId kPriorDampFloor{
    "prior-damp-floor", "PriorDampFloor",
    "Minimum multiplier applied to a damped child prior so exploration is "
    "never hard-zeroed."};
const OptionId kContempt{
    "contempt", "Contempt",
    "Simulated Elo advantage of our side over the opponent for selection-time "
    "WDL rescaling. Positive favors winning chances over draws; 0 disables."};
const OptionId kWdlCalibrationElo{
    "wdl-calibration-elo", "WDLCalibrationElo",
    "Elo of the active side for simplified logistic WDL calibration. Set to 0 "
    "to use WDLDrawRateTarget / WDLRescaleRatio instead."};
const OptionId kWdlRescaleRatio{
    "wdl-rescale-ratio", "WDLRescaleRatio",
    "Direct multiplier on the logistic WDL scale s' = s * ratio (< 1 sharpens "
    "draws, > 1 softens draws). 1.0 retains raw WDL."};
const OptionId kWdlDrawRateTarget{
    "wdl-draw-rate-target", "WDLDrawRateTarget",
    "Target draw rate in equal positions for accurate WDL rescaling. Ignored "
    "if WDLCalibrationElo > 0. Set to 0 to retain raw WDL."};
const OptionId kWdlDrawRateReference{
    "wdl-draw-rate-reference", "WDLDrawRateReference",
    "Reference draw rate predicted by the neural network at default settings "
    "for WDL rescaling."};
const OptionId kWdlBookExitBias{
    "wdl-book-exit-bias", "WDLBookExitBias",
    "Book exit bias used for accurate WDL contempt scaling (ignored if "
    "WDLCalibrationElo > 0)."};
const OptionId kWdlContemptAttenuation{
    "wdl-contempt-attenuation", "WDLContemptAttenuation",
    "Scales how Elo advantage is applied for contempt (0.5-0.6 typical for "
    "match play, 1.0 for unattenuated)."};
const OptionId kWdlMaxS{
    "wdl-max-s", "WDLMaxS",
    "Maximum sharpness s allowed in logistic WDL rescaling."};
const OptionId kDrawScore{
    "draw-score", "DrawScore",
    "Linear selection-time draw utility adjustment from our side's "
    "perspective (negative avoids draws, positive seeks draws). 0 disables."};

constexpr float kContemptMaxValue = 420.0f;

struct WdlRescaleCoefficients {
  float ratio = 1.0f;
  float diff = 0.0f;
};

// Logistic random-walk WDL rescaling coefficients (matches classic/params.cc).
WdlRescaleCoefficients AccurateWdlRescaleParams(
    float contempt, float draw_rate_target, float draw_rate_reference,
    float book_exit_bias, float contempt_max, float contempt_attenuation) {
  if (draw_rate_target > 0.0f && draw_rate_target < 0.001f) {
    draw_rate_target = 0.001f;
  }
  const float scale_reference = 1.0f / std::log((1.0f + draw_rate_reference) /
                                                (1.0f - draw_rate_reference));
  const float scale_target =
      draw_rate_target == 0.0f
          ? scale_reference
          : 1.0f / std::log((1.0f + draw_rate_target) /
                            (1.0f - draw_rate_target));
  const float ratio = scale_target / scale_reference;
  const float diff =
      scale_target / (scale_reference * scale_reference) /
      (1.0f / std::pow(std::cosh(0.5f * (1.0f - book_exit_bias) / scale_target),
                       2) +
       1.0f / std::pow(std::cosh(0.5f * (1.0f + book_exit_bias) / scale_target),
                       2)) *
      std::log(10.0f) / 200.0f *
      std::clamp(contempt, -contempt_max, contempt_max) * contempt_attenuation;
  return {.ratio = ratio, .diff = diff};
}

float ConvertRegularToGamePairElo(float elo_regular) {
  constexpr float kTransitionSharpness = 250.0f;
  constexpr float kTransitionMidpoint = 2737.0f;
  return elo_regular +
         0.5f * kTransitionSharpness *
             std::log(1.0f + std::exp((kTransitionMidpoint - elo_regular) /
                                      kTransitionSharpness));
}

WdlRescaleCoefficients SimplifiedWdlRescaleParams(float contempt,
                                                  float draw_rate_reference,
                                                  float elo_active,
                                                  float contempt_max,
                                                  float contempt_attenuation) {
  constexpr float kScaleZero = 15.0f;
  constexpr float kEloSlope = 425.0f;
  constexpr float kOffset = 6.75f;

  const float scale_reference = 1.0f / std::log((1.0f + draw_rate_reference) /
                                                (1.0f - draw_rate_reference));
  float elo_opp =
      elo_active - std::clamp(contempt, -contempt_max, contempt_max);
  elo_active = ConvertRegularToGamePairElo(elo_active);
  elo_opp = ConvertRegularToGamePairElo(elo_opp);
  const float scale_active =
      1.0f / (1.0f / kScaleZero + std::exp(elo_active / kEloSlope - kOffset));
  const float scale_opp =
      1.0f / (1.0f / kScaleZero + std::exp(elo_opp / kEloSlope - kOffset));
  const float scale_target =
      std::sqrt((scale_active * scale_active + scale_opp * scale_opp) / 2.0f);
  const float ratio = scale_target / scale_reference;
  const float mu_active =
      -std::log(10.0f) / 200.0f * kScaleZero * kEloSlope *
      std::log(1.0f + std::exp(-elo_active / kEloSlope + kOffset) / kScaleZero);
  const float mu_opp =
      -std::log(10.0f) / 200.0f * kScaleZero * kEloSlope *
      std::log(1.0f + std::exp(-elo_opp / kEloSlope + kOffset) / kScaleZero);
  const float diff = 1.0f / (scale_reference * scale_reference) *
                     (mu_active - mu_opp) * contempt_attenuation;
  return {.ratio = ratio, .diff = diff};
}

}  // namespace

void PuctParams::Populate(OptionsParser* options) {
  const PuctParams defaults;
  options->Add<FloatOption>(kCpuct, 0.0f, 100.0f) = defaults.cpuct;
  options->Add<FloatOption>(kCpuctBase, 1.0f, 1.0e9f) = defaults.cpuct_base;
  options->Add<FloatOption>(kCpuctFactor, 0.0f, 1000.0f) =
      defaults.cpuct_factor;
  options->Add<ChoiceOption>(
      kFpuStrategy, std::vector<std::string>{"absolute", "reduction"}) =
      defaults.fpu_strategy == FpuStrategy::kAbsolute ? "absolute"
                                                      : "reduction";
  options->Add<FloatOption>(kFpuValue, -100.0f, 100.0f) = defaults.fpu_value;
  const auto& ml = defaults.moves_left;
  options->Add<BoolOption>(kMovesLeft) = ml.enabled;
  options->Add<FloatOption>(kMovesLeftMaxEffect, 0.0f, 1.0f) = ml.max_effect;
  options->Add<FloatOption>(kMovesLeftThreshold, 0.0f, 1.0f) = ml.threshold;
  options->Add<FloatOption>(kMovesLeftSlope, 0.0f, 1.0f) = ml.slope;
  options->Add<FloatOption>(kMovesLeftConstantFactor, -1.0f, 1.0f) =
      ml.constant_factor;
  options->Add<FloatOption>(kMovesLeftScaledFactor, -2.0f, 2.0f) =
      ml.scaled_factor;
  options->Add<FloatOption>(kMovesLeftQuadraticFactor, -1.0f, 1.0f) =
      ml.quadratic_factor;
  options->Add<BoolOption>(kStickyEndgames) = defaults.sticky_endgames;
  const auto& pd = defaults.prior_damping;
  options->Add<FloatOption>(kPriorDampBeta, 0.0f, 50.0f) = pd.beta;
  options->Add<FloatOption>(kPriorDampMargin, 0.0f, 2.0f) = pd.margin;
  options->Add<IntOption>(kPriorDampMinVisits, 1, 10000) = pd.min_visits;
  options->Add<FloatOption>(kPriorDampRampK, 0.0f, 10000.0f) = pd.ramp_k;
  options->Add<FloatOption>(kPriorDampFloor, 0.0f, 1.0f) = pd.floor;
  const auto& wdl = defaults.wdl_utility;
  options->Add<FloatOption>(kContempt, -1000.0f, 1000.0f) = 0.0f;
  options->Add<FloatOption>(kWdlCalibrationElo, 0.0f, 10000.0f) = 0.0f;
  options->Add<FloatOption>(kWdlRescaleRatio, 0.1f, 10.0f) = wdl.ratio;
  options->Add<FloatOption>(kWdlDrawRateTarget, 0.0f, 0.999f) = 0.0f;
  options->Add<FloatOption>(kWdlDrawRateReference, 0.001f, 0.999f) = 0.5f;
  options->Add<FloatOption>(kWdlBookExitBias, -2.0f, 2.0f) = 0.65f;
  options->Add<FloatOption>(kWdlContemptAttenuation, -10.0f, 10.0f) = 1.0f;
  options->Add<FloatOption>(kWdlMaxS, 0.0f, 10.0f) = wdl.max_s;
  options->Add<FloatOption>(kDrawScore, -1.0f, 1.0f) = wdl.draw_score;
}

PuctParams PuctParams::FromOptions(const OptionsDict& options,
                                   const BackendAttributes& backend) {
  const float contempt = options.Get<float>(kContempt);
  const float calibration_elo = options.Get<float>(kWdlCalibrationElo);
  const float rescale_ratio = options.Get<float>(kWdlRescaleRatio);
  const float draw_rate_target = options.Get<float>(kWdlDrawRateTarget);
  const float draw_rate_reference = options.Get<float>(kWdlDrawRateReference);
  const float book_exit_bias = options.Get<float>(kWdlBookExitBias);
  const float contempt_attenuation =
      options.Get<float>(kWdlContemptAttenuation);

  WdlRescaleCoefficients wdl_coeffs{.ratio = 1.0f, .diff = 0.0f};
  if (calibration_elo > 0.0f) {
    wdl_coeffs = SimplifiedWdlRescaleParams(
        contempt, draw_rate_reference, calibration_elo, kContemptMaxValue,
        contempt_attenuation);
  } else if (contempt != 0.0f || draw_rate_target != 0.0f) {
    wdl_coeffs = AccurateWdlRescaleParams(
        contempt, draw_rate_target, draw_rate_reference, book_exit_bias,
        kContemptMaxValue, contempt_attenuation);
  }
  wdl_coeffs.ratio *= rescale_ratio;

  return {
      .cpuct = options.Get<float>(kCpuct),
      .cpuct_base = options.Get<float>(kCpuctBase),
      .cpuct_factor = options.Get<float>(kCpuctFactor),
      .fpu_strategy = options.Get<std::string>(kFpuStrategy) == "absolute"
                          ? FpuStrategy::kAbsolute
                          : FpuStrategy::kReduction,
      .fpu_value = options.Get<float>(kFpuValue),
      // Without a moves-left head, M is only the mean depth of the leaves
      // below.
      .moves_left =
          {.enabled = options.Get<bool>(kMovesLeft) && backend.has_mlh,
           .max_effect = options.Get<float>(kMovesLeftMaxEffect),
           .threshold = options.Get<float>(kMovesLeftThreshold),
           .slope = options.Get<float>(kMovesLeftSlope),
           .constant_factor = options.Get<float>(kMovesLeftConstantFactor),
           .scaled_factor = options.Get<float>(kMovesLeftScaledFactor),
           .quadratic_factor = options.Get<float>(kMovesLeftQuadraticFactor)},
      .sticky_endgames = options.Get<bool>(kStickyEndgames),
      .prior_damping = {.beta = options.Get<float>(kPriorDampBeta),
                        .margin = options.Get<float>(kPriorDampMargin),
                        .min_visits = options.Get<int>(kPriorDampMinVisits),
                        .ramp_k = options.Get<float>(kPriorDampRampK),
                        .floor = options.Get<float>(kPriorDampFloor)},
      .wdl_utility = {.ratio = wdl_coeffs.ratio,
                      .diff = wdl_coeffs.diff,
                      .max_s = options.Get<float>(kWdlMaxS),
                      .draw_score = options.Get<float>(kDrawScore)}};
}

float PuctParams::MovesLeft::Utility(float child_m, float node_m,
                                     float q) const {
  const float m =
      std::clamp(slope * (child_m - node_m), -max_effect, max_effect) *
      FastSign(-q);
  float abs_q = std::abs(q);
  if (threshold > 0.0f && threshold < 1.0f) {
    abs_q = std::max(0.0f, abs_q - threshold) / (1.0f - threshold);
  }
  return m * (constant_factor + scaled_factor * abs_q +
              quadratic_factor * abs_q * abs_q);
}

ThinkingInfo::WDL WdlFromValue(float q, float d) {
  q = std::clamp(q, -1.0f, 1.0f);
  d = std::clamp(d, 0.0f, 1.0f);
  int w = std::max(0, static_cast<int>(std::lround(500.0 * (1.0 + q - d))));
  int l = std::max(0, static_cast<int>(std::lround(500.0 * (1.0 - q - d))));
  int draw = 1000 - w - l;
  if (draw < 0) {
    // Both w and l landed on .5 and rounded up (w + l == 1001); round to even.
    if (w % 2 != 0) {
      --w;
    } else {
      --l;
    }
    draw = 0;
  }
  return {w, draw, l};
}

int CentipawnsFromQ(float q) {
  return static_cast<int>(90 *
                          std::tan(1.5637541897 * std::clamp(q, -1.0f, 1.0f)));
}

}  // namespace lczero::lc5

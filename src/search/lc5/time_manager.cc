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

#include "search/lc5/time_manager.h"

#include <absl/algorithm/container.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <limits>

#include "chess/uciloop.h"

namespace lczero::lc5 {
namespace {

// Log-logistic median residual moves-to-go curve and first-move bonus.
constexpr double kTimeCurveMidpoint = 51.5;
constexpr double kTimeCurveSteepness = 7.0;
constexpr double kFirstMoveBonus = 1.8;
constexpr double kBookPlyBonus = 0.25;
constexpr int kMaxBookBonusPlies = 12;
constexpr double kMinFairMoveMs = 10.0;

// Cross-move integral pacing controller.
constexpr double kInitLogPace = 1.00;
constexpr double kPaceRate = 0.12;
constexpr double kMinLogPace = -0.40;
constexpr double kMaxLogPace = 1.85;
constexpr double kMinPaceRatio = 0.10;
constexpr double kMaxPaceRatio = 3.5;

// Per-move difficulty multiplier bounds and safety caps.
constexpr double kMinDiffMult = 0.25;
constexpr double kMaxDiffMult = 3.20;
constexpr double kMaxSingleMoveFraction = 0.35;
constexpr int kRepeatingTcGuardMoves = 3;

// Smart-pruning tolerance, node/batch gates, and cross-move NPS smoothing.
constexpr double kSpToleranceFraction = 0.08;
constexpr int64_t kSpMinToleranceMs = 10;
constexpr int64_t kSpMaxToleranceMs = 200;
constexpr int64_t kDefaultSmartPruningToleranceMs = 200;
constexpr uint64_t kSpMinNodes = 256;
constexpr uint64_t kShortToleranceMinBatchesCount = 2;
constexpr double kLiveNpsNodeOffset = 300.0;
constexpr int64_t kEmaNpsMinTimeMs = 40;
constexpr double kNpsEmaAlpha = 0.30;
constexpr double kNpsBlendWindowMs = 120.0;
constexpr double kOverturnSmartPruningFactor = 1.0;

// Move-complexity log-multiplier signal weights and normalization scales.
constexpr double kBatchEmaHarmonicOrder = 3.0;
constexpr uint64_t kLeaderFlipMinNodes = 64;
constexpr uint32_t kRivalMinVisits = 4;
constexpr uint32_t kOverturnMinVisits = 16;
constexpr float kOverturnQGap = -0.002f;
constexpr float kOverturnEmaMargin = 0.012f;
constexpr float kOverturnMinVisitRatio = 0.15f;
constexpr float kLeaderFlipMinVisitRatio = 0.20f;

constexpr float kVisitRatioWeight = 0.75f;
constexpr float kVisitRatioCenter = 0.30f;
constexpr float kVisitRatioSlope = 1.4f;
constexpr float kVisitRatioMin = -0.55f;
constexpr float kVisitRatioMax = 0.75f;

constexpr float kQGapWeight = 0.75f;
constexpr float kQGapCenter = 0.035f;
constexpr float kQGapScale = 0.08f;
constexpr float kQGapMin = -0.75f;
constexpr float kQGapMax = 0.55f;

constexpr float kLeaderFlipWeight = 0.20f;
constexpr float kQOverturnWeight = 0.60f;

constexpr float kSharpnessWeight = 0.65f;
constexpr float kSharpnessDrawCenter = 0.45f;
constexpr float kSharpnessSlope = 1.15f;
constexpr float kDecisiveQThreshold = 0.45f;
constexpr float kDecisiveQSlope = 1.4f;
constexpr float kSharpnessMin = -0.75f;
constexpr float kSharpnessMax = 0.45f;

constexpr float kReuseWeight = 0.70f;
constexpr float kReuseCenter = 0.50f;
constexpr float kReuseClamp = 0.60f;

constexpr float kQShiftWeight = 0.30f;
constexpr uint64_t kQShiftMinNodes = 48;
constexpr float kQShiftCenter = 0.015f;
constexpr float kQShiftScale = 0.055f;
constexpr float kQShiftMin = -0.25f;
constexpr float kQShiftMax = 0.80f;

// Classic smooth time manager parameters (matching classic/stoppers/smooth.cc).
constexpr float kSmoothInitialTreeReuse = 0.52f;
constexpr float kSmoothMaxTreeReuse = 0.73f;
constexpr float kSmoothTreeReuseHalfupdateMoves = 3.39f;
constexpr float kSmoothNpsUpdateSeconds = 20.0f;
constexpr int64_t kSmoothNpsMinWindowMs = 50;
constexpr float kSmoothInitialNps = 20000.0f;
constexpr float kSmoothInitialSmartpruningTimeuse = 0.70f;
constexpr float kSmoothMinSmartpruningTimeuse = 0.34f;
constexpr float kSmoothSmartpruningTimeuseHalfupdateMoves = 5.51f;
constexpr float kSmoothMaxSingleMoveTimeFraction = 0.42f;
constexpr float kSmoothInitialPiggybankFraction = 0.09f;
constexpr float kSmoothPerMovePiggybankFraction = 0.12f;
constexpr float kSmoothMaxPiggybankUse = 0.94f;
constexpr float kSmoothMaxPiggybankMoves = 36.5f;
constexpr int64_t kSmoothTrendNpsUpdatePeriodMs = 3000;
constexpr float kSmoothBestmoveOptimism = 0.2f;
constexpr float kSmoothOvertakerOptimism = 4.0f;
constexpr int64_t kSmoothForcePiggybankMs = 1000;
constexpr double kSmoothTimeCurveMidpoint = 45.2;
constexpr double kSmoothTimeCurveSteepness = 5.93;

double ComputeEstimatedMovesToGo(int game_ply,
                                 double midpoint = kTimeCurveMidpoint,
                                 double steepness = kTimeCurveSteepness) {
  const double move = std::max(0, game_ply) / 2.0;
  return midpoint *
             std::pow(1.0 + 2.0 * std::pow(move / midpoint, steepness),
                      1.0 / steepness) -
         move;
}

float ExponentialDecay(float from, float to, float step, float value) {
  return to - (to - from) * std::pow(0.5f, value / step);
}

float LinearInterpolate(float a, float b, float theta) {
  if (theta <= 0.0f) return a;
  if (theta >= 1.0f) return b;
  return a + (b - a) * theta;
}

float LinearDecay(float cur_value, float target_value,
                  float time_since_reliable_ms, float time_since_last_update_ms,
                  float window_size_ms) {
  if (cur_value <= target_value) return target_value;
  if (time_since_last_update_ms <= 0.0f) return cur_value;
  if (time_since_reliable_ms >= window_size_ms) return target_value;
  if (time_since_last_update_ms > time_since_reliable_ms) {
    time_since_last_update_ms = time_since_reliable_ms;
  }
  const float prev_time_since_reliable_ms =
      time_since_reliable_ms - time_since_last_update_ms;
  const float prev_reliable_frac = prev_time_since_reliable_ms / window_size_ms;
  const float reliable_value =
      (prev_reliable_frac * target_value - cur_value) /
      (prev_reliable_frac - 1.0f);
  return LinearInterpolate(reliable_value, target_value,
                           time_since_reliable_ms / window_size_ms);
}

// Mirrors classic's TimeUsageHint::kNeedMoreTime: true when a tried edge with
// fewer visits than the visit leader currently has a strictly higher WL.
bool HasHigherWlRival(std::span<const TimeManager::RootEdgeSummary> tried_edges) {
  uint32_t max_visits = 0;
  float leader_wl = -std::numeric_limits<float>::infinity();
  for (const TimeManager::RootEdgeSummary& edge : tried_edges) {
    if (edge.visits == 0) continue;
    if (edge.visits > max_visits ||
        (edge.visits == max_visits && edge.wl > leader_wl)) {
      max_visits = edge.visits;
      leader_wl = edge.wl;
    }
  }
  if (max_visits == 0) return false;
  for (const TimeManager::RootEdgeSummary& edge : tried_edges) {
    if (edge.visits > 0 && edge.wl > leader_wl) return true;
  }
  return false;
}

}  // namespace

TimeManager::TimeManager() { Reset(); }

void TimeManager::Reset() {
  is_first_move_of_game_ = true;
  log_pace_ = kInitLogPace;
  ema_nps_ = 0.0;
  smooth_ = SmoothState{
      .tree_reuse = kSmoothInitialTreeReuse,
      .nps = kSmoothInitialNps,
      .is_nps_reliable = false,
      .timeuse = kSmoothInitialSmartpruningTimeuse,
      .avg_ms_per_move = 0.0f,
      .last_move_final_nodes_count = 0,
      .last_move_eval_time_ms = 0,
      .piggybank_time_ms = 0,
      .is_first_move = true,
  };
}

TimeManager::MoveBudget TimeManager::StartMove(
    Config config, const GoParams& params, bool is_black_to_move, int game_ply,
    Clock::time_point start_time, uint64_t reused_root_visits_count) {
  if (params.ponder) return MoveBudget();
  if (params.movetime) {
    const int64_t budget_ms =
        std::max<int64_t>(0, *params.movetime - config.move_overhead_ms);
    return MoveBudget(MoveBudget::Mode::kFixedMovetime, /*manager=*/nullptr,
                      start_time,
                      start_time + std::chrono::milliseconds(budget_ms),
                      budget_ms, /*fair_move_ms=*/0.0,
                      /*nom_target_base_ms=*/0.0, /*sp_tolerance_ms=*/0,
                      /*smart_pruning_factor=*/0.0f);
  }
  if (params.infinite) return MoveBudget();
  const auto& remaining_clock_ms =
      is_black_to_move ? params.btime : params.wtime;
  if (!remaining_clock_ms) return MoveBudget();

  const int64_t remaining_ms = *remaining_clock_ms;
  const int64_t increment_ms = std::max<int64_t>(
      0, (is_black_to_move ? params.binc : params.winc).value_or(0));

  if (config.algorithm == Algorithm::kSmooth) {
    return StartSmoothMove(config, params, remaining_ms, increment_ms, game_ply,
                           start_time, reused_root_visits_count);
  }

  double moves_to_go = ComputeEstimatedMovesToGo(game_ply);
  if (params.movestogo && *params.movestogo > 0 &&
      *params.movestogo < moves_to_go) {
    moves_to_go = static_cast<double>(*params.movestogo);
  }

  const double total_moves_time_ms = std::max(
      0.0, static_cast<double>(remaining_ms) +
               static_cast<double>(increment_ms) * (moves_to_go - 1.0) -
               static_cast<double>(config.move_overhead_ms));
  const double fair_move_ms =
      std::max(kMinFairMoveMs, total_moves_time_ms / std::max(1.0, moves_to_go));
  // Intentionally unfloored: negative values in extreme time trouble trigger an
  // immediate stop as soon as the root has a legal move.
  const int64_t max_safe_budget_ms = remaining_ms - config.move_overhead_ms;

  if (is_first_move_of_game_) {
    const int book_plies = std::clamp(game_ply, 0, kMaxBookBonusPlies);
    const double first_move_time_ms =
        fair_move_ms * (1.0 + kFirstMoveBonus + kBookPlyBonus * book_plies);
    const int64_t budget_ms = std::min<int64_t>(
        static_cast<int64_t>(first_move_time_ms), max_safe_budget_ms);
    return MoveBudget(MoveBudget::Mode::kFirstMove, this, start_time,
                      start_time + std::chrono::milliseconds(budget_ms),
                      budget_ms, fair_move_ms, /*nom_target_base_ms=*/0.0,
                      kDefaultSmartPruningToleranceMs,
                      config.smart_pruning_factor);
  }

  const double nom_target_base_ms = std::exp(log_pace_) * fair_move_ms;
  const bool is_near_tc = params.movestogo && *params.movestogo > 0 &&
                          *params.movestogo <= kRepeatingTcGuardMoves;
  const double single_move_cap_ms =
      is_near_tc ? static_cast<double>(max_safe_budget_ms)
                 : (kMaxSingleMoveFraction *
                        static_cast<double>(
                            std::max<int64_t>(0, max_safe_budget_ms)) +
                    static_cast<double>(increment_ms));
  const double hard_cap_f = std::min<double>(
      static_cast<double>(max_safe_budget_ms),
      std::min<double>(single_move_cap_ms,
                       std::max(fair_move_ms,
                                nom_target_base_ms * kMaxDiffMult)));
  const int64_t hard_cap_ms = static_cast<int64_t>(hard_cap_f);
  const int64_t sp_tolerance_ms = std::clamp<int64_t>(
      static_cast<int64_t>(kSpToleranceFraction * fair_move_ms),
      kSpMinToleranceMs, kSpMaxToleranceMs);

  return MoveBudget(MoveBudget::Mode::kAdaptive, this, start_time,
                    start_time + std::chrono::milliseconds(hard_cap_ms),
                    hard_cap_ms, fair_move_ms, nom_target_base_ms,
                    sp_tolerance_ms, config.smart_pruning_factor);
}

TimeManager::MoveBudget TimeManager::StartSmoothMove(
    Config config, const GoParams& params, int64_t remaining_ms,
    int64_t increment_ms, int game_ply, Clock::time_point start_time,
    uint64_t reused_root_visits_count) {
  int64_t piggybank_time_ms = smooth_.piggybank_time_ms;
  if (smooth_.is_first_move) {
    piggybank_time_ms = static_cast<int64_t>(
        static_cast<float>(std::max<int64_t>(0, remaining_ms)) *
        kSmoothInitialPiggybankFraction);
  }

  float tree_reuse = smooth_.tree_reuse;
  if (smooth_.last_move_final_nodes_count > 0 &&
      smooth_.last_move_eval_time_ms > 0 && smooth_.avg_ms_per_move >= 0.0f) {
    const float this_move_time_fraction =
        smooth_.avg_ms_per_move <= 0.0f
            ? 0.0f
            : static_cast<float>(smooth_.last_move_eval_time_ms) /
                  smooth_.avg_ms_per_move;
    const float this_move_tree_reuse =
        static_cast<float>(reused_root_visits_count) /
        static_cast<float>(smooth_.last_move_final_nodes_count);
    tree_reuse = ExponentialDecay(tree_reuse, this_move_tree_reuse,
                                  kSmoothTreeReuseHalfupdateMoves,
                                  this_move_time_fraction);
    tree_reuse = std::min(tree_reuse, kSmoothMaxTreeReuse);
  }

  float remaining_moves = static_cast<float>(ComputeEstimatedMovesToGo(
      game_ply, kSmoothTimeCurveMidpoint, kSmoothTimeCurveSteepness));
  if (params.movestogo && *params.movestogo > 0 &&
      static_cast<float>(*params.movestogo) < remaining_moves) {
    remaining_moves = static_cast<float>(*params.movestogo);
  }
  remaining_moves = std::max(1.0f, remaining_moves);

  const float usable_with_inc_ms = std::max(
      0.0f, static_cast<float>(remaining_ms) +
                static_cast<float>(increment_ms) * (remaining_moves - 1.0f) -
                static_cast<float>(config.move_overhead_ms));
  const float max_piggybank_time_ms =
      kSmoothMaxPiggybankMoves * usable_with_inc_ms / remaining_moves;
  if (static_cast<float>(piggybank_time_ms) > max_piggybank_time_ms) {
    piggybank_time_ms = static_cast<int64_t>(max_piggybank_time_ms);
  }

  const float total_remaining_ms = std::max(
      0.0f, static_cast<float>(remaining_ms - piggybank_time_ms) +
                static_cast<float>(increment_ms) * (remaining_moves - 1.0f) -
                static_cast<float>(config.move_overhead_ms));
  const float safe_nps = std::max(1.0f, smooth_.nps);
  const float remaining_game_nodes = total_remaining_ms * safe_nps / 1000.0f;
  const float avg_nodes_per_move = remaining_game_nodes / remaining_moves;
  const float avg_ms_per_move = total_remaining_ms / remaining_moves;
  const float nodes_per_move_including_reuse =
      avg_nodes_per_move / (1.0f - tree_reuse);
  const float move_estimate_nodes = std::max(
      0.0f, nodes_per_move_including_reuse -
                static_cast<float>(reused_root_visits_count));
  const float expected_movetime_ms_brutto =
      move_estimate_nodes / safe_nps * 1000.0f;
  const float time_to_piggybank_ms = std::min(
      std::max(0.0f,
               max_piggybank_time_ms - static_cast<float>(piggybank_time_ms)),
      expected_movetime_ms_brutto * kSmoothPerMovePiggybankFraction);
  const float expected_movetime_ms =
      expected_movetime_ms_brutto - time_to_piggybank_ms;

  const int64_t max_safe_budget_ms = remaining_ms - config.move_overhead_ms;
  float move_allocated_time_ms = expected_movetime_ms / smooth_.timeuse;
  int64_t allowed_piggybank_ms = static_cast<int64_t>(
      static_cast<float>(piggybank_time_ms) * kSmoothMaxPiggybankUse);

  int64_t deadline_ms = 0;
  if (max_safe_budget_ms <= 0) {
    deadline_ms = max_safe_budget_ms;
    move_allocated_time_ms = 0.0f;
    allowed_piggybank_ms = 0;
  } else {
    const float max_single_move_ms =
        static_cast<float>(remaining_ms) * kSmoothMaxSingleMoveTimeFraction;
    if (move_allocated_time_ms > max_single_move_ms) {
      move_allocated_time_ms = max_single_move_ms;
    }
    if (move_allocated_time_ms > static_cast<float>(max_safe_budget_ms)) {
      move_allocated_time_ms = static_cast<float>(max_safe_budget_ms);
    }
    deadline_ms = static_cast<int64_t>(std::max(0.0f, move_allocated_time_ms));
    const int64_t max_allowed_piggybank_ms =
        std::max<int64_t>(0, max_safe_budget_ms - deadline_ms);
    allowed_piggybank_ms =
        std::clamp<int64_t>(allowed_piggybank_ms, 0, max_allowed_piggybank_ms);
  }

  MoveBudget::SmoothBudgetState smooth_budget{
      .deadline_ms = deadline_ms,
      .allowed_piggybank_ms = allowed_piggybank_ms,
      .allocated_time_ms = move_allocated_time_ms,
      .avg_ms_per_move = avg_ms_per_move,
      .next_tree_reuse = tree_reuse,
      .piggybank_after_tax_ms =
          piggybank_time_ms + static_cast<int64_t>(time_to_piggybank_ms),
      .nps = safe_nps,
      .is_nps_reliable = smooth_.is_nps_reliable,
      .has_nps_sample = false,
      .last_eval_time_ms = 0,
      .reused_root_visits_count = reused_root_visits_count,
      .is_used_piggybank = false,
      .visits_trend_watcher = MoveBudget::VisitsTrendWatcher(
          kSmoothTrendNpsUpdatePeriodMs, kSmoothBestmoveOptimism,
          kSmoothOvertakerOptimism),
  };

  return MoveBudget(
      this, start_time,
      start_time + std::chrono::milliseconds(deadline_ms + allowed_piggybank_ms),
      config.smart_pruning_factor, std::move(smooth_budget));
}

void TimeManager::UpdateEmaNps(uint64_t visits_completed_count,
                               int64_t elapsed_ms) {
  if (visits_completed_count < kSpMinNodes || elapsed_ms < kEmaNpsMinTimeMs) {
    return;
  }
  const double move_nps = 1000.0 * static_cast<double>(visits_completed_count) /
                          static_cast<double>(elapsed_ms);
  ema_nps_ = (ema_nps_ <= 0.0)
                 ? move_nps
                 : ((1.0 - kNpsEmaAlpha) * ema_nps_ + kNpsEmaAlpha * move_nps);
}

TimeManager::BudgetUpdate TimeManager::MoveBudget::Update(
    const SearchProgress& progress, Clock::time_point now) {
  switch (mode_) {
    case Mode::kUnbounded:
      return {};
    case Mode::kFixedMovetime:
      return {.is_time_up = now >= *hard_deadline_,
              .remaining_visits_estimate = std::nullopt,
              .next_deadline = hard_deadline_};
    case Mode::kFirstMove: {
      if (now >= *hard_deadline_) {
        return {.is_time_up = true,
                .remaining_visits_estimate = uint64_t{0},
                .next_deadline = hard_deadline_};
      }
      const int64_t elapsed_ms =
          std::chrono::duration_cast<std::chrono::milliseconds>(now -
                                                                start_time_)
              .count();
      return {.is_time_up = false,
              .remaining_visits_estimate = ComputeRemainingVisitsEstimate(
                  progress, now, *hard_deadline_, elapsed_ms,
                  /*is_q_overturn=*/false),
              .next_deadline = hard_deadline_};
    }
    case Mode::kAdaptive: {
      if (now >= *hard_deadline_) {
        return {.is_time_up = true,
                .remaining_visits_estimate = uint64_t{0},
                .next_deadline = hard_deadline_};
      }
      const int64_t elapsed_ms =
          std::chrono::duration_cast<std::chrono::milliseconds>(now -
                                                                start_time_)
              .count();
      bool is_q_overturn = false;
      const double diff_mult =
          ComputeDifficultyMultiplier(progress, elapsed_ms, is_q_overturn);
      const int64_t target_ms = static_cast<int64_t>(std::min<double>(
          static_cast<double>(hard_cap_ms_), nom_target_base_ms_ * diff_mult));
      const Clock::time_point target_deadline =
          start_time_ + std::chrono::milliseconds(target_ms);
      if (now >= target_deadline) {
        return {.is_time_up = true,
                .remaining_visits_estimate = uint64_t{0},
                .next_deadline = target_deadline};
      }
      return {.is_time_up = false,
              .remaining_visits_estimate = ComputeRemainingVisitsEstimate(
                  progress, now, target_deadline, elapsed_ms, is_q_overturn),
              .next_deadline = target_deadline};
    }
    case Mode::kSmooth:
      return UpdateSmoothBudget(progress, now);
  }
  return {};
}

void TimeManager::MoveBudget::VisitsTrendWatcher::Update(
    uint64_t timestamp_ms, std::span<const RootEdgeSummary> tried_edges) {
  if (tried_edges.empty()) return;
  if (prev_visits_.empty()) {
    prev_visits_.resize(tried_edges.size());
    for (size_t i = 0; i < tried_edges.size(); ++i) {
      prev_visits_[i] = tried_edges[i].visits;
    }
    cur_visits_ = prev_visits_;
    last_visits_ = prev_visits_;
    prev_timestamp_ms_ = timestamp_ms;
    cur_timestamp_ms_ = timestamp_ms;
    last_timestamp_ms_ = timestamp_ms;
    return;
  }
  if (timestamp_ms <= last_timestamp_ms_) return;
  last_timestamp_ms_ = timestamp_ms;
  last_visits_.resize(tried_edges.size());
  for (size_t i = 0; i < tried_edges.size(); ++i) {
    last_visits_[i] = tried_edges[i].visits;
  }
  if (cur_timestamp_ms_ + static_cast<uint64_t>(update_period_ms_) <=
      timestamp_ms) {
    prev_timestamp_ms_ = cur_timestamp_ms_;
    prev_visits_ = std::move(cur_visits_);
    cur_visits_ = last_visits_;
    cur_timestamp_ms_ = last_timestamp_ms_;
  }
}

bool TimeManager::MoveBudget::VisitsTrendWatcher::IsBestmoveBeingOvertaken(
    uint64_t by_which_time_ms) const {
  if (last_visits_.size() < 2) return false;
  if (prev_timestamp_ms_ >= last_timestamp_ms_) return false;
  if (by_which_time_ms <= last_timestamp_ms_) return false;

  const float inv_dt =
      1.0f / static_cast<float>(last_timestamp_ms_ - prev_timestamp_ms_);
  const float remaining_ms =
      static_cast<float>(by_which_time_ms - last_timestamp_ms_);
  const auto edge_npms = [&](size_t edge_index) {
    const uint32_t prev =
        edge_index < prev_visits_.size() ? prev_visits_[edge_index] : 0;
    const uint32_t cur = last_visits_[edge_index];
    return cur > prev ? static_cast<float>(cur - prev) * inv_dt : 0.0f;
  };

  const size_t best_index = static_cast<size_t>(
      absl::c_max_element(last_visits_) - last_visits_.begin());
  const float planned_best_visits =
      static_cast<float>(last_visits_[best_index]) +
      bestmove_optimism_ * edge_npms(best_index) * remaining_ms;
  for (size_t i = 0; i < last_visits_.size(); ++i) {
    if (i == best_index) continue;
    const float planned_visits =
        static_cast<float>(last_visits_[i]) +
        overtaker_optimism_ * edge_npms(i) * remaining_ms;
    if (planned_visits > planned_best_visits) return true;
  }
  return false;
}

float TimeManager::MoveBudget::UpdateSmoothNps(
    int64_t time_since_first_batch_ms, uint64_t visits_completed_count) {
  if (time_since_first_batch_ms < kSmoothNpsMinWindowMs ||
      visits_completed_count == 0) {
    return smooth_.nps;
  }
  const float raw_nps = 1000.0f * static_cast<float>(visits_completed_count) /
                        static_cast<float>(time_since_first_batch_ms);
  if (smooth_.is_nps_reliable) {
    if (time_since_first_batch_ms > smooth_.last_eval_time_ms) {
      smooth_.nps = std::max(
          1.0f, LinearDecay(smooth_.nps, raw_nps,
                            static_cast<float>(time_since_first_batch_ms),
                            static_cast<float>(time_since_first_batch_ms -
                                               smooth_.last_eval_time_ms),
                            kSmoothNpsUpdateSeconds * 1000.0f));
      smooth_.last_eval_time_ms = time_since_first_batch_ms;
      smooth_.has_nps_sample = true;
    }
  } else {
    smooth_.nps = std::max(1.0f, raw_nps);
    smooth_.last_eval_time_ms = time_since_first_batch_ms;
    smooth_.has_nps_sample = true;
  }
  return smooth_.nps;
}

TimeManager::BudgetUpdate TimeManager::MoveBudget::UpdateSmoothBudget(
    const SearchProgress& progress, Clock::time_point now) {
  if (now >= *hard_deadline_) {
    const int64_t elapsed_ms =
        std::chrono::duration_cast<std::chrono::milliseconds>(now - start_time_)
            .count();
    if (smooth_.allowed_piggybank_ms > 0 && elapsed_ms >= smooth_.deadline_ms) {
      smooth_.is_used_piggybank = true;
    }
    return {.is_time_up = true,
            .remaining_visits_estimate = uint64_t{0},
            .next_deadline = hard_deadline_};
  }

  const int64_t elapsed_ms =
      std::chrono::duration_cast<std::chrono::milliseconds>(now - start_time_)
          .count();
  if (!first_visit_time_ && progress.visits_completed_count > 0) {
    first_visit_time_ = now;
    smooth_.first_visit_count = progress.visits_completed_count;
  }
  const int64_t time_since_first_batch_ms =
      first_visit_time_
          ? std::max<int64_t>(
                0, std::chrono::duration_cast<std::chrono::milliseconds>(
                       now - *first_visit_time_)
                       .count())
          : 0;
  const uint64_t visits_since_first_batch_count =
      first_visit_time_ &&
              progress.visits_completed_count > smooth_.first_visit_count
          ? progress.visits_completed_count - smooth_.first_visit_count
          : 0;

  UpdateSmoothNps(time_since_first_batch_ms, visits_since_first_batch_count);
  if (elapsed_ms >= 0) {
    smooth_.visits_trend_watcher.Update(static_cast<uint64_t>(elapsed_ms),
                                        progress.tried_edges);
  }

  const int64_t deadline_with_piggybank_ms =
      smooth_.deadline_ms + smooth_.allowed_piggybank_ms;
  const bool is_force_use_piggybank =
      time_since_first_batch_ms <= kSmoothForcePiggybankMs;
  const bool is_need_more_time = HasHigherWlRival(progress.tried_edges);
  const bool is_bestmove_being_overtaken =
      deadline_with_piggybank_ms > 0 &&
      smooth_.visits_trend_watcher.IsBestmoveBeingOvertaken(
          static_cast<uint64_t>(deadline_with_piggybank_ms));
  const bool is_use_piggybank = is_need_more_time || is_force_use_piggybank ||
                                is_bestmove_being_overtaken;
  const int64_t time_limit_ms =
      is_use_piggybank ? deadline_with_piggybank_ms : smooth_.deadline_ms;
  const Clock::time_point target_deadline =
      start_time_ + std::chrono::milliseconds(time_limit_ms);

  if (is_use_piggybank && elapsed_ms >= smooth_.deadline_ms) {
    smooth_.is_used_piggybank = true;
  }
  if (now >= target_deadline) {
    return {.is_time_up = true,
            .remaining_visits_estimate = uint64_t{0},
            .next_deadline = target_deadline};
  }
  return {.is_time_up = false,
          .remaining_visits_estimate = ComputeSmoothRemainingVisitsEstimate(
              progress, now, target_deadline),
          .next_deadline = target_deadline};
}

std::optional<uint64_t>
TimeManager::MoveBudget::ComputeSmoothRemainingVisitsEstimate(
    const SearchProgress& progress, Clock::time_point now,
    Clock::time_point target_deadline) const {
  if (smart_pruning_factor_ <= 0.0f || progress.root_edges_count == 0 ||
      !first_visit_time_) {
    return std::nullopt;
  }
  if (now - *first_visit_time_ <
      std::chrono::milliseconds(kDefaultSmartPruningToleranceMs)) {
    return std::nullopt;
  }
  assert(now < target_deadline);

  const double remaining_time_s =
      std::max(0.0, std::chrono::duration<double>(target_deadline - now).count());
  const double nps = std::max(1.0, static_cast<double>(smooth_.nps));
  const double remaining_visits =
      remaining_time_s * nps / static_cast<double>(smart_pruning_factor_);
  constexpr double kMaxEstimate =
      static_cast<double>(std::numeric_limits<uint64_t>::max() / 2);
  if (remaining_visits >= kMaxEstimate) {
    return std::numeric_limits<uint64_t>::max() / 2;
  }
  return static_cast<uint64_t>(remaining_visits);
}

void TimeManager::MoveBudget::UpdateBatchEma(
    std::span<const TimeManager::RootEdgeSummary> tried_edges) {
  if (edge_states_.size() < tried_edges.size()) {
    edge_states_.resize(tried_edges.size());
  }
  for (size_t i = 0; i < tried_edges.size(); ++i) {
    const uint32_t visits_cur = tried_edges[i].visits;
    const float wl_cur = tried_edges[i].wl;
    if (visits_cur == 0) continue;
    EdgeEmaState& state = edge_states_[i];
    if (!state.is_initialized) {
      state.q_init = wl_cur;
      state.ema_h3 = wl_cur;
      state.is_initialized = true;
    } else if (visits_cur > state.prev_visits_count) {
      const double delta_visits =
          static_cast<double>(visits_cur - state.prev_visits_count);
      const double v_batch = std::clamp(
          (static_cast<double>(visits_cur) * wl_cur -
           static_cast<double>(state.prev_visits_count) * state.prev_wl) /
              delta_visits,
          -1.0, 1.0);
      const double alpha =
          std::min(1.0, kBatchEmaHarmonicOrder * delta_visits /
                            (static_cast<double>(visits_cur) + 2.0));
      state.ema_h3 =
          static_cast<float>(state.ema_h3 + alpha * (v_batch - state.ema_h3));
    }
    state.prev_visits_count = visits_cur;
    state.prev_wl = wl_cur;
  }
}

double TimeManager::MoveBudget::ComputeDifficultyMultiplier(
    const SearchProgress& progress, int64_t elapsed_ms,
    bool& is_q_overturn_out) {
  is_q_overturn_out = false;
  const auto tried_edges = progress.tried_edges;
  if (progress.root_edges_count < 2 || tried_edges.empty()) {
    return 1.0;
  }

  UpdateBatchEma(tried_edges);

  // Find top-2 root edges by visit count (earlier index wins ties).
  size_t best_index = 0;
  std::optional<size_t> second_index;
  for (size_t i = 1; i < tried_edges.size(); ++i) {
    if (tried_edges[i].visits > tried_edges[best_index].visits) {
      second_index = best_index;
      best_index = i;
    } else if (!second_index ||
               tried_edges[i].visits > tried_edges[*second_index].visits) {
      second_index = i;
    }
  }
  const uint32_t best_visits = tried_edges[best_index].visits;
  const uint32_t second_visits =
      second_index ? tried_edges[*second_index].visits : 0;
  if (best_visits == 0) return 1.0;

  if (!initial_best_edge_index_ &&
      progress.visits_completed_count >= kLeaderFlipMinNodes) {
    initial_best_edge_index_ = best_index;
  } else if (initial_best_edge_index_ &&
             best_index != *initial_best_edge_index_) {
    is_leader_flipped_ = true;
  }

  const float best_wl = tried_edges[best_index].wl;
  const float best_d = tried_edges[best_index].d;
  std::optional<float> best_other_wl;
  for (size_t i = 0; i < tried_edges.size(); ++i) {
    if (i != best_index && tried_edges[i].visits >= kRivalMinVisits &&
        (!best_other_wl || tried_edges[i].wl > *best_other_wl)) {
      best_other_wl = tried_edges[i].wl;
    }
  }

  const float visit_ratio = static_cast<float>(second_visits) /
                            std::max(1.0f, static_cast<float>(best_visits));
  const bool is_q_gap_overturn =
      best_other_wl && (best_wl - *best_other_wl) < kOverturnQGap;
  const bool is_ema_overturn =
      second_index && edge_states_[best_index].is_initialized &&
      edge_states_[*second_index].is_initialized &&
      edge_states_[*second_index].ema_h3 >
          edge_states_[best_index].ema_h3 + kOverturnEmaMargin &&
      second_visits >= kOverturnMinVisits &&
      visit_ratio > kOverturnMinVisitRatio;
  is_q_overturn_out = is_q_gap_overturn || is_ema_overturn;

  float log_m = 0.0f;
  // 1. Root visit competition, WL gap, leader flip, and overturn signal.
  log_m += kVisitRatioWeight *
           std::clamp((visit_ratio - kVisitRatioCenter) * kVisitRatioSlope,
                      kVisitRatioMin, kVisitRatioMax);
  const float q_gap_term =
      best_other_wl
          ? std::clamp((kQGapCenter - (best_wl - *best_other_wl)) / kQGapScale,
                       kQGapMin, kQGapMax)
          : kQGapMin;
  log_m += kQGapWeight * q_gap_term;
  if (is_leader_flipped_ && visit_ratio > kLeaderFlipMinVisitRatio) {
    log_m += kLeaderFlipWeight;
  }
  if (is_q_overturn_out) {
    log_m += kQOverturnWeight;
  }

  // 2. Position sharpness (low draw probability) minus decisiveness (|WL|).
  const float sharpness = (kSharpnessDrawCenter - best_d) * kSharpnessSlope;
  const float decisiveness =
      std::max(0.0f, std::fabs(best_wl) - kDecisiveQThreshold) *
      kDecisiveQSlope;
  log_m += kSharpnessWeight *
           std::clamp(sharpness - decisiveness, kSharpnessMin, kSharpnessMax);

  // 3. Tree-reuse modulation: spend less on heavily pre-searched lines and more
  //    on fresh/surprising positions.
  const double reused_nodes =
      static_cast<double>(progress.reused_root_visits_count);
  const double ema_nps = manager_.ptr ? manager_.ptr->ema_nps_ : 0.0;
  const double est_nps =
      ema_nps > 0.0
          ? ema_nps
          : ((elapsed_ms > 0 && progress.visits_completed_count > 0)
                 ? 1000.0 *
                       (static_cast<double>(progress.visits_completed_count) +
                        kLiveNpsNodeOffset) /
                       static_cast<double>(elapsed_ms)
                 : 0.0);
  if (est_nps > 0.0) {
    const double fair_nodes =
        std::max(1.0, (fair_move_ms_ / 1000.0) * est_nps);
    const float reuse_ratio =
        static_cast<float>(reused_nodes / (reused_nodes + fair_nodes));
    log_m += kReuseWeight *
             std::clamp(kReuseCenter - reuse_ratio, -kReuseClamp, kReuseClamp);
  }

  // 4. Move-session leader WL shift.
  if (edge_states_[best_index].is_initialized &&
      progress.visits_completed_count >= kQShiftMinNodes) {
    log_m += kQShiftWeight *
             std::clamp((std::fabs(best_wl - edge_states_[best_index].q_init) -
                         kQShiftCenter) /
                            kQShiftScale,
                        kQShiftMin, kQShiftMax);
  }

  return std::clamp(std::exp(static_cast<double>(log_m)), kMinDiffMult,
                    kMaxDiffMult);
}

std::optional<uint64_t> TimeManager::MoveBudget::ComputeRemainingVisitsEstimate(
    const SearchProgress& progress, Clock::time_point now,
    Clock::time_point target_deadline, int64_t elapsed_ms, bool is_q_overturn) {
  if (smart_pruning_factor_ <= 0.0f || progress.root_edges_count == 0) {
    return std::nullopt;
  }
  if (!first_visit_time_) {
    if (progress.visits_completed_count > 0) {
      first_visit_time_ = now;
    }
    return std::nullopt;
  }
  if (now - *first_visit_time_ < std::chrono::milliseconds(sp_tolerance_ms_)) {
    return std::nullopt;
  }
  if (mode_ == Mode::kAdaptive) {
    if (progress.visits_completed_count < kSpMinNodes) {
      return std::nullopt;
    }
    const uint64_t min_batches_count =
        sp_tolerance_ms_ < kDefaultSmartPruningToleranceMs
            ? kShortToleranceMinBatchesCount
            : 0;
    if (progress.batches_completed_count < min_batches_count) {
      return std::nullopt;
    }
  }
  assert(now < target_deadline);

  const double live_nps =
      1000.0 *
      (static_cast<double>(progress.visits_completed_count) +
       kLiveNpsNodeOffset) /
      static_cast<double>(std::max<int64_t>(1, elapsed_ms));
  double nps = std::max(1.0, live_nps);
  const double ema_nps = manager_.ptr ? manager_.ptr->ema_nps_ : 0.0;
  if (mode_ == Mode::kAdaptive && ema_nps > 0.0 && elapsed_ms > 0 &&
      static_cast<double>(elapsed_ms) < kNpsBlendWindowMs) {
    const double live_weight =
        static_cast<double>(elapsed_ms) / kNpsBlendWindowMs;
    nps = std::max(1.0, live_weight * live_nps + (1.0 - live_weight) * ema_nps);
  }

  double effective_spf = static_cast<double>(smart_pruning_factor_);
  if (is_q_overturn) {
    effective_spf = std::min(effective_spf, kOverturnSmartPruningFactor);
  }
  const double remaining_time_s =
      std::max(0.0, std::chrono::duration<double>(target_deadline - now).count());
  const double remaining_visits = remaining_time_s * nps / effective_spf;
  constexpr double kMaxEstimate =
      static_cast<double>(std::numeric_limits<uint64_t>::max() / 2);
  if (remaining_visits >= kMaxEstimate) {
    return std::numeric_limits<uint64_t>::max() / 2;
  }
  return static_cast<uint64_t>(remaining_visits);
}

void TimeManager::MoveBudget::Finish(Clock::time_point stop_time,
                                     uint64_t visits_completed_count) {
  TimeManager* const manager = std::exchange(manager_.ptr, nullptr);
  if (!manager) return;

  const int64_t elapsed_ms = std::max<int64_t>(
      0, std::chrono::duration_cast<std::chrono::milliseconds>(stop_time -
                                                               start_time_)
             .count());
  if (mode_ == Mode::kSmooth) {
    auto& state = manager->smooth_;
    const bool is_instant_move =
        elapsed_ms <= 0 || visits_completed_count == 0;
    state.is_first_move = false;
    state.tree_reuse = smooth_.next_tree_reuse;
    state.avg_ms_per_move = smooth_.avg_ms_per_move;

    int64_t piggybank_time_used_ms = 0;
    if (smooth_.is_used_piggybank) {
      piggybank_time_used_ms =
          std::max<int64_t>(0, elapsed_ms - smooth_.deadline_ms);
    }
    state.piggybank_time_ms = std::max<int64_t>(
        0, smooth_.piggybank_after_tax_ms - piggybank_time_used_ms);

    if (!is_instant_move) {
      if (!smooth_.has_nps_sample && elapsed_ms >= kSmoothNpsMinWindowMs &&
          visits_completed_count > 1) {
        UpdateSmoothNps(elapsed_ms, visits_completed_count);
      }
      if (smooth_.has_nps_sample) {
        state.nps = std::max(1.0f, smooth_.nps);
        state.is_nps_reliable = true;
      }

      const float this_move_time_fraction =
          smooth_.avg_ms_per_move <= 0.0f
              ? 0.0f
              : static_cast<float>(elapsed_ms) / smooth_.avg_ms_per_move;
      const float this_move_time_use =
          smooth_.allocated_time_ms <= 0.0f
              ? 1.0f
              : static_cast<float>(elapsed_ms) / smooth_.allocated_time_ms;
      state.timeuse = ExponentialDecay(
          state.timeuse,
          smooth_.is_used_piggybank ? 1.0f : this_move_time_use,
          kSmoothSmartpruningTimeuseHalfupdateMoves, this_move_time_fraction);
      state.timeuse = std::max(state.timeuse, kSmoothMinSmartpruningTimeuse);

      state.last_move_final_nodes_count =
          smooth_.reused_root_visits_count + visits_completed_count;
      state.last_move_eval_time_ms =
          smooth_.last_eval_time_ms > 0 ? smooth_.last_eval_time_ms : elapsed_ms;
    } else {
      state.last_move_eval_time_ms = 0;
    }
    return;
  }

  if (mode_ == Mode::kFirstMove) {
    manager->is_first_move_of_game_ = false;
  } else if (mode_ == Mode::kAdaptive) {
    const double ratio = std::clamp(
        static_cast<double>(elapsed_ms) / std::max(kMinFairMoveMs, fair_move_ms_),
        kMinPaceRatio, kMaxPaceRatio);
    manager->log_pace_ = std::clamp(
        manager->log_pace_ + kPaceRate * (1.0 - ratio), kMinLogPace,
        kMaxLogPace);
  }
  manager->UpdateEmaNps(visits_completed_count, elapsed_ms);
}

}  // namespace lczero::lc5

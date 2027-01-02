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

// Tactical-vigilance time management constants (enabled when
// `Config::is_vigilance_enabled` is true).
constexpr uint32_t kMinimaxAlarmMinVisits = 16;
constexpr float kMinimaxRefutationGapThreshold = 0.06f;
constexpr float kMinimaxRivalLeadThreshold = 0.03f;
constexpr float kMinimaxAlarmScale = 0.10f;
constexpr float kMinimaxAlarmMaxRatio = 1.5f;
constexpr float kMinimaxOvertimeThreshold = 0.04f;
constexpr double kRefutationOvertimeMultiplier = 1.6;
constexpr float kLeaderFallingMargin = 0.015f;

constexpr float kFallingEvalCenter = 0.015f;
constexpr float kFallingEvalScale = 0.12f;
constexpr float kFallingEvalMaxBonus = 0.65f;
constexpr float kRisingEvalMaxTrim = -0.12f;

constexpr float kDecisiveLossQThreshold = 0.55f;
constexpr float kDeadDrawMinD = 0.85f;
constexpr float kDeadDrawMinQGap = 0.04f;
constexpr float kDeadDrawMaxEvalDrop = 0.02f;

double ComputeEstimatedMovesToGo(int game_ply) {
  const double move = std::max(0, game_ply) / 2.0;
  return kTimeCurveMidpoint *
             std::pow(1.0 + 2.0 * std::pow(move / kTimeCurveMidpoint,
                                           kTimeCurveSteepness),
                      1.0 / kTimeCurveSteepness) -
         move;
}

}  // namespace

TimeManager::TimeManager() { Reset(); }

void TimeManager::Reset() {
  is_first_move_of_game_ = true;
  log_pace_ = kInitLogPace;
  ema_nps_ = 0.0;
  prev_move_best_wl_.reset();
  prev_move_is_black_to_move_ = false;
}

TimeManager::MoveBudget TimeManager::StartMove(Config config,
                                               const GoParams& params,
                                               bool is_black_to_move,
                                               int game_ply,
                                               Clock::time_point start_time) {
  if (params.ponder) return MoveBudget();
  if (params.movetime) {
    const int64_t budget_ms =
        std::max<int64_t>(0, *params.movetime - config.move_overhead_ms);
    Config movetime_config = config;
    movetime_config.smart_pruning_factor = 0.0f;
    return MoveBudget(MoveBudget::Mode::kFixedMovetime, /*manager=*/nullptr,
                      movetime_config, is_black_to_move,
                      /*prev_move_best_wl=*/std::nullopt, start_time,
                      start_time + std::chrono::milliseconds(budget_ms),
                      budget_ms, /*fair_move_ms=*/0.0,
                      /*nom_target_base_ms=*/0.0, /*sp_tolerance_ms=*/0);
  }
  if (params.infinite) return MoveBudget();
  const auto& remaining_clock_ms =
      is_black_to_move ? params.btime : params.wtime;
  if (!remaining_clock_ms) return MoveBudget();

  const int64_t remaining_ms = *remaining_clock_ms;
  const int64_t increment_ms = std::max<int64_t>(
      0, (is_black_to_move ? params.binc : params.winc).value_or(0));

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

  const std::optional<float> prev_move_best_wl =
      (prev_move_best_wl_ && prev_move_is_black_to_move_ == is_black_to_move)
          ? prev_move_best_wl_
          : std::nullopt;

  if (is_first_move_of_game_) {
    const int book_plies = std::clamp(game_ply, 0, kMaxBookBonusPlies);
    const double first_move_time_ms =
        fair_move_ms * (1.0 + kFirstMoveBonus + kBookPlyBonus * book_plies);
    const int64_t budget_ms = std::min<int64_t>(
        static_cast<int64_t>(first_move_time_ms), max_safe_budget_ms);
    return MoveBudget(MoveBudget::Mode::kFirstMove, this, config,
                      is_black_to_move, prev_move_best_wl, start_time,
                      start_time + std::chrono::milliseconds(budget_ms),
                      budget_ms, fair_move_ms, /*nom_target_base_ms=*/0.0,
                      kDefaultSmartPruningToleranceMs);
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

  return MoveBudget(MoveBudget::Mode::kAdaptive, this, config, is_black_to_move,
                    prev_move_best_wl, start_time,
                    start_time + std::chrono::milliseconds(hard_cap_ms),
                    hard_cap_ms, fair_move_ms, nom_target_base_ms,
                    sp_tolerance_ms);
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
      RecordLastBestWl(progress.tried_edges);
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
                  /*is_q_overturn=*/false, /*is_sp_vetoed=*/false),
              .next_deadline = hard_deadline_};
    }
    case Mode::kAdaptive: {
      if (now >= *hard_deadline_) {
        RecordLastBestWl(progress.tried_edges);
        return {.is_time_up = true,
                .remaining_visits_estimate = uint64_t{0},
                .next_deadline = hard_deadline_};
      }
      const int64_t elapsed_ms =
          std::chrono::duration_cast<std::chrono::milliseconds>(now -
                                                                start_time_)
              .count();
      const DifficultyResult difficulty =
          ComputeDifficultyMultiplier(progress, elapsed_ms);
      int64_t target_ms = static_cast<int64_t>(
          std::min<double>(static_cast<double>(hard_cap_ms_),
                           nom_target_base_ms_ * difficulty.multiplier));
      if (overtime_deadline_ms_) {
        target_ms = std::max(target_ms, *overtime_deadline_ms_);
      }
      Clock::time_point target_deadline =
          start_time_ + std::chrono::milliseconds(target_ms);
      if (now >= target_deadline && config_.is_vigilance_enabled &&
          !overtime_deadline_ms_ &&
          difficulty.minimax_alarm > kMinimaxOvertimeThreshold) {
        const int64_t extended_ms = static_cast<int64_t>(std::min<double>(
            static_cast<double>(hard_cap_ms_),
            static_cast<double>(target_ms) * kRefutationOvertimeMultiplier));
        overtime_deadline_ms_ = extended_ms;
        target_ms = std::max(target_ms, extended_ms);
        target_deadline = start_time_ + std::chrono::milliseconds(target_ms);
      }
      if (now >= target_deadline) {
        return {.is_time_up = true,
                .remaining_visits_estimate = uint64_t{0},
                .next_deadline = target_deadline};
      }
      return {.is_time_up = false,
              .remaining_visits_estimate = ComputeRemainingVisitsEstimate(
                  progress, now, target_deadline, elapsed_ms,
                  difficulty.is_q_overturn, difficulty.is_sp_vetoed),
              .next_deadline = target_deadline};
    }
  }
  return {};
}

void TimeManager::MoveBudget::RecordLastBestWl(
    std::span<const TimeManager::RootEdgeSummary> tried_edges) {
  if (tried_edges.empty()) return;
  size_t best_index = 0;
  for (size_t i = 1; i < tried_edges.size(); ++i) {
    if (tried_edges[i].visits > tried_edges[best_index].visits) {
      best_index = i;
    }
  }
  if (tried_edges[best_index].visits > 0) {
    last_best_wl_ = tried_edges[best_index].wl;
  }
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

TimeManager::MoveBudget::DifficultyResult
TimeManager::MoveBudget::ComputeDifficultyMultiplier(
    const SearchProgress& progress, int64_t elapsed_ms) {
  DifficultyResult result;
  const auto tried_edges = progress.tried_edges;
  if (progress.root_edges_count < 2 || tried_edges.empty()) {
    RecordLastBestWl(tried_edges);
    return result;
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
  if (best_visits == 0) return result;

  last_best_wl_ = tried_edges[best_index].wl;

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
  result.is_q_overturn = is_q_gap_overturn || is_ema_overturn;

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
  if (result.is_q_overturn) {
    log_m += kQOverturnWeight;
  }

  // 2. Position sharpness (low draw probability) minus decisiveness (|WL|).
  const float sharpness = (kSharpnessDrawCenter - best_d) * kSharpnessSlope;
  const float decisive_threshold =
      config_.is_vigilance_enabled
          ? (best_wl >= 0.0f ? config_.decisive_win_q : kDecisiveLossQThreshold)
          : kDecisiveQThreshold;
  const float decisiveness =
      std::max(0.0f, std::fabs(best_wl) - decisive_threshold) *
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

  if (!config_.is_vigilance_enabled) {
    // 4. Baseline symmetric move-session leader WL shift.
    if (edge_states_[best_index].is_initialized &&
        progress.visits_completed_count >= kQShiftMinNodes) {
      log_m += kQShiftWeight *
               std::clamp((std::fabs(best_wl - edge_states_[best_index].q_init) -
                           kQShiftCenter) /
                              kQShiftScale,
                          kQShiftMin, kQShiftMax);
    }
  } else {
    // 4a. Root Q_mm minimax-disagreement watchdog & hard smart-pruning veto.
    float minimax_alarm = 0.0f;
    if (tried_edges[best_index].has_mm_wl &&
        best_visits >= kMinimaxAlarmMinVisits) {
      const float best_mm_wl = tried_edges[best_index].mm_wl;
      const float refutation_gap = best_wl - best_mm_wl;
      float rival_minimax_lead = 0.0f;
      bool has_eligible_rival = false;
      for (size_t i = 0; i < tried_edges.size(); ++i) {
        if (i != best_index && tried_edges[i].has_mm_wl &&
            tried_edges[i].visits >= kMinimaxAlarmMinVisits) {
          const float lead = tried_edges[i].mm_wl - best_mm_wl;
          if (!has_eligible_rival || lead > rival_minimax_lead) {
            has_eligible_rival = true;
            rival_minimax_lead = lead;
          }
        }
      }
      const float gap_alarm = refutation_gap - kMinimaxRefutationGapThreshold;
      const float rival_alarm =
          has_eligible_rival ? (rival_minimax_lead - kMinimaxRivalLeadThreshold)
                             : 0.0f;
      minimax_alarm = std::max({0.0f, gap_alarm, rival_alarm});
    }
    result.minimax_alarm = minimax_alarm;
    if (minimax_alarm > 0.0f) {
      log_m += config_.minimax_alarm_weight *
               std::min(minimax_alarm / kMinimaxAlarmScale,
                        kMinimaxAlarmMaxRatio);
    }
    const bool is_leader_falling =
        edge_states_[best_index].is_initialized &&
        best_visits >= kOverturnMinVisits &&
        (best_wl - edge_states_[best_index].ema_h3) > kLeaderFallingMargin;
    result.is_sp_vetoed = minimax_alarm > 0.0f || is_leader_falling;

    // 4b. Signed cross-move & in-move fallingEval: any positive drop extends
    //     time; when neither dropped, reflect the stronger rise to bank time.
    bool has_eval_drop = false;
    float eval_drop = 0.0f;
    if (prev_move_best_wl_) {
      eval_drop = *prev_move_best_wl_ - best_wl;
      has_eval_drop = true;
    }
    if (edge_states_[best_index].is_initialized &&
        progress.visits_completed_count >= kQShiftMinNodes) {
      const float in_move_drop = edge_states_[best_index].q_init - best_wl;
      if (has_eval_drop) {
        const float max_drop = std::max(eval_drop, in_move_drop);
        eval_drop =
            max_drop > 0.0f ? max_drop : std::min(eval_drop, in_move_drop);
      } else {
        eval_drop = in_move_drop;
      }
      has_eval_drop = true;
    }
    if (has_eval_drop) {
      log_m += std::clamp(config_.falling_eval_weight *
                              ((eval_drop - kFallingEvalCenter) /
                               kFallingEvalScale),
                          kRisingEvalMaxTrim, kFallingEvalMaxBonus);
    }

    // 4c. Dead-draw banker: trim safe high-draw positions to bank clock via
    //     log_pace_.
    const bool is_clear_q_gap =
        best_other_wl && (best_wl - *best_other_wl) > kDeadDrawMinQGap;
    if (best_d > kDeadDrawMinD && is_clear_q_gap && minimax_alarm == 0.0f &&
        eval_drop < kDeadDrawMaxEvalDrop) {
      log_m -= config_.dead_draw_discount;
    }
  }

  result.multiplier = std::clamp(std::exp(static_cast<double>(log_m)),
                                 kMinDiffMult, kMaxDiffMult);
  return result;
}

std::optional<uint64_t> TimeManager::MoveBudget::ComputeRemainingVisitsEstimate(
    const SearchProgress& progress, Clock::time_point now,
    Clock::time_point target_deadline, int64_t elapsed_ms, bool is_q_overturn,
    bool is_sp_vetoed) {
  if (config_.smart_pruning_factor <= 0.0f || progress.root_edges_count == 0 ||
      is_sp_vetoed) {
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

  double effective_spf = static_cast<double>(config_.smart_pruning_factor);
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
  if (last_best_wl_) {
    manager->prev_move_best_wl_ = last_best_wl_;
    manager->prev_move_is_black_to_move_ = is_black_to_move_;
  }
  manager->UpdateEmaNps(visits_completed_count, elapsed_ms);
}

}  // namespace lczero::lc5

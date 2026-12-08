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
#include <cmath>
#include <limits>

#include "chess/uciloop.h"

namespace lczero::lc5 {
namespace {

// Visits to complete before the visit rate is trusted for early stopping.
constexpr uint64_t kSmartPruningMinVisits = 100;
// Visit cushion added when estimating the playout rate so brief early dips do
// not prematurely prune root moves or stop the search (matching classic).
constexpr uint64_t kSmartPruningToleranceVisits = 300;
// Maximum warm-up time after the first completed visit before smart pruning
// may stop the search; scaled down to 1/5 of the move budget for fast games.
constexpr auto kMaxSmartPruningWarmup = std::chrono::milliseconds(200);
constexpr int kSmartPruningWarmupBudgetDivisor = 5;

// Log-logistic median residual moves-to-go parameters and first-move bonus
// (matching classic's LegacyTimeManager).
constexpr double kTimeCurveMidpoint = 51.5;
constexpr double kTimeCurveSteepness = 7.0;
constexpr double kFirstMoveBonus = 1.8;
constexpr double kBookPlyBonus = 0.25;
constexpr int kMaxBookBonusPlies = 12;

double ComputeEstimatedMovesToGo(int game_ply) {
  const double move = std::max(0, game_ply) / 2.0;
  return kTimeCurveMidpoint *
             std::pow(1.0 + 2.0 * std::pow(move / kTimeCurveMidpoint,
                                           kTimeCurveSteepness),
                      1.0 / kTimeCurveSteepness) -
         move;
}

}  // namespace

TimeManager::TimeManager(Config config, const GoParams& params,
                         bool is_black_to_move, int game_ply,
                         bool is_first_move_of_game,
                         Clock::time_point start_time, int64_t saved_time_ms)
    : start_time_(start_time),
      saved_time_ms_(std::max<int64_t>(0, saved_time_ms)) {
  // Compute the budget inline rather than passing `saved_time_ms_` to a helper:
  // GCC 16 `-O3 -flto` IPA-CP folds `MAX_EXPR(saved_time_ms, 0)` pass-throughs
  // to 0.
  if (params.ponder) return;
  if (params.movetime) {
    const int64_t budget_ms =
        std::max<int64_t>(0, *params.movetime - config.move_overhead_ms);
    search_deadline_ = start_time + std::chrono::milliseconds(budget_ms);
    return;
  }
  if (params.infinite) return;
  const auto& remaining_clock_ms =
      is_black_to_move ? params.btime : params.wtime;
  if (!remaining_clock_ms) return;

  has_clock_budget_ = true;
  smart_pruning_factor_ = config.smart_pruning_factor;
  if (*remaining_clock_ms <= config.move_overhead_ms) {
    search_deadline_ = start_time;
    return;
  }

  const int64_t usable_ms = *remaining_clock_ms - config.move_overhead_ms;
  const int64_t banked_ms = std::min(saved_time_ms_, usable_ms);
  const int64_t unbanked_ms = usable_ms - banked_ms;
  const int64_t increment_ms = std::max<int64_t>(
      0, (is_black_to_move ? params.binc : params.winc).value_or(0));

  double moves_to_go = std::max(1.0, ComputeEstimatedMovesToGo(game_ply));
  if (params.movestogo && *params.movestogo > 0 &&
      *params.movestogo < moves_to_go) {
    moves_to_go = static_cast<double>(*params.movestogo);
  }

  // Divide the unbanked clock and future increments over the expected move
  // horizon, apply the empty-graph first-move bonus, then add back banked time
  // saved from earlier moves. The current move's increment arrives after the
  // search finishes.
  double move_time_ms =
      static_cast<double>(unbanked_ms) / moves_to_go +
      static_cast<double>(increment_ms) * (1.0 - 1.0 / moves_to_go);
  if (is_first_move_of_game) {
    const int book_plies = std::clamp(game_ply, 0, kMaxBookBonusPlies);
    move_time_ms *= 1.0 + kFirstMoveBonus + kBookPlyBonus * book_plies;
  }
  const double total_budget_ms = move_time_ms + static_cast<double>(banked_ms);
  const auto clamped_ms = static_cast<int64_t>(
      std::clamp(total_budget_ms, 1.0, static_cast<double>(usable_ms)));
  search_deadline_ = start_time + std::chrono::milliseconds(clamped_ms);
}

std::optional<uint64_t> TimeManager::EstimateRemainingVisits(
    uint64_t visits_completed, Clock::time_point first_visit_time,
    Clock::time_point now) const {
  if (!has_clock_budget_ || smart_pruning_factor_ <= 0.0f) return std::nullopt;
  const auto elapsed = now - first_visit_time;
  const auto warmup = std::min<Clock::duration>(
      kMaxSmartPruningWarmup,
      (*search_deadline_ - start_time_) / kSmartPruningWarmupBudgetDivisor);
  if (visits_completed < kSmartPruningMinVisits || elapsed.count() <= 0 ||
      elapsed < warmup) {
    return std::nullopt;
  }
  if (now >= *search_deadline_) return uint64_t{0};
  const double remaining_visits =
      static_cast<double>(visits_completed + kSmartPruningToleranceVisits) *
      static_cast<double>((*search_deadline_ - now).count()) /
      static_cast<double>(elapsed.count()) / smart_pruning_factor_;
  constexpr double kMaxEstimate =
      static_cast<double>(std::numeric_limits<uint64_t>::max() / 2);
  if (remaining_visits >= kMaxEstimate) {
    return std::numeric_limits<uint64_t>::max() / 2;
  }
  return static_cast<uint64_t>(remaining_visits);
}

bool TimeManager::CanAffordVisits(uint64_t visits_needed,
                                  uint64_t visits_completed,
                                  Clock::time_point first_visit_time,
                                  Clock::time_point now) const {
  const auto remaining_visits =
      EstimateRemainingVisits(visits_completed, first_visit_time, now);
  if (!remaining_visits) return true;
  return visits_needed <= *remaining_visits;
}

int64_t TimeManager::UnusedMs(Clock::time_point stop_time) const {
  if (!has_clock_budget_) return saved_time_ms_;
  return std::max<int64_t>(
      0, std::chrono::duration_cast<std::chrono::milliseconds>(
             *search_deadline_ - stop_time)
             .count());
}

}  // namespace lczero::lc5

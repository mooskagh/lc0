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

// Warm-up duration after the first completed visit before smart pruning trusts
// the measured visit rate (matches classic SmartPruningStopper).
constexpr auto kSmartPruningTolerance = std::chrono::milliseconds(200);
// Additive node cushion for early-search NPS estimates (matches classic).
constexpr uint64_t kSmartPruningToleranceNodes = 300;
// Maximum opening-book plies counted toward the first-move bonus.
constexpr int kMaxBookBonusPlies = 12;

// Median residual moves-to-go under a log-logistic game-length distribution
// (matches classic's LegacyTimeManager).
double ComputeEstimatedMovesToGo(int game_ply, float midpoint,
                                 float steepness) {
  const double move = std::max(0, game_ply) / 2.0;
  const double mid = static_cast<double>(midpoint);
  const double steep = static_cast<double>(steepness);
  return mid * std::pow(1.0 + 2.0 * std::pow(move / mid, steep), 1.0 / steep) -
         move;
}

}  // namespace

TimeManager::TimeManager(Config config, const GoParams& params,
                         bool black_to_move, int game_ply,
                         bool is_first_move_of_game,
                         Clock::time_point start_time, int64_t saved_ms)
    : start_time_(start_time), saved_ms_(std::max<int64_t>(0, saved_ms)) {
  // Compute the budget inline rather than passing `saved_ms_` to a helper:
  // GCC 16 `-O3 -flto` IPA-CP folds `MAX_EXPR(saved_ms, 0)` pass-throughs to 0.
  if (params.ponder) return;
  if (params.movetime) {
    const int64_t budget =
        std::max<int64_t>(0, *params.movetime - config.move_overhead_ms);
    deadline_ = start_time + std::chrono::milliseconds(budget);
    return;
  }
  if (params.infinite) return;
  const auto& remaining = black_to_move ? params.btime : params.wtime;
  if (!remaining) return;

  has_clock_budget_ = true;
  smart_pruning_factor_ = config.smart_pruning_factor;
  if (*remaining <= config.move_overhead_ms) {
    deadline_ = start_time;
    return;
  }

  const int64_t usable_ms = *remaining - config.move_overhead_ms;
  const int64_t increment_ms = std::max<int64_t>(
      0, (black_to_move ? params.binc : params.winc).value_or(0));

  double moves_to_go = std::max(
      1.0, ComputeEstimatedMovesToGo(game_ply, config.time_curve_midpoint,
                                     config.time_curve_steepness));
  if (params.movestogo && *params.movestogo > 0 &&
      *params.movestogo < moves_to_go) {
    moves_to_go = static_cast<double>(*params.movestogo);
  }

  // Total time, including future increments, until the horizon.
  double total_moves_time = std::max(
      0.0, static_cast<double>(usable_ms) +
               static_cast<double>(increment_ms) * (moves_to_go - 1.0));

  // Subtract saved time from planning so it is not double-counted, then add
  // the configured immediate-use fraction back onto this move's budget.
  double time_to_spend_from_saved = 0.0;
  if (saved_ms_ > 0) {
    total_moves_time =
        std::max(0.0, total_moves_time - static_cast<double>(saved_ms_));
    const double spend_fraction =
        std::clamp(static_cast<double>(config.spend_saved_time), 0.0, 1.0);
    time_to_spend_from_saved = static_cast<double>(saved_ms_) * spend_fraction;
    retained_saved_ms_ =
        saved_ms_ - static_cast<int64_t>(time_to_spend_from_saved);
  }

  double this_move_time = total_moves_time / moves_to_go;

  // Add bonus time on the first move of a game (scaling with book length up to
  // 12 plies) to build a reusable search tree.
  if (is_first_move_of_game) {
    const int book_plies = std::clamp(game_ply, 0, kMaxBookBonusPlies);
    this_move_time *= 1.0 + static_cast<double>(config.first_move_bonus) +
                      static_cast<double>(config.book_ply_bonus) * book_plies;
  }

  this_move_time += time_to_spend_from_saved;

  // Cap single-move budget to prevent saved-time snowballing from blowing the
  // clock, while still allowing full usable time when movestogo == 1.
  double max_budget_ms = static_cast<double>(usable_ms);
  if (!params.movestogo || *params.movestogo != 1) {
    const double fraction_cap =
        std::max(static_cast<double>(config.max_move_budget_fraction),
                 1.0 / moves_to_go);
    max_budget_ms =
        std::min(max_budget_ms, static_cast<double>(usable_ms) * fraction_cap);
  }
  max_budget_ms = std::max(1.0, max_budget_ms);

  const auto clamped =
      static_cast<int64_t>(std::clamp(this_move_time, 1.0, max_budget_ms));
  deadline_ = start_time + std::chrono::milliseconds(clamped);
}

std::optional<uint64_t> TimeManager::EstimateRemainingVisits(
    uint64_t visits_done, Clock::time_point now) const {
  if (!has_clock_budget_ || smart_pruning_factor_ <= 0.0f) {
    return std::nullopt;
  }
  if (visits_done == 0) return std::nullopt;
  if (!first_eval_time_) {
    first_eval_time_ = now;
    return std::nullopt;
  }
  if (now < *first_eval_time_ + kSmartPruningTolerance) {
    return std::nullopt;
  }
  const auto elapsed = now - *first_eval_time_;
  if (elapsed.count() <= 0) return std::nullopt;
  if (now >= *deadline_) return 0;

  const double nodes =
      static_cast<double>(visits_done + kSmartPruningToleranceNodes);
  const double remaining =
      nodes * static_cast<double>((*deadline_ - now).count()) /
      static_cast<double>(elapsed.count()) / smart_pruning_factor_;
  if (remaining <= 0.0) return 0;
  if (remaining >= static_cast<double>(std::numeric_limits<uint64_t>::max())) {
    return std::numeric_limits<uint64_t>::max();
  }
  return static_cast<uint64_t>(remaining);
}

bool TimeManager::CanAffordVisits(uint64_t visits, uint64_t visits_done,
                                  Clock::time_point now) const {
  const auto remaining = EstimateRemainingVisits(visits_done, now);
  if (!remaining) return true;
  return visits <= *remaining;
}

int64_t TimeManager::UnusedMs(Clock::time_point stop_time) const {
  if (!has_clock_budget_) return saved_ms_;
  const int64_t remaining_budget_ms = std::max<int64_t>(
      0, std::chrono::duration_cast<std::chrono::milliseconds>(*deadline_ -
                                                               stop_time)
             .count());
  return retained_saved_ms_ + remaining_budget_ms;
}

}  // namespace lczero::lc5

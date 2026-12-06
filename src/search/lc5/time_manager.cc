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

#include "chess/uciloop.h"

namespace lczero::lc5 {
namespace {

// Visits to complete before the visit rate is trusted for early stopping.
constexpr uint64_t kSmartPruningMinVisits = 100;
// Maximum warm-up time after the first completed visit before smart pruning
// may stop the search; scaled down to 1/5 of the move budget for fast games.
constexpr auto kMaxSmartPruningWarmup = std::chrono::milliseconds(200);
constexpr int kSmartPruningWarmupBudgetDivisor = 5;

}  // namespace

TimeManager::TimeManager(Config config, const GoParams& params,
                         bool black_to_move, Clock::time_point start_time,
                         int64_t saved_ms)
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

  clock_budget_ = true;
  smart_pruning_factor_ = config.smart_pruning_factor;
  if (*remaining <= config.move_overhead_ms) {
    deadline_ = start_time;
    return;
  }

  const int64_t usable = *remaining - config.move_overhead_ms;
  const int64_t banked = std::min(saved_ms_, usable);
  const int64_t remaining_for_future = usable - banked;
  const int64_t increment = std::max<int64_t>(
      0, (black_to_move ? params.binc : params.winc).value_or(0));
  long double fraction = config.alphazero_time_pct / 100.0L;
  if (params.movestogo && *params.movestogo > 0) {
    fraction = std::max(fraction, 1.0L / *params.movestogo);
  }
  // Divide the unbanked clock and future increments over the implied move
  // horizon, then add back the banked time saved from earlier moves.
  // The current move's increment is only received after we finish searching.
  const long double budget =
      remaining_for_future * fraction + increment * (1 - fraction) + banked;
  const auto clamped = static_cast<int64_t>(
      std::clamp(budget, 1.0L, static_cast<long double>(usable)));
  deadline_ = start_time + std::chrono::milliseconds(clamped);
}

bool TimeManager::CanAffordVisits(uint64_t visits, uint64_t visits_done,
                                  Clock::time_point first_visit_time,
                                  Clock::time_point now) const {
  if (!clock_budget_ || smart_pruning_factor_ <= 0.0f) return true;
  const auto elapsed = now - first_visit_time;
  const auto warmup = std::min<Clock::duration>(
      kMaxSmartPruningWarmup,
      (*deadline_ - start_time_) / kSmartPruningWarmupBudgetDivisor);
  if (visits_done < kSmartPruningMinVisits || elapsed.count() <= 0 ||
      elapsed < warmup) {
    return true;
  }
  const double remaining = static_cast<double>(visits_done) *
                           (*deadline_ - now).count() / elapsed.count() /
                           smart_pruning_factor_;
  return visits <= remaining;
}

int64_t TimeManager::UnusedMs(Clock::time_point stop_time) const {
  if (!clock_budget_) return saved_ms_;
  return std::max<int64_t>(
      0, std::chrono::duration_cast<std::chrono::milliseconds>(*deadline_ -
                                                               stop_time)
             .count());
}

}  // namespace lczero::lc5

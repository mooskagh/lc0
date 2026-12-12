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

#pragma once

#include <chrono>
#include <cstdint>
#include <optional>
#include <utility>

namespace lczero {

struct GoParams;

namespace lc5 {

// Game-scoped time manager: owns cross-move state (such as banked unused time)
// and allocates a MoveBudget for each search.
class TimeManager {
 public:
  struct Config {
    int64_t move_overhead_ms;
    // Remaining visits are divided by this when deciding whether the best
    // root move can still be overtaken; 0 disables early stopping.
    float smart_pruning_factor;
  };
  using Clock = std::chrono::steady_clock;

  // Move-scoped budget for a single search. Must not outlive the TimeManager
  // that created it. Default-constructed MoveBudget is unbounded.
  class MoveBudget {
   public:
    MoveBudget() = default;
    MoveBudget(const MoveBudget&) = delete;
    MoveBudget& operator=(const MoveBudget&) = delete;
    MoveBudget(MoveBudget&& other) noexcept
        : manager_(std::exchange(other.manager_, nullptr)),
          start_time_(other.start_time_),
          search_deadline_(other.search_deadline_),
          has_clock_budget_(other.has_clock_budget_),
          smart_pruning_factor_(other.smart_pruning_factor_) {}
    MoveBudget& operator=(MoveBudget&& other) noexcept {
      if (this != &other) {
        manager_ = std::exchange(other.manager_, nullptr);
        start_time_ = other.start_time_;
        search_deadline_ = other.search_deadline_;
        has_clock_budget_ = other.has_clock_budget_;
        smart_pruning_factor_ = other.smart_pruning_factor_;
      }
      return *this;
    }

    // When the search must stop; nullopt if only an external stop ends it.
    const std::optional<Clock::time_point>& deadline() const {
      return search_deadline_;
    }
    bool ShouldStop(Clock::time_point now) const {
      return search_deadline_ && now >= *search_deadline_;
    }
    // Estimated remaining visits before the deadline, at the rate of
    // `visits_completed` (plus classic's 300-visit tolerance cushion) since
    // `first_visit_time` divided by the smart pruning factor; nullopt if there
    // is no reliable estimate yet.
    std::optional<uint64_t> EstimateRemainingVisits(
        uint64_t visits_completed, Clock::time_point first_visit_time,
        Clock::time_point now) const;
    // Records when the search ended so the owning TimeManager can update its
    // cross-move state (e.g. bank unused clock budget). Safe to call at most
    // once; no-op for non-clock or default-constructed budgets.
    void Finish(Clock::time_point stop_time);

   private:
    friend class TimeManager;
    MoveBudget(TimeManager* manager, Clock::time_point start_time,
               std::optional<Clock::time_point> search_deadline,
               bool has_clock_budget, float smart_pruning_factor)
        : manager_(manager),
          start_time_(start_time),
          search_deadline_(search_deadline),
          has_clock_budget_(has_clock_budget),
          smart_pruning_factor_(smart_pruning_factor) {}

    TimeManager* manager_ = nullptr;
    Clock::time_point start_time_{};
    std::optional<Clock::time_point> search_deadline_;
    // True when the budget was allocated from the clock (not movetime, ponder,
    // or infinite).
    bool has_clock_budget_ = false;
    float smart_pruning_factor_ = 0.0f;
  };

  // Resets cross-move state for a new game.
  void Reset() { saved_time_ms_ = 0; }

  // Allocates a budget for one search.
  // `game_ply`: 0-based ply of the root position.
  // `is_first_move_of_game`: true when starting with an empty search graph,
  // adding a first-move and opening-book bonus to build an initial tree.
  MoveBudget StartMove(Config config, const GoParams& params,
                       bool is_black_to_move, int game_ply,
                       bool is_first_move_of_game,
                       Clock::time_point start_time);

 private:
  // Unused time banked from earlier clock-budgeted moves in the current game.
  int64_t saved_time_ms_ = 0;
};

}  // namespace lc5
}  // namespace lczero

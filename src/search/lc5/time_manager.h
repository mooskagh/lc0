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
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace lczero {

struct GoParams;

namespace lc5 {

// Game-scoped adaptive pacing time manager: owns cross-move pacing and NPS
// state and allocates a MoveBudget for each search.
class TimeManager {
 public:
  // Per-edge root search statistics from the root side-to-move's perspective.
  struct RootEdgeSummary {
    uint32_t visits = 0;
    // Expected win-loss in [-1, 1] (higher is better for root).
    float wl = 0.0f;
    float d = 0.0f;  // Draw probability in [0, 1].
    // Implicit-minimax win-loss in [-1, 1] (valid when `has_mm_wl` is true).
    float mm_wl = 0.0f;
    bool has_mm_wl = false;
  };

  struct Config {
    int64_t move_overhead_ms = 200;
    // Remaining visits are divided by this when deciding whether the best
    // root move can still be overtaken; 0 disables smart pruning.
    float smart_pruning_factor = 1.33f;
    // Tactical-vigilance time management extensions; when false, behavior is
    // bit-identical to the baseline adaptive pacing controller.
    bool is_vigilance_enabled = true;
    float minimax_alarm_weight = 0.50f;
    float falling_eval_weight = 0.60f;
    float dead_draw_discount = 0.35f;
    float decisive_win_q = 0.68f;
  };
  using Clock = std::chrono::steady_clock;

  // Snapshot of search progress supplied on each controller tick.
  struct SearchProgress {
    uint64_t reused_root_visits_count = 0;
    uint64_t visits_completed_count = 0;
    uint64_t batches_completed_count = 0;
    size_t root_edges_count = 0;
    // Tried root edges in the root node's immutable legal-edge index order
    // (`0 .. tried.size() - 1`). Untried edges implicitly have 0 visits.
    std::span<const RootEdgeSummary> tried_edges{};
  };

  // Controller-tick result returned by MoveBudget::Update.
  struct BudgetUpdate {
    bool is_time_up = false;
    // Estimated remaining visits before the current target/deadline divided by
    // the effective smart pruning factor; nullopt when smart pruning is
    // disabled or not yet ready to estimate.
    std::optional<uint64_t> remaining_visits_estimate;
    // Current hard or dynamic target deadline for controller wakeup scheduling;
    // nullopt if unbounded.
    std::optional<Clock::time_point> next_deadline;
  };

  // Move-scoped budget for a single search. Must not outlive the TimeManager
  // that created it. Default-constructed MoveBudget is unbounded.
  class MoveBudget {
   public:
    MoveBudget() = default;
    MoveBudget(const MoveBudget&) = delete;
    MoveBudget& operator=(const MoveBudget&) = delete;
    MoveBudget(MoveBudget&&) noexcept = default;
    MoveBudget& operator=(MoveBudget&&) noexcept = default;

    bool ShouldStop(Clock::time_point now) const {
      return hard_deadline_ && now >= *hard_deadline_;
    }
    // Evaluates dynamic target time, hard cap, and smart-pruning remaining
    // visit estimate for the current controller tick.
    BudgetUpdate Update(const SearchProgress& progress, Clock::time_point now);
    // Records when the search committed its best move so the owning TimeManager
    // can update cross-move state (first-move flag, log-pace, EMA NPS). Safe to
    // call at most once; no-op for non-clock or default-constructed budgets.
    void Finish(Clock::time_point stop_time, uint64_t visits_completed_count);

   private:
    friend class TimeManager;

    enum class Mode : uint8_t {
      kUnbounded,
      kFixedMovetime,
      kFirstMove,
      kAdaptive,
    };

    struct ManagerRef {
      TimeManager* ptr = nullptr;
      ManagerRef() = default;
      explicit ManagerRef(TimeManager* manager) : ptr(manager) {}
      ManagerRef(const ManagerRef&) = delete;
      ManagerRef& operator=(const ManagerRef&) = delete;
      ManagerRef(ManagerRef&& other) noexcept
          : ptr(std::exchange(other.ptr, nullptr)) {}
      ManagerRef& operator=(ManagerRef&& other) noexcept {
        if (this != &other) ptr = std::exchange(other.ptr, nullptr);
        return *this;
      }
    };

    struct EdgeEmaState {
      uint32_t prev_visits_count = 0;
      float prev_wl = 0.0f;
      float ema_h3 = 0.0f;
      float q_init = 0.0f;
      bool is_initialized = false;
    };

    struct DifficultyResult {
      double multiplier = 1.0;
      bool is_q_overturn = false;
      bool is_sp_vetoed = false;
      float minimax_alarm = 0.0f;
    };

    MoveBudget(Mode mode, TimeManager* manager, Config config,
               bool is_black_to_move, std::optional<float> prev_move_best_wl,
               Clock::time_point start_time, Clock::time_point hard_deadline,
               int64_t hard_cap_ms, double fair_move_ms,
               double nom_target_base_ms, int64_t sp_tolerance_ms)
        : mode_(mode),
          manager_(manager),
          config_(config),
          is_black_to_move_(is_black_to_move),
          prev_move_best_wl_(prev_move_best_wl),
          start_time_(start_time),
          hard_deadline_(hard_deadline),
          hard_cap_ms_(hard_cap_ms),
          fair_move_ms_(fair_move_ms),
          nom_target_base_ms_(nom_target_base_ms),
          sp_tolerance_ms_(sp_tolerance_ms) {}

    void RecordLastBestWl(std::span<const RootEdgeSummary> tried_edges);
    void UpdateBatchEma(std::span<const RootEdgeSummary> tried_edges);
    DifficultyResult ComputeDifficultyMultiplier(
        const SearchProgress& progress, int64_t elapsed_ms);
    std::optional<uint64_t> ComputeRemainingVisitsEstimate(
        const SearchProgress& progress, Clock::time_point now,
        Clock::time_point target_deadline, int64_t elapsed_ms,
        bool is_q_overturn, bool is_sp_vetoed);

    Mode mode_ = Mode::kUnbounded;
    // Non-null only for an unfinished timed-game budget (kFirstMove or
    // kAdaptive).
    ManagerRef manager_;
    Config config_{};
    bool is_black_to_move_ = false;
    std::optional<float> prev_move_best_wl_;
    Clock::time_point start_time_{};
    std::optional<Clock::time_point> hard_deadline_;
    int64_t hard_cap_ms_ = 0;
    double fair_move_ms_ = 0.0;
    double nom_target_base_ms_ = 0.0;
    int64_t sp_tolerance_ms_ = 0;

    // Per-move dynamic state (accessed on the controller thread only).
    std::optional<Clock::time_point> first_visit_time_;
    std::vector<EdgeEmaState> edge_states_;
    std::optional<size_t> initial_best_edge_index_;
    bool is_leader_flipped_ = false;
    std::optional<float> last_best_wl_;
    std::optional<int64_t> overtime_deadline_ms_;
  };

  TimeManager();

  // Resets cross-move state for a new game.
  void Reset();

  // Allocates a budget for one search without mutating cross-move state;
  // state updates commit only when MoveBudget::Finish() is called.
  // `game_ply`: 0-based ply of the root position.
  MoveBudget StartMove(Config config, const GoParams& params,
                       bool is_black_to_move, int game_ply,
                       Clock::time_point start_time);

 private:
  void UpdateEmaNps(uint64_t visits_completed_count, int64_t elapsed_ms);

  bool is_first_move_of_game_ = true;
  double log_pace_ = 0.0;
  double ema_nps_ = 0.0;
  std::optional<float> prev_move_best_wl_;
  bool prev_move_is_black_to_move_ = false;
};

}  // namespace lc5
}  // namespace lczero

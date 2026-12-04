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

#include <gtest/gtest.h>

#include <algorithm>

#include "chess/uciloop.h"

namespace lczero::lc5 {
namespace {

using Clock = std::chrono::steady_clock;
using std::chrono::milliseconds;
using std::chrono::nanoseconds;

constexpr TimeManager::Config kConfig{.move_overhead_ms = 200,
                                      .alphazero_time_pct = 3.0f,
                                      .smart_pruning_factor = 1.33f};
const Clock::time_point kStart{std::chrono::seconds(10)};

int64_t BudgetMs(const TimeManager& manager) {
  EXPECT_TRUE(manager.deadline().has_value());
  return std::chrono::duration_cast<milliseconds>(*manager.deadline() - kStart)
      .count();
}

void ExpectDeadline(const GoParams& params, bool black_to_move,
                    int64_t budget_ms, TimeManager::Config config = kConfig,
                    int game_ply = 0, bool is_first_move_of_game = false,
                    int64_t saved_ms = 0) {
  const TimeManager manager(config, params, black_to_move, game_ply,
                            is_first_move_of_game, kStart, saved_ms);
  const auto deadline = kStart + milliseconds(budget_ms);
  EXPECT_EQ(manager.deadline(), deadline);
  EXPECT_FALSE(manager.ShouldStop(deadline - nanoseconds(1)));
  for (const auto now : {deadline, deadline + nanoseconds(1),
                         deadline + std::chrono::hours(1)}) {
    EXPECT_TRUE(manager.ShouldStop(now));
  }
  EXPECT_EQ(manager.ShouldStop(kStart), budget_ms <= 0);
}

void ExpectNoDeadline(const GoParams& params, bool black_to_move) {
  const TimeManager manager(kConfig, params, black_to_move, /*game_ply=*/0,
                            /*is_first_move_of_game=*/false, kStart, 0);
  for (const auto now :
       {kStart - nanoseconds(1), kStart, kStart + std::chrono::hours(24)}) {
    EXPECT_FALSE(manager.ShouldStop(now));
  }
  EXPECT_EQ(manager.deadline(), std::nullopt);
}

TEST(Lc5TimeManagerTest, ComputesBudgetFromActiveClock) {
  // At ply 0, moves_to_go = 51.5: 10000 / 51.5 = 194, 5000 / 51.5 = 97.
  GoParams params{.wtime = 10200, .btime = 5200};
  ExpectDeadline(params, false, 194);
  ExpectDeadline(params, true, 97);
}

TEST(Lc5TimeManagerTest, LogLogisticCurveAllocatesMoreInMiddlegame) {
  const GoParams params{.wtime = 10200};
  const TimeManager opening(kConfig, params, false, /*game_ply=*/0, false,
                            kStart, 0);
  const TimeManager early(kConfig, params, false, /*game_ply=*/20, false,
                          kStart, 0);
  const TimeManager middlegame(kConfig, params, false, /*game_ply=*/80, false,
                               kStart, 0);
  const TimeManager late(kConfig, params, false, /*game_ply=*/100, false,
                         kStart, 0);
  EXPECT_LT(BudgetMs(opening), BudgetMs(early));
  EXPECT_LT(BudgetMs(early), BudgetMs(middlegame));
  EXPECT_LT(BudgetMs(middlegame), BudgetMs(late));
  // At ply 100, moves_to_go is ~9.1 -> ~1099 ms out of 10000 ms usable.
  EXPECT_NEAR(BudgetMs(late), 1099, 5);
}

TEST(Lc5TimeManagerTest, FirstMoveBonusScalesWithBookPliesAndMatchesClassic) {
  // 8+0.08 STC out of an 8-ply UHO book: classic budgets ~1164 ms.
  const GoParams stc{.wtime = 8000, .winc = 80};
  const TimeManager first_ply8(kConfig, stc, false, /*game_ply=*/8,
                               /*is_first_move_of_game=*/true, kStart, 0);
  const TimeManager later_ply8(kConfig, stc, false, /*game_ply=*/8,
                               /*is_first_move_of_game=*/false, kStart, 0);
  EXPECT_NEAR(BudgetMs(first_ply8), 1164, 5);
  EXPECT_NEAR(BudgetMs(later_ply8), 242, 2);

  // 12-ply book gets a larger bonus than 8-ply, and plies beyond 12 are capped.
  const TimeManager first_ply12(kConfig, stc, false, /*game_ply=*/12,
                                /*is_first_move_of_game=*/true, kStart, 0);
  EXPECT_GT(BudgetMs(first_ply12), BudgetMs(first_ply8));
  EXPECT_NEAR(BudgetMs(first_ply12), 1448, 5);

  // Verify book ply bonus itself is capped at 12 plies (ratio to non-first
  // move is identical at ply 12 and ply 20).
  const TimeManager first_ply20(kConfig, GoParams{.wtime = 40200}, false,
                                /*game_ply=*/20,
                                /*is_first_move_of_game=*/true, kStart, 0);
  const TimeManager later_ply20(kConfig, GoParams{.wtime = 40200}, false,
                                /*game_ply=*/20,
                                /*is_first_move_of_game=*/false, kStart, 0);
  // Multiplier = 1 + 1.8 + 0.25 * 12 = 5.8.
  EXPECT_NEAR(static_cast<double>(BudgetMs(first_ply20)) /
                  static_cast<double>(BudgetMs(later_ply20)),
              5.8, 0.02);
}

TEST(Lc5TimeManagerTest, IncludesOnlyActiveSideIncrement) {
  // At ply 0, moves_to_go = 51.5:
  // white: (10000 + 100 * 50.5) / 51.5 = 292
  // black: (5000 + 200 * 50.5) / 51.5 = 293
  GoParams params{.wtime = 10200, .btime = 5200, .winc = 100, .binc = 200};
  ExpectDeadline(params, false, 292);
  ExpectDeadline(params, true, 293);
  params.winc = -100;
  ExpectDeadline(params, false, 194);
  params.binc = -200;
  ExpectDeadline(params, true, 97);
}

TEST(Lc5TimeManagerTest, HonorsShorterMovesToGoHorizon) {
  // With movestogo = 4: (4000 + 100 * 3) / 4 = 1075.
  GoParams params{.wtime = 4200, .winc = 100, .movestogo = 4};
  ExpectDeadline(params, false, 1075);
  // With movestogo = 1: full usable clock (4000) is allowed.
  params.movestogo = 1;
  ExpectDeadline(params, false, 4000);
  // Non-positive or larger-than-estimated movestogo falls back to curve.
  // At ply 0: (4000 + 100 * 50.5) / 51.5 = 175.
  for (int moves : {0, -1, 100}) {
    SCOPED_TRACE(moves);
    params.movestogo = moves;
    ExpectDeadline(params, false, 175);
  }
}

TEST(Lc5TimeManagerTest, CapsBudgetAndPreservesOverhead) {
  // Single-move cap is 42% of usable (100 * 0.42f truncates to 41) when
  // movestogo != 1.
  ExpectDeadline(GoParams{.wtime = 300, .winc = 10000}, false, 41);
  ExpectDeadline(GoParams{.wtime = 201, .winc = 80}, false, 1);
  ExpectDeadline(GoParams{.wtime = 201}, false, 1);
  for (int64_t remaining : {200, 100, 0, -100}) {
    SCOPED_TRACE(remaining);
    ExpectDeadline(GoParams{.wtime = remaining, .winc = 80}, false, 0);
  }
}

TEST(Lc5TimeManagerTest, StcAndLtcGamesNeverFlag) {
  struct TimeControl {
    int64_t initial_ms;
    int64_t inc_ms;
    int64_t smart_prune_after_ms;
  };
  for (const TimeControl tc :
       {TimeControl{8000, 80, 0}, TimeControl{8000, 80, 120},
        TimeControl{40000, 400, 0}, TimeControl{40000, 400, 250}}) {
    SCOPED_TRACE(tc.initial_ms);
    SCOPED_TRACE(tc.smart_prune_after_ms);
    GoParams params{.wtime = tc.initial_ms, .winc = tc.inc_ms};
    int64_t saved_ms = 0;
    for (int move = 0; move < 200; ++move) {
      const int game_ply = 8 + 2 * move;
      const TimeManager manager(kConfig, params, false, game_ply,
                                /*is_first_move_of_game=*/move == 0, kStart,
                                saved_ms);
      ASSERT_FALSE(manager.ShouldStop(kStart));
      ASSERT_TRUE(manager.deadline().has_value());
      const int64_t budget = BudgetMs(manager);
      const int64_t usable = *params.wtime - kConfig.move_overhead_ms;
      EXPECT_GE(budget, 1);
      EXPECT_LE(budget, usable);
      // Single-move budget never blows more than 42% of usable clock.
      EXPECT_LE(budget,
                std::max<int64_t>(1, static_cast<int64_t>(usable * 0.42)));
      const int64_t spent = tc.smart_prune_after_ms > 0
                                ? std::min(budget, tc.smart_prune_after_ms)
                                : budget;
      saved_ms = manager.UnusedMs(kStart + milliseconds(spent));
      *params.wtime += *params.winc - spent;
      ASSERT_GT(*params.wtime, kConfig.move_overhead_ms);
    }
  }
}

TEST(Lc5TimeManagerTest, RequiresActiveSideClock) {
  ExpectNoDeadline(GoParams{}, false);
  ExpectNoDeadline(GoParams{}, true);
  ExpectNoDeadline(GoParams{.btime = 1000, .winc = 100}, false);
  ExpectNoDeadline(GoParams{.wtime = 1000, .binc = 100}, true);
}

TEST(Lc5TimeManagerTest, ExplicitMovetimeMinusOverheadWinsOverClocks) {
  for (bool black_to_move : {false, true}) {
    for (int64_t movetime : {500, 201, 200, 1, 0, -1, -500}) {
      SCOPED_TRACE(black_to_move);
      SCOPED_TRACE(movetime);
      const int64_t budget = std::max<int64_t>(0, movetime - 200);
      ExpectDeadline(GoParams{.movetime = movetime}, black_to_move, budget);
      ExpectDeadline(GoParams{.wtime = 0,
                              .btime = 0,
                              .winc = 10000,
                              .binc = 10000,
                              .movestogo = 1,
                              .movetime = movetime},
                     black_to_move, budget);
      ExpectDeadline(GoParams{.movetime = movetime}, black_to_move,
                     std::max<int64_t>(0, movetime),
                     {.move_overhead_ms = 0,
                      .alphazero_time_pct = 3.0f,
                      .smart_pruning_factor = 1.33f});
    }
  }
}

TEST(Lc5TimeManagerTest, InfiniteSuppressesOnlyClockAllocation) {
  for (bool black_to_move : {false, true}) {
    for (int64_t remaining : {0, 10000}) {
      SCOPED_TRACE(black_to_move);
      SCOPED_TRACE(remaining);
      GoParams params{.wtime = remaining, .btime = remaining, .infinite = true};
      ExpectNoDeadline(params, black_to_move);
      for (int64_t movetime : {500, 0, -1}) {
        SCOPED_TRACE(movetime);
        params.movetime = movetime;
        ExpectDeadline(params, black_to_move,
                       std::max<int64_t>(0, movetime - 200));
      }
    }
  }
}

TEST(Lc5TimeManagerTest, PonderSuppressesAllTimeLimits) {
  for (bool black_to_move : {false, true}) {
    for (bool infinite : {false, true}) {
      for (int64_t remaining : {0, 10000}) {
        for (const std::optional<int64_t> movetime :
             {std::optional<int64_t>{}, std::optional<int64_t>{500},
              std::optional<int64_t>{0}, std::optional<int64_t>{-1}}) {
          SCOPED_TRACE(black_to_move);
          SCOPED_TRACE(infinite);
          SCOPED_TRACE(remaining);
          SCOPED_TRACE(movetime.value_or(-2));
          ExpectNoDeadline(GoParams{.wtime = remaining,
                                    .btime = remaining,
                                    .movetime = movetime,
                                    .infinite = infinite,
                                    .ponder = true},
                           black_to_move);
        }
      }
    }
  }
}

TEST(Lc5TimeManagerTest, NodeParametersDoNotAffectTimePolicy) {
  for (int nodes : {-1, 0, 1, 1000}) {
    SCOPED_TRACE(nodes);
    ExpectNoDeadline(GoParams{.nodes = nodes}, false);
    ExpectDeadline(GoParams{.wtime = 10200, .nodes = nodes}, false, 194);
    ExpectDeadline(GoParams{.nodes = nodes, .movetime = 500}, false, 300);
    ExpectNoDeadline(GoParams{.wtime = 0, .nodes = nodes, .infinite = true},
                     false);
    ExpectDeadline(
        GoParams{.wtime = 0, .nodes = nodes, .movetime = 500, .infinite = true},
        false, 300);
    ExpectNoDeadline(
        GoParams{.wtime = 0, .nodes = nodes, .movetime = 0, .ponder = true},
        false);
  }
}

TEST(Lc5TimeManagerTest, SuppliedStartTimeChargesPreparation) {
  const TimeManager manager(kConfig, GoParams{.movetime = 700}, false, 0, false,
                            kStart, 0);
  EXPECT_FALSE(manager.ShouldStop(kStart + milliseconds(499)));
  EXPECT_EQ(manager.deadline(), kStart + milliseconds(500));
  EXPECT_TRUE(manager.ShouldStop(kStart + milliseconds(600)));
}

TEST(Lc5TimeManagerTest, SavedTimeSubtractedBeforeSplitAndCapped) {
  // Usable 10000, ply 0 (moves_to_go = 51.5), saved 400:
  // (10000 - 400) / 51.5 + 400 = 186.4 + 400 = 586 (not 194 + 400 = 594).
  ExpectDeadline(GoParams{.wtime = 10200}, false, 586, kConfig, 0, false, 400);

  // Huge saved_ms is capped at 42% of usable clock (10000 * 0.42f -> 4199 ms).
  ExpectDeadline(GoParams{.wtime = 10200}, false, 4199, kConfig, 0, false,
                 9000);

  // Movetime ignores saved_ms.
  const TimeManager movetime(kConfig, GoParams{.movetime = 700}, false, 0,
                             false, kStart, 400);
  EXPECT_EQ(movetime.deadline(), kStart + milliseconds(500));
}

TEST(Lc5TimeManagerTest, SavedTimeIsKeptWithoutClockBudget) {
  for (const GoParams& params : {GoParams{.wtime = 10200, .ponder = true},
                                 GoParams{.wtime = 10200, .infinite = true},
                                 GoParams{.wtime = 10200, .movetime = 700},
                                 GoParams{.nodes = 100}, GoParams{}}) {
    const TimeManager manager(kConfig, params, false, 0, false, kStart, 400);
    EXPECT_EQ(manager.UnusedMs(kStart + milliseconds(10)), 400);
    EXPECT_EQ(manager.UnusedMs(kStart + std::chrono::hours(1)), 400);
  }
}

TEST(Lc5TimeManagerTest, UnusedTimeIsRestOfClockBudget) {
  // Budget = 586 ms (usable 10000, ply 0, saved 400).
  const TimeManager manager(kConfig, GoParams{.wtime = 10200}, false, 0, false,
                            kStart, 400);
  EXPECT_EQ(manager.UnusedMs(kStart), 586);
  EXPECT_EQ(manager.UnusedMs(kStart + milliseconds(536)), 50);
  EXPECT_EQ(manager.UnusedMs(kStart + milliseconds(586)), 0);
  EXPECT_EQ(manager.UnusedMs(kStart + milliseconds(800)), 0);
}

TEST(Lc5TimeManagerTest, AnyVisitsAffordableWithoutEstimate) {
  const auto now = kStart + milliseconds(500);
  for (const GoParams& params :
       {GoParams{.wtime = 10200, .ponder = true},
        GoParams{.wtime = 10200, .infinite = true},
        GoParams{.wtime = 10200, .movetime = 700}, GoParams{}}) {
    const TimeManager manager(kConfig, params, false, 0, false, kStart, 0);
    EXPECT_EQ(manager.EstimateRemainingVisits(1000, now), std::nullopt);
    EXPECT_TRUE(manager.CanAffordVisits(1'000'000, 1000, now));
  }
  TimeManager::Config disabled = kConfig;
  disabled.smart_pruning_factor = 0.0f;
  const TimeManager manager(disabled, GoParams{.wtime = 10200}, false, 0, false,
                            kStart, 0);
  EXPECT_TRUE(
      manager.CanAffordVisits(1'000'000, 1000, kStart + milliseconds(10)));
  EXPECT_TRUE(manager.CanAffordVisits(1'000'000, 1000, now));
}

TEST(Lc5TimeManagerTest, SmartPruningWaitsForWarmupAndExcludesStartupLatency) {
  TimeManager::Config config = kConfig;
  config.smart_pruning_factor = 2.0f;
  // movestogo = 1 gives an exact 1000 ms budget.
  const TimeManager manager(config, GoParams{.wtime = 1200, .movestogo = 1},
                            false, 0, false, kStart, 0);
  ASSERT_EQ(BudgetMs(manager), 1000);

  // Zero completed visits does not start the warm-up timer.
  EXPECT_TRUE(manager.CanAffordVisits(1'000'000, 0, kStart + milliseconds(10)));

  // First completed visit at +100 ms records first_eval_time_ = kStart + 100 ms
  // (e.g. startup/first-batch delay) and does not prune.
  EXPECT_TRUE(
      manager.CanAffordVisits(1'000'000, 16, kStart + milliseconds(100)));

  // Even with a large tree-reuse visit lead (1000) and 100+ visits done during
  // the 200 ms warm-up window, smart pruning must NOT insta-stop.
  EXPECT_TRUE(manager.CanAffordVisits(1000, 100, kStart + milliseconds(130)));
  EXPECT_TRUE(
      manager.CanAffordVisits(1'000'000, 500, kStart + milliseconds(299)));

  // At +300 ms (200 ms after first_eval_time_), 700 ms remain.
  // Effective nodes = 1000 + 300 (tolerance) = 1300 over 200 ms elapsed:
  // remaining = 1300 * (700 / 200) / 2.0 = 2275.
  const auto after_warmup = kStart + milliseconds(300);
  EXPECT_EQ(manager.EstimateRemainingVisits(1000, after_warmup), 2275u);
  EXPECT_TRUE(manager.CanAffordVisits(2275, 1000, after_warmup));
  EXPECT_FALSE(manager.CanAffordVisits(2276, 1000, after_warmup));

  // At or past the deadline, remaining visits is 0.
  EXPECT_EQ(manager.EstimateRemainingVisits(1000, kStart + milliseconds(1000)),
            0u);
  EXPECT_TRUE(manager.CanAffordVisits(0, 1000, kStart + milliseconds(1000)));
  EXPECT_FALSE(manager.CanAffordVisits(1, 1000, kStart + milliseconds(1000)));
}

}  // namespace
}  // namespace lczero::lc5

int main(int argc, char** argv) {
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}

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
                                      .smart_pruning_factor = 1.33f};
const Clock::time_point kStart{std::chrono::seconds(10)};

int64_t BudgetMs(const TimeManager& manager) {
  EXPECT_TRUE(manager.deadline().has_value());
  return std::chrono::duration_cast<milliseconds>(*manager.deadline() - kStart)
      .count();
}

void ExpectDeadline(const GoParams& params, bool is_black_to_move,
                    int64_t budget_ms, TimeManager::Config config = kConfig,
                    int game_ply = 0, bool is_first_move_of_game = false,
                    int64_t saved_time_ms = 0) {
  const TimeManager manager(config, params, is_black_to_move, game_ply,
                            is_first_move_of_game, kStart, saved_time_ms);
  const auto deadline = kStart + milliseconds(budget_ms);
  EXPECT_EQ(manager.deadline(), deadline);
  EXPECT_FALSE(manager.ShouldStop(deadline - nanoseconds(1)));
  for (const auto now : {deadline, deadline + nanoseconds(1),
                         deadline + std::chrono::hours(1)}) {
    EXPECT_TRUE(manager.ShouldStop(now));
  }
  EXPECT_EQ(manager.ShouldStop(kStart), budget_ms <= 0);
}

void ExpectNoDeadline(const GoParams& params, bool is_black_to_move) {
  const TimeManager manager(kConfig, params, is_black_to_move, /*game_ply=*/0,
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

TEST(Lc5TimeManagerTest, MoveOverheadConfigurationIsUsed) {
  constexpr TimeManager::Config config{.move_overhead_ms = 100,
                                       .smart_pruning_factor = 1.33f};
  ExpectDeadline(GoParams{.wtime = 4100, .movestogo = 4}, false, 1000, config);
  ExpectDeadline(GoParams{.wtime = 50}, false, 0, config);
  ExpectDeadline(GoParams{.wtime = 400, .movestogo = 1}, false, 400,
                 {.move_overhead_ms = 0, .smart_pruning_factor = 1.33f});
}

TEST(Lc5TimeManagerTest, LogLogisticCurveIncreasesShareThroughMiddlegame) {
  const GoParams params{.wtime = 10200};
  const int64_t ply0 =
      BudgetMs(TimeManager(kConfig, params, false, 0, false, kStart, 0));
  const int64_t ply40 =
      BudgetMs(TimeManager(kConfig, params, false, 40, false, kStart, 0));
  const int64_t ply70 =
      BudgetMs(TimeManager(kConfig, params, false, 70, false, kStart, 0));
  const int64_t ply90 =
      BudgetMs(TimeManager(kConfig, params, false, 90, false, kStart, 0));
  const int64_t ply120 =
      BudgetMs(TimeManager(kConfig, params, false, 120, false, kStart, 0));

  EXPECT_EQ(ply0, 194);
  EXPECT_LT(ply0, ply40);
  EXPECT_LT(ply40, ply70);
  EXPECT_LT(ply70, ply90);
  EXPECT_LT(ply90, ply120);
  EXPECT_LE(ply120, 10000);

  // Negative plies clamp to ply 0; very deep endgames stay positive and
  // bounded.
  ExpectDeadline(params, false, 194, kConfig, /*game_ply=*/-5);
  const int64_t ply400 =
      BudgetMs(TimeManager(kConfig, params, false, 400, false, kStart, 0));
  EXPECT_GT(ply400, 0);
  EXPECT_LE(ply400, 10000);
}

TEST(Lc5TimeManagerTest, FirstMoveAndBookPlyBonusApplyOnlyOnEmptyGraph) {
  const GoParams params{.wtime = 10200};
  // Ply 0 first move: (10000 / 51.5) * (1 + 1.8) = 543.68 -> 543.
  ExpectDeadline(params, false, 543, kConfig, /*game_ply=*/0,
                 /*is_first_move_of_game=*/true);
  // Ply 8 (4-move book): (10000 / 47.5) * (1 + 1.8 + 0.25 * 8 = 4.8) = 1010.5.
  ExpectDeadline(params, false, 1010, kConfig, /*game_ply=*/8,
                 /*is_first_move_of_game=*/true);
  ExpectDeadline(params, false, 210, kConfig, /*game_ply=*/8,
                 /*is_first_move_of_game=*/false);
  // Ply 12 (6-move book): (10000 / 45.5) * (1 + 1.8 + 0.25 * 12 = 5.8) =
  // 1274.7.
  ExpectDeadline(params, false, 1274, kConfig, /*game_ply=*/12,
                 /*is_first_move_of_game=*/true);
  // Ply 16 (8-move UHO book): book bonus caps at 12 plies (multiplier 5.8):
  // (10000 / 43.50003) * 5.8 = 1333.33 -> 1333.
  ExpectDeadline(params, false, 1333, kConfig, /*game_ply=*/16,
                 /*is_first_move_of_game=*/true);
  ExpectDeadline(params, false, 229, kConfig, /*game_ply=*/16,
                 /*is_first_move_of_game=*/false);
}

TEST(Lc5TimeManagerTest, IncludesOnlyActiveSideIncrement) {
  GoParams params{.wtime = 10200, .btime = 5200, .winc = 100, .binc = 200};
  ExpectDeadline(params, false, 292);
  ExpectDeadline(params, true, 293);
  params.winc = -100;
  ExpectDeadline(params, false, 194);
  params.binc = -200;
  ExpectDeadline(params, true, 97);
}

TEST(Lc5TimeManagerTest, HonorsShorterMovesToGoHorizon) {
  GoParams params{.wtime = 4200, .winc = 100, .movestogo = 4};
  ExpectDeadline(params, false, 1075);
  params.movestogo = 1;
  ExpectDeadline(params, false, 4000);
  for (int moves : {0, -1, 100}) {
    SCOPED_TRACE(moves);
    params.movestogo = moves;
    ExpectDeadline(params, false, 175);
  }
}

TEST(Lc5TimeManagerTest, CapsBudgetAndPreservesOverhead) {
  ExpectDeadline(GoParams{.wtime = 300, .winc = 10000}, false, 100);
  ExpectDeadline(GoParams{.wtime = 201, .winc = 80}, false, 1);
  ExpectDeadline(GoParams{.wtime = 201}, false, 1);
  for (int64_t remaining : {200, 100, 0, -100}) {
    SCOPED_TRACE(remaining);
    ExpectDeadline(GoParams{.wtime = remaining, .winc = 80}, false, 0);
  }
}

TEST(Lc5TimeManagerTest, Survives200MoveStcAndLtcGamesWithoutFlagging) {
  struct Scenario {
    int64_t initial_time_ms;
    int64_t increment_ms;
  };
  for (const auto& [initial_time_ms, increment_ms] :
       {Scenario{8000, 80}, Scenario{40000, 400}}) {
    SCOPED_TRACE(initial_time_ms);
    // 1. Worst-case full-deadline spend on every move for 200 moves.
    {
      GoParams params{.wtime = initial_time_ms, .winc = increment_ms};
      for (int move = 0; move < 200; ++move) {
        SCOPED_TRACE(move);
        const TimeManager manager(kConfig, params, false, /*game_ply=*/2 * move,
                                  /*is_first_move_of_game=*/move == 0, kStart,
                                  0);
        ASSERT_FALSE(manager.ShouldStop(kStart));
        const int64_t budget_ms = BudgetMs(manager);
        EXPECT_GE(budget_ms, increment_ms);
        EXPECT_LE(budget_ms, *params.wtime - kConfig.move_overhead_ms);
        *params.wtime += *params.winc - budget_ms;
        EXPECT_GT(*params.wtime, kConfig.move_overhead_ms);
      }
    }
    // 2. UHO book exit (ply 16) with smart-pruned banking and tactical spikes.
    {
      GoParams params{.wtime = initial_time_ms, .winc = increment_ms};
      int64_t saved_time_ms = 0;
      for (int move = 0; move < 200; ++move) {
        SCOPED_TRACE(move);
        const TimeManager manager(kConfig, params, false,
                                  /*game_ply=*/16 + 2 * move,
                                  /*is_first_move_of_game=*/move == 0, kStart,
                                  saved_time_ms);
        ASSERT_FALSE(manager.ShouldStop(kStart));
        const int64_t budget_ms = BudgetMs(manager);
        EXPECT_LE(budget_ms, *params.wtime - kConfig.move_overhead_ms);
        const int64_t spent_ms = (move % 5 == 4)
                                     ? budget_ms
                                     : std::max<int64_t>(1, budget_ms * 2 / 5);
        saved_time_ms = manager.UnusedMs(kStart + milliseconds(spent_ms));
        *params.wtime += *params.winc - spent_ms;
        EXPECT_GT(*params.wtime, kConfig.move_overhead_ms);
      }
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
  for (bool is_black_to_move : {false, true}) {
    for (int64_t movetime : {500, 201, 200, 1, 0, -1, -500}) {
      SCOPED_TRACE(is_black_to_move);
      SCOPED_TRACE(movetime);
      const int64_t budget = std::max<int64_t>(0, movetime - 200);
      ExpectDeadline(GoParams{.movetime = movetime}, is_black_to_move, budget);
      ExpectDeadline(GoParams{.wtime = 0,
                              .btime = 0,
                              .winc = 10000,
                              .binc = 10000,
                              .movestogo = 1,
                              .movetime = movetime},
                     is_black_to_move, budget);
      ExpectDeadline(GoParams{.movetime = movetime}, is_black_to_move,
                     std::max<int64_t>(0, movetime),
                     {.move_overhead_ms = 0, .smart_pruning_factor = 1.33f});
    }
  }
}

TEST(Lc5TimeManagerTest, InfiniteSuppressesOnlyClockAllocation) {
  for (bool is_black_to_move : {false, true}) {
    for (int64_t remaining : {0, 10000}) {
      SCOPED_TRACE(is_black_to_move);
      SCOPED_TRACE(remaining);
      GoParams params{.wtime = remaining, .btime = remaining, .infinite = true};
      ExpectNoDeadline(params, is_black_to_move);
      for (int64_t movetime : {500, 0, -1}) {
        SCOPED_TRACE(movetime);
        params.movetime = movetime;
        ExpectDeadline(params, is_black_to_move,
                       std::max<int64_t>(0, movetime - 200));
      }
    }
  }
}

TEST(Lc5TimeManagerTest, PonderSuppressesAllTimeLimits) {
  for (bool is_black_to_move : {false, true}) {
    for (bool infinite : {false, true}) {
      for (int64_t remaining : {0, 10000}) {
        for (const std::optional<int64_t> movetime :
             {std::optional<int64_t>{}, std::optional<int64_t>{500},
              std::optional<int64_t>{0}, std::optional<int64_t>{-1}}) {
          SCOPED_TRACE(is_black_to_move);
          SCOPED_TRACE(infinite);
          SCOPED_TRACE(remaining);
          SCOPED_TRACE(movetime.value_or(-2));
          ExpectNoDeadline(GoParams{.wtime = remaining,
                                    .btime = remaining,
                                    .movetime = movetime,
                                    .infinite = infinite,
                                    .ponder = true},
                           is_black_to_move);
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

TEST(Lc5TimeManagerTest, SavedTimeIsNotDoubleCountedAndNeverErased) {
  // Usable = 4000, movestogo = 4: without saved time, budget = 1000.
  ExpectDeadline(GoParams{.wtime = 4200, .movestogo = 4}, false, 1000);
  // With 1000 saved: banked = 1000, unbanked = 3000 -> 3000 / 4 + 1000 = 1750.
  ExpectDeadline(GoParams{.wtime = 4200, .movestogo = 4}, false, 1750, kConfig,
                 /*game_ply=*/0, /*is_first_move_of_game=*/false,
                 /*saved_time_ms=*/1000);
  // Large saved time (> 50% of usable) is preserved up to usable (no 0.42 cap):
  // banked = 3000, unbanked = 1000 -> 1000 / 4 + 3000 = 3250; stopping after
  // 250 ms retains all 3000 ms of saved time.
  const TimeManager banked_manager(kConfig,
                                   GoParams{.wtime = 4200, .movestogo = 4},
                                   false, 0, false, kStart, 3000);
  EXPECT_EQ(BudgetMs(banked_manager), 3250);
  EXPECT_EQ(banked_manager.UnusedMs(kStart + milliseconds(250)), 3000);

  // Saved time exceeding usable clamps cleanly to usable; negative clamps to 0.
  ExpectDeadline(GoParams{.wtime = 4200, .movestogo = 4}, false, 4000, kConfig,
                 0, false, 5000);
  ExpectDeadline(GoParams{.wtime = 4200, .movestogo = 4}, false, 1000, kConfig,
                 0, false, -500);

  // Explicit movetime ignores saved time.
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
  // Usable = 4000, movestogo = 4, saved = 1000 -> budget = 1750 ms.
  const TimeManager manager(kConfig, GoParams{.wtime = 4200, .movestogo = 4},
                            false, 0, false, kStart, 1000);
  EXPECT_EQ(manager.UnusedMs(kStart), 1750);
  EXPECT_EQ(manager.UnusedMs(kStart + milliseconds(1700)), 50);
  EXPECT_EQ(manager.UnusedMs(kStart + milliseconds(1750)), 0);
  EXPECT_EQ(manager.UnusedMs(kStart + milliseconds(1900)), 0);
}

TEST(Lc5TimeManagerTest, AnyVisitsAffordableWithoutEstimate) {
  const auto now = kStart + milliseconds(100);
  for (const GoParams& params :
       {GoParams{.wtime = 10200, .ponder = true},
        GoParams{.wtime = 10200, .infinite = true},
        GoParams{.wtime = 10200, .movetime = 700}, GoParams{}}) {
    const TimeManager manager(kConfig, params, false, 0, false, kStart, 0);
    EXPECT_EQ(manager.EstimateRemainingVisits(1000, kStart, now), std::nullopt);
    EXPECT_TRUE(manager.CanAffordVisits(1'000'000, 1000, kStart, now));
  }
  TimeManager::Config disabled = kConfig;
  disabled.smart_pruning_factor = 0.0f;
  const TimeManager manager(disabled, GoParams{.wtime = 10200}, false, 0, false,
                            kStart, 0);
  EXPECT_EQ(manager.EstimateRemainingVisits(1000, kStart, now), std::nullopt);
  EXPECT_TRUE(manager.CanAffordVisits(1'000'000, 1000, kStart, now));
}

TEST(Lc5TimeManagerTest, AffordableVisitsFollowRateToleranceAndFactor) {
  TimeManager::Config config = kConfig;
  config.smart_pruning_factor = 2.0f;
  // Budget 300 ms (warmup = 60 ms); at 100 ms (200 ms remaining), 1000 visits
  // plus classic's 300-visit tolerance = 1300 effective visits -> 2600 more,
  // 1300 after factor 2.0.
  const TimeManager manager(config, GoParams{.wtime = 1400, .movestogo = 4},
                            false, 0, false, kStart, 0);
  ASSERT_EQ(BudgetMs(manager), 300);
  const auto now = kStart + milliseconds(100);
  EXPECT_EQ(manager.EstimateRemainingVisits(1000, kStart, now), 1300u);
  EXPECT_TRUE(manager.CanAffordVisits(1300, 1000, kStart, now));
  EXPECT_FALSE(manager.CanAffordVisits(1301, 1000, kStart, now));
  // At 100 visits completed, the +300 tolerance cushion yields (100 + 300) *
  // 200 / 100 / 2.0 = 400 remaining visits rather than 100.
  EXPECT_EQ(manager.EstimateRemainingVisits(100, kStart, now), 400u);
  // The rate isn't trusted before 100 visits, before warmup, or with no time
  // elapsed.
  EXPECT_EQ(manager.EstimateRemainingVisits(99, kStart, now), std::nullopt);
  EXPECT_TRUE(manager.CanAffordVisits(1'000'000, 99, kStart, now));
  EXPECT_EQ(
      manager.EstimateRemainingVisits(100, kStart, kStart + milliseconds(59)),
      std::nullopt);
  EXPECT_TRUE(manager.CanAffordVisits(1'000'000, 100, kStart,
                                      kStart + milliseconds(59)));
  EXPECT_FALSE(manager.CanAffordVisits(1'000'000, 100, kStart,
                                       kStart + milliseconds(60)));
  EXPECT_EQ(manager.EstimateRemainingVisits(1000, kStart, kStart),
            std::nullopt);
  EXPECT_TRUE(manager.CanAffordVisits(1'000'000, 1000, kStart, kStart));
  // At or past the deadline, only 0 visits remain affordable.
  EXPECT_EQ(
      manager.EstimateRemainingVisits(1000, kStart, kStart + milliseconds(300)),
      0u);
  EXPECT_EQ(
      manager.EstimateRemainingVisits(1000, kStart, kStart + milliseconds(400)),
      0u);
  EXPECT_TRUE(
      manager.CanAffordVisits(0, 1000, kStart, kStart + milliseconds(300)));
  EXPECT_FALSE(
      manager.CanAffordVisits(1, 1000, kStart, kStart + milliseconds(300)));
}

TEST(Lc5TimeManagerTest, SmartPruningWarmupScalesWithBudget) {
  // STC-like 150 ms budget -> 30 ms warmup (budget / 5).
  const TimeManager stc_manager(kConfig, GoParams{.wtime = 800, .movestogo = 4},
                                false, 0, false, kStart, 0);
  ASSERT_EQ(BudgetMs(stc_manager), 150);
  EXPECT_TRUE(stc_manager.CanAffordVisits(1'000'000, 1000, kStart,
                                          kStart + milliseconds(29)));
  EXPECT_FALSE(stc_manager.CanAffordVisits(1'000'000, 1000, kStart,
                                           kStart + milliseconds(30)));

  // LTC-like 1200 ms budget -> warmup capped at 200 ms.
  const TimeManager ltc_manager(kConfig,
                                GoParams{.wtime = 5000, .movestogo = 4}, false,
                                0, false, kStart, 0);
  ASSERT_EQ(BudgetMs(ltc_manager), 1200);
  EXPECT_TRUE(ltc_manager.CanAffordVisits(1'000'000, 1000, kStart,
                                          kStart + milliseconds(199)));
  EXPECT_FALSE(ltc_manager.CanAffordVisits(1'000'000, 1000, kStart,
                                           kStart + milliseconds(200)));
}

TEST(Lc5TimeManagerTest, SmartPruningMeasuresElapsedFromFirstVisitTime) {
  TimeManager::Config config = kConfig;
  config.smart_pruning_factor = 2.0f;
  // Budget 300 ms (warmup = 60 ms). First visit finishes 50 ms after start.
  const TimeManager manager(config, GoParams{.wtime = 1400, .movestogo = 4},
                            false, 0, false, kStart, 0);
  ASSERT_EQ(BudgetMs(manager), 300);
  const auto first_visit = kStart + milliseconds(50);
  // 59 ms after first visit (109 ms after start): still in warmup.
  EXPECT_EQ(manager.EstimateRemainingVisits(1000, first_visit,
                                            first_visit + milliseconds(59)),
            std::nullopt);
  EXPECT_TRUE(manager.CanAffordVisits(1'000'000, 1000, first_visit,
                                      first_visit + milliseconds(59)));
  // 100 ms after first visit (150 ms after start, 150 ms remaining):
  // (1000 + 300 tolerance) visits / 100 ms * 150 ms / 2.0 = 975.
  const auto now = first_visit + milliseconds(100);
  EXPECT_EQ(manager.EstimateRemainingVisits(1000, first_visit, now), 975u);
  EXPECT_TRUE(manager.CanAffordVisits(975, 1000, first_visit, now));
  EXPECT_FALSE(manager.CanAffordVisits(976, 1000, first_visit, now));
}

}  // namespace
}  // namespace lczero::lc5

int main(int argc, char** argv) {
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}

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

int64_t BudgetMs(const TimeManager::MoveBudget& budget) {
  EXPECT_TRUE(budget.deadline().has_value());
  return std::chrono::duration_cast<milliseconds>(*budget.deadline() - kStart)
      .count();
}

// Banks `saved_time_ms` into `manager` using a synthetic 1-move clock search
// that stops immediately.
void BankTime(TimeManager& manager, int64_t saved_time_ms) {
  if (saved_time_ms <= 0) return;
  auto seed = manager.StartMove(
      kConfig,
      GoParams{.wtime = saved_time_ms + kConfig.move_overhead_ms,
               .movestogo = 1},
      false, 0, false, kStart);
  ASSERT_EQ(BudgetMs(seed), saved_time_ms);
  seed.Finish(kStart);
}

void ExpectDeadline(const GoParams& params, bool is_black_to_move,
                    int64_t budget_ms, TimeManager::Config config = kConfig,
                    int game_ply = 0, bool is_first_move_of_game = false,
                    int64_t saved_time_ms = 0) {
  TimeManager manager;
  BankTime(manager, saved_time_ms);
  const auto budget = manager.StartMove(config, params, is_black_to_move,
                                        game_ply, is_first_move_of_game, kStart);
  const auto deadline = kStart + milliseconds(budget_ms);
  EXPECT_EQ(budget.deadline(), deadline);
  EXPECT_FALSE(budget.ShouldStop(deadline - nanoseconds(1)));
  for (const auto now : {deadline, deadline + nanoseconds(1),
                         deadline + std::chrono::hours(1)}) {
    EXPECT_TRUE(budget.ShouldStop(now));
  }
  EXPECT_EQ(budget.ShouldStop(kStart), budget_ms <= 0);
}

void ExpectNoDeadline(const GoParams& params, bool is_black_to_move) {
  TimeManager manager;
  const auto budget =
      manager.StartMove(kConfig, params, is_black_to_move, /*game_ply=*/0,
                        /*is_first_move_of_game=*/false, kStart);
  for (const auto now :
       {kStart - nanoseconds(1), kStart, kStart + std::chrono::hours(24)}) {
    EXPECT_FALSE(budget.ShouldStop(now));
  }
  EXPECT_EQ(budget.deadline(), std::nullopt);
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
  TimeManager manager;
  const int64_t ply0 =
      BudgetMs(manager.StartMove(kConfig, params, false, 0, false, kStart));
  const int64_t ply40 =
      BudgetMs(manager.StartMove(kConfig, params, false, 40, false, kStart));
  const int64_t ply70 =
      BudgetMs(manager.StartMove(kConfig, params, false, 70, false, kStart));
  const int64_t ply90 =
      BudgetMs(manager.StartMove(kConfig, params, false, 90, false, kStart));
  const int64_t ply120 =
      BudgetMs(manager.StartMove(kConfig, params, false, 120, false, kStart));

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
      BudgetMs(manager.StartMove(kConfig, params, false, 400, false, kStart));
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
      TimeManager manager;
      GoParams params{.wtime = initial_time_ms, .winc = increment_ms};
      for (int move = 0; move < 200; ++move) {
        SCOPED_TRACE(move);
        auto budget = manager.StartMove(kConfig, params, false,
                                        /*game_ply=*/2 * move,
                                        /*is_first_move_of_game=*/move == 0,
                                        kStart);
        ASSERT_FALSE(budget.ShouldStop(kStart));
        const int64_t budget_ms = BudgetMs(budget);
        EXPECT_GE(budget_ms, increment_ms);
        EXPECT_LE(budget_ms, *params.wtime - kConfig.move_overhead_ms);
        budget.Finish(kStart + milliseconds(budget_ms));
        *params.wtime += *params.winc - budget_ms;
        EXPECT_GT(*params.wtime, kConfig.move_overhead_ms);
      }
    }
    // 2. UHO book exit (ply 16) with smart-pruned banking and tactical spikes.
    {
      TimeManager manager;
      GoParams params{.wtime = initial_time_ms, .winc = increment_ms};
      for (int move = 0; move < 200; ++move) {
        SCOPED_TRACE(move);
        auto budget = manager.StartMove(kConfig, params, false,
                                        /*game_ply=*/16 + 2 * move,
                                        /*is_first_move_of_game=*/move == 0,
                                        kStart);
        ASSERT_FALSE(budget.ShouldStop(kStart));
        const int64_t budget_ms = BudgetMs(budget);
        EXPECT_LE(budget_ms, *params.wtime - kConfig.move_overhead_ms);
        const int64_t spent_ms = (move % 5 == 4)
                                     ? budget_ms
                                     : std::max<int64_t>(1, budget_ms * 2 / 5);
        budget.Finish(kStart + milliseconds(spent_ms));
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
  TimeManager manager;
  const auto budget = manager.StartMove(kConfig, GoParams{.movetime = 700},
                                        false, 0, false, kStart);
  EXPECT_FALSE(budget.ShouldStop(kStart + milliseconds(499)));
  EXPECT_EQ(budget.deadline(), kStart + milliseconds(500));
  EXPECT_TRUE(budget.ShouldStop(kStart + milliseconds(600)));
}

TEST(Lc5TimeManagerTest, SavedTimeIsNotDoubleCountedAndNeverErased) {
  // Usable = 4000, movestogo = 4: without saved time, budget = 1000.
  ExpectDeadline(GoParams{.wtime = 4200, .movestogo = 4}, false, 1000);
  // With 1000 saved: banked = 1000, unbanked = 3000 -> 3000 / 4 + 1000 = 1750.
  ExpectDeadline(GoParams{.wtime = 4200, .movestogo = 4}, false, 1750, kConfig,
                 /*game_ply=*/0, /*is_first_move_of_game=*/false,
                 /*saved_time_ms=*/1000);

  // Large saved time (> 50% of usable) is preserved up to usable:
  // banked = 3000, unbanked = 1000 -> 1000 / 4 + 3000 = 3250; stopping after
  // 250 ms retains all 3000 ms of saved time for the next move.
  {
    TimeManager manager;
    BankTime(manager, 3000);
    auto first = manager.StartMove(
        kConfig, GoParams{.wtime = 4200, .movestogo = 4}, false, 0, false,
        kStart);
    EXPECT_EQ(BudgetMs(first), 3250);
    first.Finish(kStart + milliseconds(250));
    const auto second = manager.StartMove(
        kConfig, GoParams{.wtime = 4200, .movestogo = 4}, false, 0, false,
        kStart);
    EXPECT_EQ(BudgetMs(second), 3250);
  }

  // Saved time exceeding usable clamps cleanly to usable.
  ExpectDeadline(GoParams{.wtime = 4200, .movestogo = 4}, false, 4000, kConfig,
                 0, false, 5000);

  // Explicit movetime ignores saved time.
  {
    TimeManager manager;
    BankTime(manager, 400);
    const auto movetime = manager.StartMove(kConfig, GoParams{.movetime = 700},
                                            false, 0, false, kStart);
    EXPECT_EQ(movetime.deadline(), kStart + milliseconds(500));
  }
}

TEST(Lc5TimeManagerTest, SavedTimeIsKeptWithoutClockBudgetOrOnAbort) {
  for (const GoParams& params : {GoParams{.wtime = 10200, .ponder = true},
                                 GoParams{.wtime = 10200, .infinite = true},
                                 GoParams{.wtime = 10200, .movetime = 700},
                                 GoParams{.nodes = 100}, GoParams{}}) {
    TimeManager manager;
    BankTime(manager, 400);
    auto non_clock =
        manager.StartMove(kConfig, params, false, 0, false, kStart);
    non_clock.Finish(kStart + std::chrono::hours(1));
    // Saved 400 ms is intact: (4000 - 400) / 4 + 400 = 1300.
    const auto next = manager.StartMove(
        kConfig, GoParams{.wtime = 4200, .movestogo = 4}, false, 0, false,
        kStart);
    EXPECT_EQ(BudgetMs(next), 1300);
  }

  // Dropping a MoveBudget without calling Finish() (e.g. aborted search) leaves
  // saved time intact, while Reset() clears it.
  {
    TimeManager manager;
    BankTime(manager, 1000);
    {
      auto aborted = manager.StartMove(
          kConfig, GoParams{.wtime = 4200, .movestogo = 4}, false, 0, false,
          kStart);
      EXPECT_EQ(BudgetMs(aborted), 1750);
    }
    const auto after_abort = manager.StartMove(
        kConfig, GoParams{.wtime = 4200, .movestogo = 4}, false, 0, false,
        kStart);
    EXPECT_EQ(BudgetMs(after_abort), 1750);

    manager.Reset();
    const auto after_reset = manager.StartMove(
        kConfig, GoParams{.wtime = 4200, .movestogo = 4}, false, 0, false,
        kStart);
    EXPECT_EQ(BudgetMs(after_reset), 1000);
  }
}

TEST(Lc5TimeManagerTest, UnusedTimeIsRestOfClockBudget) {
  // Usable = 4000, movestogo = 4, saved = 1000 -> budget = 1750 ms.
  struct Case {
    int64_t spent_ms;
    int64_t expected_saved_ms;
  };
  for (const auto& [spent_ms, expected_saved_ms] :
       {Case{0, 1750}, Case{1700, 50}, Case{1750, 0}, Case{1900, 0}}) {
    SCOPED_TRACE(spent_ms);
    TimeManager manager;
    BankTime(manager, 1000);
    auto first = manager.StartMove(
        kConfig, GoParams{.wtime = 4200, .movestogo = 4}, false, 0, false,
        kStart);
    ASSERT_EQ(BudgetMs(first), 1750);
    first.Finish(kStart + milliseconds(spent_ms));
    // Verify banked time via the next move's budget:
    // (4000 - saved) / 4 + saved = 1000 + 3 * saved / 4.
    const auto next = manager.StartMove(
        kConfig, GoParams{.wtime = 4200, .movestogo = 4}, false, 0, false,
        kStart);
    EXPECT_EQ(BudgetMs(next),
              static_cast<int64_t>((4000 - expected_saved_ms) / 4.0 +
                                   expected_saved_ms));
  }
}

TEST(Lc5TimeManagerTest, NoEstimateWithoutClockBudgetOrSmartPruning) {
  const auto now = kStart + milliseconds(100);
  TimeManager manager;
  for (const GoParams& params :
       {GoParams{.wtime = 10200, .ponder = true},
        GoParams{.wtime = 10200, .infinite = true},
        GoParams{.wtime = 10200, .movetime = 700}, GoParams{}}) {
    const auto budget =
        manager.StartMove(kConfig, params, false, 0, false, kStart);
    EXPECT_EQ(budget.EstimateRemainingVisits(1000, kStart, now), std::nullopt);
  }
  TimeManager::Config disabled = kConfig;
  disabled.smart_pruning_factor = 0.0f;
  const auto budget = manager.StartMove(disabled, GoParams{.wtime = 10200},
                                        false, 0, false, kStart);
  EXPECT_EQ(budget.EstimateRemainingVisits(1000, kStart, now), std::nullopt);
}

TEST(Lc5TimeManagerTest, EstimatedVisitsFollowRateToleranceAndFactor) {
  TimeManager::Config config = kConfig;
  config.smart_pruning_factor = 2.0f;
  // Budget 300 ms (warmup = 60 ms); at 100 ms (200 ms remaining), 1000 visits
  // plus classic's 300-visit tolerance = 1300 effective visits -> 2600 more,
  // 1300 after factor 2.0.
  TimeManager manager;
  const auto budget = manager.StartMove(
      config, GoParams{.wtime = 1400, .movestogo = 4}, false, 0, false, kStart);
  ASSERT_EQ(BudgetMs(budget), 300);
  const auto now = kStart + milliseconds(100);
  EXPECT_EQ(budget.EstimateRemainingVisits(1000, kStart, now), 1300u);
  // At 100 visits completed, the +300 tolerance cushion yields (100 + 300) *
  // 200 / 100 / 2.0 = 400 remaining visits rather than 100.
  EXPECT_EQ(budget.EstimateRemainingVisits(100, kStart, now), 400u);
  // The rate isn't trusted before 100 visits, before warmup, or with no time
  // elapsed.
  EXPECT_EQ(budget.EstimateRemainingVisits(99, kStart, now), std::nullopt);
  EXPECT_EQ(
      budget.EstimateRemainingVisits(100, kStart, kStart + milliseconds(59)),
      std::nullopt);
  EXPECT_NE(
      budget.EstimateRemainingVisits(100, kStart, kStart + milliseconds(60)),
      std::nullopt);
  EXPECT_EQ(budget.EstimateRemainingVisits(1000, kStart, kStart), std::nullopt);
  // At or past the deadline, 0 visits remain.
  EXPECT_EQ(
      budget.EstimateRemainingVisits(1000, kStart, kStart + milliseconds(300)),
      0u);
  EXPECT_EQ(
      budget.EstimateRemainingVisits(1000, kStart, kStart + milliseconds(400)),
      0u);
}

TEST(Lc5TimeManagerTest, SmartPruningWarmupScalesWithBudget) {
  TimeManager manager;
  // STC-like 150 ms budget -> 30 ms warmup (budget / 5).
  const auto stc_budget = manager.StartMove(
      kConfig, GoParams{.wtime = 800, .movestogo = 4}, false, 0, false, kStart);
  ASSERT_EQ(BudgetMs(stc_budget), 150);
  EXPECT_EQ(stc_budget.EstimateRemainingVisits(1000, kStart,
                                               kStart + milliseconds(29)),
            std::nullopt);
  EXPECT_NE(stc_budget.EstimateRemainingVisits(1000, kStart,
                                               kStart + milliseconds(30)),
            std::nullopt);

  // LTC-like 1200 ms budget -> warmup capped at 200 ms.
  const auto ltc_budget = manager.StartMove(
      kConfig, GoParams{.wtime = 5000, .movestogo = 4}, false, 0, false,
      kStart);
  ASSERT_EQ(BudgetMs(ltc_budget), 1200);
  EXPECT_EQ(ltc_budget.EstimateRemainingVisits(1000, kStart,
                                               kStart + milliseconds(199)),
            std::nullopt);
  EXPECT_NE(ltc_budget.EstimateRemainingVisits(1000, kStart,
                                               kStart + milliseconds(200)),
            std::nullopt);
}

TEST(Lc5TimeManagerTest, SmartPruningMeasuresElapsedFromFirstVisitTime) {
  TimeManager::Config config = kConfig;
  config.smart_pruning_factor = 2.0f;
  // Budget 300 ms (warmup = 60 ms). First visit finishes 50 ms after start.
  TimeManager manager;
  const auto budget = manager.StartMove(
      config, GoParams{.wtime = 1400, .movestogo = 4}, false, 0, false, kStart);
  ASSERT_EQ(BudgetMs(budget), 300);
  const auto first_visit = kStart + milliseconds(50);
  // 59 ms after first visit (109 ms after start): still in warmup.
  EXPECT_EQ(budget.EstimateRemainingVisits(1000, first_visit,
                                           first_visit + milliseconds(59)),
            std::nullopt);
  // 100 ms after first visit (150 ms after start, 150 ms remaining):
  // (1000 + 300 tolerance) visits / 100 ms * 150 ms / 2.0 = 975.
  const auto now = first_visit + milliseconds(100);
  EXPECT_EQ(budget.EstimateRemainingVisits(1000, first_visit, now), 975u);
}

}  // namespace
}  // namespace lczero::lc5

int main(int argc, char** argv) {
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}

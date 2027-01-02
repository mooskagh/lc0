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
#include <array>
#include <chrono>
#include <cstdint>
#include <optional>
#include <vector>

#include "chess/uciloop.h"

namespace lczero::lc5 {
namespace {

using Clock = std::chrono::steady_clock;
using std::chrono::milliseconds;
using std::chrono::nanoseconds;

constexpr TimeManager::Config kConfig{.move_overhead_ms = 200,
                                      .smart_pruning_factor = 1.33f};
constexpr TimeManager::Config kBaselineConfig{.move_overhead_ms = 200,
                                              .smart_pruning_factor = 1.33f,
                                              .is_vigilance_enabled = false};
const Clock::time_point kStart{std::chrono::seconds(10)};

int64_t DeadlineMs(const std::optional<Clock::time_point>& deadline,
                   Clock::time_point origin = kStart) {
  EXPECT_TRUE(deadline.has_value());
  return std::chrono::duration_cast<milliseconds>(*deadline - origin).count();
}

// Finds the exact positive millisecond hard deadline via MoveBudget::ShouldStop.
int64_t HardDeadlineMs(const TimeManager::MoveBudget& budget,
                       Clock::time_point origin = kStart) {
  EXPECT_FALSE(budget.ShouldStop(origin));
  int64_t lo = 0;
  int64_t hi = 1;
  while (!budget.ShouldStop(origin + milliseconds(hi))) {
    lo = hi;
    hi *= 2;
    if (hi > (int64_t{1} << 40)) {
      ADD_FAILURE() << "MoveBudget appears unbounded";
      return hi;
    }
  }
  while (lo + 1 < hi) {
    const int64_t mid = lo + (hi - lo) / 2;
    if (budget.ShouldStop(origin + milliseconds(mid))) {
      hi = mid;
    } else {
      lo = mid;
    }
  }
  EXPECT_FALSE(budget.ShouldStop(origin + milliseconds(hi) - nanoseconds(1)));
  EXPECT_TRUE(budget.ShouldStop(origin + milliseconds(hi)));
  return hi;
}

// Completes a synthetic first timed move so subsequent StartMove() calls enter
// adaptive mode (moves 2+).
void CompleteFirstMove(TimeManager& manager, int64_t elapsed_ms = 100,
                       uint64_t visits_completed_count = 0,
                       TimeManager::Config config = kConfig) {
  auto first = manager.StartMove(config, GoParams{.wtime = 60'000},
                                 /*is_black_to_move=*/false, /*game_ply=*/0,
                                 kStart);
  first.Finish(kStart + milliseconds(elapsed_ms), visits_completed_count);
}

void ExpectNoDeadline(const GoParams& params, bool is_black_to_move) {
  TimeManager manager;
  auto budget = manager.StartMove(kConfig, params, is_black_to_move,
                                  /*game_ply=*/0, kStart);
  for (const auto now :
       {kStart - nanoseconds(1), kStart, kStart + std::chrono::hours(24)}) {
    EXPECT_FALSE(budget.ShouldStop(now));
    const auto update = budget.Update({}, now);
    EXPECT_FALSE(update.is_time_up);
    EXPECT_EQ(update.remaining_visits_estimate, std::nullopt);
    EXPECT_EQ(update.next_deadline, std::nullopt);
  }
}

void ExpectHardDeadline(const GoParams& params, bool is_black_to_move,
                        int64_t expected_ms,
                        TimeManager::Config config = kConfig,
                        int game_ply = 0) {
  TimeManager manager;
  auto budget =
      manager.StartMove(config, params, is_black_to_move, game_ply, kStart);
  const auto deadline = kStart + milliseconds(expected_ms);
  EXPECT_EQ(budget.Update({}, kStart).next_deadline, deadline);
  EXPECT_FALSE(budget.ShouldStop(deadline - nanoseconds(1)));
  for (const auto now : {deadline, deadline + nanoseconds(1),
                         deadline + std::chrono::hours(1)}) {
    EXPECT_TRUE(budget.ShouldStop(now));
  }
  EXPECT_EQ(budget.ShouldStop(kStart), expected_ms <= 0);
}

TEST(Lc5TimeManagerTest, FirstMoveComputesActiveClockAndBookBonus) {
  // At ply 0, mtg = 51.5:
  // White fair_move = 10000 / 51.5 = 194.1748 -> * 2.8 = 543.68 -> 543 ms.
  // Black fair_move = 5000 / 51.5 = 97.0874 -> * 2.8 = 271.84 -> 271 ms.
  const GoParams params{.wtime = 10200, .btime = 5200};
  ExpectHardDeadline(params, /*is_black_to_move=*/false, 543);
  ExpectHardDeadline(params, /*is_black_to_move=*/true, 271);

  // Ply 8 (4-move book): fair = 10000 / 47.5 -> * (1 + 1.8 + 0.25 * 8 = 4.8)
  // = 1010.5 -> 1010 ms.
  ExpectHardDeadline(params, false, 1010, kConfig, /*game_ply=*/8);
  // Ply 12 (6-move book): multiplier 5.8 -> 1274 ms.
  ExpectHardDeadline(params, false, 1274, kConfig, /*game_ply=*/12);
  // Ply 16 (8-move UHO book): book bonus caps at 12 plies (multiplier 5.8).
  ExpectHardDeadline(params, false, 1333, kConfig, /*game_ply=*/16);
  // Negative ply clamps to 0.
  ExpectHardDeadline(params, false, 543, kConfig, /*game_ply=*/-5);
}

TEST(Lc5TimeManagerTest, FirstMoveOnlyAppliesOnceAfterFinishAndResetRestores) {
  const GoParams params{.wtime = 10200};
  TimeManager manager;
  // Unfinished StartMove does not consume the first-move flag.
  {
    const auto dropped = manager.StartMove(kConfig, params, false, 0, kStart);
    EXPECT_EQ(HardDeadlineMs(dropped), 543);
  }
  auto move1 = manager.StartMove(kConfig, params, false, 0, kStart);
  EXPECT_EQ(HardDeadlineMs(move1), 543);
  move1.Finish(kStart + milliseconds(500), /*visits_completed_count=*/1000);

  // Move 2 uses adaptive mode (not first-move bonus); its hard cap is much
  // larger than move 1's fixed deadline while target_ms starts near
  // exp(1.0) * fair_move.
  auto move2 = manager.StartMove(kConfig, params, false, 2, kStart);
  EXPECT_GT(HardDeadlineMs(move2), 543);

  // Reset restores first-move behavior.
  manager.Reset();
  const auto reset_move1 = manager.StartMove(kConfig, params, false, 0, kStart);
  EXPECT_EQ(HardDeadlineMs(reset_move1), 543);
}

TEST(Lc5TimeManagerTest, MoveOverheadAndExtremeTimeTroubleNeverFloorHardCap) {
  constexpr TimeManager::Config config{.move_overhead_ms = 100,
                                       .smart_pruning_factor = 1.33f};
  // Move 1: remaining <= overhead produces non-positive budget and stops
  // immediately.
  for (int64_t remaining : {100, 50, 0, -100}) {
    SCOPED_TRACE(remaining);
    TimeManager manager;
    auto budget = manager.StartMove(config, GoParams{.wtime = remaining}, false,
                                    0, kStart);
    EXPECT_TRUE(budget.ShouldStop(kStart));
    EXPECT_TRUE(budget.Update({}, kStart).is_time_up);
  }

  // Move 2+ (adaptive): remaining <= overhead also stops immediately (no
  // positive hard-cap floor that would risk flagging).
  for (int64_t remaining : {100, 50, 0, -100}) {
    SCOPED_TRACE(remaining);
    TimeManager manager;
    CompleteFirstMove(manager, 100, 1000, config);
    auto budget = manager.StartMove(
        config, GoParams{.wtime = remaining, .winc = 500}, false, 20, kStart);
    EXPECT_TRUE(budget.ShouldStop(kStart));
    EXPECT_TRUE(budget.Update({}, kStart).is_time_up);
  }

  // Move 2+ with positive usable time caps strictly at max_safe_budget.
  {
    TimeManager manager;
    CompleteFirstMove(manager, 100, 1000, config);
    const auto budget = manager.StartMove(
        config, GoParams{.wtime = 105, .winc = 1000, .movestogo = 1}, false, 20,
        kStart);
    EXPECT_EQ(HardDeadlineMs(budget), 5);
  }
}

TEST(Lc5TimeManagerTest, LogLogisticCurveIncreasesFairShareThroughMiddlegame) {
  const GoParams params{.wtime = 10200};
  const auto first_move_budget_at_ply = [&](int ply) {
    TimeManager manager;
    return HardDeadlineMs(
        manager.StartMove(kConfig, params, false, ply, kStart));
  };
  // Past ply 12 the book-ply bonus is capped at 12, so increases reflect purely
  // the log-logistic residual moves-to-go curve.
  const int64_t ply12 = first_move_budget_at_ply(12);
  const int64_t ply40 = first_move_budget_at_ply(40);
  const int64_t ply70 = first_move_budget_at_ply(70);
  const int64_t ply90 = first_move_budget_at_ply(90);
  const int64_t ply120 = first_move_budget_at_ply(120);
  EXPECT_LT(ply12, ply40);
  EXPECT_LT(ply40, ply70);
  EXPECT_LT(ply70, ply90);
  EXPECT_LT(ply90, ply120);
  EXPECT_LE(ply120, 10000);

  const int64_t ply400 = first_move_budget_at_ply(400);
  EXPECT_GT(ply400, 0);
  EXPECT_LE(ply400, 10000);
}

TEST(Lc5TimeManagerTest, IncludesOnlyActiveSideIncrement) {
  const GoParams params{.wtime = 10200, .btime = 5200, .winc = 100, .binc = 200};
  TimeManager white_mgr;
  TimeManager white_noinc_mgr;
  const int64_t w_inc =
      HardDeadlineMs(white_mgr.StartMove(kConfig, params, false, 0, kStart));
  const int64_t w_noinc = HardDeadlineMs(white_noinc_mgr.StartMove(
      kConfig, GoParams{.wtime = 10200, .binc = 200}, false, 0, kStart));
  EXPECT_GT(w_inc, w_noinc);

  // Negative increment clamps to 0.
  TimeManager neg_inc_mgr;
  const int64_t w_neg = HardDeadlineMs(neg_inc_mgr.StartMove(
      kConfig, GoParams{.wtime = 10200, .winc = -100}, false, 0, kStart));
  EXPECT_EQ(w_neg, w_noinc);
}

TEST(Lc5TimeManagerTest, RepeatingTcGuardRelaxesSingleMoveCapNearTimeControl) {
  // Remaining usable = 10000ms, inc = 0.
  // When movestogo > 3 (e.g. 4): single_move_cap = 0.35 * 10000 = 3500ms.
  // When movestogo <= 3 (e.g. 2): near_tc = true -> single_move_cap = 10000ms.
  TimeManager near_mgr;
  CompleteFirstMove(near_mgr);
  const auto near_budget = near_mgr.StartMove(
      kConfig, GoParams{.wtime = 10200, .movestogo = 2}, false, 40, kStart);
  EXPECT_EQ(HardDeadlineMs(near_budget), 10000);

  TimeManager far_mgr;
  CompleteFirstMove(far_mgr);
  const auto far_budget = far_mgr.StartMove(
      kConfig, GoParams{.wtime = 10200, .movestogo = 4}, false, 40, kStart);
  EXPECT_EQ(HardDeadlineMs(far_budget), 3500);
}

TEST(Lc5TimeManagerTest, GoParamsPrecedenceAndPreparationTime) {
  // Missing active clock -> unbounded.
  ExpectNoDeadline(GoParams{}, false);
  ExpectNoDeadline(GoParams{}, true);
  ExpectNoDeadline(GoParams{.btime = 1000, .winc = 100}, false);
  ExpectNoDeadline(GoParams{.wtime = 1000, .binc = 100}, true);

  // Ponder suppresses everything.
  ExpectNoDeadline(GoParams{.wtime = 0,
                            .btime = 0,
                            .movetime = 500,
                            .infinite = true,
                            .ponder = true},
                   false);

  // Infinite suppresses clock allocation, but explicit movetime wins.
  ExpectNoDeadline(GoParams{.wtime = 10000, .btime = 10000, .infinite = true},
                   false);
  ExpectHardDeadline(
      GoParams{.wtime = 0, .btime = 0, .movetime = 700, .infinite = true},
      false, 500);
  ExpectHardDeadline(GoParams{.movetime = 100}, false, 0);
  ExpectHardDeadline(GoParams{.movetime = -50}, false, 0);

  // Node parameters do not alter time policy.
  ExpectNoDeadline(GoParams{.nodes = 100}, false);
  ExpectHardDeadline(GoParams{.nodes = 100, .movetime = 500}, false, 300);

  // Supplied start_time charges preparation time.
  TimeManager manager;
  const auto budget =
      manager.StartMove(kConfig, GoParams{.movetime = 700}, false, 0, kStart);
  EXPECT_FALSE(budget.ShouldStop(kStart + milliseconds(499)));
  EXPECT_TRUE(budget.ShouldStop(kStart + milliseconds(500)));
}

TEST(Lc5TimeManagerTest, DirectTargetStopWorksWithoutSmartPruning) {
  TimeManager::Config no_sp = kConfig;
  no_sp.smart_pruning_factor = 0.0f;
  TimeManager manager;
  CompleteFirstMove(manager, 100, 1000, no_sp);

  // Dominant leader with high draw probability -> low diff_mult -> target_ms is
  // well below hard_cap.
  auto budget = manager.StartMove(
      no_sp, GoParams{.wtime = 20200, .winc = 200}, false, 20, kStart);
  const int64_t hard_cap_ms = HardDeadlineMs(budget);
  const std::array<TimeManager::RootEdgeSummary, 2> easy_edges = {{
      {.visits = 500, .wl = 0.85f, .d = 0.05f},
      {.visits = 10, .wl = 0.10f, .d = 0.20f},
  }};
  const TimeManager::SearchProgress progress{
      .reused_root_visits_count = 0,
      .visits_completed_count = 100,  // Below sp_min_nodes = 256.
      .batches_completed_count = 1,
      .root_edges_count = 20,
      .tried_edges = easy_edges,
  };
  const auto early = budget.Update(progress, kStart + milliseconds(50));
  EXPECT_FALSE(early.is_time_up);
  EXPECT_EQ(early.remaining_visits_estimate, std::nullopt);
  ASSERT_TRUE(early.next_deadline.has_value());
  const int64_t target_ms = DeadlineMs(early.next_deadline);
  EXPECT_LT(target_ms, hard_cap_ms);

  // At target_ms, Update stops directly even with smart pruning disabled and
  // visits < sp_min_nodes.
  const auto at_target =
      budget.Update(progress, kStart + milliseconds(target_ms));
  EXPECT_TRUE(at_target.is_time_up);
  EXPECT_EQ(at_target.remaining_visits_estimate, 0u);
}

TEST(Lc5TimeManagerTest, DifficultySignalsModulateTargetTimeAsExpected) {
  const auto measure_target_ms = [](const TimeManager::SearchProgress& progress,
                                    uint64_t move1_visits = 0) {
    TimeManager manager;
    CompleteFirstMove(manager, /*elapsed_ms=*/200, move1_visits);
    auto budget = manager.StartMove(
        kConfig, GoParams{.wtime = 60'200, .winc = 600}, false, 30, kStart);
    const auto update = budget.Update(progress, kStart + milliseconds(50));
    EXPECT_FALSE(update.is_time_up);
    return DeadlineMs(update.next_deadline);
  };

  // 1. Contested root (high visit ratio + tiny WL gap) gets much more time than
  //    a dominant leader.
  const std::array<TimeManager::RootEdgeSummary, 2> easy_edges = {{
      {.visits = 400, .wl = 0.25f, .d = 0.45f},
      {.visits = 20, .wl = 0.05f, .d = 0.45f},
  }};
  const std::array<TimeManager::RootEdgeSummary, 2> hard_edges = {{
      {.visits = 220, .wl = 0.25f, .d = 0.45f},
      {.visits = 200, .wl = 0.24f, .d = 0.45f},
  }};
  const int64_t easy_ms =
      measure_target_ms({.visits_completed_count = 420,
                         .batches_completed_count = 4,
                         .root_edges_count = 20,
                         .tried_edges = easy_edges});
  const int64_t hard_ms =
      measure_target_ms({.visits_completed_count = 420,
                         .batches_completed_count = 4,
                         .root_edges_count = 20,
                         .tried_edges = hard_edges});
  EXPECT_GT(hard_ms, easy_ms * 2);

  // 2. Noisy rival with visits < 4 is ignored (neither narrows WL gap nor
  //    triggers q_overturn).
  const std::array<TimeManager::RootEdgeSummary, 2> noisy_rival = {{
      {.visits = 400, .wl = 0.10f, .d = 0.45f},
      {.visits = 3, .wl = 0.90f, .d = 0.10f},
  }};
  const std::array<TimeManager::RootEdgeSummary, 2> real_rival = {{
      {.visits = 400, .wl = 0.10f, .d = 0.45f},
      {.visits = 4, .wl = 0.90f, .d = 0.10f},
  }};
  const int64_t noisy_ms =
      measure_target_ms({.visits_completed_count = 403,
                         .batches_completed_count = 4,
                         .root_edges_count = 20,
                         .tried_edges = noisy_rival});
  const int64_t real_ms =
      measure_target_ms({.visits_completed_count = 404,
                         .batches_completed_count = 4,
                         .root_edges_count = 20,
                         .tried_edges = real_rival});
  EXPECT_GT(real_ms, noisy_ms * 2);

  // 3. Sharp position (low draw prob) gets more time than drawish or decisive
  //    positions.
  const std::array<TimeManager::RootEdgeSummary, 2> sharp_edges = {{
      {.visits = 200, .wl = 0.10f, .d = 0.05f},
      {.visits = 100, .wl = 0.08f, .d = 0.05f},
  }};
  const std::array<TimeManager::RootEdgeSummary, 2> drawish_edges = {{
      {.visits = 200, .wl = 0.10f, .d = 0.90f},
      {.visits = 100, .wl = 0.08f, .d = 0.90f},
  }};
  const std::array<TimeManager::RootEdgeSummary, 2> decisive_edges = {{
      {.visits = 200, .wl = 0.90f, .d = 0.05f},
      {.visits = 100, .wl = 0.88f, .d = 0.05f},
  }};
  const int64_t sharp_ms =
      measure_target_ms({.visits_completed_count = 300,
                         .batches_completed_count = 4,
                         .root_edges_count = 20,
                         .tried_edges = sharp_edges});
  const int64_t drawish_ms =
      measure_target_ms({.visits_completed_count = 300,
                         .batches_completed_count = 4,
                         .root_edges_count = 20,
                         .tried_edges = drawish_edges});
  const int64_t decisive_ms =
      measure_target_ms({.visits_completed_count = 300,
                         .batches_completed_count = 4,
                         .root_edges_count = 20,
                         .tried_edges = decisive_edges});
  EXPECT_GT(sharp_ms, drawish_ms);
  EXPECT_GT(sharp_ms, decisive_ms);

  // 4. Heavy tree reuse reduces target time compared to a fresh root.
  const int64_t fresh_ms = measure_target_ms(
      {.reused_root_visits_count = 0,
       .visits_completed_count = 300,
       .batches_completed_count = 4,
       .root_edges_count = 20,
       .tried_edges = sharp_edges},
      /*move1_visits=*/2000);
  const int64_t reused_ms = measure_target_ms(
      {.reused_root_visits_count = 50'000,
       .visits_completed_count = 300,
       .batches_completed_count = 4,
       .root_edges_count = 20,
       .tried_edges = sharp_edges},
      /*move1_visits=*/2000);
  EXPECT_LT(reused_ms, fresh_ms);

  // 5. Single legal move (root_edges_count < 2) or zero leader visits returns
  //    neutral multiplier 1.0 (equal targets).
  const std::array<TimeManager::RootEdgeSummary, 1> single_edge = {
      {{.visits = 300, .wl = 0.0f, .d = 0.0f}}};
  const int64_t single_move_ms =
      measure_target_ms({.visits_completed_count = 300,
                         .batches_completed_count = 4,
                         .root_edges_count = 1,
                         .tried_edges = single_edge});
  const std::array<TimeManager::RootEdgeSummary, 2> zero_visit_edges = {
      {{.visits = 0, .wl = 0.0f, .d = 0.0f},
       {.visits = 0, .wl = 0.0f, .d = 0.0f}}};
  const int64_t zero_visit_ms =
      measure_target_ms({.visits_completed_count = 0,
                         .batches_completed_count = 0,
                         .root_edges_count = 20,
                         .tried_edges = zero_visit_edges});
  EXPECT_EQ(single_move_ms, zero_visit_ms);
}

TEST(Lc5TimeManagerTest, LeaderFlipQShiftAndBatchEmaOverturnExtendTarget) {
  const GoParams params{.wtime = 120'200, .winc = 1000};

  // A. Sticky leader flip after >= 64 visits extends target time.
  {
    TimeManager no_flip_mgr;
    TimeManager flip_mgr;
    CompleteFirstMove(no_flip_mgr, 200, 2000);
    CompleteFirstMove(flip_mgr, 200, 2000);
    auto no_flip = no_flip_mgr.StartMove(kConfig, params, false, 30, kStart);
    auto flip = flip_mgr.StartMove(kConfig, params, false, 30, kStart);

    const std::array<TimeManager::RootEdgeSummary, 2> init_a_leads = {{
        {.visits = 80, .wl = 0.10f, .d = 0.45f},
        {.visits = 40, .wl = 0.08f, .d = 0.45f},
    }};
    const std::array<TimeManager::RootEdgeSummary, 2> init_b_leads = {{
        {.visits = 40, .wl = 0.08f, .d = 0.45f},
        {.visits = 80, .wl = 0.10f, .d = 0.45f},
    }};
    const std::array<TimeManager::RootEdgeSummary, 2> final_b_leads = {{
        {.visits = 100, .wl = 0.08f, .d = 0.45f},
        {.visits = 200, .wl = 0.10f, .d = 0.45f},
    }};
    // Latch initial leaders after 64 visits.
    no_flip.Update({.visits_completed_count = 120,
                    .batches_completed_count = 2,
                    .root_edges_count = 20,
                    .tried_edges = init_b_leads},
                   kStart + milliseconds(20));
    flip.Update({.visits_completed_count = 120,
                 .batches_completed_count = 2,
                 .root_edges_count = 20,
                 .tried_edges = init_a_leads},
                kStart + milliseconds(20));

    const auto u_no_flip = no_flip.Update({.visits_completed_count = 300,
                                           .batches_completed_count = 4,
                                           .root_edges_count = 20,
                                           .tried_edges = final_b_leads},
                                          kStart + milliseconds(60));
    const auto u_flip = flip.Update({.visits_completed_count = 300,
                                     .batches_completed_count = 4,
                                     .root_edges_count = 20,
                                     .tried_edges = final_b_leads},
                                    kStart + milliseconds(60));
    EXPECT_GT(DeadlineMs(u_flip.next_deadline),
              DeadlineMs(u_no_flip.next_deadline));
  }

  // B. Baseline symmetric leader Q shift (|q1 - q_init|) extends target time
  //    even as tried_edges grows (verifying growing tried_edges prefix does not
  //    wipe edge state).
  {
    TimeManager steady_mgr;
    TimeManager shift_mgr;
    CompleteFirstMove(steady_mgr, 200, 2000, kBaselineConfig);
    CompleteFirstMove(shift_mgr, 200, 2000, kBaselineConfig);
    auto steady =
        steady_mgr.StartMove(kBaselineConfig, params, false, 30, kStart);
    auto shifted =
        shift_mgr.StartMove(kBaselineConfig, params, false, 30, kStart);

    const std::array<TimeManager::RootEdgeSummary, 1> init_steady = {
        {{.visits = 10, .wl = 0.25f, .d = 0.45f}}};
    const std::array<TimeManager::RootEdgeSummary, 1> init_shifted = {
        {{.visits = 10, .wl = 0.05f, .d = 0.45f}}};
    steady.Update({.visits_completed_count = 10,
                   .batches_completed_count = 1,
                   .root_edges_count = 20,
                   .tried_edges = init_steady},
                  kStart + milliseconds(10));
    shifted.Update({.visits_completed_count = 10,
                    .batches_completed_count = 1,
                    .root_edges_count = 20,
                    .tried_edges = init_shifted},
                   kStart + milliseconds(10));

    // Grow tried_edges from 1 to 3; leader now has wl = 0.25 in both cases.
    const std::array<TimeManager::RootEdgeSummary, 3> later = {{
        {.visits = 200, .wl = 0.25f, .d = 0.45f},
        {.visits = 50, .wl = 0.15f, .d = 0.45f},
        {.visits = 10, .wl = 0.00f, .d = 0.45f},
    }};
    const auto u_steady = steady.Update({.visits_completed_count = 260,
                                         .batches_completed_count = 4,
                                         .root_edges_count = 20,
                                         .tried_edges = later},
                                        kStart + milliseconds(50));
    const auto u_shifted = shifted.Update({.visits_completed_count = 260,
                                           .batches_completed_count = 4,
                                           .root_edges_count = 20,
                                           .tried_edges = later},
                                          kStart + milliseconds(50));
    EXPECT_GT(DeadlineMs(u_shifted.next_deadline),
              DeadlineMs(u_steady.next_deadline));
  }

  // C. Baseline harmonic batch-EMA overturn triggers even when mean q1 > q2, is
  //    polling-rate invariant, and caps smart-pruning factor to overturn_spf.
  {
    TimeManager ema_mgr;
    TimeManager flat_mgr;
    CompleteFirstMove(ema_mgr, 200, 2000, kBaselineConfig);
    CompleteFirstMove(flat_mgr, 200, 2000, kBaselineConfig);
    TimeManager::Config high_spf{.move_overhead_ms = 200,
                                 .smart_pruning_factor = 2.0f,
                                 .is_vigilance_enabled = false};
    auto ema_budget = ema_mgr.StartMove(high_spf, params, false, 30, kStart);
    auto flat_budget = flat_mgr.StartMove(high_spf, params, false, 30, kStart);

    // Step 1: edge 0 starts ahead (0.30), edge 1 starts lower (0.10).
    const std::array<TimeManager::RootEdgeSummary, 2> step1_ema = {{
        {.visits = 100, .wl = 0.30f, .d = 0.45f},
        {.visits = 20, .wl = 0.10f, .d = 0.45f},
    }};
    // Flat control starts at the final means directly so EMA equals mean.
    const std::array<TimeManager::RootEdgeSummary, 2> step2 = {{
        {.visits = 150, .wl = 0.25f, .d = 0.45f},
        {.visits = 60, .wl = 0.22f, .d = 0.45f},
    }};
    ema_budget.Update({.visits_completed_count = 120,
                       .batches_completed_count = 1,
                       .root_edges_count = 20,
                       .tried_edges = step1_ema},
                      kStart + milliseconds(10));
    flat_budget.Update({.visits_completed_count = 120,
                        .batches_completed_count = 1,
                        .root_edges_count = 20,
                        .tried_edges = step2},
                       kStart + milliseconds(10));

    // Repeated polls with unchanged visits must not drift EMA.
    for (int poll = 0; poll < 10; ++poll) {
      ema_budget.Update({.visits_completed_count = 120,
                         .batches_completed_count = 1,
                         .root_edges_count = 20,
                         .tried_edges = step1_ema},
                        kStart + milliseconds(15 + poll));
    }

    // Step 2: edge 0's new 50 visits averaged 0.15 (dropping mean 0.30 -> 0.25),
    // while edge 1's new 40 visits averaged 0.28 (raising mean 0.10 -> 0.22).
    // Mean q1 (0.25) > q2 (0.22), yet ema_h3[1] > ema_h3[0] + 0.012 triggers
    // EMA overturn!
    const TimeManager::SearchProgress final_progress{
        .visits_completed_count = 400,
        .batches_completed_count = 4,
        .root_edges_count = 20,
        .tried_edges = step2,
    };
    const auto u_ema =
        ema_budget.Update(final_progress, kStart + milliseconds(300));
    const auto u_flat =
        flat_budget.Update(final_progress, kStart + milliseconds(300));
    EXPECT_GT(DeadlineMs(u_ema.next_deadline),
              DeadlineMs(u_flat.next_deadline));
    // Overturn both raises target time AND caps effective spf from 2.0 to 1.0,
    // producing a much larger remaining_visits_estimate.
    ASSERT_TRUE(u_ema.remaining_visits_estimate.has_value());
    ASSERT_TRUE(u_flat.remaining_visits_estimate.has_value());
    EXPECT_GT(*u_ema.remaining_visits_estimate,
              *u_flat.remaining_visits_estimate * 2);
  }
}

TEST(Lc5TimeManagerTest, SmartPruningGatesAndEarlyMoveNpsBlending) {
  // 1. Disabled for movetime, infinite, ponder, no clock, and spf == 0.
  for (const GoParams& params : {GoParams{.wtime = 10200, .ponder = true},
                                 GoParams{.wtime = 10200, .infinite = true},
                                 GoParams{.wtime = 10200, .movetime = 1000},
                                 GoParams{}}) {
    TimeManager manager;
    auto budget = manager.StartMove(kConfig, params, false, 0, kStart);
    const std::array<TimeManager::RootEdgeSummary, 2> edges = {
        {{.visits = 500, .wl = 0.0f, .d = 0.5f},
         {.visits = 10, .wl = 0.0f, .d = 0.5f}}};
    const TimeManager::SearchProgress progress{.visits_completed_count = 510,
                                               .batches_completed_count = 5,
                                               .root_edges_count = 20,
                                               .tried_edges = edges};
    budget.Update(progress, kStart + milliseconds(10));
    EXPECT_EQ(
        budget.Update(progress, kStart + milliseconds(300))
            .remaining_visits_estimate,
        std::nullopt);
  }

  // 2. Adaptive STC-like fair_move (~200ms) -> eff_tol_ms = 0.08 * 200 = 16ms
  //    (< 200ms), so smart pruning requires:
  //    - >= 16ms after first_visit_time
  //    - visits_completed_count >= 256
  //    - batches_completed_count >= 2
  {
    TimeManager manager;
    CompleteFirstMove(manager, /*elapsed_ms=*/200,
                      /*visits_completed_count=*/2000);  // ema_nps = 10,000.
    auto budget = manager.StartMove(
        kConfig, GoParams{.wtime = 10200, .winc = 0}, false, 0, kStart);
    const std::array<TimeManager::RootEdgeSummary, 2> edges = {
        {{.visits = 300, .wl = 0.10f, .d = 0.45f},
         {.visits = 50, .wl = 0.05f, .d = 0.45f}}};
    // First visit sets first_visit_time_ at +10ms and returns nullopt.
    EXPECT_EQ(budget
                  .Update({.visits_completed_count = 100,
                           .batches_completed_count = 1,
                           .root_edges_count = 20,
                           .tried_edges = edges},
                          kStart + milliseconds(10))
                  .remaining_visits_estimate,
              std::nullopt);
    // Before 16ms tolerance (+24ms = 14ms after first visit): still nullopt.
    EXPECT_EQ(budget
                  .Update({.visits_completed_count = 300,
                           .batches_completed_count = 2,
                           .root_edges_count = 20,
                           .tried_edges = edges},
                          kStart + milliseconds(24))
                  .remaining_visits_estimate,
              std::nullopt);
    // Past tolerance (+30ms = 20ms after first visit), but visits < 256:
    // nullopt.
    EXPECT_EQ(budget
                  .Update({.visits_completed_count = 255,
                           .batches_completed_count = 2,
                           .root_edges_count = 20,
                           .tried_edges = edges},
                          kStart + milliseconds(30))
                  .remaining_visits_estimate,
              std::nullopt);
    // Past tolerance and visits >= 256, but batches < 2: nullopt.
    EXPECT_EQ(budget
                  .Update({.visits_completed_count = 256,
                           .batches_completed_count = 1,
                           .root_edges_count = 20,
                           .tried_edges = edges},
                          kStart + milliseconds(30))
                  .remaining_visits_estimate,
              std::nullopt);
    // All gates satisfied: produces a finite estimate.
    EXPECT_NE(budget
                  .Update({.visits_completed_count = 256,
                           .batches_completed_count = 2,
                           .root_edges_count = 20,
                           .tried_edges = edges},
                          kStart + milliseconds(30))
                  .remaining_visits_estimate,
              std::nullopt);
  }

  // 3. Early-move NPS blend (< 120ms): higher ema_nps from move 1 raises the
  //    early remaining_visits_estimate compared to lower ema_nps.
  {
    const auto early_estimate = [](uint64_t move1_visits) {
      TimeManager manager;
      CompleteFirstMove(manager, /*elapsed_ms=*/100, move1_visits);
      auto budget = manager.StartMove(
          kConfig, GoParams{.wtime = 20200, .winc = 200}, false, 20, kStart);
      const std::array<TimeManager::RootEdgeSummary, 2> edges = {
          {{.visits = 300, .wl = 0.10f, .d = 0.45f},
           {.visits = 100, .wl = 0.08f, .d = 0.45f}}};
      budget.Update({.visits_completed_count = 100,
                     .batches_completed_count = 1,
                     .root_edges_count = 20,
                     .tried_edges = edges},
                    kStart + milliseconds(10));
      // fair_move ~= 677ms -> eff_tol_ms = 54ms; at +80ms (70ms after first
      // visit) we are past tolerance and still inside the 120ms NPS blend
      // window.
      const auto update = budget.Update({.visits_completed_count = 400,
                                         .batches_completed_count = 3,
                                         .root_edges_count = 20,
                                         .tried_edges = edges},
                                        kStart + milliseconds(80));
      EXPECT_TRUE(update.remaining_visits_estimate.has_value());
      return update.remaining_visits_estimate.value_or(0);
    };
    EXPECT_GT(early_estimate(/*move1_visits=*/50'000),
              early_estimate(/*move1_visits=*/1'000));
  }

  // 4. Move 1 uses default 200ms smart-pruning tolerance without sp_min_nodes.
  {
    TimeManager manager;
    auto move1 = manager.StartMove(kConfig, GoParams{.wtime = 60'200}, false, 0,
                                   kStart);
    const std::array<TimeManager::RootEdgeSummary, 2> edges = {
        {{.visits = 50, .wl = 0.10f, .d = 0.45f},
         {.visits = 10, .wl = 0.05f, .d = 0.45f}}};
    const TimeManager::SearchProgress progress{.visits_completed_count = 60,
                                               .batches_completed_count = 1,
                                               .root_edges_count = 20,
                                               .tried_edges = edges};
    EXPECT_EQ(move1.Update(progress, kStart + milliseconds(10))
                  .remaining_visits_estimate,
              std::nullopt);
    EXPECT_EQ(move1.Update(progress, kStart + milliseconds(209))
                  .remaining_visits_estimate,
              std::nullopt);
    EXPECT_NE(move1.Update(progress, kStart + milliseconds(210))
                  .remaining_visits_estimate,
              std::nullopt);
  }
}

TEST(Lc5TimeManagerTest,
     RemainingVisitsEstimateIsContinuousAcrossBlendWindowWithDelayedFirstVisit) {
  // Delayed first_visit_time_ (e.g. prep or first-batch GPU latency) must not
  // cause an NPS discontinuity or spike when crossing kNpsBlendWindowMs (120ms).
  TimeManager manager;
  CompleteFirstMove(manager, /*elapsed_ms=*/200,
                    /*visits_completed_count=*/1000);  // ema_nps = 5,000.
  auto budget = manager.StartMove(kConfig, GoParams{.wtime = 10200, .winc = 0},
                                  false, 0, kStart);
  const std::array<TimeManager::RootEdgeSummary, 2> edges = {
      {{.visits = 300, .wl = 0.10f, .d = 0.45f},
       {.visits = 50, .wl = 0.05f, .d = 0.45f}}};

  // First visit arrives late at +100ms; fair_move ~= 194ms -> eff_tol_ms = 15ms.
  EXPECT_EQ(budget
                .Update({.visits_completed_count = 256,
                         .batches_completed_count = 1,
                         .root_edges_count = 20,
                         .tried_edges = edges},
                        kStart + milliseconds(100))
                .remaining_visits_estimate,
            std::nullopt);

  // Just before (119ms) and at (120ms) the 120ms blend boundary, both past the
  // 15ms tolerance: estimate must remain continuous without jumping upward.
  const auto before_boundary = budget.Update({.visits_completed_count = 350,
                                              .batches_completed_count = 3,
                                              .root_edges_count = 20,
                                              .tried_edges = edges},
                                             kStart + milliseconds(119));
  const auto at_boundary = budget.Update({.visits_completed_count = 353,
                                          .batches_completed_count = 3,
                                          .root_edges_count = 20,
                                          .tried_edges = edges},
                                         kStart + milliseconds(120));
  ASSERT_FALSE(before_boundary.is_time_up);
  ASSERT_FALSE(at_boundary.is_time_up);
  ASSERT_TRUE(before_boundary.remaining_visits_estimate.has_value());
  ASSERT_TRUE(at_boundary.remaining_visits_estimate.has_value());
  EXPECT_LE(*at_boundary.remaining_visits_estimate,
            *before_boundary.remaining_visits_estimate);
  EXPECT_GT(*at_boundary.remaining_visits_estimate * 100,
            *before_boundary.remaining_visits_estimate * 95);

  // When first_visit_time_ arrives at/past 120ms (e.g. +120ms, queried at
  // +136ms), NPS must still use elapsed_ms (136ms), not eval_elapsed_ms (16ms).
  TimeManager late_manager;
  CompleteFirstMove(late_manager, /*elapsed_ms=*/200,
                    /*visits_completed_count=*/1000);
  auto late_budget = late_manager.StartMove(
      kConfig, GoParams{.wtime = 10200, .winc = 0}, false, 0, kStart);
  EXPECT_EQ(late_budget
                .Update({.visits_completed_count = 256,
                         .batches_completed_count = 1,
                         .root_edges_count = 20,
                         .tried_edges = edges},
                        kStart + milliseconds(120))
                .remaining_visits_estimate,
            std::nullopt);
  const auto late_now = kStart + milliseconds(136);
  const auto late_update = late_budget.Update({.visits_completed_count = 350,
                                               .batches_completed_count = 3,
                                               .root_edges_count = 20,
                                               .tried_edges = edges},
                                              late_now);
  ASSERT_FALSE(late_update.is_time_up);
  ASSERT_TRUE(late_update.next_deadline.has_value());
  ASSERT_TRUE(late_update.remaining_visits_estimate.has_value());
  const double remaining_s =
      std::chrono::duration<double>(*late_update.next_deadline - late_now)
          .count();
  const double expected_nps = 1000.0 * (350.0 + 300.0) / 136.0;
  const uint64_t expected_visits = static_cast<uint64_t>(
      remaining_s * expected_nps / static_cast<double>(kConfig.smart_pruning_factor));
  EXPECT_NEAR(static_cast<double>(*late_update.remaining_visits_estimate),
              static_cast<double>(expected_visits), 1.0);
}

TEST(Lc5TimeManagerTest, CrossMoveLogPaceAdaptsAndNonClockOrAbortNeverMutate) {
  const GoParams params{.wtime = 60'200, .winc = 600};
  const std::array<TimeManager::RootEdgeSummary, 2> neutral_edges = {
      {{.visits = 200, .wl = 0.10f, .d = 0.45f},
       {.visits = 60, .wl = 0.065f, .d = 0.45f}}};
  const TimeManager::SearchProgress progress{.visits_completed_count = 260,
                                             .batches_completed_count = 4,
                                             .root_edges_count = 20,
                                             .tried_edges = neutral_edges};

  const auto probe_target_ms = [&](TimeManager& manager) {
    auto b = manager.StartMove(kConfig, params, false, 20, kStart);
    return DeadlineMs(b.Update(progress, kStart + milliseconds(50)).next_deadline);
  };

  TimeManager underspend_mgr;
  TimeManager overspend_mgr;
  CompleteFirstMove(underspend_mgr, 200, 2000);
  CompleteFirstMove(overspend_mgr, 200, 2000);
  const int64_t initial_target = probe_target_ms(underspend_mgr);

  // Underspending relative to fair_move raises log_pace -> larger target.
  for (int i = 0; i < 3; ++i) {
    auto b = underspend_mgr.StartMove(kConfig, params, false, 20, kStart);
    b.Finish(kStart + milliseconds(100), 2000);
  }
  const int64_t after_underspend = probe_target_ms(underspend_mgr);
  EXPECT_GT(after_underspend, initial_target);

  // Overspending relative to fair_move lowers log_pace -> smaller target.
  for (int i = 0; i < 3; ++i) {
    auto b = overspend_mgr.StartMove(kConfig, params, false, 20, kStart);
    b.Finish(kStart + milliseconds(5000), 2000);
  }
  const int64_t after_overspend = probe_target_ms(overspend_mgr);
  EXPECT_LT(after_overspend, initial_target);

  // Non-clock searches and dropped/aborted budgets leave state untouched.
  for (const GoParams& non_clock : {GoParams{.wtime = 60'200, .ponder = true},
                                    GoParams{.wtime = 60'200, .infinite = true},
                                    GoParams{.wtime = 60'200, .movetime = 700},
                                    GoParams{.nodes = 100}, GoParams{}}) {
    auto b = underspend_mgr.StartMove(kConfig, non_clock, false, 20, kStart);
    b.Finish(kStart + std::chrono::hours(1), 1'000'000);
  }
  {
    auto aborted = underspend_mgr.StartMove(kConfig, params, false, 20, kStart);
    (void)aborted.Update(progress, kStart + milliseconds(50));
  }
  EXPECT_EQ(probe_target_ms(underspend_mgr), after_underspend);
}

TEST(Lc5TimeManagerTest, Survives200MoveStcAndLtcGamesWithoutFlagging) {
  struct Scenario {
    int64_t initial_time_ms;
    int64_t increment_ms;
  };
  for (const auto& [initial_time_ms, increment_ms] :
       {Scenario{8000, 80}, Scenario{40000, 400}, Scenario{200000, 2000}}) {
    SCOPED_TRACE(initial_time_ms);
    // 1. Worst-case full hard-cap spend on every move for 200 moves.
    {
      TimeManager manager;
      GoParams params{.wtime = initial_time_ms, .winc = increment_ms};
      for (int move = 0; move < 200; ++move) {
        SCOPED_TRACE(move);
        auto budget = manager.StartMove(kConfig, params, false,
                                        /*game_ply=*/2 * move, kStart);
        ASSERT_FALSE(budget.ShouldStop(kStart));
        const int64_t hard_cap_ms = HardDeadlineMs(budget);
        EXPECT_GT(hard_cap_ms, 0);
        EXPECT_LE(hard_cap_ms, *params.wtime - kConfig.move_overhead_ms);
        budget.Finish(kStart + milliseconds(hard_cap_ms),
                      static_cast<uint64_t>(hard_cap_ms) * 10);
        *params.wtime += *params.winc - hard_cap_ms;
        EXPECT_GT(*params.wtime, kConfig.move_overhead_ms);
      }
    }
    // 2. UHO book exit (ply 16) with smart-pruned early stops, minimax alarm
    //    overtimes, falling evals, dead draws, and tactical spikes up to
    //    hard_cap.
    {
      TimeManager manager;
      GoParams params{.wtime = initial_time_ms, .winc = increment_ms};
      for (int move = 0; move < 200; ++move) {
        SCOPED_TRACE(move);
        auto budget = manager.StartMove(kConfig, params, false,
                                        /*game_ply=*/16 + 2 * move, kStart);
        ASSERT_FALSE(budget.ShouldStop(kStart));
        const int64_t hard_cap_ms = HardDeadlineMs(budget);
        EXPECT_LE(hard_cap_ms, *params.wtime - kConfig.move_overhead_ms);

        // Alternate between minimax-alarm traps, dead draws, and normal moves.
        const bool is_alarm_move = (move % 7 == 3);
        const bool is_dead_draw = (move % 7 == 5);
        const std::array<TimeManager::RootEdgeSummary, 2> edges =
            is_alarm_move
                ? std::array<TimeManager::RootEdgeSummary, 2>{{
                      {.visits = 400,
                       .wl = 0.25f,
                       .d = 0.20f,
                       .mm_wl = 0.05f,
                       .has_mm_wl = true},
                      {.visits = 50,
                       .wl = 0.15f,
                       .d = 0.20f,
                       .mm_wl = 0.20f,
                       .has_mm_wl = true},
                  }}
                : (is_dead_draw
                       ? std::array<TimeManager::RootEdgeSummary, 2>{{
                             {.visits = 400,
                              .wl = 0.02f,
                              .d = 0.92f,
                              .mm_wl = 0.02f,
                              .has_mm_wl = true},
                             {.visits = 50,
                              .wl = -0.08f,
                              .d = 0.90f,
                              .mm_wl = -0.08f,
                              .has_mm_wl = true},
                         }}
                       : std::array<TimeManager::RootEdgeSummary, 2>{{
                             {.visits = 300,
                              .wl = 0.15f,
                              .d = 0.40f,
                              .mm_wl = 0.15f,
                              .has_mm_wl = true},
                             {.visits = 100,
                              .wl = 0.10f,
                              .d = 0.40f,
                              .mm_wl = 0.10f,
                              .has_mm_wl = true},
                         }});
        const TimeManager::SearchProgress progress{
            .visits_completed_count = 450,
            .batches_completed_count = 4,
            .root_edges_count = 20,
            .tried_edges = edges,
        };
        const auto mid_update =
            budget.Update(progress, kStart + milliseconds(1));
        int64_t spent_ms = (move % 5 == 4)
                               ? hard_cap_ms
                               : std::max<int64_t>(1, hard_cap_ms / 4);
        if (is_alarm_move && !mid_update.is_time_up &&
            mid_update.next_deadline) {
          const int64_t target_ms = DeadlineMs(mid_update.next_deadline);
          const auto at_target =
              budget.Update(progress, kStart + milliseconds(target_ms));
          if (!at_target.is_time_up && at_target.next_deadline) {
            const int64_t extended_ms = DeadlineMs(at_target.next_deadline);
            EXPECT_LE(extended_ms, hard_cap_ms);
            spent_ms = extended_ms;
          } else {
            spent_ms = std::min(target_ms, hard_cap_ms);
          }
        }
        EXPECT_LE(spent_ms, hard_cap_ms);
        budget.Finish(kStart + milliseconds(spent_ms),
                      static_cast<uint64_t>(spent_ms) * 10);
        *params.wtime += *params.winc - spent_ms;
        EXPECT_GT(*params.wtime, kConfig.move_overhead_ms);
      }
    }
  }
}

TEST(Lc5TimeManagerTest, VigilanceDisabledIsBitIdenticalToBaseline) {
  const GoParams params{.wtime = 60'200, .winc = 600};
  const TimeManager::Config baseline_a{.move_overhead_ms = 200,
                                       .smart_pruning_factor = 1.33f,
                                       .is_vigilance_enabled = false,
                                       .minimax_alarm_weight = 0.0f,
                                       .falling_eval_weight = 0.0f,
                                       .dead_draw_discount = 0.0f,
                                       .decisive_win_q = 0.45f};
  const TimeManager::Config baseline_b{.move_overhead_ms = 200,
                                       .smart_pruning_factor = 1.33f,
                                       .is_vigilance_enabled = false,
                                       .minimax_alarm_weight = 2.5f,
                                       .falling_eval_weight = 2.5f,
                                       .dead_draw_discount = 1.5f,
                                       .decisive_win_q = 0.95f};

  TimeManager mgr_a;
  TimeManager mgr_b;
  // Move 1: record different WLs to ensure prev_move_best_wl_ is ignored when
  // vigilance is disabled.
  {
    auto m1_a = mgr_a.StartMove(baseline_a, params, false, 16, kStart);
    auto m1_b = mgr_b.StartMove(baseline_b, params, false, 16, kStart);
    const std::array<TimeManager::RootEdgeSummary, 1> w1_a = {
        {{.visits = 300, .wl = 0.10f, .d = 0.40f}}};
    const std::array<TimeManager::RootEdgeSummary, 1> w1_b = {
        {{.visits = 300, .wl = 0.90f, .d = 0.40f}}};
    m1_a.Update({.visits_completed_count = 300,
                 .batches_completed_count = 3,
                 .root_edges_count = 20,
                 .tried_edges = w1_a},
                kStart + milliseconds(50));
    m1_b.Update({.visits_completed_count = 300,
                 .batches_completed_count = 3,
                 .root_edges_count = 20,
                 .tried_edges = w1_b},
                kStart + milliseconds(50));
    m1_a.Finish(kStart + milliseconds(200), 2000);
    m1_b.Finish(kStart + milliseconds(200), 2000);
  }

  // Move 2: compare with/without mm_wl refutation, dead draw, conversion band,
  // and at target deadline (no overtime when disabled).
  auto m2_a = mgr_a.StartMove(baseline_a, params, false, 18, kStart);
  auto m2_b = mgr_b.StartMove(baseline_b, params, false, 18, kStart);
  const std::array<TimeManager::RootEdgeSummary, 2> no_mm_edges = {{
      {.visits = 400, .wl = 0.55f, .d = 0.90f},
      {.visits = 40, .wl = 0.40f, .d = 0.85f},
  }};
  const std::array<TimeManager::RootEdgeSummary, 2> alarm_mm_edges = {{
      {.visits = 400,
       .wl = 0.55f,
       .d = 0.90f,
       .mm_wl = 0.10f,
       .has_mm_wl = true},
      {.visits = 40,
       .wl = 0.40f,
       .d = 0.85f,
       .mm_wl = 0.50f,
       .has_mm_wl = true},
  }};
  const TimeManager::SearchProgress prog_a{.visits_completed_count = 440,
                                           .batches_completed_count = 4,
                                           .root_edges_count = 20,
                                           .tried_edges = no_mm_edges};
  const TimeManager::SearchProgress prog_b{.visits_completed_count = 440,
                                           .batches_completed_count = 4,
                                           .root_edges_count = 20,
                                           .tried_edges = alarm_mm_edges};

  for (int64_t t_ms : {10, 300}) {
    const auto ua = m2_a.Update(prog_a, kStart + milliseconds(t_ms));
    const auto ub = m2_b.Update(prog_b, kStart + milliseconds(t_ms));
    EXPECT_EQ(ua.is_time_up, ub.is_time_up);
    EXPECT_EQ(ua.next_deadline, ub.next_deadline);
    EXPECT_EQ(ua.remaining_visits_estimate, ub.remaining_visits_estimate);
  }
  const auto probe = m2_a.Update(prog_a, kStart + milliseconds(300));
  ASSERT_TRUE(probe.next_deadline.has_value());
  const auto at_target_a = m2_a.Update(prog_a, *probe.next_deadline);
  const auto at_target_b = m2_b.Update(prog_b, *probe.next_deadline);
  EXPECT_TRUE(at_target_a.is_time_up);
  EXPECT_TRUE(at_target_b.is_time_up);
  EXPECT_EQ(at_target_a.next_deadline, at_target_b.next_deadline);
  EXPECT_EQ(at_target_a.remaining_visits_estimate,
            at_target_b.remaining_visits_estimate);
}

TEST(Lc5TimeManagerTest,
     MinimaxWatchdogExtendsVetoesSmartPruningAndGrantsSingleOvertime) {
  const GoParams params{.wtime = 120'200, .winc = 1000};

  // 1. Diluted mean (wl = 0.25) + collapsed mm_wl = 0.05 (gap = 0.20,
  //    alarm = 0.14) extends target time and hard-vetoes smart pruning,
  //    whereas matching mm_wl = 0.25 allows smart pruning.
  TimeManager calm_mgr;
  TimeManager alarm_mgr;
  CompleteFirstMove(calm_mgr, 200, 2000);
  CompleteFirstMove(alarm_mgr, 200, 2000);
  auto calm = calm_mgr.StartMove(kConfig, params, false, 30, kStart);
  auto alarm = alarm_mgr.StartMove(kConfig, params, false, 30, kStart);

  const std::array<TimeManager::RootEdgeSummary, 2> calm_edges = {{
      {.visits = 500,
       .wl = 0.25f,
       .d = 0.40f,
       .mm_wl = 0.25f,
       .has_mm_wl = true},
      {.visits = 40,
       .wl = 0.10f,
       .d = 0.40f,
       .mm_wl = 0.10f,
       .has_mm_wl = true},
  }};
  const std::array<TimeManager::RootEdgeSummary, 2> refutation_edges = {{
      {.visits = 500,
       .wl = 0.25f,
       .d = 0.40f,
       .mm_wl = 0.05f,
       .has_mm_wl = true},
      {.visits = 40,
       .wl = 0.10f,
       .d = 0.40f,
       .mm_wl = 0.10f,
       .has_mm_wl = true},
  }};
  const TimeManager::SearchProgress calm_prog{.visits_completed_count = 540,
                                              .batches_completed_count = 4,
                                              .root_edges_count = 20,
                                              .tried_edges = calm_edges};
  const TimeManager::SearchProgress alarm_prog{.visits_completed_count = 540,
                                               .batches_completed_count = 4,
                                               .root_edges_count = 20,
                                               .tried_edges = refutation_edges};

  // Warm up first_visit_time_ then check past tolerance (+300ms).
  calm.Update(calm_prog, kStart + milliseconds(10));
  alarm.Update(alarm_prog, kStart + milliseconds(10));
  const auto u_calm = calm.Update(calm_prog, kStart + milliseconds(300));
  const auto u_alarm = alarm.Update(alarm_prog, kStart + milliseconds(300));

  ASSERT_FALSE(u_calm.is_time_up);
  ASSERT_FALSE(u_alarm.is_time_up);
  EXPECT_TRUE(u_calm.remaining_visits_estimate.has_value());
  EXPECT_EQ(u_alarm.remaining_visits_estimate, std::nullopt);
  const int64_t calm_target_ms = DeadlineMs(u_calm.next_deadline);
  const int64_t alarm_target_ms = DeadlineMs(u_alarm.next_deadline);
  EXPECT_GT(alarm_target_ms, calm_target_ms);

  // 2. Single refutation overtime: when target deadline hits while A > 0.04,
  //    extends once to min(hard_cap_ms, 1.6 * target_ms), never exceeds
  //    hard_cap_ms, and stops at the extended deadline (no second overtime).
  const int64_t hard_cap_ms = HardDeadlineMs(alarm);
  ASSERT_LT(alarm_target_ms, hard_cap_ms);
  const auto at_first_target =
      alarm.Update(alarm_prog, kStart + milliseconds(alarm_target_ms));
  ASSERT_FALSE(at_first_target.is_time_up);
  EXPECT_EQ(at_first_target.remaining_visits_estimate, std::nullopt);
  const int64_t extended_ms = DeadlineMs(at_first_target.next_deadline);
  const int64_t expected_extended_ms = std::min<int64_t>(
      hard_cap_ms, static_cast<int64_t>(static_cast<double>(alarm_target_ms) *
                                        1.6));
  EXPECT_EQ(extended_ms, expected_extended_ms);
  EXPECT_GT(extended_ms, alarm_target_ms);
  EXPECT_LE(extended_ms, hard_cap_ms);

  // Just before extended deadline: still running.
  EXPECT_FALSE(
      alarm.Update(alarm_prog, kStart + milliseconds(extended_ms - 1))
          .is_time_up);
  // At extended deadline: must stop (at most ONE overtime per move).
  const auto at_extended =
      alarm.Update(alarm_prog, kStart + milliseconds(extended_ms));
  EXPECT_TRUE(at_extended.is_time_up);
  EXPECT_EQ(at_extended.remaining_visits_estimate, 0u);

  // 3. Rival minimax lead triggers alarm only when rival visits >= 16.
  {
    TimeManager low_n_mgr;
    TimeManager high_n_mgr;
    CompleteFirstMove(low_n_mgr, 200, 2000);
    CompleteFirstMove(high_n_mgr, 200, 2000);
    auto low_n = low_n_mgr.StartMove(kConfig, params, false, 30, kStart);
    auto high_n = high_n_mgr.StartMove(kConfig, params, false, 30, kStart);

    const std::array<TimeManager::RootEdgeSummary, 2> rival_low_n = {{
        {.visits = 500,
         .wl = 0.20f,
         .d = 0.40f,
         .mm_wl = 0.18f,
         .has_mm_wl = true},
        {.visits = 15,
         .wl = 0.18f,
         .d = 0.40f,
         .mm_wl = 0.32f,
         .has_mm_wl = true},
    }};
    const std::array<TimeManager::RootEdgeSummary, 2> rival_high_n = {{
        {.visits = 500,
         .wl = 0.20f,
         .d = 0.40f,
         .mm_wl = 0.18f,
         .has_mm_wl = true},
        {.visits = 16,
         .wl = 0.18f,
         .d = 0.40f,
         .mm_wl = 0.32f,
         .has_mm_wl = true},
    }};
    const TimeManager::SearchProgress p_low{.visits_completed_count = 515,
                                            .batches_completed_count = 4,
                                            .root_edges_count = 20,
                                            .tried_edges = rival_low_n};
    const TimeManager::SearchProgress p_high{.visits_completed_count = 516,
                                             .batches_completed_count = 4,
                                             .root_edges_count = 20,
                                             .tried_edges = rival_high_n};
    low_n.Update(p_low, kStart + milliseconds(10));
    high_n.Update(p_high, kStart + milliseconds(10));
    const auto u_low = low_n.Update(p_low, kStart + milliseconds(300));
    const auto u_high = high_n.Update(p_high, kStart + milliseconds(300));
    EXPECT_TRUE(u_low.remaining_visits_estimate.has_value());
    EXPECT_EQ(u_high.remaining_visits_estimate, std::nullopt);
    EXPECT_GT(DeadlineMs(u_high.next_deadline),
              DeadlineMs(u_low.next_deadline));
  }

  // 4. Leader actively falling (ema_h3 < best_wl - 0.015) triggers hard SP veto
  //    even without minimax alarm.
  {
    TimeManager fall_mgr;
    CompleteFirstMove(fall_mgr, 200, 2000);
    auto fall = fall_mgr.StartMove(kConfig, params, false, 30, kStart);
    const std::array<TimeManager::RootEdgeSummary, 2> step1 = {{
        {.visits = 200, .wl = 0.30f, .d = 0.40f},
        {.visits = 40, .wl = 0.10f, .d = 0.40f},
    }};
    const std::array<TimeManager::RootEdgeSummary, 2> step2 = {{
        {.visits = 260, .wl = 0.25f, .d = 0.40f},  // Recent 60 visits avg ~0.08
        {.visits = 50, .wl = 0.10f, .d = 0.40f},
    }};
    fall.Update({.visits_completed_count = 240,
                 .batches_completed_count = 2,
                 .root_edges_count = 20,
                 .tried_edges = step1},
                kStart + milliseconds(10));
    const auto u_fall = fall.Update({.visits_completed_count = 310,
                                     .batches_completed_count = 4,
                                     .root_edges_count = 20,
                                     .tried_edges = step2},
                                    kStart + milliseconds(300));
    EXPECT_FALSE(u_fall.is_time_up);
    EXPECT_EQ(u_fall.remaining_visits_estimate, std::nullopt);
  }
}

TEST(Lc5TimeManagerTest, SignedFallingEvalExtendsOnDropAndTrimsOnRise) {
  const GoParams params{
      .wtime = 120'200, .btime = 120'200, .winc = 1000, .binc = 1000};
  const std::array<TimeManager::RootEdgeSummary, 2> current_edges = {{
      {.visits = 300, .wl = 0.20f, .d = 0.45f},
      {.visits = 80, .wl = 0.12f, .d = 0.45f},
  }};
  const TimeManager::SearchProgress current_prog{
      .visits_completed_count = 380,
      .batches_completed_count = 4,
      .root_edges_count = 20,
      .tried_edges = current_edges,
  };

  // A. Cross-move fallingEval: compare move 2 target when move 1 ended at
  //    +0.40 (drop = +0.20), +0.20 (flat = 0.0), or +0.00 (rise = -0.20).
  const auto measure_after_prev_wl = [&](float prev_wl,
                                         bool prev_black = false,
                                         bool reset_between = false) {
    TimeManager mgr;
    auto m1 = mgr.StartMove(kConfig, params, prev_black, 16, kStart);
    const std::array<TimeManager::RootEdgeSummary, 1> prev_edges = {
        {{.visits = 300, .wl = prev_wl, .d = 0.45f}}};
    m1.Update({.visits_completed_count = 300,
               .batches_completed_count = 3,
               .root_edges_count = 20,
               .tried_edges = prev_edges},
              kStart + milliseconds(50));
    m1.Finish(kStart + milliseconds(200), 2000);
    if (reset_between) {
      mgr.Reset();
      CompleteFirstMove(mgr, 200, 2000);
    }
    auto m2 = mgr.StartMove(kConfig, params, /*is_black_to_move=*/false, 18,
                            kStart);
    const auto u = m2.Update(current_prog, kStart + milliseconds(50));
    return DeadlineMs(u.next_deadline);
  };

  const int64_t drop_ms = measure_after_prev_wl(0.40f);
  const int64_t flat_ms = measure_after_prev_wl(0.20f);
  const int64_t rise_ms = measure_after_prev_wl(0.00f);
  EXPECT_GT(drop_ms, flat_ms);
  EXPECT_GT(flat_ms, rise_ms);

  // Reset() clears prev_move_best_wl_ so prior move's drop does not leak.
  const int64_t after_reset_ms =
      measure_after_prev_wl(0.40f, /*prev_black=*/false, /*reset_between=*/true);
  EXPECT_LT(after_reset_ms, drop_ms);

  // Opposite-side previous move WL is ignored (prevents sign inversion).
  const int64_t opp_side_ms =
      measure_after_prev_wl(0.40f, /*prev_black=*/true);
  EXPECT_EQ(opp_side_ms, after_reset_ms);

  // B. In-move fallingEval: drop (0.35 -> 0.20) extends vs flat (0.20 -> 0.20),
  //    while rise (0.05 -> 0.20) trims.
  const auto measure_in_move_from = [&](float init_wl) {
    TimeManager mgr;
    CompleteFirstMove(mgr, 200, 2000);
    auto b = mgr.StartMove(kConfig, params, false, 30, kStart);
    const std::array<TimeManager::RootEdgeSummary, 1> init_edges = {
        {{.visits = 10, .wl = init_wl, .d = 0.45f}}};
    b.Update({.visits_completed_count = 10,
              .batches_completed_count = 1,
              .root_edges_count = 20,
              .tried_edges = init_edges},
             kStart + milliseconds(10));
    const auto u = b.Update(current_prog, kStart + milliseconds(50));
    return DeadlineMs(u.next_deadline);
  };
  const int64_t in_drop_ms = measure_in_move_from(0.35f);
  const int64_t in_flat_ms = measure_in_move_from(0.20f);
  const int64_t in_rise_ms = measure_in_move_from(0.05f);
  EXPECT_GT(in_drop_ms, in_flat_ms);
  EXPECT_GT(in_flat_ms, in_rise_ms);
}

TEST(Lc5TimeManagerTest, AsymmetricConversionAndDeadDrawBanker) {
  const GoParams params{.wtime = 120'200, .winc = 1000};
  const auto measure = [&](TimeManager::Config cfg,
                           const std::array<TimeManager::RootEdgeSummary, 2>& e) {
    TimeManager mgr;
    CompleteFirstMove(mgr, 200, 2000, cfg);
    auto b = mgr.StartMove(cfg, params, false, 40, kStart);
    const auto u = b.Update({.visits_completed_count = 400,
                             .batches_completed_count = 4,
                             .root_edges_count = 20,
                             .tried_edges = e},
                            kStart + milliseconds(50));
    return DeadlineMs(u.next_deadline);
  };

  // 1. Asymmetric conversion band (+0.45..+0.68): winning at +0.60 keeps full
  //    time (higher target than losing at -0.60, which trims above 0.55).
  const std::array<TimeManager::RootEdgeSummary, 2> winning_conversion = {{
      {.visits = 300, .wl = 0.60f, .d = 0.15f},
      {.visits = 100, .wl = 0.55f, .d = 0.15f},
  }};
  const std::array<TimeManager::RootEdgeSummary, 2> losing_position = {{
      {.visits = 300, .wl = -0.60f, .d = 0.15f},
      {.visits = 100, .wl = -0.65f, .d = 0.15f},
  }};
  EXPECT_GT(measure(kConfig, winning_conversion),
            measure(kConfig, losing_position));

  // 2. Dead-draw banker: trims safe high-draw positions (d > 0.85, q_gap > 0.04,
  //    no alarm, eval_drop < 0.02) compared to dead_draw_discount = 0.
  TimeManager::Config no_dd_cfg = kConfig;
  no_dd_cfg.dead_draw_discount = 0.0f;
  const std::array<TimeManager::RootEdgeSummary, 2> safe_draw = {{
      {.visits = 350, .wl = 0.02f, .d = 0.90f, .mm_wl = 0.02f, .has_mm_wl = true},
      {.visits = 50, .wl = -0.06f, .d = 0.88f, .mm_wl = -0.06f, .has_mm_wl = true},
  }};
  EXPECT_LT(measure(kConfig, safe_draw), measure(no_dd_cfg, safe_draw));

  // Dead-draw banker does NOT trigger when q_gap <= 0.04.
  const std::array<TimeManager::RootEdgeSummary, 2> close_draw = {{
      {.visits = 350, .wl = 0.02f, .d = 0.90f, .mm_wl = 0.02f, .has_mm_wl = true},
      {.visits = 50, .wl = 0.00f, .d = 0.88f, .mm_wl = 0.00f, .has_mm_wl = true},
  }};
  EXPECT_EQ(measure(kConfig, close_draw), measure(no_dd_cfg, close_draw));

  // Dead-draw banker does NOT trigger when minimax alarm is active.
  const std::array<TimeManager::RootEdgeSummary, 2> alarmed_draw = {{
      {.visits = 350, .wl = 0.02f, .d = 0.90f, .mm_wl = -0.10f, .has_mm_wl = true},
      {.visits = 50, .wl = -0.06f, .d = 0.88f, .mm_wl = -0.06f, .has_mm_wl = true},
  }};
  EXPECT_EQ(measure(kConfig, alarmed_draw), measure(no_dd_cfg, alarmed_draw));
}

}  // namespace
}  // namespace lczero::lc5

int main(int argc, char** argv) {
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}

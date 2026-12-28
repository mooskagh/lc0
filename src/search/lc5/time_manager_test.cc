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
  const std::array<RootEdgeSummary, 2> easy_edges = {{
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
  const std::array<RootEdgeSummary, 2> easy_edges = {{
      {.visits = 400, .wl = 0.25f, .d = 0.45f},
      {.visits = 20, .wl = 0.05f, .d = 0.45f},
  }};
  const std::array<RootEdgeSummary, 2> hard_edges = {{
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
  const std::array<RootEdgeSummary, 2> noisy_rival = {{
      {.visits = 400, .wl = 0.10f, .d = 0.45f},
      {.visits = 3, .wl = 0.90f, .d = 0.10f},
  }};
  const std::array<RootEdgeSummary, 2> real_rival = {{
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
  const std::array<RootEdgeSummary, 2> sharp_edges = {{
      {.visits = 200, .wl = 0.10f, .d = 0.05f},
      {.visits = 100, .wl = 0.08f, .d = 0.05f},
  }};
  const std::array<RootEdgeSummary, 2> drawish_edges = {{
      {.visits = 200, .wl = 0.10f, .d = 0.90f},
      {.visits = 100, .wl = 0.08f, .d = 0.90f},
  }};
  const std::array<RootEdgeSummary, 2> decisive_edges = {{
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
  const std::array<RootEdgeSummary, 1> single_edge = {
      {{.visits = 300, .wl = 0.0f, .d = 0.0f}}};
  const int64_t single_move_ms =
      measure_target_ms({.visits_completed_count = 300,
                         .batches_completed_count = 4,
                         .root_edges_count = 1,
                         .tried_edges = single_edge});
  const std::array<RootEdgeSummary, 2> zero_visit_edges = {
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

    const std::array<RootEdgeSummary, 2> init_a_leads = {{
        {.visits = 80, .wl = 0.10f, .d = 0.45f},
        {.visits = 40, .wl = 0.08f, .d = 0.45f},
    }};
    const std::array<RootEdgeSummary, 2> init_b_leads = {{
        {.visits = 40, .wl = 0.08f, .d = 0.45f},
        {.visits = 80, .wl = 0.10f, .d = 0.45f},
    }};
    const std::array<RootEdgeSummary, 2> final_b_leads = {{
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

  // B. Leader Q shift (|q1 - q_init|) extends target time even as tried_edges
  //    grows (verifying growing tried_edges prefix does not wipe edge state).
  {
    TimeManager steady_mgr;
    TimeManager shift_mgr;
    CompleteFirstMove(steady_mgr, 200, 2000);
    CompleteFirstMove(shift_mgr, 200, 2000);
    auto steady = steady_mgr.StartMove(kConfig, params, false, 30, kStart);
    auto shifted = shift_mgr.StartMove(kConfig, params, false, 30, kStart);

    const std::array<RootEdgeSummary, 1> init_steady = {
        {{.visits = 10, .wl = 0.25f, .d = 0.45f}}};
    const std::array<RootEdgeSummary, 1> init_shifted = {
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
    const std::array<RootEdgeSummary, 3> later = {{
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

  // C. Harmonic batch-EMA overturn triggers even when mean q1 > q2, is
  //    polling-rate invariant, and caps smart-pruning factor to overturn_spf.
  {
    TimeManager ema_mgr;
    TimeManager flat_mgr;
    CompleteFirstMove(ema_mgr, 200, 2000);
    CompleteFirstMove(flat_mgr, 200, 2000);
    TimeManager::Config high_spf{.move_overhead_ms = 200,
                                 .smart_pruning_factor = 2.0f};
    auto ema_budget = ema_mgr.StartMove(high_spf, params, false, 30, kStart);
    auto flat_budget = flat_mgr.StartMove(high_spf, params, false, 30, kStart);

    // Step 1: edge 0 starts ahead (0.30), edge 1 starts lower (0.10).
    const std::array<RootEdgeSummary, 2> step1_ema = {{
        {.visits = 100, .wl = 0.30f, .d = 0.45f},
        {.visits = 20, .wl = 0.10f, .d = 0.45f},
    }};
    // Flat control starts at the final means directly so EMA equals mean.
    const std::array<RootEdgeSummary, 2> step2 = {{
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
    const std::array<RootEdgeSummary, 2> edges = {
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
    const std::array<RootEdgeSummary, 2> edges = {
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
      const std::array<RootEdgeSummary, 2> edges = {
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
    const std::array<RootEdgeSummary, 2> edges = {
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
  const std::array<RootEdgeSummary, 2> edges = {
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
  const std::array<RootEdgeSummary, 2> neutral_edges = {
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
       {Scenario{8000, 80}, Scenario{40000, 400}}) {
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
    // 2. UHO book exit (ply 16) with smart-pruned early stops and occasional
    //    tactical spikes up to hard_cap.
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
        const int64_t spent_ms = (move % 5 == 4)
                                     ? hard_cap_ms
                                     : std::max<int64_t>(1, hard_cap_ms / 4);
        budget.Finish(kStart + milliseconds(spent_ms),
                      static_cast<uint64_t>(spent_ms) * 10);
        *params.wtime += *params.winc - spent_ms;
        EXPECT_GT(*params.wtime, kConfig.move_overhead_ms);
      }
    }
  }
}

TEST(Lc5TimeManagerTest, ProvenLostRootEdgesAreIgnoredInDifficultyAndOverturn) {
  const GoParams params{.wtime = 60'200, .winc = 600};
  const auto run_adaptive_update =
      [&](std::span<const RootEdgeSummary> edges, uint64_t visits_completed) {
        TimeManager manager;
        CompleteFirstMove(manager, /*elapsed_ms=*/200,
                          /*visits_completed_count=*/2000);
        auto budget = manager.StartMove(kConfig, params, false, 30, kStart);
        // Prime first_visit_time_ so smart pruning estimate is also populated.
        budget.Update({.visits_completed_count = 100,
                       .batches_completed_count = 1,
                       .root_edges_count = 20,
                       .tried_edges = edges},
                      kStart + milliseconds(10));
        return budget.Update({.visits_completed_count = visits_completed,
                              .batches_completed_count = 4,
                              .root_edges_count = 20,
                              .tried_edges = edges},
                             kStart + milliseconds(250));
      };

  // Case 1: Refuted former leader (500 visits, wl = -1.0, is_proven_loss =
  // true) still has more visits than viable best move (100 visits, wl = +0.20)
  // and weak rival (10 visits, wl = -0.05). Must match a clean root without the
  // dead edge (NO false Q-overturn 3.20x panic and NO spf drop to 1.0!).
  const std::array<RootEdgeSummary, 3> with_proven_loss_ex_leader = {{
      {.visits = 500, .wl = -1.0f, .d = 0.0f, .is_proven_loss = true},
      {.visits = 100, .wl = 0.20f, .d = 0.45f, .is_proven_loss = false},
      {.visits = 10, .wl = -0.05f, .d = 0.45f, .is_proven_loss = false},
  }};
  const std::array<RootEdgeSummary, 2> clean_without_ex_leader = {{
      {.visits = 100, .wl = 0.20f, .d = 0.45f, .is_proven_loss = false},
      {.visits = 10, .wl = -0.05f, .d = 0.45f, .is_proven_loss = false},
  }};
  const std::array<RootEdgeSummary, 3> without_loss_flag_panic = {{
      {.visits = 500, .wl = -1.0f, .d = 0.0f, .is_proven_loss = false},
      {.visits = 100, .wl = 0.20f, .d = 0.45f, .is_proven_loss = false},
      {.visits = 10, .wl = -0.05f, .d = 0.45f, .is_proven_loss = false},
  }};
  const auto u_filtered = run_adaptive_update(with_proven_loss_ex_leader, 610);
  const auto u_clean = run_adaptive_update(clean_without_ex_leader, 610);
  const auto u_panic = run_adaptive_update(without_loss_flag_panic, 610);

  EXPECT_EQ(DeadlineMs(u_filtered.next_deadline),
            DeadlineMs(u_clean.next_deadline));
  EXPECT_EQ(u_filtered.remaining_visits_estimate,
            u_clean.remaining_visits_estimate);
  EXPECT_GT(DeadlineMs(u_panic.next_deadline),
            DeadlineMs(u_filtered.next_deadline) * 2);

  // Case 2: Refuted move is #2 in visits (500 vs 600). Excluding it drops
  // visit_ratio from 0.83 to 0.0, matching an uncontested single-leader root.
  const std::array<RootEdgeSummary, 2> proven_loss_second = {{
      {.visits = 500, .wl = -1.0f, .d = 0.0f, .is_proven_loss = true},
      {.visits = 600, .wl = 0.20f, .d = 0.45f, .is_proven_loss = false},
  }};
  const std::array<RootEdgeSummary, 1> uncontested_leader = {{
      {.visits = 600, .wl = 0.20f, .d = 0.45f, .is_proven_loss = false},
  }};
  const std::array<RootEdgeSummary, 2> unflagged_second = {{
      {.visits = 500, .wl = -1.0f, .d = 0.0f, .is_proven_loss = false},
      {.visits = 600, .wl = 0.20f, .d = 0.45f, .is_proven_loss = false},
  }};
  const auto u_second_filtered = run_adaptive_update(proven_loss_second, 1100);
  const auto u_uncontested = run_adaptive_update(uncontested_leader, 1100);
  const auto u_second_unflagged = run_adaptive_update(unflagged_second, 1100);

  EXPECT_EQ(DeadlineMs(u_second_filtered.next_deadline),
            DeadlineMs(u_uncontested.next_deadline));
  EXPECT_GT(DeadlineMs(u_second_unflagged.next_deadline),
            DeadlineMs(u_second_filtered.next_deadline));

  // Case 3: Edge cases — all tried edges proven lost, or only non-lost edge
  // has 0 visits — both remain safe without panicking.
  const std::array<RootEdgeSummary, 2> all_lost = {{
      {.visits = 500, .wl = -1.0f, .d = 0.0f, .is_proven_loss = true},
      {.visits = 100, .wl = -1.0f, .d = 0.0f, .is_proven_loss = true},
  }};
  const auto u_all_lost = run_adaptive_update(all_lost, 600);
  EXPECT_FALSE(u_all_lost.is_time_up);
  ASSERT_TRUE(u_all_lost.next_deadline.has_value());

  const std::array<RootEdgeSummary, 2> zero_visit_survivor = {{
      {.visits = 500, .wl = -1.0f, .d = 0.0f, .is_proven_loss = true},
      {.visits = 0, .wl = 0.0f, .d = 0.0f, .is_proven_loss = false},
  }};
  const auto u_zero_survivor = run_adaptive_update(zero_visit_survivor, 500);
  EXPECT_FALSE(u_zero_survivor.is_time_up);
  EXPECT_LT(DeadlineMs(u_zero_survivor.next_deadline),
            DeadlineMs(u_panic.next_deadline));
}

TEST(Lc5TimeManagerTest, StarvedRivalAndThirdMoveOverturnExtendAndSuspendSp) {
  const GoParams params{.wtime = 120'200, .winc = 1000};

  // 1. Starved #2 rival (visit_ratio = 0.06 <= 0.15) surging in EMA while
  //    leader's raw mean WL is still ahead (old is_ema_overturn blindspot).
  {
    TimeManager starved_mgr;
    TimeManager steady_mgr;
    CompleteFirstMove(starved_mgr, 200, 2000);
    CompleteFirstMove(steady_mgr, 200, 2000);
    auto starved = starved_mgr.StartMove(kConfig, params, false, 30, kStart);
    auto steady = steady_mgr.StartMove(kConfig, params, false, 30, kStart);

    // Leader starts at 4,000v (+0.24), rival at 150v (+0.05).
    const std::array<RootEdgeSummary, 2> step1 = {{
        {.visits = 4000, .wl = 0.24f, .d = 0.45f},
        {.visits = 150, .wl = 0.05f, .d = 0.45f},
    }};
    // Step 2: leader gains 1,000v averaging +0.08 (mean +0.208, ema ~ +0.163),
    // rival gains 150v averaging +0.35 (mean +0.200 < +0.208, ema ~ +0.350).
    // visit_ratio = 300 / 5000 = 0.06.
    const std::array<RootEdgeSummary, 2> step2 = {{
        {.visits = 5000, .wl = 0.208f, .d = 0.45f},
        {.visits = 300, .wl = 0.200f, .d = 0.45f},
    }};
    starved.Update({.visits_completed_count = 200,
                    .batches_completed_count = 2,
                    .root_edges_count = 20,
                    .tried_edges = step1},
                   kStart + milliseconds(10));
    steady.Update({.visits_completed_count = 200,
                   .batches_completed_count = 2,
                   .root_edges_count = 20,
                   .tried_edges = step2},
                  kStart + milliseconds(10));

    const TimeManager::SearchProgress final_progress{
        .visits_completed_count = 1350,
        .batches_completed_count = 10,
        .root_edges_count = 20,
        .tried_edges = step2,
    };
    const auto u_starved =
        starved.Update(final_progress, kStart + milliseconds(300));
    const auto u_steady =
        steady.Update(final_progress, kStart + milliseconds(300));

    EXPECT_FALSE(u_starved.is_time_up);
    EXPECT_GT(DeadlineMs(u_starved.next_deadline),
              DeadlineMs(u_steady.next_deadline) * 2);
    // Starved-rival surge suspends smart pruning so the 4,700 visit gap cannot
    // abort the search or prune the rival; steady control keeps SP active.
    EXPECT_EQ(u_starved.remaining_visits_estimate, std::nullopt);
    EXPECT_TRUE(u_steady.remaining_visits_estimate.has_value());
  }

  // 2. Starved #3 move (not second_index!) surging by LCB > leader WL triggers
  //    overturn extension and suspends smart pruning.
  {
    TimeManager third_mgr;
    TimeManager control_mgr;
    CompleteFirstMove(third_mgr, 200, 2000);
    CompleteFirstMove(control_mgr, 200, 2000);
    auto third_budget = third_mgr.StartMove(kConfig, params, false, 30, kStart);
    auto control_budget =
        control_mgr.StartMove(kConfig, params, false, 30, kStart);

    // Edge 0 leads (5,000v, +0.10), edge 1 is #2 by visits (1,200v, +0.02),
    // edge 2 is #3 starved rival (300v, visit_ratio = 0.06, wl = +0.32 -> LCB
    // ~= 0.32 - 1.5 * sqrt(0.45/300) ~= +0.26 > +0.10).
    const std::array<RootEdgeSummary, 3> surging_third = {{
        {.visits = 5000, .wl = 0.10f, .d = 0.45f},
        {.visits = 1200, .wl = 0.02f, .d = 0.45f},
        {.visits = 300, .wl = 0.32f, .d = 0.45f},
    }};
    const std::array<RootEdgeSummary, 3> quiet_third = {{
        {.visits = 5000, .wl = 0.10f, .d = 0.45f},
        {.visits = 1200, .wl = 0.02f, .d = 0.45f},
        {.visits = 300, .wl = 0.01f, .d = 0.45f},
    }};
    third_budget.Update({.visits_completed_count = 300,
                         .batches_completed_count = 2,
                         .root_edges_count = 20,
                         .tried_edges = surging_third},
                        kStart + milliseconds(10));
    control_budget.Update({.visits_completed_count = 300,
                           .batches_completed_count = 2,
                           .root_edges_count = 20,
                           .tried_edges = quiet_third},
                          kStart + milliseconds(10));

    const auto u_third = third_budget.Update({.visits_completed_count = 6500,
                                              .batches_completed_count = 20,
                                              .root_edges_count = 20,
                                              .tried_edges = surging_third},
                                             kStart + milliseconds(300));
    const auto u_ctrl = control_budget.Update({.visits_completed_count = 6500,
                                               .batches_completed_count = 20,
                                               .root_edges_count = 20,
                                               .tried_edges = quiet_third},
                                              kStart + milliseconds(300));

    EXPECT_GT(DeadlineMs(u_third.next_deadline),
              DeadlineMs(u_ctrl.next_deadline) * 2);
    EXPECT_EQ(u_third.remaining_visits_estimate, std::nullopt);
    EXPECT_TRUE(u_ctrl.remaining_visits_estimate.has_value());
  }

  // 3. Monotonicity across rival_visit_ratio = 0.14 -> 0.16: surging rival
  //    must NOT hit a cliff that contracts target_ms or snaps SP back on.
  {
    TimeManager manager;
    CompleteFirstMove(manager, 200, 2000);
    auto budget = manager.StartMove(kConfig, params, false, 30, kStart);
    const std::array<RootEdgeSummary, 2> at_014 = {{
        {.visits = 10'000, .wl = 0.10f, .d = 0.45f},
        {.visits = 1'400, .wl = 0.30f, .d = 0.45f},
    }};
    const std::array<RootEdgeSummary, 2> at_016 = {{
        {.visits = 10'000, .wl = 0.10f, .d = 0.45f},
        {.visits = 1'600, .wl = 0.30f, .d = 0.45f},
    }};
    budget.Update({.visits_completed_count = 200,
                   .batches_completed_count = 2,
                   .root_edges_count = 20,
                   .tried_edges = at_014},
                  kStart + milliseconds(10));
    const auto u_014 = budget.Update({.visits_completed_count = 11'400,
                                      .batches_completed_count = 40,
                                      .root_edges_count = 20,
                                      .tried_edges = at_014},
                                     kStart + milliseconds(300));
    const auto u_016 = budget.Update({.visits_completed_count = 11'600,
                                      .batches_completed_count = 42,
                                      .root_edges_count = 20,
                                      .tried_edges = at_016},
                                     kStart + milliseconds(310));
    EXPECT_FALSE(u_014.is_time_up);
    EXPECT_FALSE(u_016.is_time_up);
    EXPECT_EQ(u_014.remaining_visits_estimate, std::nullopt);
    EXPECT_EQ(u_016.remaining_visits_estimate, std::nullopt);
    EXPECT_GE(DeadlineMs(u_016.next_deadline), DeadlineMs(u_014.next_deadline));
  }
}

TEST(Lc5TimeManagerTest, NoiseFloorPreventsFalseStarvedOverturnPanic) {
  const GoParams params{.wtime = 120'200, .winc = 1000};

  // 1. A 1-5 visit noisy move with high WL or EMA surge must NOT trigger
  //    overturn panic or suspend smart pruning.
  for (uint32_t noisy_visits : {1u, 3u, 5u}) {
    SCOPED_TRACE(noisy_visits);
    TimeManager manager;
    CompleteFirstMove(manager, 200, 2000);
    auto budget = manager.StartMove(kConfig, params, false, 30, kStart);
    const std::array<RootEdgeSummary, 2> edges = {{
        {.visits = 500, .wl = 0.20f, .d = 0.45f},
        {.visits = noisy_visits, .wl = 0.90f, .d = 0.10f},
    }};
    budget.Update({.visits_completed_count = 200,
                   .batches_completed_count = 2,
                   .root_edges_count = 20,
                   .tried_edges = edges},
                  kStart + milliseconds(10));
    const auto update = budget.Update({.visits_completed_count = 505,
                                       .batches_completed_count = 6,
                                       .root_edges_count = 20,
                                       .tried_edges = edges},
                                      kStart + milliseconds(300));
    EXPECT_FALSE(update.is_time_up);
    EXPECT_TRUE(update.remaining_visits_estimate.has_value());
  }

  // 2. A sub-2% dust rival on a large tree (50 / 5000 = 1%) must NOT falsely
  //    trigger starved-rival panic.
  {
    TimeManager manager;
    CompleteFirstMove(manager, 200, 2000);
    auto budget = manager.StartMove(kConfig, params, false, 30, kStart);
    const std::array<RootEdgeSummary, 2> edges = {{
        {.visits = 5000, .wl = 0.20f, .d = 0.45f},
        {.visits = 50, .wl = 0.50f, .d = 0.45f},
    }};
    budget.Update({.visits_completed_count = 200,
                   .batches_completed_count = 2,
                   .root_edges_count = 20,
                   .tried_edges = edges},
                  kStart + milliseconds(10));
    const auto update = budget.Update({.visits_completed_count = 5050,
                                       .batches_completed_count = 20,
                                       .root_edges_count = 20,
                                       .tried_edges = edges},
                                      kStart + milliseconds(300));
    EXPECT_FALSE(update.is_time_up);
    EXPECT_TRUE(update.remaining_visits_estimate.has_value());
  }

  // 3. Equal-move micro-difference (+0.080 vs +0.085 at visit_ratio = 0.05)
  //    whose LCB is below best_wl must NOT suspend smart pruning.
  {
    TimeManager manager;
    CompleteFirstMove(manager, 200, 2000);
    auto budget = manager.StartMove(kConfig, params, false, 30, kStart);
    const std::array<RootEdgeSummary, 2> equal_edges = {{
        {.visits = 4000, .wl = 0.080f, .d = 0.70f},
        {.visits = 200, .wl = 0.085f, .d = 0.70f},
    }};
    budget.Update({.visits_completed_count = 200,
                   .batches_completed_count = 2,
                   .root_edges_count = 20,
                   .tried_edges = equal_edges},
                  kStart + milliseconds(10));
    const auto update = budget.Update({.visits_completed_count = 4200,
                                       .batches_completed_count = 20,
                                       .root_edges_count = 20,
                                       .tried_edges = equal_edges},
                                      kStart + milliseconds(300));
    EXPECT_FALSE(update.is_time_up);
    EXPECT_TRUE(update.remaining_visits_estimate.has_value());
  }
}

TEST(Lc5TimeManagerTest, LeaderCollapseTriggersPanicAndSelfClearsOnRecoveryOrSwap) {
  const GoParams params{.wtime = 120'200, .winc = 1000};

  // 1. High-visit leader collapses sharply while rival is starved: extends
  //    target time, suspends smart pruning, and clears cleanly once the rival
  //    takes over as the new leader.
  {
    TimeManager collapse_mgr;
    TimeManager steady_mgr;
    CompleteFirstMove(collapse_mgr, 200, 2000);
    CompleteFirstMove(steady_mgr, 200, 2000);
    auto collapse = collapse_mgr.StartMove(kConfig, params, false, 30, kStart);
    auto steady = steady_mgr.StartMove(kConfig, params, false, 30, kStart);

    // Establish peak EMA at +0.25 with 50,000 visits (reused tree).
    const std::array<RootEdgeSummary, 2> initial = {{
        {.visits = 50'000, .wl = 0.25f, .d = 0.45f},
        {.visits = 1'500, .wl = 0.05f, .d = 0.45f},
    }};
    collapse.Update({.reused_root_visits_count = 51'500,
                     .visits_completed_count = 100,
                     .batches_completed_count = 1,
                     .root_edges_count = 20,
                     .tried_edges = initial},
                    kStart + milliseconds(10));
    steady.Update({.reused_root_visits_count = 51'500,
                   .visits_completed_count = 100,
                   .batches_completed_count = 1,
                   .root_edges_count = 20,
                   .tried_edges = initial},
                  kStart + milliseconds(10));

    // Leader suffers deep refutation across 5,000 new visits averaging -0.80:
    // new mean = (50000*0.25 + 5000*(-0.80)) / 55000 = +0.1545 (still above
    // rival's +0.05!), yet ema_h3 drops sharply below peak by > 0.25.
    const std::array<RootEdgeSummary, 2> collapsed = {{
        {.visits = 55'000, .wl = 0.1545f, .d = 0.45f},
        {.visits = 1'500, .wl = 0.05f, .d = 0.45f},
    }};
    const auto u_collapse =
        collapse.Update({.reused_root_visits_count = 51'500,
                         .visits_completed_count = 5100,
                         .batches_completed_count = 20,
                         .root_edges_count = 20,
                         .tried_edges = collapsed},
                        kStart + milliseconds(300));
    const auto u_steady =
        steady.Update({.reused_root_visits_count = 51'500,
                       .visits_completed_count = 5100,
                       .batches_completed_count = 20,
                       .root_edges_count = 20,
                       .tried_edges = initial},
                      kStart + milliseconds(300));

    EXPECT_FALSE(u_collapse.is_time_up);
    EXPECT_GT(DeadlineMs(u_collapse.next_deadline),
              DeadlineMs(u_steady.next_deadline) * 2);
    EXPECT_EQ(u_collapse.remaining_visits_estimate, std::nullopt);
    EXPECT_TRUE(u_steady.remaining_visits_estimate.has_value());

    // Once edge 1 overtakes edge 0 as the new leader and holds steady, panic
    // resets cleanly and smart pruning resumes.
    const std::array<RootEdgeSummary, 2> overtaken = {{
        {.visits = 55'000, .wl = 0.00f, .d = 0.45f},
        {.visits = 56'000, .wl = 0.10f, .d = 0.45f},
    }};
    const auto u_after_swap =
        collapse.Update({.reused_root_visits_count = 51'500,
                         .visits_completed_count = 60'000,
                         .batches_completed_count = 200,
                         .root_edges_count = 20,
                         .tried_edges = overtaken},
                        kStart + milliseconds(400));
    EXPECT_FALSE(u_after_swap.is_time_up);
    EXPECT_TRUE(u_after_swap.remaining_visits_estimate.has_value());
  }

  // 2. Crushing leader dipping from +0.96 to +0.76 (still decisively winning)
  //    does NOT falsely trigger collapse panic.
  {
    TimeManager manager;
    CompleteFirstMove(manager, 200, 2000);
    auto budget = manager.StartMove(kConfig, params, false, 30, kStart);
    const std::array<RootEdgeSummary, 2> init_crushing = {{
        {.visits = 500, .wl = 0.96f, .d = 0.02f},
        {.visits = 50, .wl = 0.10f, .d = 0.45f},
    }};
    const std::array<RootEdgeSummary, 2> still_crushing = {{
        {.visits = 800, .wl = 0.885f, .d = 0.05f},  // v_batch = 0.76
        {.visits = 50, .wl = 0.10f, .d = 0.45f},
    }};
    budget.Update({.visits_completed_count = 200,
                   .batches_completed_count = 2,
                   .root_edges_count = 20,
                   .tried_edges = init_crushing},
                  kStart + milliseconds(10));
    const auto update = budget.Update({.visits_completed_count = 850,
                                       .batches_completed_count = 8,
                                       .root_edges_count = 20,
                                       .tried_edges = still_crushing},
                                      kStart + milliseconds(300));
    EXPECT_FALSE(update.is_time_up);
    EXPECT_TRUE(update.remaining_visits_estimate.has_value());
  }

  // 3. Even under active collapse panic near flag, hard safety caps
  //    (max_safe_budget_ms) are strictly honored.
  {
    TimeManager manager;
    CompleteFirstMove(manager, 200, 2000);
    auto budget = manager.StartMove(kConfig, GoParams{.wtime = 500, .winc = 0},
                                    false, 60, kStart);
    const std::array<RootEdgeSummary, 2> init = {{
        {.visits = 500, .wl = 0.30f, .d = 0.45f},
        {.visits = 30, .wl = 0.05f, .d = 0.45f},
    }};
    const std::array<RootEdgeSummary, 2> dropped = {{
        {.visits = 700, .wl = 0.15f, .d = 0.45f},  // v_batch = -0.225
        {.visits = 30, .wl = 0.05f, .d = 0.45f},
    }};
    budget.Update({.visits_completed_count = 200,
                   .batches_completed_count = 2,
                   .root_edges_count = 20,
                   .tried_edges = init},
                  kStart + milliseconds(5));
    const auto update = budget.Update({.visits_completed_count = 730,
                                       .batches_completed_count = 6,
                                       .root_edges_count = 20,
                                       .tried_edges = dropped},
                                      kStart + milliseconds(20));
    EXPECT_LE(DeadlineMs(update.next_deadline), 300);  // 500 - 200 overhead.
  }

  // 4. Early batch-1 optimism (+0.25 at 100v) that quickly corrects to 0.00
  //    triggers collapse panic transiently during the drop, then self-clears
  //    once cumulative WL catches up to EMA (not permanently stuck in panic).
  {
    TimeManager manager;
    CompleteFirstMove(manager, 200, 2000);
    auto budget = manager.StartMove(kConfig, params, false, 30, kStart);
    const std::array<RootEdgeSummary, 2> optimistic_batch1 = {{
        {.visits = 100, .wl = 0.25f, .d = 0.45f},
        {.visits = 20, .wl = -0.30f, .d = 0.45f},
    }};
    const std::array<RootEdgeSummary, 2> corrected_drop = {{
        {.visits = 300, .wl = 0.00f, .d = 0.45f},  // v_batch = -0.125
        {.visits = 30, .wl = -0.30f, .d = 0.45f},
    }};
    const std::array<RootEdgeSummary, 2> stabilized = {{
        {.visits = 1500, .wl = 0.00f, .d = 0.45f},  // v_batch = 0.00
        {.visits = 50, .wl = -0.30f, .d = 0.45f},
    }};
    budget.Update({.visits_completed_count = 120,
                   .batches_completed_count = 1,
                   .root_edges_count = 20,
                   .tried_edges = optimistic_batch1},
                  kStart + milliseconds(10));
    const auto u_drop = budget.Update({.visits_completed_count = 330,
                                       .batches_completed_count = 3,
                                       .root_edges_count = 20,
                                       .tried_edges = corrected_drop},
                                      kStart + milliseconds(300));
    EXPECT_FALSE(u_drop.is_time_up);
    EXPECT_EQ(u_drop.remaining_visits_estimate, std::nullopt);
    const auto u_stable = budget.Update({.visits_completed_count = 1550,
                                         .batches_completed_count = 12,
                                         .root_edges_count = 20,
                                         .tried_edges = stabilized},
                                        kStart + milliseconds(350));
    EXPECT_FALSE(u_stable.is_time_up);
    EXPECT_TRUE(u_stable.remaining_visits_estimate.has_value());
  }
}

TEST(Lc5TimeManagerTest, QuietStableMoveRemainsBudgetNeutralWithNormalSp) {
  TimeManager manager;
  CompleteFirstMove(manager, /*elapsed_ms=*/200, /*visits_completed_count=*/2000);
  const GoParams params{.wtime = 60'200, .winc = 600};
  auto budget = manager.StartMove(kConfig, params, false, 30, kStart);

  const std::array<RootEdgeSummary, 3> quiet_step1 = {{
      {.visits = 400, .wl = 0.25f, .d = 0.45f},
      {.visits = 30, .wl = 0.05f, .d = 0.45f},
      {.visits = 10, .wl = -0.10f, .d = 0.45f},
  }};
  const std::array<RootEdgeSummary, 3> quiet_step2 = {{
      {.visits = 800, .wl = 0.245f, .d = 0.45f},
      {.visits = 50, .wl = 0.05f, .d = 0.45f},
      {.visits = 15, .wl = -0.10f, .d = 0.45f},
  }};
  budget.Update({.visits_completed_count = 440,
                 .batches_completed_count = 4,
                 .root_edges_count = 20,
                 .tried_edges = quiet_step1},
                kStart + milliseconds(10));
  const auto now = kStart + milliseconds(300);
  const auto update = budget.Update({.visits_completed_count = 865,
                                     .batches_completed_count = 8,
                                     .root_edges_count = 20,
                                     .tried_edges = quiet_step2},
                                    now);
  ASSERT_FALSE(update.is_time_up);
  ASSERT_TRUE(update.next_deadline.has_value());
  ASSERT_TRUE(update.remaining_visits_estimate.has_value());

  // Quiet move must keep normal smart_pruning_factor (1.33), not overturned
  // (1.0) or suspended (nullopt).
  const double remaining_s =
      std::chrono::duration<double>(*update.next_deadline - now).count();
  const double expected_nps = 1000.0 * (865.0 + 300.0) / 300.0;
  const uint64_t expected_visits = static_cast<uint64_t>(
      remaining_s * expected_nps /
      static_cast<double>(kConfig.smart_pruning_factor));
  EXPECT_NEAR(static_cast<double>(*update.remaining_visits_estimate),
              static_cast<double>(expected_visits), 1.0);
}

}  // namespace
}  // namespace lczero::lc5

int main(int argc, char** argv) {
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}

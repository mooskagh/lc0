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
constexpr TimeManager::Config kSmoothConfig{
    .move_overhead_ms = 200,
    .smart_pruning_factor = 1.33f,
    .algorithm = TimeManager::Algorithm::kSmooth};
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

  // B. Leader Q shift (|q1 - q_init|) extends target time even as tried_edges
  //    grows (verifying growing tried_edges prefix does not wipe edge state).
  {
    TimeManager steady_mgr;
    TimeManager shift_mgr;
    CompleteFirstMove(steady_mgr, 200, 2000);
    CompleteFirstMove(shift_mgr, 200, 2000);
    auto steady = steady_mgr.StartMove(kConfig, params, false, 30, kStart);
    auto shifted = shift_mgr.StartMove(kConfig, params, false, 30, kStart);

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

TEST(Lc5TimeManagerTest, SmoothGoParamsPrecedenceOverheadAndExtremeTimeTrouble) {
  // Missing active clock, ponder, and infinite -> unbounded.
  for (const GoParams& params : {GoParams{},
                                 GoParams{.btime = 1000, .winc = 100},
                                 GoParams{.wtime = 0,
                                          .btime = 0,
                                          .movetime = 500,
                                          .infinite = true,
                                          .ponder = true},
                                 GoParams{.wtime = 10000, .infinite = true},
                                 GoParams{.nodes = 100}}) {
    TimeManager manager;
    auto budget = manager.StartMove(kSmoothConfig, params,
                                    /*is_black_to_move=*/false, 0, kStart);
    EXPECT_FALSE(budget.ShouldStop(kStart + std::chrono::hours(1)));
    const auto update = budget.Update({}, kStart + std::chrono::hours(1));
    EXPECT_FALSE(update.is_time_up);
    EXPECT_EQ(update.next_deadline, std::nullopt);
    EXPECT_EQ(update.remaining_visits_estimate, std::nullopt);
  }

  // Explicit movetime wins over infinite and disables smart pruning.
  {
    TimeManager manager;
    auto budget = manager.StartMove(
        kSmoothConfig,
        GoParams{.wtime = 0, .movetime = 700, .infinite = true}, false, 0,
        kStart);
    EXPECT_EQ(HardDeadlineMs(budget), 500);
    const std::array<TimeManager::RootEdgeSummary, 2> edges = {{
        {.visits = 500, .wl = 0.2f, .d = 0.4f},
        {.visits = 10, .wl = 0.0f, .d = 0.4f},
    }};
    const TimeManager::SearchProgress progress{.visits_completed_count = 510,
                                               .batches_completed_count = 5,
                                               .root_edges_count = 20,
                                               .tried_edges = edges};
    budget.Update(progress, kStart + milliseconds(10));
    EXPECT_EQ(budget.Update(progress, kStart + milliseconds(250))
                  .remaining_visits_estimate,
              std::nullopt);
  }

  // Extreme time trouble: remaining <= overhead stops immediately on move 1 and
  // move 2+ (zero flagging).
  constexpr TimeManager::Config config{
      .move_overhead_ms = 100,
      .smart_pruning_factor = 1.33f,
      .algorithm = TimeManager::Algorithm::kSmooth};
  for (int64_t remaining : {100, 50, 0, -100}) {
    SCOPED_TRACE(remaining);
    TimeManager manager1;
    auto move1 = manager1.StartMove(config, GoParams{.wtime = remaining}, false,
                                    0, kStart);
    EXPECT_TRUE(move1.ShouldStop(kStart));
    EXPECT_TRUE(move1.Update({}, kStart).is_time_up);

    TimeManager manager2;
    auto setup = manager2.StartMove(config, GoParams{.wtime = 40'000}, false, 0,
                                    kStart);
    setup.Finish(kStart + milliseconds(500), 10'000);
    auto move2 = manager2.StartMove(
        config, GoParams{.wtime = remaining, .winc = 500}, false, 20, kStart);
    EXPECT_TRUE(move2.ShouldStop(kStart));
    EXPECT_TRUE(move2.Update({}, kStart).is_time_up);
  }

  // Tiny positive usable time never exceeds remaining - overhead (including
  // piggybank).
  {
    TimeManager manager;
    auto setup = manager.StartMove(config, GoParams{.wtime = 40'000}, false, 0,
                                   kStart);
    setup.Finish(kStart + milliseconds(500), 10'000);
    const auto tight = manager.StartMove(
        config, GoParams{.wtime = 105, .winc = 1000, .movestogo = 1}, false, 20,
        kStart);
    EXPECT_EQ(HardDeadlineMs(tight), 5);
  }

  // Only active side's clock and increment affect allocation; movestogo caps
  // remaining moves.
  {
    TimeManager w_inc_mgr;
    TimeManager w_noinc_mgr;
    TimeManager w_neginc_mgr;
    const int64_t with_inc = HardDeadlineMs(w_inc_mgr.StartMove(
        kSmoothConfig,
        GoParams{.wtime = 40'200, .btime = 5'200, .winc = 400, .binc = 1000},
        false, 0, kStart));
    const int64_t no_inc = HardDeadlineMs(w_noinc_mgr.StartMove(
        kSmoothConfig,
        GoParams{.wtime = 40'200, .btime = 5'200, .binc = 1000}, false, 0,
        kStart));
    const int64_t neg_inc = HardDeadlineMs(w_neginc_mgr.StartMove(
        kSmoothConfig,
        GoParams{.wtime = 40'200, .btime = 5'200, .winc = -200}, false, 0,
        kStart));
    EXPECT_GT(with_inc, no_inc);
    EXPECT_EQ(neg_inc, no_inc);

    TimeManager mtg_small_mgr;
    TimeManager mtg_large_mgr;
    const int64_t small_mtg = HardDeadlineMs(mtg_small_mgr.StartMove(
        kSmoothConfig, GoParams{.wtime = 40'200, .movestogo = 4}, false, 0,
        kStart));
    const int64_t large_mtg = HardDeadlineMs(mtg_large_mgr.StartMove(
        kSmoothConfig, GoParams{.wtime = 40'200, .movestogo = 40}, false, 0,
        kStart));
    EXPECT_GT(small_mtg, large_mtg);
  }
}

TEST(Lc5TimeManagerTest, SmoothPiggybankForceWindowConsumptionAndReset) {
  const GoParams params{.wtime = 100'200, .winc = 1000};
  const std::array<TimeManager::RootEdgeSummary, 2> calm_edges = {{
      {.visits = 5000, .wl = 0.20f, .d = 0.45f},
      {.visits = 100, .wl = 0.05f, .d = 0.45f},
  }};
  const TimeManager::SearchProgress calm_progress{
      .visits_completed_count = 5100,
      .batches_completed_count = 50,
      .root_edges_count = 20,
      .tried_edges = calm_edges,
  };

  TimeManager spent_piggy_mgr;
  TimeManager saved_piggy_mgr;

  auto b_spent =
      spent_piggy_mgr.StartMove(kSmoothConfig, params, false, 0, kStart);
  auto b_saved =
      saved_piggy_mgr.StartMove(kSmoothConfig, params, false, 0, kStart);

  // Inside force_piggybank_ms (<= 1000ms after first visit), target includes
  // allowed piggybank time.
  const auto early_update = b_spent.Update(calm_progress, kStart + milliseconds(10));
  ASSERT_FALSE(early_update.is_time_up);
  const int64_t with_piggy_ms = DeadlineMs(early_update.next_deadline);
  EXPECT_EQ(with_piggy_ms, HardDeadlineMs(b_spent));

  // Past force_piggybank_ms (> 1000ms after first visit) with calm root:
  // target drops to base deadline without piggybank.
  const auto calm_update =
      b_spent.Update(calm_progress, kStart + milliseconds(1100));
  ASSERT_FALSE(calm_update.is_time_up);
  const int64_t base_deadline_ms = DeadlineMs(calm_update.next_deadline);
  EXPECT_LT(base_deadline_ms, with_piggy_ms);

  // Trigger piggybank entry past base_deadline_ms via a higher-WL rival, then
  // finish 3000ms past base_deadline_ms.
  const std::array<TimeManager::RootEdgeSummary, 2> rival_edges = {{
      {.visits = 5000, .wl = 0.10f, .d = 0.45f},
      {.visits = 1000, .wl = 0.25f, .d = 0.45f},
  }};
  const TimeManager::SearchProgress rival_progress{
      .visits_completed_count = 6000,
      .batches_completed_count = 60,
      .root_edges_count = 20,
      .tried_edges = rival_edges,
  };
  const int64_t piggy_finish_ms = base_deadline_ms + 3000;
  ASSERT_LT(piggy_finish_ms, with_piggy_ms);
  const auto in_piggy =
      b_spent.Update(rival_progress, kStart + milliseconds(base_deadline_ms + 100));
  EXPECT_FALSE(in_piggy.is_time_up);
  EXPECT_EQ(DeadlineMs(in_piggy.next_deadline), with_piggy_ms);
  b_spent.Finish(kStart + milliseconds(piggy_finish_ms), 60'000);

  // Control manager finishes before base_deadline_ms (no piggybank consumed).
  b_saved.Update(calm_progress, kStart + milliseconds(10));
  b_saved.Finish(kStart + milliseconds(base_deadline_ms - 500), 60'000);

  // Next move: the manager that spent piggybank has less total budget
  // (base + piggybank) than the one that saved it.
  const auto next_spent =
      spent_piggy_mgr.StartMove(kSmoothConfig, params, false, 2, kStart);
  const auto next_saved =
      saved_piggy_mgr.StartMove(kSmoothConfig, params, false, 2, kStart);
  EXPECT_LT(HardDeadlineMs(next_spent), HardDeadlineMs(next_saved));

  // Non-clock searches and dropped/aborted budgets must not mutate state.
  for (const GoParams& non_clock : {GoParams{.wtime = 100'200, .ponder = true},
                                    GoParams{.wtime = 100'200, .infinite = true},
                                    GoParams{.wtime = 100'200, .movetime = 500},
                                    GoParams{.nodes = 100}, GoParams{}}) {
    auto b = saved_piggy_mgr.StartMove(kSmoothConfig, non_clock, false, 2, kStart);
    b.Finish(kStart + std::chrono::hours(1), 1'000'000);
  }
  {
    auto aborted =
        saved_piggy_mgr.StartMove(kSmoothConfig, params, false, 2, kStart);
    aborted.Update(rival_progress, kStart + milliseconds(base_deadline_ms + 100));
  }
  EXPECT_EQ(HardDeadlineMs(saved_piggy_mgr.StartMove(kSmoothConfig, params,
                                                     false, 2, kStart)),
            HardDeadlineMs(next_saved));

  // Reset restores move-1 behavior.
  spent_piggy_mgr.Reset();
  EXPECT_EQ(HardDeadlineMs(spent_piggy_mgr.StartMove(kSmoothConfig, params,
                                                     false, 0, kStart)),
            with_piggy_ms);
}

TEST(Lc5TimeManagerTest, SmoothTreeReuseTimeuseAndInstantMoveSafety) {
  const GoParams params{.wtime = 100'200, .winc = 1000};

  // 1. Reused root visits reduce the current move's base deadline.
  {
    TimeManager mgr_fresh;
    TimeManager mgr_reused;
    const auto base_deadline = [&](TimeManager& mgr, uint64_t reused) {
      auto b = mgr.StartMove(kSmoothConfig, params, false, 10, kStart, reused);
      const std::array<TimeManager::RootEdgeSummary, 2> calm = {{
          {.visits = 1000, .wl = 0.2f, .d = 0.5f},
          {.visits = 50, .wl = 0.0f, .d = 0.5f},
      }};
      const TimeManager::SearchProgress progress{
          .reused_root_visits_count = reused,
          .visits_completed_count = 1050,
          .batches_completed_count = 10,
          .root_edges_count = 20,
          .tried_edges = calm,
      };
      b.Update(progress, kStart + milliseconds(10));
      return DeadlineMs(b.Update(progress, kStart + milliseconds(1200)).next_deadline);
    };
    EXPECT_LT(base_deadline(mgr_reused, /*reused=*/40'000),
              base_deadline(mgr_fresh, /*reused=*/0));
  }

  // 2. Repeated high tree reuse raises tree_reuse estimate (towards max 0.73),
  //    giving a larger target on a subsequent fresh (0-reuse) move than a
  //    manager that observed 0% reuse.
  {
    TimeManager high_reuse_mgr;
    TimeManager zero_reuse_mgr;
    for (int i = 0; i < 6; ++i) {
      const uint64_t reused_high = (i == 0) ? 0 : 14'000;
      auto bh = high_reuse_mgr.StartMove(kSmoothConfig, params, false, 2 * i,
                                         kStart, reused_high);
      bh.Finish(kStart + milliseconds(1000), 20'000 - reused_high);

      auto bz = zero_reuse_mgr.StartMove(kSmoothConfig, params, false, 2 * i,
                                         kStart, /*reused_root_visits_count=*/0);
      bz.Finish(kStart + milliseconds(1000), 20'000);
    }
    const auto probe_base = [&](TimeManager& mgr) {
      auto b = mgr.StartMove(kSmoothConfig, params, false, 12, kStart, 0);
      const std::array<TimeManager::RootEdgeSummary, 2> calm = {{
          {.visits = 1000, .wl = 0.2f, .d = 0.5f},
          {.visits = 50, .wl = 0.0f, .d = 0.5f},
      }};
      const TimeManager::SearchProgress progress{
          .visits_completed_count = 1050,
          .batches_completed_count = 10,
          .root_edges_count = 20,
          .tried_edges = calm,
      };
      b.Update(progress, kStart + milliseconds(10));
      return DeadlineMs(b.Update(progress, kStart + milliseconds(1200)).next_deadline);
    };
    EXPECT_GT(probe_base(high_reuse_mgr), probe_base(zero_reuse_mgr));
  }

  // 3. Repeated early smart-pruned stops lower timeuse, increasing allocated
  //    base deadline on subsequent moves compared to full-deadline spends.
  {
    TimeManager early_stop_mgr;
    TimeManager full_spend_mgr;
    for (int i = 0; i < 6; ++i) {
      auto be = early_stop_mgr.StartMove(kSmoothConfig, params, false, 2 * i,
                                         kStart, 0);
      be.Finish(kStart + milliseconds(600), 12'000);

      auto bf = full_spend_mgr.StartMove(kSmoothConfig, params, false, 2 * i,
                                         kStart, 0);
      bf.Finish(kStart + milliseconds(5000), 100'000);
    }
    const auto probe_base = [&](TimeManager& mgr) {
      auto b = mgr.StartMove(kSmoothConfig, params, false, 12, kStart, 0);
      const std::array<TimeManager::RootEdgeSummary, 2> calm = {{
          {.visits = 1000, .wl = 0.2f, .d = 0.5f},
          {.visits = 50, .wl = 0.0f, .d = 0.5f},
      }};
      const TimeManager::SearchProgress progress{
          .visits_completed_count = 1050,
          .batches_completed_count = 10,
          .root_edges_count = 20,
          .tried_edges = calm,
      };
      b.Update(progress, kStart + milliseconds(10));
      return DeadlineMs(b.Update(progress, kStart + milliseconds(1200)).next_deadline);
    };
    EXPECT_GT(probe_base(early_stop_mgr), probe_base(full_spend_mgr));
  }

  // 4. Instant move (0 visits) does not corrupt NPS or timeuse.
  {
    TimeManager mgr;
    auto m1 = mgr.StartMove(kSmoothConfig, params, false, 0, kStart, 0);
    m1.Finish(kStart + milliseconds(1000), 10'000);  // Establishes 10k NPS.

    auto instant = mgr.StartMove(kSmoothConfig, params, false, 2, kStart, 5000);
    instant.Finish(kStart + milliseconds(2), /*visits_completed_count=*/0);

    // Next move should still have a finite, healthy NPS estimate (~10k) and
    // positive deadline.
    auto m3 = mgr.StartMove(kSmoothConfig, params, false, 4, kStart, 0);
    const std::array<TimeManager::RootEdgeSummary, 2> calm = {{
        {.visits = 1000, .wl = 0.2f, .d = 0.5f},
        {.visits = 50, .wl = 0.0f, .d = 0.5f},
    }};
    const TimeManager::SearchProgress progress{
        .visits_completed_count = 1050,
        .batches_completed_count = 10,
        .root_edges_count = 20,
        .tried_edges = calm,
    };
    EXPECT_EQ(m3.Update(progress, kStart + milliseconds(10))
                  .remaining_visits_estimate,
              std::nullopt);
    const auto after_tol = m3.Update(progress, kStart + milliseconds(210));
    ASSERT_TRUE(after_tol.remaining_visits_estimate.has_value());
    EXPECT_GT(*after_tol.remaining_visits_estimate, 1000u);
  }
}

TEST(Lc5TimeManagerTest, SmoothVisitsTrendWatcherAndSmartPruningTolerance) {
  const GoParams params{.wtime = 200'200, .winc = 2000};
  TimeManager manager;
  auto budget = manager.StartMove(kSmoothConfig, params, false, 0, kStart, 0);
  const int64_t piggy_deadline_ms = HardDeadlineMs(budget);

  // Start with a single tried edge at t=10ms, then grow tried_edges at t=1200ms
  // (past force_piggybank_ms=1000ms) with a quiet rival.
  const std::array<TimeManager::RootEdgeSummary, 1> single_edge = {
      {{.visits = 1000, .wl = 0.20f, .d = 0.45f}}};
  const auto u0 = budget.Update({.visits_completed_count = 1000,
                                 .batches_completed_count = 10,
                                 .root_edges_count = 20,
                                 .tried_edges = single_edge},
                                kStart + milliseconds(10));
  EXPECT_EQ(u0.remaining_visits_estimate, std::nullopt);  // Tolerance gate.
  EXPECT_EQ(DeadlineMs(u0.next_deadline), piggy_deadline_ms);

  // At t=209ms (199ms after first visit): still gated by 200ms tolerance.
  EXPECT_EQ(budget
                .Update({.visits_completed_count = 2000,
                         .batches_completed_count = 20,
                         .root_edges_count = 20,
                         .tried_edges = single_edge},
                        kStart + milliseconds(209))
                .remaining_visits_estimate,
            std::nullopt);
  // At t=210ms (200ms after first visit): smart pruning estimate is active.
  EXPECT_NE(budget
                .Update({.visits_completed_count = 2000,
                         .batches_completed_count = 20,
                         .root_edges_count = 20,
                         .tried_edges = single_edge},
                        kStart + milliseconds(210))
                .remaining_visits_estimate,
            std::nullopt);

  // At t=1200ms (past force_piggybank_ms): dominant leader with no rival trend
  // drops deadline back to base_deadline_ms.
  const std::array<TimeManager::RootEdgeSummary, 2> quiet_rival = {{
      {.visits = 20'000, .wl = 0.20f, .d = 0.45f},
      {.visits = 10, .wl = 0.05f, .d = 0.45f},
  }};
  const auto u_quiet = budget.Update({.visits_completed_count = 20'010,
                                      .batches_completed_count = 100,
                                      .root_edges_count = 20,
                                      .tried_edges = quiet_rival},
                                     kStart + milliseconds(1200));
  ASSERT_FALSE(u_quiet.is_time_up);
  const int64_t base_deadline_ms = DeadlineMs(u_quiet.next_deadline);
  EXPECT_LT(base_deadline_ms, piggy_deadline_ms);

  // Equal-WL drawn rival (exact tie at wl == 0.0f) must NOT trigger piggybank
  // as a higher-WL rival.
  const std::array<TimeManager::RootEdgeSummary, 2> tied_draw_rival = {{
      {.visits = 20'500, .wl = 0.0f, .d = 1.0f},
      {.visits = 10, .wl = 0.0f, .d = 1.0f},
  }};
  const auto u_tied_draw = budget.Update({.visits_completed_count = 20'510,
                                          .batches_completed_count = 102,
                                          .root_edges_count = 20,
                                          .tried_edges = tied_draw_rival},
                                         kStart + milliseconds(1250));
  ASSERT_FALSE(u_tied_draw.is_time_up);
  EXPECT_EQ(DeadlineMs(u_tied_draw.next_deadline), base_deadline_ms);

  // Advance past trend_nps_update_period_ms (3000ms) so the watcher rotates its
  // window, then give rival edge 1 a strong visit surge (while keeping its WL
  // below edge 0 so kNeedMoreTime is false — isolating VisitsTrendWatcher!).
  const std::array<TimeManager::RootEdgeSummary, 2> surging_rival = {{
      {.visits = 21'000, .wl = 0.20f, .d = 0.45f},
      {.visits = 8'000, .wl = 0.15f, .d = 0.45f},
  }};
  const auto u_surge = budget.Update({.visits_completed_count = 29'000,
                                      .batches_completed_count = 200,
                                      .root_edges_count = 20,
                                      .tried_edges = surging_rival},
                                     kStart + milliseconds(3500));
  ASSERT_FALSE(u_surge.is_time_up);
  EXPECT_EQ(DeadlineMs(u_surge.next_deadline), piggy_deadline_ms);

  // Verify smart_pruning_factor == 0 disables remaining_visits_estimate.
  TimeManager::Config no_sp = kSmoothConfig;
  no_sp.smart_pruning_factor = 0.0f;
  TimeManager no_sp_mgr;
  auto no_sp_budget = no_sp_mgr.StartMove(no_sp, params, false, 0, kStart, 0);
  no_sp_budget.Update({.visits_completed_count = 1000,
                       .batches_completed_count = 10,
                       .root_edges_count = 20,
                       .tried_edges = quiet_rival},
                      kStart + milliseconds(10));
  EXPECT_EQ(no_sp_budget
                .Update({.visits_completed_count = 5000,
                         .batches_completed_count = 50,
                         .root_edges_count = 20,
                         .tried_edges = quiet_rival},
                        kStart + milliseconds(300))
                .remaining_visits_estimate,
            std::nullopt);
}

TEST(Lc5TimeManagerTest, SmoothEarlyPostFirstBatchTicksDoNotSpikeNps) {
  const GoParams params{.wtime = 40'200, .winc = 400};
  const std::array<TimeManager::RootEdgeSummary, 2> calm_edges = {{
      {.visits = 2000, .wl = 0.20f, .d = 0.45f},
      {.visits = 50, .wl = 0.05f, .d = 0.45f},
  }};

  // Establish reliable 10,000 NPS on move 1.
  TimeManager manager;
  auto move1 = manager.StartMove(kSmoothConfig, params, false, 0, kStart, 0);
  move1.Finish(kStart + milliseconds(1000), 10'000);

  // Move 2: batch 1 completes at +10ms with 170 visits; then controller ticks
  // at +11ms (1ms later, 0 new visits) and +15ms (5ms later, EvalThreads=2
  // burst of +170 visits -> would look like 34k-170k NPS without window/offset
  // guards).
  auto move2 = manager.StartMove(kSmoothConfig, params, false, 2, kStart, 0);
  move2.Update({.visits_completed_count = 170,
                .batches_completed_count = 1,
                .root_edges_count = 20,
                .tried_edges = calm_edges},
               kStart + milliseconds(10));
  move2.Update({.visits_completed_count = 170,
                .batches_completed_count = 1,
                .root_edges_count = 20,
                .tried_edges = calm_edges},
               kStart + milliseconds(11));
  move2.Update({.visits_completed_count = 340,
                .batches_completed_count = 2,
                .root_edges_count = 20,
                .tried_edges = calm_edges},
               kStart + milliseconds(15));

  // At +220ms (210ms after first_visit_time_): 2100 visits completed since
  // first batch (exact 10,000 NPS). Remaining visits estimate must reflect
  // ~10,000 NPS, not a spiked 170,000 NPS.
  const auto at_220 = move2.Update({.visits_completed_count = 2270,
                                    .batches_completed_count = 14,
                                    .root_edges_count = 20,
                                    .tried_edges = calm_edges},
                                   kStart + milliseconds(220));
  ASSERT_FALSE(at_220.is_time_up);
  ASSERT_TRUE(at_220.next_deadline.has_value());
  ASSERT_TRUE(at_220.remaining_visits_estimate.has_value());
  const double remaining_s =
      std::chrono::duration<double>(*at_220.next_deadline -
                                    (kStart + milliseconds(220)))
          .count();
  const double expected_visits =
      remaining_s * 10'000.0 / static_cast<double>(kSmoothConfig.smart_pruning_factor);
  EXPECT_NEAR(static_cast<double>(*at_220.remaining_visits_estimate),
              expected_visits, expected_visits * 0.05);

  // Short 1-visit move (5ms, 1 visit) must not poison NPS to 200 NPS.
  TimeManager short_mgr;
  auto forced = short_mgr.StartMove(kSmoothConfig, params, false, 0, kStart, 0);
  forced.Finish(kStart + milliseconds(5), /*visits_completed_count=*/1);
  auto next = short_mgr.StartMove(kSmoothConfig, params, false, 2, kStart, 0);
  next.Update({.visits_completed_count = 100,
               .batches_completed_count = 1,
               .root_edges_count = 20,
               .tried_edges = calm_edges},
              kStart + milliseconds(10));
  const auto probe = next.Update({.visits_completed_count = 2100,
                                  .batches_completed_count = 10,
                                  .root_edges_count = 20,
                                  .tried_edges = calm_edges},
                                 kStart + milliseconds(210));
  ASSERT_TRUE(probe.remaining_visits_estimate.has_value());
  const double probe_remaining_s =
      std::chrono::duration<double>(*probe.next_deadline -
                                    (kStart + milliseconds(210)))
          .count();
  const double probe_expected =
      probe_remaining_s * 10'000.0 /
      static_cast<double>(kSmoothConfig.smart_pruning_factor);
  EXPECT_NEAR(static_cast<double>(*probe.remaining_visits_estimate),
              probe_expected, probe_expected * 0.05);
}

TEST(Lc5TimeManagerTest, SmoothFullGameSimulationsStcLtcAndVltcWithoutFlagging) {
  struct Scenario {
    const char* name;
    int64_t initial_time_ms;
    int64_t increment_ms;
    int64_t nps;
  };
  const std::array<Scenario, 3> scenarios = {{
      {.name = "STC_8000+80",
       .initial_time_ms = 8'000,
       .increment_ms = 80,
       .nps = 10'000},
      {.name = "LTC_40000+400",
       .initial_time_ms = 40'000,
       .increment_ms = 400,
       .nps = 15'000},
      {.name = "VLTC_200000+2000",
       .initial_time_ms = 200'000,
       .increment_ms = 2'000,
       .nps = 25'000},
  }};

  for (const Scenario& tc : scenarios) {
    SCOPED_TRACE(tc.name);

    // 1. Worst-case full hard-cap (deadline + piggybank) spend every move for
    //    200 moves: must never flag.
    {
      TimeManager manager;
      GoParams params{.wtime = tc.initial_time_ms, .winc = tc.increment_ms};
      uint64_t prev_total_nodes = 0;
      for (int move = 0; move < 200; ++move) {
        SCOPED_TRACE(move);
        const uint64_t reused = prev_total_nodes / 3;
        auto budget = manager.StartMove(kSmoothConfig, params, false,
                                        /*game_ply=*/2 * move, kStart, reused);
        ASSERT_FALSE(budget.ShouldStop(kStart));
        const int64_t hard_cap_ms = HardDeadlineMs(budget);
        EXPECT_GT(hard_cap_ms, 0);
        EXPECT_LE(hard_cap_ms, *params.wtime - kSmoothConfig.move_overhead_ms);
        const uint64_t new_visits =
            static_cast<uint64_t>(std::max<int64_t>(1, hard_cap_ms * tc.nps / 1000));
        budget.Update({.reused_root_visits_count = reused,
                       .visits_completed_count = new_visits,
                       .batches_completed_count = 10,
                       .root_edges_count = 20},
                      kStart + milliseconds(hard_cap_ms));
        budget.Finish(kStart + milliseconds(hard_cap_ms), new_visits);
        prev_total_nodes = reused + new_visits;
        *params.wtime += *params.winc - hard_cap_ms;
        EXPECT_GT(*params.wtime, kSmoothConfig.move_overhead_ms);
      }
    }

    // 2. Realistic play from UHO book exit (ply 16): ~45% tree reuse, early
    //    smart-pruned stops, periodic piggybank long thinks, and occasional
    //    instant forced moves.
    {
      TimeManager manager;
      GoParams params{.wtime = tc.initial_time_ms, .winc = tc.increment_ms};
      uint64_t prev_total_nodes = 0;
      int64_t total_spent_first_10_ms = 0;
      for (int move = 0; move < 200; ++move) {
        SCOPED_TRACE(move);
        const uint64_t reused = (move == 0) ? 0 : (prev_total_nodes * 45) / 100;
        auto budget = manager.StartMove(kSmoothConfig, params, false,
                                        /*game_ply=*/16 + 2 * move, kStart,
                                        reused);
        ASSERT_FALSE(budget.ShouldStop(kStart));
        const int64_t hard_cap_ms = HardDeadlineMs(budget);
        EXPECT_GT(hard_cap_ms, 0);
        EXPECT_LE(hard_cap_ms, *params.wtime - kSmoothConfig.move_overhead_ms);

        int64_t spent_ms = 0;
        uint64_t new_visits = 0;
        if (move > 0 && move % 20 == 0) {
          // Instant forced move (single legal move).
          spent_ms = 1;
          new_visits = 0;
        } else if (move % 7 == 6) {
          // Tactical spike using piggybank up to 80% of hard_cap.
          spent_ms = std::max<int64_t>(1, (hard_cap_ms * 4) / 5);
          new_visits = static_cast<uint64_t>(
              std::max<int64_t>(1, spent_ms * tc.nps / 1000));
          const std::array<TimeManager::RootEdgeSummary, 2> tactical_edges = {{
              {.visits = static_cast<uint32_t>(new_visits / 2 + 1),
               .wl = 0.10f,
               .d = 0.30f},
              {.visits = static_cast<uint32_t>(new_visits / 3 + 1),
               .wl = 0.18f,
               .d = 0.30f},
          }};
          budget.Update({.reused_root_visits_count = reused,
                         .visits_completed_count = std::max<uint64_t>(1, new_visits / 2),
                         .batches_completed_count = 10,
                         .root_edges_count = 25,
                         .tried_edges = tactical_edges},
                        kStart + milliseconds(std::max<int64_t>(1, spent_ms / 2)));
          budget.Update({.reused_root_visits_count = reused,
                         .visits_completed_count = new_visits,
                         .batches_completed_count = 20,
                         .root_edges_count = 25,
                         .tried_edges = tactical_edges},
                        kStart + milliseconds(spent_ms));
        } else {
          // Typical smart-pruned move (~35% of hard_cap).
          spent_ms = std::max<int64_t>(1, (hard_cap_ms * 35) / 100);
          new_visits = static_cast<uint64_t>(
              std::max<int64_t>(1, spent_ms * tc.nps / 1000));
          const std::array<TimeManager::RootEdgeSummary, 2> calm_edges = {{
              {.visits = static_cast<uint32_t>(new_visits),
               .wl = 0.15f,
               .d = 0.45f},
              {.visits = 10, .wl = 0.02f, .d = 0.45f},
          }};
          budget.Update({.reused_root_visits_count = reused,
                         .visits_completed_count = new_visits,
                         .batches_completed_count = 10,
                         .root_edges_count = 25,
                         .tried_edges = calm_edges},
                        kStart + milliseconds(spent_ms));
        }
        budget.Finish(kStart + milliseconds(spent_ms), new_visits);
        if (new_visits > 0) prev_total_nodes = reused + new_visits;
        if (move < 10) total_spent_first_10_ms += spent_ms;
        *params.wtime += *params.winc - spent_ms;
        EXPECT_GT(*params.wtime, kSmoothConfig.move_overhead_ms);
      }
      // Sanity check pacing: first 10 moves shouldn't burn >90% of initial time
      // + 10 increments, and should spend meaningful time (>5% of initial).
      EXPECT_LT(total_spent_first_10_ms,
                (tc.initial_time_ms + 10 * tc.increment_ms) * 9 / 10);
      EXPECT_GT(total_spent_first_10_ms, tc.initial_time_ms / 20);
    }
  }
}

}  // namespace
}  // namespace lczero::lc5

int main(int argc, char** argv) {
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}

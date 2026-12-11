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

#include "search/lc5/session/visit_limiter.h"

#include <gtest/gtest.h>

#include <vector>

namespace lczero::lc5 {
namespace {

VisitLimiter::Config TestConfig(size_t workers = 2,
                                size_t max_active_visits = 4,
                                uint64_t node_limit = 100) {
  return {.workers = workers,
          .max_active_visits = max_active_visits,
          .node_limit = node_limit,
          .root_visits_at_start = 0,
          .active_visits_ratio = 0.0f};
}

TEST(Lc5VisitLimiterTest, StopSetsStoppingFlag) {
  Metrics metrics;
  VisitLimiter limiter(TestConfig(2, 1), metrics);
  EXPECT_FALSE(limiter.IsStopping());
  EXPECT_FALSE(limiter.stopping().load());
  limiter.Stop();
  EXPECT_TRUE(limiter.IsStopping());
  EXPECT_TRUE(limiter.stopping().load());
}

TEST(Lc5VisitLimiterTest, AdmissionClosesOnBudgetAndOnStop) {
  Metrics metrics;
  VisitLimiter limiter(TestConfig(1, 4, 2), metrics);
  EXPECT_EQ(limiter.TryAcquireVisits(0, 1), 1u);
  const size_t granted = limiter.TryAcquireVisits(0, 3);
  EXPECT_EQ(granted, 1u);
  // The budget is spent, so the worker does not wait for capacity.
  limiter.ReleaseVisits(granted);
  EXPECT_TRUE(limiter.TakeWorkersToWake().empty());

  VisitLimiter stopped(TestConfig(1, 4), metrics);
  stopped.Stop();
  EXPECT_EQ(stopped.TryAcquireVisits(0, 1), 0u);
}

TEST(Lc5VisitLimiterTest, FullPoolWakesWaitingWorkersInTurn) {
  Metrics metrics;
  VisitLimiter limiter(TestConfig(3, 2), metrics);
  ASSERT_EQ(limiter.TryAcquireVisits(0, 3), 2u);
  EXPECT_EQ(limiter.TryAcquireVisits(1, 1), 0u);
  EXPECT_EQ(limiter.TryAcquireVisits(2, 1), 0u);
  EXPECT_TRUE(limiter.TakeWorkersToWake().empty());
  // One free slot wakes one waiter, then the next one in turn.
  limiter.ReleaseVisits(1);
  EXPECT_EQ(limiter.TakeWorkersToWake(), std::vector<size_t>({0}));
  EXPECT_EQ(limiter.TakeWorkersToWake(), std::vector<size_t>({1}));
  limiter.ReleaseVisits(1);
  EXPECT_EQ(limiter.TakeWorkersToWake(), std::vector<size_t>({2}));
  EXPECT_TRUE(limiter.TakeWorkersToWake().empty());
}

TEST(Lc5VisitLimiterTest, WaiterLimitPausesCollisionsWithoutStarvingLeaves) {
  Metrics metrics;
  VisitLimiter limiter({.workers = 2,
                        .max_active_visits = 64,
                        .node_limit = 20000,
                        .root_visits_at_start = 0,
                        .active_visits_ratio = 0.01f},
                       metrics);
  // At tree <= 28, waiter_limit is 1: non-colliding leaves can still acquire
  // freely one by one up to max_active_visits as long as 0 waiters collide.
  for (int i = 0; i < 10; ++i) {
    EXPECT_EQ(limiter.TryAcquireVisits(0, 32), 1u);
  }
  // Once 1 visit parks as a collision waiter, admission pauses and marks
  // workers waiting even though 54 active visit slots remain free.
  limiter.AddWaiters(1);
  EXPECT_EQ(limiter.TryAcquireVisits(0, 32), 0u);
  EXPECT_EQ(limiter.TryAcquireVisits(1, 32), 0u);
  EXPECT_TRUE(limiter.TakeWorkersToWake().empty());

  // Releasing the waiter reopens admission and wakes both waiting workers.
  limiter.ReleaseWaiters(1);
  EXPECT_EQ(limiter.TakeWorkersToWake(), (std::vector<size_t>{0, 1}));

  // Once the tree grows to 228 visits, waiter_limit = 1 + (228 - 28) * 0.01 =
  // 3, so 2 active waiters still allow admission while the 3rd pauses it.
  metrics.visits_completed.store(228);
  limiter.AddWaiters(2);
  EXPECT_EQ(limiter.TryAcquireVisits(0, 32), 1u);
  limiter.AddWaiters(1);
  EXPECT_EQ(limiter.TryAcquireVisits(0, 32), 0u);
  limiter.ReleaseWaiters(3);

  // As the tree grows to 2028 visits, waiter_limit scales past 4 to
  // 1 + (2028 - 28) * 0.01 = 21.
  metrics.visits_completed.store(2028);
  limiter.AddWaiters(20);
  EXPECT_EQ(limiter.TryAcquireVisits(0, 32), 1u);
  limiter.AddWaiters(1);
  EXPECT_EQ(limiter.TryAcquireVisits(0, 32), 0u);
  limiter.ReleaseWaiters(21);

  // On very large trees, waiter_limit is capped at max_active_visits (64).
  metrics.visits_completed.store(10000);
  limiter.AddWaiters(63);
  EXPECT_EQ(limiter.TryAcquireVisits(0, 32), 1u);
  limiter.AddWaiters(1);
  EXPECT_EQ(limiter.TryAcquireVisits(0, 32), 0u);
  limiter.ReleaseWaiters(64);
  limiter.ReleaseVisits(13);
}

TEST(Lc5VisitLimiterTest, MaxActiveLeavesBoundsLeavesWhileWaitersUseHeadroom) {
  Metrics metrics;
  VisitLimiter limiter({.workers = 2,
                        .max_active_visits = 8,
                        .max_active_leaves = 4,
                        .node_limit = 100,
                        .root_visits_at_start = 0,
                        .active_visits_ratio = 0.0f},
                       metrics);
  // Non-waiter leaves are capped at max_active_leaves (4) even though
  // max_active_visits (8) has 4 slots of waiter headroom.
  ASSERT_EQ(limiter.TryAcquireVisits(0, 8), 4u);
  EXPECT_EQ(limiter.TryAcquireVisits(0, 4), 0u);
  EXPECT_EQ(limiter.TryAcquireVisits(1, 4), 0u);
  EXPECT_TRUE(limiter.TakeWorkersToWake().empty());

  // Converting 2 active visits into collision waiters frees 2 leaf slots and
  // wakes both waiting workers.
  limiter.AddWaiters(2);
  EXPECT_EQ(limiter.TakeWorkersToWake(), (std::vector<size_t>{0, 1}));
  EXPECT_EQ(limiter.TryAcquireVisits(0, 4), 2u);
  EXPECT_EQ(limiter.TryAcquireVisits(0, 4), 0u);

  // Total active_visits (leaves + waiters) is still hard-bounded by
  // max_active_visits (8).
  limiter.AddWaiters(3);
  EXPECT_EQ(limiter.TryAcquireVisits(1, 4), 2u);
  limiter.AddWaiters(1);
  EXPECT_EQ(limiter.TryAcquireVisits(1, 4), 0u);

  limiter.ReleaseWaiters(6);
  limiter.ReleaseVisits(8);
}

TEST(Lc5VisitLimiterTest, CancelAdmittedVisitsReturnsInFlightAndBudgetPermits) {
  Metrics metrics;
  VisitLimiter limiter(TestConfig(/*workers=*/2, /*max_active_visits=*/4,
                                  /*node_limit=*/2),
                       metrics);
  ASSERT_EQ(limiter.TryAcquireVisits(0, 2), 2u);
  // Budget is tentatively full; worker 1 waits in case an in-flight waiter is
  // cancelled and returns its budget permit.
  EXPECT_EQ(limiter.TryAcquireVisits(1, 2), 0u);
  EXPECT_TRUE(limiter.TakeWorkersToWake().empty());

  // Completing one visit frees an in-flight slot, not node budget.
  limiter.ReleaseVisits(1);
  EXPECT_TRUE(limiter.TakeWorkersToWake().empty());

  // Cancelling the second visit returns both its in-flight slot and its budget
  // permit, waking worker 1 to re-admit it.
  limiter.CancelAdmittedVisits(1);
  EXPECT_EQ(limiter.TakeWorkersToWake(), (std::vector<size_t>{1}));
  EXPECT_EQ(limiter.TryAcquireVisits(1, 2), 1u);
  EXPECT_EQ(metrics.visits_admitted.load(), 3u);
  limiter.ReleaseVisits(1);
  EXPECT_TRUE(limiter.TakeWorkersToWake().empty());
}

TEST(Lc5VisitLimiterTest,
     WaiterLimitRespectsHeadroomRemainingBudgetAndRemainingPlayouts) {
  Metrics metrics;
  VisitLimiter limiter({.workers = 1,
                        .max_active_visits = 96,
                        .max_active_leaves = 64,
                        .node_limit = 500,
                        .root_visits_at_start = 20000,
                        .active_visits_ratio = 0.01f},
                       metrics);
  // Although root_visits_at_start is 20000, remaining_budget is 500, so
  // effective_visits = 500 -> waiter_limit = 1 + round(472 * 0.01) = 6.
  limiter.AddWaiters(5);
  EXPECT_EQ(limiter.TryAcquireVisits(0, 1), 1u);
  limiter.AddWaiters(1);
  EXPECT_EQ(limiter.TryAcquireVisits(0, 1), 0u);
  limiter.ReleaseWaiters(6);
  limiter.CancelAdmittedVisits(1);

  // Lowering remaining_playouts to 228 shrinks waiter_limit to
  // 1 + round((228 - 28) * 0.01) = 3 even on a 20000-visit reused tree.
  limiter.SetRemainingPlayouts(228);
  limiter.AddWaiters(2);
  EXPECT_EQ(limiter.TryAcquireVisits(0, 1), 1u);
  limiter.AddWaiters(1);
  EXPECT_EQ(limiter.TryAcquireVisits(0, 1), 0u);
  limiter.ReleaseWaiters(3);
  limiter.CancelAdmittedVisits(1);

  // With large budget and no remaining_playouts cap, waiter_limit is capped at
  // max_active_visits - max_active_leaves (96 - 64 = 32).
  VisitLimiter headroom_capped({.workers = 1,
                                .max_active_visits = 96,
                                .max_active_leaves = 64,
                                .node_limit = 50000,
                                .root_visits_at_start = 20000,
                                .active_visits_ratio = 0.01f},
                               metrics);
  headroom_capped.AddWaiters(31);
  EXPECT_EQ(headroom_capped.TryAcquireVisits(0, 1), 1u);
  headroom_capped.AddWaiters(1);
  EXPECT_EQ(headroom_capped.TryAcquireVisits(0, 1), 0u);
  headroom_capped.ReleaseWaiters(32);
  headroom_capped.CancelAdmittedVisits(1);
}

TEST(Lc5VisitLimiterTest, EvalBatchesInFlightPausesAndWakesAdmission) {
  Metrics metrics;
  VisitLimiter limiter({.workers = 2,
                        .max_active_visits = 16,
                        .max_active_leaves = 8,
                        .max_eval_batches_in_flight = 2,
                        .node_limit = 100,
                        .root_visits_at_start = 0,
                        .active_visits_ratio = 0.0f},
                       metrics);
  // With 1 eval batch in flight (< 2), admission stays open for double-buffered
  // batch collection.
  limiter.OnEvalBatchStarted();
  EXPECT_EQ(limiter.TryAcquireVisits(0, 2), 2u);

  // Once 2 eval batches are in flight, admission pauses and marks workers
  // waiting until a batch finishes.
  limiter.OnEvalBatchStarted();
  EXPECT_EQ(limiter.TryAcquireVisits(0, 2), 0u);
  EXPECT_EQ(limiter.TryAcquireVisits(1, 2), 0u);
  EXPECT_TRUE(limiter.TakeWorkersToWake().empty());

  limiter.OnEvalBatchFinished();
  EXPECT_EQ(limiter.TakeWorkersToWake(), (std::vector<size_t>{0, 1}));
  EXPECT_EQ(limiter.TryAcquireVisits(1, 2), 2u);

  limiter.OnEvalBatchFinished();
  limiter.ReleaseVisits(4);
}

}  // namespace
}  // namespace lczero::lc5

int main(int argc, char** argv) {
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}

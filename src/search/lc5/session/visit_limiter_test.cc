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

#include <atomic>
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
          .collision_waiter_ratio = 0.0f};
}

TEST(Lc5VisitLimiterTest, StopSetsStoppingFlag) {
  Metrics metrics;
  std::atomic<size_t> active_waiters_count{0};
  VisitLimiter limiter(TestConfig(2, 1), metrics, active_waiters_count);
  EXPECT_FALSE(limiter.IsStopping());
  EXPECT_FALSE(limiter.stopping().load());
  limiter.Stop();
  EXPECT_TRUE(limiter.IsStopping());
  EXPECT_TRUE(limiter.stopping().load());
}

TEST(Lc5VisitLimiterTest, AdmissionClosesOnBudgetAndOnStop) {
  Metrics metrics;
  std::atomic<size_t> active_waiters_count{0};
  VisitLimiter limiter(TestConfig(1, 4, 2), metrics, active_waiters_count);
  EXPECT_EQ(limiter.TryAcquireVisits(0, 1), 1u);
  const size_t granted = limiter.TryAcquireVisits(0, 3);
  EXPECT_EQ(granted, 1u);
  // The budget is spent: completing a visit does not reopen admission.
  limiter.ReleaseVisits(granted, /*is_completed=*/true);
  EXPECT_TRUE(limiter.TakeWorkersToWake().empty());

  // A worker blocked on a spent budget wakes if an in-flight visit cancels and
  // refunds its budget.
  EXPECT_EQ(limiter.TryAcquireVisits(0, 1), 0u);
  limiter.ReleaseVisits(1, /*is_completed=*/false);
  EXPECT_EQ(limiter.TakeWorkersToWake(), (std::vector<size_t>{0}));
  EXPECT_EQ(limiter.TryAcquireVisits(0, 1), 1u);
  limiter.ReleaseVisits(1, /*is_completed=*/true);

  VisitLimiter stopped(TestConfig(1, 4), metrics, active_waiters_count);
  stopped.Stop();
  EXPECT_EQ(stopped.TryAcquireVisits(0, 1), 0u);
}

TEST(Lc5VisitLimiterTest, FullPoolWakesWaitingWorkersInTurn) {
  Metrics metrics;
  std::atomic<size_t> active_waiters_count{0};
  VisitLimiter limiter(TestConfig(3, 2), metrics, active_waiters_count);
  // Partial grant does not mark worker 0 waiting; only a 0-grant blocks it.
  ASSERT_EQ(limiter.TryAcquireVisits(0, 3), 2u);
  EXPECT_EQ(limiter.TryAcquireVisits(0, 1), 0u);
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
  std::atomic<size_t> active_waiters_count{0};
  VisitLimiter limiter({.workers = 2,
                        .max_active_visits = 64,
                        .node_limit = 1000,
                        .root_visits_at_start = 0,
                        .collision_waiter_ratio = 0.01f},
                       metrics, active_waiters_count);
  // At tree <= 28, waiter_limit is 1: non-colliding leaves can still acquire
  // freely one by one up to max_active_visits as long as 0 waiters collide.
  for (int i = 0; i < 10; ++i) {
    EXPECT_EQ(limiter.TryAcquireVisits(0, 32), 1u);
  }
  // Once 1 visit parks as a collision waiter, admission pauses and marks
  // workers waiting even though 54 active visit slots remain free.
  active_waiters_count.store(1);
  EXPECT_EQ(limiter.TryAcquireVisits(0, 32), 0u);
  EXPECT_EQ(limiter.TryAcquireVisits(1, 32), 0u);
  EXPECT_TRUE(limiter.TakeWorkersToWake().empty());

  // Releasing the waiter reopens 1 waiter slot, waking waiting workers one at
  // a time in round-robin order.
  active_waiters_count.store(0);
  EXPECT_EQ(limiter.TakeWorkersToWake(), (std::vector<size_t>{0}));
  EXPECT_EQ(limiter.TakeWorkersToWake(), (std::vector<size_t>{1}));
  EXPECT_TRUE(limiter.TakeWorkersToWake().empty());

  // Sublinear scaling: at tree = 428, waiter_limit = 1 + round(sqrt(400 *
  // 0.01)) = 3, so 2 active waiters still allow admission while the 3rd pauses.
  metrics.visits_completed.store(428);
  active_waiters_count.store(2);
  EXPECT_EQ(limiter.TryAcquireVisits(0, 32), 1u);
  active_waiters_count.store(3);
  EXPECT_EQ(limiter.TryAcquireVisits(0, 32), 0u);

  // At tree = 10028, waiter_limit = 1 + round(sqrt(10000 * 0.01)) = 11.
  metrics.visits_completed.store(10028);
  active_waiters_count.store(10);
  EXPECT_EQ(limiter.TryAcquireVisits(0, 32), 1u);
  active_waiters_count.store(11);
  EXPECT_EQ(limiter.TryAcquireVisits(0, 32), 0u);
  active_waiters_count.store(0);
  limiter.ReleaseVisits(12);
}

}  // namespace
}  // namespace lczero::lc5

int main(int argc, char** argv) {
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}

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

TEST(Lc5VisitLimiterTest, CollisionWaiterLimitPausesAndResumesAdmission) {
  Metrics metrics;
  VisitLimiter::Config config = TestConfig(2, /*max_active_visits=*/64, 1000);
  config.active_visits_ratio = 0.05f;
  VisitLimiter limiter(config, metrics);

  // At tree size 0 (<= 28), collision waiter limit is 1, so TryAcquireVisits
  // grants at most 1 visit at a time while active_collision_waiters == 0.
  EXPECT_EQ(limiter.TryAcquireVisits(0, 8), 1u);
  limiter.RecordCollisionWaiterAdded();

  // With 1 active collision waiter (>= limit 1), further admissions pause and
  // mark the worker as waiting.
  EXPECT_EQ(limiter.TryAcquireVisits(1, 8), 0u);
  EXPECT_TRUE(limiter.TakeWorkersToWake().empty());

  // Releasing the collision waiter reopens admission and wakes the waiter.
  limiter.RecordCollisionWaitersReleased(1);
  EXPECT_EQ(limiter.TakeWorkersToWake(), std::vector<size_t>({0}));
  EXPECT_EQ(limiter.TakeWorkersToWake(), std::vector<size_t>({1}));
}

TEST(Lc5VisitLimiterTest, ActiveVisitLimitRampsFasterAboveLowNKnee) {
  Metrics metrics;
  VisitLimiter::Config config = TestConfig(1, /*max_active_visits=*/768, 10000);
  config.active_visits_ratio = 0.05f;

  // At N=1000 (at the knee), limit stays conservative (4 + 50 = 54) and
  // collision_limit is 45.
  config.root_visits_at_start = 1000;
  VisitLimiter low_n(config, metrics);
  EXPECT_LE(low_n.TryAcquireVisits(0, 768), 54u);

  // At N=4500 (typical STC GPU tree), limit ramps up to saturate multi-stream
  // GPUs (4 + 50 + 3500*0.20 = 754, capped by collision_limit).
  config.root_visits_at_start = 4500;
  VisitLimiter mid_n(config, metrics);
  EXPECT_GE(mid_n.TryAcquireVisits(0, 768), 400u);
}

}  // namespace
}  // namespace lczero::lc5

int main(int argc, char** argv) {
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}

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
          .node_limit = node_limit};
}

TEST(Lc5VisitLimiterTest, StopSetsStoppingFlag) {
  Metrics metrics;
  VisitLimiter limiter(TestConfig(2, 1), metrics);
  EXPECT_FALSE(limiter.IsStopping());
  EXPECT_FALSE(limiter.stopping().load());
  const uint64_t epoch_before = limiter.completion_epoch();
  limiter.Stop();
  EXPECT_TRUE(limiter.IsStopping());
  EXPECT_TRUE(limiter.stopping().load());
  EXPECT_GT(limiter.completion_epoch(), epoch_before);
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

TEST(Lc5VisitLimiterTest, CollisionRefundRestoresBudgetAndSeparatesProgress) {
  Metrics metrics;
  VisitLimiter limiter(TestConfig(3, 4, 2), metrics);
  const uint64_t epoch0 = limiter.completion_epoch();
  ASSERT_EQ(limiter.TryAcquireVisits(0, 1), 1u);
  ASSERT_EQ(limiter.TryAcquireVisits(1, 1), 1u);
  // Budget (2) is full: worker 2 registers as a slot waiter.
  EXPECT_EQ(limiter.TryAcquireVisits(2, 1), 0u);
  // Worker 1 pauses for progress at epoch0.
  EXPECT_TRUE(limiter.PauseForProgress(1, epoch0));

  // Collision refund restores 1 budget slot without advancing
  // completion_epoch_, so TakeWorkersToWake(false) wakes slot-waiter 2 but NOT
  // progress-waiter 1.
  limiter.ReleaseVisits(1, /*is_refund_budget=*/true);
  EXPECT_EQ(limiter.completion_epoch(), epoch0);
  EXPECT_EQ(metrics.visits_admitted.load(), 1u);
  EXPECT_EQ(limiter.TakeWorkersToWake(/*is_progress_made=*/false),
            (std::vector<size_t>{2}));
  ASSERT_EQ(limiter.TryAcquireVisits(2, 1), 1u);

  // Real visit completion advances completion_epoch_ and wakes progress-waiter
  // 1. A stale observed_epoch causes PauseForProgress to return false.
  limiter.ReleaseVisits(1, /*is_refund_budget=*/false);
  EXPECT_GT(limiter.completion_epoch(), epoch0);
  EXPECT_FALSE(limiter.PauseForProgress(0, epoch0));
  EXPECT_EQ(limiter.TakeWorkersToWake(/*is_progress_made=*/true),
            (std::vector<size_t>{1}));
  limiter.ReleaseVisits(1, /*is_refund_budget=*/false);
}

}  // namespace
}  // namespace lczero::lc5

int main(int argc, char** argv) {
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}

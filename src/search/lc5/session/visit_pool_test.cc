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

#include "search/lc5/session/visit_pool.h"

#include <gtest/gtest.h>

#include <array>
#include <atomic>
#include <thread>
#include <vector>

namespace lczero::lc5 {
namespace {

TEST(Lc5VisitPoolTest, ExhaustionAndOrderedReuse) {
  VisitPool empty(0);
  EXPECT_EQ(empty.Allocate(), nullptr);
  EXPECT_EQ(empty.active(), 0u);

  VisitPool pool(4);
  std::array<VisitId, 4> ids;
  for (uint32_t i = 0; i < ids.size(); ++i) {
    Visit* visit = pool.Allocate();
    ASSERT_NE(visit, nullptr);
    ids[i] = visit->id;
    EXPECT_EQ(visit->id.value, i);
    EXPECT_EQ(&pool.Get(visit->id), visit);
  }
  EXPECT_EQ(pool.capacity(), 4u);
  EXPECT_EQ(pool.active(), 4u);
  EXPECT_EQ(pool.Allocate(), nullptr);

  for (uint32_t i : {3u, 1u, 2u}) pool.Release(ids[i]);
  EXPECT_EQ(pool.active(), 1u);
  for (uint32_t i = 1; i < ids.size(); ++i) {
    Visit* visit = pool.Allocate();
    ASSERT_NE(visit, nullptr);
    EXPECT_EQ(visit->id.value, i);
    ids[i] = visit->id;
  }
  EXPECT_EQ(pool.Allocate(), nullptr);
  for (VisitId id : ids) pool.Release(id);
  EXPECT_EQ(pool.active(), 0u);
}

TEST(Lc5VisitPoolTest, InitializesAndResetsVisit) {
  VisitPool pool(1);
  for (int reuse = 0; reuse < 2; ++reuse) {
    Visit* visit = pool.Allocate();
    ASSERT_NE(visit, nullptr);
    EXPECT_EQ(visit->id.value, 0u);
    EXPECT_EQ(visit->tip_node_history.GetLength(), 0);
    EXPECT_EQ(visit->tip_node_key, NodeKey{});
    EXPECT_TRUE(visit->path.empty());
    EXPECT_FALSE(visit->first_two_fold_step_index.has_value());
    EXPECT_EQ(visit->two_fold_cycle_plies, 0);
    visit->tip_node_history.Reset(ChessBoard::kStartposBoard, 0, 0);
    visit->tip_node_key = NodeKey{42};
    visit->path.push_back({.key = NodeKey{7}, .move = Move{}});
    visit->first_two_fold_step_index = 4;
    visit->two_fold_cycle_plies = 4;
    pool.Release(visit->id);
    // The slot's mutable fields are reset, while its fixed id stays intact.
    EXPECT_EQ(visit->id.value, 0u);
    EXPECT_EQ(visit->tip_node_history.GetLength(), 0);
    EXPECT_EQ(visit->tip_node_key, NodeKey{});
    EXPECT_TRUE(visit->path.empty());
    EXPECT_FALSE(visit->first_two_fold_step_index.has_value());
    EXPECT_EQ(visit->two_fold_cycle_plies, 0);
    EXPECT_EQ(pool.active(), 0u);
  }
}

TEST(Lc5VisitPoolTest, ConcurrentAllocationAndRelease) {
  VisitPool pool(3);
  std::array<std::atomic<bool>, 3> owned{};
  std::vector<std::thread> workers;
  for (int worker = 0; worker < 4; ++worker) {
    workers.emplace_back([&] {
      for (int iteration = 0; iteration < 2000; ++iteration) {
        Visit* visit = nullptr;
        while (!(visit = pool.Allocate())) std::this_thread::yield();
        const VisitId id = visit->id;
        EXPECT_FALSE(owned[id.value].exchange(true));
        EXPECT_EQ(&pool.Get(id), visit);
        EXPECT_LE(pool.active(), pool.capacity());
        EXPECT_TRUE(owned[id.value].exchange(false));
        pool.Release(id);
      }
    });
  }
  for (auto& worker : workers) worker.join();
  EXPECT_EQ(pool.active(), 0u);
  for (uint32_t i = 0; i < pool.capacity(); ++i) {
    Visit* visit = pool.Allocate();
    ASSERT_NE(visit, nullptr);
    EXPECT_EQ(visit->id.value, i);
  }
  EXPECT_EQ(pool.Allocate(), nullptr);
}

}  // namespace
}  // namespace lczero::lc5

int main(int argc, char** argv) {
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}

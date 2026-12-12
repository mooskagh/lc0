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

#include "search/lc5/session/materialization_table.h"

#include <gtest/gtest.h>

namespace lczero::lc5 {
namespace {

TEST(Lc5MaterializationTableTest, OwnerOpensAndWaitersSubscribe) {
  MaterializationTable table;
  EXPECT_TRUE(table.empty());
  const auto is_needed = [] { return true; };
  const auto owner = table.OpenOrSubscribe(NodeKey{1}, VisitId{10}, 0, is_needed);
  EXPECT_EQ(owner.status, MaterializationTable::OpenStatus::kOpened);
  const auto waiter =
      table.OpenOrSubscribe(NodeKey{1}, VisitId{11}, 1, is_needed);
  EXPECT_EQ(waiter.status, MaterializationTable::OpenStatus::kSubscribed);
  EXPECT_EQ(waiter.waiters, 1u);
  const auto other = table.OpenOrSubscribe(NodeKey{2}, VisitId{12}, 0, is_needed);
  EXPECT_EQ(other.status, MaterializationTable::OpenStatus::kOpened);

  const auto waiters = table.Close(NodeKey{1});
  EXPECT_EQ(waiters.owner.id.value, 10u);
  ASSERT_EQ(waiters.waiters.size(), 1u);
  EXPECT_EQ(waiters.waiters[0].id.value, 11u);
  EXPECT_EQ(waiters.waiters[0].worker, 1u);
  EXPECT_FALSE(table.empty());
  // A closed node's next visit opens a new materialization.
  const auto reopened =
      table.OpenOrSubscribe(NodeKey{1}, VisitId{13}, 0, is_needed);
  EXPECT_EQ(reopened.status, MaterializationTable::OpenStatus::kOpened);
  table.Close(NodeKey{2});
  table.Close(NodeKey{1});
  EXPECT_TRUE(table.empty());
}

TEST(Lc5MaterializationTableTest, IsNeededCanDecline) {
  MaterializationTable table;
  EXPECT_EQ(table.OpenOrSubscribe(NodeKey{1}, VisitId{10}, 0,
                                  [] { return false; })
                .status,
            MaterializationTable::OpenStatus::kNotNeeded);
  EXPECT_TRUE(table.empty());
  const auto owner =
      table.OpenOrSubscribe(NodeKey{1}, VisitId{11}, 0, [] { return true; });
  EXPECT_EQ(owner.status, MaterializationTable::OpenStatus::kOpened);
  // Once open, waiters subscribe without calling is_needed.
  const auto waiter =
      table.OpenOrSubscribe(NodeKey{1}, VisitId{12}, 0, [] { return false; });
  EXPECT_EQ(waiter.status, MaterializationTable::OpenStatus::kSubscribed);
  const auto waiters = table.Close(NodeKey{1});
  EXPECT_EQ(waiters.waiters.size(), 1u);
  EXPECT_TRUE(table.empty());
}

TEST(Lc5MaterializationTableTest, TracksActiveWaitersAcrossMaterializations) {
  MaterializationTable table;
  EXPECT_EQ(table.active_waiters_count().load(), 0u);
  EXPECT_EQ(
      table.OpenOrSubscribe(NodeKey{1}, VisitId{1}, 0, [] { return false; })
          .status,
      MaterializationTable::OpenStatus::kNotNeeded);
  EXPECT_EQ(table.active_waiters_count().load(), 0u);

  EXPECT_EQ(
      table.OpenOrSubscribe(NodeKey{1}, VisitId{2}, 0, [] { return true; })
          .status,
      MaterializationTable::OpenStatus::kOpened);
  EXPECT_EQ(table.active_waiters_count().load(), 0u);

  EXPECT_EQ(
      table.OpenOrSubscribe(NodeKey{1}, VisitId{3}, 1, [] { return false; })
          .status,
      MaterializationTable::OpenStatus::kSubscribed);
  EXPECT_EQ(
      table.OpenOrSubscribe(NodeKey{1}, VisitId{4}, 2, [] { return false; })
          .status,
      MaterializationTable::OpenStatus::kSubscribed);
  EXPECT_EQ(table.active_waiters_count().load(), 2u);

  EXPECT_EQ(
      table.OpenOrSubscribe(NodeKey{2}, VisitId{5}, 0, [] { return true; })
          .status,
      MaterializationTable::OpenStatus::kOpened);
  EXPECT_EQ(
      table.OpenOrSubscribe(NodeKey{2}, VisitId{6}, 1, [] { return false; })
          .status,
      MaterializationTable::OpenStatus::kSubscribed);
  EXPECT_EQ(table.active_waiters_count().load(), 3u);

  table.Close(NodeKey{1});
  EXPECT_EQ(table.active_waiters_count().load(), 1u);
  table.Close(NodeKey{2});
  EXPECT_EQ(table.active_waiters_count().load(), 0u);
}

}  // namespace
}  // namespace lczero::lc5

int main(int argc, char** argv) {
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}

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

TEST(Lc5MaterializationTableTest, OwnerOpensAndCollisionsReportAlreadyOpen) {
  MaterializationTable table;
  EXPECT_TRUE(table.empty());
  const auto is_needed = [] { return true; };
  EXPECT_EQ(table.TryOpen(NodeKey{1}, VisitId{10}, 0, is_needed),
            MaterializationTable::OpenStatus::kOpened);
  EXPECT_EQ(table.TryOpen(NodeKey{1}, VisitId{11}, 1, is_needed),
            MaterializationTable::OpenStatus::kAlreadyOpen);
  EXPECT_EQ(table.TryOpen(NodeKey{2}, VisitId{12}, 0, is_needed),
            MaterializationTable::OpenStatus::kOpened);

  const auto owner = table.Close(NodeKey{1});
  EXPECT_EQ(owner.id.value, 10u);
  EXPECT_EQ(owner.worker, 0u);
  EXPECT_FALSE(table.empty());
  // A closed node's next visit opens a new materialization.
  EXPECT_EQ(table.TryOpen(NodeKey{1}, VisitId{13}, 0, is_needed),
            MaterializationTable::OpenStatus::kOpened);
  table.Close(NodeKey{2});
  table.Close(NodeKey{1});
  EXPECT_TRUE(table.empty());
}

TEST(Lc5MaterializationTableTest, IsNeededCanDecline) {
  MaterializationTable table;
  EXPECT_EQ(table.TryOpen(NodeKey{1}, VisitId{10}, 0, [] { return false; }),
            MaterializationTable::OpenStatus::kNotNeeded);
  EXPECT_TRUE(table.empty());
  EXPECT_EQ(table.TryOpen(NodeKey{1}, VisitId{11}, 0, [] { return true; }),
            MaterializationTable::OpenStatus::kOpened);
  // Once open, concurrent callers get kAlreadyOpen without calling is_needed.
  EXPECT_EQ(table.TryOpen(NodeKey{1}, VisitId{12}, 0, [] { return false; }),
            MaterializationTable::OpenStatus::kAlreadyOpen);
  const auto owner = table.Close(NodeKey{1});
  EXPECT_EQ(owner.id.value, 11u);
  EXPECT_TRUE(table.empty());
}

}  // namespace
}  // namespace lczero::lc5

int main(int argc, char** argv) {
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}

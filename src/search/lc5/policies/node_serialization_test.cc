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

#include "search/lc5/policies/node_serialization.h"

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <vector>

#include "search/lc5/policies/puct.h"

namespace lczero::lc5 {
namespace {

struct TestPolicy : PuctPolicy<TestPolicy> {
  using PuctPolicy::BackupLeafNode;
  using PuctPolicy::UpdateEdgeBounds;
};

Move M(File from, File to) {
  return Move::White(Square(from, kRank2), Square(to, kRank3));
}

// A node with two of its three edges tried, active reservations, visits and
// proven bounds.
Node<TestPolicy> SampleNode() {
  Node<TestPolicy> node{.version = 7,
                        .in_flight = 2,
                        .edges = {{.move = M(kFileA, kFileA), .prior = 0.5f},
                                  {.move = M(kFileB, kFileB), .prior = 0.3f},
                                  {.move = M(kFileC, kFileC), .prior = 0.2f}},
                        .tried = {{.in_flight = 1}, {.in_flight = 1}}};
  node.stats.Add({.q = 0.5f, .d = 0.25f, .m = 6.0f});
  node.stats.Add({.q = -0.75f, .d = 0.25f, .m = 3.0f});
  node.tried[0].stats.Add({.q = -0.75f, .d = 0.25f, .m = 3.0f});
  TestPolicy::UpdateEdgeBounds(node, node.tried[0],
                               GameResultBounds::Exact(-0.75f, 3.0f));
  node.stats.Add({.q = -0.75f, .d = 0.25f, .m = 3.0f});
  node.tried[1].stats.Add({.q = -0.75f, .d = 0.25f, .m = 3.0f});
  node.tried[1].stats.has_path_dependent = true;
  return node;
}

TEST(Lc5NodeSerializationTest, RoundTripKeepsStatisticsAndEdges) {
  const auto node = SampleNode();
  ASSERT_EQ(node.tried.size(), 2u);

  // A terminal node has no edges.
  Node<TestPolicy> terminal_node{.terminal = TerminalKind::kCheckmate};
  const VisitValue loss = TerminalValue(TerminalKind::kCheckmate);
  TestPolicy::BackupLeafNode(terminal_node,
                             TestPolicy::MakeLeafBackup(loss, /*exact=*/true));

  // Pack both nodes into one buffer and deserialize from their slices.
  const size_t first_size = SerializedNodeSize(node);
  const size_t second_size = SerializedNodeSize(terminal_node);
  std::vector<uint8_t> buffer(first_size + second_size);
  const absl::Span<uint8_t> first_span =
      absl::MakeSpan(buffer).subspan(0, first_size);
  const absl::Span<uint8_t> second_span =
      absl::MakeSpan(buffer).subspan(first_size, second_size);
  SerializeNode(node, first_span);
  SerializeNode(terminal_node, second_span);

  const auto deserialized = DeserializeNode<TestPolicy>(first_span);
  EXPECT_EQ(deserialized.version, 0u);
  EXPECT_EQ(deserialized.in_flight, 0u);
  EXPECT_EQ(deserialized.terminal, node.terminal);
  EXPECT_EQ(deserialized.stats.visits, node.stats.visits);
  EXPECT_EQ(deserialized.stats.Q(), node.stats.Q());
  EXPECT_EQ(deserialized.stats.D(), node.stats.D());
  EXPECT_EQ(deserialized.stats.M(), node.stats.M());
  EXPECT_EQ(deserialized.stats.bounds, node.stats.bounds);
  ASSERT_EQ(deserialized.edges.size(), node.edges.size());
  for (size_t i = 0; i < node.edges.size(); ++i) {
    EXPECT_EQ(deserialized.edges[i].move, node.edges[i].move);
    EXPECT_EQ(deserialized.edges[i].prior.bits, node.edges[i].prior.bits);
  }
  ASSERT_EQ(deserialized.tried.size(), node.tried.size());
  for (size_t i = 0; i < node.tried.size(); ++i) {
    EXPECT_EQ(deserialized.tried[i].in_flight, 0u);
    EXPECT_EQ(deserialized.tried[i].stats.visits, node.tried[i].stats.visits);
    EXPECT_EQ(deserialized.tried[i].stats.Q(), node.tried[i].stats.Q());
    EXPECT_EQ(deserialized.tried[i].stats.bounds, node.tried[i].stats.bounds);
    EXPECT_EQ(deserialized.tried[i].stats.has_path_dependent,
              node.tried[i].stats.has_path_dependent);
  }
  // The first backup was exact, so that edge is proven.
  EXPECT_TRUE(deserialized.tried[0].stats.bounds.Proven());

  const auto terminal = DeserializeNode<TestPolicy>(second_span);
  EXPECT_EQ(terminal.terminal, TerminalKind::kCheckmate);
  EXPECT_TRUE(terminal.edges.empty());
  EXPECT_TRUE(terminal.tried.empty());
  EXPECT_EQ(terminal.stats.visits, 1u);
}

}  // namespace
}  // namespace lczero::lc5

int main(int argc, char** argv) {
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}

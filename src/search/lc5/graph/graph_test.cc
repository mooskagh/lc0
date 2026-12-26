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

#include "search/lc5/graph/graph.h"

#include <absl/algorithm/container.h>
#include <absl/container/flat_hash_set.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cstddef>
#include <limits>
#include <vector>

#include "search/lc5/policies/puct.h"

namespace lczero::lc5 {
namespace {

Move M(File from, File to) {
  return Move::White(Square(from, kRank2), Square(to, kRank3));
}

struct TestPolicy : PuctPolicy<TestPolicy> {
  static BackupValue BackupLeaf(Node<TestPolicy>& node,
                                const BackupValue& backup) {
    BackupLeafNode(node, backup);
    return {backup.value.Parent(), node.stats.bounds.Parent()};
  }

  static BackupValue BackupThroughEdge(Node<TestPolicy>& node,
                                       TriedEdge<TestPolicy>& edge,
                                       const BackupValue& backup) {
    node.stats.Add(backup.value);
    edge.stats.Add(backup.value);
    UpdateEdgeBounds(node, edge, backup.bounds);
    return {backup.value.Parent(), node.stats.bounds.Parent()};
  }
};

using Graph = GameGraph<TestPolicy>;
using SelectResult = Graph::SelectResult;
static_assert(sizeof(Node<TestPolicy>) == 56);
static_assert(sizeof(std::pair<const NodeKey, Node<TestPolicy>>) == 64);

// The statistics of edge `i`; an untried edge has none, so it reads as empty.
const TriedEdge<TestPolicy>& TriedAt(const Node<TestPolicy>& node, size_t i) {
  static const TriedEdge<TestPolicy> kUntried;
  const auto tried = node.tried();
  return i < tried.size() ? tried[i] : kUntried;
}

TestPolicy::Params TestParams() {
  return {.cpuct = 1.0f,
          .cpuct_base = 100.0f,
          .cpuct_factor = 0.0f,
          .fpu_strategy = FpuStrategy::kAbsolute,
          .fpu_value = 0.0f};
}

TEST(Lc5GraphTest, PackedPriorRoundsMonotonically) {
  for (const float exact : {0.0f, 1.0f, 0.5f, 0.25f}) {
    EXPECT_EQ(float(PackedPrior(exact)), exact);
  }
  EXPECT_NEAR(float(PackedPrior(1e-6f)), 1e-6f, 6e-8f);
  EXPECT_NEAR(float(PackedPrior(0.3f)), 0.3f, 0.3f / 1024);
  float previous = 0.0f;
  for (int i = 0; i <= 100000; ++i) {
    const float packed = PackedPrior(i / 100000.0f);
    EXPECT_GE(packed, previous);
    previous = packed;
  }
}

TEST(Lc5ValueTest, PerspectiveAndMeans) {
  VisitValue child{.q = 0.25f, .d = 0.5f, .m = 3.0f};
  VisitValue parent = child.Parent();
  EXPECT_FLOAT_EQ(parent.q, -0.25f);
  EXPECT_FLOAT_EQ(parent.d, 0.5f);
  EXPECT_FLOAT_EQ(parent.m, 4.0f);
  ValueStats stats;
  stats.Add({.q = 0.25f, .d = 0.5f, .m = 3.0f});
  stats.Add({.q = -0.25f, .d = 0.25f, .m = 5.0f});
  EXPECT_EQ(stats.visits, 2u);
  EXPECT_FLOAT_EQ(stats.Q(), 0.0f);
  EXPECT_FLOAT_EQ(stats.D(), 0.375f);
  EXPECT_FLOAT_EQ(stats.M(), 4.0f);
}

TEST(Lc5ValueTest, RunningMeansStayAccurate) {
  ValueStats empty;
  EXPECT_EQ(empty.Q(), 0.0f);
  EXPECT_EQ(empty.D(), 0.0f);
  EXPECT_EQ(empty.M(), 0.0f);

  ValueStats constant;
  for (int i = 0; i < 100000; ++i) {
    constant.Add({.q = 0.3f, .d = 0.2f, .m = 7.0f});
  }
  EXPECT_EQ(constant.visits, 100000u);
  EXPECT_EQ(constant.Q(), 0.3f);
  EXPECT_EQ(constant.D(), 0.2f);
  EXPECT_EQ(constant.M(), 7.0f);

  // Q cycles through -0.5, 0, 0.5, 1 with mean 0.25.
  ValueStats sequence;
  for (int i = 0; i < 4000; ++i) {
    sequence.Add({.q = -0.5f + 0.5f * (i % 4),
                  .d = 0.0f,
                  .m = static_cast<float>(i % 3)});
  }
  EXPECT_NEAR(sequence.Q(), 0.25f, 1e-5f);
  EXPECT_NEAR(sequence.M(), 3999.0f / 4000.0f, 1e-5f);
}

TEST(Lc5GraphTest, DuplicatePublicationDoesNotDisturbExistingNode) {
  Graph graph;
  const NodeKey key{123};
  const Move move = M(kFileA, kFileA);
  const NodeEval eval{.moves = {move}, .priors = {1.0f}};
  const NodeEval replacement{.moves = {M(kFileB, kFileB)}, .priors = {0.5f}};

  EXPECT_FALSE(graph.ContainsNode(key));
  EXPECT_TRUE(graph.InsertNode(key, eval));
  EXPECT_TRUE(graph.ContainsNode(key));
  ASSERT_EQ(graph.SelectAndReserveEdge(key, TestParams(), false).status,
            SelectResult::kEdgeSelected);
  graph.BackupThroughEdge(key, move, {0.25f, 0.5f, 3.0f});
  ASSERT_EQ(graph.SelectAndReserveEdge(key, TestParams(), false).status,
            SelectResult::kEdgeSelected);
  // Duplicate publications are rejected and must not disturb statistics or
  // live reservations.
  EXPECT_FALSE(graph.InsertNode(key, replacement));
  auto node = graph.SnapshotNode(key);
  ASSERT_TRUE(node);
  ASSERT_EQ(node->edges().size(), 1u);
  EXPECT_EQ(node->edges()[0].move, move);
  EXPECT_FLOAT_EQ(node->edges()[0].prior, 1.0f);
  EXPECT_EQ(TriedAt(*node, 0).stats.visits, 1u);
  EXPECT_EQ(TriedAt(*node, 0).in_flight, 1u);
  EXPECT_FLOAT_EQ(TriedAt(*node, 0).stats.Q(), 0.25f);
  EXPECT_EQ(node->stats.visits, 2u);
  graph.ReleaseEdge(key, move);

  ASSERT_EQ(graph.EvictNodes(1, 1.0, /*current_wave=*/0,
                             kWildcardReachabilityFp, /*keep=*/NodeKey{999}),
            1u);
  EXPECT_FALSE(graph.ContainsNode(key));
  EXPECT_TRUE(graph.InsertNode(key, replacement));

  EXPECT_TRUE(graph.InsertNode(NodeKey{456}, eval));
  EXPECT_EQ(graph.Size(), 2u);
}

TEST(Lc5GraphTest, SelectionReservesMaterializedEdge) {
  Graph graph;
  const NodeKey key{123};
  EXPECT_EQ(graph.SelectAndReserveEdge(key, TestParams(), false).status,
            SelectResult::kNodeMissing);

  const NodeEval eval{.moves = {M(kFileA, kFileA)}, .priors = {1.0f}};
  graph.InsertNode(key, eval);
  const auto selected = graph.SelectAndReserveEdge(key, TestParams(), false);
  EXPECT_EQ(selected.status, SelectResult::kEdgeSelected);
  EXPECT_EQ(selected.move, M(kFileA, kFileA));
  const auto full = graph.SnapshotNode(key);
  ASSERT_TRUE(full);
  ASSERT_EQ(full->edges().size(), 1u);
  EXPECT_EQ(TriedAt(*full, 0).in_flight, 1u);
  EXPECT_EQ(full->terminal, TerminalKind::kNonTerminal);
}

TEST(Lc5GraphTest, SelectionReportsMaterializedTerminalKind) {
  Graph graph;
  const NodeKey key{123};
  graph.InsertNode(key, NodeEval{.terminal = TerminalKind::kCheckmate,
                                 .moves = {},
                                 .priors = {}});
  const auto node = graph.SnapshotNode(key);
  ASSERT_TRUE(node);
  EXPECT_EQ(node->terminal, TerminalKind::kCheckmate);
  const auto terminal = graph.SelectAndReserveEdge(key, TestParams(), false);
  EXPECT_EQ(terminal.status, SelectResult::kNodeTerminal);
  EXPECT_EQ(terminal.terminal, TerminalKind::kCheckmate);
}

TEST(Lc5GraphTest, ProvenBoundsGoUpAndStopSelectionWhenAsked) {
  Graph graph;
  const NodeKey parent{1};
  const NodeKey child{2};
  const Move move = M(kFileA, kFileA);
  graph.InsertNode(parent, {.moves = {move}, .priors = {1.0f}});
  graph.InsertNode(child, {.terminal = TerminalKind::kCheckmate,
                           .leaf = TerminalValue(TerminalKind::kCheckmate),
                           .moves = {},
                           .priors = {}});
  // The install proves the checkmate; the leaf's own backup keeps it.
  ASSERT_EQ(graph.SelectAndReserveEdge(parent, TestParams(), false).move, move);
  const auto from_child = graph.BackupLeaf(
      child, TestPolicy::MakeLeafBackup(TerminalValue(TerminalKind::kCheckmate),
                                        true));
  ASSERT_TRUE(from_child);
  EXPECT_EQ(from_child->bounds,
            (GameResultBounds{.lower = 1, .upper = 1, .plies = 1}));
  const auto up = graph.BackupThroughEdge(parent, move, *from_child);
  EXPECT_EQ(up.bounds,
            (GameResultBounds{.lower = -1, .upper = -1, .plies = 2}));
  EXPECT_EQ(graph.SnapshotNode(parent)->stats.bounds,
            (GameResultBounds{.lower = 1, .upper = 1, .plies = 1}));

  // A proven node stops selection only with StickyEndgames and when asked.
  auto params = TestParams();
  const auto select = [&](bool stop_at_proven) {
    const auto selected =
        graph.SelectAndReserveEdge(parent, params, stop_at_proven);
    if (selected.status == SelectResult::kEdgeSelected) {
      graph.ReleaseEdge(parent, move);
    }
    return selected;
  };
  EXPECT_EQ(select(true).status, SelectResult::kEdgeSelected);
  params.sticky_endgames = true;
  EXPECT_EQ(select(false).status, SelectResult::kEdgeSelected);
  const auto proven = select(true);
  EXPECT_EQ(proven.status, SelectResult::kNodeProven);
  EXPECT_EQ(proven.value.q, 1.0f);
  EXPECT_EQ(proven.value.m, 1.0f);
  EXPECT_EQ(graph.SnapshotNode(parent)->tried()[0].in_flight, 0u);
}

TEST(Lc5GraphTest, SizeCountsEvalInsertionAndSuccessfulErasure) {
  Graph graph;
  NodeKey key{123};
  NodeEval eval{.moves = {M(kFileA, kFileA)}, .priors = {1.0f}};
  EXPECT_TRUE(graph.InsertNode(key, eval));
  EXPECT_EQ(graph.Size(), 1u);
  EXPECT_FALSE(graph.InsertNode(key, eval));
  EXPECT_EQ(graph.Size(), 1u);
  EXPECT_EQ(graph.EvictNodes(1, 1.0, 0, kWildcardReachabilityFp, key), 0u);
  EXPECT_EQ(graph.Size(), 1u);
  EXPECT_EQ(graph.EvictNodes(1, 1.0, 0, kWildcardReachabilityFp, NodeKey{999}),
            1u);
  EXPECT_EQ(graph.Size(), 0u);
  EXPECT_EQ(graph.EvictNodes(1, 1.0, 0, kWildcardReachabilityFp, NodeKey{999}),
            0u);
  EXPECT_EQ(graph.Size(), 0u);
  EXPECT_TRUE(graph.InsertNode(key, eval));
  EXPECT_EQ(graph.Size(), 1u);
  EXPECT_TRUE(graph.InsertNode(NodeKey{456}, eval));
  EXPECT_EQ(graph.Size(), 2u);
  EXPECT_EQ(graph.EvictNodes(1, 1.0, 0, kWildcardReachabilityFp, key), 1u);
  EXPECT_EQ(graph.Size(), 1u);
}

TEST(Lc5GraphTest, ClearResetsSizeAndAllowsReuse) {
  Graph graph;
  graph.Clear();
  EXPECT_EQ(graph.Size(), 0u);
  NodeEval eval{.moves = {M(kFileA, kFileA)}, .priors = {1.0f}};
  for (uint64_t hash = 0; hash < 32; ++hash) {
    graph.InsertNode(NodeKey{hash}, eval);
  }
  EXPECT_EQ(graph.Size(), 32u);
  graph.Clear();
  EXPECT_EQ(graph.Size(), 0u);
  EXPECT_EQ(graph.EvictNodes(64, 1.0, 0, kWildcardReachabilityFp, NodeKey{999}),
            0u);
  graph.Clear();
  EXPECT_EQ(graph.Size(), 0u);
  EXPECT_TRUE(graph.InsertNode(NodeKey{0}, eval));
  EXPECT_EQ(graph.Size(), 1u);
  graph.InsertNode(NodeKey{1}, eval);
  EXPECT_EQ(graph.Size(), 2u);
  EXPECT_EQ(graph.EvictNodes(1, 1.0, 0, kWildcardReachabilityFp, NodeKey{1}),
            1u);
  EXPECT_EQ(graph.Size(), 1u);
  graph.Clear();
  EXPECT_EQ(graph.Size(), 0u);
}

TEST(Lc5GraphTest, AcceptedInstallCountsLeafValueOnce) {
  Graph graph;
  const NodeKey key{321};
  const NodeEval eval{.leaf = {.q = 0.5f, .d = 0.25f, .m = 6.0f},
                      .moves = {M(kFileA, kFileA)},
                      .priors = {1.0f}};
  EXPECT_TRUE(graph.InsertNode(key, eval));
  auto node = graph.SnapshotNode(key);
  ASSERT_TRUE(node);
  EXPECT_EQ(node->stats.visits, 1u);
  EXPECT_FLOAT_EQ(node->stats.Q(), 0.5f);
  EXPECT_FLOAT_EQ(node->stats.D(), 0.25f);
  EXPECT_FLOAT_EQ(node->stats.M(), 6.0f);

  // Duplicate publications do not count the leaf again.
  EXPECT_FALSE(graph.InsertNode(key, eval));
  node = graph.SnapshotNode(key);
  ASSERT_TRUE(node);
  EXPECT_EQ(node->stats.visits, 1u);
  EXPECT_FLOAT_EQ(node->stats.Q(), 0.5f);
}

TEST(Lc5GraphTest, BackupCommitsNodeAndOptionalEdgeSums) {
  Graph graph;
  NodeKey key{456};
  Move move = M(kFileA, kFileA);
  graph.InsertNode(key, {.moves = {move}, .priors = {1.0f}});
  auto leaf_result = graph.BackupLeaf(key, {0.25f, 0.5f, 3.0f});
  EXPECT_TRUE(leaf_result);
  auto node = graph.SnapshotNode(key);
  ASSERT_TRUE(node);
  EXPECT_EQ(node->stats.visits, 2u);
  EXPECT_FLOAT_EQ(node->stats.Q(), 0.125f);
  EXPECT_FLOAT_EQ(node->stats.D(), 0.25f);
  EXPECT_FLOAT_EQ(node->stats.M(), 1.5f);
  EXPECT_EQ(TriedAt(*node, 0).stats.visits, 0u);
  ASSERT_EQ(graph.SelectAndReserveEdge(key, TestParams(), false).status,
            SelectResult::kEdgeSelected);
  auto edge_result = graph.BackupThroughEdge(key, move, {-0.5f, 0.25f, 4.0f});
  EXPECT_FLOAT_EQ(edge_result.value.q, 0.5f);
  EXPECT_FLOAT_EQ(edge_result.value.d, 0.25f);
  EXPECT_FLOAT_EQ(edge_result.value.m, 5.0f);
  node = graph.SnapshotNode(key);
  ASSERT_TRUE(node);
  EXPECT_EQ(node->stats.visits, 3u);
  EXPECT_FLOAT_EQ(node->stats.Q(), -0.25f / 3);
  EXPECT_FLOAT_EQ(node->stats.D(), 0.25f);
  EXPECT_FLOAT_EQ(node->stats.M(), 7.0f / 3);
  EXPECT_EQ(TriedAt(*node, 0).stats.visits, 1u);
  EXPECT_EQ(TriedAt(*node, 0).in_flight, 0u);
  EXPECT_FLOAT_EQ(TriedAt(*node, 0).stats.Q(), -0.5f);
  EXPECT_FLOAT_EQ(TriedAt(*node, 0).stats.D(), 0.25f);
  EXPECT_FLOAT_EQ(TriedAt(*node, 0).stats.M(), 4.0f);
}

TEST(Lc5GraphTest, BackupRejectsMissingNodes) {
  Graph graph;
  NodeKey key{456};
  auto result = graph.BackupLeaf(key, {0.25f, 0.5f, 3.0f});
  EXPECT_FALSE(result);
  EXPECT_FALSE(graph.SnapshotNode(key));
}

TEST(Lc5GraphTest, ReservationsAreExactAndCancellationDoesNotCommit) {
  Graph graph;
  NodeKey key{456};
  Move first = M(kFileA, kFileA);
  Move second = M(kFileB, kFileB);
  NodeEval eval{.moves = {first, second}, .priors = {0.5f, 0.5f}};
  graph.InsertNode(key, eval);
  auto params = TestParams();
  auto selection1 = graph.SelectAndReserveEdge(key, params, false);
  auto selection2 = graph.SelectAndReserveEdge(key, params, false);
  EXPECT_EQ(selection1.move, first);
  EXPECT_EQ(selection2.move, second);
  graph.ReleaseEdge(key, first);
  graph.BackupThroughEdge(key, second, {{0.4f, 0.2f, 2.0f}});
  auto node = graph.SnapshotNode(key);
  ASSERT_TRUE(node);
  EXPECT_EQ(TriedAt(*node, 0).stats.visits, 0u);
  EXPECT_EQ(TriedAt(*node, 0).in_flight, 0u);
  EXPECT_EQ(TriedAt(*node, 1).stats.visits, 1u);
  EXPECT_FLOAT_EQ(TriedAt(*node, 1).stats.Q(), 0.4f);
}

// Priors in descending order, with moves out of encoding order.
NodeEval FourEdges() {
  return {.moves = {M(kFileD, kFileD), M(kFileA, kFileA), M(kFileC, kFileC),
                    M(kFileB, kFileB)},
          .priors = {0.4f, 0.3f, 0.2f, 0.1f}};
}

TEST(Lc5GraphTest, TriedPrefixGrowsInPriorOrder) {
  Graph graph;
  const NodeKey key{456};
  const auto eval = FourEdges();
  graph.InsertNode(key, eval);
  // Untried edges score above every tried one, so each is tried in turn.
  auto params = TestParams();
  params.fpu_value = 1.0f;
  for (uint32_t i = 0; i < 4; ++i) {
    EXPECT_EQ(graph.SnapshotNode(key)->tried().size(), i);
    const auto selection = graph.SelectAndReserveEdge(key, params, false);
    EXPECT_EQ(selection.move, eval.moves[i]);
    EXPECT_EQ(graph.SnapshotNode(key)->tried().size(), i + 1);
    graph.BackupThroughEdge(key, selection.move, {});
    graph.BackupLeaf(key, {});
    EXPECT_EQ(graph.SnapshotNode(key)->tried().size(), i + 1);
  }
  EXPECT_EQ(graph.SelectAndReserveEdge(key, params, false).move, eval.moves[0]);
  EXPECT_EQ(graph.SnapshotNode(key)->tried().size(), 4u);
}

TEST(Lc5GraphTest, CancelledTriedEdgeIsStillSelectable) {
  Graph graph;
  const NodeKey key{456};
  const auto eval = FourEdges();
  graph.InsertNode(key, eval);
  auto params = TestParams();
  params.fpu_value = 1.0f;
  EXPECT_EQ(graph.SelectAndReserveEdge(key, params, false).move, eval.moves[0]);
  EXPECT_EQ(graph.SelectAndReserveEdge(key, params, false).move, eval.moves[1]);
  graph.ReleaseEdge(key, eval.moves[0]);
  EXPECT_EQ(graph.SnapshotNode(key)->tried().size(), 2u);
  EXPECT_EQ(graph.SelectAndReserveEdge(key, params, false).move, eval.moves[0]);
  const auto node = graph.SnapshotNode(key);
  EXPECT_EQ(node->tried().size(), 2u);
  EXPECT_EQ(TriedAt(*node, 0).in_flight, 1u);
}

TEST(Lc5GraphTest, FirstUntriedEdgeCompetesWithTriedOnes) {
  for (const float q : {0.5f, -0.5f}) {
    SCOPED_TRACE(q);
    Graph graph;
    const NodeKey key{456};
    const NodeEval eval{
        .moves = {M(kFileA, kFileA), M(kFileB, kFileB), M(kFileC, kFileC)},
        .priors = {0.5f, 0.3f, 0.2f}};
    graph.InsertNode(key, eval);
    const auto params = TestParams();
    ASSERT_EQ(graph.SelectAndReserveEdge(key, params, false).move,
              eval.moves[0]);
    graph.BackupThroughEdge(key, eval.moves[0], {q, 0.0f, 0.0f});
    // The tried edge scores q + 0.25 and the first untried one 0.3.
    const bool tried_wins = q > 0.05f;
    EXPECT_EQ(graph.SelectAndReserveEdge(key, params, false).move,
              eval.moves[tried_wins ? 0 : 1]);
    EXPECT_EQ(graph.SnapshotNode(key)->tried().size(), tried_wins ? 1u : 2u);
  }
}

TEST(Lc5GraphTest, ReselectionMovesOnlyTheWaitersReservation) {
  Graph graph;
  const NodeEval eval{
      .moves = {M(kFileA, kFileA), M(kFileB, kFileB), M(kFileC, kFileC)},
      .priors = {0.8f, 0.1f, 0.1f}};
  const Move a = eval.moves[0];
  const Move b = eval.moves[1];
  const auto params = TestParams();

  // Good child: owner backs up 0.9 on A, and the waiter keeps edge A (N = 1,
  // A scores 0.9 + 0.8 / 2 = 1.3 against B's 0.1).
  const NodeKey good{456};
  graph.InsertNode(good, eval);
  ASSERT_EQ(graph.SelectAndReserveEdge(good, params, false).move, a);
  ASSERT_EQ(graph.SelectAndReserveEdge(good, params, false).move, a);
  graph.BackupThroughEdge(good, a, {.value = {.q = 0.9f}});
  EXPECT_EQ(graph.ReselectAndReserveEdge(good, a, params), a);
  auto node = graph.SnapshotNode(good);
  EXPECT_EQ(node->tried().size(), 1u);
  EXPECT_EQ(TriedAt(*node, 0).stats.visits, 1u);
  EXPECT_EQ(TriedAt(*node, 0).in_flight, 1u);

  // Bad child: owner backs up -0.9 on A, and the waiter moves to edge B (N = 1,
  // A scores -0.9 + 0.8 / 2 = -0.5 against B's 0.1).
  const NodeKey bad{457};
  graph.InsertNode(bad, eval);
  ASSERT_EQ(graph.SelectAndReserveEdge(bad, params, false).move, a);
  ASSERT_EQ(graph.SelectAndReserveEdge(bad, params, false).move, a);
  graph.BackupThroughEdge(bad, a, {.value = {.q = -0.9f}});
  EXPECT_EQ(graph.ReselectAndReserveEdge(bad, a, params), b);
  node = graph.SnapshotNode(bad);
  EXPECT_EQ(node->tried().size(), 2u);
  EXPECT_EQ(TriedAt(*node, 0).stats.visits, 1u);
  EXPECT_EQ(TriedAt(*node, 0).in_flight, 0u);
  EXPECT_EQ(TriedAt(*node, 1).stats.visits, 0u);
  EXPECT_EQ(TriedAt(*node, 1).in_flight, 1u);
}

TEST(Lc5GraphTest, IncomingParentsKeepIndependentEdgeStatistics) {
  Graph graph;
  Move move = M(kFileC, kFileC);
  NodeEval eval{.moves = {move}, .priors = {1.0f}};
  graph.InsertNode(NodeKey{1}, eval);
  graph.InsertNode(NodeKey{2}, eval);
  auto params = TestParams();
  graph.SelectAndReserveEdge(NodeKey{1}, params, false);
  graph.BackupThroughEdge(NodeKey{1}, move, {});
  EXPECT_EQ(TriedAt(*graph.SnapshotNode(NodeKey{1}), 0).stats.visits, 1u);
  EXPECT_EQ(TriedAt(*graph.SnapshotNode(NodeKey{2}), 0).stats.visits, 0u);
}

TEST(Lc5GraphTest, EraseDrawByRuleNodeDropsOnlyRuleDrawStubs) {
  Graph graph;
  for (const auto [hash, kind] :
       {std::pair{1u, TerminalKind::kNonTerminal},
        std::pair{2u, TerminalKind::kCheckmate},
        std::pair{3u, TerminalKind::kStalemate},
        std::pair{4u, TerminalKind::kRule50},
        std::pair{5u, TerminalKind::kRepetition},
        std::pair{6u, TerminalKind::kInsufficientMaterial}}) {
    const NodeEval eval =
        kind == TerminalKind::kNonTerminal
            ? NodeEval{.moves = {M(kFileA, kFileA)}, .priors = {1.0f}}
            : NodeEval{.terminal = kind,
                       .leaf = TerminalValue(kind),
                       .moves = {},
                       .priors = {}};
    ASSERT_TRUE(graph.InsertNode(NodeKey{hash}, eval));
  }
  EXPECT_FALSE(graph.EraseDrawByRuleNode(NodeKey{99}));
  EXPECT_FALSE(graph.EraseDrawByRuleNode(NodeKey{1}));
  EXPECT_FALSE(graph.EraseDrawByRuleNode(NodeKey{2}));
  EXPECT_FALSE(graph.EraseDrawByRuleNode(NodeKey{3}));
  EXPECT_TRUE(graph.EraseDrawByRuleNode(NodeKey{4}));
  EXPECT_TRUE(graph.EraseDrawByRuleNode(NodeKey{5}));
  EXPECT_TRUE(graph.EraseDrawByRuleNode(NodeKey{6}));
  EXPECT_EQ(graph.Size(), 3u);
}

TEST(Lc5GraphTest, WaveClockUpdatesOnTouchAndSelect) {
  Graph graph;
  const auto params = TestParams();
  const Move move = M(kFileA, kFileA);
  const NodeKey normal{10}, terminal{20}, proven_parent{30}, proven_child{31};

  ASSERT_TRUE(graph.InsertNode(normal, {.moves = {move}, .priors = {1.0f}},
                               /*wave_clock=*/3));
  EXPECT_EQ(graph.SnapshotNode(normal)->wave_clock, 3u);

  graph.TouchNode(normal, 3);
  EXPECT_EQ(graph.SnapshotNode(normal)->wave_clock, 3u);
  graph.TouchNode(normal, 5);
  EXPECT_EQ(graph.SnapshotNode(normal)->wave_clock, 5u);

  ASSERT_TRUE(graph.InsertNode(terminal,
                               {.terminal = TerminalKind::kCheckmate,
                                .leaf = TerminalValue(TerminalKind::kCheckmate),
                                .moves = {},
                                .priors = {}},
                               /*wave_clock=*/1));
  const auto term_sel =
      graph.SelectAndReserveEdge(terminal, params, false, /*wave_clock=*/6);
  EXPECT_EQ(term_sel.status, SelectResult::kNodeTerminal);
  EXPECT_EQ(graph.SnapshotNode(terminal)->wave_clock, 6u);

  ASSERT_TRUE(graph.InsertNode(
      proven_parent, {.moves = {move}, .priors = {1.0f}}, /*wave_clock=*/2));
  ASSERT_TRUE(graph.InsertNode(proven_child,
                               {.terminal = TerminalKind::kCheckmate,
                                .leaf = TerminalValue(TerminalKind::kCheckmate),
                                .moves = {},
                                .priors = {}},
                               /*wave_clock=*/2));
  ASSERT_EQ(
      graph.SelectAndReserveEdge(proven_parent, params, false, /*wave_clock=*/2)
          .status,
      SelectResult::kEdgeSelected);
  const auto from_child = graph.BackupLeaf(
      proven_child, TestPolicy::MakeLeafBackup(
                        TerminalValue(TerminalKind::kCheckmate), true));
  ASSERT_TRUE(from_child);
  graph.BackupThroughEdge(proven_parent, move, *from_child);
  auto sticky_params = params;
  sticky_params.sticky_endgames = true;
  const auto proven_sel = graph.SelectAndReserveEdge(
      proven_parent, sticky_params, /*stop_at_proven=*/true, /*wave_clock=*/7);
  EXPECT_EQ(proven_sel.status, SelectResult::kNodeProven);
  EXPECT_EQ(graph.SnapshotNode(proven_parent)->wave_clock, 7u);
}

TEST(Lc5GraphTest, EvictNodesSkipsReservedNodes) {
  Graph graph;
  const auto params = TestParams();
  const NodeKey reserved{2}, idle{4};
  for (const NodeKey key : {reserved, idle}) {
    graph.InsertNode(key, {.moves = {M(kFileA, kFileA)}, .priors = {1.0f}});
  }
  ASSERT_TRUE(graph.BackupLeaf(
      idle,
      TestPolicy::MakeLeafBackup({.q = 0.0f, .d = 1.0f, .m = 0.0f}, false)));
  ASSERT_EQ(graph.SelectAndReserveEdge(reserved, params, false).status,
            SelectResult::kEdgeSelected);
  EXPECT_EQ(graph.SnapshotNode(reserved)->in_flight, 1u);
  EXPECT_EQ(graph.EvictNodes(10, 1.0, /*current_wave=*/0,
                             kWildcardReachabilityFp, /*keep=*/NodeKey{999}),
            1u);
  EXPECT_FALSE(graph.ContainsNode(idle));
  EXPECT_TRUE(graph.ContainsNode(reserved));
  EXPECT_EQ(graph.Size(), 1u);
}

TEST(Lc5GraphTest, EvictNodesErasesInPlaceAndProtectsKeep) {
  Graph graph;
  const NodeEval eval{.moves = {M(kFileA, kFileA)}, .priors = {1.0f}};
  const NodeKey keep{1}, one_visit{2}, multi_visit{3};
  ASSERT_TRUE(graph.InsertNode(keep, eval));
  ASSERT_TRUE(graph.InsertNode(one_visit, eval));
  ASSERT_TRUE(graph.InsertNode(multi_visit, eval));
  ASSERT_TRUE(graph.BackupLeaf(
      multi_visit,
      TestPolicy::MakeLeafBackup({.q = 0.0f, .d = 1.0f, .m = 0.0f}, false)));

  EXPECT_EQ(graph.EvictNodes(10, 1.0, 0, kWildcardReachabilityFp, keep), 2u);
  EXPECT_FALSE(graph.ContainsNode(one_visit));
  EXPECT_FALSE(graph.ContainsNode(multi_visit));
  EXPECT_TRUE(graph.ContainsNode(keep));
  EXPECT_EQ(graph.Size(), 1u);
}

TEST(Lc5GraphTest, ReachabilityFingerprintZeroFalseNegativesAndPrecision) {
  auto fp_of = [](std::string_view fen) {
    return MakeReachabilityFingerprint(Position::FromFen(fen).GetBoard());
  };

  // Zero false negatives across all legal moves (normal, castling, en passant,
  // promotions/underpromotions, captures, pawnless, Black-to-move, Chess960).
  const std::vector<std::string_view> fens = {
      ChessBoard::kStartposFen,
      "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
      "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1",
      "4k3/P7/8/3pP3/8/8/7p/4K3 w - d6 0 1",
      "1n2k3/P7/8/8/8/8/7p/4K1N1 w - - 0 1",
      "1n2k3/P7/8/8/8/8/7p/4K1N1 b - - 0 1",
      "4k3/8/8/8/8/8/8/R3KB1R w KQ - 0 1",
      "4k3/8/8/4r3/8/8/8/3QKB2 b - - 0 1",
  };
  for (const std::string_view fen : fens) {
    SCOPED_TRACE(fen);
    const Position pos = Position::FromFen(fen);
    const uint64_t root_fp = MakeReachabilityFingerprint(pos.GetBoard());
    ASSERT_NE(root_fp, kWildcardReachabilityFp);
    EXPECT_TRUE(MayReach(root_fp, root_fp));
    for (const Move move : pos.GetBoard().GenerateLegalMoves()) {
      const Position child(pos, move);
      const uint64_t child_fp = MakeReachabilityFingerprint(child.GetBoard());
      EXPECT_TRUE(MayReach(root_fp, child_fp)) << move.ToString(true);
      // 2-ply soundness check (verifies mirrored Black->White round-trip).
      for (const Move reply : child.GetBoard().GenerateLegalMoves()) {
        const Position grand(child, reply);
        EXPECT_TRUE(
            MayReach(root_fp, MakeReachabilityFingerprint(grand.GetBoard())));
      }
    }
  }

  // Cross-mode soundness: pawn-having root can reach pawnless promoted child;
  // pawnless root cannot reach pawn-having node.
  const uint64_t pawn_fp = fp_of("4k3/P7/8/8/8/8/8/4K3 w - - 0 1");
  const uint64_t promo_q = fp_of("Q3k3/8/8/8/8/8/8/4K3 b - - 0 1");
  const uint64_t promo_b = fp_of("B3k3/8/8/8/8/8/8/4K3 b - - 0 1");
  EXPECT_TRUE(MayReach(pawn_fp, promo_q));
  EXPECT_TRUE(MayReach(pawn_fp, promo_b));
  EXPECT_FALSE(MayReach(promo_q, pawn_fp));

  // Precision checks:
  // 1. Opening home-rank pawns (`1. e4` vs `1. d4`, and `1. e4...2. d4` vs
  // `c4`).
  const uint64_t e4 =
      fp_of("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1");
  const uint64_t d4 =
      fp_of("rnbqkbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBQKBNR b KQkq - 0 1");
  const uint64_t e4_d4 =
      fp_of("rnbqkbnr/pppp1ppp/8/4p3/3PP3/8/PPP2PPP/RNBQKBNR b KQkq - 0 2");
  const uint64_t c4 =
      fp_of("rnbqkbnr/pppppppp/8/8/2P5/8/PP1PPPPP/RNBQKBNR b KQkq - 0 1");
  EXPECT_FALSE(MayReach(e4, d4));
  EXPECT_FALSE(MayReach(d4, e4));
  EXPECT_FALSE(MayReach(e4_d4, c4));

  // 2. Late-game rank-3..6 pawn push tie-breaker (`e4-e5` vs `a4-a5`).
  const uint64_t e5_push = fp_of("4k3/8/8/4P3/P7/8/8/4K3 b - - 0 1");
  const uint64_t a5_push = fp_of("4k3/8/8/P7/4P3/8/8/4K3 b - - 0 1");
  EXPECT_FALSE(MayReach(e5_push, a5_push));

  // 3. Cross-move major-vs-minor trade separation (`w_majors`).
  const uint64_t lost_q_and_pushed =
      fp_of("4k3/8/8/8/P7/8/1PPPPPPP/RNB1KBNR b KQ - 0 1");
  const uint64_t lost_n = fp_of("4k3/8/8/8/8/8/PPPPPPPP/R1BQKBNR b KQ - 0 1");
  EXPECT_FALSE(MayReach(lost_q_and_pushed, lost_n));

  // 4. Pawnless unary piece-type separation (light vs dark bishop, B vs N).
  const uint64_t pl_bl = fp_of("4k3/8/8/8/8/8/8/3RKB2 w - - 0 1");
  const uint64_t pl_bd = fp_of("4k3/8/8/8/8/8/8/2B1KR2 w - - 0 1");
  const uint64_t pl_n = fp_of("4k3/8/8/8/8/8/8/3RKN2 w - - 0 1");
  EXPECT_FALSE(MayReach(pl_bl, pl_bd));
  EXPECT_FALSE(MayReach(pl_bl, pl_n));
  EXPECT_TRUE(MayReach(pl_bl, fp_of("4k3/8/8/8/8/8/8/4KB2 w - - 0 1")));

  // 5. Castling rights loss.
  const uint64_t no_castle = fp_of("4k3/8/8/8/8/8/8/R3K2R w - - 0 1");
  const uint64_t has_castle = fp_of("4k3/8/8/8/8/8/8/R3K2R w KQ - 0 1");
  EXPECT_FALSE(MayReach(no_castle, has_castle));
  EXPECT_TRUE(MayReach(has_castle, no_castle));

  // 6. Custom FEN exceeding 8 pawns returns wildcard (conservatively
  // reachable).
  const uint64_t custom_9p = fp_of("4k3/8/8/8/8/P7/PPPPPPPP/4K3 w - - 0 1");
  EXPECT_EQ(custom_9p, kWildcardReachabilityFp);
  EXPECT_TRUE(MayReach(e4, custom_9p));
  EXPECT_TRUE(MayReach(custom_9p, e4));
}

TEST(Lc5GraphTest,
     EvictNodesPrioritizesUnreachableThenLeavesThenDecayedVisits) {
  Graph graph;
  const NodeEval eval{.moves = {M(kFileA, kFileA)}, .priors = {1.0f}};
  const auto leaf_backup =
      TestPolicy::MakeLeafBackup({.q = 0.0f, .d = 1.0f, .m = 0.0f}, false);
  const uint64_t fp_e4 = MakeReachabilityFingerprint(
      Position::FromFen(
          "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1")
          .GetBoard());
  const uint64_t fp_d4 = MakeReachabilityFingerprint(
      Position::FromFen(
          "rnbqkbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBQKBNR b KQkq - 0 1")
          .GetBoard());

  constexpr uint64_t kPerGroup = 1024;
  // Group 0: unreachable (`fp_d4`), high visits (10), current wave -> first.
  // Group 1: reachable (`fp_e4`), 1-visit unexpanded leaf, current wave ->
  // second. Group 2: reachable (`fp_e4`), old wave (4) with 16 visits (decayed
  // = 0) -> third. Group 3: reachable (`fp_e4`), current wave (10), 16 visits
  // -> survives longest.
  for (uint64_t i = 0; i < kPerGroup; ++i) {
    ASSERT_TRUE(graph.InsertNode(NodeKey{i}, eval, /*wave_clock=*/10, fp_d4));
    for (int v = 1; v < 10; ++v) graph.BackupLeaf(NodeKey{i}, leaf_backup);

    ASSERT_TRUE(graph.InsertNode(NodeKey{kPerGroup + i}, eval,
                                 /*wave_clock=*/10, fp_e4));

    ASSERT_TRUE(graph.InsertNode(NodeKey{2 * kPerGroup + i}, eval,
                                 /*wave_clock=*/4, fp_e4));
    for (int v = 1; v < 16; ++v) {
      graph.BackupLeaf(NodeKey{2 * kPerGroup + i}, leaf_backup);
    }

    ASSERT_TRUE(graph.InsertNode(NodeKey{3 * kPerGroup + i}, eval,
                                 /*wave_clock=*/10, fp_e4));
    for (int v = 1; v < 16; ++v) {
      graph.BackupLeaf(NodeKey{3 * kPerGroup + i}, leaf_backup);
    }
  }

  const auto count_remaining = [&](uint64_t start) {
    size_t n = 0;
    for (uint64_t i = 0; i < kPerGroup; ++i) {
      if (graph.ContainsNode(NodeKey{start + i})) ++n;
    }
    return n;
  };

  // Evicting half the graph wipes unreachable & 1-visit leaves first, then
  // old-wave decayed nodes, while keeping current-wave high-visit nodes intact.
  const size_t erased_count =
      graph.EvictNodes(2 * kPerGroup, 0.5, /*current_wave=*/10, fp_e4,
                       /*keep=*/NodeKey{9999999});
  EXPECT_GT(erased_count, 0u);
  EXPECT_LT(count_remaining(0), count_remaining(2 * kPerGroup));
  EXPECT_LT(count_remaining(kPerGroup), count_remaining(2 * kPerGroup));
  EXPECT_LT(count_remaining(2 * kPerGroup), count_remaining(3 * kPerGroup));
}

TEST(Lc5GraphTest, EvictUnreachableNodesSweepsAndRespectsStopFlag) {
  Graph graph;
  const NodeEval eval{.moves = {M(kFileA, kFileA)}, .priors = {1.0f}};
  const uint64_t fp_start = MakeReachabilityFingerprint(
      Position::FromFen(ChessBoard::kStartposFen).GetBoard());
  const uint64_t fp_e4 = MakeReachabilityFingerprint(
      Position::FromFen(
          "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1")
          .GetBoard());
  constexpr size_t kDead = 100;
  for (uint64_t i = 0; i < kDead; ++i) {
    ASSERT_TRUE(graph.InsertNode(NodeKey{i}, eval, /*wave_clock=*/0, fp_start));
  }
  const NodeKey live{9999};
  ASSERT_TRUE(graph.InsertNode(live, eval, /*wave_clock=*/1, fp_e4));

  std::atomic<bool> is_stopping{true};
  EXPECT_EQ(graph.EvictUnreachableNodes(kDead + 10, fp_e4, live, is_stopping),
            0u);
  EXPECT_EQ(graph.Size(), kDead + 1);

  is_stopping.store(false);
  EXPECT_EQ(graph.EvictUnreachableNodes(kDead + 10, fp_e4, live, is_stopping),
            kDead);
  EXPECT_EQ(graph.Size(), 1u);
  EXPECT_TRUE(graph.ContainsNode(live));
}

TEST(Lc5GraphTest, EvictNodesDrainsEntireGraphAcrossBatches) {
  Graph graph;
  const NodeEval eval{.moves = {M(kFileA, kFileA)}, .priors = {1.0f}};
  const auto leaf_backup =
      TestPolicy::MakeLeafBackup({.q = 0.0f, .d = 1.0f, .m = 0.0f}, false);
  constexpr size_t kTotal = 5000;
  for (uint64_t i = 0; i < kTotal; ++i) {
    ASSERT_TRUE(graph.InsertNode(NodeKey{i}, eval));
    ASSERT_TRUE(graph.BackupLeaf(NodeKey{i}, leaf_backup));
  }
  const NodeKey kNoKeep{std::numeric_limits<uint64_t>::max()};
  size_t erased_count = 0;
  while (graph.Size() > 0) {
    const size_t batch_erased_count =
        graph.EvictNodes(512, 1.0, 0, kWildcardReachabilityFp, kNoKeep);
    ASSERT_GT(batch_erased_count, 0u);
    erased_count += batch_erased_count;
  }
  EXPECT_EQ(erased_count, kTotal);
}

TEST(Lc5GraphTest, NonPrefixEdgeReservationExpandsTriedCleanly) {
  struct NonPrefixPolicy : PuctPolicy<NonPrefixPolicy> {
    static size_t PickEdgeToVisit(const Node<NonPrefixPolicy>& /*node*/,
                                  const Params& /*params*/,
                                  uint64_t /*remaining_playouts*/) {
      return 2;
    }
    static BackupValue BackupThroughEdge(Node<NonPrefixPolicy>& node,
                                         TriedEdge<NonPrefixPolicy>& edge,
                                         const BackupValue& backup) {
      node.stats.Add(backup.value);
      edge.stats.Add(backup.value);
      return {backup.value.Parent(), node.stats.bounds.Parent()};
    }
  };
  GameGraph<NonPrefixPolicy> graph;
  const NodeKey key{42};
  const Move m0 = M(kFileA, kFileA);
  const Move m1 = M(kFileB, kFileB);
  const Move m2 = M(kFileC, kFileC);
  ASSERT_TRUE(graph.InsertNode(
      key, {.moves = {m0, m1, m2}, .priors = {0.5f, 0.3f, 0.2f}}));
  const auto sel =
      graph.SelectAndReserveEdge(key, TestParams(), /*stop_at_proven=*/false);
  ASSERT_EQ(sel.status,
            GameGraph<NonPrefixPolicy>::SelectResult::kEdgeSelected);
  EXPECT_EQ(sel.move, m2);
  auto snapshot = graph.SnapshotNode(key);
  ASSERT_TRUE(snapshot);
  ASSERT_EQ(snapshot->tried().size(), 3u);
  EXPECT_EQ(snapshot->tried()[0].in_flight, 0u);
  EXPECT_EQ(snapshot->tried()[1].in_flight, 0u);
  EXPECT_EQ(snapshot->tried()[2].in_flight, 1u);
  EXPECT_EQ(snapshot->in_flight, 1u);
  graph.BackupThroughEdge(key, m2, {.value = {.q = 0.5f}});
  snapshot = graph.SnapshotNode(key);
  ASSERT_TRUE(snapshot);
  EXPECT_EQ(snapshot->in_flight, 0u);
  EXPECT_EQ(snapshot->tried()[2].in_flight, 0u);
  EXPECT_EQ(snapshot->tried()[2].stats.visits, 1u);
}

}  // namespace
}  // namespace lczero::lc5

int main(int argc, char** argv) {
  lczero::InitializeMagicBitboards();
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}

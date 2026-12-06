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
  static constexpr bool kNeedsChildValueOnRevert = false;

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

  static void RevertThroughEdge(
      Node<TestPolicy>& node, TriedEdge<TestPolicy>& edge, uint32_t count,
      const VisitValue& removed_mean,
      std::optional<VisitValue> /*updated_child_value*/) {
    node.stats.Revert(removed_mean, count);
    edge.stats.Revert(removed_mean, count);
  }
};

using Graph = GameGraph<TestPolicy>;
static_assert(sizeof(Node<TestPolicy>) == 64);

// The statistics of edge `i`; an untried edge has none, so it reads as empty.
const TriedEdge<TestPolicy>& TriedAt(const Node<TestPolicy>& node, size_t i) {
  static const TriedEdge<TestPolicy> kUntried;
  return i < node.tried.size() ? node.tried[i] : kUntried;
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
  ASSERT_EQ(node->edges.size(), 1u);
  EXPECT_EQ(node->edges[0].move, move);
  EXPECT_FLOAT_EQ(node->edges[0].prior, 1.0f);
  EXPECT_EQ(TriedAt(*node, 0).stats.visits, 1u);
  EXPECT_EQ(TriedAt(*node, 0).in_flight, 1u);
  EXPECT_FLOAT_EQ(TriedAt(*node, 0).stats.Q(), 0.25f);
  EXPECT_EQ(node->stats.visits, 2u);
  graph.ReleaseEdge(key, move);

  ASSERT_TRUE(graph.EraseNode(key, graph.SnapshotNode(key)->version));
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
  ASSERT_EQ(full->edges.size(), 1u);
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
  EXPECT_EQ(graph.SnapshotNode(parent)->tried[0].in_flight, 0u);
}

TEST(Lc5GraphTest, RecreatedNodeGetsNewVersion) {
  Graph graph;
  const NodeKey key{123};
  const NodeEval eval{.moves = {M(kFileA, kFileA)}, .priors = {1.0f}};
  graph.InsertNode(key, eval);
  const uint32_t first_version = graph.SnapshotNode(key)->version;
  ASSERT_TRUE(graph.EraseNode(key, first_version));
  EXPECT_FALSE(graph.SnapshotNode(key));

  graph.InsertNode(key, eval);
  EXPECT_GT(graph.SnapshotNode(key)->version, first_version);
  const auto selected = graph.SelectAndReserveEdge(key, TestParams(), false);
  EXPECT_EQ(selected.status, SelectResult::kEdgeSelected);
  EXPECT_EQ(TriedAt(*graph.SnapshotNode(key), 0).in_flight, 1u);
}

TEST(Lc5GraphTest, SizeCountsEvalInsertionAndSuccessfulErasure) {
  Graph graph;
  NodeKey key{123};
  NodeEval eval{.moves = {M(kFileA, kFileA)}, .priors = {1.0f}};
  EXPECT_TRUE(graph.InsertNode(key, eval));
  EXPECT_EQ(graph.Size(), 1u);
  EXPECT_FALSE(graph.InsertNode(key, eval));
  EXPECT_EQ(graph.Size(), 1u);
  EXPECT_FALSE(graph.EraseNode(NodeKey{456}, 0));
  EXPECT_EQ(graph.Size(), 1u);
  const uint32_t version = graph.SnapshotNode(key)->version;
  EXPECT_TRUE(graph.EraseNode(key, version));
  EXPECT_EQ(graph.Size(), 0u);
  EXPECT_FALSE(graph.EraseNode(key, version));
  EXPECT_EQ(graph.Size(), 0u);
  EXPECT_TRUE(graph.InsertNode(key, eval));
  EXPECT_EQ(graph.Size(), 1u);
  EXPECT_TRUE(graph.InsertNode(NodeKey{456}, eval));
  EXPECT_EQ(graph.Size(), 2u);
  EXPECT_TRUE(
      graph.EraseNode(NodeKey{456}, graph.SnapshotNode(NodeKey{456})->version));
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
  const auto after_clear = graph.EvictNodes(64, 1.0, 0, NodeKey{999},
                                            /*collect_for_store=*/false);
  EXPECT_EQ(after_clear.erased_count, 0u);
  EXPECT_TRUE(after_clear.nodes_to_store.empty());
  graph.Clear();
  EXPECT_EQ(graph.Size(), 0u);
  EXPECT_TRUE(graph.InsertNode(NodeKey{0}, eval));
  EXPECT_EQ(graph.Size(), 1u);
  graph.InsertNode(NodeKey{1}, eval);
  EXPECT_EQ(graph.Size(), 2u);
  EXPECT_TRUE(
      graph.EraseNode(NodeKey{0}, graph.SnapshotNode(NodeKey{0})->version));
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
    EXPECT_EQ(graph.SnapshotNode(key)->tried.size(), i);
    const auto selection = graph.SelectAndReserveEdge(key, params, false);
    EXPECT_EQ(selection.move, eval.moves[i]);
    EXPECT_EQ(graph.SnapshotNode(key)->tried.size(), i + 1);
    graph.BackupThroughEdge(key, selection.move, {});
    graph.BackupLeaf(key, {});
    EXPECT_EQ(graph.SnapshotNode(key)->tried.size(), i + 1);
  }
  EXPECT_EQ(graph.SelectAndReserveEdge(key, params, false).move, eval.moves[0]);
  EXPECT_EQ(graph.SnapshotNode(key)->tried.size(), 4u);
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
  EXPECT_EQ(graph.SnapshotNode(key)->tried.size(), 2u);
  EXPECT_EQ(graph.SelectAndReserveEdge(key, params, false).move, eval.moves[0]);
  const auto node = graph.SnapshotNode(key);
  EXPECT_EQ(node->tried.size(), 2u);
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
    EXPECT_EQ(graph.SnapshotNode(key)->tried.size(), tried_wins ? 1u : 2u);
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
  EXPECT_EQ(node->tried.size(), 1u);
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
  EXPECT_EQ(node->tried.size(), 2u);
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

// A node with two of its three edges tried, visits and proven bounds.
Graph::Node BackedUpNode(Graph& graph, NodeKey key) {
  graph.InsertNode(
      key, {.leaf = {.q = 0.5f, .d = 0.25f, .m = 6.0f},
            .moves = {M(kFileA, kFileA), M(kFileB, kFileB), M(kFileC, kFileC)},
            .priors = {0.5f, 0.3f, 0.2f}});
  const auto params = TestParams();
  for (int i = 0; i < 2; ++i) {
    const auto selected = graph.SelectAndReserveEdge(key, params, false);
    EXPECT_EQ(selected.status, SelectResult::kEdgeSelected);
    graph.BackupThroughEdge(key, selected.move,
                            TestPolicy::MakeLeafBackup(
                                {.q = -0.75f, .d = 0.25f, .m = 3.0f}, i == 0));
  }
  return *graph.SnapshotNode(key);
}

TEST(Lc5GraphTest, RestoreKeepsStatisticsUnderANewVersion) {
  Graph graph;
  const NodeKey key{42};
  const auto original = BackedUpNode(graph, key);
  ASSERT_TRUE(graph.EraseNode(key, original.version));
  EXPECT_EQ(graph.Size(), 0u);

  auto restored = original;
  restored.in_flight = 3;
  restored.tried[0].in_flight = 3;
  EXPECT_TRUE(graph.InsertNode(key, restored));
  EXPECT_EQ(graph.Size(), 1u);
  // Duplicate restore is rejected.
  EXPECT_FALSE(graph.InsertNode(key, restored));
  EXPECT_EQ(graph.Size(), 1u);

  const auto node = graph.SnapshotNode(key);
  ASSERT_TRUE(node);
  EXPECT_GT(node->version, original.version);
  EXPECT_EQ(node->in_flight, 0u);
  EXPECT_EQ(node->stats.visits, original.stats.visits);
  EXPECT_EQ(node->stats.Q(), original.stats.Q());
  ASSERT_EQ(node->tried.size(), original.tried.size());
  EXPECT_EQ(node->tried[0].in_flight, 0u);
  EXPECT_EQ(node->tried[0].stats.visits, original.tried[0].stats.visits);
  // A stale eviction for the old version is rejected.
  EXPECT_FALSE(graph.EraseNode(key, original.version));
  EXPECT_TRUE(graph.BackupLeaf(
      key,
      TestPolicy::MakeLeafBackup({.q = 0.0f, .d = 1.0f, .m = 0.0f}, false)));
  EXPECT_EQ(graph.SnapshotNode(key)->stats.visits, original.stats.visits + 1);
}

TEST(Lc5GraphTest, EraseNodeRefusesAfterAnyChange) {
  Graph graph;
  const NodeKey key{42};
  const auto params = TestParams();
  auto node = BackedUpNode(graph, key);
  // A backup.
  graph.BackupLeaf(key, TestPolicy::MakeLeafBackup(
                            {.q = 0.0f, .d = 1.0f, .m = 0.0f}, false));
  EXPECT_FALSE(graph.EraseNode(key, node.version));
  // A reservation, which also makes the node not evictable.
  node = *graph.SnapshotNode(key);
  const auto selected = graph.SelectAndReserveEdge(key, params, false);
  EXPECT_FALSE(graph.EraseNode(key, node.version));
  node = *graph.SnapshotNode(key);
  EXPECT_FALSE(graph.EraseNode(key, node.version));
  // A cancelled reservation.
  graph.ReleaseEdge(key, selected.move);
  EXPECT_FALSE(graph.EraseNode(key, node.version));
  // Another version.
  node = *graph.SnapshotNode(key);
  EXPECT_FALSE(graph.EraseNode(key, node.version + 1));
  EXPECT_TRUE(graph.EraseNode(key, node.version));
  EXPECT_FALSE(graph.SnapshotNode(key));
  EXPECT_EQ(graph.Size(), 0u);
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

TEST(Lc5GraphTest, EpochUpdatesAndBumpsVersion) {
  Graph graph;
  const auto params = TestParams();
  const Move move = M(kFileA, kFileA);
  const NodeKey normal{10}, terminal{20}, proven_parent{30}, proven_child{31};

  ASSERT_TRUE(graph.InsertNode(normal, {.moves = {move}, .priors = {1.0f}},
                               /*epoch=*/3));
  EXPECT_EQ(graph.SnapshotNode(normal)->epoch, 3u);

  // TouchNode with same epoch does not bump version; new epoch bumps version.
  const uint32_t v0 = graph.SnapshotNode(normal)->version;
  graph.TouchNode(normal, 3);
  EXPECT_EQ(graph.SnapshotNode(normal)->version, v0);
  graph.TouchNode(normal, 5);
  EXPECT_EQ(graph.SnapshotNode(normal)->epoch, 5u);
  EXPECT_GT(graph.SnapshotNode(normal)->version, v0);
  EXPECT_FALSE(graph.EraseNode(normal, v0));

  // SelectAndReserveEdge updates epoch on terminal hit and bumps version.
  ASSERT_TRUE(graph.InsertNode(terminal,
                               {.terminal = TerminalKind::kCheckmate,
                                .leaf = TerminalValue(TerminalKind::kCheckmate),
                                .moves = {},
                                .priors = {}},
                               /*epoch=*/1));
  const uint32_t term_v = graph.SnapshotNode(terminal)->version;
  const auto term_sel =
      graph.SelectAndReserveEdge(terminal, params, false, /*epoch=*/6);
  EXPECT_EQ(term_sel.status, SelectResult::kNodeTerminal);
  EXPECT_EQ(graph.SnapshotNode(terminal)->epoch, 6u);
  EXPECT_GT(graph.SnapshotNode(terminal)->version, term_v);
  EXPECT_FALSE(graph.EraseNode(terminal, term_v));

  // SelectAndReserveEdge updates epoch on proven hit and bumps version.
  ASSERT_TRUE(graph.InsertNode(
      proven_parent, {.moves = {move}, .priors = {1.0f}}, /*epoch=*/2));
  ASSERT_TRUE(graph.InsertNode(proven_child,
                               {.terminal = TerminalKind::kCheckmate,
                                .leaf = TerminalValue(TerminalKind::kCheckmate),
                                .moves = {},
                                .priors = {}},
                               /*epoch=*/2));
  ASSERT_EQ(
      graph.SelectAndReserveEdge(proven_parent, params, false, /*epoch=*/2)
          .status,
      SelectResult::kEdgeSelected);
  const auto from_child = graph.BackupLeaf(
      proven_child,
      TestPolicy::MakeLeafBackup(TerminalValue(TerminalKind::kCheckmate),
                                 true));
  ASSERT_TRUE(from_child);
  graph.BackupThroughEdge(proven_parent, move, *from_child);
  auto sticky_params = params;
  sticky_params.sticky_endgames = true;
  const uint32_t proven_v = graph.SnapshotNode(proven_parent)->version;
  const auto proven_sel = graph.SelectAndReserveEdge(
      proven_parent, sticky_params, /*stop_at_proven=*/true, /*epoch=*/7);
  EXPECT_EQ(proven_sel.status, SelectResult::kNodeProven);
  EXPECT_EQ(graph.SnapshotNode(proven_parent)->epoch, 7u);
  EXPECT_GT(graph.SnapshotNode(proven_parent)->version, proven_v);
  EXPECT_FALSE(graph.EraseNode(proven_parent, proven_v));

  // Restore sets epoch to the provided epoch.
  auto restored = *graph.SnapshotNode(normal);
  ASSERT_TRUE(graph.EraseNode(normal, restored.version));
  ASSERT_TRUE(graph.InsertNode(normal, std::move(restored), /*epoch=*/9));
  EXPECT_EQ(graph.SnapshotNode(normal)->epoch, 9u);
}

TEST(Lc5GraphTest, EvictNodesSkipReservedNodesAndCollectMultiVisitForStore) {
  Graph graph;
  const auto params = TestParams();
  const NodeKey reserved{2}, idle{4};
  for (const NodeKey key : {reserved, idle}) {
    graph.InsertNode(key, {.moves = {M(kFileA, kFileA)}, .priors = {1.0f}});
  }
  // Give `idle` a second visit so collect_for_store collects it instead of
  // erasing in place.
  ASSERT_TRUE(graph.BackupLeaf(
      idle,
      TestPolicy::MakeLeafBackup({.q = 0.0f, .d = 1.0f, .m = 0.0f}, false)));
  ASSERT_EQ(graph.SelectAndReserveEdge(reserved, params, false).status,
            SelectResult::kEdgeSelected);
  EXPECT_EQ(graph.SnapshotNode(reserved)->in_flight, 1u);
  const auto scan = graph.EvictNodes(10, 1.0, /*current_epoch=*/0,
                                     /*keep=*/NodeKey{999},
                                     /*collect_for_store=*/true);
  EXPECT_EQ(scan.erased_count, 0u);
  ASSERT_EQ(scan.nodes_to_store.size(), 1u);
  EXPECT_EQ(scan.nodes_to_store[0].first, idle);
  const auto node = graph.SnapshotNode(idle);
  EXPECT_EQ(scan.nodes_to_store[0].second.version, node->version);
  EXPECT_EQ(scan.nodes_to_store[0].second.stats.visits, node->stats.visits);
  ASSERT_EQ(scan.nodes_to_store[0].second.edges.size(), node->edges.size());
  EXPECT_EQ(scan.nodes_to_store[0].second.edges[0].move, node->edges[0].move);
  // Multi-visit store candidates are not erased until EraseNode confirms.
  EXPECT_EQ(graph.Size(), 2u);
}

TEST(Lc5GraphTest, EvictNodesInPlaceVsStoreAndKeepExclusion) {
  Graph graph;
  const NodeEval eval{.moves = {M(kFileA, kFileA)}, .priors = {1.0f}};
  const NodeKey keep{1}, one_visit{2}, multi_visit{3};
  ASSERT_TRUE(graph.InsertNode(keep, eval));
  ASSERT_TRUE(graph.InsertNode(one_visit, eval));
  ASSERT_TRUE(graph.InsertNode(multi_visit, eval));
  ASSERT_TRUE(graph.BackupLeaf(
      multi_visit,
      TestPolicy::MakeLeafBackup({.q = 0.0f, .d = 1.0f, .m = 0.0f}, false)));

  // With collect_for_store=true: visits==1 erases in place, visits>=2 goes to
  // nodes_to_store, and `keep` is untouched.
  const auto scan = graph.EvictNodes(10, 1.0, /*current_epoch=*/0, keep,
                                     /*collect_for_store=*/true);
  EXPECT_EQ(scan.erased_count, 1u);
  EXPECT_FALSE(graph.ContainsNode(one_visit));
  ASSERT_EQ(scan.nodes_to_store.size(), 1u);
  EXPECT_EQ(scan.nodes_to_store[0].first, multi_visit);
  EXPECT_TRUE(graph.ContainsNode(multi_visit));
  EXPECT_TRUE(graph.ContainsNode(keep));
  EXPECT_EQ(graph.Size(), 2u);

  // With collect_for_store=false: multi-visit nodes also erase directly in
  // place, while `keep` remains protected.
  const auto direct = graph.EvictNodes(10, 1.0, /*current_epoch=*/0, keep,
                                       /*collect_for_store=*/false);
  EXPECT_EQ(direct.erased_count, 1u);
  EXPECT_TRUE(direct.nodes_to_store.empty());
  EXPECT_FALSE(graph.ContainsNode(multi_visit));
  EXPECT_TRUE(graph.ContainsNode(keep));
  EXPECT_EQ(graph.Size(), 1u);
}

TEST(Lc5GraphTest, EvictNodesRanksOldestEpochFirstThenFewestVisits) {
  // Verify GameGraph::EvictNodes prefers older epochs over newer ones and
  // fewer visits over more visits through the public interface alone.
  Graph graph;
  const NodeEval eval{.moves = {M(kFileA, kFileA)}, .priors = {1.0f}};
  const auto leaf_backup =
      TestPolicy::MakeLeafBackup({.q = 0.0f, .d = 1.0f, .m = 0.0f}, false);
  constexpr uint64_t kPerGroup = 2048;
  // Group 0: old epoch (4), high visits (10) -> should evict first.
  // Group 1: current epoch (10), low visits (2) -> should evict second.
  // Group 2: current epoch (10), high visits (10) -> should stay longest.
  for (uint64_t i = 0; i < kPerGroup; ++i) {
    ASSERT_TRUE(graph.InsertNode(NodeKey{i}, eval, /*epoch=*/4));
    for (int v = 1; v < 10; ++v) graph.BackupLeaf(NodeKey{i}, leaf_backup);

    ASSERT_TRUE(graph.InsertNode(NodeKey{kPerGroup + i}, eval, /*epoch=*/10));
    graph.BackupLeaf(NodeKey{kPerGroup + i}, leaf_backup);

    ASSERT_TRUE(
        graph.InsertNode(NodeKey{2 * kPerGroup + i}, eval, /*epoch=*/10));
    for (int v = 1; v < 10; ++v) {
      graph.BackupLeaf(NodeKey{2 * kPerGroup + i}, leaf_backup);
    }
  }

  const auto count_remaining = [&](uint64_t start) {
    size_t n = 0;
    for (uint64_t i = 0; i < kPerGroup; ++i) {
      if (graph.ContainsNode(NodeKey{start + i})) ++n;
    }
    return n;
  };

  // Evict ~1/3 of the graph: old-epoch nodes should be evicted far more than
  // current-epoch nodes, and low-visit nodes more than high-visit nodes.
  const auto scan =
      graph.EvictNodes(kPerGroup, 1.0 / 3.0, /*current_epoch=*/10,
                       /*keep=*/NodeKey{9999999}, /*collect_for_store=*/false);
  EXPECT_GT(scan.erased_count, 0u);
  const size_t old_rem = count_remaining(0);
  const size_t low_rem = count_remaining(kPerGroup);
  const size_t high_rem = count_remaining(2 * kPerGroup);
  EXPECT_LT(old_rem, low_rem);
  EXPECT_LT(low_rem, high_rem);
}

TEST(Lc5GraphTest, EvictStaleNodes) {
  // Global min_age sweep erases only nodes with age >= min_age (including
  // uint16_t epoch wrap-around).
  Graph graph;
  const NodeEval eval{.moves = {M(kFileA, kFileA)}, .priors = {1.0f}};
  const NodeKey stale{1}, recent{2}, current{3};
  ASSERT_TRUE(graph.InsertNode(stale, eval, /*epoch=*/5));
  ASSERT_TRUE(graph.InsertNode(recent, eval, /*epoch=*/9));
  ASSERT_TRUE(graph.InsertNode(current, eval, /*epoch=*/10));
  const auto stale_scan =
      graph.EvictStaleNodes(10, /*current_epoch=*/10, /*min_age=*/2,
                            /*keep=*/NodeKey{999999},
                            /*collect_for_store=*/false);
  EXPECT_EQ(stale_scan.erased_count, 1u);
  EXPECT_FALSE(graph.ContainsNode(stale));
  EXPECT_TRUE(graph.ContainsNode(recent));
  EXPECT_TRUE(graph.ContainsNode(current));
}

TEST(Lc5GraphTest, EvictStaleNodesStopsWhenFlagSet) {
  Graph graph;
  const NodeEval eval{.moves = {M(kFileA, kFileA)}, .priors = {1.0f}};
  constexpr size_t kTotal = 100;
  for (uint64_t i = 0; i < kTotal; ++i) {
    ASSERT_TRUE(graph.InsertNode(NodeKey{i}, eval, /*epoch=*/1));
  }
  const NodeKey kNoKeep{std::numeric_limits<uint64_t>::max()};
  std::atomic<bool> is_stopping{true};
  const auto stopped_scan =
      graph.EvictStaleNodes(kTotal, /*current_epoch=*/10, /*min_age=*/2,
                            kNoKeep, /*collect_for_store=*/false, &is_stopping);
  EXPECT_EQ(stopped_scan.erased_count, 0u);
  EXPECT_EQ(graph.Size(), kTotal);

  is_stopping.store(false);
  const auto full_scan =
      graph.EvictStaleNodes(kTotal, /*current_epoch=*/10, /*min_age=*/2,
                            kNoKeep, /*collect_for_store=*/false, &is_stopping);
  EXPECT_EQ(full_scan.erased_count, kTotal);
  EXPECT_EQ(graph.Size(), 0u);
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
  size_t erased = 0;
  while (graph.Size() > 0) {
    const auto scan = graph.EvictNodes(512, 1.0, 0, kNoKeep,
                                       /*collect_for_store=*/true);
    EXPECT_EQ(scan.erased_count, 0u);
    ASSERT_FALSE(scan.nodes_to_store.empty());
    for (const auto& [key, node] : scan.nodes_to_store) {
      EXPECT_TRUE(graph.EraseNode(key, node.version));
      ++erased;
    }
  }
  EXPECT_EQ(erased, kTotal);
}

TEST(Lc5ValueTest, RevertRestoresMeansAndClampsBounds) {
  ValueStats stats;
  stats.Add({.q = 0.9f, .d = 0.05f, .m = 30.0f});
  stats.Add({.q = 0.7f, .d = 0.15f, .m = 20.0f});
  for (int i = 0; i < 5000; ++i) {
    stats.Add({.q = 0.0f, .d = 1.0f, .m = 2.0f});
  }
  ASSERT_EQ(stats.visits, 5002u);

  stats.Revert({.q = 0.0f, .d = 1.0f, .m = 2.0f}, 5000);
  EXPECT_EQ(stats.visits, 2u);
  EXPECT_NEAR(stats.Q(), 0.8f, 1e-5f);
  EXPECT_GE(stats.D(), 0.0f);
  EXPECT_LE(stats.D(), 1.0f);
  EXPECT_NEAR(stats.M(), 25.0f, 0.2f);

  // Reverting all remaining visits resets the stats cleanly.
  stats.Revert({.q = 0.8f, .d = 0.1f, .m = 25.0f}, 2);
  EXPECT_EQ(stats.visits, 0u);
  EXPECT_EQ(stats.Q(), 0.0f);
  EXPECT_EQ(stats.D(), 0.0f);
  EXPECT_EQ(stats.M(), 0.0f);
}

TEST(Lc5GraphTest, RevertEdgeVisitsRestoresNodeAndTrimsTrailingTriedEdges) {
  Graph graph;
  const NodeKey key{4242};
  const Move move_a = M(kFileA, kFileA);
  const Move move_b = M(kFileB, kFileB);
  ASSERT_TRUE(graph.InsertNode(key, {.leaf = {.q = 0.8f, .d = 0.1f, .m = 20.0f},
                                     .moves = {move_a, move_b},
                                     .priors = {0.6f, 0.4f}}));

  // Add 1 normal visit on move_a.
  ASSERT_EQ(graph.SelectAndReserveEdge(key, TestParams(), false).move, move_a);
  graph.BackupThroughEdge(
      key, move_a,
      TestPolicy::BackupValue{.value = {.q = 0.8f, .d = 0.1f, .m = 20.0f}});

  // Force 10 two-fold draw visits onto move_b by temporarily holding move_a
  // reservations in flight until selection picks move_b.
  for (int i = 0; i < 10; ++i) {
    while (graph.SelectAndReserveEdge(key, TestParams(), false).move !=
           move_b) {
    }
    auto snap = graph.SnapshotNode(key);
    ASSERT_TRUE(snap.has_value());
    while (snap->tried[0].in_flight > 0) {
      graph.ReleaseEdge(key, move_a);
      snap = graph.SnapshotNode(key);
    }
    graph.BackupThroughEdge(
        key, move_b,
        TestPolicy::BackupValue{.value = {.q = 0.0f, .d = 1.0f, .m = 2.0f}});
  }

  auto polluted = graph.SnapshotNode(key);
  ASSERT_TRUE(polluted.has_value());
  ASSERT_EQ(polluted->stats.visits, 12u);
  ASSERT_EQ(polluted->tried.size(), 2u);
  ASSERT_EQ(polluted->tried[1].stats.visits, 10u);
  const uint32_t version_before = polluted->version;

  // Reverting while a reservation is active is rejected.
  ASSERT_EQ(graph.SelectAndReserveEdge(key, TestParams(), false).status,
            SelectResult::kEdgeSelected);
  EXPECT_FALSE(graph.RevertEdgeVisits(key, move_b, 10,
                                      {.q = 0.0f, .d = 1.0f, .m = 2.0f}));
  auto reserved_snap = graph.SnapshotNode(key);
  graph.ReleaseEdge(key,
                    reserved_snap->tried[0].in_flight > 0 ? move_a : move_b);

  EXPECT_TRUE(graph.RevertEdgeVisits(key, move_b, 10,
                                     {.q = 0.0f, .d = 1.0f, .m = 2.0f}));
  const auto restored = graph.SnapshotNode(key);
  ASSERT_TRUE(restored.has_value());
  EXPECT_GT(restored->version, version_before);
  EXPECT_EQ(restored->stats.visits, 2u);
  EXPECT_NEAR(restored->stats.Q(), 0.8f, 1e-5f);
  EXPECT_NEAR(restored->stats.D(), 0.1f, 1e-5f);
  EXPECT_NEAR(restored->stats.M(), 20.0f, 1e-4f);
  EXPECT_EQ(restored->tried.size(), 1u);
  EXPECT_EQ(restored->tried[0].stats.visits, 1u);
}

}  // namespace
}  // namespace lczero::lc5

int main(int argc, char** argv) {
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}

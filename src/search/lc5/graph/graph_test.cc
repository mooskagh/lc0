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
#include <type_traits>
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
using BatchSelectResult = lc5::BatchSelectResult<TestPolicy>;
using BatchEdgePick = lc5::BatchEdgePick<TestPolicy>;
static_assert(std::is_trivially_copyable_v<TriedEdge<TestPolicy>>);
static_assert(sizeof(TriedEdge<TestPolicy>) == 24);
static_assert(sizeof(Node<TestPolicy>) == 56);
static_assert(sizeof(std::pair<const NodeKey, Node<TestPolicy>>) == 64);
static_assert(!std::is_copy_constructible_v<Node<TestPolicy>>);
static_assert(!std::is_copy_assignable_v<Node<TestPolicy>>);
static_assert(std::is_nothrow_move_constructible_v<Node<TestPolicy>>);
static_assert(std::is_nothrow_move_assignable_v<Node<TestPolicy>>);

template <typename G>
bool HasNode(const G& graph, NodeKey key) {
  return graph.ReadNode(key, [](const auto&) {});
}

BatchSelectResult SelectForBatch(Graph& graph, NodeKey key,
                                 const TestPolicy::Params& params,
                                 bool is_stop_at_proven,
                                 std::vector<BatchEdgePick>& picks,
                                 uint16_t wave_clock = 0, int visits = 1) {
  int max_limit = std::numeric_limits<int>::max();
  return graph.SelectEdgesForBatch(key, params, is_stop_at_proven, wave_clock,
                                   /*incoming_edge_stats=*/std::nullopt,
                                   std::numeric_limits<uint64_t>::max(), visits,
                                   max_limit, picks);
}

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

TEST(Lc5GraphTest, ReadNodeReadsPresentAndAbsentNodes) {
  Graph graph;
  const NodeKey missing{1};
  const NodeKey present{2};

  bool was_called = false;
  EXPECT_FALSE(
      graph.ReadNode(missing, [&](const Graph::Node&) { was_called = true; }));
  EXPECT_FALSE(was_called);
  EXPECT_EQ(graph.ReadNode(missing,
                           [&](const Graph::Node& node) {
                             was_called = true;
                             return node.wave_clock();
                           }),
            std::nullopt);
  EXPECT_FALSE(was_called);

  ASSERT_TRUE(graph.InsertNode(present,
                               {.leaf = {.q = 0.25f, .d = 0.5f, .m = 4.0f},
                                .moves = {M(kFileA, kFileA)},
                                .priors = {1.0f}},
                               /*wave_clock=*/9));

  EXPECT_TRUE(graph.ReadNode(present, [&](const Graph::Node& node) {
    was_called = true;
    EXPECT_EQ(node.wave_clock(), 9u);
    EXPECT_EQ(node.edges().size(), 1u);
  }));
  EXPECT_TRUE(was_called);
  EXPECT_EQ(graph.ReadNode(present, &Graph::Node::wave_clock), uint16_t{9});
  const auto stats = graph.ReadNode(present, &Graph::Node::stats);
  ASSERT_TRUE(stats.has_value());
  EXPECT_EQ(stats->visits, 1u);
  EXPECT_FLOAT_EQ(stats->Q(), 0.25f);
}

TEST(Lc5GraphTest, DuplicatePublicationDoesNotDisturbExistingNode) {
  Graph graph;
  const NodeKey key{123};
  const Move move = M(kFileA, kFileA);
  const NodeEval eval{.moves = {move}, .priors = {1.0f}};
  const NodeEval replacement{.moves = {M(kFileB, kFileB)}, .priors = {0.5f}};

  EXPECT_FALSE(HasNode(graph, key));
  EXPECT_EQ(graph.GetNodeVisits(key), 0u);
  EXPECT_TRUE(graph.InsertNode(key, eval));
  EXPECT_TRUE(HasNode(graph, key));
  EXPECT_EQ(graph.GetNodeVisits(key), 1u);
  std::vector<BatchEdgePick> picks;
  ASSERT_EQ(SelectForBatch(graph, key, TestParams(), false, picks).status,
            BatchSelectResult::kEdgesPicked);
  ASSERT_EQ(picks.size(), 1u);
  graph.BackupThroughEdgeByIndex(key, picks[0].edge_index, {0.25f, 0.5f, 3.0f});
  EXPECT_EQ(graph.GetNodeVisits(key), 2u);
  ASSERT_EQ(SelectForBatch(graph, key, TestParams(), false, picks).status,
            BatchSelectResult::kEdgesPicked);
  ASSERT_EQ(picks.size(), 1u);
  // Duplicate publications are rejected and must not disturb statistics or
  // live reservations.
  EXPECT_FALSE(graph.InsertNode(key, replacement));
  ASSERT_TRUE(graph.ReadNode(key, [&](const Graph::Node& node) {
    ASSERT_EQ(node.edges().size(), 1u);
    EXPECT_EQ(node.edges()[0].move, move);
    EXPECT_FLOAT_EQ(node.edges()[0].prior, 1.0f);
    EXPECT_EQ(TriedAt(node, 0).stats.visits, 1u);
    EXPECT_EQ(TriedAt(node, 0).in_flight(), 1u);
    EXPECT_FLOAT_EQ(TriedAt(node, 0).stats.Q(), 0.25f);
    EXPECT_EQ(node.stats.visits, 2u);
  }));
  graph.ReleaseEdgeInFlight(key, picks[0].edge_index, 1);

  ASSERT_EQ(graph.EvictNodes(1, 1.0, /*current_wave=*/0,
                             kWildcardReachabilityFp, /*keep=*/NodeKey{999}),
            1u);
  EXPECT_FALSE(HasNode(graph, key));
  EXPECT_TRUE(graph.InsertNode(key, replacement));

  EXPECT_TRUE(graph.InsertNode(NodeKey{456}, eval));
  EXPECT_EQ(graph.Size(), 2u);
}

TEST(Lc5GraphTest, InsertNodeSortsEdgesByPackedPriorAndMoveEncoding) {
  Graph graph;
  const NodeKey key{123};
  const Move lowest = M(kFileD, kFileD);
  const Move tied_high = M(kFileC, kFileC);
  const Move tied_low = M(kFileB, kFileB);
  const Move highest = M(kFileA, kFileA);
  ASSERT_LT(tied_low.raw_data(), tied_high.raw_data());
  // Both floats quantize to the same fp16 PackedPrior, so PreferOnTie must
  // break the tie by ascending move encoding despite 0.5001f > 0.5f in fp32.
  ASSERT_EQ(PackedPrior(0.5f).bits, PackedPrior(0.5001f).bits);

  ASSERT_TRUE(graph.InsertNode(
      key, {.moves = {lowest, tied_high, tied_low, highest},
            .priors = {0.1f, 0.5001f, 0.5f, 0.9f}}));
  ASSERT_TRUE(graph.ReadNode(key, [&](const Graph::Node& node) {
    const auto edges = node.edges();
    ASSERT_EQ(edges.size(), 4u);
    EXPECT_TRUE(absl::c_is_sorted(edges, PreferOnTie));
    EXPECT_EQ(edges[0].move, highest);
    EXPECT_EQ(edges[1].move, tied_low);
    EXPECT_EQ(edges[2].move, tied_high);
    EXPECT_EQ(edges[3].move, lowest);
  }));
}

TEST(Lc5GraphTest, SelectionReservesMaterializedEdge) {
  Graph graph;
  const NodeKey key{123};
  std::vector<BatchEdgePick> picks;
  EXPECT_EQ(SelectForBatch(graph, key, TestParams(), false, picks).status,
            BatchSelectResult::kNodeMissing);

  const NodeEval eval{.moves = {M(kFileA, kFileA)}, .priors = {1.0f}};
  graph.InsertNode(key, eval);
  const auto selected = SelectForBatch(graph, key, TestParams(), false, picks);
  EXPECT_EQ(selected.status, BatchSelectResult::kEdgesPicked);
  ASSERT_EQ(picks.size(), 1u);
  EXPECT_EQ(picks[0].move, M(kFileA, kFileA));
  EXPECT_EQ(picks[0].edge_index, 0u);
  ASSERT_TRUE(graph.ReadNode(key, [](const Graph::Node& full) {
    ASSERT_EQ(full.edges().size(), 1u);
    EXPECT_EQ(TriedAt(full, 0).in_flight(), 1u);
    EXPECT_EQ(full.terminal(), TerminalKind::kNonTerminal);
  }));
}

TEST(Lc5GraphTest, SelectionReportsMaterializedTerminalKind) {
  Graph graph;
  const NodeKey key{123};
  graph.InsertNode(key, NodeEval{.terminal = TerminalKind::kCheckmate,
                                 .moves = {},
                                 .priors = {}});
  EXPECT_EQ(graph.ReadNode(key, &Graph::Node::terminal),
            TerminalKind::kCheckmate);
  std::vector<BatchEdgePick> picks;
  const auto terminal = SelectForBatch(graph, key, TestParams(), false, picks);
  EXPECT_EQ(terminal.status, BatchSelectResult::kNodeTerminal);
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
  std::vector<BatchEdgePick> picks;
  ASSERT_EQ(SelectForBatch(graph, parent, TestParams(), false, picks).status,
            BatchSelectResult::kEdgesPicked);
  ASSERT_EQ(picks.size(), 1u);
  ASSERT_EQ(picks[0].move, move);
  const auto from_child = graph.BackupLeaf(
      child, TestPolicy::MakeLeafBackup(TerminalValue(TerminalKind::kCheckmate),
                                        true));
  ASSERT_TRUE(from_child);
  EXPECT_EQ(from_child->bounds,
            (GameResultBounds{.lower = 1, .upper = 1, .plies = 1}));
  const auto up =
      graph.BackupThroughEdgeByIndex(parent, picks[0].edge_index, *from_child);
  EXPECT_EQ(up.bounds,
            (GameResultBounds{.lower = -1, .upper = -1, .plies = 2}));
  EXPECT_EQ(graph.ReadNode(parent,
                           [](const Graph::Node& n) { return n.stats.bounds; }),
            (GameResultBounds{.lower = 1, .upper = 1, .plies = 1}));

  // A proven node stops selection only with StickyEndgames and when asked.
  auto params = TestParams();
  const auto select = [&](bool stop_at_proven) {
    const auto selected =
        SelectForBatch(graph, parent, params, stop_at_proven, picks);
    if (selected.status == BatchSelectResult::kEdgesPicked) {
      graph.ReleaseEdgeInFlight(parent, picks[0].edge_index, 1);
    }
    return selected;
  };
  EXPECT_EQ(select(true).status, BatchSelectResult::kEdgesPicked);
  params.sticky_endgames = true;
  EXPECT_EQ(select(false).status, BatchSelectResult::kEdgesPicked);
  const auto proven = select(true);
  EXPECT_EQ(proven.status, BatchSelectResult::kNodeProven);
  EXPECT_EQ(proven.value.q, 1.0f);
  EXPECT_EQ(proven.value.m, 1.0f);
  EXPECT_EQ(graph.ReadNode(
                parent,
                [](const Graph::Node& n) { return n.tried()[0].in_flight(); }),
            0u);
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
  ASSERT_TRUE(graph.ReadNode(key, [](const Graph::Node& node) {
    EXPECT_EQ(node.stats.visits, 1u);
    EXPECT_FLOAT_EQ(node.stats.Q(), 0.5f);
    EXPECT_FLOAT_EQ(node.stats.D(), 0.25f);
    EXPECT_FLOAT_EQ(node.stats.M(), 6.0f);
  }));

  // Duplicate publications do not count the leaf again.
  EXPECT_FALSE(graph.InsertNode(key, eval));
  ASSERT_TRUE(graph.ReadNode(key, [](const Graph::Node& node) {
    EXPECT_EQ(node.stats.visits, 1u);
    EXPECT_FLOAT_EQ(node.stats.Q(), 0.5f);
  }));
}

TEST(Lc5GraphTest, BackupCommitsNodeAndOptionalEdgeSums) {
  Graph graph;
  NodeKey key{456};
  Move move = M(kFileA, kFileA);
  graph.InsertNode(key, {.moves = {move}, .priors = {1.0f}});
  auto leaf_result = graph.BackupLeaf(key, {0.25f, 0.5f, 3.0f});
  EXPECT_TRUE(leaf_result);
  ASSERT_TRUE(graph.ReadNode(key, [](const Graph::Node& node) {
    EXPECT_EQ(node.stats.visits, 2u);
    EXPECT_FLOAT_EQ(node.stats.Q(), 0.125f);
    EXPECT_FLOAT_EQ(node.stats.D(), 0.25f);
    EXPECT_FLOAT_EQ(node.stats.M(), 1.5f);
    EXPECT_EQ(TriedAt(node, 0).stats.visits, 0u);
  }));
  std::vector<BatchEdgePick> picks;
  ASSERT_EQ(SelectForBatch(graph, key, TestParams(), false, picks).status,
            BatchSelectResult::kEdgesPicked);
  ASSERT_EQ(picks.size(), 1u);
  auto edge_result = graph.BackupThroughEdgeByIndex(key, picks[0].edge_index,
                                                    {-0.5f, 0.25f, 4.0f});
  EXPECT_FLOAT_EQ(edge_result.value.q, 0.5f);
  EXPECT_FLOAT_EQ(edge_result.value.d, 0.25f);
  EXPECT_FLOAT_EQ(edge_result.value.m, 5.0f);
  ASSERT_TRUE(graph.ReadNode(key, [](const Graph::Node& node) {
    EXPECT_EQ(node.stats.visits, 3u);
    EXPECT_FLOAT_EQ(node.stats.Q(), -0.25f / 3);
    EXPECT_FLOAT_EQ(node.stats.D(), 0.25f);
    EXPECT_FLOAT_EQ(node.stats.M(), 7.0f / 3);
    EXPECT_EQ(TriedAt(node, 0).stats.visits, 1u);
    EXPECT_EQ(TriedAt(node, 0).in_flight(), 0u);
    EXPECT_FLOAT_EQ(TriedAt(node, 0).stats.Q(), -0.5f);
    EXPECT_FLOAT_EQ(TriedAt(node, 0).stats.D(), 0.25f);
    EXPECT_FLOAT_EQ(TriedAt(node, 0).stats.M(), 4.0f);
  }));
}

TEST(Lc5GraphTest, BackupRejectsMissingNodes) {
  Graph graph;
  NodeKey key{456};
  auto result = graph.BackupLeaf(key, {0.25f, 0.5f, 3.0f});
  EXPECT_FALSE(result);
  EXPECT_FALSE(HasNode(graph, key));
}

TEST(Lc5GraphTest, ReservationsAreExactAndCancellationDoesNotCommit) {
  Graph graph;
  NodeKey key{456};
  Move first = M(kFileA, kFileA);
  Move second = M(kFileB, kFileB);
  NodeEval eval{.moves = {first, second}, .priors = {0.5f, 0.5f}};
  graph.InsertNode(key, eval);
  auto params = TestParams();
  std::vector<BatchEdgePick> picks1, picks2;
  ASSERT_EQ(SelectForBatch(graph, key, params, false, picks1).status,
            BatchSelectResult::kEdgesPicked);
  ASSERT_EQ(SelectForBatch(graph, key, params, false, picks2).status,
            BatchSelectResult::kEdgesPicked);
  ASSERT_EQ(picks1.size(), 1u);
  ASSERT_EQ(picks2.size(), 1u);
  EXPECT_EQ(picks1[0].move, first);
  EXPECT_EQ(picks2[0].move, second);
  graph.ReleaseEdgeInFlight(key, picks1[0].edge_index, 1);
  graph.BackupThroughEdgeByIndex(key, picks2[0].edge_index,
                                 {{0.4f, 0.2f, 2.0f}});
  ASSERT_TRUE(graph.ReadNode(key, [](const Graph::Node& node) {
    EXPECT_EQ(TriedAt(node, 0).stats.visits, 0u);
    EXPECT_EQ(TriedAt(node, 0).in_flight(), 0u);
    EXPECT_EQ(TriedAt(node, 1).stats.visits, 1u);
    EXPECT_FLOAT_EQ(TriedAt(node, 1).stats.Q(), 0.4f);
  }));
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
  const auto tried_size = [&](NodeKey k) {
    return graph.ReadNode(
        k, [](const Graph::Node& n) { return n.tried().size(); });
  };
  std::vector<BatchEdgePick> picks;
  for (size_t i = 0; i < 4; ++i) {
    EXPECT_EQ(tried_size(key), i);
    ASSERT_EQ(SelectForBatch(graph, key, params, false, picks).status,
              BatchSelectResult::kEdgesPicked);
    ASSERT_EQ(picks.size(), 1u);
    EXPECT_EQ(picks[0].move, eval.moves[i]);
    EXPECT_EQ(tried_size(key), i + 1);
    graph.BackupThroughEdgeByIndex(key, picks[0].edge_index, {});
    graph.BackupLeaf(key, {});
    EXPECT_EQ(tried_size(key), i + 1);
  }
  ASSERT_EQ(SelectForBatch(graph, key, params, false, picks).status,
            BatchSelectResult::kEdgesPicked);
  ASSERT_EQ(picks.size(), 1u);
  EXPECT_EQ(picks[0].move, eval.moves[0]);
  EXPECT_EQ(tried_size(key), size_t{4});
}

TEST(Lc5GraphTest, CancelledTriedEdgeIsStillSelectable) {
  Graph graph;
  const NodeKey key{456};
  const auto eval = FourEdges();
  graph.InsertNode(key, eval);
  auto params = TestParams();
  params.fpu_value = 1.0f;
  std::vector<BatchEdgePick> picks;
  ASSERT_EQ(SelectForBatch(graph, key, params, false, picks).status,
            BatchSelectResult::kEdgesPicked);
  ASSERT_EQ(picks.size(), 1u);
  EXPECT_EQ(picks[0].move, eval.moves[0]);
  const uint16_t first_edge_index = picks[0].edge_index;
  ASSERT_EQ(SelectForBatch(graph, key, params, false, picks).status,
            BatchSelectResult::kEdgesPicked);
  ASSERT_EQ(picks.size(), 1u);
  EXPECT_EQ(picks[0].move, eval.moves[1]);
  graph.ReleaseEdgeInFlight(key, first_edge_index, 1);
  EXPECT_EQ(graph.ReadNode(
                key, [](const Graph::Node& n) { return n.tried().size(); }),
            size_t{2});
  ASSERT_EQ(SelectForBatch(graph, key, params, false, picks).status,
            BatchSelectResult::kEdgesPicked);
  ASSERT_EQ(picks.size(), 1u);
  EXPECT_EQ(picks[0].move, eval.moves[0]);
  ASSERT_TRUE(graph.ReadNode(key, [](const Graph::Node& node) {
    EXPECT_EQ(node.tried().size(), 2u);
    EXPECT_EQ(TriedAt(node, 0).in_flight(), 1u);
  }));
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
    std::vector<BatchEdgePick> picks;
    ASSERT_EQ(SelectForBatch(graph, key, params, false, picks).status,
              BatchSelectResult::kEdgesPicked);
    ASSERT_EQ(picks.size(), 1u);
    ASSERT_EQ(picks[0].move, eval.moves[0]);
    graph.BackupThroughEdgeByIndex(key, picks[0].edge_index, {q, 0.0f, 0.0f});
    // The tried edge scores q + 0.25 and the first untried one 0.3.
    const bool tried_wins = q > 0.05f;
    ASSERT_EQ(SelectForBatch(graph, key, params, false, picks).status,
              BatchSelectResult::kEdgesPicked);
    ASSERT_EQ(picks.size(), 1u);
    EXPECT_EQ(picks[0].move, eval.moves[tried_wins ? 0 : 1]);
    EXPECT_EQ(graph.ReadNode(
                  key, [](const Graph::Node& n) { return n.tried().size(); }),
              tried_wins ? size_t{1} : size_t{2});
  }
}

TEST(Lc5GraphTest, AddAndReleaseEdgeInFlightAdjustNodeAndEdgeTotals) {
  Graph graph;
  const NodeKey key{456};
  const NodeEval eval{
      .moves = {M(kFileA, kFileA), M(kFileB, kFileB)},
      .priors = {0.6f, 0.4f}};
  graph.InsertNode(key, eval);
  std::vector<BatchEdgePick> picks;
  ASSERT_EQ(SelectForBatch(graph, key, TestParams(), false, picks).status,
            BatchSelectResult::kEdgesPicked);
  ASSERT_EQ(picks.size(), 1u);
  const uint16_t edge_index = picks[0].edge_index;
  const auto expect_in_flight = [&](uint32_t expected) {
    ASSERT_TRUE(graph.ReadNode(key, [&](const Graph::Node& node) {
      EXPECT_EQ(TriedAt(node, edge_index).in_flight(), expected);
      EXPECT_EQ(node.in_flight(), expected);
    }));
  };
  graph.AddEdgeInFlight(key, edge_index, 4);
  expect_in_flight(5u);

  graph.ReleaseEdgeInFlight(key, edge_index, 2);
  expect_in_flight(3u);

  graph.ReleaseEdgeInFlight(key, edge_index, 3);
  expect_in_flight(0u);
}

TEST(Lc5GraphTest, IncomingParentsKeepIndependentEdgeStatistics) {
  Graph graph;
  Move move = M(kFileC, kFileC);
  NodeEval eval{.moves = {move}, .priors = {1.0f}};
  graph.InsertNode(NodeKey{1}, eval);
  graph.InsertNode(NodeKey{2}, eval);
  auto params = TestParams();
  std::vector<BatchEdgePick> picks;
  ASSERT_EQ(SelectForBatch(graph, NodeKey{1}, params, false, picks).status,
            BatchSelectResult::kEdgesPicked);
  ASSERT_EQ(picks.size(), 1u);
  graph.BackupThroughEdgeByIndex(NodeKey{1}, picks[0].edge_index, {});
  const auto edge0_visits = [](const Graph::Node& n) {
    return TriedAt(n, 0).stats.visits;
  };
  EXPECT_EQ(graph.ReadNode(NodeKey{1}, edge0_visits), 1u);
  EXPECT_EQ(graph.ReadNode(NodeKey{2}, edge0_visits), 0u);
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
  EXPECT_EQ(graph.ReadNode(normal, &Graph::Node::wave_clock), uint16_t{3});

  graph.TouchNode(normal, 3);
  EXPECT_EQ(graph.ReadNode(normal, &Graph::Node::wave_clock), uint16_t{3});
  graph.TouchNode(normal, 5);
  EXPECT_EQ(graph.ReadNode(normal, &Graph::Node::wave_clock), uint16_t{5});

  ASSERT_TRUE(graph.InsertNode(terminal,
                               {.terminal = TerminalKind::kCheckmate,
                                .leaf = TerminalValue(TerminalKind::kCheckmate),
                                .moves = {},
                                .priors = {}},
                               /*wave_clock=*/1));
  std::vector<BatchEdgePick> picks;
  const auto term_sel =
      SelectForBatch(graph, terminal, params, false, picks, /*wave_clock=*/6);
  EXPECT_EQ(term_sel.status, BatchSelectResult::kNodeTerminal);
  EXPECT_EQ(graph.ReadNode(terminal, &Graph::Node::wave_clock), uint16_t{6});

  ASSERT_TRUE(graph.InsertNode(
      proven_parent, {.moves = {move}, .priors = {1.0f}}, /*wave_clock=*/2));
  ASSERT_TRUE(graph.InsertNode(proven_child,
                               {.terminal = TerminalKind::kCheckmate,
                                .leaf = TerminalValue(TerminalKind::kCheckmate),
                                .moves = {},
                                .priors = {}},
                               /*wave_clock=*/2));
  ASSERT_EQ(SelectForBatch(graph, proven_parent, params, false, picks,
                           /*wave_clock=*/2)
                .status,
            BatchSelectResult::kEdgesPicked);
  ASSERT_EQ(picks.size(), 1u);
  const auto from_child = graph.BackupLeaf(
      proven_child, TestPolicy::MakeLeafBackup(
                        TerminalValue(TerminalKind::kCheckmate), true));
  ASSERT_TRUE(from_child);
  graph.BackupThroughEdgeByIndex(proven_parent, picks[0].edge_index,
                                 *from_child);
  auto sticky_params = params;
  sticky_params.sticky_endgames = true;
  const auto proven_sel =
      SelectForBatch(graph, proven_parent, sticky_params,
                     /*is_stop_at_proven=*/true, picks, /*wave_clock=*/7);
  EXPECT_EQ(proven_sel.status, BatchSelectResult::kNodeProven);
  EXPECT_EQ(graph.ReadNode(proven_parent, &Graph::Node::wave_clock),
            uint16_t{7});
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
  std::vector<BatchEdgePick> picks;
  ASSERT_EQ(SelectForBatch(graph, reserved, params, false, picks).status,
            BatchSelectResult::kEdgesPicked);
  EXPECT_EQ(graph.ReadNode(reserved, &Graph::Node::in_flight), 1u);
  EXPECT_EQ(graph.EvictNodes(10, 1.0, /*current_wave=*/0,
                             kWildcardReachabilityFp, /*keep=*/NodeKey{999}),
            1u);
  EXPECT_FALSE(HasNode(graph, idle));
  EXPECT_TRUE(HasNode(graph, reserved));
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
  EXPECT_FALSE(HasNode(graph, one_visit));
  EXPECT_FALSE(HasNode(graph, multi_visit));
  EXPECT_TRUE(HasNode(graph, keep));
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
      if (HasNode(graph, NodeKey{start + i})) ++n;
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

TEST(Lc5GraphTest, EvictNodesTreatsFutureWaveClockAsNewest) {
  const NodeEval eval{.moves = {M(kFileA, kFileA)}, .priors = {1.0f}};
  const auto leaf_backup =
      TestPolicy::MakeLeafBackup({.q = 0.0f, .d = 1.0f, .m = 0.0f}, false);
  constexpr uint64_t kPerGroup = 1024;

  const auto check_case = [&](uint16_t current_wave, uint16_t older_wave,
                              uint16_t future_wave) {
    Graph graph;
    for (uint64_t i = 0; i < kPerGroup; ++i) {
      ASSERT_TRUE(graph.InsertNode(NodeKey{i}, eval, older_wave));
      ASSERT_TRUE(graph.InsertNode(NodeKey{kPerGroup + i}, eval, future_wave));
      for (int v = 1; v < 16; ++v) {
        graph.BackupLeaf(NodeKey{i}, leaf_backup);
        graph.BackupLeaf(NodeKey{kPerGroup + i}, leaf_backup);
      }
    }

    const size_t erased_count =
        graph.EvictNodes(kPerGroup, 0.5, current_wave, kWildcardReachabilityFp,
                         /*keep=*/NodeKey{9999999});
    EXPECT_GT(erased_count, 0u);

    size_t older_remaining_count = 0;
    size_t future_remaining_count = 0;
    for (uint64_t i = 0; i < kPerGroup; ++i) {
      if (HasNode(graph, NodeKey{i})) ++older_remaining_count;
      if (HasNode(graph, NodeKey{kPerGroup + i})) {
        ++future_remaining_count;
      }
    }
    EXPECT_GT(future_remaining_count, older_remaining_count);
  };

  // Normal case: concurrent tick advanced node.wave_clock to current_wave + 1.
  check_case(/*current_wave=*/10, /*older_wave=*/8, /*future_wave=*/11);
  // Wrap-around case: current_wave == 65535 and concurrent tick wrapped to 0.
  check_case(/*current_wave=*/65535, /*older_wave=*/65533, /*future_wave=*/0);
}

TEST(Lc5GraphTest, EvictNodesWrapsShardWindowInsteadOfStarvingTail) {
  Graph graph;
  const NodeEval eval{.moves = {M(kFileA, kFileA)}, .priors = {1.0f}};
  const auto leaf_backup =
      TestPolicy::MakeLeafBackup({.q = 0.0f, .d = 1.0f, .m = 0.0f}, false);
  constexpr uint64_t kHighVisitCount = 1024;
  constexpr uint64_t kLeafCount = 32 * 1024;

  for (uint64_t i = 0; i < kHighVisitCount; ++i) {
    ASSERT_TRUE(graph.InsertNode(NodeKey{i}, eval, /*wave_clock=*/10));
    for (int v = 1; v < 32; ++v) graph.BackupLeaf(NodeKey{i}, leaf_backup);
  }
  for (uint64_t i = 0; i < kLeafCount; ++i) {
    ASSERT_TRUE(
        graph.InsertNode(NodeKey{kHighVisitCount + i}, eval, /*wave_clock=*/10));
  }

  // Repeated small evictions advance `next_key` across shard tails; wrapping
  // the shard window ensures high-visit nodes are never sacrificed while
  // plenty of 1-visit leaves remain in every shard.
  for (int i = 0; i < 2048; ++i) {
    ASSERT_EQ(graph.EvictNodes(1, 0.05, /*current_wave=*/10,
                               kWildcardReachabilityFp,
                               /*keep=*/NodeKey{9999999}),
              1u);
  }

  size_t high_visit_remaining_count = 0;
  for (uint64_t i = 0; i < kHighVisitCount; ++i) {
    if (HasNode(graph, NodeKey{i})) {
      ++high_visit_remaining_count;
    }
  }
  EXPECT_EQ(high_visit_remaining_count, kHighVisitCount);
}

TEST(Lc5GraphTest, EvictUnreachableNodesResumesMidShardWithoutSkipping) {
  Graph graph;
  const NodeEval eval{.moves = {M(kFileA, kFileA)}, .priors = {1.0f}};
  const uint64_t fp_start = MakeReachabilityFingerprint(
      Position::FromFen(ChessBoard::kStartposFen).GetBoard());
  const uint64_t fp_e4 = MakeReachabilityFingerprint(
      Position::FromFen(
          "rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1")
          .GetBoard());

  constexpr uint64_t kDeadCount = 4096;
  constexpr uint64_t kLiveCount = 1024;
  for (uint64_t i = 0; i < kDeadCount; ++i) {
    ASSERT_TRUE(graph.InsertNode(NodeKey{i}, eval, /*wave_clock=*/0, fp_start));
  }
  for (uint64_t i = 0; i < kLiveCount; ++i) {
    ASSERT_TRUE(graph.InsertNode(NodeKey{kDeadCount + i}, eval,
                                 /*wave_clock=*/1, fp_e4));
  }

  // Advance EvictNodes' cursor first so its `next_keys` are populated.
  ASSERT_EQ(graph.EvictNodes(16, 0.2, /*current_wave=*/1,
                             kWildcardReachabilityFp,
                             /*keep=*/NodeKey{kDeadCount}),
            16u);
  size_t dead_before_sweep = 0;
  for (uint64_t i = 0; i < kDeadCount; ++i) {
    if (HasNode(graph, NodeKey{i})) ++dead_before_sweep;
  }

  // Sweep in tiny batches (`max = 3`) to force mid-shard breaks and resumptions
  // until no unreachable nodes remain.
  const std::atomic<bool> is_stopping{false};
  size_t total_swept_count = 0;
  while (const size_t n = graph.EvictUnreachableNodes(
             3, fp_e4, /*keep=*/NodeKey{kDeadCount}, is_stopping)) {
    total_swept_count += n;
  }
  EXPECT_EQ(total_swept_count, dead_before_sweep);

  for (uint64_t i = 0; i < kDeadCount; ++i) {
    EXPECT_FALSE(HasNode(graph, NodeKey{i}));
  }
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
  EXPECT_TRUE(HasNode(graph, live));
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
    static void PickEdgesForBatch(
        const Node<NonPrefixPolicy>& node, const Params& /*params*/,
        int /*visits_to_distribute*/, int& /*max_limit_io*/,
        uint64_t /*remaining_playouts*/,
        std::vector<lc5::BatchEdgePick<NonPrefixPolicy>>& picks_out) {
      picks_out.clear();
      picks_out.push_back({.edge_index = 2,
                           .move = node.edges()[2].move,
                           .visit_count = 1,
                           .kind = BatchPickKind::kVisitUnvisited});
    }
    static BackupValue BackupLeaf(Node<NonPrefixPolicy>& node,
                                  const BackupValue& backup) {
      BackupLeafNode(node, backup);
      return {backup.value.Parent(), node.stats.bounds.Parent()};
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
  std::vector<lc5::BatchEdgePick<NonPrefixPolicy>> picks;
  int max_limit = std::numeric_limits<int>::max();
  const auto sel = graph.SelectEdgesForBatch(
      key, TestParams(), /*is_stop_at_proven=*/false, /*wave_clock=*/0,
      /*incoming_edge_stats=*/std::nullopt,
      std::numeric_limits<uint64_t>::max(), /*visits_to_distribute=*/1,
      max_limit, picks);
  ASSERT_EQ(sel.status, lc5::BatchSelectResult<NonPrefixPolicy>::kEdgesPicked);
  ASSERT_EQ(picks.size(), 1u);
  EXPECT_EQ(picks[0].move, m2);
  EXPECT_EQ(picks[0].edge_index, 2u);
  ASSERT_TRUE(picks[0].incoming_edge_stats.has_value());
  EXPECT_EQ(picks[0].incoming_edge_stats->visits, 0u);
  ASSERT_TRUE(graph.ReadNode(key, [](const Node<NonPrefixPolicy>& node) {
    ASSERT_EQ(node.tried().size(), 3u);
    EXPECT_EQ(node.tried()[0].in_flight(), 0u);
    EXPECT_EQ(node.tried()[1].in_flight(), 0u);
    EXPECT_EQ(node.tried()[2].in_flight(), 1u);
    EXPECT_EQ(node.in_flight(), 1u);
  }));
  graph.BackupThroughEdgeByIndex(key, 2, {.value = {.q = 0.5f}});
  ASSERT_TRUE(graph.ReadNode(key, [](const Node<NonPrefixPolicy>& node) {
    EXPECT_EQ(node.in_flight(), 0u);
    EXPECT_EQ(node.tried()[2].in_flight(), 0u);
    EXPECT_EQ(node.tried()[2].stats.visits, 1u);
  }));
}

TEST(Lc5GraphTest, CustomNonValueStatsPolicyWorksWithGameGraph) {
  // Proves `GameGraph<P>`, `Node<P>`, and `TriedEdge<P>` have zero dependency
  // on `ValueStats` fields (`visits`, `bounds`, etc.).
  struct CustomPolicy {
    struct Params {};
    struct NodeStats {
      uint32_t sample_count = 0;
      bool is_pinned = false;
    };
    struct EdgeStats {
      uint32_t traversal_count = 0;
    };
    struct BackupValue {
      bool is_pin = false;
    };

    static NodeStats MakeNodeStats(const NodeEval& eval) {
      return {.sample_count = 1, .is_pinned = IsExact(eval.terminal)};
    }
    static uint32_t GetNodeVisits(const NodeStats& stats) {
      return stats.sample_count;
    }
    static bool IsEvictionProtected(const NodeStats& stats) {
      return stats.is_pinned;
    }
    static BackupValue BackupLeaf(Node<CustomPolicy>& node,
                                  const BackupValue& backup) {
      ++node.stats.sample_count;
      node.stats.is_pinned |= backup.is_pin;
      return backup;
    }
    static BackupValue BackupThroughEdge(Node<CustomPolicy>& node,
                                         TriedEdge<CustomPolicy>& edge,
                                         const BackupValue& backup) {
      ++node.stats.sample_count;
      ++edge.stats.traversal_count;
      node.stats.is_pinned |= backup.is_pin;
      return backup;
    }
    static std::optional<VisitValue> GetProvenNodeValue(
        const Node<CustomPolicy>& /*node*/, const Params& /*params*/) {
      return std::nullopt;
    }
    static std::optional<BackupValue> GetDivergentChildBackup(
        const Node<CustomPolicy>& /*node*/,
        const EdgeStats& /*incoming_edge_stats*/, const Params& /*params*/) {
      return std::nullopt;
    }
    static void PickEdgesForBatch(
        const Node<CustomPolicy>& node, const Params& /*params*/,
        int visits_to_distribute, int& /*max_limit_io*/,
        uint64_t /*remaining_playouts*/,
        std::vector<lc5::BatchEdgePick<CustomPolicy>>& picks_out) {
      picks_out.clear();
      const auto tried = node.tried();
      const bool is_visited =
          !tried.empty() && tried[0].stats.traversal_count > 0;
      const bool is_in_flight = !tried.empty() && tried[0].in_flight() > 0;
      const BatchPickKind kind = is_visited ? BatchPickKind::kDescend
                                 : is_in_flight
                                     ? BatchPickKind::kCollision
                                     : BatchPickKind::kVisitUnvisited;
      picks_out.push_back({.edge_index = 0,
                           .move = node.edges()[0].move,
                           .visit_count = visits_to_distribute,
                           .kind = kind});
    }
  };
  static_assert(GraphPolicy<CustomPolicy>);

  GameGraph<CustomPolicy> graph;
  const Move m0 = M(kFileA, kFileA);
  const NodeKey pinned_key{1};
  const NodeKey normal_key{2};
  ASSERT_TRUE(graph.InsertNode(pinned_key, {.moves = {m0}, .priors = {1.0f}}));
  ASSERT_TRUE(graph.InsertNode(normal_key, {.moves = {m0}, .priors = {1.0f}}));
  EXPECT_EQ(graph.GetNodeVisits(pinned_key), 1u);

  // First pick on unvisited edge reserves 1 and captures idle incoming stats.
  std::vector<lc5::BatchEdgePick<CustomPolicy>> picks;
  int max_limit = 10;
  ASSERT_EQ(graph
                .SelectEdgesForBatch(pinned_key, {}, false, 0, std::nullopt,
                                     100, 3, max_limit, picks)
                .status,
            lc5::BatchSelectResult<CustomPolicy>::kEdgesPicked);
  ASSERT_EQ(picks.size(), 1u);
  EXPECT_EQ(picks[0].kind, BatchPickKind::kVisitUnvisited);
  ASSERT_TRUE(picks[0].incoming_edge_stats.has_value());
  EXPECT_EQ(picks[0].incoming_edge_stats->traversal_count, 0u);
  EXPECT_EQ(graph.ReadNode(pinned_key, &Node<CustomPolicy>::in_flight), 1u);

  // Second pick while unvisited edge is in flight becomes a 0-reservation
  // collision without changing `in_flight`.
  ASSERT_EQ(graph
                .SelectEdgesForBatch(pinned_key, {}, false, 0, std::nullopt,
                                     100, 3, max_limit, picks)
                .status,
            lc5::BatchSelectResult<CustomPolicy>::kEdgesPicked);
  ASSERT_EQ(picks.size(), 1u);
  EXPECT_EQ(picks[0].kind, BatchPickKind::kCollision);
  EXPECT_FALSE(picks[0].incoming_edge_stats.has_value());
  EXPECT_EQ(graph.ReadNode(pinned_key, &Node<CustomPolicy>::in_flight), 1u);

  // Backup pins `pinned_key`; eviction then sacrifices `normal_key` first.
  graph.BackupThroughEdgeByIndex(pinned_key, 0, {.is_pin = true});
  EXPECT_EQ(graph.GetNodeVisits(pinned_key), 2u);
  graph.BackupLeaf(normal_key, {.is_pin = false});
  EXPECT_EQ(graph.GetNodeVisits(normal_key), 2u);

  EXPECT_EQ(graph.EvictNodes(1, 1.0, 0, kWildcardReachabilityFp, NodeKey{999}),
            1u);
  EXPECT_TRUE(HasNode(graph, pinned_key));
  EXPECT_FALSE(HasNode(graph, normal_key));
}

}  // namespace
}  // namespace lczero::lc5

int main(int argc, char** argv) {
  lczero::InitializeMagicBitboards();
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}

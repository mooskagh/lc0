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
#include <gtest/gtest.h>

#include <atomic>
#include <cstddef>
#include <limits>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "search/lc5/policies/puct.h"

namespace lczero::lc5 {
namespace {

Move M(File from, File to) {
  return Move::White(Square(from, kRank2), Square(to, kRank3));
}

struct TestPolicy : PuctPolicy<TestPolicy> {
  static BackupValue MakeLeafParentBackup(const Node<TestPolicy>& node,
                                          const VisitValue& value,
                                          float sample_weight,
                                          bool /*is_repetition*/) {
    return {.value = value.Parent(),
            .bounds = node.stats.bounds.Parent(),
            .weight = sample_weight};
  }

  static BackupValue BackupThroughEdge(Node<TestPolicy>& node,
                                       EdgeStats& edge_stats,
                                       const BackupValue& backup,
                                       const Params& /*params*/) {
    node.stats.Add(backup.value);
    edge_stats.Add(backup.value);
    TightenEdgeBounds(node, edge_stats, backup.bounds);
    return {.value = backup.value.Parent(),
            .bounds = node.stats.bounds.Parent(),
            .weight = backup.weight};
  }
};

using Graph = GameGraph<TestPolicy>;
using BatchSelectResult = lc5::BatchSelectResult<TestPolicy>;
using BatchEdgePick = lc5::BatchEdgePick<TestPolicy>;
static_assert(std::is_trivially_copyable_v<TriedEdge<TestPolicy>>);
static_assert(sizeof(TriedEdge<TestPolicy>) == 28);
static_assert(sizeof(Node<TestPolicy>) == 56);
static_assert(sizeof(std::pair<const NodeKey, Node<TestPolicy>>) == 64);
static_assert(!std::is_default_constructible_v<Node<TestPolicy>>);
static_assert(!std::is_copy_constructible_v<Node<TestPolicy>>);
static_assert(!std::is_copy_assignable_v<Node<TestPolicy>>);
static_assert(std::is_nothrow_move_constructible_v<Node<TestPolicy>>);
static_assert(std::is_nothrow_move_assignable_v<Node<TestPolicy>>);

template <typename G>
bool HasNode(const G& graph, NodeKey key) {
  return graph.ReadNode(key, [](const auto&) {});
}

uint32_t NodeVisits(const Graph& graph, NodeKey key) {
  return graph
      .ReadNode(key, [](const Graph::Node& node) { return node.stats.visits; })
      .value_or(0);
}

BatchSelectResult SelectForBatch(Graph& graph, NodeKey key,
                                 const TestPolicy::Params& params,
                                 bool is_stop_at_proven,
                                 std::vector<BatchEdgePick>& picks,
                                 int visits = 1) {
  int max_limit = std::numeric_limits<int>::max();
  return graph.SelectEdgesForBatch(key, params, is_stop_at_proven,
                                   /*incoming_edge_stats=*/std::nullopt,
                                   std::numeric_limits<uint64_t>::max(), visits,
                                   max_limit, picks);
}

uint64_t FpOf(std::string_view fen) {
  return MakeReachabilityFingerprint(Position::FromFen(fen).GetBoard());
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

TEST(Lc5GraphTest, PackedPriorComparisonMatchesFloatOrderAndCanonicalizes) {
  // Non-positive and NaN inputs canonicalize to +0.0 (bits == 0).
  const PackedPrior zero(0.0f);
  EXPECT_EQ(zero.bits, 0u);
  EXPECT_EQ(PackedPrior(-0.0f), zero);
  EXPECT_EQ(PackedPrior(-0.0f).bits, 0u);
  EXPECT_EQ(PackedPrior(-1e-7f), zero);
  EXPECT_EQ(PackedPrior(-1.0f), zero);
  EXPECT_EQ(PackedPrior(std::numeric_limits<float>::quiet_NaN()), zero);

  // Strictly increasing samples spanning zero, subnormals, normals, and 1.0.
  const std::vector<float> ascending = {
      0.0f,   1e-7f,  1e-6f,  5e-5f,  6.1e-5f, 1e-4f, 1e-3f,
      0.01f,  0.1f,   0.25f,  0.5f,   0.75f,   1.0f,
  };
  for (size_t i = 0; i < ascending.size(); ++i) {
    const PackedPrior a(ascending[i]);
    const float fa = float(a);
    for (size_t j = 0; j < ascending.size(); ++j) {
      const PackedPrior b(ascending[j]);
      const float fb = float(b);
      EXPECT_EQ(a == b, fa == fb);
      EXPECT_EQ(a != b, fa != fb);
      EXPECT_EQ(a < b, fa < fb);
      EXPECT_EQ(a <= b, fa <= fb);
      EXPECT_EQ(a > b, fa > fb);
      EXPECT_EQ(a >= b, fa >= fb);
    }
  }

  // Ties (distinct floats quantizing to the same fp16) compare equal and break
  // ties by ascending move encoding in PreferOnTie.
  const PackedPrior p1(0.5f);
  const PackedPrior p2(0.5001f);
  ASSERT_EQ(p1, p2);
  const LegalEdge low_move{.move = M(kFileA, kFileA), .prior = p1};
  const LegalEdge high_move{.move = M(kFileH, kFileH), .prior = p2};
  EXPECT_TRUE(PreferOnTie(low_move, high_move));
  EXPECT_FALSE(PreferOnTie(high_move, low_move));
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

TEST(Lc5ValueTest, GameResultBoundsExactParentAndTighten) {
  const GameResultBounds unknown{};
  const GameResultBounds win3 = GameResultBounds::Exact(1.0f, 3.0f);
  const GameResultBounds win5 = GameResultBounds::Exact(1.0f, 5.0f);
  const GameResultBounds draw2 = GameResultBounds::Exact(0.0f, 2.0f);
  const GameResultBounds loss4 = GameResultBounds::Exact(-1.0f, 4.0f);

  EXPECT_FALSE(unknown.Proven());
  EXPECT_TRUE(win3.Proven());
  EXPECT_EQ(win3, (GameResultBounds{.lower = 1, .upper = 1, .plies = 3}));
  EXPECT_EQ(draw2, (GameResultBounds{.lower = 0, .upper = 0, .plies = 2}));
  EXPECT_EQ(loss4, (GameResultBounds{.lower = -1, .upper = -1, .plies = 4}));
  // Exact clamps plies to [0, 255].
  EXPECT_EQ(GameResultBounds::Exact(1.0f, -5.0f).plies, 0u);
  EXPECT_EQ(GameResultBounds::Exact(1.0f, 999.0f).plies, 255u);

  // Parent flips bounds, keeps plies=0 when unproven, and saturates at 255.
  EXPECT_EQ((GameResultBounds{.lower = 0, .upper = 1, .plies = 9}).Parent(),
            (GameResultBounds{.lower = -1, .upper = 0, .plies = 0}));
  EXPECT_EQ(win3.Parent(),
            (GameResultBounds{.lower = -1, .upper = -1, .plies = 4}));
  EXPECT_EQ((GameResultBounds{.lower = 1, .upper = 1, .plies = 255}).Parent(),
            (GameResultBounds{.lower = -1, .upper = -1, .plies = 255}));

  // Unproven + unproven narrows interval and can intersect to a proven draw.
  const GameResultBounds non_loss{.lower = 0, .upper = 1, .plies = 0};
  const GameResultBounds non_win{.lower = -1, .upper = 0, .plies = 0};
  EXPECT_EQ(unknown.Tighten(non_loss), non_loss);
  EXPECT_EQ(non_loss.Tighten(non_win),
            (GameResultBounds{.lower = 0, .upper = 0, .plies = 0}));

  // Unproven + proven adopts the proven bound and its plies; proven + looser
  // keeps `*this` unchanged.
  EXPECT_EQ(unknown.Tighten(win3), win3);
  EXPECT_EQ(non_loss.Tighten(win3), win3);
  EXPECT_EQ(win3.Tighten(unknown), win3);
  EXPECT_EQ(win3.Tighten(non_loss), win3);

  // Both proven with the same outcome keep the shorter distance.
  EXPECT_EQ(win5.Tighten(win3), win3);
  EXPECT_EQ(win3.Tighten(win5), win3);

  // Conflicting bounds leave `*this` unchanged.
  EXPECT_EQ(win3.Tighten(loss4), win3);
  EXPECT_EQ(loss4.Tighten(win3), loss4);
  EXPECT_EQ(non_loss.Tighten(loss4), non_loss);
}

TEST(Lc5GraphTest, TerminalHelpersAndDetectTerminal) {
  EXPECT_EQ(TerminalValue(TerminalKind::kCheckmate).q, -1.0f);
  EXPECT_EQ(TerminalValue(TerminalKind::kCheckmate).d, 0.0f);
  EXPECT_EQ(TerminalValue(TerminalKind::kCheckmate).m, 0.0f);
  for (const TerminalKind draw_kind :
       {TerminalKind::kStalemate, TerminalKind::kRule50,
        TerminalKind::kRepetition, TerminalKind::kInsufficientMaterial}) {
    const VisitValue value = TerminalValue(draw_kind);
    EXPECT_EQ(value.q, 0.0f);
    EXPECT_EQ(value.d, 1.0f);
    EXPECT_EQ(value.m, 0.0f);
  }

  EXPECT_FALSE(IsExact(TerminalKind::kNonTerminal));
  EXPECT_FALSE(IsExact(TerminalKind::kRepetition));
  EXPECT_TRUE(IsExact(TerminalKind::kCheckmate));
  EXPECT_TRUE(IsExact(TerminalKind::kStalemate));
  EXPECT_TRUE(IsExact(TerminalKind::kRule50));
  EXPECT_TRUE(IsExact(TerminalKind::kInsufficientMaterial));

  EXPECT_FALSE(IsDrawByRule(TerminalKind::kNonTerminal));
  EXPECT_FALSE(IsDrawByRule(TerminalKind::kCheckmate));
  EXPECT_FALSE(IsDrawByRule(TerminalKind::kStalemate));
  EXPECT_TRUE(IsDrawByRule(TerminalKind::kRule50));
  EXPECT_TRUE(IsDrawByRule(TerminalKind::kRepetition));
  EXPECT_TRUE(IsDrawByRule(TerminalKind::kInsufficientMaterial));

  // Normal non-terminal position populates legal moves regardless of `is_root`.
  const Position start = Position::FromFen(ChessBoard::kStartposFen);
  for (const bool is_root : {false, true}) {
    const NodeEval eval = DetectTerminal(start, is_root);
    EXPECT_EQ(eval.terminal, TerminalKind::kNonTerminal);
    EXPECT_EQ(eval.moves.size(), 20u);
  }

  // Checkmate and stalemate are terminal even at the root.
  const Position checkmate =
      Position::FromFen("7k/6Q1/5K2/8/8/8/8/8 b - - 0 1");
  for (const bool is_root : {false, true}) {
    const NodeEval eval = DetectTerminal(checkmate, is_root);
    EXPECT_EQ(eval.terminal, TerminalKind::kCheckmate);
    EXPECT_TRUE(eval.moves.empty());
    EXPECT_EQ(eval.leaf.q, -1.0f);
    EXPECT_EQ(eval.leaf.d, 0.0f);
  }

  const Position stalemate =
      Position::FromFen("7k/5Q2/6K1/8/8/8/8/8 b - - 0 1");
  for (const bool is_root : {false, true}) {
    const NodeEval eval = DetectTerminal(stalemate, is_root);
    EXPECT_EQ(eval.terminal, TerminalKind::kStalemate);
    EXPECT_TRUE(eval.moves.empty());
    EXPECT_EQ(eval.leaf.q, 0.0f);
    EXPECT_EQ(eval.leaf.d, 1.0f);
  }

  // Draws by rule short-circuit below the root, but stay expandable at root.
  const Position bare_kings =
      Position::FromFen("4k3/8/8/8/8/8/8/4K3 w - - 0 1");
  const NodeEval bare_child = DetectTerminal(bare_kings, /*is_root=*/false);
  EXPECT_EQ(bare_child.terminal, TerminalKind::kInsufficientMaterial);
  EXPECT_TRUE(bare_child.moves.empty());
  EXPECT_EQ(bare_child.leaf.d, 1.0f);
  const NodeEval bare_root = DetectTerminal(bare_kings, /*is_root=*/true);
  EXPECT_EQ(bare_root.terminal, TerminalKind::kNonTerminal);
  EXPECT_FALSE(bare_root.moves.empty());

  const Position rule50_99 =
      Position::FromFen("4k3/8/8/8/8/8/4Q3/4K3 w - - 99 60");
  EXPECT_EQ(DetectTerminal(rule50_99, /*is_root=*/false).terminal,
            TerminalKind::kNonTerminal);
  const Position rule50_100 =
      Position::FromFen("4k3/8/8/8/8/8/4Q3/4K3 w - - 100 60");
  const NodeEval rule50_child = DetectTerminal(rule50_100, /*is_root=*/false);
  EXPECT_EQ(rule50_child.terminal, TerminalKind::kRule50);
  EXPECT_TRUE(rule50_child.moves.empty());
  const NodeEval rule50_root = DetectTerminal(rule50_100, /*is_root=*/true);
  EXPECT_EQ(rule50_root.terminal, TerminalKind::kNonTerminal);
  EXPECT_FALSE(rule50_root.moves.empty());

  // 2-fold repetition stays non-terminal; 3-fold is terminal only below root.
  Position two_fold = start;
  two_fold.SetRepetitions(/*repetitions=*/1, /*cycle_length=*/4);
  EXPECT_EQ(DetectTerminal(two_fold, /*is_root=*/false).terminal,
            TerminalKind::kNonTerminal);
  Position three_fold = start;
  three_fold.SetRepetitions(/*repetitions=*/2, /*cycle_length=*/4);
  const NodeEval rep_child = DetectTerminal(three_fold, /*is_root=*/false);
  EXPECT_EQ(rep_child.terminal, TerminalKind::kRepetition);
  EXPECT_TRUE(rep_child.moves.empty());
  const NodeEval rep_root = DetectTerminal(three_fold, /*is_root=*/true);
  EXPECT_EQ(rep_root.terminal, TerminalKind::kNonTerminal);
  EXPECT_EQ(rep_root.moves.size(), 20u);

  // Reusing a NodeEval across leaves must clear stale error values for both
  // non-terminal and terminal positions.
  NodeEval reused;
  reused.error = 0.42f;
  DetectTerminal(start, /*is_root=*/false, reused);
  EXPECT_EQ(reused.terminal, TerminalKind::kNonTerminal);
  EXPECT_EQ(reused.error, 0.0f);
  reused.error = 0.75f;
  DetectTerminal(checkmate, /*is_root=*/false, reused);
  EXPECT_EQ(reused.terminal, TerminalKind::kCheckmate);
  EXPECT_EQ(reused.error, 0.0f);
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
                             return node.reachability_fp();
                           }),
            std::nullopt);
  EXPECT_FALSE(was_called);

  ASSERT_TRUE(graph.InsertNode(present,
                               {.leaf = {.q = 0.25f, .d = 0.5f, .m = 4.0f},
                                .moves = {M(kFileA, kFileA)},
                                .priors = {1.0f}},
                               /*reachability_fp=*/9));

  EXPECT_TRUE(graph.ReadNode(present, [&](const Graph::Node& node) {
    was_called = true;
    EXPECT_EQ(node.reachability_fp(), 9u);
    EXPECT_EQ(node.edges().size(), 1u);
  }));
  EXPECT_TRUE(was_called);
  EXPECT_EQ(graph.ReadNode(present, &Graph::Node::reachability_fp),
            uint64_t{9});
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

  const uint64_t fp_start = FpOf(ChessBoard::kStartposFen);
  const uint64_t fp_e4 =
      FpOf("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1");
  EXPECT_FALSE(HasNode(graph, key));
  EXPECT_EQ(NodeVisits(graph, key), 0u);
  EXPECT_TRUE(graph.InsertNode(key, eval, fp_start));
  EXPECT_TRUE(HasNode(graph, key));
  EXPECT_EQ(NodeVisits(graph, key), 1u);
  std::vector<BatchEdgePick> picks;
  ASSERT_EQ(SelectForBatch(graph, key, TestParams(), false, picks).status,
            BatchSelectResult::kEdgesPicked);
  ASSERT_EQ(picks.size(), 1u);
  graph.BackupThroughEdgeByIndex(key, picks[0].edge_index, {0.25f, 0.5f, 3.0f});
  EXPECT_EQ(NodeVisits(graph, key), 2u);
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

  const std::atomic<bool> is_stopping{false};
  const auto evicted =
      graph.EvictUnreachableNodes(/*keep=*/NodeKey{999}, fp_e4, is_stopping);
  ASSERT_EQ(evicted.evicted_count, 1u);
  EXPECT_TRUE(evicted.is_completed);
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

TEST(Lc5GraphTest, SelectionResolvesMaterializedTerminalInPlace) {
  Graph graph;
  const NodeKey key{123};
  graph.InsertNode(key, NodeEval{.terminal = TerminalKind::kCheckmate,
                                 .leaf = TerminalValue(TerminalKind::kCheckmate),
                                 .moves = {},
                                 .priors = {}});
  EXPECT_EQ(graph.ReadNode(key, &Graph::Node::terminal),
            TerminalKind::kCheckmate);
  EXPECT_EQ(NodeVisits(graph, key), 1u);
  std::vector<BatchEdgePick> picks;
  const auto terminal = SelectForBatch(graph, key, TestParams(), false, picks);
  EXPECT_EQ(terminal.status, BatchSelectResult::kNodeTerminal);
  EXPECT_FLOAT_EQ(terminal.backup.value.q, 1.0f);
  EXPECT_FLOAT_EQ(terminal.backup.value.d, 0.0f);
  EXPECT_FLOAT_EQ(terminal.backup.value.m, 1.0f);
  EXPECT_EQ(terminal.backup.bounds,
            (GameResultBounds{.lower = 1, .upper = 1, .plies = 1}));
  EXPECT_EQ(NodeVisits(graph, key), 2u);
  EXPECT_EQ(graph.ReadNode(key, &Graph::Node::in_flight), 0u);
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
  // Selecting the checkmate child updates it in place and returns the proven
  // parent-frame backup.
  std::vector<BatchEdgePick> picks;
  ASSERT_EQ(SelectForBatch(graph, parent, TestParams(), false, picks).status,
            BatchSelectResult::kEdgesPicked);
  ASSERT_EQ(picks.size(), 1u);
  ASSERT_EQ(picks[0].move, move);
  const auto from_child =
      SelectForBatch(graph, child, TestParams(), false, picks);
  ASSERT_EQ(from_child.status, BatchSelectResult::kNodeTerminal);
  EXPECT_EQ(from_child.backup.bounds,
            (GameResultBounds{.lower = 1, .upper = 1, .plies = 1}));
  const auto up = graph.BackupThroughEdgeByIndex(parent, picks[0].edge_index,
                                                 from_child.backup);
  EXPECT_EQ(up.bounds,
            (GameResultBounds{.lower = -1, .upper = -1, .plies = 2}));
  EXPECT_EQ(graph.ReadNode(parent,
                           [](const Graph::Node& n) { return n.stats.bounds; }),
            (GameResultBounds{.lower = 1, .upper = 1, .plies = 1}));

  // A proven node stops selection only with StickyEndgames and when asked,
  // updating the proven node in place without adding reservations.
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
  const uint32_t visits_before = NodeVisits(graph, parent);
  const auto proven = select(true);
  EXPECT_EQ(proven.status, BatchSelectResult::kNodeProven);
  EXPECT_FLOAT_EQ(proven.backup.value.q, -1.0f);
  EXPECT_FLOAT_EQ(proven.backup.value.d, 0.0f);
  EXPECT_FLOAT_EQ(proven.backup.value.m, 2.0f);
  EXPECT_EQ(proven.backup.bounds,
            (GameResultBounds{.lower = -1, .upper = -1, .plies = 2}));
  EXPECT_EQ(NodeVisits(graph, parent), visits_before + 1);
  EXPECT_EQ(graph.ReadNode(
                parent,
                [](const Graph::Node& n) { return n.tried()[0].in_flight(); }),
            0u);
}

TEST(Lc5GraphTest, SizeCountsEvalInsertionAndSuccessfulErasure) {
  Graph graph;
  const NodeKey key{123};
  const NodeEval eval{.moves = {M(kFileA, kFileA)}, .priors = {1.0f}};
  const uint64_t fp_start = FpOf(ChessBoard::kStartposFen);
  const uint64_t fp_e4 =
      FpOf("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1");
  const std::atomic<bool> is_stopping{false};
  EXPECT_TRUE(graph.InsertNode(key, eval, fp_start));
  EXPECT_EQ(graph.Size(), 1u);
  EXPECT_FALSE(graph.InsertNode(key, eval, fp_start));
  EXPECT_EQ(graph.Size(), 1u);
  EXPECT_EQ(graph.EvictUnreachableNodes(key, fp_e4, is_stopping).evicted_count,
            0u);
  EXPECT_EQ(graph.Size(), 1u);
  EXPECT_EQ(graph.EvictUnreachableNodes(NodeKey{999}, fp_e4, is_stopping)
                .evicted_count,
            1u);
  EXPECT_EQ(graph.Size(), 0u);
  EXPECT_EQ(graph.EvictUnreachableNodes(NodeKey{999}, fp_e4, is_stopping)
                .evicted_count,
            0u);
  EXPECT_EQ(graph.Size(), 0u);
  EXPECT_TRUE(graph.InsertNode(key, eval, fp_start));
  EXPECT_EQ(graph.Size(), 1u);
  EXPECT_TRUE(graph.InsertNode(NodeKey{456}, eval, fp_start));
  EXPECT_EQ(graph.Size(), 2u);
  EXPECT_EQ(graph.EvictUnreachableNodes(key, fp_e4, is_stopping).evicted_count,
            1u);
  EXPECT_EQ(graph.Size(), 1u);
}

TEST(Lc5GraphTest, ClearResetsSizeAndAllowsReuse) {
  Graph graph;
  const uint64_t fp_start = FpOf(ChessBoard::kStartposFen);
  const uint64_t fp_e4 =
      FpOf("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1");
  const std::atomic<bool> is_stopping{false};
  graph.Clear();
  EXPECT_EQ(graph.Size(), 0u);
  NodeEval eval{.moves = {M(kFileA, kFileA)}, .priors = {1.0f}};
  for (uint64_t hash = 0; hash < 32; ++hash) {
    graph.InsertNode(NodeKey{hash}, eval, fp_start);
  }
  EXPECT_EQ(graph.Size(), 32u);
  graph.Clear();
  EXPECT_EQ(graph.Size(), 0u);
  EXPECT_EQ(graph.EvictUnreachableNodes(NodeKey{999}, fp_e4, is_stopping)
                .evicted_count,
            0u);
  graph.Clear();
  EXPECT_EQ(graph.Size(), 0u);
  EXPECT_TRUE(graph.InsertNode(NodeKey{0}, eval, fp_start));
  EXPECT_EQ(graph.Size(), 1u);
  graph.InsertNode(NodeKey{1}, eval, fp_start);
  EXPECT_EQ(graph.Size(), 2u);
  EXPECT_EQ(
      graph.EvictUnreachableNodes(NodeKey{1}, fp_e4, is_stopping).evicted_count,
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

TEST(Lc5GraphTest, BackupThroughEdgeCommitsNodeAndEdgeSums) {
  Graph graph;
  NodeKey key{456};
  Move move = M(kFileA, kFileA);
  graph.InsertNode(key, {.leaf = {.q = 0.25f, .d = 0.5f, .m = 3.0f},
                         .moves = {move},
                         .priors = {1.0f}});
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
    EXPECT_EQ(node.stats.visits, 2u);
    EXPECT_FLOAT_EQ(node.stats.Q(), -0.125f);
    EXPECT_FLOAT_EQ(node.stats.D(), 0.375f);
    EXPECT_FLOAT_EQ(node.stats.M(), 3.5f);
    EXPECT_EQ(TriedAt(node, 0).stats.visits, 1u);
    EXPECT_EQ(TriedAt(node, 0).in_flight(), 0u);
    EXPECT_FLOAT_EQ(TriedAt(node, 0).stats.Q(), -0.5f);
    EXPECT_FLOAT_EQ(TriedAt(node, 0).stats.D(), 0.25f);
    EXPECT_FLOAT_EQ(TriedAt(node, 0).stats.M(), 4.0f);
  }));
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

TEST(Lc5GraphTest, EvictUnreachableNodesSkipsReservedNodes) {
  Graph graph;
  const auto params = TestParams();
  const uint64_t fp_start = FpOf(ChessBoard::kStartposFen);
  const uint64_t fp_e4 =
      FpOf("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1");
  const NodeKey reserved{2}, idle{4};
  for (const NodeKey key : {reserved, idle}) {
    graph.InsertNode(key, {.moves = {M(kFileA, kFileA)}, .priors = {1.0f}},
                     fp_start);
  }
  std::vector<BatchEdgePick> picks;
  ASSERT_EQ(SelectForBatch(graph, idle, params, false, picks).status,
            BatchSelectResult::kEdgesPicked);
  graph.BackupThroughEdgeByIndex(idle, picks[0].edge_index, {});
  ASSERT_EQ(SelectForBatch(graph, reserved, params, false, picks).status,
            BatchSelectResult::kEdgesPicked);
  EXPECT_EQ(graph.ReadNode(reserved, &Graph::Node::in_flight), 1u);
  const std::atomic<bool> is_stopping{false};
  const auto evicted =
      graph.EvictUnreachableNodes(/*keep=*/NodeKey{999}, fp_e4, is_stopping);
  EXPECT_EQ(evicted.evicted_count, 1u);
  EXPECT_TRUE(evicted.is_completed);
  EXPECT_FALSE(HasNode(graph, idle));
  EXPECT_TRUE(HasNode(graph, reserved));
  EXPECT_EQ(graph.Size(), 1u);
}

TEST(Lc5GraphTest, EvictUnreachableNodesErasesInPlaceAndProtectsKeep) {
  Graph graph;
  const NodeEval eval{.moves = {M(kFileA, kFileA)}, .priors = {1.0f}};
  const uint64_t fp_start = FpOf(ChessBoard::kStartposFen);
  const uint64_t fp_e4 =
      FpOf("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1");
  const NodeKey keep{1}, one_visit{2}, multi_visit{3};
  ASSERT_TRUE(graph.InsertNode(keep, eval, fp_start));
  ASSERT_TRUE(graph.InsertNode(one_visit, eval, fp_start));
  ASSERT_TRUE(graph.InsertNode(multi_visit, eval, fp_start));
  std::vector<BatchEdgePick> picks;
  ASSERT_EQ(
      SelectForBatch(graph, multi_visit, TestParams(), false, picks).status,
      BatchSelectResult::kEdgesPicked);
  graph.BackupThroughEdgeByIndex(multi_visit, picks[0].edge_index, {});

  const std::atomic<bool> is_stopping{false};
  const auto evicted = graph.EvictUnreachableNodes(keep, fp_e4, is_stopping);
  EXPECT_EQ(evicted.evicted_count, 2u);
  EXPECT_TRUE(evicted.is_completed);
  EXPECT_FALSE(HasNode(graph, one_visit));
  EXPECT_FALSE(HasNode(graph, multi_visit));
  EXPECT_TRUE(HasNode(graph, keep));
  EXPECT_EQ(graph.Size(), 1u);
}

TEST(Lc5GraphTest, ReachabilityFingerprintZeroFalseNegativesAndPrecision) {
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
      // Chess960 with asymmetric non-standard rook files and all castling
      // rights immediately legal for both sides.
      "r1k1r3/pppppppp/8/8/8/8/PPPPPPPP/1RK2R2 w BFae - 0 1",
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
  const uint64_t pawn_fp = FpOf("4k3/P7/8/8/8/8/8/4K3 w - - 0 1");
  const uint64_t promo_q = FpOf("Q3k3/8/8/8/8/8/8/4K3 b - - 0 1");
  const uint64_t promo_b = FpOf("B3k3/8/8/8/8/8/8/4K3 b - - 0 1");
  EXPECT_TRUE(MayReach(pawn_fp, promo_q));
  EXPECT_TRUE(MayReach(pawn_fp, promo_b));
  EXPECT_FALSE(MayReach(promo_q, pawn_fp));

  // Precision checks:
  // 1. Opening home-rank pawns (`1. e4` vs `1. d4`, and `1. e4...2. d4` vs
  // `c4`).
  const uint64_t e4 =
      FpOf("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1");
  const uint64_t d4 =
      FpOf("rnbqkbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBQKBNR b KQkq - 0 1");
  const uint64_t e4_d4 =
      FpOf("rnbqkbnr/pppp1ppp/8/4p3/3PP3/8/PPP2PPP/RNBQKBNR b KQkq - 0 2");
  const uint64_t c4 =
      FpOf("rnbqkbnr/pppppppp/8/8/2P5/8/PP1PPPPP/RNBQKBNR b KQkq - 0 1");
  EXPECT_FALSE(MayReach(e4, d4));
  EXPECT_FALSE(MayReach(d4, e4));
  EXPECT_FALSE(MayReach(e4_d4, c4));

  // 2. Late-game rank-3..6 pawn push tie-breaker (`e4-e5` vs `a4-a5`).
  const uint64_t e5_push = FpOf("4k3/8/8/4P3/P7/8/8/4K3 b - - 0 1");
  const uint64_t a5_push = FpOf("4k3/8/8/P7/4P3/8/8/4K3 b - - 0 1");
  EXPECT_FALSE(MayReach(e5_push, a5_push));

  // 3. Cross-move major-vs-minor trade separation (`w_majors`).
  const uint64_t lost_q_and_pushed =
      FpOf("4k3/8/8/8/P7/8/1PPPPPPP/RNB1KBNR b KQ - 0 1");
  const uint64_t lost_n = FpOf("4k3/8/8/8/8/8/PPPPPPPP/R1BQKBNR b KQ - 0 1");
  EXPECT_FALSE(MayReach(lost_q_and_pushed, lost_n));

  // 4. Pawnless unary piece-type separation (light vs dark bishop, B vs N).
  const uint64_t pl_bl = FpOf("4k3/8/8/8/8/8/8/3RKB2 w - - 0 1");
  const uint64_t pl_bd = FpOf("4k3/8/8/8/8/8/8/2B1KR2 w - - 0 1");
  const uint64_t pl_n = FpOf("4k3/8/8/8/8/8/8/3RKN2 w - - 0 1");
  EXPECT_FALSE(MayReach(pl_bl, pl_bd));
  EXPECT_FALSE(MayReach(pl_bl, pl_n));
  EXPECT_TRUE(MayReach(pl_bl, FpOf("4k3/8/8/8/8/8/8/4KB2 w - - 0 1")));

  // 5. Castling rights loss.
  const uint64_t no_castle = FpOf("4k3/8/8/8/8/8/8/R3K2R w - - 0 1");
  const uint64_t has_castle = FpOf("4k3/8/8/8/8/8/8/R3K2R w KQ - 0 1");
  EXPECT_FALSE(MayReach(no_castle, has_castle));
  EXPECT_TRUE(MayReach(has_castle, no_castle));

  // 6. Custom FEN exceeding 8 pawns returns wildcard (conservatively
  // reachable).
  const uint64_t custom_9p = FpOf("4k3/8/8/8/8/P7/PPPPPPPP/4K3 w - - 0 1");
  EXPECT_EQ(custom_9p, kWildcardReachabilityFp);
  EXPECT_TRUE(MayReach(e4, custom_9p));
  EXPECT_TRUE(MayReach(custom_9p, e4));
}

TEST(Lc5GraphTest, EvictUnreachableNodesSweepsAcrossAllShards) {
  Graph graph;
  const NodeEval eval{.moves = {M(kFileA, kFileA)}, .priors = {1.0f}};
  const uint64_t fp_start = FpOf(ChessBoard::kStartposFen);
  const uint64_t fp_e4 =
      FpOf("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1");

  constexpr uint64_t kDeadCount = 4096;
  constexpr uint64_t kLiveCount = 1024;
  for (uint64_t i = 0; i < kDeadCount; ++i) {
    ASSERT_TRUE(graph.InsertNode(NodeKey{i}, eval, fp_start));
  }
  for (uint64_t i = 0; i < kLiveCount; ++i) {
    ASSERT_TRUE(graph.InsertNode(NodeKey{kDeadCount + i}, eval, fp_e4));
  }

  const std::atomic<bool> is_stopping{false};
  const auto evicted = graph.EvictUnreachableNodes(/*keep=*/NodeKey{kDeadCount},
                                                   fp_e4, is_stopping);
  EXPECT_EQ(evicted.evicted_count, kDeadCount);
  EXPECT_TRUE(evicted.is_completed);
  EXPECT_EQ(graph.Size(), kLiveCount);

  for (uint64_t i = 0; i < kDeadCount; ++i) {
    EXPECT_FALSE(HasNode(graph, NodeKey{i}));
  }
  for (uint64_t i = 0; i < kLiveCount; ++i) {
    EXPECT_TRUE(HasNode(graph, NodeKey{kDeadCount + i}));
  }
}

TEST(Lc5GraphTest, EvictUnreachableNodesSweepsAndRespectsStopFlag) {
  Graph graph;
  const NodeEval eval{.moves = {M(kFileA, kFileA)}, .priors = {1.0f}};
  const uint64_t fp_start = FpOf(ChessBoard::kStartposFen);
  const uint64_t fp_e4 =
      FpOf("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1");
  constexpr size_t kDeadCount = 100;
  for (uint64_t i = 0; i < kDeadCount; ++i) {
    ASSERT_TRUE(graph.InsertNode(NodeKey{i}, eval, fp_start));
  }
  const NodeKey live{9999};
  ASSERT_TRUE(graph.InsertNode(live, eval, fp_e4));

  std::atomic<bool> is_stopping{true};
  const auto stopped = graph.EvictUnreachableNodes(live, fp_e4, is_stopping);
  EXPECT_EQ(stopped.evicted_count, 0u);
  EXPECT_FALSE(stopped.is_completed);
  EXPECT_EQ(graph.Size(), kDeadCount + 1);

  is_stopping.store(false);
  const auto resumed = graph.EvictUnreachableNodes(live, fp_e4, is_stopping);
  EXPECT_EQ(resumed.evicted_count, kDeadCount);
  EXPECT_TRUE(resumed.is_completed);
  EXPECT_EQ(graph.Size(), 1u);
  EXPECT_TRUE(HasNode(graph, live));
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
    static BackupValue MakeLeafParentBackup(const Node<NonPrefixPolicy>& node,
                                            const VisitValue& value,
                                            float sample_weight,
                                            bool /*is_repetition*/) {
      return {.value = value.Parent(),
              .bounds = node.stats.bounds.Parent(),
              .weight = sample_weight};
    }
    static BackupValue BackupThroughEdge(Node<NonPrefixPolicy>& node,
                                         EdgeStats& edge_stats,
                                         const BackupValue& backup,
                                         const Params& /*params*/) {
      node.stats.Add(backup.value);
      edge_stats.Add(backup.value);
      return {.value = backup.value.Parent(),
              .bounds = node.stats.bounds.Parent(),
              .weight = backup.weight};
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
  const auto sel =
      graph.SelectEdgesForBatch(key, TestParams(), /*is_stop_at_proven=*/false,
                                /*incoming_edge_stats=*/std::nullopt,
                                std::numeric_limits<uint64_t>::max(),
                                /*visits_to_distribute=*/1, max_limit, picks);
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
  // on `ValueStats` or `VisitValue` fields (`visits`, `bounds`, `q`, etc.).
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

    static NodeStats MakeNodeStats(const NodeEval& eval,
                                   const Params& /*params*/) {
      return {.sample_count = 1, .is_pinned = IsExact(eval.terminal)};
    }
    static BackupValue BackupTerminal(Node<CustomPolicy>& node,
                                      const Params& /*params*/) {
      ++node.stats.sample_count;
      return {.is_pin = node.stats.is_pinned};
    }
    static std::optional<BackupValue> TryBackupProven(
        Node<CustomPolicy>& /*node*/, const Params& /*params*/) {
      return std::nullopt;
    }
    static std::optional<BackupValue> GetDivergentChildBackup(
        const Node<CustomPolicy>& /*node*/,
        const EdgeStats& /*incoming_edge_stats*/, const Params& /*params*/) {
      return std::nullopt;
    }
    static BackupValue BackupThroughEdge(Node<CustomPolicy>& node,
                                         EdgeStats& edge_stats,
                                         const BackupValue& backup,
                                         const Params& /*params*/) {
      ++node.stats.sample_count;
      ++edge_stats.traversal_count;
      node.stats.is_pinned |= backup.is_pin;
      return backup;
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
  const NodeKey terminal_key{2};
  const uint64_t fp_start = FpOf(ChessBoard::kStartposFen);
  const uint64_t fp_e4 =
      FpOf("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1");
  const auto sample_count = [&](NodeKey key) {
    return graph
        .ReadNode(key, [](const Node<CustomPolicy>& node) {
          return node.stats.sample_count;
        })
        .value_or(0);
  };
  ASSERT_TRUE(
      graph.InsertNode(pinned_key, {.moves = {m0}, .priors = {1.0f}}, fp_e4));
  ASSERT_TRUE(graph.InsertNode(terminal_key,
                               {.terminal = TerminalKind::kCheckmate,
                                .leaf = TerminalValue(TerminalKind::kCheckmate),
                                .moves = {},
                                .priors = {}},
                               fp_start));
  EXPECT_EQ(sample_count(pinned_key), 1u);

  // First pick on unvisited edge reserves 1 and captures idle incoming stats.
  std::vector<lc5::BatchEdgePick<CustomPolicy>> picks;
  int max_limit = 10;
  ASSERT_EQ(graph
                .SelectEdgesForBatch(pinned_key, {}, false, std::nullopt, 100,
                                     3, max_limit, picks)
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
                .SelectEdgesForBatch(pinned_key, {}, false, std::nullopt, 100,
                                     3, max_limit, picks)
                .status,
            lc5::BatchSelectResult<CustomPolicy>::kEdgesPicked);
  ASSERT_EQ(picks.size(), 1u);
  EXPECT_EQ(picks[0].kind, BatchPickKind::kCollision);
  EXPECT_FALSE(picks[0].incoming_edge_stats.has_value());
  EXPECT_EQ(graph.ReadNode(pinned_key, &Node<CustomPolicy>::in_flight), 1u);

  // Terminal selection updates the leaf in place and returns its custom backup.
  const auto term_sel = graph.SelectEdgesForBatch(
      terminal_key, {}, false, std::nullopt, 100, 1, max_limit, picks);
  EXPECT_EQ(term_sel.status,
            lc5::BatchSelectResult<CustomPolicy>::kNodeTerminal);
  EXPECT_TRUE(term_sel.backup.is_pin);
  EXPECT_EQ(sample_count(terminal_key), 2u);

  graph.BackupThroughEdgeByIndex(pinned_key, 0, term_sel.backup);
  EXPECT_EQ(sample_count(pinned_key), 2u);

  const std::atomic<bool> is_stopping{false};
  const auto evicted =
      graph.EvictUnreachableNodes(/*keep=*/NodeKey{999}, fp_e4, is_stopping);
  EXPECT_EQ(evicted.evicted_count, 1u);
  EXPECT_TRUE(evicted.is_completed);
  EXPECT_TRUE(HasNode(graph, pinned_key));
  EXPECT_FALSE(HasNode(graph, terminal_key));
}

TEST(Lc5GraphTest, SelectEdgesForBatchReturnsDivergedWithoutReserving) {
  struct DivergingPolicy : PuctPolicy<DivergingPolicy> {
    static std::optional<BackupValue> GetDivergentChildBackup(
        const Node<DivergingPolicy>& node, const EdgeStats& incoming_edge_stats,
        const Params& /*params*/) {
      if (node.stats.visits > incoming_edge_stats.visits) {
        return BackupValue{
            .value = VisitValue{.q = node.stats.Q(),
                                .d = node.stats.D(),
                                .m = node.stats.M()}
                         .Parent(),
            .bounds = node.stats.bounds.Parent(),
            .child_visits = node.stats.visits};
      }
      return std::nullopt;
    }
    static BackupValue MakeLeafParentBackup(const Node<DivergingPolicy>& node,
                                            const VisitValue& value,
                                            float sample_weight,
                                            bool /*is_repetition*/) {
      return {.value = value.Parent(),
              .bounds = node.stats.bounds.Parent(),
              .weight = sample_weight};
    }
    static BackupValue BackupThroughEdge(Node<DivergingPolicy>& node,
                                         EdgeStats& edge_stats,
                                         const BackupValue& backup,
                                         const Params& /*params*/) {
      node.stats.Add(backup.value);
      edge_stats.Add(backup.value);
      TightenEdgeBounds(node, edge_stats, backup.bounds);
      return {.value = backup.value.Parent(),
              .bounds = node.stats.bounds.Parent(),
              .weight = backup.weight};
    }
  };

  GameGraph<DivergingPolicy> graph;
  const NodeKey key{77};
  ASSERT_TRUE(graph.InsertNode(
      key, {.leaf = {.q = 0.6f, .d = 0.2f, .m = 10.0f},
            .moves = {M(kFileA, kFileA)},
            .priors = {1.0f}}));

  std::vector<lc5::BatchEdgePick<DivergingPolicy>> picks;
  int max_limit = 100;
  ASSERT_EQ(graph
                .SelectEdgesForBatch(key, TestParams(),
                                     /*is_stop_at_proven=*/false, std::nullopt,
                                     100, 1, max_limit, picks)
                .status,
            lc5::BatchSelectResult<DivergingPolicy>::kEdgesPicked);
  graph.BackupThroughEdgeByIndex(
      key, picks[0].edge_index, {.value = {.q = 0.6f, .d = 0.2f, .m = 10.0f}});

  // No incoming edge stats -> skips divergence check and reserves normally.
  const auto without_incoming = graph.SelectEdgesForBatch(
      key, TestParams(), /*is_stop_at_proven=*/false, std::nullopt, 100, 1,
      max_limit, picks);
  ASSERT_EQ(without_incoming.status,
            lc5::BatchSelectResult<DivergingPolicy>::kEdgesPicked);
  graph.ReleaseEdgeInFlight(key, picks[0].edge_index, 1);

  // Matching incoming edge stats -> not diverged, reserves normally.
  const ValueStats matching{.visits = 2, .q = 0.6f, .d = 0.2f, .m = 10.0f};
  const auto matched = graph.SelectEdgesForBatch(
      key, TestParams(), /*is_stop_at_proven=*/false, matching, 100, 1,
      max_limit, picks);
  ASSERT_EQ(matched.status,
            lc5::BatchSelectResult<DivergingPolicy>::kEdgesPicked);
  graph.ReleaseEdgeInFlight(key, picks[0].edge_index, 1);

  // Stale incoming edge stats -> returns kNodeDiverged with backup value and
  // leaves reservations untouched.
  const ValueStats stale{.visits = 1, .q = 0.0f, .d = 0.0f, .m = 5.0f};
  const auto diverged = graph.SelectEdgesForBatch(
      key, TestParams(), /*is_stop_at_proven=*/false, stale, 100, 1, max_limit,
      picks);
  EXPECT_EQ(diverged.status,
            lc5::BatchSelectResult<DivergingPolicy>::kNodeDiverged);
  EXPECT_FLOAT_EQ(diverged.backup.value.q, -0.6f);
  EXPECT_FLOAT_EQ(diverged.backup.value.d, 0.2f);
  EXPECT_FLOAT_EQ(diverged.backup.value.m, 11.0f);
  EXPECT_EQ(diverged.backup.child_visits, 2u);
  EXPECT_EQ(graph.ReadNode(key, &Node<DivergingPolicy>::in_flight), 0u);
}

TEST(Lc5GraphTest, SelectEdgesForBatchAppliesMixedMultiEdgeReservations) {
  struct MixedPicksPolicy : PuctPolicy<MixedPicksPolicy> {
    static void PickEdgesForBatch(
        const Node<MixedPicksPolicy>& node, const Params& /*params*/,
        int visits_to_distribute, int& /*max_limit_io*/,
        uint64_t /*remaining_playouts*/,
        std::vector<lc5::BatchEdgePick<MixedPicksPolicy>>& picks_out) {
      picks_out.clear();
      if (visits_to_distribute == 1) {
        // Setup helper: claim the next untried edge.
        const uint16_t next_index = static_cast<uint16_t>(node.tried().size());
        picks_out.push_back({.edge_index = next_index,
                             .move = node.edges()[next_index].move,
                             .visit_count = 1,
                             .kind = BatchPickKind::kVisitUnvisited});
        return;
      }
      // Mixed multi-edge batch:
      // - edge 0: visited & idle -> kDescend (reserve 3, capture stats)
      // - edge 1: visited & already in-flight -> kDescend (reserve +2, no cap)
      // - edge 2: unvisited & already in-flight -> kCollision (reserve 0)
      // - edge 3: unvisited beyond `tried_` -> kVisitUnvisited (reserve 1)
      picks_out.push_back({.edge_index = 0,
                           .move = node.edges()[0].move,
                           .visit_count = 3,
                           .kind = BatchPickKind::kDescend});
      picks_out.push_back({.edge_index = 1,
                           .move = node.edges()[1].move,
                           .visit_count = 2,
                           .kind = BatchPickKind::kDescend});
      picks_out.push_back({.edge_index = 2,
                           .move = node.edges()[2].move,
                           .visit_count = 4,
                           .kind = BatchPickKind::kCollision});
      picks_out.push_back({.edge_index = 3,
                           .move = node.edges()[3].move,
                           .visit_count = 5,
                           .kind = BatchPickKind::kVisitUnvisited});
    }
    static BackupValue MakeLeafParentBackup(const Node<MixedPicksPolicy>& node,
                                            const VisitValue& value,
                                            float sample_weight,
                                            bool /*is_repetition*/) {
      return {.value = value.Parent(),
              .bounds = node.stats.bounds.Parent(),
              .weight = sample_weight};
    }
    static BackupValue BackupThroughEdge(Node<MixedPicksPolicy>& node,
                                         EdgeStats& edge_stats,
                                         const BackupValue& backup,
                                         const Params& /*params*/) {
      node.stats.Add(backup.value);
      edge_stats.Add(backup.value);
      return {.value = backup.value.Parent(),
              .bounds = node.stats.bounds.Parent(),
              .weight = backup.weight};
    }
  };

  GameGraph<MixedPicksPolicy> graph;
  const NodeKey key{88};
  ASSERT_TRUE(graph.InsertNode(key, FourEdges()));
  std::vector<lc5::BatchEdgePick<MixedPicksPolicy>> picks;
  int max_limit = 100;

  // Prepare edges 0..2:
  // - edge 0: 1 completed visit, idle (in_flight == 0)
  // - edge 1: 1 completed visit, 1 in-flight
  // - edge 2: 0 completed visits, 1 in-flight
  for (int i = 0; i < 3; ++i) {
    ASSERT_EQ(graph
                  .SelectEdgesForBatch(key, TestParams(), false, std::nullopt,
                                       100, 1, max_limit, picks)
                  .status,
              lc5::BatchSelectResult<MixedPicksPolicy>::kEdgesPicked);
  }
  graph.BackupThroughEdgeByIndex(key, 0, {.value = {.q = 0.25f}});
  graph.BackupThroughEdgeByIndex(key, 1, {.value = {.q = -0.5f}});
  graph.AddEdgeInFlight(key, 1, 1);

  // Trigger the mixed 4-edge batch pick.
  ASSERT_EQ(graph
                .SelectEdgesForBatch(key, TestParams(), false, std::nullopt,
                                     100, 14, max_limit, picks)
                .status,
            lc5::BatchSelectResult<MixedPicksPolicy>::kEdgesPicked);
  ASSERT_EQ(picks.size(), 4u);

  // Edge 0 was idle -> snapshot captured prior stats.
  ASSERT_TRUE(picks[0].incoming_edge_stats.has_value());
  EXPECT_EQ(picks[0].incoming_edge_stats->visits, 1u);
  EXPECT_FLOAT_EQ(picks[0].incoming_edge_stats->Q(), 0.25f);
  // Edge 1 already had in_flight == 1 -> no snapshot.
  EXPECT_FALSE(picks[1].incoming_edge_stats.has_value());
  // Edge 2 is a 0-reservation collision -> no snapshot.
  EXPECT_FALSE(picks[2].incoming_edge_stats.has_value());
  // Edge 3 was newly exposed & idle -> snapshot captured empty stats.
  ASSERT_TRUE(picks[3].incoming_edge_stats.has_value());
  EXPECT_EQ(picks[3].incoming_edge_stats->visits, 0u);

  ASSERT_TRUE(graph.ReadNode(key, [](const Node<MixedPicksPolicy>& node) {
    ASSERT_EQ(node.tried().size(), 4u);
    EXPECT_EQ(node.tried()[0].in_flight(), 3u);
    EXPECT_EQ(node.tried()[1].in_flight(), 3u);
    EXPECT_EQ(node.tried()[2].in_flight(), 1u);
    EXPECT_EQ(node.tried()[3].in_flight(), 1u);
    EXPECT_EQ(node.in_flight(), 8u);
  }));

  graph.ReleaseEdgeInFlight(key, 0, 3);
  graph.ReleaseEdgeInFlight(key, 1, 3);
  graph.ReleaseEdgeInFlight(key, 2, 1);
  graph.ReleaseEdgeInFlight(key, 3, 1);
  EXPECT_EQ(graph.ReadNode(key, &Node<MixedPicksPolicy>::in_flight), 0u);
  graph.Clear();
}

TEST(Lc5GraphTest, EvictUnreachableNodesWildcardAndSparseShardCompaction) {
  Graph graph;
  const NodeEval eval{.moves = {M(kFileA, kFileA)}, .priors = {1.0f}};
  const uint64_t fp_start = FpOf(ChessBoard::kStartposFen);
  const uint64_t fp_e4 =
      FpOf("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1");

  // Populate enough nodes across 1024 shards (~68 per shard on average) so
  // shards grow past 64 buckets and exercise the sparse-shard `rehash(0)` path.
  constexpr uint64_t kDeadCount = 70000;
  for (uint64_t i = 0; i < kDeadCount; ++i) {
    ASSERT_TRUE(graph.InsertNode(NodeKey{i + 1}, eval, fp_start));
  }
  const NodeKey keep{kDeadCount + 1};
  ASSERT_TRUE(graph.InsertNode(keep, eval, fp_e4));
  ASSERT_EQ(graph.Size(), kDeadCount + 1);

  const std::atomic<bool> is_stopping{false};
  // Wildcard root fingerprint must return early without erasing any node.
  const auto wildcard =
      graph.EvictUnreachableNodes(keep, kWildcardReachabilityFp, is_stopping);
  EXPECT_EQ(wildcard.evicted_count, 0u);
  EXPECT_TRUE(wildcard.is_completed);
  EXPECT_EQ(graph.Size(), kDeadCount + 1);

  // Full sweep evicts all dead nodes and compacts sparse shards cleanly.
  const auto swept = graph.EvictUnreachableNodes(keep, fp_e4, is_stopping);
  EXPECT_EQ(swept.evicted_count, kDeadCount);
  EXPECT_TRUE(swept.is_completed);
  EXPECT_EQ(graph.Size(), 1u);
  EXPECT_TRUE(HasNode(graph, keep));
  EXPECT_FALSE(HasNode(graph, NodeKey{1}));

  // Compacted shards remain usable for subsequent insertions.
  ASSERT_TRUE(graph.InsertNode(NodeKey{1}, eval, fp_e4));
  EXPECT_EQ(graph.Size(), 2u);
  graph.Clear();
}

TEST(Lc5GraphTest, EvictUnreachableNodesCompactsAlreadyEmptyBloatedShards) {
  Graph graph;
  const NodeEval draw_eval{.terminal = TerminalKind::kRule50,
                           .leaf = TerminalValue(TerminalKind::kRule50),
                           .moves = {},
                           .priors = {}};
  const NodeEval live_eval{.moves = {M(kFileA, kFileA)}, .priors = {1.0f}};
  const uint64_t fp_e4 =
      FpOf("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1");

  // Grow shards past 64 buckets, then empty them without compaction (modeling
  // an interrupted sweep that erased the last node of a shard before pausing).
  constexpr uint64_t kNodesCount = 70000;
  for (uint64_t i = 0; i < kNodesCount; ++i) {
    ASSERT_TRUE(graph.InsertNode(NodeKey{i + 1}, draw_eval, fp_e4));
  }
  for (uint64_t i = 0; i < kNodesCount; ++i) {
    ASSERT_TRUE(graph.EraseDrawByRuleNode(NodeKey{i + 1}));
  }
  ASSERT_EQ(graph.Size(), 0u);

  // Subsequent sweep must hit and compact the empty bloated shards cleanly.
  const std::atomic<bool> is_stopping{false};
  const auto swept =
      graph.EvictUnreachableNodes(NodeKey{1}, fp_e4, is_stopping);
  EXPECT_EQ(swept.evicted_count, 0u);
  EXPECT_TRUE(swept.is_completed);
  EXPECT_EQ(graph.Size(), 0u);

  // Compacted shards remain usable for subsequent insertions.
  ASSERT_TRUE(graph.InsertNode(NodeKey{1}, live_eval, fp_e4));
  EXPECT_EQ(graph.Size(), 1u);
  EXPECT_TRUE(HasNode(graph, NodeKey{1}));
  graph.Clear();
}

TEST(Lc5GraphTest, EvictUnreachableNodesMidSweepStopAndResume) {
  Graph graph;
  const NodeEval eval{.moves = {M(kFileA, kFileA)}, .priors = {1.0f}};
  const uint64_t fp_start = FpOf(ChessBoard::kStartposFen);
  const uint64_t fp_e4 =
      FpOf("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1");

  // Multiplicative inverse of GameGraph's Fibonacci shard hash mod 2^64, so
  // `make_shard_key(shard, i)` deterministically lands in `shard`.
  constexpr uint64_t kInvFibHash = 0xf1de83e19937733dull;
  const auto make_shard_key = [](uint64_t shard_index, uint64_t seq) {
    return NodeKey{((shard_index << 54) + seq) * kInvFibHash};
  };

  // Place 1 dead node in shard 0, 1024 dead nodes (> 256 mid-shard check
  // stride) in shard 1, and `keep` in shard 2.
  constexpr size_t kShard1DeadCount = 1024;
  constexpr size_t kDeadCount = 1 + kShard1DeadCount;
  constexpr size_t kTotalNodesCount = kDeadCount + 1;
  ASSERT_TRUE(graph.InsertNode(make_shard_key(0, 1), eval, fp_start));
  const NodeKey shard1_first_key = make_shard_key(1, 1);
  for (size_t i = 0; i < kShard1DeadCount; ++i) {
    ASSERT_TRUE(graph.InsertNode(make_shard_key(1, i + 1), eval, fp_start));
  }
  const NodeKey keep = make_shard_key(2, 1);
  ASSERT_TRUE(graph.InsertNode(keep, eval, fp_e4));

  // Hold shard 1's lock via `ReadNode` while the sweeper clears shard 0 and
  // enters shard 1, then request stop so the sweep halts cleanly mid-sweep
  // (either at the shard-1 boundary or at the mid-shard stop check once
  // shard 1's lock is released).
  std::atomic<bool> is_stopping{false};
  EvictionResult first{};
  std::thread sweeper;
  ASSERT_TRUE(graph.ReadNode(shard1_first_key, [&](const Graph::Node&) {
    sweeper = std::thread(
        [&] { first = graph.EvictUnreachableNodes(keep, fp_e4, is_stopping); });
    while (graph.Size() == kTotalNodesCount) {
      std::this_thread::yield();
    }
    for (int i = 0; i < 64; ++i) std::this_thread::yield();
    is_stopping.store(true, std::memory_order_release);
  }));
  sweeper.join();

  EXPECT_FALSE(first.is_completed);
  EXPECT_GT(first.evicted_count, 0u);
  EXPECT_LT(first.evicted_count, kDeadCount);
  EXPECT_EQ(graph.Size(), kTotalNodesCount - first.evicted_count);
  EXPECT_TRUE(HasNode(graph, keep));

  // Resuming with `is_stopping = false` cleans up every remaining dead node.
  is_stopping.store(false, std::memory_order_release);
  const EvictionResult second =
      graph.EvictUnreachableNodes(keep, fp_e4, is_stopping);
  EXPECT_TRUE(second.is_completed);
  EXPECT_EQ(first.evicted_count + second.evicted_count, kDeadCount);
  EXPECT_EQ(graph.Size(), 1u);
  EXPECT_TRUE(HasNode(graph, keep));
}

TEST(Lc5GraphTest, ConcurrentOperationsAndEvictionMaintainConsistency) {
  Graph graph;
  const auto params = TestParams();
  const NodeEval live_eval = FourEdges();
  const NodeEval draw_eval{.terminal = TerminalKind::kRule50,
                           .leaf = TerminalValue(TerminalKind::kRule50),
                           .moves = {},
                           .priors = {}};
  const uint64_t fp_start = FpOf(ChessBoard::kStartposFen);
  const uint64_t fp_e4 =
      FpOf("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1");

  constexpr size_t kLiveNodesCount = 64;
  for (uint64_t i = 0; i < kLiveNodesCount; ++i) {
    ASSERT_TRUE(graph.InsertNode(NodeKey{i + 1}, live_eval, fp_e4));
  }

  constexpr size_t kWorkerCount = 4;
  constexpr size_t kIterationsPerWorker = 250;
  std::atomic<bool> is_workers_done{false};
  const std::atomic<bool> is_evict_stopping{false};

  std::thread evictor([&] {
    while (!is_workers_done.load(std::memory_order_acquire)) {
      graph.EvictUnreachableNodes(/*keep=*/NodeKey{1}, fp_e4,
                                  is_evict_stopping);
      (void)graph.Size();
    }
  });

  std::vector<std::thread> workers;
  workers.reserve(kWorkerCount);
  for (size_t worker_index = 0; worker_index < kWorkerCount; ++worker_index) {
    workers.emplace_back([&, worker_index] {
      std::vector<BatchEdgePick> picks;
      for (size_t iter = 0; iter < kIterationsPerWorker; ++iter) {
        const NodeKey live_key{((worker_index * 17 + iter) % kLiveNodesCount) +
                               1};
        const auto selected =
            SelectForBatch(graph, live_key, params, false, picks, /*visits=*/2);
        EXPECT_EQ(selected.status, BatchSelectResult::kEdgesPicked);
        for (const auto& pick : picks) {
          const uint32_t reserved_count = pick.ReservedVisitsCount();
          if (reserved_count == 0) continue;
          graph.AddEdgeInFlight(live_key, pick.edge_index, 1);
          graph.ReleaseEdgeInFlight(live_key, pick.edge_index, reserved_count);
          graph.BackupThroughEdgeByIndex(live_key, pick.edge_index,
                                         {.value = {.q = 0.1f}});
        }
        EXPECT_TRUE(HasNode(graph, live_key));

        // Insert, resolve, and contend on dead & draw-by-rule nodes in parallel
        // with eviction.
        const uint64_t dead_base = 100000 + worker_index * 10000 + iter * 2;
        const NodeKey dead_key{dead_base};
        const NodeKey draw_key{dead_base + 1};
        (void)graph.InsertNode(dead_key, live_eval, fp_start);
        (void)graph.InsertNode(draw_key, draw_eval, fp_start);
        const auto draw_sel =
            SelectForBatch(graph, draw_key, params, false, picks);
        EXPECT_TRUE(draw_sel.status == BatchSelectResult::kNodeTerminal ||
                    draw_sel.status == BatchSelectResult::kNodeMissing);
        (void)graph.EraseDrawByRuleNode(draw_key);
      }
    });
  }

  for (auto& worker : workers) worker.join();
  is_workers_done.store(true, std::memory_order_release);
  evictor.join();

  // Final eviction removes any dead nodes inserted after the last sweep.
  graph.EvictUnreachableNodes(/*keep=*/NodeKey{1}, fp_e4, is_evict_stopping);
  EXPECT_EQ(graph.Size(), kLiveNodesCount);
  for (uint64_t i = 0; i < kLiveNodesCount; ++i) {
    const NodeKey live_key{i + 1};
    ASSERT_TRUE(graph.ReadNode(live_key, [](const Graph::Node& node) {
      EXPECT_EQ(node.in_flight(), 0u);
      EXPECT_GT(node.stats.visits, 1u);
    }));
  }
  graph.Clear();
  EXPECT_EQ(graph.Size(), 0u);
}

TEST(Lc5GraphTest, NodeMoveConstructsDirectlyWithoutDefaultOrMoveAssignStats) {
  struct MoveConstructOnlyPolicy {
    struct NodeStats {
      explicit NodeStats(int v) : value(v) {}
      NodeStats(const NodeStats&) = delete;
      NodeStats& operator=(const NodeStats&) = delete;
      NodeStats(NodeStats&& other) noexcept
          : value(std::exchange(other.value, 0)) {}
      NodeStats& operator=(NodeStats&&) = delete;
      int value;
    };
    struct Params {};
    struct EdgeStats {
      uint32_t visits = 0;
    };
    static NodeStats MakeNodeStats(const NodeEval&, const Params&) {
      return NodeStats(42);
    }
  };
  using MoveOnlyNode = Node<MoveConstructOnlyPolicy>;
  static_assert(
      !std::is_default_constructible_v<MoveConstructOnlyPolicy::NodeStats>);
  static_assert(!std::is_move_assignable_v<MoveConstructOnlyPolicy::NodeStats>);
  static_assert(std::is_nothrow_move_constructible_v<MoveOnlyNode>);

  MoveOnlyNode src(
      {.moves = {M(kFileA, kFileA), M(kFileB, kFileB)}, .priors = {0.6f, 0.4f}},
      /*reachability_fp=*/12345);
  src.GrowTried(1);
  src.tried_stats(0).visits = 7;
  src.ReserveEdge(0, 3);

  MoveOnlyNode dst(std::move(src));
  EXPECT_EQ(dst.stats.value, 42);
  EXPECT_EQ(dst.reachability_fp(), 12345u);
  EXPECT_EQ(dst.terminal(), TerminalKind::kNonTerminal);
  EXPECT_EQ(dst.in_flight(), 3u);
  ASSERT_EQ(dst.edges().size(), 2u);
  ASSERT_EQ(dst.tried().size(), 1u);
  EXPECT_EQ(dst.tried()[0].stats.visits, 7u);
  EXPECT_EQ(dst.tried()[0].in_flight(), 3u);

  EXPECT_EQ(src.in_flight(), 0u);
  EXPECT_TRUE(src.edges().empty());
  EXPECT_TRUE(src.tried().empty());
}

TEST(Lc5GraphTest, MakeNodeKeyRule50ThresholdNormalization) {
  const auto history_at_rule50 = [](int rule50_ply) {
    PositionHistory history;
    history.Reset(Position::FromFen("4k3/8/8/8/8/8/4R3/4K3 w - - " +
                                    std::to_string(rule50_ply) + " 50"));
    return history;
  };

  // Threshold 0 matches PositionHistory::HashLast bit-for-bit everywhere.
  for (const int rule50_ply : {0, 1, 10, 59, 60, 99, 100}) {
    const PositionHistory history = history_at_rule50(rule50_ply);
    for (const int hkl : {0, 7}) {
      EXPECT_EQ(MakeNodeKey(history, hkl, /*rule50_key_threshold=*/0).hash,
                history.HashLast(hkl + 1));
    }
  }

  // Below threshold, all rule50 values normalize to the rule50 == 0 key.
  const NodeKey key_r50_0 = MakeNodeKey(history_at_rule50(0), 0, 60);
  EXPECT_EQ(key_r50_0.hash, history_at_rule50(0).HashLast(1));
  for (const int rule50_ply : {1, 4, 12, 59}) {
    EXPECT_EQ(MakeNodeKey(history_at_rule50(rule50_ply), 0, 60), key_r50_0);
    EXPECT_NE(MakeNodeKey(history_at_rule50(rule50_ply), 0, 0), key_r50_0);
  }

  // At and above threshold, keys remain exact and match HashLast bit-for-bit.
  for (const int rule50_ply : {60, 61, 99, 100}) {
    const PositionHistory history = history_at_rule50(rule50_ply);
    const NodeKey key = MakeNodeKey(history, 0, 60);
    EXPECT_EQ(key.hash, history.HashLast(1));
    EXPECT_NE(key, key_r50_0);
  }
  EXPECT_NE(MakeNodeKey(history_at_rule50(59), 0, 60),
            MakeNodeKey(history_at_rule50(60), 0, 60));
  EXPECT_NE(MakeNodeKey(history_at_rule50(60), 0, 60),
            MakeNodeKey(history_at_rule50(61), 0, 60));
  EXPECT_NE(MakeNodeKey(history_at_rule50(99), 0, 60),
            MakeNodeKey(history_at_rule50(100), 0, 60));

  // Threshold 100 (and values > 100, clamped to 100) still keeps kRule50
  // (rule50 == 100) distinct from non-terminal rule50 plies.
  for (const int threshold : {100, 150}) {
    EXPECT_EQ(MakeNodeKey(history_at_rule50(99), 0, threshold),
              MakeNodeKey(history_at_rule50(0), 0, threshold));
    EXPECT_NE(MakeNodeKey(history_at_rule50(100), 0, threshold),
              MakeNodeKey(history_at_rule50(0), 0, threshold));
    EXPECT_EQ(MakeNodeKey(history_at_rule50(100), 0, threshold).hash,
              history_at_rule50(100).HashLast(1));
  }

  // Transposition with different rule50 via move order:
  // 1. e4 Nf6 2. Nc3 (r50 = 1) vs 1. Nc3 Nf6 2. e4 (r50 = 0).
  const Move e2e4 = Move::White({kFileE, kRank2}, {kFileE, kRank4});
  const Move b1c3 = Move::White({kFileB, kRank1}, {kFileC, kRank3});
  Move g8f6 = Move::White({kFileG, kRank8}, {kFileF, kRank6});
  g8f6.Flip();
  PositionHistory h_a;
  h_a.Reset(Position::FromFen(ChessBoard::kStartposFen));
  h_a.Append(e2e4);
  h_a.Append(g8f6);
  h_a.Append(b1c3);
  ASSERT_EQ(h_a.Last().GetRule50Ply(), 2);

  PositionHistory h_b;
  h_b.Reset(Position::FromFen(ChessBoard::kStartposFen));
  h_b.Append(b1c3);
  h_b.Append(g8f6);
  h_b.Append(e2e4);
  ASSERT_EQ(h_b.Last().GetRule50Ply(), 0);
  ASSERT_EQ(h_a.Last().GetBoard(), h_b.Last().GetBoard());

  EXPECT_NE(MakeNodeKey(h_a, 0, 0), MakeNodeKey(h_b, 0, 0));
  EXPECT_EQ(MakeNodeKey(h_a, 0, 60), MakeNodeKey(h_b, 0, 60));
  // Longer history_key_length still distinguishes different move orders.
  EXPECT_NE(MakeNodeKey(h_a, 2, 60), MakeNodeKey(h_b, 2, 60));

  // Repetition counts stay distinct even below rule50_key_threshold.
  Position pos_rep0 = Position::FromFen("4k3/8/8/8/8/8/4R3/4K3 w - - 8 20");
  Position pos_rep1 = pos_rep0;
  pos_rep1.SetRepetitions(/*repetitions=*/1, /*cycle_length=*/4);
  Position pos_rep2 = pos_rep0;
  pos_rep2.SetRepetitions(/*repetitions=*/2, /*cycle_length=*/4);
  PositionHistory h_rep0, h_rep1, h_rep2;
  h_rep0.Reset(pos_rep0);
  h_rep1.Reset(pos_rep1);
  h_rep2.Reset(pos_rep2);
  EXPECT_NE(MakeNodeKey(h_rep0, 0, 60), MakeNodeKey(h_rep1, 0, 60));
  EXPECT_NE(MakeNodeKey(h_rep1, 0, 60), MakeNodeKey(h_rep2, 0, 60));
  EXPECT_NE(MakeNodeKey(h_rep0, 0, 60), MakeNodeKey(h_rep2, 0, 60));
}

TEST(Lc5GraphTest, EvictionPreservesMergedRule50NodeWhileReachable) {
  Graph graph;
  PositionHistory h_r50_4;
  h_r50_4.Reset(Position::FromFen("4k3/p7/8/8/8/8/P3R3/4K3 w - - 4 20"));
  PositionHistory h_r50_12;
  h_r50_12.Reset(Position::FromFen("4k3/p7/8/8/8/8/P3R3/4K3 w - - 12 24"));
  const NodeKey merged_key = MakeNodeKey(h_r50_4, 0, 60);
  ASSERT_EQ(merged_key, MakeNodeKey(h_r50_12, 0, 60));

  const uint64_t fp_r50_4 =
      MakeReachabilityFingerprint(h_r50_4.Last().GetBoard());
  const uint64_t fp_r50_12 =
      MakeReachabilityFingerprint(h_r50_12.Last().GetBoard());
  EXPECT_EQ(fp_r50_4, fp_r50_12);

  const NodeEval eval{.moves = {M(kFileA, kFileA)}, .priors = {1.0f}};
  ASSERT_TRUE(graph.InsertNode(merged_key, eval, fp_r50_4));

  // Sweeping from another position with the same pawn/material structure at a
  // different rule50 ply must keep the merged node alive.
  const std::atomic<bool> is_stopping{false};
  const uint64_t fp_reachable_root =
      FpOf("3k4/p7/8/8/8/8/P4R2/4K3 w - - 12 24");
  EXPECT_EQ(
      graph.EvictUnreachableNodes(NodeKey{999}, fp_reachable_root, is_stopping)
          .evicted_count,
      0u);
  EXPECT_TRUE(HasNode(graph, merged_key));

  // Once an irreversible pawn move occurs, the merged node becomes unreachable
  // and is evicted cleanly.
  const uint64_t fp_after_pawn_push =
      FpOf("4k3/p7/8/8/P7/8/4R3/4K3 b - - 0 25");
  EXPECT_EQ(graph
                .EvictUnreachableNodes(NodeKey{999}, fp_after_pawn_push,
                                       is_stopping)
                .evicted_count,
            1u);
  EXPECT_FALSE(HasNode(graph, merged_key));
}

}  // namespace
}  // namespace lczero::lc5

int main(int argc, char** argv) {
  lczero::InitializeMagicBitboards();
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}

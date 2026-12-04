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

#include "search/lc5/policies/puct.h"

#include <gtest/gtest.h>

#include <memory>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "chess/bitboard.h"
#include "chess/board.h"
#include "chess/position.h"
#include "search/lc5/policies/policy_algorithm.h"
#include "search/lc5/policies/registry.h"
#include "search/lc5/search_algorithm.h"
#include "search/lc5/settings.h"

namespace lczero::lc5 {
namespace {

struct TestPolicy : PuctPolicy<TestPolicy> {
  using PuctPolicy::UpdateEdgeBounds;
};

using Node = lc5::Node<TestPolicy>;
using Tried = TriedEdge<TestPolicy>;

Move M(File from, File to) {
  return Move::White(Square(from, kRank2), Square(to, kRank3));
}

LegalEdge MakeEdge(File file, float prior) {
  return {.move = M(file, file), .prior = prior};
}

Tried MakeTried(uint32_t visits, float q = 0.0f, float m = 0.0f) {
  return {.stats = {.q = q, .m = m, .visits = visits}};
}

BackendAttributes MakeAttributes(bool has_mlh) {
  return {.has_mlh = has_mlh,
          .has_wdl = true,
          .runs_on_cpu = false,
          .suggested_num_search_threads = 1,
          .recommended_batch_size = 1,
          .maximum_batch_size = 1};
}

// A backend with a moves-left head.
const BackendAttributes kMlh = MakeAttributes(true);

PuctParams TestParams() {
  return {.cpuct = 1.0f,
          .cpuct_base = 100.0f,
          .cpuct_factor = 0.0f,
          .fpu_strategy = FpuStrategy::kAbsolute,
          .fpu_value = 0.0f,
          .sticky_endgames = false};
}

std::unique_ptr<SearchAlgorithm> MakeConfiguredEngine(
    std::string_view name, bool sticky_endgames = false, float cpuct = 1.0f) {
  OptionsParser parser;
  Settings::Populate(&parser);
  PopulatePolicyOptions(&parser);
  parser.SetUciOption("CPuct", std::to_string(cpuct));
  parser.SetUciOption("CPuctBase", "100");
  parser.SetUciOption("CPuctFactor", "0");
  parser.SetUciOption("FpuStrategy", "absolute");
  parser.SetUciOption("FpuValue", "0");
  parser.SetUciOption("MovesLeft", "false");
  parser.SetUciOption("StickyEndgames", sticky_endgames ? "true" : "false");
  auto engine = MakeSearchAlgorithm(name);
  engine->Configure(parser.GetOptionsDict(), kMlh);
  return engine;
}

VisitOrigin StartOrigin() {
  PositionHistory history;
  history.Reset(Position::FromFen(ChessBoard::kStartposFen));
  return {.key = MakeNodeKey(history, 0), .history = std::move(history)};
}

Visit MakeVisit(const VisitOrigin& origin) {
  return {.id = {},
          .tip_node_history = origin.history,
          .tip_node_key = origin.key,
          .path = {}};
}

TEST(Lc5PuctTest, OptionDefaultsMatchParams) {
  OptionsParser parser;
  PopulatePolicyOptions(&parser);
  EXPECT_EQ(PolicyName(parser.GetOptionsDict()), "puct-dag");
  const auto params = PuctParams::FromOptions(parser.GetOptionsDict(), kMlh);
  const PuctParams defaults;
  EXPECT_EQ(params.cpuct, defaults.cpuct);
  EXPECT_EQ(params.cpuct_base, defaults.cpuct_base);
  EXPECT_EQ(params.cpuct_factor, defaults.cpuct_factor);
  EXPECT_EQ(params.fpu_strategy, FpuStrategy::kReduction);
  EXPECT_EQ(params.fpu_value, defaults.fpu_value);
  EXPECT_TRUE(params.moves_left.enabled);
  EXPECT_EQ(params.moves_left.max_effect, defaults.moves_left.max_effect);
  EXPECT_EQ(params.moves_left.threshold, defaults.moves_left.threshold);
  EXPECT_EQ(params.moves_left.slope, defaults.moves_left.slope);
  EXPECT_EQ(params.moves_left.constant_factor,
            defaults.moves_left.constant_factor);
  EXPECT_EQ(params.moves_left.scaled_factor, defaults.moves_left.scaled_factor);
  EXPECT_EQ(params.moves_left.quadratic_factor,
            defaults.moves_left.quadratic_factor);
  EXPECT_TRUE(params.sticky_endgames);
}

TEST(Lc5PuctTest, OptionsReachParams) {
  OptionsParser parser;
  PopulatePolicyOptions(&parser);
  parser.SetUciOption("CPuct", "3");
  parser.SetUciOption("FpuStrategy", "absolute");
  parser.SetUciOption("MovesLeft", "true");
  parser.SetUciOption("MovesLeftSlope", "0.01");
  parser.SetUciOption("StickyEndgames", "true");
  const auto params = PuctParams::FromOptions(parser.GetOptionsDict(), kMlh);
  EXPECT_EQ(params.cpuct, 3.0f);
  EXPECT_EQ(params.fpu_strategy, FpuStrategy::kAbsolute);
  EXPECT_TRUE(params.moves_left.enabled);
  EXPECT_EQ(params.moves_left.slope, 0.01f);
  EXPECT_TRUE(params.sticky_endgames);
  // Without a moves-left head the option has no effect.
  EXPECT_FALSE(
      PuctParams::FromOptions(parser.GetOptionsDict(), MakeAttributes(false))
          .moves_left.enabled);
  parser.SetUciOption("MovesLeft", "false");
  EXPECT_FALSE(PuctParams::FromOptions(parser.GetOptionsDict(), kMlh)
                   .moves_left.enabled);
}

TEST(Lc5PuctTest, UnstartedNodePicksTopPrior) {
  const Node node{.stats = {.visits = 1},
                  .edges = {MakeEdge(kFileA, 0.5f), MakeEdge(kFileB, 0.3f),
                            MakeEdge(kFileC, 0.2f)}};
  EXPECT_EQ(TestPolicy::PickEdgeToVisit(node, TestParams()), 0u);
}

TEST(Lc5PuctTest, FirstUntriedEdgeCompetesWithTriedOnes) {
  for (const float q : {0.5f, -0.5f}) {
    SCOPED_TRACE(q);
    const Node node{.stats = {.visits = 2},
                    .edges = {MakeEdge(kFileA, 0.5f), MakeEdge(kFileB, 0.3f),
                              MakeEdge(kFileC, 0.2f)},
                    .tried = {MakeTried(1, q)}};
    // The tried edge scores q + 0.25 and the first untried one 0.3.
    EXPECT_EQ(TestPolicy::PickEdgeToVisit(node, TestParams()),
              q > 0.05f ? 0u : 1u);
  }
}

TEST(Lc5PuctTest, InFlightEdgeLosesUrgency) {
  Node node{.stats = {.visits = 1},
            .edges = {MakeEdge(kFileA, 0.5f), MakeEdge(kFileB, 0.3f)},
            .tried = {Tried{.in_flight = 1}}};
  // Edge A scores 0.5 / 2 with one visit in flight; edge B scores 0.3.
  EXPECT_EQ(TestPolicy::PickEdgeToVisit(node, TestParams()), 1u);
}

TEST(Lc5PuctTest, InFlightExcludedFromTotalsAndFpu) {
  Tried tried = MakeTried(1, 0.25f);
  tried.in_flight = 3;
  const Node node{.stats = {.visits = 2},
                  .edges = {MakeEdge(kFileA, 0.5f), MakeEdge(kFileB, 0.3f)},
                  .tried = {tried}};
  // Completed totals only: sqrt(N) = sqrt(1) = 1, so edge A scores
  // 0.25 + 0.5 * 1 / 5 = 0.35 and edge B scores 0.3 * 1 = 0.30 -> picks A.
  EXPECT_EQ(TestPolicy::PickEdgeToVisit(node, TestParams()), 0u);

  // In-flight-only edges (0 completed visits) must not depress FPU
  // visited_policy under FpuStrategy::kReduction.
  auto reduction = TestParams();
  reduction.fpu_strategy = FpuStrategy::kReduction;
  reduction.fpu_value = 0.5f;
  const Node unvisited_in_flight{
      .stats = {.q = 0.0, .visits = 1},
      .edges = {MakeEdge(kFileA, 0.5f), MakeEdge(kFileB, 0.4f),
                MakeEdge(kFileC, 0.1f)},
      .tried = {Tried{.in_flight = 1}, MakeTried(1, -0.05f)}};
  // Only edge B (prior 0.4) has completed visits; A is in-flight only so
  // visited_policy = 0.4 (fpu = -0.5 * sqrt(0.4) = -0.316).
  // Edge A scores fpu + 0.5 / 2 = -0.066, edge B scores -0.05 + 0.4 / 2 = 0.15,
  // edge C scores fpu + 0.1 = -0.216.
  EXPECT_EQ(TestPolicy::PickEdgeToVisit(unvisited_in_flight, reduction), 1u);
}

TEST(Lc5PuctTest, MovesLeftPrefersShorterWinsAndLongerLosses) {
  auto params = TestParams();
  params.moves_left.enabled = true;
  const auto select = [&](float node_q, float edge_q) {
    // Equal priors and visits, so without moves-left the tie goes to edge A.
    // The node has M 20; edge A's child has M 30 (10 plies longer) and edge
    // B's child M 10 (10 plies shorter).
    const Node node{
        .stats = {.q = node_q, .m = 20.0f, .visits = 3},
        .edges = {MakeEdge(kFileA, 0.5f), MakeEdge(kFileB, 0.5f)},
        .tried = {MakeTried(1, edge_q, 31.0f), MakeTried(1, edge_q, 11.0f)}};
    return TestPolicy::PickEdgeToVisit(node, params);
  };
  // Edge |Q| 0.9 is (0.9 - 0.8) / 0.2 = 0.5 above the threshold, so the
  // scaling is 1.6521 * 0.5 - 0.6521 * 0.25 = 0.663. The slope gives
  // 0.0027 * 10 = 0.027, so the edges get +-0.0179.
  // Winning: B (shorter) gets the bonus.
  EXPECT_EQ(select(0.9f, 0.9f), 1u);
  // Losing: A (longer) gets the bonus.
  EXPECT_EQ(select(-0.9f, -0.9f), 0u);
  // Node |Q| 0.5 is below the threshold: tie.
  EXPECT_EQ(select(0.5f, 0.9f), 0u);
  params.moves_left.enabled = false;
  EXPECT_EQ(select(0.9f, 0.9f), 0u);
}

// A node with `edges` edges, of which the first ones are tried with one visit
// each and `bounds`, in the node's frame.
Node MakeBoundedNode(size_t edges, std::vector<GameResultBounds> bounds) {
  Node node{.stats = {.visits = 1 + static_cast<uint32_t>(bounds.size())}};
  for (size_t i = 0; i < edges; ++i) {
    node.edges.push_back(MakeEdge(File::FromIdx(i), 1.0f / edges));
  }
  for (const GameResultBounds& b : bounds) {
    node.tried.push_back(MakeTried(1, b.lower));
    node.tried.back().stats.bounds = b;
  }
  return node;
}

constexpr GameResultBounds kWin{.lower = 1, .upper = 1};
constexpr GameResultBounds kDraw{.lower = 0, .upper = 0};
constexpr GameResultBounds kLoss{.lower = -1, .upper = -1};
GameResultBounds WithPlies(GameResultBounds bounds, uint8_t plies) {
  bounds.plies = plies;
  return bounds;
}

TEST(Lc5PuctTest, TerminalLossProvesParentWin) {
  // The child is checkmated: its install leaf is exact.
  Node child{.terminal = TerminalKind::kCheckmate};
  TestPolicy::InitNodeStats(child,
                            {.terminal = TerminalKind::kCheckmate,
                             .leaf = TerminalValue(TerminalKind::kCheckmate),
                             .moves = {},
                             .priors = {}});
  EXPECT_EQ(child.stats.visits, 1u);
  EXPECT_EQ(child.stats.bounds, kLoss);
  const GameResultBounds from_child = child.stats.bounds.Parent();
  EXPECT_EQ(from_child, WithPlies(kWin, 1));

  // A parent with an untried edge left is still proven by one win.
  Node parent = MakeBoundedNode(2, {GameResultBounds{}});
  TestPolicy::UpdateEdgeBounds(parent, parent.tried[0], from_child);
  EXPECT_EQ(parent.tried[0].stats.bounds, WithPlies(kWin, 1));
  EXPECT_EQ(parent.stats.bounds, WithPlies(kWin, 1));
  EXPECT_EQ(parent.stats.bounds.Parent(), WithPlies(kLoss, 2));
}

TEST(Lc5PuctTest, NodeProvesBoundsFromItsEdges) {
  const auto prove = [](size_t edges, std::vector<GameResultBounds> bounds) {
    // Re-sends the last edge's bounds as a change.
    Node node = MakeBoundedNode(edges, bounds);
    const GameResultBounds last = node.tried.back().stats.bounds;
    node.tried.back().stats.bounds = {};
    TestPolicy::UpdateEdgeBounds(node, node.tried.back(), last);
    return node.stats.bounds;
  };
  // All edges lose: the node loses, by the longest one.
  EXPECT_EQ(prove(2, {WithPlies(kLoss, 3), WithPlies(kLoss, 5)}),
            WithPlies(kLoss, 5));
  // An untried edge is unknown.
  EXPECT_EQ(prove(3, {WithPlies(kLoss, 3), WithPlies(kLoss, 5)}),
            (GameResultBounds{.lower = -1, .upper = 1}));
  // The shortest win.
  EXPECT_EQ(prove(3, {WithPlies(kWin, 7), WithPlies(kWin, 3)}),
            WithPlies(kWin, 3));
  EXPECT_EQ(prove(2, {kDraw, WithPlies(kLoss, 3)}), kDraw);
  EXPECT_EQ(prove(2, {kDraw, GameResultBounds{.lower = -1, .upper = 0}}),
            kDraw);
  EXPECT_EQ(prove(2, {GameResultBounds{}, kDraw}),
            (GameResultBounds{.lower = 0, .upper = 1}));
}

TEST(Lc5PuctTest, StaleDropsBoundsAndSkipKeepsThem) {
  const TestPolicy::BackupValue backup{.value = {.q = -1.0f}, .bounds = kLoss};
  EXPECT_EQ(TestPolicy::MakeSkipBackup(backup).bounds, WithPlies(kWin, 1));
  EXPECT_EQ(TestPolicy::MakeStaleBackup(backup).bounds, GameResultBounds{});
  EXPECT_FLOAT_EQ(TestPolicy::MakeStaleBackup(backup).value.q, 1.0f);
  // Only exact leaves are proven.
  EXPECT_EQ(TestPolicy::MakeLeafBackup({.d = 1.0f}, true).bounds, kDraw);
  EXPECT_EQ(TestPolicy::MakeLeafBackup({.d = 1.0f}, false).bounds,
            GameResultBounds{});
}

TEST(Lc5PuctTest, StickySelectionUsesBounds) {
  auto params = TestParams();
  // Edge A has the higher prior and Q but is a proven loss.
  Node node = MakeBoundedNode(2, {kLoss, GameResultBounds{}});
  node.edges[0].prior = 0.9f;
  node.edges[1].prior = 0.1f;
  node.tried[0].stats.q = 0.5f;
  node.tried[1].stats.q = 0.0f;
  EXPECT_EQ(TestPolicy::PickEdgeToVisit(node, params), 0u);
  params.sticky_endgames = true;
  EXPECT_EQ(TestPolicy::PickEdgeToVisit(node, params), 1u);

  // Edge B's Q -0.5 is clamped to its lower bound 0, which beats A's -0.1
  // (equal priors and visits, so U ties).
  node = MakeBoundedNode(
      2, {GameResultBounds{}, GameResultBounds{.lower = 0, .upper = 1}});
  node.tried[0].stats.q = -0.1f;
  node.tried[1].stats.q = -0.5f;
  EXPECT_EQ(TestPolicy::PickEdgeToVisit(node, params), 1u);
  params.sticky_endgames = false;
  EXPECT_EQ(TestPolicy::PickEdgeToVisit(node, params), 0u);
}

TEST(Lc5PuctTest, StickyGetBestMovePrefersShortWinsAndLongLosses) {
  auto params = TestParams();
  params.sticky_endgames = true;
  // A proven win with fewer visits beats a more-visited unknown edge.
  Node node = MakeBoundedNode(2, {GameResultBounds{}, WithPlies(kWin, 5)});
  node.tried[0].stats.visits = 10;
  EXPECT_EQ(TestPolicy::GetBestMove(node, params), node.edges[1].move);
  EXPECT_EQ(TestPolicy::GetBestMove(node, TestParams()), node.edges[0].move);
  // Of two proven wins, the shorter one.
  node = MakeBoundedNode(2, {WithPlies(kWin, 5), WithPlies(kWin, 3)});
  node.tried[0].stats.visits = 10;
  EXPECT_EQ(TestPolicy::GetBestMove(node, params), node.edges[1].move);
  // A proven loss is chosen only if all edges lose; then the longest.
  node = MakeBoundedNode(2, {WithPlies(kLoss, 1), GameResultBounds{}});
  node.tried[0].stats.visits = 10;
  EXPECT_EQ(TestPolicy::GetBestMove(node, params), node.edges[1].move);
  node = MakeBoundedNode(2, {WithPlies(kLoss, 1)});
  node.tried[0].stats.visits = 10;
  EXPECT_EQ(TestPolicy::GetBestMove(node, params), node.edges[1].move);
  node = MakeBoundedNode(2, {WithPlies(kLoss, 1), WithPlies(kLoss, 3)});
  node.tried[0].stats.visits = 10;
  EXPECT_EQ(TestPolicy::GetBestMove(node, params), node.edges[1].move);
}

TEST(Lc5PuctTest, GetProvenNodeValueNeedsStickyEndgames) {
  auto params = TestParams();
  Node node = MakeBoundedNode(1, {WithPlies(kWin, 3)});
  node.stats.bounds = WithPlies(kWin, 3);
  EXPECT_EQ(TestPolicy::GetProvenNodeValue(node, params), std::nullopt);
  EXPECT_FALSE(TestPolicy::IsNodeDecided(node, params));
  params.sticky_endgames = true;
  const auto value = TestPolicy::GetProvenNodeValue(node, params);
  ASSERT_TRUE(value);
  EXPECT_EQ(value->q, 1.0f);
  EXPECT_EQ(value->d, 0.0f);
  EXPECT_EQ(value->m, 3.0f);
  EXPECT_TRUE(TestPolicy::IsNodeDecided(node, params));
  node.stats.bounds = {.lower = 0, .upper = 1};
  EXPECT_EQ(TestPolicy::GetProvenNodeValue(node, params), std::nullopt);
}

TEST(Lc5PuctTest, GetBestMoveRanksVisitsThenQThenPrior) {
  Node node{.edges = {MakeEdge(kFileA, 0.5f), MakeEdge(kFileB, 0.3f),
                      MakeEdge(kFileC, 0.2f)}};
  // With no visits yet, falls back to the highest-prior edge.
  EXPECT_EQ(TestPolicy::GetBestMove(node, TestParams()), node.edges[0].move);
  node.tried = {Tried{.in_flight = 1}};
  EXPECT_EQ(TestPolicy::GetBestMove(node, TestParams()), node.edges[0].move);

  // Tried edges without a visit don't beat a visited edge.
  node.tried = {Tried{.in_flight = 1}, Tried{}, MakeTried(1, -0.9f)};
  EXPECT_EQ(TestPolicy::GetBestMove(node, TestParams()), node.edges[2].move);

  node.tried[1].stats = {.q = -0.5, .visits = 2};
  node.tried[2].stats = {.q = 0.1, .visits = 2};
  EXPECT_EQ(TestPolicy::GetBestMove(node, TestParams()), node.edges[2].move);

  node.tried[1].stats.q = 0.1;
  EXPECT_EQ(TestPolicy::GetBestMove(node, TestParams()), node.edges[1].move);

  node.tried[0].stats = {.q = -1.0, .visits = 3};
  EXPECT_EQ(TestPolicy::GetBestMove(node, TestParams()), node.edges[0].move);
}

TEST(Lc5PuctTest, WdlFromValueInvariantsAndEdgeCases) {
  const auto check = [](float q, float d) {
    const auto wdl = WdlFromValue(q, d);
    EXPECT_GE(wdl.w, 0);
    EXPECT_LE(wdl.w, 1000);
    EXPECT_GE(wdl.d, 0);
    EXPECT_LE(wdl.d, 1000);
    EXPECT_GE(wdl.l, 0);
    EXPECT_LE(wdl.l, 1000);
    EXPECT_EQ(wdl.w + wdl.d + wdl.l, 1000);
    const auto flipped = WdlFromValue(-q, d);
    EXPECT_EQ(wdl.w, flipped.l);
    EXPECT_EQ(wdl.d, flipped.d);
    EXPECT_EQ(wdl.l, flipped.w);
    return std::tuple(wdl.w, wdl.d, wdl.l);
  };

  // High-draw edge case: q > 0 should not flip to L > W by truncation.
  EXPECT_EQ(check(0.0005f, 0.999f), std::tuple(1, 999, 0));
  EXPECT_EQ(check(-0.0005f, 0.999f), std::tuple(0, 999, 1));

  // Float representation slightly below integer (0.29f * 1000 < 290) and
  // odd-draw equal positions (0.375 -> 375 permille) keep W == L.
  EXPECT_EQ(check(0.0f, 0.29f), std::tuple(355, 290, 355));
  EXPECT_EQ(check(0.0f, 0.375f), std::tuple(313, 374, 313));
  check(0.0f, 0.003f);

  // Exact .5 ties on both W and L when d == 0 (562.5 + 437.5).
  EXPECT_EQ(check(0.125f, 0.0f), std::tuple(562, 0, 438));

  // Out-of-simplex / out-of-range float drift still stays in [0, 1000] and
  // sums to 1000.
  EXPECT_EQ(check(0.003f, 0.999f), std::tuple(2, 998, 0));
  EXPECT_EQ(check(-0.003f, 0.999f), std::tuple(0, 998, 2));
  EXPECT_EQ(check(0.002f, 1.0f), std::tuple(1, 999, 0));
  EXPECT_EQ(check(1.5f, -0.1f), std::tuple(1000, 0, 0));

  for (int qi = -120; qi <= 120; ++qi) {
    for (int di = -10; di <= 110; ++di) {
      check(qi * 0.01f, di * 0.01f);
    }
  }
}

TEST(Lc5PuctTest, FillThinkingInfoNeedsVisits) {
  const auto describe = [](ValueStats stats, ThinkingInfo& info) {
    TestPolicy::FillThinkingInfo(Node{.stats = stats}, TestParams(), info);
  };
  ThinkingInfo info;
  describe({}, info);
  EXPECT_FALSE(info.score);
  EXPECT_FALSE(info.wdl);

  describe({.q = 0.0, .d = 1.0, .visits = 1}, info);
  ASSERT_TRUE(info.score);
  EXPECT_EQ(*info.score, 0);
  ASSERT_TRUE(info.wdl);
  EXPECT_EQ(info.wdl->w, 0);
  EXPECT_EQ(info.wdl->d, 1000);
  EXPECT_EQ(info.wdl->l, 0);

  describe({.q = 0.5, .visits = 1}, info);
  EXPECT_GT(*info.score, 0);
  EXPECT_EQ(info.wdl->w, 750);
  EXPECT_EQ(info.wdl->l, 250);
}

TEST(Lc5PuctTest, FillThinkingInfoShowsProvenMates) {
  auto params = TestParams();
  params.sticky_endgames = true;
  const auto describe = [&](GameResultBounds bounds) {
    ThinkingInfo info;
    TestPolicy::FillThinkingInfo(
        Node{.stats = {.q = static_cast<double>(bounds.lower),
                       .visits = 2,
                       .bounds = bounds}},
        params, info);
    return info;
  };
  // Mate in one move (one ply), and mated after our move and theirs.
  ThinkingInfo info = describe(WithPlies(kWin, 1));
  EXPECT_EQ(info.mate, 1);
  EXPECT_FALSE(info.score);
  EXPECT_EQ(describe(WithPlies(kWin, 3)).mate, 2);
  info = describe(WithPlies(kLoss, 2));
  EXPECT_EQ(info.mate, -1);
  EXPECT_FALSE(info.score);
  // A proven draw keeps its centipawns.
  info = describe(kDraw);
  EXPECT_FALSE(info.mate);
  EXPECT_EQ(info.score, 0);
  // Not without the option.
  params.sticky_endgames = false;
  info = describe(WithPlies(kWin, 1));
  EXPECT_FALSE(info.mate);
  EXPECT_TRUE(info.score);
}

TEST(Lc5PuctTest, PoliciesShareThePuctOptions) {
  OptionsParser parser;
  PopulatePolicyOptions(&parser);
  parser.SetUciOption("Lc5Policy", "puct-dag");
  parser.SetUciOption("CPuct", "3");
  EXPECT_EQ(PolicyName(parser.GetOptionsDict()), "puct-dag");
  EXPECT_EQ(PuctParams::FromOptions(parser.GetOptionsDict(), kMlh).cpuct, 3.0f);
  EXPECT_NE(MakeSearchAlgorithm("puct"), nullptr);
  EXPECT_NE(MakeSearchAlgorithm("puct-dag"), nullptr);
}

TEST(Lc5PuctTest, PuctAveragesWhileDagReplacesEdgeValue) {
  // Edge A gets 3 visits at +0.8 (child -0.8), then a 4th visit bringing +0.2
  // (child -0.2). With N = 4, sqrt(N) = 2: A scores q + 0.5 * 2 / 5 = q + 0.2
  // and untried B scores 0.3 * 2 = 0.6.
  // "puct" averages A to 0.65 (0.85 > 0.6); "puct-dag" replaces A with 0.2
  // (0.4 < 0.6).
  const VisitOrigin root = StartOrigin();
  const Move move_a = M(kFileA, kFileA);
  const Move move_b = M(kFileB, kFileB);
  Metrics metrics;

  const auto run = [&](std::string_view name) {
    auto engine = MakeConfiguredEngine(name);
    EXPECT_TRUE(engine->InsertNode(root.key, {.leaf = {.q = 0.8f},
                                              .moves = {move_a, move_b},
                                              .priors = {0.5f, 0.3f}}));
    for (const float child_q : {-0.8f, -0.8f, -0.8f, -0.2f}) {
      Visit visit = MakeVisit(root);
      EXPECT_EQ(engine->RunVisit(visit, metrics, false),
                SearchAlgorithm::RunResult::kNeedsMaterialization);
      EXPECT_EQ(visit.path.size(), 1u);
      EXPECT_EQ(visit.path.front().move, move_a);
      engine->BackupVisit(visit, {.q = child_q}, metrics,
                          TerminalKind::kNonTerminal);
    }
    Visit next = MakeVisit(root);
    EXPECT_EQ(engine->RunVisit(next, metrics, false),
              SearchAlgorithm::RunResult::kNeedsMaterialization);
    EXPECT_EQ(next.path.size(), 1u);
    const Move selected = next.path.front().move;
    engine->CancelVisit(next);
    ThinkingInfo info;
    engine->FillThinkingInfo(root, info);
    return std::pair(selected, info.score.value_or(0));
  };

  EXPECT_EQ(run("puct"), std::pair(move_a, CentipawnsFromQ(0.65f)));
  EXPECT_EQ(run("puct-dag"), std::pair(move_b, CentipawnsFromQ(0.2f)));
}

TEST(Lc5PuctTest, DagForwardsSharedChildMeanToParent) {
  const VisitOrigin root = StartOrigin();
  const Move move_a = M(kFileA, kFileA);
  VisitOrigin child = root;
  child.history.Append(move_a);
  child.key = MakeNodeKey(child.history, 0);
  const Move reply = child.history.Last().GetBoard().GenerateLegalMoves()[0];
  Metrics metrics;

  const auto run = [&](std::string_view name) {
    auto engine = MakeConfiguredEngine(name);
    EXPECT_TRUE(engine->InsertNode(
        root.key, {.leaf = {.q = 0.0f}, .moves = {move_a}, .priors = {1.0f}}));
    // Child starts at -0.8 (which is +0.8 for root) via its own evaluation,
    // representing knowledge learned without traversing root's edge.
    EXPECT_TRUE(engine->InsertNode(
        child.key, {.leaf = {.q = -0.8f}, .moves = {reply}, .priors = {1.0f}}));
    // A visit from root goes through child to an unmaterialized grandchild
    // whose leaf sample is 0.0. For "puct-dag", the first visit through an
    // untried edge to an already-materialized child short-circuits to sync the
    // child's existing mean (+0.8 at root) without an NN eval; the next visit
    // then descends to the grandchild.
    if (name == "puct-dag") {
      Visit sync = MakeVisit(root);
      EXPECT_EQ(engine->RunVisit(sync, metrics, false),
                SearchAlgorithm::RunResult::kCompleted);
      EXPECT_EQ(sync.path.size(), 1u);
      ThinkingInfo synced_info;
      engine->FillThinkingInfo(root, synced_info);
      EXPECT_EQ(synced_info.score.value_or(0), CentipawnsFromQ(0.8f));
    }
    Visit visit = MakeVisit(root);
    EXPECT_EQ(engine->RunVisit(visit, metrics, false),
              SearchAlgorithm::RunResult::kNeedsMaterialization);
    EXPECT_EQ(visit.path.size(), 2u);
    engine->BackupVisit(visit, {.q = 0.0f}, metrics,
                        TerminalKind::kNonTerminal);
    ThinkingInfo info;
    engine->FillThinkingInfo(root, info);
    return info.score.value_or(0);
  };

  // "puct" forwards only the 0.0 grandchild sample; "puct-dag" forwards child's
  // current mean (-0.4 -> +0.4 on root's best edge).
  EXPECT_EQ(run("puct"), 0);
  EXPECT_EQ(run("puct-dag"), CentipawnsFromQ(0.4f));
}

TEST(Lc5PuctTest, BothPoliciesProveWinFromCheckmateChild) {
  const VisitOrigin root = StartOrigin();
  const Move move_a = M(kFileA, kFileA);
  const Move move_b = M(kFileB, kFileB);
  VisitOrigin child = root;
  child.history.Append(move_a);
  child.key = MakeNodeKey(child.history, 0);
  Metrics metrics;

  for (const std::string_view name : {"puct", "puct-dag"}) {
    SCOPED_TRACE(name);
    auto engine = MakeConfiguredEngine(name, /*sticky_endgames=*/true);
    EXPECT_TRUE(engine->InsertNode(
        root.key, {.moves = {move_a, move_b}, .priors = {0.5f, 0.5f}}));
    EXPECT_TRUE(engine->InsertNode(
        child.key, {.terminal = TerminalKind::kCheckmate,
                    .leaf = TerminalValue(TerminalKind::kCheckmate),
                    .moves = {},
                    .priors = {}}));
    Visit visit = MakeVisit(root);
    EXPECT_EQ(engine->RunVisit(visit, metrics, false),
              SearchAlgorithm::RunResult::kCompleted);
    const NodeSummary stats = engine->GetNodeSummary(root.key);
    EXPECT_TRUE(stats.decided);
    EXPECT_EQ(stats.best_move, move_a);
    ThinkingInfo info;
    engine->FillThinkingInfo(root, info);
    EXPECT_EQ(info.mate, 1);
  }
}

TEST(Lc5PuctTest, ReselectParentKeepsGoodEdgeOrSwitchesIntoTwoFold) {
  // 1. Nf3 Nf6 2. Ng1 reaches `parent` (ply 3), where `move_rep` (Ng8) repeats
  // startpos and `move_alt` (Na6) reaches an unmaterialized leaf. Note that
  // graph moves are encoded from the side-to-move's perspective.
  const VisitOrigin root = StartOrigin();
  const Move w_nf3 = Move::White({kFileG, kRank1}, {kFileF, kRank3});
  const Move b_nf6 = Move::White({kFileG, kRank1}, {kFileF, kRank3});
  const Move w_ng1 = Move::White({kFileF, kRank3}, {kFileG, kRank1});
  const Move move_rep = Move::White({kFileF, kRank3}, {kFileG, kRank1});
  const Move move_alt = Move::White({kFileB, kRank1}, {kFileA, kRank3});

  for (const bool alt_bad_for_parent : {false, true}) {
    SCOPED_TRACE(alt_bad_for_parent);
    auto engine = MakeConfiguredEngine("puct");
    Metrics metrics;
    PositionHistory h = root.history;
    EXPECT_TRUE(engine->InsertNode(MakeNodeKey(h, 0),
                                   {.moves = {w_nf3}, .priors = {1.0f}}));
    h.Append(w_nf3);
    EXPECT_TRUE(engine->InsertNode(MakeNodeKey(h, 0),
                                   {.moves = {b_nf6}, .priors = {1.0f}}));
    h.Append(b_nf6);
    EXPECT_TRUE(engine->InsertNode(MakeNodeKey(h, 0),
                                   {.moves = {w_ng1}, .priors = {1.0f}}));
    h.Append(w_ng1);
    EXPECT_TRUE(engine->InsertNode(
        MakeNodeKey(h, 0),
        {.moves = {move_alt, move_rep}, .priors = {0.8f, 0.2f}}));
    h.Append(move_alt);
    const NodeKey alt_key = MakeNodeKey(h, 0);
    const Move alt_reply = h.Last().GetBoard().GenerateLegalMoves()[0];

    // Both owner and waiter pick move_alt (0.8, then 0.8 / 2 = 0.4 > 0.2).
    Visit owner = MakeVisit(root);
    Visit waiter = MakeVisit(root);
    ASSERT_EQ(engine->RunVisit(owner, metrics, false),
              SearchAlgorithm::RunResult::kNeedsMaterialization);
    ASSERT_EQ(engine->RunVisit(waiter, metrics, false),
              SearchAlgorithm::RunResult::kNeedsMaterialization);
    ASSERT_EQ(waiter.tip_node_key, alt_key);

    // Owner installs alt_key and backs up its leaf value.
    const float child_q = alt_bad_for_parent ? 0.9f : -0.9f;
    ASSERT_TRUE(engine->InsertNode(
        alt_key,
        {.leaf = {.q = child_q}, .moves = {alt_reply}, .priors = {1.0f}}));
    engine->BackupVisit(owner, {.q = child_q}, metrics,
                        TerminalKind::kNonTerminal);

    // Waiter resumes with parent reselection.
    const auto res =
        engine->RunVisit(waiter, metrics, /*reselect_at_parent=*/true);
    if (alt_bad_for_parent) {
      // Switches to move_rep, which immediately hits a 2-fold repetition draw.
      EXPECT_EQ(res, SearchAlgorithm::RunResult::kCompleted);
      EXPECT_EQ(metrics.visits_reselected.load(), 1u);
      EXPECT_EQ(metrics.two_fold_visits.load(), 1u);
    } else {
      // Keeps move_alt and descends through alt_key to its unmaterialized
      // child.
      EXPECT_EQ(res, SearchAlgorithm::RunResult::kNeedsMaterialization);
      EXPECT_EQ(metrics.visits_reselected.load(), 0u);
      EXPECT_EQ(waiter.path.size(), 5u);
      engine->CancelVisit(waiter);
    }
  }
}

TEST(Lc5PuctTest, ReuseHistoryStaleAgeCutoff) {
  // ReuseHistory computes exact global stale-age cutoffs and never returns a
  // cutoff older than the elapsed epochs.
  ReuseHistory reuse;
  EXPECT_EQ(reuse.StaleAgeCutoff(/*current_root_visits=*/1000, 0.99f), 0u);
  // 500 -> 1000 every move (r = 0.5): 0.5^7 = 0.0078 <= 0.01 -> cutoff = 7.
  for (int i = 0; i < 6; ++i) reuse.Advance(1000, 500);
  EXPECT_EQ(reuse.StaleAgeCutoff(/*current_root_visits=*/1000, 0.99f), 0u);
  reuse.Advance(1000, 500);
  EXPECT_EQ(reuse.StaleAgeCutoff(/*current_root_visits=*/1000, 0.99f), 7u);
  EXPECT_EQ(reuse.StaleAgeCutoff(/*current_root_visits=*/1000, 1.0f), 0u);
  // Surprise move (0 -> 100): cutoff = 1 immediately.
  reuse.Advance(1000, 0);
  EXPECT_EQ(reuse.StaleAgeCutoff(/*current_root_visits=*/100, 0.9999f), 1u);
}

TEST(Lc5PuctTest, ProvenLossGetsZeroExplorationBonus) {
  auto params = TestParams();
  params.cpuct = 10.0f;
  params.sticky_endgames = true;
  // Edge A has huge prior (0.99) but is a proven loss; edge B has tiny prior
  // (0.01) and Q = -0.5. Without zeroing U on proven losses, A's exploration
  // bonus (+7.0) would overwhelm its -1 utility and waste visits.
  Node node = MakeBoundedNode(2, {kLoss, GameResultBounds{}});
  node.edges[0].prior = 0.99f;
  node.edges[1].prior = 0.01f;
  node.tried[0].stats.q = -1.0;
  node.tried[1].stats.q = -0.5;
  EXPECT_EQ(TestPolicy::PickEdgeToVisit(node, params), 1u);
}

TEST(Lc5PuctTest, GetTopEdgeVisitsIgnoresProvenLossForSmartPruning) {
  auto params = TestParams();
  params.sticky_endgames = true;
  Node node = MakeBoundedNode(
      3, {WithPlies(kLoss, 2), GameResultBounds{}, GameResultBounds{}});
  node.tried[0].stats.visits = 100;
  node.tried[1].stats.visits = 10;
  node.tried[2].stats.visits = 8;
  EXPECT_EQ(TestPolicy::GetTopEdgeVisits(node, params),
            (std::pair<uint64_t, uint64_t>{10u, 8u}));

  // Without sticky_endgames, raw visit counts are used.
  params.sticky_endgames = false;
  EXPECT_EQ(TestPolicy::GetTopEdgeVisits(node, params),
            (std::pair<uint64_t, uint64_t>{100u, 10u}));
}

TEST(Lc5PuctTest, RootSmartPruningSkipsEdgesThatCannotCatchBestMove) {
  auto params = TestParams();
  params.cpuct = 2.0f;
  // Edge A is current best with 20 visits (Q = 0.0). Edge B has 10 visits
  // (higher PUCT due to fewer visits) and edge C has 2 visits.
  Node node{
      .stats = {.visits = 33},
      .edges = {MakeEdge(kFileA, 0.5f), MakeEdge(kFileB, 0.4f),
                MakeEdge(kFileC, 0.1f)},
      .tried = {MakeTried(20, 0.0f), MakeTried(10, 0.0f), MakeTried(2, 0.0f)}};
  // Unlimited playouts: edge B has higher PUCT score than A.
  EXPECT_EQ(TestPolicy::PickEdgeToVisit(node, params), 1u);
  // With 10 remaining playouts: B (gap 10) can still catch A, C (gap 18) not.
  EXPECT_EQ(
      TestPolicy::PickEdgeToVisit(node, params, /*remaining_playouts=*/10), 1u);
  // With 9 remaining playouts: neither B (gap 10) nor C (gap 18) can catch A.
  EXPECT_EQ(TestPolicy::PickEdgeToVisit(node, params, /*remaining_playouts=*/9),
            0u);

  // Verify SearchAlgorithm::SetRemainingPlayouts wires through at root only.
  const VisitOrigin root = StartOrigin();
  const Move move_a = M(kFileA, kFileA);
  const Move move_b = M(kFileB, kFileB);
  auto engine = MakeConfiguredEngine("puct", /*sticky_endgames=*/true);
  Metrics metrics;
  ASSERT_TRUE(engine->InsertNode(
      root.key, {.moves = {move_a, move_b}, .priors = {0.8f, 0.2f}}));
  // Give move_a 5 visits at Q = 0.5 so it leads by 5 visits over untried
  // move_b.
  for (int i = 0; i < 5; ++i) {
    Visit v = MakeVisit(root);
    ASSERT_EQ(engine->RunVisit(v, metrics, false),
              SearchAlgorithm::RunResult::kNeedsMaterialization);
    ASSERT_EQ(v.path.front().move, move_a);
    engine->BackupVisit(v, {.q = -0.5f}, metrics, TerminalKind::kNonTerminal);
  }
  // With remaining_playouts = 4, move_b (0 visits, gap 5) is pruned.
  engine->SetRemainingPlayouts(4);
  Visit pruned = MakeVisit(root);
  ASSERT_EQ(engine->RunVisit(pruned, metrics, false),
            SearchAlgorithm::RunResult::kNeedsMaterialization);
  EXPECT_EQ(pruned.path.front().move, move_a);
  engine->CancelVisit(pruned);
  // Clearing remaining_playouts restores normal selection.
  engine->SetRemainingPlayouts(std::nullopt);
}

TEST(Lc5PuctTest, FillThinkingInfoReportsBestChildValue) {
  Node node{.stats = {.q = 0.0, .d = 0.0, .visits = 11},
            .edges = {MakeEdge(kFileA, 0.5f), MakeEdge(kFileB, 0.5f)},
            .tried = {MakeTried(8, 0.5f), MakeTried(2, -0.5f)}};
  node.tried[0].stats.d = 0.25;
  ThinkingInfo info;
  TestPolicy::FillThinkingInfo(node, TestParams(), info);
  ASSERT_TRUE(info.score);
  EXPECT_EQ(*info.score, CentipawnsFromQ(0.5f));
  ASSERT_TRUE(info.wdl);
  const auto expected_wdl = WdlFromValue(0.5f, 0.25f);
  EXPECT_EQ(info.wdl->w, expected_wdl.w);
  EXPECT_EQ(info.wdl->d, expected_wdl.d);
  EXPECT_EQ(info.wdl->l, expected_wdl.l);
}

TEST(Lc5PuctTest, AdjustForTerminalRemovesPreProofDilution) {
  const VisitOrigin root = StartOrigin();
  const Move move_a = M(kFileA, kFileA);
  const Move move_b = M(kFileB, kFileB);
  VisitOrigin mid = root;
  mid.history.Append(move_a);
  mid.key = MakeNodeKey(mid.history, 0);
  const auto mid_legal = mid.history.Last().GetBoard().GenerateLegalMoves();
  const Move mid_m0 = mid_legal[0];
  const Move mid_m1 = mid_legal[1];
  VisitOrigin mate_leaf = mid;
  mate_leaf.history.Append(mid_m1);
  mate_leaf.key = MakeNodeKey(mate_leaf.history, 0);
  Metrics metrics;

  for (const std::string_view name : {"puct", "puct-dag"}) {
    SCOPED_TRACE(name);
    auto engine = MakeConfiguredEngine(name, /*sticky_endgames=*/true);
    // Root has two moves; move_a leads to `mid`, move_b is unexplored.
    ASSERT_TRUE(engine->InsertNode(root.key, {.leaf = {.q = 0.0f},
                                              .moves = {move_a, move_b},
                                              .priors = {0.9f, 0.1f}}));
    // `mid` has mid_m0 (high prior, non-terminal) and mid_m1 (mate in 1).
    ASSERT_TRUE(engine->InsertNode(mid.key, {.leaf = {.q = 0.0f},
                                             .moves = {mid_m0, mid_m1},
                                             .priors = {0.8f, 0.2f}}));
    ASSERT_TRUE(engine->InsertNode(
        mate_leaf.key, {.terminal = TerminalKind::kCheckmate,
                        .leaf = TerminalValue(TerminalKind::kCheckmate),
                        .moves = {},
                        .priors = {}}));

    // Visit 1 goes root -> mid -> mid_m0 with a bad value for mid (-0.5 -> +0.5
    // at root), diluting mid and root->mid before the mate is found.
    // For "puct-dag", the first visit syncs pre-inserted `mid` via divergence
    // short-circuit, so run one more visit to reach mid_m0.
    if (name == "puct-dag") {
      Visit sync = MakeVisit(root);
      ASSERT_EQ(engine->RunVisit(sync, metrics, false),
                SearchAlgorithm::RunResult::kCompleted);
    }
    Visit v1 = MakeVisit(root);
    ASSERT_EQ(engine->RunVisit(v1, metrics, false),
              SearchAlgorithm::RunResult::kNeedsMaterialization);
    ASSERT_EQ(v1.path.size(), 2u);
    ASSERT_EQ(v1.path[1].move, mid_m0);
    engine->BackupVisit(v1, {.q = 0.5f}, metrics, TerminalKind::kNonTerminal);

    // Visit 2 goes root -> mid -> mid_m1 -> mate_leaf (proves mid = +1 win,
    // root->mid = -1 loss).
    Visit v2 = MakeVisit(root);
    ASSERT_EQ(engine->RunVisit(v2, metrics, false),
              SearchAlgorithm::RunResult::kCompleted);
    ASSERT_EQ(v2.path.size(), 2u);
    ASSERT_EQ(v2.path[1].move, mid_m1);

    // `mid` is now proven win (+1, mate in 1); its ThinkingInfo shows mate 1.
    ThinkingInfo mid_info;
    engine->FillThinkingInfo(mid, mid_info);
    EXPECT_EQ(mid_info.mate, 1);

    // `root->move_a` is now proven loss, so `root`'s best move is move_b
    // (untried) and `GetNodeSummary` excludes proven-loss move_a's visits.
    const NodeSummary root_summary = engine->GetNodeSummary(root.key);
    EXPECT_FALSE(root_summary.decided);
    EXPECT_EQ(root_summary.best_move, move_b);
    EXPECT_EQ(root_summary.best_edge_visits, 0u);
    EXPECT_EQ(root_summary.second_edge_visits, 0u);

    // Because `root`'s pre-proof visits through move_a were adjusted to -1.0,
    // root's own stats reflect exact loss on move_a:
    //   puct: (0 + 2 * -1) / 3 = -2/3
    //   puct-dag (with 1 initial sync visit): (0 + 3 * -1) / 4 = -3/4
    ThinkingInfo root_info;
    engine->FillThinkingInfo(root, root_info);
    ASSERT_TRUE(root_info.score);
    const float expected_q = (name == "puct-dag") ? -3.0f / 4.0f : -2.0f / 3.0f;
    EXPECT_EQ(*root_info.score, CentipawnsFromQ(expected_q));
  }
}

TEST(Lc5PuctTest, PuctDagTwoFoldRepetitionDoesNotPoisonSharedParent) {
  // 1. Nf3 Nf6 2. Ng1 reaches `parent` (ply 3), where `move_rep` (Ng8) repeats
  // startpos. Build up 20 visits on `parent`'s `move_rep` edge from a
  // non-repeating origin (so it has Q = +0.8), then hit a path-dependent
  // 2-fold repetition through `parent -> move_rep` from startpos. PuctDag must
  // average the single repetition visit rather than wiping all 20 prior visits
  // to 0.0.
  const Move w_nf3 = Move::White({kFileG, kRank1}, {kFileF, kRank3});
  const Move b_nf6 = Move::White({kFileG, kRank1}, {kFileF, kRank3});
  const Move w_ng1 = Move::White({kFileF, kRank3}, {kFileG, kRank1});
  const Move move_rep = Move::White({kFileF, kRank3}, {kFileG, kRank1});

  auto engine = MakeConfiguredEngine("puct-dag", /*sticky_endgames=*/true);
  Metrics metrics;
  PositionHistory h;
  h.Reset(Position::FromFen(ChessBoard::kStartposFen));
  const VisitOrigin root{.key = MakeNodeKey(h, 0), .history = h};
  ASSERT_TRUE(engine->InsertNode(MakeNodeKey(h, 0),
                                 {.moves = {w_nf3}, .priors = {1.0f}}));
  h.Append(w_nf3);
  ASSERT_TRUE(engine->InsertNode(MakeNodeKey(h, 0),
                                 {.moves = {b_nf6}, .priors = {1.0f}}));
  h.Append(b_nf6);
  ASSERT_TRUE(engine->InsertNode(MakeNodeKey(h, 0),
                                 {.moves = {w_ng1}, .priors = {1.0f}}));
  h.Append(w_ng1);
  const VisitOrigin parent_origin{.key = MakeNodeKey(h, 0), .history = h};
  ASSERT_TRUE(engine->InsertNode(
      parent_origin.key,
      {.leaf = {.q = 0.8f}, .moves = {move_rep}, .priors = {1.0f}}));

  // Build 20 non-repeating visits from `parent_origin` (starting a fresh
  // history at `parent_origin` so `move_rep` is not a 2-fold repetition).
  PositionHistory non_rep_history;
  non_rep_history.Reset(parent_origin.history.Last());
  const VisitOrigin non_rep_origin{.key = MakeNodeKey(non_rep_history, 0),
                                   .history = non_rep_history};
  ASSERT_EQ(non_rep_origin.key, parent_origin.key);
  for (int i = 0; i < 20; ++i) {
    Visit v = MakeVisit(non_rep_origin);
    ASSERT_EQ(engine->RunVisit(v, metrics, false),
              SearchAlgorithm::RunResult::kNeedsMaterialization);
    engine->BackupVisit(v, {.q = -0.8f}, metrics, TerminalKind::kNonTerminal);
  }

  // Visits from `root` first sync the 3 pre-inserted intermediate edges via
  // divergence short-circuit, then trigger the path-dependent 2-fold repetition
  // at `parent_origin -> move_rep`.
  for (int i = 0; i < 4; ++i) {
    Visit rep_visit = MakeVisit(root);
    ASSERT_EQ(engine->RunVisit(rep_visit, metrics, false),
              SearchAlgorithm::RunResult::kCompleted);
    if (metrics.two_fold_visits.load() == 1u) break;
  }
  EXPECT_EQ(metrics.two_fold_visits.load(), 1u);

  // `parent_origin`'s edge should be ~(20 * 0.8 + 0.0) / 21 = 0.7619, NOT 0.0!
  ThinkingInfo info;
  engine->FillThinkingInfo(parent_origin, info);
  ASSERT_TRUE(info.score);
  EXPECT_EQ(*info.score, CentipawnsFromQ(16.0f / 21.0f));
}

TEST(Lc5PuctTest, PuctDagTwoFoldOnTransposedChildDoesNotPingPong) {
  // P1 (White Kg1, Black Ka8) and P2 (White Kh1, Black Ka8) both reach the
  // shared node A (White Kh2, Black Ka8, rule50 = 1) in 1 ply. From A, the line
  // Kb8 -> Kg1 -> Ka8 reaches P1': a 2-fold repetition when started from P1,
  // but a non-repeating position when started from P2.
  PositionHistory p1_h;
  p1_h.Reset(Position::FromFen("k7/p7/P7/8/8/8/8/6K1 w - - 0 1"));
  PositionHistory p2_h;
  p2_h.Reset(Position::FromFen("k7/p7/P7/8/8/8/8/7K w - - 0 1"));

  const Move kg1_kh2 = Move::White({kFileG, kRank1}, {kFileH, kRank2});
  const Move kh1_kh2 = Move::White({kFileH, kRank1}, {kFileH, kRank2});
  const Move ka8_kb8 = Move::White({kFileA, kRank1}, {kFileB, kRank1});
  const Move kh2_kg1 = Move::White({kFileH, kRank2}, {kFileG, kRank1});
  const Move kb8_ka8 = Move::White({kFileB, kRank1}, {kFileA, kRank1});

  const VisitOrigin p1{.key = MakeNodeKey(p1_h, 0), .history = p1_h};
  const VisitOrigin p2{.key = MakeNodeKey(p2_h, 0), .history = p2_h};

  PositionHistory a_h = p1_h;
  a_h.Append(kg1_kh2);
  PositionHistory a_via_p2 = p2_h;
  a_via_p2.Append(kh1_kh2);
  ASSERT_EQ(MakeNodeKey(a_h, 0), MakeNodeKey(a_via_p2, 0));

  PositionHistory b_h = a_h;
  b_h.Append(ka8_kb8);
  PositionHistory c_h = b_h;
  c_h.Append(kh2_kg1);

  auto engine = MakeConfiguredEngine("puct-dag", /*sticky_endgames=*/true);
  Metrics metrics;
  ASSERT_TRUE(engine->InsertNode(
      p1.key, {.leaf = {.q = 0.0f}, .moves = {kg1_kh2}, .priors = {1.0f}}));
  ASSERT_TRUE(engine->InsertNode(
      p2.key, {.leaf = {.q = 0.0f}, .moves = {kh1_kh2}, .priors = {1.0f}}));
  ASSERT_TRUE(engine->InsertNode(
      MakeNodeKey(a_h, 0),
      {.leaf = {.q = -0.7f}, .moves = {ka8_kb8}, .priors = {1.0f}}));
  ASSERT_TRUE(engine->InsertNode(
      MakeNodeKey(b_h, 0),
      {.leaf = {.q = 0.7f}, .moves = {kh2_kg1}, .priors = {1.0f}}));
  ASSERT_TRUE(engine->InsertNode(
      MakeNodeKey(c_h, 0),
      {.leaf = {.q = -0.7f}, .moves = {kb8_ka8}, .priors = {1.0f}}));

  // Build 20 non-repeating visits through P2 -> A -> B -> C -> P1' at +0.7 for
  // White (A.stats.q = -0.7 with >20 visits).
  for (int i = 0; i < 23; ++i) {
    Visit v = MakeVisit(p2);
    const auto res = engine->RunVisit(v, metrics, false);
    if (res == SearchAlgorithm::RunResult::kCompleted) continue;
    ASSERT_EQ(v.path.size(), 4u);
    engine->BackupVisit(v, {.q = 0.7f}, metrics, TerminalKind::kNonTerminal);
  }
  ASSERT_EQ(metrics.two_fold_visits.load(), 0u);

  // Visit 1 from P1 syncs the untried edge P1 -> A to +0.7.
  Visit sync_p1 = MakeVisit(p1);
  ASSERT_EQ(engine->RunVisit(sync_p1, metrics, false),
            SearchAlgorithm::RunResult::kCompleted);
  ASSERT_EQ(sync_p1.path.size(), 1u);

  // Subsequent visits from P1 hit the 4-ply 2-fold repetition at P1'. Once
  // P1 -> A marks `has_path_dependent`, GetDivergentChildBackup must NOT
  // short-circuit on later visits (which would ping-pong P1 -> A back to +0.7).
  for (int i = 1; i <= 10; ++i) {
    Visit v = MakeVisit(p1);
    ASSERT_EQ(engine->RunVisit(v, metrics, false),
              SearchAlgorithm::RunResult::kCompleted);
    EXPECT_EQ(v.path.size(), 4u);
    EXPECT_EQ(metrics.two_fold_visits.load(), static_cast<uint64_t>(i));
  }

  // P1's edge averaged 1 initial sync (+0.7) and 10 two-fold draws (0.0):
  // 0.7 / 11 ≈ +0.0636 (NOT wiped back to +0.70!).
  ThinkingInfo p1_info;
  engine->FillThinkingInfo(p1, p1_info);
  ASSERT_TRUE(p1_info.score);
  EXPECT_EQ(*p1_info.score, CentipawnsFromQ(0.7f / 11.0f));
}

TEST(Lc5PuctTest, PuctDagAncestorsAboveSelfContainedCycleShareFullDagValue) {
  // R1 (White Kh1) and R2 (White Kf1) both transpose into P1 (White Kg2, Black
  // Ka8, rule50 = 1). Below P1, `ka8_kb8` leads into a 4-ply cycle back to P1',
  // while `ka8_ka7` is a non-repeating branch. Because the cycle is
  // self-contained below P1, DAG edges above P1 (R1 -> P1 and R2 -> P1) must
  // still receive P1's full MakeCurrentBackup value and keep divergence
  // short-circuiting active.
  PositionHistory r1_h;
  r1_h.Reset(Position::FromFen("k7/7p/7P/8/8/8/8/7K w - - 0 1"));
  PositionHistory r2_h;
  r2_h.Reset(Position::FromFen("k7/7p/7P/8/8/8/8/5K2 w - - 0 1"));

  const Move kh1_kg2 = Move::White({kFileH, kRank1}, {kFileG, kRank2});
  const Move kf1_kg2 = Move::White({kFileF, kRank1}, {kFileG, kRank2});
  const Move ka8_ka7 = Move::White({kFileA, kRank1}, {kFileA, kRank2});
  const Move ka8_kb8 = Move::White({kFileA, kRank1}, {kFileB, kRank1});
  const Move kg2_kg1 = Move::White({kFileG, kRank2}, {kFileG, kRank1});
  const Move kb8_ka8 = Move::White({kFileB, kRank1}, {kFileA, kRank1});
  const Move kg1_kg2 = Move::White({kFileG, kRank1}, {kFileG, kRank2});

  const VisitOrigin r1{.key = MakeNodeKey(r1_h, 0), .history = r1_h};
  const VisitOrigin r2{.key = MakeNodeKey(r2_h, 0), .history = r2_h};

  PositionHistory p1_h = r1_h;
  p1_h.Append(kh1_kg2);
  PositionHistory p1_via_r2 = r2_h;
  p1_via_r2.Append(kf1_kg2);
  const NodeKey p1_key = MakeNodeKey(p1_h, 0);
  ASSERT_EQ(p1_key, MakeNodeKey(p1_via_r2, 0));

  PositionHistory a_h = p1_h;
  a_h.Append(ka8_kb8);
  PositionHistory b_h = a_h;
  b_h.Append(kg2_kg1);
  PositionHistory c_h = b_h;
  c_h.Append(kb8_ka8);

  // With CPuct = 5 and priors {0.7, 0.3} at P1, the first 3 visits at P1 pick
  // `ka8_ka7` (at +0.8 for Black) and the 4th visit explores `ka8_kb8`.
  // With CPuct = 10 and equal priors {0.5, 0.5} at P1, visits from R2
  // alternate between `ka8_ka7` (+0.8 for Black) and syncing the 3 edges of
  // `ka8_kb8 -> kg2_kg1 -> kb8_ka8` (0.0), leaving `ka8_kb8` highest-scoring
  // for the very next visit through P1.
  auto engine = MakeConfiguredEngine("puct-dag", /*sticky_endgames=*/true,
                                     /*cpuct=*/10.0f);
  Metrics metrics;
  ASSERT_TRUE(engine->InsertNode(
      r1.key, {.leaf = {.q = 0.0f}, .moves = {kh1_kg2}, .priors = {1.0f}}));
  ASSERT_TRUE(engine->InsertNode(
      r2.key, {.leaf = {.q = 0.0f}, .moves = {kf1_kg2}, .priors = {1.0f}}));
  ASSERT_TRUE(engine->InsertNode(p1_key, {.leaf = {.q = 0.8f},
                                          .moves = {ka8_ka7, ka8_kb8},
                                          .priors = {0.5f, 0.5f}}));
  ASSERT_TRUE(engine->InsertNode(
      MakeNodeKey(a_h, 0),
      {.leaf = {.q = 0.0f}, .moves = {kg2_kg1}, .priors = {1.0f}}));
  ASSERT_TRUE(engine->InsertNode(
      MakeNodeKey(b_h, 0),
      {.leaf = {.q = 0.0f}, .moves = {kb8_ka8}, .priors = {1.0f}}));
  ASSERT_TRUE(engine->InsertNode(
      MakeNodeKey(c_h, 0),
      {.leaf = {.q = 0.0f}, .moves = {kg1_kg2}, .priors = {1.0f}}));

  // Run 9 visits from R2: 1 syncs P1, 5 evaluate `ka8_ka7` at +0.8 for Black,
  // and 3 sync `P1 -> A`, `A -> B`, and `B -> C` at 0.0 (no 2-fold yet).
  // P1 now has 9 visits with mean (6 * 0.8 + 3 * 0.0) / 9 = +4.8 / 9.
  for (int i = 0; i < 9; ++i) {
    Visit v = MakeVisit(r2);
    const auto res = engine->RunVisit(v, metrics, false);
    if (res == SearchAlgorithm::RunResult::kCompleted) continue;
    ASSERT_EQ(v.path.size(), 2u);
    ASSERT_EQ(v.path[1].move, ka8_ka7);
    engine->BackupVisit(v, {.q = -0.8f}, metrics, TerminalKind::kNonTerminal);
  }
  ASSERT_EQ(metrics.two_fold_visits.load(), 0u);

  // Visit 1 from R1 syncs R1 -> P1 (-4.8 / 9 for R1).
  Visit sync_r1 = MakeVisit(r1);
  ASSERT_EQ(engine->RunVisit(sync_r1, metrics, false),
            SearchAlgorithm::RunResult::kCompleted);
  ASSERT_EQ(sync_r1.path.size(), 1u);

  // Visit 2 from R1 descends into P1 and explores `ka8_kb8` all the way to P1',
  // hitting the 4-ply 2-fold repetition of P1 (total path length 5). P1's mean
  // becomes 4.8 / 10 = +0.48. Above P1, R1 -> P1 must receive P1's full
  // MakeCurrentBackup (-0.48), NOT average_only ((-4.8/9 + 0.0) / 2 = -0.267)!
  Visit rep_from_r1 = MakeVisit(r1);
  ASSERT_EQ(engine->RunVisit(rep_from_r1, metrics, false),
            SearchAlgorithm::RunResult::kCompleted);
  EXPECT_EQ(rep_from_r1.path.size(), 5u);
  EXPECT_EQ(metrics.two_fold_visits.load(), 1u);

  ThinkingInfo r1_info;
  engine->FillThinkingInfo(r1, r1_info);
  ASSERT_TRUE(r1_info.score);
  EXPECT_EQ(*r1_info.score, CentipawnsFromQ(-0.48f));

  // Verify R1 -> P1 did NOT set `has_path_dependent`: after R2 shifts P1's
  // mean via `ka8_ka7`, the next visit from R1 still short-circuits at P1!
  for (int i = 0; i < 6; ++i) {
    Visit v = MakeVisit(r2);
    const auto res = engine->RunVisit(v, metrics, false);
    if (res == SearchAlgorithm::RunResult::kCompleted) continue;
    ASSERT_EQ(v.path[1].move, ka8_ka7);
    engine->BackupVisit(v, {.q = 0.9f}, metrics, TerminalKind::kNonTerminal);
  }
  Visit refresh_r1 = MakeVisit(r1);
  ASSERT_EQ(engine->RunVisit(refresh_r1, metrics, false),
            SearchAlgorithm::RunResult::kCompleted);
  EXPECT_EQ(refresh_r1.path.size(), 1u);
}

TEST(Lc5PuctTest, PuctDagDoublePrecisionPreventsCancellationDrift) {
  const VisitOrigin root = StartOrigin();
  const Move move_a = M(kFileA, kFileA);
  auto engine = MakeConfiguredEngine("puct-dag", /*sticky_endgames=*/true);
  ASSERT_TRUE(engine->InsertNode(
      root.key, {.leaf = {.q = 0.0f}, .moves = {move_a}, .priors = {1.0f}}));
  Metrics metrics;
  // 20,000 updates oscillating between +0.5 and +0.5001 on the same edge.
  for (int i = 0; i < 20000; ++i) {
    Visit v = MakeVisit(root);
    ASSERT_EQ(engine->RunVisit(v, metrics, false),
              SearchAlgorithm::RunResult::kNeedsMaterialization);
    const float child_q = (i % 2 == 0) ? -0.5f : -0.5001f;
    engine->BackupVisit(v, {.q = child_q}, metrics, TerminalKind::kNonTerminal);
  }
  ThinkingInfo info;
  engine->FillThinkingInfo(root, info);
  ASSERT_TRUE(info.score);
  EXPECT_EQ(*info.score, CentipawnsFromQ(0.5001f));
}

TEST(Lc5PuctTest, PuctDagEvictionReMaterializationDoesNotWipeEdge) {
  const VisitOrigin root = StartOrigin();
  const Move move_a = M(kFileA, kFileA);
  VisitOrigin child = root;
  child.history.Append(move_a);
  child.key = MakeNodeKey(child.history, 0);
  const Move reply = child.history.Last().GetBoard().GenerateLegalMoves()[0];
  Metrics metrics;

  auto engine = MakeConfiguredEngine("puct-dag", /*sticky_endgames=*/true);
  ASSERT_TRUE(engine->InsertNode(
      root.key, {.leaf = {.q = 0.0f}, .moves = {move_a}, .priors = {1.0f}}));
  ASSERT_TRUE(engine->InsertNode(
      child.key, {.leaf = {.q = -0.8f}, .moves = {reply}, .priors = {1.0f}}));

  // Build 10 visits through root -> child at child_q = -0.8 (+0.8 for root).
  // Visit 1 syncs pre-inserted `child` via divergence short-circuit; visits
  // 2..10 descend to the unmaterialized grandchild.
  for (int i = 0; i < 10; ++i) {
    Visit v = MakeVisit(root);
    const auto res = engine->RunVisit(v, metrics, false);
    if (i == 0) {
      ASSERT_EQ(res, SearchAlgorithm::RunResult::kCompleted);
      continue;
    }
    ASSERT_EQ(res, SearchAlgorithm::RunResult::kNeedsMaterialization);
    ASSERT_EQ(v.path.size(), 2u);
    engine->BackupVisit(v, {.q = 0.8f}, metrics, TerminalKind::kNonTerminal);
  }
  // Evict `child` (keeping `root`), then re-materialize `child` with a bad
  // 1-visit eval (q = +0.6, which is -0.6 for root).
  ASSERT_EQ(engine->Evict(nullptr, 10, root.key, nullptr), 1u);
  ASSERT_FALSE(engine->ContainsNode(child.key));
  ASSERT_TRUE(engine->InsertNode(
      child.key, {.leaf = {.q = 0.6f}, .moves = {reply}, .priors = {1.0f}}));

  // A visit traverses root -> re-materialized child -> grandchild (q = -0.6).
  // Because child has fewer visits (1) than root's edge (10), PuctDag must NOT
  // short-circuit on divergence (which would loop) and must average this visit
  // rather than wiping all 10 prior visits to -0.6.
  Visit v = MakeVisit(root);
  ASSERT_EQ(engine->RunVisit(v, metrics, false),
            SearchAlgorithm::RunResult::kNeedsMaterialization);
  ASSERT_EQ(v.path.size(), 2u);
  engine->BackupVisit(v, {.q = -0.6f}, metrics, TerminalKind::kNonTerminal);

  ThinkingInfo info;
  engine->FillThinkingInfo(root, info);
  ASSERT_TRUE(info.score);
  // (10 * 0.8 + (-0.6)) / 11 = 7.4 / 11 ≈ 0.6727 (not -0.6!).
  EXPECT_EQ(*info.score, CentipawnsFromQ(7.4f / 11.0f));
}

TEST(Lc5PuctTest, PuctDagDivergenceShortCircuitRefreshesWithoutLeafEval) {
  // Kings and blocked pawns: 1. Kg1 Kb8 2. Kg2 and 1. Kh2 Kb8 2. Kg2 transpose
  // to the same `shared` node at HistoryKeyLength = 0.
  PositionHistory root_h;
  root_h.Reset(Position::FromFen("k7/p7/P7/8/8/8/8/7K w - - 0 1"));
  const Move kg1 = Move::White({kFileH, kRank1}, {kFileG, kRank1});
  const Move kh2 = Move::White({kFileH, kRank1}, {kFileH, kRank2});
  const Move kb8 = Move::White({kFileA, kRank1}, {kFileB, kRank1});
  const Move kg1_kg2 = Move::White({kFileG, kRank1}, {kFileG, kRank2});
  const Move kh2_kg2 = Move::White({kFileH, kRank2}, {kFileG, kRank2});

  PositionHistory p1_h = root_h;
  p1_h.Append(kg1);
  p1_h.Append(kb8);
  PositionHistory p2_h = root_h;
  p2_h.Append(kh2);
  p2_h.Append(kb8);
  PositionHistory shared_h = p1_h;
  shared_h.Append(kg1_kg2);
  const Move shared_reply = shared_h.Last().GetBoard().GenerateLegalMoves()[0];

  const VisitOrigin p1{.key = MakeNodeKey(p1_h, 0), .history = p1_h};
  const VisitOrigin p2{.key = MakeNodeKey(p2_h, 0), .history = p2_h};
  const VisitOrigin shared{.key = MakeNodeKey(shared_h, 0),
                           .history = shared_h};
  PositionHistory shared_via_p2 = p2_h;
  shared_via_p2.Append(kh2_kg2);
  ASSERT_EQ(MakeNodeKey(shared_via_p2, 0), shared.key);

  auto engine = MakeConfiguredEngine("puct-dag", /*sticky_endgames=*/true);
  Metrics metrics;
  ASSERT_TRUE(engine->InsertNode(
      p1.key, {.leaf = {.q = 0.0f}, .moves = {kg1_kg2}, .priors = {1.0f}}));
  ASSERT_TRUE(engine->InsertNode(
      p2.key, {.leaf = {.q = 0.0f}, .moves = {kh2_kg2}, .priors = {1.0f}}));
  ASSERT_TRUE(engine->InsertNode(
      shared.key,
      {.leaf = {.q = -0.2f}, .moves = {shared_reply}, .priors = {1.0f}}));

  // Sync p1 -> shared: short-circuits on untried edge and learns +0.2.
  Visit sync_p1 = MakeVisit(p1);
  ASSERT_EQ(engine->RunVisit(sync_p1, metrics, false),
            SearchAlgorithm::RunResult::kCompleted);
  ASSERT_EQ(sync_p1.path.size(), 1u);
  ThinkingInfo p1_info;
  engine->FillThinkingInfo(p1, p1_info);
  EXPECT_EQ(p1_info.score, CentipawnsFromQ(0.2f));

  // Now update `shared` via `p2` with 5 visits at grandchild q = +0.9 (which is
  // -0.9 for `shared`, pulling `shared`'s mean far away from -0.2).
  Visit sync_p2 = MakeVisit(p2);
  ASSERT_EQ(engine->RunVisit(sync_p2, metrics, false),
            SearchAlgorithm::RunResult::kCompleted);
  for (int i = 0; i < 5; ++i) {
    Visit v = MakeVisit(p2);
    ASSERT_EQ(engine->RunVisit(v, metrics, false),
              SearchAlgorithm::RunResult::kNeedsMaterialization);
    ASSERT_EQ(v.path.size(), 2u);
    engine->BackupVisit(v, {.q = 0.9f}, metrics, TerminalKind::kNonTerminal);
  }
  // `shared` now has 6 visits with mean (-0.2 + 5 * -0.9) / 6 = -4.7 / 6.
  // Next visit from `p1` must short-circuit at `shared` WITHOUT descending to
  // a leaf, refreshing `p1`'s edge to +4.7 / 6!
  const uint64_t shared_visits_before =
      engine->GetNodeSummary(shared.key).visits;
  Visit refresh_p1 = MakeVisit(p1);
  ASSERT_EQ(engine->RunVisit(refresh_p1, metrics, false),
            SearchAlgorithm::RunResult::kCompleted);
  EXPECT_EQ(refresh_p1.path.size(), 1u);
  EXPECT_EQ(engine->GetNodeSummary(shared.key).visits, shared_visits_before);
  engine->FillThinkingInfo(p1, p1_info);
  EXPECT_EQ(p1_info.score, CentipawnsFromQ(4.7f / 6.0f));

  // Once refreshed, the next visit from `p1` no longer diverges and descends
  // through `shared` to its grandchild.
  Visit descend_p1 = MakeVisit(p1);
  EXPECT_EQ(engine->RunVisit(descend_p1, metrics, false),
            SearchAlgorithm::RunResult::kNeedsMaterialization);
  EXPECT_EQ(descend_p1.path.size(), 2u);
  engine->CancelVisit(descend_p1);
}

TEST(Lc5PuctTest, PuctDagEvictedProvenChildDoesNotLoopOrWipeBounds) {
  // Build root -> mid -> mate_leaf so `mid` is proven win (+1) and `root->mid`
  // is proven loss (-1) with 2 visits. Then evict `mid` and re-materialize it
  // as an unproven 1-visit node (bounds [-1, 1]). The next visit must descend
  // into `mid` (not short-circuit forever on bounds mismatch or wipe
  // `root->mid`'s proven bound).
  const VisitOrigin root = StartOrigin();
  const Move move_a = M(kFileA, kFileA);
  VisitOrigin mid = root;
  mid.history.Append(move_a);
  mid.key = MakeNodeKey(mid.history, 0);
  const auto mid_legal = mid.history.Last().GetBoard().GenerateLegalMoves();
  const Move mid_m0 = mid_legal[0];
  VisitOrigin mate_leaf = mid;
  mate_leaf.history.Append(mid_m0);
  mate_leaf.key = MakeNodeKey(mate_leaf.history, 0);
  Metrics metrics;

  auto engine = MakeConfiguredEngine("puct-dag", /*sticky_endgames=*/true);
  ASSERT_TRUE(
      engine->InsertNode(root.key, {.moves = {move_a}, .priors = {1.0f}}));
  ASSERT_TRUE(
      engine->InsertNode(mid.key, {.moves = {mid_m0}, .priors = {1.0f}}));
  ASSERT_TRUE(engine->InsertNode(
      mate_leaf.key, {.terminal = TerminalKind::kCheckmate,
                      .leaf = TerminalValue(TerminalKind::kCheckmate),
                      .moves = {},
                      .priors = {}}));

  // Visit 1 syncs pre-inserted `mid`; visit 2 reaches `mate_leaf`, proving
  // `mid` (+1) and `root` (-1).
  Visit sync = MakeVisit(root);
  ASSERT_EQ(engine->RunVisit(sync, metrics, false),
            SearchAlgorithm::RunResult::kCompleted);
  Visit prove = MakeVisit(root);
  ASSERT_EQ(engine->RunVisit(prove, metrics, false),
            SearchAlgorithm::RunResult::kCompleted);
  ASSERT_TRUE(engine->GetNodeSummary(root.key).decided);

  // Evict `mid` and `mate_leaf` (keeping `root`), then re-materialize `mid`
  // with 1 unproven visit (bounds [-1, 1]).
  ASSERT_EQ(engine->Evict(nullptr, 10, root.key, nullptr), 2u);
  ASSERT_TRUE(engine->InsertNode(
      mid.key, {.leaf = {.q = 0.0f}, .moves = {mid_m0}, .priors = {1.0f}}));

  // Next visit from `root` (stop_at_proven is false at root) must descend
  // through `mid` to `mate_leaf` (kNeedsMaterialization), NOT short-circuit at
  // `mid`!
  Visit after_evict = MakeVisit(root);
  EXPECT_EQ(engine->RunVisit(after_evict, metrics, false),
            SearchAlgorithm::RunResult::kNeedsMaterialization);
  EXPECT_EQ(after_evict.path.size(), 2u);
  engine->CancelVisit(after_evict);
  // `root` retains its proven status.
  EXPECT_TRUE(engine->GetNodeSummary(root.key).decided);
}

}  // namespace
}  // namespace lczero::lc5

int main(int argc, char** argv) {
  lczero::InitializeMagicBitboards();
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}

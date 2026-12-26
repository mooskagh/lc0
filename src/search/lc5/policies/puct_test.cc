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
  return {.stats = {.visits = visits, .q = q, .m = m}};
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
    std::string_view name, bool sticky_endgames = false,
    int history_key_length = 7) {
  OptionsParser parser;
  Settings::Populate(&parser);
  PopulatePolicyOptions(&parser);
  parser.SetUciOption("CPuct", "1");
  parser.SetUciOption("CPuctBase", "100");
  parser.SetUciOption("CPuctFactor", "0");
  parser.SetUciOption("FpuStrategy", "absolute");
  parser.SetUciOption("FpuValue", "0");
  parser.SetUciOption("MovesLeft", "false");
  parser.SetUciOption("StickyEndgames", sticky_endgames ? "true" : "false");
  parser.SetUciOption("HistoryKeyLength", std::to_string(history_key_length));
  auto engine = MakeSearchAlgorithm(name);
  engine->Configure(parser.GetOptionsDict(), kMlh);
  return engine;
}

VisitOrigin StartOrigin() {
  PositionHistory history;
  history.Reset(Position::FromFen(ChessBoard::kStartposFen));
  return {.key = MakeNodeKey(history, 7), .history = std::move(history)};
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
  parser.SetUciOption("StickyEndgames", "false");
  const auto params = PuctParams::FromOptions(parser.GetOptionsDict(), kMlh);
  EXPECT_EQ(params.cpuct, 3.0f);
  EXPECT_EQ(params.fpu_strategy, FpuStrategy::kAbsolute);
  EXPECT_TRUE(params.moves_left.enabled);
  EXPECT_EQ(params.moves_left.slope, 0.01f);
  EXPECT_FALSE(params.sticky_endgames);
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

TEST(Lc5PuctTest, InFlightCountsInTotals) {
  Tried tried = MakeTried(1, 0.25f);
  tried.in_flight = 3;
  const Node node{.stats = {.visits = 2},
                  .edges = {MakeEdge(kFileA, 0.5f), MakeEdge(kFileB, 0.3f)},
                  .tried = {tried}};
  // Started totals: sqrt(N) = 2, edge A scores 0.25 + 0.5 * 2 / 5 = 0.45 and
  // edge B 0.3 * 2 = 0.6. (Counting only completed visits, sqrt(N) = 1 would
  // pick A: 0.35 against 0.3.)
  EXPECT_EQ(TestPolicy::PickEdgeToVisit(node, TestParams()), 1u);
}

TEST(Lc5PuctTest, MovesLeftPrefersShorterWinsAndLongerLosses) {
  auto params = TestParams();
  params.moves_left.enabled = true;
  const auto select = [&](float node_q, float edge_q) {
    // Equal priors and visits, so without moves-left the tie goes to edge A.
    // The node has M 20; edge A's child has M 30 (10 plies longer) and edge
    // B's child M 10 (10 plies shorter).
    const Node node{
        .stats = {.visits = 3, .q = node_q, .m = 20.0f},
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

  node.tried[1].stats = {.visits = 2, .q = -0.5f};
  node.tried[2].stats = {.visits = 2, .q = 0.1f};
  EXPECT_EQ(TestPolicy::GetBestMove(node, TestParams()), node.edges[2].move);

  node.tried[1].stats.q = 0.1f;
  EXPECT_EQ(TestPolicy::GetBestMove(node, TestParams()), node.edges[1].move);

  node.tried[0].stats = {.visits = 3, .q = -1.0f};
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

  describe({.visits = 1, .q = 0.0f, .d = 1.0f}, info);
  ASSERT_TRUE(info.score);
  EXPECT_EQ(*info.score, 0);
  ASSERT_TRUE(info.wdl);
  EXPECT_EQ(info.wdl->w, 0);
  EXPECT_EQ(info.wdl->d, 1000);
  EXPECT_EQ(info.wdl->l, 0);

  describe({.visits = 1, .q = 0.5f}, info);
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
        Node{.stats = {.visits = 2,
                       .q = static_cast<float>(bounds.lower),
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
  parser.SetUciOption("Lc5Policy", "puct");
  parser.SetUciOption("CPuct", "3");
  EXPECT_EQ(PolicyName(parser.GetOptionsDict()), "puct");
  EXPECT_EQ(PuctParams::FromOptions(parser.GetOptionsDict(), kMlh).cpuct, 3.0f);
  EXPECT_NE(MakeSearchAlgorithm("puct"), nullptr);
  EXPECT_NE(MakeSearchAlgorithm("puct-dag"), nullptr);
}

TEST(Lc5PuctTest, PuctAveragesWhileDagReplacesEdgeValue) {
  // Edge A gets 3 visits at +0.8 (child -0.8), then child shifts via another
  // path to -0.2 (more visits than edge A), and a 4th visit through edge A
  // brings +0.2. With N = 4, sqrt(N) = 2: A scores q + 0.5 * 2 / 5 = q + 0.2
  // and untried B scores 0.3 * 2 = 0.6.
  // "puct" averages A to 0.65 (0.85 > 0.6, root mean 0.68); "puct-dag" replaces
  // A with 0.2 (0.4 < 0.6, root mean (0.8 + 4 * 0.2) / 5 = 0.32).
  const VisitOrigin root = StartOrigin();
  const Move move_a = M(kFileA, kFileA);
  const Move move_b = M(kFileB, kFileB);
  VisitOrigin child = root;
  child.history.Append(move_a);
  child.key = MakeNodeKey(child.history, 7);
  const Move reply = child.history.Last().GetBoard().GenerateLegalMoves()[0];
  Metrics metrics;

  const auto run = [&](std::string_view name) {
    auto engine = MakeConfiguredEngine(name);
    EXPECT_TRUE(engine->InsertNode(root.key, {.leaf = {.q = 0.8f},
                                              .moves = {move_a, move_b},
                                              .priors = {0.5f, 0.3f}}));
    // First visit materializes child at -0.8 (+0.8 at root).
    Visit first = MakeVisit(root);
    EXPECT_EQ(engine->RunVisit(first, metrics, false),
              SearchAlgorithm::RunResult::kNeedsMaterialization);
    EXPECT_EQ(first.path.size(), 1u);
    EXPECT_EQ(first.path.front().move, move_a);
    EXPECT_TRUE(engine->InsertNode(
        child.key, {.leaf = {.q = -0.8f}, .moves = {reply}, .priors = {1.0f}}));
    engine->BackupVisit(first, {.q = -0.8f}, metrics,
                        TerminalKind::kNonTerminal);
    // Visits 2 and 3 descend through child and keep child at -0.8 (+0.8 at
    // root).
    for (int i = 0; i < 2; ++i) {
      Visit visit = MakeVisit(root);
      EXPECT_EQ(engine->RunVisit(visit, metrics, false),
                SearchAlgorithm::RunResult::kNeedsMaterialization);
      EXPECT_EQ(visit.path.size(), 2u);
      EXPECT_EQ(visit.path.front().move, move_a);
      engine->BackupVisit(visit, {.q = 0.8f}, metrics,
                          TerminalKind::kNonTerminal);
    }
    // External visits shift child to mean -0.2 across 9 visits (> 3 on edge A):
    // (3 * -0.8 + 6 * 0.1) / 9 = -0.2.
    for (int i = 0; i < 6; ++i) {
      Visit ext = MakeVisit(child);
      EXPECT_EQ(engine->RunVisit(ext, metrics, false),
                SearchAlgorithm::RunResult::kNeedsMaterialization);
      engine->BackupVisit(ext, {.q = -0.1f}, metrics,
                          TerminalKind::kNonTerminal);
    }
    // 4th visit through root -> move_a: "puct-dag" syncs child's -0.2 (+0.2 at
    // root) and replaces all 3 prior edge visits; "puct" descends and averages
    // one sample of +0.2 into edge A.
    Visit fourth = MakeVisit(root);
    const auto res = engine->RunVisit(fourth, metrics, false);
    if (name == "puct-dag") {
      EXPECT_EQ(res, SearchAlgorithm::RunResult::kCompleted);
    } else {
      EXPECT_EQ(res, SearchAlgorithm::RunResult::kNeedsMaterialization);
      engine->BackupVisit(fourth, {.q = 0.2f}, metrics,
                          TerminalKind::kNonTerminal);
    }
    Visit next = MakeVisit(root);
    EXPECT_EQ(engine->RunVisit(next, metrics, false),
              SearchAlgorithm::RunResult::kNeedsMaterialization);
    const Move selected = next.path.front().move;
    engine->CancelVisit(next);
    ThinkingInfo info;
    engine->FillThinkingInfo(root, info);
    return std::pair(selected, info.score.value_or(0));
  };

  EXPECT_EQ(run("puct"), std::pair(move_a, CentipawnsFromQ(0.68f)));
  EXPECT_EQ(run("puct-dag"), std::pair(move_b, CentipawnsFromQ(0.32f)));
}

TEST(Lc5PuctTest, DagForwardsSharedChildMeanToParent) {
  const VisitOrigin root = StartOrigin();
  const Move move_a = M(kFileA, kFileA);
  VisitOrigin child = root;
  child.history.Append(move_a);
  child.key = MakeNodeKey(child.history, 7);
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
    if (name == "puct-dag") {
      // First visit through an untried edge to an already-materialized child
      // short-circuits in 0 NN evals, syncing +0.8 into root (mean +0.4).
      Visit sync = MakeVisit(root);
      EXPECT_EQ(engine->RunVisit(sync, metrics, false),
                SearchAlgorithm::RunResult::kCompleted);
      EXPECT_EQ(sync.path.size(), 1u);
      ThinkingInfo synced_info;
      engine->FillThinkingInfo(root, synced_info);
      EXPECT_EQ(synced_info.score.value_or(0), CentipawnsFromQ(0.4f));
    }
    // Next visit descends through child to an unmaterialized grandchild whose
    // leaf sample is 0.0.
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
  // current mean (-0.4 -> +0.4 at root across 2 edge visits: (0 + 2*0.4)/3).
  EXPECT_EQ(run("puct"), 0);
  EXPECT_EQ(run("puct-dag"), CentipawnsFromQ(0.8f / 3.0f));
}

TEST(Lc5PuctTest, BothPoliciesProveWinFromCheckmateChild) {
  const VisitOrigin root = StartOrigin();
  const Move move_a = M(kFileA, kFileA);
  const Move move_b = M(kFileB, kFileB);
  VisitOrigin child = root;
  child.history.Append(move_a);
  child.key = MakeNodeKey(child.history, 7);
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
    EXPECT_TRUE(engine->InsertNode(MakeNodeKey(h, 7),
                                   {.moves = {w_nf3}, .priors = {1.0f}}));
    h.Append(w_nf3);
    EXPECT_TRUE(engine->InsertNode(MakeNodeKey(h, 7),
                                   {.moves = {b_nf6}, .priors = {1.0f}}));
    h.Append(b_nf6);
    EXPECT_TRUE(engine->InsertNode(MakeNodeKey(h, 7),
                                   {.moves = {w_ng1}, .priors = {1.0f}}));
    h.Append(w_ng1);
    EXPECT_TRUE(engine->InsertNode(
        MakeNodeKey(h, 7),
        {.moves = {move_alt, move_rep}, .priors = {0.8f, 0.2f}}));
    h.Append(move_alt);
    const NodeKey alt_key = MakeNodeKey(h, 7);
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
      // Switches to move_rep, records the two-fold at ply 4, and requests
      // materialization of the two-fold node rather than stopping early;
      // backing up substitutes the two-fold draw above ply 4.
      EXPECT_EQ(res, SearchAlgorithm::RunResult::kNeedsMaterialization);
      EXPECT_EQ(metrics.visits_reselected.load(), 1u);
      EXPECT_EQ(waiter.path.size(), 4u);
      EXPECT_EQ(waiter.path.back().move, move_rep);
      ASSERT_TRUE(waiter.first_two_fold_step_index.has_value());
      EXPECT_EQ(*waiter.first_two_fold_step_index, 4u);
      engine->BackupVisit(waiter, {.q = 0.9f}, metrics,
                          TerminalKind::kNonTerminal);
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

TEST(Lc5PuctTest, PuctDagTtAndDivergenceShortCircuitAndConcurrentInFlight) {
  // 1. Kg1 Kb8 2. Kg2 and 1. Kh2 Kb8 2. Kg2 transpose to `shared` at HKL = 0.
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

  auto engine = MakeConfiguredEngine("puct-dag", /*sticky_endgames=*/true,
                                     /*history_key_length=*/0);
  Metrics metrics;
  ASSERT_TRUE(engine->InsertNode(
      p1.key, {.leaf = {.q = 0.0f}, .moves = {kg1_kg2}, .priors = {1.0f}}));
  ASSERT_TRUE(engine->InsertNode(
      p2.key, {.leaf = {.q = 0.0f}, .moves = {kh2_kg2}, .priors = {1.0f}}));
  ASSERT_TRUE(engine->InsertNode(shared.key, {.leaf = {.q = -0.2f, .m = 4.0f},
                                              .moves = {shared_reply},
                                              .priors = {1.0f}}));

  // 1. TT hit on untried edge p1 -> shared: short-circuits in 0 NN evals,
  // syncing +0.2 into p1 (mean +0.1), and descends on the very next visit.
  Visit tt_p1 = MakeVisit(p1);
  ASSERT_EQ(engine->RunVisit(tt_p1, metrics, false),
            SearchAlgorithm::RunResult::kCompleted);
  EXPECT_EQ(tt_p1.path.size(), 1u);
  EXPECT_EQ(engine->GetNodeSummary(shared.key).visits, 1u);
  ThinkingInfo p1_info;
  engine->FillThinkingInfo(p1, p1_info);
  EXPECT_EQ(p1_info.score, CentipawnsFromQ(0.1f));

  Visit no_spin = MakeVisit(p1);
  ASSERT_EQ(engine->RunVisit(no_spin, metrics, false),
            SearchAlgorithm::RunResult::kNeedsMaterialization);
  EXPECT_EQ(no_spin.path.size(), 2u);
  engine->CancelVisit(no_spin);

  // 2. Sync p2 -> shared, then shift `shared` via p2 by < thresholds (q change
  // 0.005 < 0.01, d = 0, m change < 2.0): p1 must NOT short-circuit.
  Visit tt_p2 = MakeVisit(p2);
  ASSERT_EQ(engine->RunVisit(tt_p2, metrics, false),
            SearchAlgorithm::RunResult::kCompleted);
  Visit tiny_p2 = MakeVisit(p2);
  ASSERT_EQ(engine->RunVisit(tiny_p2, metrics, false),
            SearchAlgorithm::RunResult::kNeedsMaterialization);
  // Grandchild +0.21 -> -0.21 at `shared`, mean (-0.20 + -0.21)/2 = -0.205
  // (|q_diff| = 0.005 < 0.01, m = (4 + 4)/2 = 4.0).
  engine->BackupVisit(tiny_p2, {.q = 0.21f, .m = 3.0f}, metrics,
                      TerminalKind::kNonTerminal);

  Visit below_thresh = MakeVisit(p1);
  ASSERT_EQ(engine->RunVisit(below_thresh, metrics, false),
            SearchAlgorithm::RunResult::kNeedsMaterialization);
  EXPECT_EQ(below_thresh.path.size(), 2u);
  engine->CancelVisit(below_thresh);

  // 3. Shift `shared` via p2 by >= 0.01 Q (5 visits at grandchild +0.9 -> -0.9
  // at `shared`): p1 short-circuits once in 0 evals, then descends next visit.
  for (int i = 0; i < 5; ++i) {
    Visit v = MakeVisit(p2);
    ASSERT_EQ(engine->RunVisit(v, metrics, false),
              SearchAlgorithm::RunResult::kNeedsMaterialization);
    engine->BackupVisit(v, {.q = 0.9f, .m = 3.0f}, metrics,
                        TerminalKind::kNonTerminal);
  }
  const uint64_t shared_visits_before =
      engine->GetNodeSummary(shared.key).visits;
  Visit q_refresh = MakeVisit(p1);
  ASSERT_EQ(engine->RunVisit(q_refresh, metrics, false),
            SearchAlgorithm::RunResult::kCompleted);
  EXPECT_EQ(q_refresh.path.size(), 1u);
  EXPECT_EQ(engine->GetNodeSummary(shared.key).visits, shared_visits_before);

  Visit after_q_refresh = MakeVisit(p1);
  ASSERT_EQ(engine->RunVisit(after_q_refresh, metrics, false),
            SearchAlgorithm::RunResult::kNeedsMaterialization);
  EXPECT_EQ(after_q_refresh.path.size(), 2u);
  engine->CancelVisit(after_q_refresh);

  // 4. D-only divergence (|d_diff| >= 0.01) and M-only divergence (|m_diff| >=
  // 2.0) also short-circuit once and descend on the next visit.
  const float current_shared_q = (-0.2f - 0.21f + 5.0f * -0.9f) / 7.0f;
  Visit d_shift = MakeVisit(p2);
  ASSERT_EQ(engine->RunVisit(d_shift, metrics, false),
            SearchAlgorithm::RunResult::kNeedsMaterialization);
  engine->BackupVisit(d_shift, {.q = -current_shared_q, .d = 0.40f, .m = 3.0f},
                      metrics, TerminalKind::kNonTerminal);
  Visit d_refresh = MakeVisit(p1);
  ASSERT_EQ(engine->RunVisit(d_refresh, metrics, false),
            SearchAlgorithm::RunResult::kCompleted);
  EXPECT_EQ(d_refresh.path.size(), 1u);

  Visit m_shift = MakeVisit(p2);
  ASSERT_EQ(engine->RunVisit(m_shift, metrics, false),
            SearchAlgorithm::RunResult::kNeedsMaterialization);
  engine->BackupVisit(m_shift, {.q = -current_shared_q, .d = 0.05f, .m = 40.0f},
                      metrics, TerminalKind::kNonTerminal);
  Visit m_refresh = MakeVisit(p1);
  ASSERT_EQ(engine->RunVisit(m_refresh, metrics, false),
            SearchAlgorithm::RunResult::kCompleted);
  EXPECT_EQ(m_refresh.path.size(), 1u);

  // 5. Concurrent `edge_sole_in_flight` guard: while `in_flight_1` holds a
  // reservation on `p1 -> shared`, even after `shared` diverges via `p2`, a
  // second concurrent visit `in_flight_2` on `p1 -> shared` sees in_flight == 2
  // and descends rather than issuing a redundant short-circuit.
  Visit in_flight_1 = MakeVisit(p1);
  ASSERT_EQ(engine->RunVisit(in_flight_1, metrics, false),
            SearchAlgorithm::RunResult::kNeedsMaterialization);
  EXPECT_EQ(in_flight_1.path.size(), 2u);

  for (int i = 0; i < 4; ++i) {
    Visit v = MakeVisit(p2);
    ASSERT_EQ(engine->RunVisit(v, metrics, false),
              SearchAlgorithm::RunResult::kNeedsMaterialization);
    engine->BackupVisit(v, {.q = -0.9f, .m = 3.0f}, metrics,
                        TerminalKind::kNonTerminal);
  }

  Visit in_flight_2 = MakeVisit(p1);
  EXPECT_EQ(engine->RunVisit(in_flight_2, metrics, false),
            SearchAlgorithm::RunResult::kNeedsMaterialization);
  EXPECT_EQ(in_flight_2.path.size(), 2u);
  engine->CancelVisit(in_flight_2);
  engine->CancelVisit(in_flight_1);
  // 6. Tighter-bounds short-circuit when Q/D/M have not diverged (with
  // StickyEndgames = false so GetProvenNodeValue does not intercept): `p1`
  // syncs a child already at Q = -1.0, M = 1.0, then `p2` proves `child` via
  // checkmate (keeping Q = -1.0, D = 0.0, M = 1.0, diff = 0). `p1`
  // short-circuits once on tighter bounds and descends on the next visit
  // without spinning.
  {
    VisitOrigin mate_leaf = shared;
    mate_leaf.history.Append(shared_reply);
    mate_leaf.key = MakeNodeKey(mate_leaf.history, 0);
    auto bounds_engine = MakeConfiguredEngine(
        "puct-dag", /*sticky_endgames=*/false, /*history_key_length=*/0);
    Metrics bm;
    ASSERT_TRUE(bounds_engine->InsertNode(
        p1.key, {.moves = {kg1_kg2}, .priors = {1.0f}}));
    ASSERT_TRUE(bounds_engine->InsertNode(
        p2.key, {.moves = {kh2_kg2}, .priors = {1.0f}}));
    ASSERT_TRUE(
        bounds_engine->InsertNode(shared.key, {.leaf = {.q = -1.0f, .m = 1.0f},
                                               .moves = {shared_reply},
                                               .priors = {1.0f}}));
    ASSERT_TRUE(bounds_engine->InsertNode(
        mate_leaf.key, {.terminal = TerminalKind::kCheckmate,
                        .leaf = TerminalValue(TerminalKind::kCheckmate),
                        .moves = {},
                        .priors = {}}));

    Visit sync_p1 = MakeVisit(p1);
    ASSERT_EQ(bounds_engine->RunVisit(sync_p1, bm, false),
              SearchAlgorithm::RunResult::kCompleted);

    Visit sync_p2 = MakeVisit(p2);
    ASSERT_EQ(bounds_engine->RunVisit(sync_p2, bm, false),
              SearchAlgorithm::RunResult::kCompleted);
    Visit prove_via_p2 = MakeVisit(p2);
    ASSERT_EQ(bounds_engine->RunVisit(prove_via_p2, bm, false),
              SearchAlgorithm::RunResult::kCompleted);
    EXPECT_EQ(prove_via_p2.path.size(), 2u);

    const uint64_t shared_v = bounds_engine->GetNodeSummary(shared.key).visits;
    Visit bounds_refresh_p1 = MakeVisit(p1);
    ASSERT_EQ(bounds_engine->RunVisit(bounds_refresh_p1, bm, false),
              SearchAlgorithm::RunResult::kCompleted);
    EXPECT_EQ(bounds_refresh_p1.path.size(), 1u);
    EXPECT_EQ(bounds_engine->GetNodeSummary(shared.key).visits, shared_v);

    Visit no_spin_after_bounds = MakeVisit(p1);
    ASSERT_EQ(bounds_engine->RunVisit(no_spin_after_bounds, bm, false),
              SearchAlgorithm::RunResult::kCompleted);
    EXPECT_EQ(no_spin_after_bounds.path.size(), 2u);
  }
}

TEST(Lc5PuctTest, PuctDagEvictedChildWithLooserBoundsDoesNotSpinOrClearProof) {
  // Proven parent bound survives child eviction + unproven re-materialization
  // without spinning or losing `decided` (both when `child.visits <=
  // edge.visits` and after `child.visits > edge.visits`).
  const VisitOrigin root = StartOrigin();
  const Move move_a = M(kFileA, kFileA);
  VisitOrigin child = root;
  child.history.Append(move_a);
  child.key = MakeNodeKey(child.history, 0);
  const Move reply = child.history.Last().GetBoard().GenerateLegalMoves()[0];
  VisitOrigin mate_leaf = child;
  mate_leaf.history.Append(reply);
  mate_leaf.key = MakeNodeKey(mate_leaf.history, 0);
  Metrics metrics;

  auto engine = MakeConfiguredEngine("puct-dag", /*sticky_endgames=*/true,
                                     /*history_key_length=*/0);
  ASSERT_TRUE(
      engine->InsertNode(root.key, {.moves = {move_a}, .priors = {1.0f}}));
  ASSERT_TRUE(
      engine->InsertNode(child.key, {.moves = {reply}, .priors = {1.0f}}));
  ASSERT_TRUE(engine->InsertNode(
      mate_leaf.key, {.terminal = TerminalKind::kCheckmate,
                      .leaf = TerminalValue(TerminalKind::kCheckmate),
                      .moves = {},
                      .priors = {}}));

  Visit sync = MakeVisit(root);
  ASSERT_EQ(engine->RunVisit(sync, metrics, false),
            SearchAlgorithm::RunResult::kCompleted);
  Visit prove = MakeVisit(root);
  ASSERT_EQ(engine->RunVisit(prove, metrics, false),
            SearchAlgorithm::RunResult::kCompleted);
  ASSERT_TRUE(engine->GetNodeSummary(root.key).decided);

  // Evict `child` and `mate_leaf`, then re-materialize `child` as unproven.
  ASSERT_EQ(engine->Evict(nullptr, 10, root.key, nullptr), 2u);
  ASSERT_TRUE(engine->InsertNode(
      child.key, {.leaf = {.q = 0.0f}, .moves = {reply}, .priors = {1.0f}}));

  Visit after_evict = MakeVisit(root);
  EXPECT_EQ(engine->RunVisit(after_evict, metrics, false),
            SearchAlgorithm::RunResult::kNeedsMaterialization);
  EXPECT_EQ(after_evict.path.size(), 2u);
  engine->BackupVisit(after_evict, {.q = 0.0f}, metrics,
                      TerminalKind::kNonTerminal);
  EXPECT_TRUE(engine->GetNodeSummary(root.key).decided);

  // Push `child.visits` above `edge.visits` via another path with shifted Q:
  // `root` refreshes Q once without losing its proven bound, and on the next
  // visit (where Q/D/M match and `child.visits == 6 > edge.visits == 4`, with
  // looser `child` bounds than `edge`) descends without spinning.
  for (int i = 0; i < 4; ++i) {
    Visit other = MakeVisit(child);
    ASSERT_EQ(engine->RunVisit(other, metrics, false),
              SearchAlgorithm::RunResult::kNeedsMaterialization);
    engine->BackupVisit(other, {.q = 0.5f}, metrics,
                        TerminalKind::kNonTerminal);
  }
  Visit q_sync = MakeVisit(root);
  EXPECT_EQ(engine->RunVisit(q_sync, metrics, false),
            SearchAlgorithm::RunResult::kCompleted);
  EXPECT_EQ(q_sync.path.size(), 1u);
  EXPECT_TRUE(engine->GetNodeSummary(root.key).decided);

  Visit descend = MakeVisit(root);
  EXPECT_EQ(engine->RunVisit(descend, metrics, false),
            SearchAlgorithm::RunResult::kNeedsMaterialization);
  EXPECT_EQ(descend.path.size(), 2u);
  engine->BackupVisit(descend, {.q = 0.5f}, metrics,
                      TerminalKind::kNonTerminal);
  EXPECT_TRUE(engine->GetNodeSummary(root.key).decided);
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

  // Verify SearchAlgorithm::SetRemainingPlayouts prunes only at the root
  // (during both initial selection and parent reselection) and resets on
  // PrepareRoot.
  const VisitOrigin root = StartOrigin();
  const Move move_a = M(kFileA, kFileA);
  const Move move_b = M(kFileB, kFileB);
  VisitOrigin child_a = root;
  child_a.history.Append(move_a);
  child_a.key = MakeNodeKey(child_a.history, 7);
  // Sort legal moves descending by prior (here ascending raw_data since priors
  // strictly decrease) to satisfy InsertNode's PreferOnTie invariant.
  auto child_legal = child_a.history.Last().GetBoard().GenerateLegalMoves();
  absl::c_sort(child_legal,
               [](Move a, Move b) { return a.raw_data() < b.raw_data(); });
  const Move reply_0 = child_legal[0];
  const Move reply_1 = child_legal[1];

  for (const std::string_view name : {"puct", "puct-dag"}) {
    SCOPED_TRACE(name);
    auto engine = MakeConfiguredEngine(name);
    Metrics metrics;
    ASSERT_TRUE(engine->InsertNode(
        root.key, {.moves = {move_a, move_b}, .priors = {0.8f, 0.2f}}));
    // Give move_a 5 visits at Q = +0.9 so move_a leads untried move_b by 5
    // visits at the root.
    for (int i = 0; i < 5; ++i) {
      Visit v = MakeVisit(root);
      ASSERT_EQ(engine->RunVisit(v, metrics, false),
                SearchAlgorithm::RunResult::kNeedsMaterialization);
      ASSERT_EQ(v.path.size(), 1u);
      ASSERT_EQ(v.path[0].move, move_a);
      engine->BackupVisit(v, {.q = -0.9f}, metrics, TerminalKind::kNonTerminal);
    }
    // Materialize child_a and give reply_0 3 visits (the third bad, lowering
    // its Q) so reply_0 leads untried reply_1 by 3 visits, yet PUCT at child_a
    // prefers untried reply_1 unless remaining_playouts leaked below root.
    ASSERT_TRUE(engine->InsertNode(child_a.key, {.leaf = {.q = -0.9f},
                                                 .moves = {reply_0, reply_1},
                                                 .priors = {0.8f, 0.2f}}));
    for (const float grandchild_q : {0.0f, 0.0f, 0.9f}) {
      Visit v = MakeVisit(root);
      ASSERT_EQ(engine->RunVisit(v, metrics, false),
                SearchAlgorithm::RunResult::kNeedsMaterialization);
      ASSERT_EQ(v.path.size(), 2u);
      ASSERT_EQ(v.path[1].move, reply_0);
      engine->BackupVisit(v, {.q = grandchild_q}, metrics,
                          TerminalKind::kNonTerminal);
    }

    // With remaining_playouts = 1, root prunes move_b (gap 8 > 1), while
    // child_a is NOT at the root so child_a still explores untried reply_1
    // (gap 3 > 1).
    engine->SetRemainingPlayouts(1);
    Visit pruned = MakeVisit(root);
    ASSERT_EQ(engine->RunVisit(pruned, metrics, false),
              SearchAlgorithm::RunResult::kNeedsMaterialization);
    ASSERT_EQ(pruned.path.size(), 2u);
    EXPECT_EQ(pruned.path[0].move, move_a);
    EXPECT_EQ(pruned.path[1].move, reply_1);
    engine->CancelVisit(pruned);

    // Give move_a negative Q so unlimited PUCT at root prefers untried move_b.
    for (int i = 0; i < 10; ++i) {
      Visit v = MakeVisit(root);
      ASSERT_EQ(engine->RunVisit(v, metrics, false),
                SearchAlgorithm::RunResult::kNeedsMaterialization);
      engine->BackupVisit(v, {.q = -0.9f}, metrics, TerminalKind::kNonTerminal);
    }

    // Parent reselection at root (visit.path.size() == 1) also prunes move_b:
    // start a visit on move_b while unpruned, then set remaining_playouts = 1
    // and reselect at parent.
    engine->SetRemainingPlayouts(std::nullopt);
    Visit waiter_on_b = MakeVisit(root);
    ASSERT_EQ(engine->RunVisit(waiter_on_b, metrics, false),
              SearchAlgorithm::RunResult::kNeedsMaterialization);
    ASSERT_EQ(waiter_on_b.path.size(), 1u);
    ASSERT_EQ(waiter_on_b.path[0].move, move_b);
    engine->SetRemainingPlayouts(1);
    ASSERT_EQ(
        engine->RunVisit(waiter_on_b, metrics, /*reselect_at_parent=*/true),
        SearchAlgorithm::RunResult::kNeedsMaterialization);
    ASSERT_EQ(waiter_on_b.path.size(), 2u);
    EXPECT_EQ(waiter_on_b.path[0].move, move_a);
    engine->CancelVisit(waiter_on_b);

    // PrepareRoot resets remaining_playouts to unlimited.
    engine->PrepareRoot(root.key);
    Visit unpruned = MakeVisit(root);
    ASSERT_EQ(engine->RunVisit(unpruned, metrics, false),
              SearchAlgorithm::RunResult::kNeedsMaterialization);
    EXPECT_EQ(unpruned.path[0].move, move_b);
    engine->CancelVisit(unpruned);
  }
}

TEST(Lc5PuctTest, TwoFoldDescendsBuildsSubtreeAndDoesNotPingPong) {
  // 1. Nf3 Nf6 2. Ng1 Ng8 reaches an in-search 2-fold at ply 4 (cycle = 4).
  // Descent must continue through the materialized 2-fold node into its child,
  // updating the 2-fold node with the real leaf value while backing up a draw
  // above ply 4, and never ping-ponging via GetDivergentChildBackup even when
  // the 2-fold node has far more visits and a very different Q.
  const VisitOrigin root = StartOrigin();
  const Move w_nf3 = Move::White({kFileG, kRank1}, {kFileF, kRank3});
  const Move b_nf6 = Move::White({kFileG, kRank1}, {kFileF, kRank3});
  const Move w_ng1 = Move::White({kFileF, kRank3}, {kFileG, kRank1});
  const Move b_ng8 = Move::White({kFileF, kRank3}, {kFileG, kRank1});
  const Move b_na6 = Move::White({kFileB, kRank1}, {kFileA, kRank3});
  const Move w_e4 = Move::White({kFileE, kRank2}, {kFileE, kRank4});

  PositionHistory h = root.history;
  const NodeKey n0 = MakeNodeKey(h, 0);
  const VisitOrigin n0_origin{.key = n0, .history = h};
  h.Append(w_nf3);
  const NodeKey n1 = MakeNodeKey(h, 0);
  h.Append(b_nf6);
  const NodeKey n2 = MakeNodeKey(h, 0);
  h.Append(w_ng1);
  const NodeKey n3 = MakeNodeKey(h, 0);
  const VisitOrigin n3_origin{.key = n3, .history = h};
  h.Append(b_ng8);
  ASSERT_EQ(h.Last().GetRepetitions(), 1);
  ASSERT_EQ(h.Last().GetPliesSincePrevRepetition(), 4);
  const NodeKey n4 = MakeNodeKey(h, 0);
  const VisitOrigin n4_origin{.key = n4, .history = h};

  auto engine = MakeConfiguredEngine("puct-dag", /*sticky_endgames=*/false,
                                     /*history_key_length=*/0);
  Metrics metrics;
  ASSERT_TRUE(engine->InsertNode(
      n0, {.leaf = {.q = 0.0f}, .moves = {w_nf3}, .priors = {1.0f}}));
  ASSERT_TRUE(engine->InsertNode(
      n1, {.leaf = {.q = 0.0f}, .moves = {b_nf6}, .priors = {1.0f}}));
  ASSERT_TRUE(engine->InsertNode(
      n2, {.leaf = {.q = 0.0f}, .moves = {w_ng1}, .priors = {1.0f}}));
  ASSERT_TRUE(engine->InsertNode(
      n3, {.leaf = {.q = 0.8f}, .moves = {b_ng8}, .priors = {1.0f}}));
  // Materialize the 2-fold node n4 with a strong non-draw leaf (+0.8) and child
  // move w_e4.
  ASSERT_TRUE(engine->InsertNode(
      n4, {.leaf = {.q = 0.8f}, .moves = {w_e4}, .priors = {1.0f}}));

  // Warm up untried edges n0->n1->n2->n3 via TT syncs (3 visits).
  for (int i = 0; i < 3; ++i) {
    Visit warmup = MakeVisit(n0_origin);
    ASSERT_EQ(engine->RunVisit(warmup, metrics, false),
              SearchAlgorithm::RunResult::kCompleted);
  }

  // Visit descends PAST the materialized 2-fold node n4 to its unmaterialized
  // child (path length 5), rather than stopping at ply 4!
  Visit v1 = MakeVisit(n0_origin);
  ASSERT_EQ(engine->RunVisit(v1, metrics, false),
            SearchAlgorithm::RunResult::kNeedsMaterialization);
  ASSERT_EQ(v1.path.size(), 5u);
  ASSERT_TRUE(v1.first_two_fold_step_index.has_value());
  EXPECT_EQ(*v1.first_two_fold_step_index, 4u);
  EXPECT_EQ(v1.two_fold_cycle_plies, 4);

  // Leaf q = -0.8 (+0.8 at n4): n4 stays at +0.8 (visits = 2), while n3 gets a
  // draw sample (mean (0.8 + 0.0) / 2 = 0.4, d = 0.5).
  engine->BackupVisit(v1, {.q = -0.8f}, metrics, TerminalKind::kNonTerminal);
  EXPECT_EQ(metrics.two_fold_visits.load(), 1u);
  EXPECT_EQ(engine->GetNodeSummary(n4).visits, 2u);
  ThinkingInfo n4_info;
  engine->FillThinkingInfo(n4_origin, n4_info);
  EXPECT_EQ(n4_info.score, CentipawnsFromQ(0.8f));
  ThinkingInfo n3_info;
  engine->FillThinkingInfo(n3_origin, n3_info);
  EXPECT_EQ(n3_info.score, CentipawnsFromQ(0.4f));
  ASSERT_TRUE(n3_info.wdl.has_value());
  EXPECT_EQ(n3_info.wdl->d, 500);

  // Give n4 10 extra external visits at +0.8 so n4.visits (12) >> edge.visits
  // (1) and |(-n4.q) - edge.q| = 0.8 >> 0.01. Subsequent visits from root must
  // STILL descend through n4 to ply 5 (zero GetDivergentChildBackup ping-pong).
  for (int i = 0; i < 10; ++i) {
    Visit ext = MakeVisit(n4_origin);
    ASSERT_EQ(engine->RunVisit(ext, metrics, false),
              SearchAlgorithm::RunResult::kNeedsMaterialization);
    engine->BackupVisit(ext, {.q = -0.8f}, metrics, TerminalKind::kNonTerminal);
  }
  Visit v2 = MakeVisit(n0_origin);
  ASSERT_EQ(engine->RunVisit(v2, metrics, false),
            SearchAlgorithm::RunResult::kNeedsMaterialization);
  EXPECT_EQ(v2.path.size(), 5u);
  engine->BackupVisit(v2, {.q = -0.8f}, metrics, TerminalKind::kNonTerminal);
  EXPECT_EQ(metrics.two_fold_visits.load(), 2u);
  EXPECT_EQ(engine->GetNodeSummary(n4).visits, 13u);

  // Reselecting away from a 2-fold clears first_two_fold_step_index so the
  // switched non-repeating move backs up its real value instead of a draw.
  {
    OptionsParser parser;
    Settings::Populate(&parser);
    PopulatePolicyOptions(&parser);
    parser.SetUciOption("CPuct", "1");
    parser.SetUciOption("CPuctBase", "100");
    parser.SetUciOption("CPuctFactor", "0");
    parser.SetUciOption("FpuStrategy", "absolute");
    parser.SetUciOption("FpuValue", "0.2");
    parser.SetUciOption("MovesLeft", "false");
    parser.SetUciOption("StickyEndgames", "false");
    parser.SetUciOption("HistoryKeyLength", "7");
    auto reselect_engine = MakeSearchAlgorithm("puct-dag");
    reselect_engine->Configure(parser.GetOptionsDict(), kMlh);
    Metrics rm;
    PositionHistory rh = root.history;
    ASSERT_TRUE(reselect_engine->InsertNode(
        MakeNodeKey(rh, 7), {.moves = {w_nf3}, .priors = {1.0f}}));
    rh.Append(w_nf3);
    ASSERT_TRUE(reselect_engine->InsertNode(
        MakeNodeKey(rh, 7), {.moves = {b_nf6}, .priors = {1.0f}}));
    rh.Append(b_nf6);
    ASSERT_TRUE(reselect_engine->InsertNode(
        MakeNodeKey(rh, 7), {.moves = {w_ng1}, .priors = {1.0f}}));
    rh.Append(w_ng1);
    const VisitOrigin r_parent{.key = MakeNodeKey(rh, 7), .history = rh};
    ASSERT_TRUE(
        reselect_engine->InsertNode(r_parent.key, {.leaf = {.q = 0.0f},
                                                   .moves = {b_ng8, b_na6},
                                                   .priors = {0.6f, 0.25f}}));
    // Warm up untried edges n0 -> n1 -> n2 -> r_parent via TT syncs.
    for (int i = 0; i < 3; ++i) {
      Visit warmup = MakeVisit(root);
      ASSERT_EQ(reselect_engine->RunVisit(warmup, rm, false),
                SearchAlgorithm::RunResult::kCompleted);
    }
    // Owner picks b_ng8 (0.2 + 0.6 = 0.8), waiter picks b_ng8 (0.2 + 0.3 = 0.5
    // > 0.2 + 0.25 = 0.45).
    Visit owner = MakeVisit(root);
    Visit waiter = MakeVisit(root);
    ASSERT_EQ(reselect_engine->RunVisit(owner, rm, false),
              SearchAlgorithm::RunResult::kNeedsMaterialization);
    ASSERT_EQ(reselect_engine->RunVisit(waiter, rm, false),
              SearchAlgorithm::RunResult::kNeedsMaterialization);
    ASSERT_EQ(waiter.path.back().move, b_ng8);
    ASSERT_EQ(waiter.first_two_fold_step_index, 4u);
    // Owner backs up draw (Q=0 on b_ng8). Now on reselect (N=1), b_ng8 scores
    // 0.0 + 0.6 / 2 = 0.30 while untried b_na6 scores FPU 0.2 + 0.25 = 0.45.
    reselect_engine->BackupVisit(owner, {.q = 0.0f}, rm,
                                 TerminalKind::kNonTerminal);
    ASSERT_EQ(
        reselect_engine->RunVisit(waiter, rm, /*reselect_at_parent=*/true),
        SearchAlgorithm::RunResult::kNeedsMaterialization);
    EXPECT_EQ(waiter.path.back().move, b_na6);
    EXPECT_FALSE(waiter.first_two_fold_step_index.has_value());
    EXPECT_EQ(waiter.two_fold_cycle_plies, 0);
    // Backing up +0.9 (child -0.9) on b_na6 must NOT be turned into a draw.
    reselect_engine->BackupVisit(waiter, {.q = -0.9f}, rm,
                                 TerminalKind::kNonTerminal);
    EXPECT_EQ(rm.two_fold_visits.load(), 1u);
    ThinkingInfo p_info;
    reselect_engine->FillThinkingInfo(r_parent, p_info);
    // r_parent had leaf 0.0, draw 0.0 on b_ng8, and +0.9 on b_na6 -> mean 0.3.
    EXPECT_EQ(p_info.score, CentipawnsFromQ(0.3f));
  }
}

TEST(Lc5PuctTest, PuctDagRepetitionBackupDoesNotOverwriteSharedEdge) {
  // Position where `parent -> b_kb7_a8` is a shared TriedEdge: reached on a
  // non-repeating path it has 10 visits at Q = +0.8 (parent mean 8/11); reached
  // on a 3-fold path it hits TerminalKind::kRepetition, and on a 2-fold path it
  // substitutes a repetition draw. Neither may retroactively wipe the 10 prior
  // non-repeating edge visits.
  PositionHistory base_h;
  base_h.Reset(Position::FromFen("k7/p7/P7/8/8/8/8/7K w - - 0 1"));
  const Move w_kg1 = Move::White({kFileH, kRank1}, {kFileG, kRank1});
  const Move b_kb8 = Move::White({kFileA, kRank1}, {kFileB, kRank1});
  const Move b_kb7 = Move::White({kFileA, kRank1}, {kFileB, kRank2});
  const Move w_kh1 = Move::White({kFileG, kRank1}, {kFileH, kRank1});
  const Move b_kb8_a8 = Move::White({kFileB, kRank1}, {kFileA, kRank1});
  const Move b_kb7_a8 = Move::White({kFileB, kRank2}, {kFileA, kRank1});

  // First test 2-fold non-overwrite on a shared edge:
  // Path `root -> n1 -> n2 -> parent2 -> child_rep1` (r50=4, rep=1) shares
  // `parent2 -> b_kb7_a8` with a non-repeating `parent2_nonrep` (r50=3, rep=0).
  {
    PositionHistory h2 = base_h;
    const NodeKey r0 = MakeNodeKey(h2, 0);
    const VisitOrigin r0_origin{.key = r0, .history = h2};
    h2.Append(w_kg1);
    const NodeKey k1 = MakeNodeKey(h2, 0);
    h2.Append(b_kb7);
    const NodeKey k2 = MakeNodeKey(h2, 0);
    h2.Append(w_kh1);
    const NodeKey p2_key = MakeNodeKey(h2, 0);
    h2.Append(b_kb7_a8);  // rep=1, r50=4
    ASSERT_EQ(h2.Last().GetRepetitions(), 1);
    const NodeKey child_rep1_key = MakeNodeKey(h2, 0);

    PositionHistory p2_nonrep_h;
    p2_nonrep_h.Reset(Position::FromFen("8/pk6/P7/8/8/8/8/7K b - - 3 2"));
    ASSERT_EQ(MakeNodeKey(p2_nonrep_h, 0), p2_key);
    PositionHistory child_nonrep_h = p2_nonrep_h;
    child_nonrep_h.Append(b_kb7_a8);
    const NodeKey child_rep0_key = MakeNodeKey(child_nonrep_h, 0);
    ASSERT_NE(child_rep0_key, child_rep1_key);
    const VisitOrigin p2_origin{.key = p2_key, .history = p2_nonrep_h};

    auto engine = MakeConfiguredEngine("puct-dag", /*sticky_endgames=*/false,
                                       /*history_key_length=*/0);
    Metrics metrics;
    ASSERT_TRUE(engine->InsertNode(
        r0, {.leaf = {.q = 0.0f}, .moves = {w_kg1}, .priors = {1.0f}}));
    ASSERT_TRUE(engine->InsertNode(
        k1, {.leaf = {.q = 0.0f}, .moves = {b_kb7}, .priors = {1.0f}}));
    ASSERT_TRUE(engine->InsertNode(
        k2, {.leaf = {.q = 0.0f}, .moves = {w_kh1}, .priors = {1.0f}}));
    ASSERT_TRUE(engine->InsertNode(
        p2_key, {.leaf = {.q = 0.0f}, .moves = {b_kb7_a8}, .priors = {1.0f}}));
    ASSERT_TRUE(engine->InsertNode(
        child_rep0_key,
        {.leaf = {.q = -0.8f}, .moves = {w_kg1}, .priors = {1.0f}}));
    ASSERT_TRUE(engine->InsertNode(
        child_rep1_key,
        {.leaf = {.q = -0.8f}, .moves = {w_kg1}, .priors = {1.0f}}));

    // Build 10 visits on `p2 -> b_kb7_a8 -> child_rep0` at Q = +0.8 (8/11).
    Visit sync = MakeVisit(p2_origin);
    ASSERT_EQ(engine->RunVisit(sync, metrics, false),
              SearchAlgorithm::RunResult::kCompleted);
    for (int i = 0; i < 9; ++i) {
      Visit v = MakeVisit(p2_origin);
      ASSERT_EQ(engine->RunVisit(v, metrics, false),
                SearchAlgorithm::RunResult::kNeedsMaterialization);
      engine->BackupVisit(v, {.q = 0.8f}, metrics, TerminalKind::kNonTerminal);
    }
    ThinkingInfo info;
    engine->FillThinkingInfo(p2_origin, info);
    EXPECT_EQ(info.score, CentipawnsFromQ(8.0f / 11.0f));

    // Warm up r0 -> k1 -> k2 -> p2, then descend through 2-fold child_rep1!
    for (int i = 0; i < 3; ++i) {
      Visit warmup = MakeVisit(r0_origin);
      ASSERT_EQ(engine->RunVisit(warmup, metrics, false),
                SearchAlgorithm::RunResult::kCompleted);
    }
    Visit rep2 = MakeVisit(r0_origin);
    ASSERT_EQ(engine->RunVisit(rep2, metrics, false),
              SearchAlgorithm::RunResult::kNeedsMaterialization);
    ASSERT_EQ(rep2.path.size(), 5u);
    engine->BackupVisit(rep2, {.q = 0.8f}, metrics, TerminalKind::kNonTerminal);
    EXPECT_EQ(metrics.two_fold_visits.load(), 1u);
    // 2-fold draw blends weight 1 into shared edge (8/12, NOT 0/12).
    engine->FillThinkingInfo(p2_origin, info);
    EXPECT_EQ(info.score, CentipawnsFromQ(8.0f / 12.0f));
  }

  // Next test 3-fold non-overwrite on a shared edge:
  // Reach rep=1 at `base` via `b8` (r50=4), then 4 more plies via `b7` reach
  // rep=2 at `child_rep2` while `parent` (at `b7`) has rep=0.
  base_h.Append(w_kg1);
  base_h.Append(b_kb8);
  base_h.Append(w_kh1);
  base_h.Append(b_kb8_a8);
  ASSERT_EQ(base_h.Last().GetRepetitions(), 1);
  const NodeKey base_key = MakeNodeKey(base_h, 0);

  PositionHistory h = base_h;
  h.Append(w_kg1);
  const NodeKey n1_key = MakeNodeKey(h, 0);
  h.Append(b_kb7);
  const NodeKey n2_key = MakeNodeKey(h, 0);
  h.Append(w_kh1);
  ASSERT_EQ(h.Last().GetRepetitions(), 0);
  const NodeKey parent_key = MakeNodeKey(h, 0);
  h.Append(b_kb7_a8);  // rep=2, r50=8
  ASSERT_EQ(h.Last().GetRepetitions(), 2);
  const NodeKey child_rep2_key = MakeNodeKey(h, 0);

  PositionHistory parent_nonrep_h;
  parent_nonrep_h.Reset(Position::FromFen("8/pk6/P7/8/8/8/8/7K b - - 7 4"));
  ASSERT_EQ(MakeNodeKey(parent_nonrep_h, 0), parent_key);
  PositionHistory child_nonrep_h = parent_nonrep_h;
  child_nonrep_h.Append(b_kb7_a8);
  const NodeKey child_rep0_key = MakeNodeKey(child_nonrep_h, 0);
  ASSERT_NE(child_rep0_key, child_rep2_key);

  const VisitOrigin base_origin{.key = base_key, .history = base_h};
  const VisitOrigin parent_origin{.key = parent_key,
                                  .history = parent_nonrep_h};

  auto engine = MakeConfiguredEngine("puct-dag", /*sticky_endgames=*/false,
                                     /*history_key_length=*/0);
  Metrics metrics;
  ASSERT_TRUE(engine->InsertNode(
      base_key, {.leaf = {.q = 0.0f}, .moves = {w_kg1}, .priors = {1.0f}}));
  ASSERT_TRUE(engine->InsertNode(
      n1_key, {.leaf = {.q = 0.0f}, .moves = {b_kb7}, .priors = {1.0f}}));
  ASSERT_TRUE(engine->InsertNode(
      n2_key, {.leaf = {.q = 0.0f}, .moves = {w_kh1}, .priors = {1.0f}}));
  ASSERT_TRUE(engine->InsertNode(
      parent_key,
      {.leaf = {.q = 0.0f}, .moves = {b_kb7_a8}, .priors = {1.0f}}));
  ASSERT_TRUE(engine->InsertNode(
      child_rep0_key,
      {.leaf = {.q = -0.8f}, .moves = {w_kg1}, .priors = {1.0f}}));

  // Build 10 visits on `parent -> b_kb7_a8 -> child_rep0` at edge Q = +0.8.
  Visit sync = MakeVisit(parent_origin);
  ASSERT_EQ(engine->RunVisit(sync, metrics, false),
            SearchAlgorithm::RunResult::kCompleted);
  for (int i = 0; i < 9; ++i) {
    Visit v = MakeVisit(parent_origin);
    ASSERT_EQ(engine->RunVisit(v, metrics, false),
              SearchAlgorithm::RunResult::kNeedsMaterialization);
    engine->BackupVisit(v, {.q = 0.8f}, metrics, TerminalKind::kNonTerminal);
  }
  ThinkingInfo info;
  engine->FillThinkingInfo(parent_origin, info);
  EXPECT_EQ(info.score, CentipawnsFromQ(8.0f / 11.0f));

  // Warm up untried edges along `base -> n1 -> n2 -> parent` (3 TT syncs).
  for (int i = 0; i < 3; ++i) {
    Visit warmup = MakeVisit(base_origin);
    ASSERT_EQ(engine->RunVisit(warmup, metrics, false),
              SearchAlgorithm::RunResult::kCompleted);
  }

  // First 3-fold visit materializes `child_rep2` and backs up via BackupVisit
  // with TerminalKind::kRepetition: blends 1 visit of draw (8/12).
  Visit rep3_first = MakeVisit(base_origin);
  ASSERT_EQ(engine->RunVisit(rep3_first, metrics, false),
            SearchAlgorithm::RunResult::kNeedsMaterialization);
  ASSERT_EQ(rep3_first.tip_node_key, child_rep2_key);
  ASSERT_TRUE(engine->InsertNode(
      child_rep2_key, {.terminal = TerminalKind::kRepetition,
                       .leaf = TerminalValue(TerminalKind::kRepetition),
                       .moves = {},
                       .priors = {}}));
  engine->BackupVisit(rep3_first, TerminalValue(TerminalKind::kRepetition),
                      metrics, TerminalKind::kRepetition);
  engine->FillThinkingInfo(parent_origin, info);
  EXPECT_EQ(info.score, CentipawnsFromQ(8.0f / 12.0f));

  // Second 3-fold visit hits the materialized terminal `child_rep2`
  // (kNodeTerminal -> BackupLeaf): also blends 1 visit of draw (8/13).
  Visit rep3_second = MakeVisit(base_origin);
  ASSERT_EQ(engine->RunVisit(rep3_second, metrics, false),
            SearchAlgorithm::RunResult::kCompleted);
  engine->FillThinkingInfo(parent_origin, info);
  EXPECT_EQ(info.score, CentipawnsFromQ(8.0f / 13.0f));

  // Subsequent normal visits through `parent -> b_kb7_a8 -> child_rep0` still
  // perform the DAG swap even though `edge.visits` (12) > `child_rep0.visits`
  // (10): 5 visits at grandchild q = -0.8 (+0.8 at `child_rep0`) shift
  // `child_rep0` to (-8.0 + 4.0) / 15 = -4/15 (+4/15 at `parent`), swapping
  // all 17 edge visits -> parent mean (0 + 17 * 4/15) / 18 instead of lagging
  // via double-averaged Add().
  for (int i = 0; i < 5; ++i) {
    Visit normal = MakeVisit(parent_origin);
    ASSERT_EQ(engine->RunVisit(normal, metrics, false),
              SearchAlgorithm::RunResult::kNeedsMaterialization);
    engine->BackupVisit(normal, {.q = -0.8f}, metrics,
                        TerminalKind::kNonTerminal);
  }
  engine->FillThinkingInfo(parent_origin, info);
  EXPECT_EQ(info.score, CentipawnsFromQ((17.0f * (4.0f / 15.0f)) / 18.0f));
}

TEST(Lc5PuctTest, PuctDagEvictionSkipBlendsOnceThenResumesSwap) {
  // Build 10 visits on `root -> move_a -> child` at Q = +0.8 (root mean 8/11).
  // Evict `child` and re-materialize it with 1 visit at Q = +0.8 (-0.8 for
  // root). The initial MakeSkipBackup (`child_visits_count == 0`) blends as
  // weight 1 instead of overwriting prior visits; subsequent normal visits
  // through the materialized child resume DAG swap cleanly instead of locking
  // out permanently while `child.visits <= edge.visits`.
  const VisitOrigin root = StartOrigin();
  const Move move_a = M(kFileA, kFileA);
  VisitOrigin child = root;
  child.history.Append(move_a);
  child.key = MakeNodeKey(child.history, 0);
  const Move reply = child.history.Last().GetBoard().GenerateLegalMoves()[0];

  auto engine = MakeConfiguredEngine("puct-dag", /*sticky_endgames=*/false,
                                     /*history_key_length=*/0);
  Metrics metrics;
  ASSERT_TRUE(engine->InsertNode(
      root.key, {.leaf = {.q = 0.0f}, .moves = {move_a}, .priors = {1.0f}}));
  ASSERT_TRUE(engine->InsertNode(
      child.key, {.leaf = {.q = -0.8f}, .moves = {reply}, .priors = {1.0f}}));

  // 1 TT sync + 9 descents -> edge has 10 visits at +0.8, root has 11 visits at
  // 8/11.
  Visit sync = MakeVisit(root);
  ASSERT_EQ(engine->RunVisit(sync, metrics, false),
            SearchAlgorithm::RunResult::kCompleted);
  for (int i = 0; i < 9; ++i) {
    Visit v = MakeVisit(root);
    ASSERT_EQ(engine->RunVisit(v, metrics, false),
              SearchAlgorithm::RunResult::kNeedsMaterialization);
    engine->BackupVisit(v, {.q = 0.8f}, metrics, TerminalKind::kNonTerminal);
  }
  ThinkingInfo info;
  engine->FillThinkingInfo(root, info);
  EXPECT_EQ(info.score, CentipawnsFromQ(8.0f / 11.0f));

  // Evict `child` and re-materialize with a single noisy NN eval (-0.8 for
  // root).
  ASSERT_EQ(engine->Evict(nullptr, 10, root.key, nullptr), 1u);
  Visit remat = MakeVisit(root);
  ASSERT_EQ(engine->RunVisit(remat, metrics, false),
            SearchAlgorithm::RunResult::kNeedsMaterialization);
  ASSERT_TRUE(engine->InsertNode(
      child.key, {.leaf = {.q = 0.8f}, .moves = {reply}, .priors = {1.0f}}));
  engine->BackupVisit(remat, {.q = 0.8f}, metrics, TerminalKind::kNonTerminal);
  // MakeSkipBackup (`child_visits_count == 0`) blends weight-1:
  // (8.0 - 0.8) / 12 = 0.6.
  engine->FillThinkingInfo(root, info);
  EXPECT_EQ(info.score, CentipawnsFromQ(7.2f / 12.0f));

  // Next normal visit through `root -> move_a` descends into materialized
  // `child` (`child.visits` becomes 2 > 0, Q = +0.8 -> -0.8 for root): resumes
  // DAG swap cleanly -> (0 + 12 * -0.8) / 13 = -9.6 / 13.
  Visit resume_swap = MakeVisit(root);
  ASSERT_EQ(engine->RunVisit(resume_swap, metrics, false),
            SearchAlgorithm::RunResult::kNeedsMaterialization);
  EXPECT_EQ(resume_swap.path.size(), 2u);
  engine->BackupVisit(resume_swap, {.q = -0.8f}, metrics,
                      TerminalKind::kNonTerminal);
  engine->FillThinkingInfo(root, info);
  EXPECT_EQ(info.score, CentipawnsFromQ(-9.6f / 13.0f));
}

TEST(Lc5PuctTest, StickyEndgamesZerosLossPriorAndReplacesParentEdgeInDag) {
  // 1. Proven-loss edge gets prior 0 in PickEdgeToVisit (and is excluded from
  // visited_policy and outranked by non-loss edges even when reduction FPU
  // dips below -1).
  {
    auto params = TestParams();
    params.sticky_endgames = true;
    params.cpuct = 2.0f;
    params.fpu_strategy = FpuStrategy::kReduction;
    params.fpu_value = 0.5f;
    Node node = MakeBoundedNode(2, {WithPlies(kLoss, 2)});
    node.stats = {.visits = 1000, .q = -0.8f};
    node.edges[0].prior = 0.99f;
    node.edges[1].prior = 0.01f;
    node.tried[0].stats.visits = 1;
    // Without zeroing the proven-loss prior, U = 2 * 1 * 0.99 / 2 = +0.99 would
    // easily beat untried edge 1. With StickyEndgames, edge 1 is selected.
    EXPECT_EQ(TestPolicy::PickEdgeToVisit(node, params), 1u);
  }

  // 2. When a node cannot win (upper <= 0), GetBestMove prefers a proven draw
  // over an unproven {-1, 0} move with more visits.
  {
    auto params = TestParams();
    params.sticky_endgames = true;
    Node node =
        MakeBoundedNode(2, {GameResultBounds{.lower = -1, .upper = 0}, kDraw});
    node.stats.bounds = kDraw;
    node.tried[0].stats.visits = 50;
    node.tried[1].stats.visits = 5;
    EXPECT_EQ(TestPolicy::GetBestMove(node, params), node.edges[1].move);
  }

  // 3. In PuctDag with StickyEndgames, proving a child as a win (loss for
  // parent) immediately replaces all prior visits on the parent's edge,
  // excludes that proven loss from GetNodeSummary's top edge visits, and
  // immediately diverts selection to an unproven sibling.
  const VisitOrigin root = StartOrigin();
  const Move move_a = M(kFileA, kFileA);
  const Move move_b = M(kFileB, kFileB);
  VisitOrigin child = root;
  child.history.Append(move_a);
  child.key = MakeNodeKey(child.history, 0);
  auto child_legal = child.history.Last().GetBoard().GenerateLegalMoves();
  absl::c_sort(child_legal,
               [](Move a, Move b) { return a.raw_data() < b.raw_data(); });
  const Move reply_normal = child_legal[0];
  const Move reply_mate = child_legal[1];
  VisitOrigin mate_leaf = child;
  mate_leaf.history.Append(reply_mate);
  mate_leaf.key = MakeNodeKey(mate_leaf.history, 0);

  OptionsParser parser;
  Settings::Populate(&parser);
  PopulatePolicyOptions(&parser);
  parser.SetUciOption("CPuct", "1");
  parser.SetUciOption("CPuctBase", "100");
  parser.SetUciOption("CPuctFactor", "0");
  parser.SetUciOption("FpuStrategy", "absolute");
  parser.SetUciOption("FpuValue", "-0.9");
  parser.SetUciOption("MovesLeft", "false");
  parser.SetUciOption("StickyEndgames", "true");
  parser.SetUciOption("HistoryKeyLength", "0");
  auto engine = MakeSearchAlgorithm("puct-dag");
  engine->Configure(parser.GetOptionsDict(), kMlh);
  Metrics metrics;
  ASSERT_TRUE(engine->InsertNode(root.key, {.leaf = {.q = 0.0f},
                                            .moves = {move_a, move_b},
                                            .priors = {0.9f, 0.1f}}));
  ASSERT_TRUE(
      engine->InsertNode(child.key, {.leaf = {.q = -0.8f},
                                     .moves = {reply_normal, reply_mate},
                                     .priors = {0.9f, 0.1f}}));
  ASSERT_TRUE(engine->InsertNode(
      mate_leaf.key, {.terminal = TerminalKind::kCheckmate,
                      .leaf = TerminalValue(TerminalKind::kCheckmate),
                      .moves = {},
                      .priors = {}}));

  // Build visits on `root -> move_a -> child` at +0.8 until `child` finally
  // tries `reply_mate -> mate_leaf`, proving `child` Win(1) (Loss(2) for root).
  Visit sync = MakeVisit(root);
  ASSERT_EQ(engine->RunVisit(sync, metrics, false),
            SearchAlgorithm::RunResult::kCompleted);
  int edge_visits_before_proof = 1;
  bool proved = false;
  for (int i = 0; i < 30; ++i) {
    Visit v = MakeVisit(root);
    const auto res = engine->RunVisit(v, metrics, false);
    ASSERT_EQ(v.path.size(), 2u);
    ASSERT_EQ(v.path[0].move, move_a);
    if (res == SearchAlgorithm::RunResult::kCompleted) {
      EXPECT_EQ(v.path[1].move, reply_mate);
      proved = true;
      break;
    }
    ASSERT_EQ(v.path[1].move, reply_normal);
    engine->BackupVisit(v, {.q = 0.8f}, metrics, TerminalKind::kNonTerminal);
    ++edge_visits_before_proof;
  }
  ASSERT_TRUE(proved);
  ASSERT_GT(edge_visits_before_proof, 5);

  // `root -> move_a` is now a proven loss (all prior visits swapped to -1.0):
  // root mean jumps immediately to (0 + (k + 1) * -1.0) / (k + 2).
  const float k_after = static_cast<float>(edge_visits_before_proof + 1);
  ThinkingInfo info;
  engine->FillThinkingInfo(root, info);
  EXPECT_EQ(info.score, CentipawnsFromQ(-k_after / (k_after + 1.0f)));

  // `root` is NOT yet decided (move_b is untried), so GetNodeSummary excludes
  // the 21-visit proven-loss edge move_a from best_edge_visits!
  const NodeSummary root_summary = engine->GetNodeSummary(root.key);
  EXPECT_FALSE(root_summary.decided);
  EXPECT_EQ(root_summary.best_move, move_b);
  EXPECT_EQ(root_summary.best_edge_visits, 0u);
  EXPECT_EQ(root_summary.second_edge_visits, 0u);

  // Next visit from root immediately picks move_b (never wasting visits on
  // 0.9-prior proven-loss move_a).
  Visit next = MakeVisit(root);
  ASSERT_EQ(engine->RunVisit(next, metrics, false),
            SearchAlgorithm::RunResult::kNeedsMaterialization);
  EXPECT_EQ(next.path.size(), 1u);
  EXPECT_EQ(next.path[0].move, move_b);
  engine->CancelVisit(next);
}

TEST(Lc5PuctTest, CalculateCollisionsLeftMatchesDagClassicCurve) {
  BatchGatherConfig config{};
  EXPECT_EQ(CalculateCollisionsLeft(0, config), 1);
  EXPECT_EQ(CalculateCollisionsLeft(28, config), 1);
  EXPECT_EQ(CalculateCollisionsLeft(145000, config), 80000);
  EXPECT_EQ(CalculateCollisionsLeft(500000, config), 80000);
  // At N=50,000, ((50000 - 28) / (145000 - 28))^1.25 * 79999 + 1 ~= 21107.
  const int at_50k = CalculateCollisionsLeft(50000, config);
  EXPECT_GT(at_50k, 20000);
  EXPECT_LT(at_50k, 22500);
  // Scaling end == 0 disables scaling and returns max_collision_visits.
  config.max_collision_visits_scaling_end = 0;
  EXPECT_EQ(CalculateCollisionsLeft(1, config), 80000);
}

TEST(Lc5PuctTest, PickEdgesForBatchCapsUnvisitedInFlightAndUsesCompletedStats) {
  auto params = TestParams();
  params.cpuct = 1.0f;
  params.fpu_strategy = FpuStrategy::kReduction;
  params.fpu_value = 0.5f;

  // Dominant unvisited edge (0.9) vs weak sibling (0.05) and visited edge (0.05).
  Node node{
      .stats = {.visits = 2, .q = 0.0f},
      .edges = {MakeEdge(kFileA, 0.90f), MakeEdge(kFileB, 0.05f),
                MakeEdge(kFileC, 0.05f)},
      .tried = {}};

  // Round 1: distributing 20 visits claims edge 0 with in_flight == 1 and
  // absorbs all 20 visits onto edge 0 (1 leaf + 19 collisions) without
  // spraying into weak siblings 1 or 2.
  std::vector<TestPolicy::BatchEdgePick> picks;
  int max_limit = 500;
  TestPolicy::PickEdgesForBatch(node, params, /*visits_to_distribute=*/20,
                                max_limit,
                                std::numeric_limits<uint64_t>::max(), picks);
  ASSERT_EQ(picks.size(), 1u);
  EXPECT_EQ(picks[0].edge_index, 0u);
  EXPECT_EQ(picks[0].visit_count, 20);
  EXPECT_TRUE(picks[0].is_stop_picking);
  EXPECT_TRUE(picks[0].is_visit_child);
  EXPECT_EQ(node.tried[0].in_flight, 1u);
  EXPECT_EQ(node.in_flight, 1u);

  // Round 2: edge 0 already has in_flight == 1 (unvisited). All 20 visits
  // become a pure collision (in_flight stays 1), and max_limit is restored to
  // parent_max_limit (500) so ancestor upsizing can jump past this branch.
  max_limit = 500;
  TestPolicy::PickEdgesForBatch(node, params, /*visits_to_distribute=*/20,
                                max_limit,
                                std::numeric_limits<uint64_t>::max(), picks);
  ASSERT_EQ(picks.size(), 1u);
  EXPECT_EQ(picks[0].edge_index, 0u);
  EXPECT_EQ(picks[0].visit_count, 20);
  EXPECT_TRUE(picks[0].is_stop_picking);
  EXPECT_FALSE(picks[0].is_visit_child);
  EXPECT_EQ(node.tried[0].in_flight, 1u);
  EXPECT_EQ(node.in_flight, 1u);
  EXPECT_EQ(max_limit, 500);
}

TEST(Lc5PuctTest, PickEdgesForBatchZeroesProvenLossPriorAndPrefersNonLoss) {
  auto params = TestParams();
  params.cpuct = 2.0f;
  params.fpu_strategy = FpuStrategy::kReduction;
  params.fpu_value = 0.5f;
  params.sticky_endgames = true;

  // Edge 0 is a proven loss with high prior (0.95). Edge 1 is unproven with
  // low prior (0.05). Even if node Q is very negative (so reduction FPU < -1),
  // edge 1 must strictly dominate edge 0 and receive all visits.
  Node node{
      .stats = {.visits = 5, .q = -0.95f},
      .edges = {MakeEdge(kFileA, 0.95f), MakeEdge(kFileB, 0.05f)},
      .tried = {Tried{
          .stats = {.visits = 4,
                    .q = -1.0f,
                    .bounds = {.lower = -1, .upper = -1, .plies = 2}}}}};

  std::vector<TestPolicy::BatchEdgePick> picks;
  int max_limit = 100;
  TestPolicy::PickEdgesForBatch(node, params, /*visits_to_distribute=*/10,
                                max_limit,
                                std::numeric_limits<uint64_t>::max(), picks);
  ASSERT_EQ(picks.size(), 1u);
  EXPECT_EQ(picks[0].edge_index, 1u);
  EXPECT_EQ(picks[0].visit_count, 10);
  EXPECT_TRUE(picks[0].is_stop_picking);
  EXPECT_TRUE(picks[0].is_visit_child);
  EXPECT_EQ(node.tried[0].in_flight, 0u);
  EXPECT_EQ(node.tried[1].in_flight, 1u);
  // Sole non-loss edge cannot be overtaken by proven-loss sibling, so
  // max_limit stays unchanged.
  EXPECT_EQ(max_limit, 100);
}

TEST(Lc5PuctTest, GatherBatchUpsizesAncestorCollisionsAndCancelsBeforeReturn) {
  const VisitOrigin root = StartOrigin();
  const auto root_legal = root.history.Last().GetBoard().GenerateLegalMoves();
  const Move move_a = root_legal[0];
  const Move move_b = root_legal[1];

  VisitOrigin child_a = root;
  child_a.history.Append(move_a);
  child_a.key = MakeNodeKey(child_a.history, 7);
  auto child_a_legal = child_a.history.Last().GetBoard().GenerateLegalMoves();
  absl::c_sort(child_a_legal,
               [](Move a, Move b) { return a.raw_data() < b.raw_data(); });
  const Move reply_0 = child_a_legal[0];
  const Move reply_1 = child_a_legal[1];

  auto engine = MakeConfiguredEngine("puct-dag");
  Metrics metrics;
  ASSERT_TRUE(engine->InsertNode(
      root.key, {.moves = {move_a, move_b}, .priors = {0.8f, 0.2f}}));
  // Build move_a up to 40 visits so switching from move_a to move_b at root
  // requires ancestor collision upsizing (estimated_visits_to_change_best > 1).
  for (int i = 0; i < 40; ++i) {
    Visit v = MakeVisit(root);
    ASSERT_EQ(engine->RunVisit(v, metrics, false),
              SearchAlgorithm::RunResult::kNeedsMaterialization);
    engine->BackupVisit(v, {.q = -0.1f}, metrics, TerminalKind::kNonTerminal);
  }
  ASSERT_TRUE(engine->InsertNode(
      child_a.key,
      {.leaf = {.q = -0.1f},
       .moves = {reply_0, reply_1},
       .priors = {0.95f, 0.05f}}));

  PositionHistory scratch = root.history;
  absl::flat_hash_set<NodeKey> in_flight_keys;
  GatheredBatch batch;
  BatchGatherConfig config{
      .target_batch_size = 2,
      .max_out_of_order_count = 10,
      .visit_budget_remaining = 100,
      .remaining_playouts = 1000,
      .max_collision_visits = 1000,
      .max_collision_visits_scaling_start = 28,
      .max_collision_visits_scaling_end = 0,
      .max_collision_visits_scaling_power = 1.25f,
  };

  engine->GatherBatch(root, config, /*backend=*/nullptr, scratch,
                      in_flight_keys, batch, metrics);

  // Leaf 0 is child_a -> reply_0; ancestor collision upsizing then diverts at
  // root to move_b for leaf 1 WITHOUT spraying into child_a -> reply_1.
  ASSERT_EQ(batch.leaves.size(), 2u);
  EXPECT_EQ(batch.leaves[0].path.size(), 2u);
  EXPECT_EQ(batch.leaves[0].path[0].move, move_a);
  EXPECT_EQ(batch.leaves[0].path[1].move, reply_0);
  EXPECT_EQ(batch.leaves[1].path.size(), 1u);
  EXPECT_EQ(batch.leaves[1].path[0].move, move_b);
  EXPECT_GT(batch.collision_events_count, 0u);
  EXPECT_GT(batch.collision_visits_count, 0u);

  // CancelCollisions already ran before GatherBatch returned, so cancelling
  // only the 2 real leaves must leave zero leaked in_flight reservations
  // (allowing child_a to be evicted cleanly).
  for (const auto& leaf : batch.leaves) {
    engine->CancelPath(leaf.path);
  }
  EXPECT_EQ(engine->Evict(nullptr, 10, root.key, nullptr), 1u);
}

TEST(Lc5PuctTest, GatherBatchRespectsOutOfOrderEvalCap) {
  auto engine = MakeConfiguredEngine("puct-dag");
  PositionHistory history;
  history.Reset(Position::FromFen("7k/6Q1/5K2/8/8/8/8/8 b - - 0 1"));
  const VisitOrigin root{.key = MakeNodeKey(history, 7), .history = history};

  PositionHistory scratch = root.history;
  absl::flat_hash_set<NodeKey> in_flight_keys;
  GatheredBatch batch;
  Metrics metrics;
  const BatchGatherConfig config{
      .target_batch_size = 4,
      .max_out_of_order_count = 5,
      .visit_budget_remaining = 1000,
      .remaining_playouts = 1000,
  };

  engine->GatherBatch(root, config, /*backend=*/nullptr, scratch,
                      in_flight_keys, batch, metrics);

  EXPECT_TRUE(batch.leaves.empty());
  EXPECT_EQ(batch.out_of_order_completed_count, 5u);
  EXPECT_EQ(engine->GetNodeSummary(root.key).visits, 5u);
  EXPECT_TRUE(in_flight_keys.empty());
}

TEST(Lc5PuctTest,
     GatherBatchDescendsThroughTwoFoldWithoutStoppingAndBlendsRepetition) {
  // HistoryKeyLength = 0 merges the repeated board at ply 4 onto the root node.
  OptionsParser parser;
  Settings::Populate(&parser);
  PopulatePolicyOptions(&parser);
  parser.SetUciOption("CPuct", "1");
  parser.SetUciOption("CPuctBase", "100");
  parser.SetUciOption("CPuctFactor", "0");
  parser.SetUciOption("FpuStrategy", "absolute");
  parser.SetUciOption("FpuValue", "0");
  parser.SetUciOption("HistoryKeyLength", "0");
  parser.SetUciOption("StickyEndgames", "true");
  auto engine = MakeSearchAlgorithm("puct-dag");
  engine->Configure(parser.GetOptionsDict(), MakeAttributes(true));

  // Build a 4-ply knight cycle back to startpos: Nf3 Nf6 Ng1 Ng8.
  // Graph moves are in side-to-move perspective (rank 1 = own back rank).
  PositionHistory h;
  h.Reset(Position::FromFen(ChessBoard::kStartposFen));
  const VisitOrigin root{.key = MakeNodeKey(h, 0), .history = h};
  const Move m0 = Move::White({kFileG, kRank1}, {kFileF, kRank3});
  const Move m1 = Move::White({kFileG, kRank1}, {kFileF, kRank3});
  const Move m2 = Move::White({kFileF, kRank3}, {kFileG, kRank1});
  const Move m3 = Move::White({kFileF, kRank3}, {kFileG, kRank1});
  const Move escape = Move::White({kFileE, kRank2}, {kFileE, kRank4});

  // Insert root (ply 0) with escape as a lower-prior alternative and m0 top.
  ASSERT_TRUE(engine->InsertNode(
      root.key, {.leaf = {.q = 0.6f, .d = 0.0f, .m = 10.0f},
                 .moves = {m0, escape},
                 .priors = {0.9f, 0.1f}}));
  h.Append(m0);
  const NodeKey k1 = MakeNodeKey(h, 0);
  ASSERT_TRUE(engine->InsertNode(
      k1, {.leaf = {.q = -0.6f, .d = 0.0f, .m = 9.0f},
           .moves = {m1},
           .priors = {1.0f}}));
  h.Append(m1);
  const NodeKey k2 = MakeNodeKey(h, 0);
  ASSERT_TRUE(engine->InsertNode(
      k2, {.leaf = {.q = 0.6f, .d = 0.0f, .m = 8.0f},
           .moves = {m2},
           .priors = {1.0f}}));
  h.Append(m2);
  const NodeKey k3 = MakeNodeKey(h, 0);
  ASSERT_TRUE(engine->InsertNode(
      k3, {.leaf = {.q = -0.6f, .d = 0.0f, .m = 7.0f},
           .moves = {m3},
           .priors = {1.0f}}));

  // Phase 1: GatherBatch reaches ply 4 (first in-search 2-fold) after 3 DAG
  // edge-sync OOO visits (`root->k1`, `k1->k2`, `k2->k3`). Because Position
  // hashes `repetitions_`, the ply-4 2-fold node is unmaterialized: GatherBatch
  // must NOT stop early as an OOO 2-fold draw; it emits the ply-4 node as a
  // real leaf tagged with `first_two_fold_step_index == 4`.
  PositionHistory scratch = root.history;
  absl::flat_hash_set<NodeKey> in_flight_keys;
  GatheredBatch batch1;
  Metrics metrics;
  const BatchGatherConfig config{
      .target_batch_size = 1,
      .max_out_of_order_count = 10,
      .visit_budget_remaining = 10,
      .remaining_playouts = 100,
  };

  engine->GatherBatch(root, config, /*backend=*/nullptr, scratch,
                      in_flight_keys, batch1, metrics);

  ASSERT_EQ(batch1.leaves.size(), 1u);
  const auto& leaf1 = batch1.leaves[0];
  EXPECT_EQ(leaf1.path.size(), 4u);
  ASSERT_TRUE(leaf1.first_two_fold_step_index.has_value());
  EXPECT_EQ(*leaf1.first_two_fold_step_index, 4u);
  EXPECT_EQ(leaf1.two_fold_cycle_plies, 4);
  EXPECT_EQ(metrics.two_fold_visits.load(), 0u);

  // Materialize the ply-4 2-fold node and back up leaf1: BackupPath substitutes
  // a repetition draw when stepping past ply 4 (recording 1 two_fold_visit).
  ASSERT_TRUE(engine->InsertNode(
      leaf1.key, {.leaf = {.q = 0.8f, .d = 0.0f, .m = 10.0f},
                  .moves = {escape},
                  .priors = {1.0f}}));
  in_flight_keys.erase(leaf1.key);
  engine->BackupPath(leaf1.path, {.q = 0.8f, .d = 0.0f, .m = 10.0f}, metrics,
                     TerminalKind::kNonTerminal,
                     leaf1.first_two_fold_step_index,
                     leaf1.two_fold_cycle_plies);
  EXPECT_EQ(metrics.two_fold_visits.load(), 1u);

  // Phase 2: Now that ply-4 is materialized (with Q=+0.8 while k3->ply4 cached
  // a draw Q=0.0), a second GatherBatch MUST suppress GetDivergentChildBackup
  // ping-pong at ply 4 and descend through ply 4 to ply 5 (`escape`)!
  GatheredBatch batch2;
  engine->GatherBatch(root, config, /*backend=*/nullptr, scratch,
                      in_flight_keys, batch2, metrics);

  ASSERT_EQ(batch2.leaves.size(), 1u);
  const auto& leaf2 = batch2.leaves[0];
  EXPECT_EQ(leaf2.path.size(), 5u);
  EXPECT_EQ(leaf2.path.back().move, escape);
  ASSERT_TRUE(leaf2.first_two_fold_step_index.has_value());
  EXPECT_EQ(*leaf2.first_two_fold_step_index, 4u);
  EXPECT_EQ(leaf2.two_fold_cycle_plies, 4);
  EXPECT_EQ(batch2.out_of_order_completed_count, 0u);

  in_flight_keys.erase(leaf2.key);
  engine->BackupPath(leaf2.path, {.q = -0.9f, .d = 0.0f, .m = 4.0f}, metrics,
                     TerminalKind::kNonTerminal,
                     leaf2.first_two_fold_step_index,
                     leaf2.two_fold_cycle_plies);
  EXPECT_EQ(metrics.two_fold_visits.load(), 2u);
  // Real leaf value (-0.9 flipped to +0.9) updated the ply-4 node below the
  // two-fold cut (visits == 2, best_edge_visits == 1).
  EXPECT_EQ(engine->GetNodeSummary(leaf1.key).visits, 2u);
  EXPECT_EQ(engine->GetNodeSummary(leaf1.key).best_edge_visits, 1u);
  // Zero leaked reservations: all 4 non-root nodes can be evicted cleanly.
  EXPECT_EQ(engine->Evict(nullptr, 10, root.key, nullptr), 4u);
}

}  // namespace
}  // namespace lczero::lc5

int main(int argc, char** argv) {
  lczero::InitializeMagicBitboards();
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}

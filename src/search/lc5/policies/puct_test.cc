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
  EXPECT_EQ(PolicyName(parser.GetOptionsDict()), "puct");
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
  EXPECT_TRUE(defaults.sticky_endgames);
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
  parser.SetUciOption("StickyEndgames", "true");
  EXPECT_TRUE(
      PuctParams::FromOptions(parser.GetOptionsDict(), kMlh).sticky_endgames);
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
  const TestPolicy::BackupValue backup{
      .value = {.q = -1.0f}, .bounds = kLoss, .sample = {.q = -0.35f}};
  EXPECT_EQ(TestPolicy::MakeSkipBackup(backup).bounds, WithPlies(kWin, 1));
  EXPECT_FLOAT_EQ(TestPolicy::MakeSkipBackup(backup).sample.q, 0.35f);
  EXPECT_EQ(TestPolicy::MakeStaleBackup(backup).bounds, GameResultBounds{});
  EXPECT_FLOAT_EQ(TestPolicy::MakeStaleBackup(backup).value.q, 1.0f);
  EXPECT_FLOAT_EQ(TestPolicy::MakeStaleBackup(backup).sample.q, 0.35f);
  // Only exact leaves are proven.
  EXPECT_FLOAT_EQ(
      TestPolicy::MakeLeafBackup({.q = 0.25f, .d = 0.5f}, false).sample.q,
      0.25f);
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
  parser.SetUciOption("Lc5Policy", "puct-dag");
  parser.SetUciOption("CPuct", "3");
  EXPECT_EQ(PolicyName(parser.GetOptionsDict()), "puct-dag");
  EXPECT_EQ(PuctParams::FromOptions(parser.GetOptionsDict(), kMlh).cpuct, 3.0f);
  EXPECT_NE(MakeSearchAlgorithm("puct"), nullptr);
  EXPECT_NE(MakeSearchAlgorithm("puct-dag"), nullptr);
}

TEST(Lc5PuctTest, PuctAveragesWhileDagReplacesEdgeValue) {
  // Edge A gets 3 visits at +0.8 (child -0.8), then child receives 9 visits at
  // 0.0 via another path (moving child's mean to -0.2, i.e. +0.2 for root)
  // before root's 4th visit through A. With N = 4, sqrt(N) = 2: A scores
  // q + 0.5 * 2 / 5 = q + 0.2 and untried B scores 0.3 * 2 = 0.6.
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
    // Visit 1 materializes `child` at -0.8 (+0.8 for root); visits 2 and 3
    // descend to `child`'s grandchild with +0.8 (-0.8 for `child`, +0.8 for
    // root).
    Visit v1 = MakeVisit(root);
    EXPECT_EQ(engine->RunVisit(v1, metrics, false),
              SearchAlgorithm::RunResult::kNeedsMaterialization);
    EXPECT_EQ(v1.path.size(), 1u);
    EXPECT_TRUE(engine->InsertNode(
        child.key, {.leaf = {.q = -0.8f}, .moves = {reply}, .priors = {1.0f}}));
    engine->BackupVisit(v1, {.q = -0.8f}, metrics, TerminalKind::kNonTerminal);
    for (int i = 0; i < 2; ++i) {
      Visit v = MakeVisit(root);
      EXPECT_EQ(engine->RunVisit(v, metrics, false),
                SearchAlgorithm::RunResult::kNeedsMaterialization);
      EXPECT_EQ(v.path.size(), 2u);
      engine->BackupVisit(v, {.q = 0.8f}, metrics, TerminalKind::kNonTerminal);
    }

    // `child` receives 9 visits at 0.0 via another path, moving `child`'s
    // 12-visit mean to (3 * -0.8 + 9 * 0.0) / 12 = -0.2 (+0.2 for root).
    for (int i = 0; i < 9; ++i) {
      Visit other = MakeVisit(child);
      EXPECT_EQ(engine->RunVisit(other, metrics, false),
                SearchAlgorithm::RunResult::kNeedsMaterialization);
      EXPECT_EQ(other.path.size(), 1u);
      engine->BackupVisit(other, {.q = 0.0f}, metrics,
                          TerminalKind::kNonTerminal);
    }

    // 4th visit from `root`: "puct" descends and averages a +0.2 sample;
    // "puct-dag" short-circuits on the diverged child and replaces edge A.
    Visit v4 = MakeVisit(root);
    const auto res4 = engine->RunVisit(v4, metrics, false);
    if (name == "puct") {
      EXPECT_EQ(res4, SearchAlgorithm::RunResult::kNeedsMaterialization);
      EXPECT_EQ(v4.path.size(), 2u);
      engine->BackupVisit(v4, {.q = 0.2f}, metrics, TerminalKind::kNonTerminal);
    } else {
      EXPECT_EQ(res4, SearchAlgorithm::RunResult::kCompleted);
      EXPECT_EQ(v4.path.size(), 1u);
    }

    Visit next = MakeVisit(root);
    EXPECT_EQ(engine->RunVisit(next, metrics, false),
              SearchAlgorithm::RunResult::kNeedsMaterialization);
    EXPECT_EQ(next.path.size(), name == "puct" ? 2u : 1u);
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

TEST(Lc5PuctTest, PuctDagTwoFoldDoesNotWipeOutSharedEdgeOrFreezeAncestors) {
  // Position "k7/p7/P7/8/8/8/8/7K w - - 0 1" at HistoryKeyLength = 0:
  //   Path 1 (non-repeating): 1. Kh2 Kb8 2. Kg2 Kc8 3. Kg1 [= W] Kb8 [= X6].
  //   Path 2 (2-fold at ply 6): 1. Kg1 Kb8 [= X2] 2. Kf1 [= Y] Kc8 [= Z]
  //                             3. Kg1 [= W] Kb8 [repeats X2!].
  // Both paths reach the exact same `W` node (rule50 = 5, rep = 0) and traverse
  // the exact same edge `W -> Kb8`. Verify one speculative 2-fold visit via
  // Path 2 averages a single 0.0 draw visit into `W -> Kb8` instead of wiping
  // out its 10 non-repeating visits, and subsequent non-repeating updates to
  // `X6` immediately refresh `W -> Kb8` with zero Cesaro lag.
  PositionHistory root_h;
  root_h.Reset(Position::FromFen("k7/p7/P7/8/8/8/8/7K w - - 0 1"));
  const Move kh1_kh2 = Move::White({kFileH, kRank1}, {kFileH, kRank2});
  const Move kh1_kg1 = Move::White({kFileH, kRank1}, {kFileG, kRank1});
  const Move ka8_kb8 = Move::White({kFileA, kRank1}, {kFileB, kRank1});
  const Move kh2_kg2 = Move::White({kFileH, kRank2}, {kFileG, kRank2});
  const Move kb8_kc8 = Move::White({kFileB, kRank1}, {kFileC, kRank1});
  const Move kg2_kg1 = Move::White({kFileG, kRank2}, {kFileG, kRank1});
  const Move kg1_kf1 = Move::White({kFileG, kRank1}, {kFileF, kRank1});
  const Move kg1_kf2 = Move::White({kFileG, kRank1}, {kFileF, kRank2});
  const Move kf1_kg1 = Move::White({kFileF, kRank1}, {kFileG, kRank1});
  const Move kc8_kb8 = Move::White({kFileC, kRank1}, {kFileB, kRank1});

  // Path 1 to W and non-repeating X6.
  PositionHistory w_path1 = root_h;
  w_path1.Append(kh1_kh2);
  w_path1.Append(ka8_kb8);
  w_path1.Append(kh2_kg2);
  w_path1.Append(kb8_kc8);
  w_path1.Append(kg2_kg1);
  const VisitOrigin w_origin{.key = MakeNodeKey(w_path1, 0),
                             .history = w_path1};
  PositionHistory x6_h = w_path1;
  x6_h.Append(kc8_kb8);
  ASSERT_EQ(x6_h.Last().GetRepetitions(), 0);
  const VisitOrigin x6_origin{.key = MakeNodeKey(x6_h, 0), .history = x6_h};

  // Path 2 through X2 -> Y -> Z -> W (same NodeKey as w_origin!).
  PositionHistory x2_h = root_h;
  x2_h.Append(kh1_kg1);
  x2_h.Append(ka8_kb8);
  const VisitOrigin x2_origin{.key = MakeNodeKey(x2_h, 0), .history = x2_h};
  PositionHistory y_h = x2_h;
  y_h.Append(kg1_kf1);
  const VisitOrigin y_origin{.key = MakeNodeKey(y_h, 0), .history = y_h};
  PositionHistory z_h = y_h;
  z_h.Append(kb8_kc8);
  const VisitOrigin z_origin{.key = MakeNodeKey(z_h, 0), .history = z_h};
  PositionHistory w_path2 = z_h;
  w_path2.Append(kf1_kg1);
  ASSERT_EQ(MakeNodeKey(w_path2, 0), w_origin.key);

  auto engine = MakeConfiguredEngine("puct-dag", /*sticky_endgames=*/false,
                                     /*history_key_length=*/0);
  Metrics metrics;
  ASSERT_TRUE(engine->InsertNode(
      w_origin.key,
      {.leaf = {.q = -0.50f}, .moves = {kc8_kb8}, .priors = {1.0f}}));
  ASSERT_TRUE(engine->InsertNode(
      x6_origin.key,
      {.leaf = {.q = 0.50f}, .moves = {kg1_kf2}, .priors = {1.0f}}));
  ASSERT_TRUE(engine->InsertNode(
      x2_origin.key,
      {.leaf = {.q = 0.50f}, .moves = {kg1_kf1}, .priors = {1.0f}}));
  ASSERT_TRUE(engine->InsertNode(
      y_origin.key,
      {.leaf = {.q = 0.0f}, .moves = {kb8_kc8}, .priors = {1.0f}}));
  ASSERT_TRUE(engine->InsertNode(
      z_origin.key,
      {.leaf = {.q = 0.0f}, .moves = {kf1_kg1}, .priors = {1.0f}}));

  // Give `W -> Kb8` 10 non-repeating visits via Path 1 at -0.50 for `W` (+0.50
  // for `X6`).
  Visit sync_w = MakeVisit(w_origin);
  ASSERT_EQ(engine->RunVisit(sync_w, metrics, false),
            SearchAlgorithm::RunResult::kCompleted);
  for (int i = 0; i < 9; ++i) {
    Visit v = MakeVisit(w_origin);
    ASSERT_EQ(engine->RunVisit(v, metrics, false),
              SearchAlgorithm::RunResult::kNeedsMaterialization);
    ASSERT_EQ(v.path.size(), 2u);
    engine->BackupVisit(v, {.q = -0.50f}, metrics, TerminalKind::kNonTerminal);
  }
  ThinkingInfo w_info;
  engine->FillThinkingInfo(w_origin, w_info);
  ASSERT_EQ(w_info.score, CentipawnsFromQ(-0.50f));

  // Sync untried edges `X2 -> Y`, `Y -> Z`, and `Z -> W` (3 0-eval TT hits of
  // length 1, 2, 3), then the 4th visit traverses `X2 -> Y -> Z -> W -> Kb8`
  // and hits an in-search 2-fold repetition on the shared `W -> Kb8` edge.
  for (size_t expected_len : {1u, 2u, 3u}) {
    Visit sync = MakeVisit(x2_origin);
    ASSERT_EQ(engine->RunVisit(sync, metrics, false),
              SearchAlgorithm::RunResult::kCompleted);
    ASSERT_EQ(sync.path.size(), expected_len);
  }
  Visit rep = MakeVisit(x2_origin);
  ASSERT_EQ(engine->RunVisit(rep, metrics, false),
            SearchAlgorithm::RunResult::kCompleted);
  EXPECT_EQ(rep.path.size(), 4u);
  EXPECT_EQ(metrics.two_fold_visits.load(), 1u);

  // `W` had 11 visits at -0.50 (-5.50 total) and adds ONE 0.0 draw visit ->
  // -5.50 / 12 ≈ -0.4583 (NOT wiped out towards 0.0!).
  engine->FillThinkingInfo(w_origin, w_info);
  EXPECT_EQ(w_info.score, CentipawnsFromQ(-5.50f / 12.0f));

  // Subsequent non-repeating tactical swing on `X6` (20 visits via another path
  // at grandchild -0.95 -> +0.95 for `X6`) immediately updates `W -> Kb8` via
  // replacement with zero Cesaro lag.
  for (int i = 0; i < 20; ++i) {
    Visit v = MakeVisit(x6_origin);
    ASSERT_EQ(engine->RunVisit(v, metrics, false),
              SearchAlgorithm::RunResult::kNeedsMaterialization);
    engine->BackupVisit(v, {.q = -0.95f}, metrics, TerminalKind::kNonTerminal);
  }
  ThinkingInfo x6_info;
  engine->FillThinkingInfo(x6_origin, x6_info);
  ASSERT_GT(x6_info.score.value_or(0), CentipawnsFromQ(0.75f));

  // Next non-repeating visit from `W` short-circuits on diverged `X6` and snaps
  // `W`'s 12-visit edge to `-X6.q` immediately.
  Visit refresh_w = MakeVisit(w_origin);
  ASSERT_EQ(engine->RunVisit(refresh_w, metrics, false),
            SearchAlgorithm::RunResult::kCompleted);
  EXPECT_EQ(refresh_w.path.size(), 1u);
  engine->FillThinkingInfo(w_origin, w_info);
  EXPECT_LT(w_info.score.value_or(0), CentipawnsFromQ(-0.75f));

  // Single-parent regression (`X6` reached only via `W` after a 2-fold):
  //   100 visits through `W -> X6` at +0.40 for `W` (`X6.visits == 100`,
  //   `edge_W.visits == 100`), then ONE 2-fold visit via `X2 -> Y -> Z -> W`
  //   (`edge_W.visits == 101`, `X6.visits == 100`), then 300 refutation visits
  //   run through `MakeVisit(w_origin)` at -0.60 for `W` (`X6.visits == 100+j`
  //   `<= edge_W.visits == 100+j` on every visit `j = 1..300`). `W` must
  //   average the single leaf sample -0.60 (converging to ~ -0.35), never
  //   `-X6.q` (which would Cesaro-freeze `W.q` near 0.00).
  auto single_parent_engine = MakeConfiguredEngine(
      "puct-dag", /*sticky_endgames=*/false, /*history_key_length=*/0);
  Metrics sp_metrics;
  ASSERT_TRUE(single_parent_engine->InsertNode(
      w_origin.key,
      {.leaf = {.q = 0.40f}, .moves = {kc8_kb8}, .priors = {1.0f}}));
  ASSERT_TRUE(single_parent_engine->InsertNode(
      x6_origin.key,
      {.leaf = {.q = -0.40f}, .moves = {kg1_kf2}, .priors = {1.0f}}));
  ASSERT_TRUE(single_parent_engine->InsertNode(
      x2_origin.key,
      {.leaf = {.q = 0.0f}, .moves = {kg1_kf1}, .priors = {1.0f}}));
  ASSERT_TRUE(single_parent_engine->InsertNode(
      y_origin.key,
      {.leaf = {.q = 0.0f}, .moves = {kb8_kc8}, .priors = {1.0f}}));
  ASSERT_TRUE(single_parent_engine->InsertNode(
      z_origin.key,
      {.leaf = {.q = 0.0f}, .moves = {kf1_kg1}, .priors = {1.0f}}));

  Visit sp_sync_w = MakeVisit(w_origin);
  ASSERT_EQ(single_parent_engine->RunVisit(sp_sync_w, sp_metrics, false),
            SearchAlgorithm::RunResult::kCompleted);
  for (int i = 0; i < 99; ++i) {
    Visit v = MakeVisit(w_origin);
    ASSERT_EQ(single_parent_engine->RunVisit(v, sp_metrics, false),
              SearchAlgorithm::RunResult::kNeedsMaterialization);
    ASSERT_EQ(v.path.size(), 2u);
    single_parent_engine->BackupVisit(v, {.q = 0.40f}, sp_metrics,
                                      TerminalKind::kNonTerminal);
  }
  for (size_t expected_len : {1u, 2u, 3u}) {
    Visit sync = MakeVisit(x2_origin);
    ASSERT_EQ(single_parent_engine->RunVisit(sync, sp_metrics, false),
              SearchAlgorithm::RunResult::kCompleted);
    ASSERT_EQ(sync.path.size(), expected_len);
  }
  Visit sp_rep = MakeVisit(x2_origin);
  ASSERT_EQ(single_parent_engine->RunVisit(sp_rep, sp_metrics, false),
            SearchAlgorithm::RunResult::kCompleted);
  ASSERT_EQ(sp_metrics.two_fold_visits.load(), 1u);

  for (int j = 0; j < 300; ++j) {
    Visit v = MakeVisit(w_origin);
    ASSERT_EQ(single_parent_engine->RunVisit(v, sp_metrics, false),
              SearchAlgorithm::RunResult::kNeedsMaterialization);
    ASSERT_EQ(v.path.size(), 2u);
    single_parent_engine->BackupVisit(v, {.q = -0.60f}, sp_metrics,
                                      TerminalKind::kNonTerminal);
  }
  ThinkingInfo sp_x6_info;
  single_parent_engine->FillThinkingInfo(x6_origin, sp_x6_info);
  EXPECT_NEAR(sp_x6_info.score.value_or(0), CentipawnsFromQ(0.35f), 1);

  ThinkingInfo sp_w_info;
  single_parent_engine->FillThinkingInfo(w_origin, sp_w_info);
  // True sample average across W's 402 visits: (101 * 0.40 + 0.0 - 300 * 0.60)
  // / 402 = -139.60 / 402 ≈ -0.3473 (Cesaro bug gave -0.003).
  EXPECT_NEAR(sp_w_info.score.value_or(0), CentipawnsFromQ(-139.60f / 402.0f),
              1);
}

TEST(Lc5PuctTest, PuctDagEvictedChildDoesNotWipeOutParentEdgeOrProvenBounds) {
  const VisitOrigin root = StartOrigin();
  const Move move_a = M(kFileA, kFileA);
  VisitOrigin child = root;
  child.history.Append(move_a);
  child.key = MakeNodeKey(child.history, 0);
  const Move reply = child.history.Last().GetBoard().GenerateLegalMoves()[0];
  Metrics metrics;

  // Part 1: Unproven parent edge with 10 searched visits at +0.80 survives
  // child eviction + 1-visit re-materialization at -0.60 without wipeout, and
  // 30 subsequent post-eviction visits through `MakeVisit(root)` (`child.visits
  // = 2..31 <= edge.visits = 11..40`) track the true sample average without
  // Cesaro lag.
  {
    auto engine = MakeConfiguredEngine("puct-dag", /*sticky_endgames=*/false,
                                       /*history_key_length=*/0);
    ASSERT_TRUE(engine->InsertNode(
        root.key, {.leaf = {.q = 0.80f}, .moves = {move_a}, .priors = {1.0f}}));
    Visit v1 = MakeVisit(root);
    ASSERT_EQ(engine->RunVisit(v1, metrics, false),
              SearchAlgorithm::RunResult::kNeedsMaterialization);
    ASSERT_TRUE(engine->InsertNode(
        child.key,
        {.leaf = {.q = -0.80f}, .moves = {reply}, .priors = {1.0f}}));
    engine->BackupVisit(v1, {.q = -0.80f}, metrics, TerminalKind::kNonTerminal);
    for (int i = 0; i < 9; ++i) {
      Visit v = MakeVisit(root);
      ASSERT_EQ(engine->RunVisit(v, metrics, false),
                SearchAlgorithm::RunResult::kNeedsMaterialization);
      ASSERT_EQ(v.path.size(), 2u);
      engine->BackupVisit(v, {.q = 0.80f}, metrics, TerminalKind::kNonTerminal);
    }

    // Evict `child` (keeping `root`), then re-materialize `child` with raw leaf
    // +0.60 (-0.60 for `root`).
    ASSERT_EQ(engine->Evict(nullptr, 10, root.key, nullptr), 1u);
    ASSERT_FALSE(engine->ContainsNode(child.key));

    Visit remat = MakeVisit(root);
    ASSERT_EQ(engine->RunVisit(remat, metrics, false),
              SearchAlgorithm::RunResult::kNeedsMaterialization);
    ASSERT_EQ(remat.path.size(), 1u);
    ASSERT_TRUE(engine->InsertNode(
        child.key, {.leaf = {.q = 0.60f}, .moves = {reply}, .priors = {1.0f}}));
    engine->BackupVisit(remat, {.q = 0.60f}, metrics,
                        TerminalKind::kNonTerminal);

    ThinkingInfo info;
    engine->FillThinkingInfo(root, info);
    // `root` had 11 visits at +0.80 (8.80 total) and averages ONE -0.60 visit
    // -> 8.20 / 12 (NOT wiped out to (0.80 + 11 * -0.60) / 12 = -5.80 / 12!).
    EXPECT_EQ(info.score, CentipawnsFromQ(8.20f / 12.0f));

    // Run 30 post-eviction visits through `MakeVisit(root)` (`child.visits =
    // 2..31 <= edge.visits = 11..40` on every visit): 10 optimistic visits at
    // +0.80 followed by 20 tactical refutation visits at -0.90.
    for (int k = 0; k < 30; ++k) {
      Visit next = MakeVisit(root);
      ASSERT_EQ(engine->RunVisit(next, metrics, false),
                SearchAlgorithm::RunResult::kNeedsMaterialization);
      ASSERT_EQ(next.path.size(), 2u);
      const float sample_q = k < 10 ? 0.80f : -0.90f;
      engine->BackupVisit(next, {.q = sample_q}, metrics,
                          TerminalKind::kNonTerminal);
    }
    EXPECT_EQ(engine->GetNodeSummary(child.key).visits, 31u);
    EXPECT_EQ(engine->GetNodeSummary(root.key).visits, 42u);
    engine->FillThinkingInfo(root, info);
    // True sample average at root: (8.20 + 10 * 0.80 - 20 * 0.90) / 42 =
    // -1.80 / 42 ≈ -0.0429 (-6 cp), whereas Cesaro averaging `-child.q` froze
    // root at +0.356 (+55 cp).
    EXPECT_NEAR(info.score.value_or(0), CentipawnsFromQ(-1.80f / 42.0f), 1);
  }

  // Part 2: Proven parent bound survives child eviction + unproven
  // re-materialization without spinning or losing `decided` (both when
  // `child.visits <= edge.visits` and after `child.visits > edge.visits`).
  {
    VisitOrigin mate_leaf = child;
    mate_leaf.history.Append(reply);
    mate_leaf.key = MakeNodeKey(mate_leaf.history, 0);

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

    // Push `child.visits` above `edge.visits` via another path: because `edge`
    // is already proven and pinned to `ProvenValue(edge.bounds)`, visits from
    // `root` do not short-circuit or spin against the looser unproven `child`
    // and instead descend cleanly while keeping `root` decided.
    for (int i = 0; i < 4; ++i) {
      Visit other = MakeVisit(child);
      ASSERT_EQ(engine->RunVisit(other, metrics, false),
                SearchAlgorithm::RunResult::kNeedsMaterialization);
      engine->BackupVisit(other, {.q = 0.0f}, metrics,
                          TerminalKind::kNonTerminal);
    }
    for (int i = 0; i < 2; ++i) {
      Visit descend = MakeVisit(root);
      EXPECT_EQ(engine->RunVisit(descend, metrics, false),
                SearchAlgorithm::RunResult::kNeedsMaterialization);
      EXPECT_EQ(descend.path.size(), 2u);
      engine->BackupVisit(descend, {.q = 0.5f}, metrics,
                          TerminalKind::kNonTerminal);
      EXPECT_TRUE(engine->GetNodeSummary(root.key).decided);
    }
  }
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
}

TEST(Lc5PuctTest, ProvenLossGetsZeroExplorationAndDoesNotBeatLowFpu) {
  auto params = TestParams();
  params.cpuct = 10.0f;
  params.sticky_endgames = true;
  // Edge A has huge prior (0.99) but is a proven loss; edge B has tiny prior
  // (0.01) and Q = -0.5. Without zeroing U on proven losses, A's exploration
  // bonus (+7.0) would overwhelm its -1 utility and waste visits.
  Node node = MakeBoundedNode(2, {kLoss, GameResultBounds{}});
  node.edges[0].prior = 0.99f;
  node.edges[1].prior = 0.01f;
  node.tried[0].stats.q = -1.0f;
  node.tried[1].stats.q = -0.5f;
  EXPECT_EQ(TestPolicy::PickEdgeToVisit(node, params), 1u);

  // Even when reduction FPU drops below -1.0 (e.g. losing root Q = -0.95 with
  // an in-flight sibling), non-losing tried or untried edges still beat a
  // proven loss.
  params.cpuct = 1.0f;
  params.fpu_strategy = FpuStrategy::kReduction;
  params.fpu_value = 0.33f;
  Node losing_fpu{
      .stats = {.visits = 20, .q = -0.95f},
      .edges = {MakeEdge(kFileA, 0.5f), MakeEdge(kFileB, 0.49f),
                MakeEdge(kFileC, 0.01f)},
      .tried = {{.stats = {.visits = 10, .q = -1.0f, .bounds = kLoss}},
                {.in_flight = 6}}};
  // Edge B has fpu < -1.0 and small U (total < -1.0), yet beats proven-loss A.
  EXPECT_EQ(TestPolicy::PickEdgeToVisit(losing_fpu, params), 1u);
}

TEST(Lc5PuctTest, GetTopEdgeVisitsAndBestMoveHandleProvenBoundsSafely) {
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

  // When a node is a proven draw ({0, 0}), GetBestMove picks the proven-draw
  // edge ({0, 0}) over a more-visited semi-proven {-1, 0} edge that could lose,
  // and GetTopEdgeVisits reports {best_visits, 0}.
  params.sticky_endgames = true;
  Node proven_draw = MakeBoundedNode(
      2, {GameResultBounds{.lower = -1, .upper = 0}, WithPlies(kDraw, 2)});
  proven_draw.stats.bounds = kDraw;
  proven_draw.tried[0].stats.visits = 100;
  proven_draw.tried[0].stats.q = 0.3f;
  proven_draw.tried[1].stats.visits = 5;
  proven_draw.tried[1].stats.q = 0.0f;
  EXPECT_EQ(TestPolicy::GetBestMove(proven_draw, params),
            proven_draw.edges[1].move);
  EXPECT_EQ(TestPolicy::GetTopEdgeVisits(proven_draw, params),
            (std::pair<uint64_t, uint64_t>{5u, 0u}));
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

  // Verify SearchAlgorithm::SetRemainingPlayouts prunes only at the root and
  // resets on PrepareRoot.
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

  auto engine = MakeConfiguredEngine("puct", /*sticky_endgames=*/true);
  Metrics metrics;
  ASSERT_TRUE(engine->InsertNode(
      root.key, {.moves = {move_a, move_b}, .priors = {0.8f, 0.2f}}));
  // Give move_a 5 visits at Q = +0.5 so move_a leads untried move_b by 5
  // visits at the root.
  for (int i = 0; i < 5; ++i) {
    Visit v = MakeVisit(root);
    ASSERT_EQ(engine->RunVisit(v, metrics, false),
              SearchAlgorithm::RunResult::kNeedsMaterialization);
    ASSERT_EQ(v.path.size(), 1u);
    ASSERT_EQ(v.path[0].move, move_a);
    engine->BackupVisit(v, {.q = -0.5f}, metrics, TerminalKind::kNonTerminal);
  }
  // Materialize child_a and give reply_0 3 visits (the third bad, lowering its
  // Q to -0.3) so reply_0 leads untried reply_1 by 3 visits, yet PUCT at
  // child_a prefers untried reply_1 unless remaining_playouts leaked below
  // root.
  ASSERT_TRUE(engine->InsertNode(
      child_a.key, {.moves = {reply_0, reply_1}, .priors = {0.8f, 0.2f}}));
  for (const float grandchild_q : {0.0f, 0.0f, 0.9f}) {
    Visit v = MakeVisit(root);
    ASSERT_EQ(engine->RunVisit(v, metrics, false),
              SearchAlgorithm::RunResult::kNeedsMaterialization);
    ASSERT_EQ(v.path.size(), 2u);
    ASSERT_EQ(v.path[1].move, reply_0);
    engine->BackupVisit(v, {.q = grandchild_q}, metrics,
                        TerminalKind::kNonTerminal);
  }

  // With remaining_playouts = 1, root prunes move_b (gap 8 > 1), while child_a
  // is NOT at the root so child_a still explores untried reply_1 (gap 3 > 1)!
  engine->SetRemainingPlayouts(1);
  Visit pruned = MakeVisit(root);
  ASSERT_EQ(engine->RunVisit(pruned, metrics, false),
            SearchAlgorithm::RunResult::kNeedsMaterialization);
  ASSERT_EQ(pruned.path.size(), 2u);
  EXPECT_EQ(pruned.path[0].move, move_a);
  EXPECT_EQ(pruned.path[1].move, reply_1);
  engine->CancelVisit(pruned);

  // Give move_a negative Q so unlimited PUCT at root prefers untried move_b,
  // and verify PrepareRoot resets remaining_playouts to unlimited.
  for (int i = 0; i < 10; ++i) {
    Visit v = MakeVisit(root);
    ASSERT_EQ(engine->RunVisit(v, metrics, false),
              SearchAlgorithm::RunResult::kNeedsMaterialization);
    engine->BackupVisit(v, {.q = -0.9f}, metrics, TerminalKind::kNonTerminal);
  }
  engine->PrepareRoot(root.key);
  Visit unpruned = MakeVisit(root);
  ASSERT_EQ(engine->RunVisit(unpruned, metrics, false),
            SearchAlgorithm::RunResult::kNeedsMaterialization);
  EXPECT_EQ(unpruned.path[0].move, move_b);
  engine->CancelVisit(unpruned);
}

TEST(Lc5PuctTest, AdjustForTerminalRemovesPreProofDilutionAndResistsLagging) {
  const VisitOrigin root = StartOrigin();
  const Move move_a = M(kFileA, kFileA);
  const Move move_b = M(kFileB, kFileB);
  VisitOrigin mid = root;
  mid.history.Append(move_a);
  mid.key = MakeNodeKey(mid.history, 7);
  auto mid_legal = mid.history.Last().GetBoard().GenerateLegalMoves();
  absl::c_sort(mid_legal,
               [](Move a, Move b) { return a.raw_data() < b.raw_data(); });
  const Move mid_m0 = mid_legal[0];
  const Move mid_m1 = mid_legal[1];
  VisitOrigin mate_leaf = mid;
  mate_leaf.history.Append(mid_m1);
  mate_leaf.key = MakeNodeKey(mate_leaf.history, 7);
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

    // In `puct-dag`, the first visit on untried `root -> mid` short-circuits to
    // sync `mid`'s existing leaf value (1 extra visit on `root -> move_a`).
    const int base_edge_visits = name == "puct-dag" ? 3 : 2;
    if (name == "puct-dag") {
      Visit sync = MakeVisit(root);
      ASSERT_EQ(engine->RunVisit(sync, metrics, false),
                SearchAlgorithm::RunResult::kCompleted);
      ASSERT_EQ(sync.path.size(), 1u);
    }

    // Start both `v1` and a concurrent `lagging` visit along root -> mid ->
    // mid_m0 (0.8, then 0.8 * sqrt(1) / 2 = 0.4 > 0.2) BEFORE mid is proven.
    Visit v1 = MakeVisit(root);
    ASSERT_EQ(engine->RunVisit(v1, metrics, false),
              SearchAlgorithm::RunResult::kNeedsMaterialization);
    ASSERT_EQ(v1.path.size(), 2u);
    ASSERT_EQ(v1.path[1].move, mid_m0);

    Visit lagging = MakeVisit(root);
    ASSERT_EQ(engine->RunVisit(lagging, metrics, false),
              SearchAlgorithm::RunResult::kNeedsMaterialization);
    ASSERT_EQ(lagging.path.size(), 2u);
    ASSERT_EQ(lagging.path[0].move, move_a);
    ASSERT_EQ(lagging.path[1].move, mid_m0);

    // `v1` finishes first with a bad value for mid (-0.5 -> +0.5 at root),
    // diluting mid and root->mid before the mate is found.
    engine->BackupVisit(v1, {.q = 0.5f}, metrics, TerminalKind::kNonTerminal);

    // Visit 2 goes root -> mid -> mid_m1 -> mate_leaf (proves mid = +1 win,
    // root->mid = -1 loss) while `lagging` is still in flight.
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
    NodeSummary root_summary = engine->GetNodeSummary(root.key);
    EXPECT_FALSE(root_summary.decided);
    EXPECT_EQ(root_summary.best_move, move_b);
    EXPECT_EQ(root_summary.best_edge_visits, 0u);
    EXPECT_EQ(root_summary.second_edge_visits, 0u);

    // Because `root`'s pre-proof visits through move_a were adjusted to -1.0,
    // root's own stats reflect exact loss on move_a:
    // (0 + base_edge_visits * -1) / (base_edge_visits + 1).
    ThinkingInfo root_info;
    engine->FillThinkingInfo(root, root_info);
    ASSERT_TRUE(root_info.score);
    EXPECT_EQ(*root_info.score,
              CentipawnsFromQ(-static_cast<float>(base_edge_visits) /
                              static_cast<float>(base_edge_visits + 1)));

    // Now finish the lagging visit with an unproven optimistic leaf: monotonic
    // bounds and exact proven values keep `mid` proven and add another exact
    // -1.0 visit to root without corrupting or double-adjusting.
    engine->BackupVisit(lagging, {.q = 0.8f}, metrics,
                        TerminalKind::kNonTerminal);
    root_summary = engine->GetNodeSummary(root.key);
    EXPECT_EQ(root_summary.best_move, move_b);
    ThinkingInfo after_lagging;
    engine->FillThinkingInfo(root, after_lagging);
    ASSERT_TRUE(after_lagging.score);
    EXPECT_EQ(*after_lagging.score,
              CentipawnsFromQ(-static_cast<float>(base_edge_visits + 1) /
                              static_cast<float>(base_edge_visits + 2)));
  }
}
}  // namespace
}  // namespace lczero::lc5

int main(int argc, char** argv) {
  lczero::InitializeMagicBitboards();
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}

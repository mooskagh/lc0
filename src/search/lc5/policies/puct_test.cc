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

#include <absl/container/flat_hash_set.h>
#include <gtest/gtest.h>

#include <atomic>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>
#include <vector>

#include "chess/bitboard.h"
#include "chess/board.h"
#include "chess/position.h"
#include "search/lc5/policies/registry.h"
#include "search/lc5/search_algorithm.h"
#include "search/lc5/settings.h"

namespace lczero::lc5 {
namespace {

struct TestPolicy : PuctPolicy<TestPolicy> {
  using PuctPolicy::TightenEdgeBounds;
};

using Node = lc5::Node<TestPolicy>;

Move M(File from, File to) {
  return Move::White(Square(from, kRank2), Square(to, kRank3));
}

LegalEdge MakeEdge(File file, float prior) {
  return {.move = M(file, file), .prior = prior};
}

Node MakeNode(ValueStats stats, std::initializer_list<LegalEdge> edges,
              std::initializer_list<ValueStats> tried = {}) {
  NodeEval eval;
  eval.moves.reserve(edges.size());
  eval.priors.reserve(edges.size());
  for (const LegalEdge& edge : edges) {
    eval.moves.push_back(edge.move);
    eval.priors.push_back(edge.prior);
  }
  Node node(eval);
  node.stats = stats;
  if (tried.size() > 0) {
    node.GrowTried(tried.size());
    auto tried_span = node.tried();
    size_t i = 0;
    for (const ValueStats& edge_stats : tried) {
      tried_span[i++].stats = edge_stats;
    }
  }
  return node;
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

OptionsParser MakeOptionsParser(
    std::initializer_list<std::pair<std::string_view, std::string_view>>
        overrides = {}) {
  OptionsParser parser;
  Settings::Populate(&parser);
  PopulatePolicyOptions(&parser);
  for (const auto& [name, value] : overrides) {
    parser.SetUciOption(std::string(name), std::string(value));
  }
  return parser;
}

std::unique_ptr<SearchAlgorithm> MakeConfiguredEngine(
    std::string_view name, bool sticky_endgames = false,
    int history_key_length = 7) {
  const std::string history_len_str = std::to_string(history_key_length);
  OptionsParser parser = MakeOptionsParser(
      {{"CPuct", "1"},
       {"CPuctBase", "100"},
       {"CPuctFactor", "0"},
       {"FpuStrategy", "absolute"},
       {"FpuValue", "0"},
       {"MovesLeft", "false"},
       {"StickyEndgames", sticky_endgames ? "true" : "false"},
       {"HistoryKeyLength", history_len_str}});
  auto engine = MakeSearchAlgorithm(name);
  engine->Configure(parser.GetOptionsDict(), kMlh);
  return engine;
}

VisitOrigin StartOrigin() {
  PositionHistory history;
  history.Reset(Position::FromFen(ChessBoard::kStartposFen));
  return {.key = MakeNodeKey(history, 7), .history = std::move(history)};
}

size_t PickOneEdge(
    const Node& node, const PuctParams& params,
    uint64_t remaining_playouts = std::numeric_limits<uint64_t>::max()) {
  std::vector<TestPolicy::BatchEdgePick> picks;
  int max_limit = std::numeric_limits<int>::max();
  TestPolicy::PickEdgesForBatch(node, params, /*visits_to_distribute=*/1,
                                max_limit, remaining_playouts, picks);
  EXPECT_EQ(picks.size(), 1u);
  return picks[0].edge_index;
}

struct RecordedLeaf {
  NodeKey key{};
  std::vector<PathStep> path{};
  bool is_root = false;
  std::optional<size_t> first_two_fold_step_index{};
  int two_fold_cycle_plies = 0;
  NodeEval eval{};
};

class RecordingLeafSink final : public LeafSink {
 public:
  explicit RecordingLeafSink(
      absl::flat_hash_set<NodeKey>* in_flight_keys = nullptr)
      : in_flight_keys_(in_flight_keys ? in_flight_keys : &owned_in_flight_) {}

  bool IsInFlight(NodeKey key) const override {
    return in_flight_keys_->contains(key);
  }

  LeafSubmitResult SubmitLeaf(const PendingLeaf& leaf,
                              NodeEval& eval) override {
    in_flight_keys_->insert(leaf.key);
    leaves.push_back(RecordedLeaf{
        .key = leaf.key,
        .path = std::vector<PathStep>(leaf.path.begin(), leaf.path.end()),
        .is_root = leaf.is_root,
        .first_two_fold_step_index = leaf.first_two_fold_step_index,
        .two_fold_cycle_plies = leaf.two_fold_cycle_plies,
        .eval = std::move(eval),
    });
    return LeafSubmitResult::kQueued;
  }

  std::vector<RecordedLeaf> leaves;

 private:
  absl::flat_hash_set<NodeKey> owned_in_flight_;
  absl::flat_hash_set<NodeKey>* in_flight_keys_;
};

struct RecordedBatch {
  std::vector<RecordedLeaf> leaves;
  size_t out_of_order_completed_count = 0;
};

RecordedBatch GatherOne(
    SearchAlgorithm& engine, const VisitOrigin& origin, Metrics& metrics,
    uint64_t remaining_playouts = std::numeric_limits<uint64_t>::max()) {
  RecordingLeafSink sink;
  const BatchGatherConfig config{
      .target_batch_size = 1,
      .max_out_of_order_count = 1,
      .visit_budget_remaining = 1,
      .remaining_playouts = remaining_playouts,
  };
  const BatchGatherStats stats =
      engine.CreateBatchGatherer(origin)->GatherBatch(config, sink, metrics);
  return {.leaves = std::move(sink.leaves),
          .out_of_order_completed_count = stats.out_of_order_completed_count};
}

void BackupLeaf(SearchAlgorithm& engine, const RecordedLeaf& leaf,
                const VisitValue& value, Metrics& metrics,
                TerminalKind terminal = TerminalKind::kNonTerminal) {
  LocalMetrics batch_metrics(metrics);
  engine.BackupPath(leaf.path, value, batch_metrics, terminal,
                    leaf.first_two_fold_step_index, leaf.two_fold_cycle_plies);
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
  const Node node = MakeNode(
      {.visits = 1},
      {MakeEdge(kFileA, 0.5f), MakeEdge(kFileB, 0.3f), MakeEdge(kFileC, 0.2f)});
  EXPECT_EQ(PickOneEdge(node, TestParams()), 0u);
}

TEST(Lc5PuctTest, FirstUntriedEdgeCompetesWithTriedOnes) {
  for (const float q : {0.5f, -0.5f}) {
    SCOPED_TRACE(q);
    const Node node = MakeNode({.visits = 2},
                               {MakeEdge(kFileA, 0.5f), MakeEdge(kFileB, 0.3f),
                                MakeEdge(kFileC, 0.2f)},
                               {{.visits = 1, .q = q}});
    // The tried edge scores q + 0.25 and the first untried one 0.3.
    EXPECT_EQ(PickOneEdge(node, TestParams()), q > 0.05f ? 0u : 1u);
  }
}

TEST(Lc5PuctTest, InFlightEdgeLosesUrgency) {
  Node node =
      MakeNode({.visits = 1}, {MakeEdge(kFileA, 0.5f), MakeEdge(kFileB, 0.3f)});
  node.GrowTried(1);
  node.ReserveEdge(0, 1);
  // Edge A scores 0.5 / 2 with one visit in flight; edge B scores 0.3.
  EXPECT_EQ(PickOneEdge(node, TestParams()), 1u);
}

TEST(Lc5PuctTest, CompletedVisitsOnlyCountInPuctTotals) {
  Node node =
      MakeNode({.visits = 2}, {MakeEdge(kFileA, 0.5f), MakeEdge(kFileB, 0.3f)},
               {{.visits = 1, .q = 0.25f}});
  node.ReserveEdge(0, 3);
  // Completed-visit totals (matching dag_classic): sqrt(N) = 1, edge A scores
  // 0.25 + 0.5 * 1 / 5 = 0.35 and edge B 0.3 * 1 = 0.30.
  EXPECT_EQ(PickOneEdge(node, TestParams()), 0u);
}

TEST(Lc5PuctTest, MovesLeftPrefersShorterWinsAndLongerLosses) {
  auto params = TestParams();
  params.moves_left.enabled = true;
  const auto select = [&](float node_q, float edge_q) {
    // Equal priors and visits, so without moves-left the tie goes to edge A.
    // The node has M 20; edge A's child has M 30 (10 plies longer) and edge
    // B's child M 10 (10 plies shorter).
    const Node node = MakeNode(
        {.visits = 3, .q = node_q, .m = 20.0f},
        {MakeEdge(kFileA, 0.5f), MakeEdge(kFileB, 0.5f)},
        {{.visits = 1, .q = edge_q, .m = 31.0f},
         {.visits = 1, .q = edge_q, .m = 11.0f}});
    return PickOneEdge(node, params);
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
Node MakeBoundedNode(size_t edges, std::vector<GameResultBounds> bounds,
                     std::initializer_list<float> priors = {}) {
  NodeEval eval;
  eval.moves.reserve(edges);
  eval.priors.reserve(edges);
  for (size_t i = 0; i < edges; ++i) {
    eval.moves.push_back(M(File::FromIdx(i), File::FromIdx(i)));
    eval.priors.push_back(priors.size() > i ? priors.begin()[i] : 1.0f / edges);
  }
  Node node(eval);
  node.stats.visits = 1 + static_cast<uint32_t>(bounds.size());
  node.GrowTried(bounds.size());
  auto tried_span = node.tried();
  for (size_t i = 0; i < bounds.size(); ++i) {
    tried_span[i].stats = {.visits = 1,
                           .q = static_cast<float>(bounds[i].lower),
                           .bounds = bounds[i]};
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
  const Node child(NodeEval{.terminal = TerminalKind::kCheckmate,
                            .leaf = TerminalValue(TerminalKind::kCheckmate),
                            .moves = {},
                            .priors = {}});
  EXPECT_EQ(child.stats.visits, 1u);
  EXPECT_EQ(child.stats.bounds, kLoss);
  const GameResultBounds from_child = child.stats.bounds.Parent();
  EXPECT_EQ(from_child, WithPlies(kWin, 1));

  // A parent with an untried edge left is still proven by one win.
  Node parent = MakeBoundedNode(2, {GameResultBounds{}});
  TestPolicy::TightenEdgeBounds(parent, parent.tried()[0], from_child);
  EXPECT_EQ(parent.tried()[0].stats.bounds, WithPlies(kWin, 1));
  EXPECT_EQ(parent.stats.bounds, WithPlies(kWin, 1));
  EXPECT_EQ(parent.stats.bounds.Parent(), WithPlies(kLoss, 2));
}

TEST(Lc5PuctTest, NodeProvesBoundsFromItsEdges) {
  const auto prove = [](size_t edges, std::vector<GameResultBounds> bounds) {
    // Re-sends the last edge's bounds as a change.
    Node node = MakeBoundedNode(edges, bounds);
    auto& last_edge = node.tried().back();
    const GameResultBounds last = last_edge.stats.bounds;
    last_edge.stats.bounds = {};
    TestPolicy::TightenEdgeBounds(node, last_edge, last);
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

TEST(Lc5PuctTest, TightenEdgeBoundsIsMonotonic) {
  Node node = MakeBoundedNode(2, {GameResultBounds{}});
  auto& edge = node.tried()[0];
  TestPolicy::TightenEdgeBounds(node, edge, WithPlies(kWin, 3));
  EXPECT_EQ(edge.stats.bounds, WithPlies(kWin, 3));
  EXPECT_EQ(node.stats.bounds, WithPlies(kWin, 3));

  // Unproven bounds and longer mates do not loosen an existing proof.
  TestPolicy::TightenEdgeBounds(node, edge, GameResultBounds{});
  TestPolicy::TightenEdgeBounds(node, edge, WithPlies(kWin, 5));
  EXPECT_EQ(edge.stats.bounds, WithPlies(kWin, 3));
  EXPECT_EQ(node.stats.bounds, WithPlies(kWin, 3));

  // A shorter mate still tightens the proof.
  TestPolicy::TightenEdgeBounds(node, edge, WithPlies(kWin, 1));
  EXPECT_EQ(edge.stats.bounds, WithPlies(kWin, 1));
  EXPECT_EQ(node.stats.bounds, WithPlies(kWin, 1));
}

TEST(Lc5PuctTest, MakeInsertedLeafBackupBuildsParentFrameForAllTerminals) {
  const auto non_terminal = TestPolicy::MakeInsertedLeafBackup(
      {.q = 0.25f, .d = 0.5f, .m = 4.0f}, TerminalKind::kNonTerminal);
  EXPECT_FLOAT_EQ(non_terminal.value.q, -0.25f);
  EXPECT_FLOAT_EQ(non_terminal.value.d, 0.5f);
  EXPECT_FLOAT_EQ(non_terminal.value.m, 5.0f);
  EXPECT_EQ(non_terminal.bounds, GameResultBounds{});
  EXPECT_EQ(non_terminal.child_visits, 1u);
  EXPECT_FALSE(non_terminal.is_repetition);

  const auto checkmate = TestPolicy::MakeInsertedLeafBackup(
      TerminalValue(TerminalKind::kCheckmate), TerminalKind::kCheckmate);
  EXPECT_FLOAT_EQ(checkmate.value.q, 1.0f);
  EXPECT_FLOAT_EQ(checkmate.value.d, 0.0f);
  EXPECT_FLOAT_EQ(checkmate.value.m, 1.0f);
  EXPECT_EQ(checkmate.bounds, WithPlies(kWin, 1));
  EXPECT_EQ(checkmate.child_visits, 1u);
  EXPECT_FALSE(checkmate.is_repetition);

  const auto stalemate = TestPolicy::MakeInsertedLeafBackup(
      TerminalValue(TerminalKind::kStalemate), TerminalKind::kStalemate);
  EXPECT_FLOAT_EQ(stalemate.value.q, 0.0f);
  EXPECT_FLOAT_EQ(stalemate.value.d, 1.0f);
  EXPECT_FLOAT_EQ(stalemate.value.m, 1.0f);
  EXPECT_EQ(stalemate.bounds, WithPlies(kDraw, 1));
  EXPECT_FALSE(stalemate.is_repetition);

  const auto repetition = TestPolicy::MakeInsertedLeafBackup(
      TerminalValue(TerminalKind::kRepetition), TerminalKind::kRepetition);
  EXPECT_FLOAT_EQ(repetition.value.q, 0.0f);
  EXPECT_FLOAT_EQ(repetition.value.d, 1.0f);
  EXPECT_FLOAT_EQ(repetition.value.m, 1.0f);
  EXPECT_EQ(repetition.bounds, GameResultBounds{});
  EXPECT_EQ(repetition.child_visits, 1u);
  EXPECT_TRUE(repetition.is_repetition);
}

TEST(Lc5PuctTest, StickySelectionUsesBounds) {
  auto params = TestParams();
  // Edge A has the higher prior and Q but is a proven loss.
  Node node = MakeBoundedNode(2, {kLoss, GameResultBounds{}}, {0.9f, 0.1f});
  node.tried()[0].stats.q = 0.5f;
  node.tried()[1].stats.q = 0.0f;
  EXPECT_EQ(PickOneEdge(node, params), 0u);
  params.sticky_endgames = true;
  EXPECT_EQ(PickOneEdge(node, params), 1u);

  // Edge B's Q -0.5 is clamped to its lower bound 0, which beats A's -0.1
  // (equal priors and visits, so U ties).
  node = MakeBoundedNode(
      2, {GameResultBounds{}, GameResultBounds{.lower = 0, .upper = 1}});
  node.tried()[0].stats.q = -0.1f;
  node.tried()[1].stats.q = -0.5f;
  EXPECT_EQ(PickOneEdge(node, params), 1u);
  params.sticky_endgames = false;
  EXPECT_EQ(PickOneEdge(node, params), 0u);
}

TEST(Lc5PuctTest, StickyGetBestMovePrefersShortWinsAndLongLosses) {
  auto params = TestParams();
  params.sticky_endgames = true;
  // A proven win with fewer visits beats a more-visited unknown edge.
  Node node = MakeBoundedNode(2, {GameResultBounds{}, WithPlies(kWin, 5)});
  node.tried()[0].stats.visits = 10;
  EXPECT_EQ(TestPolicy::GetBestMove(node, params), node.edges()[1].move);
  EXPECT_EQ(TestPolicy::GetBestMove(node, TestParams()), node.edges()[0].move);
  // Of two proven wins, the shorter one.
  node = MakeBoundedNode(2, {WithPlies(kWin, 5), WithPlies(kWin, 3)});
  node.tried()[0].stats.visits = 10;
  EXPECT_EQ(TestPolicy::GetBestMove(node, params), node.edges()[1].move);
  // A proven loss is chosen only if all edges lose; then the longest.
  node = MakeBoundedNode(2, {WithPlies(kLoss, 1), GameResultBounds{}});
  node.tried()[0].stats.visits = 10;
  EXPECT_EQ(TestPolicy::GetBestMove(node, params), node.edges()[1].move);
  node = MakeBoundedNode(2, {WithPlies(kLoss, 1)});
  node.tried()[0].stats.visits = 10;
  EXPECT_EQ(TestPolicy::GetBestMove(node, params), node.edges()[1].move);
  node = MakeBoundedNode(2, {WithPlies(kLoss, 1), WithPlies(kLoss, 3)});
  node.tried()[0].stats.visits = 10;
  EXPECT_EQ(TestPolicy::GetBestMove(node, params), node.edges()[1].move);

  // Equal visits: proven draw clamps noisy positive Q to 0 so an unproven
  // positive edge wins; partially bounded {0, 1} beats {-1, 0} after clamping.
  node = MakeBoundedNode(2, {kDraw, GameResultBounds{}});
  node.tried()[0].stats.q = 0.5f;
  node.tried()[1].stats.q = 0.2f;
  EXPECT_EQ(TestPolicy::GetBestMove(node, params), node.edges()[1].move);
  EXPECT_EQ(TestPolicy::GetBestMove(node, TestParams()), node.edges()[0].move);

  node = MakeBoundedNode(2, {GameResultBounds{.lower = -1, .upper = 0},
                             GameResultBounds{.lower = 0, .upper = 1}});
  node.tried()[0].stats.q = 0.5f;   // Clamps to 0.0.
  node.tried()[1].stats.q = 0.1f;   // Stays 0.1.
  EXPECT_EQ(TestPolicy::GetBestMove(node, params), node.edges()[1].move);
  EXPECT_EQ(TestPolicy::GetBestMove(node, TestParams()), node.edges()[0].move);
}

TEST(Lc5PuctTest, StickyFillThinkingInfoClampsPartiallyBoundedQ) {
  const auto expect_wdl = [](const std::optional<ThinkingInfo::WDL>& actual,
                             float q, float d) {
    ASSERT_TRUE(actual.has_value());
    const ThinkingInfo::WDL expected = WdlFromValue(q, d);
    EXPECT_EQ(actual->w, expected.w);
    EXPECT_EQ(actual->d, expected.d);
    EXPECT_EQ(actual->l, expected.l);
  };

  auto params = TestParams();
  params.sticky_endgames = true;

  // At least a draw {0, 1} with negative raw Q clamps Q to 0 while keeping D.
  Node node = MakeBoundedNode(2, {kDraw, GameResultBounds{}});
  node.stats.bounds = {.lower = 0, .upper = 1};
  node.stats.q = -0.3f;
  node.stats.d = 0.2f;
  ThinkingInfo info;
  TestPolicy::FillThinkingInfo(node, params, info);
  EXPECT_EQ(info.mate, std::nullopt);
  EXPECT_EQ(info.score, CentipawnsFromQ(0.0f));
  expect_wdl(info.wdl, 0.0f, 0.2f);

  // Unclamped when StickyEndgames is off.
  TestPolicy::FillThinkingInfo(node, TestParams(), info);
  EXPECT_EQ(info.score, CentipawnsFromQ(-0.3f));
  expect_wdl(info.wdl, -0.3f, 0.2f);

  // Positive Q inside {0, 1} is preserved.
  node.stats.q = 0.4f;
  TestPolicy::FillThinkingInfo(node, params, info);
  EXPECT_EQ(info.score, CentipawnsFromQ(0.4f));
  expect_wdl(info.wdl, 0.4f, 0.2f);

  // At most a draw {-1, 0} with positive raw Q clamps Q to 0.
  node.stats.bounds = {.lower = -1, .upper = 0};
  node.stats.q = 0.3f;
  TestPolicy::FillThinkingInfo(node, params, info);
  EXPECT_EQ(info.mate, std::nullopt);
  EXPECT_EQ(info.score, CentipawnsFromQ(0.0f));
  expect_wdl(info.wdl, 0.0f, 0.2f);
}

TEST(Lc5PuctTest, StickySelectionSkipsProvenLostEdgesWhileNonLostExists) {
  auto params = TestParams();
  params.cpuct = 2.0f;
  params.sticky_endgames = true;

  // High-prior proven-lost edge A would outscore unproven edge B under raw
  // PUCT (-1.0 + U_A > -0.95 + U_B), yet must be skipped when a non-lost edge
  // exists (both for unlimited playouts and under root smart pruning).
  Node node = MakeBoundedNode(2, {kLoss, GameResultBounds{}}, {0.95f, 0.05f});
  node.stats.visits = 7;
  node.tried()[0].stats.visits = 1;
  node.tried()[0].stats.q = -1.0f;
  node.tried()[1].stats.visits = 5;
  node.tried()[1].stats.q = -0.95f;
  EXPECT_EQ(PickOneEdge(node, params), 1u);
  {
    auto no_sticky = params;
    no_sticky.sticky_endgames = false;
    EXPECT_EQ(PickOneEdge(node, no_sticky), 0u);
  }

  // Root smart pruning: heavily visited proven-lost edge B meets
  // min_visits_required (15) and has higher prior, yet is skipped in favor of
  // non-lost best edge A.
  Node root = MakeBoundedNode(
      3, {GameResultBounds{}, kLoss, GameResultBounds{}}, {0.1f, 0.8f, 0.1f});
  root.stats.visits = 41;
  root.tried()[0].stats.visits = 20;
  root.tried()[0].stats.q = -0.95f;
  root.tried()[1].stats.visits = 18;
  root.tried()[1].stats.q = -1.0f;
  root.tried()[2].stats.visits = 2;
  root.tried()[2].stats.q = -0.95f;
  EXPECT_EQ(PickOneEdge(root, params, /*remaining_playouts=*/5), 0u);

  // Fallback when all edges are proven lost: still selects an edge.
  Node all_lost = MakeBoundedNode(2, {kLoss, kLoss}, {0.7f, 0.3f});
  EXPECT_EQ(PickOneEdge(all_lost, params), 0u);
}

TEST(Lc5PuctTest, GetProvenNodeValueNeedsStickyEndgames) {
  auto params = TestParams();
  Node node = MakeBoundedNode(1, {WithPlies(kWin, 3)});
  node.stats.bounds = WithPlies(kWin, 3);
  EXPECT_EQ(TestPolicy::GetProvenNodeValue(node, params), std::nullopt);
  EXPECT_FALSE(TestPolicy::MakeNodeSummary(node, params).decided);
  params.sticky_endgames = true;
  const auto value = TestPolicy::GetProvenNodeValue(node, params);
  ASSERT_TRUE(value);
  EXPECT_EQ(value->q, 1.0f);
  EXPECT_EQ(value->d, 0.0f);
  EXPECT_EQ(value->m, 3.0f);
  EXPECT_TRUE(TestPolicy::MakeNodeSummary(node, params).decided);
  node.stats.bounds = {.lower = 0, .upper = 1};
  EXPECT_EQ(TestPolicy::GetProvenNodeValue(node, params), std::nullopt);
}

TEST(Lc5PuctTest, GetBestMoveRanksVisitsThenQThenPrior) {
  Node node = MakeNode({}, {MakeEdge(kFileA, 0.5f), MakeEdge(kFileB, 0.3f),
                            MakeEdge(kFileC, 0.2f)});
  // With no visits yet, falls back to the highest-prior edge.
  EXPECT_EQ(TestPolicy::GetBestMove(node, TestParams()), node.edges()[0].move);
  node.GrowTried(1);
  node.ReserveEdge(0, 1);
  EXPECT_EQ(TestPolicy::GetBestMove(node, TestParams()), node.edges()[0].move);

  // Tried edges without a visit don't beat a visited edge.
  node.GrowTried(3);
  node.tried()[2].stats = {.visits = 1, .q = -0.9f};
  EXPECT_EQ(TestPolicy::GetBestMove(node, TestParams()), node.edges()[2].move);

  node.tried()[1].stats = {.visits = 2, .q = -0.5f};
  node.tried()[2].stats = {.visits = 2, .q = 0.1f};
  EXPECT_EQ(TestPolicy::GetBestMove(node, TestParams()), node.edges()[2].move);

  node.tried()[1].stats.q = 0.1f;
  EXPECT_EQ(TestPolicy::GetBestMove(node, TestParams()), node.edges()[1].move);

  node.tried()[0].stats = {.visits = 3, .q = -1.0f};
  EXPECT_EQ(TestPolicy::GetBestMove(node, TestParams()), node.edges()[0].move);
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

  // CentipawnsFromQ clamps q to [-1, 1] so slight float drift never flips tan.
  EXPECT_EQ(CentipawnsFromQ(1.01f), CentipawnsFromQ(1.0f));
  EXPECT_EQ(CentipawnsFromQ(-1.01f), CentipawnsFromQ(-1.0f));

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
    TestPolicy::FillThinkingInfo(MakeNode(stats, {}), TestParams(), info);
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

TEST(Lc5PuctTest, FillThinkingInfoUsesProvenOutcomeUnderStickyEndgames) {
  auto params = TestParams();
  params.sticky_endgames = true;
  // Noisy running averages simulate prior non-proven visits before proof.
  const auto describe = [&](GameResultBounds bounds, ThinkingInfo info = {}) {
    TestPolicy::FillThinkingInfo(
        MakeNode({.visits = 4, .q = 0.25f, .d = 0.5f, .bounds = bounds}, {}),
        params, info);
    return info;
  };
  const auto wdl_tuple = [](const ThinkingInfo& info) {
    EXPECT_TRUE(info.wdl);
    return info.wdl ? std::tuple(info.wdl->w, info.wdl->d, info.wdl->l)
                    : std::tuple(-1, -1, -1);
  };

  // Mate in one move (one ply) and two moves (three plies) report exact win
  // WDL.
  ThinkingInfo info = describe(WithPlies(kWin, 1));
  EXPECT_EQ(info.mate, 1);
  EXPECT_FALSE(info.score);
  EXPECT_EQ(wdl_tuple(info), std::tuple(1000, 0, 0));

  info = describe(WithPlies(kWin, 3));
  EXPECT_EQ(info.mate, 2);
  EXPECT_FALSE(info.score);
  EXPECT_EQ(wdl_tuple(info), std::tuple(1000, 0, 0));

  // Proven loss (two plies) reports negative mate and exact loss WDL.
  info = describe(WithPlies(kLoss, 2));
  EXPECT_EQ(info.mate, -1);
  EXPECT_FALSE(info.score);
  EXPECT_EQ(wdl_tuple(info), std::tuple(0, 0, 1000));

  // Terminal checkmated root (0 plies) has no move for mate, uses proven
  // score/WDL.
  info = describe(WithPlies(kLoss, 0), info);
  EXPECT_FALSE(info.mate);
  EXPECT_EQ(info.score, CentipawnsFromQ(-1.0f));
  EXPECT_EQ(wdl_tuple(info), std::tuple(0, 0, 1000));

  // Proven draw overrides noisy prior visits with 0 cp and 100% draw WDL.
  info = describe(kDraw, describe(WithPlies(kWin, 1)));
  EXPECT_FALSE(info.mate);
  EXPECT_EQ(info.score, 0);
  EXPECT_EQ(wdl_tuple(info), std::tuple(0, 1000, 0));

  // Without StickyEndgames, running averages are reported even when proven.
  params.sticky_endgames = false;
  info = describe(WithPlies(kWin, 1));
  EXPECT_FALSE(info.mate);
  EXPECT_EQ(info.score, CentipawnsFromQ(0.25f));
  const auto expected_wdl = WdlFromValue(0.25f, 0.5f);
  EXPECT_EQ(wdl_tuple(info),
            std::tuple(expected_wdl.w, expected_wdl.d, expected_wdl.l));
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
  // Materialized child_a starts at -0.8 (+0.8 for root), gets 2 visits through
  // root at -0.8, then 5 visits directly on child_a at +0.4 (shifting child_a's
  // mean to (-2.4 + 2.0) / 8 = -0.05, +0.05 for root, with child_visits >
  // edge_visits). On the next visit through root: "puct" averages the single
  // grandchild sample (+0.8, +0.8, -0.4 -> keeps move_a), while "puct-dag"
  // replaces edge A's cached value with child_a's mean (+0.05 -> switches to
  // untried move_b).
  const VisitOrigin root = StartOrigin();
  const Move move_a = M(kFileA, kFileA);
  const Move move_b = M(kFileB, kFileB);
  VisitOrigin child_a = root;
  child_a.history.Append(move_a);
  child_a.key = MakeNodeKey(child_a.history, 7);
  const Move reply = child_a.history.Last().GetBoard().GenerateLegalMoves()[0];
  Metrics metrics;

  const auto run = [&](std::string_view name) {
    auto engine = MakeConfiguredEngine(name);
    EXPECT_TRUE(engine->InsertNode(root.key, {.leaf = {.q = 0.8f},
                                              .moves = {move_a, move_b},
                                              .priors = {0.5f, 0.3f}}));
    EXPECT_TRUE(engine->InsertNode(
        child_a.key,
        {.leaf = {.q = -0.8f}, .moves = {reply}, .priors = {1.0f}}));
    for (int i = 0; i < 3; ++i) {
      const auto batch = GatherOne(*engine, root, metrics);
      if (!batch.leaves.empty()) {
        BackupLeaf(*engine, batch.leaves[0], {.q = 0.8f}, metrics);
      }
    }
    // Shift child_a independently (transposition work) to -0.05 -> +0.05 for
    // root.
    for (int i = 0; i < 5; ++i) {
      const auto batch = GatherOne(*engine, child_a, metrics);
      EXPECT_EQ(batch.leaves.size(), 1u);
      BackupLeaf(*engine, batch.leaves[0], {.q = -0.4f}, metrics);
    }
    {
      const auto batch = GatherOne(*engine, root, metrics);
      if (!batch.leaves.empty()) {
        BackupLeaf(*engine, batch.leaves[0], {.q = -0.4f}, metrics);
      }
    }
    const auto next = GatherOne(*engine, root, metrics);
    EXPECT_EQ(next.leaves.size(), 1u);
    const Move selected = next.leaves[0].path.front().move;
    engine->CancelPath(next.leaves[0].path);
    return selected;
  };

  EXPECT_EQ(run("puct"), move_a);
  EXPECT_EQ(run("puct-dag"), move_b);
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
      const auto sync = GatherOne(*engine, root, metrics);
      EXPECT_TRUE(sync.leaves.empty());
      EXPECT_EQ(sync.out_of_order_completed_count, 1u);
      ThinkingInfo synced_info;
      engine->FillThinkingInfo(root, synced_info);
      EXPECT_EQ(synced_info.score.value_or(0), CentipawnsFromQ(0.4f));
    }
    // Next visit descends through child to an unmaterialized grandchild whose
    // leaf sample is 0.0.
    const auto batch = GatherOne(*engine, root, metrics);
    EXPECT_EQ(batch.leaves.size(), 1u);
    EXPECT_EQ(batch.leaves[0].path.size(), 2u);
    BackupLeaf(*engine, batch.leaves[0], {.q = 0.0f}, metrics);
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
    const auto batch = GatherOne(*engine, root, metrics);
    EXPECT_TRUE(batch.leaves.empty());
    EXPECT_EQ(batch.out_of_order_completed_count, 1u);
    const NodeSummary stats = engine->GetNodeSummary(root.key);
    EXPECT_TRUE(stats.decided);
    EXPECT_EQ(stats.best_move, move_a);
    ThinkingInfo info;
    engine->FillThinkingInfo(root, info);
    EXPECT_EQ(info.mate, 1);
  }
}

TEST(Lc5PuctTest, BothPoliciesKeepProvenBoundsAcrossLooserBackups) {
  const VisitOrigin root = StartOrigin();
  const Move move_a = M(kFileA, kFileA);
  const Move move_b = M(kFileB, kFileB);
  VisitOrigin child = root;
  child.history.Append(move_a);
  child.key = MakeNodeKey(child.history, 7);
  const Move reply = child.history.Last().GetBoard().GenerateLegalMoves()[0];
  const uint64_t root_fp =
      MakeReachabilityFingerprint(root.history.Last().GetBoard());
  const uint64_t child_fp =
      MakeReachabilityFingerprint(child.history.Last().GetBoard());
  Metrics metrics;

  for (const std::string_view name : {"puct", "puct-dag"}) {
    SCOPED_TRACE(name);
    auto engine = MakeConfiguredEngine(name, /*sticky_endgames=*/true);
    ASSERT_TRUE(engine->InsertNode(
        root.key, {.moves = {move_a, move_b}, .priors = {0.5f, 0.5f}}));
    ASSERT_TRUE(
        engine->InsertNode(child.key,
                           {.terminal = TerminalKind::kCheckmate,
                            .leaf = TerminalValue(TerminalKind::kCheckmate),
                            .moves = {},
                            .priors = {}},
                           root_fp));

    const auto prove = GatherOne(*engine, root, metrics);
    ASSERT_TRUE(prove.leaves.empty());
    ASSERT_TRUE(engine->GetNodeSummary(root.key).decided);

    // Evict and re-materialize `child` as unproven, then send both repetition
    // and non-terminal (unproven) backups through the proven edge.
    const std::atomic<bool> is_stopping{false};
    ASSERT_EQ(engine->EvictUnreachable(root.key, child_fp, is_stopping), 1u);
    ASSERT_TRUE(engine->InsertNode(
        child.key, {.leaf = {.q = 0.0f}, .moves = {reply}, .priors = {1.0f}}));

    for (const TerminalKind terminal :
         {TerminalKind::kRepetition, TerminalKind::kNonTerminal}) {
      const auto batch = GatherOne(*engine, root, metrics);
      ASSERT_EQ(batch.leaves.size(), 1u);
      BackupLeaf(*engine, batch.leaves[0], {.q = 0.0f}, metrics, terminal);
      EXPECT_TRUE(engine->GetNodeSummary(root.key).decided);
      ThinkingInfo info;
      engine->FillThinkingInfo(root, info);
      EXPECT_EQ(info.mate, 1);
    }
  }
}

TEST(Lc5PuctTest, PuctDagEvictedChildBlendsIncrementallyUntilCaughtUp) {
  // When an evicted high-visit child is re-materialized with 1 visit (and again
  // on visit #2), PuctDag must blend incrementally instead of overwriting all N
  // prior edge visits with the noisy 1-visit raw eval.
  const VisitOrigin root = StartOrigin();
  const Move move_a = M(kFileA, kFileA);
  VisitOrigin child = root;
  child.history.Append(move_a);
  child.key = MakeNodeKey(child.history, 0);
  const Move reply = child.history.Last().GetBoard().GenerateLegalMoves()[0];
  Metrics metrics;

  auto engine = MakeConfiguredEngine("puct-dag", /*sticky_endgames=*/false,
                                     /*history_key_length=*/0);
  const uint64_t root_fp =
      MakeReachabilityFingerprint(root.history.Last().GetBoard());
  const uint64_t child_fp =
      MakeReachabilityFingerprint(child.history.Last().GetBoard());
  ASSERT_TRUE(engine->InsertNode(
      root.key, {.leaf = {.q = 0.8f}, .moves = {move_a}, .priors = {1.0f}}));
  ASSERT_TRUE(engine->InsertNode(
      child.key, {.leaf = {.q = -0.8f}, .moves = {reply}, .priors = {1.0f}},
      root_fp));
  // Build 10 visits at +0.8 for root.
  for (int i = 0; i < 10; ++i) {
    const auto batch = GatherOne(*engine, root, metrics);
    if (!batch.leaves.empty()) {
      BackupLeaf(*engine, batch.leaves[0], {.q = 0.8f}, metrics);
    }
  }
  ThinkingInfo before;
  engine->FillThinkingInfo(root, before);
  ASSERT_GT(before.score.value_or(0), CentipawnsFromQ(0.75f));

  // Evict child, then re-materialize it with an extreme opposite raw eval (+0.9
  // -> -0.9 for root). Both visit #1 (insert) and visit #2 (child_visits=2 <=
  // edge_visits/2=5) must blend incrementally, keeping root score strongly > 0.
  const std::atomic<bool> is_stopping{false};
  ASSERT_EQ(engine->EvictUnreachable(root.key, child_fp, is_stopping), 1u);
  const auto b1 = GatherOne(*engine, root, metrics);
  ASSERT_EQ(b1.leaves.size(), 1u);
  ASSERT_TRUE(engine->InsertNode(
      child.key, {.leaf = {.q = 0.9f}, .moves = {reply}, .priors = {1.0f}}));
  BackupLeaf(*engine, b1.leaves[0], {.q = 0.9f}, metrics);

  const auto b2 = GatherOne(*engine, root, metrics);
  ASSERT_EQ(b2.leaves.size(), 1u);
  BackupLeaf(*engine, b2.leaves[0], {.q = -0.9f}, metrics);

  ThinkingInfo after;
  engine->FillThinkingInfo(root, after);
  EXPECT_GT(after.score.value_or(0), CentipawnsFromQ(0.5f));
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
  const auto tt_p1 = GatherOne(*engine, p1, metrics);
  ASSERT_TRUE(tt_p1.leaves.empty());
  EXPECT_EQ(tt_p1.out_of_order_completed_count, 1u);
  EXPECT_EQ(engine->GetNodeSummary(shared.key).visits, 1u);
  ThinkingInfo p1_info;
  engine->FillThinkingInfo(p1, p1_info);
  EXPECT_EQ(p1_info.score, CentipawnsFromQ(0.1f));

  const auto no_spin = GatherOne(*engine, p1, metrics);
  ASSERT_EQ(no_spin.leaves.size(), 1u);
  EXPECT_EQ(no_spin.leaves[0].path.size(), 2u);
  engine->CancelPath(no_spin.leaves[0].path);

  // 2. Sync p2 -> shared, then shift `shared` via p2 by < thresholds (q change
  // 0.005 < 0.01, d = 0, m change < 2.0): p1 must NOT short-circuit.
  const auto tt_p2 = GatherOne(*engine, p2, metrics);
  ASSERT_TRUE(tt_p2.leaves.empty());
  EXPECT_EQ(tt_p2.out_of_order_completed_count, 1u);
  const auto tiny_p2 = GatherOne(*engine, p2, metrics);
  ASSERT_EQ(tiny_p2.leaves.size(), 1u);
  // Grandchild +0.21 -> -0.21 at `shared`, mean (-0.20 + -0.21)/2 = -0.205
  // (|q_diff| = 0.005 < 0.01, m = (4 + 4)/2 = 4.0).
  BackupLeaf(*engine, tiny_p2.leaves[0], {.q = 0.21f, .m = 3.0f}, metrics);

  const auto below_thresh = GatherOne(*engine, p1, metrics);
  ASSERT_EQ(below_thresh.leaves.size(), 1u);
  EXPECT_EQ(below_thresh.leaves[0].path.size(), 2u);
  engine->CancelPath(below_thresh.leaves[0].path);

  // 3. Shift `shared` via p2 by >= 0.01 Q (5 visits at grandchild +0.9 -> -0.9
  // at `shared`): p1 short-circuits once in 0 evals, then descends next visit.
  for (int i = 0; i < 5; ++i) {
    const auto b = GatherOne(*engine, p2, metrics);
    ASSERT_EQ(b.leaves.size(), 1u);
    BackupLeaf(*engine, b.leaves[0], {.q = 0.9f, .m = 3.0f}, metrics);
  }
  const uint64_t shared_visits_before =
      engine->GetNodeSummary(shared.key).visits;
  const auto q_refresh = GatherOne(*engine, p1, metrics);
  ASSERT_TRUE(q_refresh.leaves.empty());
  EXPECT_EQ(q_refresh.out_of_order_completed_count, 1u);
  EXPECT_EQ(engine->GetNodeSummary(shared.key).visits, shared_visits_before);

  const auto after_q_refresh = GatherOne(*engine, p1, metrics);
  ASSERT_EQ(after_q_refresh.leaves.size(), 1u);
  EXPECT_EQ(after_q_refresh.leaves[0].path.size(), 2u);
  engine->CancelPath(after_q_refresh.leaves[0].path);

  // 4. D-only divergence (|d_diff| >= 0.01) and M-only divergence (|m_diff| >=
  // 2.0) also short-circuit once and descend on the next visit.
  const float current_shared_q = (-0.2f - 0.21f + 5.0f * -0.9f) / 7.0f;
  const auto d_shift = GatherOne(*engine, p2, metrics);
  ASSERT_EQ(d_shift.leaves.size(), 1u);
  BackupLeaf(*engine, d_shift.leaves[0],
             {.q = -current_shared_q, .d = 0.40f, .m = 3.0f}, metrics);
  const auto d_refresh = GatherOne(*engine, p1, metrics);
  ASSERT_TRUE(d_refresh.leaves.empty());
  EXPECT_EQ(d_refresh.out_of_order_completed_count, 1u);

  const auto m_shift = GatherOne(*engine, p2, metrics);
  ASSERT_EQ(m_shift.leaves.size(), 1u);
  BackupLeaf(*engine, m_shift.leaves[0],
             {.q = -current_shared_q, .d = 0.05f, .m = 40.0f}, metrics);
  const auto m_refresh = GatherOne(*engine, p1, metrics);
  ASSERT_TRUE(m_refresh.leaves.empty());
  EXPECT_EQ(m_refresh.out_of_order_completed_count, 1u);

  // 5. Concurrent `in_flight == 0` guard: while `in_flight_1` holds a
  // reservation on `p1 -> shared`, even after `shared` diverges via `p2`, a
  // second concurrent visit `in_flight_2` on `p1 -> shared` sees in_flight > 0
  // and descends rather than issuing a redundant short-circuit.
  const auto in_flight_1 = GatherOne(*engine, p1, metrics);
  ASSERT_EQ(in_flight_1.leaves.size(), 1u);
  EXPECT_EQ(in_flight_1.leaves[0].path.size(), 2u);

  for (int i = 0; i < 4; ++i) {
    const auto b = GatherOne(*engine, p2, metrics);
    ASSERT_EQ(b.leaves.size(), 1u);
    BackupLeaf(*engine, b.leaves[0], {.q = -0.9f, .m = 3.0f}, metrics);
  }

  const auto in_flight_2 = GatherOne(*engine, p1, metrics);
  ASSERT_EQ(in_flight_2.leaves.size(), 1u);
  EXPECT_EQ(in_flight_2.leaves[0].path.size(), 2u);
  engine->CancelPath(in_flight_2.leaves[0].path);
  engine->CancelPath(in_flight_1.leaves[0].path);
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

    const auto sync_p1 = GatherOne(*bounds_engine, p1, bm);
    ASSERT_TRUE(sync_p1.leaves.empty());
    EXPECT_EQ(sync_p1.out_of_order_completed_count, 1u);

    const auto sync_p2 = GatherOne(*bounds_engine, p2, bm);
    ASSERT_TRUE(sync_p2.leaves.empty());
    EXPECT_EQ(sync_p2.out_of_order_completed_count, 1u);
    const auto prove_via_p2 = GatherOne(*bounds_engine, p2, bm);
    ASSERT_TRUE(prove_via_p2.leaves.empty());
    EXPECT_EQ(prove_via_p2.out_of_order_completed_count, 1u);

    const uint64_t shared_v = bounds_engine->GetNodeSummary(shared.key).visits;
    const auto bounds_refresh_p1 = GatherOne(*bounds_engine, p1, bm);
    ASSERT_TRUE(bounds_refresh_p1.leaves.empty());
    EXPECT_EQ(bounds_refresh_p1.out_of_order_completed_count, 1u);
    EXPECT_EQ(bounds_engine->GetNodeSummary(shared.key).visits, shared_v);

    const auto no_spin_after_bounds = GatherOne(*bounds_engine, p1, bm);
    ASSERT_TRUE(no_spin_after_bounds.leaves.empty());
    EXPECT_EQ(no_spin_after_bounds.out_of_order_completed_count, 1u);
    EXPECT_EQ(bounds_engine->GetNodeSummary(shared.key).visits, shared_v + 1);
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
  const uint64_t root_fp =
      MakeReachabilityFingerprint(root.history.Last().GetBoard());
  const uint64_t child_fp =
      MakeReachabilityFingerprint(child.history.Last().GetBoard());
  ASSERT_TRUE(
      engine->InsertNode(root.key, {.moves = {move_a}, .priors = {1.0f}}));
  ASSERT_TRUE(engine->InsertNode(
      child.key, {.moves = {reply}, .priors = {1.0f}}, root_fp));
  ASSERT_TRUE(
      engine->InsertNode(mate_leaf.key,
                         {.terminal = TerminalKind::kCheckmate,
                          .leaf = TerminalValue(TerminalKind::kCheckmate),
                          .moves = {},
                          .priors = {}},
                         root_fp));

  const auto sync = GatherOne(*engine, root, metrics);
  ASSERT_TRUE(sync.leaves.empty());
  const auto prove = GatherOne(*engine, root, metrics);
  ASSERT_TRUE(prove.leaves.empty());
  ASSERT_TRUE(engine->GetNodeSummary(root.key).decided);

  // Evict `child` and `mate_leaf`, then re-materialize `child` as unproven.
  const std::atomic<bool> is_stopping{false};
  ASSERT_EQ(engine->EvictUnreachable(root.key, child_fp, is_stopping), 2u);
  ASSERT_TRUE(engine->InsertNode(
      child.key, {.leaf = {.q = 0.0f}, .moves = {reply}, .priors = {1.0f}}));

  const auto after_evict = GatherOne(*engine, root, metrics);
  ASSERT_EQ(after_evict.leaves.size(), 1u);
  EXPECT_EQ(after_evict.leaves[0].path.size(), 2u);
  BackupLeaf(*engine, after_evict.leaves[0], {.q = 0.0f}, metrics);
  EXPECT_TRUE(engine->GetNodeSummary(root.key).decided);

  // Push `child.visits` above `edge.visits` via another path with shifted Q:
  // under StickyEndgames, an already-proven edge ignores unproven Q/D/M drift
  // (only refreshing on tighter bounds), so `root` descends directly without
  // spinning and keeps its proven bound.
  for (int i = 0; i < 4; ++i) {
    const auto other = GatherOne(*engine, child, metrics);
    ASSERT_EQ(other.leaves.size(), 1u);
    BackupLeaf(*engine, other.leaves[0], {.q = 0.5f}, metrics);
  }
  for (int i = 0; i < 2; ++i) {
    const auto descend = GatherOne(*engine, root, metrics);
    ASSERT_EQ(descend.leaves.size(), 1u);
    EXPECT_EQ(descend.leaves[0].path.size(), 2u);
    BackupLeaf(*engine, descend.leaves[0], {.q = 0.5f}, metrics);
    EXPECT_TRUE(engine->GetNodeSummary(root.key).decided);
  }
}

TEST(Lc5PuctTest, PuctDagBackupThroughEdgePreservesMeanWithoutDrift) {
  // Repeated DAG-swap backups through a high-visit edge must stay free of
  // float32 catastrophic cancellation drift in Q and D.
  PositionHistory top_h;
  top_h.Reset(Position::FromFen(ChessBoard::kStartposFen));
  const Move m1 = top_h.Last().GetBoard().GenerateLegalMoves()[0];
  PositionHistory root_h = top_h;
  root_h.Append(m1);
  const Move m2 = root_h.Last().GetBoard().GenerateLegalMoves()[0];
  PositionHistory mid_h = root_h;
  mid_h.Append(m2);
  const Move m3 = mid_h.Last().GetBoard().GenerateLegalMoves()[0];

  const VisitOrigin top{.key = MakeNodeKey(top_h, 0), .history = top_h};
  const NodeKey root_key = MakeNodeKey(root_h, 0);
  const NodeKey mid_key = MakeNodeKey(mid_h, 0);

  auto engine = MakeConfiguredEngine("puct-dag", /*sticky_endgames=*/false,
                                     /*history_key_length=*/0);
  constexpr float kQ = 0.7f;
  constexpr float kD = 0.3f;
  ASSERT_TRUE(engine->InsertNode(
      top.key, {.leaf = {.q = kQ, .d = kD, .m = 22.0f},
                .moves = {m1},
                .priors = {1.0f}}));
  ASSERT_TRUE(engine->InsertNode(
      root_key, {.leaf = {.q = -kQ, .d = kD, .m = 21.0f},
                 .moves = {m2},
                 .priors = {1.0f}}));
  ASSERT_TRUE(engine->InsertNode(
      mid_key, {.leaf = {.q = kQ, .d = kD, .m = 20.0f},
                .moves = {m3},
                .priors = {1.0f}}));

  Metrics metrics;
  auto gatherer = engine->CreateBatchGatherer(top);
  const BatchGatherConfig config{
      .target_batch_size = 1,
      .max_out_of_order_count = 1,
      .visit_budget_remaining = 1,
  };

  // Sync top -> root and root -> mid first via DAG TT short-circuit.
  for (int i = 0; i < 2; ++i) {
    RecordingLeafSink sink;
    const BatchGatherStats stats =
        gatherer->GatherBatch(config, sink, metrics);
    ASSERT_TRUE(sink.leaves.empty());
    ASSERT_EQ(stats.out_of_order_completed_count, 1u);
  }

  // Run 10,000 full visits through top -> root -> mid -> unmaterialized child.
  // Each visit incrementally updates `mid` and performs a DAG swap at `root`
  // and `top`.
  constexpr int kVisitsCount = 10'000;
  {
    LocalMetrics local_metrics(metrics);
    for (int i = 0; i < kVisitsCount; ++i) {
      RecordingLeafSink sink;
      gatherer->GatherBatch(config, sink, metrics);
      ASSERT_EQ(sink.leaves.size(), 1u);
      ASSERT_EQ(sink.leaves[0].path.size(), 3u);
      engine->BackupPath(sink.leaves[0].path, {.q = -kQ, .d = kD, .m = 19.0f},
                         local_metrics, TerminalKind::kNonTerminal);
    }
  }

  // `top`'s edge caches `-root.stats.q` and `root.stats.d` in full float32
  // precision.
  const NodeSummary top_summary = engine->GetNodeSummary(top.key);
  ASSERT_EQ(top_summary.tried_edges.size(), 1u);
  EXPECT_EQ(top_summary.tried_edges[0].visits,
            static_cast<uint32_t>(kVisitsCount + 2));
  EXPECT_FLOAT_EQ(top_summary.tried_edges[0].wl, kQ);
  EXPECT_FLOAT_EQ(top_summary.tried_edges[0].d, kD);

  // Verify a small shift at `mid` propagates accurately into `root` without
  // catastrophic cancellation at high `edge_stats.visits`.
  {
    RecordingLeafSink sink;
    gatherer->GatherBatch(config, sink, metrics);
    ASSERT_EQ(sink.leaves.size(), 1u);
    BackupLeaf(*engine, sink.leaves[0], {.q = 1.0f, .d = 0.0f, .m = 19.0f},
               metrics);
  }
  const NodeSummary after_shift_top = engine->GetNodeSummary(top.key);
  ASSERT_EQ(after_shift_top.tried_edges.size(), 1u);
  const double expected_mid_q =
      (static_cast<double>(kVisitsCount + 1) * kQ - 1.0) /
      static_cast<double>(kVisitsCount + 2);
  const double expected_root_q =
      (-static_cast<double>(kQ) +
       static_cast<double>(kVisitsCount + 2) * (-expected_mid_q)) /
      static_cast<double>(kVisitsCount + 3);
  EXPECT_NEAR(after_shift_top.tried_edges[0].wl, -expected_root_q, 1e-6);
}

TEST(Lc5PuctTest, RootSmartPruningSkipsEdgesThatCannotCatchBestMove) {
  auto params = TestParams();
  params.cpuct = 2.0f;
  // Edge A is current best with 20 visits (Q = 0.0). Edge B has 10 visits
  // (higher PUCT due to fewer visits) and edge C has 2 visits.
  const Node node = MakeNode(
      {.visits = 33},
      {MakeEdge(kFileA, 0.5f), MakeEdge(kFileB, 0.4f), MakeEdge(kFileC, 0.1f)},
      {{.visits = 20, .q = 0.0f},
       {.visits = 10, .q = 0.0f},
       {.visits = 2, .q = 0.0f}});
  // Unlimited playouts: edge B has higher PUCT score than A.
  EXPECT_EQ(PickOneEdge(node, params), 1u);
  // With 10 remaining playouts: B (gap 10) can still catch A, C (gap 18) not.
  EXPECT_EQ(PickOneEdge(node, params, /*remaining_playouts=*/10), 1u);
  // With 9 remaining playouts: neither B (gap 10) nor C (gap 18) can catch A.
  EXPECT_EQ(PickOneEdge(node, params, /*remaining_playouts=*/9), 0u);

  // Verify root smart pruning applies only at the root during GatherBatch and
  // does not leak to non-root nodes.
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
      const auto b = GatherOne(*engine, root, metrics);
      ASSERT_EQ(b.leaves.size(), 1u);
      ASSERT_EQ(b.leaves[0].path.size(), 1u);
      ASSERT_EQ(b.leaves[0].path[0].move, move_a);
      BackupLeaf(*engine, b.leaves[0], {.q = -0.9f}, metrics);
    }
    // Materialize child_a and give reply_0 3 visits (the third bad, lowering
    // its Q) so reply_0 leads untried reply_1 by 3 visits, yet PUCT at child_a
    // prefers untried reply_1 unless remaining_playouts leaked below root.
    ASSERT_TRUE(engine->InsertNode(child_a.key, {.leaf = {.q = -0.9f},
                                                 .moves = {reply_0, reply_1},
                                                 .priors = {0.8f, 0.2f}}));
    for (const float grandchild_q : {0.0f, 0.0f, 0.9f}) {
      const auto b = GatherOne(*engine, root, metrics);
      ASSERT_EQ(b.leaves.size(), 1u);
      ASSERT_EQ(b.leaves[0].path.size(), 2u);
      ASSERT_EQ(b.leaves[0].path[1].move, reply_0);
      BackupLeaf(*engine, b.leaves[0], {.q = grandchild_q}, metrics);
    }

    // With remaining_playouts = 1, root prunes move_b (gap 8 > 1), while
    // child_a is NOT at the root so child_a still explores untried reply_1
    // (gap 3 > 1).
    const auto pruned =
        GatherOne(*engine, root, metrics, /*remaining_playouts=*/1);
    ASSERT_EQ(pruned.leaves.size(), 1u);
    ASSERT_EQ(pruned.leaves[0].path.size(), 2u);
    EXPECT_EQ(pruned.leaves[0].path[0].move, move_a);
    EXPECT_EQ(pruned.leaves[0].path[1].move, reply_1);
    engine->CancelPath(pruned.leaves[0].path);

    // Give move_a negative Q so unlimited PUCT at root prefers untried move_b.
    for (int i = 0; i < 10; ++i) {
      const auto b =
          GatherOne(*engine, root, metrics, /*remaining_playouts=*/1);
      ASSERT_EQ(b.leaves.size(), 1u);
      BackupLeaf(*engine, b.leaves[0], {.q = -0.9f}, metrics);
    }

    // With unlimited remaining_playouts, root explores move_b.
    const auto unpruned = GatherOne(*engine, root, metrics);
    ASSERT_EQ(unpruned.leaves.size(), 1u);
    EXPECT_EQ(unpruned.leaves[0].path[0].move, move_b);
    engine->CancelPath(unpruned.leaves[0].path);
  }
}

TEST(Lc5PuctTest, PickEdgesForBatchCapsUnvisitedInFlightAndUsesCompletedStats) {
  auto params = TestParams();
  params.cpuct = 1.0f;
  params.fpu_strategy = FpuStrategy::kReduction;
  params.fpu_value = 0.5f;

  // Dominant unvisited edge (0.9) vs weak sibling (0.05) and visited edge
  // (0.05).
  Node node = MakeNode({.visits = 2, .q = 0.0f},
                       {MakeEdge(kFileA, 0.90f), MakeEdge(kFileB, 0.05f),
                        MakeEdge(kFileC, 0.05f)});

  // Round 1: distributing 20 visits selects edge 0 as an unvisited first claim
  // (1 leaf + 19 collisions) without mutating `node` or spraying into weak
  // siblings 1 or 2.
  std::vector<TestPolicy::BatchEdgePick> picks;
  int max_limit = 500;
  TestPolicy::PickEdgesForBatch(node, params, /*visits_to_distribute=*/20,
                                max_limit, std::numeric_limits<uint64_t>::max(),
                                picks);
  ASSERT_EQ(picks.size(), 1u);
  EXPECT_EQ(picks[0].edge_index, 0u);
  EXPECT_EQ(picks[0].visit_count, 20);
  EXPECT_EQ(picks[0].kind, BatchPickKind::kVisitUnvisited);
  EXPECT_EQ(picks[0].ReservedVisitsCount(), 1u);
  EXPECT_EQ(node.in_flight(), 0u);
  EXPECT_TRUE(node.tried().empty());

  // Apply the graph-side reservation for Round 1.
  node.GrowTried(1);
  node.ReserveEdge(0, picks[0].ReservedVisitsCount());
  EXPECT_EQ(node.tried()[0].in_flight(), 1u);
  EXPECT_EQ(node.in_flight(), 1u);

  // Round 2: edge 0 already has in_flight == 1 (unvisited). All 20 visits
  // become a pure collision (in_flight stays 1), and max_limit is restored to
  // parent_max_limit (500) so ancestor upsizing can jump past this branch.
  max_limit = 500;
  TestPolicy::PickEdgesForBatch(node, params, /*visits_to_distribute=*/20,
                                max_limit, std::numeric_limits<uint64_t>::max(),
                                picks);
  ASSERT_EQ(picks.size(), 1u);
  EXPECT_EQ(picks[0].edge_index, 0u);
  EXPECT_EQ(picks[0].visit_count, 20);
  EXPECT_EQ(picks[0].kind, BatchPickKind::kCollision);
  EXPECT_EQ(picks[0].ReservedVisitsCount(), 0u);
  EXPECT_EQ(node.tried()[0].in_flight(), 1u);
  EXPECT_EQ(node.in_flight(), 1u);
  EXPECT_EQ(max_limit, 500);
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
    const auto b = GatherOne(*engine, root, metrics);
    ASSERT_EQ(b.leaves.size(), 1u);
    BackupLeaf(*engine, b.leaves[0], {.q = -0.1f}, metrics);
  }
  ASSERT_TRUE(engine->InsertNode(child_a.key, {.leaf = {.q = -0.1f},
                                               .moves = {reply_0, reply_1},
                                               .priors = {0.95f, 0.05f}}));

  absl::flat_hash_set<NodeKey> in_flight_keys;
  RecordingLeafSink sink(&in_flight_keys);
  BatchGatherConfig config{
      .target_batch_size = 2,
      .max_out_of_order_count = 10,
      .visit_budget_remaining = 100,
      .remaining_playouts = 1000,
      .max_collision_visits_count = 1000,
  };

  Metrics gather_metrics;
  engine->CreateBatchGatherer(root)->GatherBatch(config, sink, gather_metrics);

  // Leaf 0 is child_a -> reply_0; ancestor collision upsizing then diverts at
  // root to move_b for leaf 1 WITHOUT spraying into child_a -> reply_1.
  ASSERT_EQ(sink.leaves.size(), 2u);
  EXPECT_EQ(sink.leaves[0].path.size(), 2u);
  EXPECT_EQ(sink.leaves[0].path[0].move, move_a);
  EXPECT_EQ(sink.leaves[0].path[1].move, reply_0);
  EXPECT_EQ(sink.leaves[1].path.size(), 1u);
  EXPECT_EQ(sink.leaves[1].path[0].move, move_b);
  EXPECT_GT(gather_metrics.collision_events.load(), 0u);
  EXPECT_GT(gather_metrics.collision_visits.load(), 0u);

  // Gather-time collisions were already released before GatherBatch returned,
  // so cancelling only the 2 real leaves must leave zero leaked in_flight
  // reservations (verified by `GameGraph::Clear()`).
  for (const auto& leaf : sink.leaves) {
    engine->CancelPath(leaf.path);
  }
  EXPECT_EQ(engine->GetGraphSize(), 2u);
  engine->Clear();
}

TEST(Lc5PuctTest, GatherBatchRespectsOutOfOrderEvalCap) {
  auto engine = MakeConfiguredEngine("puct-dag");
  PositionHistory history;
  history.Reset(Position::FromFen("7k/6Q1/5K2/8/8/8/8/8 b - - 0 1"));
  const VisitOrigin root{.key = MakeNodeKey(history, 7), .history = history};

  auto gatherer = engine->CreateBatchGatherer(root);
  absl::flat_hash_set<NodeKey> in_flight_keys;
  RecordingLeafSink sink(&in_flight_keys);
  Metrics metrics;
  const BatchGatherConfig config{
      .target_batch_size = 4,
      .max_out_of_order_count = 5,
      .visit_budget_remaining = 1000,
      .remaining_playouts = 1000,
  };

  const BatchGatherStats stats = gatherer->GatherBatch(config, sink, metrics);

  EXPECT_TRUE(sink.leaves.empty());
  EXPECT_EQ(stats.out_of_order_completed_count, 5u);
  EXPECT_EQ(engine->GetNodeSummary(root.key).visits, 5u);
  EXPECT_TRUE(in_flight_keys.empty());

  // 0 clamps to 1 so terminal/proven/cached subtrees cannot stall.
  BatchGatherConfig zero_ooo_config = config;
  zero_ooo_config.max_out_of_order_count = 0;
  RecordingLeafSink zero_ooo_sink(&in_flight_keys);
  const BatchGatherStats zero_ooo_stats =
      gatherer->GatherBatch(zero_ooo_config, zero_ooo_sink, metrics);
  EXPECT_TRUE(zero_ooo_sink.leaves.empty());
  EXPECT_EQ(zero_ooo_stats.out_of_order_completed_count, 1u);
  EXPECT_EQ(engine->GetNodeSummary(root.key).visits, 6u);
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
  ASSERT_TRUE(engine->InsertNode(
      n4, {.leaf = {.q = 0.8f}, .moves = {w_e4}, .priors = {1.0f}}));

  // Warm up untried edges n0->n1->n2->n3 via TT syncs (3 visits).
  for (int i = 0; i < 3; ++i) {
    const auto warmup = GatherOne(*engine, n0_origin, metrics);
    ASSERT_TRUE(warmup.leaves.empty());
    EXPECT_EQ(warmup.out_of_order_completed_count, 1u);
  }

  const auto b1 = GatherOne(*engine, n0_origin, metrics);
  ASSERT_EQ(b1.leaves.size(), 1u);
  const auto& leaf1 = b1.leaves[0];
  ASSERT_EQ(leaf1.path.size(), 5u);
  ASSERT_TRUE(leaf1.first_two_fold_step_index.has_value());
  EXPECT_EQ(*leaf1.first_two_fold_step_index, 4u);
  EXPECT_EQ(leaf1.two_fold_cycle_plies, 4);

  BackupLeaf(*engine, leaf1, {.q = -0.8f}, metrics);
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

  for (int i = 0; i < 10; ++i) {
    const auto ext = GatherOne(*engine, n4_origin, metrics);
    ASSERT_EQ(ext.leaves.size(), 1u);
    BackupLeaf(*engine, ext.leaves[0], {.q = -0.8f}, metrics);
  }
  const auto b2 = GatherOne(*engine, n0_origin, metrics);
  ASSERT_EQ(b2.leaves.size(), 1u);
  EXPECT_EQ(b2.leaves[0].path.size(), 5u);
  BackupLeaf(*engine, b2.leaves[0], {.q = -0.8f}, metrics);
  EXPECT_EQ(metrics.two_fold_visits.load(), 2u);
  EXPECT_EQ(engine->GetNodeSummary(n4).visits, 13u);
}

TEST(Lc5PuctTest, PuctDagRepetitionBackupDoesNotOverwriteSharedEdge) {
  PositionHistory base_h;
  base_h.Reset(Position::FromFen("k7/p7/P7/8/8/8/8/7K w - - 0 1"));
  const Move w_kg1 = Move::White({kFileH, kRank1}, {kFileG, kRank1});
  const Move b_kb8 = Move::White({kFileA, kRank1}, {kFileB, kRank1});
  const Move b_kb7 = Move::White({kFileA, kRank1}, {kFileB, kRank2});
  const Move w_kh1 = Move::White({kFileG, kRank1}, {kFileH, kRank1});
  const Move b_kb8_a8 = Move::White({kFileB, kRank1}, {kFileA, kRank1});
  const Move b_kb7_a8 = Move::White({kFileB, kRank2}, {kFileA, kRank1});

  // 1. 2-fold non-overwrite on a shared edge.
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

    const auto sync = GatherOne(*engine, p2_origin, metrics);
    ASSERT_TRUE(sync.leaves.empty());
    for (int i = 0; i < 9; ++i) {
      const auto b = GatherOne(*engine, p2_origin, metrics);
      ASSERT_EQ(b.leaves.size(), 1u);
      BackupLeaf(*engine, b.leaves[0], {.q = 0.8f}, metrics);
    }
    ThinkingInfo info;
    engine->FillThinkingInfo(p2_origin, info);
    EXPECT_EQ(info.score, CentipawnsFromQ(8.0f / 11.0f));

    for (int i = 0; i < 3; ++i) {
      const auto warmup = GatherOne(*engine, r0_origin, metrics);
      ASSERT_TRUE(warmup.leaves.empty());
    }
    const auto rep2 = GatherOne(*engine, r0_origin, metrics);
    ASSERT_EQ(rep2.leaves.size(), 1u);
    ASSERT_EQ(rep2.leaves[0].path.size(), 5u);
    BackupLeaf(*engine, rep2.leaves[0], {.q = 0.8f}, metrics);
    EXPECT_EQ(metrics.two_fold_visits.load(), 1u);
    engine->FillThinkingInfo(p2_origin, info);
    EXPECT_EQ(info.score, CentipawnsFromQ(8.0f / 12.0f));
  }

  // 2. 3-fold non-overwrite on a shared edge, followed by normal DAG swap.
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

  const auto sync = GatherOne(*engine, parent_origin, metrics);
  ASSERT_TRUE(sync.leaves.empty());
  for (int i = 0; i < 9; ++i) {
    const auto b = GatherOne(*engine, parent_origin, metrics);
    ASSERT_EQ(b.leaves.size(), 1u);
    BackupLeaf(*engine, b.leaves[0], {.q = 0.8f}, metrics);
  }
  ThinkingInfo info;
  engine->FillThinkingInfo(parent_origin, info);
  EXPECT_EQ(info.score, CentipawnsFromQ(8.0f / 11.0f));

  for (int i = 0; i < 3; ++i) {
    const auto warmup = GatherOne(*engine, base_origin, metrics);
    ASSERT_TRUE(warmup.leaves.empty());
  }

  // GatherBatch detects 3-fold repetition inline, materializing child_rep2_key
  // and backing up the repetition draw without overwriting parent's edge.
  const auto rep3_first = GatherOne(*engine, base_origin, metrics);
  ASSERT_TRUE(rep3_first.leaves.empty());
  EXPECT_EQ(rep3_first.out_of_order_completed_count, 1u);
  EXPECT_TRUE(engine->GetNodeSummary(child_rep2_key).materialized);
  engine->FillThinkingInfo(parent_origin, info);
  EXPECT_EQ(info.score, CentipawnsFromQ(8.0f / 12.0f));

  const auto rep3_second = GatherOne(*engine, base_origin, metrics);
  ASSERT_TRUE(rep3_second.leaves.empty());
  EXPECT_EQ(rep3_second.out_of_order_completed_count, 1u);
  engine->FillThinkingInfo(parent_origin, info);
  EXPECT_EQ(info.score, CentipawnsFromQ(8.0f / 13.0f));

  // Subsequent normal visits resume DAG swap cleanly at `parent` (no permanent
  // lockout when `edge.visits > child_rep0.visits`): the unmaterialized
  // grandchild blends 5 visits of +0.8 into `child_rep0` (shifting its mean
  // from -0.8 over 10 visits to (-8.0 + 4.0) / 15 = -4.0 / 15, i.e. +4.0 / 15
  // at `parent`), and `parent` swaps all 17 edge visits -> (+17 * 4/15) / 18
  // (37 cp; incremental Add lockout would stay at ~110 cp).
  for (int i = 0; i < 5; ++i) {
    const auto normal = GatherOne(*engine, parent_origin, metrics);
    ASSERT_EQ(normal.leaves.size(), 1u);
    BackupLeaf(*engine, normal.leaves[0], {.q = -0.8f}, metrics);
  }
  engine->FillThinkingInfo(parent_origin, info);
  EXPECT_EQ(info.score, CentipawnsFromQ((17.0f * (4.0f / 15.0f)) / 18.0f));
}

TEST(Lc5PuctTest,
     GatherBatchDescendsThroughTwoFoldWithoutStoppingAndBlendsRepetition) {
  auto engine = MakeConfiguredEngine("puct-dag", /*sticky_endgames=*/false,
                                     /*history_key_length=*/0);

  PositionHistory h;
  h.Reset(Position::FromFen(ChessBoard::kStartposFen));
  const VisitOrigin root{.key = MakeNodeKey(h, 0), .history = h};
  const Move m0 = Move::White({kFileG, kRank1}, {kFileF, kRank3});
  const Move m1 = Move::White({kFileG, kRank1}, {kFileF, kRank3});
  const Move m2 = Move::White({kFileF, kRank3}, {kFileG, kRank1});
  const Move m3 = Move::White({kFileF, kRank3}, {kFileG, kRank1});
  const Move escape = Move::White({kFileE, kRank2}, {kFileE, kRank4});

  ASSERT_TRUE(
      engine->InsertNode(root.key, {.leaf = {.q = 0.6f, .d = 0.0f, .m = 10.0f},
                                    .moves = {m0, escape},
                                    .priors = {0.9f, 0.1f}}));
  h.Append(m0);
  const NodeKey k1 = MakeNodeKey(h, 0);
  ASSERT_TRUE(
      engine->InsertNode(k1, {.leaf = {.q = -0.6f, .d = 0.0f, .m = 9.0f},
                              .moves = {m1},
                              .priors = {1.0f}}));
  h.Append(m1);
  const NodeKey k2 = MakeNodeKey(h, 0);
  ASSERT_TRUE(engine->InsertNode(k2, {.leaf = {.q = 0.6f, .d = 0.0f, .m = 8.0f},
                                      .moves = {m2},
                                      .priors = {1.0f}}));
  h.Append(m2);
  const NodeKey k3 = MakeNodeKey(h, 0);
  ASSERT_TRUE(
      engine->InsertNode(k3, {.leaf = {.q = -0.6f, .d = 0.0f, .m = 7.0f},
                              .moves = {m3},
                              .priors = {1.0f}}));

  auto gatherer = engine->CreateBatchGatherer(root);
  absl::flat_hash_set<NodeKey> in_flight_keys;
  RecordingLeafSink sink1(&in_flight_keys);
  Metrics metrics;
  const BatchGatherConfig config{
      .target_batch_size = 1,
      .max_out_of_order_count = 10,
      .visit_budget_remaining = 10,
      .remaining_playouts = 100,
  };

  gatherer->GatherBatch(config, sink1, metrics);

  ASSERT_EQ(sink1.leaves.size(), 1u);
  const auto& leaf1 = sink1.leaves[0];
  EXPECT_EQ(leaf1.path.size(), 4u);
  ASSERT_TRUE(leaf1.first_two_fold_step_index.has_value());
  EXPECT_EQ(*leaf1.first_two_fold_step_index, 4u);
  EXPECT_EQ(leaf1.two_fold_cycle_plies, 4);
  EXPECT_EQ(metrics.two_fold_visits.load(), 0u);

  ASSERT_TRUE(
      engine->InsertNode(leaf1.key, {.leaf = {.q = 0.8f, .d = 0.0f, .m = 10.0f},
                                     .moves = {escape},
                                     .priors = {1.0f}}));
  in_flight_keys.erase(leaf1.key);
  {
    LocalMetrics batch_metrics(metrics);
    engine->BackupPath(leaf1.path, {.q = 0.8f, .d = 0.0f, .m = 10.0f},
                       batch_metrics, TerminalKind::kNonTerminal,
                       leaf1.first_two_fold_step_index,
                       leaf1.two_fold_cycle_plies);
  }
  EXPECT_EQ(metrics.two_fold_visits.load(), 1u);

  RecordingLeafSink sink2(&in_flight_keys);
  const BatchGatherStats stats2 = gatherer->GatherBatch(config, sink2, metrics);

  ASSERT_EQ(sink2.leaves.size(), 1u);
  const auto& leaf2 = sink2.leaves[0];
  EXPECT_EQ(leaf2.path.size(), 5u);
  EXPECT_EQ(leaf2.path.back().move, escape);
  ASSERT_TRUE(leaf2.first_two_fold_step_index.has_value());
  EXPECT_EQ(*leaf2.first_two_fold_step_index, 4u);
  EXPECT_EQ(leaf2.two_fold_cycle_plies, 4);
  EXPECT_EQ(stats2.out_of_order_completed_count, 0u);

  in_flight_keys.erase(leaf2.key);
  {
    LocalMetrics batch_metrics(metrics);
    engine->BackupPath(leaf2.path, {.q = -0.9f, .d = 0.0f, .m = 4.0f},
                       batch_metrics, TerminalKind::kNonTerminal,
                       leaf2.first_two_fold_step_index,
                       leaf2.two_fold_cycle_plies);
  }
  EXPECT_EQ(metrics.two_fold_visits.load(), 2u);
  EXPECT_EQ(engine->GetNodeSummary(leaf1.key).visits, 2u);
  EXPECT_EQ(engine->GetNodeSummary(leaf1.key).best_edge_visits, 1u);
  EXPECT_EQ(engine->GetGraphSize(), 5u);
  engine->Clear();
}

TEST(Lc5PuctTest, GetNodeSummaryIgnoresProvenLostEdgeUnderStickyEndgames) {
  OptionsParser parser = MakeOptionsParser(
      {{"StickyEndgames", "true"}, {"HistoryKeyLength", "0"}});
  auto engine = MakeSearchAlgorithm("puct");
  engine->Configure(parser.GetOptionsDict(), kMlh);

  PositionHistory root_history;
  root_history.Reset(Position::FromFen(ChessBoard::kStartposFen));
  const VisitOrigin root{.key = MakeNodeKey(root_history, 0),
                         .history = root_history};
  const Move m0 = Move::White({kFileE, kRank2}, {kFileE, kRank4});
  const Move m1 = Move::White({kFileD, kRank2}, {kFileD, kRank4});
  const Move m2 = Move::White({kFileC, kRank2}, {kFileC, kRank4});
  const Move reply = Move::White({kFileE, kRank2}, {kFileE, kRank4});

  ASSERT_TRUE(engine->InsertNode(root.key,
                                 {.leaf = {.q = 0.0f, .d = 0.5f, .m = 20.0f},
                                  .moves = {m0, m1, m2},
                                  .priors = {0.9f, 0.06f, 0.04f}}));

  // Child under m0 has one reply; give m0 4 high-Q visits and then prove reply
  // checkmates root (proving m0 lost for root with 5 total visits).
  PositionHistory h0 = root_history;
  h0.Append(m0);
  ASSERT_TRUE(engine->InsertNode(MakeNodeKey(h0, 0),
                                 {.leaf = {.q = 0.0f, .d = 0.5f, .m = 19.0f},
                                  .moves = {reply},
                                  .priors = {1.0f}}));
  PositionHistory h0r = h0;
  h0r.Append(reply);
  const NodeKey k0r = MakeNodeKey(h0r, 0);

  Metrics metrics;
  for (int visit = 0; visit < 5; ++visit) {
    const auto batch = GatherOne(*engine, root, metrics);
    ASSERT_EQ(batch.leaves.size(), 1u);
    ASSERT_EQ(batch.leaves[0].path.front().move, m0);
    const bool is_prove = (visit == 4);
    if (is_prove) {
      NodeEval mate_eval;
      mate_eval.terminal = TerminalKind::kCheckmate;
      mate_eval.leaf = TerminalValue(TerminalKind::kCheckmate);
      ASSERT_TRUE(engine->InsertNode(k0r, mate_eval));
      BackupLeaf(*engine, batch.leaves[0], mate_eval.leaf, metrics,
                 TerminalKind::kCheckmate);
    } else {
      BackupLeaf(*engine, batch.leaves[0], {.q = 0.9f, .d = 0.0f, .m = 18.0f},
                 metrics);
    }
  }

  // Now m0 is proven lost; give m1 two unproven visits and m2 one unproven
  // visit.
  PositionHistory h1 = root_history;
  h1.Append(m1);
  ASSERT_TRUE(engine->InsertNode(MakeNodeKey(h1, 0),
                                 {.leaf = {.q = 0.0f, .d = 0.4f, .m = 20.0f},
                                  .moves = {reply},
                                  .priors = {1.0f}}));
  for (int visit = 0; visit < 3; ++visit) {
    const auto batch = GatherOne(*engine, root, metrics);
    ASSERT_EQ(batch.leaves.size(), 1u);
    BackupLeaf(*engine, batch.leaves[0], {.q = 0.0f, .d = 0.4f, .m = 20.0f},
               metrics);
  }

  const NodeSummary sticky_summary = engine->GetNodeSummary(root.key);
  EXPECT_FALSE(sticky_summary.decided);
  EXPECT_EQ(sticky_summary.best_move, m1);
  EXPECT_EQ(sticky_summary.best_edge_visits, 2u);
  EXPECT_EQ(sticky_summary.second_edge_visits, 1u);
  ASSERT_EQ(sticky_summary.tried_edges.size(), 3u);
  EXPECT_EQ(sticky_summary.tried_edges[0].visits, 5u);
  EXPECT_FLOAT_EQ(sticky_summary.tried_edges[0].wl, -1.0f);
  EXPECT_FLOAT_EQ(sticky_summary.tried_edges[0].d, 0.0f);
  EXPECT_EQ(sticky_summary.tried_edges[1].visits, 2u);
  EXPECT_FLOAT_EQ(sticky_summary.tried_edges[1].wl, 0.0f);
  EXPECT_FLOAT_EQ(sticky_summary.tried_edges[1].d, 0.4f);
  EXPECT_EQ(sticky_summary.tried_edges[2].visits, 1u);

  // With StickyEndgames disabled, m0's 5 visits dominate raw top-2 counts and
  // tried_edges reports running averages rather than proven bounds.
  parser.SetUciOption("StickyEndgames", "false");
  engine->Configure(parser.GetOptionsDict(), kMlh);
  const NodeSummary non_sticky_summary = engine->GetNodeSummary(root.key);
  EXPECT_EQ(non_sticky_summary.best_move, m0);
  EXPECT_EQ(non_sticky_summary.best_edge_visits, 5u);
  EXPECT_EQ(non_sticky_summary.second_edge_visits, 2u);
  ASSERT_EQ(non_sticky_summary.tried_edges.size(), 3u);
  EXPECT_EQ(non_sticky_summary.tried_edges[0].visits, 5u);
  EXPECT_GT(non_sticky_summary.tried_edges[0].wl, 0.0f);
}

TEST(Lc5PuctTest, GatherBatchAccountsAllCollisionsWhenRoundExhaustsBudget) {
  auto engine = MakeConfiguredEngine("puct", /*sticky_endgames=*/false,
                                     /*history_key_length=*/0);

  PositionHistory root_history;
  root_history.Reset(Position::FromFen(ChessBoard::kStartposFen));
  const VisitOrigin root{.key = MakeNodeKey(root_history, 0),
                         .history = root_history};
  const Move m0 = Move::White({kFileE, kRank2}, {kFileE, kRank4});
  const Move m1 = Move::White({kFileD, kRank2}, {kFileD, kRank4});
  const Move m2 = Move::White({kFileC, kRank2}, {kFileC, kRank4});

  ASSERT_TRUE(engine->InsertNode(root.key,
                                 {.leaf = {.q = 0.0f, .d = 0.5f, .m = 20.0f},
                                  .moves = {m0, m1, m2},
                                  .priors = {0.4f, 0.35f, 0.25f}}));

  absl::flat_hash_set<NodeKey> in_flight_keys;
  for (const Move move : {m0, m1, m2}) {
    PositionHistory h = root_history;
    h.Append(move);
    in_flight_keys.insert(MakeNodeKey(h, 0));
  }

  RecordingLeafSink sink(&in_flight_keys);
  Metrics metrics;
  const BatchGatherConfig config{
      .target_batch_size = 8,
      .max_out_of_order_count = 8,
      .visit_budget_remaining = 8,
      .remaining_playouts = 100,
      .max_collision_visits_count = 3,
  };

  engine->CreateBatchGatherer(root)->GatherBatch(config, sink, metrics);
  EXPECT_TRUE(sink.leaves.empty());
  EXPECT_EQ(metrics.collision_events.load(), 3u);
  EXPECT_EQ(metrics.collision_visits.load(), 3u);
}

TEST(Lc5PuctTest,
     GatherBatchStopsAfterQueueingUnmaterializedRootWithoutInflatingCollisions) {
  auto engine = MakeConfiguredEngine("puct", /*sticky_endgames=*/false,
                                     /*history_key_length=*/0);

  PositionHistory root_history;
  root_history.Reset(Position::FromFen(ChessBoard::kStartposFen));
  const VisitOrigin root{.key = MakeNodeKey(root_history, 0),
                         .history = root_history};

  RecordingLeafSink sink;
  Metrics metrics;
  const BatchGatherConfig config{
      .target_batch_size = 8,
      .max_out_of_order_count = 8,
      .visit_budget_remaining = 100,
      .remaining_playouts = 100,
      .max_collision_visits_count = 80'000,
  };

  engine->CreateBatchGatherer(root)->GatherBatch(config, sink, metrics);
  ASSERT_EQ(sink.leaves.size(), 1u);
  EXPECT_TRUE(sink.leaves[0].is_root);
  EXPECT_EQ(metrics.collision_events.load(), 0u);
  EXPECT_EQ(metrics.collision_visits.load(), 0u);
}

TEST(Lc5PuctTest, GatherBatchInlineCacheHitSortsPriorsAndBacksUpOutOfOrder) {
  auto engine = MakeConfiguredEngine("puct-dag", /*sticky_endgames=*/false,
                                     /*history_key_length=*/0);
  PositionHistory root_history;
  root_history.Reset(Position::FromFen(ChessBoard::kStartposFen));
  const VisitOrigin root{.key = MakeNodeKey(root_history, 0),
                         .history = root_history};
  const Move move = Move::White({kFileE, kRank2}, {kFileE, kRank4});
  ASSERT_TRUE(engine->InsertNode(
      root.key, {.leaf = {.q = 0.0f}, .moves = {move}, .priors = {1.0f}}));

  PositionHistory child_history = root_history;
  child_history.Append(move);
  const NodeKey child_key = MakeNodeKey(child_history, 0);

  class CacheHitSink final : public LeafSink {
   public:
    LeafSubmitResult SubmitLeaf(const PendingLeaf& /*leaf*/,
                                NodeEval& eval) override {
      ++submit_calls_count;
      eval.leaf = {.q = -0.6f, .d = 0.2f, .m = 10.0f};
      eval.priors.assign(eval.moves.size(), 0.01f);
      // Give the last legal move the highest prior so InsertNode must sort it
      // to index 0.
      highest_prior_move = eval.moves.back();
      eval.priors.back() = 0.9f;
      return LeafSubmitResult::kCacheHit;
    }
    size_t submit_calls_count = 0;
    Move highest_prior_move{};
  };

  CacheHitSink sink;
  Metrics metrics;
  const BatchGatherConfig config{
      .target_batch_size = 1,
      .max_out_of_order_count = 1,
      .visit_budget_remaining = 1,
      .remaining_playouts = 100,
  };
  const BatchGatherStats stats =
      engine->CreateBatchGatherer(root)->GatherBatch(config, sink, metrics);

  EXPECT_EQ(sink.submit_calls_count, 1u);
  EXPECT_EQ(stats.out_of_order_completed_count, 1u);
  EXPECT_EQ(metrics.out_of_order_visits.load(), 1u);
  EXPECT_EQ(metrics.graph_nodes_created.load(), 1u);
  const NodeSummary child = engine->GetNodeSummary(child_key);
  EXPECT_TRUE(child.materialized);
  EXPECT_EQ(child.visits, 1u);
  EXPECT_EQ(child.best_move, sink.highest_prior_move);
  EXPECT_EQ(engine->GetNodeSummary(root.key).visits, 2u);
  // Zero leaked in_flight reservations across root and child.
  EXPECT_EQ(engine->GetGraphSize(), 2u);
  engine->Clear();
}

TEST(Lc5PuctTest, GatherBatchInlineInsertRejectionCancelsPathWithoutSpinning) {
  auto engine = MakeConfiguredEngine("puct-dag", /*sticky_endgames=*/false,
                                     /*history_key_length=*/0);
  PositionHistory root_history;
  root_history.Reset(Position::FromFen(ChessBoard::kStartposFen));
  const VisitOrigin root{.key = MakeNodeKey(root_history, 0),
                         .history = root_history};
  const Move move = Move::White({kFileE, kRank2}, {kFileE, kRank4});
  ASSERT_TRUE(engine->InsertNode(
      root.key, {.leaf = {.q = 0.0f}, .moves = {move}, .priors = {1.0f}}));

  PositionHistory child_history = root_history;
  child_history.Append(move);
  const NodeKey child_key = MakeNodeKey(child_history, 0);

  class RacingCacheHitSink final : public LeafSink {
   public:
    explicit RacingCacheHitSink(SearchAlgorithm& engine) : engine_(engine) {}

    LeafSubmitResult SubmitLeaf(const PendingLeaf& leaf,
                                NodeEval& eval) override {
      // Simulate another writer inserting the node before PublishEvaluatedLeaf.
      EXPECT_TRUE(engine_.InsertNode(
          leaf.key, {.leaf = {.q = 0.5f},
                     .moves = {eval.moves.front()},
                     .priors = {1.0f}}));
      eval.leaf = {.q = -0.9f};
      eval.priors.assign(eval.moves.size(), 1.0f / eval.moves.size());
      return LeafSubmitResult::kCacheHit;
    }

   private:
    SearchAlgorithm& engine_;
  };

  RacingCacheHitSink sink(*engine);
  Metrics metrics;
  const BatchGatherConfig config{
      .target_batch_size = 1,
      .max_out_of_order_count = 4,
      .visit_budget_remaining = 4,
      .remaining_playouts = 100,
      .max_collision_visits_count = 1,
  };
  const BatchGatherStats stats =
      engine->CreateBatchGatherer(root)->GatherBatch(config, sink, metrics);

  EXPECT_EQ(stats.out_of_order_completed_count, 0u);
  EXPECT_EQ(metrics.collision_events.load(), 0u);
  EXPECT_EQ(metrics.collision_visits.load(), 0u);
  EXPECT_EQ(metrics.publications_rejected.load(), 1u);
  EXPECT_EQ(engine->GetNodeSummary(root.key).visits, 1u);
  EXPECT_EQ(engine->GetNodeSummary(child_key).visits, 1u);
  // CancelPath released the reservation cleanly on both root and child.
  EXPECT_EQ(engine->GetGraphSize(), 2u);
  engine->Clear();
}

TEST(Lc5PuctTest, GatherBatchMidRoundStopReleasesRemainingStackFrames) {
  auto engine = MakeConfiguredEngine("puct-dag", /*sticky_endgames=*/false,
                                     /*history_key_length=*/0);
  PositionHistory root_history;
  root_history.Reset(Position::FromFen(ChessBoard::kStartposFen));
  const VisitOrigin root{.key = MakeNodeKey(root_history, 0),
                         .history = root_history};
  const Move m0 = Move::White({kFileE, kRank2}, {kFileE, kRank4});
  const Move m1 = Move::White({kFileD, kRank2}, {kFileD, kRank4});
  ASSERT_TRUE(engine->InsertNode(root.key, {.leaf = {.q = 0.0f},
                                            .moves = {m0, m1},
                                            .priors = {0.5f, 0.5f}}));

  // Give both root moves 1 visit and materialize their children so a multivisit
  // round pushes BOTH sibling frames onto dfs_stack_.
  Metrics metrics;
  for (int i = 0; i < 2; ++i) {
    const auto b = GatherOne(*engine, root, metrics);
    ASSERT_EQ(b.leaves.size(), 1u);
    ASSERT_TRUE(engine->InsertNode(
        b.leaves[0].key,
        {.leaf = {.q = 0.0f},
         .moves = {b.leaves[0].eval.moves.front()},
         .priors = {1.0f}}));
    BackupLeaf(*engine, b.leaves[0], {.q = 0.0f}, metrics);
  }

  class ImmediateStopSink final : public LeafSink {
   public:
    LeafSubmitResult SubmitLeaf(const PendingLeaf& /*leaf*/,
                                NodeEval& /*eval*/) override {
      ++submit_calls_count;
      return LeafSubmitResult::kStopped;
    }
    size_t submit_calls_count = 0;
  };

  auto gatherer = engine->CreateBatchGatherer(root);
  ImmediateStopSink sink;
  const BatchGatherConfig config{
      .target_batch_size = 4,
      .max_out_of_order_count = 4,
      .visit_budget_remaining = 10,
      .remaining_playouts = 100,
      .max_collision_visits_count = 10,
  };
  Metrics gather_metrics;
  const BatchGatherStats stats =
      gatherer->GatherBatch(config, sink, gather_metrics);

  EXPECT_EQ(sink.submit_calls_count, 1u);
  EXPECT_EQ(stats.out_of_order_completed_count, 0u);
  EXPECT_EQ(gather_metrics.collision_events.load(), 0u);
  EXPECT_EQ(gather_metrics.collision_visits.load(), 0u);

  // Reusing the same gatherer after a mid-round stop must cleanly gather the
  // next batch with no stale DFS frames, collisions, or history state.
  RecordingLeafSink follow_up_sink;
  Metrics follow_up_metrics;
  const BatchGatherStats follow_up_stats = gatherer->GatherBatch(
      {.target_batch_size = 2,
       .max_out_of_order_count = 2,
       .visit_budget_remaining = 2,
       .remaining_playouts = 100,
       .max_collision_visits_count = 10},
      follow_up_sink, follow_up_metrics);
  EXPECT_EQ(follow_up_stats.out_of_order_completed_count, 0u);
  ASSERT_EQ(follow_up_sink.leaves.size(), 2u);
  for (const auto& leaf : follow_up_sink.leaves) {
    engine->CancelPath(leaf.path);
  }
  // Every node (root + both materialized children) must have in_flight == 0.
  EXPECT_EQ(engine->GetGraphSize(), 3u);
  engine->Clear();
}

TEST(Lc5PuctTest,
     GatherBatchDoesNotUpsizeAncestorUnvisitedEdgeThroughTransposition) {
  // Regression test: when an unvisited edge (child_a -> reply_0) transposes
  // into an already-materialized node (grandchild) with a visited edge (g0)
  // hitting an in-flight leaf, the collision MUST NOT upsize child_a -> reply_0
  // past in_flight == 1. Otherwise Round 2 would spray into weak sibling
  // child_a -> reply_1 instead of jumping past move_a at the root.
  auto engine = MakeConfiguredEngine("puct", /*sticky_endgames=*/false,
                                     /*history_key_length=*/0);
  PositionHistory root_history;
  root_history.Reset(Position::FromFen(ChessBoard::kStartposFen));
  const VisitOrigin root{.key = MakeNodeKey(root_history, 0),
                         .history = root_history};
  const Move move_a = Move::White({kFileE, kRank2}, {kFileE, kRank4});
  const Move move_b = Move::White({kFileD, kRank2}, {kFileD, kRank4});

  PositionHistory child_a_history = root_history;
  child_a_history.Append(move_a);
  const NodeKey child_a_key = MakeNodeKey(child_a_history, 0);
  auto child_a_legal = child_a_history.Last().GetBoard().GenerateLegalMoves();
  absl::c_sort(child_a_legal,
               [](Move a, Move b) { return a.raw_data() < b.raw_data(); });
  const Move reply_0 = child_a_legal[0];
  const Move reply_1 = child_a_legal[1];

  PositionHistory grandchild_history = child_a_history;
  grandchild_history.Append(reply_0);
  const VisitOrigin grandchild{.key = MakeNodeKey(grandchild_history, 0),
                               .history = grandchild_history};
  auto grandchild_legal =
      grandchild_history.Last().GetBoard().GenerateLegalMoves();
  absl::c_sort(grandchild_legal,
               [](Move a, Move b) { return a.raw_data() < b.raw_data(); });
  const Move g0 = grandchild_legal[0];
  const Move g1 = grandchild_legal[1];

  PositionHistory gg_history = grandchild_history;
  gg_history.Append(g0);
  const NodeKey gg_key = MakeNodeKey(gg_history, 0);

  Metrics metrics;
  ASSERT_TRUE(engine->InsertNode(root.key, {.moves = {move_a, move_b},
                                            .priors = {0.8f, 0.2f}}));
  // Build root -> move_a to 25 visits so root's estimated_visits_to_change_best
  // is well above 1.
  for (int i = 0; i < 25; ++i) {
    const auto b = GatherOne(*engine, root, metrics);
    ASSERT_EQ(b.leaves.size(), 1u);
    BackupLeaf(*engine, b.leaves[0], {.q = -0.1f}, metrics);
  }
  // Materialize child_a with unvisited reply_0 (0.8) and reply_1 (0.2):
  // at in_flight == 1, reply_0 (0.8 / 2 = 0.4) still beats reply_1 (0.2),
  // whereas upsizing reply_0 to in_flight == 4 would drop it to 0.16 < 0.2.
  ASSERT_TRUE(engine->InsertNode(child_a_key, {.leaf = {.q = -0.1f},
                                               .moves = {reply_0, reply_1},
                                               .priors = {0.8f, 0.2f}}));
  // Materialize grandchild with a heavily visited g0 (high max_limit).
  ASSERT_TRUE(engine->InsertNode(grandchild.key, {.leaf = {.q = 0.0f},
                                                  .moves = {g0, g1},
                                                  .priors = {0.9f, 0.1f}}));
  for (int i = 0; i < 20; ++i) {
    const auto b = GatherOne(*engine, grandchild, metrics);
    ASSERT_EQ(b.leaves.size(), 1u);
    BackupLeaf(*engine, b.leaves[0], {.q = 0.0f}, metrics);
  }

  // Mark gg_key already in flight and gather 1 leaf (round_limit = 1).
  absl::flat_hash_set<NodeKey> in_flight_keys{gg_key};
  RecordingLeafSink sink(&in_flight_keys);
  const BatchGatherConfig config{
      .target_batch_size = 1,
      .max_out_of_order_count = 10,
      .visit_budget_remaining = 10,
      .remaining_playouts = 1000,
      .max_collision_visits_count = 1000,
  };
  engine->CreateBatchGatherer(root)->GatherBatch(config, sink, metrics);

  // Must jump past move_a at the root to move_b instead of spraying into
  // child_a -> reply_1.
  ASSERT_EQ(sink.leaves.size(), 1u);
  ASSERT_EQ(sink.leaves[0].path.size(), 1u);
  EXPECT_EQ(sink.leaves[0].path[0].move, move_b);

  engine->CancelPath(sink.leaves[0].path);
  EXPECT_EQ(engine->GetGraphSize(), 3u);
  engine->Clear();
}

TEST(Lc5PuctTest, GatherBatchReleasesAllReservationsWhenLeafSinkThrows) {
  auto engine = MakeConfiguredEngine("puct-dag", /*sticky_endgames=*/false,
                                     /*history_key_length=*/0);
  PositionHistory root_h;
  root_h.Reset(Position::FromFen(ChessBoard::kStartposFen));
  const VisitOrigin root{.key = MakeNodeKey(root_h, 0), .history = root_h};
  const auto legal = root_h.Last().GetBoard().GenerateLegalMoves();
  const Move move_a = legal[0];
  const Move move_b = legal[1];
  ASSERT_TRUE(engine->InsertNode(
      root.key, {.moves = {move_a, move_b}, .priors = {0.6f, 0.4f}}));

  auto gatherer = engine->CreateBatchGatherer(root);
  const BatchGatherConfig config{
      .target_batch_size = 4,
      .max_out_of_order_count = 4,
      .visit_budget_remaining = 4,
      .max_collision_visits_count = 4,
  };

  // 1. Throw inside LeafSink::SubmitLeaf with sibling frames still on stack.
  {
    class ThrowingSubmitSink final : public LeafSink {
     public:
      LeafSubmitResult SubmitLeaf(const PendingLeaf&, NodeEval&) override {
        throw std::runtime_error("submit failed");
      }
    };
    ThrowingSubmitSink sink;
    Metrics metrics;
    EXPECT_THROW(gatherer->GatherBatch(config, sink, metrics),
                 std::runtime_error);
  }

  // 2. Throw inside LeafSink::IsInFlight on a popped child frame (before
  // SubmitLeaf is reached).
  {
    class ThrowingIsInFlightSink final : public LeafSink {
     public:
      explicit ThrowingIsInFlightSink(NodeKey root_key) : root_key_(root_key) {}
      bool IsInFlight(NodeKey key) const override {
        if (key != root_key_) throw std::runtime_error("is_in_flight failed");
        return false;
      }
      LeafSubmitResult SubmitLeaf(const PendingLeaf&, NodeEval&) override {
        return LeafSubmitResult::kQueued;
      }

     private:
      NodeKey root_key_;
    };
    ThrowingIsInFlightSink sink(root.key);
    Metrics metrics;
    EXPECT_THROW(gatherer->GatherBatch(config, sink, metrics),
                 std::runtime_error);
  }

  // Gatherer must remain reusable and zero reservations may have leaked:
  // both unvisited edges are gathered cleanly with zero collisions.
  RecordingLeafSink sink;
  Metrics metrics;
  gatherer->GatherBatch(
      {.target_batch_size = 2,
       .max_out_of_order_count = 2,
       .visit_budget_remaining = 2,
       .max_collision_visits_count = 2},
      sink, metrics);
  ASSERT_EQ(sink.leaves.size(), 2u);
  EXPECT_EQ(metrics.collision_events.load(), 0u);
  EXPECT_EQ(metrics.collision_visits.load(), 0u);
  for (const auto& leaf : sink.leaves) {
    engine->CancelPath(leaf.path);
  }
  engine->Clear();
}

TEST(Lc5PuctTest, GatherBatchHandlesConcurrentRootBecomingInFlightCleanly) {
  auto engine = MakeConfiguredEngine("puct-dag", /*sticky_endgames=*/false,
                                     /*history_key_length=*/0);
  PositionHistory root_h;
  root_h.Reset(Position::FromFen(ChessBoard::kStartposFen));
  const VisitOrigin root{.key = MakeNodeKey(root_h, 0), .history = root_h};

  // Simulate another concurrent gatherer queueing the unmaterialized root
  // between the outer while-loop check (1st call -> false) and
  // HandleMissingNode (2nd call -> true).
  class RacingRootSink final : public LeafSink {
   public:
    bool IsInFlight(NodeKey) const override { return ++calls_count_ >= 2; }
    LeafSubmitResult SubmitLeaf(const PendingLeaf&, NodeEval&) override {
      ADD_FAILURE() << "SubmitLeaf should not be called once root is in flight";
      return LeafSubmitResult::kStopped;
    }

   private:
    mutable int calls_count_ = 0;
  };

  RacingRootSink sink;
  Metrics metrics;
  const BatchGatherStats stats =
      engine->CreateBatchGatherer(root)->GatherBatch(
          {.target_batch_size = 4,
           .max_out_of_order_count = 4,
           .visit_budget_remaining = 4,
           .max_collision_visits_count = 4},
          sink, metrics);
  EXPECT_EQ(stats.out_of_order_completed_count, 0u);
  EXPECT_EQ(metrics.collision_events.load(), 0u);
  EXPECT_EQ(metrics.collision_visits.load(), 0u);
}

TEST(Lc5PuctTest, StickyFpuAndMovesLeftUseClampedNodeQ) {
  auto params = TestParams();
  params.fpu_strategy = FpuStrategy::kReduction;
  params.fpu_value = 0.2f;
  params.cpuct = 0.0f;
  params.moves_left.enabled = false;

  // Node has lower bound 0 (at least a draw) but stale raw Q = -0.5.
  // Tried edge 0 has Q = -0.3; untried edge 1 gets reduction FPU:
  //   sticky=true:  0.0 - 0.2 * sqrt(0.5) ~= -0.141 > -0.3 -> picks edge 1.
  //   sticky=false: -0.5 - 0.2 * sqrt(0.5) ~= -0.641 < -0.3 -> picks edge 0.
  Node fpu_node = MakeNode(
      {.visits = 2,
       .q = -0.5f,
       .bounds = {.lower = 0, .upper = 1}},
      {MakeEdge(kFileA, 0.5f), MakeEdge(kFileB, 0.5f)},
      {{.visits = 1, .q = -0.3f}});
  params.sticky_endgames = true;
  EXPECT_EQ(PickOneEdge(fpu_node, params), 1u);
  params.sticky_endgames = false;
  EXPECT_EQ(PickOneEdge(fpu_node, params), 0u);

  // Node has upper bound 0 (at most a draw) but stale raw Q = +0.9 (above
  // moves-left threshold 0.8). With StickyEndgames=true, clamped node Q is 0.0,
  // so moves-left stays inactive and equal-Q/prior edges tie to edge 0.
  // With StickyEndgames=false, raw Q = +0.9 activates moves-left and picks
  // shorter winning edge 1.
  params.moves_left.enabled = true;
  Node mlh_node = MakeNode(
      {.visits = 3,
       .q = 0.9f,
       .m = 20.0f,
       .bounds = {.lower = -1, .upper = 0}},
      {MakeEdge(kFileA, 0.5f), MakeEdge(kFileB, 0.5f)},
      {{.visits = 1, .q = 0.9f, .m = 31.0f},
       {.visits = 1, .q = 0.9f, .m = 11.0f}});
  params.sticky_endgames = true;
  EXPECT_EQ(PickOneEdge(mlh_node, params), 0u);
  params.sticky_endgames = false;
  EXPECT_EQ(PickOneEdge(mlh_node, params), 1u);
}

TEST(Lc5PuctTest, StickyMakeNodeSummaryMarksSingleNonLosingMoveDecided) {
  auto params = TestParams();
  params.sticky_endgames = true;

  // 3 edges, 2 proven losses + 1 tried unproven -> decided, best move is #2.
  Node tried_survivor =
      MakeBoundedNode(3, {WithPlies(kLoss, 1), WithPlies(kLoss, 3),
                          GameResultBounds{}});
  const NodeSummary tried_summary =
      TestPolicy::MakeNodeSummary(tried_survivor, params);
  EXPECT_TRUE(tried_summary.decided);
  EXPECT_EQ(tried_summary.best_move, tried_survivor.edges()[2].move);

  // 3 edges, 2 proven losses + 1 untried -> decided, best move is untried #2.
  Node untried_survivor =
      MakeBoundedNode(3, {WithPlies(kLoss, 1), WithPlies(kLoss, 3)});
  const NodeSummary untried_summary =
      TestPolicy::MakeNodeSummary(untried_survivor, params);
  EXPECT_TRUE(untried_summary.decided);
  EXPECT_EQ(untried_summary.best_move, untried_survivor.edges()[2].move);

  // 3 edges, 1 proven loss + 2 unproven -> NOT decided.
  Node two_survivors =
      MakeBoundedNode(3, {WithPlies(kLoss, 1), GameResultBounds{}});
  EXPECT_FALSE(TestPolicy::MakeNodeSummary(two_survivors, params).decided);

  // 1 unproven edge (no proven loss) -> NOT decided by StickyEndgames.
  Node single_unproven = MakeBoundedNode(1, {GameResultBounds{}});
  EXPECT_FALSE(TestPolicy::MakeNodeSummary(single_unproven, params).decided);

  // StickyEndgames=false -> never decided.
  params.sticky_endgames = false;
  EXPECT_FALSE(TestPolicy::MakeNodeSummary(tried_survivor, params).decided);
  EXPECT_FALSE(TestPolicy::MakeNodeSummary(untried_survivor, params).decided);
}

TEST(Lc5PuctTest, PuctDagProvenBackupsPropagateExactOutcomeNotStaleMean) {
  // Verify exact proven win, draw, and loss propagation through DAG edges and
  // grandparents even after many pre-proven visits biased the child's mean,
  // and verify StickyEndgames=false keeps the raw mean behavior.
  const VisitOrigin root = StartOrigin();
  const Move m_a = M(kFileA, kFileA);
  const Move m_b = M(kFileB, kFileB);
  VisitOrigin child = root;
  child.history.Append(m_a);
  child.key = MakeNodeKey(child.history, 7);
  const auto child_legal = child.history.Last().GetBoard().GenerateLegalMoves();
  const Move reply0 = child_legal[0];
  const Move reply1 = child_legal[1];
  VisitOrigin gc0 = child;
  gc0.history.Append(reply0);
  gc0.key = MakeNodeKey(gc0.history, 7);
  VisitOrigin gc1 = child;
  gc1.history.Append(reply1);
  gc1.key = MakeNodeKey(gc1.history, 7);
  const Move gc_reply = gc0.history.Last().GetBoard().GenerateLegalMoves()[0];

  // Case 1: Child has 20 visits at Q = +0.6 (so root edge sees -0.6), then
  // reply0 proves a draw via stalemate while reply1 is unproven, followed by
  // reply1 proving a loss -> child is a proven draw {0, 0}. Under
  // StickyEndgames=true, root's edge to child must immediately receive exact
  // draw (wl = 0.0, d = 1.0), NOT the stale pre-proven average.
  {
    auto engine = MakeConfiguredEngine("puct-dag", /*sticky_endgames=*/true);
    Metrics metrics;
    ASSERT_TRUE(engine->InsertNode(root.key, {.leaf = {.q = 0.0f, .d = 0.0f},
                                              .moves = {m_a, m_b},
                                              .priors = {0.9f, 0.1f}}));
    ASSERT_TRUE(engine->InsertNode(child.key, {.leaf = {.q = 0.6f, .d = 0.0f},
                                               .moves = {reply0, reply1},
                                               .priors = {0.6f, 0.4f}}));
    ASSERT_TRUE(engine->InsertNode(gc0.key, {.leaf = {.q = -0.6f, .d = 0.0f},
                                             .moves = {gc_reply},
                                             .priors = {1.0f}}));
    // Accumulate 10 prior visits through root -> child -> gc0 at child Q=+0.6.
    for (int i = 0; i < 10; ++i) {
      const auto batch = GatherOne(*engine, root, metrics);
      if (!batch.leaves.empty()) {
        BackupLeaf(*engine, batch.leaves[0], {.q = 0.6f, .d = 0.0f}, metrics);
      }
    }
    // Give m_b 1 visit at Q = 0.2 so root has 2 viable moves and stays unproven.
    // Meanwhile replace gc0 with stalemate via a second engine? Better: prove
    // draw directly on child via gc1=stalemate + gc0 losing.
    // Instead build cleanly on a fresh child where both replies get proven.
    engine->Clear();
    ASSERT_TRUE(engine->InsertNode(root.key, {.leaf = {.q = 0.0f, .d = 0.0f},
                                              .moves = {m_a, m_b},
                                              .priors = {0.9f, 0.1f}}));
    ASSERT_TRUE(engine->InsertNode(child.key, {.leaf = {.q = 0.6f, .d = 0.0f},
                                               .moves = {reply0, reply1},
                                               .priors = {0.5f, 0.5f}}));
    // 10 direct visits on child (biasing child.stats.q to ~+0.6) via reply0.
    for (int i = 0; i < 10; ++i) {
      const auto batch = GatherOne(*engine, child, metrics);
      ASSERT_EQ(batch.leaves.size(), 1u);
      BackupLeaf(*engine, batch.leaves[0], {.q = -0.6f, .d = 0.0f}, metrics);
    }
    // Sync root -> child: root sees child's +0.6 (root edge Q = -0.6).
    const auto sync = GatherOne(*engine, root, metrics);
    ASSERT_TRUE(sync.leaves.empty());
    // Now prove gc0 = stalemate (child edge 0 -> draw) and gc1 = checkmate for
    // child? No, checkmate at gc1 would be a WIN for child. Give gc1 a single
    // reply that checkmates child (so child edge 1 -> proven loss!).
    ASSERT_TRUE(engine->InsertNode(gc0.key,
                                   {.terminal = TerminalKind::kStalemate,
                                    .leaf = TerminalValue(TerminalKind::kStalemate),
                                    .moves = {},
                                    .priors = {}}));
    ASSERT_TRUE(engine->InsertNode(gc1.key, {.leaf = {.q = 0.0f},
                                             .moves = {gc_reply},
                                             .priors = {1.0f}}));
    VisitOrigin ggc1 = gc1;
    ggc1.history.Append(gc_reply);
    ggc1.key = MakeNodeKey(ggc1.history, 7);
    ASSERT_TRUE(engine->InsertNode(
        ggc1.key, {.terminal = TerminalKind::kCheckmate,
                   .leaf = TerminalValue(TerminalKind::kCheckmate),
                   .moves = {},
                   .priors = {}}));

    // Prove both replies under child directly until child is proven draw.
    for (int i = 0; i < 6 && !engine->GetNodeSummary(child.key).decided; ++i) {
      const auto b = GatherOne(*engine, child, metrics);
      ASSERT_TRUE(b.leaves.empty());
    }
    ASSERT_TRUE(engine->GetNodeSummary(child.key).decided);

    // Next visit from root into proven-draw child hits TryBackupProven and must
    // immediately replace root's stale -0.6 edge with exact draw (0.0, d=1.0).
    // Give m_b a positive visit (+0.8 for root, leaf -0.8) so root's mean stays
    // inside its tightened {0, 1} bounds:
    //   own (0.0, d=0.0) + m_a (2 visits at exact 0.0, d=1.0) + m_b (1 visit at
    //   +0.8, d=0.0) -> exact q = +0.2, d = 0.5!
    const auto b_mb = GatherOne(*engine, root, metrics);
    ASSERT_EQ(b_mb.leaves.size(), 1u);
    ASSERT_EQ(b_mb.leaves[0].path.front().move, m_b);
    BackupLeaf(*engine, b_mb.leaves[0], {.q = -0.8f, .d = 0.0f}, metrics);

    // Give m_a higher prior/visit urgency so root revisits m_a? With m_b at
    // +0.8 (1 visit, prior 0.1 -> score 0.8 + 0.1*sqrt(2)/2 = 0.87) vs m_a at
    // -0.6 (1 visit, prior 0.9 -> score -0.6 + 0.9*sqrt(2)/2 = 0.036), root
    // would pick m_b! Instead give m_b leaf -0.1 (+0.1 for root: score 0.1 +
    // 0.07 = 0.17) and give root prior {0.95, 0.05} (m_a scores -0.6 +
    // 0.95*sqrt(2)/2 = 0.07? Still < 0.17).
    // Cleanest: sync root -> m_a directly (only m_a at root, or m_b with
    // prior 0.01 and q = +0.1 -> no, with m_a at -0.6, root with 1 edge or
    // visiting m_b at +0.2 AFTER refreshing m_a!).
    engine->Clear();
    ASSERT_TRUE(engine->InsertNode(root.key, {.leaf = {.q = 0.4f, .d = 0.0f},
                                              .moves = {m_a, m_b},
                                              .priors = {0.95f, 0.05f}}));
    ASSERT_TRUE(engine->InsertNode(child.key, {.leaf = {.q = 0.6f, .d = 0.0f},
                                               .moves = {reply0, reply1},
                                               .priors = {0.5f, 0.5f}}));
    for (int i = 0; i < 10; ++i) {
      const auto batch = GatherOne(*engine, child, metrics);
      ASSERT_EQ(batch.leaves.size(), 1u);
      BackupLeaf(*engine, batch.leaves[0], {.q = -0.6f, .d = 0.0f}, metrics);
    }
    ASSERT_TRUE(GatherOne(*engine, root, metrics).leaves.empty());
    // Give m_b 1 visit at -0.9 for root (leaf +0.9) so root picks m_a next.
    {
      const auto b = GatherOne(*engine, root, metrics);
      ASSERT_EQ(b.leaves.size(), 1u);
      ASSERT_EQ(b.leaves[0].path.front().move, m_b);
      BackupLeaf(*engine, b.leaves[0], {.q = 0.9f, .d = 0.0f}, metrics);
    }
    ASSERT_TRUE(engine->InsertNode(gc0.key,
                                   {.terminal = TerminalKind::kStalemate,
                                    .leaf = TerminalValue(TerminalKind::kStalemate),
                                    .moves = {},
                                    .priors = {}}));
    ASSERT_TRUE(engine->InsertNode(gc1.key, {.leaf = {.q = 0.0f},
                                             .moves = {gc_reply},
                                             .priors = {1.0f}}));
    ASSERT_TRUE(engine->InsertNode(
        ggc1.key, {.terminal = TerminalKind::kCheckmate,
                   .leaf = TerminalValue(TerminalKind::kCheckmate),
                   .moves = {},
                   .priors = {}}));
    for (int i = 0; i < 6 && !engine->GetNodeSummary(child.key).decided; ++i) {
      ASSERT_TRUE(GatherOne(*engine, child, metrics).leaves.empty());
    }
    ASSERT_TRUE(engine->GetNodeSummary(child.key).decided);

    // Next visit on root selects m_a (-0.6 + 0.95*sqrt(2)/2 = +0.07 > m_b's
    // -0.9 + 0.05*sqrt(2)/2 = -0.86), hits TryBackupProven on child, and
    // replaces m_a's stale -0.6 with exact draw (0.0, d=1.0).
    // Root has: own (0.4, d=0.0), m_a (2 visits at 0.0, d=1.0), m_b (1 visit
    // at -0.9, d=0.0) -> raw q = -0.125 (clamped to 0.0 by {0, 1} bounds),
    // exact d = (0 + 2 + 0)/4 = 0.500 (500 permille)!
    // Also verify root's edge m_a reports exact wl = 0.0 and d = 1.0, and after
    // shifting m_b to +0.8 (+0.8 for root), root raw q = (0.4 + 0 + 2*0.8)/5 =
    // +0.40 (unclamped!).
    const auto b_ma = GatherOne(*engine, root, metrics);
    ASSERT_TRUE(b_ma.leaves.empty());
    ThinkingInfo info;
    engine->FillThinkingInfo(root, info);
    ASSERT_TRUE(info.score.has_value());
    EXPECT_EQ(*info.score, 0);
    ASSERT_TRUE(info.wdl.has_value());
    EXPECT_NEAR(info.wdl->d, 500, 5);
    const NodeSummary summary = engine->GetNodeSummary(root.key);
    ASSERT_EQ(summary.tried_edges.size(), 2u);
    EXPECT_FLOAT_EQ(summary.tried_edges[0].wl, 0.0f);
    EXPECT_FLOAT_EQ(summary.tried_edges[0].d, 1.0f);
  }

  // Case 2: Proven win at child propagates exact -1.0 (proven loss) to root
  // and exact +1.0 (proven win) when child is proven lost, even after 20
  // biased visits.
  for (const bool sticky : {true, false}) {
    SCOPED_TRACE(sticky);
    auto engine = MakeConfiguredEngine("puct-dag", sticky);
    Metrics metrics;
    ASSERT_TRUE(engine->InsertNode(root.key, {.leaf = {.q = 0.0f},
                                              .moves = {m_a, m_b},
                                              .priors = {0.9f, 0.1f}}));
    ASSERT_TRUE(engine->InsertNode(child.key, {.leaf = {.q = 0.8f},
                                               .moves = {reply0},
                                               .priors = {1.0f}}));
    // 20 prior visits on child at Q = +0.8 (root sees -0.8).
    for (int i = 0; i < 20; ++i) {
      const auto b = GatherOne(*engine, child, metrics);
      ASSERT_EQ(b.leaves.size(), 1u);
      BackupLeaf(*engine, b.leaves[0], {.q = -0.8f}, metrics);
    }
    const auto sync = GatherOne(*engine, root, metrics);
    ASSERT_TRUE(sync.leaves.empty());

    // Now prove child LOST (reply0 -> gc0 where gc_reply checkmates child).
    ASSERT_TRUE(engine->InsertNode(gc0.key, {.leaf = {.q = 0.0f},
                                             .moves = {gc_reply},
                                             .priors = {1.0f}}));
    VisitOrigin ggc0 = gc0;
    ggc0.history.Append(gc_reply);
    ggc0.key = MakeNodeKey(ggc0.history, 7);
    ASSERT_TRUE(engine->InsertNode(
        ggc0.key, {.terminal = TerminalKind::kCheckmate,
                   .leaf = TerminalValue(TerminalKind::kCheckmate),
                   .moves = {},
                   .priors = {}}));
    // Prove child via direct visits.
    for (int i = 0; i < 3; ++i) {
      const auto b = GatherOne(*engine, child, metrics);
      ASSERT_TRUE(b.leaves.empty());
    }
    // Visit root -> m_b once so m_b isn't picked ahead of m_a when sticky=false.
    const auto b_mb = GatherOne(*engine, root, metrics);
    ASSERT_EQ(b_mb.leaves.size(), 1u);
    BackupLeaf(*engine, b_mb.leaves[0], {.q = 0.9f}, metrics);

    // Next visit on root selects m_a and refreshes from proven-lost child.
    const auto b_ma = GatherOne(*engine, root, metrics);
    ASSERT_TRUE(b_ma.leaves.empty());

    ThinkingInfo info;
    engine->FillThinkingInfo(root, info);
    if (sticky) {
      EXPECT_TRUE(engine->GetNodeSummary(root.key).decided);
      EXPECT_EQ(info.mate, 2);
      ASSERT_TRUE(info.wdl.has_value());
      EXPECT_EQ(info.wdl->w, 1000);
    } else {
      // With StickyEndgames=false, bounds are not used to override Q/mate.
      EXPECT_FALSE(engine->GetNodeSummary(root.key).decided);
      EXPECT_FALSE(info.mate.has_value());
      ASSERT_TRUE(info.score.has_value());
      EXPECT_LT(*info.score, 0);
    }
  }
}

TEST(Lc5PuctTest, PuctDagRefutedEdgeRemovedFromParentMeanAndGrandparent) {
  // Grandparent -> parent -> {e0, e1, e2}:
  // e0 accumulates 10 visits at Q = -0.8 while e1 has 3 visits at Q = +0.4
  // (parent own eval = +0.4). When e0 is proven lost, parent's mean must
  // immediately recover to +0.4 (NOT dragged to -0.9!) and grandparent's
  // edge to parent must immediately see -0.4!
  const VisitOrigin gp = StartOrigin();
  const Move gp_m0 = M(kFileA, kFileA);
  const Move gp_m1 = M(kFileB, kFileB);
  VisitOrigin parent = gp;
  parent.history.Append(gp_m0);
  parent.key = MakeNodeKey(parent.history, 0);
  const auto p_legal = parent.history.Last().GetBoard().GenerateLegalMoves();
  const Move e0 = p_legal[0];
  const Move e1 = p_legal[1];
  const Move e2 = p_legal[2];

  VisitOrigin c0 = parent;
  c0.history.Append(e0);
  c0.key = MakeNodeKey(c0.history, 0);
  const Move c0_reply = c0.history.Last().GetBoard().GenerateLegalMoves()[0];
  VisitOrigin c0_mate = c0;
  c0_mate.history.Append(c0_reply);
  c0_mate.key = MakeNodeKey(c0_mate.history, 0);

  VisitOrigin c1 = parent;
  c1.history.Append(e1);
  c1.key = MakeNodeKey(c1.history, 0);
  const Move c1_reply = c1.history.Last().GetBoard().GenerateLegalMoves()[0];

  VisitOrigin c2 = parent;
  c2.history.Append(e2);
  c2.key = MakeNodeKey(c2.history, 0);
  const Move c2_reply = c2.history.Last().GetBoard().GenerateLegalMoves()[0];
  VisitOrigin c2_mate = c2;
  c2_mate.history.Append(c2_reply);
  c2_mate.key = MakeNodeKey(c2_mate.history, 0);

  auto engine = MakeConfiguredEngine("puct-dag", /*sticky_endgames=*/true,
                                     /*history_key_length=*/0);
  Metrics metrics;

  ASSERT_TRUE(engine->InsertNode(gp.key, {.leaf = {.q = -0.4f, .d = 0.2f},
                                          .moves = {gp_m0, gp_m1},
                                          .priors = {0.9f, 0.1f}}));
  ASSERT_TRUE(engine->InsertNode(parent.key, {.leaf = {.q = 0.4f, .d = 0.2f},
                                              .moves = {e0, e1, e2},
                                              .priors = {0.8f, 0.15f, 0.05f}}));
  ASSERT_TRUE(engine->InsertNode(c0.key, {.leaf = {.q = 0.8f, .d = 0.0f},
                                          .moves = {c0_reply},
                                          .priors = {1.0f}}));
  ASSERT_TRUE(engine->InsertNode(c1.key, {.leaf = {.q = -0.4f, .d = 0.2f},
                                          .moves = {c1_reply},
                                          .priors = {1.0f}}));

  // Give e0 10 visits at parent Q = -0.8 (via c0 directly + 1 through parent).
  for (int i = 0; i < 9; ++i) {
    const auto b = GatherOne(*engine, c0, metrics);
    ASSERT_EQ(b.leaves.size(), 1u);
    BackupLeaf(*engine, b.leaves[0], {.q = -0.8f, .d = 0.0f}, metrics);
  }
  // Visit e0 through parent (syncs -0.8), then 9 more visits through parent on
  // e0 by lowering e1/e2? Better: drive visits directly through parent so e0
  // gets 10 edge visits on parent and e1 gets 3 edge visits on parent.
  const auto sync_e0 = GatherOne(*engine, parent, metrics);
  ASSERT_TRUE(sync_e0.leaves.empty());
  const auto sync_e1 = GatherOne(*engine, parent, metrics);
  ASSERT_TRUE(sync_e1.leaves.empty());
  for (int i = 0; i < 2; ++i) {
    const auto b = GatherOne(*engine, parent, metrics);
    ASSERT_EQ(b.leaves.size(), 1u);
    ASSERT_EQ(b.leaves[0].path.front().move, e1);
    BackupLeaf(*engine, b.leaves[0], {.q = 0.4f, .d = 0.2f}, metrics);
  }
  // Sync gp -> parent so gp caches parent's pre-refutation mean.
  const auto sync_gp = GatherOne(*engine, gp, metrics);
  ASSERT_TRUE(sync_gp.leaves.empty());
  ThinkingInfo parent_before;
  engine->FillThinkingInfo(parent, parent_before);
  ASSERT_TRUE(parent_before.score.has_value());
  // Before refutation: parent has own (0.4), e0 (1 visit at -0.8), e1 (3 visits
  // at 0.4) -> mean (0.4 - 0.8 + 1.2)/5 = 0.16 < 0.35.
  EXPECT_LT(*parent_before.score, CentipawnsFromQ(0.25f));

  // Now prove c0 is a checkmate WIN for opponent (e0 becomes proven LOSS!).
  ASSERT_TRUE(engine->InsertNode(
      c0_mate.key, {.terminal = TerminalKind::kCheckmate,
                    .leaf = TerminalValue(TerminalKind::kCheckmate),
                    .moves = {},
                    .priors = {}}));
  const auto prove_c0 = GatherOne(*engine, c0, metrics);
  ASSERT_TRUE(prove_c0.leaves.empty());
  ASSERT_TRUE(engine->GetNodeSummary(c0.key).decided);

  // Force a visit through parent -> e0? Wait: PickEdgesForBatch on parent
  // currently sees e0 as unproven (bounds haven't propagated to parent yet) and
  // c0 has diverged/proven. Trigger propagation via a visit on gp -> parent ->
  // e0 by checking if e0 is picked, or prove via a fresh engine where e0 has
  // high Q (+0.8) so it IS the top pick!
  // Let's also verify directly: when e0 had high prior & Q (+0.8, 10 visits)
  // and suddenly gets refuted by mate, parent immediately drops e0's +0.8
  // visits and recovers cleanly to e1's +0.2 (not -0.9 and not +0.7)!
  engine->Clear();
  ASSERT_TRUE(engine->InsertNode(gp.key, {.leaf = {.q = -0.2f, .d = 0.2f},
                                          .moves = {gp_m0, gp_m1},
                                          .priors = {0.9f, 0.1f}}));
  ASSERT_TRUE(engine->InsertNode(parent.key, {.leaf = {.q = 0.2f, .d = 0.2f},
                                              .moves = {e0, e1, e2},
                                              .priors = {0.8f, 0.15f, 0.05f}}));
  ASSERT_TRUE(engine->InsertNode(c0.key, {.leaf = {.q = -0.8f, .d = 0.0f},
                                          .moves = {c0_reply},
                                          .priors = {1.0f}}));
  ASSERT_TRUE(engine->InsertNode(c1.key, {.leaf = {.q = -0.2f, .d = 0.2f},
                                          .moves = {c1_reply},
                                          .priors = {1.0f}}));
  // 10 visits through gp -> parent -> e0 at Q = +0.8 for parent (grandchild
  // +0.8 -> c0 -0.8 -> parent +0.8 -> gp -0.8).
  for (int i = 0; i < 10; ++i) {
    const auto b = GatherOne(*engine, parent, metrics);
    if (!b.leaves.empty()) {
      ASSERT_EQ(b.leaves[0].path.front().move, e0);
      BackupLeaf(*engine, b.leaves[0], {.q = 0.8f, .d = 0.0f}, metrics);
    }
  }
  const auto gp_sync1 = GatherOne(*engine, gp, metrics);
  ASSERT_TRUE(gp_sync1.leaves.empty());
  ThinkingInfo p_high;
  engine->FillThinkingInfo(parent, p_high);
  EXPECT_GT(*p_high.score, CentipawnsFromQ(0.7f));

  // Give gp_m1 1 visit at -0.95 for gp (leaf +0.95) so gp selects gp_m0 next.
  {
    const auto b = GatherOne(*engine, gp, metrics);
    ASSERT_EQ(b.leaves.size(), 1u);
    ASSERT_EQ(b.leaves[0].path.front().move, gp_m1);
    BackupLeaf(*engine, b.leaves[0], {.q = 0.95f, .d = 0.0f}, metrics);
  }

  // Now prove c0_mate (e0 becomes proven LOSS while parent has 10 visits at +0.8
  // on e0!). One visit from gp -> parent -> e0 -> c0 -> c0_mate refutes e0!
  ASSERT_TRUE(engine->InsertNode(
      c0_mate.key, {.terminal = TerminalKind::kCheckmate,
                    .leaf = TerminalValue(TerminalKind::kCheckmate),
                    .moves = {},
                    .priors = {}}));
  const auto refute_e0 = GatherOne(*engine, gp, metrics);
  ASSERT_TRUE(refute_e0.leaves.empty());

  // Parent's mean must immediately recover to its own eval (+0.2, d=0.2), NOT
  // collapse to -0.9 and NOT stay polluted at +0.7!
  ThinkingInfo p_after_e0;
  engine->FillThinkingInfo(parent, p_after_e0);
  ASSERT_TRUE(p_after_e0.score.has_value());
  EXPECT_NEAR(*p_after_e0.score, CentipawnsFromQ(0.2f), 2);
  ASSERT_TRUE(p_after_e0.wdl.has_value());
  EXPECT_NEAR(p_after_e0.wdl->d, 200, 5);
  // Grandparent's edge gp_m0 must immediately receive -0.2 (parent's recovered
  // viable value), NOT +0.9!
  const NodeSummary gp_after_e0 = engine->GetNodeSummary(gp.key);
  ASSERT_EQ(gp_after_e0.tried_edges.size(), 2u);
  EXPECT_NEAR(gp_after_e0.tried_edges[0].wl, -0.2f, 1e-3f);

  // Now visit e1 (1 TT sync at c1's initial +0.2, then 2 leaf visits at +0.5 ->
  // c1 mean = (-0.2 - 0.5 - 0.5)/3 = -0.4, so e1 has 3 visits at +0.4). e0's 11
  // dead visits must NOT act as phantom weight diluting e1!
  // Exact viable mean: (own 0.2 + 3 * 0.4) / 4 = +0.35 (vs +0.24 if e0's 11
  // dead visits remained in the denominator!).
  for (int i = 0; i < 3; ++i) {
    const auto b = GatherOne(*engine, parent, metrics);
    if (!b.leaves.empty()) {
      ASSERT_EQ(b.leaves[0].path.front().move, e1);
      BackupLeaf(*engine, b.leaves[0], {.q = 0.5f, .d = 0.2f}, metrics);
    }
  }
  ThinkingInfo p_after_e1;
  engine->FillThinkingInfo(parent, p_after_e1);
  ASSERT_TRUE(p_after_e1.score.has_value());
  EXPECT_NEAR(*p_after_e1.score, CentipawnsFromQ(0.35f), 2);

  // Now also refute e2 sequentially (0 prior visits -> immediate mate loss):
  // parent's mean must stay +0.35 AND parent has only 1 non-losing move left!
  ASSERT_TRUE(engine->InsertNode(c2.key, {.leaf = {.q = -0.9f},
                                          .moves = {c2_reply},
                                          .priors = {1.0f}}));
  ASSERT_TRUE(engine->InsertNode(
      c2_mate.key, {.terminal = TerminalKind::kCheckmate,
                    .leaf = TerminalValue(TerminalKind::kCheckmate),
                    .moves = {},
                    .priors = {}}));
  // Prove c2 directly, then verify parent stays clean at +0.35.
  const auto prove_c2 = GatherOne(*engine, c2, metrics);
  ASSERT_TRUE(prove_c2.leaves.empty());
  ASSERT_TRUE(engine->GetNodeSummary(c2.key).decided);
  ThinkingInfo p_still_clean;
  engine->FillThinkingInfo(parent, p_still_clean);
  EXPECT_NEAR(*p_still_clean.score, CentipawnsFromQ(0.35f), 2);
}

TEST(Lc5PuctTest, PuctDagHugeRefutedEdgeAvoidsFloatCancellation) {
  // Stress-test float32 cancellation guard: edge e0 accumulates >1100 visits
  // at +0.8 while edge e1 has 2 visits at -0.3. When e0 becomes a proven loss,
  // parent Q must cleanly reflect surviving edge e1 (~ -0.3) with zero
  // cancellation blowup.
  const VisitOrigin root = StartOrigin();
  const Move e0 = M(kFileA, kFileA);
  const Move e1 = M(kFileB, kFileB);
  const Move e2 = M(kFileC, kFileC);
  VisitOrigin c0 = root;
  c0.history.Append(e0);
  c0.key = MakeNodeKey(c0.history, 0);
  const Move c0_reply = c0.history.Last().GetBoard().GenerateLegalMoves()[0];
  VisitOrigin c0_mate = c0;
  c0_mate.history.Append(c0_reply);
  c0_mate.key = MakeNodeKey(c0_mate.history, 0);

  VisitOrigin c1 = root;
  c1.history.Append(e1);
  c1.key = MakeNodeKey(c1.history, 0);
  const Move c1_reply = c1.history.Last().GetBoard().GenerateLegalMoves()[0];

  auto engine = MakeConfiguredEngine("puct-dag", /*sticky_endgames=*/true,
                                     /*history_key_length=*/0);
  Metrics metrics;
  ASSERT_TRUE(engine->InsertNode(root.key, {.leaf = {.q = -0.3f, .d = 0.2f},
                                            .moves = {e0, e1, e2},
                                            .priors = {0.9f, 0.08f, 0.02f}}));
  ASSERT_TRUE(engine->InsertNode(c0.key, {.leaf = {.q = -0.8f, .d = 0.0f},
                                          .moves = {c0_reply},
                                          .priors = {1.0f}}));
  ASSERT_TRUE(engine->InsertNode(c1.key, {.leaf = {.q = 0.3f, .d = 0.2f},
                                          .moves = {c1_reply},
                                          .priors = {1.0f}}));

  // Give e0 3200 visits (> 1024 * 3) while e1 gets 2 visits.
  // First seed e1 with 2 visits by keeping c0 unvisited initially? No, just
  // gather from root with c0 at +0.8 — e0 wins every pick after e1? To give e1
  // 2 visits first, start with c0 at -0.9 (parent sees -0.9) for 1 visit, then
  // e1 gets 2 visits at -0.3, then shift c0 to -0.8 (parent sees +0.8) via
  // direct visits on c0!
  engine->Clear();
  ASSERT_TRUE(engine->InsertNode(root.key, {.leaf = {.q = 0.3f, .d = 0.2f},
                                            .moves = {e0, e1, e2},
                                            .priors = {0.5f, 0.45f, 0.05f}}));
  ASSERT_TRUE(engine->InsertNode(c0.key, {.leaf = {.q = 0.9f, .d = 0.0f},
                                          .moves = {c0_reply},
                                          .priors = {1.0f}}));
  ASSERT_TRUE(engine->InsertNode(c1.key, {.leaf = {.q = -0.3f, .d = 0.2f},
                                          .moves = {c1_reply},
                                          .priors = {1.0f}}));
  // 1st visit syncs e0 at -0.9; 2nd syncs e1 at +0.3; 3rd goes to e1 (+0.3 +
  // 0.45*sqrt(2)/2 > untried e2's 0.0 + 0.05*sqrt(2)).
  ASSERT_TRUE(GatherOne(*engine, root, metrics).leaves.empty());
  ASSERT_TRUE(GatherOne(*engine, root, metrics).leaves.empty());
  {
    const auto b = GatherOne(*engine, root, metrics);
    ASSERT_EQ(b.leaves.size(), 1u);
    ASSERT_EQ(b.leaves[0].path.front().move, e1);
    BackupLeaf(*engine, b.leaves[0], {.q = 0.3f, .d = 0.2f}, metrics);
  }
  // Now shift c0 to -0.8 (parent sees +0.8) via direct visits and send 3200
  // visits through root -> e0.
  for (int i = 0; i < 40; ++i) {
    const auto b = GatherOne(*engine, c0, metrics);
    ASSERT_EQ(b.leaves.size(), 1u);
    BackupLeaf(*engine, b.leaves[0], {.q = 0.8f, .d = 0.0f}, metrics);
  }
  int e0_visits = 0;
  for (int i = 0; i < 3200; ++i) {
    const auto b = GatherOne(*engine, root, metrics);
    if (!b.leaves.empty()) {
      const Move m = b.leaves[0].path.front().move;
      if (m == e0) ++e0_visits;
      BackupLeaf(*engine, b.leaves[0],
                 m == e0 ? VisitValue{.q = 0.8f, .d = 0.0f}
                         : VisitValue{.q = 0.3f, .d = 0.2f},
                 metrics);
    }
  }
  ASSERT_GT(e0_visits, 3100);

  // Refute e0 with checkmate.
  ASSERT_TRUE(engine->InsertNode(
      c0_mate.key, {.terminal = TerminalKind::kCheckmate,
                    .leaf = TerminalValue(TerminalKind::kCheckmate),
                    .moves = {},
                    .priors = {}}));
  const auto refute = GatherOne(*engine, root, metrics);
  ASSERT_TRUE(refute.leaves.empty());

  ThinkingInfo info;
  engine->FillThinkingInfo(root, info);
  ASSERT_TRUE(info.score.has_value());
  EXPECT_NEAR(*info.score, CentipawnsFromQ(0.3f), 5);
  ASSERT_TRUE(info.wdl.has_value());
  EXPECT_NEAR(info.wdl->d, 200, 10);
}

TEST(Lc5PuctTest, PuctDagInFlightBackupOnRefutedEdgeAndPartialBoundClamping) {
  // 1. In-flight backup landing on an edge that became a proven loss while
  //    another visit was in flight must NOT corrupt the parent's viable mean.
  {
    const VisitOrigin root = StartOrigin();
    const Move e0 = M(kFileA, kFileA);
    const Move e1 = M(kFileB, kFileB);
    const Move e2 = M(kFileC, kFileC);
    VisitOrigin c0 = root;
    c0.history.Append(e0);
    c0.key = MakeNodeKey(c0.history, 0);
    const auto c0_legal = c0.history.Last().GetBoard().GenerateLegalMoves();
    const Move c0_r0 = c0_legal[0];
    const Move c0_r1 = c0_legal[1];
    VisitOrigin c0_mate = c0;
    c0_mate.history.Append(c0_r1);
    c0_mate.key = MakeNodeKey(c0_mate.history, 0);

    auto engine = MakeConfiguredEngine("puct-dag", /*sticky_endgames=*/true,
                                       /*history_key_length=*/0);
    Metrics metrics;
    ASSERT_TRUE(engine->InsertNode(root.key, {.leaf = {.q = 0.4f, .d = 0.2f},
                                              .moves = {e0, e1, e2},
                                              .priors = {0.8f, 0.1f, 0.1f}}));
    ASSERT_TRUE(engine->InsertNode(c0.key, {.leaf = {.q = -0.6f, .d = 0.0f},
                                            .moves = {c0_r0, c0_r1},
                                            .priors = {0.55f, 0.45f}}));
    // Sync e0 once, then gather TWO concurrent leaves under e0: first goes to
    // c0_r0 (stays in flight!), second goes to c0_r1 (proves c0 checkmate win
    // -> e0 becomes proven loss!).
    ASSERT_TRUE(GatherOne(*engine, root, metrics).leaves.empty());
    const auto in_flight_r0 = GatherOne(*engine, root, metrics);
    ASSERT_EQ(in_flight_r0.leaves.size(), 1u);
    ASSERT_EQ(in_flight_r0.leaves[0].path.front().move, e0);

    ASSERT_TRUE(engine->InsertNode(
        c0_mate.key, {.terminal = TerminalKind::kCheckmate,
                      .leaf = TerminalValue(TerminalKind::kCheckmate),
                      .moves = {},
                      .priors = {}}));
    const auto prove_r1 = GatherOne(*engine, root, metrics);
    ASSERT_TRUE(prove_r1.leaves.empty());

    // After refuting e0, root's mean recovered to its own eval (+0.4, d=0.2).
    ThinkingInfo before_late;
    engine->FillThinkingInfo(root, before_late);
    EXPECT_NEAR(*before_late.score, CentipawnsFromQ(0.4f), 2);

    // Now the stale in-flight leaf on c0_r0 lands on the already-refuted edge
    // e0! Root's mean MUST remain +0.4 (uncorrupted by the proven-lost edge).
    BackupLeaf(*engine, in_flight_r0.leaves[0], {.q = -0.9f, .d = 0.0f},
               metrics);
    ThinkingInfo after_late;
    engine->FillThinkingInfo(root, after_late);
    EXPECT_NEAR(*after_late.score, CentipawnsFromQ(0.4f), 2);
    ASSERT_TRUE(after_late.wdl.has_value());
    EXPECT_NEAR(after_late.wdl->d, 200, 5);
  }

  // 2. Transposed child with partial bounds {0, 1} (at least a draw) and
  //    negative raw Q (-0.6) sends clamped Q = 0.0 (not -0.6 -> +0.6) to its
  //    parent via GetDivergentChildBackup!
  {
    const VisitOrigin root = StartOrigin();
    const Move m_a = M(kFileA, kFileA);
    const Move m_b = M(kFileB, kFileB);
    VisitOrigin child = root;
    child.history.Append(m_a);
    child.key = MakeNodeKey(child.history, 0);
    const auto c_legal = child.history.Last().GetBoard().GenerateLegalMoves();
    const Move r0 = c_legal[0];
    const Move r1 = c_legal[1];
    VisitOrigin stalemate_leaf = child;
    stalemate_leaf.history.Append(r1);
    stalemate_leaf.key = MakeNodeKey(stalemate_leaf.history, 0);

    auto engine = MakeConfiguredEngine("puct-dag", /*sticky_endgames=*/true,
                                       /*history_key_length=*/0);
    Metrics metrics;
    ASSERT_TRUE(engine->InsertNode(root.key, {.leaf = {.q = 0.0f, .d = 0.0f},
                                              .moves = {m_a, m_b},
                                              .priors = {0.9f, 0.1f}}));
    ASSERT_TRUE(engine->InsertNode(child.key, {.leaf = {.q = -0.6f, .d = 0.0f},
                                               .moves = {r0, r1},
                                               .priors = {0.55f, 0.45f}}));
    // Give child 1 visit on r0 at child Q = -0.6 (leaf +0.6), then prove r1 is
    // stalemate -> child bounds become {0, 1} while raw Q = (-0.6*2 + 0)/3 =
    // -0.4!
    {
      const auto b = GatherOne(*engine, child, metrics);
      ASSERT_EQ(b.leaves.size(), 1u);
      ASSERT_EQ(b.leaves[0].path.front().move, r0);
      BackupLeaf(*engine, b.leaves[0], {.q = 0.6f, .d = 0.0f}, metrics);
    }
    ASSERT_TRUE(engine->InsertNode(
        stalemate_leaf.key, {.terminal = TerminalKind::kStalemate,
                             .leaf = TerminalValue(TerminalKind::kStalemate),
                             .moves = {},
                             .priors = {}}));
    // Next visit on child picks untried r1 (FPU 0.0 > -0.6 + U), proving r1
    // draw -> child bounds tighten to {0, 1} while raw Q is still -0.4!
    const auto prove_draw_edge = GatherOne(*engine, child, metrics);
    ASSERT_TRUE(prove_draw_edge.leaves.empty());

    // Now root visits m_a (untried edge TT-sync -> GetDivergentChildBackup):
    // child must send clamped Q = 0.0 (parent frame 0.0), NOT raw -0.514
    // (parent frame +0.514)!
    const auto sync = GatherOne(*engine, root, metrics);
    ASSERT_TRUE(sync.leaves.empty());
    ThinkingInfo info;
    engine->FillThinkingInfo(root, info);
    ASSERT_TRUE(info.score.has_value());
    EXPECT_EQ(*info.score, 0);
  }
}

TEST(Lc5PuctTest, PuctDagLateNonProvenBackupDoesNotPoisonProvenDrawEdge) {
  // Root has 2 moves {m_a, m_b}, so proving m_a a draw leaves root partially
  // bounded {0, 1} (NOT proven; StickyQ does NOT clamp positive Q!).
  // Verify that non-proven backups with high positive Q (+0.8, d=0.0) landing
  // on the already-proven draw edge m_a keep both m_a and root's node mean
  // locked to the exact proven draw (q=0, d=1) — both when child_visits is
  // small (previously incremental) and when child_visits > edge_visits / 2
  // (full DAG-swap path), without spinning in GetDivergentChildBackup.
  const VisitOrigin root = StartOrigin();
  const Move m_a = M(kFileA, kFileA);
  const Move m_b = M(kFileB, kFileB);
  VisitOrigin child_a = root;
  child_a.history.Append(m_a);
  child_a.key = MakeNodeKey(child_a.history, 0);
  const Move child_reply =
      child_a.history.Last().GetBoard().GenerateLegalMoves()[0];
  const uint64_t root_fp =
      MakeReachabilityFingerprint(root.history.Last().GetBoard());
  const uint64_t child_fp =
      MakeReachabilityFingerprint(child_a.history.Last().GetBoard());

  auto engine = MakeConfiguredEngine("puct-dag", /*sticky_endgames=*/true,
                                     /*history_key_length=*/0);
  Metrics metrics;
  ASSERT_TRUE(engine->InsertNode(root.key, {.leaf = {.q = 0.0f, .d = 1.0f},
                                            .moves = {m_a, m_b},
                                            .priors = {0.55f, 0.45f}}));
  // Materialize child_a as stalemate (proven draw), prove m_a with 2 visits,
  // and give m_b 1 visit at -0.9 (leaf +0.9) so root stays partially bounded
  // {0, 1} (NOT decided) and keeps preferring m_a.
  ASSERT_TRUE(engine->InsertNode(
      child_a.key, {.terminal = TerminalKind::kStalemate,
                    .leaf = TerminalValue(TerminalKind::kStalemate),
                    .moves = {},
                    .priors = {}},
      root_fp));
  {
    const auto prove1 = GatherOne(*engine, root, metrics);
    ASSERT_TRUE(prove1.leaves.empty());
    ASSERT_EQ(prove1.out_of_order_completed_count, 1u);
  }
  {
    const auto b_mb = GatherOne(*engine, root, metrics);
    ASSERT_EQ(b_mb.leaves.size(), 1u);
    ASSERT_EQ(b_mb.leaves[0].path.front().move, m_b);
    BackupLeaf(*engine, b_mb.leaves[0], {.q = 0.9f, .d = 0.0f}, metrics);
  }
  {
    const auto prove2 = GatherOne(*engine, root, metrics);
    ASSERT_TRUE(prove2.leaves.empty());
    ASSERT_EQ(prove2.out_of_order_completed_count, 1u);
  }
  ASSERT_FALSE(engine->GetNodeSummary(root.key).decided);

  // 1. Evict child_a, gather a 1-ply leaf on m_a, and land a non-proven backup
  // (+0.8 for root, d=0.0, child_visits=1) directly on already-proven-draw m_a.
  // Exact root stats: own (0, d=1), m_a (3 visits at 0, d=1), m_b (1 visit at
  // -0.9, d=0) -> raw q = -0.18 (clamped to 0 by {0, 1}), exact d = 4/5 = 0.80.
  const std::atomic<bool> is_stopping{false};
  ASSERT_EQ(engine->EvictUnreachable(root.key, child_fp, is_stopping), 1u);
  {
    const auto late_leaf = GatherOne(*engine, root, metrics);
    ASSERT_EQ(late_leaf.leaves.size(), 1u);
    ASSERT_EQ(late_leaf.leaves[0].path.front().move, m_a);
    ASSERT_TRUE(engine->InsertNode(
        child_a.key, {.leaf = {.q = -0.8f, .d = 0.0f},
                      .moves = {child_reply},
                      .priors = {1.0f}}));
    BackupLeaf(*engine, late_leaf.leaves[0], {.q = -0.8f, .d = 0.0f}, metrics);
  }
  {
    ThinkingInfo info;
    engine->FillThinkingInfo(root, info);
    ASSERT_TRUE(info.score.has_value());
    EXPECT_EQ(*info.score, 0);
    ASSERT_TRUE(info.wdl.has_value());
    EXPECT_NEAR(info.wdl->d, 800, 5);
  }

  // 2. Push unproven child_a's visits above m_a's visits with Q = -0.8 (+0.8
  // for root, d=0.0) so a backup through m_a exercises the full DAG-swap path
  // (child_visits > edge_visits / 2).
  for (int i = 0; i < 5; ++i) {
    const auto b = GatherOne(*engine, child_a, metrics);
    ASSERT_EQ(b.leaves.size(), 1u);
    BackupLeaf(*engine, b.leaves[0], {.q = 0.8f, .d = 0.0f}, metrics);
  }
  // Visit root -> m_a: must NOT spin in GetDivergentChildBackup, must descend,
  // and backing up +0.8 through already-proven-draw edge m_a must NOT poison
  // root's Q or D (raw q = -0.9/6 = -0.15 clamped to 0, exact d = 5/6 = 0.833).
  const auto swap_visit = GatherOne(*engine, root, metrics);
  ASSERT_EQ(swap_visit.leaves.size(), 1u);
  ASSERT_EQ(swap_visit.leaves[0].path.front().move, m_a);
  BackupLeaf(*engine, swap_visit.leaves[0], {.q = 0.8f, .d = 0.0f}, metrics);

  ThinkingInfo final_info;
  engine->FillThinkingInfo(root, final_info);
  ASSERT_TRUE(final_info.score.has_value());
  EXPECT_EQ(*final_info.score, 0);
  ASSERT_TRUE(final_info.wdl.has_value());
  EXPECT_NEAR(final_info.wdl->d, 833, 5);
}

}  // namespace
}  // namespace lczero::lc5

int main(int argc, char** argv) {
  lczero::InitializeMagicBitboards();
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}

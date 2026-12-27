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

#include <absl/algorithm/container.h>
#include <absl/container/flat_hash_set.h>
#include <gtest/gtest.h>

#include <atomic>
#include <functional>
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
    size_t i = 0;
    for (const ValueStats& edge_stats : tried) {
      node.tried_stats(i++) = edge_stats;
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
          .uncertainty_weighting = {.enabled = false}};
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
    int history_key_length = 7, bool use_uncertainty_weighting = false,
    int rule50_key_threshold = 0) {
  const std::string history_len_str = std::to_string(history_key_length);
  const std::string rule50_threshold_str = std::to_string(rule50_key_threshold);
  OptionsParser parser = MakeOptionsParser(
      {{"CPuct", "1"},
       {"CPuctBase", "100"},
       {"CPuctFactor", "0"},
       {"FpuStrategy", "absolute"},
       {"FpuValue", "0"},
       {"MovesLeft", "false"},
       {"StickyEndgames", sticky_endgames ? "true" : "false"},
       {"UseUncertaintyWeighting",
        use_uncertainty_weighting ? "true" : "false"},
       {"HistoryKeyLength", history_len_str},
       {"Rule50KeyThreshold", rule50_threshold_str}});
  auto engine = MakeSearchAlgorithm(name);
  engine->Configure(parser.GetOptionsDict(), kMlh);
  return engine;
}

VisitOrigin StartOrigin(int history_key_length = 7) {
  PositionHistory history;
  history.Reset(Position::FromFen(ChessBoard::kStartposFen));
  return {.key = MakeNodeKey(history, history_key_length),
          .history = std::move(history)};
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
  TwoFoldContext two_fold{};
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
        .two_fold = leaf.two_fold,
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

bool SeedNode(SearchAlgorithm& engine, NodeKey key, const NodeEval& eval,
              uint64_t reachability_fp = kWildcardReachabilityFp) {
  Metrics metrics;
  LocalMetrics local_metrics(metrics);
  return engine.PublishEvaluatedLeaf(
      {.key = key, .reachability_fp = reachability_fp}, eval, local_metrics);
}

bool PublishLeaf(SearchAlgorithm& engine, const RecordedLeaf& leaf,
                 const NodeEval& eval, Metrics& metrics,
                 uint64_t reachability_fp = kWildcardReachabilityFp) {
  LocalMetrics batch_metrics(metrics);
  return engine.PublishEvaluatedLeaf({.key = leaf.key,
                                      .path = leaf.path,
                                      .reachability_fp = reachability_fp,
                                      .two_fold = leaf.two_fold},
                                     eval, batch_metrics);
}

VisitValue ValueForLeafDepth(VisitValue target_value, size_t extra_plies) {
  return {.q = (extra_plies % 2 == 0) ? target_value.q : -target_value.q,
          .d = target_value.d,
          .m = target_value.m - static_cast<float>(extra_plies)};
}

bool PublishLeafValue(SearchAlgorithm& engine, const RecordedLeaf& leaf,
                      VisitValue value, Metrics& metrics,
                      TerminalKind terminal = TerminalKind::kNonTerminal,
                      uint64_t reachability_fp = kWildcardReachabilityFp) {
  NodeEval eval;
  eval.terminal = terminal;
  eval.leaf = value;
  if (terminal == TerminalKind::kNonTerminal) {
    eval.moves = leaf.eval.moves;
    eval.priors.assign(eval.moves.size(),
                       eval.moves.empty() ? 0.0f : 1.0f / eval.moves.size());
  }
  return PublishLeaf(engine, leaf, eval, metrics, reachability_fp);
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
  EXPECT_FALSE(params.sticky_endgames);
  EXPECT_EQ(params.prior_damping.beta, defaults.prior_damping.beta);
  EXPECT_EQ(params.prior_damping.margin, defaults.prior_damping.margin);
  EXPECT_EQ(params.prior_damping.min_visits, defaults.prior_damping.min_visits);
  EXPECT_EQ(params.prior_damping.ramp_k, defaults.prior_damping.ramp_k);
  EXPECT_EQ(params.prior_damping.floor, defaults.prior_damping.floor);
  EXPECT_TRUE(params.uncertainty_weighting.enabled);
  EXPECT_EQ(params.uncertainty_weighting.mid_point,
            defaults.uncertainty_weighting.mid_point);
  EXPECT_EQ(params.uncertainty_weighting.minus_exponent,
            defaults.uncertainty_weighting.minus_exponent);
  EXPECT_EQ(params.uncertainty_weighting.scale,
            defaults.uncertainty_weighting.scale);
  EXPECT_EQ(params.uncertainty_weighting.base,
            defaults.uncertainty_weighting.base);
  EXPECT_EQ(params.uncertainty_weighting.cap,
            defaults.uncertainty_weighting.cap);
  EXPECT_EQ(params.implicit_minimax.alpha, defaults.implicit_minimax.alpha);
  EXPECT_EQ(params.implicit_minimax.min_visits,
            defaults.implicit_minimax.min_visits);
  EXPECT_EQ(params.implicit_minimax.lcb_z, defaults.implicit_minimax.lcb_z);
}

TEST(Lc5PuctTest, OptionsReachParams) {
  OptionsParser parser;
  PopulatePolicyOptions(&parser);
  parser.SetUciOption("CPuct", "3");
  parser.SetUciOption("FpuStrategy", "absolute");
  parser.SetUciOption("MovesLeft", "true");
  parser.SetUciOption("MovesLeftSlope", "0.01");
  parser.SetUciOption("StickyEndgames", "true");
  parser.SetUciOption("PriorDampBeta", "12.5");
  parser.SetUciOption("PriorDampMargin", "0.15");
  parser.SetUciOption("PriorDampMinVisits", "16");
  parser.SetUciOption("PriorDampRampK", "32");
  parser.SetUciOption("PriorDampFloor", "0.1");
  parser.SetUciOption("UseUncertaintyWeighting", "false");
  parser.SetUciOption("UncertaintyWeightingMidPoint", "0.3");
  parser.SetUciOption("UncertaintyWeightingMinusExponent", "40");
  parser.SetUciOption("UncertaintyWeightingScale", "0.8");
  parser.SetUciOption("UncertaintyWeightingBase", "0.4");
  parser.SetUciOption("UncertaintyWeightingCap", "1.5");
  parser.SetUciOption("ImplicitMinimaxAlpha", "0.25");
  parser.SetUciOption("ImplicitMinimaxMinVisits", "24");
  parser.SetUciOption("ImplicitMinimaxLcbZ", "2.0");
  const auto params = PuctParams::FromOptions(parser.GetOptionsDict(), kMlh);
  EXPECT_EQ(params.cpuct, 3.0f);
  EXPECT_EQ(params.fpu_strategy, FpuStrategy::kAbsolute);
  EXPECT_TRUE(params.moves_left.enabled);
  EXPECT_EQ(params.moves_left.slope, 0.01f);
  EXPECT_TRUE(params.sticky_endgames);
  EXPECT_EQ(params.prior_damping.beta, 12.5f);
  EXPECT_EQ(params.prior_damping.margin, 0.15f);
  EXPECT_EQ(params.prior_damping.min_visits, 16);
  EXPECT_EQ(params.prior_damping.ramp_k, 32.0f);
  EXPECT_EQ(params.prior_damping.floor, 0.1f);
  EXPECT_FALSE(params.uncertainty_weighting.enabled);
  EXPECT_FLOAT_EQ(params.uncertainty_weighting.mid_point, 0.3f);
  EXPECT_FLOAT_EQ(params.uncertainty_weighting.minus_exponent, 40.0f);
  EXPECT_FLOAT_EQ(params.uncertainty_weighting.scale, 0.8f);
  EXPECT_FLOAT_EQ(params.uncertainty_weighting.base, 0.4f);
  EXPECT_FLOAT_EQ(params.uncertainty_weighting.cap, 1.5f);
  EXPECT_EQ(params.implicit_minimax.alpha, 0.25f);
  EXPECT_EQ(params.implicit_minimax.min_visits, 24);
  EXPECT_EQ(params.implicit_minimax.lcb_z, 2.0f);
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
// each and `bounds`, in the node's frame. `priors`, if given, must be in
// non-increasing order so `Node(eval)` does not reorder edges relative to
// `bounds`.
Node MakeBoundedNode(size_t edges, std::vector<GameResultBounds> bounds,
                     std::initializer_list<float> priors = {}) {
  NodeEval eval;
  eval.moves.reserve(edges);
  eval.priors.reserve(edges);
  for (size_t i = 0; i < edges; ++i) {
    eval.moves.push_back(M(File::FromIdx(i), File::FromIdx(i)));
    eval.priors.push_back(priors.size() > i ? priors.begin()[i] : 1.0f / edges);
  }
  EXPECT_TRUE(absl::c_is_sorted(eval.priors, std::greater<>{}));
  Node node(eval);
  node.stats.visits = 1 + static_cast<uint32_t>(bounds.size());
  node.GrowTried(bounds.size());
  for (size_t i = 0; i < bounds.size(); ++i) {
    node.tried_stats(i) = {.visits = 1,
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
  TestPolicy::TightenEdgeBounds(parent, parent.tried_stats(0), from_child);
  EXPECT_EQ(parent.tried()[0].stats.bounds, WithPlies(kWin, 1));
  EXPECT_EQ(parent.stats.bounds, WithPlies(kWin, 1));
  EXPECT_EQ(parent.stats.bounds.Parent(), WithPlies(kLoss, 2));
}

TEST(Lc5PuctTest, NodeProvesBoundsFromItsEdges) {
  const auto prove = [](size_t edges, std::vector<GameResultBounds> bounds) {
    // Re-sends the last edge's bounds as a change.
    Node node = MakeBoundedNode(edges, bounds);
    ValueStats& last_edge_stats = node.tried_stats(bounds.size() - 1);
    const GameResultBounds last = last_edge_stats.bounds;
    last_edge_stats.bounds = {};
    TestPolicy::TightenEdgeBounds(node, last_edge_stats, last);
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
  ValueStats& edge_stats = node.tried_stats(0);
  TestPolicy::TightenEdgeBounds(node, edge_stats, WithPlies(kWin, 3));
  EXPECT_EQ(edge_stats.bounds, WithPlies(kWin, 3));
  EXPECT_EQ(node.stats.bounds, WithPlies(kWin, 3));

  // Unproven bounds and longer mates do not loosen an existing proof.
  TestPolicy::TightenEdgeBounds(node, edge_stats, GameResultBounds{});
  TestPolicy::TightenEdgeBounds(node, edge_stats, WithPlies(kWin, 5));
  EXPECT_EQ(edge_stats.bounds, WithPlies(kWin, 3));
  EXPECT_EQ(node.stats.bounds, WithPlies(kWin, 3));

  // A shorter mate still tightens the proof.
  TestPolicy::TightenEdgeBounds(node, edge_stats, WithPlies(kWin, 1));
  EXPECT_EQ(edge_stats.bounds, WithPlies(kWin, 1));
  EXPECT_EQ(node.stats.bounds, WithPlies(kWin, 1));

  // Contradictory incoming bounds do not overwrite an existing proof.
  TestPolicy::TightenEdgeBounds(node, edge_stats, WithPlies(kLoss, 1));
  TestPolicy::TightenEdgeBounds(node, edge_stats, kDraw);
  EXPECT_EQ(edge_stats.bounds, WithPlies(kWin, 1));
  EXPECT_EQ(node.stats.bounds, WithPlies(kWin, 1));

  // Proven losses are also monotonic: unproven, longer, and contradictory
  // bounds are ignored, while shorter loss plies tighten the edge bound.
  Node loss_node = MakeBoundedNode(1, {GameResultBounds{}});
  ValueStats& loss_stats = loss_node.tried_stats(0);
  TestPolicy::TightenEdgeBounds(loss_node, loss_stats, WithPlies(kLoss, 5));
  EXPECT_EQ(loss_stats.bounds, WithPlies(kLoss, 5));
  EXPECT_EQ(loss_node.stats.bounds, WithPlies(kLoss, 5));

  TestPolicy::TightenEdgeBounds(loss_node, loss_stats, GameResultBounds{});
  TestPolicy::TightenEdgeBounds(loss_node, loss_stats, WithPlies(kLoss, 7));
  TestPolicy::TightenEdgeBounds(loss_node, loss_stats, WithPlies(kWin, 1));
  EXPECT_EQ(loss_stats.bounds, WithPlies(kLoss, 5));
  EXPECT_EQ(loss_node.stats.bounds, WithPlies(kLoss, 5));

  TestPolicy::TightenEdgeBounds(loss_node, loss_stats, WithPlies(kLoss, 3));
  EXPECT_EQ(loss_stats.bounds, WithPlies(kLoss, 3));
  EXPECT_EQ(loss_node.stats.bounds, WithPlies(kLoss, 3));
}

TEST(Lc5PuctTest, MakeInsertedLeafBackupBuildsParentFrameForAllTerminals) {
  auto disabled = TestParams();
  disabled.uncertainty_weighting.enabled = false;
  const auto non_terminal = TestPolicy::MakeInsertedLeafBackup(
      {.terminal = TerminalKind::kNonTerminal,
       .leaf = {.q = 0.25f, .d = 0.5f, .m = 4.0f},
       .moves = {},
       .priors = {}},
      disabled);
  EXPECT_FLOAT_EQ(non_terminal.value.q, -0.25f);
  EXPECT_FLOAT_EQ(non_terminal.value.d, 0.5f);
  EXPECT_FLOAT_EQ(non_terminal.value.m, 5.0f);
  EXPECT_EQ(non_terminal.bounds, GameResultBounds{});
  EXPECT_EQ(non_terminal.child_visits, 1u);
  EXPECT_FLOAT_EQ(non_terminal.weight, 1.0f);
  EXPECT_FALSE(non_terminal.is_repetition);

  const auto checkmate = TestPolicy::MakeInsertedLeafBackup(
      {.terminal = TerminalKind::kCheckmate,
       .leaf = TerminalValue(TerminalKind::kCheckmate),
       .moves = {},
       .priors = {}},
      disabled);
  EXPECT_FLOAT_EQ(checkmate.value.q, 1.0f);
  EXPECT_FLOAT_EQ(checkmate.value.d, 0.0f);
  EXPECT_FLOAT_EQ(checkmate.value.m, 1.0f);
  EXPECT_EQ(checkmate.bounds, WithPlies(kWin, 1));
  EXPECT_EQ(checkmate.child_visits, 1u);
  EXPECT_FLOAT_EQ(checkmate.weight, 1.0f);
  EXPECT_FALSE(checkmate.is_repetition);

  const auto stalemate = TestPolicy::MakeInsertedLeafBackup(
      {.terminal = TerminalKind::kStalemate,
       .leaf = TerminalValue(TerminalKind::kStalemate),
       .moves = {},
       .priors = {}},
      disabled);
  EXPECT_FLOAT_EQ(stalemate.value.q, 0.0f);
  EXPECT_FLOAT_EQ(stalemate.value.d, 1.0f);
  EXPECT_FLOAT_EQ(stalemate.value.m, 1.0f);
  EXPECT_EQ(stalemate.bounds, WithPlies(kDraw, 1));
  EXPECT_FALSE(stalemate.is_repetition);

  const auto repetition = TestPolicy::MakeInsertedLeafBackup(
      {.terminal = TerminalKind::kRepetition,
       .leaf = TerminalValue(TerminalKind::kRepetition),
       .moves = {},
       .priors = {}},
      disabled);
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
  node.tried_stats(0).q = 0.5f;
  node.tried_stats(1).q = 0.0f;
  EXPECT_EQ(PickOneEdge(node, params), 0u);
  params.sticky_endgames = true;
  EXPECT_EQ(PickOneEdge(node, params), 1u);

  // Edge B's Q -0.5 is clamped to its lower bound 0, which beats A's -0.1
  // (equal priors and visits, so U ties).
  node = MakeBoundedNode(
      2, {GameResultBounds{}, GameResultBounds{.lower = 0, .upper = 1}});
  node.tried_stats(0).q = -0.1f;
  node.tried_stats(1).q = -0.5f;
  EXPECT_EQ(PickOneEdge(node, params), 1u);
  params.sticky_endgames = false;
  EXPECT_EQ(PickOneEdge(node, params), 0u);
}

TEST(Lc5PuctTest, StickyGetBestMovePrefersShortWinsAndLongLosses) {
  auto params = TestParams();
  params.sticky_endgames = true;
  // A proven win with fewer visits beats a more-visited unknown edge.
  Node node = MakeBoundedNode(2, {GameResultBounds{}, WithPlies(kWin, 5)});
  node.tried_stats(0).visits = 10;
  EXPECT_EQ(TestPolicy::GetBestMove(node, params), node.edges()[1].move);
  EXPECT_EQ(TestPolicy::GetBestMove(node, TestParams()), node.edges()[0].move);
  // Of two proven wins, the shorter one.
  node = MakeBoundedNode(2, {WithPlies(kWin, 5), WithPlies(kWin, 3)});
  node.tried_stats(0).visits = 10;
  EXPECT_EQ(TestPolicy::GetBestMove(node, params), node.edges()[1].move);
  // A proven loss is chosen only if all edges lose; then the longest.
  node = MakeBoundedNode(2, {WithPlies(kLoss, 1), GameResultBounds{}});
  node.tried_stats(0).visits = 10;
  EXPECT_EQ(TestPolicy::GetBestMove(node, params), node.edges()[1].move);
  node = MakeBoundedNode(2, {WithPlies(kLoss, 1)});
  node.tried_stats(0).visits = 10;
  EXPECT_EQ(TestPolicy::GetBestMove(node, params), node.edges()[1].move);
  node = MakeBoundedNode(2, {WithPlies(kLoss, 1), WithPlies(kLoss, 3)});
  node.tried_stats(0).visits = 10;
  EXPECT_EQ(TestPolicy::GetBestMove(node, params), node.edges()[1].move);

  // Equal visits: proven draw clamps noisy positive Q to 0 so an unproven
  // positive edge wins; partially bounded {0, 1} beats {-1, 0} after clamping.
  node = MakeBoundedNode(2, {kDraw, GameResultBounds{}});
  node.tried_stats(0).q = 0.5f;
  node.tried_stats(1).q = 0.2f;
  EXPECT_EQ(TestPolicy::GetBestMove(node, params), node.edges()[1].move);
  EXPECT_EQ(TestPolicy::GetBestMove(node, TestParams()), node.edges()[0].move);

  node = MakeBoundedNode(2, {GameResultBounds{.lower = -1, .upper = 0},
                             GameResultBounds{.lower = 0, .upper = 1}});
  node.tried_stats(0).q = 0.5f;  // Clamps to 0.0.
  node.tried_stats(1).q = 0.1f;  // Stays 0.1.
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

  auto no_sticky = params;
  no_sticky.sticky_endgames = false;

  // High-prior proven-lost edge A would outscore unproven edge B under raw
  // PUCT (-1.0 + U_A > -0.95 + U_B), yet must be skipped when a non-lost edge
  // exists (both for unlimited playouts and under root smart pruning).
  Node node = MakeBoundedNode(2, {kLoss, GameResultBounds{}}, {0.95f, 0.05f});
  node.stats.visits = 7;
  node.tried_stats(0).visits = 1;
  node.tried_stats(0).q = -1.0f;
  node.tried_stats(1).visits = 5;
  node.tried_stats(1).q = -0.95f;
  EXPECT_EQ(PickOneEdge(node, params), 1u);
  EXPECT_EQ(PickOneEdge(node, no_sticky), 0u);

  // Root smart pruning: heavily visited proven-lost edge 0 meets
  // min_visits_required (15) and has higher prior (0.8 vs 0.1), yet is skipped
  // in favor of non-lost best edge 1 while edge 2 (visits 2 < 15) is pruned.
  Node root = MakeBoundedNode(
      3, {kLoss, GameResultBounds{}, GameResultBounds{}}, {0.8f, 0.1f, 0.1f});
  root.stats.visits = 41;
  root.tried_stats(0).visits = 18;
  root.tried_stats(0).q = -1.0f;
  root.tried_stats(1).visits = 20;
  root.tried_stats(1).q = -0.95f;
  root.tried_stats(2).visits = 2;
  root.tried_stats(2).q = -0.95f;
  EXPECT_EQ(PickOneEdge(root, params, /*remaining_playouts=*/5), 1u);
  EXPECT_EQ(PickOneEdge(root, no_sticky, /*remaining_playouts=*/5), 0u);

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
  node.tried_stats(2) = {.visits = 1, .q = -0.9f};
  EXPECT_EQ(TestPolicy::GetBestMove(node, TestParams()), node.edges()[2].move);

  node.tried_stats(1) = {.visits = 2, .q = -0.5f};
  node.tried_stats(2) = {.visits = 2, .q = 0.1f};
  EXPECT_EQ(TestPolicy::GetBestMove(node, TestParams()), node.edges()[2].move);

  node.tried_stats(1).q = 0.1f;
  EXPECT_EQ(TestPolicy::GetBestMove(node, TestParams()), node.edges()[1].move);

  node.tried_stats(0) = {.visits = 3, .q = -1.0f};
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

  // Reusing `ThinkingInfo` on a zero-visit node clears stale eval fields while
  // preserving caller-owned fields.
  info.mate = 3;
  info.nodes = 42;
  info.depth = 7;
  describe({}, info);
  EXPECT_EQ(info.score, std::nullopt);
  EXPECT_EQ(info.mate, std::nullopt);
  EXPECT_EQ(info.wdl, std::nullopt);
  EXPECT_EQ(info.nodes, 42);
  EXPECT_EQ(info.depth, 7);

  // Missing root in SearchAlgorithm::FillThinkingInfo also clears stale eval
  // fields and PV while preserving caller-owned fields.
  auto engine = MakeConfiguredEngine("puct-dag");
  const VisitOrigin missing_root = StartOrigin();
  info.score = 123;
  info.mate = 2;
  info.wdl = ThinkingInfo::WDL{.w = 600, .d = 300, .l = 100};
  info.pv = {Move::White({kFileE, kRank2}, {kFileE, kRank4})};
  info.nodes = 99;
  info.depth = 5;
  engine->FillThinkingInfo(missing_root, info);
  EXPECT_EQ(info.score, std::nullopt);
  EXPECT_EQ(info.mate, std::nullopt);
  EXPECT_EQ(info.wdl, std::nullopt);
  EXPECT_TRUE(info.pv.empty());
  EXPECT_EQ(info.nodes, 99);
  EXPECT_EQ(info.depth, 5);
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
    EXPECT_TRUE(SeedNode(*engine, root.key,
                         {.leaf = {.q = 0.8f},
                          .moves = {move_a, move_b},
                          .priors = {0.5f, 0.3f}}));
    EXPECT_TRUE(
        SeedNode(*engine, child_a.key,
                 {.leaf = {.q = -0.8f}, .moves = {reply}, .priors = {1.0f}}));
    for (int i = 0; i < 3; ++i) {
      const auto batch = GatherOne(*engine, root, metrics);
      if (!batch.leaves.empty()) {
        const auto& leaf = batch.leaves[0];
        EXPECT_TRUE(PublishLeafValue(
            *engine, leaf, ValueForLeafDepth({.q = 0.8f}, leaf.path.size() - 2),
            metrics));
      }
    }
    // Shift child_a independently (transposition work) to -0.05 -> +0.05 for
    // root.
    for (int i = 0; i < 5; ++i) {
      const auto batch = GatherOne(*engine, child_a, metrics);
      EXPECT_EQ(batch.leaves.size(), 1u);
      const auto& leaf = batch.leaves[0];
      EXPECT_TRUE(PublishLeafValue(
          *engine, leaf, ValueForLeafDepth({.q = -0.4f}, leaf.path.size() - 1),
          metrics));
    }
    {
      const auto batch = GatherOne(*engine, root, metrics);
      if (!batch.leaves.empty()) {
        const auto& leaf = batch.leaves[0];
        EXPECT_TRUE(PublishLeafValue(
            *engine, leaf,
            ValueForLeafDepth({.q = -0.4f}, leaf.path.size() - 2), metrics));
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
    EXPECT_TRUE(
        SeedNode(*engine, root.key,
                 {.leaf = {.q = 0.0f}, .moves = {move_a}, .priors = {1.0f}}));
    // Child starts at -0.8 (which is +0.8 for root) via its own evaluation,
    // representing knowledge learned without traversing root's edge.
    EXPECT_TRUE(
        SeedNode(*engine, child.key,
                 {.leaf = {.q = -0.8f}, .moves = {reply}, .priors = {1.0f}}));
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
    EXPECT_TRUE(
        PublishLeafValue(*engine, batch.leaves[0], {.q = 0.0f}, metrics));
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
    EXPECT_TRUE(SeedNode(*engine, root.key,
                         {.moves = {move_a, move_b}, .priors = {0.5f, 0.5f}}));
    EXPECT_TRUE(SeedNode(*engine, child.key,
                         {.terminal = TerminalKind::kCheckmate,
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
  const auto child_replies =
      child.history.Last().GetBoard().GenerateLegalMoves();
  const Move reply_0 = child_replies[0];
  const Move reply_1 = child_replies[1];
  const uint64_t root_fp =
      MakeReachabilityFingerprint(root.history.Last().GetBoard());
  const uint64_t child_fp =
      MakeReachabilityFingerprint(child.history.Last().GetBoard());
  Metrics metrics;

  for (const std::string_view name : {"puct", "puct-dag"}) {
    SCOPED_TRACE(name);
    auto engine = MakeConfiguredEngine(name, /*sticky_endgames=*/true);
    ASSERT_TRUE(SeedNode(*engine, root.key,
                         {.moves = {move_a, move_b}, .priors = {0.5f, 0.5f}}));
    ASSERT_TRUE(SeedNode(*engine, child.key,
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
    const EvictionResult evicted =
        engine->EvictUnreachable(root.key, child_fp, is_stopping);
    ASSERT_EQ(evicted.evicted_count, 1u);
    EXPECT_TRUE(evicted.is_completed);
    ASSERT_TRUE(SeedNode(*engine, child.key,
                         {.leaf = {.q = 0.0f},
                          .moves = {reply_0, reply_1},
                          .priors = {0.5f, 0.5f}}));

    for (const TerminalKind terminal :
         {TerminalKind::kRepetition, TerminalKind::kNonTerminal}) {
      const auto batch = GatherOne(*engine, root, metrics);
      ASSERT_EQ(batch.leaves.size(), 1u);
      ASSERT_TRUE(PublishLeafValue(*engine, batch.leaves[0], {.q = 0.0f},
                                   metrics, terminal));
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
  const VisitOrigin root = StartOrigin(/*history_key_length=*/0);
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
  ASSERT_TRUE(
      SeedNode(*engine, root.key,
               {.leaf = {.q = 0.8f}, .moves = {move_a}, .priors = {1.0f}}));
  ASSERT_TRUE(SeedNode(
      *engine, child.key,
      {.leaf = {.q = -0.8f}, .moves = {reply}, .priors = {1.0f}}, root_fp));
  // Build 10 visits at +0.8 for root.
  for (int i = 0; i < 10; ++i) {
    const auto batch = GatherOne(*engine, root, metrics);
    if (!batch.leaves.empty()) {
      const auto& leaf = batch.leaves[0];
      ASSERT_TRUE(PublishLeafValue(
          *engine, leaf, ValueForLeafDepth({.q = 0.8f}, leaf.path.size() - 2),
          metrics, TerminalKind::kNonTerminal, root_fp));
    }
  }
  ThinkingInfo before;
  engine->FillThinkingInfo(root, before);
  ASSERT_GT(before.score.value_or(0), CentipawnsFromQ(0.75f));

  // Evict child, then re-materialize it with an extreme opposite raw eval (+0.9
  // -> -0.9 for root). Both visit #1 (insert) and visit #2 (child_visits=2 <=
  // edge_visits/2=5) must blend incrementally, keeping root score strongly > 0.
  const std::atomic<bool> is_stopping{false};
  const EvictionResult evicted =
      engine->EvictUnreachable(root.key, child_fp, is_stopping);
  ASSERT_GE(evicted.evicted_count, 1u);
  EXPECT_TRUE(evicted.is_completed);
  ASSERT_FALSE(engine->GetNodeSummary(child.key).materialized);
  const auto b1 = GatherOne(*engine, root, metrics);
  ASSERT_EQ(b1.leaves.size(), 1u);
  ASSERT_TRUE(PublishLeaf(
      *engine, b1.leaves[0],
      {.leaf = {.q = 0.9f}, .moves = {reply}, .priors = {1.0f}}, metrics));

  const auto b2 = GatherOne(*engine, root, metrics);
  ASSERT_EQ(b2.leaves.size(), 1u);
  ASSERT_TRUE(PublishLeafValue(*engine, b2.leaves[0], {.q = -0.9f}, metrics));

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
  ASSERT_TRUE(
      SeedNode(*engine, p1.key,
               {.leaf = {.q = 0.0f}, .moves = {kg1_kg2}, .priors = {1.0f}}));
  ASSERT_TRUE(
      SeedNode(*engine, p2.key,
               {.leaf = {.q = 0.0f}, .moves = {kh2_kg2}, .priors = {1.0f}}));
  ASSERT_TRUE(SeedNode(*engine, shared.key,
                       {.leaf = {.q = -0.2f, .m = 4.0f},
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
  ASSERT_TRUE(PublishLeafValue(*engine, tiny_p2.leaves[0],
                               {.q = 0.21f, .m = 3.0f}, metrics));

  const auto below_thresh = GatherOne(*engine, p1, metrics);
  ASSERT_EQ(below_thresh.leaves.size(), 1u);
  EXPECT_GE(below_thresh.leaves[0].path.size(), 2u);
  engine->CancelPath(below_thresh.leaves[0].path);

  // 3. Shift `shared` via p2 by >= 0.01 Q (5 visits at grandchild +0.9 -> -0.9
  // at `shared`): p1 short-circuits once in 0 evals, then descends next visit.
  for (int i = 0; i < 5; ++i) {
    const auto b = GatherOne(*engine, p2, metrics);
    ASSERT_EQ(b.leaves.size(), 1u);
    const auto& leaf = b.leaves[0];
    ASSERT_TRUE(PublishLeafValue(
        *engine, leaf,
        ValueForLeafDepth({.q = 0.9f, .m = 3.0f}, leaf.path.size() - 2),
        metrics));
  }
  const uint64_t shared_visits_before =
      engine->GetNodeSummary(shared.key).visits;
  const auto q_refresh = GatherOne(*engine, p1, metrics);
  ASSERT_TRUE(q_refresh.leaves.empty());
  EXPECT_EQ(q_refresh.out_of_order_completed_count, 1u);
  EXPECT_EQ(engine->GetNodeSummary(shared.key).visits, shared_visits_before);

  const auto after_q_refresh = GatherOne(*engine, p1, metrics);
  ASSERT_EQ(after_q_refresh.leaves.size(), 1u);
  EXPECT_GE(after_q_refresh.leaves[0].path.size(), 2u);
  engine->CancelPath(after_q_refresh.leaves[0].path);

  // 4. D-only divergence (|d_diff| >= 0.01) and M-only divergence (|m_diff| >=
  // 2.0) also short-circuit once and descend on the next visit.
  const float current_shared_q = (-0.2f - 0.21f + 5.0f * -0.9f) / 7.0f;
  const auto d_shift = GatherOne(*engine, p2, metrics);
  ASSERT_EQ(d_shift.leaves.size(), 1u);
  ASSERT_TRUE(PublishLeafValue(
      *engine, d_shift.leaves[0],
      ValueForLeafDepth({.q = -current_shared_q, .d = 0.40f, .m = 3.0f},
                        d_shift.leaves[0].path.size() - 2),
      metrics));
  const auto d_refresh = GatherOne(*engine, p1, metrics);
  ASSERT_TRUE(d_refresh.leaves.empty());
  EXPECT_EQ(d_refresh.out_of_order_completed_count, 1u);

  const auto m_shift = GatherOne(*engine, p2, metrics);
  ASSERT_EQ(m_shift.leaves.size(), 1u);
  ASSERT_TRUE(PublishLeafValue(
      *engine, m_shift.leaves[0],
      ValueForLeafDepth({.q = -current_shared_q, .d = 0.05f, .m = 40.0f},
                        m_shift.leaves[0].path.size() - 2),
      metrics));
  const auto m_refresh = GatherOne(*engine, p1, metrics);
  ASSERT_TRUE(m_refresh.leaves.empty());
  EXPECT_EQ(m_refresh.out_of_order_completed_count, 1u);

  // 5. Concurrent `in_flight == 0` guard: while `in_flight_1` holds a
  // reservation on `p1 -> shared`, even after `shared` diverges via `p2`, a
  // second concurrent visit `in_flight_2` on `p1 -> shared` sees in_flight > 0
  // and descends rather than issuing a redundant short-circuit.
  const auto in_flight_1 = GatherOne(*engine, p1, metrics);
  ASSERT_EQ(in_flight_1.leaves.size(), 1u);
  EXPECT_GE(in_flight_1.leaves[0].path.size(), 2u);

  for (int i = 0; i < 4; ++i) {
    const auto b = GatherOne(*engine, p2, metrics);
    ASSERT_EQ(b.leaves.size(), 1u);
    const auto& leaf = b.leaves[0];
    ASSERT_TRUE(PublishLeafValue(
        *engine, leaf,
        ValueForLeafDepth({.q = -0.9f, .m = 3.0f}, leaf.path.size() - 2),
        metrics));
  }

  const auto in_flight_2 = GatherOne(*engine, p1, metrics);
  ASSERT_EQ(in_flight_2.leaves.size(), 1u);
  EXPECT_GE(in_flight_2.leaves[0].path.size(), 2u);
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
    ASSERT_TRUE(SeedNode(*bounds_engine, p1.key,
                         {.moves = {kg1_kg2}, .priors = {1.0f}}));
    ASSERT_TRUE(SeedNode(*bounds_engine, p2.key,
                         {.moves = {kh2_kg2}, .priors = {1.0f}}));
    ASSERT_TRUE(SeedNode(*bounds_engine, shared.key,
                         {.leaf = {.q = -1.0f, .m = 1.0f},
                          .moves = {shared_reply},
                          .priors = {1.0f}}));
    ASSERT_TRUE(SeedNode(*bounds_engine, mate_leaf.key,
                         {.terminal = TerminalKind::kCheckmate,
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
  const VisitOrigin root = StartOrigin(/*history_key_length=*/0);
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
      SeedNode(*engine, root.key, {.moves = {move_a}, .priors = {1.0f}}));
  ASSERT_TRUE(SeedNode(*engine, child.key, {.moves = {reply}, .priors = {1.0f}},
                       root_fp));
  ASSERT_TRUE(SeedNode(*engine, mate_leaf.key,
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
  const EvictionResult evicted =
      engine->EvictUnreachable(root.key, child_fp, is_stopping);
  ASSERT_EQ(evicted.evicted_count, 2u);
  EXPECT_TRUE(evicted.is_completed);
  ASSERT_TRUE(
      SeedNode(*engine, child.key,
               {.leaf = {.q = 0.0f}, .moves = {reply}, .priors = {1.0f}}));

  const auto after_evict = GatherOne(*engine, root, metrics);
  ASSERT_EQ(after_evict.leaves.size(), 1u);
  EXPECT_EQ(after_evict.leaves[0].path.size(), 2u);
  ASSERT_TRUE(
      PublishLeafValue(*engine, after_evict.leaves[0], {.q = 0.0f}, metrics));
  EXPECT_TRUE(engine->GetNodeSummary(root.key).decided);

  // Push `child.visits` above `edge.visits` via another path with shifted Q:
  // `root` refreshes Q once without losing its proven bound, and on the next
  // visit (where Q/D/M match and `child.visits == 6 > edge.visits == 4`, with
  // looser `child` bounds than `edge`) descends without spinning.
  for (int i = 0; i < 4; ++i) {
    const auto other = GatherOne(*engine, child, metrics);
    ASSERT_EQ(other.leaves.size(), 1u);
    const auto& leaf = other.leaves[0];
    ASSERT_TRUE(PublishLeafValue(
        *engine, leaf, ValueForLeafDepth({.q = 0.5f}, leaf.path.size() - 1),
        metrics));
  }
  const auto q_sync = GatherOne(*engine, root, metrics);
  ASSERT_TRUE(q_sync.leaves.empty());
  EXPECT_EQ(q_sync.out_of_order_completed_count, 1u);
  EXPECT_TRUE(engine->GetNodeSummary(root.key).decided);

  const auto descend = GatherOne(*engine, root, metrics);
  ASSERT_EQ(descend.leaves.size(), 1u);
  EXPECT_GE(descend.leaves[0].path.size(), 2u);
  ASSERT_TRUE(PublishLeafValue(
      *engine, descend.leaves[0],
      ValueForLeafDepth({.q = 0.5f}, descend.leaves[0].path.size() - 2),
      metrics));
  EXPECT_TRUE(engine->GetNodeSummary(root.key).decided);
}

TEST(Lc5PuctTest, PuctDagBackupThroughEdgePreservesMeanWithoutDrift) {
  // Repeated DAG-swap backups through a high-visit edge must stay free of
  // float32 catastrophic cancellation drift in Q and D. Irreversible pawn moves
  // (`1. e4 e5 2. d4`) and full history keys ensure all 10,000 leaves under
  // `mid` are distinct, non-repeating positions.
  PositionHistory top_h;
  top_h.Reset(Position::FromFen(ChessBoard::kStartposFen));
  const Move m1 = Move::White({kFileE, kRank2}, {kFileE, kRank4});
  PositionHistory root_h = top_h;
  root_h.Append(m1);
  const Move m2 = Move::White({kFileE, kRank2}, {kFileE, kRank4});
  PositionHistory mid_h = root_h;
  mid_h.Append(m2);
  const Move m3 = Move::White({kFileD, kRank2}, {kFileD, kRank4});

  const VisitOrigin top{.key = MakeNodeKey(top_h, 7), .history = top_h};
  const NodeKey root_key = MakeNodeKey(root_h, 7);
  const NodeKey mid_key = MakeNodeKey(mid_h, 7);

  auto engine = MakeConfiguredEngine("puct-dag", /*sticky_endgames=*/false,
                                     /*history_key_length=*/7);
  constexpr float kQ = 0.7f;
  constexpr float kD = 0.3f;
  ASSERT_TRUE(SeedNode(*engine, top.key,
                       {.leaf = {.q = kQ, .d = kD, .m = 22.0f},
                        .moves = {m1},
                        .priors = {1.0f}}));
  ASSERT_TRUE(SeedNode(*engine, root_key,
                       {.leaf = {.q = -kQ, .d = kD, .m = 21.0f},
                        .moves = {m2},
                        .priors = {1.0f}}));
  ASSERT_TRUE(SeedNode(*engine, mid_key,
                       {.leaf = {.q = kQ, .d = kD, .m = 20.0f},
                        .moves = {m3},
                        .priors = {1.0f}}));

  Metrics metrics;
  auto gatherer = engine->CreateBatchGatherer(top);
  const BatchGatherConfig single_config{
      .target_batch_size = 1,
      .max_out_of_order_count = 1,
      .visit_budget_remaining = 1,
  };

  // Sync top -> root and root -> mid first via DAG TT short-circuit.
  for (int i = 0; i < 2; ++i) {
    RecordingLeafSink sink;
    const BatchGatherStats stats =
        gatherer->GatherBatch(single_config, sink, metrics);
    ASSERT_TRUE(sink.leaves.empty());
    ASSERT_EQ(stats.out_of_order_completed_count, 1u);
  }

  // Run 10,000 full visits through top -> root -> mid -> subtree. Each visit
  // publishes a leaf and performs a DAG swap at `mid`, `root`, and `top`.
  constexpr int kVisitsCount = 10'000;
  int published_count = 0;
  while (published_count < kVisitsCount) {
    const size_t batch_size =
        static_cast<size_t>(std::min(64, kVisitsCount - published_count));
    RecordingLeafSink sink;
    const BatchGatherStats stats =
        gatherer->GatherBatch({.target_batch_size = batch_size,
                               .max_out_of_order_count = 1,
                               .visit_budget_remaining = batch_size,
                               .max_collision_visits_count = 64},
                              sink, metrics);
    ASSERT_EQ(stats.out_of_order_completed_count, 0u);
    ASSERT_FALSE(sink.leaves.empty());
    for (const auto& leaf : sink.leaves) {
      ASSERT_GE(leaf.path.size(), 3u);
      ASSERT_FALSE(leaf.two_fold.first_step_index.has_value());
      ASSERT_TRUE(
          PublishLeafValue(*engine, leaf,
                           ValueForLeafDepth({.q = -kQ, .d = kD, .m = 19.0f},
                                             leaf.path.size() - 3),
                           metrics));
      ++published_count;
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
    gatherer->GatherBatch(single_config, sink, metrics);
    ASSERT_EQ(sink.leaves.size(), 1u);
    const auto& leaf = sink.leaves[0];
    ASSERT_GE(leaf.path.size(), 3u);
    ASSERT_TRUE(
        PublishLeafValue(*engine, leaf,
                         ValueForLeafDepth({.q = 1.0f, .d = 0.0f, .m = 19.0f},
                                           leaf.path.size() - 3),
                         metrics));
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
    ASSERT_TRUE(SeedNode(*engine, root.key,
                         {.moves = {move_a, move_b}, .priors = {0.8f, 0.2f}}));
    // Materialize child_a and give reply_0 3 visits (the third bad, lowering
    // its Q) so move_a leads untried move_b by >= 3 visits at root and reply_0
    // leads untried reply_1 by 3 visits at child_a, yet PUCT at child_a prefers
    // untried reply_1 unless remaining_playouts leaked below root.
    ASSERT_TRUE(SeedNode(*engine, child_a.key,
                         {.leaf = {.q = -0.9f},
                          .moves = {reply_0, reply_1},
                          .priors = {0.8f, 0.2f}}));
    if (name == "puct-dag") {
      const auto sync = GatherOne(*engine, root, metrics);
      ASSERT_TRUE(sync.leaves.empty());
    }
    for (const float grandchild_q : {0.0f, 0.0f, 0.9f}) {
      const auto b = GatherOne(*engine, root, metrics);
      ASSERT_EQ(b.leaves.size(), 1u);
      const auto& leaf = b.leaves[0];
      ASSERT_GE(leaf.path.size(), 2u);
      ASSERT_EQ(leaf.path[0].move, move_a);
      ASSERT_EQ(leaf.path[1].move, reply_0);
      ASSERT_TRUE(PublishLeafValue(
          *engine, leaf,
          ValueForLeafDepth({.q = grandchild_q}, leaf.path.size() - 2),
          metrics));
    }

    // With remaining_playouts = 1, root prunes move_b (gap >= 3 > 1), while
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
      const auto& leaf = b.leaves[0];
      ASSERT_TRUE(PublishLeafValue(
          *engine, leaf, ValueForLeafDepth({.q = -0.9f}, leaf.path.size() - 2),
          metrics));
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
  // Use irreversible pawn moves so `root_fp` is provably unreachable from
  // `child_a_fp` when evicting the temporary subtree under `child_a`.
  const Move move_a = Move::White({kFileE, kRank2}, {kFileE, kRank4});
  const Move move_b = Move::White({kFileD, kRank2}, {kFileD, kRank4});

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
  const uint64_t root_fp =
      MakeReachabilityFingerprint(root.history.Last().GetBoard());
  const uint64_t child_a_fp =
      MakeReachabilityFingerprint(child_a.history.Last().GetBoard());
  ASSERT_TRUE(SeedNode(*engine, root.key,
                       {.moves = {move_a, move_b}, .priors = {0.8f, 0.2f}}));
  // Build move_a up to 40 visits so switching from move_a to move_b at root
  // requires ancestor collision upsizing (estimated_visits_to_change_best > 1),
  // then evict and re-materialize child_a with unvisited children.
  ASSERT_TRUE(SeedNode(*engine, child_a.key,
                       {.leaf = {.q = -0.1f},
                        .moves = {reply_0, reply_1},
                        .priors = {0.95f, 0.05f}},
                       root_fp));
  for (int i = 0; i < 40; ++i) {
    const auto b = GatherOne(*engine, root, metrics);
    if (!b.leaves.empty()) {
      const auto& leaf = b.leaves[0];
      ASSERT_TRUE(PublishLeafValue(
          *engine, leaf, ValueForLeafDepth({.q = -0.1f}, leaf.path.size() - 1),
          metrics, TerminalKind::kNonTerminal, root_fp));
    }
  }
  const std::atomic<bool> is_stopping{false};
  const EvictionResult evicted =
      engine->EvictUnreachable(root.key, child_a_fp, is_stopping);
  ASSERT_GE(evicted.evicted_count, 1u);
  EXPECT_TRUE(evicted.is_completed);
  ASSERT_TRUE(SeedNode(*engine, child_a.key,
                       {.leaf = {.q = -0.1f},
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
  EXPECT_GT(gather_metrics.collision_events_count.load(), 0u);
  EXPECT_GT(gather_metrics.collision_visits_count.load(), 0u);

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
  EXPECT_EQ(metrics.collision_events_count.load(), 0u);
  EXPECT_EQ(metrics.collision_visits_count.load(), 0u);

  // 0 clamps to 1 so terminal/proven/cached subtrees cannot stall.
  BatchGatherConfig zero_ooo_config = config;
  zero_ooo_config.max_out_of_order_count = 0;
  RecordingLeafSink zero_ooo_sink(&in_flight_keys);
  const BatchGatherStats zero_ooo_stats =
      gatherer->GatherBatch(zero_ooo_config, zero_ooo_sink, metrics);
  EXPECT_TRUE(zero_ooo_sink.leaves.empty());
  EXPECT_EQ(zero_ooo_stats.out_of_order_completed_count, 1u);
  EXPECT_EQ(engine->GetNodeSummary(root.key).visits, 6u);
  EXPECT_EQ(metrics.collision_events_count.load(), 0u);
  EXPECT_EQ(metrics.collision_visits_count.load(), 0u);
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
  ASSERT_TRUE(SeedNode(
      *engine, n0, {.leaf = {.q = 0.0f}, .moves = {w_nf3}, .priors = {1.0f}}));
  ASSERT_TRUE(SeedNode(
      *engine, n1, {.leaf = {.q = 0.0f}, .moves = {b_nf6}, .priors = {1.0f}}));
  ASSERT_TRUE(SeedNode(
      *engine, n2, {.leaf = {.q = 0.0f}, .moves = {w_ng1}, .priors = {1.0f}}));
  ASSERT_TRUE(SeedNode(
      *engine, n3, {.leaf = {.q = 0.8f}, .moves = {b_ng8}, .priors = {1.0f}}));
  ASSERT_TRUE(SeedNode(
      *engine, n4, {.leaf = {.q = 0.8f}, .moves = {w_e4}, .priors = {1.0f}}));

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
  ASSERT_TRUE(leaf1.two_fold.first_step_index.has_value());
  EXPECT_EQ(*leaf1.two_fold.first_step_index, 4u);
  EXPECT_EQ(leaf1.two_fold.cycle_plies, 4);

  ASSERT_TRUE(PublishLeafValue(*engine, leaf1, {.q = -0.8f}, metrics));
  EXPECT_EQ(metrics.two_fold_visits_count.load(), 1u);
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
    const auto& leaf = ext.leaves[0];
    ASSERT_TRUE(PublishLeafValue(
        *engine, leaf, ValueForLeafDepth({.q = -0.8f}, leaf.path.size() - 1),
        metrics));
  }
  const auto b2 = GatherOne(*engine, n0_origin, metrics);
  ASSERT_EQ(b2.leaves.size(), 1u);
  EXPECT_GE(b2.leaves[0].path.size(), 5u);
  ASSERT_TRUE(PublishLeafValue(
      *engine, b2.leaves[0],
      ValueForLeafDepth({.q = -0.8f}, b2.leaves[0].path.size() - 5), metrics));
  EXPECT_EQ(metrics.two_fold_visits_count.load(), 2u);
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
    ASSERT_TRUE(
        SeedNode(*engine, r0,
                 {.leaf = {.q = 0.0f}, .moves = {w_kg1}, .priors = {1.0f}}));
    ASSERT_TRUE(
        SeedNode(*engine, k1,
                 {.leaf = {.q = 0.0f}, .moves = {b_kb7}, .priors = {1.0f}}));
    ASSERT_TRUE(
        SeedNode(*engine, k2,
                 {.leaf = {.q = 0.0f}, .moves = {w_kh1}, .priors = {1.0f}}));
    ASSERT_TRUE(
        SeedNode(*engine, p2_key,
                 {.leaf = {.q = 0.0f}, .moves = {b_kb7_a8}, .priors = {1.0f}}));
    ASSERT_TRUE(
        SeedNode(*engine, child_rep0_key,
                 {.leaf = {.q = -0.8f}, .moves = {w_kg1}, .priors = {1.0f}}));
    ASSERT_TRUE(
        SeedNode(*engine, child_rep1_key,
                 {.leaf = {.q = -0.8f}, .moves = {w_kg1}, .priors = {1.0f}}));

    const auto publish_no_repeat = [&](const RecordedLeaf& leaf,
                                       VisitValue target, size_t base_depth) {
      NodeEval eval;
      eval.leaf = ValueForLeafDepth(target, leaf.path.size() - base_depth);
      const bool is_white_to_move = (leaf.path.size() % 2 == 1);
      for (const Move m : leaf.eval.moves) {
        const bool is_monotonic = is_white_to_move
                                      ? (m.to().file() <= m.from().file() &&
                                         m.to().rank() >= m.from().rank())
                                      : (m.to().file() >= m.from().file() &&
                                         m.to().rank() >= m.from().rank() &&
                                         m.to() != Square(kFileB, kRank2));
        if (is_monotonic) eval.moves.push_back(m);
      }
      if (eval.moves.empty()) eval.moves = leaf.eval.moves;
      eval.priors.assign(eval.moves.size(), 1.0f / eval.moves.size());
      ASSERT_TRUE(PublishLeaf(*engine, leaf, eval, metrics));
    };

    const auto sync = GatherOne(*engine, p2_origin, metrics);
    ASSERT_TRUE(sync.leaves.empty());
    for (int i = 0; i < 9; ++i) {
      const auto b = GatherOne(*engine, p2_origin, metrics);
      ASSERT_EQ(b.leaves.size(), 1u);
      ASSERT_FALSE(b.leaves[0].two_fold.first_step_index.has_value());
      publish_no_repeat(b.leaves[0], {.q = 0.8f}, /*base_depth=*/2);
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
    ASSERT_TRUE(
        PublishLeafValue(*engine, rep2.leaves[0], {.q = 0.8f}, metrics));
    EXPECT_EQ(metrics.two_fold_visits_count.load(), 1u);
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
  ASSERT_TRUE(
      SeedNode(*engine, base_key,
               {.leaf = {.q = 0.0f}, .moves = {w_kg1}, .priors = {1.0f}}));
  ASSERT_TRUE(
      SeedNode(*engine, n1_key,
               {.leaf = {.q = 0.0f}, .moves = {b_kb7}, .priors = {1.0f}}));
  ASSERT_TRUE(
      SeedNode(*engine, n2_key,
               {.leaf = {.q = 0.0f}, .moves = {w_kh1}, .priors = {1.0f}}));
  ASSERT_TRUE(
      SeedNode(*engine, parent_key,
               {.leaf = {.q = 0.0f}, .moves = {b_kb7_a8}, .priors = {1.0f}}));
  ASSERT_TRUE(
      SeedNode(*engine, child_rep0_key,
               {.leaf = {.q = -0.8f}, .moves = {w_kg1}, .priors = {1.0f}}));

  const auto publish_no_repeat = [&](const RecordedLeaf& leaf,
                                     VisitValue target, size_t base_depth) {
    NodeEval eval;
    eval.leaf = ValueForLeafDepth(target, leaf.path.size() - base_depth);
    const bool is_white_to_move = (leaf.path.size() % 2 == 1);
    for (const Move m : leaf.eval.moves) {
      const bool is_monotonic = is_white_to_move
                                    ? (m.to().file() <= m.from().file() &&
                                       m.to().rank() >= m.from().rank())
                                    : (m.to().file() >= m.from().file() &&
                                       m.to().rank() >= m.from().rank() &&
                                       m.to() != Square(kFileB, kRank2));
      if (is_monotonic) eval.moves.push_back(m);
    }
    if (eval.moves.empty()) eval.moves = leaf.eval.moves;
    eval.priors.assign(eval.moves.size(), 1.0f / eval.moves.size());
    ASSERT_TRUE(PublishLeaf(*engine, leaf, eval, metrics));
  };

  const auto sync = GatherOne(*engine, parent_origin, metrics);
  ASSERT_TRUE(sync.leaves.empty());
  for (int i = 0; i < 9; ++i) {
    const auto b = GatherOne(*engine, parent_origin, metrics);
    ASSERT_EQ(b.leaves.size(), 1u);
    ASSERT_FALSE(b.leaves[0].two_fold.first_step_index.has_value());
    publish_no_repeat(b.leaves[0], {.q = 0.8f}, /*base_depth=*/2);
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
  // lockout when `edge.visits > child_rep0.visits`): 5 visits of +0.8 into
  // `child_rep0` shift its mean from -0.8 over 10 visits to (-8.0 + 4.0) / 15 =
  // -4.0 / 15 (i.e. +4.0 / 15 at `parent`), and `parent` swaps all 17 edge
  // visits -> (+17 * 4/15) / 18 (37 cp; incremental Add lockout would stay at
  // ~110 cp).
  for (int i = 0; i < 5; ++i) {
    const auto normal = GatherOne(*engine, parent_origin, metrics);
    ASSERT_EQ(normal.leaves.size(), 1u);
    ASSERT_FALSE(normal.leaves[0].two_fold.first_step_index.has_value());
    publish_no_repeat(normal.leaves[0], {.q = -0.8f}, /*base_depth=*/2);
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

  ASSERT_TRUE(SeedNode(*engine, root.key,
                       {.leaf = {.q = 0.6f, .d = 0.0f, .m = 10.0f},
                        .moves = {m0, escape},
                        .priors = {0.9f, 0.1f}}));
  h.Append(m0);
  const NodeKey k1 = MakeNodeKey(h, 0);
  ASSERT_TRUE(SeedNode(*engine, k1,
                       {.leaf = {.q = -0.6f, .d = 0.0f, .m = 9.0f},
                        .moves = {m1},
                        .priors = {1.0f}}));
  h.Append(m1);
  const NodeKey k2 = MakeNodeKey(h, 0);
  ASSERT_TRUE(SeedNode(*engine, k2,
                       {.leaf = {.q = 0.6f, .d = 0.0f, .m = 8.0f},
                        .moves = {m2},
                        .priors = {1.0f}}));
  h.Append(m2);
  const NodeKey k3 = MakeNodeKey(h, 0);
  ASSERT_TRUE(SeedNode(*engine, k3,
                       {.leaf = {.q = -0.6f, .d = 0.0f, .m = 7.0f},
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
  ASSERT_TRUE(leaf1.two_fold.first_step_index.has_value());
  EXPECT_EQ(*leaf1.two_fold.first_step_index, 4u);
  EXPECT_EQ(leaf1.two_fold.cycle_plies, 4);
  EXPECT_EQ(metrics.two_fold_visits_count.load(), 0u);

  in_flight_keys.erase(leaf1.key);
  ASSERT_TRUE(PublishLeaf(*engine, leaf1,
                          {.leaf = {.q = 0.8f, .d = 0.0f, .m = 10.0f},
                           .moves = {escape},
                           .priors = {1.0f}},
                          metrics));
  EXPECT_EQ(metrics.two_fold_visits_count.load(), 1u);

  RecordingLeafSink sink2(&in_flight_keys);
  const BatchGatherStats stats2 = gatherer->GatherBatch(config, sink2, metrics);

  ASSERT_EQ(sink2.leaves.size(), 1u);
  const auto& leaf2 = sink2.leaves[0];
  EXPECT_EQ(leaf2.path.size(), 5u);
  EXPECT_EQ(leaf2.path.back().move, escape);
  ASSERT_TRUE(leaf2.two_fold.first_step_index.has_value());
  EXPECT_EQ(*leaf2.two_fold.first_step_index, 4u);
  EXPECT_EQ(leaf2.two_fold.cycle_plies, 4);
  EXPECT_EQ(stats2.out_of_order_completed_count, 0u);

  in_flight_keys.erase(leaf2.key);
  ASSERT_TRUE(PublishLeafValue(*engine, leaf2,
                               {.q = -0.9f, .d = 0.0f, .m = 4.0f}, metrics));
  EXPECT_EQ(metrics.two_fold_visits_count.load(), 2u);
  EXPECT_EQ(engine->GetNodeSummary(leaf1.key).visits, 2u);
  EXPECT_EQ(engine->GetNodeSummary(leaf1.key).best_edge_visits, 1u);
  EXPECT_EQ(engine->GetGraphSize(), 6u);
  engine->Clear();
}

TEST(Lc5PuctTest, GetNodeSummaryIgnoresProvenLostEdgeUnderStickyEndgames) {
  OptionsParser parser = MakeOptionsParser(
      {{"StickyEndgames", "true"}, {"HistoryKeyLength", "0"}});
  auto engine = MakeSearchAlgorithm("puct");
  engine->Configure(parser.GetOptionsDict(), kMlh);

  const VisitOrigin root = StartOrigin(/*history_key_length=*/0);
  const Move m0 = Move::White({kFileE, kRank2}, {kFileE, kRank4});
  const Move m1 = Move::White({kFileD, kRank2}, {kFileD, kRank4});
  const Move m2 = Move::White({kFileC, kRank2}, {kFileC, kRank4});

  ASSERT_TRUE(SeedNode(*engine, root.key,
                       {.leaf = {.q = 0.0f, .d = 0.5f, .m = 20.0f},
                        .moves = {m0, m1, m2},
                        .priors = {0.9f, 0.06f, 0.04f}}));

  // Child under m0 has 5 legal replies: give the first 4 high-Q visits for
  // root and then prove the 5th checkmates root (proving m0 lost for root with
  // 5 total visits).
  PositionHistory h0 = root.history;
  h0.Append(m0);
  const auto h0_legal = h0.Last().GetBoard().GenerateLegalMoves();
  ASSERT_GE(h0_legal.size(), 5u);
  ASSERT_TRUE(SeedNode(*engine, MakeNodeKey(h0, 0),
                       {.leaf = {.q = 0.0f, .d = 0.5f, .m = 19.0f},
                        .moves = {h0_legal[0], h0_legal[1], h0_legal[2],
                                  h0_legal[3], h0_legal[4]},
                        .priors = {0.2f, 0.2f, 0.2f, 0.2f, 0.2f}}));

  Metrics metrics;
  for (int visit = 0; visit < 5; ++visit) {
    const auto batch = GatherOne(*engine, root, metrics);
    ASSERT_EQ(batch.leaves.size(), 1u);
    ASSERT_EQ(batch.leaves[0].path.size(), 2u);
    ASSERT_EQ(batch.leaves[0].path.front().move, m0);
    if (visit == 4) {
      ASSERT_TRUE(PublishLeafValue(*engine, batch.leaves[0],
                                   TerminalValue(TerminalKind::kCheckmate),
                                   metrics, TerminalKind::kCheckmate));
    } else {
      ASSERT_TRUE(PublishLeafValue(*engine, batch.leaves[0],
                                   {.q = 0.9f, .d = 0.0f, .m = 18.0f},
                                   metrics));
    }
  }

  // Now m0 is proven lost; give m1 two unproven visits and m2 one unproven
  // visit.
  PositionHistory h1 = root.history;
  h1.Append(m1);
  const auto h1_legal = h1.Last().GetBoard().GenerateLegalMoves();
  ASSERT_GE(h1_legal.size(), 2u);
  ASSERT_TRUE(SeedNode(*engine, MakeNodeKey(h1, 0),
                       {.leaf = {.q = 0.0f, .d = 0.4f, .m = 20.0f},
                        .moves = {h1_legal[0], h1_legal[1]},
                        .priors = {0.6f, 0.4f}}));
  for (int visit = 0; visit < 3; ++visit) {
    const auto batch = GatherOne(*engine, root, metrics);
    ASSERT_EQ(batch.leaves.size(), 1u);
    ASSERT_TRUE(PublishLeafValue(*engine, batch.leaves[0],
                                 {.q = 0.0f, .d = 0.4f, .m = 20.0f}, metrics));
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

  const VisitOrigin root = StartOrigin(/*history_key_length=*/0);
  const Move m0 = Move::White({kFileE, kRank2}, {kFileE, kRank4});
  const Move m1 = Move::White({kFileD, kRank2}, {kFileD, kRank4});
  const Move m2 = Move::White({kFileC, kRank2}, {kFileC, kRank4});

  ASSERT_TRUE(SeedNode(*engine, root.key,
                       {.leaf = {.q = 0.0f, .d = 0.5f, .m = 20.0f},
                        .moves = {m0, m1, m2},
                        .priors = {0.4f, 0.35f, 0.25f}}));

  absl::flat_hash_set<NodeKey> in_flight_keys;
  for (const Move move : {m0, m1, m2}) {
    PositionHistory h = root.history;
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
  EXPECT_EQ(metrics.collision_events_count.load(), 3u);
  EXPECT_EQ(metrics.collision_visits_count.load(), 3u);
}

TEST(Lc5PuctTest,
     GatherBatchStopsAfterQueueingUnmaterializedRootWithoutInflatingCollisions) {
  auto engine = MakeConfiguredEngine("puct", /*sticky_endgames=*/false,
                                     /*history_key_length=*/0);

  const VisitOrigin root = StartOrigin(/*history_key_length=*/0);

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
  EXPECT_EQ(metrics.collision_events_count.load(), 0u);
  EXPECT_EQ(metrics.collision_visits_count.load(), 0u);
}

TEST(Lc5PuctTest, GatherBatchInlineCacheHitSortsPriorsAndBacksUpOutOfOrder) {
  auto engine = MakeConfiguredEngine("puct-dag", /*sticky_endgames=*/false,
                                     /*history_key_length=*/0);
  const VisitOrigin root = StartOrigin(/*history_key_length=*/0);
  const Move move = Move::White({kFileE, kRank2}, {kFileE, kRank4});
  ASSERT_TRUE(
      SeedNode(*engine, root.key,
               {.leaf = {.q = 0.0f}, .moves = {move}, .priors = {1.0f}}));

  PositionHistory child_history = root.history;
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
  EXPECT_EQ(metrics.out_of_order_visits_count.load(), 1u);
  EXPECT_EQ(metrics.graph_nodes_created_count.load(), 1u);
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
  const VisitOrigin root = StartOrigin(/*history_key_length=*/0);
  const Move move = Move::White({kFileE, kRank2}, {kFileE, kRank4});
  ASSERT_TRUE(
      SeedNode(*engine, root.key,
               {.leaf = {.q = 0.0f}, .moves = {move}, .priors = {1.0f}}));

  PositionHistory child_history = root.history;
  child_history.Append(move);
  const NodeKey child_key = MakeNodeKey(child_history, 0);

  class RacingCacheHitSink final : public LeafSink {
   public:
    explicit RacingCacheHitSink(SearchAlgorithm& engine) : engine_(engine) {}

    LeafSubmitResult SubmitLeaf(const PendingLeaf& leaf,
                                NodeEval& eval) override {
      // Simulate another writer publishing the node before the gatherer does.
      EXPECT_TRUE(SeedNode(engine_, leaf.key,
                           {.leaf = {.q = 0.5f},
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
  EXPECT_EQ(metrics.collision_events_count.load(), 0u);
  EXPECT_EQ(metrics.collision_visits_count.load(), 0u);
  EXPECT_EQ(metrics.publications_rejected_count.load(), 1u);
  EXPECT_EQ(engine->GetNodeSummary(root.key).visits, 1u);
  EXPECT_EQ(engine->GetNodeSummary(child_key).visits, 1u);
  // CancelPath released the reservation cleanly on both root and child.
  EXPECT_EQ(engine->GetGraphSize(), 2u);
  engine->Clear();
}

TEST(Lc5PuctTest, GatherBatchMidRoundStopReleasesRemainingStackFrames) {
  auto engine = MakeConfiguredEngine("puct-dag", /*sticky_endgames=*/false,
                                     /*history_key_length=*/0);
  const VisitOrigin root = StartOrigin(/*history_key_length=*/0);
  const Move m0 = Move::White({kFileE, kRank2}, {kFileE, kRank4});
  const Move m1 = Move::White({kFileD, kRank2}, {kFileD, kRank4});
  ASSERT_TRUE(SeedNode(
      *engine, root.key,
      {.leaf = {.q = 0.0f}, .moves = {m0, m1}, .priors = {0.5f, 0.5f}}));

  // Give both root moves 1 visit and materialize their children so a multivisit
  // round pushes BOTH sibling frames onto dfs_stack_.
  Metrics metrics;
  for (int i = 0; i < 2; ++i) {
    const auto b = GatherOne(*engine, root, metrics);
    ASSERT_EQ(b.leaves.size(), 1u);
    ASSERT_TRUE(PublishLeaf(*engine, b.leaves[0],
                            {.leaf = {.q = 0.0f},
                             .moves = {b.leaves[0].eval.moves.front()},
                             .priors = {1.0f}},
                            metrics));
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
  EXPECT_EQ(gather_metrics.collision_events_count.load(), 0u);
  EXPECT_EQ(gather_metrics.collision_visits_count.load(), 0u);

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
  const VisitOrigin root = StartOrigin(/*history_key_length=*/0);
  const Move move_a = Move::White({kFileE, kRank2}, {kFileE, kRank4});
  const Move move_b = Move::White({kFileD, kRank2}, {kFileD, kRank4});

  PositionHistory child_a_history = root.history;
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
  const uint64_t root_fp =
      MakeReachabilityFingerprint(root.history.Last().GetBoard());
  const uint64_t child_a_fp =
      MakeReachabilityFingerprint(child_a_history.Last().GetBoard());
  ASSERT_TRUE(SeedNode(*engine, root.key,
                       {.moves = {move_a, move_b}, .priors = {0.8f, 0.2f}}));
  // Build root -> move_a to 25 visits so root's estimated_visits_to_change_best
  // is well above 1, then evict child_a's temporary subtree and re-materialize
  // child_a with unvisited children.
  ASSERT_TRUE(SeedNode(*engine, child_a_key,
                       {.leaf = {.q = -0.1f},
                        .moves = {reply_0, reply_1},
                        .priors = {0.8f, 0.2f}},
                       root_fp));
  for (int i = 0; i < 25; ++i) {
    const auto b = GatherOne(*engine, root, metrics);
    ASSERT_EQ(b.leaves.size(), 1u);
    const auto& leaf = b.leaves[0];
    ASSERT_TRUE(PublishLeafValue(
        *engine, leaf, ValueForLeafDepth({.q = -0.1f}, leaf.path.size() - 1),
        metrics, TerminalKind::kNonTerminal, root_fp));
  }
  const std::atomic<bool> is_stopping{false};
  const EvictionResult evicted_child =
      engine->EvictUnreachable(root.key, child_a_fp, is_stopping);
  ASSERT_GE(evicted_child.evicted_count, 1u);
  EXPECT_TRUE(evicted_child.is_completed);
  // Materialize child_a with unvisited reply_0 (0.8) and reply_1 (0.2):
  // at in_flight == 1, reply_0 (0.8 / 2 = 0.4) still beats reply_1 (0.2),
  // whereas upsizing reply_0 to in_flight == 4 would drop it to 0.16 < 0.2.
  ASSERT_TRUE(SeedNode(*engine, child_a_key,
                       {.leaf = {.q = -0.1f},
                        .moves = {reply_0, reply_1},
                        .priors = {0.8f, 0.2f}}));
  // Materialize grandchild with a heavily visited g0 (high max_limit), then
  // evict temporary leaves under g0 so gg_key is unmaterialized again.
  ASSERT_TRUE(SeedNode(
      *engine, grandchild.key,
      {.leaf = {.q = 0.0f}, .moves = {g0, g1}, .priors = {0.9f, 0.1f}}));
  for (int i = 0; i < 20; ++i) {
    const auto b = GatherOne(*engine, grandchild, metrics);
    ASSERT_EQ(b.leaves.size(), 1u);
    const auto& leaf = b.leaves[0];
    ASSERT_TRUE(PublishLeafValue(
        *engine, leaf, ValueForLeafDepth({.q = 0.0f}, leaf.path.size() - 1),
        metrics, TerminalKind::kNonTerminal, root_fp));
  }
  const EvictionResult evicted_gg =
      engine->EvictUnreachable(root.key, child_a_fp, is_stopping);
  ASSERT_GE(evicted_gg.evicted_count, 1u);
  EXPECT_TRUE(evicted_gg.is_completed);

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
  const VisitOrigin root = StartOrigin(/*history_key_length=*/0);
  const auto legal = root.history.Last().GetBoard().GenerateLegalMoves();
  const Move move_a = legal[0];
  const Move move_b = legal[1];
  ASSERT_TRUE(SeedNode(*engine, root.key,
                       {.moves = {move_a, move_b}, .priors = {0.6f, 0.4f}}));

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
  EXPECT_EQ(metrics.collision_events_count.load(), 0u);
  EXPECT_EQ(metrics.collision_visits_count.load(), 0u);
  for (const auto& leaf : sink.leaves) {
    engine->CancelPath(leaf.path);
  }
  engine->Clear();
}

TEST(Lc5PuctTest, GatherBatchHandlesConcurrentRootBecomingInFlightCleanly) {
  auto engine = MakeConfiguredEngine("puct-dag", /*sticky_endgames=*/false,
                                     /*history_key_length=*/0);
  const VisitOrigin root = StartOrigin(/*history_key_length=*/0);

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
  EXPECT_EQ(metrics.collision_events_count.load(), 0u);
  EXPECT_EQ(metrics.collision_visits_count.load(), 0u);
}

TEST(Lc5PuctTest, PriorDampingSuppressesConfirmedSuboptimalHighPriorEdge) {
  // With cpuct = 2.0, fpu = -0.5, sqrt(60) ≈ 7.746:
  //   Edge 0 (p=0.80, n=20, Q=-0.30): U = 2*7.746*0.80/21 = 0.590 -> score 0.290
  //   Edge 1 (p=0.15, n=40, Q=+0.20): U = 2*7.746*0.15/41 = 0.057 -> score 0.257
  // Without damping, edge 0 beats edge 1. With damping, edge 0 trails leader
  // edge 1 by 0.50 > margin 0.08, so edge 0 is damped and edge 1 wins.
  const Node node = MakeNode(
      {.visits = 61, .q = 0.0f},
      {MakeEdge(kFileA, 0.80f), MakeEdge(kFileB, 0.15f),
       MakeEdge(kFileC, 0.05f)},
      {{.visits = 20, .q = -0.30f}, {.visits = 40, .q = 0.20f}});

  PuctParams disabled = TestParams();
  disabled.cpuct = 2.0f;
  disabled.fpu_value = -0.5f;
  disabled.prior_damping.beta = 0.0f;
  EXPECT_EQ(PickOneEdge(node, disabled), 0u);

  PuctParams enabled = disabled;
  enabled.prior_damping.beta = 8.0f;
  EXPECT_EQ(PickOneEdge(node, enabled), 1u);
}

TEST(Lc5PuctTest, PriorDampingRespectsDeadZoneMarginAndMinVisits) {
  // Edge 0's Q gap (0.20 - 0.14 = 0.06) is within margin 0.08, so edge 0 stays
  // untouched and beats leader edge 1. Lowering margin to 0.0 crosses the
  // threshold and flips the pick to edge 1.
  const Node within_margin = MakeNode(
      {.visits = 61, .q = 0.15f},
      {MakeEdge(kFileA, 0.80f), MakeEdge(kFileB, 0.15f),
       MakeEdge(kFileC, 0.05f)},
      {{.visits = 20, .q = 0.14f}, {.visits = 40, .q = 0.20f}});

  PuctParams margin_params = TestParams();
  margin_params.cpuct = 0.3f;
  margin_params.fpu_value = -0.5f;
  margin_params.prior_damping = {.beta = 20.0f,
                                 .margin = 0.08f,
                                 .min_visits = 8,
                                 .ramp_k = 0.0f,
                                 .floor = 0.05f};
  EXPECT_EQ(PickOneEdge(within_margin, margin_params), 0u);

  PuctParams zero_margin = margin_params;
  zero_margin.prior_damping.margin = 0.0f;
  EXPECT_EQ(PickOneEdge(within_margin, zero_margin), 1u);

  // When edge 0 has visits <= min_visits (8), damping does not fire even for a
  // 0.50 Q gap. Lowering min_visits to 7 crosses the threshold and flips to 1.
  const Node below_min_visits = MakeNode(
      {.visits = 49, .q = 0.10f},
      {MakeEdge(kFileA, 0.80f), MakeEdge(kFileB, 0.15f),
       MakeEdge(kFileC, 0.05f)},
      {{.visits = 8, .q = -0.30f}, {.visits = 40, .q = 0.20f}});

  PuctParams min_visits_params = TestParams();
  min_visits_params.cpuct = 1.0f;
  min_visits_params.fpu_value = -0.5f;
  min_visits_params.prior_damping = {.beta = 8.0f,
                                     .margin = 0.08f,
                                     .min_visits = 8,
                                     .ramp_k = 0.0f,
                                     .floor = 0.05f};
  EXPECT_EQ(PickOneEdge(below_min_visits, min_visits_params), 0u);

  PuctParams lower_min_visits = min_visits_params;
  lower_min_visits.prior_damping.min_visits = 7;
  EXPECT_EQ(PickOneEdge(below_min_visits, lower_min_visits), 1u);
}

TEST(Lc5PuctTest, PriorDampingRenormalizesSiblingsAboveMinVisitsNotUntried) {
  // Edge 0 (p=0.80, n=30, Q=-0.80) is heavily damped, giving capped renorm 2.5.
  // Edge 1 (leader, p=0.10, n=40, Q=0.20) and edge 2 (n=8 == min_visits,
  // p=0.05, Q=0.15) are both renormalized up by 2.5x.
  // Edge 3 (untried, p=0.05, fpu=-0.25) is NOT renormalized: unboosted it
  // scores 0.192 (below edges 1 and 2), whereas an erroneous 2.5x boost would
  // raise it to 0.854 and capture the batch.
  const Node node = MakeNode(
      {.visits = 79, .q = 0.0f},
      {MakeEdge(kFileA, 0.80f), MakeEdge(kFileB, 0.10f),
       MakeEdge(kFileC, 0.05f), MakeEdge(kFileD, 0.05f)},
      {{.visits = 30, .q = -0.80f},
       {.visits = 40, .q = 0.20f},
       {.visits = 8, .q = 0.15f}});

  PuctParams params = TestParams();
  params.cpuct = 1.0f;
  params.fpu_value = -0.25f;
  params.prior_damping = {.beta = 20.0f,
                          .margin = 0.05f,
                          .min_visits = 8,
                          .ramp_k = 0.0f,
                          .floor = 0.05f};

  // Baseline with damping disabled: all 10 visits go to edge 1; edge 2 is not
  // picked without renormalization.
  PuctParams baseline = params;
  baseline.prior_damping.beta = 0.0f;
  std::vector<TestPolicy::BatchEdgePick> baseline_picks;
  int baseline_limit = std::numeric_limits<int>::max();
  TestPolicy::PickEdgesForBatch(node, baseline, /*visits_to_distribute=*/10,
                                baseline_limit,
                                std::numeric_limits<uint64_t>::max(),
                                baseline_picks);
  ASSERT_EQ(baseline_picks.size(), 1u);
  EXPECT_EQ(baseline_picks[0].edge_index, 1u);
  EXPECT_EQ(baseline_picks[0].visit_count, 10);

  // With damping enabled: sibling edge 2 (visits == min_visits) receives visits
  // via renormalization, while damped edge 0 and untried edge 3 receive none.
  std::vector<TestPolicy::BatchEdgePick> damped_picks;
  int damped_limit = std::numeric_limits<int>::max();
  TestPolicy::PickEdgesForBatch(node, params, /*visits_to_distribute=*/10,
                                damped_limit,
                                std::numeric_limits<uint64_t>::max(),
                                damped_picks);
  EXPECT_TRUE(absl::c_any_of(damped_picks, [](const auto& p) {
    return p.edge_index == 1u && p.visit_count > 0;
  }));
  EXPECT_TRUE(absl::c_any_of(damped_picks, [](const auto& p) {
    return p.edge_index == 2u && p.visit_count > 0;
  }));
  EXPECT_TRUE(absl::c_none_of(
      damped_picks, [](const auto& p) { return p.edge_index == 0u; }));
  EXPECT_TRUE(absl::c_none_of(
      damped_picks, [](const auto& p) { return p.edge_index == 3u; }));
}

TEST(Lc5PuctTest, PriorDampingLeaderSkipsProvenLossesUnderStickyEndgames) {
  // Edge 2 is the most-visited edge (50 visits) but is a proven loss. Under
  // sticky_endgames = true, leader selection must skip edge 2 and use edge 1
  // (40 visits, Q = 0.20) so suboptimal edge 0 (20 visits, Q = -0.30) is damped
  // and edge 1 wins. Without damping (or with sticky_endgames = false, where
  // edge 2's Q = -1.0 becomes the leader), edge 0 wins.
  Node node = MakeBoundedNode(
      4, {GameResultBounds{}, GameResultBounds{}, kLoss},
      {0.70f, 0.15f, 0.10f, 0.05f});
  node.stats.visits = 111;
  node.tried_stats(0).visits = 20;
  node.tried_stats(0).q = -0.30f;
  node.tried_stats(1).visits = 40;
  node.tried_stats(1).q = 0.20f;
  node.tried_stats(2).visits = 50;
  node.tried_stats(2).q = -1.0f;

  PuctParams params = TestParams();
  params.cpuct = 2.0f;
  params.fpu_value = -1.0f;
  params.sticky_endgames = true;
  params.prior_damping.beta = 8.0f;

  PuctParams no_damping = params;
  no_damping.prior_damping.beta = 0.0f;
  EXPECT_EQ(PickOneEdge(node, no_damping), 0u);

  PuctParams no_sticky = params;
  no_sticky.sticky_endgames = false;
  EXPECT_EQ(PickOneEdge(node, no_sticky), 0u);

  EXPECT_EQ(PickOneEdge(node, params), 1u);

  // When all tried edges are proven losses, leader selection cleanly skips
  // damping and selection still succeeds.
  Node all_lost = MakeBoundedNode(2, {kLoss, kLoss}, {0.7f, 0.3f});
  all_lost.stats.visits = 61;
  all_lost.tried_stats(0).visits = 20;
  all_lost.tried_stats(1).visits = 40;
  EXPECT_EQ(PickOneEdge(all_lost, params), 0u);
}

TEST(Lc5PuctTest, PriorDampingLeaderBreaksEqualVisitTiesByHigherStickyQ) {
  // Edges 0 and 1 are tied at 20 visits; edge 0 has lower index and higher
  // prior (0.85, Q = -0.20), while edge 1 has higher Q (0.10, Q = +0.20).
  // Without damping, edge 0 outscores edge 1. With damping, breaking the
  // equal-visit tie by higher StickyQ picks edge 1 as leader, damps edge 0,
  // and flips the pick to edge 1.
  const Node node = MakeNode(
      {.visits = 41, .q = 0.0f},
      {MakeEdge(kFileA, 0.85f), MakeEdge(kFileB, 0.10f),
       MakeEdge(kFileC, 0.05f)},
      {{.visits = 20, .q = -0.20f}, {.visits = 20, .q = 0.20f}});

  PuctParams disabled = TestParams();
  disabled.cpuct = 2.0f;
  disabled.fpu_value = -1.0f;
  disabled.prior_damping.beta = 0.0f;
  EXPECT_EQ(PickOneEdge(node, disabled), 0u);

  PuctParams enabled = disabled;
  enabled.prior_damping.beta = 8.0f;
  EXPECT_EQ(PickOneEdge(node, enabled), 1u);
}

TEST(Lc5PuctTest, UncertaintyWeightingLeafWeightFormulaAndEdgeCases) {
  const PuctParams::UncertaintyWeighting uw{};
  // Low error (e = 0): exponent = 51.34 * -0.2086 = -10.7095 -> near base +
  // scale = 1.1911 < cap = 1.216.
  const float w_zero = uw.LeafWeight(0.0f);
  const float expected_zero =
      std::min(uw.base + uw.scale / (1.0f + FastExp(-uw.minus_exponent *
                                                    uw.mid_point)),
               uw.cap);
  EXPECT_NEAR(w_zero, expected_zero, 1e-6f);
  EXPECT_GT(w_zero, 1.18f);
  EXPECT_LE(w_zero, uw.cap);

  // At mid_point (sqrt(error) == mid_point): exponent = 0 -> base + scale / 2.
  const float w_mid = uw.LeafWeight(uw.mid_point * uw.mid_point);
  EXPECT_NEAR(w_mid, uw.base + 0.5f * uw.scale, 1e-5f);

  // High error (e = 1): exponent = 51.34 * 0.7914 > 20 -> base = 0.5388.
  EXPECT_FLOAT_EQ(uw.LeafWeight(1.0f), uw.base);
  EXPECT_FLOAT_EQ(uw.TerminalWeight(), uw.cap);

  // Disabled always returns 1.0f.
  PuctParams::UncertaintyWeighting disabled = uw;
  disabled.enabled = false;
  EXPECT_FLOAT_EQ(disabled.LeafWeight(0.0f), 1.0f);
  EXPECT_FLOAT_EQ(disabled.LeafWeight(0.5f), 1.0f);
  EXPECT_FLOAT_EQ(disabled.LeafWeight(1.0f), 1.0f);
  EXPECT_FLOAT_EQ(disabled.TerminalWeight(), 1.0f);

  // Extreme / malformed inputs and degenerate params never produce NaN, inf,
  // or zero weight.
  for (const float bad_error : {-1.0f, 2.0f,
                                std::numeric_limits<float>::quiet_NaN(),
                                std::numeric_limits<float>::infinity(),
                                -std::numeric_limits<float>::infinity()}) {
    const float w = uw.LeafWeight(bad_error);
    EXPECT_TRUE(std::isfinite(w));
    EXPECT_GT(w, 0.0f);
  }
  PuctParams::UncertaintyWeighting zero_params = uw;
  zero_params.base = 0.0f;
  zero_params.scale = 0.0f;
  zero_params.cap = 0.0f;
  EXPECT_GT(zero_params.LeafWeight(0.5f), 0.0f);
  EXPECT_GT(zero_params.TerminalWeight(), 0.0f);
}

TEST(Lc5PuctTest, UncertaintyWeightingDisabledIgnoresErrorHeadBitIdentically) {
  const auto run_with_errors = [](std::initializer_list<float> errors) {
    auto engine = MakeConfiguredEngine("puct-dag", /*sticky_endgames=*/false,
                                       /*history_key_length=*/7,
                                       /*use_uncertainty_weighting=*/false);
    const VisitOrigin root = StartOrigin();
    Metrics metrics;
    auto legal = root.history.Last().GetBoard().GenerateLegalMoves();
    const Move m0 = legal[0];
    const Move m1 = legal[1];
    auto it = errors.begin();
    EXPECT_TRUE(SeedNode(*engine, root.key,
                         {.leaf = {.q = 0.1f, .d = 0.4f, .m = 30.0f},
                          .error = *it++,
                          .moves = {m0, m1},
                          .priors = {0.6f, 0.4f}}));
    for (int step = 0; step < 3; ++step) {
      const RecordedBatch batch = GatherOne(*engine, root, metrics);
      EXPECT_EQ(batch.leaves.size(), 1u);
      NodeEval eval;
      eval.leaf = {.q = step == 0 ? -0.3f : (step == 1 ? 0.25f : -0.6f),
                   .d = 0.3f,
                   .m = 25.0f};
      eval.error = *it++;
      eval.moves = batch.leaves[0].eval.moves;
      eval.priors.assign(eval.moves.size(), 1.0f / eval.moves.size());
      EXPECT_TRUE(PublishLeaf(*engine, batch.leaves[0], eval, metrics));
    }
    ThinkingInfo info;
    engine->FillThinkingInfo(root, info);
    return std::pair(engine->GetNodeSummary(root.key), info);
  };

  const auto [sum_zero, info_zero] = run_with_errors({0.0f, 0.0f, 0.0f, 0.0f});
  const auto [sum_varied, info_varied] =
      run_with_errors({0.95f, 0.01f, 0.85f, 0.50f});

  EXPECT_EQ(sum_zero.visits, sum_varied.visits);
  EXPECT_EQ(sum_zero.best_move, sum_varied.best_move);
  ASSERT_EQ(sum_zero.tried_edges.size(), sum_varied.tried_edges.size());
  for (size_t i = 0; i < sum_zero.tried_edges.size(); ++i) {
    EXPECT_EQ(sum_zero.tried_edges[i].visits, sum_varied.tried_edges[i].visits);
    EXPECT_EQ(sum_zero.tried_edges[i].wl, sum_varied.tried_edges[i].wl);
    EXPECT_EQ(sum_zero.tried_edges[i].d, sum_varied.tried_edges[i].d);
  }
  EXPECT_EQ(info_zero.score, info_varied.score);
  ASSERT_TRUE(info_zero.wdl && info_varied.wdl);
  EXPECT_EQ(info_zero.wdl->w, info_varied.wdl->w);
  EXPECT_EQ(info_zero.wdl->d, info_varied.wdl->d);
  EXPECT_EQ(info_zero.wdl->l, info_varied.wdl->l);
}

TEST(Lc5PuctTest, UncertaintyWeightingBackupMathMultiChildAndDagSwap) {
  const PuctParams::UncertaintyWeighting uw{};
  const float w_root = uw.LeafWeight(0.04f);  // e = 0.2 -> near mid_point
  const float w_a = uw.LeafWeight(0.0f);      // confident
  const float w_b = uw.LeafWeight(0.81f);     // uncertain (base)
  const float w_c = uw.LeafWeight(0.0f);      // confident grandchild under B

  for (const std::string_view policy_name : {"puct-dag", "puct"}) {
    SCOPED_TRACE(policy_name);
    auto engine = MakeConfiguredEngine(policy_name, /*sticky_endgames=*/false,
                                       /*history_key_length=*/7,
                                       /*use_uncertainty_weighting=*/true);
    const VisitOrigin root = StartOrigin();
    Metrics metrics;
    auto legal = root.history.Last().GetBoard().GenerateLegalMoves();
    const Move m0 = legal[0];
    const Move m1 = legal[1];

    // Seed root with q = 0.0 and error = 0.04.
    ASSERT_TRUE(SeedNode(*engine, root.key,
                         {.leaf = {.q = 0.0f, .d = 0.5f, .m = 20.0f},
                          .error = 0.04f,
                          .moves = {m0, m1},
                          .priors = {0.6f, 0.4f}}));

    // Visit child A (m0): child q = +0.2 -> parent q = -0.2, weight w_a.
    // Negative parent Q ensures PUCT visits untried child B next.
    const RecordedBatch b1 = GatherOne(*engine, root, metrics);
    ASSERT_EQ(b1.leaves.size(), 1u);
    {
      NodeEval eval;
      eval.leaf = {.q = 0.2f, .d = 0.2f, .m = 19.0f};
      eval.error = 0.0f;
      eval.moves = b1.leaves[0].eval.moves;
      eval.priors.assign(eval.moves.size(), 1.0f / eval.moves.size());
      ASSERT_TRUE(PublishLeaf(*engine, b1.leaves[0], eval, metrics));
    }

    // Visit child B (m1): child q = -0.5 -> parent q = +0.5, weight w_b.
    const RecordedBatch b2 = GatherOne(*engine, root, metrics);
    ASSERT_EQ(b2.leaves.size(), 1u);
    {
      NodeEval eval;
      eval.leaf = {.q = -0.5f, .d = 0.2f, .m = 19.0f};
      eval.error = 0.81f;
      eval.moves = b2.leaves[0].eval.moves;
      eval.priors.assign(eval.moves.size(), 1.0f / eval.moves.size());
      ASSERT_TRUE(PublishLeaf(*engine, b2.leaves[0], eval, metrics));
    }

    const NodeSummary after_two = engine->GetNodeSummary(root.key);
    ASSERT_EQ(after_two.tried_edges.size(), 2u);
    EXPECT_NEAR(after_two.tried_edges[0].wl, -0.2f, 1e-6f);
    EXPECT_NEAR(after_two.tried_edges[1].wl, 0.5f, 1e-6f);
    // Verify root Q via ThinkingInfo matches exact weighted mean.
    const double expected_q2 =
        (w_root * 0.0 + w_a * (-0.2) + w_b * 0.5) / (w_root + w_a + w_b);
    ThinkingInfo info2;
    engine->FillThinkingInfo(root, info2);
    ASSERT_TRUE(info2.score.has_value());
    EXPECT_EQ(*info2.score, CentipawnsFromQ(static_cast<float>(expected_q2)));

    // Visit grandchild under child B (which leads in Q = +0.5): grandchild
    // q = -0.9 -> child B receives +0.9 -> child B's new mean swaps into root!
    const RecordedBatch b3 = GatherOne(*engine, root, metrics);
    ASSERT_EQ(b3.leaves.size(), 1u);
    ASSERT_EQ(b3.leaves[0].path.size(), 2u);
    ASSERT_EQ(b3.leaves[0].path[0].edge_index, 1u);
    {
      NodeEval eval;
      eval.leaf = {.q = -0.9f, .d = 0.0f, .m = 18.0f};
      eval.error = 0.0f;
      eval.moves = b3.leaves[0].eval.moves;
      eval.priors.assign(eval.moves.size(), 1.0f / eval.moves.size());
      ASSERT_TRUE(PublishLeaf(*engine, b3.leaves[0], eval, metrics));
    }

    const NodeSummary after_three = engine->GetNodeSummary(root.key);
    const double child_b_new_q = (w_b * (-0.5) + w_c * 0.9) / (w_b + w_c);
    const double expected_edge1_q = -child_b_new_q;
    EXPECT_NEAR(after_three.tried_edges[1].wl, expected_edge1_q, 1e-5f);
    const double expected_q3 =
        (w_root * 0.0 + w_a * (-0.2) + (w_b + w_c) * expected_edge1_q) /
        (w_root + w_a + w_b + w_c);
    ThinkingInfo info3;
    engine->FillThinkingInfo(root, info3);
    ASSERT_TRUE(info3.score.has_value());
    EXPECT_EQ(*info3.score, CentipawnsFromQ(static_cast<float>(expected_q3)));
  }
}

TEST(Lc5PuctTest, UncertaintyWeightingTerminalsAndRepetitions) {
  const PuctParams::UncertaintyWeighting uw{};
  const float w_root = uw.LeafWeight(0.81f);   // uncertain root (~0.5388)
  const float w_term = uw.TerminalWeight();    // cap = 1.216

  auto engine = MakeConfiguredEngine("puct-dag", /*sticky_endgames=*/false,
                                     /*history_key_length=*/7,
                                     /*use_uncertainty_weighting=*/true);
  const VisitOrigin root = StartOrigin();
  Metrics metrics;
  auto legal = root.history.Last().GetBoard().GenerateLegalMoves();
  const Move m0 = legal[0];
  const Move m1 = legal[1];

  ASSERT_TRUE(SeedNode(*engine, root.key,
                       {.leaf = {.q = -0.2f, .d = 0.0f, .m = 10.0f},
                        .error = 0.81f,
                        .moves = {m0, m1},
                        .priors = {0.6f, 0.4f}}));

  // Child 0 is a repetition draw (q = 0, d = 1, weight = cap), so PUCT visits
  // untried child 1 next.
  const RecordedBatch b1 = GatherOne(*engine, root, metrics);
  ASSERT_EQ(b1.leaves.size(), 1u);
  ASSERT_TRUE(PublishLeafValue(*engine, b1.leaves[0],
                               TerminalValue(TerminalKind::kRepetition),
                               metrics, TerminalKind::kRepetition));

  const double expected_q =
      (w_root * (-0.2) + w_term * 0.0) / (w_root + w_term);
  ThinkingInfo info;
  engine->FillThinkingInfo(root, info);
  ASSERT_TRUE(info.score.has_value());
  EXPECT_EQ(*info.score, CentipawnsFromQ(static_cast<float>(expected_q)));

  // Child 1 is a checkmate terminal (child q = -1 -> parent q = +1, weight =
  // cap).
  const RecordedBatch b2 = GatherOne(*engine, root, metrics);
  ASSERT_EQ(b2.leaves.size(), 1u);
  ASSERT_TRUE(PublishLeafValue(*engine, b2.leaves[0],
                               TerminalValue(TerminalKind::kCheckmate), metrics,
                               TerminalKind::kCheckmate));
  const double expected_q2 =
      (w_root * (-0.2) + w_term * 0.0 + w_term * 1.0) /
      (w_root + w_term + w_term);
  engine->FillThinkingInfo(root, info);
  ASSERT_TRUE(info.score.has_value());
  EXPECT_EQ(*info.score, CentipawnsFromQ(static_cast<float>(expected_q2)));
}

TEST(Lc5PuctTest, UncertaintyWeightingSelectionAndBestMoveUseWeight) {
  PuctParams uw_params = TestParams();
  uw_params.cpuct = 2.0f;
  uw_params.uncertainty_weighting.enabled = true;

  PuctParams no_uw_params = uw_params;
  no_uw_params.uncertainty_weighting.enabled = false;

  // Equal visits (10 each), equal priors (0.5 each), equal Q (0.0 each),
  // but edge 0 had high uncertainty (weight 5.4) and edge 1 had low
  // uncertainty (weight 11.9).
  const Node node = MakeNode(
      {.visits = 21, .weight = 18.3f, .q = 0.0f},
      {MakeEdge(kFileA, 0.5f), MakeEdge(kFileB, 0.5f)},
      {{.visits = 10, .weight = 5.4f, .q = 0.0f},
       {.visits = 10, .weight = 11.9f, .q = 0.0f}});

  // PUCT transfers visits to the uncertain edge (edge 0, smaller weight
  // denominator 1 + 5.4 < 1 + 11.9).
  EXPECT_EQ(PickOneEdge(node, uw_params), 0u);
  // GetBestMove ranks by weight when enabled -> picks confident edge 1.
  EXPECT_EQ(TestPolicy::GetBestMove(node, uw_params), node.edges()[1].move);
  // When disabled, equal visits + equal Q ties in favor of edge 0.
  EXPECT_EQ(TestPolicy::GetBestMove(node, no_uw_params), node.edges()[0].move);

  // Root smart pruning under uncertainty weighting: edge 1 leads by 6.5 weight
  // over edge 0. With cap = 1.216, 6 playouts can add 7.296 > 6.5 (edge 0 can
  // still catch edge 1), whereas 5 playouts can add only 6.08 < 6.5 (edge 0 is
  // pruned, forcing pick of protected best edge 1).
  EXPECT_EQ(PickOneEdge(node, uw_params, /*remaining_playouts=*/6), 0u);
  EXPECT_EQ(PickOneEdge(node, uw_params, /*remaining_playouts=*/5), 1u);
}

TEST(Lc5PuctTest, UncertaintyWeightingDagTranspositionRefreshUsesMinWeightCap) {
  const PuctParams::UncertaintyWeighting uw{};
  const float w_root = uw.LeafWeight(0.0f);   // ~1.1911
  const float w_low = uw.LeafWeight(0.81f);   // ~0.5388 (< cap)

  // With history_key_length = 0, two move orders to the same board transpose:
  // 1. e2e3 e7e6 2. d2d3  ==  1. d2d3 e7e6 2. e2e3.
  auto engine = MakeConfiguredEngine("puct-dag", /*sticky_endgames=*/false,
                                     /*history_key_length=*/0,
                                     /*use_uncertainty_weighting=*/true);
  const VisitOrigin root = StartOrigin(/*history_key_length=*/0);
  Metrics metrics;
  const Move e3 = M(kFileE, kFileE);
  const Move d3 = M(kFileD, kFileD);
  const Move e6 = M(kFileE, kFileE);  // black's flipped e7e6

  ASSERT_TRUE(SeedNode(*engine, root.key,
                       {.leaf = {.q = 0.0f, .d = 0.5f, .m = 20.0f},
                        .error = 0.0f,
                        .moves = {e3},
                        .priors = {1.0f}}));

  // Build transposition target key T = after 1. e3 e6 2. d3.
  PositionHistory h_t = root.history;
  h_t.Append(e3);
  h_t.Append(e6);
  h_t.Append(d3);
  const NodeKey key_t = MakeNodeKey(h_t, 0);

  // Pre-seed T with a single uncertain visit (weight = w_low < cap) and
  // q = -0.8 (so parent-of-T sees +0.8).
  ASSERT_TRUE(SeedNode(*engine, key_t,
                       {.leaf = {.q = -0.8f, .d = 0.0f, .m = 10.0f},
                        .error = 0.81f,
                        .moves = h_t.Last().GetBoard().GenerateLegalMoves(),
                        .priors = std::vector<float>(
                            h_t.Last().GetBoard().GenerateLegalMoves().size(),
                            1.0f /
                                h_t.Last().GetBoard().GenerateLegalMoves().size())}));

  // Pre-seed parent-of-T along path 1. e3 e6 with only move d3.
  PositionHistory h_e3 = root.history;
  h_e3.Append(e3);
  const NodeKey key_e3 = MakeNodeKey(h_e3, 0);
  ASSERT_TRUE(SeedNode(*engine, key_e3,
                       {.leaf = {.q = 0.0f, .d = 0.5f, .m = 19.0f},
                        .error = 0.0f,
                        .moves = {e6},
                        .priors = {1.0f}}));
  PositionHistory h_e3e6 = h_e3;
  h_e3e6.Append(e6);
  const NodeKey key_e3e6 = MakeNodeKey(h_e3e6, 0);
  ASSERT_TRUE(SeedNode(*engine, key_e3e6,
                       {.leaf = {.q = 0.0f, .d = 0.5f, .m = 18.0f},
                        .error = 0.0f,
                        .moves = {d3},
                        .priors = {1.0f}}));

  // First GatherOne from root enters e3 (unvisited edge -> diverged refresh at
  // key_e3 with min(w_root, cap) = w_root), then second descends into key_e3e6,
  // third hits key_t and refreshes key_e3e6 out-of-order with weight
  // min(w_low, cap) = w_low!
  const RecordedBatch b1 = GatherOne(*engine, root, metrics);
  EXPECT_TRUE(b1.leaves.empty());
  EXPECT_EQ(b1.out_of_order_completed_count, 1u);

  // Now root's e3 edge has visits=1, weight=w_root, q=0.0; gather again ->
  // descends through e3 -> e6 -> key_e3e6 (diverged refresh).
  const RecordedBatch b2 = GatherOne(*engine, root, metrics);
  EXPECT_TRUE(b2.leaves.empty());
  EXPECT_EQ(b2.out_of_order_completed_count, 1u);

  // Next gather descends through e3 -> e6 -> d3 -> key_t (diverged refresh with
  // weight = min(w_low, cap) = w_low)!
  const RecordedBatch b3 = GatherOne(*engine, root, metrics);
  EXPECT_TRUE(b3.leaves.empty());
  EXPECT_EQ(b3.out_of_order_completed_count, 1u);

  // Verify key_e3e6's Q reflects refresh weight w_low (NOT cap):
  // key_e3e6 started with (w_root, q=0.0), refreshed edge d3 with (w_low, +0.8)
  // -> Q = (w_low * 0.8) / (w_root + w_low).
  const double expected_e3e6_q = (w_low * 0.8) / (w_root + w_low);
  ThinkingInfo info_e3e6;
  engine->FillThinkingInfo({.key = key_e3e6, .history = h_e3e6}, info_e3e6);
  ASSERT_TRUE(info_e3e6.score.has_value());
  EXPECT_EQ(*info_e3e6.score,
            CentipawnsFromQ(static_cast<float>(expected_e3e6_q)));
}

TEST(Lc5PuctTest, UncertaintyWeightingMakeNodeSummaryMinPlayoutsToOvertake) {
  PuctParams uw_params = TestParams();
  uw_params.uncertainty_weighting.enabled = true;
  uw_params.uncertainty_weighting.cap = 1.216f;

  PuctParams no_uw_params = uw_params;
  no_uw_params.uncertainty_weighting.enabled = false;

  // Failure Mode A (contested move): uncertain leader (visits=1000, weight=550)
  // vs confident rival (visits=450, weight=535).
  // Under UW, rival needs only ceil((550 - 535) / 1.216) = 13 playouts (NOT
  // 1000 - 450 = 550), matching PickEdgesForBatch root smart pruning.
  const Node contested = MakeNode(
      {.visits = 1451, .weight = 1086.0f, .q = 0.0f},
      {MakeEdge(kFileA, 0.5f), MakeEdge(kFileB, 0.5f)},
      {{.visits = 1000, .weight = 550.0f, .q = 0.0f},
       {.visits = 450, .weight = 535.0f, .q = 0.0f}});
  const NodeSummary contested_uw =
      TestPolicy::MakeNodeSummary(contested, uw_params);
  EXPECT_EQ(contested_uw.best_edge_visits, 1000u);
  EXPECT_EQ(contested_uw.second_edge_visits, 450u);
  EXPECT_EQ(contested_uw.min_playouts_to_overtake_best, 13u);
  // Boundary match with PickEdgesForBatch: 13 playouts -> rival unpruned (1),
  // 12 playouts -> rival pruned (0).
  EXPECT_EQ(PickOneEdge(contested, uw_params, /*remaining_playouts=*/13), 1u);
  EXPECT_EQ(PickOneEdge(contested, uw_params, /*remaining_playouts=*/12), 0u);

  // Disabled mode: exact integer visit difference (1000 - 450 = 550).
  const NodeSummary contested_off =
      TestPolicy::MakeNodeSummary(contested, no_uw_params);
  EXPECT_EQ(contested_off.min_playouts_to_overtake_best, 550u);

  // Failure Mode B (locked-move spin): confident leader (visits=1000,
  // weight=1190) vs uncertain rival (visits=800, weight=440).
  // Under UW, rival needs ceil((1190 - 440) / 1.216) = 617 playouts (> 300),
  // matching PickEdgesForBatch pruning rival at remaining=300.
  const Node locked = MakeNode(
      {.visits = 1801, .weight = 1631.0f, .q = 0.0f},
      {MakeEdge(kFileA, 0.5f), MakeEdge(kFileB, 0.5f)},
      {{.visits = 1000, .weight = 1190.0f, .q = 0.0f},
       {.visits = 800, .weight = 440.0f, .q = 0.0f}});
  const NodeSummary locked_uw = TestPolicy::MakeNodeSummary(locked, uw_params);
  EXPECT_EQ(locked_uw.min_playouts_to_overtake_best, 617u);
  EXPECT_EQ(PickOneEdge(locked, uw_params, /*remaining_playouts=*/617), 1u);
  EXPECT_EQ(PickOneEdge(locked, uw_params, /*remaining_playouts=*/616), 0u);

  const NodeSummary locked_off =
      TestPolicy::MakeNodeSummary(locked, no_uw_params);
  EXPECT_EQ(locked_off.min_playouts_to_overtake_best, 200u);
}

TEST(Lc5PuctTest, PackMinimaxQIsSymmetricBoundedAndNanSafe) {
  static_assert(sizeof(ValueStats) == 24);
  EXPECT_EQ(PackMinimaxQ(0.0f), 0);
  EXPECT_EQ(PackMinimaxQ(1.0f), 127);
  EXPECT_EQ(PackMinimaxQ(-1.0f), -127);
  EXPECT_FLOAT_EQ(UnpackMinimaxQ(PackMinimaxQ(0.0f)), 0.0f);
  EXPECT_FLOAT_EQ(UnpackMinimaxQ(PackMinimaxQ(1.0f)), 1.0f);
  EXPECT_FLOAT_EQ(UnpackMinimaxQ(PackMinimaxQ(-1.0f)), -1.0f);

  EXPECT_EQ(PackMinimaxQ(2.5f), 127);
  EXPECT_EQ(PackMinimaxQ(-2.5f), -127);
  EXPECT_EQ(PackMinimaxQ(std::numeric_limits<float>::infinity()), 127);
  EXPECT_EQ(PackMinimaxQ(-std::numeric_limits<float>::infinity()), -127);
  EXPECT_EQ(PackMinimaxQ(std::numeric_limits<float>::quiet_NaN()), 0);

  for (int i = -100; i <= 100; ++i) {
    const float q = static_cast<float>(i) * 0.01f;
    EXPECT_EQ(PackMinimaxQ(-q), -PackMinimaxQ(q));
    EXPECT_NEAR(UnpackMinimaxQ(PackMinimaxQ(q)), q, 0.005f);
  }
}

TEST(Lc5PuctTest, ImplicitMinimaxPropagatesRefutationInTensOfVisits) {
  // 2-ply tactical refutation test through the public SearchAlgorithm API:
  //   root (White): move_a -> child_a (Black), move_b -> child_b (White -0.35)
  //   child_a (Black): reply_quiet -> Black +0.20 (White -0.20),
  //                    reply_refute -> Black +0.90 (White -0.90).
  // With FpuValue = 0.0 and CPuct = 0.05:
  //   - At root, both move_a (-0.20) and move_b (-0.35) are < 0.0, so both get
  //     visited.
  //   - At child_a, reply_quiet (+0.20) > 0.0 accumulates ~70+ visits before
  //     reply_refute is explored and receives 20 visits at +0.90.
  //   - child_a's mean White Q is still > -0.32 (beating move_b's -0.35), so
  //     with ImplicitMinimaxAlpha = 0.0 root keeps picking move_a.
  //   - With ImplicitMinimaxAlpha = 0.25, child_a's Q_mm flips to +0.90
  //     (White -0.90), dropping move_a's utility below -0.35 so root pivots
  //     immediately to move_b while mean wl stays untouched.
  const auto run_scenario = [](std::string_view alpha_str) {
    OptionsParser parser =
        MakeOptionsParser({{"CPuct", "0.05"},
                           {"CPuctBase", "100"},
                           {"CPuctFactor", "0"},
                           {"FpuStrategy", "absolute"},
                           {"FpuValue", "0.0"},
                           {"MovesLeft", "false"},
                           {"StickyEndgames", "false"},
                           {"PriorDampBeta", "0"},
                           {"UseUncertaintyWeighting", "false"},
                           {"ImplicitMinimaxAlpha", alpha_str},
                           {"ImplicitMinimaxMinVisits", "16"},
                           {"ImplicitMinimaxLcbZ", "1.5"},
                           {"HistoryKeyLength", "7"},
                           {"Rule50KeyThreshold", "0"}});
    auto engine = MakeSearchAlgorithm("puct-dag");
    engine->Configure(parser.GetOptionsDict(), kMlh);

    const VisitOrigin root = StartOrigin(/*history_key_length=*/7);
    const Move move_a = Move::White({kFileE, kRank2}, {kFileE, kRank4});
    const Move move_b = Move::White({kFileD, kRank2}, {kFileD, kRank4});

    PositionHistory child_a_h = root.history;
    child_a_h.Append(move_a);
    const NodeKey child_a_key = MakeNodeKey(child_a_h, 7);
    const VisitOrigin child_a_origin{.key = child_a_key, .history = child_a_h};

    auto child_a_legal = child_a_h.Last().GetBoard().GenerateLegalMoves();
    absl::c_sort(child_a_legal,
                 [](Move a, Move b) { return a.raw_data() < b.raw_data(); });
    const Move reply_quiet = child_a_legal[0];
    const Move reply_refute = child_a_legal[1];

    PositionHistory child_b_h = root.history;
    child_b_h.Append(move_b);
    const NodeKey child_b_key = MakeNodeKey(child_b_h, 7);
    auto child_b_legal = child_b_h.Last().GetBoard().GenerateLegalMoves();
    const Move child_b_reply = child_b_legal[0];

    EXPECT_TRUE(SeedNode(*engine, root.key,
                         {.leaf = {.q = -0.20f, .d = 0.4f, .m = 30.0f},
                          .moves = {move_a, move_b},
                          .priors = {0.51f, 0.49f}}));
    EXPECT_TRUE(SeedNode(*engine, child_a_key,
                         {.leaf = {.q = 0.20f, .d = 0.4f, .m = 29.0f},
                          .moves = {reply_quiet, reply_refute},
                          .priors = {0.51f, 0.49f}}));
    EXPECT_TRUE(SeedNode(*engine, child_b_key,
                         {.leaf = {.q = 0.40f, .d = 0.4f, .m = 29.0f},
                          .moves = {child_b_reply},
                          .priors = {1.0f}}));

    Metrics metrics;
    // Sync both move_a (-0.20) and move_b (-0.40) on root.
    for (int i = 0; i < 6; ++i) {
      const auto batch = GatherOne(*engine, root, metrics);
      if (batch.leaves.empty()) continue;
      const auto& leaf = batch.leaves[0];
      const float white_q = (leaf.path[0].move == move_a) ? -0.20f : -0.40f;
      EXPECT_TRUE(PublishLeafValue(
          *engine, leaf,
          ValueForLeafDepth({.q = white_q, .d = 0.4f, .m = 28.0f},
                            leaf.path.size()),
          metrics));
    }

    // Drive visits at child_a until reply_quiet has >= 65 visits at Black +0.20
    // and reply_refute has 20 visits at Black +0.90, D = 0.05.
    int refute_visits_count = 0;
    for (int i = 0; i < 200 && refute_visits_count < 20; ++i) {
      const auto batch = GatherOne(*engine, child_a_origin, metrics);
      if (batch.leaves.empty()) continue;
      const auto& leaf = batch.leaves[0];
      const bool is_refute = leaf.path[0].move == reply_refute;
      if (is_refute) ++refute_visits_count;
      EXPECT_TRUE(PublishLeafValue(
          *engine, leaf,
          ValueForLeafDepth({.q = is_refute ? 0.90f : 0.20f,
                             .d = is_refute ? 0.05f : 0.40f,
                             .m = 28.0f},
                            leaf.path.size()),
          metrics));
    }
    EXPECT_EQ(refute_visits_count, 20);

    // Refresh root's cached edge stats for child_a until a real leaf is picked.
    for (int i = 0; i < 8; ++i) {
      const auto batch = GatherOne(*engine, root, metrics);
      if (!batch.leaves.empty()) {
        const Move picked = batch.leaves[0].path[0].move;
        engine->CancelPath(batch.leaves[0].path);
        return std::pair{picked, engine->GetNodeSummary(root.key)};
      }
    }
    ADD_FAILURE() << "Expected root gather to select a leaf";
    return std::pair{move_a, engine->GetNodeSummary(root.key)};
  };

  const Move move_a = Move::White({kFileE, kRank2}, {kFileE, kRank4});
  const Move move_b = Move::White({kFileD, kRank2}, {kFileD, kRank4});

  const auto [baseline_pick, baseline_summary] = run_scenario("0.0");
  const auto [minimax_pick, minimax_summary] = run_scenario("0.25");

  // Both runs leave child_a's mean White Q > -0.40 (move_b's Q).
  ASSERT_GE(baseline_summary.tried_edges.size(), 2u);
  ASSERT_GE(minimax_summary.tried_edges.size(), 2u);
  EXPECT_GT(baseline_summary.tried_edges[0].wl, -0.38f);
  EXPECT_GT(minimax_summary.tried_edges[0].wl, -0.38f);

  // Pure mean (alpha=0) still picks refuted move_a; implicit minimax pivots
  // immediately to safe move_b.
  EXPECT_EQ(baseline_pick, move_a);
  EXPECT_EQ(minimax_pick, move_b);
}

TEST(Lc5PuctTest, ImplicitMinimaxGatesNoisyChildrenByMinVisitsAndLcb) {
  // Verify two winner's-curse guards on child_a (Black):
  //   1. A noisy child with visits < min_visits cannot hijack Q_mm.
  //   2. A noisy child with visits == min_visits (16) and high WDL variance
  //      (Q=+0.30, D=0.0 -> LCB = 0.30 - 2.0*sqrt(0.91/16) = -0.177) cannot
  //      beat a stable sibling (N=100, Q=+0.10, D=0.5 -> LCB = -0.040) when
  //      lcb_z = 2.0, whereas with lcb_z = 0.0 it hijacks Q_mm to +0.30.
  const auto run_lcb_check = [](int noisy_visits_count,
                                std::string_view lcb_z_str) {
    // Note: FpuValue = 0.05 is above root's move_a (-0.10) and move_b (-0.15)
    // so both root moves are visited, and below reply_stable (+0.10) so
    // reply_stable accumulates ~87 visits before reply_noisy is explored.
    OptionsParser parser =
        MakeOptionsParser({{"CPuct", "0.011"},
                           {"CPuctBase", "100"},
                           {"CPuctFactor", "0"},
                           {"FpuStrategy", "absolute"},
                           {"FpuValue", "0.05"},
                           {"MovesLeft", "false"},
                           {"StickyEndgames", "false"},
                           {"PriorDampBeta", "0"},
                           {"ImplicitMinimaxAlpha", "0.50"},
                           {"ImplicitMinimaxMinVisits", "16"},
                           {"ImplicitMinimaxLcbZ", lcb_z_str},
                           {"HistoryKeyLength", "7"}});
    auto engine = MakeSearchAlgorithm("puct-dag");
    engine->Configure(parser.GetOptionsDict(), kMlh);

    const VisitOrigin root = StartOrigin(/*history_key_length=*/7);
    const Move move_a = Move::White({kFileE, kRank2}, {kFileE, kRank4});
    const Move move_b = Move::White({kFileD, kRank2}, {kFileD, kRank4});

    PositionHistory child_a_h = root.history;
    child_a_h.Append(move_a);
    const NodeKey child_a_key = MakeNodeKey(child_a_h, 7);
    const VisitOrigin child_a_origin{.key = child_a_key, .history = child_a_h};
    auto child_a_legal = child_a_h.Last().GetBoard().GenerateLegalMoves();
    absl::c_sort(child_a_legal,
                 [](Move a, Move b) { return a.raw_data() < b.raw_data(); });
    const Move reply_stable = child_a_legal[0];
    const Move reply_noisy = child_a_legal[1];

    PositionHistory child_b_h = root.history;
    child_b_h.Append(move_b);
    const NodeKey child_b_key = MakeNodeKey(child_b_h, 7);
    auto child_b_legal = child_b_h.Last().GetBoard().GenerateLegalMoves();
    const Move child_b_reply = child_b_legal[0];

    EXPECT_TRUE(SeedNode(*engine, root.key,
                         {.leaf = {.q = -0.10f, .d = 0.5f, .m = 30.0f},
                          .moves = {move_a, move_b},
                          .priors = {0.51f, 0.49f}}));
    EXPECT_TRUE(SeedNode(*engine, child_a_key,
                         {.leaf = {.q = 0.10f, .d = 0.5f, .m = 29.0f},
                          .moves = {reply_stable, reply_noisy},
                          .priors = {0.5f, 0.5f}}));
    EXPECT_TRUE(SeedNode(*engine, child_b_key,
                         {.leaf = {.q = 0.15f, .d = 0.5f, .m = 29.0f},
                          .moves = {child_b_reply},
                          .priors = {1.0f}}));

    Metrics metrics;
    for (int i = 0; i < 4; ++i) {
      const auto batch = GatherOne(*engine, root, metrics);
      if (!batch.leaves.empty()) {
        const auto& leaf = batch.leaves[0];
        const float white_q = (leaf.path[0].move == move_a) ? -0.10f : -0.15f;
        EXPECT_TRUE(PublishLeafValue(
            *engine, leaf,
            ValueForLeafDepth({.q = white_q, .d = 0.5f, .m = 28.0f},
                              leaf.path.size()),
            metrics));
      }
    }

    int stable_done = 0;
    int noisy_done = 0;
    while (stable_done < 100) {
      const auto batch = GatherOne(*engine, child_a_origin, metrics);
      if (batch.leaves.empty()) continue;
      const auto& leaf = batch.leaves[0];
      if (leaf.path[0].move == reply_stable) {
        ++stable_done;
        EXPECT_TRUE(PublishLeafValue(
            *engine, leaf,
            ValueForLeafDepth({.q = 0.10f, .d = 0.5f, .m = 28.0f},
                              leaf.path.size()),
            metrics));
      } else {
        ++noisy_done;
        EXPECT_TRUE(PublishLeafValue(
            *engine, leaf,
            ValueForLeafDepth({.q = 0.30f, .d = 0.0f, .m = 28.0f},
                              leaf.path.size()),
            metrics));
        if (noisy_done >= noisy_visits_count) break;
      }
    }
    while (noisy_done < noisy_visits_count) {
      const auto batch = GatherOne(*engine, child_a_origin, metrics);
      if (batch.leaves.empty()) continue;
      const auto& leaf = batch.leaves[0];
      const bool is_noisy = leaf.path[0].move == reply_noisy;
      if (is_noisy) ++noisy_done;
      EXPECT_TRUE(PublishLeafValue(
          *engine, leaf,
          ValueForLeafDepth({.q = is_noisy ? 0.30f : 0.10f,
                             .d = is_noisy ? 0.0f : 0.5f,
                             .m = 28.0f},
                            leaf.path.size()),
          metrics));
    }

    for (int i = 0; i < 8; ++i) {
      const auto batch = GatherOne(*engine, root, metrics);
      if (!batch.leaves.empty()) {
        const Move picked = batch.leaves[0].path[0].move;
        engine->CancelPath(batch.leaves[0].path);
        return picked;
      }
    }
    ADD_FAILURE() << "Expected root gather to select a leaf";
    return move_a;
  };

  const Move move_a = Move::White({kFileE, kRank2}, {kFileE, kRank4});
  const Move move_b = Move::White({kFileD, kRank2}, {kFileD, kRank4});

  // Guard 1: 1-visit and 10-visit noisy child below min_visits=16 cannot
  // hijack Q_mm even with lcb_z=0.0 -> root keeps move_a.
  EXPECT_EQ(run_lcb_check(/*noisy_visits_count=*/1, "0.0"), move_a);
  EXPECT_EQ(run_lcb_check(/*noisy_visits_count=*/10, "0.0"), move_a);

  // Guard 2: 16-visit noisy child (D=0.0, high variance) is blocked by
  // lcb_z=2.0 -> root keeps move_a; without LCB (lcb_z=0.0) it hijacks Q_mm
  // and flips root to move_b.
  EXPECT_EQ(run_lcb_check(/*noisy_visits_count=*/16, "2.0"), move_a);
  EXPECT_EQ(run_lcb_check(/*noisy_visits_count=*/16, "0.0"), move_b);
}

TEST(Lc5PuctTest, ImplicitMinimaxRefreshesTransposedParentOnMinimaxDivergence) {
  // Classic chess transposition with history_key_length = 0:
  //   Path A: 1. Nf3 Nf6 2. Nc3 -> transposed_node (Black to move)
  //   Path B: 1. Nc3 Nf6 2. Nf3 -> same transposed_node.
  // Give transposed_node 200 visits on a quiet reply (Black -0.20), then 20
  // visits on a refutation reply (Black +0.80) so Q_mm jumps by ~1.0. Verify
  // that descending Path B triggers a DAG divergence OOO refresh and that a
  // second visit descends cleanly (idempotent, no spin loop).
  OptionsParser parser =
      MakeOptionsParser({{"CPuct", "0.05"},
                         {"CPuctBase", "100"},
                         {"CPuctFactor", "0"},
                         {"FpuStrategy", "absolute"},
                         {"FpuValue", "0.0"},
                         {"MovesLeft", "false"},
                         {"StickyEndgames", "false"},
                         {"PriorDampBeta", "0"},
                         {"UseUncertaintyWeighting", "false"},
                         {"ImplicitMinimaxAlpha", "0.15"},
                         {"ImplicitMinimaxMinVisits", "16"},
                         {"ImplicitMinimaxLcbZ", "1.5"},
                         {"HistoryKeyLength", "0"},
                         {"Rule50KeyThreshold", "0"}});
  auto engine = MakeSearchAlgorithm("puct-dag");
  engine->Configure(parser.GetOptionsDict(), kMlh);

  const VisitOrigin root = StartOrigin(/*history_key_length=*/0);
  const Move w_nf3 = Move::White({kFileG, kRank1}, {kFileF, kRank3});
  const Move w_nc3 = Move::White({kFileB, kRank1}, {kFileC, kRank3});
  const Move b_nf6 = Move::White({kFileG, kRank1}, {kFileF, kRank3});

  PositionHistory path_a1 = root.history;
  path_a1.Append(w_nf3);
  const NodeKey a1_key = MakeNodeKey(path_a1, 0);
  PositionHistory path_a2 = path_a1;
  path_a2.Append(b_nf6);
  const NodeKey a2_key = MakeNodeKey(path_a2, 0);
  PositionHistory path_a3 = path_a2;
  path_a3.Append(w_nc3);
  const NodeKey transposed_key = MakeNodeKey(path_a3, 0);

  PositionHistory path_b1 = root.history;
  path_b1.Append(w_nc3);
  const NodeKey b1_key = MakeNodeKey(path_b1, 0);
  PositionHistory path_b2 = path_b1;
  path_b2.Append(b_nf6);
  const NodeKey b2_key = MakeNodeKey(path_b2, 0);
  PositionHistory path_b3 = path_b2;
  path_b3.Append(w_nf3);
  ASSERT_EQ(MakeNodeKey(path_b3, 0), transposed_key);

  // Irreversible Black pawn pushes (in Black's flipped side-to-move frame:
  // rank 2 -> rank 4) so leaves below transposed_node do not accidentally
  // transpose back into existing nodes.
  const Move reply_quiet = Move::White({kFileA, kRank2}, {kFileA, kRank4});
  const Move reply_refute = Move::White({kFileH, kRank2}, {kFileH, kRank4});

  ASSERT_TRUE(SeedNode(*engine, root.key,
                       {.leaf = {.q = -0.2f},
                        .moves = {w_nf3, w_nc3},
                        .priors = {0.51f, 0.49f}}));
  ASSERT_TRUE(SeedNode(*engine, a1_key,
                       {.leaf = {.q = 0.2f}, .moves = {b_nf6}, .priors = {1.0f}}));
  ASSERT_TRUE(SeedNode(*engine, a2_key,
                       {.leaf = {.q = -0.2f}, .moves = {w_nc3}, .priors = {1.0f}}));
  ASSERT_TRUE(SeedNode(*engine, b1_key,
                       {.leaf = {.q = 0.2f}, .moves = {b_nf6}, .priors = {1.0f}}));
  ASSERT_TRUE(SeedNode(*engine, b2_key,
                       {.leaf = {.q = -0.2f}, .moves = {w_nf3}, .priors = {1.0f}}));
  ASSERT_TRUE(SeedNode(*engine, transposed_key,
                       {.leaf = {.q = 0.2f, .d = 0.4f, .m = 25.0f},
                        .moves = {reply_quiet, reply_refute},
                        .priors = {0.51f, 0.49f}}));

  Metrics metrics;
  const VisitOrigin b2_origin{.key = b2_key, .history = path_b2};
  const VisitOrigin transposed_origin{.key = transposed_key, .history = path_a3};

  {
    const auto sync = GatherOne(*engine, b2_origin, metrics);
    ASSERT_TRUE(sync.leaves.empty());
    ASSERT_EQ(sync.out_of_order_completed_count, 1u);
  }

  int refute_visits_count = 0;
  for (int i = 0; i < 200 && refute_visits_count < 20; ++i) {
    const auto b = GatherOne(*engine, transposed_origin, metrics);
    if (b.leaves.empty()) continue;
    const auto& leaf = b.leaves[0];
    const bool is_refute = leaf.path[0].move == reply_refute;
    if (is_refute) ++refute_visits_count;
    ASSERT_TRUE(PublishLeafValue(
        *engine, leaf,
        ValueForLeafDepth(
            {.q = is_refute ? 0.90f : 0.20f,
             .d = is_refute ? 0.05f : 0.40f,
             .m = 24.0f},
            leaf.path.size()),
        metrics));
  }
  ASSERT_EQ(refute_visits_count, 20);

  const auto refresh = GatherOne(*engine, b2_origin, metrics);
  EXPECT_TRUE(refresh.leaves.empty());
  EXPECT_EQ(refresh.out_of_order_completed_count, 1u);

  const auto next_descend = GatherOne(*engine, b2_origin, metrics);
  EXPECT_EQ(next_descend.out_of_order_completed_count, 0u);
  ASSERT_EQ(next_descend.leaves.size(), 1u);
  engine->CancelPath(next_descend.leaves[0].path);

  ThinkingInfo info;
  engine->FillThinkingInfo(root, info);
  EXPECT_TRUE(info.score.has_value());
  EXPECT_TRUE(info.wdl.has_value());
}

class StopAfterFirstRoundSink final : public LeafSink {
 public:
  bool ShouldStopGathering() const override { return ++checks_count_ > 1; }
  bool IsInFlight(NodeKey key) const override {
    return inner_.IsInFlight(key);
  }
  LeafSubmitResult SubmitLeaf(const PendingLeaf& leaf,
                              NodeEval& eval) override {
    return inner_.SubmitLeaf(leaf, eval);
  }
  const std::vector<RecordedLeaf>& leaves() const { return inner_.leaves; }

 private:
  RecordingLeafSink inner_;
  mutable int checks_count_ = 0;
};

TEST(Lc5PuctTest, AbortRoundOnOooStopsParentSiblingSprayOnTerminal) {
  // White to move: Rg8# (g1g8) is checkmate; all other moves are non-terminal.
  PositionHistory history;
  history.Reset(Position::FromFen("k7/8/1K6/8/8/8/8/6R1 w - - 0 1"));
  const VisitOrigin root{.key = MakeNodeKey(history, 0), .history = history};

  const auto run_case = [&](bool is_abort_round_on_ooo, size_t& ooo_out,
                            size_t& queued_out) {
    OptionsParser parser = MakeOptionsParser(
        {{"CPuct", "4"},
         {"CPuctBase", "100"},
         {"CPuctFactor", "0"},
         {"FpuStrategy", "absolute"},
         {"FpuValue", "0"},
         {"MovesLeft", "false"},
         {"StickyEndgames", "false"},
         {"PriorDampBeta", "0"},
         {"UseUncertaintyWeighting", "false"},
         {"HistoryKeyLength", "0"},
         {"Rule50KeyThreshold", "0"},
         {"AbortRoundOnOoo", is_abort_round_on_ooo ? "true" : "false"}});
    auto engine = MakeSearchAlgorithm("puct-dag");
    engine->Configure(parser.GetOptionsDict(), kMlh);

    NodeEval root_eval;
    root_eval.moves = history.Last().GetBoard().GenerateLegalMoves();
    ASSERT_GE(root_eval.moves.size(), 2u);
    root_eval.priors.assign(root_eval.moves.size(), 0.001f);
    const Move mate_move =
        Move::White(Square(kFileG, kRank1), Square(kFileG, kRank8));
    size_t mate_index = root_eval.moves.size();
    size_t sibling_index = root_eval.moves.size();
    for (size_t i = 0; i < root_eval.moves.size(); ++i) {
      if (root_eval.moves[i] == mate_move) {
        mate_index = i;
      } else if (sibling_index == root_eval.moves.size()) {
        sibling_index = i;
      }
    }
    ASSERT_LT(mate_index, root_eval.moves.size());
    ASSERT_LT(sibling_index, root_eval.moves.size());
    // With cpuct=4, fpu=0:
    //   Before visit 1: mate prior 0.45 > sibling prior 0.42 -> picks mate.
    //   After 1 mate visit (q=+1, n=1):
    //     mate(n=1): 1.0 + 4*0.45/2 = 1.90 > sibling(n=0): 4*0.42 = 1.68
    //     mate(n=2): 1.0 + 4*0.45/3 = 1.60 < sibling(n=0): 1.68
    //   So a round with limit=2 picks mate (1) then sibling (1).
    root_eval.priors[mate_index] = 0.45f;
    root_eval.priors[sibling_index] = 0.42f;
    ASSERT_TRUE(SeedNode(*engine, root.key, root_eval));

    Metrics seed_metrics;
    const RecordedBatch first = GatherOne(*engine, root, seed_metrics);
    ASSERT_EQ(first.out_of_order_completed_count, 1u);
    ASSERT_TRUE(first.leaves.empty());

    StopAfterFirstRoundSink sink;
    Metrics metrics;
    const BatchGatherStats stats =
        engine->CreateBatchGatherer(root)->GatherBatch(
            {.target_batch_size = 2,
             .max_out_of_order_count = 2,
             .visit_budget_remaining = 2,
             .max_collision_visits_count = 2},
            sink, metrics);
    ooo_out = stats.out_of_order_completed_count;
    queued_out = sink.leaves().size();
    for (const auto& leaf : sink.leaves()) {
      engine->CancelPath(leaf.path);
    }
    engine->Clear();
  };

  size_t off_ooo = 0;
  size_t off_queued = 0;
  run_case(/*is_abort_round_on_ooo=*/false, off_ooo, off_queued);
  EXPECT_EQ(off_ooo, 1u);
  EXPECT_EQ(off_queued, 1u);

  size_t on_ooo = 0;
  size_t on_queued = 0;
  run_case(/*is_abort_round_on_ooo=*/true, on_ooo, on_queued);
  EXPECT_EQ(on_ooo, 1u);
  EXPECT_EQ(on_queued, 0u);
}

TEST(Lc5PuctTest, AbortRoundOnOooStopsParentSiblingSprayOnProven) {
  // White to move: Qf7-g7+ (f7g7) forces Black's sole legal reply Kh8xg7,
  // leaving K vs K (terminal draw), proving the non-terminal child after f7g7.
  PositionHistory history;
  history.Reset(Position::FromFen("7k/5Q2/4K3/8/8/8/8/8 w - - 0 1"));
  const VisitOrigin root{.key = MakeNodeKey(history, 0), .history = history};

  const auto run_case = [&](bool is_abort_round_on_ooo, size_t& ooo_out,
                            uint64_t& proven_out, size_t& queued_out) {
    OptionsParser parser = MakeOptionsParser(
        {{"CPuct", "4"},
         {"CPuctBase", "100"},
         {"CPuctFactor", "0"},
         {"FpuStrategy", "absolute"},
         {"FpuValue", "0"},
         {"MovesLeft", "false"},
         {"StickyEndgames", "true"},
         {"PriorDampBeta", "0"},
         {"UseUncertaintyWeighting", "false"},
         {"HistoryKeyLength", "0"},
         {"Rule50KeyThreshold", "0"},
         {"AbortRoundOnOoo", is_abort_round_on_ooo ? "true" : "false"}});
    auto engine = MakeSearchAlgorithm("puct-dag");
    engine->Configure(parser.GetOptionsDict(), kMlh);

    NodeEval root_eval;
    root_eval.moves = history.Last().GetBoard().GenerateLegalMoves();
    ASSERT_GE(root_eval.moves.size(), 2u);
    root_eval.priors.assign(root_eval.moves.size(), 0.001f);
    const Move draw_force_move =
        Move::White(Square(kFileF, kRank7), Square(kFileG, kRank7));
    const Move sibling_move =
        Move::White(Square(kFileF, kRank7), Square(kFileE, kRank7));
    size_t proven_index = root_eval.moves.size();
    size_t sibling_index = root_eval.moves.size();
    for (size_t i = 0; i < root_eval.moves.size(); ++i) {
      if (root_eval.moves[i] == draw_force_move) {
        proven_index = i;
      } else if (root_eval.moves[i] == sibling_move) {
        sibling_index = i;
      }
    }
    ASSERT_LT(proven_index, root_eval.moves.size());
    ASSERT_LT(sibling_index, root_eval.moves.size());
    // After 2 visits to f7g7 (q=0, n=2):
    //   puct_mult = 4 * sqrt(2) = 5.657.
    //   f7g7(n=2): 5.657*0.60/3 = 1.131 > sibling(n=0): 5.657*0.17 = 0.962
    //   f7g7(n=3): 5.657*0.60/4 = 0.849 < sibling(n=0): 0.962
    // So a round with limit=2 picks f7g7 (1) then sibling (1).
    root_eval.priors[proven_index] = 0.60f;
    root_eval.priors[sibling_index] = 0.17f;
    ASSERT_TRUE(SeedNode(*engine, root.key, root_eval));

    // Visit 1: materialize child after f7g7 (Black has sole reply Kh8xg7).
    Metrics seed_metrics;
    const RecordedBatch b1 = GatherOne(*engine, root, seed_metrics);
    ASSERT_EQ(b1.leaves.size(), 1u);
    ASSERT_TRUE(PublishLeafValue(*engine, b1.leaves[0],
                                 {.q = 0.0f, .d = 1.0f, .m = 2.0f},
                                 seed_metrics));
    // Visit 2: descend through f7g7 into Kh8xg7 (terminal insufficient
    // material), proving the non-terminal child after f7g7 as a draw.
    const RecordedBatch b2 = GatherOne(*engine, root, seed_metrics);
    ASSERT_EQ(b2.out_of_order_completed_count, 1u);
    ASSERT_TRUE(b2.leaves.empty());

    StopAfterFirstRoundSink sink;
    Metrics metrics;
    const BatchGatherStats stats =
        engine->CreateBatchGatherer(root)->GatherBatch(
            {.target_batch_size = 2,
             .max_out_of_order_count = 2,
             .visit_budget_remaining = 2,
             .max_collision_visits_count = 2},
            sink, metrics);
    ooo_out = stats.out_of_order_completed_count;
    proven_out = metrics.proven_visits_count.load();
    queued_out = sink.leaves().size();
    for (const auto& leaf : sink.leaves()) {
      engine->CancelPath(leaf.path);
    }
    engine->Clear();
  };

  size_t off_ooo = 0;
  uint64_t off_proven = 0;
  size_t off_queued = 0;
  run_case(/*is_abort_round_on_ooo=*/false, off_ooo, off_proven, off_queued);
  EXPECT_EQ(off_ooo, 1u);
  EXPECT_EQ(off_proven, 1u);
  EXPECT_EQ(off_queued, 1u);

  size_t on_ooo = 0;
  uint64_t on_proven = 0;
  size_t on_queued = 0;
  run_case(/*is_abort_round_on_ooo=*/true, on_ooo, on_proven, on_queued);
  EXPECT_EQ(on_ooo, 1u);
  EXPECT_EQ(on_proven, 1u);
  EXPECT_EQ(on_queued, 0u);
}

TEST(Lc5PuctTest, AbortRoundOnOooStopsParentSiblingSprayOnDiverged) {
  const VisitOrigin root = StartOrigin(/*history_key_length=*/0);
  const auto run_case = [&](bool is_abort_round_on_ooo, size_t& depth_out,
                            bool& is_child0_out) {
    OptionsParser parser = MakeOptionsParser(
        {{"CPuct", "4"},
         {"CPuctBase", "100"},
         {"CPuctFactor", "0"},
         {"FpuStrategy", "absolute"},
         {"FpuValue", "0"},
         {"MovesLeft", "false"},
         {"StickyEndgames", "false"},
         {"PriorDampBeta", "0"},
         {"UseUncertaintyWeighting", "false"},
         {"HistoryKeyLength", "0"},
         {"Rule50KeyThreshold", "0"},
         {"AbortRoundOnOoo", is_abort_round_on_ooo ? "true" : "false"}});
    auto engine = MakeSearchAlgorithm("puct-dag");
    engine->Configure(parser.GetOptionsDict(), kMlh);

    NodeEval root_eval;
    root_eval.moves = root.history.Last().GetBoard().GenerateLegalMoves();
    ASSERT_GE(root_eval.moves.size(), 2u);
    root_eval.priors.assign(root_eval.moves.size(), 0.001f);
    // Edge 0 (prior 0.45) vs edge 1 (prior 0.20):
    //   After 1 visit to edge 0 (q=0, n=1):
    //     edge 0 (n=1): 0.0 + 4*0.45/2 = 0.90 > edge 1 (n=0): 4*0.20 = 0.80
    //     edge 0 (n=2): 0.0 + 4*0.45/3 = 0.60 < edge 1 (n=0): 0.80
    //   So Round 1 with limit=2 picks edge 0 (1) then edge 1 (1).
    root_eval.priors[0] = 0.45f;
    root_eval.priors[1] = 0.20f;
    ASSERT_TRUE(SeedNode(*engine, root.key, root_eval));

    // Materialize edge 0's child with q=0.0.
    Metrics seed_metrics;
    const RecordedBatch b1 = GatherOne(*engine, root, seed_metrics);
    ASSERT_EQ(b1.leaves.size(), 1u);
    const Move child_move = b1.leaves[0].path[0].move;
    ASSERT_TRUE(PublishLeafValue(*engine, b1.leaves[0],
                                 {.q = 0.0f, .d = 0.0f, .m = 20.0f},
                                 seed_metrics));

    // Advance child's stats independently (as if via a transposition) so its
    // parent-frame Q jumps from 0.0 to +0.45, triggering kNodeDiverged.
    PositionHistory child_history = root.history;
    child_history.Append(child_move);
    const VisitOrigin child_origin{.key = MakeNodeKey(child_history, 0),
                                   .history = child_history};
    const RecordedBatch b2 = GatherOne(*engine, child_origin, seed_metrics);
    ASSERT_EQ(b2.leaves.size(), 1u);
    // Leaf is White-to-move (+0.90) -> Black child gets -0.90 (mean -0.45) ->
    // root's edge 0 sees +0.45 on divergence refresh.
    ASSERT_TRUE(PublishLeafValue(*engine, b2.leaves[0],
                                 {.q = 0.90f, .d = 0.0f, .m = 19.0f},
                                 seed_metrics));

    // Gather a full batch of budget 2 without stopping early:
    // - AbortRoundOnOoo=false: Round 1 hits kNodeDiverged on edge 0 AND sprays
    //   edge 1 (depth 1 sibling leaf) in the same round.
    // - AbortRoundOnOoo=true: Round 1 aborts edge 1; Round 2 sees edge 0's
    //   refreshed Q (+0.45) and descends into edge 0's subtree (depth 2 leaf).
    RecordingLeafSink sink;
    Metrics metrics;
    const BatchGatherStats stats =
        engine->CreateBatchGatherer(root)->GatherBatch(
            {.target_batch_size = 2,
             .max_out_of_order_count = 2,
             .visit_budget_remaining = 2,
             .max_collision_visits_count = 2},
            sink, metrics);
    ASSERT_EQ(stats.out_of_order_completed_count, 1u);
    ASSERT_EQ(sink.leaves.size(), 1u);
    depth_out = sink.leaves[0].path.size();
    is_child0_out = sink.leaves[0].path[0].move == child_move;
    for (const auto& leaf : sink.leaves) {
      engine->CancelPath(leaf.path);
    }
    engine->Clear();
  };

  size_t off_depth = 0;
  bool off_went_to_child0 = false;
  run_case(/*is_abort_round_on_ooo=*/false, off_depth, off_went_to_child0);
  EXPECT_EQ(off_depth, 1u);
  EXPECT_FALSE(off_went_to_child0);

  size_t on_depth = 0;
  bool on_went_to_child0 = false;
  run_case(/*is_abort_round_on_ooo=*/true, on_depth, on_went_to_child0);
  EXPECT_EQ(on_depth, 2u);
  EXPECT_TRUE(on_went_to_child0);
}

TEST(Lc5PuctTest, ApplyRule50ThresholdCrossingStripsOnlyNonMateBounds) {
  const GameResultBounds unknown{};
  // Draw and partial bounds may originate from kRule50 and must be cleared.
  for (const GameResultBounds non_mate :
       {GameResultBounds{.lower = 0, .upper = 0, .plies = 2},
        GameResultBounds{.lower = 0, .upper = 1, .plies = 0},
        GameResultBounds{.lower = -1, .upper = 0, .plies = 0}, unknown}) {
    TestPolicy::BackupValue backup{.value = {.q = 0.0f, .d = 1.0f, .m = 2.0f},
                                   .bounds = non_mate};
    TestPolicy::ApplyRule50ThresholdCrossing(backup);
    EXPECT_EQ(backup.bounds, unknown);
    EXPECT_TRUE(backup.is_rule50_crossing);
  }
  // Proven checkmate win/loss bounds are rule50-independent and survive.
  for (const GameResultBounds mate :
       {GameResultBounds{.lower = 1, .upper = 1, .plies = 5},
        GameResultBounds{.lower = -1, .upper = -1, .plies = 4}}) {
    TestPolicy::BackupValue backup{
        .value = {.q = static_cast<float>(mate.lower), .d = 0.0f, .m = 4.0f},
        .bounds = mate};
    TestPolicy::ApplyRule50ThresholdCrossing(backup);
    EXPECT_EQ(backup.bounds, mate);
    EXPECT_TRUE(backup.is_rule50_crossing);
  }
}

TEST(Lc5PuctTest, Rule50ThresholdCrossingPreventsGhiPoisoningAndSpin) {
  // Legal position at rule50 = 98: Ke1-f1 (r50 = 99), Ke8-f8 (r50 = 100,
  // kRule50).
  const Move ke1f1 = Move::White({kFileE, kRank1}, {kFileF, kRank1});
  Move ke8f8 = Move::White({kFileE, kRank8}, {kFileF, kRank8});
  ke8f8.Flip();
  constexpr std::string_view kFen98 = "4k3/8/8/8/8/8/3R4/4K3 w - - 98 60";

  // Case 1: threshold = 99 -> root (r50 = 98) is merged (< 99), child
  // (r50 = 99) and grandchild (r50 = 100) are exact (>= 99).
  {
    constexpr int kThreshold = 99;
    auto engine = MakeConfiguredEngine("puct-dag", /*sticky_endgames=*/true,
                                       /*history_key_length=*/0,
                                       /*use_uncertainty_weighting=*/false,
                                       kThreshold);
    PositionHistory h_root;
    h_root.Reset(Position::FromFen(kFen98));
    PositionHistory h_child = h_root;
    h_child.Append(ke1f1);
    ASSERT_EQ(h_child.Last().GetRule50Ply(), 99);
    PositionHistory h_leaf = h_child;
    h_leaf.Append(ke8f8);
    ASSERT_EQ(h_leaf.Last().GetRule50Ply(), 100);

    const VisitOrigin root{.key = MakeNodeKey(h_root, 0, kThreshold),
                           .history = h_root};
    const NodeKey child_key = MakeNodeKey(h_child, 0, kThreshold);
    const NodeKey leaf_key = MakeNodeKey(h_leaf, 0, kThreshold);

    // Pre-insert single-edge chain root -> child; leaf is kRule50 terminal.
    ASSERT_TRUE(
        SeedNode(*engine, root.key, {.moves = {ke1f1}, .priors = {1.0f}}));
    ASSERT_TRUE(
        SeedNode(*engine, child_key, {.moves = {ke8f8}, .priors = {1.0f}}));

    Metrics metrics;
    auto gatherer = engine->CreateBatchGatherer(root);
    RecordingLeafSink sink;
    const BatchGatherStats first =
        gatherer->GatherBatch({.target_batch_size = 1,
                               .max_out_of_order_count = 4,
                               .visit_budget_remaining = 1,
                               .max_collision_visits_count = 1},
                              sink, metrics);
    EXPECT_EQ(first.out_of_order_completed_count, 1u);
    EXPECT_TRUE(sink.leaves.empty());

    // Exact-keyed nodes at r50 >= 99 prove the 50-move draw accurately.
    EXPECT_TRUE(engine->GetNodeSummary(leaf_key).decided);
    EXPECT_TRUE(engine->GetNodeSummary(child_key).decided);
    // Merged node at r50 = 98 (shared with r50 = 0..98) must NOT be stamped as
    // a proven draw!
    EXPECT_FALSE(engine->GetNodeSummary(root.key).decided);

    // Revisiting root -> child must hit child as kNodeProven (1 OOO visit, no
    // kNodeDiverged spin) and still leave root unproven.
    const BatchGatherStats second =
        gatherer->GatherBatch({.target_batch_size = 1,
                               .max_out_of_order_count = 4,
                               .visit_budget_remaining = 1,
                               .max_collision_visits_count = 1},
                              sink, metrics);
    EXPECT_EQ(second.out_of_order_completed_count, 1u);
    EXPECT_EQ(metrics.proven_visits_count.load(), 1u);
    EXPECT_FALSE(engine->GetNodeSummary(root.key).decided);
    engine->Clear();
  }

  // Case 2: threshold = 60 -> root (r50 = 98) is >= 60 (exact), so the 50-move
  // draw proof propagates all the way to root!
  {
    constexpr int kThreshold = 60;
    auto engine = MakeConfiguredEngine("puct-dag", /*sticky_endgames=*/true,
                                       /*history_key_length=*/0,
                                       /*use_uncertainty_weighting=*/false,
                                       kThreshold);
    PositionHistory h_root;
    h_root.Reset(Position::FromFen(kFen98));
    PositionHistory h_child = h_root;
    h_child.Append(ke1f1);

    const VisitOrigin root{.key = MakeNodeKey(h_root, 0, kThreshold),
                           .history = h_root};
    const NodeKey child_key = MakeNodeKey(h_child, 0, kThreshold);

    ASSERT_TRUE(
        SeedNode(*engine, root.key, {.moves = {ke1f1}, .priors = {1.0f}}));
    ASSERT_TRUE(
        SeedNode(*engine, child_key, {.moves = {ke8f8}, .priors = {1.0f}}));

    Metrics metrics;
    RecordingLeafSink sink;
    // Visit 1 refreshes root -> pre-inserted child via DAG divergence; Visit 2
    // descends to the kRule50 leaf and proves both child and root.
    const BatchGatherStats stats =
        engine->CreateBatchGatherer(root)->GatherBatch(
            {.target_batch_size = 1,
             .max_out_of_order_count = 4,
             .visit_budget_remaining = 2,
             .max_collision_visits_count = 1},
            sink, metrics);
    EXPECT_EQ(stats.out_of_order_completed_count, 2u);
    EXPECT_TRUE(engine->GetNodeSummary(child_key).decided);
    EXPECT_TRUE(engine->GetNodeSummary(root.key).decided);
    engine->Clear();
  }
}

}  // namespace
}  // namespace lczero::lc5

int main(int argc, char** argv) {
  lczero::InitializeMagicBitboards();
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}

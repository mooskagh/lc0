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
#include <cmath>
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
#include "utils/exception.h"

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
          .fpu_loss_prop = 0.0f,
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
    int history_key_length = 7, int rule50_key_threshold = 0) {
  const std::string history_len_str = std::to_string(history_key_length);
  const std::string rule50_threshold_str = std::to_string(rule50_key_threshold);
  OptionsParser parser =
      MakeOptionsParser({{"CPuct", "1"},
                         {"CPuctBase", "100"},
                         {"CPuctFactor", "0"},
                         {"FpuStrategy", "absolute"},
                         {"FpuValue", "0"},
                         {"MovesLeft", "false"},
                         {"StickyEndgames", sticky_endgames ? "true" : "false"},
                         {"HistoryKeyLength", history_len_str},
                         {"Rule50KeyThreshold", rule50_threshold_str}});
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
  EXPECT_EQ(params.fpu_loss_prop, defaults.fpu_loss_prop);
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
  EXPECT_EQ(params.drift_parity.beta, defaults.drift_parity.beta);
  EXPECT_EQ(params.drift_parity.max_bonus, defaults.drift_parity.max_bonus);
  EXPECT_EQ(params.drift_parity.q_gap_margin,
            defaults.drift_parity.q_gap_margin);
}

TEST(Lc5PuctTest, OptionsReachParams) {
  OptionsParser parser;
  PopulatePolicyOptions(&parser);
  parser.SetUciOption("CPuct", "3");
  parser.SetUciOption("FpuStrategy", "absolute");
  parser.SetUciOption("FpuLossProp", "0.25");
  parser.SetUciOption("MovesLeft", "true");
  parser.SetUciOption("MovesLeftSlope", "0.01");
  parser.SetUciOption("StickyEndgames", "true");
  parser.SetUciOption("DriftParityBeta", "1.25");
  parser.SetUciOption("DriftParityMaxBonus", "0.2");
  parser.SetUciOption("DriftParityQGapMargin", "0.4");
  const auto params = PuctParams::FromOptions(parser.GetOptionsDict(), kMlh);
  EXPECT_EQ(params.cpuct, 3.0f);
  EXPECT_EQ(params.fpu_strategy, FpuStrategy::kAbsolute);
  EXPECT_FLOAT_EQ(params.fpu_loss_prop, 0.25f);
  EXPECT_TRUE(params.moves_left.enabled);
  EXPECT_EQ(params.moves_left.slope, 0.01f);
  EXPECT_TRUE(params.sticky_endgames);
  EXPECT_FLOAT_EQ(params.drift_parity.beta, 1.25f);
  EXPECT_FLOAT_EQ(params.drift_parity.max_bonus, 0.2f);
  EXPECT_FLOAT_EQ(params.drift_parity.q_gap_margin, 0.4f);
  // Without a moves-left head the option has no effect.
  EXPECT_FALSE(
      PuctParams::FromOptions(parser.GetOptionsDict(), MakeAttributes(false))
          .moves_left.enabled);
  parser.SetUciOption("MovesLeft", "false");
  EXPECT_FALSE(PuctParams::FromOptions(parser.GetOptionsDict(), kMlh)
                   .moves_left.enabled);
}

TEST(Lc5PuctTest, FpuLossPropOptionBounds) {
  OptionsParser parser;
  PopulatePolicyOptions(&parser);
  EXPECT_NO_THROW(parser.SetUciOption("FpuLossProp", "0.0"));
  EXPECT_FLOAT_EQ(
      PuctParams::FromOptions(parser.GetOptionsDict(), kMlh).fpu_loss_prop,
      0.0f);
  EXPECT_NO_THROW(parser.SetUciOption("FpuLossProp", "1.0"));
  EXPECT_FLOAT_EQ(
      PuctParams::FromOptions(parser.GetOptionsDict(), kMlh).fpu_loss_prop,
      1.0f);
  EXPECT_THROW(parser.SetUciOption("FpuLossProp", "-0.01"), Exception);
  EXPECT_THROW(parser.SetUciOption("FpuLossProp", "1.01"), Exception);
}

TEST(Lc5PuctTest, FpuLossPropZeroMatchesBaselineBitIdentically) {
  auto params = TestParams();
  params.cpuct = 0.0f;
  params.fpu_strategy = FpuStrategy::kReduction;
  params.fpu_value = 0.5f;
  params.fpu_loss_prop = 0.0f;
  params.moves_left.enabled = false;

  // With cpuct=0 and moves_left disabled, U=0 for all edges, so PickOneEdge
  // compares edge 0's Q directly against FPU with zero addition rounding.
  // visited_policy = 0.25 -> sqrt(visited_policy) = 0.5 -> reduction = 0.25.
  for (const float node_q : {-0.875f, -0.5f, 0.0f, 0.5f, 0.875f}) {
    SCOPED_TRACE(node_q);
    const float expected_base_fpu = node_q - 0.25f;
    const Node above = MakeNode(
        {.visits = 2, .q = node_q},
        {MakeEdge(kFileA, 0.25f), MakeEdge(kFileB, 0.125f)},
        {{.visits = 1, .q = std::nextafter(expected_base_fpu, 2.0f)}});
    const Node below = MakeNode(
        {.visits = 2, .q = node_q},
        {MakeEdge(kFileA, 0.25f), MakeEdge(kFileB, 0.125f)},
        {{.visits = 1, .q = std::nextafter(expected_base_fpu, -2.0f)}});
    EXPECT_EQ(PickOneEdge(above, params), 0u);
    EXPECT_EQ(PickOneEdge(below, params), 1u);
  }
}

TEST(Lc5PuctTest, FpuLossPropAsymmetryAndMonotonicity) {
  // Measure effective FPU via public PickEdgesForBatch by binary-searching the
  // tried edge Q that ties an untried edge with identical U term (0.125).
  const auto probe_fpu = [](float node_q, float fpu_value,
                            float fpu_loss_prop) {
    auto params = TestParams();
    params.fpu_strategy = FpuStrategy::kReduction;
    params.fpu_value = fpu_value;
    params.fpu_loss_prop = fpu_loss_prop;
    params.moves_left.enabled = false;
    float low = -2.0f;
    float high = 2.0f;
    for (int iter_index = 0; iter_index < 30; ++iter_index) {
      const float mid = 0.5f * (low + high);
      const Node node =
          MakeNode({.visits = 2, .q = node_q},
                   {MakeEdge(kFileA, 0.25f), MakeEdge(kFileB, 0.125f)},
                   {{.visits = 1, .q = mid}});
      if (PickOneEdge(node, params) == 0u) {
        high = mid;
      } else {
        low = mid;
      }
    }
    return 0.5f * (low + high);
  };

  constexpr float kFpuValue = 0.33f;
  constexpr float kLossProp = 0.10f;
  const float win_base = probe_fpu(0.8f, kFpuValue, 0.0f);
  const float win_asym = probe_fpu(0.8f, kFpuValue, kLossProp);
  const float eq_base = probe_fpu(0.0f, kFpuValue, 0.0f);
  const float eq_asym = probe_fpu(0.0f, kFpuValue, kLossProp);
  const float lose_base = probe_fpu(-0.8f, kFpuValue, 0.0f);
  const float lose_asym = probe_fpu(-0.8f, kFpuValue, kLossProp);

  // Matches KataGo blend: (1 - p) * base_fpu + p * (-1.0).
  EXPECT_NEAR(win_asym, (1.0f - kLossProp) * win_base - kLossProp, 1e-5f);
  EXPECT_NEAR(eq_asym, (1.0f - kLossProp) * eq_base - kLossProp, 1e-5f);
  EXPECT_NEAR(lose_asym, (1.0f - kLossProp) * lose_base - kLossProp, 1e-5f);

  // Positive FpuLossProp lowers FPU much more strongly when winning than when
  // equal or losing (here ~0.1635 vs ~0.0835 vs ~0.0035).
  const float win_drop = win_base - win_asym;
  const float eq_drop = eq_base - eq_asym;
  const float lose_drop = lose_base - lose_asym;
  EXPECT_GT(win_drop, 1.9f * eq_drop);
  EXPECT_GT(eq_drop, 10.0f * lose_drop);
  EXPECT_GT(win_drop, 40.0f * lose_drop);

  // Concrete selection effect: in a winning node (Q=+0.8), a positive
  // FpuLossProp keeps search focused on the winning tried move instead of
  // exploring an untried move, while in a losing node (Q=-0.8) exploration of
  // the untried defensive move is preserved.
  auto baseline_params = TestParams();
  baseline_params.fpu_strategy = FpuStrategy::kReduction;
  baseline_params.fpu_value = kFpuValue;
  baseline_params.fpu_loss_prop = 0.0f;
  baseline_params.moves_left.enabled = false;
  auto asym_params = baseline_params;
  asym_params.fpu_loss_prop = kLossProp;

  // At Q=+0.8, visited_policy=0.25: base_fpu=0.635, asym_fpu=0.4715.
  // Tried edge Q=0.55 loses to untried under baseline, wins under FpuLossProp.
  const Node winning_node =
      MakeNode({.visits = 2, .q = 0.8f},
               {MakeEdge(kFileA, 0.25f), MakeEdge(kFileB, 0.125f)},
               {{.visits = 1, .q = 0.55f}});
  EXPECT_EQ(PickOneEdge(winning_node, baseline_params), 1u);
  EXPECT_EQ(PickOneEdge(winning_node, asym_params), 0u);

  // At Q=-0.8, visited_policy=0.25: base_fpu=-0.965, asym_fpu=-0.9685.
  // Tried edge Q=-0.98 still yields to the untried defensive move under both.
  const Node losing_node =
      MakeNode({.visits = 2, .q = -0.8f},
               {MakeEdge(kFileA, 0.25f), MakeEdge(kFileB, 0.125f)},
               {{.visits = 1, .q = -0.98f}});
  EXPECT_EQ(PickOneEdge(losing_node, baseline_params), 1u);
  EXPECT_EQ(PickOneEdge(losing_node, asym_params), 1u);

  // Monotonicity across Q in {-0.9, -0.5, 0.0, +0.5, +0.9} for p in [0, 1).
  float prev_fpu = -std::numeric_limits<float>::infinity();
  for (const float node_q : {-0.9f, -0.5f, 0.0f, 0.5f, 0.9f}) {
    const float cur_fpu = probe_fpu(node_q, kFpuValue, kLossProp);
    EXPECT_GT(cur_fpu, prev_fpu);
    prev_fpu = cur_fpu;
  }

  // Deeply losing node where base_fpu < -1.0 is lifted toward -1.0.
  const float deep_base = probe_fpu(-0.9f, 0.5f, 0.0f);
  const float deep_asym = probe_fpu(-0.9f, 0.5f, 0.2f);
  EXPECT_LT(deep_base, -1.0f);
  EXPECT_GT(deep_asym, deep_base);
  EXPECT_LT(deep_asym, -1.0f);

  // FpuLossProp == 1.0 blends completely to -1.0 regardless of node Q.
  EXPECT_NEAR(probe_fpu(0.9f, kFpuValue, 1.0f), -1.0f, 1e-5f);
  EXPECT_NEAR(probe_fpu(-0.9f, kFpuValue, 1.0f), -1.0f, 1e-5f);
}

TEST(Lc5PuctTest, FpuLossPropIgnoredInAbsoluteMode) {
  auto params = TestParams();
  params.fpu_strategy = FpuStrategy::kAbsolute;
  params.fpu_value = 0.25f;
  params.fpu_loss_prop = 0.5f;
  params.moves_left.enabled = false;

  // With identical U terms (0.125), edge 0 beats untried edge 1 iff Q > 0.25.
  const Node above =
      MakeNode({.visits = 2, .q = 0.9f},
               {MakeEdge(kFileA, 0.25f), MakeEdge(kFileB, 0.125f)},
               {{.visits = 1, .q = 0.26f}});
  const Node below =
      MakeNode({.visits = 2, .q = 0.9f},
               {MakeEdge(kFileA, 0.25f), MakeEdge(kFileB, 0.125f)},
               {{.visits = 1, .q = 0.24f}});
  EXPECT_EQ(PickOneEdge(above, params), 0u);
  EXPECT_EQ(PickOneEdge(below, params), 1u);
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

  // Partial bounds {0, 1} / {-1, 0} do NOT clamp Q (matching classic and
  // dag_classic): edge A (-0.1) still beats partially bounded edge B (-0.5).
  node = MakeBoundedNode(
      2, {GameResultBounds{}, GameResultBounds{.lower = 0, .upper = 1}});
  node.tried()[0].stats.q = -0.1f;
  node.tried()[1].stats.q = -0.5f;
  EXPECT_EQ(PickOneEdge(node, params), 0u);
  params.sticky_endgames = false;
  EXPECT_EQ(PickOneEdge(node, params), 0u);

  // Proven draw {0, 0} DOES override stale negative Q (-0.5 -> 0.0), beating
  // unproven edge A (-0.1) under StickyEndgames.
  node = MakeBoundedNode(2, {GameResultBounds{}, kDraw});
  node.tried()[0].stats.q = -0.1f;
  node.tried()[1].stats.q = -0.5f;
  params.sticky_endgames = true;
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

  // Equal visits: proven draw overrides noisy positive Q to 0 so an unproven
  // positive edge wins; partially bounded {-1, 0} and {0, 1} do NOT clamp Q.
  node = MakeBoundedNode(2, {kDraw, GameResultBounds{}});
  node.tried()[0].stats.q = 0.5f;
  node.tried()[1].stats.q = 0.2f;
  EXPECT_EQ(TestPolicy::GetBestMove(node, params), node.edges()[1].move);
  EXPECT_EQ(TestPolicy::GetBestMove(node, TestParams()), node.edges()[0].move);

  node = MakeBoundedNode(2, {GameResultBounds{.lower = -1, .upper = 0},
                             GameResultBounds{.lower = 0, .upper = 1}});
  node.tried()[0].stats.q = 0.5f;  // Stays 0.5 (not clamped).
  node.tried()[1].stats.q = 0.1f;  // Stays 0.1.
  EXPECT_EQ(TestPolicy::GetBestMove(node, params), node.edges()[0].move);
  EXPECT_EQ(TestPolicy::GetBestMove(node, TestParams()), node.edges()[0].move);
}

TEST(Lc5PuctTest, StickyFillThinkingInfoDoesNotClampPartiallyBoundedQ) {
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

  // Partial bounds {0, 1} and {-1, 0} preserve raw (Q, D) without clamping so
  // WDL stays coherent (matching classic and dag_classic).
  Node node = MakeBoundedNode(2, {kDraw, GameResultBounds{}});
  node.stats.bounds = {.lower = 0, .upper = 1};
  node.stats.q = -0.3f;
  node.stats.d = 0.2f;
  ThinkingInfo info;
  TestPolicy::FillThinkingInfo(node, params, info);
  EXPECT_EQ(info.mate, std::nullopt);
  EXPECT_EQ(info.score, CentipawnsFromQ(-0.3f));
  expect_wdl(info.wdl, -0.3f, 0.2f);

  // Unclamped when StickyEndgames is off as well.
  TestPolicy::FillThinkingInfo(node, TestParams(), info);
  EXPECT_EQ(info.score, CentipawnsFromQ(-0.3f));
  expect_wdl(info.wdl, -0.3f, 0.2f);

  // At most a draw {-1, 0} with positive raw Q also preserves raw Q.
  node.stats.bounds = {.lower = -1, .upper = 0};
  node.stats.q = 0.3f;
  TestPolicy::FillThinkingInfo(node, params, info);
  EXPECT_EQ(info.mate, std::nullopt);
  EXPECT_EQ(info.score, CentipawnsFromQ(0.3f));
  expect_wdl(info.wdl, 0.3f, 0.2f);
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
  // because `edge` is already proven under StickyEndgames, looser unproven
  // child stats do NOT trigger a divergence short-circuit (which would spin
  // against the proven-edge lock); descent proceeds cleanly while preserving
  // the proven bound and exact proven value.
  for (int i = 0; i < 4; ++i) {
    const auto other = GatherOne(*engine, child, metrics);
    ASSERT_EQ(other.leaves.size(), 1u);
    BackupLeaf(*engine, other.leaves[0], {.q = 0.5f}, metrics);
  }
  const auto descend = GatherOne(*engine, root, metrics);
  ASSERT_EQ(descend.leaves.size(), 1u);
  EXPECT_EQ(descend.leaves[0].path.size(), 2u);
  BackupLeaf(*engine, descend.leaves[0], {.q = 0.5f}, metrics);
  const NodeSummary after_descend = engine->GetNodeSummary(root.key);
  EXPECT_TRUE(after_descend.decided);
  ASSERT_EQ(after_descend.tried_edges.size(), 1u);
  EXPECT_FLOAT_EQ(after_descend.tried_edges[0].wl, -1.0f);
  EXPECT_TRUE(after_descend.tried_edges[0].is_proven_loss);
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
  EXPECT_TRUE(sticky_summary.tried_edges[0].is_proven_loss);
  EXPECT_EQ(sticky_summary.tried_edges[1].visits, 2u);
  EXPECT_FLOAT_EQ(sticky_summary.tried_edges[1].wl, 0.0f);
  EXPECT_FLOAT_EQ(sticky_summary.tried_edges[1].d, 0.4f);
  EXPECT_FALSE(sticky_summary.tried_edges[1].is_proven_loss);
  EXPECT_EQ(sticky_summary.tried_edges[2].visits, 1u);
  EXPECT_FALSE(sticky_summary.tried_edges[2].is_proven_loss);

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
  EXPECT_FALSE(non_sticky_summary.tried_edges[0].is_proven_loss);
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
                                       /*history_key_length=*/0, kThreshold);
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
    // Give root a non-zero initial eval so we can distinguish an unproven
    // blended root from a snapped proven draw via FillThinkingInfo.
    ASSERT_TRUE(engine->InsertNode(root.key, {.leaf = {.q = 0.5f, .d = 0.0f},
                                              .moves = {ke1f1},
                                              .priors = {1.0f}}));
    ASSERT_TRUE(
        engine->InsertNode(child_key, {.moves = {ke8f8}, .priors = {1.0f}}));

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
    // a proven draw (its WDL must reflect the blended mean, not snapped d=1).
    ThinkingInfo root_info;
    engine->FillThinkingInfo(root, root_info);
    ASSERT_TRUE(root_info.wdl.has_value());
    EXPECT_LT(root_info.wdl->d, 1000);

    // Revisiting root -> child must hit child as kNodeProven (1 OOO visit, no
    // kNodeDiverged spin) and still leave root unproven.
    const BatchGatherStats second =
        gatherer->GatherBatch({.target_batch_size = 1,
                               .max_out_of_order_count = 4,
                               .visit_budget_remaining = 1,
                               .max_collision_visits_count = 1},
                              sink, metrics);
    EXPECT_EQ(second.out_of_order_completed_count, 1u);
    EXPECT_EQ(metrics.proven_visits.load(), 1u);
    engine->FillThinkingInfo(root, root_info);
    ASSERT_TRUE(root_info.wdl.has_value());
    EXPECT_LT(root_info.wdl->d, 1000);
    engine->Clear();
  }

  // Case 2: threshold = 60 -> root (r50 = 98) is >= 60 (exact), so the 50-move
  // draw proof propagates all the way to root!
  {
    constexpr int kThreshold = 60;
    auto engine = MakeConfiguredEngine("puct-dag", /*sticky_endgames=*/true,
                                       /*history_key_length=*/0, kThreshold);
    PositionHistory h_root;
    h_root.Reset(Position::FromFen(kFen98));
    PositionHistory h_child = h_root;
    h_child.Append(ke1f1);

    const VisitOrigin root{.key = MakeNodeKey(h_root, 0, kThreshold),
                           .history = h_root};
    const NodeKey child_key = MakeNodeKey(h_child, 0, kThreshold);

    ASSERT_TRUE(engine->InsertNode(root.key, {.leaf = {.q = 0.5f, .d = 0.0f},
                                              .moves = {ke1f1},
                                              .priors = {1.0f}}));
    ASSERT_TRUE(
        engine->InsertNode(child_key, {.moves = {ke8f8}, .priors = {1.0f}}));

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
    ThinkingInfo root_info;
    engine->FillThinkingInfo(root, root_info);
    ASSERT_TRUE(root_info.wdl.has_value());
    EXPECT_EQ(root_info.wdl->d, 1000);
    engine->Clear();
  }
}

TEST(Lc5PuctTest, PuctDagProvenLossSwapDropsNodeQMonotonicallyAndSnapsOnProof) {
  // Post-mortem regression test: defender node `defender` has own NN eval +0.30
  // and 100 visits down main defense `def_0` averaging q = -0.50 (so defender
  // mean is ~-0.492 and attacker's edge `attack` is ~+0.492). When `def_0` is
  // proven mated while alternative defense `def_1` remains unproven, PuctDag's
  // O(1) swap must rewrite all prior visits of `def_0` to -1.0, dropping
  // defender Q monotonically to (0.30 + 101 * -1.0) / 102 (~-0.987) and raising
  // attacker Q monotonically to ~+0.987 (NOT inverting sign upward). Once
  // `def_1` is also proven lost, `defender` snaps to exact {-1, 0, plies} and
  // immediately proves `attacker` won.
  const VisitOrigin attacker = StartOrigin();
  const auto attacker_legal =
      attacker.history.Last().GetBoard().GenerateLegalMoves();
  const Move attack_move = attacker_legal[0];
  const Move alt_attack = attacker_legal[1];

  VisitOrigin defender = attacker;
  defender.history.Append(attack_move);
  defender.key = MakeNodeKey(defender.history, 0);
  auto def_legal = defender.history.Last().GetBoard().GenerateLegalMoves();
  absl::c_sort(def_legal,
               [](Move a, Move b) { return a.raw_data() < b.raw_data(); });
  const Move def_0 = def_legal[0];
  const Move def_1 = def_legal[1];

  VisitOrigin def_0_child = defender;
  def_0_child.history.Append(def_0);
  def_0_child.key = MakeNodeKey(def_0_child.history, 0);
  const Move mate_reply_0 =
      def_0_child.history.Last().GetBoard().GenerateLegalMoves()[0];
  VisitOrigin mate_leaf_0 = def_0_child;
  mate_leaf_0.history.Append(mate_reply_0);
  mate_leaf_0.key = MakeNodeKey(mate_leaf_0.history, 0);

  VisitOrigin def_1_child = defender;
  def_1_child.history.Append(def_1);
  def_1_child.key = MakeNodeKey(def_1_child.history, 0);
  const Move mate_reply_1 =
      def_1_child.history.Last().GetBoard().GenerateLegalMoves()[0];
  VisitOrigin mate_leaf_1 = def_1_child;
  mate_leaf_1.history.Append(mate_reply_1);
  mate_leaf_1.key = MakeNodeKey(mate_leaf_1.history, 0);

  OptionsParser parser = MakeOptionsParser({{"CPuct", "1"},
                                            {"CPuctBase", "100"},
                                            {"CPuctFactor", "0"},
                                            {"FpuStrategy", "absolute"},
                                            {"FpuValue", "-0.9"},
                                            {"MovesLeft", "false"},
                                            {"StickyEndgames", "true"},
                                            {"HistoryKeyLength", "0"},
                                            {"Rule50KeyThreshold", "0"}});
  auto engine = MakeSearchAlgorithm("puct-dag");
  engine->Configure(parser.GetOptionsDict(), kMlh);
  Metrics metrics;
  ASSERT_TRUE(engine->InsertNode(attacker.key,
                                 {.leaf = {.q = 0.0f, .d = 0.5f, .m = 20.0f},
                                  .moves = {attack_move, alt_attack},
                                  .priors = {0.9f, 0.1f}}));
  ASSERT_TRUE(engine->InsertNode(defender.key,
                                 {.leaf = {.q = 0.30f, .d = 0.40f, .m = 19.0f},
                                  .moves = {def_0, def_1},
                                  .priors = {0.99f, 0.01f}}));
  ASSERT_TRUE(engine->InsertNode(def_0_child.key,
                                 {.leaf = {.q = 0.50f, .d = 0.20f, .m = 18.0f},
                                  .moves = {mate_reply_0},
                                  .priors = {1.0f}}));

  // Sync attacker -> defender and defender -> def_0_child, then accumulate 99
  // more visits at grandchild q = -0.50 (+0.50 at def_0_child, -0.50 at
  // defender) for 100 visits on `def_0`.
  const auto sync_def = GatherOne(*engine, attacker, metrics);
  ASSERT_TRUE(sync_def.leaves.empty());
  const auto sync_d0 = GatherOne(*engine, attacker, metrics);
  ASSERT_TRUE(sync_d0.leaves.empty());
  for (int i = 0; i < 99; ++i) {
    const auto b = GatherOne(*engine, attacker, metrics);
    ASSERT_EQ(b.leaves.size(), 1u);
    ASSERT_EQ(b.leaves[0].path.size(), 3u);
    ASSERT_EQ(b.leaves[0].path[1].move, def_0);
    BackupLeaf(*engine, b.leaves[0], {.q = -0.50f, .d = 0.20f, .m = 17.0f},
               metrics);
  }
  const NodeSummary before_proof = engine->GetNodeSummary(attacker.key);
  ASSERT_EQ(before_proof.tried_edges.size(), 1u);
  const float attacker_q_before = before_proof.tried_edges[0].wl;
  EXPECT_NEAR(attacker_q_before, (100.0f * 0.50f - 0.30f) / 101.0f, 1e-4f);

  // Now prove `def_0` is mated in 2 plies via `mate_leaf_0`.
  const auto prove_d0 = GatherOne(*engine, attacker, metrics);
  ASSERT_EQ(prove_d0.leaves.size(), 1u);
  ASSERT_EQ(prove_d0.leaves[0].path[1].move, def_0);
  ASSERT_TRUE(engine->InsertNode(
      mate_leaf_0.key, {.terminal = TerminalKind::kCheckmate,
                        .leaf = TerminalValue(TerminalKind::kCheckmate),
                        .moves = {},
                        .priors = {}}));
  BackupLeaf(*engine, prove_d0.leaves[0],
             TerminalValue(TerminalKind::kCheckmate), metrics,
             TerminalKind::kCheckmate);

  // Defender's edge `def_0` is now proven loss (-1.0) and all 101 visits
  // swapped monotonically from -0.50 to -1.0, so attacker's Q jumps UP from
  // ~+0.492 to ~(101 * 1.0 - 0.30) / 102 (~+0.987)!
  const NodeSummary defender_after = engine->GetNodeSummary(defender.key);
  ASSERT_EQ(defender_after.tried_edges.size(), 1u);
  EXPECT_TRUE(defender_after.tried_edges[0].is_proven_loss);
  EXPECT_FLOAT_EQ(defender_after.tried_edges[0].wl, -1.0f);
  EXPECT_FALSE(defender_after.decided);

  const NodeSummary attacker_after = engine->GetNodeSummary(attacker.key);
  EXPECT_FALSE(attacker_after.decided);
  ASSERT_EQ(attacker_after.tried_edges.size(), 1u);
  EXPECT_GT(attacker_after.tried_edges[0].wl, attacker_q_before);
  EXPECT_NEAR(attacker_after.tried_edges[0].wl,
              (101.0f * 1.0f - 0.30f) / 102.0f, 1e-4f);

  // Next visit at attacker MUST continue pressing `attack_move` and refute
  // `def_1`; proving `def_1` lost snaps `defender` to exact {-1, 0, 2} and
  // immediately proves `attacker` won (mate in 2 moves / 3 plies).
  ASSERT_TRUE(engine->InsertNode(def_1_child.key,
                                 {.leaf = {.q = 0.0f, .d = 0.5f, .m = 18.0f},
                                  .moves = {mate_reply_1},
                                  .priors = {1.0f}}));
  const auto sync_d1 = GatherOne(*engine, attacker, metrics);
  ASSERT_TRUE(sync_d1.leaves.empty());
  const auto prove_d1 = GatherOne(*engine, attacker, metrics);
  ASSERT_EQ(prove_d1.leaves.size(), 1u);
  ASSERT_EQ(prove_d1.leaves[0].path[0].move, attack_move);
  ASSERT_EQ(prove_d1.leaves[0].path[1].move, def_1);
  ASSERT_TRUE(engine->InsertNode(
      mate_leaf_1.key, {.terminal = TerminalKind::kCheckmate,
                        .leaf = TerminalValue(TerminalKind::kCheckmate),
                        .moves = {},
                        .priors = {}}));
  BackupLeaf(*engine, prove_d1.leaves[0],
             TerminalValue(TerminalKind::kCheckmate), metrics,
             TerminalKind::kCheckmate);

  const NodeSummary attacker_won = engine->GetNodeSummary(attacker.key);
  EXPECT_TRUE(attacker_won.decided);
  EXPECT_EQ(attacker_won.best_move, attack_move);
  EXPECT_FLOAT_EQ(attacker_won.tried_edges[0].wl, 1.0f);
  ThinkingInfo attacker_info;
  engine->FillThinkingInfo(attacker, attacker_info);
  EXPECT_EQ(attacker_info.mate, 2);
  ThinkingInfo defender_info;
  engine->FillThinkingInfo(defender, defender_info);
  EXPECT_EQ(defender_info.mate, -1);
}

TEST(Lc5PuctTest, StickyLateNonProvenBackupCannotPoisonProvenDrawOrLossEdge) {
  const VisitOrigin root = StartOrigin();
  const auto legal = root.history.Last().GetBoard().GenerateLegalMoves();
  const Move draw_move = legal[0];
  const Move loss_move = legal[1];
  const Move alt_move = legal[2];

  VisitOrigin draw_child = root;
  draw_child.history.Append(draw_move);
  draw_child.key = MakeNodeKey(draw_child.history, 0);
  const Move draw_reply =
      draw_child.history.Last().GetBoard().GenerateLegalMoves()[0];

  VisitOrigin loss_child = root;
  loss_child.history.Append(loss_move);
  loss_child.key = MakeNodeKey(loss_child.history, 0);
  const Move loss_reply =
      loss_child.history.Last().GetBoard().GenerateLegalMoves()[0];
  VisitOrigin loss_mate = loss_child;
  loss_mate.history.Append(loss_reply);
  loss_mate.key = MakeNodeKey(loss_mate.history, 0);

  for (const std::string_view policy_name : {"puct-dag", "puct"}) {
    SCOPED_TRACE(policy_name);
    OptionsParser parser = MakeOptionsParser({{"CPuct", "1"},
                                              {"CPuctBase", "100"},
                                              {"CPuctFactor", "0"},
                                              {"FpuStrategy", "absolute"},
                                              {"FpuValue", "-0.9"},
                                              {"MovesLeft", "false"},
                                              {"StickyEndgames", "true"},
                                              {"HistoryKeyLength", "0"},
                                              {"Rule50KeyThreshold", "0"}});
    auto engine = MakeSearchAlgorithm(policy_name);
    engine->Configure(parser.GetOptionsDict(), kMlh);
    Metrics metrics;
    ASSERT_TRUE(engine->InsertNode(root.key,
                                   {.leaf = {.q = 0.0f, .d = 0.5f, .m = 20.0f},
                                    .moves = {draw_move, loss_move, alt_move},
                                    .priors = {0.5f, 0.3f, 0.2f}}));
    ASSERT_TRUE(engine->InsertNode(draw_child.key,
                                   {.leaf = {.q = -0.6f, .d = 0.2f, .m = 19.0f},
                                    .moves = {draw_reply},
                                    .priors = {1.0f}}));
    ASSERT_TRUE(engine->InsertNode(loss_child.key,
                                   {.leaf = {.q = -0.8f, .d = 0.1f, .m = 19.0f},
                                    .moves = {loss_reply},
                                    .priors = {1.0f}}));
    // Give draw_move and draw_reply 1 completed visit at strong positive Q for
    // root (+0.6) so two concurrent visits both descend down draw_move ->
    // draw_reply before proof.
    for (int i = 0; i < (policy_name == "puct-dag" ? 2 : 1); ++i) {
      const auto b = GatherOne(*engine, root, metrics);
      if (!b.leaves.empty()) {
        BackupLeaf(*engine, b.leaves[0], {.q = 0.6f, .d = 0.2f}, metrics);
      }
    }

    // Gather two concurrent in-flight paths down draw_move before proof.
    const auto draw_inflight_a = GatherOne(*engine, root, metrics);
    ASSERT_EQ(draw_inflight_a.leaves.size(), 1u);
    ASSERT_EQ(draw_inflight_a.leaves[0].path[0].move, draw_move);
    const auto draw_inflight_b = GatherOne(*engine, root, metrics);
    ASSERT_EQ(draw_inflight_b.leaves.size(), 1u);
    ASSERT_EQ(draw_inflight_b.leaves[0].path[0].move, draw_move);

    // Complete A as stalemate (proving draw_move = {0, 0, 2}), then complete B
    // late as non-proven Q = +0.95 (must NOT poison draw_move!).
    BackupLeaf(*engine, draw_inflight_a.leaves[0],
               TerminalValue(TerminalKind::kStalemate), metrics,
               TerminalKind::kStalemate);
    BackupLeaf(*engine, draw_inflight_b.leaves[0],
               {.q = 0.95f, .d = 0.0f, .m = 25.0f}, metrics,
               TerminalKind::kNonTerminal);

    const NodeSummary draw_summary = engine->GetNodeSummary(root.key);
    ASSERT_GE(draw_summary.tried_edges.size(), 1u);
    EXPECT_FLOAT_EQ(draw_summary.tried_edges[0].wl, 0.0f);
    EXPECT_FLOAT_EQ(draw_summary.tried_edges[0].d, 1.0f);
    EXPECT_FALSE(draw_summary.tried_edges[0].is_proven_loss);

    // Now test proven loss edge on a fresh engine where loss_move has top prior
    // so two concurrent paths descend down loss_move -> loss_reply, A proves
    // checkmate loss, and B returns late with non-proven Q = +0.95 -> must stay
    // -1.0 and is_proven_loss == true!
    auto loss_engine = MakeSearchAlgorithm(policy_name);
    loss_engine->Configure(parser.GetOptionsDict(), kMlh);
    ASSERT_TRUE(
        loss_engine->InsertNode(root.key,
                                {.leaf = {.q = 0.0f, .d = 0.5f, .m = 20.0f},
                                 .moves = {loss_move, draw_move, alt_move},
                                 .priors = {0.5f, 0.3f, 0.2f}}));
    ASSERT_TRUE(
        loss_engine->InsertNode(loss_child.key,
                                {.leaf = {.q = -0.8f, .d = 0.1f, .m = 19.0f},
                                 .moves = {loss_reply},
                                 .priors = {1.0f}}));
    for (int i = 0; i < (policy_name == "puct-dag" ? 2 : 1); ++i) {
      const auto b = GatherOne(*loss_engine, root, metrics);
      if (!b.leaves.empty()) {
        BackupLeaf(*loss_engine, b.leaves[0], {.q = 0.8f, .d = 0.1f}, metrics);
      }
    }
    const auto loss_a = GatherOne(*loss_engine, root, metrics);
    ASSERT_EQ(loss_a.leaves.size(), 1u);
    ASSERT_EQ(loss_a.leaves[0].path[0].move, loss_move);
    const auto loss_b = GatherOne(*loss_engine, root, metrics);
    ASSERT_EQ(loss_b.leaves.size(), 1u);
    ASSERT_EQ(loss_b.leaves[0].path[0].move, loss_move);

    BackupLeaf(*loss_engine, loss_a.leaves[0],
               TerminalValue(TerminalKind::kCheckmate), metrics,
               TerminalKind::kCheckmate);
    BackupLeaf(*loss_engine, loss_b.leaves[0],
               {.q = 0.95f, .d = 0.0f, .m = 25.0f}, metrics,
               TerminalKind::kNonTerminal);

    const NodeSummary loss_summary = loss_engine->GetNodeSummary(root.key);
    ASSERT_GE(loss_summary.tried_edges.size(), 1u);
    EXPECT_FLOAT_EQ(loss_summary.tried_edges[0].wl, -1.0f);
    EXPECT_FLOAT_EQ(loss_summary.tried_edges[0].d, 0.0f);
    EXPECT_TRUE(loss_summary.tried_edges[0].is_proven_loss);
  }
}

TEST(Lc5PuctTest, StickyPartialBoundsDoNotClampDagBackupOrFpu) {
  // 1. Partial bound {0, 1} on `node` does NOT clamp node_q in reduction FPU.
  auto params = TestParams();
  params.cpuct = 1.0f;
  params.fpu_strategy = FpuStrategy::kReduction;
  params.fpu_value = 0.1f;
  params.sticky_endgames = true;

  // Node has raw q = -0.60 and partial bound {0, 1}. Edge 0 is visited with
  // q = -0.30, prior = 0.04; Edge 1 is untried with prior = 0.20.
  // If partial bound clamped node_q to 0.0, fpu = 0 - 0.1*0.2 = -0.02 and
  // untried Edge 1 (-0.02 + 0.20 = +0.18) would beat Edge 0 (-0.30 + 0.02 =
  // -0.28). Without clamping, fpu = -0.60 - 0.02 = -0.62, so Edge 1 (-0.42)
  // loses to Edge 0 (-0.28).
  Node fpu_node = MakeBoundedNode(2, {GameResultBounds{}}, {0.04f, 0.20f});
  fpu_node.stats.q = -0.60f;
  fpu_node.stats.bounds = {.lower = 0, .upper = 1};
  fpu_node.tried()[0].stats.q = -0.30f;
  EXPECT_EQ(PickOneEdge(fpu_node, params), 0u);

  // 2. PuctDag backup through a partially-bounded {0, 1} child sends its raw
  // mean (NOT clamped to 0.0) to the parent.
  const VisitOrigin root = StartOrigin();
  const auto legal = root.history.Last().GetBoard().GenerateLegalMoves();
  const Move m0 = legal[0];
  VisitOrigin child = root;
  child.history.Append(m0);
  child.key = MakeNodeKey(child.history, 0);
  auto child_legal = child.history.Last().GetBoard().GenerateLegalMoves();
  absl::c_sort(child_legal,
               [](Move a, Move b) { return a.raw_data() < b.raw_data(); });
  const Move c0 = child_legal[0];
  const Move c1 = child_legal[1];

  auto engine = MakeConfiguredEngine("puct-dag", /*sticky_endgames=*/true,
                                     /*history_key_length=*/0);
  Metrics metrics;
  ASSERT_TRUE(engine->InsertNode(root.key,
                                 {.leaf = {.q = 0.0f, .d = 0.2f, .m = 20.0f},
                                  .moves = {m0},
                                  .priors = {1.0f}}));
  // Child starts with negative q = -0.60, two replies c0 and c1.
  ASSERT_TRUE(engine->InsertNode(child.key,
                                 {.leaf = {.q = -0.60f, .d = 0.2f, .m = 19.0f},
                                  .moves = {c0, c1},
                                  .priors = {0.6f, 0.4f}}));
  // Sync root -> child, then prove c0 is stalemate (gives child partial bound
  // {0, 1} since c1 is untried!). Child's mean is (-0.60 + 0.0) / 2 = -0.30,
  // NOT clamped to 0.0, so root receives +0.30!
  ASSERT_TRUE(GatherOne(*engine, root, metrics).leaves.empty());
  const auto b = GatherOne(*engine, root, metrics);
  ASSERT_EQ(b.leaves.size(), 1u);
  BackupLeaf(*engine, b.leaves[0], TerminalValue(TerminalKind::kStalemate),
             metrics, TerminalKind::kStalemate);
  const NodeSummary root_summary = engine->GetNodeSummary(root.key);
  ASSERT_EQ(root_summary.tried_edges.size(), 1u);
  EXPECT_NEAR(root_summary.tried_edges[0].wl, 0.30f, 1e-4f);
}

TEST(Lc5PuctTest, StickySelectionExcludesProvenLossFromVisitedPolicy) {
  auto params = TestParams();
  params.cpuct = 0.2f;
  params.fpu_strategy = FpuStrategy::kReduction;
  params.fpu_value = 0.5f;

  // Node Q = 0.0; priors in descending order (Node sorts edges by PreferOnTie):
  // Edge 0 is a high-prior (0.81) proven loss with 10 visits;
  // Edge 1 is a visited non-loss (prior 0.10, 1 visit, q = -0.20); Edge 2 is
  // untried (prior 0.09).
  // - If Edge 0's prior 0.81 were included in `visited_policy` (= 0.91):
  //   fpu = -0.5 * sqrt(0.91) ~= -0.477 -> Edge 2 score ~= -0.477 + 0.060 =
  //   -0.417 < Edge 1 score ~= -0.20 + 0.033 = -0.167 -> picks Edge 1.
  // - Excluding proven loss from `visited_policy` (= 0.10):
  //   fpu = -0.5 * sqrt(0.10) ~= -0.158 -> Edge 2 score ~= -0.158 + 0.060 =
  //   -0.098 > Edge 1 score ~= -0.167 -> picks Edge 2!
  Node node = MakeBoundedNode(3, {kLoss, GameResultBounds{}},
                              {0.81f, 0.10f, 0.09f});
  node.stats.visits = 12;
  node.stats.q = 0.0f;
  node.tried()[0].stats.visits = 10;
  node.tried()[0].stats.q = -1.0f;
  node.tried()[1].stats.visits = 1;
  node.tried()[1].stats.q = -0.20f;

  params.sticky_endgames = true;
  EXPECT_EQ(PickOneEdge(node, params), 2u);

  // When Edge 0 is NOT proven lost (same Q = -1.0, unproven bounds), its prior
  // 0.81 stays in `visited_policy`, so Edge 1 beats untried Edge 2.
  node.tried()[0].stats.bounds = {};
  EXPECT_EQ(PickOneEdge(node, params), 1u);
}

TEST(Lc5PuctTest, StickyMakeNodeSummaryDecidedMatchesClassicRules) {
  auto params = TestParams();
  params.sticky_endgames = true;

  // 1. Proven win -> decided = true.
  {
    Node win_node = MakeBoundedNode(3, {WithPlies(kWin, 3), GameResultBounds{}});
    win_node.stats.bounds = WithPlies(kWin, 3);
    EXPECT_TRUE(TestPolicy::MakeNodeSummary(win_node, params).decided);
    EXPECT_FALSE(TestPolicy::MakeNodeSummary(win_node, TestParams()).decided);
  }

  // 2. All moves proven losses -> decided = true.
  {
    Node lost_node =
        MakeBoundedNode(2, {WithPlies(kLoss, 2), WithPlies(kLoss, 4)});
    lost_node.stats.bounds = WithPlies(kLoss, 4);
    EXPECT_TRUE(TestPolicy::MakeNodeSummary(lost_node, params).decided);
    EXPECT_FALSE(TestPolicy::MakeNodeSummary(lost_node, TestParams()).decided);
  }

  // 3. Proven draw {0, 0} with 2+ non-losing moves -> decided = false!
  {
    Node two_draws = MakeBoundedNode(2, {kDraw, kDraw});
    two_draws.stats.bounds = kDraw;
    EXPECT_FALSE(TestPolicy::MakeNodeSummary(two_draws, params).decided);

    Node draw_and_nonwin =
        MakeBoundedNode(2, {kDraw, GameResultBounds{.lower = -1, .upper = 0}});
    draw_and_nonwin.stats.bounds = kDraw;
    EXPECT_FALSE(TestPolicy::MakeNodeSummary(draw_and_nonwin, params).decided);
  }

  // 4. Single surviving non-losing move among 3 edges:
  //    - untried survivor (visits == 0): decided = false
  //    - visited resignable survivor (q <= -0.98f): decided = false
  //    - visited viable survivor (q > -0.98f): decided = true
  //    - visited proven draw survivor (q == 0 > -0.98f): decided = true
  {
    Node untried_survivor =
        MakeBoundedNode(3, {WithPlies(kLoss, 2), WithPlies(kLoss, 2)});
    EXPECT_FALSE(TestPolicy::MakeNodeSummary(untried_survivor, params).decided);

    Node resignable_at_bound = MakeBoundedNode(
        3, {WithPlies(kLoss, 2), WithPlies(kLoss, 2), GameResultBounds{}});
    resignable_at_bound.tried()[2].stats.q = -0.98f;
    EXPECT_FALSE(
        TestPolicy::MakeNodeSummary(resignable_at_bound, params).decided);

    Node resignable_below = MakeBoundedNode(
        3, {WithPlies(kLoss, 2), WithPlies(kLoss, 2), GameResultBounds{}});
    resignable_below.tried()[2].stats.q = -0.99f;
    EXPECT_FALSE(TestPolicy::MakeNodeSummary(resignable_below, params).decided);

    Node viable_survivor = MakeBoundedNode(
        3, {WithPlies(kLoss, 2), WithPlies(kLoss, 2), GameResultBounds{}});
    viable_survivor.tried()[2].stats.q = -0.97f;
    EXPECT_TRUE(TestPolicy::MakeNodeSummary(viable_survivor, params).decided);
    EXPECT_FALSE(
        TestPolicy::MakeNodeSummary(viable_survivor, TestParams()).decided);

    Node draw_survivor =
        MakeBoundedNode(3, {WithPlies(kLoss, 2), WithPlies(kLoss, 2), kDraw});
    draw_survivor.stats.bounds = kDraw;
    EXPECT_TRUE(TestPolicy::MakeNodeSummary(draw_survivor, params).decided);
    EXPECT_FALSE(
        TestPolicy::MakeNodeSummary(draw_survivor, TestParams()).decided);
  }
}

TEST(Lc5PuctTest, DriftParityDisabledMatchesBaselineBitIdentically) {
  auto params_disabled = TestParams();
  params_disabled.cpuct = 1.0f;
  params_disabled.drift_parity.beta = 0.0f;

  // Record strong upward Q-drift on edge 0 in a tracker.
  RootDriftTracker tracker;
  tracker.ObserveEdge(0, 16, 0.10f);
  tracker.ObserveEdge(0, 64, 0.16f);
  tracker.ObserveEdge(0, 256, 0.22f);
  tracker.ObserveEdge(0, 1024, 0.28f);

  const Node node = MakeNode(
      {.visits = 1057, .q = 0.27f, .d = 0.40f},
      {MakeEdge(kFileA, 0.5f), MakeEdge(kFileB, 0.3f), MakeEdge(kFileC, 0.2f)},
      {{.visits = 1024, .q = 0.28f, .d = 0.40f},
       {.visits = 32, .q = 0.18f, .d = 0.40f}});

  std::vector<TestPolicy::BatchEdgePick> baseline_picks;
  std::vector<TestPolicy::BatchEdgePick> disabled_picks;
  int baseline_limit = std::numeric_limits<int>::max();
  int disabled_limit = std::numeric_limits<int>::max();
  TestPolicy::PickEdgesForBatch(node, params_disabled,
                                /*visits_to_distribute=*/16, baseline_limit,
                                std::numeric_limits<uint64_t>::max(),
                                baseline_picks, /*root_state=*/nullptr);
  TestPolicy::PickEdgesForBatch(node, params_disabled,
                                /*visits_to_distribute=*/16, disabled_limit,
                                std::numeric_limits<uint64_t>::max(),
                                disabled_picks, &tracker);

  EXPECT_EQ(disabled_limit, baseline_limit);
  EXPECT_FALSE(tracker.is_last_selection_drift_active());
  ASSERT_EQ(disabled_picks.size(), baseline_picks.size());
  for (size_t i = 0; i < baseline_picks.size(); ++i) {
    EXPECT_EQ(disabled_picks[i].edge_index, baseline_picks[i].edge_index);
    EXPECT_EQ(disabled_picks[i].visit_count, baseline_picks[i].visit_count);
    EXPECT_EQ(disabled_picks[i].kind, baseline_picks[i].kind);
  }
}

TEST(Lc5PuctTest, DriftParityCreditsShallowRivalOnUpwardDriftAndDecays) {
  auto params = TestParams();
  params.cpuct = 0.5f;
  params.drift_parity = {.beta = 1.0f, .max_bonus = 0.15f, .q_gap_margin = 0.30f};

  // Leader (edge 0) drifts upward from +0.10 at 16 visits to +0.26 at 1024.
  RootDriftTracker tracker;
  tracker.ObserveEdge(0, 16, 0.10f);
  tracker.ObserveEdge(0, 64, 0.15f);
  tracker.ObserveEdge(0, 256, 0.20f);
  tracker.ObserveEdge(0, 1024, 0.26f);

  // Rival (edge 1) at N=32, Q=0.16: without drift credit, leader utility 0.26
  // easily beats rival (0.16 + 0.5*sqrt(1056)*0.2/33 ~= 0.258). With drift
  // credit (~+0.135), rival's matched-depth utility (~0.295) overtakes leader.
  const Node starved_node = MakeNode(
      {.visits = 1057, .q = 0.25f, .d = 0.40f},
      {MakeEdge(kFileA, 0.7f), MakeEdge(kFileB, 0.2f), MakeEdge(kFileC, 0.1f)},
      {{.visits = 1024, .q = 0.26f, .d = 0.40f},
       {.visits = 32, .q = 0.16f, .d = 0.40f},
       {.visits = 16, .q = -0.20f, .d = 0.40f}});

  // Baseline (no root_state) stays locked on leader edge 0.
  EXPECT_EQ(PickOneEdge(starved_node, params), 0u);

  // With drift parity active, rival edge 1 is selected!
  std::vector<TestPolicy::BatchEdgePick> picks;
  int max_limit = std::numeric_limits<int>::max();
  TestPolicy::PickEdgesForBatch(starved_node, params,
                                /*visits_to_distribute=*/1, max_limit,
                                std::numeric_limits<uint64_t>::max(), picks,
                                &tracker);
  ASSERT_EQ(picks.size(), 1u);
  EXPECT_EQ(picks[0].edge_index, 1u);
  EXPECT_TRUE(tracker.is_last_selection_drift_active());

  // Far-behind blunder rival (edge 2, Q=-0.20, gap=0.46 >= q_gap_margin=0.30)
  // must get strictly zero bonus when it is the only rival.
  const Node blunder_only = MakeNode(
      {.visits = 1041, .q = 0.25f, .d = 0.40f},
      {MakeEdge(kFileA, 0.8f), MakeEdge(kFileB, 0.2f)},
      {{.visits = 1024, .q = 0.26f, .d = 0.40f},
       {.visits = 16, .q = -0.20f, .d = 0.40f}});
  picks.clear();
  max_limit = std::numeric_limits<int>::max();
  TestPolicy::PickEdgesForBatch(blunder_only, params,
                                /*visits_to_distribute=*/1, max_limit,
                                std::numeric_limits<uint64_t>::max(), picks,
                                &tracker);
  EXPECT_EQ(picks[0].edge_index, 0u);
  EXPECT_FALSE(tracker.is_last_selection_drift_active());

  // Once rival catches up to equal depth (N=1024 == leader's 1024), drift
  // credit decays strictly to zero and leader edge 0 wins on higher Q.
  const Node equal_depth = MakeNode(
      {.visits = 2049, .q = 0.21f, .d = 0.40f},
      {MakeEdge(kFileA, 0.7f), MakeEdge(kFileB, 0.3f)},
      {{.visits = 1024, .q = 0.26f, .d = 0.40f},
       {.visits = 1024, .q = 0.16f, .d = 0.40f}});
  picks.clear();
  max_limit = std::numeric_limits<int>::max();
  TestPolicy::PickEdgesForBatch(equal_depth, params,
                                /*visits_to_distribute=*/1, max_limit,
                                std::numeric_limits<uint64_t>::max(), picks,
                                &tracker);
  EXPECT_EQ(picks[0].edge_index, 0u);
  EXPECT_FALSE(tracker.is_last_selection_drift_active());
}

TEST(Lc5PuctTest, DriftParityStrictlyZeroOnFlatOrFallingLeader) {
  auto params = TestParams();
  params.cpuct = 0.5f;
  params.drift_parity = {.beta = 1.5f, .max_bonus = 0.25f, .q_gap_margin = 0.50f};

  const Node node = MakeNode(
      {.visits = 1057, .q = 0.15f, .d = 0.40f},
      {MakeEdge(kFileA, 0.7f), MakeEdge(kFileB, 0.3f)},
      {{.visits = 1024, .q = 0.15f, .d = 0.40f},
       {.visits = 32, .q = 0.05f, .d = 0.40f}});

  // Flat trajectory: Q(16) == Q(64) == Q(256) == Q(1024) == 0.15.
  RootDriftTracker flat_tracker;
  flat_tracker.ObserveEdge(0, 16, 0.15f);
  flat_tracker.ObserveEdge(0, 64, 0.15f);
  flat_tracker.ObserveEdge(0, 256, 0.15f);
  flat_tracker.ObserveEdge(0, 1024, 0.15f);

  // Falling trajectory: Q(16)=0.30 -> Q(64)=0.25 -> Q(256)=0.20 -> Q(1024)=0.15.
  RootDriftTracker falling_tracker;
  falling_tracker.ObserveEdge(0, 16, 0.30f);
  falling_tracker.ObserveEdge(0, 64, 0.25f);
  falling_tracker.ObserveEdge(0, 256, 0.20f);
  falling_tracker.ObserveEdge(0, 1024, 0.15f);

  // Tiny sub-noise-floor jitter (+0.01 total over 16->1024): must stay 0.
  RootDriftTracker jitter_tracker;
  jitter_tracker.ObserveEdge(0, 16, 0.14f);
  jitter_tracker.ObserveEdge(0, 64, 0.145f);
  jitter_tracker.ObserveEdge(0, 1024, 0.15f);

  std::vector<TestPolicy::BatchEdgePick> base_picks;
  int base_limit = std::numeric_limits<int>::max();
  TestPolicy::PickEdgesForBatch(node, params, /*visits_to_distribute=*/16,
                                base_limit,
                                std::numeric_limits<uint64_t>::max(),
                                base_picks, /*root_state=*/nullptr);

  for (RootDriftTracker* tracker :
       {&flat_tracker, &falling_tracker, &jitter_tracker}) {
    std::vector<TestPolicy::BatchEdgePick> picks;
    int max_limit = std::numeric_limits<int>::max();
    TestPolicy::PickEdgesForBatch(node, params, /*visits_to_distribute=*/16,
                                  max_limit,
                                  std::numeric_limits<uint64_t>::max(), picks,
                                  tracker);
    EXPECT_FALSE(tracker->is_last_selection_drift_active());
    EXPECT_EQ(max_limit, base_limit);
    ASSERT_EQ(picks.size(), base_picks.size());
    for (size_t i = 0; i < base_picks.size(); ++i) {
      EXPECT_EQ(picks[i].edge_index, base_picks[i].edge_index);
      EXPECT_EQ(picks[i].visit_count, base_picks[i].visit_count);
    }
  }
}

TEST(Lc5PuctTest, DriftParityZeroOnDecisiveDrawnProvenAndRespectsSmartPruning) {
  auto params = TestParams();
  params.cpuct = 0.5f;
  params.sticky_endgames = true;
  params.drift_parity = {.beta = 1.0f, .max_bonus = 0.15f, .q_gap_margin = 0.30f};

  // 1. Decisively winning leader (|Q| >= 0.85): strictly zero credit.
  {
    RootDriftTracker tracker;
    tracker.ObserveEdge(0, 16, 0.70f);
    tracker.ObserveEdge(0, 1024, 0.90f);
    const Node winning = MakeNode(
        {.visits = 1057, .q = 0.89f, .d = 0.05f},
        {MakeEdge(kFileA, 0.7f), MakeEdge(kFileB, 0.3f)},
        {{.visits = 1024, .q = 0.90f, .d = 0.05f},
         {.visits = 32, .q = 0.82f, .d = 0.05f}});
    std::vector<TestPolicy::BatchEdgePick> picks;
    int max_limit = std::numeric_limits<int>::max();
    TestPolicy::PickEdgesForBatch(winning, params, 1, max_limit,
                                  std::numeric_limits<uint64_t>::max(), picks,
                                  &tracker);
    EXPECT_FALSE(tracker.is_last_selection_drift_active());
  }

  // 2. Dead-drawn leader (D = 1.0, Q = 0.0 -> WDL variance 0): zero credit.
  {
    RootDriftTracker tracker;
    tracker.ObserveEdge(0, 16, -0.10f);
    tracker.ObserveEdge(0, 1024, 0.0f);
    const Node drawn = MakeNode(
        {.visits = 1057, .q = 0.0f, .d = 1.0f},
        {MakeEdge(kFileA, 0.7f), MakeEdge(kFileB, 0.3f)},
        {{.visits = 1024, .q = 0.0f, .d = 1.0f},
         {.visits = 32, .q = -0.05f, .d = 0.95f}});
    std::vector<TestPolicy::BatchEdgePick> picks;
    int max_limit = std::numeric_limits<int>::max();
    TestPolicy::PickEdgesForBatch(drawn, params, 1, max_limit,
                                  std::numeric_limits<uint64_t>::max(), picks,
                                  &tracker);
    EXPECT_FALSE(tracker.is_last_selection_drift_active());
  }

  // 3. Proven win root / leader under StickyEndgames: strictly zero credit.
  {
    RootDriftTracker tracker;
    tracker.ObserveEdge(0, 16, 0.20f);
    tracker.ObserveEdge(0, 1024, 0.40f);
    Node proven_root = MakeNode(
        {.visits = 1057,
         .q = 0.40f,
         .d = 0.20f,
         .bounds = {.lower = 1, .upper = 1, .plies = 3}},
        {MakeEdge(kFileA, 0.7f), MakeEdge(kFileB, 0.3f)},
        {{.visits = 1024,
          .q = 0.40f,
          .d = 0.20f,
          .bounds = {.lower = 1, .upper = 1, .plies = 3}},
         {.visits = 32, .q = 0.30f, .d = 0.20f}});
    std::vector<TestPolicy::BatchEdgePick> picks;
    int max_limit = std::numeric_limits<int>::max();
    TestPolicy::PickEdgesForBatch(proven_root, params, 1, max_limit,
                                  std::numeric_limits<uint64_t>::max(), picks,
                                  &tracker);
    EXPECT_FALSE(tracker.is_last_selection_drift_active());
    EXPECT_EQ(picks[0].edge_index, 0u);
  }

  // 4. Smart pruning interaction: rival within remaining_playouts is rescued by
  // drift credit; rival outside remaining_playouts is cleanly pruned.
  {
    RootDriftTracker tracker;
    tracker.ObserveEdge(0, 16, 0.10f);
    tracker.ObserveEdge(0, 64, 0.16f);
    tracker.ObserveEdge(0, 256, 0.22f);
    tracker.ObserveEdge(0, 1024, 0.26f);
    const Node node = MakeNode(
        {.visits = 1057, .q = 0.25f, .d = 0.40f},
        {MakeEdge(kFileA, 0.7f), MakeEdge(kFileB, 0.2f),
         MakeEdge(kFileC, 0.1f)},
        {{.visits = 1024, .q = 0.26f, .d = 0.40f},
         {.visits = 32, .q = 0.16f, .d = 0.40f}});

    // Rival gap is 1024 - 32 = 992: with remaining_playouts = 992, rival is
    // still competitive and gets rescued by horizon-parity credit.
    std::vector<TestPolicy::BatchEdgePick> picks;
    int max_limit = std::numeric_limits<int>::max();
    TestPolicy::PickEdgesForBatch(node, params, 1, max_limit,
                                  /*remaining_playouts=*/992, picks, &tracker);
    ASSERT_EQ(picks.size(), 1u);
    EXPECT_EQ(picks[0].edge_index, 1u);
    EXPECT_TRUE(tracker.is_last_selection_drift_active());

    // With remaining_playouts = 991, rival cannot catch leader: smart pruning
    // skips rival and picks leader cleanly without activating drift credit.
    picks.clear();
    max_limit = std::numeric_limits<int>::max();
    TestPolicy::PickEdgesForBatch(node, params, 1, max_limit,
                                  /*remaining_playouts=*/991, picks, &tracker);
    ASSERT_EQ(picks.size(), 1u);
    EXPECT_EQ(picks[0].edge_index, 0u);
    EXPECT_FALSE(tracker.is_last_selection_drift_active());
  }
}

TEST(Lc5PuctTest, DriftParityResetsCleanlyOnConsecutiveMovesAndTreeReuse) {
  auto make_engine = [](std::string_view beta_str) {
    OptionsParser parser = MakeOptionsParser(
        {{"CPuct", "1.0"},
         {"CPuctBase", "1000"},
         {"CPuctFactor", "0"},
         {"FpuStrategy", "absolute"},
         {"FpuValue", "0.15"},
         {"MovesLeft", "false"},
         {"StickyEndgames", "false"},
         {"HistoryKeyLength", "7"},
         {"DriftParityBeta", beta_str},
         {"DriftParityMaxBonus", "0.2"},
         {"DriftParityQGapMargin", "0.35"}});
    auto engine = MakeSearchAlgorithm("puct-dag");
    engine->Configure(parser.GetOptionsDict(), kMlh);
    return engine;
  };

  const VisitOrigin root1 = StartOrigin();
  const Move move_a = M(kFileA, kFileA);
  const Move move_b = M(kFileB, kFileB);
  VisitOrigin root2 = root1;
  root2.history.Append(move_a);
  root2.key = MakeNodeKey(root2.history, 7);
  auto child_legal = root2.history.Last().GetBoard().GenerateLegalMoves();
  absl::c_sort(child_legal,
               [](Move a, Move b) { return a.raw_data() < b.raw_data(); });
  const Move reply_a = child_legal[0];
  const Move reply_b = child_legal[1];

  // Run the exact same upward-drifting synthetic sequence with beta=0 vs
  // beta=1.2 and verify drift parity gives rival move_b more visits on Move 1,
  // then resets cleanly on Move 2 (tree reuse at root2) with zero phantom
  // drift before post-reuse drift occurs.
  auto run_move1 = [&](SearchAlgorithm& engine, Metrics& metrics,
                       NodeSummary& summary_out) {
    ASSERT_TRUE(engine.InsertNode(
        root1.key, {.leaf = {.q = 0.10f, .d = 0.40f},
                    .moves = {move_a, move_b},
                    .priors = {0.60f, 0.40f}}));
    auto gatherer = engine.CreateBatchGatherer(root1);
    int move_a_count = 0;
    for (int step = 0; step < 120; ++step) {
      RecordingLeafSink sink;
      gatherer->GatherBatch({.target_batch_size = 1,
                             .max_out_of_order_count = 1,
                             .visit_budget_remaining = 1},
                            sink, metrics);
      ASSERT_EQ(sink.leaves.size(), 1u);
      const auto& leaf = sink.leaves[0];
      ASSERT_EQ(leaf.path.size(), 1u);
      // Leaf backup is in child's frame (negated for root). Make move_a drift
      // smoothly upward from +0.08 to +0.28 while move_b stays at +0.16.
      float root_q = 0.16f;
      if (leaf.path[0].move == move_a) {
        ++move_a_count;
        root_q =
            std::min(0.28f, 0.08f + 0.004f * static_cast<float>(move_a_count));
      }
      BackupLeaf(engine, leaf, {.q = -root_q, .d = 0.40f}, metrics);
    }
    summary_out = engine.GetNodeSummary(root1.key);
  };

  auto base_engine = make_engine("0");
  auto drift_engine = make_engine("1.2");
  Metrics base_metrics;
  Metrics drift_metrics;
  NodeSummary base_sum;
  NodeSummary drift_sum;
  run_move1(*base_engine, base_metrics, base_sum);
  run_move1(*drift_engine, drift_metrics, drift_sum);

  EXPECT_EQ(base_metrics.root_drift_active_selections.load(), 0u);
  EXPECT_GT(drift_metrics.root_drift_active_selections.load(), 0u);
  ASSERT_EQ(base_sum.tried_edges.size(), 2u);
  ASSERT_EQ(drift_sum.tried_edges.size(), 2u);
  EXPECT_GT(drift_sum.tried_edges[1].visits, base_sum.tried_edges[1].visits);

  // Move 2 (tree reuse): pre-populate root2 with reused visits (both reply_a
  // and reply_b >= 8 visits, reply_a leading) before creating root2's gatherer.
  // On the very first selection after tree reuse, no post-reuse drift has
  // occurred, so root_drift_active_selections MUST remain 0 (zero stale data
  // from Move 1 and zero phantom pre-reuse drift).
  ASSERT_TRUE(drift_engine->InsertNode(
      root2.key, {.leaf = {.q = 0.15f, .d = 0.40f},
                  .moves = {reply_a, reply_b},
                  .priors = {0.60f, 0.40f}}));
  {
    auto pre_gatherer = drift_engine->CreateBatchGatherer(root2);
    Metrics pre_metrics;
    for (int step = 0; step < 70; ++step) {
      RecordingLeafSink sink;
      pre_gatherer->GatherBatch({.target_batch_size = 1,
                                 .max_out_of_order_count = 1,
                                 .visit_budget_remaining = 1},
                                sink, pre_metrics);
      ASSERT_EQ(sink.leaves.size(), 1u);
      const float root2_q =
          sink.leaves[0].path[0].move == reply_a ? 0.20f : 0.16f;
      BackupLeaf(*drift_engine, sink.leaves[0], {.q = -root2_q, .d = 0.40f},
                 pre_metrics);
    }
    const NodeSummary pre_sum = drift_engine->GetNodeSummary(root2.key);
    ASSERT_EQ(pre_sum.tried_edges.size(), 2u);
    ASSERT_GT(pre_sum.tried_edges[0].visits, pre_sum.tried_edges[1].visits);
    ASSERT_GE(pre_sum.tried_edges[1].visits,
              RootDriftTracker::kMinHistoryVisitsCount);
  }

  auto move2_gatherer = drift_engine->CreateBatchGatherer(root2);
  Metrics move2_metrics;
  RecordingLeafSink first_reuse_sink;
  move2_gatherer->GatherBatch({.target_batch_size = 1,
                               .max_out_of_order_count = 1,
                               .visit_budget_remaining = 1},
                              first_reuse_sink, move2_metrics);
  ASSERT_EQ(first_reuse_sink.leaves.size(), 1u);
  EXPECT_EQ(move2_metrics.root_drift_active_selections.load(), 0u);
  // Now feed post-reuse upward drift on reply_a and verify drift credit wakes
  // up cleanly for root2.
  BackupLeaf(*drift_engine, first_reuse_sink.leaves[0],
             {.q = -0.45f, .d = 0.40f}, move2_metrics);
  for (int step = 0; step < 32; ++step) {
    RecordingLeafSink sink;
    move2_gatherer->GatherBatch({.target_batch_size = 1,
                                 .max_out_of_order_count = 1,
                                 .visit_budget_remaining = 1},
                                sink, move2_metrics);
    ASSERT_EQ(sink.leaves.size(), 1u);
    const float root2_q =
        sink.leaves[0].path[0].move == reply_a ? 0.45f : 0.16f;
    BackupLeaf(*drift_engine, sink.leaves[0], {.q = -root2_q, .d = 0.40f},
               move2_metrics);
  }
  EXPECT_GT(move2_metrics.root_drift_active_selections.load(), 0u);
}

}  // namespace
}  // namespace lczero::lc5

int main(int argc, char** argv) {
  lczero::InitializeMagicBitboards();
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}

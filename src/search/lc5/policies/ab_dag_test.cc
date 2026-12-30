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

#include "search/lc5/policies/ab_dag.h"

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "chess/bitboard.h"
#include "chess/board.h"
#include "chess/callbacks.h"
#include "chess/position.h"
#include "neural/backend.h"
#include "search/lc5/graph/graph.h"
#include "search/lc5/graph/key.h"
#include "search/lc5/graph/node.h"
#include "search/lc5/graph/node_eval.h"
#include "search/lc5/policies/policy_algorithm.h"
#include "search/lc5/policies/puct.h"
#include "search/lc5/policies/registry.h"
#include "search/lc5/session/search_session.h"
#include "search/lc5/settings.h"
#include "search/lc5/time_manager.h"
#include "utils/optionsparser.h"

namespace lczero::lc5 {
namespace {

// Deterministic synthetic backend: hashes the current board into a bounded
// static value q in [-0.75, +0.75] and non-uniform priors.
class SyntheticEvalBackend final : public Backend {
 public:
  using ValueFn = std::function<float(const Position&)>;

  explicit SyntheticEvalBackend(ValueFn value_fn = DefaultHashValue)
      : value_fn_(std::move(value_fn)) {
    attributes_.has_mlh = false;
    attributes_.has_wdl = true;
    attributes_.runs_on_cpu = true;
    attributes_.suggested_num_search_threads = 1;
    attributes_.recommended_batch_size = 16;
    attributes_.maximum_batch_size = 64;
  }

  static float DefaultHashValue(const Position& pos) {
    uint64_t h = pos.Hash();
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdull;
    h ^= h >> 33;
    h *= 0xc4ceb9fe1a85ec53ull;
    h ^= h >> 33;
    // Map to [-0.75, +0.75] with quantized 1/256 steps for crisp comparisons.
    const int bucket = static_cast<int>(h & 0x1ff) - 256;
    return static_cast<float>(bucket) * (0.75f / 256.0f);
  }

  BackendAttributes GetAttributes() const override { return attributes_; }

  std::unique_ptr<BackendComputation> CreateComputation() override {
    return std::make_unique<Computation>(value_fn_);
  }

 private:
  class Computation final : public BackendComputation {
   public:
    explicit Computation(const ValueFn& value_fn) : value_fn_(value_fn) {}

    AddInputResult AddInput(const EvalPosition& pos,
                            EvalResultPtr result) override {
      entries_.push_back({pos.pos.back(), pos.legal_moves.size(), result});
      return ENQUEUED_FOR_EVAL;
    }

    size_t UsedBatchSize() const override { return entries_.size(); }

    void ComputeBlocking() override {
      for (const auto& entry : entries_) {
        const float q = std::clamp(value_fn_(entry.pos), -1.0f, 1.0f);
        if (entry.result.q) *entry.result.q = q;
        if (entry.result.d) *entry.result.d = std::max(0.0f, 1.0f - std::abs(q));
        if (entry.result.m) *entry.result.m = 20.0f;
        if (!entry.result.p.empty()) {
          float sum = 0.0f;
          for (size_t i = 0; i < entry.result.p.size(); ++i) {
            entry.result.p[i] = 1.0f / static_cast<float>(i + 1);
            sum += entry.result.p[i];
          }
          for (float& p : entry.result.p) p /= sum;
        }
      }
    }

   private:
    struct Entry {
      Position pos;
      size_t moves_count;
      EvalResultPtr result;
    };
    const ValueFn& value_fn_;
    std::vector<Entry> entries_;
  };

  BackendAttributes attributes_{};
  ValueFn value_fn_;
};

class CapturingResponder final : public UciResponder {
 public:
  void OutputBestMove(BestMoveInfo* info) override { best_move = *info; }
  void OutputThinkingInfo(std::vector<ThinkingInfo>* infos) override {
    if (!infos->empty()) last_info = infos->back();
  }

  BestMoveInfo best_move{Move{}};
  ThinkingInfo last_info{};
};

// Brute-force exact negamax over a real chess position to `depth`, matching
// DetectTerminal + `value_fn` at the horizon.
float BruteForceNegamax(PositionHistory& history, int depth,
                        const SyntheticEvalBackend::ValueFn& value_fn) {
  const Position& pos = history.Last();
  const NodeEval term = DetectTerminal(pos, /*is_root=*/false);
  if (term.terminal != TerminalKind::kNonTerminal) {
    return term.leaf.q;
  }
  if (depth <= 0) {
    return std::clamp(value_fn(pos), -1.0f, 1.0f);
  }
  float best = -1.0f;
  for (Move move : term.moves) {
    history.Append(move);
    float child_v = 0.0f;
    const Position& child_pos = history.Last();
    if (child_pos.GetRepetitions() >= 1 &&
        history.GetLength() >= child_pos.GetPliesSincePrevRepetition() + 1) {
      child_v = 0.0f;
    } else {
      child_v = -BruteForceNegamax(history, depth - 1, value_fn);
    }
    history.Pop();
    best = std::max(best, child_v);
  }
  return best;
}

struct SearchRunResult {
  BestMoveInfo best_move{Move{}};
  ThinkingInfo last_info{};
  NodeSummary root_summary{};
};

SearchRunResult RunAbDagSearch(
    std::string_view fen, Backend& backend, int max_depth, int minibatch_size,
    uint64_t node_limit, float aspiration = 0.0f, float lmr_rho = 1.0f,
    float prune_eps = 0.0f, int history_key_length = 0) {
  OptionsParser parser;
  Settings::Populate(&parser);
  PopulatePolicyOptions(&parser);
  parser.SetUciOption("Lc5Policy", "ab-dag");
  parser.SetUciOption("AbMaxDepth", std::to_string(max_depth));
  parser.SetUciOption("AbAspiration", std::to_string(aspiration));
  parser.SetUciOption("AbLmrRho", std::to_string(lmr_rho));
  parser.SetUciOption("AbPruneEps", std::to_string(prune_eps));
  parser.SetUciOption("HistoryKeyLength", std::to_string(history_key_length));

  auto algorithm = MakeSearchAlgorithm("ab-dag");
  algorithm->Configure(parser.GetOptionsDict(), backend.GetAttributes());

  PositionHistory history;
  history.Reset(Position::FromFen(fen));
  VisitOrigin root{.key = MakeNodeKey(history, history_key_length),
                   .history = history};

  CapturingResponder responder;
  TimeManager tm;
  const auto now = std::chrono::steady_clock::now();
  GoParams go_params;
  go_params.nodes = static_cast<int64_t>(node_limit);

  Settings::Resolved resolved{
      .eval_threads = 1,
      .minibatch_size = minibatch_size,
      .collision_scaling = {},
      .max_out_of_order_evals_factor = 16.0f,
  };
  auto budget = tm.StartMove(
      {.move_overhead_ms = 0, .smart_pruning_factor = 1.33f}, go_params,
      history.Last().IsBlackToMove(), history.Last().GetGamePly(), now);

  SearchSession session(algorithm.get(), &backend, &responder, resolved,
                        std::move(budget), root, go_params, now);
  session.Start();
  session.Wait();

  return {
      .best_move = responder.best_move,
      .last_info = responder.last_info,
      .root_summary = algorithm->GetNodeSummary(root.key),
  };
}

TEST(Lc5AbDagTest, RegisteredAndDefaultRemainsPuctDag) {
  OptionsParser parser;
  Settings::Populate(&parser);
  PopulatePolicyOptions(&parser);
  EXPECT_EQ(PolicyName(parser.GetOptionsDict()), "puct-dag");

  auto algo = MakeSearchAlgorithm("ab-dag");
  ASSERT_NE(algo, nullptr);
}

TEST(Lc5AbDagTest, PolicyLmrAndPruningParametersWork) {
  // Construct a synthetic node with 6 edges of geometrically decaying priors.
  NodeEval eval;
  eval.leaf = {.q = 0.1f, .d = 0.5f, .m = 20.0f};
  const auto legal =
      Position::FromFen(ChessBoard::kStartposFen).GetBoard().GenerateLegalMoves();
  ASSERT_GE(legal.size(), 6u);
  const std::vector<float> priors = {0.50f, 0.25f, 0.125f, 0.08f, 0.035f, 0.01f};
  for (size_t i = 0; i < priors.size(); ++i) {
    eval.moves.push_back(legal[i]);
    eval.priors.push_back(priors[i]);
  }
  Node<AbDag> node(eval);

  AbDag::Params params;
  params.lmr_k0 = 2;
  params.lmr_rho = 2.0f;
  params.lmr_max = 3;
  params.prune_min_moves = 3;
  params.prune_eps = 0.05f;

  // Top k0 = 2 moves have 0 reduction.
  EXPECT_EQ(AbDag::PolicyLmrReduction(node, 0, params), 0);
  EXPECT_EQ(AbDag::PolicyLmrReduction(node, 1, params), 0);
  // Prior 0.125 vs 0.50 -> ratio 4 -> log2(4) = 2.
  EXPECT_EQ(AbDag::PolicyLmrReduction(node, 2, params), 2);
  // Prior 0.01 vs 0.50 -> ratio 50 -> floor(log2(50)) = 5, clamped to lmr_max = 3.
  EXPECT_EQ(AbDag::PolicyLmrReduction(node, 5, params), 3);

  // Disabling LMR (rho <= 1.0) gives 0 everywhere.
  AbDag::Params no_lmr = params;
  no_lmr.lmr_rho = 1.0f;
  EXPECT_EQ(AbDag::PolicyLmrReduction(node, 5, no_lmr), 0);

  // Cumulative priors: 0.50, 0.75, 0.875, 0.955 (>= 1 - 0.05 = 0.95) -> keeps 4.
  EXPECT_EQ(AbDag::ActiveEdgeCount(node, params), 4u);

  // Disabling pruning (eps <= 0.0) keeps all 6.
  AbDag::Params no_prune = params;
  no_prune.prune_eps = 0.0f;
  EXPECT_EQ(AbDag::ActiveEdgeCount(node, no_prune), 6u);
}

TEST(Lc5AbDagTest, FixedDepthMatchesBruteForceNegamax) {
  // Compact K+P endgame (few legal moves, fast brute-force up to depth 3).
  constexpr std::string_view kEndgameFen = "8/8/4k3/8/4P3/4K3/8/8 w - - 0 1";
  SyntheticEvalBackend backend;

  for (int depth : {1, 2, 3}) {
    PositionHistory hist;
    hist.Reset(Position::FromFen(kEndgameFen));
    const float exact_q =
        BruteForceNegamax(hist, depth, SyntheticEvalBackend::DefaultHashValue);
    const int exact_cp = CentipawnsFromQ(exact_q);

    // Test both sequential (mb=1) and batched YBWC (mb=16), with and without
    // aspiration windows.
    for (int mb : {1, 16}) {
      for (float asp : {0.0f, 0.05f}) {
        const auto res = RunAbDagSearch(kEndgameFen, backend, /*max_depth=*/depth,
                                        /*minibatch_size=*/mb,
                                        /*node_limit=*/50000,
                                        /*aspiration=*/asp,
                                        /*lmr_rho=*/1.0f,
                                        /*prune_eps=*/0.0f);
        EXPECT_EQ(res.last_info.depth, depth)
            << "depth=" << depth << " mb=" << mb << " asp=" << asp
            << " nodes=" << res.last_info.nodes
            << " info=" << res.last_info.comment;
        ASSERT_TRUE(res.last_info.score.has_value())
            << "depth=" << depth << " mb=" << mb << " asp=" << asp;
        EXPECT_NEAR(*res.last_info.score, exact_cp, 1)
            << "depth=" << depth << " mb=" << mb << " asp=" << asp;
        // Smart pruning must be disabled on ab-dag summaries.
        EXPECT_EQ(res.root_summary.best_edge_visits,
                  res.root_summary.second_edge_visits);
      }
    }
  }
}

TEST(Lc5AbDagTest, DetectsForcedMateIn2) {
  // Forced mate in 2: 1. Re8+ Rxe8 2. Rxe8#.
  constexpr std::string_view kMateIn2Fen =
      "r5k1/5ppp/8/8/8/8/4RPPP/4R1K1 w - - 0 1";
  SyntheticEvalBackend neutral_backend([](const Position&) { return 0.0f; });

  const auto res = RunAbDagSearch(kMateIn2Fen, neutral_backend,
                                  /*max_depth=*/0, /*minibatch_size=*/16,
                                  /*node_limit=*/50000, /*aspiration=*/0.05f,
                                  /*lmr_rho=*/1.0f, /*prune_eps=*/0.0f);
  EXPECT_TRUE(res.root_summary.decided);
  ASSERT_TRUE(res.last_info.mate.has_value());
  EXPECT_EQ(*res.last_info.mate, 2);
  EXPECT_EQ(res.best_move.bestmove.ToString(false), "e2e8");
}

TEST(Lc5AbDagTest, DetectsForcedMateIn3) {
  // Forced mate in 3: 1. Qe8+ Rxe8 2. Rxe8+ Rxe8 3. Rxe8#.
  constexpr std::string_view kMateIn3Fen =
      "rr4k1/5ppp/8/8/8/4Q3/4RPPP/4R1K1 w - - 0 1";
  SyntheticEvalBackend neutral_backend([](const Position&) { return 0.0f; });

  const auto res = RunAbDagSearch(kMateIn3Fen, neutral_backend,
                                  /*max_depth=*/0, /*minibatch_size=*/16,
                                  /*node_limit=*/100000, /*aspiration=*/0.05f,
                                  /*lmr_rho=*/1.0f, /*prune_eps=*/0.0f);
  EXPECT_TRUE(res.root_summary.decided);
  ASSERT_TRUE(res.last_info.mate.has_value());
  EXPECT_EQ(*res.last_info.mate, 3);
  EXPECT_EQ(res.best_move.bestmove.ToString(false), "e3e8");
}

TEST(Lc5AbDagTest, RepetitionBackupNeverPollutesSharedGraphEdges) {
  GameGraph<AbDag> graph;
  const NodeKey key{42};
  NodeEval eval;
  eval.leaf = {.q = 0.2f, .d = 0.4f, .m = 20.0f};
  const auto legal =
      Position::FromFen(ChessBoard::kStartposFen).GetBoard().GenerateLegalMoves();
  eval.moves = {legal[0], legal[1]};
  eval.priors = {0.6f, 0.4f};
  ASSERT_TRUE(graph.InsertNode(key, eval));

  AbDag::Params params;
  params.lmr_rho = 1.0f;
  params.prune_eps = 0.0f;

  // Reserve edge 0 and back up a non-repetition value (+0.5 at depth 2).
  std::vector<BatchEdgePick<AbDag>> picks;
  int max_limit = 10;
  auto sel = graph.SelectEdgesForBatch(
      key, params, /*is_stop_at_proven=*/false, std::nullopt, 100, 1, max_limit,
      picks);
  ASSERT_EQ(sel.status, BatchSelectResult<AbDag>::kEdgesPicked);
  ASSERT_EQ(picks.size(), 1u);
  const uint16_t e0 = picks[0].edge_index;

  graph.BackupThroughEdgeByIndex(
      key, e0, {.lo = 0.5f, .hi = 0.5f, .depth = 2, .is_repetition = false},
      params);

  // Now reserve edge 0 again and back up a deeper path-dependent repetition
  // draw (0.0 at depth 5, is_repetition = true).
  graph.AddEdgeInFlight(key, e0, 1);
  const auto rep_up = graph.BackupThroughEdgeByIndex(
      key, e0, {.lo = 0.0f, .hi = 0.0f, .depth = 5, .is_repetition = true},
      params);
  EXPECT_TRUE(rep_up.is_repetition);

  // Verify the shared GameGraph TT entry for edge 0 was NOT overwritten!
  graph.ReadNode(key, [&](const Node<AbDag>& node) {
    ASSERT_GT(node.tried().size(), e0);
    const AbEdgeStats& es = node.tried()[e0].stats;
    EXPECT_EQ(es.depth, 2);
    EXPECT_FLOAT_EQ(es.lo, 0.5f);
    EXPECT_FLOAT_EQ(es.hi, 0.5f);
    EXPECT_FALSE(es.bounds.Proven());
  });
}

TEST(Lc5AbDagTest, SearchHandlesTwoFoldRepetitionWithoutHanging) {
  // King + Rook endgame where repetition cycles exist at ply 4.
  constexpr std::string_view kRepFen = "7k/8/6K1/8/8/8/8/7R w - - 0 1";
  SyntheticEvalBackend backend;
  const auto res = RunAbDagSearch(kRepFen, backend, /*max_depth=*/4,
                                  /*minibatch_size=*/16, /*node_limit=*/20000,
                                  /*aspiration=*/0.05f, /*lmr_rho=*/2.5f,
                                  /*prune_eps=*/0.015f);
  EXPECT_GE(res.last_info.depth, 1);
  EXPECT_NE(res.best_move.bestmove, Move{});
}

TEST(Lc5AbDagTest, IncompleteOvershotDepthIsResolvedByTighterShallowerBackup) {
  GameGraph<AbDag> graph;
  const NodeKey key{99};
  NodeEval eval;
  eval.leaf = {.q = 0.0f, .d = 0.5f, .m = 20.0f};
  const auto legal =
      Position::FromFen(ChessBoard::kStartposFen).GetBoard().GenerateLegalMoves();
  eval.moves = {legal[0], legal[1]};
  eval.priors = {0.7f, 0.3f};
  ASSERT_TRUE(graph.InsertNode(key, eval));

  AbDag::Params params;
  params.lmr_rho = 1.0f;
  params.prune_eps = 0.0f;

  std::vector<BatchEdgePick<AbDag>> picks;
  int max_limit = 10;
  auto sel = graph.SelectEdgesForBatch(
      key, params, /*is_stop_at_proven=*/false, std::nullopt, 100, 1, max_limit,
      picks);
  ASSERT_EQ(sel.status, BatchSelectResult<AbDag>::kEdgesPicked);
  const uint16_t e0 = picks[0].edge_index;

  // Store an incomplete deeper bound [-1.0, +0.5] at depth 5 (as from a
  // transposition depth overshoot).
  graph.BackupThroughEdgeByIndex(
      key, e0, {.lo = -1.0f, .hi = 0.5f, .depth = 5, .is_repetition = false},
      params);

  // A trivial [-1, +1] backup at depth 6 must NOT overwrite it.
  graph.AddEdgeInFlight(key, e0, 1);
  graph.BackupThroughEdgeByIndex(
      key, e0, {.lo = -1.0f, .hi = 1.0f, .depth = 6, .is_repetition = false},
      params);
  graph.ReadNode(key, [&](const Node<AbDag>& node) {
    EXPECT_EQ(node.tried()[e0].stats.depth, 5);
    EXPECT_FLOAT_EQ(node.tried()[e0].stats.hi, 0.5f);
  });

  // A non-short-circuit shallow exact leaf backup (d=1) must NOT clobber the
  // deeper alpha-beta cutoff [-1.0, +0.5] @ d=5.
  graph.AddEdgeInFlight(key, e0, 1);
  graph.BackupThroughEdgeByIndex(
      key, e0,
      {.lo = 0.25f,
       .hi = 0.25f,
       .depth = 1,
       .is_repetition = false,
       .is_short_circuit = false},
      params);
  graph.ReadNode(key, [&](const Node<AbDag>& node) {
    EXPECT_EQ(node.tried()[e0].stats.depth, 5);
    EXPECT_FLOAT_EQ(node.tried()[e0].stats.hi, 0.5f);
  });

  // An exact short-circuit backup at depth 4 (e.g. resolving transposition
  // overshoot) MUST resolve the incomplete depth-5 entry so the parent never
  // spins on TryShortCircuit.
  graph.AddEdgeInFlight(key, e0, 1);
  graph.BackupThroughEdgeByIndex(
      key, e0,
      {.lo = 0.25f,
       .hi = 0.25f,
       .depth = 4,
       .is_repetition = false,
       .is_short_circuit = true},
      params);
  graph.ReadNode(key, [&](const Node<AbDag>& node) {
    EXPECT_EQ(node.tried()[e0].stats.depth, 4);
    EXPECT_FLOAT_EQ(node.tried()[e0].stats.lo, 0.25f);
    EXPECT_FLOAT_EQ(node.tried()[e0].stats.hi, 0.25f);
  });
}

TEST(Lc5AbDagTest, MidIterationStopKeepsCompletedPvMove) {
  GameGraph<AbDag> graph;
  const NodeKey key{123};
  NodeEval eval;
  eval.leaf = {.q = 0.0f, .d = 0.5f, .m = 20.0f};
  const auto legal =
      Position::FromFen(ChessBoard::kStartposFen).GetBoard().GenerateLegalMoves();
  eval.moves = {legal[0], legal[1]};
  eval.priors = {0.6f, 0.4f};
  ASSERT_TRUE(graph.InsertNode(key, eval));

  AbDag::Params params;
  params.lmr_rho = 1.0f;
  params.prune_eps = 0.0f;

  // Complete depth 1: edge 0 is +0.40 (PV), edge 1 is -0.80 (blunder).
  std::vector<BatchEdgePick<AbDag>> picks;
  int max_limit = 10;
  ASSERT_EQ(graph.SelectEdgesForBatch(key, params, false, std::nullopt, 100, 2,
                                      max_limit, picks)
                .status,
            BatchSelectResult<AbDag>::kEdgesPicked);
  ASSERT_EQ(picks.size(), 2u);
  const uint16_t e0 = picks[0].edge_index;
  const uint16_t e1 = picks[1].edge_index;
  const Move pv_move = picks[0].move;
  graph.BackupThroughEdgeByIndex(
      key, e0, {.lo = 0.40f, .hi = 0.40f, .depth = 0}, params);
  graph.BackupThroughEdgeByIndex(
      key, e1, {.lo = -0.80f, .hi = -0.80f, .depth = 0}, params);

  // Start depth 2 on PV move e0: first reply backs up partial [-1.0, +0.40]
  // at depth 1 (lo = -1.0 < e1's -0.80).
  graph.AddEdgeInFlight(key, e0, 1);
  graph.BackupThroughEdgeByIndex(
      key, e0, {.lo = -1.0f, .hi = 0.40f, .depth = 1}, params);

  // Mid-iteration GetBestMove MUST still return pv_move (e0), not blunder e1!
  graph.ReadNode(key, [&](const Node<AbDag>& node) {
    EXPECT_EQ(AbDag::GetBestMove(node, params), pv_move);
  });

  // If e1 later proves a strictly better lower bound at depth 1 (+0.60 > +0.40),
  // GetBestMove must upgrade to e1.
  graph.AddEdgeInFlight(key, e1, 1);
  graph.BackupThroughEdgeByIndex(
      key, e1, {.lo = 0.60f, .hi = 0.60f, .depth = 1}, params);
  graph.ReadNode(key, [&](const Node<AbDag>& node) {
    EXPECT_EQ(AbDag::GetBestMove(node, params), picks[1].move);
  });
}

TEST(Lc5AbDagTest, PerpetualCheckRepetitionAdvancesDepthAndPicksDraw) {
  // White is statically losing (-0.80) everywhere except the forced 4-ply
  // 2-fold perpetual check: 1. Qf6+ Rg7 2. Qd8+ Rg8 (repeats start position).
  constexpr std::string_view kPerpetualFen =
      "3Q2rk/5p1p/8/8/8/1rr5/8/K7 w - - 0 1";
  SyntheticEvalBackend losing_backend([](const Position& pos) {
    // Statically losing (-0.80) for White, winning (+0.80) for Black.
    return pos.IsBlackToMove() ? 0.80f : -0.80f;
  });

  const auto res = RunAbDagSearch(kPerpetualFen, losing_backend,
                                  /*max_depth=*/5, /*minibatch_size=*/16,
                                  /*node_limit=*/50000, /*aspiration=*/0.05f,
                                  /*lmr_rho=*/1.0f, /*prune_eps=*/0.0f);
  EXPECT_EQ(res.last_info.depth, 5);
  ASSERT_TRUE(res.last_info.score.has_value());
  EXPECT_EQ(*res.last_info.score, 0);
  EXPECT_EQ(res.best_move.bestmove.ToString(false), "d8f6");
}

}  // namespace
}  // namespace lczero::lc5

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  lczero::InitializeMagicBitboards();
  return RUN_ALL_TESTS();
}

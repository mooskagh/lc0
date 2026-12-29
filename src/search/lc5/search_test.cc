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

#include <absl/algorithm/container.h>
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <charconv>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

#include "search/lc5/engine.h"
#include "search/lc5/eviction_worker.h"
#include "search/lc5/policies/puct.h"
#include "search/lc5/policies/registry.h"
#include "search/lc5/search_algorithm.h"
#include "search/lc5/session/search_session.h"
#include "search/lc5/time_manager.h"
#include "utils/exception.h"

namespace lczero::lc5 {
namespace {

Settings::Resolved TestSettings() {
  return {.eval_threads = 1,
          .minibatch_size = 4,
          .minibatch_scaling = {.min_size = 16, .ramp_visits = 0},
          .idling_minimum_work = 0,
          .collision_scaling = {},
          .max_out_of_order_evals_factor = 2.4f};
}

std::unique_ptr<SearchAlgorithm> MakeTestEngine(
    std::string_view policy = "puct", bool sticky_endgames = false,
    int history_key_length = 7) {
  OptionsParser parser;
  Settings::Populate(&parser);
  PopulatePolicyOptions(&parser);
  parser.SetUciOption("CPuct", "1");
  parser.SetUciOption("CPuctBase", "100");
  parser.SetUciOption("CPuctFactor", "0");
  parser.SetUciOption("FpuStrategy", "absolute");
  parser.SetUciOption("FpuValue", "0");
  parser.SetUciOption("StickyEndgames", sticky_endgames ? "true" : "false");
  parser.SetUciOption("HistoryKeyLength", std::to_string(history_key_length));
  auto engine = MakeSearchAlgorithm(policy);
  engine->Configure(parser.GetOptionsDict(), {.has_mlh = true,
                                              .has_wdl = true,
                                              .runs_on_cpu = true,
                                              .suggested_num_search_threads = 1,
                                              .recommended_batch_size = 4,
                                              .maximum_batch_size = 4});
  return engine;
}

TimeManager::Config TestTimeManagement() {
  return {.move_overhead_ms = 200, .smart_pruning_factor = 1.33f};
}

VisitOrigin Origin(std::string_view fen = ChessBoard::kStartposFen) {
  PositionHistory history;
  history.Reset(Position::FromFen(fen));
  return {.key = MakeNodeKey(history, 7), .history = std::move(history)};
}

bool SeedNode(SearchAlgorithm& engine, NodeKey key, const NodeEval& eval,
              uint64_t reachability_fp = kWildcardReachabilityFp) {
  Metrics metrics;
  LocalMetrics local_metrics(metrics);
  return engine.PublishEvaluatedLeaf(
      {.key = key, .reachability_fp = reachability_fp}, eval, local_metrics);
}

// Pre-inserts `root` with `count` non-terminal legal moves at uniform prior.
// With FPU = 0 and positive backend leaf Q (negative at root), root visits fan
// out 1-to-1 across the returned child origins in exact edge order.
std::vector<VisitOrigin> InsertUniformRootChildren(SearchAlgorithm& engine,
                                                   const VisitOrigin& root,
                                                   size_t count) {
  auto legal = root.history.Last().GetBoard().GenerateLegalMoves();
  absl::c_sort(legal,
               [](Move a, Move b) { return a.raw_data() < b.raw_data(); });
  std::vector<Move> moves;
  std::vector<VisitOrigin> children;
  moves.reserve(count);
  children.reserve(count);
  for (const Move move : legal) {
    if (moves.size() == count) break;
    VisitOrigin child = root;
    child.history.Append(move);
    if (child.history.Last().GetBoard().GenerateLegalMoves().empty()) continue;
    child.key = MakeNodeKey(child.history, 7);
    moves.push_back(move);
    children.push_back(std::move(child));
  }
  EXPECT_EQ(moves.size(), count);
  EXPECT_TRUE(SeedNode(
      engine, root.key,
      {.moves = moves,
       .priors = std::vector<float>(moves.size(), 1.0f / moves.size())}));
  return children;
}

uint64_t CommentMetric(const ThinkingInfo& info, std::string_view key) {
  const std::string needle = " " + std::string(key) + "=";
  const size_t pos = info.comment.find(needle);
  if (pos == std::string::npos) {
    ADD_FAILURE() << "Missing metric '" << key << "' in: " << info.comment;
    return 0;
  }
  const char* begin = info.comment.data() + pos + needle.size();
  const char* end = info.comment.data() + info.comment.size();
  uint64_t value = 0;
  const auto [ptr, ec] = std::from_chars(begin, end, value);
  EXPECT_EQ(ec, std::errc{}) << info.comment;
  return value;
}

// Runs session.Wait() on a helper thread so tests can verify that Wait() has
// not yet returned while backend operations remain in flight.
class SessionWaiter {
 public:
  explicit SessionWaiter(SearchSession& session)
      : thread_([this, &session] {
          session.Wait();
          done_.store(true);
        }) {}
  ~SessionWaiter() { Join(); }
  bool IsDone() const { return done_.load(); }
  void Join() {
    if (thread_.joinable()) thread_.join();
  }

 private:
  std::atomic<bool> done_{false};
  std::thread thread_;
};

// Only read after Wait(), except for the atomic bestmove count while blocked.
class RecordingResponder final : public UciResponder {
 public:
  void OutputBestMove(BestMoveInfo* info) override {
    {
      std::lock_guard lock(mutex_);
      bestmoves.push_back(*info);
      bestmove_count.fetch_add(1);
    }
    cv_.notify_all();
  }
  bool WaitForBestmove() {
    std::unique_lock lock(mutex_);
    return cv_.wait_for(lock, std::chrono::seconds(5),
                        [&] { return bestmove_count.load() != 0; });
  }
  void OutputThinkingInfo(std::vector<ThinkingInfo>* infos) override {
    {
      std::lock_guard lock(mutex_);
      thinking.insert(thinking.end(), infos->begin(), infos->end());
    }
    cv_.notify_all();
  }
  template <typename Pred>
  bool WaitForThinking(Pred pred, std::chrono::milliseconds timeout =
                                      std::chrono::milliseconds(500)) {
    std::unique_lock lock(mutex_);
    return cv_.wait_for(lock, timeout,
                        [&] { return absl::c_any_of(thinking, pred); });
  }
  std::atomic<size_t> bestmove_count{0};
  std::vector<BestMoveInfo> bestmoves;
  std::vector<ThinkingInfo> thinking;

 private:
  std::mutex mutex_;
  std::condition_variable cv_;
};

// One-shot barrier: arrival is observable before return; release is untimed.
class OperationBarrier {
 public:
  void ArriveAndWait() {
    std::unique_lock lock(mutex_);
    arrived_ = true;
    cv_.notify_all();
    cv_.wait(lock, [&] { return released_; });
  }
  bool WaitForArrival() {
    std::unique_lock lock(mutex_);
    return cv_.wait_for(lock, std::chrono::seconds(5),
                        [&] { return arrived_; });
  }
  void Release() {
    {
      std::lock_guard lock(mutex_);
      released_ = true;
    }
    cv_.notify_all();
  }

 private:
  std::mutex mutex_;
  std::condition_variable cv_;
  bool arrived_ = false;
  bool released_ = false;
};

class ControlledBackend final : public Backend {
 public:
  enum class Cache { kNone, kAll, kAlternating };
  explicit ControlledBackend(Cache cache = Cache::kNone, bool blocked = false,
                             int maximum_batch_size = 4,
                             size_t evaluator_count = 1)
      : cache_(cache),
        maximum_batch_size_(maximum_batch_size),
        evaluator_count_(evaluator_count),
        released_(!blocked) {}

  BackendAttributes GetAttributes() const override {
    return {.has_mlh = true,
            .has_wdl = true,
            .runs_on_cpu = true,
            .suggested_num_search_threads = 1,
            .recommended_batch_size = 4,
            .maximum_batch_size = maximum_batch_size_};
  }
  std::unique_ptr<BackendComputation> CreateComputation() override {
    computations_created_count.fetch_add(1, std::memory_order_relaxed);
    return std::make_unique<Computation>(*this);
  }
  bool WaitForInputs(size_t count) {
    std::unique_lock lock(mutex_);
    return cv_.wait_for(lock, std::chrono::seconds(5),
                        [&] { return history_sizes.size() >= count; });
  }
  bool WaitForCompute(size_t count = 1) {
    std::unique_lock lock(mutex_);
    return cv_.wait_for(lock, std::chrono::seconds(5),
                        [&] { return batch_sizes.size() >= count; });
  }
  void Release() {
    {
      std::lock_guard lock(mutex_);
      released_ = true;
    }
    input.Release();
    cv_.notify_all();
  }

  // Configure before Start. Pause the numbered AddInput before returning.
  size_t blocked_input = 0;
  OperationBarrier input;
  float q = 0.25f;
  std::atomic<size_t> inputs{0};
  std::atomic<size_t> computes{0};
  std::atomic<size_t> computations_created_count{0};
  // Protected by mutex_ while writing; tests read after the session joins.
  std::vector<size_t> history_sizes;
  std::vector<size_t> batch_sizes;
  std::unordered_map<std::thread::id, size_t> calls_by_evaluator;
  std::unordered_set<std::thread::id> evaluator_ids;

 private:
  void Fill(EvalResultPtr result) {
    *result.q = q;
    *result.d = 0.5f;
    *result.m = 3.0f;
    absl::c_fill(result.p, 1.0f / result.p.size());
  }
  class Computation final : public BackendComputation {
   public:
    explicit Computation(ControlledBackend& backend) : backend_(backend) {}
    size_t UsedBatchSize() const override { return pending_.size(); }
    AddInputResult AddInput(const EvalPosition& pos,
                            EvalResultPtr result) override {
      EXPECT_FALSE(pos.pos.empty());
      EXPECT_EQ(pos.legal_moves.size(), result.p.size());
      const size_t index = backend_.inputs.fetch_add(1);
      {
        std::lock_guard lock(backend_.mutex_);
        backend_.history_sizes.push_back(pos.pos.size());
        backend_.cv_.notify_all();
      }
      if (index + 1 == backend_.blocked_input) backend_.input.ArriveAndWait();
      if (backend_.cache_ == Cache::kAll ||
          (backend_.cache_ == Cache::kAlternating && index % 2 == 0)) {
        backend_.Fill(result);
        return FETCHED_IMMEDIATELY;
      }
      pending_.push_back(result);
      return ENQUEUED_FOR_EVAL;
    }
    void ComputeBlocking() override {
      {
        std::unique_lock lock(backend_.mutex_);
        backend_.evaluator_ids.insert(std::this_thread::get_id());
        backend_.batch_sizes.push_back(pending_.size());
        ++backend_.calls_by_evaluator[std::this_thread::get_id()];
        backend_.cv_.notify_all();
        backend_.cv_.wait(lock, [&] {
          return backend_.released_ &&
                 (backend_.evaluator_ids.size() >= backend_.evaluator_count_ ||
                  backend_.evaluator_count_ <= 1);
        });
      }
      backend_.computes.fetch_add(1);
      for (const auto& result : pending_) {
        backend_.Fill(result);
      }
    }

   private:
    ControlledBackend& backend_;
    std::vector<EvalResultPtr> pending_;
  };
  const Cache cache_;
  const int maximum_batch_size_;
  const size_t evaluator_count_;
  std::mutex mutex_;
  std::condition_variable cv_;
  bool released_;
};

// Clears the graph (call last). Because GameGraph::Clear() asserts that every
// node has `in_flight == 0`, clearing proves every visit either backed up or
// cancelled its reservations cleanly.
void ExpectNoLeakedReservations(SearchAlgorithm& engine) {
  engine.Clear();
  EXPECT_EQ(engine.GetGraphSize(), 0u);
}

void ExpectFinalOutput(const RecordingResponder& responder,
                       uint64_t max_nodes) {
  ASSERT_EQ(responder.bestmoves.size(), 1u);
  ASSERT_FALSE(responder.thinking.empty());
  const auto& final = responder.thinking.back();
  EXPECT_LE(final.nodes, max_nodes);
  EXPECT_NE(final.comment.find(" active_leaves="), std::string::npos);
  EXPECT_NE(final.comment.find(" queued_batches="), std::string::npos);
  EXPECT_NE(final.comment.find(" completed_batches="), std::string::npos);
  EXPECT_NE(final.comment.find(" partial="), std::string::npos);
  EXPECT_NE(final.comment.find(" ooo="), std::string::npos);
  EXPECT_NE(final.comment.find(" terminal="), std::string::npos);
  EXPECT_NE(final.comment.find(" created="), std::string::npos);
  EXPECT_NE(final.comment.find(" sel_steps="), std::string::npos);
  EXPECT_NE(final.comment.find(" bak_steps="), std::string::npos);
  EXPECT_EQ(CommentMetric(final, "rejected"), 0u);
  EXPECT_TRUE(final.comment.ends_with(" final"));
}

// For searches that finished naturally rather than via an external Stop() while
// jobs were still in flight: final info is emitted once active and queued eval
// counts are already zero.
void ExpectIdleFinalOutput(const RecordingResponder& responder,
                           uint64_t expected_nodes) {
  ExpectFinalOutput(responder, expected_nodes);
  const auto& final = responder.thinking.back();
  EXPECT_EQ(final.nodes, expected_nodes);
  EXPECT_EQ(CommentMetric(final, "active_leaves"), 0u);
  EXPECT_EQ(CommentMetric(final, "queued_batches"), 0u);
}

void ExpectLegalBestmove(const RecordingResponder& responder,
                         const VisitOrigin& root) {
  ASSERT_EQ(responder.bestmoves.size(), 1u);
  auto move = responder.bestmoves[0].bestmove;
  if (root.history.Last().IsBlackToMove()) move.Flip();
  const auto legal = root.history.Last().GetBoard().GenerateLegalMoves();
  EXPECT_NE(absl::c_find(legal, move), legal.end());
}

TEST(Lc5SearchTest, ExpiredTimeBudgetStopsAndDrains) {
  for (const auto& params :
       {GoParams{.movetime = 0}, GoParams{.movetime = -1},
        GoParams{.wtime = 0, .btime = 0}, GoParams{.movetime = 60000}}) {
    auto engine = MakeTestEngine();
    ControlledBackend backend;
    RecordingResponder responder;
    TimeManager time_manager;
    const auto root = Origin();
    const auto start =
        std::chrono::steady_clock::now() - std::chrono::minutes(2);
    // A synthetic old origin also verifies that preparation time is charged.
    SearchSession session(
        engine.get(), &backend, &responder, TestSettings(),
        time_manager.StartMove(TestTimeManagement(), params,
                               root.history.Last().IsBlackToMove(),
                               root.history.Last().GetGamePly(), start),
        root, params, start);
    session.Start();
    session.Wait();
    // Fresh roots still evaluate the root at least once before stopping, and
    // all admitted work must drain.
    ExpectFinalOutput(responder, 4);
    ExpectLegalBestmove(responder, root);
    ExpectNoLeakedReservations(*engine);
  }
}

TEST(Lc5SearchTest, AbortSuppressesOutputWithExpiredTimeBudget) {
  for (const bool abort_before_start : {true, false}) {
    SCOPED_TRACE(abort_before_start);
    auto engine = MakeTestEngine();
    ControlledBackend backend(ControlledBackend::Cache::kNone,
                              !abort_before_start);
    RecordingResponder responder;
    TimeManager time_manager;
    const auto root = Origin();
    const GoParams params{.movetime = 0};
    const auto start =
        std::chrono::steady_clock::now() - std::chrono::minutes(2);
    SearchSession session(
        engine.get(), &backend, &responder, TestSettings(),
        time_manager.StartMove(TestTimeManagement(), params,
                               root.history.Last().IsBlackToMove(),
                               root.history.Last().GetGamePly(), start),
        root, params, start);
    if (abort_before_start) {
      session.Abort();
      session.Start();
    } else {
      session.Start();
      const bool entered = backend.WaitForCompute();
      session.Abort();
      backend.Release();
      ASSERT_TRUE(entered);
    }
    session.Wait();
    EXPECT_TRUE(responder.bestmoves.empty());
    EXPECT_TRUE(responder.thinking.empty());
    ExpectNoLeakedReservations(*engine);
  }
}

TEST(Lc5SearchTest, ExplicitMovetimeAndInfiniteOverrideExhaustedClock) {
  for (const auto& params :
       {GoParams{.wtime = 0, .btime = 0, .nodes = 1, .movetime = 60000},
        GoParams{.wtime = 0, .btime = 0, .nodes = 1, .infinite = true},
        GoParams{.wtime = 0,
                 .btime = 0,
                 .nodes = 1,
                 .movetime = 60000,
                 .infinite = true}}) {
    for (const auto* fen :
         {ChessBoard::kStartposFen,
          "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1"}) {
      SCOPED_TRACE(fen);
      SCOPED_TRACE(params.infinite);
      SCOPED_TRACE(params.movetime.value_or(-1));
      auto engine = MakeTestEngine();
      ControlledBackend backend;
      RecordingResponder responder;
      TimeManager time_manager;
      const auto root = Origin(fen);
      const auto start = std::chrono::steady_clock::now();
      SearchSession session(
          engine.get(), &backend, &responder, TestSettings(),
          time_manager.StartMove(TestTimeManagement(), params,
                                 root.history.Last().IsBlackToMove(),
                                 root.history.Last().GetGamePly(), start),
          root, params, start);
      session.Start();
      session.Wait();
      ExpectIdleFinalOutput(responder, 1);
      ExpectLegalBestmove(responder, root);
      EXPECT_EQ(engine->GetNodeSummary(root.key).visits, 1u);
      ExpectNoLeakedReservations(*engine);
    }
  }
}

TEST(Lc5SearchTest, PonderIgnoresZeroNodeAndTimeLimits) {
  auto engine = MakeTestEngine();
  ControlledBackend backend(ControlledBackend::Cache::kNone, true);
  RecordingResponder responder;
  TimeManager time_manager;
  const auto root = Origin();
  const GoParams params{
      .wtime = 0, .btime = 0, .nodes = 0, .movetime = 0, .ponder = true};
  const auto start = std::chrono::steady_clock::now() - std::chrono::minutes(2);
  SearchSession session(
      engine.get(), &backend, &responder, TestSettings(),
      time_manager.StartMove(TestTimeManagement(), params,
                             root.history.Last().IsBlackToMove(),
                             root.history.Last().GetGamePly(), start),
      root, params, start);
  session.Start();
  SessionWaiter waiter(session);
  const bool computing = backend.WaitForCompute();
  if (computing) {
    EXPECT_FALSE(waiter.IsDone());
    EXPECT_EQ(responder.bestmove_count.load(), 0u);
  } else {
    session.Abort();
  }
  // Release before fatal assertions or destruction, including failure paths.
  backend.Release();
  const bool continued = computing && backend.WaitForInputs(2);
  session.Stop();
  waiter.Join();
  ASSERT_TRUE(computing) << "Ponder must admit work despite zero limits";
  ASSERT_TRUE(continued) << "Ponder must continue after the first evaluation";
  EXPECT_GE(backend.inputs.load(), 2u);
  ExpectFinalOutput(responder, engine->GetNodeSummary(root.key).visits);
  ExpectLegalBestmove(responder, root);
  ExpectNoLeakedReservations(*engine);
}

TEST(Lc5SearchTest, ExactNodeBudgetOnFreshRoot) {
  for (const int64_t nodes : {0, 1, 7}) {
    SCOPED_TRACE(nodes);
    auto engine = MakeTestEngine();
    ControlledBackend backend;
    RecordingResponder responder;
    auto root = Origin();
    SearchSession session(engine.get(), &backend, &responder, TestSettings(),
                          TimeManager::MoveBudget{}, root,
                          GoParams{.nodes = nodes},
                          std::chrono::steady_clock::now());
    session.Start();
    session.Wait();
    const uint64_t expected = std::max<int64_t>(1, nodes);
    ExpectIdleFinalOutput(responder, expected);
    EXPECT_TRUE(responder.thinking.back().score.has_value());
    EXPECT_TRUE(responder.thinking.back().wdl.has_value());
    const auto legal = root.history.Last().GetBoard().GenerateLegalMoves();
    EXPECT_NE(absl::c_find(legal, responder.bestmoves[0].bestmove),
              legal.end());
    // Each completed visit counts once at the root, including the one that
    // materialized it.
    const NodeSummary stats = engine->GetNodeSummary(root.key);
    ASSERT_TRUE(stats.materialized);
    EXPECT_EQ(stats.visits, expected);
    ExpectNoLeakedReservations(*engine);
  }
}

TEST(Lc5SearchTest, ReportsCentipawnsAndWdlFromRootSideToMove) {
  struct Case {
    float q;
    int score;
    int win;
    int loss;
  };
  for (const auto* fen :
       {ChessBoard::kStartposFen,
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1"}) {
    SCOPED_TRACE(fen);
    for (const auto& test :
         {Case{0.25f, 37, 375, 125}, Case{-0.25f, -37, 125, 375},
          Case{0.0f, 0, 250, 250}}) {
      SCOPED_TRACE(test.q);
      auto engine = MakeTestEngine();
      ControlledBackend backend;
      backend.q = test.q;
      RecordingResponder responder;
      SearchSession session(engine.get(), &backend, &responder, TestSettings(),
                            TimeManager::MoveBudget{}, Origin(fen),
                            GoParams{.nodes = 1},
                            std::chrono::steady_clock::now());
      session.Start();
      session.Wait();
      ExpectIdleFinalOutput(responder, 1);
      const auto& final = responder.thinking.back();
      ASSERT_TRUE(final.score.has_value());
      EXPECT_EQ(*final.score, test.score);
      ASSERT_TRUE(final.wdl.has_value());
      EXPECT_EQ(final.wdl->w, test.win);
      EXPECT_EQ(final.wdl->d, 500);
      EXPECT_EQ(final.wdl->l, test.loss);
      ExpectNoLeakedReservations(*engine);
    }
  }
}

TEST(Lc5SearchTest, FreshRootMaterializesThenFansOutToChildren) {
  auto engine = MakeTestEngine();
  ControlledBackend backend;
  RecordingResponder responder;
  auto root = Origin();
  // Batch 1 materializes the unmaterialized root (1 leaf) immediately; batch 2
  // fans the remaining 3 visits out across 3 distinct children.
  SearchSession session(engine.get(), &backend, &responder, TestSettings(),
                        TimeManager::MoveBudget{}, root, GoParams{.nodes = 4},
                        std::chrono::steady_clock::now());
  session.Start();
  session.Wait();
  ExpectIdleFinalOutput(responder, 4);
  EXPECT_EQ(backend.batch_sizes, (std::vector<size_t>{1, 3}));
  const NodeSummary stats = engine->GetNodeSummary(root.key);
  ASSERT_TRUE(stats.materialized);
  EXPECT_EQ(stats.visits, 4u);
  // Root leaf backed up once; remaining 3 visits traverse distinct children.
  EXPECT_EQ(stats.best_edge_visits, 1u);
  EXPECT_EQ(engine->GetGraphSize(), 4u);
  ExpectNoLeakedReservations(*engine);
}

TEST(Lc5SearchTest, MultiBatchSearchDrainsExactNodeBudget) {
  for (const int eval_threads : {1, 2}) {
    SCOPED_TRACE(eval_threads);
    auto engine = MakeTestEngine();
    ControlledBackend backend;
    RecordingResponder responder;
    auto root = Origin();
    auto settings = TestSettings();
    settings.eval_threads = eval_threads;
    constexpr int64_t kNodes = 64;
    SearchSession session(
        engine.get(), &backend, &responder, settings, TimeManager::MoveBudget{},
        root, GoParams{.nodes = kNodes}, std::chrono::steady_clock::now());
    session.Start();
    session.Wait();
    ExpectIdleFinalOutput(responder, kNodes);
    const NodeSummary stats = engine->GetNodeSummary(root.key);
    ASSERT_TRUE(stats.materialized);
    EXPECT_EQ(stats.visits, static_cast<uint64_t>(kNodes));
    ExpectNoLeakedReservations(*engine);
  }
}

TEST(Lc5SearchTest, NextBatchReselectsChildAfterBackup) {
  const auto root = Origin();
  const auto moves = root.history.Last().GetBoard().GenerateLegalMoves();
  for (const bool child_bad_for_root : {true, false}) {
    SCOPED_TRACE(child_bad_for_root);
    auto engine = MakeTestEngine();
    ASSERT_TRUE(
        SeedNode(*engine, root.key,
                 {.moves = {moves[0], moves[1]}, .priors = {0.8f, 0.2f}}));
    ControlledBackend backend;
    // Positive child Q flips to negative on the root's edge.
    backend.q = child_bad_for_root ? 0.9f : -0.9f;
    RecordingResponder responder;
    auto settings = TestSettings();
    SearchSession session(engine.get(), &backend, &responder, settings,
                          TimeManager::MoveBudget{}, root, GoParams{.nodes = 2},
                          std::chrono::steady_clock::now());
    session.Start();
    session.Wait();
    ExpectIdleFinalOutput(responder, 3);
    const NodeSummary stats = engine->GetNodeSummary(root.key);
    ASSERT_TRUE(stats.materialized);
    EXPECT_EQ(stats.visits, 3u);
    EXPECT_EQ(stats.best_edge_visits, child_bad_for_root ? 1u : 2u);
    EXPECT_EQ(stats.second_edge_visits, child_bad_for_root ? 1u : 0u);
    ExpectNoLeakedReservations(*engine);
  }
}

TEST(Lc5SearchTest, PuctDagDrainsOverTranspositions) {
  // Kings and blocked pawns: with HistoryKeyLength 0, 1. Kg1 Kb8 2. Kg2 and
  // 1. Kh2 Kb8 2. Kg2 commute to the same node at the third ply.
  auto settings = TestSettings();
  PositionHistory history;
  history.Reset(Position::FromFen("k7/p7/P7/8/8/8/8/7K w - - 0 1"));
  PositionHistory parent = history;
  parent.Append(Move::White({kFileH, kRank1}, {kFileG, kRank1}));
  parent.Append(parent.Last().GetBoard().GenerateLegalMoves()[0]);
  PositionHistory other_parent = history;
  other_parent.Append(Move::White({kFileH, kRank1}, {kFileH, kRank2}));
  other_parent.Append(other_parent.Last().GetBoard().GenerateLegalMoves()[0]);
  PositionHistory shared = parent;
  shared.Append(Move::White({kFileG, kRank1}, {kFileG, kRank2}));
  const NodeKey parent_key = MakeNodeKey(parent, 0);
  const NodeKey other_parent_key = MakeNodeKey(other_parent, 0);
  const NodeKey shared_key = MakeNodeKey(shared, 0);
  const VisitOrigin root{.key = MakeNodeKey(history, 0),
                         .history = std::move(history)};
  {
    auto engine = MakeTestEngine("puct-dag", /*sticky_endgames=*/false,
                                 /*history_key_length=*/0);
    ControlledBackend backend;
    RecordingResponder responder;
    constexpr int64_t kNodes = 2000;
    SearchSession session(
        engine.get(), &backend, &responder, settings, TimeManager::MoveBudget{},
        root, GoParams{.nodes = kNodes}, std::chrono::steady_clock::now());
    session.Start();
    session.Wait();
    ExpectIdleFinalOutput(responder, kNodes);
    ExpectLegalBestmove(responder, root);
    const NodeSummary stats = engine->GetNodeSummary(root.key);
    ASSERT_TRUE(stats.materialized);
    EXPECT_EQ(stats.visits, static_cast<uint64_t>(kNodes));
    const NodeSummary parent_stats = engine->GetNodeSummary(parent_key);
    const NodeSummary other_parent_stats =
        engine->GetNodeSummary(other_parent_key);
    const NodeSummary shared_stats = engine->GetNodeSummary(shared_key);
    ASSERT_TRUE(parent_stats.materialized);
    ASSERT_TRUE(other_parent_stats.materialized);
    ASSERT_TRUE(shared_stats.materialized);
    // Both transposing parents and their shared child are actively visited.
    EXPECT_GT(parent_stats.visits, 100u);
    EXPECT_GT(other_parent_stats.visits, 100u);
    EXPECT_GT(shared_stats.visits, 100u);
    ExpectNoLeakedReservations(*engine);
  }
}

TEST(Lc5SearchTest, StickyEndgamesPlaysMateAndStopsEarly) {
  // Mate in one: d1d8.
  const auto root = Origin("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1");
  const Move mate = Move::White(Square(kFileD, kRank1), Square(kFileD, kRank8));
  for (const bool sticky : {false, true}) {
    SCOPED_TRACE(sticky);
    auto engine = MakeTestEngine("puct", sticky);
    ControlledBackend backend;
    RecordingResponder responder;
    // Without the option the search runs to the limit, so keep it small.
    const int nodes = sticky ? 1'000'000 : 500;
    SearchSession session(engine.get(), &backend, &responder, TestSettings(),
                          TimeManager::MoveBudget{}, root,
                          GoParams{.nodes = nodes},
                          std::chrono::steady_clock::now());
    session.Start();
    session.Wait();
    ExpectFinalOutput(responder, nodes);
    const auto& final = responder.thinking.back();
    if (sticky) {
      EXPECT_EQ(responder.bestmoves[0].bestmove, mate);
      EXPECT_EQ(final.mate, 1);
      EXPECT_FALSE(final.score);
      ASSERT_TRUE(final.wdl);
      EXPECT_EQ(final.wdl->w, 1000);
      EXPECT_EQ(final.wdl->d, 0);
      EXPECT_EQ(final.wdl->l, 0);
      EXPECT_LT(final.nodes, static_cast<uint64_t>(nodes));
    } else {
      EXPECT_FALSE(final.mate);
      EXPECT_TRUE(final.score);
      EXPECT_EQ(final.nodes, static_cast<uint64_t>(nodes));
    }
    ExpectNoLeakedReservations(*engine);
  }
}

TEST(Lc5SearchTest, TwoFoldDrawBacksUpToRoot) {
  // Path: 1. Nf3 Nf6 2. Ng1 Ng8 repeats startpos at ply 4 (cycle = 4).
  const std::array<Move, 4> cycle_moves = {
      Move::White({kFileG, kRank1}, {kFileF, kRank3}),
      Move::White({kFileG, kRank1}, {kFileF, kRank3}),
      Move::White({kFileF, kRank3}, {kFileG, kRank1}),
      Move::White({kFileF, kRank3}, {kFileG, kRank1}),
  };
  auto engine = MakeTestEngine();
  std::vector<VisitOrigin> origins;
  VisitOrigin cur = Origin();
  for (const Move move : cycle_moves) {
    ASSERT_TRUE(SeedNode(*engine, cur.key,
                         {.leaf = {.q = 0.5f, .d = 0.0f, .m = 10.0f},
                          .moves = {move},
                          .priors = {1.0f}}));
    origins.push_back(cur);
    cur.history.Append(move);
    cur.key = MakeNodeKey(cur.history, 7);
  }
  ASSERT_EQ(cur.history.Last().GetRepetitions(), 1);
  ASSERT_EQ(cur.history.Last().GetPliesSincePrevRepetition(), 4);

  struct RecordedLeaf {
    NodeKey key{};
    std::vector<PathStep> path{};
    TwoFoldContext two_fold{};
    NodeEval eval{};
  };
  class RecordingLeafSink final : public LeafSink {
   public:
    LeafSubmitResult SubmitLeaf(const PendingLeaf& pending,
                                NodeEval& eval) override {
      leaves.push_back({
          .key = pending.key,
          .path = {pending.path.begin(), pending.path.end()},
          .two_fold = pending.two_fold,
          .eval = std::move(eval),
      });
      return LeafSubmitResult::kQueued;
    }
    std::vector<RecordedLeaf> leaves;
  };

  Metrics metrics;
  RecordingLeafSink leaf_sink;
  const BatchGatherConfig config{
      .target_batch_size = 1,
      .max_out_of_order_count = 1,
      .visit_budget_remaining = 1,
      .remaining_playouts = 100,
  };
  engine->CreateBatchGatherer(origins.front())
      ->GatherBatch(config, leaf_sink, metrics);
  ASSERT_EQ(leaf_sink.leaves.size(), 1u);
  const auto& leaf = leaf_sink.leaves[0];
  ASSERT_EQ(leaf.path.size(), cycle_moves.size());
  EXPECT_EQ(leaf.key, cur.key);
  ASSERT_TRUE(leaf.two_fold.first_step_index.has_value());
  EXPECT_EQ(*leaf.two_fold.first_step_index, 4u);
  EXPECT_EQ(leaf.two_fold.cycle_plies, 4);

  // Publish a strongly non-draw leaf value: in-search two-fold substitution
  // must replace it with a repetition draw along the entire path to the root.
  NodeEval leaf_eval = leaf.eval;
  leaf_eval.leaf = {.q = 0.9f, .d = 0.0f, .m = 20.0f};
  leaf_eval.priors.assign(leaf_eval.moves.size(),
                          1.0f / leaf_eval.moves.size());
  {
    LocalMetrics backup_metrics(metrics);
    ASSERT_TRUE(engine->PublishEvaluatedLeaf(
        {.key = leaf.key, .path = leaf.path, .two_fold = leaf.two_fold},
        leaf_eval, backup_metrics));
  }
  EXPECT_EQ(metrics.two_fold_visits_count.load(), 1u);

  for (size_t i = 0; i < cycle_moves.size(); ++i) {
    SCOPED_TRACE(i);
    const NodeSummary stats = engine->GetNodeSummary(origins[i].key);
    ASSERT_TRUE(stats.materialized);
    EXPECT_EQ(stats.visits, 2u);
    EXPECT_EQ(stats.best_edge_visits, 1u);
    ThinkingInfo info;
    engine->FillThinkingInfo(origins[i], info);
    ASSERT_TRUE(info.score.has_value());
    EXPECT_EQ(*info.score, CentipawnsFromQ(0.25f));
    ASSERT_TRUE(info.wdl.has_value());
    EXPECT_EQ(info.wdl->d, 500);
  }
  ExpectNoLeakedReservations(*engine);
}

TEST(Lc5SearchTest, TwoFoldDrawsFromRealCyclesDrain) {
  // Kings and blocked pawns: few moves, so king shuffles repeat early.
  const auto root = Origin("k7/p7/P7/8/8/8/8/7K w - - 0 1");
  auto engine = MakeTestEngine();
  ControlledBackend backend;
  RecordingResponder responder;
  constexpr int64_t kNodes = 2000;
  SearchSession session(engine.get(), &backend, &responder, TestSettings(),
                        TimeManager::MoveBudget{}, root,
                        GoParams{.nodes = kNodes},
                        std::chrono::steady_clock::now());
  session.Start();
  session.Wait();
  ExpectIdleFinalOutput(responder, kNodes);
  EXPECT_GT(CommentMetric(responder.thinking.back(), "twofold"), 0u);
  const NodeSummary stats = engine->GetNodeSummary(root.key);
  ASSERT_TRUE(stats.materialized);
  EXPECT_EQ(stats.visits, static_cast<uint64_t>(kNodes));
  ExpectNoLeakedReservations(*engine);
}

TEST(Lc5SearchTest, TerminalRootNeverCallsBackend) {
  struct Case {
    const char* fen;
    TerminalKind kind;
    float q;
    float d;
  };
  for (const auto& test : {Case{"7k/6Q1/5K2/8/8/8/8/8 b - - 0 1",
                                TerminalKind::kCheckmate, -1.0f, 0.0f},
                           Case{"7k/5K2/6Q1/8/8/8/8/8 b - - 0 1",
                                TerminalKind::kStalemate, 0.0f, 1.0f},
                           Case{"8/8/8/8/8/5k2/6q1/7K w - - 0 1",
                                TerminalKind::kCheckmate, -1.0f, 0.0f},
                           Case{"8/8/8/8/8/6q1/5k2/7K w - - 0 1",
                                TerminalKind::kStalemate, 0.0f, 1.0f}}) {
    SCOPED_TRACE(test.fen);
    auto engine = MakeTestEngine();
    ControlledBackend backend;
    RecordingResponder responder;
    const auto root = Origin(test.fen);
    SearchSession session(engine.get(), &backend, &responder, TestSettings(),
                          TimeManager::MoveBudget{}, root, GoParams{.nodes = 4},
                          std::chrono::steady_clock::now());
    session.Start();
    session.Wait();
    ExpectIdleFinalOutput(responder, 4);
    EXPECT_EQ(responder.bestmoves[0].bestmove,
              Move::WhitePromotion(kSquareH1, kSquareH1, kQueen));
    EXPECT_EQ(backend.inputs.load(), 0u);
    EXPECT_EQ(backend.computes.load(), 0u);
    const auto& final = responder.thinking.back();
    const NodeSummary stats = engine->GetNodeSummary(root.key);
    ASSERT_TRUE(stats.materialized);
    EXPECT_EQ(stats.edges, 0u);
    EXPECT_EQ(stats.visits, 4u);
    ASSERT_TRUE(final.score.has_value());
    EXPECT_EQ(*final.score, test.kind == TerminalKind::kCheckmate ? -12780 : 0);
    ASSERT_TRUE(final.wdl.has_value());
    EXPECT_EQ(final.wdl->w, 0);
    EXPECT_EQ(final.wdl->d, test.kind == TerminalKind::kStalemate ? 1000 : 0);
    EXPECT_EQ(final.wdl->l, test.kind == TerminalKind::kCheckmate ? 1000 : 0);
    ExpectNoLeakedReservations(*engine);
  }
}

TEST(Lc5SearchTest, DrawByRuleRootPlaysLegalMoveEvenAfterReuse) {
  // Build parent -> move -> draw-by-rule root for each rule-draw kind.
  std::vector<std::pair<VisitOrigin, Move>> cases;
  // 1. Insufficient material: 63... a1=B into KB vs KBB (all dark bishops).
  cases.emplace_back(
      Origin("8/4b3/2k5/8/8/2B5/p1K5/8 b - - 1 63"),
      Move::WhitePromotion({kFileA, kRank7}, {kFileA, kRank8}, kBishop));
  // 2. 50-move rule: ply 99 -> 100 with mating material still on the board.
  cases.emplace_back(Origin("4k3/8/8/8/8/8/4R3/4K3 w - - 99 50"),
                     Move::White({kFileE, kRank1}, {kFileF, kRank1}));
  // 3. Threefold repetition: 7 reversible king moves -> 8th reaches 3-fold.
  {
    VisitOrigin rep = Origin("4k3/8/8/8/8/8/4R3/4K3 w - - 0 1");
    const Move to_f = Move::White({kFileE, kRank1}, {kFileF, kRank1});
    const Move to_e = Move::White({kFileF, kRank1}, {kFileE, kRank1});
    for (const Move m : {to_f, to_f, to_e, to_e, to_f, to_f, to_e}) {
      rep.history.Append(m);
    }
    rep.key = MakeNodeKey(rep.history, 7);
    cases.emplace_back(std::move(rep), to_e);
  }

  enum class Mode { kFresh, kGraphReuse };
  for (size_t i = 0; i < cases.size(); ++i) {
    const auto& [parent, move] = cases[i];
    VisitOrigin root = parent;
    root.history.Append(move);
    root.key = MakeNodeKey(root.history, 7);
    const auto legal = root.history.Last().GetBoard().GenerateLegalMoves();
    ASSERT_FALSE(legal.empty());

    for (const Mode mode : {Mode::kFresh, Mode::kGraphReuse}) {
      SCOPED_TRACE(i);
      SCOPED_TRACE(static_cast<int>(mode));
      auto engine = MakeTestEngine();
      ControlledBackend backend;

      if (mode != Mode::kFresh) {
        // Materialize `root` as a non-root child first so it becomes an
        // edge-less draw-by-rule terminal stub.
        ASSERT_TRUE(
            SeedNode(*engine, parent.key, {.moves = {move}, .priors = {1.0f}}));
        RecordingResponder warmup;
        SearchSession parent_session(engine.get(), &backend, &warmup,
                                     TestSettings(), TimeManager::MoveBudget{},
                                     parent,
                                     GoParams{.nodes = 2, .infinite = true},
                                     std::chrono::steady_clock::now());
        parent_session.Start();
        parent_session.Wait();
        const NodeSummary stub = engine->GetNodeSummary(root.key);
        ASSERT_TRUE(stub.materialized);
        ASSERT_EQ(stub.edges, 0u);
      }

      RecordingResponder responder;
      SearchSession session(
          engine.get(), &backend, &responder, TestSettings(),
          TimeManager::MoveBudget{}, root,
          GoParams{.nodes = mode == Mode::kGraphReuse ? 0 : 4},
          std::chrono::steady_clock::now());
      session.Start();
      session.Wait();

      ASSERT_EQ(responder.bestmoves.size(), 1u);
      Move played = responder.bestmoves[0].bestmove;
      if (root.history.IsBlackToMove()) played.Flip();
      EXPECT_TRUE(absl::c_linear_search(legal, played));
      const NodeSummary stats = engine->GetNodeSummary(root.key);
      ASSERT_TRUE(stats.materialized);
      EXPECT_EQ(stats.edges, legal.size());
      ExpectNoLeakedReservations(*engine);
    }
  }
}

TEST(Lc5SearchTest, ImmediateAndMixedResultsKeepJobStorageAlive) {
  for (const auto cache : {ControlledBackend::Cache::kAll,
                           ControlledBackend::Cache::kAlternating}) {
    SCOPED_TRACE(static_cast<int>(cache));
    auto engine = MakeTestEngine();
    ControlledBackend backend(cache);
    RecordingResponder responder;
    const auto root = Origin();
    const auto origins = InsertUniformRootChildren(*engine, root, 4);
    SearchSession session(engine.get(), &backend, &responder, TestSettings(),
                          TimeManager::MoveBudget{}, root, GoParams{.nodes = 4},
                          std::chrono::steady_clock::now());
    session.Start();
    session.Wait();
    ExpectIdleFinalOutput(responder, 5);
    const bool all = cache == ControlledBackend::Cache::kAll;
    EXPECT_EQ(backend.inputs.load(), 4u);
    EXPECT_EQ(backend.computes.load(), all ? 0u : 1u);
    const auto& final = responder.thinking.back();
    EXPECT_EQ(CommentMetric(final, "cache"), all ? 4u : 2u);
    EXPECT_EQ(CommentMetric(final, "ooo"), all ? 4u : 2u);
    EXPECT_EQ(CommentMetric(final, "eps_evals"), all ? 0u : 2u);
    EXPECT_EQ(CommentMetric(final, "created"), 4u);
    EXPECT_EQ(CommentMetric(final, "bak_steps"), 4u);
    EXPECT_GT(CommentMetric(final, "sel_steps"), 0u);
    for (const auto& origin : origins) {
      const NodeSummary stats = engine->GetNodeSummary(origin.key);
      ASSERT_TRUE(stats.materialized);
      EXPECT_EQ(stats.visits, 1u);
      EXPECT_EQ(stats.edges,
                origin.history.Last().GetBoard().GenerateLegalMoves().size());
      ThinkingInfo info;
      engine->FillThinkingInfo(origin, info);
      ASSERT_TRUE(info.score.has_value());
      EXPECT_EQ(*info.score, CentipawnsFromQ(0.25f));
      ASSERT_TRUE(info.wdl.has_value());
      EXPECT_EQ(info.wdl->d, 500);
    }
    ExpectNoLeakedReservations(*engine);
  }
}

TEST(Lc5SearchTest, BlockedBackendStopAndAbortDrainReservations) {
  for (const bool abort : {false, true}) {
    SCOPED_TRACE(abort);
    auto engine = MakeTestEngine();
    ControlledBackend backend(ControlledBackend::Cache::kNone, true);
    RecordingResponder responder;
    const auto root = Origin();
    const auto moves = root.history.Last().GetBoard().GenerateLegalMoves();
    // A 1-move root sends 1 leaf for its child while further visits in the
    // round collide and cancel before the batch is dispatched.
    ASSERT_TRUE(
        SeedNode(*engine, root.key, {.moves = {moves[0]}, .priors = {1.0f}}));
    SearchSession session(engine.get(), &backend, &responder, TestSettings(),
                          TimeManager::MoveBudget{}, root,
                          GoParams{.nodes = 4, .infinite = true},
                          std::chrono::steady_clock::now());
    session.Start();
    SessionWaiter waiter(session);
    const bool entered = backend.WaitForCompute();
    // Always unblock before any fatal assertion or SearchSession destruction.
    if (!entered) {
      session.Abort();
      backend.Release();
      waiter.Join();
      FAIL() << "Backend computation was not reached";
    }
    if (abort) {
      session.Abort();
    } else {
      session.Stop();
      EXPECT_TRUE(responder.WaitForBestmove());
      session.Abort();  // A committed response cannot be retracted.
      session.Stop();
    }
    EXPECT_FALSE(waiter.IsDone());
    EXPECT_EQ(responder.bestmove_count.load(), abort ? 0u : 1u);
    backend.Release();
    waiter.Join();
    // The setup install plus the in-flight batch's late backup.
    const NodeSummary root_stats = engine->GetNodeSummary(root.key);
    EXPECT_EQ(root_stats.visits, 2u);
    EXPECT_EQ(root_stats.best_edge_visits, 1u);
    if (abort) {
      EXPECT_TRUE(responder.bestmoves.empty());
      EXPECT_TRUE(
          absl::c_none_of(responder.thinking, [](const ThinkingInfo& info) {
            return info.comment.ends_with(" final");
          }));
    } else {
      ExpectFinalOutput(responder, 1);
    }
    // Every reservation was released, so both nodes can be evicted.
    EXPECT_EQ(engine->GetGraphSize(), 2u);
    ExpectNoLeakedReservations(*engine);
  }
}

TEST(Lc5SearchTest, DoubleBufferedEvaluatorsOverlapWholeBatchesWithMixedCache) {
  // High-mobility position with > 130 non-terminal legal moves so up to 128
  // root visits fan out 1-to-1 across independent unmaterialized children.
  constexpr std::string_view kWideFen =
      "kr6/pp6/3Q4/1Q2Q2Q/8/2Q2Q2/1Q4Q1/3RK3 w - - 0 1";
  struct Case {
    int evaluators;
    int batch_size;
    int nodes;
  };
  for (const auto& test : {Case{1, 4, 40}, Case{2, 16, 64}, Case{4, 16, 128}}) {
    SCOPED_TRACE(test.evaluators);
    SCOPED_TRACE(test.batch_size);
    auto engine = MakeTestEngine();
    ControlledBackend backend(ControlledBackend::Cache::kAlternating, true,
                              test.batch_size, test.evaluators);
    RecordingResponder responder;
    const auto root = Origin(kWideFen);
    const auto origins = InsertUniformRootChildren(*engine, root, test.nodes);
    auto settings = TestSettings();
    settings.eval_threads = test.evaluators;
    settings.minibatch_size = test.batch_size;
    // Disable collision scaling so gather rounds can fill full batches even
    // from root_visits == 1, exercising concurrent evaluator overlap.
    settings.collision_scaling.scaling_end = 0;
    SearchSession session(
        engine.get(), &backend, &responder, settings, TimeManager::MoveBudget{},
        root, GoParams{.nodes = test.nodes}, std::chrono::steady_clock::now());
    session.Start();
    const bool computing = backend.WaitForCompute(test.evaluators);
    if (!computing) session.Abort();
    backend.Release();
    session.Wait();
    ASSERT_TRUE(computing);
    ExpectIdleFinalOutput(responder, 1 + test.nodes);
    const auto& final = responder.thinking.back();
    EXPECT_EQ(backend.evaluator_ids.size(),
              static_cast<size_t>(test.evaluators));
    EXPECT_EQ(backend.inputs.load(), static_cast<size_t>(test.nodes));
    EXPECT_EQ(CommentMetric(final, "cache"),
              static_cast<uint64_t>(test.nodes / 2));
    EXPECT_EQ(CommentMetric(final, "eps_evals"),
              static_cast<uint64_t>(test.nodes / 2));
    EXPECT_EQ(engine->GetNodeSummary(root.key).visits,
              1u + static_cast<uint64_t>(test.nodes));
    EXPECT_EQ(engine->GetGraphSize(), 1u + test.nodes);
    EXPECT_LE(CommentMetric(final, "batches_high"),
              static_cast<uint64_t>(test.evaluators));
    size_t evaluated = 0;
    for (const auto size : backend.batch_sizes) {
      EXPECT_GT(size, 0u);
      EXPECT_LE(size, static_cast<size_t>(settings.minibatch_size));
      evaluated += size;
    }
    EXPECT_EQ(evaluated, static_cast<size_t>(test.nodes / 2));
    for (const auto& origin : origins) {
      const NodeSummary stats = engine->GetNodeSummary(origin.key);
      ASSERT_TRUE(stats.materialized);
      EXPECT_EQ(stats.visits, 1u);
      EXPECT_EQ(stats.edges,
                origin.history.Last().GetBoard().GenerateLegalMoves().size());
      ThinkingInfo info;
      engine->FillThinkingInfo(origin, info);
      ASSERT_TRUE(info.score.has_value());
      EXPECT_EQ(*info.score, CentipawnsFromQ(0.25f));
      ASSERT_TRUE(info.wdl.has_value());
      EXPECT_EQ(info.wdl->d, 500);
    }
    ExpectNoLeakedReservations(*engine);
  }
}

TEST(Lc5SearchTest, WholeBatchPackingFillsExactTargetAndStopsCleanly) {
  // Position with > 130 legal moves so up to 60 visits fan out 1-to-1.
  constexpr std::string_view kWideFen =
      "kr6/pp6/3Q4/1Q2Q2Q/8/2Q2Q2/1Q4Q1/3RK3 w - - 0 1";
  for (const int evaluators : {1, 3}) {
    SCOPED_TRACE(evaluators);
    auto engine = MakeTestEngine();
    ControlledBackend backend(ControlledBackend::Cache::kNone, true, 17,
                              evaluators);
    RecordingResponder responder;
    const auto root = Origin(kWideFen);
    const int nodes = 20 * evaluators;
    InsertUniformRootChildren(*engine, root, nodes);
    auto settings = TestSettings();
    settings.eval_threads = evaluators;
    // Odd minibatch_size = 17 packs all 17 inputs into a single batch per
    // evaluator.
    settings.minibatch_size = 17;
    settings.collision_scaling.scaling_end = 0;
    SearchSession session(
        engine.get(), &backend, &responder, settings, TimeManager::MoveBudget{},
        root, GoParams{.nodes = nodes}, std::chrono::steady_clock::now());
    session.Start();
    SessionWaiter waiter(session);
    const bool computing = backend.WaitForCompute(evaluators);
    session.Stop();
    const bool responding = responder.WaitForBestmove();
    EXPECT_FALSE(waiter.IsDone());
    backend.Release();
    waiter.Join();
    ASSERT_TRUE(computing);
    ASSERT_TRUE(responding);
    EXPECT_EQ(backend.computes.load(), static_cast<size_t>(evaluators));
    EXPECT_EQ(backend.calls_by_evaluator.size(),
              static_cast<size_t>(evaluators));
    for (const auto& [id, calls] : backend.calls_by_evaluator) {
      EXPECT_EQ(calls, 1u);
    }
    EXPECT_EQ(backend.batch_sizes, std::vector<size_t>(evaluators, 17u));
    EXPECT_EQ(backend.inputs.load(), 17u * evaluators);
    EXPECT_EQ(engine->GetGraphSize(), 1u + 17u * evaluators);
    // Authorized batches back up their visits; no additional batch starts after
    // stop.
    EXPECT_EQ(engine->GetNodeSummary(root.key).visits, 1u + 17u * evaluators);
    ExpectLegalBestmove(responder, root);
    ExpectNoLeakedReservations(*engine);
  }
}

TEST(Lc5SearchTest, AuthorizedEvaluationsBackUpToRootAfterStop) {
  auto engine = MakeTestEngine();
  ControlledBackend backend(ControlledBackend::Cache::kNone, true);
  RecordingResponder responder;
  const auto root = Origin();
  InsertUniformRootChildren(*engine, root, 20);
  SearchSession session(engine.get(), &backend, &responder, TestSettings(),
                        TimeManager::MoveBudget{}, root, GoParams{.nodes = 20},
                        std::chrono::steady_clock::now());
  session.Start();
  SessionWaiter waiter(session);
  // One batch of four children is computing; no further batches start after
  // stop.
  const bool computing = backend.WaitForCompute();
  session.Stop();
  const bool responding = responder.WaitForBestmove();
  EXPECT_FALSE(waiter.IsDone());
  backend.Release();
  waiter.Join();
  ASSERT_TRUE(computing);
  ASSERT_TRUE(responding);
  EXPECT_EQ(backend.computes.load(), 1u);
  EXPECT_EQ(backend.inputs.load(), 4u);
  // All four evaluated leaves back up through the root after stop.
  const NodeSummary stats = engine->GetNodeSummary(root.key);
  ASSERT_TRUE(stats.materialized);
  EXPECT_EQ(stats.visits, 5u);
  EXPECT_GE(stats.best_edge_visits, 1u);
  ExpectFinalOutput(responder, 21);
  // Final info was emitted while the batch was still inside ComputeBlocking(),
  // so evaluation counters must not count the unfinished batch.
  const auto& final = responder.thinking.back();
  EXPECT_EQ(CommentMetric(final, "eps_evals"), 0u);
  EXPECT_EQ(CommentMetric(final, "batches"), 0u);
  EXPECT_EQ(CommentMetric(final, "completed_batches"), 0u);
  EXPECT_EQ(CommentMetric(final, "partial"), 0u);
  ExpectNoLeakedReservations(*engine);
}

TEST(Lc5SearchTest, StopDuringAddInputKeepsOnlyImmediateResults) {
  auto engine = MakeTestEngine();
  ControlledBackend backend(ControlledBackend::Cache::kAlternating, true, 32);
  backend.blocked_input = 2;
  RecordingResponder responder;
  const auto root = Origin();
  const auto origins = InsertUniformRootChildren(*engine, root, 4);
  auto settings = TestSettings();
  settings.minibatch_size = 32;
  SearchSession session(engine.get(), &backend, &responder, settings,
                        TimeManager::MoveBudget{}, root, GoParams{.nodes = 4},
                        std::chrono::steady_clock::now());
  session.Start();
  SessionWaiter waiter(session);
  // Input 1 is an immediate cache hit and input 2 blocks inside AddInput.
  // After Stop() and release, the blocked batch cancels without computing.
  const bool adding = backend.input.WaitForArrival();
  session.Stop();
  const bool responding = responder.WaitForBestmove();
  EXPECT_FALSE(waiter.IsDone());
  backend.Release();
  waiter.Join();
  ASSERT_TRUE(adding);
  ASSERT_TRUE(responding);
  EXPECT_EQ(backend.inputs.load(), 2u);
  EXPECT_EQ(backend.computes.load(), 0u);
  EXPECT_EQ(engine->GetGraphSize(), 2u);
  const NodeSummary hit = engine->GetNodeSummary(origins[0].key);
  ASSERT_TRUE(hit.materialized);
  EXPECT_EQ(hit.visits, 1u);
  // Setup install plus the 1 immediate cache hit backed up; the other 3 cancel.
  EXPECT_EQ(engine->GetNodeSummary(root.key).visits, 2u);
  ThinkingInfo info;
  engine->FillThinkingInfo(origins[0], info);
  ASSERT_TRUE(info.score.has_value());
  EXPECT_EQ(*info.score, CentipawnsFromQ(backend.q));
  for (size_t i = 1; i < origins.size(); ++i) {
    EXPECT_FALSE(engine->GetNodeSummary(origins[i].key).materialized);
  }
  ExpectNoLeakedReservations(*engine);
}

TEST(Lc5SearchTest, SingleBatchPacksFullOddTargetWithoutRemainder) {
  auto engine = MakeTestEngine();
  ControlledBackend backend(ControlledBackend::Cache::kNone, true, 17);
  RecordingResponder responder;
  const auto root = Origin();
  const auto origins = InsertUniformRootChildren(*engine, root, 18);
  auto settings = TestSettings();
  settings.minibatch_size = 17;
  settings.collision_scaling.scaling_end = 0;
  SearchSession session(engine.get(), &backend, &responder, settings,
                        TimeManager::MoveBudget{}, root, GoParams{.nodes = 18},
                        std::chrono::steady_clock::now());
  session.Start();
  const bool computing = backend.WaitForCompute();
  session.Stop();
  const bool responding = responder.WaitForBestmove();
  backend.Release();
  session.Wait();
  ASSERT_TRUE(computing);
  ASSERT_TRUE(responding);
  EXPECT_EQ(backend.batch_sizes, (std::vector<size_t>{17}));
  EXPECT_EQ(backend.inputs.load(), 17u);
  EXPECT_EQ(backend.computes.load(), 1u);
  EXPECT_EQ(engine->GetGraphSize(), 18u);
  EXPECT_FALSE(engine->GetNodeSummary(origins[17].key).materialized);
  ExpectNoLeakedReservations(*engine);
}

TEST(Lc5SearchTest, AbortOverridesRepeatedStopBeforeCommitment) {
  auto engine = MakeTestEngine();
  ControlledBackend backend;
  RecordingResponder responder;
  const auto root = Origin();
  SearchSession session(engine.get(), &backend, &responder, TestSettings(),
                        TimeManager::MoveBudget{}, root, GoParams{.nodes = 4},
                        std::chrono::steady_clock::now());
  session.Stop();
  session.Stop();
  session.Abort();
  session.Stop();
  session.Abort();
  session.Start();
  session.Wait();
  EXPECT_TRUE(responder.bestmoves.empty());
  EXPECT_TRUE(responder.thinking.empty());
  EXPECT_EQ(backend.inputs.load(), 0u);
  EXPECT_EQ(backend.computes.load(), 0u);
  EXPECT_EQ(engine->GetGraphSize(), 0u);
}

TEST(Lc5SearchTest, AbortDuringRespondBestMoveDoesNotMutateTimeManager) {
  // Wraps a real SearchAlgorithm and triggers a callback during
  // FillThinkingInfo to deterministically hit the window between entering
  // RespondBestMove() and committing OutputBestMove().
  class AbortOnFillAlgorithm final : public SearchAlgorithm {
   public:
    explicit AbortOnFillAlgorithm(std::unique_ptr<SearchAlgorithm> inner)
        : inner_(std::move(inner)) {}
    void SetOnFillThinkingInfo(std::function<void()> callback) {
      on_fill_ = std::move(callback);
    }
    void Configure(const OptionsDict& options,
                   const BackendAttributes& backend) override {
      inner_->Configure(options, backend);
    }
    void Clear() override { inner_->Clear(); }
    std::unique_ptr<BatchGatherer> CreateBatchGatherer(
        const VisitOrigin& root) override {
      return inner_->CreateBatchGatherer(root);
    }
    bool PublishEvaluatedLeaf(const EvaluatedLeaf& leaf, const NodeEval& eval,
                              LocalMetrics& metrics) override {
      return inner_->PublishEvaluatedLeaf(leaf, eval, metrics);
    }
    void CancelPath(std::span<const PathStep> path) override {
      inner_->CancelPath(path);
    }
    void FillThinkingInfo(const VisitOrigin& root,
                          ThinkingInfo& info) const override {
      if (on_fill_) on_fill_();
      inner_->FillThinkingInfo(root, info);
    }
    NodeSummary GetNodeSummary(NodeKey key) const override {
      return inner_->GetNodeSummary(key);
    }
    size_t GetGraphSize() const override { return inner_->GetGraphSize(); }
    void PrepareRoot(NodeKey root) override { inner_->PrepareRoot(root); }
    EvictionResult EvictUnreachable(
        NodeKey keep, uint64_t root_fp,
        const std::atomic<bool>& is_stopping) override {
      return inner_->EvictUnreachable(keep, root_fp, is_stopping);
    }

   private:
    std::unique_ptr<SearchAlgorithm> inner_;
    std::function<void()> on_fill_;
  };

  AbortOnFillAlgorithm algorithm(MakeTestEngine());
  ControlledBackend backend;
  RecordingResponder responder;
  const auto root = Origin();
  const TimeManager::Config tm_config{.move_overhead_ms = 0,
                                      .smart_pruning_factor = 0.0f};
  const GoParams clock_params{.wtime = 60'000, .nodes = 1};
  const auto start_time = std::chrono::steady_clock::now();

  TimeManager time_manager;
  TimeManager baseline_manager;
  auto budget = time_manager.StartMove(
      tm_config, clock_params, /*is_black_to_move=*/false, /*game_ply=*/0,
      start_time);

  SearchSession session(&algorithm, &backend, &responder, TestSettings(),
                        std::move(budget), root, clock_params, start_time);
  algorithm.SetOnFillThinkingInfo([&] { session.Abort(); });
  session.Start();
  session.Wait();

  EXPECT_TRUE(responder.bestmoves.empty());
  for (const auto& info : responder.thinking) {
    EXPECT_EQ(info.comment.find(" final"), std::string::npos);
  }

  // Because the search aborted before committing bestmove, TimeManager must
  // not have mutated its cross-move state (first-move flag, log-pace, EMA NPS).
  const auto probe_time = start_time + std::chrono::milliseconds(100);
  auto next_budget = time_manager.StartMove(
      tm_config, clock_params, /*is_black_to_move=*/false, /*game_ply=*/2,
      probe_time);
  auto baseline_budget = baseline_manager.StartMove(
      tm_config, clock_params, /*is_black_to_move=*/false, /*game_ply=*/2,
      probe_time);
  const auto next_deadline = next_budget.Update({}, probe_time).next_deadline;
  const auto baseline_deadline =
      baseline_budget.Update({}, probe_time).next_deadline;
  ASSERT_TRUE(baseline_deadline.has_value());
  EXPECT_EQ(next_deadline, baseline_deadline);
  EXPECT_FALSE(next_budget.ShouldStop(*baseline_deadline -
                                      std::chrono::nanoseconds(1)));
  EXPECT_TRUE(next_budget.ShouldStop(*baseline_deadline));
}

TEST(Lc5SearchTest, SingleNodeSearchPlaysTopPriorMove) {
  auto engine = MakeTestEngine();
  ControlledBackend backend;
  RecordingResponder responder;
  // Black to move, so the PV move is flipped back for UCI.
  const auto root =
      Origin("rnbqkbnr/pppppppp/8/8/4P3/8/PPPP1PPP/RNBQKBNR b KQkq - 0 1");
  SearchSession session(engine.get(), &backend, &responder, TestSettings(),
                        TimeManager::MoveBudget{}, root, GoParams{.nodes = 1},
                        std::chrono::steady_clock::now());
  session.Start();
  session.Wait();
  ExpectIdleFinalOutput(responder, 1);
  const NodeSummary stats = engine->GetNodeSummary(root.key);
  ASSERT_TRUE(stats.materialized);
  ASSERT_GT(stats.edges, 0u);
  EXPECT_EQ(stats.best_edge_visits, 0u);
  Move expected = stats.best_move;
  expected.Flip();
  ASSERT_EQ(responder.thinking.back().pv.size(), 1u);
  EXPECT_EQ(responder.thinking.back().pv[0], expected);
  EXPECT_EQ(responder.bestmoves[0].bestmove, expected);
  ExpectNoLeakedReservations(*engine);
}

TEST(Lc5SearchTest, FreshRootStoppedBeforeStartStillEvaluatesRootOnce) {
  auto engine = MakeTestEngine();
  ControlledBackend backend;
  RecordingResponder responder;
  const auto root = Origin();
  SearchSession session(engine.get(), &backend, &responder, TestSettings(),
                        TimeManager::MoveBudget{}, root, GoParams{},
                        std::chrono::steady_clock::now());
  session.Stop();
  session.Start();
  session.Wait();
  ExpectIdleFinalOutput(responder, 1);
  ExpectLegalBestmove(responder, root);
  EXPECT_EQ(backend.inputs.load(), 1u);
  EXPECT_EQ(backend.computes.load(), 1u);
  EXPECT_EQ(engine->GetGraphSize(), 1u);
  const NodeSummary stats = engine->GetNodeSummary(root.key);
  ASSERT_TRUE(stats.materialized);
  ASSERT_GT(stats.edges, 0u);
  EXPECT_EQ(responder.bestmoves[0].bestmove, stats.best_move);
  ExpectNoLeakedReservations(*engine);
}

TEST(Lc5SearchTest, EnginePreservesExplicitMovetimeAndInfinitePrecedence) {
  for (const auto& params :
       {GoParams{.wtime = 0, .btime = 0, .nodes = 1, .movetime = 60000},
        GoParams{.wtime = 0, .btime = 0, .nodes = 1, .infinite = true},
        GoParams{.wtime = 0,
                 .btime = 0,
                 .nodes = 1,
                 .movetime = 60000,
                 .infinite = true}}) {
    for (const auto* fen :
         {ChessBoard::kStartposFen,
          "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR b KQkq - 0 1"}) {
      SCOPED_TRACE(fen);
      SCOPED_TRACE(params.infinite);
      SCOPED_TRACE(params.movetime.value_or(-1));
      OptionsParser parser;
      Settings::Populate(&parser);
      PopulatePolicyOptions(&parser);
      parser.SetUciOption("EvalThreads", "1");
      ControlledBackend backend;
      RecordingResponder responder;
      Lc5Engine engine(&responder, &parser.GetOptionsDict());
      engine.SetBackend(&backend);
      engine.SetPosition({.startpos = Position::FromFen(fen), .moves = {}});
      engine.StartClock();
      engine.StartSearch(params);
      engine.WaitSearch();
      ExpectIdleFinalOutput(responder, 1);
      ExpectLegalBestmove(responder, Origin(fen));
      EXPECT_EQ(backend.inputs.load(), 1u);
    }
  }
}

TEST(Lc5SearchTest, EngineRetainsGraphAcrossSearchesAndResetsForNewGame) {
  OptionsParser parser;
  Settings::Populate(&parser);
  PopulatePolicyOptions(&parser);
  parser.SetUciOption("EvalThreads", "1");
  ControlledBackend backend;
  RecordingResponder responder;
  Lc5Engine engine(&responder, &parser.GetOptionsDict());
  engine.SetBackend(&backend);
  const GameState state{.startpos = Position::FromFen(ChessBoard::kStartposFen),
                        .moves = {}};
  for (int i = 0; i < 3; ++i) {
    if (i == 2) engine.NewGame();
    // Repeated SetPosition must retain nodes for the same game as well.
    engine.SetPosition(state);
    engine.StartClock();
    engine.StartSearch(GoParams{.nodes = 1});
    engine.WaitSearch();
    EXPECT_EQ(responder.bestmoves.size(), static_cast<size_t>(i + 1));
    EXPECT_EQ(responder.thinking.back().nodes, i == 1 ? 2u : 1u);
    EXPECT_EQ(CommentMetric(responder.thinking.back(), "active_leaves"), 0u);
    EXPECT_EQ(CommentMetric(responder.thinking.back(), "queued_batches"), 0u);
    EXPECT_EQ(CommentMetric(responder.thinking.back(), "rejected"), 0u);
    EXPECT_TRUE(responder.thinking.back().comment.ends_with(" final"));
  }
  // First run evaluates the root; retained search evaluates its child instead
  // of evaluating the root again. NewGame resets that retained graph.
  EXPECT_EQ(backend.history_sizes, (std::vector<size_t>{1, 2, 1}));
}

TEST(Lc5SearchTest, ThinkingInfoEmittedOnDepthSeldepthAndBestMoveChanges) {
  auto engine = MakeTestEngine();
  ControlledBackend backend(ControlledBackend::Cache::kAll);
  RecordingResponder responder;
  const auto root = Origin();
  const auto legal = root.history.Last().GetBoard().GenerateLegalMoves();
  const auto [m0, m1] = std::minmax(legal[0], legal[1], [](Move a, Move b) {
    return a.raw_data() < b.raw_data();
  });
  // Equal priors break ties to m0 first, and keep m1 ahead once m0 gets one bad
  // evaluation instead of m0's higher prior reclaiming the lead before the
  // 10ms controller poll.
  ASSERT_TRUE(
      SeedNode(*engine, root.key, {.moves = {m0, m1}, .priors = {0.5f, 0.5f}}));

  // Pause at input 2 before Fill() so visit 1's backup is reported first, then
  // switch q so visit 2 flips the root's best move well before the 1s timer.
  backend.q = 0.8f;
  backend.blocked_input = 2;
  SearchSession session(engine.get(), &backend, &responder, TestSettings(),
                        TimeManager::MoveBudget{}, root,
                        GoParams{.infinite = true},
                        std::chrono::steady_clock::now());
  session.Start();

  // Visit 1 evaluates m0's child with +0.8 for opponent (-0.8 for root) and
  // backs up: depth=2, seldepth=2, bestmove=m0. Visit 2 blocks at input 2.
  ASSERT_TRUE(backend.input.WaitForArrival());
  ASSERT_TRUE(responder.WaitForThinking([&](const ThinkingInfo& info) {
    return !info.pv.empty() && info.pv.front() == m0 && info.depth == 2 &&
           info.seldepth == 2;
  }));

  // Visit 2 and later visits evaluate with 0.0 (better than m0's -0.8 at every
  // ply): bestmove switches from m0 to m1, and depth/seldepth increase.
  backend.q = 0.0f;
  backend.input.Release();
  ASSERT_TRUE(responder.WaitForThinking([&](const ThinkingInfo& info) {
    return !info.pv.empty() && info.pv.front() == m1 && info.depth > 2 &&
           info.seldepth > 2;
  }));

  session.Stop();
  session.Wait();
  ASSERT_GE(responder.thinking.size(), 3u);
  EXPECT_GE(responder.thinking[0].depth, 0);
  EXPECT_GE(responder.thinking[0].seldepth, 1);
  EXPECT_EQ(responder.thinking[0].pv.front(), m0);
  EXPECT_TRUE(absl::c_any_of(
      std::span(responder.thinking).first(responder.thinking.size() - 1),
      [&](const ThinkingInfo& info) {
        return !info.pv.empty() && info.pv.front() == m1;
      }));
  EXPECT_EQ(responder.bestmoves[0].bestmove, m1);
  ExpectNoLeakedReservations(*engine);
}

TEST(Lc5SearchTest, MultiMoveUnreachableEviction) {
  // 1. Re-searching the same root leaves all nodes reachable; advancing past an
  //    irreversible pawn move makes the old root and unplayed branches provably
  //    unreachable.
  {
    auto engine = MakeTestEngine();
    ControlledBackend backend;
    const VisitOrigin pos0 = Origin();
    RecordingResponder r0;
    SearchSession s0(engine.get(), &backend, &r0, TestSettings(),
                     TimeManager::MoveBudget{}, pos0, GoParams{.nodes = 10},
                     std::chrono::steady_clock::now());
    s0.Start();
    s0.Wait();
    const uint64_t fp0 =
        MakeReachabilityFingerprint(pos0.history.Last().GetBoard());
    const std::atomic<bool> is_stopping{false};
    const EvictionResult no_evict =
        engine->EvictUnreachable(pos0.key, fp0, is_stopping);
    EXPECT_EQ(no_evict.evicted_count, 0u);
    EXPECT_TRUE(no_evict.is_completed);

    const auto pos1 =
        Origin("rnbqkbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBQKBNR b KQkq - 0 1");
    RecordingResponder r1;
    SearchSession s1(engine.get(), &backend, &r1, TestSettings(),
                     TimeManager::MoveBudget{}, pos1, GoParams{.nodes = 10},
                     std::chrono::steady_clock::now());
    s1.Start();
    s1.Wait();
    const uint64_t fp1 =
        MakeReachabilityFingerprint(pos1.history.Last().GetBoard());
    const EvictionResult swept =
        engine->EvictUnreachable(pos1.key, fp1, is_stopping);
    EXPECT_GT(swept.evicted_count, 0u);
    EXPECT_TRUE(swept.is_completed);
    EXPECT_FALSE(engine->GetNodeSummary(pos0.key).materialized);
    EXPECT_TRUE(engine->GetNodeSummary(pos1.key).materialized);
    ExpectNoLeakedReservations(*engine);
  }

  // 2. Persistent EvictionWorker sweeps unreachable nodes globally once
  //    targeted at a new root fingerprint.
  {
    auto engine = MakeTestEngine();
    ControlledBackend backend;
    const auto pos0 = Origin();
    RecordingResponder r0;
    SearchSession s0(engine.get(), &backend, &r0, TestSettings(),
                     TimeManager::MoveBudget{}, pos0, GoParams{.nodes = 120},
                     std::chrono::steady_clock::now());
    s0.Start();
    s0.Wait();
    ASSERT_GT(engine->GetGraphSize(), 100u);

    const auto pos1 =
        Origin("rnbqkbnr/pppppppp/8/8/3P4/8/PPP1PPPP/RNBQKBNR b KQkq - 0 1");
    RecordingResponder r1;
    SearchSession s1(engine.get(), &backend, &r1, TestSettings(),
                     TimeManager::MoveBudget{}, pos1, GoParams{.nodes = 10},
                     std::chrono::steady_clock::now());
    s1.Start();
    s1.Wait();

    {
      EvictionWorker worker;
      worker.SetTarget({.algorithm = engine.get(),
                        .keep = pos1.key,
                        .root_fp = MakeReachabilityFingerprint(
                            pos1.history.Last().GetBoard())});
      const auto deadline =
          std::chrono::steady_clock::now() + std::chrono::seconds(5);
      while (engine->GetNodeSummary(pos0.key).materialized &&
             std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
      }
      worker.Pause();
    }
    EXPECT_FALSE(engine->GetNodeSummary(pos0.key).materialized);
    EXPECT_TRUE(engine->GetNodeSummary(pos1.key).materialized);
    EXPECT_LE(engine->GetGraphSize(), 25u);
    ExpectNoLeakedReservations(*engine);
  }

  // 3. Multi-move Lc5Engine game: advancing past irreversible pawn moves and a
  //    capture causes the engine-owned EvictionWorker to sweep dead subtrees in
  //    the background.
  {
    OptionsParser parser;
    Settings::Populate(&parser);
    PopulatePolicyOptions(&parser);
    parser.SetUciOption("EvalThreads", "1");
    ControlledBackend backend;
    RecordingResponder responder;
    Lc5Engine engine(&responder, &parser.GetOptionsDict());
    engine.SetBackend(&backend);

    GameState state{.startpos = Position::FromFen(ChessBoard::kStartposFen),
                    .moves = {}};
    engine.SetPosition(state);
    engine.StartClock();
    engine.StartSearch(GoParams{.nodes = 200});
    engine.WaitSearch();
    const uint64_t initial_graph_size =
        CommentMetric(responder.thinking.back(), "graph");
    ASSERT_GT(initial_graph_size, 100u);

    // Advance past irreversible pawn pushes and a capture: 1. e4 e5 2. d4 exd4.
    const auto black_move = [](Square from, Square to) {
      Move move = Move::White(from, to);
      move.Flip();
      return move;
    };
    state.moves = {
        Move::White({kFileE, kRank2}, {kFileE, kRank4}),
        black_move({kFileE, kRank7}, {kFileE, kRank5}),
        Move::White({kFileD, kRank2}, {kFileD, kRank4}),
        black_move({kFileE, kRank5}, {kFileD, kRank4}),
    };
    engine.SetPosition(state);
    engine.StartClock();
    engine.StartSearch(GoParams{.nodes = 10});
    engine.WaitSearch();

    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::seconds(5);
    uint64_t final_graph_size = initial_graph_size;
    while (std::chrono::steady_clock::now() < deadline) {
      std::this_thread::sleep_for(std::chrono::milliseconds(20));
      engine.SetPosition(state);
      engine.StartClock();
      engine.StartSearch(GoParams{.nodes = 1});
      engine.WaitSearch();
      final_graph_size = CommentMetric(responder.thinking.back(), "graph");
      if (final_graph_size < 30u) break;
    }
    EXPECT_LT(final_graph_size, 30u);
  }
}

TEST(Lc5SearchTest, EvictionWorkerSkipsEmptyAndDuplicateTargetsAndInvalidates) {
  class SpyEvictionAlgorithm final : public SearchAlgorithm {
   public:
    void Configure(const OptionsDict&, const BackendAttributes&) override {}
    void Clear() override {}
    std::unique_ptr<BatchGatherer> CreateBatchGatherer(
        const VisitOrigin&) override {
      return nullptr;
    }
    bool PublishEvaluatedLeaf(const EvaluatedLeaf&, const NodeEval&,
                              LocalMetrics&) override {
      return false;
    }
    void CancelPath(std::span<const PathStep>) override {}
    void FillThinkingInfo(const VisitOrigin&, ThinkingInfo&) const override {}
    NodeSummary GetNodeSummary(NodeKey) const override { return {}; }
    size_t GetGraphSize() const override {
      return graph_size_.load(std::memory_order_relaxed);
    }
    void PrepareRoot(NodeKey) override {}
    EvictionResult EvictUnreachable(
        NodeKey, uint64_t root_fp,
        const std::atomic<bool>& is_stopping) override {
      {
        std::lock_guard lock(mutex_);
        swept_fps_.push_back(root_fp);
      }
      cv_.notify_all();
      if (is_block_on_sweep_.load(std::memory_order_acquire)) {
        while (!is_stopping.load(std::memory_order_acquire)) {
          std::this_thread::yield();
        }
        return {.evicted_count = 0, .is_completed = false};
      }
      return {.evicted_count = 0, .is_completed = true};
    }

    void SetGraphSize(size_t size) {
      graph_size_.store(size, std::memory_order_relaxed);
    }
    void SetBlockOnSweep(bool is_blocking) {
      is_block_on_sweep_.store(is_blocking, std::memory_order_release);
    }
    size_t SweepCount() const {
      std::lock_guard lock(mutex_);
      return swept_fps_.size();
    }
    uint64_t LastSweptFp() const {
      std::lock_guard lock(mutex_);
      return swept_fps_.empty() ? kWildcardReachabilityFp : swept_fps_.back();
    }
    bool WaitForSweepCount(size_t expected_count) {
      std::unique_lock lock(mutex_);
      return cv_.wait_for(lock, std::chrono::seconds(5),
                          [&] { return swept_fps_.size() >= expected_count; });
    }

   private:
    std::atomic<size_t> graph_size_{0};
    std::atomic<bool> is_block_on_sweep_{false};
    mutable std::mutex mutex_;
    std::condition_variable cv_;
    std::vector<uint64_t> swept_fps_;
  };

  constexpr uint64_t kFp0 = 100;
  constexpr uint64_t kFp1 = 200;
  SpyEvictionAlgorithm spy;
  EvictionWorker worker;

  // Move 1 on an empty graph records kFp0 as clean without sweeping, even after
  // nodes are inserted and the next move keeps the same fingerprint.
  worker.SetTarget({.algorithm = &spy, .keep = NodeKey{1}, .root_fp = kFp0});
  spy.SetGraphSize(50);
  worker.Pause();
  worker.SetTarget({.algorithm = &spy, .keep = NodeKey{2}, .root_fp = kFp0});
  worker.Pause();
  EXPECT_EQ(spy.SweepCount(), 0u);

  // Advancing to a new fingerprint triggers a single sweep and records kFp1 as
  // clean, even if Pause() is called immediately after EvictUnreachable
  // returns.
  worker.SetTarget({.algorithm = &spy, .keep = NodeKey{3}, .root_fp = kFp1});
  ASSERT_TRUE(spy.WaitForSweepCount(1u));
  worker.Pause();
  EXPECT_EQ(spy.LastSweptFp(), kFp1);

  // Re-targeting the already-swept fingerprint does not re-sweep.
  worker.SetTarget({.algorithm = &spy, .keep = NodeKey{4}, .root_fp = kFp1});
  worker.Pause();
  EXPECT_EQ(spy.SweepCount(), 1u);

  // Starting a sweep for another fingerprint invalidates the prior clean record
  // even if interrupted before completion, so returning to kFp1 sweeps again.
  spy.SetBlockOnSweep(true);
  worker.SetTarget({.algorithm = &spy, .keep = NodeKey{1}, .root_fp = kFp0});
  ASSERT_TRUE(spy.WaitForSweepCount(2u));
  worker.Pause();
  EXPECT_EQ(spy.LastSweptFp(), kFp0);

  spy.SetBlockOnSweep(false);
  worker.SetTarget({.algorithm = &spy, .keep = NodeKey{3}, .root_fp = kFp1});
  ASSERT_TRUE(spy.WaitForSweepCount(3u));
  worker.Pause();
  EXPECT_EQ(spy.SweepCount(), 3u);
  EXPECT_EQ(spy.LastSweptFp(), kFp1);

  // Wildcard target skips sweeping and invalidates the prior clean record.
  worker.SetTarget({.algorithm = &spy,
                    .keep = NodeKey{5},
                    .root_fp = kWildcardReachabilityFp});
  worker.Pause();
  EXPECT_EQ(spy.SweepCount(), 3u);

  worker.SetTarget({.algorithm = &spy, .keep = NodeKey{3}, .root_fp = kFp1});
  ASSERT_TRUE(spy.WaitForSweepCount(4u));
  worker.Pause();
  EXPECT_EQ(spy.SweepCount(), 4u);
}

TEST(Lc5SearchTest, AllCachedBackendCompletesWithoutCreatingComputation) {
  class AllCachedBackend final : public Backend {
   public:
    BackendAttributes GetAttributes() const override {
      return {.has_mlh = true,
              .has_wdl = true,
              .runs_on_cpu = true,
              .suggested_num_search_threads = 1,
              .recommended_batch_size = 1,
              .maximum_batch_size = 1};
    }

    std::optional<EvalResult> GetCachedEvaluation(
        const EvalPosition& pos) override {
      EvalResult result{.q = 0.0f, .d = 0.5f, .m = 3.0f, .p = {}};
      result.p.assign(pos.legal_moves.size(),
                      1.0f / static_cast<float>(pos.legal_moves.size()));
      return result;
    }

    std::unique_ptr<BackendComputation> CreateComputation() override {
      computations_created_count.fetch_add(1, std::memory_order_relaxed);
      return std::make_unique<DummyComputation>(computes);
    }

    std::atomic<size_t> computes{0};
    std::atomic<size_t> computations_created_count{0};

   private:
    class DummyComputation final : public BackendComputation {
     public:
      explicit DummyComputation(std::atomic<size_t>& computes)
          : computes_(computes) {}
      size_t UsedBatchSize() const override { return 0; }
      AddInputResult AddInput(const EvalPosition&,
                              EvalResultPtr result) override {
        *result.q = 0.0f;
        *result.d = 0.5f;
        *result.m = 3.0f;
        absl::c_fill(result.p, 1.0f / static_cast<float>(result.p.size()));
        return FETCHED_IMMEDIATELY;
      }
      void ComputeBlocking() override { computes_.fetch_add(1); }

     private:
      std::atomic<size_t>& computes_;
    };
  };

  auto engine = MakeTestEngine();
  AllCachedBackend backend;
  RecordingResponder responder;
  const auto root = Origin();
  auto settings = TestSettings();
  settings.minibatch_size = 1;
  SearchSession session(
      engine.get(), &backend, &responder, settings, TimeManager::MoveBudget{},
      root, GoParams{.nodes = 1000}, std::chrono::steady_clock::now());
  session.Start();
  session.Wait();
  ExpectIdleFinalOutput(responder, 1000);
  EXPECT_GT(CommentMetric(responder.thinking.back(), "cache"), 0u);
  EXPECT_EQ(backend.computes.load(), 0u);
  EXPECT_EQ(backend.computations_created_count.load(), 0u);
  ExpectNoLeakedReservations(*engine);
}

TEST(Lc5SearchTest, TerminalOnlySearchDoesNotCreateBackendComputation) {
  // Checkmate root: every visit resolves inline as a terminal without ever
  // calling Backend::CreateComputation().
  auto engine = MakeTestEngine();
  ControlledBackend backend;
  RecordingResponder responder;
  const auto root = Origin("7k/6Q1/5K2/8/8/8/8/8 b - - 0 1");
  SearchSession session(engine.get(), &backend, &responder, TestSettings(),
                        TimeManager::MoveBudget{}, root, GoParams{.nodes = 8},
                        std::chrono::steady_clock::now());
  session.Start();
  session.Wait();
  ExpectIdleFinalOutput(responder, 8);
  EXPECT_EQ(backend.computations_created_count.load(), 0u);
  EXPECT_EQ(backend.inputs.load(), 0u);
  EXPECT_EQ(backend.computes.load(), 0u);
  ExpectNoLeakedReservations(*engine);
}

TEST(Lc5SearchTest, AbortMidGatherCancelsLeavesWithoutLeakingReservations) {
  constexpr std::string_view kWideFen =
      "kr6/pp6/3Q4/1Q2Q2Q/8/2Q2Q2/1Q4Q1/3RK3 w - - 0 1";
  auto engine = MakeTestEngine();
  ControlledBackend backend(ControlledBackend::Cache::kNone, /*blocked=*/false,
                            /*maximum_batch_size=*/8);
  backend.blocked_input = 2;
  RecordingResponder responder;
  const auto root = Origin(kWideFen);
  InsertUniformRootChildren(*engine, root, 8);
  auto settings = TestSettings();
  settings.minibatch_size = 8;
  // Disable collision scaling so round 1 fans out all 8 children onto the DFS
  // stack at once, exercising mid-round stop + remaining-frame rollback.
  settings.collision_scaling.scaling_end = 0;
  SearchSession session(engine.get(), &backend, &responder, settings,
                        TimeManager::MoveBudget{}, root,
                        GoParams{.nodes = 100, .infinite = true},
                        std::chrono::steady_clock::now());
  session.Start();
  const bool arrived = backend.input.WaitForArrival();
  session.Abort();
  backend.Release();
  session.Wait();
  ASSERT_TRUE(arrived);
  EXPECT_TRUE(responder.bestmoves.empty());
  EXPECT_EQ(backend.inputs.load(), 2u);
  EXPECT_EQ(backend.computes.load(), 0u);
  ExpectNoLeakedReservations(*engine);
}

TEST(Lc5SearchTest, CollisionBudgetFlushesForcedLineAndFillsBroadBatch) {
  constexpr std::string_view kWideFen =
      "kr6/pp6/3Q4/1Q2Q2Q/8/2Q2Q2/1Q4Q1/3RK3 w - - 0 1";
  // 1. Broad root at tree = 1: 0 collisions, so non-colliding leaves fill the
  //    entire 32-item minibatch.
  {
    auto engine = MakeTestEngine();
    ControlledBackend backend(ControlledBackend::Cache::kNone, false, 32);
    RecordingResponder responder;
    const auto root = Origin(kWideFen);
    InsertUniformRootChildren(*engine, root, 32);
    auto settings = TestSettings();
    settings.minibatch_size = 32;
    SearchSession session(
        engine.get(), &backend, &responder, settings, TimeManager::MoveBudget{},
        root, GoParams{.nodes = 32}, std::chrono::steady_clock::now());
    session.Start();
    session.Wait();
    ExpectIdleFinalOutput(responder, 33);
    EXPECT_EQ(CommentMetric(responder.thinking.back(), "completed_batches"),
              1u);
    EXPECT_EQ(CommentMetric(responder.thinking.back(), "partial"), 0u);
    EXPECT_EQ(CommentMetric(responder.thinking.back(), "created"), 32u);
    ASSERT_FALSE(backend.batch_sizes.empty());
    EXPECT_EQ(backend.batch_sizes.front(), 32u);
    ExpectNoLeakedReservations(*engine);
  }

  // 2. Forced 1-move root at tree = 1: collision scaling caps collisions at 1,
  //    so round 1 reserves the single unvisited child and round 2 hits the
  //    collision budget, flushing a 1-item partial batch.
  {
    auto engine = MakeTestEngine();
    ControlledBackend backend(ControlledBackend::Cache::kNone, false, 32);
    RecordingResponder responder;
    const auto root = Origin();
    const Move only_move =
        root.history.Last().GetBoard().GenerateLegalMoves()[0];
    ASSERT_TRUE(
        SeedNode(*engine, root.key, {.moves = {only_move}, .priors = {1.0f}}));
    auto settings = TestSettings();
    settings.minibatch_size = 32;
    SearchSession session(engine.get(), &backend, &responder, settings,
                          TimeManager::MoveBudget{}, root,
                          GoParams{.nodes = 9, .infinite = true},
                          std::chrono::steady_clock::now());
    session.Start();
    session.Wait();
    ExpectIdleFinalOutput(responder, 10);
    EXPECT_GT(CommentMetric(responder.thinking.back(), "partial"), 0u);
    ASSERT_FALSE(backend.batch_sizes.empty());
    EXPECT_EQ(backend.batch_sizes.front(), 1u);
    ExpectNoLeakedReservations(*engine);
  }
}

TEST(Lc5SearchTest, ReusedForcedRootStopsImmediatelyWithoutEvaluating) {
  auto engine = MakeTestEngine();
  ControlledBackend backend;
  RecordingResponder responder;
  const auto root = Origin();
  const Move only_move =
      root.history.Last().GetBoard().GenerateLegalMoves()[0];
  ASSERT_TRUE(
      SeedNode(*engine, root.key, {.moves = {only_move}, .priors = {1.0f}}));
  SearchSession session(engine.get(), &backend, &responder, TestSettings(),
                        TimeManager::MoveBudget{}, root, GoParams{.nodes = 10},
                        std::chrono::steady_clock::now());
  session.Start();
  session.Wait();
  ExpectIdleFinalOutput(responder, 1);
  EXPECT_EQ(backend.computes.load(), 0u);
  EXPECT_EQ(backend.computations_created_count.load(), 0u);
  EXPECT_EQ(backend.inputs.load(), 0u);
  ASSERT_EQ(responder.bestmoves.size(), 1u);
  EXPECT_EQ(responder.bestmoves[0].bestmove, only_move);
  ExpectNoLeakedReservations(*engine);
}

TEST(Lc5SearchTest, NegativeNodeLimitClampsToZero) {
  // Unmaterialized root: clamped to 0, then floored to 1 to materialize root.
  {
    auto engine = MakeTestEngine();
    ControlledBackend backend;
    RecordingResponder responder;
    const auto root = Origin();
    SearchSession session(engine.get(), &backend, &responder, TestSettings(),
                          TimeManager::MoveBudget{}, root,
                          GoParams{.nodes = -5},
                          std::chrono::steady_clock::now());
    session.Start();
    session.Wait();
    ExpectIdleFinalOutput(responder, 1);
    EXPECT_EQ(backend.computes.load(), 1u);
    ExpectNoLeakedReservations(*engine);
  }
  // Reused materialized root: clamped to 0 -> stops immediately with 0 evals.
  {
    auto engine = MakeTestEngine();
    ControlledBackend backend;
    RecordingResponder responder;
    const auto root = Origin();
    InsertUniformRootChildren(*engine, root, 4);
    SearchSession session(engine.get(), &backend, &responder, TestSettings(),
                          TimeManager::MoveBudget{}, root,
                          GoParams{.nodes = -5},
                          std::chrono::steady_clock::now());
    session.Start();
    session.Wait();
    ExpectIdleFinalOutput(responder, 1);
    EXPECT_EQ(backend.computes.load(), 0u);
    EXPECT_EQ(backend.computations_created_count.load(), 0u);
    ExpectNoLeakedReservations(*engine);
  }
}

TEST(Lc5SearchTest, RecycledBatchResetsComputationAfterImmediateOnlyBatch) {
  // Phase 1 (leaves 0..1): GetCachedEvaluation misses -> CreateComputation(),
  //   then AddInput returns FETCHED_IMMEDIATELY so batch leaves stay empty.
  // Phase 2 (leaves 2..3): GetCachedEvaluation hits -> verifies the recycled
  //   staging batch reset its computation after Phase 1.
  // Phase 3 (leaves 4..7): normal queued GPU batches reusing the recycled
  //   batch across DrainCompletedBatches().
  class PhasedBackend final : public Backend {
   public:
    BackendAttributes GetAttributes() const override {
      return {.has_mlh = true,
              .has_wdl = true,
              .runs_on_cpu = true,
              .suggested_num_search_threads = 1,
              .recommended_batch_size = 2,
              .maximum_batch_size = 2};
    }

    std::optional<EvalResult> GetCachedEvaluation(
        const EvalPosition& pos) override {
      EXPECT_FALSE(pos.pos.empty());
      const size_t probe_index = cache_probes_count.fetch_add(1);
      if (probe_index >= 1 && probe_index <= 2) {
        return EvalResult{
            .q = 0.25f,
            .d = 0.5f,
            .m = 3.0f,
            .p = std::vector<float>(pos.legal_moves.size(),
                                    1.0f / pos.legal_moves.size())};
      }
      return std::nullopt;
    }

    std::unique_ptr<BackendComputation> CreateComputation() override {
      computations_created_count.fetch_add(1);
      return std::make_unique<Computation>(*this);
    }

    std::atomic<size_t> cache_probes_count{0};
    std::atomic<size_t> computations_created_count{0};
    std::atomic<size_t> inputs_count{0};
    std::atomic<size_t> computes_count{0};

   private:
    class Computation final : public BackendComputation {
     public:
      explicit Computation(PhasedBackend& backend) : backend_(backend) {}
      size_t UsedBatchSize() const override { return pending_.size(); }
      AddInputResult AddInput(const EvalPosition& pos,
                              EvalResultPtr result) override {
        EXPECT_FALSE(pos.pos.empty());
        EXPECT_EQ(pos.legal_moves.size(), result.p.size());
        const size_t input_index = backend_.inputs_count.fetch_add(1);
        if (input_index < 2) {
          Fill(result);
          return FETCHED_IMMEDIATELY;
        }
        pending_.push_back(result);
        return ENQUEUED_FOR_EVAL;
      }
      void ComputeBlocking() override {
        backend_.computes_count.fetch_add(1);
        for (const auto& result : pending_) Fill(result);
      }

     private:
      static void Fill(EvalResultPtr result) {
        *result.q = 0.25f;
        *result.d = 0.5f;
        *result.m = 3.0f;
        absl::c_fill(result.p, 1.0f / result.p.size());
      }

      PhasedBackend& backend_;
      std::vector<EvalResultPtr> pending_;
    };
  };

  auto engine = MakeTestEngine();
  PhasedBackend backend;
  RecordingResponder responder;
  const auto root = Origin();
  const auto origins = InsertUniformRootChildren(*engine, root, 8);

  auto settings = TestSettings();
  settings.eval_threads = 1;
  settings.minibatch_size = 2;
  settings.max_out_of_order_evals_factor = 1.0f;

  SearchSession session(engine.get(), &backend, &responder, settings,
                        TimeManager::MoveBudget{}, root, GoParams{.nodes = 8},
                        std::chrono::steady_clock::now());
  session.Start();
  session.Wait();

  ExpectIdleFinalOutput(responder, 9);
  // Probe 0 misses (Phase 1 -> FETCHED_IMMEDIATELY x2); probes 1..2 hit
  // (Phase 2 -> proves Phase 1's computation was reset on the empty batch);
  // probes 3..4 miss (Phase 3 -> two queued 2-leaf batches).
  EXPECT_EQ(backend.cache_probes_count.load(), 5u);
  EXPECT_EQ(backend.computations_created_count.load(), 3u);
  EXPECT_EQ(backend.computes_count.load(), 2u);
  const auto& final = responder.thinking.back();
  EXPECT_EQ(CommentMetric(final, "cache"), 4u);
  EXPECT_EQ(CommentMetric(final, "eps_evals"), 4u);
  EXPECT_EQ(CommentMetric(final, "created"), 8u);
  for (const auto& origin : origins) {
    const NodeSummary stats = engine->GetNodeSummary(origin.key);
    ASSERT_TRUE(stats.materialized);
    EXPECT_EQ(stats.visits, 1u);
  }
  ExpectNoLeakedReservations(*engine);
}

TEST(Lc5SearchTest, DeepPathLeavesUseFlatPathStorageCleanly) {
  constexpr size_t kChainDepth = 40;
  auto engine = MakeTestEngine();
  ControlledBackend backend;
  RecordingResponder responder;
  const auto root = Origin();

  VisitOrigin current = root;
  std::unordered_set<uint64_t> seen_hashes{current.key.hash};
  for (size_t depth = 0; depth < kChainDepth; ++depth) {
    const MoveList legal =
        current.history.Last().GetBoard().GenerateLegalMoves();
    Move chosen{};
    bool is_found = false;
    VisitOrigin next;
    for (const Move move : legal) {
      VisitOrigin candidate = current;
      candidate.history.Append(move);
      candidate.key = MakeNodeKey(candidate.history, 7);
      if (candidate.history.Last().GetRepetitions() > 0) continue;
      if (seen_hashes.contains(candidate.key.hash)) continue;
      if (DetectTerminal(candidate.history.Last(), /*is_root=*/false)
              .terminal != TerminalKind::kNonTerminal) {
        continue;
      }
      chosen = move;
      is_found = true;
      next = std::move(candidate);
      break;
    }
    ASSERT_TRUE(is_found);
    ASSERT_TRUE(
        SeedNode(*engine, current.key, {.moves = {chosen}, .priors = {1.0f}}));
    seen_hashes.insert(next.key.hash);
    current = std::move(next);
  }

  auto settings = TestSettings();
  settings.eval_threads = 1;
  settings.minibatch_size = 4;
  SearchSession session(engine.get(), &backend, &responder, settings,
                        TimeManager::MoveBudget{}, root,
                        GoParams{.nodes = 4, .infinite = true},
                        std::chrono::steady_clock::now());
  session.Start();
  session.Wait();

  ExpectIdleFinalOutput(responder, 5);
  EXPECT_TRUE(engine->GetNodeSummary(current.key).materialized);
  EXPECT_GE(CommentMetric(responder.thinking.back(), "bak_steps"), kChainDepth);
  EXPECT_EQ(CommentMetric(responder.thinking.back(), "created"), 4u);
  ExpectNoLeakedReservations(*engine);
}

TEST(Lc5SearchTest, Lc5EngineAdaptiveTimeManagementMultiMoveAndSmartPruning) {
  // Backend with a dominant first-move prior so adaptive smart pruning stops
  // move 2 cleanly well before the hard time cap.
  class SkewedPriorBackend final : public Backend {
   public:
    BackendAttributes GetAttributes() const override {
      return {.has_mlh = true,
              .has_wdl = true,
              .runs_on_cpu = true,
              .suggested_num_search_threads = 1,
              .recommended_batch_size = 8,
              .maximum_batch_size = 8};
    }
    std::unique_ptr<BackendComputation> CreateComputation() override {
      return std::make_unique<Computation>();
    }

   private:
    class Computation final : public BackendComputation {
     public:
      size_t UsedBatchSize() const override { return pending_.size(); }
      AddInputResult AddInput(const EvalPosition& /*pos*/,
                              EvalResultPtr result) override {
        pending_.push_back(result);
        return ENQUEUED_FOR_EVAL;
      }
      void ComputeBlocking() override {
        for (const EvalResultPtr& result : pending_) {
          *result.q = 0.0f;
          *result.d = 0.5f;
          *result.m = 20.0f;
          if (!result.p.empty()) {
            const float rest =
                result.p.size() > 1
                    ? 0.001f / static_cast<float>(result.p.size() - 1)
                    : 0.0f;
            absl::c_fill(result.p, rest);
            result.p[0] = result.p.size() > 1 ? 0.999f : 1.0f;
          }
        }
      }

     private:
      std::vector<EvalResultPtr> pending_;
    };
  };

  OptionsParser parser;
  Settings::Populate(&parser);
  PopulatePolicyOptions(&parser);
  parser.SetUciOption("EvalThreads", "1");
  parser.SetUciOption("MinibatchSize", "8");
  parser.SetUciOption("MoveOverheadMs", "0");
  parser.SetUciOption("SmartPruningFactor", "4.0");

  SkewedPriorBackend backend;
  RecordingResponder responder;
  Lc5Engine engine(&responder, &parser.GetOptionsDict());
  engine.SetBackend(&backend);

  // Move 1: timed game first move capped by nodes so TimeManager::Finish()
  // commits cross-move state (clearing the first-move flag).
  GameState state{.startpos = Position::FromFen(ChessBoard::kStartposFen),
                  .moves = {}};
  engine.SetPosition(state);
  engine.StartClock();
  engine.StartSearch(GoParams{.wtime = 5'000, .btime = 5'000, .nodes = 300});
  engine.WaitSearch();
  ASSERT_EQ(responder.bestmoves.size(), 1u);

  // Move 2: adaptive TimeManager mode with no node cap; verify the search
  // stops well below the 1750 ms hard cap (via smart pruning / adaptive
  // target).
  const Move move1 = responder.bestmoves[0].bestmove;
  Move reply = Move::White({kFileE, kRank7}, {kFileE, kRank5});
  reply.Flip();
  state.moves = {move1, reply};
  engine.SetPosition(state);
  const auto move2_start = std::chrono::steady_clock::now();
  engine.StartClock();
  engine.StartSearch(GoParams{.wtime = 5'000, .btime = 5'000, .movestogo = 10});
  engine.WaitSearch();
  const auto move2_elapsed = std::chrono::steady_clock::now() - move2_start;

  ASSERT_EQ(responder.bestmoves.size(), 2u);
  EXPECT_LT(move2_elapsed, std::chrono::milliseconds(1500));
  ASSERT_FALSE(responder.thinking.empty());
  const auto& final = responder.thinking.back();
  EXPECT_GT(final.nodes, 256);
  EXPECT_GT(CommentMetric(final, "completed_batches"), 0u);
  EXPECT_TRUE(final.comment.ends_with(" final"));
}

TEST(Lc5SearchTest, Lc5EngineSetBackendClearsGraphEvenForSamePointer) {
  OptionsParser parser;
  Settings::Populate(&parser);
  PopulatePolicyOptions(&parser);
  parser.SetUciOption("EvalThreads", "1");

  ControlledBackend backend;
  RecordingResponder responder;
  Lc5Engine engine(&responder, &parser.GetOptionsDict());
  engine.SetBackend(&backend);

  const GameState state{.startpos = Position::FromFen(ChessBoard::kStartposFen),
                        .moves = {}};
  engine.SetPosition(state);
  engine.StartSearch(GoParams{.nodes = 20});
  engine.WaitSearch();
  EXPECT_EQ(responder.thinking.back().nodes, 20);
  ASSERT_GE(CommentMetric(responder.thinking.back(), "graph"), 20u);

  // Re-searching without re-setting backend reuses the existing graph.
  engine.SetPosition(state);
  engine.StartSearch(GoParams{.nodes = 1});
  engine.WaitSearch();
  EXPECT_EQ(responder.thinking.back().nodes, 21);

  // Calling SetBackend with the exact same pointer must drop the graph.
  engine.SetBackend(&backend);
  engine.SetPosition(state);
  engine.StartSearch(GoParams{.nodes = 5});
  engine.WaitSearch();
  const auto& after_reset = responder.thinking.back();
  EXPECT_EQ(after_reset.nodes, 5);
  EXPECT_EQ(CommentMetric(after_reset, "graph"), 5u);
  EXPECT_EQ(CommentMetric(after_reset, "created"), 5u);
}

TEST(Lc5SearchTest, Lc5EngineStartSearchRejectsUnsupportedGoParams) {
  OptionsParser parser;
  Settings::Populate(&parser);
  PopulatePolicyOptions(&parser);

  ControlledBackend backend;
  RecordingResponder responder;
  Lc5Engine engine(&responder, &parser.GetOptionsDict());
  engine.SetBackend(&backend);
  engine.SetPosition(GameState{
      .startpos = Position::FromFen(ChessBoard::kStartposFen), .moves = {}});

  EXPECT_THROW(engine.StartSearch(GoParams{.depth = 5}), Exception);
  EXPECT_THROW(engine.StartSearch(GoParams{.mate = 3}), Exception);
  EXPECT_THROW(engine.StartSearch(GoParams{.searchmoves = {"e2e4"}}),
               Exception);
}

TEST(Lc5SearchTest, CollisionScalingMatchesDagClassicCurve) {
  Settings::CollisionScaling scaling{};
  EXPECT_EQ(scaling.MaxVisitsFor(0), 1);
  EXPECT_EQ(scaling.MaxVisitsFor(28), 1);
  EXPECT_EQ(scaling.MaxVisitsFor(145'000), 80'000);
  EXPECT_EQ(scaling.MaxVisitsFor(500'000), 80'000);
  EXPECT_EQ(scaling.MaxVisitsFor(std::numeric_limits<uint64_t>::max()), 80'000);
  // At N=50,000, ((50000 - 28) / (145000 - 28))^1.25 * 79999 + 1 ~= 21107.
  const int at_50k = scaling.MaxVisitsFor(50'000);
  EXPECT_GT(at_50k, 20'000);
  EXPECT_LT(at_50k, 22'500);

  // scaling_end <= 0 disables scaling and returns capped max_visits.
  Settings::CollisionScaling disabled = scaling;
  disabled.scaling_end = 0;
  EXPECT_EQ(disabled.MaxVisitsFor(0), 80'000);
  EXPECT_EQ(disabled.MaxVisitsFor(1), 80'000);
  disabled.scaling_end = -10;
  EXPECT_EQ(disabled.MaxVisitsFor(0), 80'000);

  // Non-positive max_visits still clamps to >= 1 across all branches.
  Settings::CollisionScaling zero_max{};
  zero_max.max_visits = 0;
  EXPECT_EQ(zero_max.MaxVisitsFor(50'000), 1);
  EXPECT_EQ(zero_max.MaxVisitsFor(200'000), 1);
  zero_max.max_visits = -5;
  zero_max.scaling_end = 0;
  EXPECT_EQ(zero_max.MaxVisitsFor(0), 1);

  // Degenerate scaling_start >= scaling_end never divides by non-positive span.
  Settings::CollisionScaling inverted{
      .max_visits = 100, .scaling_start = 50, .scaling_end = 50};
  EXPECT_EQ(inverted.MaxVisitsFor(49), 1);
  EXPECT_EQ(inverted.MaxVisitsFor(50), 100);
  inverted.scaling_start = 100;
  EXPECT_EQ(inverted.MaxVisitsFor(49), 1);
  EXPECT_EQ(inverted.MaxVisitsFor(50), 100);

  // Negative scaling_start clamps start to 0 cleanly.
  Settings::CollisionScaling negative_start{.max_visits = 101,
                                            .scaling_start = -10,
                                            .scaling_end = 100,
                                            .scaling_power = 1.0f};
  EXPECT_EQ(negative_start.MaxVisitsFor(0), 1);
  EXPECT_EQ(negative_start.MaxVisitsFor(50), 51);
}

TEST(Lc5SearchTest, MinibatchScalingCurveAndEdgeCases) {
  Settings::MinibatchScaling scaling{.min_size = 16, .ramp_visits = 2048};
  EXPECT_EQ(scaling.TargetSizeFor(170, 0), 16);
  EXPECT_EQ(scaling.TargetSizeFor(170, 2048), 170);
  EXPECT_EQ(scaling.TargetSizeFor(170, 100'000), 170);
  EXPECT_EQ(scaling.TargetSizeFor(170, std::numeric_limits<uint64_t>::max()),
            170);
  // Smooth monotonic ramp: at 512 visits (ratio = sqrt(0.25) = 0.5),
  // 16 + round((170 - 16) * 0.5) = 93.
  EXPECT_EQ(scaling.TargetSizeFor(170, 512), 93);
  EXPECT_LT(scaling.TargetSizeFor(170, 100), scaling.TargetSizeFor(170, 512));
  EXPECT_LT(scaling.TargetSizeFor(170, 512), scaling.TargetSizeFor(170, 1500));

  // ramp_visits <= 0 disables scaling and returns full max_batch_size.
  Settings::MinibatchScaling disabled{.min_size = 16, .ramp_visits = 0};
  EXPECT_EQ(disabled.TargetSizeFor(170, 0), 170);
  EXPECT_EQ(disabled.TargetSizeFor(170, 1), 170);
  disabled.ramp_visits = -10;
  EXPECT_EQ(disabled.TargetSizeFor(170, 0), 170);

  // Edge cases: min_size > max_batch_size, non-positive min/max clamp cleanly.
  EXPECT_EQ(scaling.TargetSizeFor(8, 0), 8);
  EXPECT_EQ(scaling.TargetSizeFor(8, 100), 8);
  Settings::MinibatchScaling non_positive_min{.min_size = 0,
                                              .ramp_visits = 100};
  EXPECT_EQ(non_positive_min.TargetSizeFor(32, 0), 1);
  EXPECT_EQ(non_positive_min.TargetSizeFor(0, 0), 1);

  // UCI options parse and resolve cleanly.
  OptionsParser parser;
  Settings::Populate(&parser);
  parser.SetUciOption("MinibatchSize", "128");
  parser.SetUciOption("MinibatchSizeMin", "24");
  parser.SetUciOption("MinibatchRampVisits", "1024");
  parser.SetUciOption("IdlingMinimumWork", "12");
  Settings parsed(parser.GetOptionsDict());
  const Settings::Resolved resolved =
      parsed.Resolve({.has_mlh = true,
                      .has_wdl = true,
                      .runs_on_cpu = false,
                      .suggested_num_search_threads = 1,
                      .recommended_batch_size = 170,
                      .maximum_batch_size = 256});
  EXPECT_EQ(resolved.minibatch_size, 128);
  EXPECT_EQ(resolved.minibatch_scaling.min_size, 24);
  EXPECT_EQ(resolved.minibatch_scaling.ramp_visits, 1024);
  EXPECT_EQ(resolved.idling_minimum_work, 12);
}

TEST(Lc5SearchTest, AdaptiveMinibatchRampsFromColdStartAndDisablesCleanly) {
  constexpr std::string_view kWideFen =
      "kr6/pp6/3Q4/1Q2Q2Q/8/2Q2Q2/1Q4Q1/3RK3 w - - 0 1";
  constexpr int kMaxBatch = 32;
  constexpr int64_t kNodes = 200;
  const auto root = Origin(kWideFen);

  // Enabled adaptive ramp: starts small at cold start and grows to kMaxBatch.
  {
    auto engine = MakeTestEngine();
    ControlledBackend backend(ControlledBackend::Cache::kNone, false,
                              kMaxBatch);
    RecordingResponder responder;
    auto settings = TestSettings();
    settings.eval_threads = 1;
    settings.minibatch_size = kMaxBatch;
    settings.minibatch_scaling = {.min_size = 4, .ramp_visits = 64};
    settings.collision_scaling.scaling_end = 0;

    SearchSession session(
        engine.get(), &backend, &responder, settings, TimeManager::MoveBudget{},
        root, GoParams{.nodes = kNodes}, std::chrono::steady_clock::now());
    session.Start();
    session.Wait();

    ExpectIdleFinalOutput(responder, kNodes);
    ASSERT_GE(backend.batch_sizes.size(), 4u);
    // Batch 0 materializes the fresh root (1 leaf).
    EXPECT_EQ(backend.batch_sizes[0], 1u);
    // Batch 1 starts near min_size, well below kMaxBatch.
    EXPECT_EQ(backend.batch_sizes[1],
              static_cast<size_t>(
                  settings.minibatch_scaling.TargetSizeFor(kMaxBatch, 1)));
    EXPECT_LT(backend.batch_sizes[1], static_cast<size_t>(kMaxBatch));
    // Once root_visits >= 64, batches reach full kMaxBatch.
    EXPECT_EQ(*absl::c_max_element(backend.batch_sizes),
              static_cast<size_t>(kMaxBatch));
    // Monotonic non-decreasing up to the penultimate batch (the final batch may
    // be capped by remaining visit budget).
    for (size_t i = 1; i + 1 < backend.batch_sizes.size(); ++i) {
      EXPECT_GE(backend.batch_sizes[i], backend.batch_sizes[i - 1]);
    }
    ExpectNoLeakedReservations(*engine);
  }

  // Disabled adaptive ramp (ramp_visits = 0): matches fixed minibatch_size.
  {
    auto engine = MakeTestEngine();
    ControlledBackend backend(ControlledBackend::Cache::kNone, false,
                              kMaxBatch);
    RecordingResponder responder;
    auto settings = TestSettings();
    settings.eval_threads = 1;
    settings.minibatch_size = kMaxBatch;
    settings.minibatch_scaling = {.min_size = 4, .ramp_visits = 0};
    settings.collision_scaling.scaling_end = 0;

    SearchSession session(
        engine.get(), &backend, &responder, settings, TimeManager::MoveBudget{},
        root, GoParams{.nodes = kNodes}, std::chrono::steady_clock::now());
    session.Start();
    session.Wait();

    ExpectIdleFinalOutput(responder, kNodes);
    ASSERT_GE(backend.batch_sizes.size(), 3u);
    EXPECT_EQ(backend.batch_sizes[0], 1u);
    EXPECT_EQ(backend.batch_sizes[1], static_cast<size_t>(kMaxBatch));
    ExpectNoLeakedReservations(*engine);
  }
}

TEST(Lc5SearchTest, IdlingMinimumWorkPreventsPrematureOneLeafFlush) {
  // Position where White has > 16 legal moves and Ra1-a8+ forces Black's only
  // reply (Kh8-h7). After a 1-node warm-up materializes Ra1-a8+ with q = 0
  // (= FPU), DFS round 1 sends all visits down Ra1-a8+, queuing 1 leaf (Kh8-h7)
  // and colliding with a finite upsize limit (~14), leaving ample collision
  // budget for round 2. With eval_threads = 2 and evaluators idle,
  // idling_minimum_work = 0 flushes after round 1 (1 leaf), while
  // idling_minimum_work = 4 continues into round 2 and gathers >= 4 leaves.
  const auto root = Origin("7k/6p1/8/5K2/8/8/8/R7 w - - 0 1");
  const Move check_move =
      Move::White(Square(kFileA, kRank1), Square(kFileA, kRank8));
  const auto legal = root.history.Last().GetBoard().GenerateLegalMoves();
  ASSERT_GE(legal.size(), 16u);
  std::vector<Move> moves{check_move};
  for (const Move move : legal) {
    if (move == check_move) continue;
    moves.push_back(move);
    if (moves.size() == 16u) break;
  }
  ASSERT_EQ(moves.size(), 16u);
  std::vector<float> skewed_priors(16, 0.40f / 15.0f);
  skewed_priors[0] = 0.60f;

  for (const int idling_minimum_work : {0, 4}) {
    SCOPED_TRACE(idling_minimum_work);
    auto engine = MakeTestEngine();
    ASSERT_TRUE(SeedNode(*engine, root.key,
                         {.moves = moves, .priors = skewed_priors}));
    // Warm up 1 visit so move 0 (Ra1-a8+) is materialized with q = 0 (= FPU)
    // and its single legal reply (Kh8-h7).
    {
      ControlledBackend warmup_backend;
      warmup_backend.q = 0.0f;
      RecordingResponder warmup_responder;
      SearchSession warmup(engine.get(), &warmup_backend, &warmup_responder,
                           TestSettings(), TimeManager::MoveBudget{}, root,
                           GoParams{.nodes = 1},
                           std::chrono::steady_clock::now());
      warmup.Start();
      warmup.Wait();
    }

    ControlledBackend backend(ControlledBackend::Cache::kNone, /*blocked=*/true,
                              /*maximum_batch_size=*/16);
    RecordingResponder responder;
    auto settings = TestSettings();
    settings.eval_threads = 2;
    settings.minibatch_size = 16;
    settings.idling_minimum_work = idling_minimum_work;
    settings.collision_scaling = {.max_visits = 100'000, .scaling_end = 0};

    SearchSession session(engine.get(), &backend, &responder, settings,
                          TimeManager::MoveBudget{}, root, GoParams{.nodes = 16},
                          std::chrono::steady_clock::now());
    session.Start();
    const bool computing = backend.WaitForCompute(1);
    session.Stop();
    backend.Release();
    session.Wait();

    ASSERT_TRUE(computing);
    ASSERT_FALSE(backend.batch_sizes.empty());
    if (idling_minimum_work == 0) {
      EXPECT_EQ(backend.batch_sizes.front(), 1u);
    } else {
      EXPECT_GE(backend.batch_sizes.front(),
                static_cast<size_t>(idling_minimum_work));
    }
    ExpectNoLeakedReservations(*engine);
  }
}

TEST(Lc5SearchTest, IdlingMinimumWorkExitsCleanlyOnSmallBudgetSingleMoveMate) {
  auto make_guarded_settings = [] {
    auto settings = TestSettings();
    settings.eval_threads = 2;
    settings.minibatch_size = 16;
    settings.idling_minimum_work = 16;
    return settings;
  };

  // 1. Small node budgets smaller than idling_minimum_work.
  for (const int64_t nodes : {1, 3}) {
    SCOPED_TRACE(nodes);
    auto engine = MakeTestEngine();
    ControlledBackend backend(ControlledBackend::Cache::kNone, false, 16);
    RecordingResponder responder;
    const auto root = Origin();
    SearchSession session(engine.get(), &backend, &responder,
                          make_guarded_settings(), TimeManager::MoveBudget{},
                          root, GoParams{.nodes = nodes},
                          std::chrono::steady_clock::now());
    session.Start();
    session.Wait();
    ExpectIdleFinalOutput(responder, static_cast<uint64_t>(nodes));
    ExpectLegalBestmove(responder, root);
    ExpectNoLeakedReservations(*engine);
  }

  // 2. Single legal move position (only Kg8 is legal for Black).
  {
    auto engine = MakeTestEngine();
    ControlledBackend backend(ControlledBackend::Cache::kNone, false, 16);
    RecordingResponder responder;
    const auto root = Origin("7k/8/6K1/8/8/8/8/R7 b - - 0 1");
    ASSERT_EQ(root.history.Last().GetBoard().GenerateLegalMoves().size(), 1u);
    SearchSession session(engine.get(), &backend, &responder,
                          make_guarded_settings(), TimeManager::MoveBudget{},
                          root, GoParams{.nodes = 64},
                          std::chrono::steady_clock::now());
    session.Start();
    session.Wait();
    ExpectFinalOutput(responder, 64);
    ExpectLegalBestmove(responder, root);
    ExpectNoLeakedReservations(*engine);
  }

  // 3. Forced mate in 1 with StickyEndgames enabled.
  {
    auto engine = MakeTestEngine("puct", /*sticky_endgames=*/true);
    ControlledBackend backend(ControlledBackend::Cache::kNone, false, 16);
    RecordingResponder responder;
    const auto root = Origin("6k1/5ppp/8/8/8/8/5PPP/3R2K1 w - - 0 1");
    const Move mate =
        Move::White(Square(kFileD, kRank1), Square(kFileD, kRank8));
    SearchSession session(engine.get(), &backend, &responder,
                          make_guarded_settings(), TimeManager::MoveBudget{},
                          root, GoParams{.nodes = 100'000},
                          std::chrono::steady_clock::now());
    session.Start();
    session.Wait();
    ExpectFinalOutput(responder, 100'000);
    EXPECT_EQ(responder.bestmoves[0].bestmove, mate);
    EXPECT_EQ(responder.thinking.back().mate, 1);
    ExpectNoLeakedReservations(*engine);
  }
}

}  // namespace
}  // namespace lczero::lc5

int main(int argc, char** argv) {
  lczero::InitializeMagicBitboards();
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}

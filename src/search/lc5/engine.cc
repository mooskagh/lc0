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

#include "search/lc5/engine.h"

#include <cstdint>
#include <string>
#include <utility>

#include "chess/uciloop.h"
#include "search/lc5/policies/registry.h"
#include "search/lc5/settings.h"
#include "search/register.h"
#include "utils/exception.h"

namespace lczero::lc5 {

// Member destruction order stops session_, then joins eviction_worker_, then
// destroys algorithm_.
Lc5Engine::~Lc5Engine() = default;

void Lc5Engine::StopSessionAndEviction() {
  session_.reset();
  eviction_worker_.Pause();
}

void Lc5Engine::ClearGraph() {
  session_.reset();
  eviction_worker_.Reset();
  if (algorithm_) algorithm_->Clear();
}

void Lc5Engine::SetBackend(Backend* backend) {
  ClearGraph();
  backend_ = backend;
}

void Lc5Engine::SetPosition(const GameState& state) {
  StopSessionAndEviction();
  // The graph and time manager state survive position changes within the same
  // game.
  if (game_start_ != state.startpos) NewGame();
  game_start_ = state.startpos;
  root_history_.emplace();
  root_history_->Reset(state.startpos);
  for (Move move : state.moves) root_history_->Append(move);
}

void Lc5Engine::NewGame() {
  ClearGraph();
  game_start_.reset();
  root_history_.reset();
  time_manager_.Reset();
}

void Lc5Engine::StartClock() {
  clock_start_ = std::chrono::steady_clock::now();
}

void Lc5Engine::StartSearch(const GoParams& params) {
  const auto clock_start = std::exchange(clock_start_, std::nullopt);
  StopSessionAndEviction();
  if (!backend_) throw Exception("Lc5 requires a backend");
  if (!root_history_) throw Exception("Lc5 position was not set");
  if (params.depth || params.mate || !params.searchmoves.empty()) {
    throw Exception("Lc5 has no go depth/mate/searchmoves");
  }

  // A different policy keeps different statistics, so it starts a new graph.
  const std::string policy = PolicyName(*options_);
  if (!algorithm_ || algorithm_policy_ != policy) {
    eviction_worker_.Reset();
    algorithm_ = MakeSearchAlgorithm(policy);
    algorithm_policy_ = policy;
  }
  algorithm_->Configure(*options_, backend_->GetAttributes());
  const Settings settings(*options_);
  const Settings::Resolved resolved =
      settings.Resolve(backend_->GetAttributes());
  VisitOrigin root{
      .key = MakeNodeKey(*root_history_, settings.history_key_length(),
                         settings.rule50_key_threshold()),
      .history = *root_history_};
  const uint64_t root_fp =
      MakeReachabilityFingerprint(root.history.Last().GetBoard());
  const auto start = clock_start.value_or(std::chrono::steady_clock::now());
  auto time_budget = time_manager_.StartMove(
      {.move_overhead_ms = settings.move_overhead_ms(),
       .smart_pruning_factor = settings.smart_pruning_factor(),
       .is_vigilance_enabled = settings.is_tm_vigilance_enabled(),
       .minimax_alarm_weight = settings.tm_minimax_alarm_weight(),
       .falling_eval_weight = settings.tm_falling_eval_weight(),
       .dead_draw_discount = settings.tm_dead_draw_discount(),
       .decisive_win_q = settings.tm_decisive_win_q()},
      params, root.history.Last().IsBlackToMove(),
      root.history.Last().GetGamePly(), start);
  const NodeKey root_key = root.key;
  session_ = std::make_unique<SearchSession>(
      algorithm_.get(), backend_, uci_responder_, resolved,
      std::move(time_budget), std::move(root), params, start);
  eviction_worker_.SetTarget(
      {.algorithm = algorithm_.get(), .keep = root_key, .root_fp = root_fp});
  session_->Start();
}

void Lc5Engine::StopSearch() {
  if (session_) session_->Stop();
}

void Lc5Engine::AbortSearch() {
  if (session_) session_->Abort();
}

void Lc5Engine::WaitSearch() {
  if (session_) session_->Wait();
}

namespace {
class Lc5Factory final : public SearchFactory {
 public:
  std::string_view GetName() const override { return "lc5"; }
  void PopulateParams(OptionsParser* options) const override {
    Settings::Populate(options);
    PopulatePolicyOptions(options);
  }
  std::unique_ptr<SearchBase> CreateSearch(
      UciResponder* responder, const OptionsDict* options) const override {
    return std::make_unique<Lc5Engine>(responder, options);
  }
};

REGISTER_SEARCH(Lc5Factory)
}  // namespace

}  // namespace lczero::lc5

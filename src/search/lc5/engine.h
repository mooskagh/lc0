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

#pragma once

#include <chrono>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "chess/gamestate.h"
#include "search/lc5/eviction_worker.h"
#include "search/lc5/search_algorithm.h"
#include "search/lc5/session/search_session.h"
#include "search/lc5/time_manager.h"
#include "search/search.h"

namespace lczero::lc5 {

class Lc5Engine final : public SearchBase {
 public:
  Lc5Engine(UciResponder* responder, const OptionsDict* options)
      : SearchBase(responder), options_(options) {}
  ~Lc5Engine() override;

  void SetBackend(Backend* backend) override;
  void SetPosition(const GameState& state) override;
  void StartSearch(const GoParams& params) override;
  void StartClock() override;
  void StopSearch() override;
  void AbortSearch() override;
  void WaitSearch() override;
  void NewGame() override;

 private:
  struct LastSearchState {
    Position startpos;
    std::vector<Move> moves;
    int history_key_length = 0;
    uint64_t total_root_visits_count = 0;
  };

  void StopSessionAndEviction();
  // Drops the graph.
  void ClearGraph();
  std::optional<uint64_t> ComputeReusedRootVisitsCap(
      int history_key_length) const;

  // The UCI options.
  const OptionsDict* options_;
  // Owns the graph, kept for the whole game; recreated when Lc5Policy changes.
  std::unique_ptr<SearchAlgorithm> algorithm_;
  std::string algorithm_policy_;
  // Persistent background unreachable-node sweeper; destroyed before
  // algorithm_.
  EvictionWorker eviction_worker_;
  // Game-scoped time manager; kept across moves and reset on NewGame.
  TimeManager time_manager_;
  // The current search, or the last one until the next position/newgame/go.
  std::unique_ptr<SearchSession> session_;
  // The start position the graph belongs to.
  std::optional<Position> game_start_;
  // The history up to the root of the next search.
  std::optional<PositionHistory> root_history_;
  std::vector<Move> root_moves_;
  // Previous search's root and accounted visit total for played-edge reuse.
  std::optional<LastSearchState> last_search_;
  // When the clock for the next search started, if StartClock was called.
  std::optional<std::chrono::steady_clock::time_point> clock_start_;
};

}  // namespace lczero::lc5

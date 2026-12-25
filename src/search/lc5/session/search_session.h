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

#include <absl/container/flat_hash_set.h>

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <thread>
#include <vector>

#include "chess/callbacks.h"
#include "chess/uciloop.h"
#include "neural/backend.h"
#include "search/lc5/batch_gather.h"
#include "search/lc5/eviction_worker.h"
#include "search/lc5/metrics.h"
#include "search/lc5/search_algorithm.h"
#include "search/lc5/session/eval_worker_pool.h"
#include "search/lc5/session/messages.h"
#include "search/lc5/session/work_queue.h"
#include "search/lc5/settings.h"
#include "search/lc5/store/node_store.h"
#include "search/lc5/time_manager.h"

namespace lczero::lc5 {

// One `go` command's search: runs a bundled BatchGatherer thread feeding
// whole GatheredBatches into EvalWorkerPool (and optional StoreWorkers), while
// a controller thread tracks limits, time management, and UCI output.
class SearchSession {
 public:
  SearchSession(SearchAlgorithm* algorithm, Backend* backend,
                UciResponder* responder, Settings::Resolved settings,
                TimeManager::MoveBudget time_budget, VisitOrigin root,
                GoParams go_params,
                std::chrono::steady_clock::time_point start_time,
                NodeStore* store);
  ~SearchSession();

  void Start();  // Spawns the threads and returns; later calls do nothing.
  void Stop();   // Non-blocking: output bestmove, then drain.
  void Abort();  // Non-blocking: drain with no bestmove, unless already sent.
  void Wait();   // Blocks until drained and all threads are joined.

 private:
  static constexpr uint64_t kUnlimitedPlayouts =
      std::numeric_limits<uint64_t>::max();

  // Thread bodies; each runs until its thread exits. Start() spawns them.
  void RunControllerWorkerBlocking();
  void RunGathererLoopBlocking();
  void RunStoreWorkerBlocking();

  // Gatherer helpers (gatherer thread only).
  void DrainCompletedBatches(bool is_blocking);
  void FinishCompletedBatch(std::unique_ptr<GatheredBatch> batch);
  void CancelBatchLeaves(GatheredBatch& batch);
  void RecordCompletedVisits(uint64_t delta_count);
  void MaybeRequestEviction();

  // Stop / budget transitions.
  bool IsStopping() const {
    return is_stopping_.load(std::memory_order_acquire);
  }
  void RequestStop();
  void CapNodeLimit(uint64_t cap);

  // Controller helpers.
  bool ShouldStop(std::chrono::steady_clock::time_point now,
                  std::optional<uint64_t> remaining_visits) const;
  void MaybeOutputInfo(std::chrono::steady_clock::time_point now,
                       std::chrono::steady_clock::time_point& next_info);
  std::chrono::steady_clock::time_point NextWakeup(
      std::chrono::steady_clock::time_point now,
      std::chrono::steady_clock::time_point next_info) const;
  void RespondBestMove();
  bool IsFullyDrained() const;
  ThinkingInfo BuildThinkingInfo(bool is_final) const;

  // Configuration, fixed for the session (constructor only).
  SearchAlgorithm* const algorithm_;
  NodeStore* const store_;
  Backend* const backend_;
  UciResponder* const responder_;
  const Settings::Resolved settings_;
  const VisitOrigin root_;
  const std::chrono::steady_clock::time_point start_time_;
  TimeManager::MoveBudget time_budget_;
  const bool may_stop_early_;

  // Lifecycle, limits, and controller wakeups.
  std::atomic<bool> is_started_{false};
  std::atomic<bool> is_stopping_{false};
  std::atomic<bool> is_stop_requested_{false};
  std::atomic<bool> is_aborted_{false};
  std::atomic<bool> is_gatherer_drained_{false};
  std::atomic<uint64_t> node_limit_{0};
  std::atomic<uint64_t> estimated_remaining_playouts_{kUnlimitedPlayouts};
  ControllerSignal controller_signal_;
  std::optional<std::chrono::steady_clock::time_point> first_visit_time_;
  int last_depth_ = 0;
  int last_seldepth_ = 0;
  Move last_best_move_{};

  // Counters and gatherer state.
  const uint64_t root_visits_at_start_;
  Metrics metrics_;
  std::atomic<size_t> leaves_in_flight_count_{0};

  // Gatherer-thread-owned state (zero locking required).
  PositionHistory scratch_history_;
  absl::flat_hash_set<NodeKey> in_flight_keys_;
  size_t batches_in_flight_count_ = 0;
  uint64_t visits_completed_local_ = 0;
  std::vector<std::unique_ptr<GatheredBatch>> drained_batches_scratch_;

  // Queues, workers, and threads.
  BatchCompletionQueue completed_batches_;
  WorkQueue<std::unique_ptr<GatheredBatch>> store_batches_;
  EvalWorkerPool eval_workers_;
  EvictionWorker eviction_worker_;
  std::vector<std::thread> store_threads_;
  std::thread gatherer_thread_;
  std::thread controller_thread_;
};

}  // namespace lczero::lc5

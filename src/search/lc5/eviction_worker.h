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

#include <absl/synchronization/mutex.h>

#include <atomic>
#include <cstddef>
#include <thread>

#include "search/lc5/graph/key.h"
#include "search/lc5/metrics.h"
#include "search/lc5/search_algorithm.h"
#include "search/lc5/store/node_store.h"

namespace lczero::lc5 {

// Background worker that evicts nodes for one search lifecycle: enforces
// `max_graph_size` while the search is active, then runs idle size and
// stale-node cleanup after SetSearchInactive().
class EvictionWorker {
 public:
  struct Target {
    SearchAlgorithm* algorithm = nullptr;
    NodeStore* store = nullptr;  // Optional; evicted nodes are dropped if null.
    NodeKey keep{};              // Root key protected from eviction.
    size_t max_graph_size = 0;   // Max nodes kept in the graph; 0 disables.
    float min_recall = 1.0f;     // Idle live-node recall floor (<1 enables).
    Metrics* metrics = nullptr;  // Optional; only updated while search active.
  };

  explicit EvictionWorker(Target target);
  ~EvictionWorker();

  EvictionWorker(const EvictionWorker&) = delete;
  EvictionWorker& operator=(const EvictionWorker&) = delete;

  // Starts background eviction (no-op if no limit is configured).
  void Start();
  // Transitions from active-search eviction to idle cleanup. Once this returns,
  // `metrics` will no longer be accessed.
  void SetSearchInactive();
  // Wakes the worker to recheck the graph size. Safe and cheap to call from
  // search threads whenever the graph may exceed `max_graph_size`.
  void Notify();

 private:
  void RunBlocking();
  void RunActiveLoop();
  void RunIdleEviction();

  const Target target_;

  absl::Mutex mutex_;
  bool is_search_active_ ABSL_GUARDED_BY(mutex_) = true;
  bool in_flight_ ABSL_GUARDED_BY(mutex_) = false;
  bool wake_pending_ ABSL_GUARDED_BY(mutex_) = false;
  bool shutdown_ ABSL_GUARDED_BY(mutex_) = false;

  std::atomic<bool> wake_armed_{false};
  std::thread thread_;
};

}  // namespace lczero::lc5

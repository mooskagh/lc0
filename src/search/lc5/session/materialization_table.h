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

#include <absl/container/flat_hash_map.h>
#include <absl/synchronization/mutex.h>

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

#include "search/lc5/graph/key.h"
#include "search/lc5/visit.h"

namespace lczero::lc5 {

// Tracks in-flight node materializations, at most one per NodeKey. Any visit
// worker may open or subscribe to a materialization; only its owner's worker
// closes it (after installing the node in the graph, or on cancel).
//
// `OpenOrSubscribe` runs `is_needed()` under `mutex_` (lock order:
// MaterializationTable -> one graph shard), preventing a race between
// `Close()` publishing a node and another worker opening a duplicate.
class MaterializationTable {
 public:
  struct Waiter {
    VisitId id;
    size_t worker;
  };

  struct Waiters {
    Waiter owner;                   // Visit that opened the materialization.
    std::vector<Waiter> waiters{};  // Later visits subscribed to it.
  };

  enum class OpenStatus : uint8_t {
    kNotNeeded,   // Not open and `is_needed()` returned false.
    kOpened,      // Opened a new materialization; caller is the owner.
    kSubscribed,  // Subscribed to an existing materialization as a waiter.
  };

  struct OpenResult {
    OpenStatus status;
    size_t waiters = 0;  // Waiter count (excluding owner) when kSubscribed.
  };

  // Subscribes to the open materialization for `key` (running `on_subscribe()`
  // under `mutex_` before any concurrent `Close` can observe the waiter), or
  // opens a new one if `is_needed()` returns true. Returns `kNotNeeded` if none
  // is open and `is_needed()` returns false (the node is already materialized).
  template <typename IsNeeded, typename OnSubscribe>
  OpenResult OpenOrSubscribe(NodeKey key, VisitId visit_id, size_t worker,
                             IsNeeded&& is_needed, OnSubscribe&& on_subscribe) {
    absl::MutexLock lock(mutex_);
    if (const auto it = open_.find(key); it != open_.end()) {
      it->second.waiters.push_back({.id = visit_id, .worker = worker});
      on_subscribe();
      return {.status = OpenStatus::kSubscribed,
              .waiters = it->second.waiters.size()};
    }
    if (!is_needed()) return {.status = OpenStatus::kNotNeeded};
    open_.emplace(key, Waiters{.owner = {.id = visit_id, .worker = worker}});
    return {.status = OpenStatus::kOpened};
  }

  template <typename IsNeeded>
  OpenResult OpenOrSubscribe(NodeKey key, VisitId visit_id, size_t worker,
                             IsNeeded&& is_needed) {
    return OpenOrSubscribe(key, visit_id, worker,
                           std::forward<IsNeeded>(is_needed), [] {});
  }

  // Closes `key`'s open materialization and returns its owner and waiters.
  // Callers installing a node in the graph must do so before calling `Close`.
  Waiters Close(NodeKey key) {
    absl::MutexLock lock(mutex_);
    const auto it = open_.find(key);
    assert(it != open_.end());
    Waiters entry = std::move(it->second);
    open_.erase(it);
    return entry;
  }

  // Removes and returns all subscribed collision waiters across currently open
  // materializations while keeping every materialization's owner open.
  std::vector<Waiter> DrainAllWaiters() {
    absl::MutexLock lock(mutex_);
    std::vector<Waiter> drained;
    for (auto& [key, entry] : open_) {
      drained.insert(drained.end(), entry.waiters.begin(), entry.waiters.end());
      entry.waiters.clear();
    }
    return drained;
  }

  bool empty() const {
    absl::MutexLock lock(mutex_);
    return open_.empty();
  }

 private:
  mutable absl::Mutex mutex_;
  absl::flat_hash_map<NodeKey, Waiters> open_ ABSL_GUARDED_BY(mutex_);
};

}  // namespace lczero::lc5

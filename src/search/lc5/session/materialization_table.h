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
#include <optional>
#include <vector>

#include "search/lc5/graph/key.h"
#include "search/lc5/visit.h"

namespace lczero::lc5 {

// Tracks in-flight node materializations, at most one per NodeKey. Any visit
// worker may open or join a materialization; only its owner's worker closes it.
//
// Callbacks run under `mutex_` to check or install the node in the graph (lock
// order: MaterializationTable -> one graph shard), preventing a lost wakeup
// between checking the graph and joining the table.
class MaterializationTable {
 public:
  struct Waiter {
    VisitId id;
    size_t worker;
  };

  struct Waiters {
    Waiter owner;                   // Visit that opened the materialization.
    std::vector<Waiter> waiters{};  // Later visits that joined it.
  };

  struct Joined {
    bool owner;          // True if this call opened the materialization.
    size_t waiters = 0;  // Waiter count (excluding owner) when !owner.
  };

  // Joins the open materialization for `key`, or opens a new one if
  // `can_open()` returns true. Returns nullopt if none is open and `can_open()`
  // returns false (the node is already materialized).
  template <typename CanOpen>
  std::optional<Joined> Join(NodeKey key, Waiter waiter, CanOpen&& can_open) {
    absl::MutexLock lock(mutex_);
    if (const auto it = open_.find(key); it != open_.end()) {
      it->second.waiters.push_back(waiter);
      return Joined{.owner = false, .waiters = it->second.waiters.size()};
    }
    if (!can_open()) return std::nullopt;
    open_.emplace(key, Waiters{.owner = waiter});
    return Joined{.owner = true};
  }

  // Runs `on_close()` under the table mutex. If it returns true, closes `key`'s
  // materialization and returns its owner and waiters; otherwise leaves it open
  // and returns nullopt.
  template <typename OnClose>
  std::optional<Waiters> Close(NodeKey key, OnClose&& on_close) {
    absl::MutexLock lock(mutex_);
    const auto it = open_.find(key);
    assert(it != open_.end());
    if (!on_close()) return std::nullopt;
    Waiters entry = std::move(it->second);
    open_.erase(it);
    return entry;
  }

  // Unconditionally closes `key`'s materialization and returns its waiters.
  Waiters Close(NodeKey key) {
    return *Close(key, [] { return true; });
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

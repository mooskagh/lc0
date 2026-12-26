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

#include "search/lc5/graph/key.h"
#include "search/lc5/visit.h"

namespace lczero::lc5 {

// Tracks in-flight node materializations, at most one owner per NodeKey. Any
// visit worker may attempt to open a materialization; only its owner's worker
// closes it (after installing the node in the graph, or on cancel). Later
// visits hitting an already-open NodeKey receive `kAlreadyOpen` and handle it
// as an ancestor collision rather than parking as waiters.
//
// `TryOpen` runs `is_needed()` under `mutex_` (lock order:
// MaterializationTable -> one graph shard), preventing a race between
// `Close()` publishing a node and another worker opening a duplicate.
class MaterializationTable {
 public:
  struct Owner {
    VisitId id;
    size_t worker;
  };

  enum class OpenStatus : uint8_t {
    kNotNeeded,    // Not open and `is_needed()` returned false.
    kOpened,       // Opened a new materialization; caller is the owner.
    kAlreadyOpen,  // Already open by another visit (collision).
  };

  // Opens a new materialization for `key` if not already open and `is_needed()`
  // returns true. Returns `kAlreadyOpen` if a materialization for `key` is
  // currently in flight, or `kNotNeeded` if `is_needed()` returns false.
  template <typename IsNeeded>
  OpenStatus TryOpen(NodeKey key, VisitId visit_id, size_t worker,
                     IsNeeded&& is_needed) {
    absl::MutexLock lock(mutex_);
    if (open_.contains(key)) return OpenStatus::kAlreadyOpen;
    if (!is_needed()) return OpenStatus::kNotNeeded;
    open_.emplace(key, Owner{.id = visit_id, .worker = worker});
    return OpenStatus::kOpened;
  }

  // Closes `key`'s open materialization and returns its owner. Callers
  // installing a node in the graph must do so before calling `Close`.
  Owner Close(NodeKey key) {
    absl::MutexLock lock(mutex_);
    const auto it = open_.find(key);
    assert(it != open_.end());
    const Owner owner = it->second;
    open_.erase(it);
    return owner;
  }

  bool empty() const {
    absl::MutexLock lock(mutex_);
    return open_.empty();
  }

 private:
  mutable absl::Mutex mutex_;
  absl::flat_hash_map<NodeKey, Owner> open_ ABSL_GUARDED_BY(mutex_);
};

}  // namespace lczero::lc5

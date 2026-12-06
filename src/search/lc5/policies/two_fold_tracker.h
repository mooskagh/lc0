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

#include <absl/algorithm/container.h>
#include <absl/container/flat_hash_map.h>
#include <absl/hash/hash.h>
#include <absl/synchronization/mutex.h>
#include <absl/types/span.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#include "search/lc5/graph/key.h"
#include "search/lc5/graph/node_eval.h"
#include "search/lc5/graph/value.h"
#include "search/lc5/visit.h"

namespace lczero::lc5 {

// Tracks in-search two-fold repetition paths backed up into a GameGraph so
// their draw visits can be reverted once the search root advances past the
// cycle's first occurrence (or moves onto a different branch).
class TwoFoldTracker {
  static constexpr size_t kShardCount = 64;
  static_assert(kShardCount > 1 && std::has_single_bit(kShardCount));

 public:
  struct EdgeRevert {
    int ply = 0;
    NodeKey parent_key{};
    Move move{};
    NodeKey child_key{};
    uint32_t count = 0;
    VisitValue removed_mean{};
  };

  bool HasRecordedPaths() const {
    return recorded_path_count_.load(std::memory_order_relaxed) > 0;
  }

  void Clear() {
    for (auto& shard : shards_) {
      absl::MutexLock lock(shard.mutex);
      recorded_path_count_.fetch_sub(shard.paths.size(),
                                     std::memory_order_relaxed);
      shard.paths.clear();
    }
  }

  void RecordTwoFoldVisit(const Visit& visit, int origin_ply,
                          int first_occurrence_ply) {
    assert(!visit.path.empty());
    assert(origin_ply <= first_occurrence_ply);
    assert(static_cast<size_t>(first_occurrence_ply - origin_ply) <
           visit.path.size());
    const PathView view{.origin_ply = origin_ply,
                        .first_occurrence_ply = first_occurrence_ply,
                        .tip_node_key = visit.tip_node_key,
                        .path = visit.path};
    const size_t hash = PathHash{}(view);
    Shard& shard = shards_[ShardIndex(hash)];
    absl::MutexLock lock(shard.mutex);
    if (const auto it = shard.paths.find(view); it != shard.paths.end()) {
      ++it->second;
      return;
    }
    shard.paths.emplace(PathRecord{.origin_ply = origin_ply,
                                   .first_occurrence_ply = first_occurrence_ply,
                                   .tip_node_key = visit.tip_node_key,
                                   .path = visit.path},
                        1);
    recorded_path_count_.fetch_add(1, std::memory_order_relaxed);
  }

  // Removes all recorded two-fold paths that are no longer valid in-search
  // repetitions from `root`, returning aggregated per-edge reverts ordered from
  // deepest ply to shallowest ply.
  std::vector<EdgeRevert> TakeStaleEdgeReverts(const VisitOrigin& root) {
    if (!HasRecordedPaths()) return {};
    const bool has_history = root.history.GetLength() > 0;
    const int root_ply = has_history ? root.history.Last().GetGamePly() : 0;

    absl::flat_hash_map<EdgeKey, EdgeAccumulator> accumulated_edges;
    for (auto& shard : shards_) {
      absl::MutexLock lock(shard.mutex);
      if (shard.paths.empty()) continue;
      const size_t erased_in_shard =
          absl::erase_if(shard.paths, [&](const auto& entry) {
            const PathRecord& record = entry.first;
            const bool still_valid =
                has_history && record.origin_ply <= root_ply &&
                root_ply <= record.first_occurrence_ply &&
                record.path[static_cast<size_t>(root_ply - record.origin_ply)]
                        .key == root.key;
            if (still_valid) return false;
            const uint64_t count = entry.second;
            const size_t path_len = record.path.size();
            for (size_t i = 0; i < path_len; ++i) {
              const NodeKey child_key = i + 1 < path_len
                                            ? record.path[i + 1].key
                                            : record.tip_node_key;
              EdgeAccumulator& acc = accumulated_edges[EdgeKey{
                  .ply = record.origin_ply + static_cast<int>(i),
                  .parent_key = record.path[i].key,
                  .move = record.path[i].move,
                  .child_key = child_key}];
              acc.count += count;
              acc.m_sum += static_cast<double>(count) *
                           static_cast<double>(path_len - i);
            }
            return true;
          });
      if (erased_in_shard > 0) {
        recorded_path_count_.fetch_sub(erased_in_shard,
                                       std::memory_order_relaxed);
      }
    }

    if (accumulated_edges.empty()) return {};
    const VisitValue draw_leaf = TerminalValue(TerminalKind::kRepetition);
    std::vector<EdgeRevert> reverts;
    reverts.reserve(accumulated_edges.size());
    for (const auto& [edge_key, acc] : accumulated_edges) {
      const uint32_t clamped_count = static_cast<uint32_t>(
          std::min<uint64_t>(acc.count, std::numeric_limits<uint32_t>::max()));
      reverts.push_back({
          .ply = edge_key.ply,
          .parent_key = edge_key.parent_key,
          .move = edge_key.move,
          .child_key = edge_key.child_key,
          .count = clamped_count,
          .removed_mean = {.q = draw_leaf.q,
                           .d = draw_leaf.d,
                           .m =
                               draw_leaf.m +
                               static_cast<float>(
                                   acc.m_sum / static_cast<double>(acc.count))},
      });
    }
    absl::c_sort(reverts, [](const EdgeRevert& a, const EdgeRevert& b) {
      if (a.ply != b.ply) return a.ply > b.ply;
      if (a.parent_key != b.parent_key) return a.parent_key < b.parent_key;
      if (a.move.raw_data() != b.move.raw_data()) {
        return a.move.raw_data() < b.move.raw_data();
      }
      return a.child_key < b.child_key;
    });
    return reverts;
  }

 private:
  struct PathView {
    int origin_ply = 0;
    int first_occurrence_ply = 0;
    NodeKey tip_node_key{};
    absl::Span<const PathStep> path;
  };

  struct PathRecord {
    int origin_ply = 0;
    int first_occurrence_ply = 0;
    NodeKey tip_node_key{};
    std::vector<PathStep> path;

    PathView View() const {
      return {origin_ply, first_occurrence_ply, tip_node_key, path};
    }
  };

  struct PathHash {
    using is_transparent = void;
    size_t operator()(const PathView& view) const {
      return absl::HashOf(view.origin_ply, view.first_occurrence_ply,
                          view.tip_node_key, view.path);
    }
    size_t operator()(const PathRecord& record) const {
      return (*this)(record.View());
    }
  };

  struct PathEq {
    using is_transparent = void;
    bool operator()(const PathView& a, const PathView& b) const {
      return a.origin_ply == b.origin_ply &&
             a.first_occurrence_ply == b.first_occurrence_ply &&
             a.tip_node_key == b.tip_node_key && a.path == b.path;
    }
    bool operator()(const PathRecord& a, const PathRecord& b) const {
      return (*this)(a.View(), b.View());
    }
    bool operator()(const PathRecord& a, const PathView& b) const {
      return (*this)(a.View(), b);
    }
    bool operator()(const PathView& a, const PathRecord& b) const {
      return (*this)(a, b.View());
    }
  };

  struct EdgeKey {
    int ply = 0;
    NodeKey parent_key{};
    Move move{};
    NodeKey child_key{};
    bool operator==(const EdgeKey&) const = default;

    template <typename H>
    friend H AbslHashValue(H state, const EdgeKey& key) {
      return H::combine(std::move(state), key.ply, key.parent_key,
                        key.move.raw_data(), key.child_key);
    }
  };

  struct EdgeAccumulator {
    uint64_t count = 0;
    double m_sum = 0.0;
  };

  struct Shard {
    absl::Mutex mutex;
    absl::flat_hash_map<PathRecord, uint64_t, PathHash, PathEq> paths
        ABSL_GUARDED_BY(mutex);
  };

  static constexpr size_t ShardIndex(size_t hash) {
    return (hash * 11400714819323198485ull) >>
           (64 - std::countr_zero(kShardCount));
  }

  std::array<Shard, kShardCount> shards_;
  std::atomic<size_t> recorded_path_count_{0};
};

}  // namespace lczero::lc5

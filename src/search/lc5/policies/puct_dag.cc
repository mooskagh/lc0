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

#include <algorithm>
#include <cmath>
#include <optional>
#include <string_view>

#include "search/lc5/graph/graph.h"
#include "search/lc5/graph/value.h"
#include "search/lc5/policies/policy_algorithm.h"
#include "search/lc5/policies/puct.h"
#include "search/lc5/policies/registry.h"

namespace lczero::lc5 {
namespace {

// PUCT over a graph whose transpositions share their value: an edge caches its
// child's current value (from the last visit through it) instead of averaging
// the samples that went through it, and a node's value is the visit-weighted
// mean of its own samples and its edges' cached values. Every node sends its
// current value to its parent, so a parent sees everything its child learned,
// also through other parents.
//
// When an edge enters an already-evaluated or diverged transposed child,
// GetDivergentChildBackup refreshes the parent edge in place without an NN
// evaluation. Repetition draws are path-dependent, so they blend as a single
// incremental visit instead of retroactively replacing prior visits on a
// shared edge.
struct PuctDag : PuctPolicy<PuctDag> {
  static constexpr std::string_view kName = "puct-dag";

  // Returns the node's effective value for parent propagation: exact proven
  // outcome when proven under StickyEndgames, Q-clamped to bounds when
  // partially bounded under StickyEndgames, or raw running means otherwise.
  static VisitValue CurrentNodeValue(const ValueStats& stats,
                                     const Params& params) {
    if (params.sticky_endgames) {
      if (stats.bounds.Proven()) {
        return {.q = static_cast<float>(stats.bounds.lower),
                .d = stats.bounds.lower == 0 ? 1.0f : 0.0f,
                .m = static_cast<float>(stats.bounds.plies)};
      }
      return {.q = std::clamp<float>(stats.Q(), stats.bounds.lower,
                                     stats.bounds.upper),
              .d = stats.D(),
              .m = stats.M()};
    }
    return {.q = stats.Q(), .d = stats.D(), .m = stats.M()};
  }

  // Sent to the parent during backprop: the node's current value and bounds.
  static BackupValue MakeCurrentBackup(const Node<PuctDag>& node,
                                       const Params& params,
                                       bool is_repetition = false) {
    const ValueStats& stats = node.stats;
    return {.value = CurrentNodeValue(stats, params).Parent(),
            .bounds = stats.bounds.Parent(),
            .child_visits = stats.visits,
            .is_repetition = is_repetition};
  }

  // Short-circuits descent at a transposed child whose stats or bounds have
  // diverged from the parent's cached `incoming_edge_stats` (matching
  // dag_classic's ShouldStopPickingHere), refreshing the parent edge without
  // descending to a leaf or paying an NN evaluation. Bounds divergence triggers
  // only when the child carries strictly tighter bounds than the edge (so an
  // evicted and re-materialized child with looser bounds never short-circuits
  // or spins).
  static std::optional<BackupValue> GetDivergentChildBackup(
      const Node<PuctDag>& node, const EdgeStats& incoming_edge_stats,
      const Params& params) {
    constexpr float kQDiffLimit = 0.01f;
    constexpr float kDDiffLimit = 0.01f;
    constexpr float kMDiffLimit = 2.0f;

    if (node.stats.visits == 0) return std::nullopt;
    const BackupValue current = MakeCurrentBackup(node, params);
    const bool more_visits = node.stats.visits > incoming_edge_stats.visits;
    const bool tighter_bounds =
        (node.stats.bounds.Proven() || more_visits) &&
        incoming_edge_stats.bounds.Tighten(current.bounds) !=
            incoming_edge_stats.bounds;
    const bool diverged_value =
        more_visits &&
        (std::abs(current.value.q - incoming_edge_stats.Q()) >= kQDiffLimit ||
         std::abs(current.value.d - incoming_edge_stats.D()) >= kDDiffLimit ||
         std::abs(current.value.m - incoming_edge_stats.M()) >= kMDiffLimit);
    if (incoming_edge_stats.visits == 0 || tighter_bounds || diverged_value) {
      return current;
    }
    return std::nullopt;
  }

  static BackupValue MakeLeafParentBackup(const Node<PuctDag>& node,
                                          const VisitValue& /*value*/,
                                          bool is_repetition,
                                          const Params& params) {
    return MakeCurrentBackup(node, params, is_repetition);
  }

  // Folds `backup` into the node and the edge the visit took, and returns the
  // node's current value and bounds. The node's mean swaps the edge's old
  // contribution (n visits at its cached value) for the new one (n + 1 visits
  // at the child's value). Repetition draws and freshly re-materialized evicted
  // children (child_visits <= max(1, edge visits / 2)) blend incrementally
  // instead of overwriting prior edge visits, while still allowing DAG swaps to
  // resume cleanly after repetition splits or once a re-materialized child is
  // re-searched. Under StickyEndgames, proven backups replace prior edge visits
  // immediately, and proven-lost edges are excluded from `node.stats` so
  // refuted moves do not pollute FPU, moves-left, or ancestor values.
  static BackupValue BackupThroughEdge(Node<PuctDag>& node,
                                       TriedEdge<PuctDag>& edge,
                                       const BackupValue& backup,
                                       const Params& params) {
    ValueStats& stats = node.stats;
    ValueStats& edge_stats = edge.stats;
    const GameResultBounds old_edge_bounds = edge_stats.bounds;
    const GameResultBounds new_edge_bounds =
        old_edge_bounds.Tighten(backup.bounds);
    const bool was_proven_loss = IsProvenLoss(edge_stats, params);
    const bool is_proven_loss = params.sticky_endgames &&
                                new_edge_bounds.Proven() &&
                                new_edge_bounds.lower < 0;

    uint64_t prior_proven_loss_visits_count = 0;
    if (params.sticky_endgames) {
      for (const auto& tried_edge : node.tried()) {
        if (IsProvenLoss(tried_edge.stats, params)) {
          prior_proven_loss_visits_count += tried_edge.stats.visits;
        }
      }
    }

    const bool is_newly_proven = params.sticky_endgames &&
                                 !old_edge_bounds.Proven() &&
                                 new_edge_bounds.Proven();
    const bool is_proven_update =
        params.sticky_endgames && (backup.bounds.Proven() || is_newly_proven);
    const VisitValue effective_value =
        is_proven_update
            ? VisitValue{.q = static_cast<float>(new_edge_bounds.lower),
                         .d = new_edge_bounds.lower == 0 ? 1.0f : 0.0f,
                         .m = static_cast<float>(new_edge_bounds.plies)}
            : backup.value;

    const bool is_incremental =
        !is_proven_update &&
        (backup.is_repetition ||
         (edge_stats.visits > 0 &&
          backup.child_visits <=
              std::max<uint32_t>(1, edge_stats.visits / 2)));

    if (is_proven_loss) {
      const uint32_t old_edge_visits_count = edge_stats.visits;
      const VisitValue old_edge_value{
          .q = edge_stats.q, .d = edge_stats.d, .m = edge_stats.m};
      ++stats.visits;
      if (is_incremental) {
        edge_stats.Add(effective_value);
      } else {
        ++edge_stats.visits;
        edge_stats.q = effective_value.q;
        edge_stats.d = effective_value.d;
        edge_stats.m = effective_value.m;
      }

      if (!was_proven_loss && old_edge_visits_count > 0) {
        const uint64_t viable_before_count =
            stats.visits - 1 > prior_proven_loss_visits_count
                ? (stats.visits - 1) - prior_proven_loss_visits_count
                : 1;
        const uint64_t viable_after_count =
            viable_before_count > old_edge_visits_count
                ? viable_before_count - old_edge_visits_count
                : 1;
        constexpr uint64_t kMaxSafeSubtractionRatio = 1024;
        if (old_edge_visits_count <=
            kMaxSafeSubtractionRatio * viable_after_count) {
          const double n = static_cast<double>(old_edge_visits_count);
          const double denom = static_cast<double>(viable_after_count);
          const auto remove_edge = [n, denom](float current, float old_edge) {
            const double delta =
                n * (static_cast<double>(current) - old_edge) / denom;
            return static_cast<float>(static_cast<double>(current) + delta);
          };
          stats.q = std::clamp(remove_edge(stats.q, old_edge_value.q), -1.0f,
                               1.0f);
          stats.d = std::clamp(remove_edge(stats.d, old_edge_value.d), 0.0f,
                               1.0f);
          stats.m = std::max(0.0f, remove_edge(stats.m, old_edge_value.m));
        } else if (viable_after_count > 1) {
          double sum_q = 0.0;
          double sum_d = 0.0;
          double sum_m = 0.0;
          uint64_t sum_visits_count = 0;
          for (const auto& tried_edge : node.tried()) {
            if (&tried_edge == &edge ||
                IsProvenLoss(tried_edge.stats, params)) {
              continue;
            }
            const uint32_t visits_count = tried_edge.stats.visits;
            if (visits_count == 0) continue;
            sum_q += static_cast<double>(visits_count) * tried_edge.stats.q;
            sum_d += static_cast<double>(visits_count) * tried_edge.stats.d;
            sum_m += static_cast<double>(visits_count) * tried_edge.stats.m;
            sum_visits_count += visits_count;
          }
          if (sum_visits_count > 0) {
            const double denom = static_cast<double>(sum_visits_count);
            stats.q =
                std::clamp(static_cast<float>(sum_q / denom), -1.0f, 1.0f);
            stats.d =
                std::clamp(static_cast<float>(sum_d / denom), 0.0f, 1.0f);
            stats.m = std::max(0.0f, static_cast<float>(sum_m / denom));
          }
        }
      }
    } else if (is_incremental) {
      ++stats.visits;
      const uint64_t viable_total_count =
          stats.visits > prior_proven_loss_visits_count
              ? stats.visits - prior_proven_loss_visits_count
              : 1;
      const double denom = static_cast<double>(viable_total_count);
      stats.q = std::clamp(
          static_cast<float>(
              static_cast<double>(stats.q) +
              (static_cast<double>(effective_value.q) - stats.q) / denom),
          -1.0f, 1.0f);
      stats.d = std::clamp(
          static_cast<float>(
              static_cast<double>(stats.d) +
              (static_cast<double>(effective_value.d) - stats.d) / denom),
          0.0f, 1.0f);
      stats.m = std::max(
          0.0f,
          static_cast<float>(
              static_cast<double>(stats.m) +
              (static_cast<double>(effective_value.m) - stats.m) / denom));
      edge_stats.Add(effective_value);
    } else {
      const double n = static_cast<double>(edge_stats.visits++);
      ++stats.visits;
      const uint64_t viable_total_count =
          stats.visits > prior_proven_loss_visits_count
              ? stats.visits - prior_proven_loss_visits_count
              : 1;
      const double total = static_cast<double>(viable_total_count);
      const auto update_mean = [n, total](float current, float old_edge,
                                          float new_value) {
        const double delta = (n * (static_cast<double>(new_value) - old_edge) +
                              (static_cast<double>(new_value) - current)) /
                             total;
        return static_cast<float>(static_cast<double>(current) + delta);
      };
      // Against float drift.
      stats.q = std::clamp(
          update_mean(stats.q, edge_stats.q, effective_value.q), -1.0f, 1.0f);
      stats.d = std::clamp(
          update_mean(stats.d, edge_stats.d, effective_value.d), 0.0f, 1.0f);
      stats.m =
          std::max(0.0f, update_mean(stats.m, edge_stats.m, effective_value.m));
      edge_stats.q = effective_value.q;
      edge_stats.d = effective_value.d;
      edge_stats.m = effective_value.m;
    }

    TightenEdgeBounds(node, edge, backup.bounds);
    return MakeCurrentBackup(node, params);
  }
};
static_assert(sizeof(TriedEdge<PuctDag>) <= 24);
static_assert(sizeof(Node<PuctDag>) == 56);
static_assert(sizeof(std::pair<const NodeKey, Node<PuctDag>>) == 64);

}  // namespace

// The default policy.
REGISTER_LC5_POLICY(PuctDag, 100)

}  // namespace lczero::lc5

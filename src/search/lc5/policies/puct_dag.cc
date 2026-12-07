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
// A cached value refreshes only when a visit goes through that edge.
// Single-visit path-dependent or re-materialized samples
// (child_visits <= edge.visits, unproven) average a single sample into the edge
// and node so in-search 2-fold repetitions and child evictions never wipe out
// prior visits. With a short HistoryKeyLength, more positions share a node and
// its value.
struct PuctDag : PuctPolicy<PuctDag> {
  static constexpr std::string_view kName = "puct-dag";

  // Merges `incoming` into `current` monotonically; returns `current` unchanged
  // if `incoming` is looser or inconsistent with a prior proven bound.
  static GameResultBounds MergeBounds(const GameResultBounds& current,
                                      const GameResultBounds& incoming) {
    const int8_t lower = std::max(current.lower, incoming.lower);
    const int8_t upper = std::min(current.upper, incoming.upper);
    if (lower > upper) return current;
    uint8_t plies = 0;
    if (lower == upper) {
      if (current.Proven() && incoming.Proven()) {
        plies = std::min(current.plies, incoming.plies);
      } else if (current.Proven()) {
        plies = current.plies;
      } else if (incoming.Proven()) {
        plies = incoming.plies;
      }
    }
    return {.lower = lower, .upper = upper, .plies = plies};
  }

  // Sent to the parent during backprop: the node's current mean, bounds, and
  // visit count, paired with the single-visit `sample` in the parent's frame.
  static BackupValue MakeCurrentBackup(const Node<PuctDag>& node,
                                       const VisitValue& sample) {
    const ValueStats& stats = node.stats;
    return {
        .value =
            VisitValue{.q = stats.Q(), .d = stats.D(), .m = stats.M()}.Parent(),
        .bounds = stats.bounds.Parent(),
        .sample = sample,
        .child_visits = stats.visits};
  }

  static BackupValue BackupLeaf(Node<PuctDag>& node,
                                const BackupValue& backup) {
    BackupLeafNode(node, backup);
    return MakeCurrentBackup(node, backup.sample.Parent());
  }

  // Folds `backup` into the node and the edge the visit took, and returns the
  // node's current value, bounds, and visit count alongside the flipped leaf
  // sample. Normally, the node's mean swaps the edge's old contribution (n
  // visits at its cached value) for the new one (n + 1 visits at the child's
  // value). When `backup` comes from a single-visit sample (2-fold repetition,
  // newly installed leaf, stale leaf) or a child with no more visits than the
  // edge (after a 2-fold repetition or child eviction), averages
  // `backup.sample` (never the child's cumulative mean `backup.value`) into the
  // node and edge.
  static BackupValue BackupThroughEdge(Node<PuctDag>& node,
                                       TriedEdge<PuctDag>& edge,
                                       const BackupValue& backup) {
    ValueStats& stats = node.stats;
    ValueStats& edge_stats = edge.stats;
    if (backup.child_visits <= edge_stats.visits && !backup.bounds.Proven()) {
      stats.Add(backup.sample);
      edge_stats.Add(backup.sample);
      UpdateEdgeBounds(node, edge,
                       MergeBounds(edge_stats.bounds, backup.bounds));
      return MakeCurrentBackup(node, backup.sample.Parent());
    }
    const VisitValue& value = backup.value;
    const double n = static_cast<double>(edge_stats.visits++);
    const double total = static_cast<double>(++stats.visits);
    stats.q = std::clamp(
        static_cast<float>(stats.q +
                           ((n + 1.0) * value.q - n * edge_stats.q - stats.q) /
                               total),
        -1.0f, 1.0f);
    stats.d = std::clamp(
        static_cast<float>(stats.d +
                           ((n + 1.0) * value.d - n * edge_stats.d - stats.d) /
                               total),
        0.0f, 1.0f);
    stats.m = std::max(
        0.0f, static_cast<float>(
                  stats.m +
                  ((n + 1.0) * value.m - n * edge_stats.m - stats.m) / total));
    edge_stats.q = value.q;
    edge_stats.d = value.d;
    edge_stats.m = value.m;
    UpdateEdgeBounds(node, edge, MergeBounds(edge_stats.bounds, backup.bounds));
    return MakeCurrentBackup(node, backup.sample.Parent());
  }
};
static_assert(sizeof(TriedEdge<PuctDag>) <= 24);
static_assert(sizeof(Node<PuctDag>) == 64);

}  // namespace

REGISTER_LC5_POLICY(PuctDag, 90)

}  // namespace lczero::lc5

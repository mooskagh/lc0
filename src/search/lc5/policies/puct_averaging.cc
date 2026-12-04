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
#include "search/lc5/policies/policy_algorithm.h"
#include "search/lc5/policies/puct.h"
#include "search/lc5/policies/registry.h"

namespace lczero::lc5 {
namespace {

// PUCT over running averages: an edge averages the values of the visits that
// went through it, and a node those of all visits to it.
struct PuctAveraging : PuctPolicy<PuctAveraging> {
  static constexpr std::string_view kName = "puct";

  static BackupValue BackupLeaf(Node<PuctAveraging>& node,
                                const BackupValue& backup) {
    BackupLeafNode(node, backup);
    const VisitValue value = node.stats.bounds.Proven()
                                 ? ProvenValue(node.stats.bounds)
                                 : backup.value;
    return {value.Parent(), node.stats.bounds.Parent()};
  }

  // Folds `backup` into the node and the edge the visit took, and returns what
  // the parent receives: the value, the node's own bounds, and any retroactive
  // terminal adjustment for pre-proof visits.
  static BackupValue BackupThroughEdge(Node<PuctAveraging>& node,
                                       TriedEdge<PuctAveraging>& edge,
                                       const BackupValue& backup) {
    const bool node_was_proven = node.stats.bounds.Proven();
    const bool edge_was_proven = edge.stats.bounds.Proven();
    const uint32_t node_visits_before = node.stats.visits;
    const VisitValue node_value_before{node.stats.Q(), node.stats.D(),
                                       node.stats.M()};
    const uint32_t edge_visits_before = edge.stats.visits;
    const VisitValue edge_value_before{edge.stats.Q(), edge.stats.D(),
                                       edge.stats.M()};

    UpdateEdgeBounds(node, edge, backup.bounds);

    if (node.stats.bounds.Proven()) {
      const VisitValue exact_node = ProvenValue(node.stats.bounds);
      ++node.stats.visits;
      node.stats.SetExact(exact_node);
      if (edge.stats.bounds.Proven()) {
        ++edge.stats.visits;
        edge.stats.SetExact(ProvenValue(edge.stats.bounds));
      } else {
        edge.stats.Add(backup.value);
      }
      TerminalAdjustment adjustment{};
      if (!node_was_proven && node_visits_before > 0) {
        adjustment = {.delta = {exact_node.q - node_value_before.q,
                                exact_node.d - node_value_before.d,
                                exact_node.m - node_value_before.m},
                      .visits = node_visits_before};
      }
      return {exact_node.Parent(), node.stats.bounds.Parent(),
              adjustment.Parent()};
    }

    if (edge.stats.bounds.Proven()) {
      const VisitValue exact_edge = ProvenValue(edge.stats.bounds);
      ++edge.stats.visits;
      edge.stats.SetExact(exact_edge);
      node.stats.Add(exact_edge);
      TerminalAdjustment adjustment{};
      if (!edge_was_proven && edge_visits_before > 0) {
        adjustment = {.delta = {exact_edge.q - edge_value_before.q,
                                exact_edge.d - edge_value_before.d,
                                exact_edge.m - edge_value_before.m},
                      .visits = edge_visits_before};
        node.stats.Adjust(adjustment.delta, adjustment.visits);
      }
      return {exact_edge.Parent(), node.stats.bounds.Parent(),
              adjustment.Parent()};
    }

    node.stats.Add(backup.value);
    edge.stats.Add(backup.value);
    TerminalAdjustment forwarded{};
    if (backup.adjustment.visits > 0 && edge_visits_before > 0) {
      const uint32_t fix_visits =
          std::min(backup.adjustment.visits, edge_visits_before);
      edge.stats.Adjust(backup.adjustment.delta, fix_visits);
      node.stats.Adjust(backup.adjustment.delta, fix_visits);
      forwarded = {backup.adjustment.delta, fix_visits};
    }
    return {backup.value.Parent(), node.stats.bounds.Parent(),
            forwarded.Parent()};
  }
};
static_assert(sizeof(TriedEdge<PuctAveraging>) <= 24);
static_assert(sizeof(Node<PuctAveraging>) == 64);

}  // namespace

// The default policy.
REGISTER_LC5_POLICY(PuctAveraging, 100)

}  // namespace lczero::lc5

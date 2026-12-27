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

  static BackupValue MakeLeafParentBackup(const Node<PuctAveraging>& node,
                                          const VisitValue& value,
                                          bool /*is_repetition*/,
                                          const Params& /*params*/) {
    return {.value = value.Parent(), .bounds = node.stats.bounds.Parent()};
  }

  // Folds `backup` into the node and the edge the visit took, and returns what
  // the parent receives: the value and the node's own bounds (or the exact
  // proven value when proven under StickyEndgames).
  static BackupValue BackupThroughEdge(Node<PuctAveraging>& node,
                                       TriedEdge<PuctAveraging>& edge,
                                       const BackupValue& backup,
                                       const Params& params) {
    node.stats.Add(backup.value);
    edge.stats.Add(backup.value);
    TightenEdgeBounds(node, edge, backup.bounds);
    if (const auto proven = GetProvenNodeValue(node, params)) {
      return {.value = proven->Parent(), .bounds = node.stats.bounds.Parent()};
    }
    return {.value = backup.value.Parent(),
            .bounds = node.stats.bounds.Parent()};
  }
};
static_assert(sizeof(TriedEdge<PuctAveraging>) <= 24);
static_assert(sizeof(Node<PuctAveraging>) == 56);
static_assert(sizeof(std::pair<const NodeKey, Node<PuctAveraging>>) == 64);

}  // namespace

REGISTER_LC5_POLICY(PuctAveraging, 90)

}  // namespace lczero::lc5

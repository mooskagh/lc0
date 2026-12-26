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

#include <cstdint>
#include <limits>
#include <vector>

#include "chess/position.h"
#include "search/lc5/graph/key.h"

namespace lczero::lc5 {

struct VisitId {
  uint32_t value = 0;
  bool operator==(const VisitId&) const = default;
};

struct PathStep {
  NodeKey key;
  Move move;  // Reserved outgoing edge from `key`.
  uint16_t edge_index = 0;  // Index of `move` in `key`'s `edges` vector.
};
static_assert(sizeof(PathStep) <= 16);

// Where a visit starts selecting.
struct VisitOrigin {
  NodeKey key;
  PositionHistory history;
};

struct Visit {
  const VisitId id{};
  PositionHistory tip_node_history{};
  NodeKey tip_node_key{};
  // Reserved edges from the origin to tip_node_key.
  std::vector<PathStep> path{};
  // Minimum estimated visits along `path` needed to divert selection to a
  // sibling edge; used to upsize ancestor collisions in one step.
  int min_visits_to_change = std::numeric_limits<int>::max();
};

}  // namespace lczero::lc5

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
#include <vector>

#include "utils/cppattributes.h"

namespace lczero {

#pragma pack(push, 1)

struct VisitMoveHeader {
  float root_v;
  float root_d;
  uint8_t num_edges;
  uint32_t num_visits;
} PACKED_STRUCT;
static_assert(sizeof(VisitMoveHeader) == 13, "Wrong struct size");

struct VisitEdge {
  uint16_t move_idx;  // MoveToNNIndex(edge.GetMove(), transform)
  float prior;        // Sorted descending by prior P
} PACKED_STRUCT;
static_assert(sizeof(VisitEdge) == 6, "Wrong struct size");

struct VisitEntry {
  uint8_t edge_idx;  // Index into the VisitEdge array (0 .. num_edges - 1)
  float v;           // Backed-up V (W - L) from root STM perspective
  float d;           // Backed-up D in [0, 1]
} PACKED_STRUCT;
static_assert(sizeof(VisitEntry) == 9, "Wrong struct size");

#pragma pack(pop)

struct VisitMoveData {
  float root_v = 0.0f;
  float root_d = 0.0f;
  std::vector<VisitEdge> edges;
  std::vector<VisitEntry> visits;
};

}  // namespace lczero

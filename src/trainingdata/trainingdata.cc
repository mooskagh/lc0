/*
  This file is part of Leela Chess Zero.
  Copyright (C) 2021 The LCZero Authors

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

#include "trainingdata/trainingdata.h"

namespace lczero {

void V6TrainingDataArray::Write(TrainingDataWriter* writer, GameResult result,
                                bool adjudicated) const {
  (void)result;
  (void)adjudicated;
  for (const auto& vmd : visit_data_) {
    writer->WriteVisitMove(vmd);
  }
}

void V6TrainingDataArray::Add(
    const classic::Node* node, const PositionHistory& history,
    classic::Eval best_eval, classic::Eval played_eval, bool best_is_proven,
    Move best_move, Move played_move, std::span<Move> legal_moves,
    const std::optional<EvalResult>& nneval, float policy_softmax_temp,
    std::pair<float, float> root_init_vd,
    std::vector<VisitEntry> root_visits) {
  (void)history;
  (void)best_eval;
  (void)played_eval;
  (void)best_is_proven;
  (void)best_move;
  (void)played_move;
  (void)legal_moves;
  (void)policy_softmax_temp;

  if (node->GetChildrenVisits() == 0 && node->GetNumEdges() != 1) {
    throw Exception("Search generated invalid data!");
  }

  VisitMoveData vmd;
  if (!std::isnan(root_init_vd.first)) {
    vmd.root_v = root_init_vd.first;
    vmd.root_d = root_init_vd.second;
  } else if (nneval) {
    vmd.root_v = nneval->q;
    vmd.root_d = nneval->d;
  } else {
    vmd.root_v = -node->GetWL();
    vmd.root_d = node->GetD();
  }
  vmd.edges.reserve(node->GetNumEdges());
  for (const auto& child : node->Edges()) {
    vmd.edges.push_back(
        VisitEdge{MoveToNNIndex(child.GetMove(), 0), child.GetP()});
  }
  vmd.visits = std::move(root_visits);
  visit_data_.push_back(std::move(vmd));
}

}  // namespace lczero

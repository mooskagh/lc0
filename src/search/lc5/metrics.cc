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

#include "search/lc5/metrics.h"

#include <sstream>

namespace lczero::lc5 {

std::string Metrics::Format(size_t graph_nodes_count,
                            size_t active_leaves_count,
                            size_t queued_batches_count) const {
  std::ostringstream out;
  out << "lc5 eps_evals=" << nn_evaluations.load(std::memory_order_relaxed)
      << " batches=" << evaluation_batches.load(std::memory_order_relaxed)
      << " partial="
      << partial_batches_count.load(std::memory_order_relaxed)
      << " cache=" << cache_hits.load(std::memory_order_relaxed)
      << " ooo=" << out_of_order_visits.load(std::memory_order_relaxed)
      << " terminal=" << terminal_visits.load(std::memory_order_relaxed)
      << " proven=" << proven_visits.load(std::memory_order_relaxed)
      << " twofold=" << two_fold_visits.load(std::memory_order_relaxed)
      << " active_leaves=" << active_leaves_count
      << " queued_batches=" << queued_batches_count
      << " graph=" << graph_nodes_count
      << " created=" << graph_nodes_created.load(std::memory_order_relaxed)
      << " batches_high="
      << batches_in_flight_high_water.load(std::memory_order_relaxed)
      << " rejected=" << publications_rejected.load(std::memory_order_relaxed)
      << " col_events=" << collision_events.load(std::memory_order_relaxed)
      << " col_visits=" << collision_visits.load(std::memory_order_relaxed)
      << " sel_steps=" << selection_node_steps.load(std::memory_order_relaxed)
      << " bak_steps=" << backup_node_steps.load(std::memory_order_relaxed);
  if (const uint64_t drift_active_count =
          root_drift_active_selections.load(std::memory_order_relaxed);
      drift_active_count > 0) {
    out << " drift_active=" << drift_active_count << "/"
        << root_selections.load(std::memory_order_relaxed);
  }
  return out.str();
}

}  // namespace lczero::lc5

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

#include <cstdint>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

#include "chess/callbacks.h"
#include "neural/backend.h"
#include "search/lc5/graph/graph.h"
#include "search/lc5/graph/node.h"
#include "search/lc5/graph/value.h"
#include "search/lc5/search_algorithm.h"
#include "utils/optionsdict.h"
#include "utils/optionsparser.h"

namespace lczero::lc5 {

// Parameters for Batched Policy-Guided Alpha-Beta Rollouts (`--lc5-policy=ab-dag`).
struct AbDagParams {
  // Number of top-prior moves exempt from Policy-LMR reduction.
  int lmr_k0 = 2;
  // Prior-ratio base for Policy-LMR: R_i = floor(log(P_0 / P_i) / log(rho)).
  // Values <= 1.0 disable Policy-LMR.
  float lmr_rho = 2.5f;
  // Maximum Policy-LMR reduction in plies.
  int lmr_max = 3;
  // Policy pruning tail epsilon: skip moves past cumulative prior `1 - eps`
  // after `prune_min_moves`. Values <= 0.0 disable policy pruning.
  float prune_eps = 0.015f;
  // Minimum number of top-prior moves kept before policy pruning applies.
  int prune_min_moves = 4;
  // Maximum number of speculative YBWC sibling branches opened in parallel.
  int spec_width = 4;
  // Number of top children submitted together when expanding a new node.
  int spec_expand = 3;
  // Initial aspiration half-window around previous iteration value.
  // Values <= 0.0 disable aspiration (full [-1, +1] window).
  float aspiration = 0.05f;
  // Optional maximum root iterative-deepening depth (0 = unlimited).
  int max_depth = 0;

  static void Populate(OptionsParser* options);
  static AbDagParams FromOptions(const OptionsDict& options,
                                 const BackendAttributes& backend);
};

// Compact 20-byte per-node stats for `ab-dag` (keeps `Node<AbDag> == 56 B`).
struct AbNodeStats {
  static constexpr uint8_t kNoBestEdge = 255;

  uint32_t visits = 0;
  float v0 = 0.0f;               // Static NN value (q) at this node.
  float completed_value = 0.0f;  // Exact minimax value at `completed_depth`.
  uint16_t d0_q16 = 0;           // Static NN draw probability quantized [0, 65535].
  uint8_t best_edge_index = kNoBestEdge;  // PV edge from `completed_depth`.
  int8_t completed_depth = -1;   // Highest depth D with L(n, D) == U(n, D).
  GameResultBounds bounds{};     // Exact game-theoretic bounds.

  float D0() const { return static_cast<float>(d0_q16) / 65535.0f; }
  void SetD0(float d) {
    const float clamped = d < 0.0f ? 0.0f : (d > 1.0f ? 1.0f : d);
    d0_q16 = static_cast<uint16_t>(clamped * 65535.0f + 0.5f);
  }
};
static_assert(sizeof(AbNodeStats) <= 20);

// Compact 16-byte per-edge stats for `ab-dag` (keeps `TriedEdge<AbDag> <= 24 B`).
struct AbEdgeStats {
  uint32_t visits = 0;
  float lo = -1.0f;  // Lower bound on child value (parent frame) at `depth`.
  float hi = 1.0f;   // Upper bound on child value (parent frame) at `depth`.
  int8_t depth = -1;  // Remaining child depth for which [lo, hi] is valid.
  GameResultBounds bounds{};  // Exact game-theoretic bounds (parent frame).
};
static_assert(sizeof(AbEdgeStats) <= 20);

// Batched Policy-Guided Alpha-Beta Rollouts (Huang AAAI 2015 ABR + YBWC
// speculation) over `GameGraph`.
struct AbDag {
  static constexpr std::string_view kName = "ab-dag";
  static constexpr int8_t kMaxDepth = 64;

  using Params = AbDagParams;
  using NodeStats = AbNodeStats;
  using EdgeStats = AbEdgeStats;

  struct BackupValue {
    float lo = -1.0f;
    float hi = 1.0f;
    int8_t depth = 0;
    GameResultBounds bounds{};
    bool is_repetition = false;
    bool is_short_circuit = false;
  };

  // Path-local repetition bound cache owned by `PolicyBatchGatherer` so
  // path-dependent 2-fold repetition draws never pollute shared `GameGraph` TT
  // entries and never cause infinite re-selection loops along the same path.
  struct PathBound {
    float lo = 0.0f;
    float hi = 0.0f;
    int8_t depth = -1;
  };

  struct GathererState {
    absl::flat_hash_map<uint64_t, PathBound> path_rep_bounds;

    bool IsEmpty() const { return path_rep_bounds.empty(); }
    void Record(uint64_t parent_path_hash, uint16_t edge_index, float lo,
                float hi, int8_t depth);
    std::optional<PathBound> Find(uint64_t parent_path_hash,
                                  uint16_t edge_index) const;
  };

  // Per-frame alpha-beta window, remaining depth, and path hash carried down
  // `PolicyBatchGatherer::DfsFrame` and `BatchEdgePick<AbDag>`.
  struct DescentContext {
    float alpha = -1.0f;
    float beta = 1.0f;
    int8_t depth = 1;
    uint16_t incoming_edge_index = 0;
    bool is_root = true;
    uint64_t path_hash = 0;
    uint64_t parent_path_hash = 0;
    GathererState* gatherer_state = nullptr;
  };

  using BatchEdgePick = lc5::BatchEdgePick<AbDag>;

  static void InitRootFrameContext(DescentContext& ctx, NodeKey root_key,
                                   GathererState& gatherer_state);
  static DescentContext MakeRootContext(const Node<AbDag>& root,
                                        const Params& params,
                                        const DescentContext& base_ctx);
  static BackupValue OnTwoFoldShortCircuit(GathererState& gatherer_state,
                                           const DescentContext& ctx,
                                           const PathStep& incoming_step);
  static void OnBackupOutOfOrder(GathererState& gatherer_state,
                                 const DescentContext& ctx,
                                 const BackupValue& backup);

  static NodeStats MakeNodeStats(const NodeEval& eval);
  static BackupValue MakeInsertedLeafBackup(const VisitValue& value,
                                            TerminalKind terminal);
  static BackupValue BackupTerminal(Node<AbDag>& node);
  static std::optional<BackupValue> TryBackupProven(Node<AbDag>& node,
                                                    const Params& params);
  static std::optional<BackupValue> GetDivergentChildBackup(
      const Node<AbDag>& node, const EdgeStats& incoming_edge_stats,
      const Params& params);
  static std::optional<BackupValue> TryShortCircuit(Node<AbDag>& node,
                                                    const Params& params,
                                                    const DescentContext& ctx);
  static bool ApplyTwoFoldRepetition(BackupValue& backup,
                                     float parent_moves_left,
                                     const Params& params);
  static void PickEdgesForBatch(const Node<AbDag>& node, const Params& params,
                                const DescentContext& ctx,
                                int visits_to_distribute, int& max_limit_io,
                                uint64_t remaining_playouts,
                                std::vector<BatchEdgePick>& picks_out);
  static BackupValue BackupThroughEdge(Node<AbDag>& node, uint16_t edge_index,
                                       const BackupValue& backup,
                                       const Params& params);

  static Move GetBestMove(const Node<AbDag>& node, const Params& params);
  static void FillThinkingInfo(const Node<AbDag>& node, const Params& params,
                               ThinkingInfo& info);
  static NodeSummary MakeNodeSummary(const Node<AbDag>& node,
                                     const Params& params);

  // Helpers exposed as part of AbDag's public policy interface.
  static size_t ActiveEdgeCount(const Node<AbDag>& node, const Params& params);
  static int8_t PolicyLmrReduction(const Node<AbDag>& node, size_t edge_index,
                                   const Params& params);
};

static_assert(sizeof(TriedEdge<AbDag>) <= 24);
static_assert(sizeof(Node<AbDag>) <= 56);
static_assert(sizeof(std::pair<const NodeKey, Node<AbDag>>) == 64);

}  // namespace lczero::lc5

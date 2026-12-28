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

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <span>
#include <tuple>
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

enum class FpuStrategy { kAbsolute, kReduction };

// The parameters of PUCT selection, shared by all PUCT policies (which
// therefore share their options).
struct PuctParams {
  float cpuct = 1.442f;
  float cpuct_base = 609376.0f;
  float cpuct_factor = 0.0f;
  FpuStrategy fpu_strategy = FpuStrategy::kReduction;
  float fpu_value = 0.284f;
  // Blend proportion toward a loss (-1.0) applied to reduction FPU (KataGo
  // fpuLossProp): `fpu = (1 - p) * base_fpu + p * (-1.0)`. Penalizes untried
  // moves more strongly in winning positions than in equal or losing ones.
  // 0.0 is bit-identical to baseline reduction FPU. Unused in kAbsolute mode.
  float fpu_loss_prop = 0.05f;
  // Moves-left utility: in clearly decided nodes, prefer edges that shorten
  // a win or lengthen a loss. Needs a network with a moves-left head.
  struct MovesLeft {
    bool enabled = true;
    float max_effect = 0.0345f;
    float threshold = 0.8f;
    float slope = 0.0027f;
    float constant_factor = 0.0f;
    float scaled_factor = 1.6521f;
    float quadratic_factor = -0.6521f;

    bool ActiveAt(float node_q) const {
      return enabled && std::abs(node_q) > threshold;
    }
    // A bonus for a winning edge whose child has fewer moves left than the
    // node, or a losing one whose child has more; scaled by the edge's |Q|
    // above `threshold`.
    float Utility(float child_m, float node_m, float q) const;
  };
  MovesLeft moves_left = {};
  // Use proven bounds in selection, the move choice, early stopping and
  // mate scores. Bounds are tracked either way.
  bool sticky_endgames = true;
  // Root-only equal-depth horizon-parity drift credit: compensates shallower
  // root rivals when the current visit leader's Q has drifted upward since it
  // was at the rival's visit count. Strictly self-zeroing when leader Q is
  // flat, falling, or already decisively won/lost/drawn.
  struct DriftParity {
    float beta = 0.75f;          // 0.0 disables (bit-identical baseline).
    float max_bonus = 0.15f;     // Cap on added selection credit in Q units.
    float q_gap_margin = 0.30f;  // Smooth taper to 0 at this leader-rival Q gap.

    bool is_enabled() const {
      return beta > 0.0f && max_bonus > 0.0f && q_gap_margin > 0.0f;
    }
  };
  DriftParity drift_parity = {};

  static void Populate(OptionsParser* options);
  // Moves-left stays off if the backend has no moves-left head.
  static PuctParams FromOptions(const OptionsDict& options,
                                const BackendAttributes& backend);
};

// Gatherer-local log-binned Q(N) trajectory tracker for root edges. Adds zero
// bytes to `Node` or `TriedEdge`, lives strictly on the single gatherer thread,
// and resets cleanly whenever a new search starts (including on tree reuse).
class RootDriftTracker {
 public:
  static constexpr uint32_t kMinHistoryVisitsCount = 16;
  static constexpr size_t kHalfOctaveBinsCount = 64;

  void Reset() {
    edge_histories_.clear();
    is_last_selection_drift_active_ = false;
  }

  void ObserveEdge(size_t edge_index, uint32_t visits_count, float q) {
    if (visits_count < kMinHistoryVisitsCount) return;
    if (edge_index >= edge_histories_.size()) {
      edge_histories_.resize(edge_index + 1);
    }
    EdgeDriftHistory& history = edge_histories_[edge_index];
    if (visits_count < history.last_visits_count) {
      history = EdgeDriftHistory{};
    }
    if (visits_count == history.last_visits_count) return;
    history.last_visits_count = visits_count;

    const size_t bin_index = BinIndexForVisits(visits_count);
    if (history.bins[bin_index].log2_visits < 0.0f) {
      history.bins[bin_index] = {
          .log2_visits = std::log2(static_cast<float>(visits_count)),
          .q = q,
      };
      if (bin_index < history.first_bin_index) {
        history.first_bin_index = static_cast<uint8_t>(bin_index);
      }
      if (bin_index > history.last_bin_index) {
        history.last_bin_index = static_cast<uint8_t>(bin_index);
      }
    }
  }

  // Returns the edge's linearly interpolated Q (in log2 visits) at
  // `target_visits_count`, clamping below the earliest recorded sample (so
  // pre-reuse history never fabricates phantom drift) and returning `current_q`
  // at or above `current_visits_count`.
  float InterpolateQAtVisits(size_t edge_index, uint32_t target_visits_count,
                             uint32_t current_visits_count,
                             float current_q) const {
    if (edge_index >= edge_histories_.size() ||
        target_visits_count >= current_visits_count) {
      return current_q;
    }
    const EdgeDriftHistory& history = edge_histories_[edge_index];
    if (history.first_bin_index >= kHalfOctaveBinsCount) {
      return current_q;
    }
    const float target_log2 =
        std::log2(static_cast<float>(std::max<uint32_t>(1, target_visits_count)));
    const DriftBinSample& first = history.bins[history.first_bin_index];
    if (target_log2 <= first.log2_visits) {
      return first.q;
    }
    const float current_log2 =
        std::log2(static_cast<float>(current_visits_count));
    if (target_log2 >= current_log2) {
      return current_q;
    }

    DriftBinSample lo = first;
    DriftBinSample hi{.log2_visits = current_log2, .q = current_q};
    for (size_t bin_index = history.first_bin_index + 1;
         bin_index <= history.last_bin_index; ++bin_index) {
      const DriftBinSample& sample = history.bins[bin_index];
      if (sample.log2_visits < 0.0f) continue;
      if (sample.log2_visits <= target_log2) {
        lo = sample;
      } else {
        hi = sample;
        break;
      }
    }

    const float span = hi.log2_visits - lo.log2_visits;
    if (span <= 1e-6f) return hi.q;
    const float t =
        std::clamp((target_log2 - lo.log2_visits) / span, 0.0f, 1.0f);
    return lo.q + t * (hi.q - lo.q);
  }

  bool is_last_selection_drift_active() const {
    return is_last_selection_drift_active_;
  }
  void SetLastSelectionDriftActive(bool is_active) {
    is_last_selection_drift_active_ = is_active;
  }

 private:
  struct DriftBinSample {
    float log2_visits = -1.0f;  // Negative sentinel for unpopulated bins.
    float q = 0.0f;
  };

  struct EdgeDriftHistory {
    std::array<DriftBinSample, kHalfOctaveBinsCount> bins{};
    uint8_t first_bin_index = kHalfOctaveBinsCount;
    uint8_t last_bin_index = 0;
    uint32_t last_visits_count = 0;
  };

  static size_t BinIndexForVisits(uint32_t visits_count) {
    if (visits_count <= 1) return 0;
    const float log2_n = std::log2(static_cast<float>(visits_count));
    return std::min<size_t>(
        kHalfOctaveBinsCount - 1,
        static_cast<size_t>(std::max(0.0f, std::floor(2.0f * log2_n))));
  }

  std::vector<EdgeDriftHistory> edge_histories_;
  bool is_last_selection_drift_active_ = false;
};

// The WDL and centipawn score that FillThinkingInfo reports for a value.
ThinkingInfo::WDL WdlFromValue(float q, float d);
int CentipawnsFromQ(float q);

// PUCT selection, move choice, bounds and reporting over ValueStats nodes and
// edges. `Self` supplies kName, MakeLeafParentBackup (what the parent receives
// after a leaf visit updates the node) and BackupThroughEdge (how a backup
// updates a node and the edge it came through). Nodes and edges keep value
// means and bounds, and BackupValue always holds a value and bounds in the
// receiving parent's frame.
template <typename Self>
struct PuctPolicy {
  using Params = PuctParams;

  // Node stats are from the node's side to move, edge stats from the edge's
  // parent's.
  using NodeStats = ValueStats;
  using EdgeStats = ValueStats;
  struct BackupValue {
    VisitValue value{};
    GameResultBounds bounds = {};
    uint32_t child_visits = 0;
    bool is_repetition = false;
    bool is_rule50_crossing = false;
  };

  // Builds a newly materialized node's initial statistics and bounds from
  // `eval`.
  static NodeStats MakeNodeStats(const NodeEval& eval) {
    NodeStats stats;
    stats.Add(eval.leaf);
    if (IsExact(eval.terminal)) {
      stats.bounds = GameResultBounds::Exact(eval.leaf.q, eval.leaf.m);
    }
    return stats;
  }

  // Parent-frame backup for a newly inserted leaf whose first visit was already
  // counted by MakeNodeStats. Exact terminals set proven bounds; repetition
  // draws mark `is_repetition` so DAG policies blend incrementally.
  static BackupValue MakeInsertedLeafBackup(const VisitValue& value,
                                            TerminalKind terminal) {
    return {.value = value.Parent(),
            .bounds = IsExact(terminal)
                          ? GameResultBounds::Exact(value.q, value.m).Parent()
                          : GameResultBounds{},
            .child_visits = 1,
            .is_repetition = terminal == TerminalKind::kRepetition};
  }
  // Updates a materialized terminal node with one visit and returns the
  // parent-frame backup.
  static BackupValue BackupTerminal(Node<Self>& node, const Params& params) {
    const TerminalKind terminal = node.terminal();
    const VisitValue value = TerminalValue(terminal);
    assert(!IsExact(terminal) ||
           node.stats.bounds == GameResultBounds::Exact(value.q, value.m));
    return BackupLeaf(node, value, terminal == TerminalKind::kRepetition,
                      params);
  }
  // If `node` is proven under StickyEndgames, updates it with one visit of its
  // proven value and returns the parent-frame backup.
  static std::optional<BackupValue> TryBackupProven(Node<Self>& node,
                                                    const Params& params) {
    const auto value = GetProvenNodeValue(node, params);
    if (!value) return std::nullopt;
    return BackupLeaf(node, *value, /*is_repetition=*/false, params);
  }
  // Substitutes a parent-frame repetition draw when stepping past an in-search
  // two-fold repetition, unless `backup` is already proven under
  // StickyEndgames. Returns true if `backup` was replaced.
  static bool ApplyTwoFoldRepetition(BackupValue& backup,
                                     float parent_moves_left,
                                     const Params& params) {
    if (params.sticky_endgames && backup.bounds.Proven()) return false;
    backup = {.value = {.q = 0.0f, .d = 1.0f, .m = parent_moves_left},
              .bounds = {},
              .child_visits = 0,
              .is_repetition = true};
    return true;
  }
  // Clears rule50-dependent bounds (draw/partial bounds that could originate
  // from kRule50) and marks the backup incremental when stepping from an
  // exact-keyed child (`rule50 >= threshold`) into a merged parent
  // (`rule50 < threshold`). Proven mate bounds (`{1, 1}` / `{-1, -1}`) are
  // rule50-independent and remain valid at all lower rule50 plies.
  static void ApplyRule50ThresholdCrossing(BackupValue& backup) {
    if (!backup.bounds.Proven() || backup.bounds.lower == 0) {
      backup.bounds = {};
    }
    backup.is_rule50_crossing = true;
  }

  using BatchEdgePick = lc5::BatchEdgePick<Self>;
  using RootSelectionState = RootDriftTracker;

  // Pure read-only edge selection: distributes `visits_to_distribute` visits
  // across `node`'s edges using completed visits only for `puct_mult` and
  // `visited_policy` (matching dag_classic). `GameGraph` applies `tried_`
  // growth, `in_flight` reservations, and `incoming_edge_stats` snapshots
  // afterward. Updates `max_limit_io` with the minimum
  // `estimated_visits_to_change_best` along the path (restoring parent's limit
  // on a pure collision that consumes all visits). Populates `picks_out` sorted
  // by descending `visit_count`. When `root_state` is non-null (root frame
  // only) and `params.drift_parity.is_enabled()`, records root Q(N) history and
  // applies self-zeroing horizon-parity drift credit to shallower rivals.
  static void PickEdgesForBatch(const Node<Self>& node, const Params& params,
                                int visits_to_distribute, int& max_limit_io,
                                uint64_t remaining_playouts,
                                std::vector<BatchEdgePick>& picks_out,
                                RootSelectionState* root_state = nullptr);
  // The exact value of a proven node, which a visit backs up instead of
  // descending; nullopt if the node is not proven or StickyEndgames is off.
  static std::optional<VisitValue> GetProvenNodeValue(const Node<Self>& node,
                                                      const Params& params);
  // Optional DAG short-circuit: returns a parent-frame backup if `node` can
  // refresh `incoming_edge_stats` without descending further.
  static std::optional<BackupValue> GetDivergentChildBackup(
      const Node<Self>& /*node*/, const EdgeStats& /*incoming_edge_stats*/,
      const Params& /*params*/) {
    return std::nullopt;
  }
  // The PV and bestmove move (`node` has edges): most visits, then best Q,
  // then PreferOnTie. With StickyEndgames, a proven win comes first (shortest
  // first) and a proven loss last (longest first).
  static Move GetBestMove(const Node<Self>& node, const Params& params) {
    return node.edges()[GetBestMoveIndex(node, params)].move;
  }
  // Fills the score (or mate) and WDL of `info` if the node has visits; with
  // StickyEndgames, uses the proven outcome when the node is proven.
  static void FillThinkingInfo(const Node<Self>& node, const Params& params,
                               ThinkingInfo& info);
  // Summarizes a materialized node for search limits, info output, and smart
  // pruning.
  static NodeSummary MakeNodeSummary(const Node<Self>& node,
                                     const Params& params);

 protected:
  static VisitValue ProvenVisitValue(const GameResultBounds& bounds) {
    assert(bounds.Proven());
    return {.q = static_cast<float>(bounds.lower),
            .d = bounds.lower == 0 ? 1.0f : 0.0f,
            .m = static_cast<float>(bounds.plies)};
  }
  static void SnapProvenStats(ValueStats& stats) {
    const VisitValue proven = ProvenVisitValue(stats.bounds);
    stats.q = proven.q;
    stats.d = proven.d;
    stats.m = proven.m;
  }
  // Tightens `edge`'s bounds with `bounds` and, if they changed, recomputes
  // `node`'s bounds from its edges.
  static void TightenEdgeBounds(Node<Self>& node, TriedEdge<Self>& edge,
                                const GameResultBounds& bounds) {
    assert(!node.edges().empty());
    const GameResultBounds tightened = edge.stats.bounds.Tighten(bounds);
    if (edge.stats.bounds != tightened) {
      edge.stats.bounds = tightened;
      node.stats.bounds = ComputeBoundsFromEdges(node);
    }
  }

 private:
  // Adds a leaf visit directly to `node` (no outgoing edge) and returns what
  // the parent receives. Exact terminal bounds are already set by
  // MakeNodeStats at insertion, and non-terminal nodes keep the bounds from
  // their edges.
  static BackupValue BackupLeaf(Node<Self>& node, const VisitValue& value,
                                bool is_repetition, const Params& params) {
    if (params.sticky_endgames && node.stats.bounds.Proven()) {
      ++node.stats.visits;
      SnapProvenStats(node.stats);
    } else {
      node.stats.Add(value);
    }
    return Self::MakeLeafParentBackup(std::as_const(node), value,
                                      is_repetition, params);
  }
  // Returns the exact proven outcome when `stats` is proven and StickyEndgames
  // is enabled; never clamps unproven partial bounds (matching classic and
  // dag_classic).
  static float StickyQ(const ValueStats& stats, const Params& params) {
    return params.sticky_endgames && stats.bounds.Proven()
               ? static_cast<float>(stats.bounds.lower)
               : stats.Q();
  }
  static bool IsProvenLoss(const ValueStats& stats, const Params& params) {
    return params.sticky_endgames && stats.bounds.Proven() &&
           stats.bounds.lower < 0;
  }
  // The index of the best move in `node.edges`.
  static size_t GetBestMoveIndex(const Node<Self>& node, const Params& params);
  // The node's bounds from its edges' bounds, which are in the node's frame.
  // An untried edge is unknown.
  static GameResultBounds ComputeBoundsFromEdges(const Node<Self>& node);
};

template <typename Self>
void PuctPolicy<Self>::PickEdgesForBatch(
    const Node<Self>& node, const Params& params, int visits_to_distribute,
    int& max_limit_io, uint64_t remaining_playouts,
    std::vector<BatchEdgePick>& picks_out, RootSelectionState* root_state) {
  constexpr uint8_t kUnpicked = std::numeric_limits<uint8_t>::max();
  static_assert(kMaxEdges <= kUnpicked);
  const auto edges = node.edges();
  const size_t edge_count = edges.size();
  assert(edge_count > 0 && edge_count <= kMaxEdges);
  assert(visits_to_distribute > 0);
  picks_out.clear();

  const NodeStats& stats = node.stats;
  const auto tried = node.tried();
  const size_t tried_count = tried.size();

  // Match dag_classic: use completed visits only for `puct_mult` and
  // `visited_policy`, and exclude proven-lost edges from `visited_policy`
  // (equivalent to classic/dag_classic's SetP(0.0f) on terminal losses).
  uint64_t completed_children_visits = 0;
  float visited_policy = 0.0f;
  for (size_t i = 0; i < tried_count; ++i) {
    const uint32_t visits = tried[i].stats.visits;
    if (visits > 0) {
      completed_children_visits += visits;
      if (!IsProvenLoss(tried[i].stats, params)) {
        visited_policy += static_cast<float>(edges[i].prior);
      }
    }
  }

  const float cpuct =
      params.cpuct +
      params.cpuct_factor *
          std::log((stats.visits + params.cpuct_base) / params.cpuct_base);
  const float puct_mult =
      cpuct * std::sqrt(static_cast<float>(
                  std::max<uint64_t>(1, completed_children_visits)));
  const float node_q = StickyQ(stats, params);
  const float fpu = [&]() {
    if (params.fpu_strategy == FpuStrategy::kAbsolute) return params.fpu_value;
    const float base_fpu =
        node_q - params.fpu_value * std::sqrt(visited_policy);
    if (params.fpu_loss_prop == 0.0f) return base_fpu;
    return (1.0f - params.fpu_loss_prop) * base_fpu +
           params.fpu_loss_prop * (-1.0f);
  }();
  const bool is_moves_left_active = params.moves_left.ActiveAt(node_q);

  const auto edge_utility = [&](const TriedEdge<Self>& edge) -> float {
    if (edge.stats.visits == 0) return fpu;
    const float q = StickyQ(edge.stats, params);
    if (params.sticky_endgames && edge.stats.bounds.Proven()) return q;
    return is_moves_left_active ? q + params.moves_left.Utility(
                                          edge.stats.M() - 1.0f, stats.M(), q)
                                : q;
  };
  const auto visits_started = [](const TriedEdge<Self>& edge) -> uint32_t {
    return edge.stats.visits + edge.in_flight();
  };

  // Per-edge root smart pruning: skip edges that cannot catch the current best
  // move within `remaining_playouts`. Always keep `protected_best_index`.
  uint64_t min_visits_required = 0;
  size_t protected_best_index = edge_count;
  if (remaining_playouts < std::numeric_limits<uint64_t>::max() &&
      tried_count > 0) {
    protected_best_index = GetBestMoveIndex(node, params);
    const uint64_t best_visits = protected_best_index < tried_count
                                     ? tried[protected_best_index].stats.visits
                                     : 0;
    if (best_visits > remaining_playouts) {
      min_visits_required = best_visits - remaining_playouts;
    }
  }

  // Root-only horizon-parity drift credit: observe root trajectories and
  // precompute leader gating once per root selection. Strictly bypassed when
  // disabled (`beta == 0`) or on non-root nodes (`root_state == nullptr`).
  const bool is_drift_parity_enabled =
      root_state != nullptr && params.drift_parity.is_enabled();
  bool is_drift_credit_eligible = false;
  size_t drift_leader_index = edge_count;
  uint32_t drift_leader_visits_count = 0;
  float drift_leader_q = 0.0f;
  float drift_leader_sigma = 0.0f;
  float drift_leader_gate = 0.0f;
  bool is_any_drift_bonus_applied = false;
  if (is_drift_parity_enabled) {
    root_state->SetLastSelectionDriftActive(false);
    for (size_t i = 0; i < tried_count; ++i) {
      if (tried[i].stats.visits >= RootDriftTracker::kMinHistoryVisitsCount) {
        root_state->ObserveEdge(i, tried[i].stats.visits,
                                StickyQ(tried[i].stats, params));
      }
    }
    const bool is_root_proven =
        params.sticky_endgames && stats.bounds.Proven();
    if (!is_root_proven && tried_count >= 2) {
      drift_leader_index = protected_best_index < edge_count
                               ? protected_best_index
                               : GetBestMoveIndex(node, params);
      if (drift_leader_index < tried_count) {
        const EdgeStats& leader_stats = tried[drift_leader_index].stats;
        const bool is_leader_proven =
            params.sticky_endgames && leader_stats.bounds.Proven();
        if (!is_leader_proven &&
            leader_stats.visits >= RootDriftTracker::kMinHistoryVisitsCount) {
          constexpr float kUncertaintyRef = 0.50f;
          constexpr float kDecisiveQMax = 0.85f;
          constexpr float kDecisiveQRamp = 0.25f;
          drift_leader_visits_count = leader_stats.visits;
          drift_leader_q = StickyQ(leader_stats, params);
          const float wdl_var =
              std::max(0.0f, 1.0f - leader_stats.D() -
                                 drift_leader_q * drift_leader_q);
          drift_leader_sigma = std::sqrt(wdl_var);
          const float uncertainty_gate =
              std::clamp(drift_leader_sigma / kUncertaintyRef, 0.0f, 1.0f);
          const float decisive_gate = std::clamp(
              (kDecisiveQMax - std::abs(drift_leader_q)) / kDecisiveQRamp, 0.0f,
              1.0f);
          drift_leader_gate = uncertainty_gate * decisive_gate;
          is_drift_credit_eligible = drift_leader_gate > 0.0f;
        }
      }
    }
  }

  const auto compute_drift_bonus = [&](size_t edge_index) -> float {
    if (!is_drift_credit_eligible || edge_index == drift_leader_index) {
      return 0.0f;
    }
    const EdgeStats& rival_stats = tried[edge_index].stats;
    if (rival_stats.visits < RootDriftTracker::kMinHistoryVisitsCount ||
        rival_stats.visits >= drift_leader_visits_count ||
        (params.sticky_endgames && rival_stats.bounds.Proven())) {
      return 0.0f;
    }
    const float leader_q_at_rival_depth = root_state->InterpolateQAtVisits(
        drift_leader_index, rival_stats.visits, drift_leader_visits_count,
        drift_leader_q);
    const float raw_drift = drift_leader_q - leader_q_at_rival_depth;
    if (raw_drift <= 0.0f) return 0.0f;

    // Soft-threshold by the finite-sample Monte Carlo noise floor
    // sigma_leaf * sqrt(1/N_rival - 1/N_leader) + delta_min so normal sampling
    // jitter on flat/drawn positions produces strictly zero credit.
    constexpr float kLeafSigmaScale = 0.25f;
    constexpr float kMinDriftDeadzone = 0.015f;
    const float inv_sample_diff = std::max(
        0.0f, 1.0f / static_cast<float>(rival_stats.visits) -
                  1.0f / static_cast<float>(drift_leader_visits_count));
    const float noise_floor =
        kLeafSigmaScale * drift_leader_sigma * std::sqrt(inv_sample_diff) +
        kMinDriftDeadzone;
    const float upward_drift = raw_drift - noise_floor;
    if (upward_drift <= 0.0f) return 0.0f;

    const float rival_q = StickyQ(rival_stats, params);
    const float q_gap = std::max(0.0f, drift_leader_q - rival_q);
    const float gap_margin = params.drift_parity.q_gap_margin;
    if (q_gap >= gap_margin) return 0.0f;
    const float gap_gate =
        std::clamp((gap_margin - q_gap) / (0.5f * gap_margin), 0.0f, 1.0f);
    const float bonus = std::min(
        params.drift_parity.max_bonus,
        params.drift_parity.beta * upward_drift * drift_leader_gate * gap_gate);
    if (bonus > 0.0f) is_any_drift_bonus_applied = true;
    return bonus;
  };

  std::array<float, kMaxEdges> edge_util;
  std::array<float, kMaxEdges> edge_score;
  std::array<uint32_t, kMaxEdges> edge_started_count;
  std::array<uint8_t, kMaxEdges> edge_pick_index;

  const auto compute_score = [&](size_t index) -> float {
    return edge_util[index] +
           puct_mult * static_cast<float>(edges[index].prior) /
               (1.0f + static_cast<float>(edge_started_count[index]));
  };

  // Under StickyEndgames, skip proven-lost edges whenever at least one non-lost
  // edge exists (visiting a proven-lost edge short-circuits at its proven-won
  // child and cannot improve bounds or overtake a non-lost best move).
  const bool exclude_proven_losses =
      params.sticky_endgames &&
      (tried_count < edge_count ||
       absl::c_any_of(tried, [&](const TriedEdge<Self>& edge) {
         return !IsProvenLoss(edge.stats, params);
       }));

  // Edges beyond `tried_count` start with visits == 0 and util == fpu in
  // descending prior order.
  const size_t scan_limit = min_visits_required > 0 ? tried_count : edge_count;

  size_t cached_edge_count = 0;
  const int parent_max_limit = max_limit_io;
  int cur_limit = visits_to_distribute;

  while (cur_limit > 0) {
    float best_score = -std::numeric_limits<float>::infinity();
    size_t best_index = edge_count;
    float best_without_u = -std::numeric_limits<float>::infinity();
    float second_best_score = -std::numeric_limits<float>::infinity();
    size_t second_best_index = edge_count;
    int untried_zero_seen_count = 0;

    for (size_t i = 0; i < scan_limit; ++i) {
      if ((min_visits_required > 0 && i != protected_best_index &&
           tried[i].stats.visits < min_visits_required) ||
          (exclude_proven_losses && i < tried_count &&
           IsProvenLoss(tried[i].stats, params))) {
        continue;
      }

      if (i >= cached_edge_count) {
        if (i < tried_count) {
          edge_util[i] = edge_utility(tried[i]);
          if (is_drift_credit_eligible) {
            edge_util[i] += compute_drift_bonus(i);
          }
          edge_started_count[i] = visits_started(tried[i]);
        } else {
          edge_util[i] = fpu;
          edge_started_count[i] = 0;
        }
        edge_score[i] = compute_score(i);
        edge_pick_index[i] = kUnpicked;
        cached_edge_count = i + 1;
      }

      const float score = edge_score[i];
      if (best_index == edge_count || score > best_score) {
        second_best_score = best_score;
        second_best_index = best_index;
        best_score = score;
        best_index = i;
        best_without_u = edge_util[i];
      } else if (second_best_index == edge_count || score > second_best_score) {
        second_best_score = score;
        second_best_index = i;
      }

      // Untried edges share `fpu` and are sorted by PreferOnTie; once we have
      // seen two unstarted untried edges, no later edge can beat second_best.
      if (i >= tried_count && edge_started_count[i] == 0) {
        if (++untried_zero_seen_count >= 2) break;
      }
    }
    assert(best_index < edge_count);

    int new_visits = cur_limit;
    if (second_best_index < edge_count) {
      int estimated_visits_to_change_best = std::numeric_limits<int>::max();
      if (best_without_u < second_best_score) {
        const float n1 =
            static_cast<float>(edge_started_count[best_index]) + 1.0f;
        const float prior = static_cast<float>(edges[best_index].prior);
        const float raw =
            prior * puct_mult / (second_best_score - best_without_u) - n1 +
            1.0f;
        estimated_visits_to_change_best =
            static_cast<int>(std::max(1.0f, std::min(raw, 1.0e9f)));
      }
      max_limit_io = std::min(max_limit_io, estimated_visits_to_change_best);
      new_visits = std::min(cur_limit, estimated_visits_to_change_best);
    }

    cur_limit -= new_visits;

    uint8_t& pick_index = edge_pick_index[best_index];
    uint32_t started_delta = 0;
    if (pick_index != kUnpicked) {
      BatchEdgePick& pick = picks_out[pick_index];
      pick.visit_count += new_visits;
      if (pick.kind != BatchPickKind::kDescend) {
        // Collision on an unvisited edge we already claimed in this loop:
        // absorb all remaining visits rather than spraying weak siblings.
        pick.visit_count += cur_limit;
        cur_limit = 0;
      } else {
        started_delta = static_cast<uint32_t>(new_visits);
      }
    } else {
      const bool is_visited =
          best_index < tried_count && tried[best_index].stats.visits > 0;
      const bool is_unstarted =
          best_index >= tried_count || tried[best_index].in_flight() == 0;
      BatchPickKind kind = BatchPickKind::kDescend;
      int visit_count = new_visits;
      if (is_visited) {
        started_delta = static_cast<uint32_t>(new_visits);
      } else if (is_unstarted) {
        // Unvisited edge, not yet in flight: GameGraph reserves 1 for the leaf;
        // remaining `new_visits - 1` convert into a collision on ancestors.
        kind = BatchPickKind::kVisitUnvisited;
        started_delta = 1;
      } else {
        // Unvisited edge already in flight: absorb all remaining visits as a
        // collision without adding in_flight to this edge.
        kind = BatchPickKind::kCollision;
        visit_count += cur_limit;
        cur_limit = 0;
        if (visit_count == visits_to_distribute) {
          max_limit_io = parent_max_limit;
        }
      }
      pick_index = static_cast<uint8_t>(picks_out.size());
      picks_out.push_back(BatchEdgePick{
          .edge_index = static_cast<uint16_t>(best_index),
          .move = edges[best_index].move,
          .visit_count = visit_count,
          .kind = kind,
      });
    }

    if (cur_limit > 0) {
      edge_started_count[best_index] += started_delta;
      edge_score[best_index] = compute_score(best_index);
    }
  }

  if (is_drift_parity_enabled && is_any_drift_bonus_applied) {
    root_state->SetLastSelectionDriftActive(true);
  }

  if (picks_out.size() > 1) {
    absl::c_sort(picks_out, [](const BatchEdgePick& a, const BatchEdgePick& b) {
      if (a.visit_count != b.visit_count) return a.visit_count > b.visit_count;
      return a.edge_index < b.edge_index;
    });
  }
}

template <typename Self>
std::optional<VisitValue> PuctPolicy<Self>::GetProvenNodeValue(
    const Node<Self>& node, const Params& params) {
  const GameResultBounds& bounds = node.stats.bounds;
  if (!params.sticky_endgames || !bounds.Proven()) return std::nullopt;
  return ProvenVisitValue(bounds);
}

template <typename Self>
size_t PuctPolicy<Self>::GetBestMoveIndex(const Node<Self>& node,
                                          const Params& params) {
  const auto edges = node.edges();
  const auto tried = node.tried();
  assert(!edges.empty());
  const auto rank = [&](const LegalEdge& edge) {
    const size_t i = static_cast<size_t>(&edge - edges.data());
    const EdgeStats s = i < tried.size() && tried[i].stats.visits > 0
                            ? tried[i].stats
                            : EdgeStats{};
    const int outcome =
        params.sticky_endgames && s.bounds.Proven() ? s.bounds.lower : 0;
    return std::tuple(outcome, -outcome * s.bounds.plies, s.visits,
                      StickyQ(s, params));
  };
  // Untried edges share empty stats and are sorted by PreferOnTie, so the first
  // one ties all later ones and wins the tie.
  const std::span candidates(edges.data(),
                             std::min(tried.size() + 1, edges.size()));
  return static_cast<size_t>(
      absl::c_max_element(candidates,
                          [&](const LegalEdge& a, const LegalEdge& b) {
                            return rank(a) < rank(b);
                          }) -
      candidates.begin());
}

template <typename Self>
void PuctPolicy<Self>::FillThinkingInfo(const Node<Self>& node,
                                        const Params& params,
                                        ThinkingInfo& info) {
  const NodeStats& stats = node.stats;
  if (!stats.visits) return;
  const std::optional<VisitValue> proven = GetProvenNodeValue(node, params);
  const float q = StickyQ(stats, params);
  const float d = proven ? proven->d : stats.D();
  info.wdl = WdlFromValue(q, d);
  const GameResultBounds& bounds = stats.bounds;
  // A terminal root (0 plies) has no move to show a mate for.
  if (proven && bounds.lower != 0 && bounds.plies > 0) {
    // UCI counts mates in moves, negative when the side to move is mated.
    info.mate =
        bounds.lower == 1 ? (bounds.plies + 1) / 2 : -(bounds.plies / 2);
    info.score.reset();
  } else {
    info.mate.reset();
    info.score = CentipawnsFromQ(q);
  }
}

template <typename Self>
NodeSummary PuctPolicy<Self>::MakeNodeSummary(const Node<Self>& node,
                                              const Params& params) {
  const auto edges = node.edges();
  const auto tried = node.tried();
  NodeSummary summary{
      .materialized = true,
      .visits = node.stats.visits,
      .edges = edges.size(),
      .decided = params.sticky_endgames && node.stats.bounds.Proven(),
  };
  if (edges.empty()) return summary;

  const size_t best_index = GetBestMoveIndex(node, params);
  summary.best_move = edges[best_index].move;
  summary.best_edge_visits =
      best_index < tried.size() ? tried[best_index].stats.visits : 0;

  // Under StickyEndgames, proven-lost edges cannot overtake a non-lost best
  // move by gaining visits, so exclude them from smart-pruning contention.
  const auto is_proven_loss = [&](size_t index) {
    return index < tried.size() && IsProvenLoss(tried[index].stats, params);
  };
  const bool exclude_proven_losses = !is_proven_loss(best_index);
  constexpr float kResignThresholdQ = -0.98f;
  size_t proven_losses_count = 0;
  bool has_non_resignable_move = false;
  for (size_t i = 0; i < tried.size(); ++i) {
    const bool is_loss = is_proven_loss(i);
    if (is_loss) {
      ++proven_losses_count;
    } else if (tried[i].stats.visits > 0 &&
               StickyQ(tried[i].stats, params) > kResignThresholdQ) {
      has_non_resignable_move = true;
    }
    if (i == best_index || (exclude_proven_losses && is_loss)) {
      continue;
    }
    summary.second_edge_visits =
        std::max<uint64_t>(summary.second_edge_visits, tried[i].stats.visits);
  }
  // Match classic/dag_classic (stoppers.cc): stop immediately on a proven win,
  // all moves proven losses, or a single surviving non-losing move that has
  // been visited and is above the resign threshold. Do not stop early on a
  // proven draw when 2+ non-losing moves remain.
  const bool is_win_found = node.stats.bounds.lower == 1;
  const bool is_all_lost =
      node.stats.bounds.upper == -1 || proven_losses_count == edges.size();
  const bool is_single_viable_non_loss =
      edges.size() == proven_losses_count + 1 && has_non_resignable_move;
  summary.decided = params.sticky_endgames &&
                    (is_win_found || is_all_lost || is_single_viable_non_loss);

  summary.tried_edges.reserve(tried.size());
  for (const auto& edge : tried) {
    const bool is_proven = params.sticky_endgames && edge.stats.bounds.Proven();
    const float wl = is_proven ? static_cast<float>(edge.stats.bounds.lower)
                               : edge.stats.Q();
    const float d = is_proven ? (edge.stats.bounds.lower == 0 ? 1.0f : 0.0f)
                              : edge.stats.D();
    summary.tried_edges.push_back(
        {.visits = edge.stats.visits,
         .wl = wl,
         .d = d,
         .is_proven_loss = IsProvenLoss(edge.stats, params)});
  }
  return summary;
}

template <typename Self>
GameResultBounds PuctPolicy<Self>::ComputeBoundsFromEdges(
    const Node<Self>& node) {
  const auto tried_edges = node.tried();
  GameResultBounds bounds{
      .lower = -1,
      .upper = static_cast<int8_t>(
          tried_edges.size() < node.edges().size() ? 1 : -1)};
  for (const auto& tried : tried_edges) {
    bounds.lower = std::max(bounds.lower, tried.stats.bounds.lower);
    bounds.upper = std::max(bounds.upper, tried.stats.bounds.upper);
  }
  if (bounds.lower == 1) {
    // A win takes the shortest winning edge.
    bounds.plies = 255;
    for (const auto& tried : tried_edges) {
      if (tried.stats.bounds.lower == 1) {
        bounds.plies = std::min(bounds.plies, tried.stats.bounds.plies);
      }
    }
  } else if (bounds.upper == -1) {
    // A loss takes the longest one.
    for (const auto& tried : tried_edges) {
      bounds.plies = std::max(bounds.plies, tried.stats.bounds.plies);
    }
  }
  return bounds;
}

}  // namespace lczero::lc5

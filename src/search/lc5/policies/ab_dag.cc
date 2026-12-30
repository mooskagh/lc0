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

#include "search/lc5/policies/ab_dag.h"

#include <absl/algorithm/container.h>

#include <algorithm>
#include <array>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <tuple>
#include <vector>

#include "search/lc5/policies/policy_algorithm.h"
#include "search/lc5/policies/puct.h"
#include "search/lc5/policies/registry.h"

namespace lczero::lc5 {
namespace {

constexpr float kBoundEps = 1e-5f;
constexpr float kMinSpecPriorRatio = 0.05f;

const OptionId kAbLmrK0{
    "ab-lmr-k0", "AbLmrK0",
    "Number of top-prior moves exempt from Policy-LMR reduction in ab-dag."};
const OptionId kAbLmrRho{
    "ab-lmr-rho", "AbLmrRho",
    "Prior-ratio logarithmic base for Policy-LMR in ab-dag (<= 1 disables)."};
const OptionId kAbLmrMax{
    "ab-lmr-max", "AbLmrMax",
    "Maximum Policy-LMR depth reduction in plies for ab-dag."};
const OptionId kAbPruneEps{
    "ab-prune-eps", "AbPruneEps",
    "Policy pruning tail epsilon in ab-dag: skip moves past cumulative prior "
    "1 - eps after AbPruneMinMoves (<= 0 disables)."};
const OptionId kAbPruneMinMoves{
    "ab-prune-min-moves", "AbPruneMinMoves",
    "Minimum number of top-prior moves kept before ab-dag policy pruning."};
const OptionId kAbSpecWidth{
    "ab-spec-width", "AbSpecWidth",
    "Maximum number of speculative YBWC sibling branches opened in ab-dag."};
const OptionId kAbSpecExpand{
    "ab-spec-expand", "AbSpecExpand",
    "Number of top children submitted together on new node expansion in "
    "ab-dag."};
const OptionId kAbAspiration{
    "ab-aspiration", "AbAspiration",
    "Initial root aspiration half-window in ab-dag (<= 0 disables)."};
const OptionId kAbMaxDepth{
    "ab-max-depth", "AbMaxDepth",
    "Maximum iterative-deepening depth for ab-dag (0 = unlimited)."};

uint64_t MixHash(uint64_t h, uint64_t x) {
  h ^= x + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
  return h;
}

uint64_t EdgePathKey(uint64_t parent_path_hash, uint16_t edge_index) {
  return MixHash(parent_path_hash, static_cast<uint64_t>(edge_index) + 1ull);
}

struct NodeBoundsResult {
  float lo = -1.0f;
  float hi = 1.0f;
  uint8_t best_edge_index = AbNodeStats::kNoBestEdge;
  bool is_rep_dependent = false;
};

struct EdgeView {
  float lo = -1.0f;
  float hi = 1.0f;
  int8_t req_depth = 0;
  bool is_valid = false;
  bool is_rep = false;
};

EdgeView InspectEdge(const Node<AbDag>& node, size_t edge_index, int8_t depth,
                     const AbDag::Params& params,
                     const AbDag::DescentContext* ctx) {
  const int8_t reduction = AbDag::PolicyLmrReduction(node, edge_index, params);
  const int8_t req_depth = static_cast<int8_t>(
      std::max(0, static_cast<int>(depth) - 1 - static_cast<int>(reduction)));

  EdgeView view{.lo = -1.0f,
                .hi = 1.0f,
                .req_depth = req_depth,
                .is_valid = false,
                .is_rep = false};

  if (ctx != nullptr && ctx->gatherer_state != nullptr &&
      !ctx->gatherer_state->IsEmpty()) {
    if (const auto rep = ctx->gatherer_state->Find(
            ctx->path_hash, static_cast<uint16_t>(edge_index))) {
      if (rep->depth >= req_depth) {
        view.lo = rep->lo;
        view.hi = rep->hi;
        view.is_valid = true;
        view.is_rep = true;
        return view;
      }
    }
  }

  const auto tried = node.tried();
  if (edge_index < tried.size()) {
    const AbEdgeStats& es = tried[edge_index].stats;
    if (es.bounds.Proven()) {
      const float exact = static_cast<float>(es.bounds.lower);
      view.lo = exact;
      view.hi = exact;
      view.is_valid = true;
      return view;
    }
    if (es.depth >= req_depth) {
      view.lo = es.lo;
      view.hi = es.hi;
      view.is_valid = true;
    }
  }
  return view;
}

NodeBoundsResult ComputeNodeBounds(const Node<AbDag>& node, int8_t depth,
                                   const AbDag::Params& params,
                                   const AbDag::DescentContext* ctx,
                                   std::optional<size_t> override_edge_index =
                                       std::nullopt,
                                   float override_lo = 0.0f,
                                   float override_hi = 0.0f) {
  if (node.stats.bounds.Proven()) {
    const float exact = static_cast<float>(node.stats.bounds.lower);
    return {.lo = exact, .hi = exact, .is_rep_dependent = false};
  }
  if (depth <= 0 || node.edges().empty()) {
    return {.lo = node.stats.v0, .hi = node.stats.v0, .is_rep_dependent = false};
  }

  const size_t active_count = AbDag::ActiveEdgeCount(node, params);
  float best_lo = -1.0f;
  float best_hi = -1.0f;
  uint8_t best_edge_index = 0;
  bool is_lo_from_rep = false;
  bool is_hi_from_rep = false;

  for (size_t i = 0; i < active_count; ++i) {
    float edge_lo = -1.0f;
    float edge_hi = 1.0f;
    bool is_edge_rep = false;
    if (override_edge_index && i == *override_edge_index) {
      edge_lo = override_lo;
      edge_hi = override_hi;
      is_edge_rep = true;
    } else {
      const EdgeView view = InspectEdge(node, i, depth, params, ctx);
      edge_lo = view.lo;
      edge_hi = view.hi;
      is_edge_rep = view.is_rep;
    }

    if (edge_lo > best_lo) {
      best_lo = edge_lo;
      best_edge_index = static_cast<uint8_t>(i);
      is_lo_from_rep = is_edge_rep;
    } else if (edge_lo == best_lo && !is_edge_rep) {
      is_lo_from_rep = false;
    }

    if (edge_hi > best_hi) {
      best_hi = edge_hi;
      is_hi_from_rep = is_edge_rep;
    } else if (edge_hi == best_hi && !is_edge_rep) {
      is_hi_from_rep = false;
    }
  }

  return {.lo = best_lo,
          .hi = std::max(best_lo, best_hi),
          .best_edge_index = best_edge_index,
          .is_rep_dependent = is_lo_from_rep || is_hi_from_rep};
}

GameResultBounds ComputeBoundsFromEdges(const Node<AbDag>& node) {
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
    bounds.plies = 255;
    for (const auto& tried : tried_edges) {
      if (tried.stats.bounds.lower == 1) {
        bounds.plies = std::min(bounds.plies, tried.stats.bounds.plies);
      }
    }
  } else if (bounds.upper == -1) {
    for (const auto& tried : tried_edges) {
      bounds.plies = std::max(bounds.plies, tried.stats.bounds.plies);
    }
  }
  return bounds;
}

void TightenEdgeBounds(Node<AbDag>& node, AbEdgeStats& edge_stats,
                       const GameResultBounds& bounds) {
  assert(!node.edges().empty());
  const GameResultBounds tightened = edge_stats.bounds.Tighten(bounds);
  if (edge_stats.bounds != tightened) {
    edge_stats.bounds = tightened;
    node.stats.bounds = ComputeBoundsFromEdges(node);
  }
}

int8_t InferNodeDepth(const Node<AbDag>& node, int8_t child_depth,
                      int8_t reduction) {
  const int d_max = std::min<int>(
      AbDag::kMaxDepth,
      static_cast<int>(child_depth) + 1 + static_cast<int>(reduction));
  if (child_depth > 0 || reduction == 0) {
    return static_cast<int8_t>(d_max);
  }
  // When a reduced edge returned from depth 0 (horizon), the true node depth
  // lies in [1, 1 + reduction]. Estimate it from edge 0 (which has R_0 == 0)
  // and `completed_depth + 1`.
  const auto tried = node.tried();
  int top_d = (!tried.empty() && tried[0].stats.depth >= 0)
                  ? static_cast<int>(tried[0].stats.depth) + 1
                  : 1;
  top_d = std::max(top_d, static_cast<int>(node.stats.completed_depth) + 1);
  return static_cast<int8_t>(std::clamp(top_d, 1, d_max));
}

int8_t RequiredChildDepth(const Node<AbDag>& node, size_t edge_index,
                          int8_t node_depth, const AbDag::Params& params) {
  const int8_t reduction = AbDag::PolicyLmrReduction(node, edge_index, params);
  return static_cast<int8_t>(std::max(
      0, static_cast<int>(node_depth) - 1 - static_cast<int>(reduction)));
}

size_t GetBestMoveIndex(const Node<AbDag>& node, const AbDag::Params& params) {
  const auto edges = node.edges();
  const auto tried = node.tried();
  assert(!edges.empty());

  const size_t active_count = AbDag::ActiveEdgeCount(node, params);
  const size_t scan_count =
      std::min(edges.size(), std::max(active_count, tried.size()));

  // Always prefer the shortest proven win if any tried edge is proven won.
  size_t best_win_index = edges.size();
  uint8_t best_win_plies = 255;
  bool has_non_loss = tried.size() < edges.size();
  for (size_t i = 0; i < tried.size(); ++i) {
    const GameResultBounds& b = tried[i].stats.bounds;
    if (b.Proven() && b.lower == 1) {
      if (best_win_index == edges.size() || b.plies < best_win_plies) {
        best_win_index = i;
        best_win_plies = b.plies;
      }
    }
    if (!b.Proven() || b.lower >= 0) {
      has_non_loss = true;
    }
  }
  if (best_win_index < edges.size()) return best_win_index;

  // Preserve the PV move from the last completed depth mid-iteration so
  // temporary `lo = -1.0` resets on the PV edge while searching `D_complete + 1`
  // never cause a blunder; only switch if another edge proves a strictly better
  // lower bound at the new depth (or if the saved PV edge is now a proven loss).
  const uint8_t saved_pv = node.stats.best_edge_index;
  if (saved_pv < edges.size() && node.stats.completed_depth >= 1) {
    const bool is_pv_proven_loss =
        saved_pv < tried.size() && tried[saved_pv].stats.bounds.Proven() &&
        tried[saved_pv].stats.bounds.lower < 0;
    if (!is_pv_proven_loss || !has_non_loss) {
      const int8_t next_depth = static_cast<int8_t>(std::min<int>(
          AbDag::kMaxDepth, static_cast<int>(node.stats.completed_depth) + 1));
      const int8_t pv_req_next =
          RequiredChildDepth(node, saved_pv, next_depth, params);
      float best_lo = node.stats.completed_value;
      if (saved_pv < tried.size() &&
          tried[saved_pv].stats.depth >= pv_req_next &&
          tried[saved_pv].stats.lo > -1.0f + kBoundEps) {
        best_lo = tried[saved_pv].stats.lo;
      }
      size_t best_index = saved_pv;
      for (size_t i = 0; i < tried.size(); ++i) {
        if (i == saved_pv) continue;
        const AbEdgeStats& es = tried[i].stats;
        if (es.bounds.Proven() && es.bounds.lower < 0 && has_non_loss) continue;
        const int8_t req_next = RequiredChildDepth(node, i, next_depth, params);
        if (es.depth >= req_next && es.lo > best_lo + kBoundEps) {
          best_lo = es.lo;
          best_index = i;
        }
      }
      return best_index;
    }
  }

  size_t best_index = 0;
  const auto rank = [&](size_t index) {
    const bool is_tried = index < tried.size();
    const AbEdgeStats es = is_tried ? tried[index].stats : AbEdgeStats{};
    const int outcome =
        es.bounds.Proven() ? static_cast<int>(es.bounds.lower) : 0;
    const int plies_key = -outcome * static_cast<int>(es.bounds.plies);
    const int is_searched = (es.depth >= 0 || es.bounds.Proven()) ? 1 : 0;
    const float lo =
        es.bounds.Proven() ? static_cast<float>(es.bounds.lower) : es.lo;
    const float hi =
        es.bounds.Proven() ? static_cast<float>(es.bounds.lower) : es.hi;
    return std::tuple(outcome, plies_key, is_searched, lo, es.depth, hi,
                      es.visits, -static_cast<int>(index));
  };

  auto best_key = rank(0);
  for (size_t i = 1; i < scan_count; ++i) {
    const auto key = rank(i);
    if (key > best_key) {
      best_key = key;
      best_index = i;
    }
  }
  return best_index;
}

}  // namespace

void AbDagParams::Populate(OptionsParser* options) {
  const AbDagParams defaults;
  options->Add<IntOption>(kAbLmrK0, 1, 64) = defaults.lmr_k0;
  options->Add<FloatOption>(kAbLmrRho, 1.0f, 100.0f) = defaults.lmr_rho;
  options->Add<IntOption>(kAbLmrMax, 0, 16) = defaults.lmr_max;
  options->Add<FloatOption>(kAbPruneEps, 0.0f, 0.5f) = defaults.prune_eps;
  options->Add<IntOption>(kAbPruneMinMoves, 1, 255) = defaults.prune_min_moves;
  options->Add<IntOption>(kAbSpecWidth, 0, 32) = defaults.spec_width;
  options->Add<IntOption>(kAbSpecExpand, 1, 16) = defaults.spec_expand;
  options->Add<FloatOption>(kAbAspiration, 0.0f, 2.0f) = defaults.aspiration;
  options->Add<IntOption>(kAbMaxDepth, 0, 64) = defaults.max_depth;
}

AbDagParams AbDagParams::FromOptions(const OptionsDict& options,
                                     const BackendAttributes& /*backend*/) {
  return {
      .lmr_k0 = options.Get<int>(kAbLmrK0),
      .lmr_rho = options.Get<float>(kAbLmrRho),
      .lmr_max = options.Get<int>(kAbLmrMax),
      .prune_eps = options.Get<float>(kAbPruneEps),
      .prune_min_moves = options.Get<int>(kAbPruneMinMoves),
      .spec_width = options.Get<int>(kAbSpecWidth),
      .spec_expand = options.Get<int>(kAbSpecExpand),
      .aspiration = options.Get<float>(kAbAspiration),
      .max_depth = options.Get<int>(kAbMaxDepth),
  };
}

void AbDag::GathererState::Record(uint64_t parent_path_hash,
                                  uint16_t edge_index, float lo, float hi,
                                  int8_t depth) {
  const uint64_t key = EdgePathKey(parent_path_hash, edge_index);
  auto& entry = path_rep_bounds[key];
  if (depth > entry.depth) {
    entry = {.lo = lo, .hi = hi, .depth = depth};
  } else if (depth == entry.depth) {
    const float new_lo = std::max(entry.lo, lo);
    const float new_hi = std::min(entry.hi, hi);
    if (new_lo <= new_hi + kBoundEps) {
      entry.lo = std::min(new_lo, new_hi);
      entry.hi = std::max(new_lo, new_hi);
    } else {
      entry.lo = lo;
      entry.hi = hi;
    }
  }
}

std::optional<AbDag::PathBound> AbDag::GathererState::Find(
    uint64_t parent_path_hash, uint16_t edge_index) const {
  const auto it = path_rep_bounds.find(EdgePathKey(parent_path_hash, edge_index));
  if (it == path_rep_bounds.end()) return std::nullopt;
  return it->second;
}

void AbDag::InitRootFrameContext(DescentContext& ctx, NodeKey root_key,
                                 GathererState& gatherer_state) {
  ctx.is_root = true;
  ctx.incoming_edge_index = 0;
  ctx.path_hash = root_key.hash;
  ctx.parent_path_hash = 0;
  ctx.gatherer_state = &gatherer_state;
}

AbDag::DescentContext AbDag::MakeRootContext(const Node<AbDag>& root,
                                             const Params& params,
                                             const DescentContext& base_ctx) {
  DescentContext ctx = base_ctx;
  const int max_depth =
      params.max_depth > 0
          ? std::min<int>(params.max_depth, static_cast<int>(kMaxDepth))
          : static_cast<int>(kMaxDepth);
  int target_depth = std::max(1, static_cast<int>(root.stats.completed_depth) + 1);
  if (target_depth > max_depth) target_depth = max_depth;
  ctx.depth = static_cast<int8_t>(target_depth);

  // Full window if aspiration is disabled or no prior completed depth >= 1.
  if (params.aspiration <= 0.0f || root.stats.completed_depth < 1) {
    ctx.alpha = -1.0f;
    ctx.beta = 1.0f;
    return ctx;
  }

  const float v_prev = std::clamp(root.stats.completed_value, -1.0f, 1.0f);
  const NodeBoundsResult bounds =
      ComputeNodeBounds(root, ctx.depth, params, &ctx);

  float half_low = params.aspiration;
  float half_high = params.aspiration;
  float alpha = std::max(-1.0f, v_prev - half_low);
  float beta = std::min(1.0f, v_prev + half_high);

  // Widen aspiration window geometrically on fail-low / fail-high without
  // external state, derived purely from current root bounds at `ctx.depth`.
  for (int iter = 0; iter < 16; ++iter) {
    const bool is_fail_high = bounds.lo >= beta - kBoundEps && beta < 1.0f;
    const bool is_fail_low = bounds.hi <= alpha + kBoundEps && alpha > -1.0f;
    if (!is_fail_high && !is_fail_low) break;
    if (is_fail_high) {
      half_high *= 2.0f;
      beta = (v_prev + half_high >= 1.0f - kBoundEps) ? 1.0f
                                                      : v_prev + half_high;
    }
    if (is_fail_low) {
      half_low *= 2.0f;
      alpha = (v_prev - half_low <= -1.0f + kBoundEps) ? -1.0f
                                                       : v_prev - half_low;
    }
  }
  // If very small `AbAspiration` didn't reach full bounds in 16 doublings,
  // snap directly so root never spins on a non-exact aspiration cutoff.
  if (bounds.lo >= beta - kBoundEps) beta = 1.0f;
  if (bounds.hi <= alpha + kBoundEps) alpha = -1.0f;
  if (alpha >= beta - kBoundEps) {
    alpha = -1.0f;
    beta = 1.0f;
  }
  ctx.alpha = alpha;
  ctx.beta = beta;
  return ctx;
}

AbDag::BackupValue AbDag::OnTwoFoldShortCircuit(GathererState& gatherer_state,
                                                const DescentContext& ctx,
                                                const PathStep& incoming_step) {
  const int8_t depth = std::max<int8_t>(0, ctx.depth);
  gatherer_state.Record(ctx.parent_path_hash, incoming_step.edge_index, 0.0f,
                        0.0f, depth);
  return BackupValue{.lo = 0.0f,
                     .hi = 0.0f,
                     .depth = depth,
                     .bounds = {},
                     .is_repetition = true};
}

void AbDag::OnBackupOutOfOrder(GathererState& gatherer_state,
                               const DescentContext& ctx,
                               const BackupValue& backup) {
  if (backup.is_repetition && !ctx.is_root) {
    const int8_t depth = std::max<int8_t>(backup.depth, ctx.depth);
    gatherer_state.Record(ctx.parent_path_hash, ctx.incoming_edge_index,
                          backup.lo, backup.hi, depth);
  }
}

size_t AbDag::ActiveEdgeCount(const Node<AbDag>& node, const Params& params) {
  const auto edges = node.edges();
  const size_t total_count = edges.size();
  if (total_count == 0) return 0;
  if (params.prune_eps <= 0.0f) return total_count;
  const size_t min_moves =
      std::min<size_t>(total_count, static_cast<size_t>(std::max(1, params.prune_min_moves)));
  const float threshold = 1.0f - params.prune_eps;
  float cumulative_prior = 0.0f;
  for (size_t i = 0; i < total_count; ++i) {
    if (i >= min_moves && cumulative_prior >= threshold) {
      return i;
    }
    cumulative_prior += static_cast<float>(edges[i].prior);
  }
  return total_count;
}

int8_t AbDag::PolicyLmrReduction(const Node<AbDag>& node, size_t edge_index,
                                 const Params& params) {
  if (static_cast<int>(edge_index) < params.lmr_k0 || params.lmr_rho <= 1.0f ||
      params.lmr_max <= 0) {
    return 0;
  }
  const auto edges = node.edges();
  if (edges.empty()) return 0;
  const float top_prior = static_cast<float>(edges[0].prior);
  if (top_prior <= 0.0f) return 0;
  const float edge_prior =
      std::max(static_cast<float>(edges[edge_index].prior), 1e-6f);
  if (edge_prior >= top_prior) return 0;
  const float ratio = top_prior / edge_prior;
  const int raw = static_cast<int>(
      std::floor(std::log(ratio) / std::log(params.lmr_rho)));
  return static_cast<int8_t>(std::clamp(raw, 0, params.lmr_max));
}

AbDag::NodeStats AbDag::MakeNodeStats(const NodeEval& eval) {
  NodeStats stats{
      .visits = 1,
      .v0 = std::clamp(eval.leaf.q, -1.0f, 1.0f),
      .completed_value = std::clamp(eval.leaf.q, -1.0f, 1.0f),
      .d0_q16 = 0,
      .best_edge_index = AbNodeStats::kNoBestEdge,
      .completed_depth = 0,
      .bounds = {},
  };
  stats.SetD0(eval.leaf.d);
  if (IsExact(eval.terminal)) {
    stats.bounds = GameResultBounds::Exact(eval.leaf.q, eval.leaf.m);
    stats.completed_value = static_cast<float>(stats.bounds.lower);
  }
  return stats;
}

AbDag::BackupValue AbDag::MakeInsertedLeafBackup(const VisitValue& value,
                                                 TerminalKind terminal) {
  const float parent_v = std::clamp(-value.q, -1.0f, 1.0f);
  const bool is_exact = IsExact(terminal);
  return {
      .lo = parent_v,
      .hi = parent_v,
      .depth = 0,
      .bounds = is_exact ? GameResultBounds::Exact(value.q, value.m).Parent()
                         : GameResultBounds{},
      .is_repetition = terminal == TerminalKind::kRepetition,
  };
}

AbDag::BackupValue AbDag::BackupTerminal(Node<AbDag>& node) {
  ++node.stats.visits;
  const TerminalKind terminal = node.terminal();
  const VisitValue value = TerminalValue(terminal);
  const float parent_v = std::clamp(-value.q, -1.0f, 1.0f);
  return {
      .lo = parent_v,
      .hi = parent_v,
      .depth = 0,
      .bounds = node.stats.bounds.Parent(),
      .is_repetition = terminal == TerminalKind::kRepetition,
  };
}

std::optional<AbDag::BackupValue> AbDag::TryBackupProven(
    Node<AbDag>& node, const Params& /*params*/) {
  if (!node.stats.bounds.Proven()) return std::nullopt;
  ++node.stats.visits;
  const float parent_v = static_cast<float>(-node.stats.bounds.lower);
  return BackupValue{
      .lo = parent_v,
      .hi = parent_v,
      .depth = 0,
      .bounds = node.stats.bounds.Parent(),
      .is_repetition = false,
  };
}

std::optional<AbDag::BackupValue> AbDag::GetDivergentChildBackup(
    const Node<AbDag>& /*node*/, const EdgeStats& /*incoming_edge_stats*/,
    const Params& /*params*/) {
  // Alpha-beta bounds are depth-scoped and checked in TryShortCircuit.
  return std::nullopt;
}

std::optional<AbDag::BackupValue> AbDag::TryShortCircuit(
    Node<AbDag>& node, const Params& params, const DescentContext& ctx) {
  // Horizon: return static NN evaluation out of order.
  if (ctx.depth <= 0) {
    ++node.stats.visits;
    const float parent_v = std::clamp(-node.stats.v0, -1.0f, 1.0f);
    return BackupValue{
        .lo = parent_v,
        .hi = parent_v,
        .depth = 0,
        .bounds = node.stats.bounds.Parent(),
        .is_repetition = false,
        .is_short_circuit = true,
    };
  }

  const NodeBoundsResult bounds =
      ComputeNodeBounds(node, ctx.depth, params, &ctx);
  const bool is_exact = bounds.hi - bounds.lo <= kBoundEps;
  const bool is_beta_cut = bounds.lo >= ctx.beta - kBoundEps;
  const bool is_alpha_cut = bounds.hi <= ctx.alpha + kBoundEps;
  if (!is_exact && !is_beta_cut && !is_alpha_cut) {
    return std::nullopt;
  }

  ++node.stats.visits;
  // Advance completed_depth/value/best_edge_index on exact resolution.
  // For shared interior nodes, never persist repetition-dependent state;
  // for the root itself, advance so a perpetual-check draw doesn't spin at D
  // and GetBestMove selects the drawing move.
  if (is_exact && (!bounds.is_rep_dependent || ctx.is_root) &&
      ctx.depth >= node.stats.completed_depth) {
    node.stats.completed_depth = ctx.depth;
    node.stats.completed_value = 0.5f * (bounds.lo + bounds.hi);
    if (bounds.best_edge_index < node.edges().size()) {
      node.stats.best_edge_index = bounds.best_edge_index;
    }
  }
  return BackupValue{
      .lo = -bounds.hi,
      .hi = -bounds.lo,
      .depth = ctx.depth,
      .bounds = bounds.is_rep_dependent ? GameResultBounds{}
                                        : node.stats.bounds.Parent(),
      .is_repetition = bounds.is_rep_dependent,
      .is_short_circuit = true,
  };
}

bool AbDag::ApplyTwoFoldRepetition(BackupValue& backup,
                                   float /*parent_moves_left*/,
                                   const Params& /*params*/) {
  if (backup.bounds.Proven()) return false;
  backup = {
      .lo = 0.0f,
      .hi = 0.0f,
      .depth = backup.depth,
      .bounds = {},
      .is_repetition = true,
  };
  return true;
}

void AbDag::PickEdgesForBatch(const Node<AbDag>& node, const Params& params,
                              const DescentContext& ctx,
                              int visits_to_distribute, int& max_limit_io,
                              uint64_t /*remaining_playouts*/,
                              std::vector<BatchEdgePick>& picks_out) {
  const auto edges = node.edges();
  const auto tried = node.tried();
  assert(!edges.empty() && edges.size() <= kMaxEdges);
  assert(visits_to_distribute > 0);
  picks_out.clear();

  const size_t active_count = ActiveEdgeCount(node, params);
  assert(active_count > 0);

  std::array<EdgeView, kMaxEdges> views;
  float l_max1 = -1.0f;
  float l_max2 = -1.0f;
  size_t l_max1_index = active_count;
  bool has_completed_child = false;

  // Identify the PV move for tie-breaking when multiple edges share the same
  // upper bound `u_i`. Prefer the persisted `best_edge_index` from the last
  // completed depth so mid-iteration `lo = -1.0` resets don't drop PV ordering.
  size_t pv_hint_index = node.stats.best_edge_index < active_count
                             ? static_cast<size_t>(node.stats.best_edge_index)
                             : active_count;
  float best_pv_hint = -2.0f;

  for (size_t i = 0; i < active_count; ++i) {
    views[i] = InspectEdge(node, i, ctx.depth, params, &ctx);
    if (views[i].is_valid) {
      has_completed_child = true;
    }
    const float l_i = views[i].lo;
    if (l_i > l_max1) {
      l_max2 = l_max1;
      l_max1 = l_i;
      l_max1_index = i;
    } else if (l_i > l_max2) {
      l_max2 = l_i;
    }
    if (node.stats.best_edge_index >= active_count && i < tried.size() &&
        tried[i].stats.depth >= 0) {
      const float hint = 0.5f * (tried[i].stats.lo + tried[i].stats.hi);
      if (hint > best_pv_hint) {
        best_pv_hint = hint;
        pv_hint_index = i;
      }
    }
  }

  struct Candidate {
    size_t edge_index = 0;
    float alpha_i = -1.0f;
    float u_i = 1.0f;
    int8_t req_depth = 0;
    bool is_visited = false;
    bool is_in_flight_unvisited = false;
    bool is_pv_hint = false;
  };

  std::array<Candidate, kMaxEdges> candidates;
  size_t candidate_count = 0;

  for (size_t i = 0; i < active_count; ++i) {
    const float other_l = (i == l_max1_index) ? l_max2 : l_max1;
    const float alpha_i = std::max(ctx.alpha, other_l);
    const float u_i = views[i].hi;
    const float l_i = views[i].lo;
    if (u_i <= alpha_i + kBoundEps || u_i - l_i <= kBoundEps) {
      continue;
    }
    const bool is_visited = i < tried.size() && tried[i].stats.visits > 0;
    const bool is_in_flight_unvisited =
        !is_visited && i < tried.size() && tried[i].in_flight() > 0;
    candidates[candidate_count++] = Candidate{
        .edge_index = i,
        .alpha_i = alpha_i,
        .u_i = u_i,
        .req_depth = views[i].req_depth,
        .is_visited = is_visited,
        .is_in_flight_unvisited = is_in_flight_unvisited,
        .is_pv_hint = (i == pv_hint_index),
    };
  }

  // Fallback if floating-point edge case left no candidate despite TryShortCircuit
  // not triggering: pick the highest-u active edge.
  if (candidate_count == 0) {
    size_t fallback_index = 0;
    for (size_t i = 1; i < active_count; ++i) {
      if (views[i].hi > views[fallback_index].hi) fallback_index = i;
    }
    const bool is_visited =
        fallback_index < tried.size() && tried[fallback_index].stats.visits > 0;
    const bool is_in_flight_unvisited =
        !is_visited && fallback_index < tried.size() &&
        tried[fallback_index].in_flight() > 0;
    candidates[candidate_count++] = Candidate{
        .edge_index = fallback_index,
        .alpha_i = ctx.alpha,
        .u_i = views[fallback_index].hi,
        .req_depth = views[fallback_index].req_depth,
        .is_visited = is_visited,
        .is_in_flight_unvisited = is_in_flight_unvisited,
        .is_pv_hint = (fallback_index == pv_hint_index),
    };
  }

  // Order candidates: highest upper bound u_i first, then PV hint from prior
  // iteration, then policy order (ascending edge_index).
  auto cand_span = std::span(candidates.data(), candidate_count);
  absl::c_sort(cand_span, [](const Candidate& a, const Candidate& b) {
    if (std::abs(a.u_i - b.u_i) > kBoundEps) return a.u_i > b.u_i;
    if (a.is_pv_hint != b.is_pv_hint) return a.is_pv_hint;
    return a.edge_index < b.edge_index;
  });

  // Determine speculation limit:
  // - Newly expanded / no completed child yet: up to `spec_expand` top moves
  //   so frontier nodes saturate GPU batches.
  // - After eldest brother completed (YBWC open): up to `1 + spec_width`.
  const size_t max_picks = static_cast<size_t>(
      has_completed_child ? (1 + std::max(0, params.spec_width))
                          : std::max(1, params.spec_expand));
  const float top_prior = static_cast<float>(edges[0].prior);

  std::array<const Candidate*, kMaxEdges> selected;
  size_t selected_count = 0;
  const Candidate* first_collision_cand = nullptr;

  for (size_t c_idx = 0;
       c_idx < candidate_count && selected_count < max_picks &&
       static_cast<int>(selected_count) < visits_to_distribute;
       ++c_idx) {
    const Candidate& cand = candidates[c_idx];
    if (cand.is_in_flight_unvisited) {
      if (!first_collision_cand) first_collision_cand = &cand;
      continue;
    }
    // Cap speculative siblings beyond `spec_expand` by prior ratio so we avoid
    // spraying low-prior garbage moves on CUT nodes.
    if (selected_count >= static_cast<size_t>(std::max(1, params.spec_expand)) &&
        top_prior > 0.0f &&
        static_cast<float>(edges[cand.edge_index].prior) <
            top_prior * kMinSpecPriorRatio) {
      continue;
    }
    selected[selected_count++] = &cand;
  }

  // If every candidate within our speculation window is already an in-flight
  // unvisited edge, emit a single collision absorbing all visits.
  if (selected_count == 0) {
    const Candidate& col =
        first_collision_cand ? *first_collision_cand : candidates[0];
    picks_out.push_back(BatchEdgePick{
        .edge_index = static_cast<uint16_t>(col.edge_index),
        .move = edges[col.edge_index].move,
        .visit_count = visits_to_distribute,
        .kind = BatchPickKind::kCollision,
    });
    return;
  }

  // Distribute `visits_to_distribute` across `selected[0 .. selected_count - 1]`
  // while preserving the strict invariant `sum(visit_count) == visits_to_distribute`.
  // Each unvisited pick takes 1 visit (`kVisitUnvisited`); remaining visits go
  // to visited (`kDescend`) picks (weighted toward the primary pick `i*`).
  std::array<int, kMaxEdges> pick_visits;
  size_t visited_picks_count = 0;
  for (size_t s = 0; s < selected_count; ++s) {
    pick_visits[s] = 1;
    if (selected[s]->is_visited) ++visited_picks_count;
  }

  int remaining = visits_to_distribute - static_cast<int>(selected_count);
  if (remaining > 0) {
    if (visited_picks_count > 0) {
      // Give the primary visited pick half of `remaining` first, then spread
      // the rest across all visited picks so parallel subtrees saturate batches.
      for (size_t s = 0; s < selected_count && remaining > 0; ++s) {
        if (selected[s]->is_visited) {
          const int primary_bonus =
              visited_picks_count == 1 ? remaining : (remaining + 1) / 2;
          pick_visits[s] += primary_bonus;
          remaining -= primary_bonus;
          break;
        }
      }
      if (remaining > 0) {
        const int per_visited = remaining / static_cast<int>(visited_picks_count);
        int extra = remaining % static_cast<int>(visited_picks_count);
        for (size_t s = 0; s < selected_count; ++s) {
          if (!selected[s]->is_visited) continue;
          pick_visits[s] += per_visited + (extra > 0 ? 1 : 0);
          if (extra > 0) --extra;
        }
      }
    } else {
      // All selected picks are `kVisitUnvisited` (each reserves 1 leaf). Put
      // leftover visits on pick 0 so `PushPickedChildren` peels them cleanly
      // into ancestor collisions.
      pick_visits[0] += remaining;
    }
  }

  const auto make_child_ctx = [&](const Candidate& cand) -> DescentContext {
    return DescentContext{
        .alpha = -ctx.beta,
        .beta = -cand.alpha_i,
        .depth = cand.req_depth,
        .incoming_edge_index = static_cast<uint16_t>(cand.edge_index),
        .is_root = false,
        .path_hash = EdgePathKey(ctx.path_hash,
                                 static_cast<uint16_t>(cand.edge_index)),
        .parent_path_hash = ctx.path_hash,
        .gatherer_state = ctx.gatherer_state,
    };
  };

  for (size_t s = 0; s < selected_count; ++s) {
    const Candidate& cand = *selected[s];
    picks_out.push_back(BatchEdgePick{
        .edge_index = static_cast<uint16_t>(cand.edge_index),
        .move = edges[cand.edge_index].move,
        .visit_count = pick_visits[s],
        .kind = cand.is_visited ? BatchPickKind::kDescend
                                : BatchPickKind::kVisitUnvisited,
        .child_ctx = make_child_ctx(cand),
    });
  }

  // Keep primary pick `i*` at index 0 (popped first by PushPickedChildren);
  // sort remaining picks by descending visit_count, then ascending edge_index.
  if (picks_out.size() > 2) {
    auto tail = std::span(picks_out).subspan(1);
    absl::c_sort(tail, [](const BatchEdgePick& a, const BatchEdgePick& b) {
      if (a.visit_count != b.visit_count) {
        return a.visit_count > b.visit_count;
      }
      return a.edge_index < b.edge_index;
    });
  }
  max_limit_io = std::min(max_limit_io, visits_to_distribute);
}

AbDag::BackupValue AbDag::BackupThroughEdge(Node<AbDag>& node,
                                            uint16_t edge_index,
                                            const BackupValue& backup,
                                            const Params& params) {
  AbEdgeStats& edge_stats = node.tried_stats(edge_index);
  ++node.stats.visits;
  ++edge_stats.visits;

  const int8_t reduction = PolicyLmrReduction(node, edge_index, params);
  const int8_t d_node = InferNodeDepth(node, backup.depth, reduction);

  // Repetition safety: never store path-dependent repetition draw bounds in
  // shared `GameGraph` TT entries.
  if (backup.is_repetition) {
    const NodeBoundsResult bounds =
        ComputeNodeBounds(node, d_node, params, /*ctx=*/nullptr, edge_index,
                          backup.lo, backup.hi);
    return BackupValue{
        .lo = -bounds.hi,
        .hi = -bounds.lo,
        .depth = d_node,
        .bounds = {},
        .is_repetition = true,
    };
  }

  TightenEdgeBounds(node, edge_stats, backup.bounds);

  // Depth-preferred TT replacement or equal-depth interval tightening.
  // Never overwrite an edge with a completely uninformative [-1, +1] interval.
  // If an incomplete deeper entry was stored via transposition depth overshoot,
  // allow a strictly tighter or exact shallower backup to resolve it so the
  // parent cannot spin on TryShortCircuit.
  const bool is_trivial_backup =
      backup.lo <= -1.0f + kBoundEps && backup.hi >= 1.0f - kBoundEps;
  if (!is_trivial_backup) {
    if (backup.depth > edge_stats.depth) {
      edge_stats.lo = backup.lo;
      edge_stats.hi = backup.hi;
      edge_stats.depth = backup.depth;
    } else if (backup.depth == edge_stats.depth) {
      const float new_lo = std::max(edge_stats.lo, backup.lo);
      const float new_hi = std::min(edge_stats.hi, backup.hi);
      if (new_lo <= new_hi + kBoundEps) {
        edge_stats.lo = std::min(new_lo, new_hi);
        edge_stats.hi = std::max(new_lo, new_hi);
      } else {
        edge_stats.lo = backup.lo;
        edge_stats.hi = backup.hi;
      }
    } else if (backup.is_short_circuit &&
               edge_stats.hi - edge_stats.lo > kBoundEps &&
               (backup.hi - backup.lo <= kBoundEps ||
                backup.lo > edge_stats.lo + kBoundEps ||
                backup.hi < edge_stats.hi - kBoundEps)) {
      edge_stats.lo = backup.lo;
      edge_stats.hi = backup.hi;
      edge_stats.depth = backup.depth;
    }
  }
  if (edge_stats.bounds.Proven()) {
    const float exact = static_cast<float>(edge_stats.bounds.lower);
    edge_stats.lo = exact;
    edge_stats.hi = exact;
  }

  const NodeBoundsResult bounds =
      ComputeNodeBounds(node, d_node, params, /*ctx=*/nullptr);
  if (bounds.hi - bounds.lo <= kBoundEps &&
      d_node >= node.stats.completed_depth) {
    node.stats.completed_depth = d_node;
    node.stats.completed_value = 0.5f * (bounds.lo + bounds.hi);
    if (bounds.best_edge_index < node.edges().size()) {
      node.stats.best_edge_index = bounds.best_edge_index;
    }
  }

  return BackupValue{
      .lo = -bounds.hi,
      .hi = -bounds.lo,
      .depth = d_node,
      .bounds = node.stats.bounds.Parent(),
      .is_repetition = false,
      .is_short_circuit = false,
  };
}

Move AbDag::GetBestMove(const Node<AbDag>& node, const Params& params) {
  return node.edges()[GetBestMoveIndex(node, params)].move;
}

void AbDag::FillThinkingInfo(const Node<AbDag>& node, const Params& /*params*/,
                             ThinkingInfo& info) {
  const NodeStats& stats = node.stats;
  if (stats.visits == 0) {
    info.score.reset();
    info.mate.reset();
    info.wdl.reset();
    return;
  }

  info.depth = std::max(0, static_cast<int>(stats.completed_depth));

  const GameResultBounds& bounds = stats.bounds;
  if (bounds.Proven() && bounds.lower != 0 && bounds.plies > 0) {
    const float exact = static_cast<float>(bounds.lower);
    info.wdl = WdlFromValue(exact, 0.0f);
    info.mate =
        bounds.lower == 1 ? (bounds.plies + 1) / 2 : -(bounds.plies / 2);
    info.score.reset();
    return;
  }

  const float q = std::clamp(
      stats.completed_depth >= 0 ? stats.completed_value : stats.v0, -1.0f,
      1.0f);
  const float d = bounds.Proven()
                      ? (bounds.lower == 0 ? 1.0f : 0.0f)
                      : std::clamp(stats.D0(), 0.0f, 1.0f - std::abs(q));
  info.wdl = WdlFromValue(q, d);
  info.mate.reset();
  info.score = CentipawnsFromQ(q);
}

NodeSummary AbDag::MakeNodeSummary(const Node<AbDag>& node,
                                   const Params& params) {
  const auto edges = node.edges();
  const auto tried = node.tried();
  const bool is_max_depth_done =
      params.max_depth > 0 &&
      static_cast<int>(node.stats.completed_depth) >= params.max_depth;
  NodeSummary summary{
      .materialized = true,
      .visits = node.stats.visits,
      .edges = edges.size(),
      // Smart pruning is disabled for ab-dag by leaving best/second edge visits
      // equal (0), since move choice is bound/depth-based rather than visit-based.
      .best_edge_visits = 0,
      .second_edge_visits = 0,
      .decided = node.stats.bounds.Proven() || is_max_depth_done,
  };
  if (edges.empty()) return summary;

  const size_t best_index = GetBestMoveIndex(node, params);
  summary.best_move = edges[best_index].move;
  summary.tried_edges.reserve(tried.size());
  for (const auto& edge : tried) {
    const float wl = edge.stats.bounds.Proven()
                         ? static_cast<float>(edge.stats.bounds.lower)
                         : (edge.stats.depth >= 0
                                ? 0.5f * (edge.stats.lo + edge.stats.hi)
                                : 0.0f);
    const float d = edge.stats.bounds.Proven()
                        ? (edge.stats.bounds.lower == 0 ? 1.0f : 0.0f)
                        : 0.0f;
    summary.tried_edges.push_back(
        {.visits = edge.stats.visits, .wl = wl, .d = d});
  }
  return summary;
}

REGISTER_LC5_POLICY(AbDag, 80)

}  // namespace lczero::lc5

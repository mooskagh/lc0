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

#include "search/lc5/settings.h"

#include <gtest/gtest.h>

#include "search/lc5/graph/graph.h"
#include "utils/exception.h"

namespace lczero::lc5 {
namespace {

TEST(Lc5SettingsTest, DefaultsResolveAgainstBackend) {
  OptionsParser parser;
  Settings::Populate(&parser);
  Settings settings(parser.GetOptionsDict());
  BackendAttributes attrs{.has_mlh = true,
                          .has_wdl = true,
                          .runs_on_cpu = false,
                          .suggested_num_search_threads = 2,
                          .recommended_batch_size = 64,
                          .maximum_batch_size = 128};
  auto resolved = settings.Resolve(attrs);
  EXPECT_EQ(resolved.threads, 1);
  EXPECT_EQ(resolved.eval_threads, 2);
  EXPECT_EQ(resolved.minibatch_size, 64);
  EXPECT_EQ(resolved.max_active_visits, 128);
  EXPECT_FLOAT_EQ(resolved.active_visits_ratio, 0.001f);
  EXPECT_EQ(resolved.max_collision_visits, 80000);
  EXPECT_EQ(resolved.max_collision_events, 917);
  EXPECT_EQ(resolved.max_collision_visits_scaling_start, 28);
  EXPECT_EQ(resolved.max_collision_visits_scaling_end, 145000);
  EXPECT_FLOAT_EQ(resolved.max_collision_visits_scaling_power, 1.25f);
  EXPECT_FLOAT_EQ(resolved.max_out_of_order_evals_factor, 2.4f);
  EXPECT_EQ(resolved.graph_node_limit, 10'000'000u);
  EXPECT_FLOAT_EQ(resolved.eviction_min_recall, 0.9999f);
  EXPECT_EQ(resolved.node_store, NodeStoreKind::kNone);
  EXPECT_EQ(settings.history_key_length(), 0);

  // Single-stream GPU backend maps Threads=0 and OpenBench's Threads=2 to
  // 1 gatherer + 2 eval threads, while explicit Threads=1 stays single-stream
  // sync and Threads > 2 keeps explicit multi-gatherer counts.
  attrs.suggested_num_search_threads = 1;
  EXPECT_EQ(settings.Resolve(attrs).threads, 1);
  EXPECT_EQ(settings.Resolve(attrs).eval_threads, 2);
  parser.SetUciOption("Threads", "2");
  EXPECT_EQ(Settings(parser.GetOptionsDict()).Resolve(attrs).threads, 1);
  EXPECT_EQ(Settings(parser.GetOptionsDict()).Resolve(attrs).eval_threads, 2);
  parser.SetUciOption("Threads", "1");
  EXPECT_EQ(Settings(parser.GetOptionsDict()).Resolve(attrs).threads, 1);
  EXPECT_EQ(Settings(parser.GetOptionsDict()).Resolve(attrs).eval_threads, 1);
  parser.SetUciOption("Threads", "4");
  EXPECT_EQ(Settings(parser.GetOptionsDict()).Resolve(attrs).threads, 4);
  EXPECT_EQ(Settings(parser.GetOptionsDict()).Resolve(attrs).eval_threads, 2);
}

TEST(Lc5SettingsTest, ParsesEvictionAndNodeStoreSettings) {
  OptionsParser parser;
  Settings::Populate(&parser);
  parser.SetUciOption("Lc5GraphNodeLimit", "5000");
  parser.SetUciOption("Lc5EvictionMinRecall", "0.99");
  parser.SetUciOption("Lc5NodeStore", "memory");
  Settings settings(parser.GetOptionsDict());
  BackendAttributes attrs{.has_mlh = true,
                          .has_wdl = true,
                          .runs_on_cpu = false,
                          .suggested_num_search_threads = 1,
                          .recommended_batch_size = 32,
                          .maximum_batch_size = 64};
  auto resolved = settings.Resolve(attrs);
  EXPECT_EQ(resolved.graph_node_limit, 5000u);
  EXPECT_FLOAT_EQ(resolved.eviction_min_recall, 0.99f);
  EXPECT_EQ(resolved.node_store, NodeStoreKind::kMemory);

  parser.SetUciOption("Lc5GraphNodeLimit", "0");
  parser.SetUciOption("Lc5EvictionMinRecall", "1");
  parser.SetUciOption("Lc5NodeStore", "none");
  resolved = Settings(parser.GetOptionsDict()).Resolve(attrs);
  EXPECT_EQ(resolved.graph_node_limit, 0u);
  EXPECT_FLOAT_EQ(resolved.eviction_min_recall, 1.0f);
  EXPECT_EQ(resolved.node_store, NodeStoreKind::kNone);
}

TEST(Lc5SettingsTest, CapsDefaultMaxActiveVisits) {
  OptionsParser parser;
  Settings::Populate(&parser);
  parser.SetUciOption("EvalThreads", "128");
  Settings settings(parser.GetOptionsDict());
  BackendAttributes attrs{.has_mlh = true,
                          .has_wdl = true,
                          .runs_on_cpu = false,
                          .suggested_num_search_threads = 2,
                          .recommended_batch_size = 1024,
                          .maximum_batch_size = 1024};
  EXPECT_EQ(settings.Resolve(attrs).max_active_visits, kMaxActiveVisitsLimit);
  EXPECT_EQ(kMaxActiveVisitsLimit, 65535);
}

TEST(Lc5SettingsTest, RejectsBatchAboveBackendMaximum) {
  OptionsParser parser;
  Settings::Populate(&parser);
  parser.SetUciOption("MinibatchSize", "129");
  Settings settings(parser.GetOptionsDict());
  BackendAttributes attrs{.has_mlh = true,
                          .has_wdl = true,
                          .runs_on_cpu = true,
                          .suggested_num_search_threads = 1,
                          .recommended_batch_size = 64,
                          .maximum_batch_size = 128};
  EXPECT_THROW(settings.Resolve(attrs), Exception);
}

TEST(Lc5SettingsTest, ExtractsDefaultTimingConfiguration) {
  OptionsParser parser;
  Settings::Populate(&parser);
  Settings settings(parser.GetOptionsDict());

  EXPECT_EQ(settings.time_management().move_overhead_ms, 200);
  EXPECT_FLOAT_EQ(settings.time_management().smart_pruning_factor, 1.33f);
}

TEST(Lc5SettingsTest, ExtractsCustomTimingConfiguration) {
  OptionsParser parser;
  Settings::Populate(&parser);
  parser.SetUciOption("MoveOverheadMs", "100");
  parser.SetUciOption("SmartPruningFactor", "2.0");
  Settings settings(parser.GetOptionsDict());

  EXPECT_EQ(settings.time_management().move_overhead_ms, 100);
  EXPECT_FLOAT_EQ(settings.time_management().smart_pruning_factor, 2.0f);
}

TEST(Lc5SettingsTest, CalculateCollisionsLeftMatchesClassicCurve) {
  OptionsParser parser;
  Settings::Populate(&parser);
  const BackendAttributes attrs{.has_mlh = true,
                                .has_wdl = true,
                                .runs_on_cpu = false,
                                .suggested_num_search_threads = 1,
                                .recommended_batch_size = 64,
                                .maximum_batch_size = 128};
  auto resolved = Settings(parser.GetOptionsDict()).Resolve(attrs);
  EXPECT_EQ(CalculateCollisionsLeft(0, resolved), 1);
  EXPECT_EQ(CalculateCollisionsLeft(28, resolved), 1);
  EXPECT_GT(CalculateCollisionsLeft(5000, resolved), 1);
  EXPECT_LT(CalculateCollisionsLeft(5000, resolved), 80000);
  EXPECT_EQ(CalculateCollisionsLeft(145000, resolved), 80000);
  EXPECT_EQ(CalculateCollisionsLeft(500000, resolved), 80000);

  // Scaling end = 0 disables scaling and returns full max_collision_visits.
  resolved.max_collision_visits_scaling_end = 0;
  EXPECT_EQ(CalculateCollisionsLeft(0, resolved), 80000);
}

}  // namespace
}  // namespace lczero::lc5

int main(int argc, char** argv) {
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}

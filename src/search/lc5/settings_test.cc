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

#include <cstdint>
#include <limits>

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
  EXPECT_EQ(resolved.eval_threads, 2);
  EXPECT_EQ(resolved.minibatch_size, 64);
  EXPECT_EQ(resolved.collision_scaling.max_visits, 4'000);
  EXPECT_EQ(resolved.collision_scaling.scaling_start, 28);
  EXPECT_EQ(resolved.collision_scaling.scaling_end, 145'000);
  EXPECT_FLOAT_EQ(resolved.collision_scaling.scaling_power, 1.25f);
  EXPECT_EQ(resolved.max_collision_events_count, 0);
  EXPECT_EQ(resolved.max_collision_upsize_visits_count, 256);
  EXPECT_FLOAT_EQ(resolved.max_out_of_order_evals_factor, 2.4f);
  EXPECT_EQ(settings.history_key_length(), 0);
}

TEST(Lc5SettingsTest, CollisionScalingMatchesPowerLawCurve) {
  Settings::CollisionScaling scaling{};
  EXPECT_EQ(scaling.MaxVisitsFor(0), 1);
  EXPECT_EQ(scaling.MaxVisitsFor(28), 1);
  EXPECT_EQ(scaling.MaxVisitsFor(145'000), 4'000);
  EXPECT_EQ(scaling.MaxVisitsFor(500'000), 4'000);
  EXPECT_EQ(scaling.MaxVisitsFor(std::numeric_limits<uint64_t>::max()), 4'000);
  // At N=50,000, ((50000 - 28) / (145000 - 28))^1.25 * 3999 + 1 ~= 1056.
  const int at_50k = scaling.MaxVisitsFor(50'000);
  EXPECT_GT(at_50k, 1'000);
  EXPECT_LT(at_50k, 1'120);

  // scaling_end <= 0 disables scaling and returns capped max_visits.
  Settings::CollisionScaling disabled = scaling;
  disabled.scaling_end = 0;
  EXPECT_EQ(disabled.MaxVisitsFor(0), 4'000);
  EXPECT_EQ(disabled.MaxVisitsFor(1), 4'000);
  disabled.scaling_end = -10;
  EXPECT_EQ(disabled.MaxVisitsFor(0), 4'000);

  // Non-positive max_visits still clamps to >= 1 across all branches.
  Settings::CollisionScaling zero_max{};
  zero_max.max_visits = 0;
  EXPECT_EQ(zero_max.MaxVisitsFor(50'000), 1);
  EXPECT_EQ(zero_max.MaxVisitsFor(200'000), 1);
  zero_max.max_visits = -5;
  zero_max.scaling_end = 0;
  EXPECT_EQ(zero_max.MaxVisitsFor(0), 1);

  // Degenerate scaling_start >= scaling_end never divides by non-positive span.
  Settings::CollisionScaling inverted{
      .max_visits = 100, .scaling_start = 50, .scaling_end = 50};
  EXPECT_EQ(inverted.MaxVisitsFor(49), 1);
  EXPECT_EQ(inverted.MaxVisitsFor(50), 100);
  inverted.scaling_start = 100;
  EXPECT_EQ(inverted.MaxVisitsFor(49), 1);
  EXPECT_EQ(inverted.MaxVisitsFor(50), 100);

  // Negative scaling_start clamps start to 0 cleanly.
  Settings::CollisionScaling negative_start{.max_visits = 101,
                                            .scaling_start = -10,
                                            .scaling_end = 100,
                                            .scaling_power = 1.0f};
  EXPECT_EQ(negative_start.MaxVisitsFor(0), 1);
  EXPECT_EQ(negative_start.MaxVisitsFor(50), 51);
}

TEST(Lc5SettingsTest, DefaultGpuEvalThreadsOverlap) {
  OptionsParser parser;
  Settings::Populate(&parser);
  BackendAttributes gpu_single_stream{.has_mlh = true,
                                      .has_wdl = true,
                                      .runs_on_cpu = false,
                                      .suggested_num_search_threads = 1,
                                      .recommended_batch_size = 170,
                                      .maximum_batch_size = 1024};
  // Default (EvalThreads=0) overlaps 2 GPU eval threads.
  EXPECT_EQ(
      Settings(parser.GetOptionsDict()).Resolve(gpu_single_stream).eval_threads,
      2);
  // Explicit EvalThreads=1 stays single-evaluator synchronous.
  parser.SetUciOption("EvalThreads", "1");
  EXPECT_EQ(
      Settings(parser.GetOptionsDict()).Resolve(gpu_single_stream).eval_threads,
      1);
  parser.SetUciOption("EvalThreads", "2");
  EXPECT_EQ(
      Settings(parser.GetOptionsDict()).Resolve(gpu_single_stream).eval_threads,
      2);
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

TEST(Lc5SettingsTest, ExtractsCustomCollisionBudgetOptions) {
  OptionsParser parser;
  Settings::Populate(&parser);
  parser.SetUciOption("MaxCollisionVisits", "2500");
  parser.SetUciOption("MaxCollisionEvents", "48");
  parser.SetUciOption("MaxCollisionUpsizePerEvent", "128");
  Settings settings(parser.GetOptionsDict());
  BackendAttributes attrs{.has_mlh = true,
                          .has_wdl = true,
                          .runs_on_cpu = true,
                          .suggested_num_search_threads = 1,
                          .recommended_batch_size = 32,
                          .maximum_batch_size = 128};
  const auto resolved = settings.Resolve(attrs);
  EXPECT_EQ(resolved.collision_scaling.max_visits, 2500);
  EXPECT_EQ(resolved.max_collision_events_count, 48);
  EXPECT_EQ(resolved.max_collision_upsize_visits_count, 128);
}

}  // namespace
}  // namespace lczero::lc5

int main(int argc, char** argv) {
  testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}

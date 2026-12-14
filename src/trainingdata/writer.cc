/*
  This file is part of Leela Chess Zero.
  Copyright (C) 2018-2021 The LCZero Authors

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

#include "trainingdata/writer.h"

#include "trainingdata/trainingdata.h"
#include "trainingdata/visitdata.h"
#include "utils/exception.h"
#include "utils/filesystem.h"
#include "utils/random.h"

namespace lczero {
namespace {
std::string GetLc0CacheDirectory() {
  std::string user_cache_path = GetUserCacheDirectory();
  if (!user_cache_path.empty()) {
    user_cache_path += "lc0/";
    CreateDirectory(user_cache_path);
  }
  return user_cache_path;
}

}  // namespace

TrainingDataWriter::TrainingDataWriter(int game_id) : fout_(nullptr) {
  static std::string directory =
      GetLc0CacheDirectory() + "data-" + Random::Get().GetString(12);
  // It's fine if it already exists.
  CreateDirectory(directory.c_str());

  std::ostringstream voss;
  voss << directory << '/' << "game_" << std::setfill('0') << std::setw(6)
       << game_id << ".visits.gz";
  filename_ = voss.str();
  visit_filename_ = filename_;
  visit_fout_ = gzopen(visit_filename_.c_str(), "wb");
  if (!visit_fout_) {
    throw Exception("Cannot create gzip file " + visit_filename_);
  }
}

TrainingDataWriter::TrainingDataWriter(std::string filename)
    : filename_(filename) {
  fout_ = gzopen(filename_.c_str(), "wb");
  if (!fout_) throw Exception("Cannot create gzip file " + filename_);
}

void TrainingDataWriter::WriteChunk(const V6TrainingData& data) {
  if (!fout_) return;
  auto bytes_written =
      gzwrite(fout_, reinterpret_cast<const char*>(&data), sizeof(data));
  if (bytes_written != sizeof(data)) {
    throw Exception("Unable to write into " + filename_);
  }
}

void TrainingDataWriter::WriteVisitMove(const VisitMoveData& data) {
  if (!visit_fout_) return;
  VisitMoveHeader header{
      data.root_v,
      data.root_d,
      static_cast<uint8_t>(data.edges.size()),
      static_cast<uint32_t>(data.visits.size()),
  };
  if (gzwrite(visit_fout_, reinterpret_cast<const char*>(&header),
              sizeof(header)) != sizeof(header)) {
    throw Exception("Unable to write into " + visit_filename_);
  }
  if (!data.edges.empty()) {
    const size_t bytes = data.edges.size() * sizeof(VisitEdge);
    if (gzwrite(visit_fout_, reinterpret_cast<const char*>(data.edges.data()),
                bytes) != static_cast<int>(bytes)) {
      throw Exception("Unable to write into " + visit_filename_);
    }
  }
  if (!data.visits.empty()) {
    const size_t bytes = data.visits.size() * sizeof(VisitEntry);
    if (gzwrite(visit_fout_, reinterpret_cast<const char*>(data.visits.data()),
                bytes) != static_cast<int>(bytes)) {
      throw Exception("Unable to write into " + visit_filename_);
    }
  }
}

void TrainingDataWriter::Finalize() {
  if (fout_) {
    gzclose(fout_);
    fout_ = nullptr;
  }
  if (visit_fout_) {
    gzclose(visit_fout_);
    visit_fout_ = nullptr;
  }
}

}  // namespace lczero

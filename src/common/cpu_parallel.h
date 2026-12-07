// Copyright (c) 2026 The mlx-sparse contributors - All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//    http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

namespace mlx_sparse {

struct CpuRange {
  int begin;
  int end;
};

bool spgemm_parallel_enabled();
bool solver_parallel_enabled();
int configured_cpu_worker_count();
int configured_spgemm_worker_count();
int sparse_vector_product_workers(size_t matrix_nnz, size_t vector_nnz,
                                  int vector_length, int independent);
int configured_solver_worker_count();
std::vector<CpuRange> equal_cpu_ranges(int n_items, int partitions);
std::vector<CpuRange> weighted_cpu_ranges(const std::vector<int64_t> &row_work,
                                          int partitions);

constexpr int64_t kCpuTreeReductionMinWork = 1 << 17;

inline bool should_parallelize_cpu_tree_reduction(int workers,
                                                  int64_t estimated_work) {
  return workers > 1 && estimated_work >= kCpuTreeReductionMinWork;
}

template <typename Fn>
void parallel_for_cpu_ranges_indexed(const std::vector<CpuRange> &ranges,
                                     Fn &&fn) {
  if (ranges.empty()) {
    return;
  }
  if (ranges.size() == 1) {
    fn(size_t{0}, ranges[0]);
    return;
  }

  std::atomic<bool> failed{false};
  std::exception_ptr first_exception = nullptr;
  std::vector<std::thread> workers;
  workers.reserve(ranges.size() - 1);

  auto run_range = [&](size_t index, CpuRange range) {
    if (failed.load(std::memory_order_relaxed)) {
      return;
    }
    try {
      fn(index, range);
    } catch (...) {
      bool expected = false;
      if (failed.compare_exchange_strong(expected, true,
                                         std::memory_order_relaxed)) {
        first_exception = std::current_exception();
      }
    }
  };

  // A launch can fail after earlier threads have started. Join those threads
  // before unwinding so their references remain valid.
  try {
    for (size_t i = 1; i < ranges.size(); ++i) {
      workers.emplace_back(run_range, i, ranges[i]);
    }
  } catch (...) {
    failed.store(true, std::memory_order_relaxed);
    for (auto &worker : workers) {
      worker.join();
    }
    throw;
  }
  run_range(size_t{0}, ranges[0]);
  for (auto &worker : workers) {
    worker.join();
  }
  if (first_exception != nullptr) {
    std::rethrow_exception(first_exception);
  }
}

template <typename Fn>
void parallel_for_cpu_ranges(const std::vector<CpuRange> &ranges, Fn &&fn) {
  parallel_for_cpu_ranges_indexed(ranges,
                                  [&](size_t, CpuRange range) { fn(range); });
}

template <typename AccT>
AccT deterministic_tree_reduce(std::vector<AccT> values) {
  if (values.empty()) {
    return AccT{};
  }
  size_t active = values.size();
  while (active > 1) {
    size_t write = 0;
    for (size_t read = 0; read + 1 < active; read += 2) {
      values[write++] = values[read] + values[read + 1];
    }
    if (active % 2 != 0) {
      values[write++] = values[active - 1];
    }
    active = write;
  }
  return values[0];
}

template <typename AccT, typename Fn>
AccT parallel_reduce_cpu_ranges(const std::vector<CpuRange> &ranges, Fn &&fn) {
  if (ranges.empty()) {
    return AccT{};
  }
  if (ranges.size() == 1) {
    return fn(ranges[0]);
  }

  std::vector<AccT> partials(ranges.size(), AccT{});
  parallel_for_cpu_ranges_indexed(ranges, [&](size_t index, CpuRange range) {
    partials[index] = fn(range);
  });
  return deterministic_tree_reduce(std::move(partials));
}

template <typename CountT>
std::vector<CpuRange>
cpu_ranges_for_output_work(const std::vector<CountT> &work,
                           int requested_workers) {
  static_assert(std::is_integral_v<CountT>,
                "work estimates must use an integral type.");
  if (work.empty()) {
    return {};
  }
  if (requested_workers <= 1) {
    return {{0, static_cast<int>(work.size())}};
  }

  std::vector<int64_t> normalized;
  normalized.reserve(work.size());
  bool has_imbalance = false;
  int64_t previous = -1;
  for (const CountT value : work) {
    const int64_t clipped = std::max<int64_t>(0, static_cast<int64_t>(value));
    normalized.push_back(clipped);
    if (previous >= 0 && clipped != previous) {
      has_imbalance = true;
    }
    previous = clipped;
  }

  if (!has_imbalance) {
    return equal_cpu_ranges(static_cast<int>(work.size()), requested_workers);
  }
  return weighted_cpu_ranges(normalized, requested_workers);
}

template <typename IndexT>
std::vector<int64_t> compressed_segment_work(const IndexT *indptr,
                                             int n_segments) {
  static_assert(std::is_integral_v<IndexT>,
                "compressed indptr values must use an integral type.");
  std::vector<int64_t> work(static_cast<size_t>(std::max(n_segments, 0)));
  for (int segment = 0; segment < n_segments; ++segment) {
    const auto begin = static_cast<int64_t>(indptr[segment]);
    const auto end = static_cast<int64_t>(indptr[segment + 1]);
    work[static_cast<size_t>(segment)] = std::max<int64_t>(0, end - begin);
  }
  return work;
}

template <typename IndexT>
std::vector<CpuRange> cpu_ranges_for_compressed_segments(const IndexT *indptr,
                                                         int n_segments,
                                                         int workers) {
  if (n_segments <= 0) {
    return {};
  }
  if (workers <= 1) {
    return {{0, n_segments}};
  }
  return cpu_ranges_for_output_work(compressed_segment_work(indptr, n_segments),
                                    workers);
}

} // namespace mlx_sparse

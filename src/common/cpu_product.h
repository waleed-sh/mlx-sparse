// Copyright (c) 2026 The mlx-sparse contributors - All rights reserved.
// Licensed under the Apache License, Version 2.0 (the "License").

#pragma once

#include "common/cpu_parallel.h"
#include <functional>
#include <limits>

namespace mlx_sparse {

// Integer settings request a fixed partition count. Auto treats the resolved
// runtime count as a ceiling. independent limits both to actual output owners.
int cpu_product_workers(size_t nnz, int64_t segments, int width, int batches,
                        int64_t independent);
void run_cpu_product_tasks(int count, const std::function<void(int)> &fn);

inline int64_t product_cut(int64_t total, int part, int count) {
  return (total / count) * part + (total % count) * part / count;
}

template <typename Fn>
void for_product_ranges(int items, int workers, Fn &&fn) {
  if (workers == 1) {
    fn(CpuRange{0, items});
    return;
  }
  run_cpu_product_tasks(workers, [&](int part) {
    fn(CpuRange{static_cast<int>(product_cut(items, part, workers)),
                static_cast<int>(product_cut(items, part + 1, workers))});
  });
}

// The compressed pointers are already a prefix sum. Adding the row number
// accounts for writing empty rows. Repeat this prefix logically across batches.
// Each cut is a binary search and a row's arithmetic stays on one worker.
template <typename I, typename Fn>
void for_csr_product_rows(const I *ptr, int rows, int batches, int workers,
                          Fn &&fn) {
  if (rows == 0 || batches == 0) {
    return;
  }
  if (workers == 1) {
    for (int batch = 0; batch < batches; ++batch) {
      fn(batch, 0, rows);
    }
    return;
  }

  const int64_t batch_work = static_cast<int64_t>(ptr[rows]) + rows;
  // Long memory-bound partitions finish at different times on heterogeneous
  // cores. Give available workers another whole-row chunk as they finish.
  const int per_worker = static_cast<int>(std::clamp(
      static_cast<double>(batch_work) * batches / (workers * 16384.0), 1.0,
      8.0));
  const int chunks = static_cast<int>(std::min<int64_t>(
      {static_cast<int64_t>(workers) * per_worker,
       static_cast<int64_t>(rows) * batches, std::numeric_limits<int>::max()}));
  auto cut = [&](int part) {
    const int64_t numerator = static_cast<int64_t>(batches) * part;
    const int batch = static_cast<int>(numerator / chunks);
    const int64_t target = product_cut(batch_work, numerator % chunks, chunks);
    int lo = 0, hi = rows;
    while (lo < hi) {
      const int mid = lo + (hi - lo) / 2;
      if (static_cast<int64_t>(ptr[mid]) + mid < target) {
        lo = mid + 1;
      } else {
        hi = mid;
      }
    }
    return std::pair{batch, lo};
  };
  auto compute = [&](int part) {
    auto [batch, first] = cut(part);
    const auto [last_batch, last] = cut(part + 1);
    for (; batch < last_batch; ++batch) {
      if (first < rows) {
        fn(batch, first, rows);
      }
      first = 0;
    }
    if (first < last) {
      fn(batch, first, last);
    }
  };
  if (chunks == workers) {
    run_cpu_product_tasks(workers, compute);
  } else {
    std::atomic<int64_t> next{workers};
    run_cpu_product_tasks(workers, [&](int part) {
      compute(part);
      for (auto i = next.fetch_add(1, std::memory_order_relaxed); i < chunks;
           i = next.fetch_add(1, std::memory_order_relaxed)) {
        compute(static_cast<int>(i));
      }
    });
  }
}

} // namespace mlx_sparse

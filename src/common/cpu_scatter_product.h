// Copyright (c) 2026 The mlx-sparse contributors - All rights reserved.
// Licensed under the Apache License, Version 2.0 (the "License").

#pragma once

#include "common/common.h"
#include "common/cpu_product.h"
#include <array>
#include <bit>
#include <memory>
#include <new>

namespace mlx_sparse {

// Keep low-precision accumulation in float until the entire output row is
// complete. Each call initializes and writes only the rows it owns.
template <typename T, typename Fn>
void scatter_output_rows(T *out, CpuRange rows, int width, Fn &&accumulate) {
  using AccT = typename Accumulator<T>::Type;
  const size_t size = static_cast<size_t>(rows.end - rows.begin) * width;
  if (!size) {
    return;
  }
  auto *dest = out + static_cast<size_t>(rows.begin) * width;
  if constexpr (std::is_same_v<T, AccT>) {
    std::fill_n(dest, size, T{});
    accumulate(dest);
  } else {
    std::vector<AccT> values(size, Accumulator<T>::zero());
    accumulate(values.data());
    std::transform(values.begin(), values.end(), dest, Accumulator<T>::cast);
  }
}

template <typename T, typename AccT>
inline void scatter_product_lanes(AccT *dest, T value, const T *rhs,
                                  int width) {
  if (width == 1) {
    *dest += multiply_accumulate<T>(value, *rhs);
  } else {
    for (int k = 0; k < width; ++k) {
      dest[k] += multiply_accumulate<T>(value, rhs[k]);
    }
  }
}

template <bool Checked, typename T, typename I>
void csc_vector_scatter(const T *data, const I *indices, const I *ptr,
                        const T *rhs, T *out, int rows, int cols) {
  scatter_output_rows(out, {0, rows}, 1, [&](auto *accum) {
    for (int col = 0; col < cols; ++col) {
      const T value = rhs[col];
      const I end = ptr[col + 1];
      for (I p = ptr[col]; p < end; ++p) {
        const I row = indices[p];
        if (!Checked || sparse_index_in_range(row, rows)) {
          accum[row] += multiply_accumulate<T>(data[p], value);
        }
      }
    }
  });
}

// With long stretches of empty columns, decode the column numbers once for
// the whole batch. A batch then reads one contiguous stream of stored entries.
template <int Width, typename T, typename I>
void wide_csc_batch(const T *data, const I *indices, const I *ptr, const T *rhs,
                    T *out, int rows, int cols, size_t nnz, int batches,
                    int workers, int *column) {
  // Keep a dominant row's accumulation chain in a register. The sample
  // selects the specialization. Every actual coordinate is still checked.
  I hot = indices[0];
  int balance = 0;
  for (int i = 0; i < 32; ++i) {
    const I row = indices[product_cut(nnz - 1, i, 32)];
    if (balance == 0) {
      hot = row;
    }
    balance += row == hot ? 1 : -1;
  }
  if (rows == 1) {
    hot = 0;
  }
  const bool use_hot =
      rows == 1 || (balance >= 16 && sparse_index_in_range(hot, rows));
  for_product_ranges(cols, workers, [&](CpuRange range) {
    for (int col = range.begin; col < range.end; ++col) {
      for (I p = ptr[col]; p < ptr[col + 1]; ++p) {
        column[p] = col;
      }
    }
  });
  for_product_ranges(batches, workers, [&](CpuRange range) {
    for (int batch = range.begin; batch < range.end; ++batch) {
      const auto *x = rhs + static_cast<size_t>(batch) * cols * Width;
      auto *y = out + static_cast<size_t>(batch) * rows * Width;
      scatter_output_rows(y, {0, rows}, Width, [&](auto *accum) {
        if (use_hot) {
          std::array<typename Accumulator<T>::Type, Width> sums{};
          for (size_t p = 0; p < nnz; ++p) {
            const I row = indices[p];
            const auto *v = x + static_cast<size_t>(column[p]) * Width;
            if (row == hot) {
              scatter_product_lanes(sums.data(), data[p], v, Width);
            } else if (sparse_index_in_range(row, rows)) {
              scatter_product_lanes(accum + static_cast<size_t>(row) * Width,
                                    data[p], v, Width);
            }
          }
          std::copy(sums.begin(), sums.end(),
                    accum + static_cast<size_t>(hot) * Width);
          return;
        }
        for (size_t p = 0; p < nnz; ++p) {
          if (sparse_index_in_range(indices[p], rows)) {
            scatter_product_lanes(
                accum + static_cast<size_t>(indices[p]) * Width, data[p],
                x + static_cast<size_t>(column[p]) * Width, Width);
          }
        }
      });
    }
  });
}

// Empty columns can dominate wide CSC products. Pack contiguous source
// partitions into output-row buckets in parallel, then consume each bucket
// in original column order. Each stored entry is routed exactly once.
template <typename T, typename I>
void wide_csc_product(const T *data, const I *indices, const I *ptr,
                      const T *rhs, T *out, int rows, int cols, int width,
                      size_t nnz, int workers) {
  struct Entry {
    int row, col;
    T value;
  };
  const int shift = std::bit_width(static_cast<unsigned>((rows - 1) / workers));
  const int bands = ((rows - 1) >> shift) + 1;
  auto entries = std::make_unique_for_overwrite<Entry[]>(nnz);
  std::vector<size_t> bounds(static_cast<size_t>(workers) * (bands + 1));
  run_cpu_product_tasks(workers, [&](int part) {
    const int first = product_cut(cols, part, workers);
    const int last = product_cut(cols, part + 1, workers);
    auto *starts = bounds.data() + static_cast<size_t>(part) * (bands + 1);
    std::vector<size_t> cursor(bands, 0);
    if (bands > 1) {
      for (I p = ptr[first]; p < ptr[last]; ++p) {
        if (sparse_index_in_range(indices[p], rows)) {
          ++cursor[indices[p] >> shift];
        }
      }
    }
    size_t offset = ptr[first];
    for (int band = 0; band < bands; ++band) {
      starts[band] = offset;
      offset += cursor[band];
      cursor[band] = starts[band];
    }
    for (int col = first; col < last; ++col) {
      for (I p = ptr[col]; p < ptr[col + 1]; ++p) {
        if (sparse_index_in_range(indices[p], rows)) {
          const int row = static_cast<int>(indices[p]);
          entries[cursor[row >> shift]++] = {row, col, data[p]};
        }
      }
    }
    starts[bands] = cursor.back();
  });
  auto consume = [&](int band) {
    const int first = static_cast<int>(static_cast<int64_t>(band) << shift);
    const int last = static_cast<int>(
        std::min<int64_t>(rows, static_cast<int64_t>(band + 1) << shift));
    scatter_output_rows(out, {first, last}, width, [&](auto *accum) {
      for (int part = 0; part < workers; ++part) {
        const auto *starts =
            bounds.data() + static_cast<size_t>(part) * (bands + 1);
        for (size_t i = starts[band]; i < starts[band + 1]; ++i) {
          const auto &entry = entries[i];
          scatter_product_lanes(
              accum + static_cast<size_t>(entry.row - first) * width,
              entry.value, rhs + static_cast<size_t>(entry.col) * width, width);
        }
      }
    });
  };
  if (bands == 1) {
    consume(0);
  } else {
    run_cpu_product_tasks(bands, consume);
  }
}

// A block of source columns can contribute to only a narrow band of output
// rows (e.g. a stiffness matrix). Only visit blocks overlapping the owned
// rows. Sample to decide if inspection is worthwhile, then use exact bounds.
template <typename T, typename I>
bool parallel_csc_product(const T *data, const I *indices, const I *ptr,
                          const T *rhs, T *out, int rows, int cols, int width,
                          size_t nnz, int workers) {
  if (workers < 2 || rows == 0 || cols == 0 || nnz < 32768) {
    return false;
  }
  if (cols >= 65536 && cols >= static_cast<int64_t>(rows) * 4 &&
      nnz <= static_cast<size_t>(cols) * 2 && nnz <= (1 << 20)) {
    workers = std::min(workers, 32);
    if (rows > 1) {
      // When one output band owns most entries the second phase is serial
      // in practice. Sample the actual destinations before allocating scratch.
      std::array<int, 32> counts{};
      const int shift =
          std::bit_width(static_cast<unsigned>((rows - 1) / workers));
      for (int i = 0; i < 32; ++i) {
        const I row = indices[product_cut(nnz - 1, i, 32)];
        if (sparse_index_in_range(row, rows)) {
          ++counts[row >> shift];
        }
      }
      if (*std::max_element(counts.begin(), counts.end()) >= 24) {
        return false;
      }
    }
    try {
      wide_csc_product(data, indices, ptr, rhs, out, rows, cols, width, nnz,
                       workers);
    } catch (const std::bad_alloc &) {
      // The caller's serial scatter initializes the full output again.
      return false;
    }
    return true;
  }
  workers = std::min(workers, rows);
  if (workers < 2) {
    return false;
  }
  // With just one column, one coordinate search suffices per output band.
  // Checking the sparse order also handles duplicates and unordered inputs.
  if (cols == 1) {
    if (width < 4 || !std::is_sorted(indices, indices + nnz)) {
      return false;
    }
    for_product_ranges(rows, workers, [&](CpuRange range) {
      auto begin = std::lower_bound(indices, indices + nnz, I(range.begin));
      auto end = std::lower_bound(begin, indices + nnz, I(range.end));
      scatter_output_rows(out, range, width, [&](auto *accum) {
        for (auto it = begin; it < end; ++it) {
          scatter_product_lanes(accum + static_cast<size_t>(*it - range.begin) *
                                            width,
                                data[it - indices], rhs, width);
        }
      });
    });
    return true;
  }
  // Bandwidth-bound SpMV benefits from fewer simultaneous readers.
  if (width == 1) {
    workers = std::min(workers, 4);
  }
  const int blocks =
      std::min<int64_t>(cols, static_cast<int64_t>(workers) * 32);
  int local = 0, increasing = 0;
  I previous = -1;
  for (int i = 0; i < 16; ++i) {
    const size_t p = product_cut(nnz - 1, i, 16);
    const I a = indices[p], b = indices[std::min(nnz - 1, p + nnz / blocks)];
    if (sparse_index_in_range(a, rows) && sparse_index_in_range(b, rows)) {
      local += std::max(a, b) - std::min(a, b) <= rows / workers;
      increasing += a > previous;
      previous = a;
    }
  }
  if (local < 14 || increasing < 12) {
    return false;
  }

  struct Block {
    int first, last;
    I lo, hi;
  };
  std::vector<Block> directory(blocks);
  for_product_ranges(blocks, std::min(workers, blocks), [&](CpuRange range) {
    for (int b = range.begin; b < range.end; ++b) {
      auto &block = directory[b];
      block.first = product_cut(cols, b, blocks);
      block.last = product_cut(cols, b + 1, blocks);
      I lo = rows, hi = -1;
      for (I p = ptr[block.first]; p < ptr[block.last]; ++p) {
        lo = std::min(lo, indices[p]);
        hi = std::max(hi, indices[p]);
      }
      block.lo = lo;
      block.hi = hi;
    }
  });
  for_product_ranges(rows, workers, [&](CpuRange range) {
    scatter_output_rows(out, range, width, [&](auto *accum) {
      for (const auto &block : directory) {
        if (block.hi < range.begin || block.lo >= range.end) {
          continue;
        }
        const bool inside = block.lo >= range.begin && block.hi < range.end;
        for (int c = block.first; c < block.last; ++c) {
          const auto *x = rhs + static_cast<size_t>(c) * width;
          for (I p = ptr[c]; p < ptr[c + 1]; ++p) {
            const I row = indices[p];
            if (inside || (row >= range.begin && row < range.end)) {
              const auto offset =
                  static_cast<size_t>(row - range.begin) * width;
              scatter_product_lanes(accum + offset, data[p], x, width);
            }
          }
        }
      }
    });
  });
  return true;
}

} // namespace mlx_sparse

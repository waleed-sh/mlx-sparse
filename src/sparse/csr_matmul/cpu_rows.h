// Copyright (c) 2026 The mlx-sparse contributors - All rights reserved.
// Licensed under the Apache License, Version 2.0 (the "License").

#pragma once

#include "common/common.h"
#include <algorithm>
#include <array>
#include <vector>

namespace mlx_sparse {

template <typename T, typename I, int RHSCols>
void csr_matmul_small_rhs_cpu_impl(const T *data_ptr, const I *indices_ptr,
                                   const I *indptr_ptr, const T *rhs_ptr,
                                   T *out_ptr, int row_begin, int row_end,
                                   int n_cols) {
  using AccT = typename Accumulator<T>::Type;

  for (int row = row_begin; row < row_end; ++row) {
    std::array<AccT, RHSCols> acc{};
    for (I p = indptr_ptr[row]; p < indptr_ptr[row + 1]; ++p) {
      // The stored index selects a row of the dense operand, so an index
      // outside the shape reads outside it.
      if (!sparse_index_in_range(indices_ptr[p], n_cols)) {
        continue;
      }
      const auto rhs_offset =
          static_cast<size_t>(indices_ptr[p]) * static_cast<size_t>(RHSCols);
      const auto value = data_ptr[p];
      for (int k = 0; k < RHSCols; ++k) {
        acc[static_cast<size_t>(k)] +=
            multiply_accumulate<T>(value, rhs_ptr[rhs_offset + k]);
      }
    }
    const auto out_offset = static_cast<size_t>(row) * RHSCols;
    for (int k = 0; k < RHSCols; ++k) {
      out_ptr[out_offset + k] =
          Accumulator<T>::cast(acc[static_cast<size_t>(k)]);
    }
  }
}

template <typename T, typename I>
void csr_matmul_generic_cpu_impl(const T *data_ptr, const I *indices_ptr,
                                 const I *indptr_ptr, const T *rhs_ptr,
                                 T *out_ptr, int row_begin, int row_end,
                                 int rhs_cols, int n_cols) {
  using AccT = typename Accumulator<T>::Type;
  std::vector<AccT> row_acc(static_cast<size_t>(rhs_cols));

  for (int row = row_begin; row < row_end; ++row) {
    std::fill(row_acc.begin(), row_acc.end(), Accumulator<T>::zero());
    for (I p = indptr_ptr[row]; p < indptr_ptr[row + 1]; ++p) {
      if (!sparse_index_in_range(indices_ptr[p], n_cols)) {
        continue;
      }
      const auto col = static_cast<size_t>(indices_ptr[p]);
      const auto data_value = data_ptr[p];
      const auto rhs_offset = col * static_cast<size_t>(rhs_cols);
      for (int k = 0; k < rhs_cols; ++k) {
        row_acc[static_cast<size_t>(k)] +=
            multiply_accumulate<T>(data_value, rhs_ptr[rhs_offset + k]);
      }
    }
    const auto out_offset = static_cast<size_t>(row) * rhs_cols;
    for (int k = 0; k < rhs_cols; ++k) {
      out_ptr[out_offset + k] =
          Accumulator<T>::cast(row_acc[static_cast<size_t>(k)]);
    }
  }
}

template <typename T, typename I>
void csr_matmul_rows_cpu_impl(const T *data_ptr, const I *indices_ptr,
                              const I *indptr_ptr, const T *rhs_ptr, T *out_ptr,
                              int row_begin, int row_end, int rhs_cols,
                              int n_cols) {
  switch (rhs_cols) {
  case 1:
    csr_matmul_small_rhs_cpu_impl<T, I, 1>(data_ptr, indices_ptr, indptr_ptr,
                                           rhs_ptr, out_ptr, row_begin, row_end,
                                           n_cols);
    return;
  case 2:
    csr_matmul_small_rhs_cpu_impl<T, I, 2>(data_ptr, indices_ptr, indptr_ptr,
                                           rhs_ptr, out_ptr, row_begin, row_end,
                                           n_cols);
    return;
  case 4:
    csr_matmul_small_rhs_cpu_impl<T, I, 4>(data_ptr, indices_ptr, indptr_ptr,
                                           rhs_ptr, out_ptr, row_begin, row_end,
                                           n_cols);
    return;
  case 8:
    csr_matmul_small_rhs_cpu_impl<T, I, 8>(data_ptr, indices_ptr, indptr_ptr,
                                           rhs_ptr, out_ptr, row_begin, row_end,
                                           n_cols);
    return;
  case 16:
    csr_matmul_small_rhs_cpu_impl<T, I, 16>(data_ptr, indices_ptr, indptr_ptr,
                                            rhs_ptr, out_ptr, row_begin,
                                            row_end, n_cols);
    return;
  default:
    csr_matmul_generic_cpu_impl<T, I>(data_ptr, indices_ptr, indptr_ptr,
                                      rhs_ptr, out_ptr, row_begin, row_end,
                                      rhs_cols, n_cols);
  }
}

} // namespace mlx_sparse

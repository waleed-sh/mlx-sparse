// Copyright (c) 2026 The mlx-sparse contributors - All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");

#include "common/metal_common.h"

template <typename T, typename I>
[[kernel]] void csc_matmul_data_vjp_kernel(
    device const I *indices [[buffer(0)]], device const I *indptr [[buffer(1)]],
    device const T *rhs [[buffer(2)]], device const T *cotangent [[buffer(3)]],
    device T *out [[buffer(4)]], constant int &n_cols [[buffer(5)]],
    constant int &rhs_cols [[buffer(6)]], constant int &n_rows [[buffer(7)]],
    constant int &nnz [[buffer(8)]], uint col [[thread_position_in_grid]]) {
  for (I p = indptr[n_cols] + I(col); p < I(nnz); p += I(max(n_cols, 1))) {
    out[p] = T(0);
  }
  if (static_cast<int>(col) >= n_cols) {
    return;
  }
  const ulong rhs_offset = ulong(col) * ulong(rhs_cols);
  for (I p = indptr[col]; p < indptr[col + 1]; ++p) {
    // The forward pass drops this entry, so the output does not depend on
    // its value and the gradient is zero. Written rather than skipped: out
    // has one slot per stored entry.
    if (!sparse_index_in_range(indices[p], n_rows)) {
      out[p] = T(0);
      continue;
    }
    const ulong cot_offset = ulong(indices[p]) * ulong(rhs_cols);
    typename sparse_accumulator<T>::type acc = sparse_accumulator<T>::zero();
    for (int k = 0; k < rhs_cols; ++k) {
      acc += sparse_multiply<T>(cotangent[cot_offset + k], rhs[rhs_offset + k]);
    }
    out[p] = sparse_accumulator<T>::cast(acc);
  }
}

#define INSTANTIATE_CSC_MATMUL_DATA_VJP(NAME, T, I)                            \
  template [[host_name("csc_matmul_data_vjp_" #NAME)]] [[kernel]] void         \
  csc_matmul_data_vjp_kernel<T, I>(device const I *, device const I *,         \
                                   device const T *, device const T *,         \
                                   device T *, constant int &, constant int &, \
                                   constant int &, constant int &, uint)

INSTANTIATE_CSC_MATMUL_DATA_VJP(float32_int32, float, int);
INSTANTIATE_CSC_MATMUL_DATA_VJP(float32_int64, float, long);
INSTANTIATE_CSC_MATMUL_DATA_VJP(float16_int32, half, int);
INSTANTIATE_CSC_MATMUL_DATA_VJP(float16_int64, half, long);
INSTANTIATE_CSC_MATMUL_DATA_VJP(bfloat16_int32, bfloat16_t, int);
INSTANTIATE_CSC_MATMUL_DATA_VJP(bfloat16_int64, bfloat16_t, long);
INSTANTIATE_CSC_MATMUL_DATA_VJP(complex64_int32, complex64_t, int);
INSTANTIATE_CSC_MATMUL_DATA_VJP(complex64_int64, complex64_t, long);

#undef INSTANTIATE_CSC_MATMUL_DATA_VJP

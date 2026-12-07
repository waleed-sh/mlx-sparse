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

#include "common/metal_common.h"

[[kernel]] void csr_tocsc_zero_offsets(device int *offsets [[buffer(0)]],
                                       constant int &n_cols [[buffer(1)]],
                                       uint tid [[thread_position_in_grid]]) {
  if (tid <= static_cast<uint>(n_cols)) {
    offsets[tid] = 0;
  }
}

template <typename I>
[[kernel]] void csr_tocsc_count_kernel(device const I *indices [[buffer(0)]],
                                       device int *offsets [[buffer(1)]],
                                       constant int &nnz [[buffer(2)]],
                                       constant int &n_cols [[buffer(3)]],
                                       device const I *indptr [[buffer(4)]],
                                       constant int &n_rows [[buffer(5)]],
                                       uint tid [[thread_position_in_grid]]) {
  if (tid >= static_cast<uint>(nnz) || static_cast<I>(tid) >= indptr[n_rows]) {
    return;
  }
  if (!sparse_index_in_range(indices[tid], n_cols)) {
    return;
  }
  const int col = static_cast<int>(indices[tid]);
  device atomic_int *atomic_offsets =
      reinterpret_cast<device atomic_int *>(offsets);
  atomic_fetch_add_explicit(&atomic_offsets[col + 1], 1, memory_order_relaxed);
}

template <typename I>
[[kernel]] void csr_tocsc_prefix_kernel(device const int *counts [[buffer(0)]],
                                        device int *next [[buffer(1)]],
                                        device I *out_indptr [[buffer(2)]],
                                        constant int &n_cols [[buffer(3)]],
                                        uint tid [[thread_position_in_grid]]) {
  if (tid != 0) {
    return;
  }

  int running = 0;
  for (int col = 0; col < n_cols; ++col) {
    const int count = counts[col + 1];
    next[col] = running;
    out_indptr[col] = static_cast<I>(running);
    running += count;
  }
  // The counts exclude any entry whose column is outside the shape, so the
  // running total is what will actually be placed. Writing nnz here would claim
  // entries the fill kernel never wrote.
  next[n_cols] = running;
  out_indptr[n_cols] = static_cast<I>(running);
}

template <typename T, typename I>
[[kernel]] void csr_tocsc_fill_kernel(
    device const T *data [[buffer(0)]], device const I *indices [[buffer(1)]],
    device const I *indptr [[buffer(2)]], device int *offsets [[buffer(3)]],
    device T *out_data [[buffer(4)]], device I *out_indices [[buffer(5)]],
    constant int &n_rows [[buffer(6)]], constant int &n_cols [[buffer(7)]],
    device const I *out_indptr [[buffer(8)]], constant int &nnz [[buffer(9)]],
    uint row [[thread_position_in_grid]]) {
  for (I p = out_indptr[n_cols] + I(row); p < I(nnz); p += I(max(n_rows, 1))) {
    out_data[p] = T(0);
    out_indices[p] = I(0);
  }
  if (static_cast<int>(row) >= n_rows) {
    return;
  }

  device atomic_int *atomic_offsets =
      reinterpret_cast<device atomic_int *>(offsets);
  for (I p = indptr[row]; p < indptr[row + 1]; ++p) {
    if (!sparse_index_in_range(indices[p], n_cols)) {
      continue;
    }
    const int col = static_cast<int>(indices[p]);
    const int dst = atomic_fetch_add_explicit(&atomic_offsets[col], 1,
                                              memory_order_relaxed);
    out_data[dst] = data[p];
    out_indices[dst] = static_cast<I>(row);
  }
}

template [[host_name("csr_tocsc_count_int32")]] [[kernel]] void
csr_tocsc_count_kernel<int>(device const int *, device int *, constant int &,
                            constant int &, device const int *, constant int &,
                            uint);
template [[host_name("csr_tocsc_count_int64")]] [[kernel]] void
csr_tocsc_count_kernel<long>(device const long *, device int *, constant int &,
                             constant int &, device const long *,
                             constant int &, uint);

template [[host_name("csr_tocsc_prefix_int32")]] [[kernel]] void
csr_tocsc_prefix_kernel<int>(device const int *, device int *, device int *,
                             constant int &, uint);
template [[host_name("csr_tocsc_prefix_int64")]] [[kernel]] void
csr_tocsc_prefix_kernel<long>(device const int *, device int *, device long *,
                              constant int &, uint);

#define INSTANTIATE_CSR_TOCSC_FILL(NAME, T, I)                                 \
  template [[host_name("csr_tocsc_fill_" #NAME)]] [[kernel]] void              \
  csr_tocsc_fill_kernel<T, I>(device const T *, device const I *,              \
                              device const I *, device int *, device T *,      \
                              device I *, constant int &, constant int &,      \
                              device const I *, constant int &, uint)

INSTANTIATE_CSR_TOCSC_FILL(float32_int32, float, int);
INSTANTIATE_CSR_TOCSC_FILL(float32_int64, float, long);
INSTANTIATE_CSR_TOCSC_FILL(float16_int32, half, int);
INSTANTIATE_CSR_TOCSC_FILL(float16_int64, half, long);
INSTANTIATE_CSR_TOCSC_FILL(bfloat16_int32, bfloat16_t, int);
INSTANTIATE_CSR_TOCSC_FILL(bfloat16_int64, bfloat16_t, long);
INSTANTIATE_CSR_TOCSC_FILL(complex64_int32, complex64_t, int);
INSTANTIATE_CSR_TOCSC_FILL(complex64_int64, complex64_t, long);

#undef INSTANTIATE_CSR_TOCSC_FILL

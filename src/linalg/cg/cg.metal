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

#include "linalg/common/metal_common.h"

template <typename I>
[[kernel]] void csr_cg_kernel(
    device const float *data [[buffer(0)]],
    device const I *indices [[buffer(1)]], device const I *indptr [[buffer(2)]],
    device const float *b [[buffer(3)]], device const float *x0 [[buffer(4)]],
    device float *x [[buffer(5)]], device int *info [[buffer(6)]],
    device float *residual [[buffer(7)]], device int *iterations [[buffer(8)]],
    device float *work [[buffer(9)]], constant int &n_rows [[buffer(10)]],
    constant int &n_cols [[buffer(11)]], constant int &maxiter [[buffer(12)]],
    constant float &rtol [[buffer(13)]], constant float &atol [[buffer(14)]],
    uint lane [[thread_index_in_threadgroup]]) {
  (void)n_cols;
  threadgroup float scratch[256];
  threadgroup float shared_rr;
  threadgroup float shared_tol;
  threadgroup float shared_denom;
  threadgroup float shared_rr_new;
  threadgroup int shared_status;
  threadgroup int shared_iters;
  threadgroup int shared_needs_scale;

  device float *r = work;
  device float *p = work + n_rows;
  device float *ap = work + 2 * n_rows;

  for (int i = static_cast<int>(lane); i < n_rows;
       i += static_cast<int>(k_linalg_threads)) {
    x[i] = x0[i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  csr_spmv_f32(data, indices, indptr, x, ap, n_rows, lane);
  threadgroup_barrier(mem_flags::mem_threadgroup);

  float r_acc = 0.0f;
  float b_acc = 0.0f;
  float invalid_acc = 0.0f;
  for (int i = static_cast<int>(lane); i < n_rows;
       i += static_cast<int>(k_linalg_threads)) {
    const float ri = b[i] - ap[i];
    r[i] = ri;
    p[i] = ri;
    r_acc += ri * ri;
    b_acc += b[i] * b[i];
    invalid_acc +=
        (!isfinite(ri) || !isfinite(b[i]) || !isfinite(x[i])) ? 1.0f : 0.0f;
  }
  const float rr0 = reduce_sum_256(r_acc, scratch, lane);
  const float bb = reduce_sum_256(b_acc, scratch, lane);
  const float invalid0 = reduce_sum_256(invalid_acc, scratch, lane);
  if (lane == 0) {
    shared_rr = rr0;
    shared_tol = max(atol, rtol * sqrt(max(bb, 0.0f)));
    const float initial_residual = sqrt(max(rr0, 0.0f));
    shared_status = maxiter > 0 ? maxiter : 1;
    if (invalid0 != 0.0f || !isfinite(rr0) || !isfinite(initial_residual) ||
        !isfinite(shared_tol)) {
      shared_status = -3;
    } else if (initial_residual <= shared_tol) {
      shared_status = 0;
    }
    shared_iters = 0;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  for (int it = 1; it <= maxiter; ++it) {
    if (shared_status <= 0) {
      break;
    }

    csr_spmv_f32(data, indices, indptr, p, ap, n_rows, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float denom = vector_dot_f32(p, ap, n_rows, scratch, lane);
    if (lane == 0) {
      shared_denom = denom;
      shared_needs_scale = 0;
      if (!isfinite(denom)) {
        shared_status = -3;
      } else if (fabs(denom) <= 1.1920928955078125e-7f) {
        shared_needs_scale = 1;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (shared_status < 0) {
      break;
    }
    if (shared_needs_scale != 0) {
      const float p_norm2 = vector_dot_f32(p, p, n_rows, scratch, lane);
      const float ap_norm2 = vector_dot_f32(ap, ap, n_rows, scratch, lane);
      const float denom_scale = sqrt(max(p_norm2 * ap_norm2, 0.0f));
      const float denom_tol =
          min(1.1920928955078125e-7f,
              1.4210854715202004e-14f * max(1.0f, denom_scale));
      if (lane == 0) {
        if (!isfinite(denom_scale)) {
          shared_status = -3;
        } else if (fabs(shared_denom) <= denom_tol) {
          shared_status = -1;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (shared_status < 0) {
      break;
    }

    const float alpha = shared_rr / shared_denom;
    float rr_new_local = 0.0f;
    float update_invalid = 0.0f;
    for (int i = static_cast<int>(lane); i < n_rows;
         i += static_cast<int>(k_linalg_threads)) {
      const float xi = x[i] + alpha * p[i];
      const float ri = r[i] - alpha * ap[i];
      const bool valid_update = isfinite(alpha) && isfinite(xi) && isfinite(ri);
      update_invalid += valid_update ? 0.0f : 1.0f;
      if (valid_update) {
        x[i] = xi;
        r[i] = ri;
        rr_new_local += ri * ri;
      }
    }
    const float rr_new = reduce_sum_256(rr_new_local, scratch, lane);
    const float invalid_update = reduce_sum_256(update_invalid, scratch, lane);
    if (lane == 0) {
      shared_rr_new = rr_new;
      shared_iters = it;
      const float r_norm = sqrt(max(rr_new, 0.0f));
      if (invalid_update != 0.0f || !isfinite(rr_new) || !isfinite(r_norm)) {
        shared_status = -3;
      } else if (r_norm <= shared_tol) {
        shared_status = 0;
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (shared_status <= 0) {
      if (shared_status == 0) {
        shared_rr = shared_rr_new;
      }
      break;
    }

    const float beta = shared_rr_new / shared_rr;
    float beta_invalid = 0.0f;
    for (int i = static_cast<int>(lane); i < n_rows;
         i += static_cast<int>(k_linalg_threads)) {
      const float pi = r[i] + beta * p[i];
      const bool valid_beta = isfinite(beta) && isfinite(pi);
      beta_invalid += valid_beta ? 0.0f : 1.0f;
      if (valid_beta) {
        p[i] = pi;
      }
    }
    const float invalid_beta = reduce_sum_256(beta_invalid, scratch, lane);
    if (lane == 0) {
      if (invalid_beta != 0.0f) {
        shared_status = -3;
      }
      shared_rr = shared_rr_new;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if (lane == 0) {
    info[0] = shared_status;
    residual[0] = sqrt(max(shared_rr, 0.0f));
    iterations[0] = shared_iters;
  }
}

template [[host_name("csr_cg_float32_int32")]] [[kernel]] void
csr_cg_kernel<int>(device const float *, device const int *, device const int *,
                   device const float *, device const float *, device float *,
                   device int *, device float *, device int *, device float *,
                   constant int &, constant int &, constant int &,
                   constant float &, constant float &, uint);

template [[host_name("csr_cg_float32_int64")]] [[kernel]] void
csr_cg_kernel<long>(device const float *, device const long *,
                    device const long *, device const float *,
                    device const float *, device float *, device int *,
                    device float *, device int *, device float *,
                    constant int &, constant int &, constant int &,
                    constant float &, constant float &, uint);

// Multi-group CG. Only the final reduction lane updates this state.
// Phase zero initializes it without reading allocator contents.
struct CGState {
  int info, iterations;
  float rho, tolerance, alpha, beta;
};

// Fallback when the previous batch cannot donate its private buffers.
// q = A p is overwritten by the next iteration before any read.
kernel void csr_cg_resume(device const float *old_x [[buffer(0)]],
                          device const float *old_work [[buffer(1)]],
                          device const CGState &old_state [[buffer(2)]],
                          device float *x [[buffer(3)]],
                          device float *work [[buffer(4)]],
                          device CGState &state [[buffer(5)]],
                          constant uint &n [[buffer(6)]],
                          uint i [[thread_position_in_grid]]) {
  if (i < n) {
    x[i] = old_x[i];
    work[i] = old_work[i];
    work[n + i] = old_work[n + i];
  }
  if (i == 0) {
    state = old_state;
  }
}

inline bool cg_finite(float x) {
  // Keep nonfinite checks meaningful under Metal fast math.
  return (as_type<uint>(x) & 0x7f800000u) != 0x7f800000u;
}

inline float2 cg_block_sum(float2 v, threadgroup float2 *scratch, uint lane,
                           uint simd_width) {
  v = simd_sum(v);
  if (lane % simd_width == 0) {
    scratch[lane / simd_width] = v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float2 total = 0;
  for (uint i = lane; i < k_linalg_threads / simd_width; i += simd_width) {
    total += scratch[i];
  }
  return simd_sum(total);
}

template <typename I>
[[kernel]] void csr_cg_vectors_kernel(
    device const float *data [[buffer(0)]],
    device const I *indices [[buffer(1)]], device const I *indptr [[buffer(2)]],
    device const float *b [[buffer(3)]], device const float *x0 [[buffer(4)]],
    device float *x [[buffer(5)]], device float *work [[buffer(6)]],
    device const CGState &s [[buffer(7)]], device float2 *partial [[buffer(8)]],
    constant uint &n [[buffer(9)]], constant int &phase [[buffer(10)]],
    uint lane [[thread_index_in_threadgroup]],
    uint group [[threadgroup_position_in_grid]],
    uint simd_width [[threads_per_simdgroup]]) {
  if (phase != 0 && s.info <= 0) {
    return;
  }
  device float *r = work, *p = r + n, *q = p + n;
  const uint i = group * k_linalg_threads + lane;
  if (phase == 3) {
    if (i < n) {
      p[i] = r[i] + s.beta * p[i];
    }
    return;
  }
  float2 acc = 0;
  if (i < n) {
    if (phase == 2) {
      float xi = x[i] + s.alpha * p[i];
      float ri = r[i] - s.alpha * q[i];
      if (cg_finite(xi) && cg_finite(ri)) {
        x[i] = xi;
        r[i] = ri;
        acc.x = ri * ri;
      } else {
        acc.y = 1;
      }
    } else {
      device const float *v = phase == 0 ? x0 : p;
      float sum = 0;
      for (I j = indptr[i]; j < indptr[i + 1]; ++j) {
        sum += data[j] * v[indices[j]];
      }
      if (phase == 0) {
        x[i] = x0[i];
        float ri = b[i] - sum;
        p[i] = r[i] = ri;
        acc = float2(cg_finite(x0[i]) ? ri * ri : INFINITY, b[i] * b[i]);
      } else {
        q[i] = sum;
        acc.x = p[i] * sum;
      }
    }
  }
  threadgroup float2 scratch[256];
  float2 total = cg_block_sum(acc, scratch, lane, simd_width);
  if (lane == 0) {
    partial[group] = total;
  }
}

#define CG_VECTORS(I, NAME)                                                    \
  template [[host_name(NAME)]] [[kernel]] void csr_cg_vectors_kernel<I>(       \
      device const float *, device const I *, device const I *,                \
      device const float *, device const float *, device float *,              \
      device float *, device const CGState &, device float2 *,                 \
      constant uint &, constant int &, uint, uint, uint);
CG_VECTORS(int, "csr_cg_vectors_float32_int32")
CG_VECTORS(long, "csr_cg_vectors_float32_int64")
#undef CG_VECTORS

kernel void csr_cg_reduce(device CGState &s [[buffer(0)]],
                          device const float2 *partial [[buffer(1)]],
                          constant uint &count [[buffer(2)]],
                          constant int &phase [[buffer(3)]],
                          constant int &budget [[buffer(4)]],
                          constant float &rtol [[buffer(5)]],
                          constant float &atol [[buffer(6)]],
                          uint lane [[thread_index_in_threadgroup]],
                          uint simd_width [[threads_per_simdgroup]]) {
  if (phase != 0 && s.info <= 0) {
    return;
  }
  // Stride over group sums when the grid contains more than 256 groups.
  float2 acc = 0;
  for (uint i = lane; i < count; i += k_linalg_threads) {
    acc += partial[i];
  }
  threadgroup float2 scratch[256];
  float2 total = cg_block_sum(acc, scratch, lane, simd_width);
  if (lane != 0) {
    return;
  }
  if (phase == 0) {
    s.info = max(1, budget);
    s.iterations = 0;
    s.rho = total.x;
    s.tolerance = max(atol, rtol * sqrt(total.y));
    if (!cg_finite(total.x) || !cg_finite(total.y) || !cg_finite(s.tolerance)) {
      s.info = -3;
    } else if (sqrt(total.x) <= s.tolerance) {
      s.info = 0;
    }
  } else if (phase == 1) {
    if (!cg_finite(total.x)) {
      s.info = -3;
    } else if (total.x <= 0) {
      s.info = -1;
    } else {
      s.alpha = s.rho / total.x;
      if (!cg_finite(s.alpha)) {
        s.info = -3;
      }
    }
  } else {
    ++s.iterations;
    if (total.y != 0 || !cg_finite(total.x)) {
      s.info = -3;
      return;
    }
    s.beta = total.x / s.rho;
    s.rho = total.x;
    if (sqrt(total.x) <= s.tolerance) {
      s.info = 0;
    } else if (!cg_finite(s.beta)) {
      s.info = -3;
    }
  }
}

kernel void csr_cg_finish(device const CGState &s [[buffer(0)]],
                          device int *info [[buffer(1)]],
                          device float *residual [[buffer(2)]],
                          device int *iterations [[buffer(3)]]) {
  info[0] = s.info;
  residual[0] = sqrt(s.rho);
  iterations[0] = s.iterations;
}

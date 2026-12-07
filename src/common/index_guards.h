// Copyright (c) 2026 The mlx-sparse contributors - All rights reserved.
// Licensed under the Apache License, Version 2.0 (the "License").

#pragma once

#include "common/common.h"

#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace mlx_sparse {

template <typename T, typename I>
typename Accumulator<T>::Type sparse_compressed_sum(const T *data,
                                                    const I *indices, I begin,
                                                    I end, int minor_size) {
  auto acc = Accumulator<T>::zero();
  I p = begin;
#if defined(__aarch64__)
  if constexpr (std::is_same_v<T, float>) {
    for (; end - p >= I{4}; p += I{4}) {
      uint32x4_t mask;
      if constexpr (sizeof(I) == sizeof(int32_t)) {
        mask = vcltq_u32(vreinterpretq_u32_s32(vld1q_s32(indices + p)),
                         vdupq_n_u32(static_cast<uint32_t>(minor_size)));
      } else {
        const auto bound = vdupq_n_u64(static_cast<uint64_t>(minor_size));
        const auto lo =
            vcltq_u64(vreinterpretq_u64_s64(vld1q_s64(indices + p)), bound);
        const auto hi = vcltq_u64(
            vreinterpretq_u64_s64(vld1q_s64(indices + p + I{2})), bound);
        mask = vcombine_u32(vmovn_u64(lo), vmovn_u64(hi));
      }
      const auto values = vreinterpretq_f32_u32(
          vandq_u32(vreinterpretq_u32_f32(vld1q_f32(data + p)), mask));
      // Keep the scalar addition order. Mask before arithmetic so discarded
      // NaN and Inf values cannot enter the accumulator.
      acc += vgetq_lane_f32(values, 0);
      acc += vgetq_lane_f32(values, 1);
      acc += vgetq_lane_f32(values, 2);
      acc += vgetq_lane_f32(values, 3);
    }
  }
#endif
  for (; p < end; ++p) {
    acc += sparse_index_in_range(indices[p], minor_size)
               ? static_cast<typename Accumulator<T>::Type>(data[p])
               : Accumulator<T>::zero();
  }
  return acc;
}

} // namespace mlx_sparse

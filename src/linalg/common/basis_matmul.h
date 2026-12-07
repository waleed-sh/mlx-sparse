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

#include "common/common.h"
#include "mlx/ops.h"

#ifdef _METAL_
#include "mlx/backend/metal/metal.h"
#endif

namespace mlx_sparse::linalg_detail {

// Preserve float32 precision when projecting or reconstructing a Krylov basis.
inline mx::array basis_matmul(const mx::array &lhs, const mx::array &rhs,
                              mx::Stream stream) {
#ifdef _METAL_
  if (stream.device == mx::Device::gpu && mx::metal::is_nax_available()) {
    // A batch of matrix-vector products keeps full input precision on NAX.
    // Share the larger matrix across the batch and keep the result lazy.
    const bool by_row = lhs.shape(0) < rhs.shape(1);
    auto matrix = by_row ? mx::transpose(rhs, stream) : lhs;
    auto vectors = by_row ? lhs : mx::transpose(rhs, stream);
    auto product =
        mx::matmul(matrix, mx::expand_dims(vectors, -1, stream), stream);
    auto result = mx::squeeze(product, -1, stream);
    return by_row ? result : mx::transpose(result, stream);
  }
#endif
  return mx::matmul(lhs, rhs, stream);
}

} // namespace mlx_sparse::linalg_detail

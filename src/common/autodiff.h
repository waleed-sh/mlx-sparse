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

#include <stdexcept>
#include <string>

#include "mlx/array.h"
#include "mlx/ops.h"
#include "mlx/utils.h"

namespace mlx_sparse {

namespace mx = mlx::core;

inline mx::array sparse_index_mask(const mx::array &index, int bound,
                                   mx::StreamOrDevice s) {
  return mx::logical_and(
      mx::greater_equal(index, mx::array(0, index.dtype()), s),
      mx::less(index, mx::array(bound, index.dtype()), s), s);
}

inline mx::array sparse_vector_cotangent_gather(const mx::array &cotangent,
                                                const mx::array &index,
                                                mx::StreamOrDevice s) {
  if (cotangent.size() == 0) {
    return mx::zeros(index.shape(), cotangent.dtype(), s);
  }
  auto mask = sparse_index_mask(index, static_cast<int>(cotangent.size()), s);
  auto safe_index = mx::where(mask, index, mx::zeros_like(index, s), s);
  auto gathered = mx::take(cotangent, safe_index, s);
  return mx::where(mask, gathered, mx::zeros_like(gathered, s), s);
}

inline mx::array sparse_dense_cotangent_gather(const mx::array &cotangent,
                                               const mx::array &row,
                                               const mx::array &col, int n_cols,
                                               mx::StreamOrDevice s) {
  auto stream = mx::to_stream(s);
  if (cotangent.size() == 0) {
    return mx::zeros(row.shape(), cotangent.dtype(), stream);
  }
  auto flat_cotangent = mx::flatten(cotangent, stream);
  auto mask =
      mx::logical_and(sparse_index_mask(row, cotangent.shape(0), stream),
                      sparse_index_mask(col, n_cols, stream), stream);
  auto safe_row =
      mx::astype(mx::where(mask, row, mx::zeros_like(row, stream), stream),
                 mx::int64, stream);
  auto safe_col =
      mx::astype(mx::where(mask, col, mx::zeros_like(col, stream), stream),
                 mx::int64, stream);
  auto flat_index =
      mx::add(mx::multiply(safe_row, mx::array(n_cols, mx::int64), stream),
              safe_col, stream);
  auto gathered = mx::take(flat_cotangent, flat_index, stream);
  return mx::where(mask, gathered, mx::zeros_like(gathered, stream), stream);
}

inline mx::array sparse_diagonal_cotangent_gather(
    const mx::array &cotangent, const mx::array &row, const mx::array &col,
    const mx::array &data_like, int diag_size, mx::StreamOrDevice s) {
  auto stream = mx::to_stream(s);
  if (diag_size <= 0) {
    return mx::zeros_like(data_like, stream);
  }
  auto in_range = sparse_index_mask(row, diag_size, stream);
  auto on_diagonal = mx::equal(row, col, stream);
  auto mask = mx::logical_and(on_diagonal, in_range, stream);
  auto safe_row = mx::where(in_range, row, mx::zeros_like(row, stream), stream);
  auto gathered = mx::take(cotangent, safe_row, stream);
  return mx::where(mask, gathered, mx::zeros_like(data_like, stream), stream);
}

inline mx::array
sparse_trace_cotangent_gather(const mx::array &cotangent, const mx::array &row,
                              const mx::array &col, const mx::array &data_like,
                              int diag_size, mx::StreamOrDevice s) {
  auto stream = mx::to_stream(s);
  auto in_range = sparse_index_mask(row, diag_size, stream);
  auto on_diagonal = mx::equal(row, col, stream);
  auto mask = mx::logical_and(on_diagonal, in_range, stream);
  auto gathered = mx::full_like(data_like, cotangent, stream);
  return mx::where(mask, gathered, mx::zeros_like(data_like, stream), stream);
}

inline void require_sparse_value_autodiff_arg(int argnum, const char *op,
                                              const char *transform) {
  if (argnum != 0) {
    throw std::runtime_error(std::string(op) + " " + transform +
                             " is implemented only for sparse data values; "
                             "sparse index buffers define fixed topology and "
                             "are not differentiable.");
  }
}

} // namespace mlx_sparse

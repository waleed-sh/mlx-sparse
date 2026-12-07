# Copyright (c) 2026 The mlx-sparse contributors - All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

from __future__ import annotations

import mlx.core as mx
import numpy as np

from mlx_sparse._host import to_mx, to_numpy
from mlx_sparse._typing import Shape2D


def _entries_in_range(row_np, col_np, shape):
    """The entries addressing a position inside the declared shape.

    Same predicate as the kernels use, so that a build without the extension
    answers the same thing as a build with it.
    """
    return (row_np >= 0) & (row_np < shape[0]) & (col_np >= 0) & (col_np < shape[1])


def coo_to_csr(data: mx.array, row: mx.array, col: mx.array, shape: Shape2D):
    data_np = to_numpy(data)
    row_np = to_numpy(row)
    col_np = to_numpy(col)

    keep = _entries_in_range(row_np, col_np, shape)
    # Out-of-range entries sort past the ones that stay and carry a zero, which
    # leaves them in the slots the pointer array never reaches.
    order = np.lexsort((np.arange(row_np.size), col_np, row_np, ~keep))
    sorted_row = np.where(keep, row_np, 0)[order]
    sorted_col = np.where(keep, col_np, 0)[order]
    sorted_data = np.where(keep, data_np, 0)[order]

    indptr = np.zeros(shape[0] + 1, dtype=row_np.dtype)
    if keep.any():
        counts = np.bincount(
            sorted_row[keep[order]].astype(np.int64), minlength=shape[0]
        )
        indptr[1:] = np.cumsum(counts, dtype=indptr.dtype)

    return (
        to_mx(sorted_data, dtype=data.dtype),
        to_mx(sorted_col.astype(col_np.dtype, copy=False), dtype=col.dtype),
        to_mx(indptr, dtype=row.dtype),
    )


def coo_to_csc(data: mx.array, row: mx.array, col: mx.array, shape: Shape2D):
    data_np = to_numpy(data)
    row_np = to_numpy(row)
    col_np = to_numpy(col)

    keep = _entries_in_range(row_np, col_np, shape)
    order = np.lexsort((np.arange(col_np.size), row_np, col_np, ~keep))
    sorted_col = np.where(keep, col_np, 0)[order]
    sorted_row = np.where(keep, row_np, 0)[order]
    sorted_data = np.where(keep, data_np, 0)[order]

    indptr = np.zeros(shape[1] + 1, dtype=col_np.dtype)
    if keep.any():
        counts = np.bincount(
            sorted_col[keep[order]].astype(np.int64), minlength=shape[1]
        )
        indptr[1:] = np.cumsum(counts, dtype=indptr.dtype)

    return (
        to_mx(sorted_data, dtype=data.dtype),
        to_mx(sorted_row.astype(row_np.dtype, copy=False), dtype=row.dtype),
        to_mx(indptr, dtype=col.dtype),
    )


def csr_todense(
    data: mx.array,
    indices: mx.array,
    indptr: mx.array,
    shape: Shape2D,
) -> mx.array:
    data_np = to_numpy(data)
    indices_np = to_numpy(indices)
    indptr_np = to_numpy(indptr)
    dense = np.zeros(shape, dtype=data_np.dtype)
    for row in range(shape[0]):
        start = int(indptr_np[row])
        end = int(indptr_np[row + 1])
        keep = _in_range(indices_np[start:end], shape[1])
        np.add.at(dense[row], indices_np[start:end][keep], data_np[start:end][keep])
    return to_mx(dense, dtype=data.dtype)


def csc_todense(
    data: mx.array,
    indices: mx.array,
    indptr: mx.array,
    shape: Shape2D,
) -> mx.array:
    data_np = to_numpy(data)
    indices_np = to_numpy(indices)
    indptr_np = to_numpy(indptr)
    dense = np.zeros(shape, dtype=data_np.dtype)
    for col in range(shape[1]):
        start = int(indptr_np[col])
        end = int(indptr_np[col + 1])
        keep = _in_range(indices_np[start:end], shape[0])
        np.add.at(dense[:, col], indices_np[start:end][keep], data_np[start:end][keep])
    return to_mx(dense, dtype=data.dtype)


def coo_todense(
    data: mx.array,
    row: mx.array,
    col: mx.array,
    shape: Shape2D,
) -> mx.array:
    data_np = to_numpy(data)
    row_np = to_numpy(row)
    col_np = to_numpy(col)
    dense = np.zeros(shape, dtype=data_np.dtype)
    keep = _entries_in_range(row_np, col_np, shape)
    np.add.at(dense, (row_np[keep], col_np[keep]), data_np[keep])
    return to_mx(dense, dtype=data.dtype)


def _reduction_accum_dtype(data: mx.array, data_np: np.ndarray):
    if data.dtype in {mx.float16, mx.bfloat16}:
        return np.float32
    return data_np.dtype


def csr_row_sums(
    data: mx.array,
    indices: mx.array,
    indptr: mx.array,
    shape: Shape2D,
) -> mx.array:
    data_np = to_numpy(data)
    indices_np = to_numpy(indices)
    indptr_np = to_numpy(indptr)
    accum_dtype = _reduction_accum_dtype(data, data_np)
    out = np.zeros(shape[0], dtype=accum_dtype)
    for row in range(shape[0]):
        start = int(indptr_np[row])
        end = int(indptr_np[row + 1])
        out[row] = data_np[start:end][_in_range(indices_np[start:end], shape[1])].sum(
            dtype=accum_dtype
        )
    return to_mx(out, dtype=data.dtype)


def csr_col_sums(
    data: mx.array,
    indices: mx.array,
    indptr: mx.array,
    shape: Shape2D,
) -> mx.array:
    data_np = to_numpy(data)
    indices_np = to_numpy(indices)
    indptr_np = to_numpy(indptr)
    accum_dtype = _reduction_accum_dtype(data, data_np)
    out = np.zeros(shape[1], dtype=accum_dtype)
    for row in range(shape[0]):
        start = int(indptr_np[row])
        end = int(indptr_np[row + 1])
        cols = indices_np[start:end]
        keep = _in_range(cols, shape[1])
        np.add.at(out, cols[keep], data_np[start:end][keep])
    return to_mx(out, dtype=data.dtype)


def csr_row_norms(
    data: mx.array,
    indices: mx.array,
    indptr: mx.array,
    shape: Shape2D,
) -> mx.array:
    data_np = to_numpy(data)
    indices_np = to_numpy(indices)
    indptr_np = to_numpy(indptr)
    out = np.zeros(shape[0], dtype=np.float32)
    for row in range(shape[0]):
        start = int(indptr_np[row])
        end = int(indptr_np[row + 1])
        values = data_np[start:end][_in_range(indices_np[start:end], shape[1])]
        out[row] = np.sqrt(np.sum(np.abs(values) ** 2, dtype=np.float64))
    return to_mx(out, dtype=mx.float32)


def csr_diagonal(
    data: mx.array,
    indices: mx.array,
    indptr: mx.array,
    shape: Shape2D,
) -> mx.array:
    data_np = to_numpy(data)
    indices_np = to_numpy(indices)
    indptr_np = to_numpy(indptr)
    diag_size = min(shape)
    accum_dtype = _reduction_accum_dtype(data, data_np)
    out = np.zeros(diag_size, dtype=accum_dtype)
    for row in range(diag_size):
        start = int(indptr_np[row])
        end = int(indptr_np[row + 1])
        mask = indices_np[start:end] == row
        if mask.any():
            out[row] = data_np[start:end][mask].sum(dtype=accum_dtype)
    return to_mx(out, dtype=data.dtype)


def csr_trace(
    data: mx.array,
    indices: mx.array,
    indptr: mx.array,
    shape: Shape2D,
) -> mx.array:
    data_np = to_numpy(data)
    indices_np = to_numpy(indices)
    indptr_np = to_numpy(indptr)
    diag_size = min(shape)
    accum_dtype = _reduction_accum_dtype(data, data_np)
    total = np.zeros((), dtype=accum_dtype)
    for row in range(diag_size):
        start = int(indptr_np[row])
        end = int(indptr_np[row + 1])
        mask = indices_np[start:end] == row
        if mask.any():
            total[...] = total + data_np[start:end][mask].sum(dtype=accum_dtype)
    return to_mx(total, dtype=data.dtype)


def _in_range(index_np, bound: int):
    """An index outside the declared shape contributes nothing.

    The kernels drop such an entry rather than write outside their buffers, so
    the extension-less path has to drop it too or the two disagree.
    """
    return (index_np >= 0) & (index_np < bound)


def _coo_entry_in_range(row_np, col_np, shape: Shape2D):
    return _in_range(row_np, shape[0]) & _in_range(col_np, shape[1])


def coo_row_sums(
    data: mx.array,
    row: mx.array,
    col: mx.array,
    shape: Shape2D,
) -> mx.array:
    data_np = to_numpy(data)
    row_np = to_numpy(row)
    col_np = to_numpy(col)
    keep = _coo_entry_in_range(row_np, col_np, shape)
    accum_dtype = _reduction_accum_dtype(data, data_np)
    out = np.zeros(shape[0], dtype=accum_dtype)
    np.add.at(out, row_np[keep], data_np[keep])
    return to_mx(out, dtype=data.dtype)


def coo_col_sums(
    data: mx.array,
    row: mx.array,
    col: mx.array,
    shape: Shape2D,
) -> mx.array:
    data_np = to_numpy(data)
    row_np = to_numpy(row)
    col_np = to_numpy(col)
    keep = _coo_entry_in_range(row_np, col_np, shape)
    accum_dtype = _reduction_accum_dtype(data, data_np)
    out = np.zeros(shape[1], dtype=accum_dtype)
    np.add.at(out, col_np[keep], data_np[keep])
    return to_mx(out, dtype=data.dtype)


def _coo_coordinate_accumulator(data_np, row_np, col_np):
    accum = {}
    for value, r, c in zip(data_np, row_np, col_np, strict=True):
        key = (int(r), int(c))
        accum[key] = accum.get(key, 0) + value
    return accum


def coo_row_norms(
    data: mx.array,
    row: mx.array,
    col: mx.array,
    shape: Shape2D,
) -> mx.array:
    data_np = to_numpy(data)
    row_np = to_numpy(row)
    col_np = to_numpy(col)
    keep = _coo_entry_in_range(row_np, col_np, shape)
    out = np.zeros(shape[0], dtype=np.float32)
    accumulator = _coo_coordinate_accumulator(data_np[keep], row_np[keep], col_np[keep])
    for (r, _), value in accumulator.items():
        out[r] += np.abs(value) ** 2
    return to_mx(np.sqrt(out).astype(np.float32, copy=False), dtype=mx.float32)


def coo_col_norms(
    data: mx.array,
    row: mx.array,
    col: mx.array,
    shape: Shape2D,
) -> mx.array:
    data_np = to_numpy(data)
    row_np = to_numpy(row)
    col_np = to_numpy(col)
    keep = _coo_entry_in_range(row_np, col_np, shape)
    out = np.zeros(shape[1], dtype=np.float32)
    accumulator = _coo_coordinate_accumulator(data_np[keep], row_np[keep], col_np[keep])
    for (_, c), value in accumulator.items():
        out[c] += np.abs(value) ** 2
    return to_mx(np.sqrt(out).astype(np.float32, copy=False), dtype=mx.float32)


def coo_diagonal(
    data: mx.array,
    row: mx.array,
    col: mx.array,
    shape: Shape2D,
) -> mx.array:
    data_np = to_numpy(data)
    row_np = to_numpy(row)
    col_np = to_numpy(col)
    diag_size = min(shape)
    accum_dtype = _reduction_accum_dtype(data, data_np)
    out = np.zeros(diag_size, dtype=accum_dtype)
    mask = (row_np == col_np) & _in_range(row_np, diag_size)
    np.add.at(out, row_np[mask], data_np[mask])
    return to_mx(out, dtype=data.dtype)


def coo_trace(
    data: mx.array,
    row: mx.array,
    col: mx.array,
    shape: Shape2D,
) -> mx.array:
    data_np = to_numpy(data)
    row_np = to_numpy(row)
    col_np = to_numpy(col)
    diag_size = min(shape)
    accum_dtype = _reduction_accum_dtype(data, data_np)
    mask = (row_np == col_np) & _in_range(row_np, diag_size)
    total = np.asarray(data_np[mask].sum(dtype=accum_dtype), dtype=accum_dtype)
    return to_mx(total, dtype=data.dtype)


def csc_col_sums(
    data: mx.array,
    indices: mx.array,
    indptr: mx.array,
    shape: Shape2D,
) -> mx.array:
    data_np = to_numpy(data)
    indices_np = to_numpy(indices)
    indptr_np = to_numpy(indptr)
    accum_dtype = _reduction_accum_dtype(data, data_np)
    out = np.zeros(shape[1], dtype=accum_dtype)
    for col in range(shape[1]):
        start = int(indptr_np[col])
        end = int(indptr_np[col + 1])
        out[col] = data_np[start:end][_in_range(indices_np[start:end], shape[0])].sum(
            dtype=accum_dtype
        )
    return to_mx(out, dtype=data.dtype)


def csc_row_sums(
    data: mx.array,
    indices: mx.array,
    indptr: mx.array,
    shape: Shape2D,
) -> mx.array:
    data_np = to_numpy(data)
    indices_np = to_numpy(indices)
    indptr_np = to_numpy(indptr)
    accum_dtype = _reduction_accum_dtype(data, data_np)
    out = np.zeros(shape[0], dtype=accum_dtype)
    for col in range(shape[1]):
        start = int(indptr_np[col])
        end = int(indptr_np[col + 1])
        rows = indices_np[start:end]
        keep = _in_range(rows, shape[0])
        np.add.at(out, rows[keep], data_np[start:end][keep])
    return to_mx(out, dtype=data.dtype)


def csc_col_norms(
    data: mx.array,
    indices: mx.array,
    indptr: mx.array,
    shape: Shape2D,
) -> mx.array:
    data_np = to_numpy(data)
    indices_np = to_numpy(indices)
    indptr_np = to_numpy(indptr)
    out = np.zeros(shape[1], dtype=np.float32)
    for col in range(shape[1]):
        accum = {}
        for p in range(int(indptr_np[col]), int(indptr_np[col + 1])):
            if not _in_range(indices_np[p], shape[0]):
                continue
            row = int(indices_np[p])
            accum[row] = accum.get(row, 0) + data_np[p]
        out[col] = np.sqrt(sum(np.abs(value) ** 2 for value in accum.values()))
    return to_mx(out, dtype=mx.float32)


def csc_row_norms(
    data: mx.array,
    indices: mx.array,
    indptr: mx.array,
    shape: Shape2D,
) -> mx.array:
    data_np = to_numpy(data)
    indices_np = to_numpy(indices)
    indptr_np = to_numpy(indptr)
    accum = {}
    for col in range(shape[1]):
        for p in range(int(indptr_np[col]), int(indptr_np[col + 1])):
            if not _in_range(indices_np[p], shape[0]):
                continue
            key = (int(indices_np[p]), col)
            accum[key] = accum.get(key, 0) + data_np[p]
    out = np.zeros(shape[0], dtype=np.float32)
    for (row, _), value in accum.items():
        out[row] += np.abs(value) ** 2
    return to_mx(np.sqrt(out).astype(np.float32, copy=False), dtype=mx.float32)


def csc_diagonal(
    data: mx.array,
    indices: mx.array,
    indptr: mx.array,
    shape: Shape2D,
) -> mx.array:
    data_np = to_numpy(data)
    indices_np = to_numpy(indices)
    indptr_np = to_numpy(indptr)
    diag_size = min(shape)
    accum_dtype = _reduction_accum_dtype(data, data_np)
    out = np.zeros(diag_size, dtype=accum_dtype)
    for col in range(diag_size):
        start = int(indptr_np[col])
        end = int(indptr_np[col + 1])
        mask = indices_np[start:end] == col
        if mask.any():
            out[col] = data_np[start:end][mask].sum(dtype=accum_dtype)
    return to_mx(out, dtype=data.dtype)


def csc_trace(
    data: mx.array,
    indices: mx.array,
    indptr: mx.array,
    shape: Shape2D,
) -> mx.array:
    data_np = to_numpy(data)
    indices_np = to_numpy(indices)
    indptr_np = to_numpy(indptr)
    diag_size = min(shape)
    accum_dtype = _reduction_accum_dtype(data, data_np)
    total = np.zeros((), dtype=accum_dtype)
    for col in range(diag_size):
        start = int(indptr_np[col])
        end = int(indptr_np[col + 1])
        mask = indices_np[start:end] == col
        if mask.any():
            total[...] = total + data_np[start:end][mask].sum(dtype=accum_dtype)
    return to_mx(total, dtype=data.dtype)


def batched_dense_product(dense: mx.array, rhs: mx.array, *, vectors: bool) -> mx.array:
    if (
        dense.dtype == mx.float32
        and mx.default_device() == mx.gpu
        and mx.metal.is_nax_available()
    ):
        # A separate GEMV for each vector or RHS column keeps full input precision.
        columns = rhs if vectors else mx.swapaxes(rhs, -1, -2)
        result = mx.squeeze(mx.matmul(dense, columns[..., None]), axis=-1)
        return result if vectors else mx.swapaxes(result, -1, -2)
    if vectors:
        return rhs @ mx.transpose(dense)
    return mx.matmul(dense, rhs)


def csr_matvec(
    data: mx.array,
    indices: mx.array,
    indptr: mx.array,
    x: mx.array,
    shape: Shape2D,
) -> mx.array:
    data_np = to_numpy(data)
    indices_np = to_numpy(indices)
    indptr_np = to_numpy(indptr)
    x_np = to_numpy(x)
    out = np.zeros(shape[0], dtype=np.result_type(data_np.dtype, x_np.dtype))
    for row in range(shape[0]):
        start = int(indptr_np[row])
        end = int(indptr_np[row + 1])
        keep = _in_range(indices_np[start:end], shape[1])
        out[row] = np.dot(data_np[start:end][keep], x_np[indices_np[start:end][keep]])
    return to_mx(out, dtype=data.dtype)


def csc_matvec(
    data: mx.array,
    indices: mx.array,
    indptr: mx.array,
    x: mx.array,
    shape: Shape2D,
) -> mx.array:
    data_np = to_numpy(data)
    indices_np = to_numpy(indices)
    indptr_np = to_numpy(indptr)
    x_np = to_numpy(x)
    out = np.zeros(shape[0], dtype=np.result_type(data_np.dtype, x_np.dtype))
    for col in range(shape[1]):
        start = int(indptr_np[col])
        end = int(indptr_np[col + 1])
        keep = _in_range(indices_np[start:end], shape[0])
        np.add.at(
            out, indices_np[start:end][keep], data_np[start:end][keep] * x_np[col]
        )
    return to_mx(out, dtype=data.dtype)


def coo_matvec(
    data: mx.array,
    row: mx.array,
    col: mx.array,
    x: mx.array,
    shape: Shape2D,
) -> mx.array:
    data_np = to_numpy(data)
    row_np = to_numpy(row)
    col_np = to_numpy(col)
    x_np = to_numpy(x)
    out = np.zeros(shape[0], dtype=np.result_type(data_np.dtype, x_np.dtype))
    keep = _entries_in_range(row_np, col_np, shape)
    np.add.at(out, row_np[keep], data_np[keep] * x_np[col_np[keep]])
    return to_mx(out, dtype=data.dtype)


def csr_matvec_transpose(
    data: mx.array,
    indices: mx.array,
    indptr: mx.array,
    x: mx.array,
    shape: Shape2D,
) -> mx.array:
    data_np = to_numpy(data)
    indices_np = to_numpy(indices)
    indptr_np = to_numpy(indptr)
    x_np = to_numpy(x)
    out = np.zeros(shape[1], dtype=np.result_type(data_np.dtype, x_np.dtype))
    for row in range(shape[0]):
        start = int(indptr_np[row])
        end = int(indptr_np[row + 1])
        keep = _in_range(indices_np[start:end], shape[1])
        np.add.at(
            out, indices_np[start:end][keep], data_np[start:end][keep] * x_np[row]
        )
    return to_mx(out, dtype=data.dtype)


def csc_matvec_transpose(
    data: mx.array,
    indices: mx.array,
    indptr: mx.array,
    x: mx.array,
    shape: Shape2D,
) -> mx.array:
    data_np = to_numpy(data)
    indices_np = to_numpy(indices)
    indptr_np = to_numpy(indptr)
    x_np = to_numpy(x)
    out = np.zeros(shape[1], dtype=np.result_type(data_np.dtype, x_np.dtype))
    for col in range(shape[1]):
        start = int(indptr_np[col])
        end = int(indptr_np[col + 1])
        keep = _in_range(indices_np[start:end], shape[0])
        out[col] = np.dot(data_np[start:end][keep], x_np[indices_np[start:end][keep]])
    return to_mx(out, dtype=data.dtype)


def csr_matmul(
    data: mx.array,
    indices: mx.array,
    indptr: mx.array,
    rhs: mx.array,
    shape: Shape2D,
) -> mx.array:
    data_np = to_numpy(data)
    indices_np = to_numpy(indices)
    indptr_np = to_numpy(indptr)
    rhs_np = to_numpy(rhs)
    out = np.zeros(
        (shape[0], rhs_np.shape[1]),
        dtype=np.result_type(data_np.dtype, rhs_np.dtype),
    )
    for row in range(shape[0]):
        start = int(indptr_np[row])
        end = int(indptr_np[row + 1])
        for p in range(start, end):
            if not _in_range(indices_np[p], shape[1]):
                continue
            out[row] += data_np[p] * rhs_np[indices_np[p]]
    return to_mx(out, dtype=data.dtype)


def csc_matmul(
    data: mx.array,
    indices: mx.array,
    indptr: mx.array,
    rhs: mx.array,
    shape: Shape2D,
) -> mx.array:
    data_np = to_numpy(data)
    indices_np = to_numpy(indices)
    indptr_np = to_numpy(indptr)
    rhs_np = to_numpy(rhs)
    out = np.zeros(
        (shape[0], rhs_np.shape[1]),
        dtype=np.result_type(data_np.dtype, rhs_np.dtype),
    )
    for col in range(shape[1]):
        start = int(indptr_np[col])
        end = int(indptr_np[col + 1])
        for p in range(start, end):
            if not _in_range(indices_np[p], shape[0]):
                continue
            out[indices_np[p]] += data_np[p] * rhs_np[col]
    return to_mx(out, dtype=data.dtype)


def coo_matmul(
    data: mx.array,
    row: mx.array,
    col: mx.array,
    rhs: mx.array,
    shape: Shape2D,
) -> mx.array:
    data_np = to_numpy(data)
    row_np = to_numpy(row)
    col_np = to_numpy(col)
    rhs_np = to_numpy(rhs)
    out = np.zeros(
        (shape[0], rhs_np.shape[1]),
        dtype=np.result_type(data_np.dtype, rhs_np.dtype),
    )
    keep = _entries_in_range(row_np, col_np, shape)
    for p, (r, c) in enumerate(zip(row_np, col_np, strict=True)):
        if not keep[p]:
            continue
        out[r] += data_np[p] * rhs_np[c]
    return to_mx(out, dtype=data.dtype)


def csr_matmat(lhs, rhs):
    if lhs.shape[1] != rhs.shape[0]:
        raise ValueError(
            "CSR sparse-sparse matmul dimension mismatch: "
            f"{lhs.shape} @ {rhs.shape}."
        )
    if lhs.data.dtype != rhs.data.dtype:
        raise TypeError(
            "CSR sparse-sparse matmul requires matching value dtypes, "
            f"got {lhs.data.dtype} and {rhs.data.dtype}."
        )

    lhs_data = to_numpy(lhs.data)
    lhs_indices = to_numpy(lhs.indices)
    lhs_indptr = to_numpy(lhs.indptr)
    rhs_data = to_numpy(rhs.data)
    rhs_indices = to_numpy(rhs.indices)
    rhs_indptr = to_numpy(rhs.indptr)

    index_dtype = np.promote_types(lhs_indices.dtype, rhs_indices.dtype)
    out_data = []
    out_indices = []
    out_indptr = np.zeros(lhs.shape[0] + 1, dtype=index_dtype)

    for row in range(lhs.shape[0]):
        accum = {}
        for lhs_pos in range(int(lhs_indptr[row]), int(lhs_indptr[row + 1])):
            rhs_row = int(lhs_indices[lhs_pos])
            if not _in_range(rhs_row, rhs.shape[0]):
                continue
            lhs_value = lhs_data[lhs_pos]
            for rhs_pos in range(
                int(rhs_indptr[rhs_row]), int(rhs_indptr[rhs_row + 1])
            ):
                col = int(rhs_indices[rhs_pos])
                if not _in_range(col, rhs.shape[1]):
                    continue
                accum[col] = accum.get(col, 0) + lhs_value * rhs_data[rhs_pos]

        for col in sorted(accum):
            value = accum[col]
            if value != 0:
                out_indices.append(col)
                out_data.append(value)
        out_indptr[row + 1] = len(out_data)

    if out_data:
        data_arr = np.asarray(out_data, dtype=lhs_data.dtype)
        indices_arr = np.asarray(out_indices, dtype=index_dtype)
    else:
        data_arr = np.empty((0,), dtype=lhs_data.dtype)
        indices_arr = np.empty((0,), dtype=index_dtype)

    return (
        to_mx(data_arr, dtype=lhs.data.dtype),
        to_mx(
            indices_arr,
            dtype=lhs.indices.dtype if lhs.index_dtype == rhs.index_dtype else mx.int64,
        ),
        to_mx(
            out_indptr,
            dtype=lhs.indptr.dtype if lhs.index_dtype == rhs.index_dtype else mx.int64,
        ),
    )


def coo_matmat(lhs, rhs):
    if lhs.shape[1] != rhs.shape[0]:
        raise ValueError(
            "COO sparse-sparse matmul dimension mismatch: "
            f"{lhs.shape} @ {rhs.shape}."
        )
    if lhs.data.dtype != rhs.data.dtype:
        raise TypeError(
            "COO sparse-sparse matmul requires matching value dtypes, "
            f"got {lhs.data.dtype} and {rhs.data.dtype}."
        )

    lhs_data = to_numpy(lhs.data)
    lhs_row = to_numpy(lhs.row)
    lhs_col = to_numpy(lhs.col)
    rhs_data = to_numpy(rhs.data)
    rhs_row = to_numpy(rhs.row)
    rhs_col = to_numpy(rhs.col)

    rhs_by_row = [[] for _ in range(rhs.shape[0])]
    for pos, row in enumerate(rhs_row):
        if not _coo_entry_in_range(row, rhs_col[pos], rhs.shape):
            continue
        rhs_by_row[int(row)].append(pos)

    lhs_by_row = [[] for _ in range(lhs.shape[0])]
    for pos, row in enumerate(lhs_row):
        if not _coo_entry_in_range(row, lhs_col[pos], lhs.shape):
            continue
        lhs_by_row[int(row)].append(pos)

    index_dtype = np.promote_types(lhs_row.dtype, rhs_row.dtype)
    out_data = []
    out_row = []
    out_col = []
    for row in range(lhs.shape[0]):
        accum = {}
        for lhs_pos in lhs_by_row[row]:
            rhs_k = int(lhs_col[lhs_pos])
            lhs_value = lhs_data[lhs_pos]
            for rhs_pos in rhs_by_row[rhs_k]:
                col = int(rhs_col[rhs_pos])
                accum[col] = accum.get(col, 0) + lhs_value * rhs_data[rhs_pos]
        for col in sorted(accum):
            value = accum[col]
            if value != 0:
                out_data.append(value)
                out_row.append(row)
                out_col.append(col)

    if out_data:
        data_arr = np.asarray(out_data, dtype=lhs_data.dtype)
        row_arr = np.asarray(out_row, dtype=index_dtype)
        col_arr = np.asarray(out_col, dtype=index_dtype)
    else:
        data_arr = np.empty((0,), dtype=lhs_data.dtype)
        row_arr = np.empty((0,), dtype=index_dtype)
        col_arr = np.empty((0,), dtype=index_dtype)

    out_dtype = lhs.row.dtype if lhs.index_dtype == rhs.index_dtype else mx.int64
    return (
        to_mx(data_arr, dtype=lhs.data.dtype),
        to_mx(row_arr, dtype=out_dtype),
        to_mx(col_arr, dtype=out_dtype),
    )


def csc_matmat(lhs, rhs):
    if lhs.shape[1] != rhs.shape[0]:
        raise ValueError(
            "CSC sparse-sparse matmul dimension mismatch: "
            f"{lhs.shape} @ {rhs.shape}."
        )
    if lhs.data.dtype != rhs.data.dtype:
        raise TypeError(
            "CSC sparse-sparse matmul requires matching value dtypes, "
            f"got {lhs.data.dtype} and {rhs.data.dtype}."
        )

    lhs_data = to_numpy(lhs.data)
    lhs_indices = to_numpy(lhs.indices)
    lhs_indptr = to_numpy(lhs.indptr)
    rhs_data = to_numpy(rhs.data)
    rhs_indices = to_numpy(rhs.indices)
    rhs_indptr = to_numpy(rhs.indptr)

    index_dtype = np.promote_types(lhs_indices.dtype, rhs_indices.dtype)
    out_data = []
    out_indices = []
    out_indptr = np.zeros(rhs.shape[1] + 1, dtype=index_dtype)

    for col in range(rhs.shape[1]):
        accum = {}
        for rhs_pos in range(int(rhs_indptr[col]), int(rhs_indptr[col + 1])):
            lhs_col = int(rhs_indices[rhs_pos])
            if not _in_range(lhs_col, lhs.shape[1]):
                continue
            rhs_value = rhs_data[rhs_pos]
            for lhs_pos in range(
                int(lhs_indptr[lhs_col]), int(lhs_indptr[lhs_col + 1])
            ):
                row = int(lhs_indices[lhs_pos])
                if not _in_range(row, lhs.shape[0]):
                    continue
                accum[row] = accum.get(row, 0) + lhs_data[lhs_pos] * rhs_value

        for row in sorted(accum):
            value = accum[row]
            if value != 0:
                out_indices.append(row)
                out_data.append(value)
        out_indptr[col + 1] = len(out_data)

    if out_data:
        data_arr = np.asarray(out_data, dtype=lhs_data.dtype)
        indices_arr = np.asarray(out_indices, dtype=index_dtype)
    else:
        data_arr = np.empty((0,), dtype=lhs_data.dtype)
        indices_arr = np.empty((0,), dtype=index_dtype)

    out_dtype = lhs.indices.dtype if lhs.index_dtype == rhs.index_dtype else mx.int64
    return (
        to_mx(data_arr, dtype=lhs.data.dtype),
        to_mx(indices_arr, dtype=out_dtype),
        to_mx(out_indptr, dtype=out_dtype),
    )


def csr_matmul_transpose(
    data: mx.array,
    indices: mx.array,
    indptr: mx.array,
    rhs: mx.array,
    shape: Shape2D,
) -> mx.array:
    data_np = to_numpy(data)
    indices_np = to_numpy(indices)
    indptr_np = to_numpy(indptr)
    rhs_np = to_numpy(rhs)
    out = np.zeros(
        (shape[1], rhs_np.shape[1]),
        dtype=np.result_type(data_np.dtype, rhs_np.dtype),
    )
    for row in range(shape[0]):
        start = int(indptr_np[row])
        end = int(indptr_np[row + 1])
        for p in range(start, end):
            if not _in_range(indices_np[p], shape[1]):
                continue
            out[indices_np[p]] += data_np[p] * rhs_np[row]
    return to_mx(out, dtype=data.dtype)


def csc_matmul_transpose(
    data: mx.array,
    indices: mx.array,
    indptr: mx.array,
    rhs: mx.array,
    shape: Shape2D,
) -> mx.array:
    data_np = to_numpy(data)
    indices_np = to_numpy(indices)
    indptr_np = to_numpy(indptr)
    rhs_np = to_numpy(rhs)
    out = np.zeros(
        (shape[1], rhs_np.shape[1]),
        dtype=np.result_type(data_np.dtype, rhs_np.dtype),
    )
    for col in range(shape[1]):
        start = int(indptr_np[col])
        end = int(indptr_np[col + 1])
        for p in range(start, end):
            if not _in_range(indices_np[p], shape[0]):
                continue
            out[col] += data_np[p] * rhs_np[indices_np[p]]
    return to_mx(out, dtype=data.dtype)


def csr_transpose(
    data: mx.array,
    indices: mx.array,
    indptr: mx.array,
    shape: Shape2D,
):
    data_np = to_numpy(data)
    indices_np = to_numpy(indices)
    indptr_np = to_numpy(indptr)

    row = np.full(data_np.shape[0], -1, dtype=indices_np.dtype)
    for r in range(shape[0]):
        row[indptr_np[r] : indptr_np[r + 1]] = r

    return coo_to_csr(
        to_mx(data_np, dtype=data.dtype),
        to_mx(indices_np.astype(indices_np.dtype, copy=False), dtype=indices.dtype),
        to_mx(row, dtype=indices.dtype),
        (shape[1], shape[0]),
    )


def csr_to_csc(
    data: mx.array,
    indices: mx.array,
    indptr: mx.array,
    shape: Shape2D,
):
    data_np = to_numpy(data)
    indices_np = to_numpy(indices)
    indptr_np = to_numpy(indptr)

    row = np.full(data_np.shape[0], -1, dtype=indices_np.dtype)
    for r in range(shape[0]):
        row[indptr_np[r] : indptr_np[r + 1]] = r

    return coo_to_csc(
        to_mx(data_np, dtype=data.dtype),
        to_mx(row, dtype=indices.dtype),
        to_mx(indices_np.astype(indices_np.dtype, copy=False), dtype=indices.dtype),
        shape,
    )


def csc_to_csr(
    data: mx.array,
    indices: mx.array,
    indptr: mx.array,
    shape: Shape2D,
):
    data_np = to_numpy(data)
    indices_np = to_numpy(indices)
    indptr_np = to_numpy(indptr)

    col = np.full(data_np.shape[0], -1, dtype=indices_np.dtype)
    for c in range(shape[1]):
        col[indptr_np[c] : indptr_np[c + 1]] = c

    return coo_to_csr(
        to_mx(data_np, dtype=data.dtype),
        to_mx(indices_np.astype(indices_np.dtype, copy=False), dtype=indices.dtype),
        to_mx(col, dtype=indices.dtype),
        shape,
    )


def csr_conjugate(data: mx.array) -> mx.array:
    return mx.conjugate(data)


def sort_csr_indices(
    data: mx.array,
    indices: mx.array,
    indptr: mx.array,
):
    data_np = to_numpy(data)
    indices_np = to_numpy(indices)
    indptr_np = to_numpy(indptr)

    out_data = data_np.copy()
    out_indices = indices_np.copy()
    for row in range(indptr_np.size - 1):
        start = int(indptr_np[row])
        end = int(indptr_np[row + 1])
        order = np.argsort(out_indices[start:end], kind="stable")
        out_data[start:end] = out_data[start:end][order]
        out_indices[start:end] = out_indices[start:end][order]
    return (
        to_mx(out_data, dtype=data.dtype),
        to_mx(out_indices, dtype=indices.dtype),
        indptr,
    )


def sort_csc_indices(
    data: mx.array,
    indices: mx.array,
    indptr: mx.array,
):
    data_np = to_numpy(data)
    indices_np = to_numpy(indices)
    indptr_np = to_numpy(indptr)

    out_data = data_np.copy()
    out_indices = indices_np.copy()
    for col in range(indptr_np.size - 1):
        start = int(indptr_np[col])
        end = int(indptr_np[col + 1])
        order = np.argsort(out_indices[start:end], kind="stable")
        out_data[start:end] = out_data[start:end][order]
        out_indices[start:end] = out_indices[start:end][order]
    return (
        to_mx(out_data, dtype=data.dtype),
        to_mx(out_indices, dtype=indices.dtype),
        indptr,
    )


def sum_csr_duplicates(
    data: mx.array,
    indices: mx.array,
    indptr: mx.array,
):
    data_np = to_numpy(data)
    indices_np = to_numpy(indices)
    indptr_np = to_numpy(indptr)

    out_data = []
    out_indices = []
    out_indptr = np.zeros_like(indptr_np)

    for row in range(indptr_np.size - 1):
        start = int(indptr_np[row])
        end = int(indptr_np[row + 1])
        row_indices = indices_np[start:end]
        row_data = data_np[start:end]
        if row_indices.size:
            unique, first = np.unique(row_indices, return_index=True)
            order = np.argsort(first)
            for col in unique[order]:
                mask = row_indices == col
                out_indices.append(col)
                out_data.append(row_data[mask].sum())
        out_indptr[row + 1] = len(out_data)

    if out_data:
        data_arr = np.asarray(out_data, dtype=data_np.dtype)
        indices_arr = np.asarray(out_indices, dtype=indices_np.dtype)
    else:
        data_arr = np.empty((0,), dtype=data_np.dtype)
        indices_arr = np.empty((0,), dtype=indices_np.dtype)

    return (
        to_mx(data_arr, dtype=data.dtype),
        to_mx(indices_arr, dtype=indices.dtype),
        to_mx(out_indptr, dtype=indptr.dtype),
    )


def sum_csc_duplicates(
    data: mx.array,
    indices: mx.array,
    indptr: mx.array,
):
    data_np = to_numpy(data)
    indices_np = to_numpy(indices)
    indptr_np = to_numpy(indptr)

    out_data = []
    out_indices = []
    out_indptr = np.zeros_like(indptr_np)

    for col in range(indptr_np.size - 1):
        start = int(indptr_np[col])
        end = int(indptr_np[col + 1])
        col_indices = indices_np[start:end]
        col_data = data_np[start:end]
        if col_indices.size:
            unique, first = np.unique(col_indices, return_index=True)
            order = np.argsort(first)
            for row in unique[order]:
                mask = col_indices == row
                out_indices.append(row)
                out_data.append(col_data[mask].sum())
        out_indptr[col + 1] = len(out_data)

    if out_data:
        data_arr = np.asarray(out_data, dtype=data_np.dtype)
        indices_arr = np.asarray(out_indices, dtype=indices_np.dtype)
    else:
        data_arr = np.empty((0,), dtype=data_np.dtype)
        indices_arr = np.empty((0,), dtype=indices_np.dtype)

    return (
        to_mx(data_arr, dtype=data.dtype),
        to_mx(indices_arr, dtype=indices.dtype),
        to_mx(out_indptr, dtype=indptr.dtype),
    )


def fromdense(
    dense: mx.array,
    *,
    index_dtype,
    threshold: float,
):
    dense_np = to_numpy(dense)
    if index_dtype == mx.int32:
        index_np_dtype = np.int32
    elif index_dtype == mx.int64:
        index_np_dtype = np.int64
    else:
        raise TypeError(f"index_dtype must be mx.int32 or mx.int64, got {index_dtype}.")

    if threshold == 0:
        mask = dense_np != 0
    else:
        mask = np.abs(dense_np) > threshold
    row, col = np.nonzero(mask)
    data = dense_np[row, col]

    indptr = np.zeros(dense_np.shape[0] + 1, dtype=index_np_dtype)
    if row.size:
        counts = np.bincount(row.astype(np.int64), minlength=dense_np.shape[0])
        indptr[1:] = np.cumsum(counts, dtype=index_np_dtype)

    return (
        to_mx(data, dtype=dense.dtype),
        to_mx(col.astype(index_np_dtype, copy=False), dtype=index_dtype),
        to_mx(indptr, dtype=index_dtype),
    )

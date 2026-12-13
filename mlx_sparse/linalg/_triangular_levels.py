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

"""Validated CPU level schedules for canonical CSR triangular systems."""

from __future__ import annotations

from dataclasses import dataclass, field
from operator import index

import mlx.core as mx
import numpy as np

import mlx_sparse._native as _native
from mlx_sparse._csr import CSRArray

_MAX = np.iinfo(np.int32).max


def _structure(A):
    if not isinstance(A, CSRArray) and getattr(A, "format", None) != "csr":
        raise TypeError("expected a canonical CSR matrix")
    shape = tuple(map(index, A.shape))
    if len(shape) != 2 or shape[0] <= 0 or shape[0] != shape[1]:
        raise ValueError("expected a non-empty square matrix")
    if shape[0] >= _MAX or A.indices.size > _MAX:
        raise OverflowError("CSR dimensions exceed int32 schedule limits")
    ptr, cols = np.asarray(A.indptr), np.asarray(A.indices)
    if ptr.dtype not in (np.int32, np.int64) or ptr.dtype != cols.dtype:
        raise TypeError("indices and indptr must share an int32 or int64 dtype")
    if ptr.shape != (shape[0] + 1,) or cols.ndim != 1 or A.data.shape != cols.shape:
        raise ValueError("incompatible CSR buffer shapes")
    return shape, ptr, cols


def _row_blocks(ptr):
    # Generate at most O(n) temporary row IDs, even for very dense rows.
    n = len(ptr) - 1
    rows = np.arange(n, dtype=np.int32)
    counts = np.diff(ptr)
    if np.any(counts > n):
        raise ValueError("too many columns in a canonical CSR row")
    step = max(n, 65536)
    if ptr[-1] <= step:
        yield 0, np.repeat(rows, counts)
        return
    start = 0
    while start < n:
        end = int(np.searchsorted(ptr, int(ptr[start]) + step, side="right")) - 1
        yield int(ptr[start]), np.repeat(rows[start:end], counts[start:end])
        start = end


def _diagonal(ptr, cols, unit_diagonal):
    n = len(ptr) - 1
    if ptr[0] != 0 or ptr[-1] != len(cols) or np.any(ptr[1:] < ptr[:-1]):
        raise ValueError("invalid CSR indptr")
    if cols.size and (cols.min() < 0 or cols.max() >= n):
        raise ValueError("out-of-bounds CSR column")
    diag = np.full(n, -1, dtype=np.int32)
    for offset, rows in _row_blocks(ptr):
        block = cols[offset : offset + len(rows)]
        if np.any((rows[1:] == rows[:-1]) & (block[1:] <= block[:-1])):
            raise ValueError("canonical CSR requires strictly increasing columns")
        hits = np.flatnonzero(rows == block)
        diag[rows[hits]] = hits + offset
    if not unit_diagonal and np.any(diag == -1):
        raise ValueError("missing diagonal")
    return diag


@dataclass(frozen=True, slots=True, eq=False)
class TriangularAnalysis:
    """Value-independent snapshot. Validate before each reuse."""

    shape: tuple[int, int]
    lower: bool
    unit_diagonal: bool
    indptr: np.ndarray
    indices: np.ndarray
    level_ptr: np.ndarray
    row_ids: np.ndarray
    diag_pos: np.ndarray
    _tables: tuple[mx.array, ...] | None = field(default=None, init=False, repr=False)

    def __post_init__(self):
        for name in ("indptr", "indices", "level_ptr", "row_ids", "diag_pos"):
            arr = getattr(self, name)
            if arr.ndim != 1 or arr.dtype != np.int32:
                raise ValueError(f"{name} must be an int32 vector")
            # bytes-backed arrays cannot have their write flag reset.
            object.__setattr__(self, name, np.frombuffer(arr.tobytes(), np.int32))
        check_schedule(self)

    def validate(self, A, *, lower: bool, unit_diagonal: bool) -> None:
        """Check structural equality without reading data or trusting CSR flags."""
        shape, ptr, cols = _structure(A)
        if (
            self.shape != shape
            or self.lower != lower
            or self.unit_diagonal != unit_diagonal
            or not np.array_equal(self.indptr, ptr)
            or not np.array_equal(self.indices, cols)
        ):
            raise ValueError("triangular structure or options changed")

    def device_tables(self) -> tuple[mx.array, mx.array, mx.array]:
        """Lazily materialize MLX int32 diagonal positions, level offsets and rows."""
        if self._tables is None:
            tables = (
                mx.array(self.diag_pos),
                mx.array(self.level_ptr),
                mx.array(self.row_ids),
            )
            object.__setattr__(self, "_tables", tables)
        # Separate wrappers keep callers' item assignments out of the cache.
        diag, offsets, rows = self._tables
        return diag[:], offsets[:], rows[:]

    def stats(self):
        """Describe layer widths and persistent host buffer sizes."""
        widths = np.diff(self.level_ptr)
        return {
            "levels": len(widths),
            "max_width": int(widths.max()),
            "mean_width": float(widths.mean()),
            "singleton_fraction": float((widths == 1).mean()),
            "nbytes": sum(
                a.nbytes
                for a in (
                    self.indptr,
                    self.indices,
                    self.level_ptr,
                    self.row_ids,
                    self.diag_pos,
                )
            ),
        }


def check_schedule(analysis: TriangularAnalysis) -> None:
    """Check every dependency and permutation independently of native scheduling."""
    n = len(analysis.indptr) - 1
    ptr, rows = analysis.level_ptr, analysis.row_ids
    if (
        n <= 0
        or analysis.shape != (n, n)
        or len(ptr) < 2
        or ptr[0] != 0
        or ptr[-1] != n
        or np.any(ptr[1:] <= ptr[:-1])
    ):
        raise ValueError("invalid level offsets or matrix shape")
    if (
        len(rows) != n
        or rows.min() < 0
        or rows.max() >= n
        or np.any(np.bincount(rows) != 1)
    ):
        raise ValueError("invalid row permutation")
    diag = _diagonal(analysis.indptr, analysis.indices, analysis.unit_diagonal)
    if not np.array_equal(diag, analysis.diag_pos):
        raise ValueError("incorrect diagonal positions")
    level = np.empty(n, dtype=np.int32)
    level[rows] = np.repeat(np.arange(len(ptr) - 1, dtype=np.int32), np.diff(ptr))
    for offset, row in _row_blocks(analysis.indptr):
        col = analysis.indices[offset : offset + len(row)]
        pred = col < row if analysis.lower else col > row
        if np.any(pred & (level[col] >= level[row])):
            raise ValueError("dependency violates level order")


def analyze_triangular(
    A, *, lower: bool = True, unit_diagonal: bool = False
) -> TriangularAnalysis:
    """Build a complete stable schedule, including singleton levels."""
    shape, ptr, cols = _structure(A)
    lower, unit_diagonal = bool(lower), bool(unit_diagonal)
    diag = _diagonal(ptr, cols, unit_diagonal)
    ptr, cols = ptr.astype(np.int32, copy=False), cols.astype(np.int32, copy=False)
    offsets, rows = _native.csr_triangular_level_schedule(
        mx.array(cols), mx.array(ptr), shape, lower=lower
    )
    offsets, rows = np.asarray(offsets), np.asarray(rows)
    if offsets.size == 0:
        # The native CPU solver uses an empty pair to request serial row order.
        offsets = np.arange(shape[0] + 1, dtype=np.int32)
        rows = np.arange(shape[0], dtype=np.int32)
        if not lower:
            rows = rows[::-1]
    return TriangularAnalysis(
        shape, lower, unit_diagonal, ptr, cols, offsets, rows, diag
    )

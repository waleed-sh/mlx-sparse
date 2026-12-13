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

"""Public sparse triangular solve wrappers."""

from __future__ import annotations

import mlx.core as mx
import numpy as np

import mlx_sparse._native as _native
from mlx_sparse.experimental import experimental
from mlx_sparse.linalg._triangular_levels import TriangularAnalysis
from mlx_sparse.linalg.utils.arrays import ensure_rank1_or_rank2_rhs
from mlx_sparse.linalg.utils.factorization import as_csr as _as_csr
from mlx_sparse.linalg.utils.factorization import float32_csr as _float32_csr


@experimental
def spsolve_triangular(
    A,
    b,
    *,
    lower: bool = True,
    unit_diagonal: bool = False,
    analyzed=None,
) -> mx.array:
    """Solve a sparse triangular system with the native CSR kernel.

    This function solves ``A @ x = b`` for a square sparse triangular matrix
    ``A``.  Inputs are normalized to canonical CSR and float32 values before
    dispatching to the native ``csr_triangular_solve`` primitive.  The returned
    solution has the same rank as ``b``: rank-1 vector RHS inputs produce a
    rank-1 solution, and rank-2 matrix RHS inputs produce a rank-2 solution.

    With a reusable analysis, check the current matrix structure and pivots
    before dispatch. Vector solves can use the level schedule on Metal.
    These checks read CSR buffers on the host.

    Args:
        A: Square sparse triangular matrix.  ``CSRArray``, ``COOArray``,
            ``CSCArray``, and sparse-backed ``LinearOperator`` inputs are
            accepted and converted to canonical CSR without mutating ``A``.
        b: Right-hand side with shape ``(n,)`` or ``(n, nrhs)``.
        lower: When ``True`` (the default), treat ``A`` as lower triangular.
            When ``False``, treat it as upper triangular.
        unit_diagonal: When ``True``, diagonal entries are assumed to be one and
            are not read from ``A``.
        analyzed: Optional result of ``analyze_triangular`` for the same
            canonical CSR structure, direction and diagonal mode.

    Returns:
        The native triangular-solve result as a float32 MLX array.

    Raises:
        TypeError: If the sparse data or RHS dtype is unsupported.
        ValueError: If ``A`` is not square or if ``b`` has an incompatible
            shape, the structure changed, or a pivot is invalid.
        NotImplementedError: If the analysis type is not supported.
    """

    if analyzed is not None and not isinstance(analyzed, TriangularAnalysis):
        raise NotImplementedError("unsupported triangular analysis object")
    csr = _float32_csr(_as_csr(A))
    if csr.shape[0] != csr.shape[1]:
        raise ValueError(
            f"spsolve_triangular requires a square matrix, got {csr.shape}."
        )
    rhs = ensure_rank1_or_rank2_rhs(
        b,
        leading_dim=csr.shape[0],
        dtype=mx.float32,
        require_finite=True,
    )
    options = {}
    if analyzed is not None:
        analyzed.validate(csr, lower=lower, unit_diagonal=unit_diagonal)
        if not unit_diagonal:
            pivots = np.asarray(csr.data)[analyzed.diag_pos]
            if not np.all(np.isfinite(pivots)) or np.any(
                np.abs(pivots) <= np.finfo(np.float32).eps
            ):
                raise ValueError("zero or non-finite triangular pivot")
        if rhs.ndim == 1 and csr.indices.dtype == mx.int32:
            diag, offsets, rows = analyzed.device_tables()
            options = dict(diagonal_positions=diag, level_schedule=(offsets, rows))
    return _native.csr_triangular_solve(
        csr.data,
        csr.indices,
        csr.indptr,
        rhs,
        csr.shape,
        lower=bool(lower),
        unit_diagonal=bool(unit_diagonal),
        **options,
    )

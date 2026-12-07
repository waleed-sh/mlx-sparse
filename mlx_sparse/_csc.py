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

from dataclasses import dataclass

import mlx.core as mx

import mlx_sparse._native as _native
from mlx_sparse._csr import CSRArray
from mlx_sparse._typing import Shape2D, ValidationMode
from mlx_sparse._validation import (
    ensure_mx_array,
    normalize_shape,
    normalize_validation_mode,
    sanitize_scalar,
    validate_csc_metadata,
    validate_csc_values,
)


@dataclass(frozen=True, slots=True)
class CSCArray:
    """A 2D sparse matrix in Compressed Sparse Column (CSC) format.

    CSCArray stores a 2D sparse matrix using three MLX arrays:

    - **data**: non-zero values, shape ``(nnz,)``.
    - **indices**: row index of each stored value, shape ``(nnz,)``.
    - **indptr**: column pointer array, shape ``(n_cols + 1,)``.

    Column ``j`` spans ``data[indptr[j] : indptr[j+1]]`` with corresponding
    row indices ``indices[indptr[j] : indptr[j+1]]``. Duplicate row entries
    within a column are permitted unless the matrix is in canonical form.

    CSC is the column-compressed dual of CSR. It is the natural layout for
    operations that consume one full column at a time, such as transpose
    matvec, column-oriented canonicalization, and future direct factorization
    kernels.

    Construct through :func:`csc_array` to validate buffers and declarations.
    Full validation checks pointer endpoints, monotonicity, index bounds,
    and any declared sorted or canonical format. Direct ``CSCArray``
    construction only normalizes the shape.

    Native products, reductions, materialization, and format conversions
    discard out-of-range coordinates without reading or writing outside the
    corresponding dense dimensions. Full validation rejects such coordinates.
    Pointer arrays must still be valid. See :ref:`invalid-index-guards` for
    the operation scope and conversion storage behavior.

    Args:
        data: Non-zero values, shape ``(nnz,)``.
        indices: Row indices, shape ``(nnz,)``.
        indptr: Column pointer array, shape ``(n_cols + 1,)``.
        shape: Matrix dimensions as ``(n_rows, n_cols)``.
        sorted_indices: Hint that row indices within each column are sorted
            ascending. Defaults to ``False``.
        has_canonical_format: Hint that the matrix has sorted row indices and
            no duplicate row index in any column. Defaults to ``False``.
    """

    data: mx.array
    indices: mx.array
    indptr: mx.array
    shape: Shape2D
    sorted_indices: bool = False
    has_canonical_format: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "shape", normalize_shape(self.shape))

    @property
    def nnz(self) -> int:
        """Stored buffer length, including duplicates and unused conversion slots.

        For raw conversions that discard invalid entries, ``indptr[-1]``
        gives the active count. See :ref:`invalid-index-guards`.
        """
        return int(self.data.shape[0])

    @property
    def dtype(self):
        """Value dtype of the stored non-zeros."""
        return self.data.dtype

    @property
    def index_dtype(self):
        """Integer dtype used for ``indices`` and ``indptr``."""
        return self.indices.dtype

    @property
    def ndim(self) -> int:
        """Always 2. Sparse arrays in this package are rank-2."""
        return 2

    def __repr__(self) -> str:
        return (
            "CSCArray("
            f"shape={self.shape}, nnz={self.nnz}, dtype={self.dtype}, "
            f"index_dtype={self.index_dtype}, "
            f"sorted_indices={self.sorted_indices}, "
            f"has_canonical_format={self.has_canonical_format})"
        )

    def todense(self) -> mx.array:
        """Materialize the sparse matrix as a dense MLX array."""
        return _native.csc_todense(self.data, self.indices, self.indptr, self.shape)

    def row_sums(self) -> mx.array:
        """Return the sum of stored values in each CSC row."""
        from mlx_sparse._ops import csc_row_sums

        return csc_row_sums(self)

    def col_sums(self) -> mx.array:
        """Return the sum of stored values in each CSC column."""
        from mlx_sparse._ops import csc_col_sums

        return csc_col_sums(self)

    def column_sums(self) -> mx.array:
        """Alias for :meth:`col_sums`."""
        return self.col_sums()

    def row_norms(self) -> mx.array:
        """Return the dense-semantics L2 norm of each CSC row as ``float32``."""
        from mlx_sparse._ops import csc_row_norms

        return csc_row_norms(self)

    def col_norms(self) -> mx.array:
        """Return the dense-semantics L2 norm of each CSC column as ``float32``."""
        from mlx_sparse._ops import csc_col_norms

        return csc_col_norms(self)

    def column_norms(self) -> mx.array:
        """Alias for :meth:`col_norms`."""
        return self.col_norms()

    def diagonal(self) -> mx.array:
        """Return the summed main diagonal."""
        from mlx_sparse._ops import csc_diagonal

        return csc_diagonal(self)

    def trace(self) -> mx.array:
        """Return the summed main diagonal as a scalar."""
        from mlx_sparse._ops import csc_trace

        return csc_trace(self)

    def sum(self, axis=None) -> mx.array:
        """Sum sparse values over all entries, rows, or columns.

        ``axis=None`` returns a scalar, ``axis=1`` returns row sums, and
        ``axis=0`` returns column sums.
        """
        if axis is None:
            return mx.sum(self.col_sums())
        if axis in (1, -1):
            return self.row_sums()
        if axis in (0, -2):
            return self.col_sums()
        raise ValueError(f"CSCArray.sum axis must be None, 0, or 1; got {axis!r}.")

    def tocsr(self, *, canonical: bool | None = None) -> CSRArray:
        """Convert to :class:`~mlx_sparse.CSRArray`.

        Out-of-range entries are discarded. Raw output keeps the input buffer
        length and zero-fills unused slots beyond ``indptr[-1]``. Pass
        ``canonical=True`` for compact buffers with duplicates combined.
        See :ref:`invalid-index-guards`.

        Args:
            canonical: If ``True``, canonicalize the returned CSR matrix. If
                ``False`` or ``None`` (default), return the structural
                conversion as produced by the native count/prefix/fill path.
                The structural path preserves values but does not promise
                sorted output metadata on every backend.
        """
        data, indices, indptr = _native.csc_tocsr(
            self.data,
            self.indices,
            self.indptr,
            self.shape,
        )
        out = CSRArray(
            data=data,
            indices=indices,
            indptr=indptr,
            shape=self.shape,
            sorted_indices=False,
            has_canonical_format=False,
        )
        if canonical is True:
            return out.canonicalize()
        if canonical is False:
            return CSRArray(
                data=out.data,
                indices=out.indices,
                indptr=out.indptr,
                shape=out.shape,
                sorted_indices=out.sorted_indices,
                has_canonical_format=False,
            )
        return out

    def tocoo(self, *, canonical: bool | None = None):
        """Convert to :class:`~mlx_sparse.COOArray` without densifying.

        Direct CSC-to-COO conversion expands column pointers into COO column
        coordinates and reuses row-index and data arrays. That order is
        column-major, so ``canonical=True`` first converts through native CSR
        canonicalization to produce row-major, duplicate-free COO coordinates.

        Unused compressed slots receive a major coordinate of ``-1`` and
        remain excluded from COO operations. Use ``canonical=True`` to compact
        the source first. See :ref:`invalid-index-guards`.

        Args:
            canonical: If ``True``, return canonical row-major COO. If
                ``False`` or ``None`` (default), return the direct structural
                conversion with ``has_canonical_format=False``.

        Returns:
            A :class:`~mlx_sparse.COOArray` with the same shape and values.
        """
        if canonical is True:
            return self.tocsr(canonical=True).tocoo(canonical=True)

        from mlx_sparse._coo import COOArray

        data, row, col = _native.csc_tocoo(
            self.data,
            self.indices,
            self.indptr,
            self.shape,
        )
        return COOArray(
            data=data,
            row=row,
            col=col,
            shape=self.shape,
            has_canonical_format=False,
        )

    def sort_indices(self) -> "CSCArray":
        """Return a new CSCArray with row indices sorted within each column."""
        if self.sorted_indices:
            return self
        data, indices, indptr = _native.csc_sort_indices(
            self.data,
            self.indices,
            self.indptr,
        )
        return CSCArray(
            data=data,
            indices=indices,
            indptr=indptr,
            shape=self.shape,
            sorted_indices=True,
            has_canonical_format=False,
        )

    def sum_duplicates(self) -> "CSCArray":
        """Sum duplicate row entries within each column."""
        sorted_self = self.sort_indices()
        data, indices, indptr = _native.csc_sum_duplicates(
            sorted_self.data,
            sorted_self.indices,
            sorted_self.indptr,
        )
        return CSCArray(
            data=data,
            indices=indices,
            indptr=indptr,
            shape=self.shape,
            sorted_indices=True,
            has_canonical_format=True,
        )

    def canonicalize(self) -> "CSCArray":
        """Return canonical form: sorted row indices, no duplicates."""
        if self.has_canonical_format:
            return self
        return self.sum_duplicates()

    def transpose(self) -> CSRArray:
        """Transpose the sparse matrix, returning a zero-copy CSRArray."""
        return CSRArray(
            data=self.data,
            indices=self.indices,
            indptr=self.indptr,
            shape=(self.shape[1], self.shape[0]),
            sorted_indices=self.sorted_indices,
            has_canonical_format=self.has_canonical_format,
        )

    @property
    def T(self) -> CSRArray:
        """Transposed matrix. Alias for :meth:`transpose`."""
        return self.transpose()

    def conj(self) -> "CSCArray":
        """Complex-conjugate the stored values."""
        return CSCArray(
            data=mx.conjugate(self.data),
            indices=self.indices,
            indptr=self.indptr,
            shape=self.shape,
            sorted_indices=self.sorted_indices,
            has_canonical_format=self.has_canonical_format,
        )

    def conjugate(self) -> "CSCArray":
        """Alias for :meth:`conj`."""
        return self.conj()

    @property
    def H(self) -> CSRArray:
        """Hermitian (conjugate) transpose. Equivalent to ``conj().T``."""
        return self.conj().transpose()

    def __matmul__(self, rhs):
        """Matrix multiplication via the ``@`` operator.

        Sparse RHS operands return canonical CSC output. Mixed CSR/COO RHS
        operands are normalized to CSC through native format conversion before
        dispatching to the native CSC sparse-sparse product; no dense
        intermediate is formed.
        """
        from mlx_sparse._coo import COOArray
        from mlx_sparse._ops import csc_matmat, csc_matmul, csc_matvec

        if isinstance(rhs, CSCArray):
            return csc_matmat(self, rhs)
        if isinstance(rhs, CSRArray):
            return csc_matmat(self, rhs.tocsc(canonical=True))
        if isinstance(rhs, COOArray):
            return csc_matmat(self, rhs.tocsc(canonical=True))

        rhs = ensure_mx_array(rhs)
        if rhs.ndim == 1:
            return csc_matvec(self, rhs)
        if rhs.ndim >= 2:
            return csc_matmul(self, rhs)
        raise ValueError(f"CSC matmul expects rank-1 or higher RHS, got {rhs.shape}.")

    def __add__(self, other):
        """Add another sparse array with the ``+`` operator.

        Dispatches to :func:`mlx_sparse.add`. Homogeneous CSC addition returns
        canonical CSC output through native CSR/CSC conversion. Mixed-format
        sparse addition returns canonical CSR output.
        """
        from mlx_sparse._ops import add

        return add(self, other)

    def __radd__(self, other):
        """Right-hand sparse addition. See :meth:`__add__`."""
        from mlx_sparse._ops import add

        return add(other, self)

    def __sub__(self, other):
        """Subtract another sparse array with the ``-`` operator."""
        from mlx_sparse._ops import subtract

        return subtract(self, other)

    def __rsub__(self, other):
        """Right-hand sparse subtraction. Supports ``0 - A`` sparsely."""
        from mlx_sparse._ops import subtract

        return subtract(other, self)

    def __rmul__(self, other):
        """Multiply the current CSCArray by a number using the ``*`` operator.

        This returns a new CSCArray with the data multiplied by the number, and
        therefore does not in-place mutate the current CSCArray.

        Args:
            other: A valid number (complex or not).

        Returns:
            A new CSCArray with the data multiplied by the number.

        Raises:
            TypeError: If ``other`` is not an actual number.
        """
        other = sanitize_scalar(other)

        return CSCArray(
            data=other * self.data,
            indices=self.indices,
            indptr=self.indptr,
            shape=self.shape,
            sorted_indices=self.sorted_indices,
            has_canonical_format=self.has_canonical_format,
        )

    def __mul__(self, other):
        """Multiply the current CSCArray by a number using the ``*`` operator.

        This returns a new CSCArray with the data multiplied by the number, and
        therefore does not in-place mutate the current CSCArray.

        Args:
            other: A valid number (complex or not).

        Returns:
            A new CSCArray with the data multiplied by the number.

        Raises:
            TypeError: If ``other`` is not an actual number.
        """
        return self.__rmul__(other)


def csc_array(
    arg,
    shape,
    *,
    validate: ValidationMode = "metadata",
    sorted_indices: bool = False,
    canonical: bool | None = None,
) -> CSCArray:
    """Construct a :class:`CSCArray` from explicit CSC buffers.

    Accepts a ``(data, indices, indptr)`` triple or an existing ``CSCArray``.
    Buffer inputs are converted to ``mlx.core.array`` if needed.

    Args:
        arg: A length-3 iterable ``(data, indices, indptr)`` where

            - *data*: stored values of shape ``(nnz,)`` with dtype
              ``float32``, ``float16``, ``bfloat16``, or ``complex64``.
            - *indices*: row indices of shape ``(nnz,)`` with dtype
              ``int32`` or ``int64``.
            - *indptr*: column pointers of shape ``(n_cols + 1,)`` with
              the same integer dtype as *indices*.

            An existing :class:`CSCArray` is returned unchanged when its
            shape matches ``shape`` and the selected validation passes.
            Existing arrays retain their stored format flags.
        shape: Matrix dimensions as a length-2 sequence ``(n_rows, n_cols)``.
        validate: Validation level, one of:

            - ``"metadata"`` *(default)*: checks ranks, lengths, and dtypes
              without reading buffer values.
            - ``"full"`` / ``True``: also checks column pointer endpoints,
              monotonicity, row index bounds, and any declared sorted or
              canonical format. May synchronize to host.
            - ``False`` / ``"none"``: skips buffer validation. Shape
              normalization and input unpacking still apply.

        sorted_indices: Set to ``True`` to assert that row indices within
            each column are nondecreasing. Duplicates are allowed. Checked
            under full validation and trusted otherwise. Applies to buffer
            triples. Default ``False``.
        canonical: Set to ``True`` to assert sorted indices with no duplicate
            rows within a column. Implies ``sorted_indices=True``. Default
            ``None``. Checked under full validation and trusted otherwise.
            Applies to buffer triples and does not sort or combine entries.

    Returns:
        A :class:`CSCArray` with the supplied buffers and shape.

    Raises:
        TypeError: If ``arg`` cannot be unpacked as a buffer triple or buffer
            dtypes are unsupported under the selected validation mode.
        ValueError: If ``validate`` is unsupported or shape or buffer
            constraints are violated, or full validation finds invalid pointers,
            out-of-bounds indices, or a false format declaration.

    Example::

        import mlx.core as mx
        import mlx_sparse as ms

        data = mx.array([1.0, 2.0, 3.0], dtype=mx.float32)
        indices = mx.array([0, 1, 0], dtype=mx.int32)
        indptr = mx.array([0, 2, 3], dtype=mx.int32)
        A = ms.csc_array((data, indices, indptr), shape=(2, 2), validate="full")
    """
    mode = normalize_validation_mode(validate)
    shape = normalize_shape(shape)

    if isinstance(arg, CSCArray):
        array = arg
        if array.shape != shape:
            raise ValueError(
                f"CSCArray shape mismatch: got {array.shape}, expected {shape}."
            )
        data, indices, indptr = array.data, array.indices, array.indptr
        sorted_indices = array.sorted_indices
        has_canonical_format = array.has_canonical_format
    else:
        try:
            data, indices, indptr = arg
        except Exception as exc:
            raise TypeError(
                "csc_array expects (data, indices, indptr) or a CSCArray instance."
            ) from exc

        data = ensure_mx_array(data)
        indices = ensure_mx_array(indices)
        indptr = ensure_mx_array(indptr)
        has_canonical_format = bool(canonical) if canonical is not None else False
        if has_canonical_format:
            sorted_indices = True

    if mode != "none":
        validate_csc_metadata(data, indices, indptr, shape)
    if mode == "full":
        validate_csc_values(
            indices,
            indptr,
            shape,
            data.shape[0],
            sorted_indices=sorted_indices,
            canonical=has_canonical_format,
        )

    if isinstance(arg, CSCArray):
        return arg

    return CSCArray(
        data=data,
        indices=indices,
        indptr=indptr,
        shape=shape,
        sorted_indices=sorted_indices,
        has_canonical_format=has_canonical_format,
    )

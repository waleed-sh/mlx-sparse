# Copyright (c) 2026 The mlx-sparse contributors - All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License").

"""Exercise index guards through public operations and native transforms."""

from __future__ import annotations

import numpy as np
import pytest

import mlx_sparse as ms
import mlx_sparse._native as native
from mlx_sparse._host import to_numpy


def fmt_name(array):
    return "csr" if isinstance(array, ms.CSRArray) else "csc"


def problem(mx, fmt, index_dtype, bad, value_dtype="float32", values=None):
    dtype = getattr(mx, index_dtype)
    data = mx.array(
        values if values is not None else [2, np.nan, 3, np.inf, -1],
        dtype=getattr(mx, value_dtype),
    )
    if fmt == "coo":
        row = mx.array([0, bad, 1, 2, 2], dtype=dtype)
        col = mx.array([0, 1, 2, bad, 1], dtype=dtype)
        array = ms.coo_array((data, (row, col)), (3, 3))
    else:
        indices = mx.array([0, bad, 2, bad, 1], dtype=dtype)
        indptr = mx.array([0, 2, 3, 5], dtype=dtype)
        array = getattr(ms, fmt + "_array")((data, indices, indptr), (3, 3))
    dense = np.array([[2, 0, 0], [0, 0, 3], [0, -1, 0]], dtype=np.float32)
    return array, dense.T if fmt == "csc" else dense


BAD_INDICES = [
    ("int32", -1),
    ("int32", 3),
    ("int32", -(2**31)),
    ("int32", 2**31 - 1),
    ("int64", -1),
    ("int64", 3),
    ("int64", 2**32 + 1),
    ("int64", -(2**32) + 1),
    ("int64", -(2**63)),
    ("int64", 2**63 - 1),
]


@pytest.mark.parametrize("fmt", ["coo", "csr", "csc"])
@pytest.mark.parametrize("index_dtype,bad", BAD_INDICES)
@pytest.mark.parametrize("fallback", [False, True])
@pytest.mark.parametrize("value_dtype", ["float32", "float16", "bfloat16", "complex64"])
def test_products_and_reductions_ignore_invalid_entries(
    mx, monkeypatch, fmt, index_dtype, bad, fallback, value_dtype
):
    if fallback:
        monkeypatch.setattr(native, "extension", lambda: None)
    array, dense = problem(mx, fmt, index_dtype, bad, value_dtype)
    rhs = mx.array(np.arange(9, dtype=np.float32).reshape(3, 3) + 1, dtype=array.dtype)
    x = rhs[:, 0]
    np.testing.assert_allclose(to_numpy(array.todense()), dense)
    np.testing.assert_allclose(to_numpy(array @ x), dense @ to_numpy(x))
    np.testing.assert_allclose(to_numpy(array @ rhs), dense @ to_numpy(rhs))
    np.testing.assert_allclose(
        to_numpy(array @ mx.stack([rhs, rhs * 2])),
        np.stack([dense @ to_numpy(rhs), dense @ to_numpy(rhs * 2)]),
    )
    for axis in (None, 0, 1):
        np.testing.assert_allclose(to_numpy(array.sum(axis=axis)), dense.sum(axis=axis))
    if not fallback:
        np.testing.assert_allclose(
            to_numpy(array.row_norms()), np.linalg.norm(dense, axis=1)
        )
        if fmt != "csr":
            np.testing.assert_allclose(
                to_numpy(array.col_norms()), np.linalg.norm(dense, axis=0)
            )
    np.testing.assert_allclose(to_numpy(array.diagonal()), dense.diagonal())
    np.testing.assert_allclose(to_numpy(array.trace()), dense.trace())
    if fmt != "coo":
        # These entry points are also used by dense-operand VJPs.
        args = (array.data, array.indices, array.indptr)
        for name, operand in [("matvec_transpose", x), ("matmul_transpose", rhs)]:
            result = getattr(native, fmt + "_" + name)(*args, operand, array.shape)
            np.testing.assert_allclose(to_numpy(result), dense.T @ to_numpy(operand))


@pytest.mark.parametrize("fmt", ["coo", "csr", "csc"])
@pytest.mark.parametrize("shape", [(2, 5), (5, 2), (1, 4), (4, 1)])
@pytest.mark.parametrize("index_dtype", ["int32", "int64"])
@pytest.mark.parametrize("fallback", [False, True])
def test_rectangular_shapes_use_the_correct_coordinate_bounds(
    mx, monkeypatch, fmt, shape, index_dtype, fallback
):
    if fallback:
        monkeypatch.setattr(native, "extension", lambda: None)
    rows, cols = shape
    dtype = getattr(mx, index_dtype)
    dense = np.zeros(shape, dtype=np.float32)
    dense[0, 0] = 2
    dense[-1, -1] = -3
    if fmt == "coo":
        a = ms.coo_array(
            (
                mx.array([2.0, -3.0, np.nan, np.inf, np.inf, np.nan]),
                (
                    mx.array([0, rows - 1, rows, -1, 0, rows - 1], dtype=dtype),
                    mx.array([0, cols - 1, 0, 0, cols, -1], dtype=dtype),
                ),
            ),
            shape,
        )
    else:
        major_size, minor_size = shape if fmt == "csr" else shape[::-1]
        bad = 2**32 + 1 if index_dtype == "int64" else minor_size
        entries = [(0, 0, 2.0), (major_size - 1, minor_size - 1, -3.0)]
        entries.extend(
            (0, index, value)
            for index, value in [(-1, np.nan), (minor_size, np.inf), (bad, np.nan)]
        )
        entries.sort(key=lambda entry: entry[0])
        ptr = np.zeros(major_size + 1, dtype=np.int64)
        for major, _, _ in entries:
            ptr[major + 1] += 1
        a = getattr(ms, fmt + "_array")(
            (
                mx.array([entry[2] for entry in entries]),
                mx.array([entry[1] for entry in entries], dtype=dtype),
                mx.array(np.cumsum(ptr), dtype=dtype),
            ),
            shape,
        )
    rhs = mx.ones((cols, 3))
    np.testing.assert_array_equal(to_numpy(a.todense()), dense)
    np.testing.assert_array_equal(to_numpy(a @ rhs), dense @ np.ones((cols, 3)))
    np.testing.assert_array_equal(to_numpy(a @ mx.ones((cols,))), dense.sum(axis=1))
    np.testing.assert_array_equal(to_numpy(a.row_sums()), dense.sum(axis=1))
    np.testing.assert_array_equal(to_numpy(a.col_sums()), dense.sum(axis=0))
    np.testing.assert_array_equal(to_numpy(a.diagonal()), dense.diagonal())
    np.testing.assert_array_equal(to_numpy(a.trace()), dense.trace())
    if fmt == "coo":
        transposed = ms.coo_array((a.data, (a.col, a.row)), shape[::-1])
        conversions = (a.tocsr(), a.tocsc())
    else:
        transposed = a.T
        conversions = (a.tocsc() if fmt == "csr" else a.tocsr(),)
    np.testing.assert_array_equal(to_numpy(transposed.todense()), dense.T)
    np.testing.assert_array_equal(to_numpy((a @ transposed).todense()), dense @ dense.T)
    for converted in conversions:
        np.testing.assert_array_equal(to_numpy(converted.todense()), dense)


@pytest.mark.parametrize("fmt", ["coo", "csr", "csc"])
@pytest.mark.parametrize("index_dtype,bad", BAD_INDICES)
def test_chained_conversions_do_not_resurrect_discarded_entries(
    mx, fmt, index_dtype, bad
):
    array, dense = problem(mx, fmt, index_dtype, bad)
    csr = array.tocsr() if fmt != "csr" else array.tocsc().tocsr()
    csc = csr.tocsc()
    for converted in (csr, csc, csc.tocsr(), csr.T, csc.T):
        # Explicitly compare transpose results below because this matrix is square.
        if converted is csr or converted is csc:
            np.testing.assert_allclose(to_numpy(converted.todense()), dense)
        active = int(to_numpy(converted.indptr)[-1])
        assert active == 3
        assert converted.nnz == array.nnz
        np.testing.assert_array_equal(to_numpy(converted.data)[active:], 0)
        np.testing.assert_array_equal(to_numpy(converted.indices)[active:], 0)
        coo = converted.tocoo()
        major = coo.row if fmt_name(converted) == "csr" else coo.col
        np.testing.assert_array_equal(to_numpy(major)[active:], -1)
        np.testing.assert_allclose(
            to_numpy(coo.todense()), to_numpy(converted.todense())
        )
        compact = converted.sum_duplicates()
        assert compact.nnz == active
        np.testing.assert_allclose(
            to_numpy(compact.todense()), to_numpy(converted.todense())
        )
        np.testing.assert_allclose(
            to_numpy(converted.sort_indices().todense()), to_numpy(converted.todense())
        )
        getattr(ms, fmt_name(converted) + "_array")(
            (compact.data, compact.indices, compact.indptr),
            compact.shape,
            validate="full",
        )
    np.testing.assert_allclose(to_numpy(csc.tocsr().todense()), dense)
    np.testing.assert_allclose(to_numpy(csr.T.todense()), dense.T)
    np.testing.assert_allclose(to_numpy(csc.T.todense()), dense.T)


@pytest.mark.parametrize("fmt", ["coo", "csr", "csc"])
@pytest.mark.parametrize("shape", [(0, 3), (3, 0), (0, 0), (2, 3)])
def test_all_invalid_and_empty_axes(mx, fmt, shape):
    data = mx.array([np.nan, np.inf])
    indices = mx.array([-1, 2**32 + 1], dtype=mx.int64)
    if fmt == "coo":
        array = ms.coo_array((data, (indices, indices)), shape)
    else:
        major = shape[0 if fmt == "csr" else 1]
        ptr = mx.array([0] + [2] * major, dtype=mx.int64)
        array = getattr(ms, fmt + "_array")((data, indices, ptr), shape)
    np.testing.assert_array_equal(to_numpy(array.todense()), np.zeros(shape))
    np.testing.assert_array_equal(
        to_numpy(array @ mx.ones((shape[1],))), np.zeros(shape[0])
    )
    np.testing.assert_array_equal(
        to_numpy(array @ mx.ones((shape[1], 2))), np.zeros((shape[0], 2))
    )
    for axis in (0, 1, None):
        np.testing.assert_array_equal(
            to_numpy(array.sum(axis)), np.zeros(shape).sum(axis)
        )
    for name in ("tocsr", "tocsc"):
        converted = array if name == "to" + fmt else getattr(array, name)()
        np.testing.assert_array_equal(to_numpy(converted.todense()), np.zeros(shape))
        np.testing.assert_array_equal(
            to_numpy(converted.T.todense()), np.zeros(shape[::-1])
        )


@pytest.mark.parametrize("fmt", ["coo", "csr", "csc"])
@pytest.mark.parametrize("index_dtype,bad", BAD_INDICES)
@pytest.mark.parametrize(
    "operation", ["todense", "product", "row_sum", "col_sum", "conversion"]
)
def test_value_gradients_and_jvps_ignore_invalid_entries(
    mx, fmt, index_dtype, bad, operation
):
    array, _ = problem(mx, fmt, index_dtype, bad, values=[2, 7, 3, 9, -1])

    def apply(data):
        if fmt == "coo":
            a = ms.coo_array((data, (array.row, array.col)), array.shape)
        else:
            a = getattr(ms, fmt + "_array")(
                (data, array.indices, array.indptr), array.shape
            )
        if operation == "todense":
            return a.todense().sum()
        if operation == "product":
            return (a @ mx.ones((3, 2))).sum()
        if operation == "row_sum":
            return a.row_sums().sum()
        if operation == "col_sum":
            return a.col_sums().sum()
        if fmt == "coo":
            return a.tocsr().data.sum()
        return (a.tocoo().tocsr() if fmt == "csr" else a.tocsr()).data.sum()

    factor = 2 if operation == "product" else 1
    expected = np.array([1, 0, 1, 0, 1], dtype=np.float32) * factor
    np.testing.assert_array_equal(to_numpy(mx.grad(apply)(array.data)), expected)
    _, tangent = mx.jvp(apply, [array.data], [mx.ones_like(array.data)])
    np.testing.assert_allclose(to_numpy(tangent[0]), expected.sum())


@pytest.mark.parametrize("fmt", ["coo", "csr", "csc"])
def test_dense_rhs_gradients_ignore_discarded_nonfinite_values(mx, fmt):
    array, dense = problem(mx, fmt, "int64", 2**32 + 1)
    rhs = mx.ones((3, 2))
    np.testing.assert_allclose(
        to_numpy(mx.grad(lambda x: (array @ x).sum())(rhs)), dense.T @ np.ones((3, 2))
    )


@pytest.mark.parametrize("fmt", ["coo", "csr", "csc"])
@pytest.mark.parametrize("index_dtype,bad", BAD_INDICES)
@pytest.mark.parametrize("fallback", [False, True])
def test_sparse_products_ignore_invalid_entries_on_both_operands(
    mx, monkeypatch, fmt, index_dtype, bad, fallback
):
    if fallback:
        monkeypatch.setattr(native, "extension", lambda: None)
    lhs, dense = problem(mx, fmt, index_dtype, bad)
    rhs, dense_rhs = problem(mx, fmt, index_dtype, bad)
    np.testing.assert_allclose(to_numpy((lhs @ rhs).todense()), dense @ dense_rhs)


@pytest.mark.gpu
@pytest.mark.parametrize("fmt", ["coo", "csr", "csc"])
@pytest.mark.parametrize("bad", [-1, 3, 2**32 + 1, -(2**63), 2**63 - 1])
def test_experimental_metal_sparse_products_check_candidates_at_full_width(
    mx, fmt, bad
):
    lhs, dense = problem(mx, fmt, "int64", bad)
    rhs, dense_rhs = problem(mx, fmt, "int64", bad)
    with ms.config_context(EXPERIMENTAL_METAL_SPGEMM=True):
        np.testing.assert_allclose(to_numpy((lhs @ rhs).todense()), dense @ dense_rhs)


@pytest.mark.parametrize("fmt", ["coo", "csr", "csc"])
def test_full_validation_still_rejects_invalid_indices(mx, fmt):
    array, _ = problem(mx, fmt, "int64", 2**32 + 1)
    buffers = (
        (array.data, (array.row, array.col))
        if fmt == "coo"
        else (array.data, array.indices, array.indptr)
    )
    with pytest.raises(ValueError, match="bounds"):
        getattr(ms, fmt + "_array")(buffers, array.shape, validate="full")


@pytest.mark.parametrize("width", [1, 2, 3, 4, 5, 31, 32, 33, 128, 257])
@pytest.mark.parametrize("index_dtype", ["int32", "int64"])
@pytest.mark.parametrize("workers", [1, 4])
def test_short_and_cooperative_rows_preserve_valid_products(
    mx, width, index_dtype, workers
):
    cols = np.arange(4 * width).reshape(4, width) % 5
    values = np.ones(cols.shape, dtype=np.float32)
    cols[:, ::2] = -1
    values[:, ::2] = np.nan
    if index_dtype == "int64":
        cols = cols.astype(np.int64)
        cols[:, -1] = 2**32 + 1
        values[:, -1] = np.inf
    keep = (cols >= 0) & (cols < 5)
    dense = np.zeros((4, 5), dtype=np.float32)
    rows = np.broadcast_to(np.arange(4)[:, None], cols.shape)
    np.add.at(dense, (rows[keep], cols[keep]), values[keep])
    dtype = getattr(mx, index_dtype)
    a = ms.csr_array(
        (
            mx.array(values.ravel()),
            mx.array(cols.ravel(), dtype=dtype),
            mx.array(np.arange(5) * width, dtype=dtype),
        ),
        dense.shape,
    )
    with ms.config_context(CPU_THREADS=workers):
        for k in (1, 2, 8, 17):
            rhs = mx.ones((5, k))
            np.testing.assert_allclose(to_numpy(a @ rhs), dense @ np.ones((5, k)))
            np.testing.assert_allclose(
                to_numpy(a @ mx.stack([rhs, rhs])),
                np.stack([dense @ np.ones((5, k))] * 2),
            )
        np.testing.assert_allclose(to_numpy(a @ mx.ones((5,))), dense @ np.ones(5))
        np.testing.assert_allclose(to_numpy(a.row_sums()), dense.sum(axis=1))
        np.testing.assert_allclose(
            to_numpy(a.row_norms()), np.linalg.norm(dense, axis=1), rtol=1e-6
        )
        np.testing.assert_allclose(to_numpy(a.T.todense()), dense.T)


@pytest.mark.parametrize("index_dtype", ["int32", "int64"])
@pytest.mark.parametrize("fallback", [False, True])
def test_diagonal_and_trace_do_not_wrap_negative_or_large_coordinates(
    mx, monkeypatch, index_dtype, fallback
):
    if fallback:
        monkeypatch.setattr(native, "extension", lambda: None)
    bad = -1 if index_dtype == "int32" else 2**32 + 1
    coord = mx.array([0, bad, 1], dtype=getattr(mx, index_dtype))
    a = ms.coo_array((mx.array([2, np.nan, 3]), (coord, coord)), (2, 2))
    np.testing.assert_array_equal(to_numpy(a.diagonal()), [2, 3])
    np.testing.assert_array_equal(to_numpy(a.trace()), 5)
    if not fallback:
        for op in ("diagonal", "trace"):

            def loss(data):
                b = ms.coo_array((data, (coord, coord)), (2, 2))
                return getattr(b, op)().sum()

            np.testing.assert_array_equal(
                to_numpy(mx.grad(loss)(mx.array([2.0, 9.0, 3.0]))), [1, 0, 1]
            )


@pytest.mark.parametrize("fmt", ["coo", "csr", "csc"])
def test_valid_duplicates_and_explicit_zeros_are_preserved(mx, fmt):
    coo = ms.coo_array(
        (
            mx.array([2.0, 3.0, 0.0, np.nan]),
            (mx.array([0, 0, 1, -1]), mx.array([1, 1, 2, 1])),
        ),
        (2, 3),
    )
    a = coo if fmt == "coo" else getattr(coo, "to" + fmt)()
    dense = np.array([[0, 5, 0], [0, 0, 0]], dtype=np.float32)
    np.testing.assert_array_equal(to_numpy(a.todense()), dense)
    np.testing.assert_array_equal(to_numpy(a.row_norms()), [5, 0])
    for name in ("tocsr", "tocsc"):
        compact = (
            a.sum_duplicates()
            if name == "to" + fmt
            else getattr(a, name)(canonical=True)
        )
        assert compact.nnz == 2
        np.testing.assert_array_equal(to_numpy(compact.todense()), dense)


@pytest.mark.parametrize("fmt", ["csr", "csc"])
def test_unused_capacity_has_zero_value_gradients(mx, fmt):
    # Tail coordinates look valid and tail values are nonfinite. Neither is active.
    indices = mx.array([1, 0, 0], dtype=mx.int64)
    ptr = mx.array([0, 1, 1], dtype=mx.int64)
    constructor = getattr(ms, fmt + "_array")

    def loss(data):
        a = constructor((data, indices, ptr), (2, 2))
        return (a @ mx.ones((2, 3))).sum() + a.todense().sum() + a.sum()

    values = mx.array([2.0, np.nan, np.inf])
    np.testing.assert_array_equal(to_numpy(mx.grad(loss)(values)), [5, 0, 0])


@pytest.mark.parametrize("fmt", ["coo", "csr", "csc"])
@pytest.mark.parametrize("shape", [(0, 3), (3, 0), (0, 0)])
def test_empty_output_gradients_initialize_every_slot(mx, fmt, shape):
    index = mx.array([-1, 2**32 + 1], dtype=mx.int64)
    major = shape[0 if fmt == "csr" else 1]
    ptr = mx.array([0] + [2] * major, dtype=mx.int64)

    def loss(data):
        buffers = (data, (index, index)) if fmt == "coo" else (data, index, ptr)
        a = getattr(ms, fmt + "_array")(buffers, shape)
        return a.todense().sum() + a.sum() + (a @ mx.ones((shape[1], 2))).sum()

    np.testing.assert_array_equal(to_numpy(mx.grad(loss)(mx.ones((2,)))), [0, 0])


@pytest.mark.cpu_only
@pytest.mark.parametrize("fmt", ["csr", "csc"])
@pytest.mark.parametrize("index_dtype", ["int32", "int64"])
def test_simd_guards_preserve_scalar_reduction_order(mx, fmt, index_dtype):
    values = np.array(
        [1e10, 1, -1e10, 1, 2, np.nan, 1e10, -1e10, 3, np.inf, 4], dtype=np.float32
    )
    indices = np.arange(values.size)
    indices[[5, 9]] = -1
    expected = np.float32(0)
    for value, index in zip(values, indices):
        expected = np.float32(expected + (value if index >= 0 else np.float32(0)))
    shape = (1, values.size) if fmt == "csr" else (values.size, 1)
    a = getattr(ms, fmt + "_array")(
        (
            mx.array(values),
            mx.array(indices, dtype=getattr(mx, index_dtype)),
            mx.array([0, values.size], dtype=getattr(mx, index_dtype)),
        ),
        shape,
    )
    result = a.row_sums() if fmt == "csr" else a.col_sums()
    np.testing.assert_array_equal(to_numpy(result), [expected])


@pytest.mark.parametrize("fmt", ["coo", "csc"])
def test_conversion_vjp_does_not_read_nonfinite_tail_cotangents(mx, fmt):
    a, _ = problem(mx, fmt, "int64", 2**32 + 1, values=[2, 7, 3, 9, -1])

    def convert(data):
        buffers = (
            (data, (a.row, a.col)) if fmt == "coo" else (data, a.indices, a.indptr)
        )
        return getattr(ms, fmt + "_array")(buffers, a.shape).tocsr().data

    _, gradients = mx.vjp(
        convert, [a.data], [mx.array([1.0, 1.0, 1.0, np.nan, np.inf])]
    )
    np.testing.assert_array_equal(to_numpy(gradients[0]), [1, 0, 1, 0, 1])

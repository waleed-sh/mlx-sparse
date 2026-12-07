# Copyright (c) 2026 The mlx-sparse contributors - All rights reserved.
# Licensed under the Apache License, Version 2.0 (the "License").

"""Regression cases for native output ownership and accumulation order."""

import numpy as np
import pytest

import mlx_sparse as ms

pytestmark = [pytest.mark.cpu_only, pytest.mark.native]


@pytest.mark.parametrize("fmt", ["csr", "coo", "csc"])
@pytest.mark.parametrize("index_type", ["int32", "int64"])
def test_cpu_product_partitions_preserve_storage_order(mx, fmt, index_type):
    if not ms.is_available():
        pytest.skip("native extension required")
    # Unsorted duplicates, empty segments and an indivisible row. Adding
    # (large, -large, small) in a different order loses the small term.
    n = 1024
    ptr = np.arange(n + 1, dtype=np.int64) * 96
    ptr[1:128] = 0
    major = np.repeat(np.arange(n), np.diff(ptr))
    minor = (major + np.tile([7, 0, 7], len(major) // 3)) % n
    values = np.tile([2**24, -(2**24), 1], len(major) // 3).astype(np.float32)
    values[-1] = np.inf
    minor[-1] = -1
    to_index = lambda v: mx.array(v, dtype=getattr(mx, index_type))
    if fmt == "coo":
        # A late inversion catches schedulers that assume sorted coordinates
        # from a small sample. The two rows still own all of their duplicates.
        major[-2] = 0
        a = ms.coo_array((mx.array(values), (to_index(major), to_index(minor))), (n, n))
    else:
        a = getattr(ms, fmt + "_array")(
            (mx.array(values), to_index(minor), to_index(ptr)), (n, n)
        )
    x = mx.array(np.tile([1, -1], n // 2).astype(np.float32))
    xs = mx.stack([x, -x, 2 * x])
    rhs = mx.stack([x, -x, x, x, x, x, x, x], axis=1)
    batch = mx.stack([rhs, -rhs])

    def evaluate():
        results = [
            a @ x,
            a @ rhs,
            a @ batch,
            getattr(ms, fmt + "_batched_matvec")(a, xs),
        ]
        mx.eval(*results)
        return [np.asarray(result) for result in results]

    with ms.runtime.context(n_threads=1):
        serial = evaluate()
    for mode in ("auto", 4, 7):
        with ms.runtime.context(n_threads=mode):
            for result, expected in zip(evaluate(), serial):
                assert np.isfinite(result).all()
                np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("fmt", ["csr", "coo", "csc"])
@pytest.mark.parametrize("dtype", ["float16", "bfloat16", "complex64"])
def test_cpu_product_precision_on_local_bands(mx, scipy_sparse, fmt, dtype):
    if not ms.is_available():
        pytest.skip("native extension required")
    n = 8192
    matrix = scipy_sparse.diags([0.75] * 9, np.arange(-4, 5), shape=(n, n), format=fmt)
    a = ms.from_scipy(matrix, format=fmt, dtype=getattr(mx, dtype))
    rhs = mx.array(np.random.default_rng(42).standard_normal((n, 8)).astype(np.float32))
    if dtype == "complex64":
        rhs = rhs + 1j * rhs[:, ::-1]
    rhs = rhs.astype(a.dtype)
    pairs = rhs[:, :2]
    for operand in (rhs[:, 0], rhs, mx.stack([pairs, -pairs]), mx.stack([rhs, -rhs])):
        with ms.runtime.context(n_threads=1):
            expected = a @ operand
            mx.eval(expected)
        with ms.runtime.context(n_threads=4):
            actual = a @ operand
            assert mx.array_equal(actual, expected).item()


@pytest.mark.parametrize("rows,dominant", [(1, False), (257, False), (257, True)])
@pytest.mark.parametrize("index_type", ["int32", "int64"])
def test_wide_csc_keeps_source_order_and_skips_invalid_rows(
    mx, rows, dominant, index_type
):
    if not ms.is_available():
        pytest.skip("native extension required")
    cols = 131072
    counts = np.resize([0, 3, 0, 1, 0], cols)
    ptr = np.r_[0, counts.cumsum()]
    positions = np.arange(ptr[-1])
    indices = ((positions // 3) * 73) % rows
    if dominant:
        indices[positions % 19 != 0] = rows // 2
    values = np.resize([2**24, -(2**24), 1], len(indices)).astype(np.float32)
    indices[2::97] = -1
    indices[3::97] = 2**32 + 1 if index_type == "int64" else rows
    values[2::97] = np.nan
    values[3::97] = np.inf
    dtype = getattr(mx, index_type)
    a = ms.csc_array(
        (mx.array(values), mx.array(indices, dtype), mx.array(ptr, dtype)), (rows, cols)
    )
    vectors = mx.stack([mx.ones(cols), -mx.ones(cols), mx.zeros(cols)])
    pairs = mx.stack([vectors, -vectors], axis=-1)
    with ms.runtime.context(n_threads=1):
        separate = mx.stack([a @ x for x in vectors])
        assert mx.array_equal(ms.csc_batched_matvec(a, vectors), separate).item()
        assert mx.array_equal(a @ pairs, mx.stack([a @ pair for pair in pairs])).item()
    for product in (
        lambda: a @ mx.ones(cols),
        lambda: a @ mx.ones((cols, 8)),
        lambda: ms.csc_batched_matvec(a, vectors),
        lambda: a @ pairs,
    ):
        with ms.runtime.context(n_threads=1):
            expected = product()
            mx.eval(expected)
        assert np.isfinite(np.asarray(expected)).all()
        for mode in (3, 8, "auto"):
            with ms.runtime.context(n_threads=mode):
                assert mx.array_equal(product(), expected).item()


@pytest.mark.parametrize("fmt", ["csr", "coo", "csc"])
def test_cpu_stored_vector_with_automatic_and_explicit_family_budgets(
    mx, scipy_sparse, fmt
):
    if not ms.is_available():
        pytest.skip("native extension required")
    rng = np.random.default_rng(42)
    a = scipy_sparse.random(1024, 4096, density=0.05, random_state=rng, format=fmt)
    lhs = ms.from_scipy(a, format=fmt)
    for active in (0, 3, 4096):
        x = np.zeros(4096, dtype=np.float32)
        x[:active] = rng.standard_normal(active)
        rhs = ms.from_scipy(scipy_sparse.coo_matrix(x[:, None]), format=fmt)
        for package, family in (("auto", "inherit"), (2, "auto"), (1, 3)):
            with ms.runtime.context(n_threads=package, spgemm_threads=family):
                result = lhs @ rhs
                assert isinstance(result, type(lhs))
                np.testing.assert_allclose(
                    np.asarray(result.todense())[:, 0],
                    a.astype(np.float32) @ x,
                    rtol=2e-5,
                    atol=1e-5,
                )


@pytest.mark.parametrize("duplicate", [False, True])
def test_coo_scale_sparse_column_with_late_duplicate_or_invalid_entry(mx, duplicate):
    if not ms.is_available():
        pytest.skip("native extension required")
    rows = np.arange(0, 262144, 4)
    cols = np.zeros(rows.size, dtype=np.int64)
    values = np.linspace(-2, 2, rows.size, dtype=np.float32)
    if duplicate:
        rows[-1] = rows[-2]
        cols[-3] = 2**32
        values[-3] = np.inf
    expected = np.zeros(262144, dtype=np.float32)
    valid = cols == 0
    np.add.at(expected, rows[valid], values[valid] * -3)
    a = ms.coo_array((mx.array(values), (mx.array(rows), mx.array(cols))), (262144, 1))
    signs = np.tile([1, -1], 4).astype(np.float32)
    for mode in (1, "auto", 4):
        with ms.runtime.context(n_threads=mode):
            np.testing.assert_array_equal(np.asarray(a @ mx.array([-3.0])), expected)
            np.testing.assert_array_equal(
                np.asarray(a @ mx.array(-3 * signs[None, :])), expected[:, None] * signs
            )


@pytest.mark.parametrize("index_type", [np.int32, np.int64])
def test_long_csc_columns_preserve_duplicate_order_and_guard_tail(mx, index_type):
    if not ms.is_available():
        pytest.skip("native extension required")
    # Include empty columns and lengths on either side of an unrolled block.
    lengths = np.resize([0, 31, 32, 33, 65, 66, 67, 71, 79, 80, 81], 96)
    ptr = np.r_[0, np.cumsum(lengths)].astype(index_type)
    cols = np.repeat(np.arange(lengths.size), lengths)
    rows = ((cols + np.arange(cols.size) // 3) % 47).astype(index_type)
    values = np.resize(np.array([2**24, -(2**24), 1], np.float32), rows.size)
    rows[::65] = -1
    rows[5::127] = 2**32 + 1 if index_type == np.int64 else np.iinfo(index_type).max
    valid = (rows >= 0) & (rows < 47)
    values[~valid] = np.inf
    rhs = np.where(np.arange(lengths.size) % 2, -1.0, 1.0).astype(np.float32)
    expected = np.zeros(47, dtype=np.float32)
    np.add.at(expected, rows[valid], values[valid] * rhs[cols[valid]])

    matrix = ms.csc_array(
        (mx.array(values), mx.array(rows), mx.array(ptr)), (47, lengths.size)
    )
    with ms.runtime.context(n_threads=1):
        np.testing.assert_array_equal(np.asarray(matrix @ mx.array(rhs)), expected)

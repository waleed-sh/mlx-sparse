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

"""Independent topology, structural reuse and CPU replay tests."""

from dataclasses import replace
from graphlib import TopologicalSorter
from types import SimpleNamespace

import numpy as np
import pytest
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve_triangular

from mlx_sparse.linalg._triangular_levels import (
    analyze_triangular,
    check_schedule,
)


def replay_triangular(A, b, analysis) -> np.ndarray:
    """Reference single-RHS forward/back substitution in level order, FP32."""
    analysis.validate(A, lower=analysis.lower, unit_diagonal=analysis.unit_diagonal)
    rhs, data = np.asarray(b), np.asarray(A.data)
    if rhs.shape != (analysis.shape[0],):
        raise ValueError("expected one RHS vector")
    if np.iscomplexobj(rhs) or np.iscomplexobj(data):
        raise TypeError("expected real values")
    x = rhs.astype(np.float32)
    data = data.astype(np.float32, copy=False)
    if not np.isfinite(x).all():
        raise ValueError("expected a finite RHS")
    if not analysis.unit_diagonal and np.any(
        np.abs(data[analysis.diag_pos]) <= np.finfo(np.float32).eps
    ):
        raise ValueError("zero diagonal")
    for start, end in zip(analysis.level_ptr[:-1], analysis.level_ptr[1:]):
        for i in analysis.row_ids[start:end]:
            for p in range(analysis.indptr[i], analysis.indptr[i + 1]):
                col = analysis.indices[p]
                if col < i if analysis.lower else col > i:
                    x[i] -= data[p] * x[col]
            if not analysis.unit_diagonal:
                x[i] /= data[analysis.diag_pos[i]]
    return x


def _six_rows():
    return sp.csr_matrix(
        (
            np.array([2, 2, 0, 2, 1, 1, 2, 1, 1, 2, 1, 2], np.float32),
            [0, 1, 0, 2, 0, 1, 3, 2, 3, 4, 3, 5],
            [0, 1, 2, 4, 7, 10, 12],
        ),
        shape=(6, 6),
    )


def _verify_topology(a, plan):
    graph = TopologicalSorter()
    for i in range(a.shape[0]):
        cols = a.indices[a.indptr[i] : a.indptr[i + 1]]
        dependencies = cols[cols < i] if plan.lower else cols[cols > i]
        graph.add(i, *dependencies)
    graph.prepare()
    for start, end in zip(plan.level_ptr[:-1], plan.level_ptr[1:]):
        frontier = sorted(graph.get_ready())
        np.testing.assert_array_equal(plan.row_ids[start:end], frontier)
        graph.done(*frontier)
    assert not graph.is_active()
    check_schedule(plan)


def test_six_rows_and_reuse():
    a = _six_rows()
    plan = analyze_triangular(a)
    np.testing.assert_array_equal(plan.level_ptr, [0, 2, 4, 6])
    np.testing.assert_array_equal(plan.row_ids, np.arange(6))
    np.testing.assert_array_equal(plan.diag_pos, [0, 1, 3, 6, 9, 11])
    _verify_topology(a, plan)
    upper = a.T.tocsr()
    _verify_topology(upper, analyze_triangular(upper, lower=False))
    for value in (0, 1):
        a.data[2] = value
        x = np.arange(6, dtype=np.float32) + value
        np.testing.assert_array_equal(replay_triangular(a, a @ x, plan), x)
    for opts in [(False, False), (True, True)]:
        with pytest.raises(ValueError, match="changed"):
            plan.validate(a, lower=opts[0], unit_diagonal=opts[1])
    a.indices[2] = 1
    with pytest.raises(ValueError, match="changed"):
        plan.validate(a, lower=True, unit_diagonal=False)
    assert plan.indices[2] == 0
    with pytest.raises(ValueError):
        plan.indices.setflags(write=True)


def test_reject_forged_tables():
    plan = analyze_triangular(_six_rows())
    for kwargs in [
        dict(level_ptr=np.array([0, 6], np.int32)),
        dict(level_ptr=np.array([0, -1, 6], np.int32)),
        dict(row_ids=np.zeros(6, np.int32)),
        dict(row_ids=plan.row_ids[::-1]),
        dict(diag_pos=plan.diag_pos + 1),
    ]:
        with pytest.raises(ValueError):
            replace(plan, **kwargs)


@pytest.mark.parametrize("lower", [True, False])
@pytest.mark.parametrize("n", [1, 17, 257])
def test_chain_and_diagonal(n, lower):
    a = sp.eye(n, format="csr")
    plan = analyze_triangular(a, lower=lower)
    assert plan.stats()["max_width"] == n
    np.testing.assert_array_equal(plan.level_ptr, [0, n])
    if n > 1:
        a += sp.eye(n, k=-1 if lower else 1, format="csr")
    plan = analyze_triangular(a, lower=lower)
    np.testing.assert_array_equal(plan.level_ptr, np.arange(n + 1))
    assert plan.stats()["singleton_fraction"] == 1
    _verify_topology(a, plan)


@pytest.mark.parametrize("lower", [True, False])
@pytest.mark.parametrize("unit", [True, False])
def test_random_scipy(lower, unit):
    rng = np.random.default_rng(123)
    for n in [3, 13, 53, 91]:
        dense = rng.uniform(-0.05, 0.05, (n, n)).astype(np.float32)
        dense[rng.random((n, n)) > 0.1] = 0
        np.fill_diagonal(dense, 2.0)
        if unit:
            dense[::2, ::2] = 0
        a = sp.csr_matrix(dense)
        plan = analyze_triangular(a, lower=lower, unit_diagonal=unit)
        _verify_topology(a, plan)
        tri = (sp.tril if lower else sp.triu)(a, format="csr").astype(np.float64)
        rhs = rng.standard_normal(n).astype(np.float32)
        ref = spsolve_triangular(
            tri, rhs.astype(np.float64), lower=lower, unit_diagonal=unit
        )
        got = replay_triangular(a, rhs, plan)
        np.testing.assert_allclose(got, ref, rtol=1e-5, atol=1e-6)
        if unit:
            tri.setdiag(1)
        residual = tri @ got.astype(float) - rhs
        assert np.linalg.norm(residual) / np.linalg.norm(rhs) < 1e-5


def test_missing_and_zero_diagonal():
    a = sp.csr_matrix((3, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="missing"):
        analyze_triangular(a)
    plan = analyze_triangular(a, unit_diagonal=True)
    np.testing.assert_array_equal(plan.diag_pos, [-1] * 3)
    np.testing.assert_array_equal(replay_triangular(a, np.ones(3), plan), np.ones(3))
    a = _six_rows()
    plan = analyze_triangular(a)
    a.data[0] = 0
    with pytest.raises(ValueError, match="zero"):
        replay_triangular(a, np.zeros(6), plan)
    with pytest.raises(ValueError, match="RHS"):
        replay_triangular(a, np.ones((6, 2)), plan)


@pytest.mark.parametrize(
    "attr, pos, value",
    [
        ("indptr", 0, 1),
        ("indptr", -1, 10),
        ("indptr", 3, 9),
        ("indices", 2, -1),
        ("indices", 2, 6),
        ("indices", 2, 2),
        ("indices", 4, 2),
    ],
)
def test_malformed_csr(attr, pos, value):
    a = _six_rows()
    getattr(a, attr)[pos] = value
    with pytest.raises(ValueError):
        analyze_triangular(a, unit_diagonal=True)


def test_format_shape_and_overflow():
    with pytest.raises(TypeError):
        analyze_triangular(_six_rows().tocsc())
    for shape in [(0, 0), (2, 4)]:
        with pytest.raises(ValueError):
            analyze_triangular(sp.csr_matrix(shape))
    with pytest.raises(OverflowError):
        analyze_triangular(SimpleNamespace(format="csr", shape=(2**31, 2**31)))


@pytest.mark.cpu_only
@pytest.mark.parametrize("dtype", ["int32", "int64"])
def test_mlx_csr(mx, dtype):
    import mlx_sparse as ms

    a = _six_rows()
    matrix = ms.csr_array(
        (
            mx.array(a.data),
            mx.array(a.indices, getattr(mx, dtype)),
            mx.array(a.indptr, getattr(mx, dtype)),
        ),
        shape=a.shape,
    )
    plan = analyze_triangular(matrix)
    _verify_topology(a, plan)
    result = replay_triangular(matrix, mx.zeros((6,)), plan)
    np.testing.assert_array_equal(result, np.zeros(6))


def test_reject_oversized_duplicate_row():
    size = 65537
    a = sp.csr_matrix(
        (np.ones(size), np.zeros(size, np.int32), [0, size]), shape=(1, 1)
    )
    with pytest.raises(ValueError, match="too many"):
        analyze_triangular(a)


def test_large_blocked_analysis():
    a = sp.csr_matrix(np.ones((257, 257), np.float32))
    plan = analyze_triangular(a)
    np.testing.assert_array_equal(plan.diag_pos, np.arange(257) * 258)
    np.testing.assert_array_equal(plan.level_ptr, np.arange(258))


def test_device_tables_are_reusable(mx):
    plan = analyze_triangular(_six_rows())
    diag, offsets, rows = plan.device_tables()
    mx.eval(diag, offsets, rows)
    assert diag.dtype == offsets.dtype == rows.dtype == mx.int32
    rows[0] = 5
    expected_tables = (plan.diag_pos, plan.level_ptr, plan.row_ids)
    for got, expected in zip(plan.device_tables(), expected_tables):
        np.testing.assert_array_equal(np.asarray(got), expected)


def test_disconnected_uneven_levels():
    a = sp.eye(8, format="lil", dtype=np.float32)
    for i, j in [(2, 1), (3, 0), (4, 3), (5, 1), (7, 4)]:
        a[i, j] = 1
    a = a.tocsr()
    plan = analyze_triangular(a)
    _verify_topology(a, plan)
    np.testing.assert_array_equal(plan.level_ptr, [0, 3, 6, 7, 8])
    np.testing.assert_array_equal(plan.row_ids, [0, 1, 6, 2, 3, 5, 4, 7])
    a.indptr[2] += 1
    with pytest.raises(ValueError, match="changed"):
        plan.validate(a, lower=True, unit_diagonal=False)

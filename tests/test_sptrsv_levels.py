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

"""Integration coverage for the opt-in triangular analysis path."""

import numpy as np
import pytest

import mlx_sparse as ms
from mlx_sparse._ext_loader import extension_available
from mlx_sparse.linalg import analyze_triangular, spsolve_triangular

pytestmark = pytest.mark.skipif(not extension_available(), reason="native extension")


@pytest.mark.parametrize("lower", [True, False])
@pytest.mark.parametrize("unit", [True, False])
@pytest.mark.parametrize("width", [1, 513])
def test_repeated_level_solve(mx, scipy_sparse, lower, unit, width):
    n = 5 * width + 1
    base = scipy_sparse.diags(
        [-0.25 * np.ones(n - width)],
        [-width if lower else width],
        shape=(n, n),
        format="csr",
        dtype=np.float32,
    )
    if not unit:
        base += 2 * scipy_sparse.eye(n, dtype=np.float32)
    opts = dict(lower=lower, unit_diagonal=unit)
    schedule = analyze_triangular(ms.from_scipy(base), **opts)
    for k in range(1, 4):
        a = base * k
        effective = a + scipy_sparse.eye(n) if unit else a
        x = np.random.default_rng(k).normal(size=n).astype(np.float32)
        rhs = mx.array((effective @ x).astype(np.float32))
        got = spsolve_triangular(ms.from_scipy(a), rhs, analyzed=schedule, **opts)
        np.testing.assert_allclose(np.asarray(got), x, atol=2e-6, rtol=1e-5)


def test_analysis_validation_and_fallback(mx, scipy_sparse):
    a = scipy_sparse.csr_matrix([[2.0, 0.0], [3.0, 4.0]], dtype=np.float32)
    csr = ms.from_scipy(a)
    analysis = analyze_triangular(csr)
    rhs = mx.array([[2.0, 4.0], [7.0, 14.0]])
    x = spsolve_triangular(csr, rhs, analyzed=analysis)
    np.testing.assert_allclose(np.asarray(x), [[1, 2], [1, 2]])
    with pytest.raises(ValueError, match="structure"):
        spsolve_triangular(ms.from_scipy(a.T), rhs, analyzed=analysis)
    a.data[0] = 0
    with pytest.raises(ValueError, match="pivot"):
        spsolve_triangular(ms.from_scipy(a), rhs, analyzed=analysis)


@pytest.mark.parametrize("index_bits", [32, 64])
def test_irregular_levels_noncontiguous_rhs(mx, scipy_sparse, index_bits):
    # Non-monotone row order within the solve, long dependency paths and tails.
    n = 1031
    rng = np.random.default_rng(512)
    rows = np.arange(2, n)
    cols = rng.integers(0, rows)
    off = scipy_sparse.csr_matrix(
        (rng.uniform(-0.25, 0.25, rows.size), (rows, cols)), shape=(n, n)
    )
    a = (off + scipy_sparse.eye(n)).astype(np.float32)
    csr = ms.from_scipy(a, index_dtype=mx.int32 if index_bits == 32 else mx.int64)
    plan = analyze_triangular(csr)
    assert not np.array_equal(plan.row_ids, np.arange(n))
    values = rng.normal(size=(n, 2)).astype(np.float32)
    values[:, 0] = 0.0
    for j in range(2):
        rhs = mx.array(values)[:, j]
        x = spsolve_triangular(csr, rhs, analyzed=plan)
        expected = scipy_sparse.linalg.spsolve_triangular(
            a.astype(np.float64), values[:, j].astype(np.float64), lower=True
        )
        np.testing.assert_allclose(np.asarray(x), expected, atol=1e-6, rtol=1e-5)

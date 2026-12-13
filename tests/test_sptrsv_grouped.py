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


"""Exercise mixed-width levels and fallbacks with grouped solves enabled."""

import numpy as np
import pytest

import mlx_sparse as ms
from mlx_sparse._ext_loader import extension_available
from mlx_sparse.linalg import analyze_triangular, spsolve_triangular

pytestmark = pytest.mark.skipif(not extension_available(), reason="native extension")


@pytest.mark.parametrize("lower", [True, False])
@pytest.mark.parametrize("unit", [True, False])
@pytest.mark.parametrize("width", [31, 65, 256, 257])
def test_grouped_mixed_widths(mx, scipy_sparse, monkeypatch, lower, unit, width):
    # Each singleton depends on the last thread of the preceding wide level.
    widths = [width, 1, 7, width] * 12
    ptr = np.cumsum([0] + widths)
    n = int(ptr[-1])
    rows = np.arange(width, n)
    cols = np.repeat(ptr[1:-1] - 1, widths[1:])
    if not lower:
        rows, cols = n - 1 - rows, n - 1 - cols
    base = scipy_sparse.csr_matrix(
        (np.full(rows.size, -0.375, np.float32), (rows, cols)), shape=(n, n)
    )
    identity = scipy_sparse.eye(n, dtype=np.float32, format="csr")
    if not unit:
        base += 2 * identity
    options = dict(lower=lower, unit_diagonal=unit)
    plan = analyze_triangular(ms.from_scipy(base), **options)
    np.testing.assert_array_equal(np.diff(plan.level_ptr), widths)
    for seed in (0, 1, 2):
        a = base * (1 + seed / 4)
        x = np.random.default_rng(seed).normal(size=n).astype(np.float32)
        b = mx.array((a + identity if unit else a) @ x)
        monkeypatch.setenv("MLX_SPARSE_SPTRSV_GROUPED", "1")
        got = spsolve_triangular(ms.from_scipy(a), b, analyzed=plan, **options)
        monkeypatch.delenv("MLX_SPARSE_SPTRSV_GROUPED")
        np.testing.assert_allclose(np.asarray(got), x, rtol=1e-5, atol=2e-6)


@pytest.mark.parametrize("width,depth", [(1, 64), (64, 1), (2, 1024), (2, 1025)])
def test_grouped_depth_boundaries(mx, scipy_sparse, monkeypatch, width, depth):
    monkeypatch.setenv("MLX_SPARSE_SPTRSV_GROUPED", "1")
    n = width * depth
    a = scipy_sparse.eye(n, format="csr", dtype=np.float32)
    if depth > 1:
        a -= 0.5 * scipy_sparse.eye(n, k=-width, format="csr", dtype=np.float32)
    csr = ms.from_scipy(a)
    plan = analyze_triangular(csr)
    x = np.arange(n, dtype=np.float32)
    got = spsolve_triangular(csr, mx.array(a @ x), analyzed=plan)
    np.testing.assert_array_equal(np.asarray(got), x)

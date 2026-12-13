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


import numpy as np
import pytest

import mlx_sparse as ms
from mlx_sparse import _native, linalg
from mlx_sparse._ext_loader import extension_available


@pytest.fixture
def metal(mx):
    if not extension_available() or not mx.metal.is_available():
        pytest.skip("requires the native Metal extension")
    return mx


def _diag(mx, d, dtype):
    n = len(d)
    return (mx.array(d), mx.arange(n, dtype=dtype), mx.arange(n + 1, dtype=dtype))


@pytest.mark.gpu
@pytest.mark.parametrize("n", [1, 256, 257, 65539])
@pytest.mark.parametrize("wide", [False, True])
def test_multi_group_diagonal(metal, n, wide):
    mx = metal
    d = np.linspace(1, 5, n, dtype=np.float32)
    inputs = _diag(mx, d, mx.int64 if wide else mx.int32)
    b = np.random.default_rng(44).standard_normal(n).astype(np.float32)
    rhs = mx.array(np.repeat(b, 2))[::2]
    x, status, residual, it = _native.csr_cg(
        *inputs,
        rhs,
        mx.ones_like(rhs),
        (n, n),
        rtol=1e-6,
        atol=0,
        maxiter=40,
        multi_group=True,
    )
    mx.eval(x, status, residual, it)
    assert status.item() == 0 and 0 < it.item() < 40
    norm = np.linalg.norm(b.astype(float))
    assert residual.item() <= 1.01e-6 * norm
    assert np.linalg.norm(d.astype(float) * np.array(x) - b) <= 2e-6 * norm


@pytest.mark.gpu
@pytest.mark.parametrize(
    "value,rhs,guess,budget,status,it",
    [
        (1, 0, 0, 7, 0, 0),
        (2, 4, 2, 7, 0, 0),
        (2, 4, 0, 0, 1, 0),
        (2, 4, 0, 7, 0, 1),
        (-1, 1, 0, 7, -1, 0),
        (0, 1, 0, 7, -1, 0),
        (np.nan, 1, 0, 7, -3, 0),
        (1, np.inf, 0, 7, -3, 0),
    ],
)
def test_multi_group_status(metal, value, rhs, guess, budget, status, it):
    mx = metal
    n = 513
    d = np.full(n, value, np.float32)
    a = ms.csr_array(_diag(mx, d, mx.int32), shape=(n, n), canonical=True)
    x, info = linalg.cg(
        a,
        mx.full((n,), float(rhs)),
        x0=mx.full((n,), float(guess)),
        maxiter=budget,
        multi_group=True,
        return_info=True,
    )
    assert (info.status, info.iterations) == (status, it)
    np.testing.assert_array_equal(np.array(x), np.full(n, 2 if it else guess))


@pytest.mark.gpu
def test_multi_group_fixed_steps_and_default(metal, scipy_sparse):
    mx = metal
    n = 1027
    a = scipy_sparse.diags([-1.0, 4.0, -1.0], [-1, 0, 1], shape=(n, n), format="csr")
    csr = ms.csr_array(
        (mx.array(a.data.astype("f")), mx.array(a.indices), mx.array(a.indptr)),
        shape=a.shape,
        canonical=True,
    )
    b = mx.array(np.random.default_rng(24).normal(size=n).astype("f"))
    base, base_info = linalg.cg(csr, b, maxiter=3, rtol=0, return_info=True)
    assert (base_info.status, base_info.iterations) == (3, 3)
    for _ in range(3):
        x, info = linalg.cg(
            csr,
            b,
            maxiter=3,
            rtol=0,
            multi_group=True,
            return_info=True,
        )
        assert (info.status, info.iterations) == (3, 3)
        np.testing.assert_allclose(np.array(x), np.array(base), atol=1e-6)
        norm = np.linalg.norm(a @ np.array(x) - np.array(b))
        assert info.residual_norm == pytest.approx(norm, rel=1e-5)


@pytest.mark.gpu
@pytest.mark.parametrize(
    "kwargs",
    [{}, {"maxiter": 4097}, {"maxiter": -1}, {"maxiter": 2, "M": object()}],
)
def test_multi_group_explicit_budget_and_unpreconditioned(metal, kwargs):
    mx = metal
    d = np.ones(2, np.float32)
    a = ms.csr_array(_diag(mx, d, mx.int32), shape=(2, 2), canonical=True)
    with pytest.raises(ValueError, match="multi_group"):
        linalg.cg(a, mx.ones((2,)), multi_group=True, **kwargs)


@pytest.mark.cpu_only
def test_multi_group_rejects_cpu(mx):
    d = np.ones(2, np.float32)
    a = ms.csr_array(_diag(mx, d, mx.int32), shape=(2, 2), canonical=True)
    with pytest.raises(ValueError, match="multi_group"):
        linalg.cg(a, mx.ones((2,)), multi_group=True, maxiter=2)


@pytest.mark.gpu
@pytest.mark.parametrize(
    "kwargs,exc",
    [
        ({"multi_group": 1, "maxiter": 2}, TypeError),
        ({"maxiter": 1.5}, TypeError),
        ({"maxiter": True}, TypeError),
        ({"maxiter": 2, "rtol": np.nan}, ValueError),
        ({"maxiter": 2, "atol": -1}, ValueError),
    ],
)
def test_multi_group_input_validation(metal, kwargs, exc):
    mx = metal
    a = ms.csr_array(
        _diag(mx, np.ones(3, np.float32), mx.int32), shape=(3, 3), canonical=True
    )
    with pytest.raises(exc):
        linalg.cg(a, mx.ones(3), **({"multi_group": True} | kwargs))

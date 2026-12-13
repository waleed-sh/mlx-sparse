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

pytestmark = pytest.mark.gpu


@pytest.fixture
def metal(mx):
    if not extension_available() or not mx.metal.is_available():
        pytest.skip("requires the native Metal extension")
    return mx


def _diagonal(mx, values):
    n = len(values)
    return ms.csr_array(
        (mx.array(values, dtype=mx.float32), mx.arange(n), mx.arange(n + 1)),
        shape=(n, n),
        canonical=True,
    )


@pytest.mark.parametrize("batch", [1, 7, 16, 257, 4096])
@pytest.mark.parametrize("wide", [False, True])
def test_batched_preserves_recurrence(metal, scipy_sparse, batch, wide):
    mx = metal
    n = 1027
    a = scipy_sparse.diags([-1.0, 2.0, -1.0], [-1, 0, 1], shape=(n, n), format="csr")
    dtype = mx.int64 if wide else mx.int32
    rng = np.random.default_rng(653)
    b = rng.normal(size=n).astype("f")
    guess = rng.normal(size=n).astype("f")
    inputs = (
        mx.array(a.data.astype("f")),
        mx.array(a.indices, dtype=dtype),
        mx.array(a.indptr, dtype=dtype),
        mx.array(np.repeat(b, 2))[1::2],
        mx.array(guess),
        a.shape,
    )
    kwargs = dict(rtol=0.0, atol=0.0, maxiter=257, multi_group=True)
    full = _native.csr_cg(*inputs, **kwargs)
    chunked = _native.csr_cg(*inputs, **kwargs, batch_size=batch)
    mx.eval(*full, *chunked)
    # With zero tolerance the final partial batch must exhaust the global budget.
    assert (chunked[1].item(), chunked[3].item()) == (257, 257)
    for actual, expected in zip(chunked, full):
        np.testing.assert_array_equal(np.array(actual), np.array(expected))
    np.testing.assert_array_equal(np.array(inputs[4]), guess)
    norm = np.linalg.norm(b - a @ np.array(chunked[0]))
    assert chunked[2].item() == pytest.approx(norm, rel=1e-3)


@pytest.mark.parametrize("n", [257, 65539])
def test_batched_convergence_and_repeated_calls(metal, n):
    mx = metal
    d = np.linspace(1, 7, n, dtype=np.float32)
    a = _diagonal(mx, d)
    b = np.random.default_rng(99).standard_normal(n).astype("f")
    rhs = mx.array(b)
    kwargs = dict(multi_group=True, maxiter=128, rtol=5e-7, return_info=True)
    ref, expected = linalg.cg(a, rhs, **kwargs)
    assert expected.status == 0 and 3 < expected.iterations < 64
    for batch in (3, expected.iterations, expected.iterations - 1):
        calls = []
        x, info = linalg.cg(a, rhs, batch_size=batch, callback=calls.append, **kwargs)
        assert len(calls) == 1
        assert (info.status, info.iterations) == (0, expected.iterations)
        assert info.residual_norm == expected.residual_norm
        np.testing.assert_array_equal(np.array(x), np.array(ref))
        residual = np.linalg.norm(d.astype(float) * np.array(x) - b)
        assert residual <= 1e-6 * np.linalg.norm(b.astype(float))


@pytest.mark.parametrize(
    "diagonal,rhs,guess,budget,status,iterations",
    [
        ([1, 1], [1, 1], [0, 0], 0, 1, 0),
        ([1, 1], [1, 1], [1, 1], 0, 0, 0),
        ([1, 1], [0, 0], [0, 0], 4096, 0, 0),
        ([2, 2], [4, 4], [2, 2], 4096, 0, 0),
        ([2, 2], [4, 4], [0, 0], 4096, 0, 1),
        ([np.nan, 2], [1, 1], [0, 0], 4096, -3, 0),
        ([-1, -1], [1, 1], [0, 0], 4096, -1, 0),
        # Positive first curvature, then breakdown at the next batch's start.
        ([2, -1], [1, 1], [0, 0], 4096, -1, 1),
    ],
)
def test_batched_stop(metal, diagonal, rhs, guess, budget, status, iterations):
    mx = metal
    x, info = linalg.cg(
        _diagonal(mx, diagonal),
        mx.array(rhs, dtype=mx.float32),
        x0=mx.array(guess, dtype=mx.float32),
        maxiter=budget,
        multi_group=True,
        batch_size=1,
        return_info=True,
    )
    assert (info.status, info.iterations) == (status, iterations)
    np.testing.assert_array_equal(np.array(x), [2, 2] if iterations else guess)


@pytest.mark.parametrize("batch", [-1, 4097, True, 1.5, None])
def test_batched_validation(metal, batch):
    mx = metal
    a = _diagonal(mx, [1, 1])
    error = ValueError if type(batch) is int else TypeError
    with pytest.raises(error):
        linalg.cg(a, mx.ones(2), multi_group=True, batch_size=batch, maxiter=4)


@pytest.mark.parametrize("multi_group,batch", [(False, 1), (True, -1), (True, 4097)])
def test_batched_native_validation(metal, multi_group, batch):
    mx = metal
    a = _diagonal(mx, [1, 1])
    with pytest.raises(ValueError, match="batch_size"):
        _native.csr_cg(
            a.data,
            a.indices,
            a.indptr,
            mx.ones(2),
            mx.zeros(2),
            a.shape,
            rtol=1e-6,
            atol=0,
            maxiter=4,
            multi_group=multi_group,
            batch_size=batch,
        )
    if not multi_group:
        with pytest.raises(ValueError, match="multi_group"):
            linalg.cg(a, mx.ones(2), batch_size=batch, maxiter=4)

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

"""Check the returned FP32 solution of a matrix-free Poisson problem.

The recursive CG residual can underestimate the true residual. Use the
original operator in float64 to evaluate and accumulate corrections on the
host. The returned NumPy vector must retain its precision.
"""

import mlx.core as mx
import numpy as np

from mlx_sparse.linalg import LinearOperator, cg


def laplacian(x, side, pad):
    """Five-point stencil with zero Dirichlet boundary conditions."""
    u = pad(x.reshape(side, side), 1)
    return (
        4 * u[1:-1, 1:-1] - (u[:-2, 1:-1] + u[2:, 1:-1]) - (u[1:-1, :-2] + u[1:-1, 2:])
    ).reshape(-1)


def solve_poisson(side=64, rtol=1e-5, max_corrections=2):
    n = side**2
    operator = LinearOperator(
        (n, n), matvec=lambda x: laplacian(x, side, mx.pad), dtype=mx.float32
    )
    b = np.ones(n, dtype=np.float64)
    x = np.zeros_like(b)
    residual = b
    b_norm = np.linalg.norm(b)
    target = rtol * b_norm
    for step in range(max_corrections + 1):
        # Keep the correction RHS away from the absolute breakdown threshold.
        scale = np.linalg.norm(residual) / b_norm
        delta, info = cg(
            operator,
            mx.array((residual / scale).astype(np.float32)),
            maxiter=4 * side,
            rtol=0.0,
            atol=target if step == 0 else target / (4 * scale),
        )
        if info < 0:
            raise ArithmeticError(f"CG breakdown ({info})")
        x += scale * np.asarray(delta, dtype=np.float64)
        residual = b - laplacian(x, side, np.pad)
        norm = np.linalg.norm(residual)
        print(
            f"Step {step}, CG status {info}, true relative residual {norm / b_norm:.3e}"
        )
        if norm <= target:
            return x
    raise ArithmeticError("True residual exceeds the requested tolerance")


if __name__ == "__main__":
    solve_poisson()

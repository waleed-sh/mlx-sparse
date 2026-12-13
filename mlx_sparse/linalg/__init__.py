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

"""Native sparse linear algebra routines for mlx-sparse.

The linalg layer operates on sparse containers and native extension kernels.
Dense MLX arrays should use ``mlx.linalg`` directly.
"""

from mlx_sparse.linalg import preconditioners
from mlx_sparse.linalg._eigen import eigs, eigsh, lanczos, svds
from mlx_sparse.linalg._factorizations import (
    FactorizedSolve,
    SparseCholesky,
    SparseLU,
    cholesky,
    factorized,
    sparse_cholesky,
    sparse_lu,
    splu,
    spsolve,
)
from mlx_sparse.linalg._interface import LinearOperator, aslinearoperator
from mlx_sparse.linalg._iterative import bicgstab, cg, gmres, minres
from mlx_sparse.linalg._sparse_ops import dot, vdot
from mlx_sparse.linalg._triangular import spsolve_triangular
from mlx_sparse.linalg._triangular_levels import analyze_triangular

__all__ = [
    "LinearOperator",
    "FactorizedSolve",
    "SparseCholesky",
    "SparseLU",
    "aslinearoperator",
    "bicgstab",
    "cg",
    "cholesky",
    "dot",
    "eigs",
    "eigsh",
    "factorized",
    "gmres",
    "lanczos",
    "minres",
    "preconditioners",
    "sparse_cholesky",
    "sparse_lu",
    "splu",
    "spsolve",
    "analyze_triangular",
    "spsolve_triangular",
    "svds",
    "vdot",
]

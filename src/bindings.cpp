// Copyright (c) 2026 The mlx-sparse contributors - All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//    http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/tuple.h>
#include <nanobind/stl/unique_ptr.h>
#include <nanobind/stl/vector.h>

#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

#include "linalg/accelerate/adapter/csc_adapter.h"
#include "linalg/accelerate/errors/status.h"
#include "linalg/accelerate/factorization/factorization.h"
#include "linalg/accelerate/solve/solve.h"
#include "linalg/linalg.h"
#include "preconditioners/bicgstab/bicgstab.h"
#include "preconditioners/chebyshev/chebyshev.h"
#include "preconditioners/diagonal/diagonal.h"
#include "preconditioners/exact/exact.h"
#include "preconditioners/gmres/gmres.h"
#include "preconditioners/ic0/ic0.h"
#include "preconditioners/ilu0/ilu0.h"
#include "preconditioners/minres/minres.h"
#include "preconditioners/pcg/pcg.h"
#include "random/random.h"
#include "sparse/add/csr_add.h"
#include "sparse/block/coo_block.h"
#include "sparse/coo_batched_matmul/coo_batched_matmul.h"
#include "sparse/coo_col_norms/coo_col_norms.h"
#include "sparse/coo_col_sums/coo_col_sums.h"
#include "sparse/coo_diagonal/coo_diagonal.h"
#include "sparse/coo_matmat/coo_matmat.h"
#include "sparse/coo_matmul/coo_matmul.h"
#include "sparse/coo_matmul_data_vjp/coo_matmul_data_vjp.h"
#include "sparse/coo_row_norms/coo_row_norms.h"
#include "sparse/coo_row_sums/coo_row_sums.h"
#include "sparse/coo_tocsc/coo_tocsc.h"
#include "sparse/coo_tocsr/coo_tocsr.h"
#include "sparse/coo_todense/coo_todense.h"
#include "sparse/coo_trace/coo_trace.h"
#include "sparse/csc_batched_matmul/csc_batched_matmul.h"
#include "sparse/csc_col_norms/csc_col_norms.h"
#include "sparse/csc_col_sums/csc_col_sums.h"
#include "sparse/csc_diagonal/csc_diagonal.h"
#include "sparse/csc_matmat/csc_matmat.h"
#include "sparse/csc_matmul/csc_matmul.h"
#include "sparse/csc_matmul_data_vjp/csc_matmul_data_vjp.h"
#include "sparse/csc_matmul_transpose/csc_matmul_transpose.h"
#include "sparse/csc_matvec/csc_matvec.h"
#include "sparse/csc_matvec_transpose/csc_matvec_transpose.h"
#include "sparse/csc_row_norms/csc_row_norms.h"
#include "sparse/csc_row_sums/csc_row_sums.h"
#include "sparse/csc_sort_indices/csc_sort_indices.h"
#include "sparse/csc_sum_duplicates/csc_sum_duplicates.h"
#include "sparse/csc_tocoo/csc_tocoo.h"
#include "sparse/csc_tocsr/csc_tocsr.h"
#include "sparse/csc_todense/csc_todense.h"
#include "sparse/csc_trace/csc_trace.h"
#include "sparse/csr_batched_matmul/csr_batched_matmul.h"
#include "sparse/csr_batched_matvec/csr_batched_matvec.h"
#include "sparse/csr_col_sums/csr_col_sums.h"
#include "sparse/csr_diagonal/csr_diagonal.h"
#include "sparse/csr_matmat/csr_matmat.h"
#include "sparse/csr_matmul/csr_matmul.h"
#include "sparse/csr_matmul_transpose/csr_matmul_transpose.h"
#include "sparse/csr_matvec/csr_matvec.h"
#include "sparse/csr_matvec_transpose/csr_matvec_transpose.h"
#include "sparse/csr_row_norms/csr_row_norms.h"
#include "sparse/csr_row_sums/csr_row_sums.h"
#include "sparse/csr_sort_indices/csr_sort_indices.h"
#include "sparse/csr_sum_duplicates/csr_sum_duplicates.h"
#include "sparse/csr_tocoo/csr_tocoo.h"
#include "sparse/csr_tocsc/csr_tocsc.h"
#include "sparse/csr_todense/csr_todense.h"
#include "sparse/csr_trace/csr_trace.h"
#include "sparse/csr_transpose/csr_transpose.h"
#include "sparse/fromdense/fromdense.h"
#include "sparse/identity_like/identity_like.h"
#include "sparse/kron/coo_kron.h"
#include "sparse/triangular_extract/triangular_extract.h"

namespace nb = nanobind;
using namespace nb::literals;

#ifndef MLX_SPARSE_HAS_CPU
#define MLX_SPARSE_HAS_CPU 1
#endif

#ifndef MLX_SPARSE_HAS_METAL
#define MLX_SPARSE_HAS_METAL 0
#endif

#ifndef MLX_SPARSE_HAS_ACCELERATE
#define MLX_SPARSE_HAS_ACCELERATE 0
#endif

#ifndef MLX_SPARSE_HAS_ACCELERATE_FRAMEWORK
#define MLX_SPARSE_HAS_ACCELERATE_FRAMEWORK 0
#endif

#ifndef MLX_SPARSE_HAS_CUDA
#define MLX_SPARSE_HAS_CUDA 0
#endif

#ifndef MLX_SPARSE_HAS_ROCM
#define MLX_SPARSE_HAS_ROCM 0
#endif

namespace {

const char *native_platform() {
#if defined(__APPLE__)
  return "darwin";
#elif defined(__linux__)
  return "linux";
#elif defined(_WIN32)
  return "windows";
#else
  return "unknown";
#endif
}

const char *native_architecture() {
#if defined(__aarch64__) || defined(_M_ARM64)
  return "arm64";
#elif defined(__x86_64__) || defined(_M_X64)
  return "x86_64";
#elif defined(__arm__) || defined(_M_ARM)
  return "arm";
#elif defined(__i386__) || defined(_M_IX86)
  return "x86";
#else
  return "unknown";
#endif
}

mlx_sparse::AccelerateCscAdapterOptions
accelerate_csc_adapter_options(bool require_square, bool require_non_empty,
                               bool canonicalize) {
  mlx_sparse::AccelerateCscAdapterOptions options;
  options.require_square = require_square;
  options.require_non_empty = require_non_empty;
  options.canonicalize = canonicalize;
  return options;
}

nb::dict accelerate_csc_adapter_summary(
    const mlx_sparse::AccelerateCscMatrixFloat &matrix) {
  nb::dict out;
  out["n_rows"] = matrix.row_count;
  out["n_cols"] = matrix.column_count;
  out["nnz"] = static_cast<long long>(matrix.nnz());
  out["column_starts"] = matrix.column_starts;
  out["row_indices"] = matrix.row_indices;
  out["values"] = matrix.values;
#if defined(__APPLE__) && MLX_SPARSE_HAS_ACCELERATE_FRAMEWORK
  const auto sparse = matrix.matrix();
  out["accelerate_framework"] = true;
  out["accelerate_row_count"] = sparse.structure.rowCount;
  out["accelerate_column_count"] = sparse.structure.columnCount;
  out["accelerate_block_size"] = static_cast<int>(sparse.structure.blockSize);
  out["accelerate_data_points_to_owned_values"] =
      sparse.data == matrix.values.data();
#else
  out["accelerate_framework"] = false;
#endif
  return out;
}

nb::dict accelerate_factorization_wrapper_summary() {
  nb::dict out;
  out["accelerate_framework"] =
      mlx_sparse::accelerate_factorization_wrappers_available();
#if defined(__APPLE__) && MLX_SPARSE_HAS_ACCELERATE_FRAMEWORK
  const std::vector<float> data_values{4.0f, 1.0f, 3.0f};
  const std::vector<int32_t> index_values{0, 1, 1};
  const std::vector<int32_t> pointer_values{0, 2, 3};
  const auto data = mlx_sparse::mx::array(
      data_values.begin(), mlx_sparse::mx::Shape{3}, mlx_sparse::mx::float32);
  const auto indices = mlx_sparse::mx::array(
      index_values.begin(), mlx_sparse::mx::Shape{3}, mlx_sparse::mx::int32);
  const auto indptr = mlx_sparse::mx::array(
      pointer_values.begin(), mlx_sparse::mx::Shape{3}, mlx_sparse::mx::int32);
  auto matrix = mlx_sparse::make_accelerate_csc_matrix_float32(
      data, indices, indptr, 2, 2,
      accelerate_csc_adapter_options(
          /*require_square=*/true, /*require_non_empty=*/true,
          /*canonicalize=*/true),
      "accelerate_factorization_test_adapter");

  auto symbolic = mlx_sparse::make_accelerate_symbolic_factorization(
      SparseFactorizationCholesky, matrix, "accelerate_symbolic_test");
  auto retained_symbolic = symbolic.retained("accelerate_symbolic_retain_test");
  auto numeric = mlx_sparse::make_accelerate_float_factorization(
      symbolic, matrix, "accelerate_numeric_test");
  auto retained_numeric = numeric.retained("accelerate_numeric_retain_test");
  auto moved_numeric = std::move(numeric);
  auto subfactor = mlx_sparse::make_accelerate_float_subfactor(
      SparseSubfactorL, moved_numeric, "accelerate_subfactor_test");
  auto retained_subfactor =
      subfactor.retained("accelerate_subfactor_retain_test");
  auto solution = moved_numeric.solve_vector(std::vector<float>{1.0f, 2.0f},
                                             "accelerate_solve_test");

  out["symbolic_status"] = static_cast<int>(symbolic.status());
  out["retained_symbolic_status"] =
      static_cast<int>(retained_symbolic.status());
  out["numeric_status"] = static_cast<int>(moved_numeric.status());
  out["retained_numeric_status"] = static_cast<int>(retained_numeric.status());
  out["factorization_type"] =
      mlx_sparse::accelerate_factorization_name(moved_numeric.type());
  out["row_count"] = moved_numeric.row_count();
  out["column_count"] = moved_numeric.column_count();
  out["rhs_size"] = moved_numeric.rhs_size();
  out["solution_size"] = moved_numeric.solution_size();
  out["solve_workspace_static"] =
      static_cast<unsigned long long>(moved_numeric.solve_workspace_static());
  out["solve_workspace_per_rhs"] =
      static_cast<unsigned long long>(moved_numeric.solve_workspace_per_rhs());
  out["solve_workspace_one_rhs"] =
      static_cast<unsigned long long>(moved_numeric.solve_workspace_size(1));
  out["moved_from_owns"] = numeric.owns();
  out["moved_to_owns"] = moved_numeric.owns();
  out["solution"] = solution;
  out["subfactor_status"] = static_cast<int>(subfactor.status());
  out["subfactor_contents"] =
      mlx_sparse::accelerate_subfactor_name(subfactor.contents());
  out["retained_subfactor_status"] =
      static_cast<int>(retained_subfactor.status());
#endif
  return out;
}

void accelerate_factorization_failure() {
#if defined(__APPLE__) && MLX_SPARSE_HAS_ACCELERATE_FRAMEWORK
  const std::vector<float> data_values{-1.0f};
  const std::vector<int32_t> index_values{0};
  const std::vector<int32_t> pointer_values{0, 1};
  const auto data = mlx_sparse::mx::array(
      data_values.begin(), mlx_sparse::mx::Shape{1}, mlx_sparse::mx::float32);
  const auto indices = mlx_sparse::mx::array(
      index_values.begin(), mlx_sparse::mx::Shape{1}, mlx_sparse::mx::int32);
  const auto indptr = mlx_sparse::mx::array(
      pointer_values.begin(), mlx_sparse::mx::Shape{2}, mlx_sparse::mx::int32);
  auto matrix = mlx_sparse::make_accelerate_csc_matrix_float32(
      data, indices, indptr, 1, 1,
      accelerate_csc_adapter_options(
          /*require_square=*/true, /*require_non_empty=*/true,
          /*canonicalize=*/true),
      "accelerate_factorization_failure_adapter");
  (void)mlx_sparse::make_accelerate_float_factorization(
      SparseFactorizationCholesky, matrix, "accelerate_cholesky_failure_test");
#else
  throw std::runtime_error(
      "Accelerate factorization wrappers are not available in this build.");
#endif
}

} // namespace

NB_MODULE(_ext, m) {
  m.doc() = "Native sparse primitives for MLX";

  m.def(
      "_compiled_capabilities",
      []() {
        nb::dict info;
        info["extension"] = true;
        info["cpu"] = static_cast<bool>(MLX_SPARSE_HAS_CPU);
        info["metal"] = static_cast<bool>(MLX_SPARSE_HAS_METAL);
        info["accelerate"] = static_cast<bool>(MLX_SPARSE_HAS_ACCELERATE);
        info["accelerate_framework"] =
            static_cast<bool>(MLX_SPARSE_HAS_ACCELERATE_FRAMEWORK);
        info["cuda"] = static_cast<bool>(MLX_SPARSE_HAS_CUDA);
        info["rocm"] = static_cast<bool>(MLX_SPARSE_HAS_ROCM);
        info["platform"] = native_platform();
        info["architecture"] = native_architecture();
        return info;
      },
      "Return compile-time native backend facts for capability reporting.");

  m.def(
      "_accelerate_status_name_for_testing",
      [](const std::string &family, int status_code) {
        return mlx_sparse::accelerate_status_name(
            mlx_sparse::parse_accelerate_status_family(family), status_code);
      },
      "family"_a, "status_code"_a,
      "Return the native Accelerate status name used by the error mapper.");

  m.def(
      "_accelerate_check_status_for_testing",
      [](const std::string &family, int status_code,
         const std::string &operation, const std::string &detail) {
        mlx_sparse::check_accelerate_status(
            mlx_sparse::parse_accelerate_status_family(family), status_code,
            operation, detail);
      },
      "family"_a, "status_code"_a, "operation"_a = "Accelerate operation",
      "detail"_a = "",
      "Raise the Python exception produced for an Accelerate status.");

  m.def(
      "_accelerate_csc_adapter_summary_for_testing",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, long long n_rows,
         long long n_cols, bool require_square, bool require_non_empty,
         bool canonicalize) {
        auto matrix = mlx_sparse::make_accelerate_csc_matrix_float32(
            data, indices, indptr, n_rows, n_cols,
            accelerate_csc_adapter_options(require_square, require_non_empty,
                                           canonicalize),
            "accelerate_csc_adapter");
        return accelerate_csc_adapter_summary(matrix);
      },
      "data"_a, "indices"_a, "indptr"_a, "n_rows"_a, "n_cols"_a,
      "require_square"_a = false, "require_non_empty"_a = true,
      "canonicalize"_a = true,
      "Return the validated Accelerate CSC adapter state used by tests.");

  m.def(
      "_accelerate_csr_adapter_summary_for_testing",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, long long n_rows,
         long long n_cols, bool require_square, bool require_non_empty,
         bool canonicalize) {
        auto matrix = mlx_sparse::make_accelerate_csc_matrix_float32_from_csr(
            data, indices, indptr, n_rows, n_cols,
            accelerate_csc_adapter_options(require_square, require_non_empty,
                                           canonicalize),
            "accelerate_csr_adapter");
        return accelerate_csc_adapter_summary(matrix);
      },
      "data"_a, "indices"_a, "indptr"_a, "n_rows"_a, "n_cols"_a,
      "require_square"_a = false, "require_non_empty"_a = true,
      "canonicalize"_a = true,
      "Return the validated CSR-to-Accelerate CSC adapter state used by "
      "tests.");

  m.def(
      "_accelerate_coo_adapter_summary_for_testing",
      [](const mlx_sparse::mx::array &data, const mlx_sparse::mx::array &row,
         const mlx_sparse::mx::array &col, long long n_rows, long long n_cols,
         bool require_square, bool require_non_empty, bool canonicalize) {
        auto matrix = mlx_sparse::make_accelerate_csc_matrix_float32_from_coo(
            data, row, col, n_rows, n_cols,
            accelerate_csc_adapter_options(require_square, require_non_empty,
                                           canonicalize),
            "accelerate_coo_adapter");
        return accelerate_csc_adapter_summary(matrix);
      },
      "data"_a, "row"_a, "col"_a, "n_rows"_a, "n_cols"_a,
      "require_square"_a = false, "require_non_empty"_a = true,
      "canonicalize"_a = true,
      "Return the validated COO-to-Accelerate CSC adapter state used by "
      "tests.");

  m.def("_accelerate_factorization_wrapper_summary_for_testing",
        &accelerate_factorization_wrapper_summary,
        "Return a validated Accelerate factorization wrapper smoke-test "
        "summary.");

  m.def("_accelerate_factorization_failure_for_testing",
        &accelerate_factorization_failure,
        "Raise the exception produced by a failing Accelerate factorization.");

  m.def("_accelerate_solvers_available",
        &mlx_sparse::accelerate_sparse_solve_available,
        "Return whether Accelerate sparse direct solves are compiled in.");

  m.def("_accelerate_lu_solvers_available",
        &mlx_sparse::accelerate_sparse_lu_solve_available,
        "Return whether Accelerate sparse LU solves are available at runtime.");

#if defined(__APPLE__) && MLX_SPARSE_HAS_ACCELERATE_FRAMEWORK
  nb::class_<mlx_sparse::AccelerateFloatSolve>(m, "_AccelerateFloatSolve")
      .def("solve", &mlx_sparse::AccelerateFloatSolve::solve, "rhs"_a)
      .def_prop_ro("method", &mlx_sparse::AccelerateFloatSolve::method)
      .def_prop_ro("row_count", &mlx_sparse::AccelerateFloatSolve::row_count)
      .def_prop_ro("column_count",
                   &mlx_sparse::AccelerateFloatSolve::column_count)
      .def_prop_ro("rhs_size", &mlx_sparse::AccelerateFloatSolve::rhs_size)
      .def_prop_ro("solution_size",
                   &mlx_sparse::AccelerateFloatSolve::solution_size);

  m.def(
      "accelerate_factorize_csr_float32",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, long long n_rows,
         long long n_cols, const std::string &method) {
        return mlx_sparse::make_accelerate_float_solve_from_csr(
            data, indices, indptr, n_rows, n_cols, method);
      },
      "data"_a, "indices"_a, "indptr"_a, "n_rows"_a, "n_cols"_a, "method"_a,
      "Factorize CSR buffers into an opaque Accelerate float32 solver.");

  m.def(
      "accelerate_factorize_csc_float32",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, long long n_rows,
         long long n_cols, const std::string &method) {
        return mlx_sparse::make_accelerate_float_solve_from_csc(
            data, indices, indptr, n_rows, n_cols, method);
      },
      "data"_a, "indices"_a, "indptr"_a, "n_rows"_a, "n_cols"_a, "method"_a,
      "Factorize CSC buffers into an opaque Accelerate float32 solver.");

  m.def(
      "accelerate_factorize_coo_float32",
      [](const mlx_sparse::mx::array &data, const mlx_sparse::mx::array &row,
         const mlx_sparse::mx::array &col, long long n_rows, long long n_cols,
         const std::string &method) {
        return mlx_sparse::make_accelerate_float_solve_from_coo(
            data, row, col, n_rows, n_cols, method);
      },
      "data"_a, "row"_a, "col"_a, "n_rows"_a, "n_cols"_a, "method"_a,
      "Factorize COO buffers into an opaque Accelerate float32 solver.");
#endif

  m.def(
      "identity_like",
      [](const mlx_sparse::mx::array &x) {
        return mlx_sparse::identity_like(x);
      },
      "x"_a, "Return a native MLX copy of x. Used as an extension smoke test.");

  m.def(
      "coo_tocsr",
      [](const mlx_sparse::mx::array &data, const mlx_sparse::mx::array &row,
         const mlx_sparse::mx::array &col, int n_rows, int n_cols) {
        return mlx_sparse::coo_tocsr(data, row, col, n_rows, n_cols);
      },
      "data"_a, "row"_a, "col"_a, "n_rows"_a, "n_cols"_a,
      "Convert COO buffers to row-sorted CSR buffers, preserving duplicates.");

  m.def(
      "coo_tocsc",
      [](const mlx_sparse::mx::array &data, const mlx_sparse::mx::array &row,
         const mlx_sparse::mx::array &col, int n_rows, int n_cols) {
        return mlx_sparse::coo_tocsc(data, row, col, n_rows, n_cols);
      },
      "data"_a, "row"_a, "col"_a, "n_rows"_a, "n_cols"_a,
      "Convert COO buffers to column-sorted CSC buffers, preserving "
      "duplicates.");

  m.def(
      "coo_kron",
      [](const mlx_sparse::mx::array &lhs_data,
         const mlx_sparse::mx::array &lhs_row,
         const mlx_sparse::mx::array &lhs_col,
         const mlx_sparse::mx::array &rhs_data,
         const mlx_sparse::mx::array &rhs_row,
         const mlx_sparse::mx::array &rhs_col, int lhs_n_rows, int lhs_n_cols,
         int rhs_n_rows, int rhs_n_cols) {
        return mlx_sparse::coo_kron(lhs_data, lhs_row, lhs_col, rhs_data,
                                    rhs_row, rhs_col, lhs_n_rows, lhs_n_cols,
                                    rhs_n_rows, rhs_n_cols);
      },
      "lhs_data"_a, "lhs_row"_a, "lhs_col"_a, "rhs_data"_a, "rhs_row"_a,
      "rhs_col"_a, "lhs_n_rows"_a, "lhs_n_cols"_a, "rhs_n_rows"_a,
      "rhs_n_cols"_a,
      "Build COO buffers for the Kronecker product of two COO structures.");

  m.def(
      "coo_block",
      [](const std::vector<mlx_sparse::mx::array> &data_arrays,
         const std::vector<mlx_sparse::mx::array> &row_arrays,
         const std::vector<mlx_sparse::mx::array> &col_arrays,
         const std::vector<int> &row_offsets,
         const std::vector<int> &col_offsets, int n_rows, int n_cols) {
        return mlx_sparse::coo_block(data_arrays, row_arrays, col_arrays,
                                     row_offsets, col_offsets, n_rows, n_cols);
      },
      "data_arrays"_a, "row_arrays"_a, "col_arrays"_a, "row_offsets"_a,
      "col_offsets"_a, "n_rows"_a, "n_cols"_a,
      "Assemble COO buffers by offsetting and concatenating COO blocks.");

  m.def(
      "coo_triangular",
      [](const mlx_sparse::mx::array &data, const mlx_sparse::mx::array &row,
         const mlx_sparse::mx::array &col, int n_rows, int n_cols, int k,
         bool upper) {
        return mlx_sparse::coo_triangular(data, row, col, n_rows, n_cols, k,
                                          upper);
      },
      "data"_a, "row"_a, "col"_a, "n_rows"_a, "n_cols"_a, "k"_a, "upper"_a,
      "Extract lower or upper triangular COO buffers with native compaction.");

  m.def(
      "csr_triangular",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, int n_rows, int n_cols, int k,
         bool upper) {
        return mlx_sparse::csr_triangular(data, indices, indptr, n_rows, n_cols,
                                          k, upper);
      },
      "data"_a, "indices"_a, "indptr"_a, "n_rows"_a, "n_cols"_a, "k"_a,
      "upper"_a,
      "Extract lower or upper triangular CSR buffers with native compaction.");

  m.def(
      "csc_triangular",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, int n_rows, int n_cols, int k,
         bool upper) {
        return mlx_sparse::csc_triangular(data, indices, indptr, n_rows, n_cols,
                                          k, upper);
      },
      "data"_a, "indices"_a, "indptr"_a, "n_rows"_a, "n_cols"_a, "k"_a,
      "upper"_a,
      "Extract lower or upper triangular CSC buffers with native compaction.");

  m.def(
      "csr_todense",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, int n_rows, int n_cols) {
        return mlx_sparse::csr_todense(data, indices, indptr, n_rows, n_cols);
      },
      "data"_a, "indices"_a, "indptr"_a, "n_rows"_a, "n_cols"_a,
      "Materialize CSR buffers as a dense MLX array.");

  m.def(
      "coo_todense",
      [](const mlx_sparse::mx::array &data, const mlx_sparse::mx::array &row,
         const mlx_sparse::mx::array &col, int n_rows, int n_cols) {
        return mlx_sparse::coo_todense(data, row, col, n_rows, n_cols);
      },
      "data"_a, "row"_a, "col"_a, "n_rows"_a, "n_cols"_a,
      "Materialize COO buffers as a dense MLX array.");

  m.def(
      "csc_todense",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, int n_rows, int n_cols) {
        return mlx_sparse::csc_todense(data, indices, indptr, n_rows, n_cols);
      },
      "data"_a, "indices"_a, "indptr"_a, "n_rows"_a, "n_cols"_a,
      "Materialize CSC buffers as a dense MLX array.");

  m.def(
      "csr_sort_indices",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr) {
        return mlx_sparse::csr_sort_indices(data, indices, indptr);
      },
      "data"_a, "indices"_a, "indptr"_a,
      "Sort CSR column indices independently within each row.");

  m.def(
      "csr_sum_duplicates",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr) {
        return mlx_sparse::csr_sum_duplicates(data, indices, indptr);
      },
      "data"_a, "indices"_a, "indptr"_a,
      "Sum adjacent duplicate CSR column entries in each sorted row.");

  m.def(
      "csr_add",
      [](const mlx_sparse::mx::array &lhs_data,
         const mlx_sparse::mx::array &lhs_indices,
         const mlx_sparse::mx::array &lhs_indptr,
         const mlx_sparse::mx::array &rhs_data,
         const mlx_sparse::mx::array &rhs_indices,
         const mlx_sparse::mx::array &rhs_indptr, int n_rows, int n_cols,
         bool subtract) {
        return mlx_sparse::csr_add(lhs_data, lhs_indices, lhs_indptr, rhs_data,
                                   rhs_indices, rhs_indptr, n_rows, n_cols,
                                   subtract);
      },
      "lhs_data"_a, "lhs_indices"_a, "lhs_indptr"_a, "rhs_data"_a,
      "rhs_indices"_a, "rhs_indptr"_a, "n_rows"_a, "n_cols"_a,
      "subtract"_a = false,
      "Add or subtract two canonical CSR matrices into canonical CSR buffers.");

  m.def(
      "csc_sort_indices",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr) {
        return mlx_sparse::csc_sort_indices(data, indices, indptr);
      },
      "data"_a, "indices"_a, "indptr"_a,
      "Sort CSC row indices independently within each column.");

  m.def(
      "csc_sum_duplicates",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr) {
        return mlx_sparse::csc_sum_duplicates(data, indices, indptr);
      },
      "data"_a, "indices"_a, "indptr"_a,
      "Sum adjacent duplicate CSC row entries in each sorted column.");

  m.def(
      "csr_fromdense",
      [](const mlx_sparse::mx::array &dense, int index_dtype_bits,
         float threshold) {
        return mlx_sparse::csr_fromdense(dense, index_dtype_bits, threshold);
      },
      "dense"_a, "index_dtype_bits"_a, "threshold"_a,
      "Convert a dense rank-2 MLX array into canonical CSR buffers.");

  m.def(
      "random_coo_indices",
      [](const mlx_sparse::mx::array &key, long long n_rows, long long n_cols,
         long long nnz, int index_dtype_bits) {
        return mlx_sparse::random_coo_indices(key, n_rows, n_cols, nnz,
                                              index_dtype_bits);
      },
      "key"_a, "n_rows"_a, "n_cols"_a, "nnz"_a, "index_dtype_bits"_a,
      "Generate duplicate-free random COO coordinates directly.");

  m.def(
      "random_csr_indices",
      [](const mlx_sparse::mx::array &key, long long n_rows, long long n_cols,
         long long nnz, int index_dtype_bits) {
        return mlx_sparse::random_csr_indices(key, n_rows, n_cols, nnz,
                                              index_dtype_bits);
      },
      "key"_a, "n_rows"_a, "n_cols"_a, "nnz"_a, "index_dtype_bits"_a,
      "Generate duplicate-free sorted CSR structure directly.");

  m.def(
      "random_csc_indices",
      [](const mlx_sparse::mx::array &key, long long n_rows, long long n_cols,
         long long nnz, int index_dtype_bits) {
        return mlx_sparse::random_csc_indices(key, n_rows, n_cols, nnz,
                                              index_dtype_bits);
      },
      "key"_a, "n_rows"_a, "n_cols"_a, "nnz"_a, "index_dtype_bits"_a,
      "Generate duplicate-free sorted CSC structure directly.");

  m.def(
      "csr_transpose",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, int n_rows, int n_cols) {
        return mlx_sparse::csr_transpose(data, indices, indptr, n_rows, n_cols);
      },
      "data"_a, "indices"_a, "indptr"_a, "n_rows"_a, "n_cols"_a,
      "Transpose CSR buffers into a new row-sorted CSR representation.");

  m.def(
      "csr_tocsc",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, int n_rows, int n_cols) {
        return mlx_sparse::csr_tocsc(data, indices, indptr, n_rows, n_cols);
      },
      "data"_a, "indices"_a, "indptr"_a, "n_rows"_a, "n_cols"_a,
      "Convert CSR buffers into CSC buffers.");

  m.def(
      "csr_tocoo",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, int n_rows, int n_cols) {
        return mlx_sparse::csr_tocoo(data, indices, indptr, n_rows, n_cols);
      },
      "data"_a, "indices"_a, "indptr"_a, "n_rows"_a, "n_cols"_a,
      "Expand CSR row pointers into COO row coordinates.");

  m.def(
      "csc_tocsr",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, int n_rows, int n_cols) {
        return mlx_sparse::csc_tocsr(data, indices, indptr, n_rows, n_cols);
      },
      "data"_a, "indices"_a, "indptr"_a, "n_rows"_a, "n_cols"_a,
      "Convert CSC buffers into CSR buffers.");

  m.def(
      "csc_tocoo",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, int n_rows, int n_cols) {
        return mlx_sparse::csc_tocoo(data, indices, indptr, n_rows, n_cols);
      },
      "data"_a, "indices"_a, "indptr"_a, "n_rows"_a, "n_cols"_a,
      "Expand CSC column pointers into COO column coordinates.");

  m.def(
      "csr_row_sums",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, int n_rows, int n_cols) {
        return mlx_sparse::csr_row_sums(data, indices, indptr, n_rows, n_cols);
      },
      "data"_a, "indices"_a, "indptr"_a, "n_rows"_a, "n_cols"_a,
      "Reduce each CSR row to the sum of its stored values.");

  m.def(
      "csr_col_sums",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, int n_rows, int n_cols) {
        return mlx_sparse::csr_col_sums(data, indices, indptr, n_rows, n_cols);
      },
      "data"_a, "indices"_a, "indptr"_a, "n_rows"_a, "n_cols"_a,
      "Reduce each CSR column to the sum of its stored values.");

  m.def(
      "csr_row_norms",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, int n_rows, int n_cols) {
        return mlx_sparse::csr_row_norms(data, indices, indptr, n_rows, n_cols);
      },
      "data"_a, "indices"_a, "indptr"_a, "n_rows"_a, "n_cols"_a,
      "Compute the L2 norm of each CSR row.");

  m.def(
      "csr_diagonal",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, int n_rows, int n_cols) {
        return mlx_sparse::csr_diagonal(data, indices, indptr, n_rows, n_cols);
      },
      "data"_a, "indices"_a, "indptr"_a, "n_rows"_a, "n_cols"_a,
      "Extract the summed diagonal of CSR buffers.");

  m.def(
      "csr_trace",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, int n_rows, int n_cols) {
        return mlx_sparse::csr_trace(data, indices, indptr, n_rows, n_cols);
      },
      "data"_a, "indices"_a, "indptr"_a, "n_rows"_a, "n_cols"_a,
      "Compute the trace of CSR buffers.");

  m.def(
      "coo_row_sums",
      [](const mlx_sparse::mx::array &data, const mlx_sparse::mx::array &row,
         const mlx_sparse::mx::array &col, int n_rows, int n_cols) {
        return mlx_sparse::coo_row_sums(data, row, col, n_rows, n_cols);
      },
      "data"_a, "row"_a, "col"_a, "n_rows"_a, "n_cols"_a,
      "Reduce each COO row to the sum of its stored values.");

  m.def(
      "coo_col_sums",
      [](const mlx_sparse::mx::array &data, const mlx_sparse::mx::array &row,
         const mlx_sparse::mx::array &col, int n_rows, int n_cols) {
        return mlx_sparse::coo_col_sums(data, row, col, n_rows, n_cols);
      },
      "data"_a, "row"_a, "col"_a, "n_rows"_a, "n_cols"_a,
      "Reduce each COO column to the sum of its stored values.");

  m.def(
      "coo_row_norms",
      [](const mlx_sparse::mx::array &data, const mlx_sparse::mx::array &row,
         const mlx_sparse::mx::array &col, int n_rows, int n_cols) {
        return mlx_sparse::coo_row_norms(data, row, col, n_rows, n_cols);
      },
      "data"_a, "row"_a, "col"_a, "n_rows"_a, "n_cols"_a,
      "Compute the L2 norm of each canonical COO row.");

  m.def(
      "coo_col_norms",
      [](const mlx_sparse::mx::array &data, const mlx_sparse::mx::array &row,
         const mlx_sparse::mx::array &col, int n_rows, int n_cols) {
        return mlx_sparse::coo_col_norms(data, row, col, n_rows, n_cols);
      },
      "data"_a, "row"_a, "col"_a, "n_rows"_a, "n_cols"_a,
      "Compute the L2 norm of each canonical COO column.");

  m.def(
      "coo_diagonal",
      [](const mlx_sparse::mx::array &data, const mlx_sparse::mx::array &row,
         const mlx_sparse::mx::array &col, int n_rows, int n_cols) {
        return mlx_sparse::coo_diagonal(data, row, col, n_rows, n_cols);
      },
      "data"_a, "row"_a, "col"_a, "n_rows"_a, "n_cols"_a,
      "Extract the summed diagonal of COO buffers.");

  m.def(
      "coo_trace",
      [](const mlx_sparse::mx::array &data, const mlx_sparse::mx::array &row,
         const mlx_sparse::mx::array &col, int n_rows, int n_cols) {
        return mlx_sparse::coo_trace(data, row, col, n_rows, n_cols);
      },
      "data"_a, "row"_a, "col"_a, "n_rows"_a, "n_cols"_a,
      "Compute the trace of COO buffers.");

  m.def(
      "csc_row_sums",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, int n_rows, int n_cols) {
        return mlx_sparse::csc_row_sums(data, indices, indptr, n_rows, n_cols);
      },
      "data"_a, "indices"_a, "indptr"_a, "n_rows"_a, "n_cols"_a,
      "Reduce each CSC row to the sum of its stored values.");

  m.def(
      "csc_col_sums",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, int n_rows, int n_cols) {
        return mlx_sparse::csc_col_sums(data, indices, indptr, n_rows, n_cols);
      },
      "data"_a, "indices"_a, "indptr"_a, "n_rows"_a, "n_cols"_a,
      "Reduce each CSC column to the sum of its stored values.");

  m.def(
      "csc_row_norms",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, int n_rows, int n_cols) {
        return mlx_sparse::csc_row_norms(data, indices, indptr, n_rows, n_cols);
      },
      "data"_a, "indices"_a, "indptr"_a, "n_rows"_a, "n_cols"_a,
      "Compute the L2 norm of each canonical CSC row.");

  m.def(
      "csc_col_norms",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, int n_rows, int n_cols) {
        return mlx_sparse::csc_col_norms(data, indices, indptr, n_rows, n_cols);
      },
      "data"_a, "indices"_a, "indptr"_a, "n_rows"_a, "n_cols"_a,
      "Compute the L2 norm of each canonical CSC column.");

  m.def(
      "csc_diagonal",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, int n_rows, int n_cols) {
        return mlx_sparse::csc_diagonal(data, indices, indptr, n_rows, n_cols);
      },
      "data"_a, "indices"_a, "indptr"_a, "n_rows"_a, "n_cols"_a,
      "Extract the summed diagonal of CSC buffers.");

  m.def(
      "csc_trace",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, int n_rows, int n_cols) {
        return mlx_sparse::csc_trace(data, indices, indptr, n_rows, n_cols);
      },
      "data"_a, "indices"_a, "indptr"_a, "n_rows"_a, "n_cols"_a,
      "Compute the trace of CSC buffers.");

  m.def(
      "csr_matvec",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, const mlx_sparse::mx::array &x,
         int n_rows, int n_cols) {
        return mlx_sparse::csr_matvec(data, indices, indptr, x, n_rows, n_cols);
      },
      "data"_a, "indices"_a, "indptr"_a, "x"_a, "n_rows"_a, "n_cols"_a,
      "Multiply CSR buffers by a dense vector.");

  m.def(
      "coo_matvec",
      [](const mlx_sparse::mx::array &data, const mlx_sparse::mx::array &row,
         const mlx_sparse::mx::array &col, const mlx_sparse::mx::array &x,
         int n_rows, int n_cols) {
        return mlx_sparse::coo_matvec(data, row, col, x, n_rows, n_cols);
      },
      "data"_a, "row"_a, "col"_a, "x"_a, "n_rows"_a, "n_cols"_a,
      "Multiply COO buffers by a dense vector.");

  m.def(
      "csc_matvec",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, const mlx_sparse::mx::array &x,
         int n_rows, int n_cols) {
        return mlx_sparse::csc_matvec(data, indices, indptr, x, n_rows, n_cols);
      },
      "data"_a, "indices"_a, "indptr"_a, "x"_a, "n_rows"_a, "n_cols"_a,
      "Multiply CSC buffers by a dense vector.");

  m.def(
      "csr_batched_matvec",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, const mlx_sparse::mx::array &rhs,
         int n_rows, int n_cols) {
        return mlx_sparse::csr_batched_matvec(data, indices, indptr, rhs,
                                              n_rows, n_cols);
      },
      "data"_a, "indices"_a, "indptr"_a, "rhs"_a, "n_rows"_a, "n_cols"_a,
      "Multiply CSR buffers by a batch of dense vectors.");

  m.def(
      "coo_batched_matvec",
      [](const mlx_sparse::mx::array &data, const mlx_sparse::mx::array &row,
         const mlx_sparse::mx::array &col, const mlx_sparse::mx::array &rhs,
         int n_rows, int n_cols) {
        return mlx_sparse::coo_batched_matvec(data, row, col, rhs, n_rows,
                                              n_cols);
      },
      "data"_a, "row"_a, "col"_a, "rhs"_a, "n_rows"_a, "n_cols"_a,
      "Multiply COO buffers by a batch of dense vectors.");

  m.def(
      "csc_batched_matvec",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, const mlx_sparse::mx::array &rhs,
         int n_rows, int n_cols) {
        return mlx_sparse::csc_batched_matvec(data, indices, indptr, rhs,
                                              n_rows, n_cols);
      },
      "data"_a, "indices"_a, "indptr"_a, "rhs"_a, "n_rows"_a, "n_cols"_a,
      "Multiply CSC buffers by a batch of dense vectors.");

  m.def(
      "csr_matvec_transpose",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, const mlx_sparse::mx::array &x,
         int n_rows, int n_cols) {
        return mlx_sparse::csr_matvec_transpose(data, indices, indptr, x,
                                                n_rows, n_cols);
      },
      "data"_a, "indices"_a, "indptr"_a, "x"_a, "n_rows"_a, "n_cols"_a,
      "Multiply the transpose of CSR buffers by a dense vector.");

  m.def(
      "csc_matvec_transpose",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, const mlx_sparse::mx::array &x,
         int n_rows, int n_cols) {
        return mlx_sparse::csc_matvec_transpose(data, indices, indptr, x,
                                                n_rows, n_cols);
      },
      "data"_a, "indices"_a, "indptr"_a, "x"_a, "n_rows"_a, "n_cols"_a,
      "Multiply the transpose of CSC buffers by a dense vector.");

  m.def(
      "csr_matmul",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, const mlx_sparse::mx::array &rhs,
         int n_rows, int n_cols) {
        return mlx_sparse::csr_matmul(data, indices, indptr, rhs, n_rows,
                                      n_cols);
      },
      "data"_a, "indices"_a, "indptr"_a, "rhs"_a, "n_rows"_a, "n_cols"_a,
      "Multiply CSR buffers by a dense matrix.");

  m.def(
      "coo_matmul",
      [](const mlx_sparse::mx::array &data, const mlx_sparse::mx::array &row,
         const mlx_sparse::mx::array &col, const mlx_sparse::mx::array &rhs,
         int n_rows, int n_cols) {
        return mlx_sparse::coo_matmul(data, row, col, rhs, n_rows, n_cols);
      },
      "data"_a, "row"_a, "col"_a, "rhs"_a, "n_rows"_a, "n_cols"_a,
      "Multiply COO buffers by a dense matrix.");

  m.def(
      "csc_matmul",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, const mlx_sparse::mx::array &rhs,
         int n_rows, int n_cols) {
        return mlx_sparse::csc_matmul(data, indices, indptr, rhs, n_rows,
                                      n_cols);
      },
      "data"_a, "indices"_a, "indptr"_a, "rhs"_a, "n_rows"_a, "n_cols"_a,
      "Multiply CSC buffers by a dense matrix.");

  m.def(
      "csr_batched_matmul",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, const mlx_sparse::mx::array &rhs,
         int n_rows, int n_cols) {
        return mlx_sparse::csr_batched_matmul(data, indices, indptr, rhs,
                                              n_rows, n_cols);
      },
      "data"_a, "indices"_a, "indptr"_a, "rhs"_a, "n_rows"_a, "n_cols"_a,
      "Multiply CSR buffers by a batch of dense matrices.");

  m.def(
      "coo_batched_matmul",
      [](const mlx_sparse::mx::array &data, const mlx_sparse::mx::array &row,
         const mlx_sparse::mx::array &col, const mlx_sparse::mx::array &rhs,
         int n_rows, int n_cols) {
        return mlx_sparse::coo_batched_matmul(data, row, col, rhs, n_rows,
                                              n_cols);
      },
      "data"_a, "row"_a, "col"_a, "rhs"_a, "n_rows"_a, "n_cols"_a,
      "Multiply COO buffers by a batch of dense matrices.");

  m.def(
      "csc_batched_matmul",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, const mlx_sparse::mx::array &rhs,
         int n_rows, int n_cols) {
        return mlx_sparse::csc_batched_matmul(data, indices, indptr, rhs,
                                              n_rows, n_cols);
      },
      "data"_a, "indices"_a, "indptr"_a, "rhs"_a, "n_rows"_a, "n_cols"_a,
      "Multiply CSC buffers by a batch of dense matrices.");

  m.def(
      "csr_matmul_transpose",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, const mlx_sparse::mx::array &rhs,
         int n_rows, int n_cols) {
        return mlx_sparse::csr_matmul_transpose(data, indices, indptr, rhs,
                                                n_rows, n_cols);
      },
      "data"_a, "indices"_a, "indptr"_a, "rhs"_a, "n_rows"_a, "n_cols"_a,
      "Multiply the transpose of CSR buffers by a dense matrix.");

  m.def(
      "csc_matmul_transpose",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, const mlx_sparse::mx::array &rhs,
         int n_rows, int n_cols) {
        return mlx_sparse::csc_matmul_transpose(data, indices, indptr, rhs,
                                                n_rows, n_cols);
      },
      "data"_a, "indices"_a, "indptr"_a, "rhs"_a, "n_rows"_a, "n_cols"_a,
      "Multiply the transpose of CSC buffers by a dense matrix.");

  m.def(
      "coo_matmul_data_vjp",
      [](const mlx_sparse::mx::array &row, const mlx_sparse::mx::array &col,
         const mlx_sparse::mx::array &rhs,
         const mlx_sparse::mx::array &cotangent, int n_rows, int n_cols) {
        return mlx_sparse::coo_matmul_data_vjp(row, col, rhs, cotangent, n_rows,
                                               n_cols);
      },
      "row"_a, "col"_a, "rhs"_a, "cotangent"_a, "n_rows"_a, "n_cols"_a,
      "Compute COO sparse-value VJP for sparse-dense products.");

  m.def(
      "csc_matmul_data_vjp",
      [](const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, const mlx_sparse::mx::array &rhs,
         const mlx_sparse::mx::array &cotangent, int n_rows, int n_cols) {
        return mlx_sparse::csc_matmul_data_vjp(indices, indptr, rhs, cotangent,
                                               n_rows, n_cols);
      },
      "indices"_a, "indptr"_a, "rhs"_a, "cotangent"_a, "n_rows"_a, "n_cols"_a,
      "Compute CSC sparse-value VJP for sparse-dense products.");

  m.def(
      "coo_matmat",
      [](const mlx_sparse::mx::array &lhs_data,
         const mlx_sparse::mx::array &lhs_row,
         const mlx_sparse::mx::array &lhs_col,
         const mlx_sparse::mx::array &rhs_data,
         const mlx_sparse::mx::array &rhs_row,
         const mlx_sparse::mx::array &rhs_col, int lhs_n_rows, int lhs_n_cols,
         int rhs_n_rows, int rhs_n_cols) {
        return mlx_sparse::coo_matmat(lhs_data, lhs_row, lhs_col, rhs_data,
                                      rhs_row, rhs_col, lhs_n_rows, lhs_n_cols,
                                      rhs_n_rows, rhs_n_cols);
      },
      "lhs_data"_a, "lhs_row"_a, "lhs_col"_a, "rhs_data"_a, "rhs_row"_a,
      "rhs_col"_a, "lhs_n_rows"_a, "lhs_n_cols"_a, "rhs_n_rows"_a,
      "rhs_n_cols"_a,
      "Multiply two COO matrices into a canonical COO representation.");

  m.def(
      "csc_matmat",
      [](const mlx_sparse::mx::array &lhs_data,
         const mlx_sparse::mx::array &lhs_indices,
         const mlx_sparse::mx::array &lhs_indptr,
         const mlx_sparse::mx::array &rhs_data,
         const mlx_sparse::mx::array &rhs_indices,
         const mlx_sparse::mx::array &rhs_indptr, int lhs_n_rows,
         int lhs_n_cols, int rhs_n_rows, int rhs_n_cols) {
        return mlx_sparse::csc_matmat(
            lhs_data, lhs_indices, lhs_indptr, rhs_data, rhs_indices,
            rhs_indptr, lhs_n_rows, lhs_n_cols, rhs_n_rows, rhs_n_cols);
      },
      "lhs_data"_a, "lhs_indices"_a, "lhs_indptr"_a, "rhs_data"_a,
      "rhs_indices"_a, "rhs_indptr"_a, "lhs_n_rows"_a, "lhs_n_cols"_a,
      "rhs_n_rows"_a, "rhs_n_cols"_a,
      "Multiply two CSC matrices into a canonical CSC representation.");

  m.def(
      "csr_matmat",
      [](const mlx_sparse::mx::array &lhs_data,
         const mlx_sparse::mx::array &lhs_indices,
         const mlx_sparse::mx::array &lhs_indptr,
         const mlx_sparse::mx::array &rhs_data,
         const mlx_sparse::mx::array &rhs_indices,
         const mlx_sparse::mx::array &rhs_indptr, int lhs_n_rows,
         int lhs_n_cols, int rhs_n_rows, int rhs_n_cols) {
        return mlx_sparse::csr_matmat(
            lhs_data, lhs_indices, lhs_indptr, rhs_data, rhs_indices,
            rhs_indptr, lhs_n_rows, lhs_n_cols, rhs_n_rows, rhs_n_cols);
      },
      "lhs_data"_a, "lhs_indices"_a, "lhs_indptr"_a, "rhs_data"_a,
      "rhs_indices"_a, "rhs_indptr"_a, "lhs_n_rows"_a, "lhs_n_cols"_a,
      "rhs_n_rows"_a, "rhs_n_cols"_a,
      "Multiply two CSR matrices into a canonical CSR representation.");

  m.def(
      "csr_cg",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, const mlx_sparse::mx::array &b,
         const mlx_sparse::mx::array &x0, int n_rows, int n_cols, float rtol,
         float atol, int maxiter, bool multi_group, int batch_size) {
        return mlx_sparse::csr_cg(data, indices, indptr, b, x0, n_rows, n_cols,
                                  rtol, atol, maxiter, {}, multi_group,
                                  batch_size);
      },
      "data"_a, "indices"_a, "indptr"_a, "b"_a, "x0"_a, "n_rows"_a, "n_cols"_a,
      "rtol"_a, "atol"_a, "maxiter"_a, "multi_group"_a = false,
      "batch_size"_a = 0,
      "Solve a float32 SPD CSR system with conjugate gradients.");

  m.def(
      "csr_pcg_jacobi",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, const mlx_sparse::mx::array &b,
         const mlx_sparse::mx::array &x0, const mlx_sparse::mx::array &inv_diag,
         int n_rows, int n_cols, float rtol, float atol, int maxiter) {
        return mlx_sparse::csr_pcg_jacobi(data, indices, indptr, b, x0,
                                          inv_diag, n_rows, n_cols, rtol, atol,
                                          maxiter);
      },
      "data"_a, "indices"_a, "indptr"_a, "b"_a, "x0"_a, "inv_diag"_a,
      "n_rows"_a, "n_cols"_a, "rtol"_a, "atol"_a, "maxiter"_a,
      "Solve a float32 SPD CSR system with Jacobi-preconditioned conjugate "
      "gradients.");

  m.def(
      "csr_pcg_ic0",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, const mlx_sparse::mx::array &b,
         const mlx_sparse::mx::array &x0, const mlx_sparse::mx::array &l_data,
         const mlx_sparse::mx::array &l_indices,
         const mlx_sparse::mx::array &l_indptr,
         const mlx_sparse::mx::array &lt_data,
         const mlx_sparse::mx::array &lt_indices,
         const mlx_sparse::mx::array &lt_indptr, int n_rows, int n_cols,
         float rtol, float atol, int maxiter) {
        return mlx_sparse::csr_pcg_ic0(
            data, indices, indptr, b, x0, l_data, l_indices, l_indptr, lt_data,
            lt_indices, lt_indptr, n_rows, n_cols, rtol, atol, maxiter);
      },
      "data"_a, "indices"_a, "indptr"_a, "b"_a, "x0"_a, "l_data"_a,
      "l_indices"_a, "l_indptr"_a, "lt_data"_a, "lt_indices"_a, "lt_indptr"_a,
      "n_rows"_a, "n_cols"_a, "rtol"_a, "atol"_a, "maxiter"_a,
      "Solve a float32 SPD CSR system with IC(0)-preconditioned conjugate "
      "gradients.");

  m.def(
      "csr_pcg_chebyshev",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, const mlx_sparse::mx::array &b,
         const mlx_sparse::mx::array &x0, const mlx_sparse::mx::array &m_data,
         const mlx_sparse::mx::array &m_indices,
         const mlx_sparse::mx::array &m_indptr, int n_rows, int n_cols,
         int degree, float lambda_min, float lambda_max, float rtol, float atol,
         int maxiter) {
        return mlx_sparse::csr_pcg_chebyshev(
            data, indices, indptr, b, x0, m_data, m_indices, m_indptr, n_rows,
            n_cols, degree, lambda_min, lambda_max, rtol, atol, maxiter);
      },
      "data"_a, "indices"_a, "indptr"_a, "b"_a, "x0"_a, "m_data"_a,
      "m_indices"_a, "m_indptr"_a, "n_rows"_a, "n_cols"_a, "degree"_a,
      "lambda_min"_a, "lambda_max"_a, "rtol"_a, "atol"_a, "maxiter"_a,
      "Solve a float32 SPD CSR system with Chebyshev-polynomial "
      "preconditioned conjugate gradients.");

  m.def(
      "csr_bicgstab",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, const mlx_sparse::mx::array &b,
         const mlx_sparse::mx::array &x0, int n_rows, int n_cols, float rtol,
         float atol, int maxiter) {
        return mlx_sparse::csr_bicgstab(data, indices, indptr, b, x0, n_rows,
                                        n_cols, rtol, atol, maxiter);
      },
      "data"_a, "indices"_a, "indptr"_a, "b"_a, "x0"_a, "n_rows"_a, "n_cols"_a,
      "rtol"_a, "atol"_a, "maxiter"_a,
      "Solve a float32 CSR system with native BiCGSTAB.");

  m.def(
      "csr_bicgstab_jacobi",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, const mlx_sparse::mx::array &b,
         const mlx_sparse::mx::array &x0, const mlx_sparse::mx::array &inv_diag,
         int n_rows, int n_cols, float rtol, float atol, int maxiter) {
        return mlx_sparse::csr_bicgstab_jacobi(data, indices, indptr, b, x0,
                                               inv_diag, n_rows, n_cols, rtol,
                                               atol, maxiter);
      },
      "data"_a, "indices"_a, "indptr"_a, "b"_a, "x0"_a, "inv_diag"_a,
      "n_rows"_a, "n_cols"_a, "rtol"_a, "atol"_a, "maxiter"_a,
      "Solve a float32 CSR system with native Jacobi-preconditioned "
      "BiCGSTAB.");

  m.def(
      "csr_bicgstab_exact_lu",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, const mlx_sparse::mx::array &b,
         const mlx_sparse::mx::array &x0, const mlx_sparse::mx::array &perm,
         const mlx_sparse::mx::array &l_data,
         const mlx_sparse::mx::array &l_indices,
         const mlx_sparse::mx::array &l_indptr,
         const mlx_sparse::mx::array &u_data,
         const mlx_sparse::mx::array &u_indices,
         const mlx_sparse::mx::array &u_indptr, int n_rows, int n_cols,
         float rtol, float atol, int maxiter) {
        return mlx_sparse::csr_bicgstab_exact_lu(
            data, indices, indptr, b, x0, perm, l_data, l_indices, l_indptr,
            u_data, u_indices, u_indptr, n_rows, n_cols, rtol, atol, maxiter);
      },
      "data"_a, "indices"_a, "indptr"_a, "b"_a, "x0"_a, "perm"_a, "l_data"_a,
      "l_indices"_a, "l_indptr"_a, "u_data"_a, "u_indices"_a, "u_indptr"_a,
      "n_rows"_a, "n_cols"_a, "rtol"_a, "atol"_a, "maxiter"_a,
      "Solve a float32 CSR system with native exact-LU left-preconditioned "
      "BiCGSTAB.");

  m.def(
      "csr_bicgstab_ilu0",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, const mlx_sparse::mx::array &b,
         const mlx_sparse::mx::array &x0, const mlx_sparse::mx::array &l_data,
         const mlx_sparse::mx::array &l_indices,
         const mlx_sparse::mx::array &l_indptr,
         const mlx_sparse::mx::array &u_data,
         const mlx_sparse::mx::array &u_indices,
         const mlx_sparse::mx::array &u_indptr, int n_rows, int n_cols,
         float rtol, float atol, int maxiter) {
        return mlx_sparse::csr_bicgstab_ilu0(
            data, indices, indptr, b, x0, l_data, l_indices, l_indptr, u_data,
            u_indices, u_indptr, n_rows, n_cols, rtol, atol, maxiter);
      },
      "data"_a, "indices"_a, "indptr"_a, "b"_a, "x0"_a, "l_data"_a,
      "l_indices"_a, "l_indptr"_a, "u_data"_a, "u_indices"_a, "u_indptr"_a,
      "n_rows"_a, "n_cols"_a, "rtol"_a, "atol"_a, "maxiter"_a,
      "Solve a float32 CSR system with native ILU(0) left-preconditioned "
      "BiCGSTAB.");

  m.def(
      "csr_bicgstab_exact_cholesky",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, const mlx_sparse::mx::array &b,
         const mlx_sparse::mx::array &x0, const mlx_sparse::mx::array &l_data,
         const mlx_sparse::mx::array &l_indices,
         const mlx_sparse::mx::array &l_indptr,
         const mlx_sparse::mx::array &lt_data,
         const mlx_sparse::mx::array &lt_indices,
         const mlx_sparse::mx::array &lt_indptr, int n_rows, int n_cols,
         float rtol, float atol, int maxiter) {
        return mlx_sparse::csr_bicgstab_exact_cholesky(
            data, indices, indptr, b, x0, l_data, l_indices, l_indptr, lt_data,
            lt_indices, lt_indptr, n_rows, n_cols, rtol, atol, maxiter);
      },
      "data"_a, "indices"_a, "indptr"_a, "b"_a, "x0"_a, "l_data"_a,
      "l_indices"_a, "l_indptr"_a, "lt_data"_a, "lt_indices"_a, "lt_indptr"_a,
      "n_rows"_a, "n_cols"_a, "rtol"_a, "atol"_a, "maxiter"_a,
      "Solve a float32 CSR system with native exact-Cholesky "
      "left-preconditioned BiCGSTAB.");

#if defined(__APPLE__) && MLX_SPARSE_HAS_ACCELERATE_FRAMEWORK
  m.def(
      "csr_bicgstab_exact_accelerate",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, const mlx_sparse::mx::array &b,
         const mlx_sparse::mx::array &x0,
         const mlx_sparse::AccelerateFloatSolve &solver, int n_rows, int n_cols,
         float rtol, float atol, int maxiter) {
        return mlx_sparse::csr_bicgstab_exact_accelerate(
            data, indices, indptr, b, x0, solver, n_rows, n_cols, rtol, atol,
            maxiter);
      },
      "data"_a, "indices"_a, "indptr"_a, "b"_a, "x0"_a, "solver"_a, "n_rows"_a,
      "n_cols"_a, "rtol"_a, "atol"_a, "maxiter"_a,
      "Solve a float32 CSR system with guarded Accelerate exact-factor "
      "left-preconditioned BiCGSTAB.");
#endif

  m.def(
      "diagonal_preconditioner_apply",
      [](const mlx_sparse::mx::array &inv_diag,
         const mlx_sparse::mx::array &rhs) {
        return mlx_sparse::diagonal_preconditioner_apply(inv_diag, rhs);
      },
      "inv_diag"_a, "rhs"_a,
      "Apply a float32 diagonal inverse preconditioner to a vector or matrix "
      "right-hand side.");

  m.def(
      "csr_chebyshev_spectral_bounds",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, int n_rows, int n_cols,
         bool estimate, int estimate_steps) {
        return mlx_sparse::csr_chebyshev_spectral_bounds(
            data, indices, indptr, n_rows, n_cols, estimate, estimate_steps);
      },
      "data"_a, "indices"_a, "indptr"_a, "n_rows"_a, "n_cols"_a, "estimate"_a,
      "estimate_steps"_a,
      "Compute native Gershgorin and optional Lanczos spectral bounds for a "
      "float32 CSR Chebyshev preconditioner.");

  m.def(
      "csr_chebyshev_preconditioner_apply",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, const mlx_sparse::mx::array &rhs,
         int n_rows, int n_cols, int degree, float lambda_min,
         float lambda_max) {
        return mlx_sparse::csr_chebyshev_preconditioner_apply(
            data, indices, indptr, rhs, n_rows, n_cols, degree, lambda_min,
            lambda_max);
      },
      "data"_a, "indices"_a, "indptr"_a, "rhs"_a, "n_rows"_a, "n_cols"_a,
      "degree"_a, "lambda_min"_a, "lambda_max"_a,
      "Apply a native Chebyshev-polynomial inverse preconditioner to a vector "
      "or matrix RHS.");

  m.def(
      "csr_exact_lu_preconditioner_apply",
      [](const mlx_sparse::mx::array &perm, const mlx_sparse::mx::array &l_data,
         const mlx_sparse::mx::array &l_indices,
         const mlx_sparse::mx::array &l_indptr,
         const mlx_sparse::mx::array &u_data,
         const mlx_sparse::mx::array &u_indices,
         const mlx_sparse::mx::array &u_indptr,
         const mlx_sparse::mx::array &rhs, int n_rows, int n_cols) {
        return mlx_sparse::csr_exact_lu_preconditioner_apply(
            perm, l_data, l_indices, l_indptr, u_data, u_indices, u_indptr, rhs,
            n_rows, n_cols);
      },
      "perm"_a, "l_data"_a, "l_indices"_a, "l_indptr"_a, "u_data"_a,
      "u_indices"_a, "u_indptr"_a, "rhs"_a, "n_rows"_a, "n_cols"_a,
      "Apply an exact native LU preconditioner to a vector or matrix RHS.");

  m.def(
      "csr_exact_cholesky_preconditioner_apply",
      [](const mlx_sparse::mx::array &l_data,
         const mlx_sparse::mx::array &l_indices,
         const mlx_sparse::mx::array &l_indptr,
         const mlx_sparse::mx::array &lt_data,
         const mlx_sparse::mx::array &lt_indices,
         const mlx_sparse::mx::array &lt_indptr,
         const mlx_sparse::mx::array &rhs, int n_rows, int n_cols) {
        return mlx_sparse::csr_exact_cholesky_preconditioner_apply(
            l_data, l_indices, l_indptr, lt_data, lt_indices, lt_indptr, rhs,
            n_rows, n_cols);
      },
      "l_data"_a, "l_indices"_a, "l_indptr"_a, "lt_data"_a, "lt_indices"_a,
      "lt_indptr"_a, "rhs"_a, "n_rows"_a, "n_cols"_a,
      "Apply an exact native Cholesky preconditioner to a vector or matrix "
      "RHS.");

  m.def(
      "csr_ilu0",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, int n_rows, int n_cols,
         float shift, bool check) {
        return mlx_sparse::csr_ilu0(data, indices, indptr, n_rows, n_cols,
                                    shift, check);
      },
      "data"_a, "indices"_a, "indptr"_a, "n_rows"_a, "n_cols"_a, "shift"_a,
      "check"_a,
      "Compute a natural-order no-fill ILU(0) factorization for float32 CSR.");

  m.def(
      "csr_ic0",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, int n_rows, int n_cols,
         float shift, bool check) {
        return mlx_sparse::csr_ic0(data, indices, indptr, n_rows, n_cols, shift,
                                   check);
      },
      "data"_a, "indices"_a, "indptr"_a, "n_rows"_a, "n_cols"_a, "shift"_a,
      "check"_a,
      "Compute a natural-order no-fill IC(0) factorization for float32 CSR.");

  m.def(
      "csr_ilu0_preconditioner_apply",
      [](const mlx_sparse::mx::array &l_data,
         const mlx_sparse::mx::array &l_indices,
         const mlx_sparse::mx::array &l_indptr,
         const mlx_sparse::mx::array &u_data,
         const mlx_sparse::mx::array &u_indices,
         const mlx_sparse::mx::array &u_indptr,
         const mlx_sparse::mx::array &rhs, int n_rows, int n_cols) {
        return mlx_sparse::csr_ilu0_preconditioner_apply(
            l_data, l_indices, l_indptr, u_data, u_indices, u_indptr, rhs,
            n_rows, n_cols);
      },
      "l_data"_a, "l_indices"_a, "l_indptr"_a, "u_data"_a, "u_indices"_a,
      "u_indptr"_a, "rhs"_a, "n_rows"_a, "n_cols"_a,
      "Apply a native ILU(0) preconditioner to a vector or matrix RHS.");

  m.def(
      "csr_ic0_preconditioner_apply",
      [](const mlx_sparse::mx::array &l_data,
         const mlx_sparse::mx::array &l_indices,
         const mlx_sparse::mx::array &l_indptr,
         const mlx_sparse::mx::array &lt_data,
         const mlx_sparse::mx::array &lt_indices,
         const mlx_sparse::mx::array &lt_indptr,
         const mlx_sparse::mx::array &rhs, int n_rows, int n_cols) {
        return mlx_sparse::csr_ic0_preconditioner_apply(
            l_data, l_indices, l_indptr, lt_data, lt_indices, lt_indptr, rhs,
            n_rows, n_cols);
      },
      "l_data"_a, "l_indices"_a, "l_indptr"_a, "lt_data"_a, "lt_indices"_a,
      "lt_indptr"_a, "rhs"_a, "n_rows"_a, "n_cols"_a,
      "Apply a native IC(0) preconditioner to a vector or matrix RHS.");

  m.def(
      "csr_lanczos",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, const mlx_sparse::mx::array &v0,
         int n_rows, int n_cols, int k, bool reorthogonalize) {
        return mlx_sparse::csr_lanczos(data, indices, indptr, v0, n_rows,
                                       n_cols, k, reorthogonalize);
      },
      "data"_a, "indices"_a, "indptr"_a, "v0"_a, "n_rows"_a, "n_cols"_a, "k"_a,
      "reorthogonalize"_a, "Run a float32 CSR Lanczos basis construction.");

  m.def(
      "csr_gmres",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, const mlx_sparse::mx::array &b,
         const mlx_sparse::mx::array &x0, int n_rows, int n_cols, float rtol,
         float atol, int restart, int maxiter) {
        return mlx_sparse::csr_gmres(data, indices, indptr, b, x0, n_rows,
                                     n_cols, rtol, atol, restart, maxiter);
      },
      "data"_a, "indices"_a, "indptr"_a, "b"_a, "x0"_a, "n_rows"_a, "n_cols"_a,
      "rtol"_a, "atol"_a, "restart"_a, "maxiter"_a,
      "Solve a float32 CSR system with restarted GMRES.");

  m.def(
      "csr_gmres_jacobi",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, const mlx_sparse::mx::array &b,
         const mlx_sparse::mx::array &x0, const mlx_sparse::mx::array &inv_diag,
         int n_rows, int n_cols, float rtol, float atol, int restart,
         int maxiter) {
        return mlx_sparse::csr_gmres_jacobi(data, indices, indptr, b, x0,
                                            inv_diag, n_rows, n_cols, rtol,
                                            atol, restart, maxiter);
      },
      "data"_a, "indices"_a, "indptr"_a, "b"_a, "x0"_a, "inv_diag"_a,
      "n_rows"_a, "n_cols"_a, "rtol"_a, "atol"_a, "restart"_a, "maxiter"_a,
      "Solve a float32 CSR system with restarted Jacobi-preconditioned "
      "GMRES.");

  m.def(
      "csr_gmres_exact_lu",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, const mlx_sparse::mx::array &b,
         const mlx_sparse::mx::array &x0, const mlx_sparse::mx::array &perm,
         const mlx_sparse::mx::array &l_data,
         const mlx_sparse::mx::array &l_indices,
         const mlx_sparse::mx::array &l_indptr,
         const mlx_sparse::mx::array &u_data,
         const mlx_sparse::mx::array &u_indices,
         const mlx_sparse::mx::array &u_indptr, int n_rows, int n_cols,
         float rtol, float atol, int restart, int maxiter) {
        return mlx_sparse::csr_gmres_exact_lu(
            data, indices, indptr, b, x0, perm, l_data, l_indices, l_indptr,
            u_data, u_indices, u_indptr, n_rows, n_cols, rtol, atol, restart,
            maxiter);
      },
      "data"_a, "indices"_a, "indptr"_a, "b"_a, "x0"_a, "perm"_a, "l_data"_a,
      "l_indices"_a, "l_indptr"_a, "u_data"_a, "u_indices"_a, "u_indptr"_a,
      "n_rows"_a, "n_cols"_a, "rtol"_a, "atol"_a, "restart"_a, "maxiter"_a,
      "Solve a float32 CSR system with restarted native exact-LU "
      "left-preconditioned GMRES.");

  m.def(
      "csr_gmres_ilu0",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, const mlx_sparse::mx::array &b,
         const mlx_sparse::mx::array &x0, const mlx_sparse::mx::array &l_data,
         const mlx_sparse::mx::array &l_indices,
         const mlx_sparse::mx::array &l_indptr,
         const mlx_sparse::mx::array &u_data,
         const mlx_sparse::mx::array &u_indices,
         const mlx_sparse::mx::array &u_indptr, int n_rows, int n_cols,
         float rtol, float atol, int restart, int maxiter) {
        return mlx_sparse::csr_gmres_ilu0(
            data, indices, indptr, b, x0, l_data, l_indices, l_indptr, u_data,
            u_indices, u_indptr, n_rows, n_cols, rtol, atol, restart, maxiter);
      },
      "data"_a, "indices"_a, "indptr"_a, "b"_a, "x0"_a, "l_data"_a,
      "l_indices"_a, "l_indptr"_a, "u_data"_a, "u_indices"_a, "u_indptr"_a,
      "n_rows"_a, "n_cols"_a, "rtol"_a, "atol"_a, "restart"_a, "maxiter"_a,
      "Solve a float32 CSR system with restarted native ILU(0) "
      "left-preconditioned GMRES.");

  m.def(
      "csr_gmres_exact_cholesky",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, const mlx_sparse::mx::array &b,
         const mlx_sparse::mx::array &x0, const mlx_sparse::mx::array &l_data,
         const mlx_sparse::mx::array &l_indices,
         const mlx_sparse::mx::array &l_indptr,
         const mlx_sparse::mx::array &lt_data,
         const mlx_sparse::mx::array &lt_indices,
         const mlx_sparse::mx::array &lt_indptr, int n_rows, int n_cols,
         float rtol, float atol, int restart, int maxiter) {
        return mlx_sparse::csr_gmres_exact_cholesky(
            data, indices, indptr, b, x0, l_data, l_indices, l_indptr, lt_data,
            lt_indices, lt_indptr, n_rows, n_cols, rtol, atol, restart,
            maxiter);
      },
      "data"_a, "indices"_a, "indptr"_a, "b"_a, "x0"_a, "l_data"_a,
      "l_indices"_a, "l_indptr"_a, "lt_data"_a, "lt_indices"_a, "lt_indptr"_a,
      "n_rows"_a, "n_cols"_a, "rtol"_a, "atol"_a, "restart"_a, "maxiter"_a,
      "Solve a float32 CSR system with restarted native exact-Cholesky "
      "left-preconditioned GMRES.");

#if defined(__APPLE__) && MLX_SPARSE_HAS_ACCELERATE_FRAMEWORK
  m.def(
      "csr_gmres_exact_accelerate",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, const mlx_sparse::mx::array &b,
         const mlx_sparse::mx::array &x0,
         const mlx_sparse::AccelerateFloatSolve &solver, int n_rows, int n_cols,
         float rtol, float atol, int restart, int maxiter) {
        return mlx_sparse::csr_gmres_exact_accelerate(
            data, indices, indptr, b, x0, solver, n_rows, n_cols, rtol, atol,
            restart, maxiter);
      },
      "data"_a, "indices"_a, "indptr"_a, "b"_a, "x0"_a, "solver"_a, "n_rows"_a,
      "n_cols"_a, "rtol"_a, "atol"_a, "restart"_a, "maxiter"_a,
      "Solve a float32 CSR system with guarded Accelerate exact-factor "
      "left-preconditioned GMRES.");
#endif

  m.def(
      "csr_minres",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, const mlx_sparse::mx::array &b,
         const mlx_sparse::mx::array &x0, int n_rows, int n_cols, float rtol,
         float atol, int maxiter, float shift) {
        return mlx_sparse::csr_minres(data, indices, indptr, b, x0, n_rows,
                                      n_cols, rtol, atol, maxiter, shift);
      },
      "data"_a, "indices"_a, "indptr"_a, "b"_a, "x0"_a, "n_rows"_a, "n_cols"_a,
      "rtol"_a, "atol"_a, "maxiter"_a, "shift"_a,
      "Solve a float32 Hermitian CSR system with shifted MINRES.");

  m.def(
      "csr_minres_jacobi",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, const mlx_sparse::mx::array &b,
         const mlx_sparse::mx::array &x0, const mlx_sparse::mx::array &inv_diag,
         int n_rows, int n_cols, float rtol, float atol, int maxiter,
         float shift) {
        return mlx_sparse::csr_minres_jacobi(data, indices, indptr, b, x0,
                                             inv_diag, n_rows, n_cols, rtol,
                                             atol, maxiter, shift);
      },
      "data"_a, "indices"_a, "indptr"_a, "b"_a, "x0"_a, "inv_diag"_a,
      "n_rows"_a, "n_cols"_a, "rtol"_a, "atol"_a, "maxiter"_a, "shift"_a,
      "Solve a float32 Hermitian CSR system with shifted "
      "Jacobi-preconditioned MINRES.");

  m.def(
      "csr_arnoldi",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, const mlx_sparse::mx::array &v0,
         int n_rows, int n_cols, int k) {
        return mlx_sparse::csr_arnoldi(data, indices, indptr, v0, n_rows,
                                       n_cols, k);
      },
      "data"_a, "indices"_a, "indptr"_a, "v0"_a, "n_rows"_a, "n_cols"_a, "k"_a,
      "Run a float32 CSR Arnoldi basis construction.");

  m.def(
      "csr_eigsh",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, const mlx_sparse::mx::array &v0,
         int n_rows, int n_cols, int k, int ncv, const std::string &which) {
        return mlx_sparse::csr_eigsh(data, indices, indptr, v0, n_rows, n_cols,
                                     k, ncv, which);
      },
      "data"_a, "indices"_a, "indptr"_a, "v0"_a, "n_rows"_a, "n_cols"_a, "k"_a,
      "ncv"_a, "which"_a,
      "Compute selected Hermitian Ritz pairs from a CSR matrix.");

  m.def(
      "csr_eigs",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, const mlx_sparse::mx::array &v0,
         int n_rows, int n_cols, int k, int ncv, const std::string &which,
         bool compute_vectors) {
        return mlx_sparse::csr_eigs(data, indices, indptr, v0, n_rows, n_cols,
                                    k, ncv, which, compute_vectors);
      },
      "data"_a, "indices"_a, "indptr"_a, "v0"_a, "n_rows"_a, "n_cols"_a, "k"_a,
      "ncv"_a, "which"_a, "compute_vectors"_a = true,
      "Compute selected Arnoldi Ritz pairs from a CSR matrix.");

  m.def(
      "csr_svds",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, const mlx_sparse::mx::array &v0,
         int n_rows, int n_cols, int k, int ncv, const std::string &which,
         bool compute_u, bool compute_v) {
        return mlx_sparse::csr_svds(data, indices, indptr, v0, n_rows, n_cols,
                                    k, ncv, which, compute_u, compute_v);
      },
      "data"_a, "indices"_a, "indptr"_a, "v0"_a, "n_rows"_a, "n_cols"_a, "k"_a,
      "ncv"_a, "which"_a, "compute_u"_a = true, "compute_v"_a = true,
      "Compute selected singular triplets from a CSR matrix.");

  m.def(
      "csr_normal_lanczos",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, const mlx_sparse::mx::array &v0,
         int n_rows, int n_cols, int k) {
        return mlx_sparse::csr_normal_lanczos(data, indices, indptr, v0, n_rows,
                                              n_cols, k);
      },
      "data"_a, "indices"_a, "indptr"_a, "v0"_a, "n_rows"_a, "n_cols"_a, "k"_a,
      "Run Lanczos on the CSR normal operator A.T @ A.");

  m.def(
      "csr_cholesky",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, int n_rows, int n_cols) {
        return mlx_sparse::csr_cholesky(data, indices, indptr, n_rows, n_cols);
      },
      "data"_a, "indices"_a, "indptr"_a, "n_rows"_a, "n_cols"_a,
      "Compute a sparse left-looking Cholesky factor in CSR format.");

  m.def(
      "csr_lu",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, int n_rows, int n_cols) {
        return mlx_sparse::csr_lu(data, indices, indptr, n_rows, n_cols);
      },
      "data"_a, "indices"_a, "indptr"_a, "n_rows"_a, "n_cols"_a,
      "Compute sparse LU factors with partial pivoting in CSR format.");

  m.def(
      "csr_triangular_solve",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, const mlx_sparse::mx::array &b,
         int n_rows, int n_cols, bool lower, bool unit_diagonal) {
        return mlx_sparse::csr_triangular_solve(
            data, indices, indptr, b, n_rows, n_cols, lower, unit_diagonal);
      },
      "data"_a, "indices"_a, "indptr"_a, "b"_a, "n_rows"_a, "n_cols"_a,
      "lower"_a, "unit_diagonal"_a, "Solve a sparse triangular CSR system.");

  m.def(
      "csr_triangular_diagonal_positions",
      [](const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, int n_rows, int n_cols) {
        return mlx_sparse::csr_triangular_diagonal_positions(indices, indptr,
                                                             n_rows, n_cols);
      },
      "indices"_a, "indptr"_a, "n_rows"_a, "n_cols"_a,
      "Precompute diagonal positions for a sparse triangular CSR system.");

  m.def(
      "csr_triangular_level_schedule",
      [](const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, int n_rows, int n_cols,
         bool lower) {
        return mlx_sparse::csr_triangular_level_schedule(indices, indptr,
                                                         n_rows, n_cols, lower);
      },
      "indices"_a, "indptr"_a, "n_rows"_a, "n_cols"_a, "lower"_a,
      "Build a dependency-level schedule for a sparse triangular CSR system.");

  m.def(
      "csr_triangular_solve_analyzed",
      [](const mlx_sparse::mx::array &data,
         const mlx_sparse::mx::array &indices,
         const mlx_sparse::mx::array &indptr, const mlx_sparse::mx::array &b,
         const mlx_sparse::mx::array &diagonal_positions,
         const mlx_sparse::mx::array &level_offsets,
         const mlx_sparse::mx::array &level_rows, int n_rows, int n_cols,
         bool lower, bool unit_diagonal) {
        return mlx_sparse::csr_triangular_solve_analyzed(
            data, indices, indptr, b, diagonal_positions, level_offsets,
            level_rows, n_rows, n_cols, lower, unit_diagonal);
      },
      "data"_a, "indices"_a, "indptr"_a, "b"_a, "diagonal_positions"_a,
      "level_offsets"_a, "level_rows"_a, "n_rows"_a, "n_cols"_a, "lower"_a,
      "unit_diagonal"_a,
      "Solve a sparse triangular CSR system with cached structural analysis.");

  m.def(
      "csr_vdot",
      [](const mlx_sparse::mx::array &lhs_data,
         const mlx_sparse::mx::array &lhs_indices,
         const mlx_sparse::mx::array &lhs_indptr,
         const mlx_sparse::mx::array &rhs_data,
         const mlx_sparse::mx::array &rhs_indices,
         const mlx_sparse::mx::array &rhs_indptr, int n_rows, int n_cols) {
        return mlx_sparse::csr_vdot(lhs_data, lhs_indices, lhs_indptr, rhs_data,
                                    rhs_indices, rhs_indptr, n_rows, n_cols);
      },
      "lhs_data"_a, "lhs_indices"_a, "lhs_indptr"_a, "rhs_data"_a,
      "rhs_indices"_a, "rhs_indptr"_a, "n_rows"_a, "n_cols"_a,
      "Compute the sparse Frobenius inner product of two CSR arrays.");

  m.def(
      "csr_dot",
      [](const mlx_sparse::mx::array &lhs_data,
         const mlx_sparse::mx::array &lhs_indices,
         const mlx_sparse::mx::array &lhs_indptr,
         const mlx_sparse::mx::array &rhs_data,
         const mlx_sparse::mx::array &rhs_indices,
         const mlx_sparse::mx::array &rhs_indptr, int n_rows, int n_cols) {
        return mlx_sparse::csr_dot(lhs_data, lhs_indices, lhs_indptr, rhs_data,
                                   rhs_indices, rhs_indptr, n_rows, n_cols);
      },
      "lhs_data"_a, "lhs_indices"_a, "lhs_indptr"_a, "rhs_data"_a,
      "rhs_indices"_a, "rhs_indptr"_a, "n_rows"_a, "n_cols"_a,
      "Compute the sparse Frobenius dot product of two CSR arrays.");

  m.def(
      "csr_permute_vector",
      [](const mlx_sparse::mx::array &x, const mlx_sparse::mx::array &perm) {
        return mlx_sparse::csr_permute_vector(x, perm);
      },
      "x"_a, "perm"_a, "Apply an int32 permutation to a float32 vector.");
}

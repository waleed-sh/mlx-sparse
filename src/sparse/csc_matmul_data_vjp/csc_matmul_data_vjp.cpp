// Copyright (c) 2026 The mlx-sparse contributors - All rights reserved.
//
// Licensed under the Apache License, Version 2.0 (the "License");

#include "sparse/csc_matmul_data_vjp/csc_matmul_data_vjp.h"

#include <stdexcept>
#include <vector>

#include "common/common.h"
#include "common/cpu_parallel.h"
#include "mlx/allocator.h"
#include "mlx/backend/cpu/encoder.h"
#include "mlx/ops.h"
#include "mlx/primitives.h"

#ifdef _METAL_
#include "mlx/backend/metal/device.h"
#endif

namespace mlx_sparse {

namespace {

class CSCMatMulDataVJP : public mx::Primitive {
public:
  CSCMatMulDataVJP(mx::Stream stream, int n_rows, int n_cols, int rhs_cols)
      : Primitive(stream), n_rows_(n_rows), n_cols_(n_cols),
        rhs_cols_(rhs_cols) {}

  void eval_cpu(const std::vector<mx::array> &inputs,
                std::vector<mx::array> &outputs) override;
  void eval_gpu(const std::vector<mx::array> &inputs,
                std::vector<mx::array> &outputs) override;

  const char *name() const override { return "CSCMatMulDataVJP"; }

  bool is_equivalent(const mx::Primitive &other) const override {
    const auto &rhs = static_cast<const CSCMatMulDataVJP &>(other);
    return n_rows_ == rhs.n_rows_ && n_cols_ == rhs.n_cols_ &&
           rhs_cols_ == rhs.rhs_cols_;
  }

private:
  int n_rows_;
  int n_cols_;
  int rhs_cols_;
};

template <typename T, typename I>
void csc_matmul_data_vjp_cpu_impl(const mx::array &indices,
                                  const mx::array &indptr, const mx::array &rhs,
                                  const mx::array &cotangent, mx::array &out,
                                  int n_cols, int rhs_cols, mx::Stream stream) {
  out.set_data(mx::allocator::malloc(out.nbytes()));

  auto &encoder = mx::cpu::get_command_encoder(stream);
  encoder.set_input_array(indices);
  encoder.set_input_array(indptr);
  encoder.set_input_array(rhs);
  encoder.set_input_array(cotangent);
  encoder.set_output_array(out);

  encoder.dispatch([indices = mx::array::unsafe_weak_copy(indices),
                    indptr = mx::array::unsafe_weak_copy(indptr),
                    rhs = mx::array::unsafe_weak_copy(rhs),
                    cotangent = mx::array::unsafe_weak_copy(cotangent),
                    out = mx::array::unsafe_weak_copy(out), n_cols,
                    rhs_cols]() mutable {
    // The stored index selects a row of the cotangent, so that operand's own
    // leading dimension is the bound.
    const int n_rows = cotangent.shape(0);
    const auto *indices_ptr = indices.data<I>();
    const auto *indptr_ptr = indptr.data<I>();
    const auto *rhs_ptr = rhs.data<T>();
    const auto *cotangent_ptr = cotangent.data<T>();
    auto *out_ptr = out.data<T>();
    std::fill(out_ptr + indptr_ptr[n_cols], out_ptr + out.size(), T(0));

    auto compute_cols = [&](CpuRange range) {
      for (int col = range.begin; col < range.end; ++col) {
        const auto rhs_offset = static_cast<size_t>(col) * rhs_cols;
        for (I p = indptr_ptr[col]; p < indptr_ptr[col + 1]; ++p) {
          // The forward pass drops this entry, so the output does not
          // depend on its value and the gradient is zero. Written
          // rather than skipped: out has one slot per stored entry.
          if (!sparse_index_in_range(indices_ptr[p], n_rows)) {
            out_ptr[p] = T(0);
            continue;
          }
          const auto cot_offset =
              static_cast<size_t>(indices_ptr[p]) * rhs_cols;
          auto acc = Accumulator<T>::zero();
          for (int k = 0; k < rhs_cols; ++k) {
            acc += multiply_accumulate<T>(cotangent_ptr[cot_offset + k],
                                          rhs_ptr[rhs_offset + k]);
          }
          out_ptr[p] = Accumulator<T>::cast(acc);
        }
      }
    };

    const int workers = configured_cpu_worker_count();
    if (workers <= 1 || n_cols <= 0) {
      compute_cols({0, n_cols});
      return;
    }
    const auto ranges =
        cpu_ranges_for_compressed_segments(indptr_ptr, n_cols, workers);
    if (ranges.size() <= 1) {
      compute_cols({0, n_cols});
      return;
    }
    parallel_for_cpu_ranges(ranges, compute_cols);
  });
}

} // namespace

void CSCMatMulDataVJP::eval_cpu(const std::vector<mx::array> &inputs,
                                std::vector<mx::array> &outputs) {
  auto &indices = inputs[0];
  auto &indptr = inputs[1];
  auto &rhs = inputs[2];
  auto &cotangent = inputs[3];
  auto &out = outputs[0];

  if (indices.dtype() != mx::int32 && indices.dtype() != mx::int64) {
    throw std::runtime_error(
        "csc_matmul_data_vjp requires int32 or int64 indices.");
  }

#define DISPATCH_CSC_MATMUL_DATA_VJP_VALUE(DTYPE, TYPE)                        \
  if (rhs.dtype() == DTYPE) {                                                  \
    if (indices.dtype() == mx::int32) {                                        \
      csc_matmul_data_vjp_cpu_impl<TYPE, int32_t>(                             \
          indices, indptr, rhs, cotangent, out, n_cols_, rhs_cols_, stream()); \
    } else {                                                                   \
      csc_matmul_data_vjp_cpu_impl<TYPE, int64_t>(                             \
          indices, indptr, rhs, cotangent, out, n_cols_, rhs_cols_, stream()); \
    }                                                                          \
    return;                                                                    \
  }

  DISPATCH_CSC_MATMUL_DATA_VJP_VALUE(mx::float32, float)
  DISPATCH_CSC_MATMUL_DATA_VJP_VALUE(mx::float16, mx::float16_t)
  DISPATCH_CSC_MATMUL_DATA_VJP_VALUE(mx::bfloat16, mx::bfloat16_t)
  DISPATCH_CSC_MATMUL_DATA_VJP_VALUE(mx::complex64, mx::complex64_t)
#undef DISPATCH_CSC_MATMUL_DATA_VJP_VALUE

  throw std::runtime_error("csc_matmul_data_vjp unsupported value dtype.");
}

#ifdef _METAL_
void CSCMatMulDataVJP::eval_gpu(const std::vector<mx::array> &inputs,
                                std::vector<mx::array> &outputs) {
  auto &indices = inputs[0];
  auto &indptr = inputs[1];
  auto &rhs = inputs[2];
  auto &cotangent = inputs[3];
  auto &out = outputs[0];

  out.set_data(mx::allocator::malloc(out.nbytes()));

  auto &s = stream();
  auto &device = mx::metal::device(s.device);
  auto *lib = device.get_library("mlx_sparse", current_binary_dir());
  auto kernel_name =
      sparse_kernel_name("csc_matmul_data_vjp", rhs.dtype(), indices.dtype());
  auto *kernel = device.get_kernel(kernel_name, lib);

  auto &encoder = mx::metal::get_command_encoder(s);
  encoder.set_compute_pipeline_state(kernel);
  encoder.set_input_array(indices, 0);
  encoder.set_input_array(indptr, 1);
  encoder.set_input_array(rhs, 2);
  encoder.set_input_array(cotangent, 3);
  encoder.set_output_array(out, 4);
  encoder.set_bytes(n_cols_, 5);
  encoder.set_bytes(rhs_cols_, 6);
  encoder.set_bytes(n_rows_, 7);
  encoder.set_bytes(static_cast<int>(out.size()), 8);
  auto threads = std::max<size_t>(n_cols_, 1);
  auto group = std::min(threads, kernel->maxTotalThreadsPerThreadgroup());
  encoder.dispatch_threads(MTL::Size(threads, 1, 1), MTL::Size(group, 1, 1));
}
#else
void CSCMatMulDataVJP::eval_gpu(const std::vector<mx::array> &,
                                std::vector<mx::array> &) {
  throw std::runtime_error(
      "csc_matmul_data_vjp has no GPU implementation in this build.");
}
#endif

mx::array csc_matmul_data_vjp(const mx::array &indices, const mx::array &indptr,
                              const mx::array &rhs, const mx::array &cotangent,
                              int n_rows, int n_cols, mx::StreamOrDevice s) {
  if (n_rows < 0 || n_cols < 0) {
    throw std::invalid_argument(
        "csc_matmul_data_vjp shape dimensions must be non-negative.");
  }
  require_rank(indices, 1, "csc_matmul_data_vjp indices");
  require_rank(indptr, 1, "csc_matmul_data_vjp indptr");
  require_rank(rhs, 2, "csc_matmul_data_vjp rhs");
  require_rank(cotangent, 2, "csc_matmul_data_vjp cotangent");
  require_same_index_dtype(indices, indptr, "csc_matmul_data_vjp indices",
                           "csc_matmul_data_vjp indptr");
  require_same_value_dtype(rhs, cotangent, "csc_matmul_data_vjp rhs",
                           "csc_matmul_data_vjp cotangent");
  require_size(indptr, n_cols + 1, "csc_matmul_data_vjp indptr");
  if (rhs.shape(0) != n_cols || cotangent.shape(0) != n_rows) {
    throw std::invalid_argument(
        "csc_matmul_data_vjp sparse dimensions do not match RHS/cotangent.");
  }
  if (rhs.shape(1) != cotangent.shape(1)) {
    throw std::invalid_argument(
        "csc_matmul_data_vjp rhs and cotangent must have the same columns.");
  }

  auto stream = mx::to_stream(s);
  auto indices_contig = mx::contiguous(indices, false, stream);
  auto indptr_contig = mx::contiguous(indptr, false, stream);
  auto rhs_contig = mx::contiguous(rhs, false, stream);
  auto cotangent_contig = mx::contiguous(cotangent, false, stream);
  const int rhs_cols = rhs.shape(1);

  return mx::array(
      mx::Shape{static_cast<int>(indices.size())}, rhs.dtype(),
      std::make_shared<CSCMatMulDataVJP>(stream, n_rows, n_cols, rhs_cols),
      {indices_contig, indptr_contig, rhs_contig, cotangent_contig});
}

} // namespace mlx_sparse

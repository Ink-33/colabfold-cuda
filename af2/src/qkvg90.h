// Plain, already-normalized MSA Q/K/V/gate projection on Hopper (sm_90a).
#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstddef>

#ifndef LF_AF2_QKVG90
#define LF_AF2_QKVG90 1
#endif

namespace qkvg90 {
// Also checks the compiled kernel and its opt-in SMEM limit. A cold capability
// cache during graph capture returns false, without changing CUDA state.
bool available(size_t rows, int in, int out, bool fp8, cudaStream_t stream);

// One-time, bit-preserving [256 K][1024 N] -> [1024 N][256 K] FP16 transpose.
// The caller owns/cache-invalidates the destination through wpool/FORGET_HOOKS.
void prepareWeight(const half* w, half* wk, cudaStream_t stream);

// X is row-major [rows,256], wk is K-contiguous [1024,256]. For FP8 both
// operands are the existing E4M3 bytes and alpha = f8m::W::inv / XN_SCALE;
// otherwise both are FP16 and alpha = 1. Bias is biasFor(...,true)'s FP16
// epilogue operand. Y is always row-major [rows,1024] FP16, beta = 0.
// False means no projection was launched: use the original cuBLASLt path.
bool run(const void* x, const void* wk, const half* bias, half* y,
         size_t rows, int in, int out, bool fp8, float alpha, cudaStream_t stream);
}  // namespace qkvg90

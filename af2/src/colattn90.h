// colattn90.h - Hopper (sm_90a) zero-bias resident-KV MSA column attention for AlphaFold 2 (LF_AF2_COLATTN90).
#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstddef>

#ifndef LF_AF2_COLATTN90
#define LF_AF2_COLATTN90 1
#endif

namespace colattn90 {
// D = 32, unmasked, bias-free strided gated self-attention (AF2 MSA column attention) for n in [64, 512].
// Returns true if launched, false to fall back to fl90::runStrided.
bool run(const half* qkvg, void* out, int n, int heads, size_t rows, float scale,
         size_t outRowStride, size_t outPosStride, size_t inRowStride, size_t inPosStride,
         bool bf16Out, cudaStream_t stream, bool usePdl);
}  // namespace colattn90

#pragma once
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstddef>

namespace glu90 {
void launchPackFusedR3F16(const half* W1, half* outW1, const half* W2, half* outW2,
                          int C, int I, cudaStream_t stream);
void launchFusedWide16R3TU(int C, const CUtensorMap& tm_w1, const CUtensorMap& tm_w2,
                           const __nv_bfloat16* x, __nv_bfloat16* dst,
                           const float* gamma, const float* beta,
                           float hsc, float inv2, long long rows, int nt,
                           cudaStream_t stream);
}  // namespace glu90

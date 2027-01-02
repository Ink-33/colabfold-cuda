// be2fusedout89.h - sm_89 / sm_120a fused post-attention atom-stream mma.m16n8k16 kernels.
// Default-OFF; enable with --define=LF_BE2_FUSED_OUT_SM89=1 (cp.async default)
// and optional --define=LF_BE2_FUSED_OUT_SM89_LDGB=1 (zero cp.async LDG_B + 4x4 warp transpose).
#pragma once

#ifndef LF_BE2_FUSED_OUT_SM89
#define LF_BE2_FUSED_OUT_SM89 0
#endif
#ifndef LF_BE2_FUSED_OUT_SM89_LDGB
#define LF_BE2_FUSED_OUT_SM89_LDGB 0
#endif

#if LF_BE2_FUSED_OUT_SM89 != 0 && LF_BE2_FUSED_OUT_SM89 != 1
#error "LF_BE2_FUSED_OUT_SM89 must be 0 or 1"
#endif

#if LF_BE2_FUSED_OUT_SM89
#if LF_BE2_FUSED_OUT_SM89_LDGB != 0 && LF_BE2_FUSED_OUT_SM89_LDGB != 1
#error "LF_BE2_FUSED_OUT_SM89_LDGB must be 0 or 1"
#endif

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include "be2fusedout89_policy.h"

namespace be2_fused_out89 {

bool canDispatchPost(size_t rows, int D, int I, int Co, size_t minRows = MIN_ROWS);
bool ready(bool capturing = false);

// Post-attention 4-op fused sm_89 / sm_120a mma.m16n8k16 kernel (D == 128 atom stream):
//   1) h     = hhIn @ wO^T                               (FP16 x FP16 -> FP32)
//   2) x    += cond[map(r), 2D..3D) * h                  (FP32 in-place residual update)
//   3) hhMid = adaLN(x, cond[3D..4D), cond[4D..5D))      (FP32 LN -> FP16 in SMEM)
//   4) g     = fastSiluF(hhMid @ w1^T) * ((hhMid @ w2^T) / 64.f)  (in SMEM)
//   5) t     = 64.f * (g @ w3^T)
//   If tOut != nullptr: writes tOut = t.
//   If tOut == nullptr: updates x += cond[map(r), 5D..6D) * t in place.
bool launchPostMega(const half* hhIn, const half* wO, float* x, const float* cond, const int* map,
                    const half* w12, const half* w3, float* tOut,
                    size_t rows, int D, int I, int Co,
                    const int* stepIdxBatch, int stepLayer, size_t condStride,
                    bool capturing, cudaStream_t stream, size_t minRows = MIN_ROWS);

}  // namespace be2_fused_out89
#endif

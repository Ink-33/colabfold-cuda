// fg2rl2.h - GeForce Blackwell (sm_120 / sm_121) L2-tiled 32-wide FP16-accum grid attention (flashGrid2R A16).
// Separate translation unit (fg2rl2_tu.cu) so af3.cu's unit is untouched and --define=LF_FG2R_L2_SM12=0 restores
// feba8afa SASS 100% bit-exact. Uses standard sm_80+ mma.sync.f16.f16 + cp.async + ldmatrix (no sm_120a PTX
// required). Launched on sm_120 alone: on a GB10 only mode 2 was timed, and it gained nothing.
//
// Scope control:
//   -DLF_FG2R_L2_SM12=0 : compiled out (100% pure-SASS bit-exact to feba8afa)
//   -DLF_FG2R_L2_SM12=1 : 128x2 BK=32 swizzled Bias, 2 CTAs/SM (32 KB SMEM, 8wx2=16w/SM, 0 spills, -23.6% @ L=1400 / -17.6% @ L=400)
//   -DLF_FG2R_L2_SM12=2 : 192x2 BK=48, 1 CTA/SM (66 KB SMEM, 12w, 0 spills, -13.1% @ L=1400 / -2.9% @ L=400, 0-ulp SHA-256 bit-exact!)
#pragma once
#ifndef LF_FG2R_L2_SM12
#define LF_FG2R_L2_SM12 1
#endif
// (Ada, 512 tokens and up: on with LF_FA2_A16_SM89)
#ifndef LF_FG2R_L2_SM89
#define LF_FG2R_L2_SM89 1
#endif
#if LF_FG2R_L2_SM12 || LF_FG2R_L2_SM89
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

namespace fg2rl2 {
constexpr int WARPS = (LF_FG2R_L2_SM12 == 2) ? 6 : 4;
constexpr int MT = 2;
constexpr int BK = (LF_FG2R_L2_SM12 == 2) ? 48 : 32;
constexpr int RR = 2;
constexpr int MINB = (LF_FG2R_L2_SM12 == 2) ? 1 : 2;                 // mode 1: 2 CTAs/SM (32 KB x 2 = 64 KB, 16w/SM)
constexpr bool SWZ_BIAS = (LF_FG2R_L2_SM12 != 2);
constexpr int BQ = 16 * MT * WARPS;                                  // 128 (mode 1) or 192 (mode 2) queries/CTA
constexpr int LDB = SWZ_BIAS ? BK : (BK + 8);
constexpr size_t STAGE = (size_t)RR * 2 * BK * 32 * 2 + (size_t)BQ * LDB * 2;
constexpr size_t SMEM = 2 * STAGE;                                   // 32,768 B (mode 1) or 67,584 B (mode 2)

// Returns true iff native device code is present (ptxVersion == 89 on sm_89, >= 120 on sm_12x) and dynamic SMEM is configured
// for all 3 instantiations (<half, false>, <half, true>, <__nv_bfloat16, false>). Called once outside capture.
bool ready(int cc);

void launchHalf(bool nogate, const half* qkvg, const half* bias, int biasStride, half* out,
                int n, int heads, float scale, const float* qBias, size_t rows,
                size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                int sw, cudaStream_t stream);

void launchBf16(const half* qkvg, const half* bias, int biasStride, __nv_bfloat16* out,
                int n, int heads, float scale, const float* qBias, size_t rows,
                size_t rowStride, size_t posStride, size_t outRowStride, size_t outPosStride,
                int sw, cudaStream_t stream);
}  // namespace fg2rl2
#endif

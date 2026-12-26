// f8l2.h - GeForce/Spark Blackwell (sm_120 / sm_121) L2-tiled 2-CTA/SM FP8 pair attention (flash8, default mode).
// Separate translation unit (f8l2_tu.cu) so af3.cu's unit is untouched and --define=LF_FLASH8_L2_SM12=0 restores
// feba8afa SASS 100% bit-exact. Uses standard sm_89+ mma.sync.e4m3.f32 + cp.async + ldmatrix (no sm_120a PTX
// required). Launched on sm_120 alone (sm_121 not timed).
//
// Geometry: BQ=128 (WARPS=4, MT=2), RR=2, BK=64 with 0-conflict XOR-swizzled bias (48 KB SMEM, 2 CTAs/SM = 16w/SM,
// 128r/0 spills). Cuts L2 traffic 92.7% -> 58.3% and delivers -5.1% (~-325 ms @ L=1400) 0-ulp SHA-256 bit-exact!
// Gated to n >= 768 (and even q64=(n+63)/64 below n=1536) to avoid BQ=128 odd half-tile padding overhead.
//
// Scope control:
//   -DLF_FLASH8_L2_SM12=0 : compiled out (100% pure-SASS bit-exact to feba8afa)
//   -DLF_FLASH8_L2_SM12=1 : active on sm_120 / sm_121 for n >= 768 (even q64 below 1536; gated & go12 ungated, SPEC on & off)
#pragma once
#ifndef LF_FLASH8_L2_SM12
#define LF_FLASH8_L2_SM12 1
#endif
#if LF_FLASH8_L2_SM12
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

namespace f8l2 {
constexpr int WARPS = 4, BK = 64, MT = 2, RR = 2, MINB = 2;
constexpr int BQ = 16 * MT * WARPS;                                  // 128 queries/CTA
constexpr size_t STAGE = (size_t)RR * (BK * 32 + 32 * BK) + (size_t)BQ * BK * 2;
constexpr size_t SMEM = 2 * STAGE;                                   // 49,152 B = 48 KB (2 CTAs/SM <= 101,376 B)

// Verifies native sm_120/sm_121 SASS (ptxVersion >= 120) and raises dynamic SMEM for all 4 instantiations
// (<SPEC=false/true> x <NOGATE=false/true>) on the calling thread's device. Called once per thread outside capture.
bool ready();

void launch(bool spec, bool nogate,
            const half* qkvg, const uint8_t* K8, const uint8_t* Vt8, const half* bias, int biasStride,
            half* out, int n, int NK, int heads, size_t rows, float scale, const float* qBias,
            int sw, cudaStream_t stream);
}  // namespace f8l2
#endif

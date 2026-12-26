// mx8trans12.h - GeForce/Spark Blackwell (sm_120a / sm_121a) MXFP8 (kind::mxf8f6f4, e4m3 + ue8m0/32, native f32 accum) fused SwiGLU
// pair transition (C=128, I%32==0): separate translation unit (mx8trans12_tu.cu) so af3.cu's unit is untouched and
// --define=LF_MXFP8_TRANS_SM12=0 restores r3-base SASS 100% bit-exact.
//
// Scope control:
//   -DLF_MXFP8_TRANS_SM12=0 : compiled out (the default until FoldBench has passed it). Needs --archs=120a (RTX 50) or
//                             --archs=121a (DGX Spark GB10, CUDA 12.9+); plain sm_120/sm_121 safely probes off
//   -DLF_MXFP8_TRANS_SM12=1 : active in BOTH `default` (--fp8) AND `--fp8 --approx` on sm_120a / sm_121a
//   -DLF_MXFP8_TRANS_SM12=2 : active ONLY in `--fp8 --approx` (keeps `default` bit-exact)
#pragma once
#ifndef LF_MXFP8_TRANS_SM12
#define LF_MXFP8_TRANS_SM12 0
#endif
#if LF_MXFP8_TRANS_SM12
#include <cstdint>
#include <cstddef>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

namespace mx8tr12 {
constexpr int C = 128, NC = 32;
constexpr int STG = 12672;          // one NC=32 chunk image: W1a(4096) + W1b(4096) + W2(4096) + s1a/s1b/s2(384)
constexpr size_t SMEM = 38016;      // NST=3 stages overlaid with 16,896 B LN & 16,384 B epilogue (<= 50,176 B -> 2 CTAs/SM!)

// Returns true iff this binary carries sm_120a or sm_121a SASS for mx8Trans12K (verified via runtime probe launch-bound == 32),
// AND raises dynamic SMEM for both P16 and float instantiations. Called once eagerly (never during capture).
bool ready();

// Packs W1 f16 [C][2*I] (a's cols then b's) and W2 f16 [I][C] into (I/NC) * STG bytes of pre-swizzled, pre-permuted
// MXFP8 chunk images (e4m3 + per-32 UE8M0 scales). Executed once per weight.
void packWeights(const half* W1, const half* W2, uint8_t* img, int I, cudaStream_t stream);

// Launches mx8Trans12K<PT>: x += SwiGLU(LN(x) W1) W2 (rows, C=128, I%32==0). Traps any non-finite LN/SwiGLU/acc to *ovf.
void launch(bool pairBf16, float* x, const float* lnScale, const float* lnOffset, const uint8_t* wimg,
            size_t rows, int I, unsigned* pvOvf, cudaStream_t stream);
}  // namespace mx8tr12
#endif

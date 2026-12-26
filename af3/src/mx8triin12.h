// mx8triin12.h - GeForce/Spark Blackwell (sm_120a / sm_121a) MXFP8 (kind::mxf8f6f4, e4m3 + ue8m0/32, native f32 accum)
// L2-chunked 2-pass wide Triangle Input (C in {256, 320, 384, 448, 512}, T2=half): separate translation unit (mx8triin12_tu.cu)
// so af3.cu's unit is untouched and --define=LF_MXFP8_TRIIN_SM12=0 restores base SASS 100% bit-exact.
//
// Scope control:
//   -DLF_MXFP8_TRIIN_SM12=0 : compiled out (pure-SASS SHA-256 bit-exact opt-out)
//   -DLF_MXFP8_TRIIN_SM12=1 : active on sm_120a / sm_121a in `default` and `--fp8 --approx` (fp8Tensor()) for wide C >= 256;
//                             leaves C=128, --no-fp8*, --f32, and non-sm_120a/121a cards 100% untouched.
#pragma once
#ifndef LF_MXFP8_TRIIN_SM12
#define LF_MXFP8_TRIIN_SM12 1      // (FoldBench, RTX PRO 6000, five wide models, seeds 42 and 43: share acceptable +0.29 [-0.78, +1.30] points)
#endif
#if LF_MXFP8_TRIIN_SM12
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

namespace mx8ti12 {
constexpr uint32_t A_BYTES = 128u * 64u;
constexpr uint32_t B_BYTES = 128u * 64u;
constexpr uint32_t STG_BYTES = A_BYTES + B_BYTES;
constexpr size_t SMEM = 512u + (size_t)3 * STG_BYTES + 6 * 8;   // 49,712 B <= 50,176 B -> 2 CTAs/SM
constexpr size_t CHUNK_X8_BYTES = 16ull << 20;                  // 16 MB L2-hot X8 chunk (<= 16% of RTX 5090 L2)

// Returns true iff this binary carries sm_120a or sm_121a SASS (verified via runtime probe launch-bound == 32),
// resolves cuTensorMapEncodeTiled, and raises dynamic SMEM for all wide mx8TriInGemm2PK instantiations.
bool ready();

// Encodes a 2D SWIZZLE_64B TMA descriptor for packed weight tensor w8 [ntot*128, C].
bool encodeWeightMap(CUtensorMap* out, const uint8_t* w8, int C);

// Packs Wp[C, 2C], Wgate[C, 2C], Wgl[C, C] -> MXFP8 w8[ntot*128, C] + sfW[ntot, C/64, 128] uint16.
// Zero padding on C=320 and C=448. Elementwise !isfinite check traps into *ovf.
void packWeights(const half* Wp, const half* Wgate, const half* Wgl,
                 uint8_t* w8, uint16_t* sfW, int C, unsigned* ovf, cudaStream_t stream);

// Launches L2-chunked 2-pass MXFP8 wide triIn:
//   1) lnQuantPlaneMx8K<C, TR, PT>: LayerNorm(pair) + KITE pre-fmaxf !isfinite + per-32 UE8M0 MXFP8 quant -> x8 + sfX
//   2) mx8TriInGemm2PK<C, TR>: 2D-TMA SWIZZLE_64B 128x128x64 2-CTA/SM QMMA.SF -> gated e4m3 a8, b8 + half t2
bool launch(bool pairBf16, bool tr, int C,
            const float* pair, const float* mask, const float* lnScale, const float* lnOffset,
            const CUtensorMap* tmW, const uint16_t* sfW,
            uint8_t* x8, uint16_t* sfX, int rChunk,
            __nv_fp8_e4m3* a8, __nv_fp8_e4m3* b8, half* t2,
            int n, int np, size_t cs, int liveAb, unsigned* ovf, cudaStream_t stream);
}  // namespace mx8ti12
#endif

// triinh16.h - GeForce/Spark Blackwell (sm_120 / sm_121) Cauchy-Schwarz prescaled HMMA.F16 triangle input (C=128).
// Separate translation unit (triinh16_tu.cu) so af3.cu's unit is untouched and --define=LF_TRIIN_H16_SM12=0 restores
// feba8afa SASS 100% bit-exact. Uses standard sm_80+ mma.sync.f16.f16 + cp.async + ldmatrix (no sm_120a PTX required;
// works natively on both RTX 5090 sm_120 and DGX Spark GB10 sm_121).
//
// Scope control:
//   -DLF_TRIIN_H16_SM12=0 (default until its FoldBench test): compiled out (100% pure-SASS bit-exact to feba8afa)
//   -DLF_TRIIN_H16_SM12=1 : active in --no-fp8 --approx on sm_120 / sm_121 (all lengths stacked with #270
//                           LF_TRICONTRACT_H16_SM12=1 OSC FP16 a/b: -216.8 ms @ L=1400, -26.5 ms @ L=400; standalone
//                           BF16 a/b gated to n <= 640: -13.8 ms @ L=400, 0-ulp bit-exact @ L=1400).
//                           Non-approx --no-fp8, default, and --fp8 --approx are 100% untouched.
#pragma once
#ifndef LF_TRIIN_H16_SM12
#define LF_TRIIN_H16_SM12 0
#endif
#if LF_TRIIN_H16_SM12
#include <cstddef>
#include <cstdint>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

namespace triinh16 {
constexpr int C = 128, NC = 16, CH = 8, WARPS = 8, R = 16 * WARPS;   // 128 rows/CTA, 2 CTAs/SM
constexpr size_t SMEM = 34816;                                       // max(128*136*2, 2*2*128*16*2 + 2*8*136*2)
constexpr size_t WT_ELEMS = (size_t)5 * C * C;                       // 5 C^2 prescaled tiled halves
constexpr size_t SC_ELEMS = (size_t)5 * C;                           // 5 C f32 unscale factors (with optional th16 OSC folded)

// Verifies native sm_120/sm_121 SASS (ptxVersion >= 120) and raises dynamic SMEM for all 4 instantiations
// (<half/bf16> x <P16/float>) on the calling thread's device. Called once per thread outside graph capture.
bool ready();

// Packs and Cauchy-Schwarz prescales (Wp, Wgate, Wg) once per weight set. If th16Sc != nullptr, folds th16's
// per-channel OSC scale into colUnsc[0..2C) so the kernel writes scaled f16 a/b directly with 0 extra ops.
void packWeights(const half* Wp, const half* Wgate, const half* Wg,
                 const float* lnS, const float* lnO, const float* th16Sc,
                 half* wtSc, float* colUnsc, cudaStream_t stream);

// Stacked with LF_TRICONTRACT_H16_SM12=1: writes scaled f16 (a, b) + f16 t2.
void launchHalf(bool pair16, const float* pair, const float* mask,
                const float* lnS, const float* lnO, const half* wtSc, const float* colUnsc,
                half* a, half* b, half* t2, int n, int np, size_t cs, int ab1,
                unsigned* ovf, cudaStream_t stream);

// Standalone (LF_TRICONTRACT_H16_SM12=0 or fallback): writes unscaled bf16 (a, b) + f16 t2.
void launchBf16(bool pair16, const float* pair, const float* mask,
                const float* lnS, const float* lnO, const half* wtSc, const float* colUnsc,
                __nv_bfloat16* a, __nv_bfloat16* b, half* t2, int n, int np, size_t cs, int ab1,
                unsigned* ovf, cudaStream_t stream);
}  // namespace triinh16
#endif

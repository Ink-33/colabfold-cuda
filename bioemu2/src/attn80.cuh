// BioEmu-2 exact 16-bit sm_80 (Ampere) denoiser attention kernels:
//   - tokenAttention48Sm80K: 2-stage cp.async pipelined HD=48 attention (BQ=64, BK=32,
//     XOR-swizzled FP32 bias SMEM, RR=2 sample sharing for S >= 2 && T > 96, RR=1 otherwise).
//   - windowAttentionSm80K:  sm_80 FP32 bias SMEM + RR-sample sharing (RR=4 / RR=2 / RR=1)
//     for HD=32, WQ=32, WK=128 sliding-window atom attention.
//
// LF_BE2_ATTN_SM80: 2 (the default) takes them on sm_80 and sm_86, 1 on every Ampere card (sm_87 too, not timed), 0 nowhere.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#ifndef LF_BE2_ATTN_SM80
#define LF_BE2_ATTN_SM80 2
#endif
#if LF_BE2_ATTN_SM80 < 0 || LF_BE2_ATTN_SM80 > 2
#error "LF_BE2_ATTN_SM80 must be 0, 1 or 2"
#endif

// Measured on RTX 4090 and L40S. An explicit 1 still includes sm_120.
#ifndef LF_BE2_ATTN_MMA89
#define LF_BE2_ATTN_MMA89 1
#define LF_BE2_ATTN_MMA89_AUTO 1
#else
#define LF_BE2_ATTN_MMA89_AUTO 0
#endif
#if LF_BE2_ATTN_MMA89 != 0 && LF_BE2_ATTN_MMA89 != 1
#error "LF_BE2_ATTN_MMA89 must be 0 or 1"
#endif

// Optional forced RR selectors for microbenchmarking (0 = automatic heuristic).
#ifndef LF_BE2_ATTN_FORCE_TOK_RR
#define LF_BE2_ATTN_FORCE_TOK_RR 0
#endif
#if LF_BE2_ATTN_FORCE_TOK_RR != 0 && LF_BE2_ATTN_FORCE_TOK_RR != 1 && LF_BE2_ATTN_FORCE_TOK_RR != 2
#error "LF_BE2_ATTN_FORCE_TOK_RR must be 0, 1 or 2"
#endif

#ifndef LF_BE2_ATTN_FORCE_WIN_RR
#define LF_BE2_ATTN_FORCE_WIN_RR 0
#endif
#if LF_BE2_ATTN_FORCE_WIN_RR != 0 && LF_BE2_ATTN_FORCE_WIN_RR != 1 && LF_BE2_ATTN_FORCE_WIN_RR != 2 && LF_BE2_ATTN_FORCE_WIN_RR != 4
#error "LF_BE2_ATTN_FORCE_WIN_RR must be 0, 1, 2 or 4"
#endif

#if LF_BE2_ATTN_SM80
namespace be2_attn80 {

inline constexpr bool acceptsDevice(int cc) {
  return cc == 80 || cc == 86 || (LF_BE2_ATTN_SM80 == 1 && cc > 80 && cc < 89) ||
         (LF_BE2_ATTN_MMA89 && (cc == 89 || (!LF_BE2_ATTN_MMA89_AUTO && cc == 120)));
}

bool launchWindow(const half* qkvg, const float* qBias, const float* bias, const int* pad,
                  half* out, int N, int H, int S, int cc, cudaStream_t stream);

bool launchToken48(const half* qkvg, const float* qBias, const float* bias, const int* keyMask,
                   half* out, int T, int H, int S, int cc, cudaStream_t stream);

}  // namespace be2_attn80
#endif

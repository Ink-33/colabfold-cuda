// opmfused90.cuh - fused 16-bit 128-pair outerProductMean (contraction + output projection + pair update) on Hopper (sm_90a).
// Eliminates intermediate P[bi*32][n*32] HBM3 write/read (~2.5 GB/block at L=1400) via a 16 i x 8 j (128-pair) tile,
// 2 consumer WGs sharing R (8 j x 32 e = 256 rows) with m64n256k16 contraction, conflict-free 128B-swizzled register->SMEM
// P staging, m64n128k16 output projection against 3-stage W_out, and single-rounding coalesced uint4 bf16 pair RMW.
#pragma once
#include "tu_common.cuh"

// (off: FoldBench on an H100, Boltz-2 --fp8 --approx, seeds 42 and 43, on against off: mean DockQ -0.0044 [-0.0157, +0.0021], passes; the
//  share of acceptable interfaces -0.72 points [-2.40, 0.00], misses the -2 limit, for 0.4 to 1.2% of the trunk)
#ifndef LF_OPM8_3WG
#define LF_OPM8_3WG 0
#endif

namespace opmFused90 {

void tu_runIn(const float* msa, const half* lnIn, const float* lnS, const float* lnO,
              const half* wl, const half* wr, const float* mask,
              half* Lt16, half* Rt16, int S, int Sp, int n, int Cm,
              half* lnAtt, const float* lnS1, const float* lnO1,
              cudaStream_t stream, bool usePdl,
              int nPad = 0, float scaleL = 1.f, float scaleR = 1.f,
              const float* bL = nullptr, const float* bR = nullptr);

void tu_runFused(const half* Lt16, const half* Rt16, const half* wKMajor,
                 const float* bias, const float* norm, float* pair,
                 int n, int Sp, float down, float up, bool after,
                 cudaStream_t stream, bool usePdl,
                 bool use3Wg = false, unsigned* pvOvf = nullptr, float* keep = nullptr);

void tu_runIn8(const float* msa, const half* lnIn, const float* lnS, const float* lnO,
               const half* wl, const half* wr, const float* mask,
               uint8_t* Lt8, uint8_t* Rt8, int S, int Sp, int n, int Cm, float scale8,
               half* lnAtt, const float* lnS1, const float* lnO1,
               cudaStream_t stream, bool usePdl, int nPad = 0,
               const float* bL = nullptr, const float* bR = nullptr);

void tu_runFused8(const uint8_t* Lt8, const uint8_t* Rt8, const half* wKMajor,
                  const float* bias, const float* norm, float* pair,
                  int n, int Sp, float down, float up, bool after,
                  cudaStream_t stream, bool usePdl, float* keep = nullptr);

void tu_runFused8P8(const uint8_t* Lt8, const uint8_t* Rt8, const uint8_t* w8KMajor,
                    const float* bias, const float* norm, float* pair,
                    int n, int Sp, float down, float up, bool after,
                    cudaStream_t stream, bool usePdl, unsigned* pvOvf, float* keep = nullptr,
                    bool use3Wg = false);

inline bool canRunShape(bool pair16, int n, int S, int Cm, int O, int C, bool hasBias, bool sharded) {
  return pair16 && !sharded && !hasBias && O == 32 && C == 128 &&
         (Cm == 64 || Cm == 128 || Cm == 192) && n >= 192 && S > 128;
}

inline bool canRun(bool pair16, int n, int S, int Cm, int O, int C, bool hasBias, bool sharded) {
  static const bool on = true;
  return on && canRunShape(pair16, n, S, Cm, O, C, hasBias, sharded);
}

inline bool canRun3Wg(bool approxOk, int n) {
  static const bool on = true;
  return on && approxOk && n >= 192;
}

}  // namespace opmFused90

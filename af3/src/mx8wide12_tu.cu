// mx8wide12_tu.cu - GeForce/Spark Blackwell (sm_120a / sm_121a) MXFP8 wide-model pair transitions
// (C in {320, 384, 448, 512}, I > 0 && I % 64 == 0: Mol-1, OpenDDE, IntelliFold-2).
//
// Two complementary native kind::mxf8f6f4 (e4m3 + ue8m0/32, native FP32 accum) + SWIZZLE_64B TMA engines:
//   - Single-pass fused (`mx8Wide1PassK`): zero G8 HBM traffic, zero scratch VRAM, unified 8 KB TMA weight ring;
//     instantiated for C=384 (BM=64, 8w, NST=3 -> OpenDDE refiner I <= 768).
//   - L2-chunked 2-pass fused (`lnQuantWide12K` + `mx8WideUpSwiglu12K` + `mx8WideDownRes12K<128>`):
//     4-warp 128x128 (64x64/warp, 4.00 MMAs/ldsm, 49,712 B -> 2 CTAs/SM), BK=64 (zero K-padding for C=320/448),
//     TMA hardware OOB zero-fill on N for C=320/448, covers Mol-1 (320/448), OpenDDE trunk (384), IntelliFold-2 (512).
//
// Guarded strictly by #if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) so multi-arch builds
// (sm_75..121a) stay 100% clean. Zero stack frame / zero spills / KITE pre-fmaxf !isfinite traps across all kernels & packers.
#include "mx8wide12.h"
#if LF_MXFP8_WIDE_SM12
#include <cuda.h>
#include <cuda_fp8.h>
#include <cmath>
#include <cstring>
#include <algorithm>
#include "pair16.h"
#include "tu_common.cuh"

namespace mx8w12 {

#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
#define MX8W12_DEV 1
static __global__ void __launch_bounds__(32) mx8w12ProbeK() {}
#else
#define MX8W12_DEV 0
static __global__ void mx8w12ProbeK() {}
#endif

__device__ __forceinline__ uint32_t ue8m0Of(float amax) {
  uint32_t u; memcpy(&u, &amax, 4);
  const int code = (int)((u >> 23) & 0xFFu) - 8 + ((u & 0x7FFFFFu) > 0x600000u);
  return (uint32_t)(code < 1 ? 1 : code > 253 ? 253 : code);
}
__device__ __forceinline__ float ue8m0Inv(uint32_t code) {
  const uint32_t b = (254u - code) << 23; float f; memcpy(&f, &b, 4); return f;
}

#if MX8W12_DEV
__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ float2 ldP16x2(const void* p) { return p2f(*reinterpret_cast<const P162*>(p)); }
__device__ __forceinline__ bool packedP162Bad(uint32_t u) {
#if LF_PAIR_FP16
  return ((u & 0x7C00u) == 0x7C00u) || ((u & 0x7C000000u) == 0x7C000000u);
#else
  return ((u & 0x7F80u) == 0x7F80u) || ((u & 0x7F800000u) == 0x7F800000u);
#endif
}
__device__ __forceinline__ float siluT(float x) {
  float t; asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
  return x * fmaf(0.5f, t, 0.5f);
}
__device__ __forceinline__ uint32_t e4x2(float a, float b) {
  return (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
}
__device__ __forceinline__ uint32_t e4x4(float a, float b, float c, float d) {
  const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
  const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
  return lo | (hi << 16);
}
__device__ __forceinline__ void mb_init(uint32_t b, int c) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(b), "r"(c) : "memory");
}
__device__ __forceinline__ void mb_expect(uint32_t b, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;\n" :: "r"(b), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mb_arrive(uint32_t b) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\n" :: "r"(b) : "memory");
}
__device__ __forceinline__ void mb_wait(uint32_t b, uint32_t par) {
  asm volatile("{\n .reg .pred P1;\n L_mb_%=:\n mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n @P1 bra D_mb_%=;\n bra L_mb_%=;\n D_mb_%=:\n }\n"
               :: "r"(b), "r"(par) : "memory");
}
__device__ __forceinline__ void tma2(uint32_t dst, const CUtensorMap* m, uint32_t bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(bar), "r"(c0), "r"(c1) : "memory");
}
__device__ __forceinline__ void fence_async_smem() { asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory"); }
__device__ __forceinline__ void ldsm4(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
template <int BID>
__device__ __forceinline__ void mx8(float* c, const uint32_t* a, uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
  asm("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%11,0}, %12, {%11,0};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "n"(BID), "r"(sfb));
}
#endif

// ============================================================================
// FAMILY 1: SINGLE-PASS FUSED WIDE MXFP8 (C=384 BM=64 for I <= 768)
// ============================================================================
__global__ void __launch_bounds__(256)
packW1_1PK(const half* __restrict__ W1, uint8_t* __restrict__ W1_8, uint4* __restrict__ sfW1,
           int C, int I, unsigned* __restrict__ ovf) {
#if MX8W12_DEV
  const int KC = C / 64, nch = I / 64;
  const int total = nch * KC * 16;
  const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= total) return;
  const int g = idx & 7;
  int rem = idx >> 3;
  const int wn = rem & 1; rem >>= 1;
  const int kc = rem % KC;
  const int j = rem / KC;
  auto packPair = [&](int isB, int ntPair) -> uint32_t {
    uint32_t out32 = 0u;
    for (int sub = 0; sub < 2; ++sub) {
      const int nt = 2 * ntPair + sub;
      const int r32 = nt * 8 + g;
      const int w1Row = j * 128 + wn * 64 + isB * 32 + r32;
      const int srcCol = isB * I + j * 64 + wn * 32 + r32;
      uint32_t s16 = 0u;
      for (int kk = 0; kk < 2; ++kk) {
        const int k0 = kc * 64 + kk * 32;
        // KITE LAW: elementwise !isfinite() + trap strictly BEFORE fmaxf reduction!
        bool nf = false;
#pragma unroll 1
        for (int i = 0; i < 32; ++i)
          nf |= !isfinite(__half2float(W1[(size_t)(k0 + i) * (2 * I) + srcCol]));
        if (nf) {
          if (ovf) atomicExch(ovf, 1u);
#pragma unroll 1
          for (int i = 0; i < 32; ++i) {
            const float v = __half2float(W1[(size_t)(k0 + i) * (2 * I) + srcCol]);
            W1_8[(size_t)w1Row * C + k0 + i] = !isfinite(v) ? uint8_t(0x7Fu) : uint8_t(0);
          }
          s16 |= 0xFFu << (8 * kk);
        } else {
          float am = 0.f;
#pragma unroll 1
          for (int i = 0; i < 32; ++i)
            am = fmaxf(am, fabsf(__half2float(W1[(size_t)(k0 + i) * (2 * I) + srcCol])));
          const uint32_t code = ue8m0Of(am);
          const float inv = ue8m0Inv(code);
#pragma unroll 1
          for (int i = 0; i < 32; ++i)
            W1_8[(size_t)w1Row * C + k0 + i] =
                (uint8_t)__nv_cvt_float_to_fp8(__half2float(W1[(size_t)(k0 + i) * (2 * I) + srcCol]) * inv, __NV_SATFINITE, __NV_E4M3);
          s16 |= code << (8 * kk);
        }
      }
      if (sub) out32 |= (s16 << 16);
      else     out32 |= s16;
    }
    return out32;
  };
  const uint32_t p0 = packPair(0, 0);
  const uint32_t p1 = packPair(0, 1);
  const uint32_t p2 = packPair(1, 0);
  const uint32_t p3 = packPair(1, 1);
  sfW1[idx] = make_uint4(p0, p1, p2, p3);
#else
  (void)W1; (void)W1_8; (void)sfW1; (void)C; (void)I; (void)ovf;
#endif
}

template <int C>
__global__ void __launch_bounds__(256)
packW2_1PK(const half* __restrict__ W2, uint8_t* __restrict__ W2_8, uint32_t* __restrict__ sfW2,
           int I, unsigned* __restrict__ ovf) {
#if MX8W12_DEV
  static_assert((C % 128) == 0, "1P W2 packer supports 128-multiple C (384)");
  constexpr int W2_TILE_N = 128, W2_NTILES = C / W2_TILE_N, W2_WN = 64, NP = 4;
  const int nch = I / 64;
  const int total = nch * W2_NTILES * 2 * NP * 8;
  const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= total) return;
  const int g = idx & 7;
  int rem = idx >> 3;
  const int ltp = rem % NP; rem /= NP;
  const int wn = rem & 1; rem >>= 1;
  const int wt = rem % W2_NTILES;
  const int j = rem / W2_NTILES;
  uint32_t packed = 0u;
  for (int pair = 0; pair < 2; ++pair) {
    const int col = wt * W2_TILE_N + wn * W2_WN + (2 * ltp + pair) * 8 + g;
    uint32_t s16 = 0u;
    for (int kk = 0; kk < 2; ++kk) {
      const int k0 = j * 64 + kk * 32;
      bool nf = false;
#pragma unroll 1
      for (int i = 0; i < 32; ++i)
        nf |= !isfinite(__half2float(W2[(size_t)(k0 + i) * C + col]));
      if (nf) {
        if (ovf) atomicExch(ovf, 1u);
#pragma unroll 1
        for (int i = 0; i < 32; ++i) {
          const float v = __half2float(W2[(size_t)(k0 + i) * C + col]);
          W2_8[(size_t)col * I + k0 + i] = !isfinite(v) ? uint8_t(0x7Fu) : uint8_t(0);
        }
        s16 |= 0xFFu << (8 * kk);
      } else {
        float am = 0.f;
#pragma unroll 1
        for (int i = 0; i < 32; ++i)
          am = fmaxf(am, fabsf(__half2float(W2[(size_t)(k0 + i) * C + col])));
        const uint32_t code = ue8m0Of(am);
        const float inv = ue8m0Inv(code);
#pragma unroll 1
        for (int i = 0; i < 32; ++i)
          W2_8[(size_t)col * I + k0 + i] =
              (uint8_t)__nv_cvt_float_to_fp8(__half2float(W2[(size_t)(k0 + i) * C + col]) * inv, __NV_SATFINITE, __NV_E4M3);
        s16 |= code << (8 * kk);
      }
    }
    if (pair) packed |= (s16 << 16);
    else      packed |= s16;
  }
  sfW2[idx] = packed;
#else
  (void)W2; (void)W2_8; (void)sfW2; (void)I; (void)ovf;
#endif
}

template <int C, int BM, int WM_W, int NST>
struct Cfg1P {
  static constexpr int KC = C / 64;
  static constexpr int WN_W = 2;
  static constexpr int NW = WM_W * WN_W;
  static constexpr int NTH = NW * 32;
  static constexpr int RM = BM / WM_W;
  static constexpr int MT = RM / 16;
  static constexpr int W2_TILE_N = 128;
  static constexpr int W2_NTILES = C / W2_TILE_N;
  static constexpr int W2_WN = W2_TILE_N / 2;
  static constexpr int HW = C / 2;
  static constexpr int NT_W2 = HW / 8;
  static constexpr int W_STG = 128 * 64;       // 8,192 B
  static constexpr int W1_BYTES = 128 * 64;    // 8,192 B
  static constexpr int W2_BYTES = W2_TILE_N * 64;
  static constexpr size_t OFF_W   = 0;
  static constexpr size_t OFF_SX  = (size_t)NST * W_STG;
  static constexpr size_t OFF_SH  = OFF_SX + (size_t)KC * BM * 64;
  static constexpr size_t OFF_SFX = OFF_SH + (size_t)BM * 64;
  static constexpr size_t OFF_SFH = OFF_SFX + (size_t)KC * BM * 2;
  static constexpr size_t OFF_BAR = (OFF_SFH + (size_t)BM * 2 + 15u) & ~size_t(15);
  static constexpr size_t BODY    = OFF_BAR + (size_t)2 * NST * 8;
  static constexpr size_t SMEM    = BODY + 512;
  static_assert((OFF_W & 511) == 0 && (W_STG & 511) == 0, "SWIZZLE_64B TMA base must be 512B-aligned");
  static_assert((C % 128) == 0 && (BM % (WM_W * 16)) == 0 && (BM % NW) == 0, "tile divisibility");
  static_assert((size_t)NW * 16 * 32 * 4 <= OFF_BAR, "epilogue staging fits in SMEM");
};
static_assert(Cfg1P<384,  64, 4, 3>::SMEM == SMEM_1P_384, "SMEM_1P_384 mismatch");

template <int C, int BM, int WM_W, int NST, int MINB>
__global__ void __launch_bounds__(WM_W * 2 * 32, MINB)
mx8Wide1PassK(const __grid_constant__ CUtensorMap tmW1, const __grid_constant__ CUtensorMap tmW2,
              const uint4* __restrict__ sfW1, const uint32_t* __restrict__ sfW2,
              const P16* x, P16* dst,
              const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
              size_t rows, int I, unsigned* __restrict__ ovf) {
#if MX8W12_DEV
  using G = Cfg1P<C, BM, WM_W, NST>;
  constexpr int KC = G::KC, NW = G::NW, RM = G::RM, MT = G::MT;
  constexpr int W2_TILE_N = G::W2_TILE_N, W2_NTILES = G::W2_NTILES, W2_WN = G::W2_WN;
  constexpr int NT_W2 = G::NT_W2, W_STG = G::W_STG;
  constexpr int TILES_PER_CH = KC + W2_NTILES;
  constexpr int N8 = C / 8;

  extern __shared__ __align__(1024) uint8_t smraw[];
  const uint32_t s0 = su(smraw);
  const uint32_t pad = (512u - (s0 & 511u)) & 511u;
  const uint32_t sbase = s0 + pad;
  uint8_t* sg = smraw + pad;

  const uint32_t sW_u  = sbase + (uint32_t)G::OFF_W;
  const uint32_t sX_u  = sbase + (uint32_t)G::OFF_SX;
  const uint32_t sH_u  = sbase + (uint32_t)G::OFF_SH;
  uint8_t*  sX_p  = sg + G::OFF_SX;
  uint8_t*  sH_p  = sg + G::OFF_SH;
  uint16_t* sSfX  = reinterpret_cast<uint16_t*>(sg + G::OFF_SFX);
  uint16_t* sSfH  = reinterpret_cast<uint16_t*>(sg + G::OFF_SFH);
  const uint32_t bars = sbase + (uint32_t)G::OFF_BAR;

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;
  const size_t row0 = (size_t)blockIdx.x * BM;
  const int nch = I / 64;
  const int totalTiles = nch * TILES_PER_CH;

  if (tid == 0) {
    for (int s = 0; s < NST; ++s) {
      mb_init(bars + 8 * s, 1);
      mb_init(bars + 8 * (NST + s), NW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  auto issueTile = [&](int tileIdx, int s) {
    const int j = tileIdx / TILES_PER_CH;
    const int sub = tileIdx - j * TILES_PER_CH;
    const uint32_t d = sW_u + (uint32_t)(s * W_STG);
    const uint32_t fb = bars + (uint32_t)(8 * s);
    if (sub < KC) {
      mb_expect(fb, (uint32_t)G::W1_BYTES);
      tma2(d, &tmW1, fb, sub * 64, j * 128);
    } else {
      const int wt = sub - KC;
      mb_expect(fb, (uint32_t)G::W2_BYTES);
      tma2(d, &tmW2, fb, j * 64, wt * W2_TILE_N);
    }
  };

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < NST; ++s) {
      if (s < totalTiles) issueTile(s, s);
    }
  }

  // ---- Prologue: Fused 2-Pass FP32 LayerNorm + KITE Pre-fmaxf NaN Check + Per-32 MXFP8 Quant -> sX ----
  bool bad = false;
  {
    constexpr int RPW = BM / NW;
    float sc0[8], of0[8], sc1[8], of1[8];
    auto loadParam8 = [](const float* p, int idx8, float (&dst8)[8]) {
      const float4 a = __ldg(reinterpret_cast<const float4*>(p + idx8 * 8));
      const float4 b = __ldg(reinterpret_cast<const float4*>(p + idx8 * 8 + 4));
      dst8[0]=a.x; dst8[1]=a.y; dst8[2]=a.z; dst8[3]=a.w;
      dst8[4]=b.x; dst8[5]=b.y; dst8[6]=b.z; dst8[7]=b.w;
    };
    if (lane < N8) { loadParam8(lnScale, lane, sc0); loadParam8(lnOffset, lane, of0); }
    if constexpr (N8 > 32) {
      if (lane + 32 < N8) { loadParam8(lnScale, lane + 32, sc1); loadParam8(lnOffset, lane + 32, of1); }
    }
    auto unpack8 = [](uint4 u, float (&v)[8]) {
      const uint32_t w[4] = {u.x, u.y, u.z, u.w};
      float ss = 0.f;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float2 f = ldP16x2(&w[i]);
        v[2 * i] = f.x; v[2 * i + 1] = f.y;
        ss += f.x + f.y;
      }
      return ss;
    };
#pragma unroll 1
    for (int r = 0; r < RPW; ++r) {
      const int rl = warp * RPW + r;
      const size_t gr = row0 + (size_t)rl;
      const bool liveRow = (gr < rows);
      float v0[8], v1[8];
      float sum = 0.f;
      if (liveRow) {
        const uint4* xr = reinterpret_cast<const uint4*>(x + gr * (size_t)C);
        if (lane < N8) sum += unpack8(xr[lane], v0);
        if constexpr (N8 > 32) { if (lane + 32 < N8) sum += unpack8(xr[lane + 32], v1); }
      } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) { v0[i] = 0.f; v1[i] = 0.f; }
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
      const float mean = sum * (1.f / (float)C);
      float qd = 0.f;
      if (liveRow) {
        if (lane < N8) {
#pragma unroll
          for (int i = 0; i < 8; ++i) { const float d = v0[i] - mean; qd += d * d; }
        }
        if constexpr (N8 > 32) {
          if (lane + 32 < N8) {
#pragma unroll
            for (int i = 0; i < 8; ++i) { const float d = v1[i] - mean; qd += d * d; }
          }
        }
      }
#pragma unroll
      for (int o = 16; o; o >>= 1) qd += __shfl_xor_sync(~0u, qd, o);
      const float inv = (qd == 0.f && isfinite(mean)) ? 0.f : rsqrtf(qd * (1.f / (float)C) + 1e-5f);

      auto quantStore8 = [&](int idx8, const float (&v)[8], const float (&sc)[8], const float (&of)[8], bool activeCol) {
        float y[8];
        bool nf = liveRow && !isfinite(qd);
        if (liveRow && activeCol) {
#pragma unroll
          for (int i = 0; i < 8; ++i) {
            y[i] = fmaf((v[i] - mean) * inv, sc[i], of[i]);
            nf |= !isfinite(y[i]);
          }
        } else {
#pragma unroll
          for (int i = 0; i < 8; ++i) y[i] = 0.f;
        }
        if (__any_sync(~0u, nf)) { if (lane == 0 && ovf) atomicExch(ovf, 1u); }
        float m = 0.f;
        if (liveRow && activeCol) {
#pragma unroll
          for (int i = 0; i < 8; ++i) m = fmaxf(m, fabsf(y[i]));
        }
        m = fmaxf(m, __shfl_xor_sync(~0u, m, 1));
        m = fmaxf(m, __shfl_xor_sync(~0u, m, 2));
        const uint32_t code = (liveRow && activeCol) ? ue8m0Of(m) : 127u;
        const float scInv = ue8m0Inv(code);
        const uint32_t qlo = (liveRow && activeCol) ? e4x4(y[0]*scInv, y[1]*scInv, y[2]*scInv, y[3]*scInv) : 0u;
        const uint32_t qhi = (liveRow && activeCol) ? e4x4(y[4]*scInv, y[5]*scInv, y[6]*scInv, y[7]*scInv) : 0u;
        if (activeCol) {
          const int kc = idx8 >> 3;
          const int sub8 = idx8 & 7;
          const int ch16 = sub8 >> 1;
          const int sw = ((ch16 ^ ((rl >> 1) & 3)) << 4) + ((sub8 & 1) << 3);
          *reinterpret_cast<uint2*>(sX_p + (size_t)kc * BM * 64 + rl * 64 + sw) = make_uint2(qlo, qhi);
          if ((idx8 & 3) == 0) {
            reinterpret_cast<uint8_t*>(sSfX + kc * BM + rl)[(idx8 >> 2) & 1] = (uint8_t)code;
          }
        }
      };
      quantStore8(lane, v0, sc0, of0, lane < N8);
      if constexpr (N8 > 32) {
        quantStore8(lane + 32, v1, sc1, of1, lane + 32 < N8);
      }
    }
  }
  __syncthreads();

  float acc[MT][NT_W2][4];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int nt = 0; nt < NT_W2; ++nt)
      acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.f;

  auto offA = [&](int mt, int kk) -> uint32_t {
    const int row = wm * RM + mt * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
    const int ch = kk * 2 + (lane >> 4);
    return (uint32_t)(row * 64 + ((ch ^ ((row >> 1) & 3)) << 4));
  };
  auto offB = [&](int rowBase, int kk) -> uint32_t {
    const int row = rowBase + (lane >> 4) * 8 + (lane & 7);
    const int ch = kk * 2 + ((lane >> 3) & 1);
    return (uint32_t)(row * 64 + ((ch ^ ((row >> 1) & 3)) << 4));
  };
  const int rA_sf = wm * RM + g + ((lane & 1) << 3);
  const int colOff0 = ((t & 1) << 3) | ((t & 2) << 1);

  int tileIdx = 0;
  auto stepWaitPrefetch = [&](int& sOut, uint32_t& phOut) {
    if (tid == 0 && tileIdx >= 1 && tileIdx - 1 + NST < totalTiles) {
      const int ps = (tileIdx - 1) % NST;
      mb_wait(bars + 8 * (NST + ps), (uint32_t)(((tileIdx - 1) / NST) & 1));
      issueTile(tileIdx - 1 + NST, ps);
    }
    __syncwarp();
    sOut = tileIdx % NST;
    phOut = (uint32_t)((tileIdx / NST) & 1);
    mb_wait(bars + 8 * sOut, phOut);
  };
  auto stepRelease = [&](int s) {
    fence_async_smem();
    __syncwarp();
    if (lane == 0) mb_arrive(bars + 8 * (NST + s));
    ++tileIdx;
  };

  for (int j = 0; j < nch; ++j) {
    float ha[MT][4][4], hb[MT][4][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        ha[mt][k][0] = ha[mt][k][1] = ha[mt][k][2] = ha[mt][k][3] = 0.f;
        hb[mt][k][0] = hb[mt][k][1] = hb[mt][k][2] = hb[mt][k][3] = 0.f;
      }

    for (int kc = 0; kc < KC; ++kc) {
      int s; uint32_t ph;
      stepWaitPrefetch(s, ph);
      const uint32_t wT = sW_u + (uint32_t)(s * W_STG);
      const uint32_t xT = sX_u + (uint32_t)(kc * BM * 64);
      const uint4 sw1 = __ldg(sfW1 + ((j * KC + kc) * 2 + wn) * 8 + g);
      uint32_t sA[MT];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) sA[mt] = (uint32_t)sSfX[kc * BM + rA_sf + mt * 16];

      const uint32_t sa0 = sw1.x, sa1 = sw1.x >> 16, sa2 = sw1.y, sa3 = sw1.y >> 16;
      const uint32_t sb0 = sw1.z, sb1 = sw1.z >> 16, sb2 = sw1.w, sb3 = sw1.w >> 16;

#pragma unroll
      for (int kk = 0; kk < 2; ++kk) {
        uint32_t aReg[MT][4];
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) ldsm4(aReg[mt], xT + offA(mt, kk));
        uint32_t b0[4], b1[4], b2[4], b3[4];
        ldsm4(b0, wT + offB(wn * 64 + 0,  kk));
        ldsm4(b1, wT + offB(wn * 64 + 16, kk));
        ldsm4(b2, wT + offB(wn * 64 + 32, kk));
        ldsm4(b3, wT + offB(wn * 64 + 48, kk));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          if (kk == 0) {
            mx8<0>(ha[mt][0], aReg[mt], b0[0], b0[1], sA[mt], sa0);
            mx8<0>(ha[mt][1], aReg[mt], b0[2], b0[3], sA[mt], sa1);
            mx8<0>(ha[mt][2], aReg[mt], b1[0], b1[1], sA[mt], sa2);
            mx8<0>(ha[mt][3], aReg[mt], b1[2], b1[3], sA[mt], sa3);
            mx8<0>(hb[mt][0], aReg[mt], b2[0], b2[1], sA[mt], sb0);
            mx8<0>(hb[mt][1], aReg[mt], b2[2], b2[3], sA[mt], sb1);
            mx8<0>(hb[mt][2], aReg[mt], b3[0], b3[1], sA[mt], sb2);
            mx8<0>(hb[mt][3], aReg[mt], b3[2], b3[3], sA[mt], sb3);
          } else {
            mx8<1>(ha[mt][0], aReg[mt], b0[0], b0[1], sA[mt], sa0);
            mx8<1>(ha[mt][1], aReg[mt], b0[2], b0[3], sA[mt], sa1);
            mx8<1>(ha[mt][2], aReg[mt], b1[0], b1[1], sA[mt], sa2);
            mx8<1>(ha[mt][3], aReg[mt], b1[2], b1[3], sA[mt], sa3);
            mx8<1>(hb[mt][0], aReg[mt], b2[0], b2[1], sA[mt], sb0);
            mx8<1>(hb[mt][1], aReg[mt], b2[2], b2[3], sA[mt], sb1);
            mx8<1>(hb[mt][2], aReg[mt], b3[0], b3[1], sA[mt], sb2);
            mx8<1>(hb[mt][3], aReg[mt], b3[2], b3[3], sA[mt], sb3);
          }
        }
      }
      stepRelease(s);
    }

#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int rl0 = wm * RM + mt * 16 + g, rl1 = rl0 + 8;
      const size_t gr0 = row0 + (size_t)rl0, gr1 = row0 + (size_t)rl1;
      bool nfLo = false, nfHi = false;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        const float v0 = siluT(ha[mt][k][0]) * hb[mt][k][0];
        const float v1 = siluT(ha[mt][k][1]) * hb[mt][k][1];
        const float v2 = siluT(ha[mt][k][2]) * hb[mt][k][2];
        const float v3 = siluT(ha[mt][k][3]) * hb[mt][k][3];
        ha[mt][k][0] = v0; ha[mt][k][1] = v1; ha[mt][k][2] = v2; ha[mt][k][3] = v3;
        nfLo |= !(isfinite(v0) && isfinite(v1));
        nfHi |= !(isfinite(v2) && isfinite(v3));
      }
      const bool rowBad = ((gr0 < rows) && nfLo) || ((gr1 < rows) && nfHi);
      if (__any_sync(~0u, rowBad)) { if (lane == 0 && ovf) atomicExch(ovf, 1u); }
      float mlo = 0.f, mhi = 0.f;
#pragma unroll
      for (int k = 0; k < 4; ++k) {
        mlo = fmaxf(mlo, fmaxf(fabsf(ha[mt][k][0]), fabsf(ha[mt][k][1])));
        mhi = fmaxf(mhi, fmaxf(fabsf(ha[mt][k][2]), fabsf(ha[mt][k][3])));
      }
      mlo = fmaxf(mlo, __shfl_xor_sync(~0u, mlo, 1));
      mlo = fmaxf(mlo, __shfl_xor_sync(~0u, mlo, 2));
      mhi = fmaxf(mhi, __shfl_xor_sync(~0u, mhi, 1));
      mhi = fmaxf(mhi, __shfl_xor_sync(~0u, mhi, 2));
      const uint32_t clo = (gr0 < rows) ? ue8m0Of(mlo) : 127u;
      const uint32_t chi = (gr1 < rows) ? ue8m0Of(mhi) : 127u;
      const float ilo = ue8m0Inv(clo), ihi = ue8m0Inv(chi);
      if (t == 0) {
        reinterpret_cast<uint8_t*>(sSfH)[rl0 * 2 + wn] = (uint8_t)clo;
        reinterpret_cast<uint8_t*>(sSfH)[rl1 * 2 + wn] = (uint8_t)chi;
      }
      auto storeHRow = [&](int rl, int sub, float inv) {
        const uint32_t q0 = e4x2(ha[mt][0][sub] * inv, ha[mt][0][sub + 1] * inv);
        const uint32_t q1 = e4x2(ha[mt][1][sub] * inv, ha[mt][1][sub + 1] * inv);
        const uint32_t q2 = e4x2(ha[mt][2][sub] * inv, ha[mt][2][sub + 1] * inv);
        const uint32_t q3 = e4x2(ha[mt][3][sub] * inv, ha[mt][3][sub + 1] * inv);
        const uint32_t p01 = __shfl_xor_sync(~0u, (t & 1) ? q0 : q1, 1);
        const uint32_t p23 = __shfl_xor_sync(~0u, (t & 1) ? q2 : q3, 1);
        const uint32_t w0 = (t & 1) ? (p01 | (q1 << 16)) : (q0 | (p01 << 16));
        const uint32_t w1 = (t & 1) ? (p23 | (q3 << 16)) : (q2 | (p23 << 16));
        const int sw0 = ((wn * 2)     ^ ((rl >> 1) & 3)) << 4;
        const int sw1 = ((wn * 2 + 1) ^ ((rl >> 1) & 3)) << 4;
        *reinterpret_cast<uint32_t*>(sH_p + rl * 64 + sw0 + colOff0) = w0;
        *reinterpret_cast<uint32_t*>(sH_p + rl * 64 + sw1 + colOff0) = w1;
      };
      storeHRow(rl0, 0, ilo);
      storeHRow(rl1, 2, ihi);
    }
    auto pairBar = [&]() {
      if (wm == 0)      asm volatile("barrier.cta.sync 1, 64;\n" ::: "memory");
      else if (wm == 1) asm volatile("barrier.cta.sync 2, 64;\n" ::: "memory");
      else if (wm == 2) asm volatile("barrier.cta.sync 3, 64;\n" ::: "memory");
      else              asm volatile("barrier.cta.sync 4, 64;\n" ::: "memory");
    };
    pairBar();

    uint32_t hReg[2][MT][4];
    uint32_t sH_sf[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      sH_sf[mt] = (uint32_t)sSfH[rA_sf + mt * 16];
      ldsm4(hReg[0][mt], sH_u + offA(mt, 0));
      ldsm4(hReg[1][mt], sH_u + offA(mt, 1));
    }
    pairBar();

    constexpr int W2_N8 = W2_WN / 8;
    constexpr int W2_NP = W2_WN / 16;
    for (int wt = 0; wt < W2_NTILES; ++wt) {
      int s; uint32_t ph;
      stepWaitPrefetch(s, ph);
      const uint32_t wT = sW_u + (uint32_t)(s * W_STG);
      const uint32_t* sf2Base = sfW2 + ((j * W2_NTILES + wt) * 2 + wn) * (W2_NP * 8) + g;
      uint32_t sf2[W2_NP];
#pragma unroll
      for (int p = 0; p < W2_NP; ++p) sf2[p] = __ldg(sf2Base + p * 8);

#pragma unroll
      for (int p = 0; p < W2_NP; ++p) {
        const uint32_t sfb0 = sf2[p], sfb1 = sf2[p] >> 16;
        const int nt0 = wt * W2_N8 + 2 * p;
        uint32_t b0[4], b1[4];
        ldsm4(b0, wT + offB(wn * W2_WN + p * 16, 0));
        ldsm4(b1, wT + offB(wn * W2_WN + p * 16, 1));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          mx8<0>(acc[mt][nt0],     hReg[0][mt], b0[0], b0[1], sH_sf[mt], sfb0);
          mx8<0>(acc[mt][nt0 + 1], hReg[0][mt], b0[2], b0[3], sH_sf[mt], sfb1);
          mx8<1>(acc[mt][nt0],     hReg[1][mt], b1[0], b1[1], sH_sf[mt], sfb0);
          mx8<1>(acc[mt][nt0 + 1], hReg[1][mt], b1[2], b1[3], sH_sf[mt], sfb1);
        }
      }
      stepRelease(s);
    }
  }

  __syncthreads();
  float* Ys = reinterpret_cast<float*>(sg) + warp * 16 * 32;
  constexpr int W2_N8 = W2_WN / 8;
  constexpr int W2_Q32 = W2_WN / 32;

#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
    for (int wt = 0; wt < W2_NTILES; ++wt) {
#pragma unroll
      for (int q = 0; q < W2_Q32; ++q) {
        const int ntBase = wt * W2_N8 + q * 4;
        const int colBase = wt * W2_TILE_N + wn * W2_WN + q * 32;
#pragma unroll
        for (int e8 = 0; e8 < 4; ++e8) {
          const int c = (e8 * 8 + 2 * t) ^ ((g & 3) << 3);
          *reinterpret_cast<float2*>(Ys + g * 32 + c)       = make_float2(acc[mt][ntBase + e8][0], acc[mt][ntBase + e8][1]);
          *reinterpret_cast<float2*>(Ys + (g + 8) * 32 + c) = make_float2(acc[mt][ntBase + e8][2], acc[mt][ntBase + e8][3]);
        }
        __syncwarp();
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const int rl = i * 4 + (lane >> 3), cl = (lane & 7) * 4;
          const int clSw = ((lane & 7) ^ ((rl & 3) << 1)) * 4;
          const size_t row = row0 + (size_t)(wm * RM + mt * 16 + rl);
          if (row < rows) {
            const float4 a4 = *reinterpret_cast<const float4*>(Ys + rl * 32 + clSw);
            uint2* dp = reinterpret_cast<uint2*>(dst + row * (size_t)C + colBase + cl);
            const uint2 cur = *dp;
            const float2 f0 = ldP16x2(&cur.x);
            const float2 f1 = ldP16x2(&cur.y);
            const float v0 = f0.x + a4.x, v1 = f0.y + a4.y, v2 = f1.x + a4.z, v3 = f1.y + a4.w;
            const P162 o0 = f2p(v0, v1);
            const P162 o1 = f2p(v2, v3);
            uint2 out2;
            memcpy(&out2.x, &o0, 4); memcpy(&out2.y, &o1, 4);
            bad |= packedP162Bad(out2.x) || packedP162Bad(out2.y);
            *dp = out2;
          }
        }
        __syncwarp();
      }
    }
  }
  if (__any_sync(~0u, bad) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)tmW1; (void)tmW2; (void)sfW1; (void)sfW2; (void)x; (void)dst; (void)lnScale; (void)lnOffset; (void)rows; (void)I; (void)ovf;
#endif
}

// ============================================================================
// FAMILY 2: L2-CHUNKED 2-PASS FUSED WIDE MXFP8 (C in {320, 384, 448, 512})
//   - Pass 0: lnQuantWide12K<C>      : x -> X8[r, C] + sfX[C/64, rp] (uint16_t)
//   - Pass 1: mx8WideUpSwiglu12K<4>  : 128x128 (64x64/warp, 49,712 B -> 2 CTAs/SM) -> G8[r, I] + sfG[I/64, rp]
//   - Pass 2: mx8WideDownRes12K<128> : 128x128 (64x64/warp, 49,712 B -> 2 CTAs/SM, TMA OOB mask for C=320/448) -> dst += G8 @ W2
// ============================================================================
__global__ void __launch_bounds__(256)
packW1_2PK(const half* __restrict__ W1, uint8_t* __restrict__ w8, uint16_t* __restrict__ sfW,
           int C, int I, int Np, unsigned* __restrict__ ovf) {
#if MX8W12_DEV
  const int outN = 2 * I, nk64 = C / 64;
  const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= Np * nk64) return;
  const int n = idx / nk64, kb = idx - n * nk64;
  if (n >= outN) { sfW[(size_t)kb * Np + n] = 0x7F7Fu; return; }
  const int ob = n >> 6, isB = (n >> 5) & 1, r32 = n & 31;
  const int srcCol = isB * I + ob * 32 + r32;
  uint16_t word = 0u;
  for (int kk = 0; kk < 2; ++kk) {
    const int k0 = kb * 64 + kk * 32;
    bool nf = false;
#pragma unroll 1
    for (int i = 0; i < 32; ++i)
      nf |= !isfinite(__half2float(W1[(size_t)(k0 + i) * outN + srcCol]));
    if (nf) {
      if (ovf) atomicExch(ovf, 1u);
#pragma unroll 1
      for (int i = 0; i < 32; ++i) {
        const float v = __half2float(W1[(size_t)(k0 + i) * outN + srcCol]);
        w8[(size_t)n * C + k0 + i] = !isfinite(v) ? uint8_t(0x7Fu) : uint8_t(0);
      }
      word |= (uint16_t)(0xFFu << (8 * kk));
    } else {
      float am = 0.f;
#pragma unroll 1
      for (int i = 0; i < 32; ++i)
        am = fmaxf(am, fabsf(__half2float(W1[(size_t)(k0 + i) * outN + srcCol])));
      const uint32_t code = ue8m0Of(am);
      const float inv = ue8m0Inv(code);
#pragma unroll 1
      for (int i = 0; i < 32; ++i)
        w8[(size_t)n * C + k0 + i] =
            (uint8_t)__nv_cvt_float_to_fp8(__half2float(W1[(size_t)(k0 + i) * outN + srcCol]) * inv, __NV_SATFINITE, __NV_E4M3);
      word |= (uint16_t)(code << (8 * kk));
    }
  }
  sfW[(size_t)kb * Np + n] = word;
#else
  (void)W1; (void)w8; (void)sfW; (void)C; (void)I; (void)Np; (void)ovf;
#endif
}

__global__ void __launch_bounds__(256)
packW2_2PK(const half* __restrict__ W2, uint8_t* __restrict__ w8, uint16_t* __restrict__ sfW,
           int I, int C, int Np, unsigned* __restrict__ ovf) {
#if MX8W12_DEV
  const int nk64 = I / 64;
  const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= Np * nk64) return;
  const int n = idx / nk64, kb = idx - n * nk64;
  if (n >= C) { sfW[(size_t)kb * Np + n] = 0x7F7Fu; return; }
  uint16_t word = 0u;
  for (int kk = 0; kk < 2; ++kk) {
    const int k0 = kb * 64 + kk * 32;
    bool nf = false;
#pragma unroll 1
    for (int i = 0; i < 32; ++i)
      nf |= !isfinite(__half2float(W2[(size_t)(k0 + i) * C + n]));
    if (nf) {
      if (ovf) atomicExch(ovf, 1u);
#pragma unroll 1
      for (int i = 0; i < 32; ++i) {
        const float v = __half2float(W2[(size_t)(k0 + i) * C + n]);
        w8[(size_t)n * I + k0 + i] = !isfinite(v) ? uint8_t(0x7Fu) : uint8_t(0);
      }
      word |= (uint16_t)(0xFFu << (8 * kk));
    } else {
      float am = 0.f;
#pragma unroll 1
      for (int i = 0; i < 32; ++i)
        am = fmaxf(am, fabsf(__half2float(W2[(size_t)(k0 + i) * C + n])));
      const uint32_t code = ue8m0Of(am);
      const float inv = ue8m0Inv(code);
#pragma unroll 1
      for (int i = 0; i < 32; ++i)
        w8[(size_t)n * I + k0 + i] =
            (uint8_t)__nv_cvt_float_to_fp8(__half2float(W2[(size_t)(k0 + i) * C + n]) * inv, __NV_SATFINITE, __NV_E4M3);
      word |= (uint16_t)(code << (8 * kk));
    }
  }
  sfW[(size_t)kb * Np + n] = word;
#else
  (void)W2; (void)w8; (void)sfW; (void)I; (void)C; (void)Np; (void)ovf;
#endif
}

template <int C>
__global__ void __launch_bounds__(256, 4)
lnQuantWide12K(const P16* __restrict__ x, uint8_t* __restrict__ X8, uint16_t* __restrict__ sfX,
               const float* __restrict__ sc, const float* __restrict__ of,
               int rows, int Mp, unsigned* __restrict__ ovf) {
#if MX8W12_DEV
  static_assert((C % 64) == 0 && (C / 8) <= 64, "C multiple of 64 <= 512");
  constexpr int N8 = C / 8, KC = C / 64;
  const int r = (int)(blockIdx.x * 8 + (threadIdx.x >> 5));
  const int lane = (int)(threadIdx.x & 31);
  if (r >= Mp) return;
  if (r >= rows) {
    if (lane < KC) sfX[(size_t)lane * Mp + r] = 0x7F7Fu;
    return;
  }
  const uint4* xr = reinterpret_cast<const uint4*>(x + (size_t)r * C);
  float v0[8], v1[8];
  float s = 0.f;
  auto unpack8 = [](uint4 u, float (&v)[8]) {
    const uint32_t w[4] = {u.x, u.y, u.z, u.w};
    float ss = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const float2 f = ldP16x2(&w[i]);
      v[2 * i] = f.x; v[2 * i + 1] = f.y;
      ss += f.x + f.y;
    }
    return ss;
  };
  if (lane < N8) s += unpack8(xr[lane], v0);
  if constexpr (N8 > 32) { if (lane + 32 < N8) s += unpack8(xr[lane + 32], v1); }
#pragma unroll
  for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
  const float mean = s * (1.f / (float)C);
  float qd = 0.f;
  if (lane < N8) {
#pragma unroll
    for (int i = 0; i < 8; ++i) { const float d = v0[i] - mean; qd += d * d; }
  }
  if constexpr (N8 > 32) {
    if (lane + 32 < N8) {
#pragma unroll
      for (int i = 0; i < 8; ++i) { const float d = v1[i] - mean; qd += d * d; }
    }
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) qd += __shfl_xor_sync(~0u, qd, o);
  const float inv = (qd == 0.f && isfinite(mean)) ? 0.f : rsqrtf(qd * (1.f / (float)C) + 1e-5f);

  auto quant8 = [&](int idx8, const float (&v)[8], bool activeCol) {
    float y[8];
    bool nf = !isfinite(qd);
    if (activeCol) {
      const int c = idx8 * 8;
      const float4 s0 = __ldg(reinterpret_cast<const float4*>(sc + c));
      const float4 s1 = __ldg(reinterpret_cast<const float4*>(sc + c + 4));
      const float4 o0 = __ldg(reinterpret_cast<const float4*>(of + c));
      const float4 o1 = __ldg(reinterpret_cast<const float4*>(of + c + 4));
      y[0] = fmaf((v[0] - mean) * inv, s0.x, o0.x); y[1] = fmaf((v[1] - mean) * inv, s0.y, o0.y);
      y[2] = fmaf((v[2] - mean) * inv, s0.z, o0.z); y[3] = fmaf((v[3] - mean) * inv, s0.w, o0.w);
      y[4] = fmaf((v[4] - mean) * inv, s1.x, o1.x); y[5] = fmaf((v[5] - mean) * inv, s1.y, o1.y);
      y[6] = fmaf((v[6] - mean) * inv, s1.z, o1.z); y[7] = fmaf((v[7] - mean) * inv, s1.w, o1.w);
#pragma unroll
      for (int i = 0; i < 8; ++i) nf |= !isfinite(y[i]);
    }
    if (__any_sync(~0u, nf)) { if (lane == 0 && ovf) atomicExch(ovf, 1u); }
    float m = 0.f;
    if (activeCol) {
#pragma unroll
      for (int i = 0; i < 8; ++i) m = fmaxf(m, fabsf(y[i]));
    }
    m = fmaxf(m, __shfl_xor_sync(~0u, m, 1));
    m = fmaxf(m, __shfl_xor_sync(~0u, m, 2));
    const uint32_t code = activeCol ? ue8m0Of(m) : 127u;
    const uint32_t codeHi = __shfl_xor_sync(~0u, code, 4);
    if (activeCol) {
      const float scInv = ue8m0Inv(code);
      const uint32_t qlo = e4x4(y[0]*scInv, y[1]*scInv, y[2]*scInv, y[3]*scInv);
      const uint32_t qhi = e4x4(y[4]*scInv, y[5]*scInv, y[6]*scInv, y[7]*scInv);
      *reinterpret_cast<uint2*>(X8 + (size_t)r * C + idx8 * 8) = make_uint2(qlo, qhi);
      if ((idx8 & 7) == 0) {
        sfX[(size_t)(idx8 >> 3) * Mp + r] = (uint16_t)(code | (codeHi << 8));
      }
    }
  };
  quant8(lane, v0, lane < N8);
  if constexpr (N8 > 32) quant8(lane + 32, v1, lane + 32 < N8);
#else
  (void)x; (void)X8; (void)sfX; (void)sc; (void)of; (void)rows; (void)Mp; (void)ovf;
#endif
}

template <int GRP = 4>
__global__ void __launch_bounds__(128, 2)
mx8WideUpSwiglu12K(const __grid_constant__ CUtensorMap tmA, const __grid_constant__ CUtensorMap tmB,
                   const uint16_t* __restrict__ sfA, const uint16_t* __restrict__ sfB,
                   uint8_t* __restrict__ G8, uint16_t* __restrict__ sfG,
                   int M, int I, int K, int Mp, int Np, unsigned* __restrict__ ovf) {
#if MX8W12_DEV
  constexpr int BM = 128, BN = 128, BK = 64, NW = 4, ST = 3;
  constexpr int WM = 64, WN = 64, MT = 4, NT = 8;
  constexpr int A_BYTES = BM * BK, B_BYTES = BN * BK, STG = A_BYTES + B_BYTES;
  constexpr int EPITCH = 48;
  static_assert((A_BYTES & 511) == 0 && (B_BYTES & 511) == 0 && (STG & 511) == 0, "SWIZZLE_64B 512B align");
  static_assert((size_t)512 + (size_t)ST * STG + 2 * ST * 8 == SMEM_2P, "SMEM_2P layout");
  static_assert(NW * WM * EPITCH + BM * 2 <= ST * STG, "epilogue fits");
  extern __shared__ __align__(1024) uint8_t smraw[];
  const uint32_t s0 = su(smraw);
  const uint32_t pad = (512u - (s0 & 511u)) & 511u;
  const uint32_t sbase = s0 + pad;
  uint8_t* sg = smraw + pad;
  const uint32_t bars = sbase + (uint32_t)(ST * STG);

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;
  const int gridM = Mp / BM, gridN = I / 64;
  const int lin = (int)blockIdx.x;
  const int grpTiles = GRP * gridN;
  const int grpId = lin / grpTiles, grpRem = lin - grpId * grpTiles;
  const int mStart = grpId * GRP, mSpan = min(GRP, gridM - mStart);
  const int bm = mStart + (grpRem % mSpan), bn = grpRem / mSpan;
  const int m0 = bm * BM, n0 = bn * BN;
  const int nk = K / BK;

  if (tid == 0) {
    for (int s = 0; s < ST; ++s) { mb_init(bars + 8 * s, 1); mb_init(bars + 8 * (ST + s), NW); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  auto issue = [&](int kt) {
    const int s = kt % ST;
    const uint32_t st = sbase + (uint32_t)(s * STG), fb = bars + (uint32_t)(8 * s);
    mb_expect(fb, STG);
    tma2(st, &tmA, fb, kt * BK, m0);
    tma2(st + A_BYTES, &tmB, fb, kt * BK, n0);
  };
  if (tid == 0) {
#pragma unroll
    for (int kt = 0; kt < ST; ++kt) if (kt < nk) issue(kt);
  }

  uint32_t sA[MT], sB[NT], sA_next[MT], sB_next[NT];
  const int rA_base = m0 + wm * WM + g + ((lane & 1) << 3);
  const int rB_base = n0 + wn * WN + g;
  auto loadSF = [&](int kb, uint32_t* dstA, uint32_t* dstB) {
    const uint16_t* pA = sfA + (size_t)kb * Mp + rA_base;
    const uint16_t* pB = sfB + (size_t)kb * Np + rB_base;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) dstA[mt] = (uint32_t)__ldg(pA + mt * 16);
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) dstB[nt] = (uint32_t)__ldg(pB + nt * 8);
  };
  loadSF(0, sA, sB);
  if (1 < nk) loadSF(1, sA_next, sB_next);

  float af[MT][NT][4];
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int j = 0; j < NT; ++j) af[i][j][0] = af[i][j][1] = af[i][j][2] = af[i][j][3] = 0.f;

  auto offA = [&](int mt, int kk) -> uint32_t {
    const int row = wm * WM + mt * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
    const int ch = kk * 2 + (lane >> 4);
    return (uint32_t)(row * 64 + ((ch ^ ((row >> 1) & 3)) << 4));
  };
  auto offB = [&](int np, int kk) -> uint32_t {
    const int row = wn * WN + np * 8 + (lane >> 4) * 8 + (lane & 7);
    const int ch = kk * 2 + ((lane >> 3) & 1);
    return (uint32_t)(row * 64 + ((ch ^ ((row >> 1) & 3)) << 4));
  };

  for (int kt = 0; kt < nk; ++kt) {
    const int s = kt % ST;
    if (tid == 0 && kt >= 1 && kt - 1 + ST < nk) {
      mb_wait(bars + 8 * (ST + (kt - 1) % ST), (uint32_t)(((kt - 1) / ST) & 1));
      issue(kt - 1 + ST);
    }
    __syncwarp();
    mb_wait(bars + 8 * s, (uint32_t)((kt / ST) & 1));
    const uint32_t aT = sbase + (uint32_t)(s * STG), bT = aT + A_BYTES;

    uint32_t aReg[2][MT][4], bReg[2][NT][2];
#pragma unroll
    for (int np = 0; np < NT; np += 2) {
      uint32_t r[4]; ldsm4(r, bT + offB(np, 0));
      bReg[0][np][0] = r[0]; bReg[0][np][1] = r[1]; bReg[0][np + 1][0] = r[2]; bReg[0][np + 1][1] = r[3];
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) ldsm4(aReg[0][mt], aT + offA(mt, 0));

#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const int cur = kk, nxt = kk ^ 1;
      if (kk == 0) {
#pragma unroll
        for (int np = 0; np < NT; np += 2) {
          uint32_t r[4]; ldsm4(r, bT + offB(np, 1));
          bReg[nxt][np][0] = r[0]; bReg[nxt][np][1] = r[1]; bReg[nxt][np + 1][0] = r[2]; bReg[nxt][np + 1][1] = r[3];
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) ldsm4(aReg[nxt][mt], aT + offA(mt, 1));
      }
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          if (kk == 0) mx8<0>(af[mt][nt], aReg[cur][mt], bReg[cur][nt][0], bReg[cur][nt][1], sA[mt], sB[nt]);
          else         mx8<1>(af[mt][nt], aReg[cur][mt], bReg[cur][nt][0], bReg[cur][nt][1], sA[mt], sB[nt]);
        }
    }
    fence_async_smem();
    __syncwarp();
    if (lane == 0) mb_arrive(bars + 8 * (ST + s));
    if (kt + 1 < nk) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) sA[mt] = sA_next[mt];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) sB[nt] = sB_next[nt];
      if (kt + 2 < nk) loadSF(kt + 2, sA_next, sB_next);
    }
  }

  __syncthreads();
  uint8_t* ew = sg + warp * WM * EPITCH;
  uint8_t* sScale = sg + NW * WM * EPITCH;
  const int colBase0 = ((t & 1) << 3) | ((t & 2) << 1);

#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const int rl0 = mt * 16 + g, rl1 = rl0 + 8;
    const int gr0 = m0 + wm * WM + rl0, gr1 = m0 + wm * WM + rl1;
    bool nfLo = false, nfHi = false;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      const float v0 = siluT(af[mt][k][0]) * af[mt][k + 4][0];
      const float v1 = siluT(af[mt][k][1]) * af[mt][k + 4][1];
      const float v2 = siluT(af[mt][k][2]) * af[mt][k + 4][2];
      const float v3 = siluT(af[mt][k][3]) * af[mt][k + 4][3];
      af[mt][k][0] = v0; af[mt][k][1] = v1; af[mt][k][2] = v2; af[mt][k][3] = v3;
      nfLo |= !(isfinite(v0) && isfinite(v1));
      nfHi |= !(isfinite(v2) && isfinite(v3));
    }
    const bool rowBad = ((gr0 < M) && nfLo) || ((gr1 < M) && nfHi);
    if (__any_sync(~0u, rowBad)) { if (lane == 0 && ovf) atomicExch(ovf, 1u); }
    float mlo = 0.f, mhi = 0.f;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
      mlo = fmaxf(mlo, fmaxf(fabsf(af[mt][k][0]), fabsf(af[mt][k][1])));
      mhi = fmaxf(mhi, fmaxf(fabsf(af[mt][k][2]), fabsf(af[mt][k][3])));
    }
    mlo = fmaxf(mlo, __shfl_xor_sync(~0u, mlo, 1));
    mlo = fmaxf(mlo, __shfl_xor_sync(~0u, mlo, 2));
    mhi = fmaxf(mhi, __shfl_xor_sync(~0u, mhi, 1));
    mhi = fmaxf(mhi, __shfl_xor_sync(~0u, mhi, 2));
    const uint32_t clo = (gr0 < M) ? ue8m0Of(mlo) : 127u;
    const uint32_t chi = (gr1 < M) ? ue8m0Of(mhi) : 127u;
    const float ilo = ue8m0Inv(clo), ihi = ue8m0Inv(chi);
    if (t == 0) {
      sScale[(wm * WM + rl0) * 2 + wn] = (uint8_t)clo;
      sScale[(wm * WM + rl1) * 2 + wn] = (uint8_t)chi;
    }
    auto storeRow = [&](int rl, int sub, float inv) {
      const uint32_t q0 = e4x2(af[mt][0][sub] * inv, af[mt][0][sub + 1] * inv);
      const uint32_t q1 = e4x2(af[mt][1][sub] * inv, af[mt][1][sub + 1] * inv);
      const uint32_t q2 = e4x2(af[mt][2][sub] * inv, af[mt][2][sub + 1] * inv);
      const uint32_t q3 = e4x2(af[mt][3][sub] * inv, af[mt][3][sub + 1] * inv);
      const uint32_t p01 = __shfl_xor_sync(~0u, (t & 1) ? q0 : q1, 1);
      const uint32_t p23 = __shfl_xor_sync(~0u, (t & 1) ? q2 : q3, 1);
      const uint32_t w0 = (t & 1) ? (p01 | (q1 << 16)) : (q0 | (p01 << 16));
      const uint32_t w1 = (t & 1) ? (p23 | (q3 << 16)) : (q2 | (p23 << 16));
      *reinterpret_cast<uint32_t*>(ew + rl * EPITCH + colBase0)      = w0;
      *reinterpret_cast<uint32_t*>(ew + rl * EPITCH + colBase0 + 16) = w1;
    };
    storeRow(rl0, 0, ilo);
    storeRow(rl1, 2, ihi);
  }
  __syncwarp();
  const int outCol0 = bn * 64 + wn * 32;
  for (int i = lane; i < WM * 2; i += 32) {
    const int r = i >> 1, c16 = i & 1;
    const int m = m0 + wm * WM + r;
    if (m < M) {
      const uint4 v = *reinterpret_cast<const uint4*>(ew + r * EPITCH + c16 * 16);
      *reinterpret_cast<uint4*>(G8 + (size_t)m * I + outCol0 + c16 * 16) = v;
    }
  }
  __syncthreads();
  for (int r = tid; r < BM; r += NW * 32) {
    sfG[(size_t)bn * Mp + m0 + r] = (uint16_t)sScale[r * 2] | ((uint16_t)sScale[r * 2 + 1] << 8);
  }
#else
  (void)tmA; (void)tmB; (void)sfA; (void)sfB; (void)G8; (void)sfG; (void)M; (void)I; (void)K; (void)Mp; (void)Np; (void)ovf;
#endif
}

template <int BN = 128, int GRP = 4>
__global__ void __launch_bounds__(128, 2)
mx8WideDownRes12K(const __grid_constant__ CUtensorMap tmA, const __grid_constant__ CUtensorMap tmB,
                  const uint16_t* __restrict__ sfA, const uint16_t* __restrict__ sfB,
                  P16* __restrict__ dst, int M, int N, int K, int Mp, int Np, unsigned* __restrict__ ovf) {
#if MX8W12_DEV
  constexpr int BM = 128, BK = 64, WM_W = 2, WN_W = 2, NW = 4, ST = 3;
  constexpr int WM = BM / WM_W, WN = BN / WN_W, MT = WM / 16, NT = WN / 8;
  constexpr int A_BYTES = BM * BK, B_BYTES = BN * BK, STG = A_BYTES + B_BYTES;
  static_assert((A_BYTES & 511) == 0 && (B_BYTES & 511) == 0 && (STG & 511) == 0, "SWIZZLE_64B 512B align");
  static_assert((size_t)512 + (size_t)ST * STG + 2 * ST * 8 == SMEM_2P, "SMEM_2P layout");
  static_assert(NW * 16 * 32 * 4 <= ST * STG, "epilogue fits");
  extern __shared__ __align__(1024) uint8_t smraw[];
  const uint32_t s0 = su(smraw);
  const uint32_t pad = (512u - (s0 & 511u)) & 511u;
  const uint32_t sbase = s0 + pad;
  uint8_t* sg = smraw + pad;
  const uint32_t bars = sbase + (uint32_t)(ST * STG);

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;
  const int gridM = (M + BM - 1) / BM, gridN = (N + BN - 1) / BN;
  const int lin = (int)blockIdx.x;
  const int grpTiles = GRP * gridN;
  const int grpId = lin / grpTiles, grpRem = lin - grpId * grpTiles;
  const int mStart = grpId * GRP, mSpan = min(GRP, gridM - mStart);
  const int bm = mStart + (grpRem % mSpan), bn = grpRem / mSpan;
  const int m0 = bm * BM, n0 = bn * BN;
  const int nk = K / BK;

  if (tid == 0) {
    for (int s = 0; s < ST; ++s) { mb_init(bars + 8 * s, 1); mb_init(bars + 8 * (ST + s), NW); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  auto issue = [&](int kt) {
    const int s = kt % ST;
    const uint32_t st = sbase + (uint32_t)(s * STG), fb = bars + (uint32_t)(8 * s);
    mb_expect(fb, STG);
    tma2(st, &tmA, fb, kt * BK, m0);
    tma2(st + A_BYTES, &tmB, fb, kt * BK, n0);
  };
  if (tid == 0) {
#pragma unroll
    for (int kt = 0; kt < ST; ++kt) if (kt < nk) issue(kt);
  }

  uint32_t sA[MT], sB[NT], sA_next[MT], sB_next[NT];
  const int rA_base = m0 + wm * WM + g + ((lane & 1) << 3);
  const int rB_base = n0 + wn * WN + g;
  auto loadSF = [&](int kb, uint32_t* dstA, uint32_t* dstB) {
    const uint16_t* pA = sfA + (size_t)kb * Mp + rA_base;
    const uint16_t* pB = sfB + (size_t)kb * Np + rB_base;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) dstA[mt] = (uint32_t)__ldg(pA + mt * 16);
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) dstB[nt] = (uint32_t)__ldg(pB + nt * 8);
  };
  loadSF(0, sA, sB);
  if (1 < nk) loadSF(1, sA_next, sB_next);

  float af[MT][NT][4];
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int j = 0; j < NT; ++j) af[i][j][0] = af[i][j][1] = af[i][j][2] = af[i][j][3] = 0.f;

  auto offA = [&](int mt, int kk) -> uint32_t {
    const int row = wm * WM + mt * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
    const int ch = kk * 2 + (lane >> 4);
    return (uint32_t)(row * 64 + ((ch ^ ((row >> 1) & 3)) << 4));
  };
  auto offB = [&](int np, int kk) -> uint32_t {
    const int row = wn * WN + np * 8 + (lane >> 4) * 8 + (lane & 7);
    const int ch = kk * 2 + ((lane >> 3) & 1);
    return (uint32_t)(row * 64 + ((ch ^ ((row >> 1) & 3)) << 4));
  };

  for (int kt = 0; kt < nk; ++kt) {
    const int s = kt % ST;
    if (tid == 0 && kt >= 1 && kt - 1 + ST < nk) {
      mb_wait(bars + 8 * (ST + (kt - 1) % ST), (uint32_t)(((kt - 1) / ST) & 1));
      issue(kt - 1 + ST);
    }
    __syncwarp();
    mb_wait(bars + 8 * s, (uint32_t)((kt / ST) & 1));
    const uint32_t aT = sbase + (uint32_t)(s * STG), bT = aT + A_BYTES;

    uint32_t aReg[2][MT][4], bReg[2][NT][2];
#pragma unroll
    for (int np = 0; np < NT; np += 2) {
      uint32_t r[4]; ldsm4(r, bT + offB(np, 0));
      bReg[0][np][0] = r[0]; bReg[0][np][1] = r[1]; bReg[0][np + 1][0] = r[2]; bReg[0][np + 1][1] = r[3];
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) ldsm4(aReg[0][mt], aT + offA(mt, 0));

#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
      const int cur = kk, nxt = kk ^ 1;
      if (kk == 0) {
#pragma unroll
        for (int np = 0; np < NT; np += 2) {
          uint32_t r[4]; ldsm4(r, bT + offB(np, 1));
          bReg[nxt][np][0] = r[0]; bReg[nxt][np][1] = r[1]; bReg[nxt][np + 1][0] = r[2]; bReg[nxt][np + 1][1] = r[3];
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) ldsm4(aReg[nxt][mt], aT + offA(mt, 1));
      }
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          if (kk == 0) mx8<0>(af[mt][nt], aReg[cur][mt], bReg[cur][nt][0], bReg[cur][nt][1], sA[mt], sB[nt]);
          else         mx8<1>(af[mt][nt], aReg[cur][mt], bReg[cur][nt][0], bReg[cur][nt][1], sA[mt], sB[nt]);
        }
    }
    fence_async_smem();
    __syncwarp();
    if (lane == 0) mb_arrive(bars + 8 * (ST + s));
    if (kt + 1 < nk) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) sA[mt] = sA_next[mt];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) sB[nt] = sB_next[nt];
      if (kt + 2 < nk) loadSF(kt + 2, sA_next, sB_next);
    }
  }

  __syncthreads();
  float* Ys = reinterpret_cast<float*>(sg) + warp * 16 * 32;
  bool bad = false;
  constexpr int Q32 = WN / 32;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
    for (int q = 0; q < Q32; ++q) {
      const int colBase = n0 + wn * WN + q * 32;
#pragma unroll
      for (int e8 = 0; e8 < 4; ++e8) {
        const int c = (e8 * 8 + 2 * t) ^ ((g & 3) << 3);
        *reinterpret_cast<float2*>(Ys + g * 32 + c)       = make_float2(af[mt][q * 4 + e8][0], af[mt][q * 4 + e8][1]);
        *reinterpret_cast<float2*>(Ys + (g + 8) * 32 + c) = make_float2(af[mt][q * 4 + e8][2], af[mt][q * 4 + e8][3]);
      }
      __syncwarp();
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const int rl = i * 4 + (lane >> 3), cl = (lane & 7) * 4;
        const int clSw = ((lane & 7) ^ ((rl & 3) << 1)) * 4;
        const int m = m0 + wm * WM + mt * 16 + rl;
        if (m < M && colBase + cl < N) {
          const float4 a4 = *reinterpret_cast<const float4*>(Ys + rl * 32 + clSw);
          uint2* dp = reinterpret_cast<uint2*>(dst + (size_t)m * N + colBase + cl);
          const uint2 cur = *dp;
          const float2 f0 = ldP16x2(&cur.x);
          const float2 f1 = ldP16x2(&cur.y);
          const float v0 = f0.x + a4.x, v1 = f0.y + a4.y, v2 = f1.x + a4.z, v3 = f1.y + a4.w;
          const P162 o0 = f2p(v0, v1);
          const P162 o1 = f2p(v2, v3);
          uint2 out2;
          memcpy(&out2.x, &o0, 4); memcpy(&out2.y, &o1, 4);
          bad |= packedP162Bad(out2.x) || packedP162Bad(out2.y);
          *dp = out2;
        }
      }
      __syncwarp();
    }
  }
  if (__any_sync(~0u, bad) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)tmA; (void)tmB; (void)sfA; (void)sfB; (void)dst; (void)M; (void)N; (void)K; (void)Mp; (void)Np; (void)ovf;
#endif
}

// ============================================================================
// HOST ENTRY POINTS
// ============================================================================
static bool encode2D_sw64(CUtensorMap* m, const void* p, int K, int rows, uint32_t boxK, uint32_t boxR) {
  auto fn = lf_tu::tmaEncoder();
  if (!fn) return false;
  const cuuint64_t dim[2] = {(uint64_t)K, (uint64_t)rows}, st[1] = {(uint64_t)K};
  const cuuint32_t box[2] = {boxK, boxR}, es[2] = {1, 1};
  return fn(m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(p), dim, st, box, es,
            CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
            CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE) == CUDA_SUCCESS;
}

bool ready() {
  cudaFuncAttributes p{}, a{};
  if (cudaFuncGetAttributes(&p, mx8w12ProbeK) != cudaSuccess || p.maxThreadsPerBlock != 32) {
    (void)cudaGetLastError();
    return false;
  }
  if (!lf_tu::tmaEncoder()) return false;
  auto k1_384 = mx8Wide1PassK<384,  64, 4, 3, 1>;
  auto k2_up  = mx8WideUpSwiglu12K<4>;
  auto k2_dn  = mx8WideDownRes12K<128, 4>;
  if (cudaFuncGetAttributes(&a, k1_384) != cudaSuccess ||
      cudaFuncGetAttributes(&a, k2_up)  != cudaSuccess || cudaFuncGetAttributes(&a, k2_dn)  != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (cudaFuncSetAttribute(k1_384, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_1P_384) != cudaSuccess ||
      cudaFuncSetAttribute(k2_up,  cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_2P)     != cudaSuccess ||
      cudaFuncSetAttribute(k2_dn,  cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_2P)     != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}

void pack1P(const half* W1, const half* W2, uint8_t* w1_8, uint4* sf1, uint8_t* w2_8, uint32_t* sf2,
            int C, int I, unsigned* ovf, cudaStream_t stream) {
  if (C != 384) return;
  const size_t n1 = sf1Count1P(C, I);
  const size_t n2 = sf2Count1P(C, I);
  packW1_1PK<<<(unsigned)((n1 + 255) / 256), 256, 0, stream>>>(W1, w1_8, sf1, C, I, ovf);
  packW2_1PK<384><<<(unsigned)((n2 + 255) / 256), 256, 0, stream>>>(W2, w2_8, sf2, I, ovf);
}

void pack2P(const half* W1, const half* W2, uint8_t* w1_8, uint16_t* sf1, uint8_t* w2_8, uint16_t* sf2,
            int C, int I, unsigned* ovf, cudaStream_t stream) {
  const int Np1 = 2 * I;
  const int Np2 = (C + 127) & ~127;
  const size_t n1 = (size_t)Np1 * (size_t)(C / 64);
  const size_t n2 = (size_t)Np2 * (size_t)(I / 64);
  packW1_2PK<<<(unsigned)((n1 + 255) / 256), 256, 0, stream>>>(W1, w1_8, sf1, C, I, Np1, ovf);
  packW2_2PK<<<(unsigned)((n2 + 255) / 256), 256, 0, stream>>>(W2, w2_8, sf2, I, C, Np2, ovf);
}

bool launch1P(const float* x, float* dst, const float* lnScale, const float* lnOffset,
              const uint8_t* w1_8, const uint4* sf1, const uint8_t* w2_8, const uint32_t* sf2,
              size_t rows, int C, int I, unsigned* ovf, cudaStream_t stream) {
  if (rows == 0 || C != 384 || I <= 0 || (I % 64) != 0) return false;
  CUtensorMap tmW1, tmW2;
  if (!encode2D_sw64(&tmW1, w1_8, C, 2 * I, 64u, 128u) ||
      !encode2D_sw64(&tmW2, w2_8, I, C, 64u, 128u))
    return false;
  const P16* xp = reinterpret_cast<const P16*>(x);
  P16* dp = reinterpret_cast<P16*>(dst);
  const unsigned grid = (unsigned)((rows + 63) / 64);
  mx8Wide1PassK<384, 64, 4, 3, 1><<<grid, 256, SMEM_1P_384, stream>>>(
      tmW1, tmW2, sf1, sf2, xp, dp, lnScale, lnOffset, rows, I, ovf);
  return true;
}

bool launch2P(const float* x, float* dst, const float* lnScale, const float* lnOffset,
              const uint8_t* w1_8, const uint16_t* sf1, const uint8_t* w2_8, const uint16_t* sf2,
              uint8_t* X8, uint16_t* sfX, uint8_t* G8, uint16_t* sfG,
              size_t rows, size_t chunkRows, int C, int I, unsigned* ovf, cudaStream_t stream) {
  if (rows == 0 || chunkRows == 0 || I <= 0 || (I % 64) != 0) return false;
  if (C != 320 && C != 384 && C != 448 && C != 512) return false;
  CUtensorMap tmW1, tmW2;
  if (!encode2D_sw64(&tmW1, w1_8, C, 2 * I, 64u, 128u) ||
      !encode2D_sw64(&tmW2, w2_8, I, C, 64u, 128u))
    return false;

  const P16* xBase = reinterpret_cast<const P16*>(x);
  P16* dBase = reinterpret_cast<P16*>(dst);
  const int Np1 = 2 * I;
  const int Np2 = (C + 127) & ~127;
  const int gridNUp = I / 64;
  const int gridNDn = (C + 127) / 128;

  // Pre-encode both full-chunk and tail-chunk TMA maps before launching any chunk so an encode failure
  // cannot leave dst partially updated before returning false.
  const size_t fullR = std::min(rows, chunkRows);
  const size_t tailR = rows % chunkRows;
  CUtensorMap tmXFull{}, tmGFull{}, tmXTail{}, tmGTail{};
  if (!encode2D_sw64(&tmXFull, X8, C, (int)fullR, 64u, 128u) ||
      !encode2D_sw64(&tmGFull, G8, I, (int)fullR, 64u, 128u))
    return false;
  if (tailR > 0 && tailR != fullR) {
    if (!encode2D_sw64(&tmXTail, X8, C, (int)tailR, 64u, 128u) ||
        !encode2D_sw64(&tmGTail, G8, I, (int)tailR, 64u, 128u))
      return false;
  }
  for (size_t r0 = 0; r0 < rows; r0 += chunkRows) {
    const int r = (int)std::min(chunkRows, rows - r0);
    const int rp = (r + 127) & ~127;
    const CUtensorMap& tmX = ((size_t)r == fullR) ? tmXFull : tmXTail;
    const CUtensorMap& tmG = ((size_t)r == fullR) ? tmGFull : tmGTail;
    const P16* xr = xBase + r0 * (size_t)C;
    P16* dr = dBase + r0 * (size_t)C;
    const unsigned lnGrid = (unsigned)((rp + 7) / 8);
    if (C == 320)      lnQuantWide12K<320><<<lnGrid, 256, 0, stream>>>(xr, X8, sfX, lnScale, lnOffset, r, rp, ovf);
    else if (C == 384) lnQuantWide12K<384><<<lnGrid, 256, 0, stream>>>(xr, X8, sfX, lnScale, lnOffset, r, rp, ovf);
    else if (C == 448) lnQuantWide12K<448><<<lnGrid, 256, 0, stream>>>(xr, X8, sfX, lnScale, lnOffset, r, rp, ovf);
    else               lnQuantWide12K<512><<<lnGrid, 256, 0, stream>>>(xr, X8, sfX, lnScale, lnOffset, r, rp, ovf);

    const unsigned gridUp = (unsigned)((rp / 128) * gridNUp);
    mx8WideUpSwiglu12K<4><<<gridUp, 128, SMEM_2P, stream>>>(
        tmX, tmW1, sfX, sf1, G8, sfG, r, I, C, rp, Np1, ovf);

    const unsigned gridDn = (unsigned)((rp / 128) * gridNDn);
    mx8WideDownRes12K<128, 4><<<gridDn, 128, SMEM_2P, stream>>>(
        tmG, tmW2, sfG, sf2, dr, r, C, I, rp, Np2, ovf);
  }
  return true;
}

}  // namespace mx8w12
#endif

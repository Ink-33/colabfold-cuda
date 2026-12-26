// mx8triin12_tu.cu - GeForce/Spark Blackwell (sm_120a / sm_121a) L2-chunked 2-pass MXFP8 wide Triangle Input
// (C in {256, 320, 384, 448, 512}, T2=half). Guarded strictly by #if defined(__CUDA_ARCH_FEAT_SM120_ALL) ||
// defined(__CUDA_ARCH_FEAT_SM121_ALL) so multi-arch builds (sm_75..121a) compile clean with zero warnings and zero spills.
#include "mx8triin12.h"
#if LF_MXFP8_TRIIN_SM12
#include <cmath>
#include <cstring>
#include "pair16.h"
#include "tu_common.cuh"

namespace mx8ti12 {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
#define MX8TI12_DEV 1
static __global__ void __launch_bounds__(32) mx8ti12ProbeK() {}
#else
#define MX8TI12_DEV 0
static __global__ void mx8ti12ProbeK() {}
#endif

using F8 = __nv_fp8_e4m3;

static_assert((A_BYTES & 511u) == 0 && (B_BYTES & 511u) == 0 && (STG_BYTES & 511u) == 0, "SWIZZLE_64B 512B alignment law");
static_assert(SMEM <= 50176, "2-CTA/SM sm_120 SMEM budget");
static_assert((size_t)4 * 2 * 16 * 80 <= (size_t)3 * STG_BYTES, "a/b epilogue SMEM overlay fits");
static_assert((size_t)4 * 16 * 72 * 2 <= (size_t)3 * STG_BYTES, "t2 epilogue SMEM overlay fits");

__device__ __forceinline__ uint32_t ue8m0Of(float amax) {
  uint32_t u;
  memcpy(&u, &amax, 4);
  const int code = (int)((u >> 23) & 0xFFu) - 8 + ((u & 0x7FFFFFu) > 0x600000u);
  return (uint32_t)(code < 1 ? 1 : code > 253 ? 253 : code);
}

__device__ __forceinline__ float ue8m0Inv(uint32_t code) {
  const uint32_t b = (254u - code) << 23;
  float f;
  memcpy(&f, &b, 4);
  return f;
}

#if MX8TI12_DEV
__device__ __forceinline__ float sigmH(float x) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
  return fmaf(0.5f, t, 0.5f);
}
__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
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
  asm volatile("{\n .reg .pred P1;\n L:\n mbarrier.try_wait.parity.shared::cta.b64 P1, [%0], %1;\n @P1 bra D;\n bra L;\n D:\n }\n"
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
__device__ __forceinline__ uint32_t e4x2(float a, float b) {
  return (uint32_t)__nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
}
#endif

// One-time weight packer: Wp[C, 2C], Wgate[C, 2C], Wgl[C, C] -> MXFP8 w8[ntot*128, C] + sfW[ntot, C/64, 128] uint16.
// KITE law: elementwise !isfinite checked across all 32 inputs independent of fmaxf. Zero stack/spills.
static __global__ void __launch_bounds__(256)
packTriInMx8K(const half* __restrict__ Wp, const half* __restrict__ Wgate, const half* __restrict__ Wgl,
              uint8_t* __restrict__ w8, uint16_t* __restrict__ sfW, int C, unsigned* __restrict__ ovf) {
#if MX8TI12_DEV
  const int NAB = C >> 5, NT2 = (C + 127) >> 7, NTOT = NAB + NT2, NK64 = C >> 6;
  const int nRows = NTOT * 128;
  const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (idx >= nRows * NK64) return;
  const int rowTot = idx % nRows, kb = idx / nRows;
  const int t = rowTot >> 7, cl = rowTot & 127;
  uint8_t* dst = w8 + (size_t)rowTot * C + kb * 64;
  const size_t sfIdx = ((size_t)t * NK64 + kb) * 128 + cl;

  bool colLive = true;
  const half* srcBase = nullptr;
  int srcLd = 0, srcCol = 0;
  if (t < NAB) {
    const int seg = cl >> 5, i = cl & 31;
    srcBase = (seg & 1) ? Wgate : Wp;
    srcLd = 2 * C;
    srcCol = t * 64 + (seg >> 1) * 32 + i;
  } else {
    srcCol = (t - NAB) * 128 + cl;
    if (srcCol >= C) colLive = false;
    srcBase = Wgl;
    srcLd = C;
  }
  if (!colLive) {
    for (int k = 0; k < 64; ++k) dst[k] = 0;
    sfW[sfIdx] = 0x7F7Fu;
    return;
  }
  uint16_t sfPair = 0;
  for (int sub = 0; sub < 2; ++sub) {
    const int k0 = kb * 64 + sub * 32;
    bool bad = false;
    for (int i = 0; i < 32; ++i) {
      const float v = __half2float(srcBase[(size_t)(k0 + i) * srcLd + srcCol]);
      bad |= !isfinite(v);
    }
    if (bad && ovf) atomicExch(ovf, 1u);
    float am = 0.f;
    for (int i = 0; i < 32; ++i) {
      const float v = __half2float(srcBase[(size_t)(k0 + i) * srcLd + srcCol]);
      am = fmaxf(am, fabsf(v));
    }
    const uint32_t code = ue8m0Of(am);
    const float inv = ue8m0Inv(code);
    for (int i = 0; i < 32; ++i) {
      const float v = __half2float(srcBase[(size_t)(k0 + i) * srcLd + srcCol]);
      dst[sub * 32 + i] = (uint8_t)__nv_cvt_float_to_fp8(v * inv, __NV_SATFINITE, __NV_E4M3);
    }
    sfPair |= (uint16_t)(code << (8 * sub));
  }
  sfW[sfIdx] = sfPair;
#else
  (void)Wp; (void)Wgate; (void)Wgl; (void)w8; (void)sfW; (void)C; (void)ovf;
#endif
}

// Pass 1: Fused FP32 LayerNorm + KITE pre-fmaxf !isfinite + per-32 UE8M0 MXFP8 quantization into L2-hot x8 [cnt, C].
// Supports both BF16 (PAIR16) and FP32 pair inputs, TR=false (outgoing) and TR=true (incoming).
template <int C, bool TR, class PT>
static __global__ void __launch_bounds__(256, 4)
lnQuantPlaneMx8K(const float* __restrict__ pairRaw, uint8_t* __restrict__ x8, uint16_t* __restrict__ sfX,
                 const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
                 int n, int np, size_t qBase, int cnt, int cntPad, unsigned* __restrict__ ovf) {
#if MX8TI12_DEV
  constexpr int NK64 = C / 64;
  const int loc = (int)(blockIdx.x * 8 + (threadIdx.x >> 5));
  const int lane = (int)(threadIdx.x & 31);
  if (loc >= cntPad) return;
  if (loc >= cnt) {
    if (lane == 0) {
#pragma unroll
      for (int kb = 0; kb < NK64; ++kb) sfX[(size_t)kb * cntPad + loc] = 0x7F7Fu;
    }
    return;
  }
  const size_t q = qBase + (size_t)loc;
  const size_t pp = (size_t)np * np;
  bool real = false;
  size_t pr = 0;
  if (q < pp) {
    const unsigned u = (unsigned)q, iq = u / (unsigned)np, jq = u - iq * (unsigned)np;
    const unsigned ii = TR ? jq : iq, jj = TR ? iq : jq;
    real = (ii < (unsigned)n && jj < (unsigned)n);
    if (real) pr = (size_t)ii * n + jj;
  }
  float v0[NK64], v1[NK64], sum = 0.f;
  if (real) {
    if constexpr (std::is_same_v<PT, P16>) {
      const uint32_t* xp = reinterpret_cast<const uint32_t*>(reinterpret_cast<const P16*>(pairRaw) + pr * (size_t)C);
#pragma unroll
      for (int kb = 0; kb < NK64; ++kb) {
        const uint32_t raw = __ldg(xp + kb * 32 + lane);
        const float2 f = p2f(*reinterpret_cast<const P162*>(&raw));
        v0[kb] = f.x; v1[kb] = f.y;
        sum += f.x + f.y;
      }
    } else {
      const float2* xp = reinterpret_cast<const float2*>(pairRaw + pr * (size_t)C);
#pragma unroll
      for (int kb = 0; kb < NK64; ++kb) {
        const float2 f = __ldg(xp + kb * 32 + lane);
        v0[kb] = f.x; v1[kb] = f.y;
        sum += f.x + f.y;
      }
    }
  } else {
#pragma unroll
    for (int kb = 0; kb < NK64; ++kb) { v0[kb] = 0.f; v1[kb] = 0.f; }
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) sum += __shfl_xor_sync(~0u, sum, o);
  const float mean = sum * (1.f / (float)C);
  float var = 0.f;
#pragma unroll
  for (int kb = 0; kb < NK64; ++kb) {
    const float d0 = v0[kb] - mean, d1 = v1[kb] - mean;
    v0[kb] = d0; v1[kb] = d1;
    var = fmaf(d0, d0, var);
    var = fmaf(d1, d1, var);
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) var += __shfl_xor_sync(~0u, var, o);
  const float inv = (var == 0.f && isfinite(mean)) ? 0.f : rsqrtf(var * (1.f / (float)C) + 1e-5f);
  uint8_t* dstRow = x8 + (size_t)loc * C;
#pragma unroll
  for (int kb = 0; kb < NK64; ++kb) {
    const int c = kb * 64 + lane * 2;
    const float2 s2 = __ldg(reinterpret_cast<const float2*>(lnScale + c));
    const float2 o2 = __ldg(reinterpret_cast<const float2*>(lnOffset + c));
    const float y0 = fmaf(v0[kb] * inv, s2.x, o2.x);
    const float y1 = fmaf(v1[kb] * inv, s2.y, o2.y);
    // KITE LAW: elementwise !isfinite strictly BEFORE fmaxf reduction (live mask `real`)
    const bool bad = real && !(isfinite(y0) && isfinite(y1));
    if (__any_sync(~0u, bad) && lane == 0 && ovf) atomicExch(ovf, 1u);
    float m = fmaxf(fabsf(y0), fabsf(y1));
    m = fmaxf(m, __shfl_xor_sync(~0u, m, 1));
    m = fmaxf(m, __shfl_xor_sync(~0u, m, 2));
    m = fmaxf(m, __shfl_xor_sync(~0u, m, 4));
    m = fmaxf(m, __shfl_xor_sync(~0u, m, 8));
    const uint32_t code = ue8m0Of(m);
    const float invS = ue8m0Inv(code);
    const uint32_t q16 = e4x2(y0 * invS, y1 * invS);
    const uint32_t peer = __shfl_xor_sync(~0u, q16, 1);
    if ((lane & 1) == 0) *reinterpret_cast<uint32_t*>(dstRow + c) = q16 | (peer << 16);
    const uint32_t c0 = __shfl_sync(~0u, code, 0), c1 = __shfl_sync(~0u, code, 16);
    if (lane == 0) sfX[(size_t)kb * cntPad + loc] = (uint16_t)(c0 | (c1 << 8));
  }
#else
  (void)pairRaw; (void)x8; (void)sfX; (void)lnScale; (void)lnOffset;
  (void)n; (void)np; (void)qBase; (void)cnt; (void)cntPad; (void)ovf;
#endif
}

// Pass 2: 2-CTA/SM 128x128x64 2D-TMA SWIZZLE_64B MXFP8 GEMM + Fused Gate/Mask/Transpose Epilogue (T2=half).
// Full-sector coalesced epilogue: 64 B/ch (4x uint4) for a8/b8, 128 B/row (8x uint4) for t2.
template <int C, bool TR>
static __global__ void __launch_bounds__(128, 2)
mx8TriInGemm2PK(const __grid_constant__ CUtensorMap tmX, const __grid_constant__ CUtensorMap tmW,
                const uint16_t* __restrict__ sfX, const uint16_t* __restrict__ sfW,
                const float* __restrict__ mask, F8* __restrict__ a8, F8* __restrict__ b8, half* __restrict__ t2,
                int n, int np, size_t cs, size_t qBase, int cntPad, int liveAb, unsigned* __restrict__ ovf) {
#if MX8TI12_DEV
  constexpr int NK64 = C / 64, NAB = C / 32, ST = 3, NW = 4, WM = 64, MT = 4, NT = 8;
  extern __shared__ __align__(512) uint8_t smraw[];
  const uint32_t s0 = su(smraw);
  const uint32_t pad = (512u - (s0 & 511u)) & 511u;
  const uint32_t sbase = s0 + pad;
  uint8_t* sg = smraw + pad;
  const uint32_t bars = sbase + (uint32_t)(ST * STG_BYTES);

  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp >> 1, wn = warp & 1;
  const int ti = (int)blockIdx.x;
  const int t = (ti < liveAb) ? ti : (NAB + (ti - liveAb));
  const int loc0 = (int)blockIdx.y * 128;
  const size_t row0 = qBase + (size_t)loc0;
  const size_t pp = (size_t)np * np;

  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < ST; ++s) {
      mb_init(bars + 8 * s, 1);
      mb_init(bars + 8 * (ST + s), NW);
    }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();

  auto issue = [&](int kb) {
    const int s = kb % ST;
    const uint32_t st = sbase + (uint32_t)(s * STG_BYTES), fb = bars + (uint32_t)(8 * s);
    mb_expect(fb, STG_BYTES);
    tma2(st, &tmX, fb, kb * 64, loc0);
    tma2(st + A_BYTES, &tmW, fb, kb * 64, t * 128);
  };
  if (tid == 0) {
#pragma unroll
    for (int kb = 0; kb < ST; ++kb) if (kb < NK64) issue(kb);
  }

  float msk[MT][2];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      float mv = 0.f;
      if (ti < liveAb) {
        const size_t q = row0 + (size_t)(wm * WM + mt * 16 + g + h * 8);
        if (q < pp) {
          const unsigned u = (unsigned)q, iq = u / (unsigned)np, jq = u - iq * (unsigned)np;
          const unsigned ii = TR ? jq : iq, jj = TR ? iq : jq;
          if (ii < (unsigned)n && jj < (unsigned)n) mv = mask ? mask[(size_t)ii * n + jj] : 1.f;
        }
      }
      msk[mt][h] = mv;
    }

  float af[MT][NT][4];
#pragma unroll
  for (int i = 0; i < MT; ++i)
#pragma unroll
    for (int j = 0; j < NT; ++j) af[i][j][0] = af[i][j][1] = af[i][j][2] = af[i][j][3] = 0.f;

  auto offA = [&](int mt, int kk) -> uint32_t {
    const int row = wm * WM + mt * 16 + ((lane >> 3) & 1) * 8 + (lane & 7);
    const int ch16 = kk * 2 + (lane >> 4);
    return (uint32_t)(row * 64 + ((ch16 ^ ((row >> 1) & 3)) << 4));
  };
  auto offB = [&](int np_, int kk) -> uint32_t {
    const int row = wn * 64 + np_ * 8 + (lane >> 4) * 8 + (lane & 7);
    const int ch16 = kk * 2 + ((lane >> 3) & 1);
    return (uint32_t)(row * 64 + ((ch16 ^ ((row >> 1) & 3)) << 4));
  };

  const int rA0 = loc0 + wm * WM + g + ((lane & 1) << 3);
  const int rB0 = wn * 64 + g;
  uint32_t sA[MT], sB[NT], sA_next[MT], sB_next[NT];
  auto loadSF = [&](int kb, uint32_t* dA, uint32_t* dB) {
    const uint16_t* pA = sfX + (size_t)kb * cntPad + rA0;
    const uint16_t* pB = sfW + ((size_t)t * NK64 + kb) * 128 + rB0;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) dA[mt] = (uint32_t)__ldg(pA + mt * 16);
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) dB[nt] = (uint32_t)__ldg(pB + nt * 8);
  };
  loadSF(0, sA, sB);
  if (1 < NK64) loadSF(1, sA_next, sB_next);

  for (int kb = 0; kb < NK64; ++kb) {
    const int s = kb % ST;
    if (tid == 0 && kb >= 1 && kb - 1 + ST < NK64) {
      mb_wait(bars + 8 * (ST + (kb - 1) % ST), (uint32_t)(((kb - 1) / ST) & 1));
      issue(kb - 1 + ST);
    }
    __syncwarp();
    mb_wait(bars + 8 * s, (uint32_t)((kb / ST) & 1));
    const uint32_t aT = sbase + (uint32_t)(s * STG_BYTES), bT = aT + A_BYTES;
    uint32_t bReg[NT][2];
    uint32_t aReg[2][4];
#pragma unroll
    for (int kk = 0; kk < 2; ++kk) {
#pragma unroll
      for (int np_ = 0; np_ < NT; np_ += 2) {
        uint32_t r[4];
        ldsm4(r, bT + offB(np_, kk));
        bReg[np_][0] = r[0]; bReg[np_][1] = r[1];
        bReg[np_ + 1][0] = r[2]; bReg[np_ + 1][1] = r[3];
      }
      ldsm4(aReg[0], aT + offA(0, kk));
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const int cur = mt & 1, nxt = cur ^ 1;
        if (mt + 1 < MT) ldsm4(aReg[nxt], aT + offA(mt + 1, kk));
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          if (kk == 0) mx8<0>(af[mt][nt], aReg[cur], bReg[nt][0], bReg[nt][1], sA[mt], sB[nt]);
          else         mx8<1>(af[mt][nt], aReg[cur], bReg[nt][0], bReg[nt][1], sA[mt], sB[nt]);
        }
      }
    }
    fence_async_smem();
    __syncwarp();
    if (lane == 0) mb_arrive(bars + 8 * (ST + s));
    if (kb + 1 < NK64) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) sA[mt] = sA_next[mt];
#pragma unroll
      for (int nt = 0; nt < NT; ++nt) sB[nt] = sB_next[nt];
      if (kb + 2 < NK64) loadSF(kb + 2, sA_next, sB_next);
    }
  }

  __syncthreads();
  bool badEpi = false;
  if (ti < liveAb) {
    // 64-byte full-sector coalesced a8/b8 stores: 16 ch x 64 rows buffered in overlay SMEM (LDT=80).
    constexpr int LDT = 80;
    uint8_t* Ta = sg + warp * (2 * 16 * LDT);
    uint8_t* Tb = Ta + 16 * LDT;
    const int chBase = t * 32 + wn * 16;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int r0 = mt * 16 + g;
      const size_t q0 = row0 + (size_t)(wm * WM + r0);
      const bool live0 = (q0 < pp), live1 = (q0 + 8 < pp);
      const float m0 = msk[mt][0], m1 = msk[mt][1];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int ch = j * 4 + tig;
        const float* pv = af[mt][j];
        const float* gv = af[mt][j + 4];
        const float va0 = pv[0] * sigmH(gv[0]) * m0, vb0 = pv[1] * sigmH(gv[1]) * m0;
        const float va1 = pv[2] * sigmH(gv[2]) * m1, vb1 = pv[3] * sigmH(gv[3]) * m1;
        if (live0) badEpi |= !(isfinite(va0) && isfinite(vb0));
        if (live1) badEpi |= !(isfinite(va1) && isfinite(vb1));
        Ta[ch * LDT + r0]     = (uint8_t)__nv_cvt_float_to_fp8(va0, __NV_SATFINITE, __NV_E4M3);
        Tb[ch * LDT + r0]     = (uint8_t)__nv_cvt_float_to_fp8(vb0, __NV_SATFINITE, __NV_E4M3);
        Ta[ch * LDT + r0 + 8] = (uint8_t)__nv_cvt_float_to_fp8(va1, __NV_SATFINITE, __NV_E4M3);
        Tb[ch * LDT + r0 + 8] = (uint8_t)__nv_cvt_float_to_fp8(vb1, __NV_SATFINITE, __NV_E4M3);
      }
    }
    __syncwarp();
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const int idx = lane + 32 * i, chl = idx >> 2, r16 = (idx & 3) * 16;
      const size_t q = row0 + (size_t)(wm * WM + r16);
      if (q < cs) {
        const size_t at = (size_t)(chBase + chl) * cs + q;
        *reinterpret_cast<uint4*>(a8 + at) = *reinterpret_cast<const uint4*>(Ta + chl * LDT + r16);
        *reinterpret_cast<uint4*>(b8 + at) = *reinterpret_cast<const uint4*>(Tb + chl * LDT + r16);
      }
    }
  } else {
    // 128-byte full-cacheline coalesced t2 half stores: 16 rows x 64 halfs buffered per mt in overlay SMEM (LDO=72).
    const int cBase = (t - NAB) * 128 + wn * 64;
    if (cBase < C) {
      constexpr int LDO = 72;
      half* Os = reinterpret_cast<half*>(sg) + (size_t)warp * (16 * LDO);
      const int c8 = (lane & 7) * 8, rL = lane >> 3;
      auto t2Row = [&](size_t q) -> size_t {
        if constexpr (!TR) return q;
        const unsigned u = (unsigned)q, iq = u / (unsigned)np;
        return (size_t)(u - iq * (unsigned)np) * (unsigned)np + iq;
      };
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const size_t qBaseMt = row0 + (size_t)(wm * WM + mt * 16);
        const bool live0 = (qBaseMt + g < pp), live1 = (qBaseMt + g + 8 < pp);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          const int col = j * 8 + tig * 2;
          const float* fv = af[mt][j];
          const __half2 h0 = __floats2half2_rn(fv[0], fv[1]);
          const __half2 h1 = __floats2half2_rn(fv[2], fv[3]);
          uint32_t u0, u1;
          memcpy(&u0, &h0, 4);
          memcpy(&u1, &h1, 4);
          if (live0) badEpi |= ((u0 & 0x7C00u) == 0x7C00u) || ((u0 & 0x7C000000u) == 0x7C000000u);
          if (live1) badEpi |= ((u1 & 0x7C00u) == 0x7C00u) || ((u1 & 0x7C000000u) == 0x7C000000u);
          *reinterpret_cast<__half2*>(Os + g * LDO + col) = h0;
          *reinterpret_cast<__half2*>(Os + (g + 8) * LDO + col) = h1;
        }
        __syncwarp();
        if (cBase + c8 < C) {
#pragma unroll
          for (int k = 0; k < 4; ++k) {
            const int rr = k * 4 + rL;
            const size_t q = qBaseMt + (size_t)rr;
            if (q < pp)
              *reinterpret_cast<uint4*>(t2 + t2Row(q) * (size_t)C + cBase + c8) =
                  *reinterpret_cast<const uint4*>(Os + rr * LDO + c8);
          }
        }
        if (mt < MT - 1) __syncwarp();
      }
    }
  }
  if (__any_sync(~0u, badEpi) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)tmX; (void)tmW; (void)sfX; (void)sfW; (void)mask; (void)a8; (void)b8; (void)t2;
  (void)n; (void)np; (void)cs; (void)qBase; (void)cntPad; (void)liveAb; (void)ovf;
#endif
}

static bool encode2D(CUtensorMap* out, const uint8_t* ptr, int cols, int rows) {
  if (!ptr || (((uintptr_t)ptr) & 15) != 0 || cols <= 0 || (cols & 15) != 0 || rows <= 0) return false;
  const cuuint64_t dims[2] = { (cuuint64_t)cols, (cuuint64_t)rows };
  const cuuint64_t strides[1] = { (cuuint64_t)cols };
  const cuuint32_t box[2] = { 64u, 128u };
  const cuuint32_t elem[2] = { 1u, 1u };
  const CUresult r = lf_tu::tmaEncoder()(
      out, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<uint8_t*>(ptr), dims, strides, box, elem,
      CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_64B,
      CU_TENSOR_MAP_L2_PROMOTION_L2_128B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  return r == CUDA_SUCCESS;
}

template <int C>
static bool prepWidth() {
  cudaFuncAttributes a{};
  auto k0 = mx8TriInGemm2PK<C, false>;
  auto k1 = mx8TriInGemm2PK<C, true>;
  if (cudaFuncGetAttributes(&a, k0) != cudaSuccess || cudaFuncGetAttributes(&a, k1) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (cudaFuncSetAttribute(k0, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM) != cudaSuccess ||
      cudaFuncSetAttribute(k1, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}

bool ready() {
  cudaFuncAttributes p{};
  if (cudaFuncGetAttributes(&p, mx8ti12ProbeK) != cudaSuccess || p.maxThreadsPerBlock != 32) {
    (void)cudaGetLastError();
    return false;
  }
  if (!lf_tu::tmaEncoder()) return false;
  return prepWidth<256>() && prepWidth<320>() && prepWidth<384>() && prepWidth<448>() && prepWidth<512>();
}

bool encodeWeightMap(CUtensorMap* out, const uint8_t* w8, int C) {
  const int ntot = (C >> 5) + ((C + 127) >> 7);
  return encode2D(out, w8, C, ntot * 128);
}

void packWeights(const half* Wp, const half* Wgate, const half* Wgl,
                 uint8_t* w8, uint16_t* sfW, int C, unsigned* ovf, cudaStream_t stream) {
  const int ntot = (C >> 5) + ((C + 127) >> 7);
  const int nk64 = C >> 6;
  const int total = ntot * 128 * nk64;
  if (total <= 0) return;
  packTriInMx8K<<<(unsigned)((total + 255) / 256), 256, 0, stream>>>(Wp, Wgate, Wgl, w8, sfW, C, ovf);
}

template <int C, bool TR>
static bool launchWidth(bool pairBf16, const float* pair, const float* mask,
                        const float* lnScale, const float* lnOffset,
                        const CUtensorMap& tmW, const uint16_t* sfW,
                        uint8_t* x8, uint16_t* sfX, int rChunk,
                        F8* a8, F8* b8, half* t2,
                        int n, int np, size_t cs, int liveAb, unsigned* ovf, cudaStream_t stream) {
  constexpr int NT2 = (C + 127) / 128;
  const int ntLive = liveAb + NT2;
  CUtensorMap tmXFull{};
  bool hasFull = false;
  for (size_t q0 = 0; q0 < cs; q0 += (size_t)rChunk) {
    const int cnt = (int)std::min<size_t>((size_t)rChunk, cs - q0);
    const int cntPad = (cnt + 127) & ~127;
    if (pairBf16) {
      lnQuantPlaneMx8K<C, TR, P16><<<(unsigned)((cntPad + 7) / 8), 256, 0, stream>>>(
          pair, x8, sfX, lnScale, lnOffset, n, np, q0, cnt, cntPad, ovf);
    } else {
      lnQuantPlaneMx8K<C, TR, float><<<(unsigned)((cntPad + 7) / 8), 256, 0, stream>>>(
          pair, x8, sfX, lnScale, lnOffset, n, np, q0, cnt, cntPad, ovf);
    }
    CUtensorMap tmXTail{};
    const CUtensorMap* tmXPtr = &tmXFull;
    if (cnt == rChunk) {
      if (!hasFull) {
        if (!encode2D(&tmXFull, x8, C, cnt)) return false;
        hasFull = true;
      }
    } else {
      if (!encode2D(&tmXTail, x8, C, cnt)) return false;
      tmXPtr = &tmXTail;
    }
    mx8TriInGemm2PK<C, TR><<<dim3((unsigned)ntLive, (unsigned)(cntPad / 128)), 128, SMEM, stream>>>(
        *tmXPtr, tmW, sfX, sfW, mask, a8, b8, t2, n, np, cs, q0, cntPad, liveAb, ovf);
  }
  return true;
}

bool launch(bool pairBf16, bool tr, int C,
            const float* pair, const float* mask, const float* lnScale, const float* lnOffset,
            const CUtensorMap* tmW, const uint16_t* sfW,
            uint8_t* x8, uint16_t* sfX, int rChunk,
            F8* a8, F8* b8, half* t2,
            int n, int np, size_t cs, int liveAb, unsigned* ovf, cudaStream_t stream) {
  if (!tmW) return false;
  auto go = [&](auto cTag) -> bool {
    constexpr int CC = decltype(cTag)::value;
    if (tr) return launchWidth<CC, true>(pairBf16, pair, mask, lnScale, lnOffset, *tmW, sfW, x8, sfX, rChunk, a8, b8, t2, n, np, cs, liveAb, ovf, stream);
    return launchWidth<CC, false>(pairBf16, pair, mask, lnScale, lnOffset, *tmW, sfW, x8, sfX, rChunk, a8, b8, t2, n, np, cs, liveAb, ovf, stream);
  };
  switch (C) {
    case 256: return go(std::integral_constant<int, 256>{});
    case 320: return go(std::integral_constant<int, 320>{});
    case 384: return go(std::integral_constant<int, 384>{});
    case 448: return go(std::integral_constant<int, 448>{});
    case 512: return go(std::integral_constant<int, 512>{});
    default:  return false;
  }
}
}  // namespace mx8ti12
#endif

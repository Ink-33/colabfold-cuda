// mx8trans12_tu.cu - GeForce/Spark Blackwell (sm_120a / sm_121a) MXFP8 fused SwiGLU pair transition (C=128, I%32==0).
// Uses mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0
// (977.6 TF peak, native FP32 accumulation, 4x the f16.f32 pipe of default-mode fusedTransitionK).
// Guarded strictly by #if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL) so multi-arch builds stay 100% clean.
#include "mx8trans12.h"
#if LF_MXFP8_TRANS_SM12
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cmath>
#include <cstring>
#include <type_traits>
#include "pair16.h"

namespace mx8tr12 {
enum : int {
  WARPS = 8, NTH = 32 * WARPS, R = 16 * WARPS,
  OFF_W1A = 0, OFF_W1B = 4096, OFF_W2 = 8192, OFF_S1A = 12288, OFF_S1B = 12416, OFF_S2 = 12544,
  XLD = 32, XW_BYTES = WARPS * 16 * XLD * 4, SX_BYTES = WARPS * 16 * 4, YLD = 32, NST = 3
};
static_assert(STG == 12672 && OFF_S2 + 128 == STG && NST * STG == SMEM && SMEM <= 50176, "smem layout");
static_assert(STG + XW_BYTES + SX_BYTES <= SMEM && WARPS * 16 * YLD * 4 <= 2 * STG, "overlay layout");

#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
#define MX8TR12_DEV 1
static __global__ void __launch_bounds__(32) mx8tr12ProbeK() {}
#else
#define MX8TR12_DEV 0
static __global__ void mx8tr12ProbeK() {}
#endif

__device__ __forceinline__ int sw64(int n, int k) {
  const int kk = k & 63;
  return (k >> 6) * 2048 + n * 64 + ((((kk >> 4) ^ (n >> 1)) & 3) << 4) + (kk & 15);
}
__device__ __forceinline__ int sw32(int n, int k) {
  return n * 32 + ((((k >> 4) ^ (n >> 2)) & 1) << 4) + (k & 15);
}
// GEMM2 logical k slot -> physical column in chunk produced by GEMM1 D fragment
__device__ __forceinline__ int permK(int k) {
  const int hi = k & 16, kk = k & 15, t = kk >> 2, j = kk & 3;
  return hi + (j < 2 ? 2 * t + j : 8 + 2 * t + (j - 2));
}
// Exact, branch-free UE8M0 code e+127 in [1, 253] with amax / 2^e <= 448 (448 = 1.75 * 2^8).
__device__ __forceinline__ uint32_t ue8m0Of(float amax) {
  uint32_t u; memcpy(&u, &amax, 4);
  const int code = (int)((u >> 23) & 0xFFu) - 8 + ((u & 0x7FFFFFu) > 0x600000u);
  return (uint32_t)(code < 1 ? 1 : code > 253 ? 253 : code);
}
__device__ __forceinline__ float ue8m0Inv(uint32_t code) {
  const uint32_t b = (254u - code) << 23; float f; memcpy(&f, &b, 4); return f;
}

#if MX8TR12_DEV
__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cp16(uint32_t dst, const void* src) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dst), "l"(src) : "memory");
}
__device__ __forceinline__ void cpCommit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cpWait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void ldsm4a(uint32_t* r, uint32_t a) {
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
__device__ __forceinline__ uint32_t e4x4(float a, float b, float c, float d) {
  const uint32_t lo = __nv_cvt_float2_to_fp8x2(make_float2(a, b), __NV_SATFINITE, __NV_E4M3);
  const uint32_t hi = __nv_cvt_float2_to_fp8x2(make_float2(c, d), __NV_SATFINITE, __NV_E4M3);
  return lo | (hi << 16);
}
__device__ __forceinline__ float sigmT(float x) {
  float t; asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x)); return fmaf(0.5f, t, 0.5f);
}
template <class PT> __device__ __forceinline__ float4 pairLd4(const float* p, size_t i) {
  if constexpr (std::is_same_v<PT, float>) return *reinterpret_cast<const float4*>(p + i);
  else {
    const uint2 w = *reinterpret_cast<const uint2*>(reinterpret_cast<const PT*>(p) + i);
    const float2 a = p2f(*reinterpret_cast<const P162*>(&w.x));
    const float2 b = p2f(*reinterpret_cast<const P162*>(&w.y));
    return make_float4(a.x, a.y, b.x, b.y);
  }
}
template <class PT> __device__ __forceinline__ void pairSt4(float* p, size_t i, float4 v) {
  if constexpr (std::is_same_v<PT, float>) *reinterpret_cast<float4*>(p + i) = v;
  else {
    const P162 a = f2p(v.x, v.y), b = f2p(v.z, v.w);
    uint2 w;
    memcpy(&w.x, &a, 4); memcpy(&w.y, &b, 4);
    *reinterpret_cast<uint2*>(reinterpret_cast<PT*>(p) + i) = w;
  }
}
#endif

template <class PT>
__global__ void __launch_bounds__(NTH, 2)
mx8Trans12K(float* __restrict__ xf, const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
            const uint8_t* __restrict__ wimg, size_t rows, int I, unsigned* __restrict__ ovf) {
#if MX8TR12_DEV
  extern __shared__ __align__(128) unsigned char sm[];
  const int tid = (int)threadIdx.x, lane = tid & 31, w = tid >> 5, g = lane >> 2, t = lane & 3;
  const uint32_t sb = su(sm);
  uint32_t* Xw = reinterpret_cast<uint32_t*>(sm + STG) + w * 16 * XLD;
  uint32_t* sX = reinterpret_cast<uint32_t*>(sm + STG + XW_BYTES) + w * 16;
  const size_t row0 = (size_t)blockIdx.x * R + (size_t)w * 16;
  const bool warpLive = row0 < rows;
  const int nch = I / NC;
  auto issue = [&](int j, int s) {
    const uint8_t* src = wimg + (size_t)j * STG;
    const uint32_t dst = sb + (uint32_t)(s * STG);
    for (int p = tid; p < STG / 16; p += NTH) cp16(dst + 16u * p, src + 16 * p);
  };
  if (0 < nch) issue(0, 0);
  cpCommit();
  // LayerNorm + per-32 UE8M0 MXFP8 quantization (staged into overlaid stages 1..2)
  {
    float sc[4], of[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) { sc[i] = lnScale[4 * lane + i]; of[i] = lnOffset[4 * lane + i]; }
    bool badLn = false;
#pragma unroll 2
    for (int r = 0; r < 16; ++r) {
      uint32_t q = 0u, code = 127u;
      if (row0 + r < rows) {
        const float4 v = pairLd4<PT>(xf, (row0 + r) * C + 4 * lane);
        float s = (v.x + v.y) + (v.z + v.w);
#pragma unroll
        for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
        const float mean = s * (1.f / 128.f);
        const float d0 = v.x - mean, d1 = v.y - mean, d2 = v.z - mean, d3 = v.w - mean;
        float var = (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3);
#pragma unroll
        for (int o = 16; o; o >>= 1) var += __shfl_xor_sync(~0u, var, o);
        const float rstd = rsqrtf(var * (1.f / 128.f) + 1e-5f);
        const float y0 = d0 * rstd * sc[0] + of[0], y1 = d1 * rstd * sc[1] + of[1];
        const float y2 = d2 * rstd * sc[2] + of[2], y3 = d3 * rstd * sc[3] + of[3];
        float m = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
        m = fmaxf(m, __shfl_xor_sync(~0u, m, 1));
        m = fmaxf(m, __shfl_xor_sync(~0u, m, 2));
        m = fmaxf(m, __shfl_xor_sync(~0u, m, 4));
        badLn |= !isfinite(m);
        code = ue8m0Of(m);
        const float inv = ue8m0Inv(code);
        q = e4x4(y0 * inv, y1 * inv, y2 * inv, y3 * inv);
      }
      Xw[r * XLD + (lane ^ ((r & 7) << 2))] = q;
      const uint32_t c0 = __shfl_sync(~0u, code, 0), c1 = __shfl_sync(~0u, code, 8);
      const uint32_t c2 = __shfl_sync(~0u, code, 16), c3 = __shfl_sync(~0u, code, 24);
      if (lane == 0) sX[r] = c0 | (c1 << 8) | (c2 << 16) | (c3 << 24);
    }
    if (__any_sync(~0u, badLn) && lane == 0 && ovf) atomicExch(ovf, 1u);
  }
  __syncwarp();
  uint32_t xa[4][4];
#pragma unroll
  for (int kt = 0; kt < 4; ++kt) {
    xa[kt][0] = Xw[g * XLD + ((8 * kt + t) ^ (g << 2))];
    xa[kt][1] = Xw[(g + 8) * XLD + ((8 * kt + t) ^ (g << 2))];
    xa[kt][2] = Xw[g * XLD + ((8 * kt + 4 + t) ^ (g << 2))];
    xa[kt][3] = Xw[(g + 8) * XLD + ((8 * kt + 4 + t) ^ (g << 2))];
  }
  const uint32_t sfaX = sX[((lane & 1) << 3) + g];
  cpWait<0>();
  __syncthreads();
#pragma unroll
  for (int s = 1; s < NST; ++s) { if (s < nch) issue(s, s); cpCommit(); }
  float acc[16][4];
#pragma unroll
  for (int i = 0; i < 16; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.f;
  for (int j = 0; j < nch; ++j) {
    if (j > 0) {
      cpWait<NST - 2>();
      __syncthreads();
      if (j + NST - 1 < nch) issue(j + NST - 1, (j + NST - 1) % NST);
      cpCommit();
    }
    if (!warpLive) continue;
    const int s = j % NST;
    const uint32_t S = sb + (uint32_t)(s * STG);
    const unsigned char* Sp = sm + s * STG;
    const uint32_t w1Base = S + (uint32_t)sw64(lane & 7, (lane >> 3) * 16);
    const uint32_t* s1a = reinterpret_cast<const uint32_t*>(Sp + OFF_S1A) + g * 4;
    const uint32_t* s1b = reinterpret_cast<const uint32_t*>(Sp + OFF_S1B) + g * 4;
    float hh[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      float ha[4] = {0.f, 0.f, 0.f, 0.f}, hb[4] = {0.f, 0.f, 0.f, 0.f};
      const uint32_t wa = s1a[nt], wb = s1b[nt];
#pragma unroll
      for (int k2 = 0; k2 < 2; ++k2) {
        uint32_t fa[4], fb[4];
        ldsm4a(fa, w1Base + (uint32_t)(OFF_W1A + k2 * 2048 + nt * 512));
        ldsm4a(fb, w1Base + (uint32_t)(OFF_W1B + k2 * 2048 + nt * 512));
        if (k2 == 0) {
          mx8<0>(ha, xa[0], fa[0], fa[1], sfaX, wa); mx8<1>(ha, xa[1], fa[2], fa[3], sfaX, wa);
          mx8<0>(hb, xa[0], fb[0], fb[1], sfaX, wb); mx8<1>(hb, xa[1], fb[2], fb[3], sfaX, wb);
        } else {
          mx8<2>(ha, xa[2], fa[0], fa[1], sfaX, wa); mx8<3>(ha, xa[3], fa[2], fa[3], sfaX, wa);
          mx8<2>(hb, xa[2], fb[0], fb[1], sfaX, wb); mx8<3>(hb, xa[3], fb[2], fb[3], sfaX, wb);
        }
      }
#pragma unroll
      for (int e = 0; e < 4; ++e) { const float v = ha[e]; hh[nt][e] = v * sigmT(v) * hb[e]; }
    }
    float mlo = 0.f, mhi = 0.f;
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      mlo = fmaxf(mlo, fmaxf(fabsf(hh[nt][0]), fabsf(hh[nt][1])));
      mhi = fmaxf(mhi, fmaxf(fabsf(hh[nt][2]), fabsf(hh[nt][3])));
    }
    mlo = fmaxf(mlo, __shfl_xor_sync(~0u, mlo, 1)); mlo = fmaxf(mlo, __shfl_xor_sync(~0u, mlo, 2));
    mhi = fmaxf(mhi, __shfl_xor_sync(~0u, mhi, 1)); mhi = fmaxf(mhi, __shfl_xor_sync(~0u, mhi, 2));
    if (__any_sync(~0u, !(isfinite(mlo) && isfinite(mhi))) && lane == 0 && ovf) atomicExch(ovf, 1u);
    const uint32_t clo = ue8m0Of(mlo), chi = ue8m0Of(mhi);
    const float ilo = ue8m0Inv(clo), ihi = ue8m0Inv(chi);
    uint32_t pa[4];
    pa[0] = e4x4(hh[0][0] * ilo, hh[0][1] * ilo, hh[1][0] * ilo, hh[1][1] * ilo);
    pa[1] = e4x4(hh[0][2] * ihi, hh[0][3] * ihi, hh[1][2] * ihi, hh[1][3] * ihi);
    pa[2] = e4x4(hh[2][0] * ilo, hh[2][1] * ilo, hh[3][0] * ilo, hh[3][1] * ilo);
    pa[3] = e4x4(hh[2][2] * ihi, hh[2][3] * ihi, hh[3][2] * ihi, hh[3][3] * ihi);
    const uint32_t sfaH = ((lane & 1) ? chi : clo) * 0x01010101u;
    const uint4 s2 = *reinterpret_cast<const uint4*>(Sp + OFF_S2 + g * 16);
    const uint32_t w2Base = S + OFF_W2 + (uint32_t)sw32((lane & 7) + ((lane >> 4) << 3), ((lane >> 3) & 1) * 16);
#pragma unroll
    for (int ep = 0; ep < 8; ++ep) {
      uint32_t vb[4];
      ldsm4a(vb, w2Base + (uint32_t)(ep * 16 * 32));
      const uint32_t wq = ep < 2 ? s2.x : ep < 4 ? s2.y : ep < 6 ? s2.z : s2.w;
      if ((ep & 1) == 0) { mx8<0>(acc[2 * ep], pa, vb[0], vb[1], sfaH, wq); mx8<1>(acc[2 * ep + 1], pa, vb[2], vb[3], sfaH, wq); }
      else               { mx8<2>(acc[2 * ep], pa, vb[0], vb[1], sfaH, wq); mx8<3>(acc[2 * ep + 1], pa, vb[2], vb[3], sfaH, wq); }
    }
  }
  cpWait<0>();
  __syncthreads();
  if (!warpLive) return;
  float* Ys = reinterpret_cast<float*>(sm) + w * 16 * YLD;
  bool bad = false;
  // True 0-bank-conflict epilogue (r3-verifier #671):
  // Store: lane (g,t) writes float2 at (e8*8 + 2*t) ^ ((g&3)<<3) -> 4 consecutive g rows hit disjoint 8-bank blocks
  // (0..7, 8..15, 16..23, 24..31), so all 32 banks are hit once per half-warp (0 ST.64 conflicts!).
  // Load:  lane writes float4 at ((lane&7) ^ ((rl&3)<<1)) * 4 -> exact inverse, 16B aligned (0 LD.128 conflicts!).
#pragma unroll
  for (int q = 0; q < 4; ++q) {
#pragma unroll
    for (int e8 = 0; e8 < 4; ++e8) {
      const int c = (e8 * 8 + 2 * t) ^ ((g & 3) << 3);
      *reinterpret_cast<float2*>(Ys + g * YLD + c) = make_float2(acc[q * 4 + e8][0], acc[q * 4 + e8][1]);
      *reinterpret_cast<float2*>(Ys + (g + 8) * YLD + c) = make_float2(acc[q * 4 + e8][2], acc[q * 4 + e8][3]);
    }
    __syncwarp();
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      const int rl = i * 4 + (lane >> 3), cl = (lane & 7) * 4;
      const int clSw = ((lane & 7) ^ ((rl & 3) << 1)) * 4;
      const size_t row = row0 + rl;
      if (row < rows) {
        const float4 a4 = *reinterpret_cast<const float4*>(Ys + rl * YLD + clSw);
        bad |= !(isfinite(a4.x) && isfinite(a4.y) && isfinite(a4.z) && isfinite(a4.w));
        float4 v = pairLd4<PT>(xf, row * C + q * 32 + cl);
        v.x += a4.x; v.y += a4.y; v.z += a4.z; v.w += a4.w;
        pairSt4<PT>(xf, row * C + q * 32 + cl, v);
      }
    }
    __syncwarp();
  }
  if (__any_sync(~0u, bad) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)xf; (void)lnScale; (void)lnOffset; (void)wimg; (void)rows; (void)I; (void)ovf;
#endif
}

__global__ void mx8TransPackWK(const half* __restrict__ W1, const half* __restrict__ W2, uint8_t* __restrict__ img, int I) {
#if MX8TR12_DEV
  const int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x), nch = I / NC;
  if (idx >= nch * 192) return;
  const int j = idx / 192, e = idx % 192;
  uint8_t* S = img + (size_t)j * STG;
  if (e < 64) {
    const int b = e >> 5, nl = e & 31, col = b * I + j * NC + nl;
    uint32_t word = 0;
    for (int kb = 0; kb < 4; ++kb) {
      float am = 0.f;
      for (int k = kb * 32; k < kb * 32 + 32; ++k) am = fmaxf(am, fabsf(__half2float(W1[(size_t)k * 2 * I + col])));
      const uint32_t code = ue8m0Of(am); const float inv = ue8m0Inv(code);
      for (int k = kb * 32; k < kb * 32 + 32; ++k)
        S[(b ? OFF_W1B : OFF_W1A) + sw64(nl, k)] =
            (uint8_t)__nv_cvt_float_to_fp8(__half2float(W1[(size_t)k * 2 * I + col]) * inv, __NV_SATFINITE, __NV_E4M3);
      word |= code << (8 * kb);
    }
    reinterpret_cast<uint32_t*>(S + (b ? OFF_S1B : OFF_S1A))[(nl & 7) * 4 + (nl >> 3)] = word;
  } else {
    const int n = e - 64;
    float am = 0.f;
    for (int k = 0; k < 32; ++k) am = fmaxf(am, fabsf(__half2float(W2[(size_t)(j * NC + permK(k)) * C + n])));
    const uint32_t code = ue8m0Of(am); const float inv = ue8m0Inv(code);
    for (int k = 0; k < 32; ++k)
      S[OFF_W2 + sw32(n, k)] =
          (uint8_t)__nv_cvt_float_to_fp8(__half2float(W2[(size_t)(j * NC + permK(k)) * C + n]) * inv, __NV_SATFINITE, __NV_E4M3);
    S[OFF_S2 + (n & 7) * 16 + (n >> 3)] = (uint8_t)code;
  }
#else
  (void)W1; (void)W2; (void)img; (void)I;
#endif
}

bool ready() {
  cudaFuncAttributes p{}, a{}, b{};
  if (cudaFuncGetAttributes(&p, mx8tr12ProbeK) != cudaSuccess || p.maxThreadsPerBlock != 32) {
    (void)cudaGetLastError();
    return false;
  }
  if (cudaFuncGetAttributes(&a, mx8Trans12K<P16>) != cudaSuccess || cudaFuncGetAttributes(&b, mx8Trans12K<float>) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (cudaFuncSetAttribute(mx8Trans12K<P16>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM) != cudaSuccess ||
      cudaFuncSetAttribute(mx8Trans12K<float>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}

void packWeights(const half* W1, const half* W2, uint8_t* img, int I, cudaStream_t stream) {
  const int n = (I / NC) * 192;
  mx8TransPackWK<<<(unsigned)((n + 127) / 128), 128, 0, stream>>>(W1, W2, img, I);
}

void launch(bool pairBf16, float* x, const float* lnScale, const float* lnOffset, const uint8_t* wimg,
            size_t rows, int I, unsigned* pvOvf, cudaStream_t stream) {
  if (rows == 0 || I <= 0) return;
  const unsigned grid = (unsigned)((rows + R - 1) / R);
  if (pairBf16)
    mx8Trans12K<P16><<<grid, NTH, SMEM, stream>>>(x, lnScale, lnOffset, wimg, rows, I, pvOvf);
  else
    mx8Trans12K<float><<<grid, NTH, SMEM, stream>>>(x, lnScale, lnOffset, wimg, rows, I, pvOvf);
}
}  // namespace mx8tr12
#endif

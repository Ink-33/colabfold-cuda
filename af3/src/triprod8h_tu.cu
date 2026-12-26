// triprod8h_tu.cu - Cauchy-Schwarz prescaled triIn8ScK + optimized mma8h triProd8hK (128x128, CHUNK=1, MINB=2)
// for sm_89 / sm_120 / sm_121 (--approx only, default OFF via -DLF_TRIPROD8H=0).
//
// Overflow guard: scalesK derives a per-channel power-of-2 shift s_c from original FP16 weights (not packed e4m3)
// via the Cauchy-Schwarz bound over LayerNorm'd inputs (sum_k z_k^2 < C). The 1.15f margin covers normal-range
// e4m3 quantization of both operands ((1 + 2^-4)^2 = 1.129). The +0.5f floor caps upscaling at s >= -4 so tiny
// columns do not amplify shared-scale subnormal weight noise; subnormal/outlier/extreme-scale exceptions and any
// FP32->BF16 rounding overflow are caught by the epilogue's post-BF16 raw exponent-mask pvOvf trap (-> pvRedo).
#include "triprod8h.h"
#if LF_TRIPROD8H
#include <type_traits>
#include "pair16.h"
namespace triprod8h {
using F8 = __nv_fp8_e4m3;

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210) && \
    ((__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__) >= 1208)
#define TRIPROD8H_DEV 1
__device__ __forceinline__ void cpAsync16(void* dst, const void* src, bool valid) {
  const uint32_t d = (uint32_t)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(d), "l"(src), "r"(valid ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cpCommit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void cpWait() {
  asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory");
}
__device__ __forceinline__ void ldsm4(uint32_t* r, const void* p) {
  const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ int swx8(int r, int c) {
  return r * 128 + ((((c >> 4) ^ r) & 7) << 4) + (c & 15);
}
__device__ __forceinline__ void ldA8(uint32_t* xa, const unsigned char* Xs, int r0, int ks, int lane) {
  ldsm4(xa, Xs + swx8(r0 + (lane & 15), ks * 32 + (lane >> 4) * 16));
}
__device__ __forceinline__ void ldB8(uint32_t* fb, const unsigned char* Ws, int n0, int ks, int lane) {
  const int n = n0 + (lane & 7) + ((lane >> 4) << 3);
  ldsm4(fb, Ws + swx8(n, ks * 32 + ((lane >> 3) & 1) * 16));
}
__device__ __forceinline__ float sigmH(float x) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
  return fmaf(0.5f, t, 0.5f);
}
__device__ __forceinline__ uint32_t h2e4(uint32_t h) {
  __half2_raw r;
  r.x = (unsigned short)(h & 0xFFFF);
  r.y = (unsigned short)(h >> 16);
  return __nv_cvt_halfraw2_to_fp8x2(r, __NV_SATFINITE, __NV_E4M3);
}
template <class T2> __device__ __forceinline__ void t2St(T2* p, float x, float y) {
  if constexpr (sizeof(T2) == 1) {
    *reinterpret_cast<unsigned short*>(p) = __nv_cvt_float2_to_fp8x2(make_float2(x, y), __NV_SATFINITE, __NV_E4M3);
  } else {
    *reinterpret_cast<half2*>(p) = __floats2half2_rn(x, y);
  }
}
__device__ __forceinline__ void mma8f(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
// Non-volatile mma8hZ allows overlapping ldsm4(fb1) with ks=0 MMAs; volatile mma8hC pins the per-n2 boundary
// so ptxas cannot hoard t16 across unrolled n2 iterations and spill.
__device__ __forceinline__ void mma8hZ(uint32_t* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%8,%9};"
      : "=r"(c[0]), "=r"(c[1])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0u), "r"(0u));
}
__device__ __forceinline__ void mma8hC(uint32_t* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
               : "+r"(c[0]), "+r"(c[1])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void promoteH2(float (&dst)[4], const uint32_t (&src)[2]) {
  const float2 f0 = __half22float2(*reinterpret_cast<const __half2*>(&src[0]));
  const float2 f1 = __half22float2(*reinterpret_cast<const __half2*>(&src[1]));
  dst[0] += f0.x;
  dst[1] += f0.y;
  dst[2] += f1.x;
  dst[3] += f1.y;
}
template <int C, int R, int WARPS, class PT, class RowOf>
__device__ __forceinline__ void ln8Rows(const float* __restrict__ x, RowOf rowOf, const float* __restrict__ scale,
                                        const float* __restrict__ offset, unsigned char* Xs, int warp, int lane) {
  static_assert(C == 128, "four channels a lane: one 32-bit word of e4m3");
  constexpr int K = C / 32, RPW = R / WARPS, B = RPW % 4 == 0 ? 4 : (RPW % 2 == 0 ? 2 : 1);
  float sc[K], of[K];
#pragma unroll
  for (int k = 0; k < K; ++k) {
    sc[k] = scale[lane + 32 * k];
    of[k] = offset[lane + 32 * k];
  }
  for (int base = 0; base < RPW; base += B) {
    PT w[B][K];
#pragma unroll
    for (int b = 0; b < B; ++b) {
      size_t row = rowOf(warp + (base + b) * WARPS);
      const PT* xp = reinterpret_cast<const PT*>(x) + (row != SIZE_MAX ? row * C + lane : 0);
#pragma unroll
      for (int k = 0; k < K; ++k) w[b][k] = row != SIZE_MAX ? xp[32 * k] : PT(0.f);
    }
#pragma unroll
    for (int b = 0; b < B; ++b) {
      float v[K], s = 0.f;
#pragma unroll
      for (int k = 0; k < K; ++k) { v[k] = (float)w[b][k]; s += v[k]; }
      for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
      const float mean = s / C;
      float q = 0.f;
#pragma unroll
      for (int k = 0; k < K; ++k) { const float d = v[k] - mean; q += d * d; }
      for (int o = 16; o; o >>= 1) q += __shfl_xor_sync(~0u, q, o);
      const float inv = rsqrtf(q / C + 1e-5f);
      const int r = warp + (base + b) * WARPS;
#pragma unroll
      for (int k = 0; k < K; ++k) {
        const int c = lane + 32 * k;
        const float y = ((v[k] - mean) * inv * sc[k] + of[k]) * XN_SCALE;
        Xs[r * C + ((((c >> 4) ^ r) & 7) << 4) + (c & 15)] =
            (unsigned char)__nv_cvt_float_to_fp8(y, __NV_SATFINITE, __NV_E4M3);
      }
    }
  }
}
#else
#define TRIPROD8H_DEV 0
#endif

// sc[0, C): a's 2^-s, sc[C, 2C): b's, sc[2C, 3C): 2^(s_a + s_b). One warp per projection column (2c: a, 2c+1: b).
__global__ void scalesK(const float* __restrict__ lnS, const float* __restrict__ lnO, const half* __restrict__ Wp,
                        int C, float* __restrict__ sc, int* __restrict__ sh) {
  const int col = (int)(blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)), lane = (int)threadIdx.x & 31;
  if (col >= 2 * C) return;
  float ss = 0.f, ob = 0.f;
  for (int k = lane; k < C; k += 32) {
    const float w = __half2float(Wp[(size_t)k * 2 * C + col]);
    const float gw = lnS[k] * w;
    ss = fmaf(gw, gw, ss);
    ob += fabsf(lnO[k] * w);
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) {
    ss += __shfl_xor_sync(~0u, ss, o);
    ob += __shfl_xor_sync(~0u, ob, o);
  }
  if (lane) return;
  const float B = 1.15f * (sqrtf((float)C * ss) + ob) + 0.5f;  // +0.5f floors s >= -4 (limits subnormal amplification)
  int s = 0;
  if (B > 0.f && B < 3.0e38f) {
    const int e = (int)((__float_as_uint(B) >> 23) & 0xFF) - 127;
    s = e - 3;
    if (s < -40) s = -40;  // structural safety bound keeping scalesJoinK exponents normal
    if (s > 60) s = 60;
  }
  const int c = col >> 1, side = col & 1;
  sc[side * C + c] = __uint_as_float((uint32_t)(127 - s) << 23);
  sh[side * C + c] = s;
}

__global__ void scalesJoinK(const int* __restrict__ sh, int C, float* __restrict__ sc) {
  const int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (c < C) sc[2 * C + c] = __uint_as_float((uint32_t)(127 + sh[c] + sh[C + c]) << 23);
}

// Prescaled twin of f8k::triIn8K<PT, T2, false>: full FP32 mma8f precision, multiplies a/b by sc[c] / sc[C+c] before F8.
template <class PT, class T2>
__global__ void __launch_bounds__(128, 4) triIn8ScK(const float* __restrict__ pair, const float* __restrict__ mask,
    const float* __restrict__ lnScale, const float* __restrict__ lnOffset, const F8* __restrict__ Wt8, float alpha,
    const float* __restrict__ sc, F8* __restrict__ a, F8* __restrict__ b, T2* __restrict__ t2, int n, int np,
    size_t cs, Rect rm) {
#if TRIPROD8H_DEV
  constexpr int C = 128, WARPS = 4, MT = 2, NC = 16, CH = NC / 2, R = 16 * WARPS * MT, NTH = 32 * WARPS, KS = C / 32, LDT = R + 8;
  constexpr size_t STAGE = (size_t)2 * NC * C;
  static_assert(smemIn() >= (size_t)R * C && smemIn() >= 2 * STAGE + (size_t)2 * CH * LDT &&
                    smemIn() >= 2 * STAGE + (size_t)WARPS * 16 * 32 * 2,
                "triIn8ScK SMEM mismatch");
  const unsigned pp = rm.J ? (unsigned)rm.size : (unsigned)np * (unsigned)np;
  if (rm.J) cs = rm.size;
  const unsigned Jr = rm.J ? (unsigned)rm.J : (unsigned)np;
  auto pairOf = [&](unsigned q) -> size_t {
    if (q >= pp) return SIZE_MAX;
    unsigned u = q, iq = u / Jr, i = rm.i0 + iq, j = rm.j0 + (u - iq * Jr);
    if (rm.T) { unsigned x = i; i = j; j = x; }
    return i < (unsigned)n && j < (unsigned)n ? (size_t)i * n + j : SIZE_MAX;
  };
  auto t2Row = [&](unsigned q) -> size_t {
    if (!rm.T) return q;
    unsigned u = q, iq = u / Jr;
    return (size_t)(u - iq * Jr) * (pp / Jr) + iq;
  };
  extern __shared__ __align__(16) unsigned char smem[];
  unsigned char* Xs = smem;
  auto W0 = [&](int s) { return smem + s * STAGE; };
  auto W1 = [&](int s) { return W0(s) + NC * C; };
  F8* Ta = (F8*)(smem + 2 * STAGE);
  F8* Tb = Ta + CH * LDT;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const unsigned row0 = blockIdx.x * R;
  const int abSteps = C / CH;
  const int ab0 = rm.ab0, nAb = (rm.ab1 < 0 ? abSteps : rm.ab1) - rm.ab0;
  const int steps = nAb + (t2 ? C / NC / 2 : 0);
  auto stepOf = [&](int i) { return i < nAb ? ab0 + i : abSteps + (i - nAb); };
  constexpr int ITER = NC * (C / 16) / NTH;
  static_assert(NC * (C / 16) % NTH == 0, "whole tile loads");
  auto issue = [&](int j, int st) {
    const size_t t0 = j < abSteps ? (size_t)j : (size_t)4 * C / NC + 2 * (j - abSteps);
    const size_t t1 = j < abSteps ? (size_t)2 * C / NC + j : t0 + 1;
#pragma unroll
    for (int it = 0; it < ITER; ++it) {
      const int t = it * NTH + (int)threadIdx.x, nn = t / (C / 16), c = (t % (C / 16)) * 16;
      cpAsync16(W0(st) + swx8(nn, c), Wt8 + (t0 * NC + nn) * C + c, true);
      cpAsync16(W1(st) + swx8(nn, c), Wt8 + (t1 * NC + nn) * C + c, true);
    }
    cpCommit();
  };
  uint32_t xa[MT][KS][4];
  ln8Rows<C, R, WARPS, PT>(pair, [&](int r) { return pairOf(row0 + r); }, lnScale, lnOffset, Xs, warp, lane);
  __syncthreads();
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) ldA8(xa[mt][ks], Xs, (warp * MT + mt) * 16, ks, lane);
  __syncthreads();
  if (steps > 0) issue(stepOf(0), 0);
  const int lrBase = warp * (16 * MT) + g;
  const int ch0 = (int)threadIdx.x / (R / 8), r8 = ((int)threadIdx.x % (R / 8)) * 8;
  float m0[MT], m1[MT];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
    const int lr0 = lrBase + mt * 16, lr1 = lr0 + 8;
    const size_t pr0 = pairOf(row0 + lr0), pr1 = pairOf(row0 + lr1);
    m0[mt] = pr0 != SIZE_MAX ? (mask ? mask[pr0] : 1.f) : 0.f;
    m1[mt] = pr1 != SIZE_MAX ? (mask ? mask[pr1] : 1.f) : 0.f;
  }
  for (int it = 0; it < steps; ++it) {
    const int j = stepOf(it), st = it & 1;
    const bool gating = j >= abSteps;
    cpWait<0>();
    __syncthreads();
    if (it + 1 < steps) issue(stepOf(it + 1), st ^ 1);
    const unsigned char *w0 = W0(st), *w1 = W1(st);
    float p[MT][NC / 8][4] = {}, q[MT][NC / 8][4] = {};
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      uint32_t f0[4], f1[4];
      ldB8(f0, w0, 0, ks, lane);
      ldB8(f1, w1, 0, ks, lane);
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        mma8f(p[mt][0], xa[mt][ks], f0[0], f0[1]);
        mma8f(p[mt][1], xa[mt][ks], f0[2], f0[3]);
        mma8f(q[mt][0], xa[mt][ks], f1[0], f1[1]);
        mma8f(q[mt][1], xa[mt][ks], f1[2], f1[3]);
      }
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
      for (int nt = 0; nt < NC / 8; ++nt) {
#pragma unroll
        for (int e = 0; e < 4; ++e) { p[mt][nt][e] *= alpha; q[mt][nt][e] *= alpha; }
      }
    }
    if (gating) {
      const int c0 = 2 * (j - abSteps) * NC;
      if (!rm.T) {
        half* Ys = reinterpret_cast<half*>(smem + 2 * STAGE) + warp * 16 * 32;
        const int sw0 = (g >> 1) & 3;
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
          for (int nt = 0; nt < NC / 8; ++nt) {
            const int c8p = (nt ^ sw0) * 8 + tig * 2, c8q = ((nt + 2) ^ sw0) * 8 + tig * 2;
            *reinterpret_cast<half2*>(Ys + g * 32 + c8p) = __floats2half2_rn(p[mt][nt][0], p[mt][nt][1]);
            *reinterpret_cast<half2*>(Ys + (g + 8) * 32 + c8p) = __floats2half2_rn(p[mt][nt][2], p[mt][nt][3]);
            *reinterpret_cast<half2*>(Ys + g * 32 + c8q) = __floats2half2_rn(q[mt][nt][0], q[mt][nt][1]);
            *reinterpret_cast<half2*>(Ys + (g + 8) * 32 + c8q) = __floats2half2_rn(q[mt][nt][2], q[mt][nt][3]);
          }
          __syncwarp();
#pragma unroll
          for (int i = 0; i < 2; ++i) {
            const int r = i * 8 + g, c = tig * 8, csw = (tig ^ sw0) * 8;
            const unsigned qa = row0 + (warp * MT + mt) * 16 + r;
            if (qa < pp) {
              const uint4 h = *reinterpret_cast<const uint4*>(Ys + r * 32 + csw);
              if constexpr (sizeof(T2) == 1) {
                *reinterpret_cast<uint2*>(t2 + (size_t)qa * C + c0 + c) =
                    make_uint2(h2e4(h.x) | h2e4(h.y) << 16, h2e4(h.z) | h2e4(h.w) << 16);
              } else {
                *reinterpret_cast<uint4*>(t2 + (size_t)qa * C + c0 + c) = h;
              }
            }
          }
          __syncwarp();
        }
      } else {
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          const int lr0 = lrBase + mt * 16, lr1 = lr0 + 8;
#pragma unroll
          for (int nt = 0; nt < NC / 8; ++nt) {
            const int c = c0 + nt * 8 + tig * 2;
            const unsigned qa = row0 + lr0, qb = row0 + lr1;
            const size_t ra = t2Row(qa), rb = t2Row(qb);
            if (qa < pp) t2St(t2 + ra * C + c, p[mt][nt][0], p[mt][nt][1]);
            if (qb < pp) t2St(t2 + rb * C + c, p[mt][nt][2], p[mt][nt][3]);
            if (qa < pp) t2St(t2 + ra * C + c + NC, q[mt][nt][0], q[mt][nt][1]);
            if (qb < pp) t2St(t2 + rb * C + c + NC, q[mt][nt][2], q[mt][nt][3]);
          }
        }
      }
    } else {
      float sA[NC / 8], sB[NC / 8];
#pragma unroll
      for (int nt = 0; nt < NC / 8; ++nt) {
        const int cIdx = j * CH + nt * 4 + tig;
        sA[nt] = __ldg(sc + cIdx);
        sB[nt] = __ldg(sc + C + cIdx);
      }
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        const int lr0 = lrBase + mt * 16, lr1 = lr0 + 8;
#pragma unroll
        for (int nt = 0; nt < NC / 8; ++nt) {
          const int ch = nt * 4 + tig;
          Ta[ch * LDT + lr0] = F8(p[mt][nt][0] * sigmH(q[mt][nt][0]) * m0[mt] * sA[nt]);
          Tb[ch * LDT + lr0] = F8(p[mt][nt][1] * sigmH(q[mt][nt][1]) * m0[mt] * sB[nt]);
          Ta[ch * LDT + lr1] = F8(p[mt][nt][2] * sigmH(q[mt][nt][2]) * m1[mt] * sA[nt]);
          Tb[ch * LDT + lr1] = F8(p[mt][nt][3] * sigmH(q[mt][nt][3]) * m1[mt] * sB[nt]);
        }
      }
      __syncthreads();
#pragma unroll
      for (int it_ = 0; it_ < (CH * (R / 8) + NTH - 1) / NTH; ++it_) {
        if ((CH * (R / 8)) % NTH != 0 && it_ * NTH + (int)threadIdx.x >= CH * (R / 8)) break;
        const int ch = ch0 + it_ * (NTH / (R / 8));
        const unsigned row = row0 + r8;
        if (row < cs) {
          const size_t at = (size_t)(j * CH + ch) * cs + row;
          if (a) *reinterpret_cast<uint2*>(a + at) = *reinterpret_cast<const uint2*>(Ta + ch * LDT + r8);
          if (b) *reinterpret_cast<uint2*>(b + at) = *reinterpret_cast<const uint2*>(Tb + ch * LDT + r8);
        }
      }
    }
  }
#else
  (void)pair; (void)mask; (void)lnScale; (void)lnOffset; (void)Wt8; (void)alpha; (void)sc;
  (void)a; (void)b; (void)t2; (void)n; (void)np; (void)cs; (void)rm;
#endif
}

// Winning v1-opt geometry: 128x128 tile (WM=4, WN=2, MT=2, NT2=4), KC=64, ST=3, CHUNK=1, MINB=2, 48 KB SMEM.
__global__ void __launch_bounds__(256, 2)
triProd8hK(const F8* __restrict__ a, const F8* __restrict__ b, __nv_bfloat16* __restrict__ p,
           int np, int ld, size_t csA, int ldC, size_t csC, float alpha, const float* __restrict__ epi,
           int tm, int tn, int tilesM, int tilesN, unsigned* __restrict__ pvOvf) {
#if TRIPROD8H_DEV
  constexpr int WM = 4, WN = 2, MT = 2, NT2 = 4, KC = 64, ST = 3, CP = KC / 16;
  constexpr int RA = WM * MT * 16, RB = WN * NT2 * 16, NTH = WM * WN * 32, STAGE = (RA + RB) * KC;
  static_assert(ST * STAGE == (int)smemProd(), "SMEM mismatch");
  static_assert((size_t)WM * WN * MT * 16 * NT2 * 32 <= smemProd(), "epilogue SMEM");
  static_assert((RA * CP) % NTH == 0 && (RB * CP) % NTH == 0, "whole stage iters");
  extern __shared__ __align__(16) unsigned char smemBuf[];
  const int tid = (int)threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, tig = lane & 3;
  const int wm = warp % WM, wn = warp / WM;
  const unsigned bx = blockIdx.x, tj = bx % (unsigned)tilesN;
  const unsigned ti = (bx / (unsigned)tilesN) % (unsigned)tilesM, c = bx / (unsigned)(tilesN * tilesM);
  const int i0 = (int)ti * tm, j0 = (int)tj * tn;
  const int mLive = tm < np - i0 ? tm : np - i0;
  const int nLive = tn < np - j0 ? tn : np - j0;
  const F8* ap = a + (size_t)c * csA + (size_t)i0 * ld;
  const F8* bp = b + (size_t)c * csA + (size_t)j0 * ld;
  const int S = (np + KC - 1) / KC;
  auto sw = [](int r, int k) { return r * KC + ((((k >> 4) ^ (r >> 1)) & 3) << 4) + (k & 15); };
  auto issue = [&](int s, int st) {
    if (s < S) {
      unsigned char* A = smemBuf + st * STAGE;
      unsigned char* B = A + RA * KC;
#pragma unroll
      for (int q = 0; q < (RA * CP) / NTH; ++q) {
        const int idx = tid + q * NTH, r = idx / CP, k16 = (idx % CP) * 16, k = s * KC + k16;
        const bool ok = r < mLive && k < np;
        cpAsync16(A + sw(r, k16), ok ? (ap + (size_t)r * ld + k) : ap, ok);
      }
#pragma unroll
      for (int q = 0; q < (RB * CP) / NTH; ++q) {
        const int idx = tid + q * NTH, r = idx / CP, k16 = (idx % CP) * 16, k = s * KC + k16;
        const bool ok = r < nLive && k < np;
        cpAsync16(B + sw(r, k16), ok ? (bp + (size_t)r * ld + k) : bp, ok);
      }
    }
    cpCommit();
  };
#pragma unroll
  for (int s = 0; s < ST - 1; ++s) issue(s, s);
  float acc[MT][NT2 * 2][4] = {};
  const int r0 = wm * MT * 16, c0 = wn * NT2 * 16;
  const bool live = r0 < mLive && c0 < nLive;
  const int brBase = c0 + (lane & 7) + ((lane >> 4) << 3), bk = ((lane >> 3) & 1) * 16;
  int st = 0;
  for (int s = 0; s < S; ++s) {
    cpWait<ST - 2>();
    __syncthreads();
    issue(s + ST - 1, st == 0 ? ST - 1 : st - 1);
    const unsigned char* A = smemBuf + st * STAGE;
    const unsigned char* B = A + RA * KC;
    st = st == ST - 1 ? 0 : st + 1;
    if (!live) continue;
    uint32_t xa0[MT][4], xa1[MT][4];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int ar = r0 + mt * 16 + (lane & 15), ak = (lane >> 4) * 16;
      ldsm4(xa0[mt], A + sw(ar, ak));
      ldsm4(xa1[mt], A + sw(ar, 32 + ak));
    }
    // Dead B rows are zero-filled in SMEM by cpAsync16(..., ok), so no inner n2 branch is needed.
#pragma unroll
    for (int n2 = 0; n2 < NT2; ++n2) {
      uint32_t fb0[4], fb1[4];
      ldsm4(fb0, B + sw(brBase + n2 * 16, bk));
      ldsm4(fb1, B + sw(brBase + n2 * 16, 32 + bk));
      uint32_t t16[MT][2][2];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        mma8hZ(t16[mt][0], xa0[mt], fb0[0], fb0[1]);
        mma8hZ(t16[mt][1], xa0[mt], fb0[2], fb0[3]);
      }
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        mma8hC(t16[mt][0], xa1[mt], fb1[0], fb1[1]);
        mma8hC(t16[mt][1], xa1[mt], fb1[2], fb1[3]);
        promoteH2(acc[mt][2 * n2], t16[mt][0]);
        promoteH2(acc[mt][2 * n2 + 1], t16[mt][1]);
      }
    }
  }
  cpWait<0>();
  __syncthreads();
  if (!live) return;
  const float sc = alpha * (epi ? __ldg(epi + c) : 1.f);
  constexpr int CH = NT2 * 2, YR = CH * 16;
  unsigned char* Y = smemBuf + warp * (MT * 16 * YR);
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
    for (int nt = 0; nt < CH; ++nt) {
      const int off = ((nt ^ (g & (CH - 1))) << 4) + tig * 4;
      *reinterpret_cast<__nv_bfloat162*>(Y + (mt * 16 + g) * YR + off) =
          __floats2bfloat162_rn(sc * acc[mt][nt][0], sc * acc[mt][nt][1]);
      *reinterpret_cast<__nv_bfloat162*>(Y + (mt * 16 + g + 8) * YR + off) =
          __floats2bfloat162_rn(sc * acc[mt][nt][2], sc * acc[mt][nt][3]);
    }
  }
  __syncwarp();
  __nv_bfloat16* pp = p + (size_t)c * csC + (size_t)(i0 + r0) * ldC + j0 + c0;
  auto badBf2 = [](uint32_t w) {
    return ((w & 0x7F80u) == 0x7F80u) || ((w & 0x7F800000u) == 0x7F800000u);
  };
  bool ovf = false;
#pragma unroll 1
  for (int it = 0; it < MT * CH / 2; ++it) {
    const int q = lane + 32 * it, r = q / CH, ch = q % CH;
    if (r0 + r < mLive && c0 + ch * 8 < nLive) {
      const uint4 v = *reinterpret_cast<const uint4*>(Y + r * YR + ((ch ^ (r & 7 & (CH - 1))) << 4));
      if (badBf2(v.x) || badBf2(v.y) || badBf2(v.z) || badBf2(v.w)) ovf = true;
      *reinterpret_cast<uint4*>(pp + (size_t)r * ldC + ch * 8) = v;
    }
  }
  if (__any_sync(0xFFFFFFFFu, ovf) && lane == 0 && pvOvf) atomicExch(pvOvf, 1u);
#else
  (void)a; (void)b; (void)p; (void)np; (void)ld; (void)csA; (void)ldC; (void)csC; (void)alpha; (void)epi;
  (void)tm; (void)tn; (void)tilesM; (void)tilesN; (void)pvOvf;
#endif
}

template <class K> static bool checkKernel(K k, int cc, size_t dynSmem) {
  cudaFuncAttributes a{};
  if (cudaFuncGetAttributes(&a, k) != cudaSuccess) { (void)cudaGetLastError(); return false; }
  const bool cudaOk = (__CUDACC_VER_MAJOR__ * 100 + __CUDACC_VER_MINOR__) >= 1208;
  const bool archOk = cudaOk && (cc == 89 ? a.ptxVersion == 89 : ((cc == 120 || cc == 121) && a.ptxVersion >= 120));
  if (!archOk) return false;
  if (cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)dynSmem) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}

bool ready(int cc) {
  return checkKernel(triProd8hK, cc, smemProd()) &&
         checkKernel(triIn8ScK<P16, F8>, cc, smemIn()) &&
         checkKernel(triIn8ScK<P16, half>, cc, smemIn()) &&
         checkKernel(triIn8ScK<float, F8>, cc, smemIn()) &&
         checkKernel(triIn8ScK<float, half>, cc, smemIn());
}

void computeScales(const float* lnS, const float* lnO, const half* Wp, int C, float* sc, int* sh, cudaStream_t stream) {
  scalesK<<<(unsigned)((2 * C + 7) / 8), 256, 0, stream>>>(lnS, lnO, Wp, C, sc, sh);
  scalesJoinK<<<(unsigned)((C + 127) / 128), 128, 0, stream>>>(sh, C, sc);
}

void launchIn(bool pairBf16, const float* pair, const float* mask, const float* lnScale, const float* lnOffset,
              const F8* Wt8, float alpha, const float* sc, F8* a, F8* b, void* t2, bool t2e4m3, int n, int np,
              size_t cs, Rect rm, cudaStream_t stream) {
  const size_t rows = rm.J ? rm.size : cs;
  if (rows == 0) return;
  const unsigned grid = (unsigned)((rows + 127) / 128);
  if (pairBf16) {
    if (t2e4m3)
      triIn8ScK<P16, F8><<<grid, 128, smemIn(), stream>>>(pair, mask, lnScale, lnOffset, Wt8, alpha, sc, a, b, (F8*)t2, n, np, cs, rm);
    else
      triIn8ScK<P16, half><<<grid, 128, smemIn(), stream>>>(pair, mask, lnScale, lnOffset, Wt8, alpha, sc, a, b, (half*)t2, n, np, cs, rm);
  } else {
    if (t2e4m3)
      triIn8ScK<float, F8><<<grid, 128, smemIn(), stream>>>(pair, mask, lnScale, lnOffset, Wt8, alpha, sc, a, b, (F8*)t2, n, np, cs, rm);
    else
      triIn8ScK<float, half><<<grid, 128, smemIn(), stream>>>(pair, mask, lnScale, lnOffset, Wt8, alpha, sc, a, b, (half*)t2, n, np, cs, rm);
  }
}

void launchProd(const F8* a, const F8* b, __nv_bfloat16* p, int np, int ld, size_t csA, int ldC, size_t csC,
                int C, float alpha, const float* epi, unsigned* pvOvf, cudaStream_t stream) {
  if (np <= 0 || C <= 0) return;
  constexpr int BM = 128, BN = 128;
  const int tilesM = (np + BM - 1) / BM;
  const int tm = BM;
  const int tilesN = (np + BN - 1) / BN;
  const int tn = BN;
  triProd8hK<<<(unsigned)(C * tilesM * tilesN), 256, smemProd(), stream>>>(
      a, b, p, np, ld, csA, ldC, csC, alpha, epi, tm, tn, tilesM, tilesN, pvOvf);
}
}  // namespace triprod8h
#endif

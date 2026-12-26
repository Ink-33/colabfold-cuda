// triinh16_tu.cu - GeForce/Spark Blackwell (sm_120 / sm_121) Cauchy-Schwarz prescaled HMMA.F16 triangle input (C=128).
// Guarded strictly by #if LF_TRIIN_H16_SM12 (empty TU when 0) and device body guarded by sm_120/sm_121 so 7-arch
// builds (sm_75,80,89,90a,100a,120,121) stay 100% clean.
#include "triinh16.h"
#if LF_TRIIN_H16_SM12
#include <cmath>
#include <cstring>
#include <type_traits>
#include "pair16.h"

namespace triinh16 {
static_assert(2 * (SMEM + 1024) <= 101376, "2 CTAs/SM fit sm_120/sm_121 99 KB max dynamic SMEM");

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)
#define TRIINH16_DEV 1
#else
#define TRIINH16_DEV 0
#endif

#if TRIINH16_DEV
__device__ __forceinline__ void cpAsync16(void* dst, const void* src, bool valid) {
  const uint32_t d = (uint32_t)__cvta_generic_to_shared(dst);
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(d), "l"(src), "r"(valid ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cpCommit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cpWait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void ldsm4(uint32_t* r, const void* p) {
  const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void ldsm4t(uint32_t* r, const void* p) {
  const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void mma16816h(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
               : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ float sigmH(float x) {
  float t; asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x)); return fmaf(0.5f, t, 0.5f);
}
__device__ __forceinline__ int sw16(int k, int c) { return k * 16 + (c ^ (((k >> 2) & 1) << 3)); }

template <class PT>
__device__ __forceinline__ float4 pairLd4(const float* p, size_t i) {
  if constexpr (std::is_same_v<PT, float>) {
    return *reinterpret_cast<const float4*>(p + i);
  } else {
    const uint2 w = *reinterpret_cast<const uint2*>(reinterpret_cast<const PT*>(p) + i);
    const float2 a = p2f(*reinterpret_cast<const P162*>(&w.x));
    const float2 b = p2f(*reinterpret_cast<const P162*>(&w.y));
    return make_float4(a.x, a.y, b.x, b.y);
  }
}

template <class TA>
__device__ __forceinline__ TA cvtOut(float x) {
  if constexpr (std::is_same_v<TA, half>) return __float2half(x);
  else return __float2bfloat16(x);
}
#endif

// 1 warp per column across 5*C = 640 columns: computes exact Cauchy-Schwarz upper bound B_col over LayerNorm'd
// inputs (||z||_2 < sqrt(128)) and picks power-of-2 shift s so every intermediate HMMA.F16 partial sum <= 2048 << 65504
// AND every prescaled f16 weight <= 32768.
__global__ void packWeightsK(const half* __restrict__ Wp, const half* __restrict__ Wgate, const half* __restrict__ Wg,
                             const float* __restrict__ lnS, const float* __restrict__ lnO,
                             const float* __restrict__ th16Sc,
                             half* __restrict__ wtSc, float* __restrict__ colUnsc) {
#if TRIINH16_DEV
  const int col = (int)(blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5)), lane = (int)threadIdx.x & 31;
  if (col >= 5 * C) return;
  const int part = col < 2 * C ? 0 : col < 4 * C ? 1 : 2;
  const int lc = part == 0 ? col : part == 1 ? col - 2 * C : col - 4 * C;
  const half* srcW = part == 0 ? Wp : part == 1 ? Wgate : Wg;
  const int ld = part < 2 ? 2 * C : C;
  float ss = 0.f, ob = 0.f, maxW = 0.f;
  for (int k = lane; k < C; k += 32) {
    const float w = __half2float(srcW[(size_t)k * ld + lc]);
    const float gw = lnS[k] * w;
    ss = fmaf(gw, gw, ss);
    ob += fabsf(lnO[k] * w);
    maxW = fmaxf(maxW, fabsf(w));
  }
#pragma unroll
  for (int o = 16; o; o >>= 1) {
    ss += __shfl_xor_sync(~0u, ss, o);
    ob += __shfl_xor_sync(~0u, ob, o);
    maxW = fmaxf(maxW, __shfl_xor_sync(~0u, maxW, o));
  }
  const float B = 1.01f * (sqrtf((float)C * ss) + ob);
  int s = 0;
  if (B > 0.f && B < 3.0e38f && isfinite(maxW)) {
    const int e = (int)((__float_as_uint(B) >> 23) & 0xFF) - 127;
    s = e - 10;                                       // B * 2^-s in [1024, 2048) << 65504
    if (maxW > 0.f) {
      const int ew = (int)((__float_as_uint(maxW) >> 23) & 0xFF) - 127;
      if (s < ew - 14) s = ew - 14;                   // keep |w| * 2^-s < 32768 (no f16 weight overflow)
    }
    if (s < -14) s = -14;
    if (s > 14) s = 14;
  }
  const float mulW = __uint_as_float((uint32_t)(127 - s) << 23);
  const float unsc = __uint_as_float((uint32_t)(127 + s) << 23);
  if (lane == 0) {
    if (part == 0 && th16Sc) {
      const int ch = lc >> 1, side = lc & 1;
      colUnsc[col] = unsc * th16Sc[side * C + ch];    // fold th16 OSC scale straight into Wp unscale
    } else {
      colUnsc[col] = unsc;
    }
  }
  const int tile = lc / NC, inTile = lc % NC;
  const size_t segOff = (size_t)(part == 0 ? 0 : part == 1 ? 2 * C * C : 4 * C * C) + (size_t)tile * C * NC + inTile;
  for (int k = lane; k < C; k += 32) {
    const half v = srcW[(size_t)k * ld + lc];
    wtSc[segOff + (size_t)k * NC] = __float2half(__half2float(v) * mulW);
  }
#else
  (void)Wp; (void)Wgate; (void)Wg; (void)lnS; (void)lnO; (void)th16Sc; (void)wtSc; (void)colUnsc;
#endif
}

template <class TA, class PT>
__global__ void __launch_bounds__(WARPS * 32, 2)
triInH16Sm12K(const float* __restrict__ pair, const float* __restrict__ mask,
              const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
              const half* __restrict__ Wt, const float* __restrict__ scCol,
              TA* __restrict__ a, TA* __restrict__ b, half* __restrict__ t2,
              int n, int np, size_t cs, int ab1, unsigned* __restrict__ ovf) {
#if TRIINH16_DEV
  constexpr int NTH = 32 * WARPS, LDX = C + 8, KS = C / 16, LDT = R + 8;
  constexpr size_t STAGE = (size_t)2 * C * NC * 2;
  const unsigned pp = (unsigned)np * (unsigned)np;
  auto pairOf = [&](unsigned q) -> size_t {
    if (q >= pp) return SIZE_MAX;
    const unsigned i = q / (unsigned)np, j = q - i * (unsigned)np;
    return (i < (unsigned)n && j < (unsigned)n) ? (size_t)i * n + j : SIZE_MAX;
  };
  extern __shared__ __align__(16) unsigned char smem[];
  half* Xs = reinterpret_cast<half*>(smem);
  auto W0 = [&](int s) { return reinterpret_cast<half*>(smem + s * STAGE); };
  auto W1 = [&](int s) { return W0(s) + C * NC; };
  TA* Ta = reinterpret_cast<TA*>(smem + 2 * STAGE);
  TA* Tb = Ta + CH * LDT;
  const int warp = (int)threadIdx.x >> 5, lane = (int)threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const unsigned row0 = blockIdx.x * R;
  constexpr int abSteps = C / CH;                                   // 16
  const int nAb = ab1 > 0 && ab1 < abSteps ? ab1 : abSteps;
  const int steps = nAb + C / NC / 2;                               // nAb + 4
  auto stepOf = [&](int it) { return it < nAb ? it : abSteps + (it - nAb); };
  constexpr int ITER = (C * (NC / 8) + NTH - 1) / NTH;
  const int k0 = (int)threadIdx.x / (NC / 8), c0_ = ((int)threadIdx.x % (NC / 8)) * 8, sw0 = sw16(k0, c0_);
  auto issue = [&](int j, int st) {
    half *w0 = W0(st) + sw0, *w1 = W1(st) + sw0;
    const half* base = j < abSteps ? Wt + ((size_t)j * C + k0) * NC + c0_
                                   : Wt + ((size_t)(abSteps + 2 * (j - abSteps)) * C + k0) * NC + c0_ + (size_t)2 * C * C;
    const size_t w1Off = j < abSteps ? (size_t)2 * C * C : (size_t)C * NC;
#pragma unroll
    for (int it = 0; it < ITER; ++it) {
      if ((C * (NC / 8)) % NTH != 0 && it * NTH + (int)threadIdx.x >= C * (NC / 8)) break;
      const int off = it * (NTH / (NC / 8)) * NC;
      cpAsync16(w0 + off, base + off, true);
      cpAsync16(w1 + off, base + off + w1Off, true);
    }
    cpCommit();
  };

  // Vectorized LayerNorm over 128 rows -> Xs [128][136] (f16)
  {
    float sc[4], of[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) { sc[i] = lnScale[4 * lane + i]; of[i] = lnOffset[4 * lane + i]; }
    constexpr int RPW = R / WARPS;                                  // 16 rows/warp
    for (int bi = 0; bi < RPW; ++bi) {
      const int r = warp + bi * WARPS;
      const size_t row = pairOf(row0 + r);
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
      if (row != SIZE_MAX) v = pairLd4<PT>(pair, row * C + 4 * lane);
      float s = (v.x + v.y) + (v.z + v.w);
      for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
      const float mean = s * (1.f / 128.f);
      const float d0 = v.x - mean, d1 = v.y - mean, d2 = v.z - mean, d3 = v.w - mean;
      float var = (d0 * d0 + d1 * d1) + (d2 * d2 + d3 * d3);
      for (int o = 16; o; o >>= 1) var += __shfl_xor_sync(~0u, var, o);
      const float inv = rsqrtf(var * (1.f / 128.f) + 1e-5f);
      const half2 o0 = __floats2half2_rn(d0 * inv * sc[0] + of[0], d1 * inv * sc[1] + of[1]);
      const half2 o1 = __floats2half2_rn(d2 * inv * sc[2] + of[2], d3 * inv * sc[3] + of[3]);
      uint2 out2;
      memcpy(&out2.x, &o0, 4); memcpy(&out2.y, &o1, 4);
      *reinterpret_cast<uint2*>(Xs + r * LDX + 4 * lane) = out2;
    }
  }
  __syncthreads();
  uint32_t xa[KS][4];
#pragma unroll
  for (int ks = 0; ks < KS; ++ks)
    ldsm4(xa[ks], Xs + (warp * 16 + (lane & 15)) * LDX + ks * 16 + (lane >> 4) * 8);
  __syncthreads();
  issue(stepOf(0), 0);

  const int lr0 = warp * 16 + g, lr1 = lr0 + 8;
  const int ch0 = (int)threadIdx.x / (R / 8), r8 = ((int)threadIdx.x % (R / 8)) * 8;
  const size_t pr0 = pairOf(row0 + lr0), pr1 = pairOf(row0 + lr1);
  const float m0 = pr0 != SIZE_MAX ? (mask ? mask[pr0] : 1.f) : 0.f;
  const float m1 = pr1 != SIZE_MAX ? (mask ? mask[pr1] : 1.f) : 0.f;

  uint32_t bad = 0u;
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
  for (int it = 0; it < steps; ++it) {
    const int j = stepOf(it), st = it & 1;
    const bool gating = j >= abSteps;
    cpWait<0>(); __syncthreads();
    if (it + 1 < steps) issue(stepOf(it + 1), st ^ 1);
    const half *w0 = W0(st), *w1 = W1(st);
    uint32_t ph[2][2] = {}, qh[2][2] = {};
    uint32_t f0[4], f1[4];
    ldsm4t(f0, w0 + sw16(kl, cl));
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      ldsm4t(f1, w1 + sw16(ks * 16 + kl, cl));
      mma16816h(ph[0], xa[ks], f0[0], f0[1]); mma16816h(ph[1], xa[ks], f0[2], f0[3]);
      if (ks + 1 < KS) ldsm4t(f0, w0 + sw16((ks + 1) * 16 + kl, cl));
      mma16816h(qh[0], xa[ks], f1[0], f1[1]); mma16816h(qh[1], xa[ks], f1[2], f1[3]);
    }
    const int pCol0 = gating ? 4 * C + 2 * (j - abSteps) * NC + tig * 2 : j * NC + tig * 2;
    const int qCol0 = gating ? pCol0 + NC : 2 * C + pCol0;
    float p[2][4], q[2][4];
#pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
      const float2 sp = __ldg(reinterpret_cast<const float2*>(scCol + pCol0 + nt * 8));
      const float2 sq = __ldg(reinterpret_cast<const float2*>(scCol + qCol0 + nt * 8));
      const uint32_t p0 = ph[nt][0], p1 = ph[nt][1], q0 = qh[nt][0], q1 = qh[nt][1];
      bad |= ((p0 & 0x7C00u) == 0x7C00u) | ((p0 & 0x7C000000u) == 0x7C000000u) |
             ((p1 & 0x7C00u) == 0x7C00u) | ((p1 & 0x7C000000u) == 0x7C000000u) |
             ((q0 & 0x7C00u) == 0x7C00u) | ((q0 & 0x7C000000u) == 0x7C000000u) |
             ((q1 & 0x7C00u) == 0x7C00u) | ((q1 & 0x7C000000u) == 0x7C000000u);
      const float2 fp0 = __half22float2(*reinterpret_cast<const half2*>(&p0));
      const float2 fp1 = __half22float2(*reinterpret_cast<const half2*>(&p1));
      const float2 fq0 = __half22float2(*reinterpret_cast<const half2*>(&q0));
      const float2 fq1 = __half22float2(*reinterpret_cast<const half2*>(&q1));
      p[nt][0] = fp0.x * sp.x; p[nt][1] = fp0.y * sp.y; p[nt][2] = fp1.x * sp.x; p[nt][3] = fp1.y * sp.y;
      q[nt][0] = fq0.x * sq.x; q[nt][1] = fq0.y * sq.y; q[nt][2] = fq1.x * sq.x; q[nt][3] = fq1.y * sq.y;
    }
    if (gating) {
      const int c0 = 2 * (j - abSteps) * NC;
      half* Ys = reinterpret_cast<half*>(smem + 2 * STAGE) + warp * 16 * 32;
      const int sw0g = (g >> 1) & 3;
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int c8p = (nt ^ sw0g) * 8 + tig * 2, c8q = ((nt + 2) ^ sw0g) * 8 + tig * 2;
        const half2 hp0 = __floats2half2_rn(p[nt][0], p[nt][1]), hp1 = __floats2half2_rn(p[nt][2], p[nt][3]);
        const half2 hq0 = __floats2half2_rn(q[nt][0], q[nt][1]), hq1 = __floats2half2_rn(q[nt][2], q[nt][3]);
        uint32_t up0, up1, uq0, uq1;
        memcpy(&up0, &hp0, 4); memcpy(&up1, &hp1, 4); memcpy(&uq0, &hq0, 4); memcpy(&uq1, &hq1, 4);
        bad |= ((up0 & 0x7C00u) == 0x7C00u) | ((up0 & 0x7C000000u) == 0x7C000000u) |
               ((up1 & 0x7C00u) == 0x7C00u) | ((up1 & 0x7C000000u) == 0x7C000000u) |
               ((uq0 & 0x7C00u) == 0x7C00u) | ((uq0 & 0x7C000000u) == 0x7C000000u) |
               ((uq1 & 0x7C00u) == 0x7C00u) | ((uq1 & 0x7C000000u) == 0x7C000000u);
        *reinterpret_cast<half2*>(Ys + g * 32 + c8p) = hp0;
        *reinterpret_cast<half2*>(Ys + (g + 8) * 32 + c8p) = hp1;
        *reinterpret_cast<half2*>(Ys + g * 32 + c8q) = hq0;
        *reinterpret_cast<half2*>(Ys + (g + 8) * 32 + c8q) = hq1;
      }
      __syncwarp();
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const int r = i * 8 + g, c = tig * 8, csw = (tig ^ sw0g) * 8;
        const unsigned qa = row0 + warp * 16 + r;
        if (qa < pp) *reinterpret_cast<uint4*>(t2 + (size_t)qa * C + c0 + c) = *reinterpret_cast<const uint4*>(Ys + r * 32 + csw);
      }
      __syncwarp();
    } else {
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int ch = nt * 4 + tig;
        const float va0 = p[nt][0] * sigmH(q[nt][0]) * m0, vb0 = p[nt][1] * sigmH(q[nt][1]) * m0;
        const float va1 = p[nt][2] * sigmH(q[nt][2]) * m1, vb1 = p[nt][3] * sigmH(q[nt][3]) * m1;
        const TA oa0 = cvtOut<TA>(va0), ob0 = cvtOut<TA>(vb0), oa1 = cvtOut<TA>(va1), ob1 = cvtOut<TA>(vb1);
        if constexpr (std::is_same_v<TA, half>) {
          bad |= ((__half_as_ushort(oa0) & 0x7C00u) == 0x7C00u) | ((__half_as_ushort(ob0) & 0x7C00u) == 0x7C00u) |
                 ((__half_as_ushort(oa1) & 0x7C00u) == 0x7C00u) | ((__half_as_ushort(ob1) & 0x7C00u) == 0x7C00u);
        } else {
          bad |= ((__bfloat16_as_ushort(oa0) & 0x7F80u) == 0x7F80u) | ((__bfloat16_as_ushort(ob0) & 0x7F80u) == 0x7F80u) |
                 ((__bfloat16_as_ushort(oa1) & 0x7F80u) == 0x7F80u) | ((__bfloat16_as_ushort(ob1) & 0x7F80u) == 0x7F80u);
        }
        Ta[ch * LDT + lr0] = oa0;
        Tb[ch * LDT + lr0] = ob0;
        Ta[ch * LDT + lr1] = oa1;
        Tb[ch * LDT + lr1] = ob1;
      }
      __syncthreads();
#pragma unroll
      for (int it_ = 0; it_ < (CH * (R / 8) + NTH - 1) / NTH; ++it_) {
        if ((CH * (R / 8)) % NTH != 0 && it_ * NTH + (int)threadIdx.x >= CH * (R / 8)) break;
        const int ch = ch0 + it_ * (NTH / (R / 8));
        const unsigned row = row0 + r8;
        if (row < cs) {
          const size_t at = (size_t)(j * CH + ch) * cs + row;
          *reinterpret_cast<uint4*>(a + at) = *reinterpret_cast<const uint4*>(Ta + ch * LDT + r8);
          *reinterpret_cast<uint4*>(b + at) = *reinterpret_cast<const uint4*>(Tb + ch * LDT + r8);
        }
      }
    }
  }
  if (__any_sync(0xFFFFFFFFu, bad != 0u) && lane == 0 && ovf) atomicExch(ovf, 1u);
#else
  (void)pair; (void)mask; (void)lnScale; (void)lnOffset; (void)Wt; (void)scCol;
  (void)a; (void)b; (void)t2; (void)n; (void)np; (void)cs; (void)ab1; (void)ovf;
#endif
}

bool ready() {
  cudaFuncAttributes a{}, b{}, c{}, d{};
  if (cudaFuncGetAttributes(&a, triInH16Sm12K<half, P16>) != cudaSuccess || a.ptxVersion < 120 ||
      cudaFuncGetAttributes(&b, triInH16Sm12K<half, float>) != cudaSuccess || b.ptxVersion < 120 ||
      cudaFuncGetAttributes(&c, triInH16Sm12K<__nv_bfloat16, P16>) != cudaSuccess || c.ptxVersion < 120 ||
      cudaFuncGetAttributes(&d, triInH16Sm12K<__nv_bfloat16, float>) != cudaSuccess || d.ptxVersion < 120) {
    (void)cudaGetLastError();
    return false;
  }
  if (cudaFuncSetAttribute(triInH16Sm12K<half, P16>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM) != cudaSuccess ||
      cudaFuncSetAttribute(triInH16Sm12K<half, float>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM) != cudaSuccess ||
      cudaFuncSetAttribute(triInH16Sm12K<__nv_bfloat16, P16>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM) != cudaSuccess ||
      cudaFuncSetAttribute(triInH16Sm12K<__nv_bfloat16, float>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}

void packWeights(const half* Wp, const half* Wgate, const half* Wg,
                 const float* lnS, const float* lnO, const float* th16Sc,
                 half* wtSc, float* colUnsc, cudaStream_t stream) {
  packWeightsK<<<(unsigned)((5 * C + 7) / 8), 256, 0, stream>>>(Wp, Wgate, Wg, lnS, lnO, th16Sc, wtSc, colUnsc);
}

void launchHalf(bool pair16, const float* pair, const float* mask,
                const float* lnS, const float* lnO, const half* wtSc, const float* colUnsc,
                half* a, half* b, half* t2, int n, int np, size_t cs, int ab1,
                unsigned* ovf, cudaStream_t stream) {
  if (cs == 0) return;
  const unsigned nb = (unsigned)((cs + R - 1) / R);
  if (pair16)
    triInH16Sm12K<half, P16><<<nb, WARPS * 32, SMEM, stream>>>(pair, mask, lnS, lnO, wtSc, colUnsc, a, b, t2, n, np, cs, ab1, ovf);
  else
    triInH16Sm12K<half, float><<<nb, WARPS * 32, SMEM, stream>>>(pair, mask, lnS, lnO, wtSc, colUnsc, a, b, t2, n, np, cs, ab1, ovf);
}

void launchBf16(bool pair16, const float* pair, const float* mask,
                const float* lnS, const float* lnO, const half* wtSc, const float* colUnsc,
                __nv_bfloat16* a, __nv_bfloat16* b, half* t2, int n, int np, size_t cs, int ab1,
                unsigned* ovf, cudaStream_t stream) {
  if (cs == 0) return;
  const unsigned nb = (unsigned)((cs + R - 1) / R);
  if (pair16)
    triInH16Sm12K<__nv_bfloat16, P16><<<nb, WARPS * 32, SMEM, stream>>>(pair, mask, lnS, lnO, wtSc, colUnsc, a, b, t2, n, np, cs, ab1, ovf);
  else
    triInH16Sm12K<__nv_bfloat16, float><<<nb, WARPS * 32, SMEM, stream>>>(pair, mask, lnS, lnO, wtSc, colUnsc, a, b, t2, n, np, cs, ab1, ovf);
}
}  // namespace triinh16
#endif

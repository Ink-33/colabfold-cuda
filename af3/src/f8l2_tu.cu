// f8l2_tu.cu - GeForce/Spark Blackwell (sm_120 / sm_121) L2-tiled 2-CTA/SM FP8 pair attention (flash8, default mode).
// 0-ulp SHA-256 bit-exact to stock flash8<4, 64, 1, 3, SPEC, NOGATE> (same BK=64 key tiles & per-16-row SPEC maxima).
// Guarded strictly by #if LF_FLASH8_L2_SM12 (empty TU when 0) and device body guarded by sm_120/sm_121 so 7-arch
// builds (sm_75,80,89,90a,100a,120,121) stay 100% clean.
#include "f8l2.h"
#if LF_FLASH8_L2_SM12
#include <algorithm>
#include <cmath>

namespace f8l2 {
static_assert(SMEM == 49152 && (size_t)MINB * (SMEM + 1024) <= 101376, "2 CTAs/SM fit sm_120/sm_121 99 KB max dynamic SMEM");

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)
#define F8L2_DEV 1
#else
#define F8L2_DEV 0
#endif

#if F8L2_DEV
constexpr float LOG2E = 1.4426950408889634f;

__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void cpAsync16(void* dst, const void* src, bool ok) {
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(su(dst)), "l"(src), "r"(ok ? 16 : 0) : "memory");
}
__device__ __forceinline__ void cpCommit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }
template <int N> __device__ __forceinline__ void cpWait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }
__device__ __forceinline__ void ldsm4(uint32_t* r, const void* p) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(su(p)) : "memory");
}
__device__ __forceinline__ void mma8h(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
               : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma8f(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma8f_lsum(float& d0, float& d2, const uint32_t* a, uint32_t b0, uint32_t b1) {
  float d[2];
  asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,0f00000000,%2,0f00000000};\n"
               : "+f"(d0), "=f"(d[0]), "+f"(d2), "=f"(d[1])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
  asm volatile("" :: "f"(d[0]), "f"(d[1]));
}
__device__ __forceinline__ uint32_t ex2h2(uint32_t u) {
  uint32_t r;
  asm("ex2.approx.f16x2 %0, %1;" : "=r"(r) : "r"(u));
  return r;
}
__device__ __forceinline__ uint32_t e4m3x2(uint32_t h2) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(r) : "r"(h2));
  return r;
}
#endif

template <bool SPEC, bool NOGATE>
__global__ void __launch_bounds__(WARPS * RR * 32, MINB)
flash8L2Sm12K(const half* __restrict__ qkvg, const uint8_t* __restrict__ K8, const uint8_t* __restrict__ Vt8,
              const half* __restrict__ bias, int biasStride, half* __restrict__ out, int n, int NK, int heads,
              size_t rows, float scale, const float* __restrict__ qBias, int sw) {
#if F8L2_DEV
  constexpr int D = 32, NT = WARPS * RR * 32, NTR = WARPS * 32;
  constexpr int KROW = D, VROW = BK, KT = BK * KROW, VT = D * VROW;
  constexpr int ES = D * 4 + 32, EW = 16 * ES;                       // exact stock flash8 float staging for NOGATE=false
  static_assert((size_t)WARPS * RR * EW <= SMEM, "epilogue staging fits stages");
  extern __shared__ __align__(16) unsigned char smem[];
  const int rg = (int)threadIdx.x / NTR, tr = (int)threadIdx.x % NTR;
  const int warp = tr >> 5, lane = (int)threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const size_t perHead = (rows + RR - 1) / RR;
  size_t b, qt;
  if (sw > 0) {
    const size_t nq = gridDim.x, L = (size_t)blockIdx.y * nq + blockIdx.x, perHeadBlocks = perHead * nq;
    const size_t r = L % perHeadBlocks, group = r / ((size_t)sw * nq), within = r % ((size_t)sw * nq);
    const size_t left = perHead - group * sw, gsz = left < (size_t)sw ? left : (size_t)sw;
    b = (L / perHeadBlocks) * perHead + group * sw + within % gsz; qt = within / gsz;
  } else { b = blockIdx.y; qt = blockIdx.x; }
  const int h = (int)(b / perHead);
  size_t rl = (b % perHead) * RR + rg;
  const bool live = rl < rows;
  if (!live) rl = rows - 1;
  const int W = heads * D, q0 = (int)qt * BQ;

  auto Kst = [&](int s) { return smem + s * STAGE + (size_t)rg * (KT + VT); };
  auto Vst = [&](int s) { return Kst(s) + KT; };
  auto Bst = [&](int s) { return reinterpret_cast<half*>(smem + s * STAGE + (size_t)RR * (KT + VT)); };
  auto kOff = [](int r, int c) { return r * KROW + ((c ^ ((r >> 2) & 1)) << 4); };
  auto vOff = [](int r, int c) { return r * VROW + ((c ^ ((r >> 1) & 3)) << 4); };
  auto bSwz = [](int r, int c8) { return (c8 ^ (r & 7)) * 8; };

  const uint8_t* kRow = K8 + (rl * n) * (size_t)W + h * D;
  const uint8_t* vRow = Vt8 + ((rl * heads + h) * (size_t)D) * NK;
  auto issue = [&](int j0, int st) {
    uint8_t* Ks = Kst(st); uint8_t* Vs = Vst(st); half* Bs = Bst(st);
    for (int u = tr; u < BK * 2; u += NTR) {
      const int r = u >> 1, c = u & 1, key = j0 + r;
      cpAsync16(Ks + kOff(r, c), kRow + (size_t)(key < n ? key : 0) * W + c * 16, key < n);
    }
    for (int u = tr; u < D * (BK / 16); u += NTR) {
      const int r = u / (BK / 16), c = u % (BK / 16);
      cpAsync16(Vs + vOff(r, c), vRow + (size_t)r * NK + j0 + c * 16, true);
    }
#pragma unroll 1
    for (int u = (int)threadIdx.x; u < BQ * (BK / 8); u += NT) {
      const int qi = u / (BK / 8), c8 = u % (BK / 8), i = q0 + qi, j = j0 + c8 * 8;
      const bool ok = i < n && j < n;
      cpAsync16(Bs + qi * BK + bSwz(qi, c8), ok ? bias + ((size_t)h * n + i) * biasStride + j : bias, ok);
    }
    cpCommit();
  };
  issue(0, 0);

  uint32_t qa[MT][4];
  const float qScale = scale * LOG2E;
  {
    const half* qBase = qkvg + (rl * n) * (size_t)(4 * W) + h * D;
    auto q4 = [&](int i, int e) -> uint32_t {
      if (i >= n) return 0u;
      const uint2 w2 = *reinterpret_cast<const uint2*>(qBase + (size_t)i * (4 * W) + e);
      float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&w2.x));
      float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&w2.y));
      if (qBias) {
        f0.x += qBias[h * D + e];     f0.y += qBias[h * D + e + 1];
        f1.x += qBias[h * D + e + 2]; f1.y += qBias[h * D + e + 3];
      }
      const half2 lo = __floats2half2_rn(f0.x * qScale, f0.y * qScale);
      const half2 hi = __floats2half2_rn(f1.x * qScale, f1.y * qScale);
      return e4m3x2(*reinterpret_cast<const uint32_t*>(&lo)) | (e4m3x2(*reinterpret_cast<const uint32_t*>(&hi)) << 16);
    };
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int i0 = q0 + warp * 16 * MT + mt * 16 + g, e0 = tig * 4;
      qa[mt][0] = q4(i0, e0); qa[mt][1] = q4(i0 + 8, e0);
      qa[mt][2] = q4(i0, e0 + 16); qa[mt][3] = q4(i0 + 8, e0 + 16);
    }
  }

  float o[MT][D / 8][4] = {}, lsum[MT][2] = {}, mx[MT][2];
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) mx[mt][0] = mx[mt][1] = -INFINITY;
  const int tiles = (n + BK - 1) / BK;
  const int bRowL = ((lane >> 3) & 1) * 8 + (lane & 7);
  const int bCAdd = lane >> 4;
  for (int tile = 0; tile < tiles; ++tile) {
    const int st = tile & 1;
    cpWait<0>(); __syncthreads();
    if (tile + 1 < tiles) issue((tile + 1) * BK, st ^ 1);
    const uint8_t* Ks = Kst(st); const uint8_t* Vs = Vst(st); const half* Bs = Bst(st);
    uint32_t sh[MT][BK / 8][2];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const int qr = warp * 16 * MT + mt * 16 + bRowL;
#pragma unroll
      for (int nt = 0; nt < BK / 8; nt += 2) {
        uint32_t r4[4];
        ldsm4(r4, Bs + qr * BK + bSwz(bRowL, nt + bCAdd));
        sh[mt][nt][0] = r4[0]; sh[mt][nt][1] = r4[1]; sh[mt][nt + 1][0] = r4[2]; sh[mt][nt + 1][1] = r4[3];
      }
      if (tile == tiles - 1) {
#pragma unroll
        for (int nt = 0; nt < BK / 8; ++nt) {
          const int jg = tile * BK + nt * 8 + tig * 2;
          if (jg >= n) { sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFF0000u) | 0xFC00u; sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFF0000u) | 0xFC00u; }
          if (jg + 1 >= n) { sh[mt][nt][0] = (sh[mt][nt][0] & 0xFFFFu) | 0xFC000000u; sh[mt][nt][1] = (sh[mt][nt][1] & 0xFFFFu) | 0xFC000000u; }
        }
      }
    }
#pragma unroll
    for (int nt = 0; nt < BK / 8; nt += 2) {
      uint32_t kb[4];
      const int qm = lane >> 3, key = nt * 8 + (qm >> 1) * 8 + (lane & 7);
      ldsm4(kb, Ks + kOff(key, qm & 1));
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) { mma8h(sh[mt][nt], qa[mt], kb[0], kb[1]); mma8h(sh[mt][nt + 1], qa[mt], kb[2], kb[3]); }
    }
    __half2 hn[MT][2];
    bool full[MT];
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) full[mt] = true;
    if constexpr (SPEC) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        __half2 x0 = *reinterpret_cast<__half2*>(&sh[mt][0][0]), x1 = *reinterpret_cast<__half2*>(&sh[mt][0][1]);
#pragma unroll
        for (int nt = 1; nt < BK / 8; ++nt) { x0 = __hmax2(x0, *reinterpret_cast<__half2*>(&sh[mt][nt][0])); x1 = __hmax2(x1, *reinterpret_cast<__half2*>(&sh[mt][nt][1])); }
        const bool over = fmaxf(__low2float(x0), __high2float(x0)) > mx[mt][0] + 0.5f || fmaxf(__low2float(x1), __high2float(x1)) > mx[mt][1] + 0.5f;
        full[mt] = __any_sync(~0u, over);
        if (!full[mt]) { hn[mt][0] = __float2half2_rn(mx[mt][0] - 8.f); hn[mt][1] = __float2half2_rn(mx[mt][1] - 8.f); }
      }
    }
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) if (full[mt]) {
      __half2 x0 = *reinterpret_cast<__half2*>(&sh[mt][0][0]), x1 = *reinterpret_cast<__half2*>(&sh[mt][0][1]);
#pragma unroll
      for (int nt = 1; nt < BK / 8; ++nt) { x0 = __hmax2(x0, *reinterpret_cast<__half2*>(&sh[mt][nt][0])); x1 = __hmax2(x1, *reinterpret_cast<__half2*>(&sh[mt][nt][1])); }
      float t0 = fmaxf(__low2float(x0), __high2float(x0)), t1 = fmaxf(__low2float(x1), __high2float(x1));
      t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 1)); t0 = fmaxf(t0, __shfl_xor_sync(~0u, t0, 2));
      t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 1)); t1 = fmaxf(t1, __shfl_xor_sync(~0u, t1, 2));
      const float n0 = __half2float(__float2half(fmaxf(mx[mt][0], t0))), n1 = __half2float(__float2half(fmaxf(mx[mt][1], t1)));
      const float c0 = exp2f(mx[mt][0] - n0), c1 = exp2f(mx[mt][1] - n1);
      mx[mt][0] = n0; mx[mt][1] = n1;
#pragma unroll
      for (int et = 0; et < D / 8; ++et) { o[mt][et][0] *= c0; o[mt][et][1] *= c0; o[mt][et][2] *= c1; o[mt][et][3] *= c1; }
      lsum[mt][0] *= c0; lsum[mt][1] *= c1;
      hn[mt][0] = __float2half2_rn(n0 - 8.f); hn[mt][1] = __float2half2_rn(n1 - 8.f);
    }
    uint32_t paAll[BK / 32][MT][4];
#pragma unroll
    for (int t = 0; t < BK / 32; ++t) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        auto e = [&](int nt, int hr) {
          __half2 d = __hsub2(*reinterpret_cast<__half2*>(&sh[mt][nt][hr]), hn[mt][hr]);
          return e4m3x2(ex2h2(*reinterpret_cast<uint32_t*>(&d)));
        };
        paAll[t][mt][0] = e(4 * t, 0) | (e(4 * t + 1, 0) << 16);
        paAll[t][mt][1] = e(4 * t, 1) | (e(4 * t + 1, 1) << 16);
        paAll[t][mt][2] = e(4 * t + 2, 0) | (e(4 * t + 3, 0) << 16);
        paAll[t][mt][3] = e(4 * t + 2, 1) | (e(4 * t + 3, 1) << 16);
      }
    }
#pragma unroll
    for (int t = 0; t < BK / 32; ++t) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
        mma8f_lsum(lsum[mt][0], lsum[mt][1], paAll[t][mt], 0x38383838u, 0x38383838u);
#pragma unroll
      for (int et = 0; et < D / 8; et += 2) {
        uint32_t vb[4];
        const int qm = lane >> 3, dim = et * 8 + (qm >> 1) * 8 + (lane & 7);
        ldsm4(vb, Vs + vOff(dim, t * 2 + (qm & 1)));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) { mma8f(o[mt][et], paAll[t][mt], vb[0], vb[1]); mma8f(o[mt][et + 1], paAll[t][mt], vb[2], vb[3]); }
      }
    }
  }
  __syncthreads();
  if (!live) return;
  if constexpr (NOGATE) {
    // 0-conflict swizzled half staging (1024 B/warp), 0-ulp identical rounding to stock flash8 NOGATE
    uint8_t* Os = smem + (size_t)(threadIdx.x >> 5) * (16 * 64);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const float l0 = lsum[mt][0], l1 = lsum[mt][1];
      const int sw0 = (g >> 1) & 3, sw1 = ((g + 8) >> 1) & 3;
#pragma unroll
      for (int et = 0; et < D / 8; ++et) {
        const half2 z0 = __floats2half2_rn(o[mt][et][0] / l0, o[mt][et][1] / l0);
        const half2 z1 = __floats2half2_rn(o[mt][et][2] / l1, o[mt][et][3] / l1);
        *reinterpret_cast<uint32_t*>(Os + g * 64 + ((et ^ sw0) << 4) + tig * 4) = *reinterpret_cast<const uint32_t*>(&z0);
        *reinterpret_cast<uint32_t*>(Os + (g + 8) * 64 + ((et ^ sw1) << 4) + tig * 4) = *reinterpret_cast<const uint32_t*>(&z1);
      }
      __syncwarp();
#pragma unroll
      for (int u = lane; u < 16 * 4; u += 32) {
        const int r = u >> 2, c = u & 3, i = q0 + warp * 16 * MT + mt * 16 + r;
        if (i >= n) continue;
        *reinterpret_cast<uint4*>(out + (rl * n + i) * (size_t)W + h * D + c * 8) =
            *reinterpret_cast<const uint4*>(Os + r * 64 + ((c ^ ((r >> 1) & 3)) << 4));
      }
      __syncwarp();
    }
  } else {
    // Exact stock flash8 float staging so o / l is gated in f32 before rounding to f16 ONCE (0-ulp identical!)
    const half* base = qkvg + (rl * n) * (size_t)(4 * W) + h * D;
    uint8_t* Es = smem + (size_t)(threadIdx.x >> 5) * EW;
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
      const float l0 = lsum[mt][0], l1 = lsum[mt][1];
#pragma unroll
      for (int et = 0; et < D / 8; ++et) {
        const int e = et * 8 + tig * 2;
        *reinterpret_cast<float2*>(Es + g * ES + e * 4) = make_float2(o[mt][et][0] / l0, o[mt][et][1] / l0);
        *reinterpret_cast<float2*>(Es + (g + 8) * ES + e * 4) = make_float2(o[mt][et][2] / l1, o[mt][et][3] / l1);
      }
      __syncwarp();
#pragma unroll
      for (int u = lane; u < 16 * (D / 8); u += 32) {
        const int r = u / (D / 8), e = (u % (D / 8)) * 8, i = q0 + warp * 16 * MT + mt * 16 + r;
        if (i >= n) continue;
        const float4* v = reinterpret_cast<const float4*>(Es + r * ES + e * 4);
        const uint4 gt = *reinterpret_cast<const uint4*>(base + (size_t)i * (4 * W) + 3 * W + e);
        auto gated = [](float x, float y, uint32_t f) -> uint32_t {
          const float2 a = __half22float2(*reinterpret_cast<const half2*>(&f));
          const half2 z = __floats2half2_rn(x / (1.f + __expf(-a.x)), y / (1.f + __expf(-a.y)));
          return *reinterpret_cast<const uint32_t*>(&z);
        };
        const float4 v0 = v[0], v1 = v[1];
        *reinterpret_cast<uint4*>(out + (rl * n + i) * (size_t)W + h * D + e) =
            make_uint4(gated(v0.x, v0.y, gt.x), gated(v0.z, v0.w, gt.y), gated(v1.x, v1.y, gt.z), gated(v1.z, v1.w, gt.w));
      }
      __syncwarp();
    }
  }
#else
  (void)qkvg; (void)K8; (void)Vt8; (void)bias; (void)biasStride; (void)out; (void)n; (void)NK;
  (void)heads; (void)rows; (void)scale; (void)qBias; (void)sw;
#endif
}

bool ready() {
  cudaFuncAttributes a{}, b{}, c{}, d{};
  if (cudaFuncGetAttributes(&a, flash8L2Sm12K<false, false>) != cudaSuccess || a.ptxVersion < 120 ||
      cudaFuncGetAttributes(&b, flash8L2Sm12K<true, false>) != cudaSuccess || b.ptxVersion < 120 ||
      cudaFuncGetAttributes(&c, flash8L2Sm12K<false, true>) != cudaSuccess || c.ptxVersion < 120 ||
      cudaFuncGetAttributes(&d, flash8L2Sm12K<true, true>) != cudaSuccess || d.ptxVersion < 120) {
    (void)cudaGetLastError();
    return false;
  }
  if (cudaFuncSetAttribute(flash8L2Sm12K<false, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM) != cudaSuccess ||
      cudaFuncSetAttribute(flash8L2Sm12K<true, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM) != cudaSuccess ||
      cudaFuncSetAttribute(flash8L2Sm12K<false, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM) != cudaSuccess ||
      cudaFuncSetAttribute(flash8L2Sm12K<true, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}

void launch(bool spec, bool nogate,
            const half* qkvg, const uint8_t* K8, const uint8_t* Vt8, const half* bias, int biasStride,
            half* out, int n, int NK, int heads, size_t rows, float scale, const float* qBias,
            int sw, cudaStream_t stream) {
  dim3 grid((unsigned)((n + BQ - 1) / BQ), (unsigned)((rows + RR - 1) / RR * heads));
  if (nogate) {
    if (spec) flash8L2Sm12K<true, true><<<grid, 32 * WARPS * RR, SMEM, stream>>>(qkvg, K8, Vt8, bias, biasStride, out, n, NK, heads, rows, scale, qBias, sw);
    else      flash8L2Sm12K<false, true><<<grid, 32 * WARPS * RR, SMEM, stream>>>(qkvg, K8, Vt8, bias, biasStride, out, n, NK, heads, rows, scale, qBias, sw);
  } else {
    if (spec) flash8L2Sm12K<true, false><<<grid, 32 * WARPS * RR, SMEM, stream>>>(qkvg, K8, Vt8, bias, biasStride, out, n, NK, heads, rows, scale, qBias, sw);
    else      flash8L2Sm12K<false, false><<<grid, 32 * WARPS * RR, SMEM, stream>>>(qkvg, K8, Vt8, bias, biasStride, out, n, NK, heads, rows, scale, qBias, sw);
  }
}
}  // namespace f8l2
#endif

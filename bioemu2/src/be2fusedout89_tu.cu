// Standalone TU for BioEmu-2 sm_89 / sm_120a fused post-attention atom-stream mma.m16n8k16 kernels.
// Pure compile-time control: zero getenv, zero __cxa_atexit, zero mutex, zero libcuda.
#include "be2fusedout89.h"

#if LF_BE2_FUSED_OUT_SM89
#include <atomic>
#include <cstddef>
#include <cstdint>

namespace be2_fused_out89 {

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 1200)
#define BE2_FO89_DEV 1
#else
#define BE2_FO89_DEV 0
#endif

namespace {

#if BE2_FO89_DEV
static __global__ void __launch_bounds__(32) fo89ProbeK() {}
#else
static __global__ void fo89ProbeK() {}
#endif

#if BE2_FO89_DEV

#define BE2_FO89_DEVI static __device__ __forceinline__

// Rule-1 NaN-preserving clampHalf (exact match to net.cuh / be2fusedout90).
BE2_FO89_DEVI float clampHalf(float a) {
  return a < -65504.f ? -65504.f : (a > 65504.f ? 65504.f : a);
}

BE2_FO89_DEVI float fastSigm(float x) {
  float t;
  asm("tanh.approx.f32 %0, %1;\n" : "=f"(t) : "f"(0.5f * x));
  return 0.5f * t + 0.5f;
}

BE2_FO89_DEVI float fastSiluF(float x) {
  return x * fastSigm(x);
}

BE2_FO89_DEVI void ldsm4(uint32_t* r, const void* p) {
  uint32_t a = static_cast<uint32_t>(__cvta_generic_to_shared(p));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(a)
               : "memory");
}

BE2_FO89_DEVI void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

#if !LF_BE2_FUSED_OUT_SM89_LDGB
BE2_FO89_DEVI void cpAsync16(void* dst, const void* src, bool live) {
  uint32_t d = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
  int sz = live ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(d), "l"(src), "r"(sz) : "memory");
}

BE2_FO89_DEVI void cpCommit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N_WAIT>
BE2_FO89_DEVI void cpWait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
}
#endif

#if LF_BE2_FUSED_OUT_SM89_LDGB
BE2_FO89_DEVI uint4 ldB128(const void* p) {
  uint4 v;
  asm volatile("ld.global.nc.L1::evict_last.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
               : "l"(p));
  return v;
}

// 2-stage 4-lane __shfl_xor_sync transpose turning row-major [N=8, K=32] half uint4
// loads (t in 0..3 holds k=t*8..t*8+7) into mma.m16n8k16 B fragments:
//   (b0, b1) for k=0..15, (b2, b3) for k=16..31.
BE2_FO89_DEVI void transpose4x4B(const uint4& v, int t,
                                 uint32_t& b0, uint32_t& b1,
                                 uint32_t& b2, uint32_t& b3) {
  const bool p1 = (t & 1) != 0;
  const uint32_t e0 = __shfl_xor_sync(0xffffffffu, p1 ? v.x : v.y, 1);
  const uint32_t e1 = __shfl_xor_sync(0xffffffffu, p1 ? v.z : v.w, 1);
  const uint32_t a0 = p1 ? e0  : v.x;
  const uint32_t a1 = p1 ? v.y : e0;
  const uint32_t a2 = p1 ? e1  : v.z;
  const uint32_t a3 = p1 ? v.w : e1;
  const bool p2 = (t & 2) != 0;
  const uint32_t f0 = __shfl_xor_sync(0xffffffffu, p2 ? a0 : a2, 2);
  const uint32_t f1 = __shfl_xor_sync(0xffffffffu, p2 ? a1 : a3, 2);
  b0 = p2 ? f0 : a0;
  b1 = p2 ? f1 : a1;
  b2 = p2 ? a2 : f0;
  b3 = p2 ? a3 : f1;
}
#endif

BE2_FO89_DEVI void zeroAcc(float (&acc)[8][4]) {
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    acc[i][0] = 0.f;
    acc[i][1] = 0.f;
    acc[i][2] = 0.f;
    acc[i][3] = 0.f;
  }
}

// Common Phase 1B: x += gate_a * h, FP32 LayerNorm across both wn warps via G0 SMEM,
// write clamped FP16 hhMid into hhK0Smem (wn=0) and hhK1Smem (wn=1).
BE2_FO89_DEVI void phase1B_AdaLN(float (&work)[8][4],
                                 float* __restrict__ x,
                                 const float* __restrict__ cond,
                                 const int* __restrict__ map,
                                 const int* __restrict__ stepIdxBatch,
                                 int stepLayer, size_t condStride,
                                 size_t m0, size_t rows,
                                 float* __restrict__ redSmem,
                                 half* __restrict__ hhK0Smem,
                                 half* __restrict__ hhK1Smem,
                                 int rA, int rB,
                                 int wn, int gq, int t) {
  constexpr size_t D = 128u;
  constexpr size_t LDC = 768u;
  const size_t rowA = m0 + static_cast<size_t>(rA);
  const size_t rowB = m0 + static_cast<size_t>(rB);
  const bool okA = rowA < rows;
  const bool okB = rowB < rows;
  const float* condEff = cond + (stepIdxBatch
      ? (static_cast<size_t>(stepLayer) * static_cast<size_t>(__ldg(stepIdxBatch + 1)) +
         static_cast<size_t>(__ldg(stepIdxBatch + 0))) * condStride
      : 0u);
  const size_t crA = okA ? (map ? static_cast<size_t>(__ldg(map + rowA)) : rowA) : 0u;
  const size_t crB = okB ? (map ? static_cast<size_t>(__ldg(map + rowB)) : rowB) : 0u;
  const float* condA = condEff + crA * LDC;
  const float* condB = condEff + crB * LDC;
  float* xRowA = x + rowA * D;
  float* xRowB = x + rowB * D;
  const int colBase = wn * 64;
  float sumA = 0.f;
  float sumB = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int col = colBase + j * 8 + t * 2;
    if (okA) {
      float2 xv = *reinterpret_cast<const float2*>(xRowA + col);
      const float2 gv = __ldg(reinterpret_cast<const float2*>(condA + 256u + col));
      xv.x += gv.x * work[j][0];
      xv.y += gv.y * work[j][1];
      *reinterpret_cast<float2*>(xRowA + col) = xv;
      work[j][0] = xv.x;
      work[j][1] = xv.y;
      sumA += xv.x + xv.y;
    }
    if (okB) {
      float2 xv = *reinterpret_cast<const float2*>(xRowB + col);
      const float2 gv = __ldg(reinterpret_cast<const float2*>(condB + 256u + col));
      xv.x += gv.x * work[j][2];
      xv.y += gv.y * work[j][3];
      *reinterpret_cast<float2*>(xRowB + col) = xv;
      work[j][2] = xv.x;
      work[j][3] = xv.y;
      sumB += xv.x + xv.y;
    }
  }
  sumA += __shfl_xor_sync(0xffffffffu, sumA, 1);
  sumA += __shfl_xor_sync(0xffffffffu, sumA, 2);
  sumB += __shfl_xor_sync(0xffffffffu, sumB, 1);
  sumB += __shfl_xor_sync(0xffffffffu, sumB, 2);
  if (t == 0) {
    redSmem[2 * rA + wn] = sumA;
    redSmem[2 * rB + wn] = sumB;
  }
  __syncthreads();

  const float meanA = (redSmem[2 * rA + 0] + redSmem[2 * rA + 1]) * (1.f / 128.f);
  const float meanB = (redSmem[2 * rB + 0] + redSmem[2 * rB + 1]) * (1.f / 128.f);
  float varA = 0.f;
  float varB = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    if (okA) {
      const float d0 = work[j][0] - meanA;
      const float d1 = work[j][1] - meanA;
      varA += d0 * d0 + d1 * d1;
    }
    if (okB) {
      const float d2 = work[j][2] - meanB;
      const float d3 = work[j][3] - meanB;
      varB += d2 * d2 + d3 * d3;
    }
  }
  varA += __shfl_xor_sync(0xffffffffu, varA, 1);
  varA += __shfl_xor_sync(0xffffffffu, varA, 2);
  varB += __shfl_xor_sync(0xffffffffu, varB, 1);
  varB += __shfl_xor_sync(0xffffffffu, varB, 2);
  if (t == 0) {
    redSmem[128 + 2 * rA + wn] = varA;
    redSmem[128 + 2 * rB + wn] = varB;
  }
  __syncthreads();

  const float invA = rsqrtf((redSmem[128 + 2 * rA + 0] + redSmem[128 + 2 * rA + 1]) * (1.f / 128.f) + 1e-5f);
  const float invB = rsqrtf((redSmem[128 + 2 * rB + 0] + redSmem[128 + 2 * rB + 1]) * (1.f / 128.f) + 1e-5f);

  half* hhDst = (wn == 0) ? hhK0Smem : hhK1Smem;
#pragma unroll
  for (int j = 0; j < 8; ++j) {
    const int localCol = j * 8 + t * 2;
    const int col = colBase + localCol;
    const int offA = swz64(rA, localCol);
    const int offB = swz64(rB, localCol);
    if (okA) {
      const float2 a0 = __ldg(reinterpret_cast<const float2*>(condA + 384u + col));
      const float2 b0 = __ldg(reinterpret_cast<const float2*>(condA + 512u + col));
      const float n0 = (work[j][0] - meanA) * invA * (1.f + a0.x) + b0.x;
      const float n1 = (work[j][1] - meanA) * invA * (1.f + a0.y) + b0.y;
      *reinterpret_cast<half2*>(&hhDst[offA]) = __floats2half2_rn(clampHalf(n0), clampHalf(n1));
    } else {
      *reinterpret_cast<uint32_t*>(&hhDst[offA]) = 0u;
    }
    if (okB) {
      const float2 a0 = __ldg(reinterpret_cast<const float2*>(condB + 384u + col));
      const float2 b0 = __ldg(reinterpret_cast<const float2*>(condB + 512u + col));
      const float n0 = (work[j][2] - meanB) * invB * (1.f + a0.x) + b0.x;
      const float n1 = (work[j][3] - meanB) * invB * (1.f + a0.y) + b0.y;
      *reinterpret_cast<half2*>(&hhDst[offB]) = __floats2half2_rn(clampHalf(n0), clampHalf(n1));
    } else {
      *reinterpret_cast<uint32_t*>(&hhDst[offB]) = 0u;
    }
  }
  (void)gq;
}

// Common SwiGLU/64 write: wn=0 owns g cols 0..31, wn=1 owns g cols 32..63.
BE2_FO89_DEVI void writeSwigluTile(const float (&work)[8][4], half* __restrict__ gCurSmem,
                                   int wn, int rA, int rB, int t) {
  constexpr float invS = 1.f / 64.f;
  const int gBase = wn * 32;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int gCol = gBase + j * 8 + t * 2;
    const float gA0 = fastSiluF(work[j][0]) * (work[4 + j][0] * invS);
    const float gA1 = fastSiluF(work[j][1]) * (work[4 + j][1] * invS);
    const float gB0 = fastSiluF(work[j][2]) * (work[4 + j][2] * invS);
    const float gB1 = fastSiluF(work[j][3]) * (work[4 + j][3] * invS);
    *reinterpret_cast<half2*>(&gCurSmem[swz64(rA, gCol)]) = __floats2half2_rn(gA0, gA1);
    *reinterpret_cast<half2*>(&gCurSmem[swz64(rB, gCol)]) = __floats2half2_rn(gB0, gB1);
  }
}

// Common Phase 3 epilogue: tOut = 64*tAcc, or in-place x += cond[5D..6D) * (64*tAcc).
BE2_FO89_DEVI void phase3_Epilogue(const float (&tAcc)[8][4],
                                   float* __restrict__ x,
                                   float* __restrict__ tOut,
                                   const float* __restrict__ cond,
                                   const int* __restrict__ map,
                                   const int* __restrict__ stepIdxBatch,
                                   int stepLayer, size_t condStride,
                                   size_t rows,
                                   int rA, int rB,
                                   int wn, int t) {
  constexpr size_t D = 128u;
  constexpr size_t LDC = 768u;
  const size_t rBase = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(BM);
  const size_t rowA = rBase + static_cast<size_t>(rA);
  const size_t rowB = rBase + static_cast<size_t>(rB);
  const bool okA = rowA < rows;
  const bool okB = rowB < rows;
  const int colBase = wn * 64;
  if (tOut) {
    float* tRowA = tOut + rowA * D;
    float* tRowB = tOut + rowB * D;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int col = colBase + j * 8 + t * 2;
      if (okA) {
        *reinterpret_cast<float2*>(tRowA + col) =
            make_float2(64.f * tAcc[j][0], 64.f * tAcc[j][1]);
      }
      if (okB) {
        *reinterpret_cast<float2*>(tRowB + col) =
            make_float2(64.f * tAcc[j][2], 64.f * tAcc[j][3]);
      }
    }
  } else {
    const float* condEff = cond + (stepIdxBatch
        ? (static_cast<size_t>(stepLayer) * static_cast<size_t>(__ldg(stepIdxBatch + 1)) +
           static_cast<size_t>(__ldg(stepIdxBatch + 0))) * condStride
        : 0u);
    asm volatile("" : "+l"(condEff));
    const size_t crA = okA ? (map ? static_cast<size_t>(__ldg(map + rowA)) : rowA) : 0u;
    const size_t crB = okB ? (map ? static_cast<size_t>(__ldg(map + rowB)) : rowB) : 0u;
    const float* condA = condEff + crA * LDC;
    const float* condB = condEff + crB * LDC;
    float* xRowA = x + rowA * D;
    float* xRowB = x + rowB * D;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const int col = colBase + j * 8 + t * 2;
      if (okA) {
        float2 xv = *reinterpret_cast<const float2*>(xRowA + col);
        const float2 gm = __ldg(reinterpret_cast<const float2*>(condA + 640u + col));
        xv.x += gm.x * (64.f * tAcc[j][0]);
        xv.y += gm.y * (64.f * tAcc[j][1]);
        *reinterpret_cast<float2*>(xRowA + col) = xv;
      }
      if (okB) {
        float2 xv = *reinterpret_cast<const float2*>(xRowB + col);
        const float2 gm = __ldg(reinterpret_cast<const float2*>(condB + 640u + col));
        xv.x += gm.x * (64.f * tAcc[j][2]);
        xv.y += gm.y * (64.f * tAcc[j][3]);
        *reinterpret_cast<float2*>(xRowB + col) = xv;
      }
    }
  }
}

#if !LF_BE2_FUSED_OUT_SM89_LDGB
BE2_FO89_DEVI void mma32Smem(float (&acc)[8][4], const half* As, const half* Ws,
                             int wm, int wn, int lane, int kBase) {
#pragma unroll
  for (int kk = 0; kk < 32; kk += 16) {
    uint32_t a[4];
    ldsm4(a, As + swz64(wm * 16 + (lane & 15), kBase + kk + (lane >> 4) * 8));
#pragma unroll
    for (int nb = 0; nb < 4; ++nb) {
      uint32_t b[4];
      ldsm4(b, Ws + swz32(wn * 64 + nb * 16 + (lane & 7) + ((lane >> 4) << 3),
                          kk + (((lane >> 3) & 1) << 3)));
      mma16816(acc[2 * nb],     a, b[0], b[1]);
      mma16816(acc[2 * nb + 1], a, b[2], b[3]);
    }
  }
}
#endif

#if LF_BE2_FUSED_OUT_SM89_LDGB
BE2_FO89_DEVI void mmaK32WO(float (&acc)[8][4], const half* As, const half* wO,
                            int wm, int wn, int lane, int gq, int t, int kBase, int kOff) {
  uint32_t a0[4], a1[4];
  ldsm4(a0, As + swz64(wm * 16 + (lane & 15), kBase + (lane >> 4) * 8));
  ldsm4(a1, As + swz64(wm * 16 + (lane & 15), kBase + 16 + (lane >> 4) * 8));
  const int c8 = kOff + t * 8;
  const half* base = wO + static_cast<size_t>(wn * 64 + gq) * 128u + c8;
#pragma unroll
  for (int nb = 0; nb < 8; ++nb) {
    const uint4 cur = ldB128(base + static_cast<size_t>(nb * 8) * 128u);
    uint32_t b0, b1, b2, b3;
    transpose4x4B(cur, t, b0, b1, b2, b3);
    mma16816(acc[nb], a0, b0, b1);
    mma16816(acc[nb], a1, b2, b3);
  }
}

BE2_FO89_DEVI void mmaK32W12(float (&acc)[8][4], const half* As, const half* w12,
                             int wm, int wn, int lane, int gq, int t, int ci, int kBase, int kOff) {
  uint32_t a0[4], a1[4];
  ldsm4(a0, As + swz64(wm * 16 + (lane & 15), kBase + (lane >> 4) * 8));
  ldsm4(a1, As + swz64(wm * 16 + (lane & 15), kBase + 16 + (lane >> 4) * 8));
  const int c8 = kOff + t * 8;
  const half* base = w12 + static_cast<size_t>(2 * ci + wn * 64 + interleaved4W1Row(gq)) * 128u + c8;
#pragma unroll
  for (int nb = 0; nb < 8; ++nb) {
    const size_t rowOff = static_cast<size_t>((nb & 3) * 16 + ((nb >= 4) ? 4 : 0)) * 128u;
    const uint4 cur = ldB128(base + rowOff);
    uint32_t b0, b1, b2, b3;
    transpose4x4B(cur, t, b0, b1, b2, b3);
    mma16816(acc[nb], a0, b0, b1);
    mma16816(acc[nb], a1, b2, b3);
  }
}

BE2_FO89_DEVI void mmaK32W3(float (&acc)[8][4], const half* Gs, const half* w3,
                            int wm, int wn, int lane, int gq, int t, int I, int ci, int kOff) {
  uint32_t a0[4], a1[4];
  ldsm4(a0, Gs + swz64(wm * 16 + (lane & 15), kOff + (lane >> 4) * 8));
  ldsm4(a1, Gs + swz64(wm * 16 + (lane & 15), kOff + 16 + (lane >> 4) * 8));
  const size_t iStr = static_cast<size_t>(I);
  const int c8 = ci + kOff + t * 8;
#pragma unroll
  for (int nb = 0; nb < 8; ++nb) {
    const uint4 cur = ldB128(w3 + static_cast<size_t>(wn * 64 + nb * 8 + gq) * iStr + c8);
    uint32_t b0, b1, b2, b3;
    transpose4x4B(cur, t, b0, b1, b2, b3);
    mma16816(acc[nb], a0, b0, b1);
    mma16816(acc[nb], a1, b2, b3);
  }
}
#endif

#endif  // BE2_FO89_DEV

}  // namespace

#if !LF_BE2_FUSED_OUT_SM89_LDGB
// Variant 0: 2-stage cp.async (BM=64, BN=128, BK_W=32, 256 thr, SMEM=40,960 B, 2 CTAs/SM).
__global__ void __launch_bounds__(NTHR, MIN_BLOCKS)
postMegaAtom128CpK(const half* __restrict__ hhIn, const half* __restrict__ wO,
                   float* __restrict__ x, const float* __restrict__ cond,
                   const int* __restrict__ map,
                   const half* __restrict__ w12, const half* __restrict__ w3,
                   float* __restrict__ tOut,
                   size_t rows, int I,
                   const int* __restrict__ stepIdxBatch, int stepLayer, size_t condStride) {
#if BE2_FO89_DEV
  using L = PostLayoutCp;
  constexpr size_t D = 128u;
  extern __shared__ __align__(16) uint8_t dynSmem[];
  half* hhK0Smem = reinterpret_cast<half*>(dynSmem + L::HH_K0_OFF);
  half* hhK1Smem = reinterpret_cast<half*>(dynSmem + L::HH_K1_OFF);
  half* g0Smem   = reinterpret_cast<half*>(dynSmem + L::G0_OFF);
  half* w0Smem   = reinterpret_cast<half*>(dynSmem + L::W0_OFF);
  half* w1Smem   = reinterpret_cast<half*>(dynSmem + L::W1_OFF);

  const size_t m0 = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(BM);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 1;
  const int wn = warp & 1;
  const int gq = lane >> 2;
  const int t = lane & 3;
  const int rA = wm * 16 + gq;
  const int rB = rA + 8;

  // Thread mapping for [64, 64] half A tiles (256 thr -> 2 passes of 16B).
  const int aRow0 = tid >> 3;
  const int aCol = (tid & 7) << 3;
  // Thread mapping for [128, 32] half W tiles (256 thr -> 2 passes of 16B).
  const int wRow0 = tid >> 2;
  const int wCol = (tid & 3) << 3;
  const int wOff0 = swz32(wRow0, wCol);
  const int wOff1 = swz32(wRow0 + 64, wCol);

  auto loadWO = [&](half* Ws, int kOff) {
    cpAsync16(Ws + wOff0, wO + static_cast<size_t>(wRow0) * D + kOff + wCol, true);
    cpAsync16(Ws + wOff1, wO + static_cast<size_t>(wRow0 + 64) * D + kOff + wCol, true);
    cpCommit();
  };

  const int w12M0 = wRow0 & 31;
  const int w12IsW2 = (wRow0 >> 5) & 1;
  const int w12Base0 = interleaved4W1Row(w12M0) + (w12IsW2 ? 4 : 0);
  const int w12Base1 = interleaved4W1Row(w12M0 + 32) + (w12IsW2 ? 4 : 0);
  auto loadW12 = [&](half* Ws, int ci, int kOff) {
    cpAsync16(Ws + wOff0, w12 + static_cast<size_t>(2 * ci + w12Base0) * D + kOff + wCol, true);
    cpAsync16(Ws + wOff1, w12 + static_cast<size_t>(2 * ci + w12Base1) * D + kOff + wCol, true);
    cpCommit();
  };

  const size_t iStr = static_cast<size_t>(I);
  auto loadW3 = [&](half* Ws, int ci, int kOff) {
    cpAsync16(Ws + wOff0, w3 + static_cast<size_t>(wRow0) * iStr + ci + kOff + wCol, true);
    cpAsync16(Ws + wOff1, w3 + static_cast<size_t>(wRow0 + 64) * iStr + ci + kOff + wCol, true);
    cpCommit();
  };

  // Phase 1: load hhIn (both halves) + wO(k=0)
  for (int p = 0; p < 2; ++p) {
    const int rr = aRow0 + p * 32;
    const size_t gr = m0 + static_cast<size_t>(rr);
    const bool live = gr < rows;
    const half* src = live ? (hhIn + gr * D + aCol) : hhIn;
    const int dst = swz64(rr, aCol);
    cpAsync16(hhK0Smem + dst, src, live);
    cpAsync16(hhK1Smem + dst, src + 64u, live);
  }
  loadWO(w0Smem, 0);
  cpWait<0>();
  __syncthreads();

  float work[8][4];
  zeroAcc(work);
  loadWO(w1Smem, 32);
  mma32Smem(work, hhK0Smem, w0Smem, wm, wn, lane, 0);
  cpWait<0>();
  __syncthreads();

  loadWO(w0Smem, 64);
  mma32Smem(work, hhK0Smem, w1Smem, wm, wn, lane, 32);
  cpWait<0>();
  __syncthreads();

  loadWO(w1Smem, 96);
  mma32Smem(work, hhK1Smem, w0Smem, wm, wn, lane, 0);
  cpWait<0>();
  __syncthreads();

  // Overlap w12(it=0, k=0) prefetch into W0 behind proj_o k=96 and Phase 1B AdaLN.
  loadW12(w0Smem, 0, 0);
  mma32Smem(work, hhK1Smem, w1Smem, wm, wn, lane, 32);
  __syncthreads();

  // Phase 1B: x += gate_a * h, LayerNorm via G0, write hhMid to hhK0/hhK1.
  phase1B_AdaLN(work, x, cond, map, stepIdxBatch, stepLayer, condStride, m0, rows,
                reinterpret_cast<float*>(g0Smem), hhK0Smem, hhK1Smem, rA, rB, wn, gq, t);

  float tAcc[8][4];
  zeroAcc(tAcc);
  cpWait<0>();
  __syncthreads();

  // Phase 2: continuous 2-stage cp.async pipeline (strictly 1 barrier per K-tile).
  const int kChunks = I >> 6;
#pragma unroll 1
  for (int it = 0; it < kChunks; ++it) {
    const int ci = it << 6;
    const bool hasNext = (it + 1 < kChunks);
    zeroAcc(work);

    loadW12(w1Smem, ci, 32);
    mma32Smem(work, hhK0Smem, w0Smem, wm, wn, lane, 0);
    cpWait<0>();
    __syncthreads();

    loadW12(w0Smem, ci, 64);
    mma32Smem(work, hhK0Smem, w1Smem, wm, wn, lane, 32);
    cpWait<0>();
    __syncthreads();

    loadW12(w1Smem, ci, 96);
    mma32Smem(work, hhK1Smem, w0Smem, wm, wn, lane, 0);
    cpWait<0>();
    __syncthreads();

    loadW3(w0Smem, ci, 0);
    mma32Smem(work, hhK1Smem, w1Smem, wm, wn, lane, 32);
    writeSwigluTile(work, g0Smem, wn, rA, rB, t);
    cpWait<0>();
    __syncthreads();

    loadW3(w1Smem, ci, 32);
    mma32Smem(tAcc, g0Smem, w0Smem, wm, wn, lane, 0);
    cpWait<0>();
    __syncthreads();

    if (hasNext) {
      loadW12(w0Smem, ci + 64, 0);
    }
    mma32Smem(tAcc, g0Smem, w1Smem, wm, wn, lane, 32);
    if (hasNext) {
      cpWait<0>();
      __syncthreads();
    }
  }

  phase3_Epilogue(tAcc, x, tOut, cond, map, stepIdxBatch, stepLayer, condStride, rows, rA, rB, wn, t);
#else
  (void)hhIn; (void)wO; (void)x; (void)cond; (void)map; (void)w12; (void)w3; (void)tOut;
  (void)rows; (void)I; (void)stepIdxBatch; (void)stepLayer; (void)condStride;
  __trap();
#endif
}
#endif

#if LF_BE2_FUSED_OUT_SM89_LDGB
// Variant 1: LDG_B (BM=64, BN=128, BK_W=32, 256 thr, SMEM=32,768 B, 2 CTAs/SM, zero cp.async).
__global__ void __launch_bounds__(NTHR, MIN_BLOCKS)
postMegaAtom128LdgBK(const half* __restrict__ hhIn, const half* __restrict__ wO,
                     float* __restrict__ x, const float* __restrict__ cond,
                     const int* __restrict__ map,
                     const half* __restrict__ w12, const half* __restrict__ w3,
                     float* __restrict__ tOut,
                     size_t rows, int I,
                     const int* __restrict__ stepIdxBatch, int stepLayer, size_t condStride) {
#if BE2_FO89_DEV
  using L = PostLayoutLdgB;
  constexpr size_t D = 128u;
  extern __shared__ __align__(16) uint8_t dynSmem[];
  half* hhK0Smem = reinterpret_cast<half*>(dynSmem + L::HH_K0_OFF);
  half* hhK1Smem = reinterpret_cast<half*>(dynSmem + L::HH_K1_OFF);
  half* g0Smem   = reinterpret_cast<half*>(dynSmem + L::G0_OFF);
  half* g1Smem   = reinterpret_cast<half*>(dynSmem + L::G1_OFF);

  const size_t m0 = static_cast<size_t>(blockIdx.x) * static_cast<size_t>(BM);
  const int tid = static_cast<int>(threadIdx.x);
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int wm = warp >> 1;
  const int wn = warp & 1;
  const int gq = lane >> 2;
  const int t = lane & 3;
  const int rA = wm * 16 + gq;
  const int rB = rA + 8;

  // Load hhIn into hhK0/hhK1 via ldB128 + direct uint4 SMEM store (LDGSTS=0).
  const int aRow0 = tid >> 3;
  const int aCol = (tid & 7) << 3;
  const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
  for (int p = 0; p < 2; ++p) {
    const int rr = aRow0 + p * 32;
    const size_t gr = m0 + static_cast<size_t>(rr);
    const int dst = swz64(rr, aCol);
    if (gr < rows) {
      const half* src = hhIn + gr * D + aCol;
      *reinterpret_cast<uint4*>(hhK0Smem + dst) = ldB128(src);
      *reinterpret_cast<uint4*>(hhK1Smem + dst) = ldB128(src + 64u);
    } else {
      *reinterpret_cast<uint4*>(hhK0Smem + dst) = zero4;
      *reinterpret_cast<uint4*>(hhK1Smem + dst) = zero4;
    }
  }
  __syncthreads();

  float work[8][4];
  zeroAcc(work);
  mmaK32WO(work, hhK0Smem, wO, wm, wn, lane, gq, t, 0,  0);
  mmaK32WO(work, hhK0Smem, wO, wm, wn, lane, gq, t, 32, 32);
  mmaK32WO(work, hhK1Smem, wO, wm, wn, lane, gq, t, 0,  64);
  mmaK32WO(work, hhK1Smem, wO, wm, wn, lane, gq, t, 32, 96);
  // Ensure all warps finish reading hhIn from hhK0/hhK1 before Phase 1B overwrites them.
  __syncthreads();

  phase1B_AdaLN(work, x, cond, map, stepIdxBatch, stepLayer, condStride, m0, rows,
                reinterpret_cast<float*>(g0Smem), hhK0Smem, hhK1Smem, rA, rB, wn, gq, t);
  __syncthreads();

  float tAcc[8][4];
  zeroAcc(tAcc);

  // Phase 2: G0/G1 ping-pong with strictly 1 __syncthreads() per K-chunk!
  const int kChunks = I >> 6;
#pragma unroll 1
  for (int it = 0; it < kChunks; ++it) {
    const int ci = it << 6;
    half* gCur = (it & 1) ? g1Smem : g0Smem;
    zeroAcc(work);
    mmaK32W12(work, hhK0Smem, w12, wm, wn, lane, gq, t, ci, 0,  0);
    mmaK32W12(work, hhK0Smem, w12, wm, wn, lane, gq, t, ci, 32, 32);
    mmaK32W12(work, hhK1Smem, w12, wm, wn, lane, gq, t, ci, 0,  64);
    mmaK32W12(work, hhK1Smem, w12, wm, wn, lane, gq, t, ci, 32, 96);
    writeSwigluTile(work, gCur, wn, rA, rB, t);
    __syncthreads();
    mmaK32W3(tAcc, gCur, w3, wm, wn, lane, gq, t, I, ci, 0);
    mmaK32W3(tAcc, gCur, w3, wm, wn, lane, gq, t, I, ci, 32);
  }

  phase3_Epilogue(tAcc, x, tOut, cond, map, stepIdxBatch, stepLayer, condStride, rows, rA, rB, wn, t);
#else
  (void)hhIn; (void)wO; (void)x; (void)cond; (void)map; (void)w12; (void)w3; (void)tOut;
  (void)rows; (void)I; (void)stepIdxBatch; (void)stepLayer; (void)condStride;
  __trap();
#endif
}
#endif

namespace {

constexpr int MAX_DEVS = 64;
std::atomic<uint8_t> gDevState[MAX_DEVS];

bool streamIsCapturing(cudaStream_t stream) {
  cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(stream, &st) != cudaSuccess) {
    (void)cudaGetLastError();
    return true;
  }
  return st != cudaStreamCaptureStatusNone;
}

template <class K>
bool configureKernel89(K fn, int cc, uint32_t dynSmem, uint32_t maxOptin) {
  cudaFuncAttributes attr{};
  if (cudaFuncGetAttributes(&attr, fn) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  if (!eligibleKernelAttr(cc, attr.binaryVersion, attr.ptxVersion, attr.localSizeBytes,
                          attr.numRegs, attr.maxThreadsPerBlock, attr.sharedSizeBytes,
                          dynSmem, maxOptin)) {
    return false;
  }
  if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize,
                           static_cast<int>(dynSmem)) != cudaSuccess) {
    (void)cudaGetLastError();
    return false;
  }
  return true;
}

bool initDeviceReady(bool capturing) {
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= MAX_DEVS) {
    (void)cudaGetLastError();
    return false;
  }
  const uint8_t cur = gDevState[dev].load(std::memory_order_acquire);
  if (cur == 3u) return true;
  if (cur == 2u || capturing) return false;

  uint8_t expected = 0u;
  if (!gDevState[dev].compare_exchange_strong(expected, 1u, std::memory_order_acq_rel)) {
    while (gDevState[dev].load(std::memory_order_acquire) == 1u) {}
    return gDevState[dev].load(std::memory_order_acquire) == 3u;
  }

  bool ok = false;
  int maj = 0, min = 0, maxOptin = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
      cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
      cudaDeviceGetAttribute(&maxOptin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess) {
    const int cc = maj * 10 + min;
    if (eligibleDeviceCC(cc) && maxOptin > 0) {
      cudaFuncAttributes pa{};
      if (cudaFuncGetAttributes(&pa, fo89ProbeK) == cudaSuccess &&
          eligibleProbeAttr(cc, pa.binaryVersion, pa.ptxVersion, pa.localSizeBytes,
                            pa.maxThreadsPerBlock)) {
#if LF_BE2_FUSED_OUT_SM89_LDGB
        ok = configureKernel89(postMegaAtom128LdgBK, cc, PostLayoutLdgB::TOTAL_B,
                               static_cast<uint32_t>(maxOptin));
#else
        ok = configureKernel89(postMegaAtom128CpK, cc, PostLayoutCp::TOTAL_B,
                               static_cast<uint32_t>(maxOptin));
#endif
      }
    }
  }
  (void)cudaGetLastError();
  gDevState[dev].store(ok ? 3u : 2u, std::memory_order_release);
  return ok;
}

}  // namespace

bool canDispatchPost(size_t rows, int D, int I, int Co, size_t minRows) {
  return eligiblePostShape(rows, D, I, Co, minRows);
}

bool ready(bool capturing) {
  return initDeviceReady(capturing);
}

bool launchPostMega(const half* hhIn, const half* wO, float* x, const float* cond, const int* map,
                    const half* w12, const half* w3, float* tOut,
                    size_t rows, int D, int I, int Co,
                    const int* stepIdxBatch, int stepLayer, size_t condStride,
                    bool capturing, cudaStream_t stream, size_t minRows) {
  if (!hhIn || !wO || !x || !cond || !w12 || !w3) return false;
  if (!isAligned16Ptr(hhIn) || !isAligned16Ptr(wO) || !isAligned16Ptr(w12) || !isAligned16Ptr(w3) ||
      !isAligned8Ptr(x) || !isAligned8Ptr(cond) || (tOut && !isAligned8Ptr(tOut))) {
    return false;
  }
  if (stepIdxBatch && (stepLayer < 0 || (condStride & 1u) != 0u)) return false;
  if (!eligiblePostShape(rows, D, I, Co, minRows)) return false;
  const bool isCap = capturing || streamIsCapturing(stream);
  if (!initDeviceReady(isCap)) return false;

  const LaunchSpec ls = postLaunchSpec(rows, LF_BE2_FUSED_OUT_SM89_LDGB != 0);
  if (ls.gridX == 0u) return false;
#if LF_BE2_FUSED_OUT_SM89_LDGB
  postMegaAtom128LdgBK<<<ls.gridX, ls.threads, ls.smemBytes, stream>>>(
      hhIn, wO, x, cond, map, w12, w3, tOut, rows, I, stepIdxBatch, stepLayer, condStride);
#else
  postMegaAtom128CpK<<<ls.gridX, ls.threads, ls.smemBytes, stream>>>(
      hhIn, wO, x, cond, map, w12, w3, tOut, rows, I, stepIdxBatch, stepLayer, condStride);
#endif
  return true;
}

}  // namespace be2_fused_out89
#endif

// Wide-pair Grid Attention Input Projection + LN + Pair Bias (C in {256, 320, 384, 448, 512})
// on Ampere mma.sync (sm_80..sm_88 ONLY: bf16Kernels() && ccOf() >= 80 && ccOf() < 89).
// Gated off on Turing (sm_75), Ada (sm_89), Hopper (sm_90), and Blackwell (sm_100/sm_120).
//
// Two independently toggleable tracks (<= 0 B extra persistent VRAM, <= 0 B extra peak scratch VRAM):
//   1. Track I8 (-DLF_GRID80_I8=1, default 1; Ampere sm_80..sm_88 ONLY):
//      Runtime gate: bf16Kernels() && ccOf() >= 80 && ccOf() < 89 && int8Asked() && PAIR16 &&
//        C in {256, 320, 384, 448, 512} && 1 <= heads <= 16 && Wd > 0 && (Wd & 31) == 0 &&
//        pairs <= UINT32_MAX && smHolds(minB, minSm) && (pairs + 127) / 128 >= deviceSms() * minB
//        (and !rawBias && !gFused && !mg::splitting(pair) && !GRID_JOIN.want in gridAttention).
//      - packRF80I8K<C>: packs zero-copy Wq/Wk/Wv/Wg + Wb directly from segmentHalf (skips Wh(qkvg)
//        and paddedColumns(wb) -> saves up to 196 MB persistent VRAM) into contiguous
//        [NT64][KC][64][64] perm32-ordered int8 slabs + [KS][16][32] Wb + per-col inv scales.
//      - gridInI8RegFused80K<C, PT, TR, WHOLE_K>: single-kernel fused LN + direct 16-head bias +
//        QKV/Gate IMMA.16832.S8 projection:
//          * Zero X8 HBM traffic, zero grid.rawbias (-59 MB scratch), zero biasLayoutK, zero addGateBiasK.
//          * Register-resident xa[2][KS][4] via warp-private int8 Xs (zero LDSM(A), 4.00 IMMA/LDSM).
//          * WHOLE_K=true (SMEM = 128*C = 32..64 KB, 1 BAR.SYNC per 64 output cols -> 3/2/2/2/2 CTAs/SM
//            on 164 KB sm_80 A100/A30 and 3/2/2 on 100 KB sm_86 for C<=384).
//          * WHOLE_K=false fallback (BK=64 STAGES=4 continuous cp.async, SMEM = 80*C+512 = 35.5/40.5 KB)
//            for C in {448, 512} on 100 KB cards -> preserves 2 CTAs/SM everywhere.
//          * Zero-SMEM direct STG.128 epilogue via perm32 + fused gateBias.
//   2. Track F16 (-DLF_GRID80_F16=1, default 1; Ampere sm_80..sm_88 ONLY):
//      Runtime gate: bf16Kernels() && ccOf() >= 80 && ccOf() < 89 &&
//        C in {256, 320, 384, 448, 512} && Wd > 0 && (Wd & 31) == 0 && pairs >= 4096 &&
//        fitsSmem(F16_SMEM_3) (and !gFused && !anyI8 && !mg::splitting(pair) in gridAttention).
//      - packWqF16SlabK: packs zero-copy Wq/Wk/Wv/Wg directly into [NT][KC32][128][32] perm32-ordered
//        half slabs (replaces Wh(qkvg) 1-to-1 -> 0 B extra persistent VRAM).
//      - gridIn16Gemm80K<C, STAGES>: 4-warp 128x128x32 exact 0-ULP FP16-weight / F32-accum HMMA.16816
//        (STAGES=5 80 KB / 2 CTAs/SM when smHolds(2, 80 KB) on 164 KB sm_80; STAGES=3 48 KB / 2 CTAs/SM
//        on 100 KB sm_86), non-transposed ldsm4, zero-SMEM direct STG.128, fused gateBias.
#pragma once
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#ifndef __CUDACC_RTC__
#include <cstdint>
#include <type_traits>
#endif
#ifndef LF_GRID80_STANDALONE
#include <algorithm>
#include <map>
#include <string>
#include <tuple>
#endif

#ifndef LF_GRID80_I8
#define LF_GRID80_I8 1
#endif
#ifndef LF_GRID80_F16
#define LF_GRID80_F16 1
#endif

namespace grid80 {

constexpr size_t F16_STAGE_BYTES = 16384;          // (128 + 128) * 32 half
constexpr size_t F16_SMEM_3 = 3 * F16_STAGE_BYTES; // 48 KB -> 2 CTAs/SM on 100 KB cards
constexpr size_t F16_SMEM_5 = 5 * F16_STAGE_BYTES; // 80 KB -> 2 CTAs/SM on 164 KB sm_80 (A100/A30)
constexpr float GR80_LOG2E = 1.4426950408889634074f;

__device__ __forceinline__ uint32_t gr80_sm(const void* p) {
  return (uint32_t)__cvta_generic_to_shared(p);
}

__device__ __forceinline__ void gr80_cp16(uint32_t dst, const void* src, bool ok) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(dst), "l"(src), "r"(ok ? 16 : 0) : "memory");
#else
  (void)dst; (void)src; (void)ok; __trap();
#endif
}

__device__ __forceinline__ void gr80_cpCommit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void gr80_cpWait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

__device__ __forceinline__ void gr80_ldsm4(uint32_t (&r)[4], uint32_t a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
#else
  (void)r; (void)a; __trap();
#endif
}

__device__ __forceinline__ void gr80_mmaS8(int (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+r"(c[0]), "+r"(c[1]), "+r"(c[2]), "+r"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  (void)c; (void)a; (void)b0; (void)b1; __trap();
#endif
}

__device__ __forceinline__ void gr80_mmaF16(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
               : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
  (void)c; (void)a; (void)b0; (void)b1; __trap();
#endif
}

// Exact int32->float for |n| < 2^22 (C <= 256: 256*127^2 = 4,128,768 < 4,194,304); standard cast for C > 256.
template <int C>
__device__ __forceinline__ float gr80_fiC(int n) {
  if constexpr (C <= 256) return __uint_as_float((uint32_t)(n + 0x400000) | 0x4B000000u) - 12582912.f;
  else return (float)n;
}

// Permute 32-col group so MMA lane (j=0..3, tig, e=0..1) lands on 8 contiguous canonical cols [tig*8 .. tig*8+7].
__host__ __device__ __forceinline__ int gr80_perm32(int cl) {
  return (cl & ~31) + ((cl >> 1) & 3) * 8 + ((cl >> 3) & 3) * 2 + (cl & 1);
}

__device__ __forceinline__ int gr80_sw32(int row, int c16) {
  return row * 32 + (c16 ^ (((row >> 2) & 1) << 4));
}

__device__ __forceinline__ int gr80_sw64(int row, int c16) {
  return row * 64 + (c16 ^ (((row >> 1) & 3) << 4));
}

__device__ __forceinline__ int gr80_sw16(int row, int c8) {
  return row * 32 + (c8 ^ (((row >> 1) & 3) << 3));
}

__device__ __forceinline__ uint32_t gr80_q4s8(float a, float b, float c, float d, float s) {
  int i0 = max(-127, min(127, __float2int_rn(a * s)));
  int i1 = max(-127, min(127, __float2int_rn(b * s)));
  int i2 = max(-127, min(127, __float2int_rn(c * s)));
  int i3 = max(-127, min(127, __float2int_rn(d * s)));
  return (uint32_t)(i0 & 0xff) | ((uint32_t)(i1 & 0xff) << 8) |
         ((uint32_t)(i2 & 0xff) << 16) | ((uint32_t)(i3 & 0xff) << 24);
}

template <class PT>
__device__ __forceinline__ float2 gr80_ld2f(const PT* p) {
  if constexpr (std::is_same_v<PT, __nv_bfloat16>) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    return __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(p));
#else
    (void)p; __trap(); return make_float2(0.f, 0.f);
#endif
  } else {
    return __half22float2(*reinterpret_cast<const half2*>(p));
  }
}

// ============================================================================
// TRACK I8: Single-Kernel Register-Fused Ampere INT8 (sm_80..sm_88 ONLY)
// ============================================================================

__host__ __device__ constexpr size_t packedI8Bytes(int C, int Wd) {
  return (size_t)4 * Wd * C + (size_t)16 * C + (size_t)(4 * Wd + 16) * sizeof(float);
}

template <int C> __host__ __device__ constexpr int i8MinBlocks() { return C <= 256 ? 3 : 2; }
template <int C, bool WHOLE_K> __host__ __device__ constexpr size_t i8Smem() {
  return WHOLE_K ? (size_t)128 * C : ((size_t)80 * C + 512);
}

// Pack zero-copy Wq(Wd,C), Wk(Wd,C), Wv(C,Wd), Wg(Wd,C) into [NT64][KC64][64][64] perm32-ordered int8
// + Wb(C,heads) into [KS32][16][32] int8 + float wScale[4*Wd] + float wbScale[16].
template <int C>
__global__ void packRF80I8K(const half* __restrict__ Wq, const half* __restrict__ Wk,
                            const half* __restrict__ Wv, const half* __restrict__ Wg,
                            const half* __restrict__ Wb, int Wd, int heads, uint8_t* __restrict__ out) {
  const int bidx = (int)blockIdx.x;
  const int k = (int)threadIdx.x;
  const int NQ = 4 * Wd;
  float wv = 0.f;
  int srcCol = 0;
  if (bidx < NQ) {
    const int t = bidx >> 6, cl = bidx & 63;
    srcCol = t * 64 + gr80_perm32(cl);
    const int sec = srcCol / Wd, c = srcCol - sec * Wd;
    if (sec == 0)      wv = __half2float(Wq[(size_t)c * C + k]);
    else if (sec == 1) wv = __half2float(Wk[(size_t)c * C + k]);
    else if (sec == 2) wv = __half2float(Wv[(size_t)k * Wd + c]);
    else               wv = __half2float(Wg[(size_t)c * C + k]);
  } else {
    const int h = bidx - NQ;
    if (h < heads) wv = __half2float(Wb[(size_t)k * heads + h]);
  }
  __shared__ float mx_[C];
  mx_[k] = fabsf(wv);
  __syncthreads();
  for (int s = C; s > 1;) {
    const int h = (s + 1) / 2;
    if (k < s - h) mx_[k] = fmaxf(mx_[k], mx_[k + h]);
    __syncthreads();
    s = h;
  }
  const float mx = mx_[0];
  const float sc = (mx > 1e-30f && isfinite(mx)) ? 127.f / mx : 0.f;
  const int8_t qv = (int8_t)max(-127, min(127, __float2int_rn(wv * sc)));
  if (bidx < NQ) {
    const int t = bidx >> 6, cl = bidx & 63, kc = k >> 6, kl = k & 63;
    const size_t dst = (size_t)t * 64 * C + ((size_t)kc * 64 + cl) * 64 + kl;
    reinterpret_cast<int8_t*>(out)[dst] = qv;
    if (k == 0) {
      float* wScale = reinterpret_cast<float*>(out + (size_t)NQ * C + (size_t)16 * C);
      wScale[srcCol] = (mx > 1e-30f && isfinite(mx)) ? mx * (1.f / 127.f) : 0.f;
    }
  } else {
    const int h = bidx - NQ, ks = k >> 5, kl = k & 31;
    int8_t* wbDst = reinterpret_cast<int8_t*>(out + (size_t)NQ * C);
    wbDst[((size_t)ks * 16 + h) * 32 + kl] = qv;
    if (k == 0) {
      float* wbScale = reinterpret_cast<float*>(out + (size_t)NQ * C + (size_t)16 * C + (size_t)NQ * sizeof(float));
      wbScale[h] = (mx > 1e-30f && isfinite(mx)) ? mx * (1.f / 127.f) : 0.f;
    }
  }
}

template <int C, class PT, bool TR, bool WHOLE_K>
__global__ void __launch_bounds__(128, i8MinBlocks<C>())
gridInI8RegFused80K(const PT* __restrict__ pair, const float* __restrict__ sc, const float* __restrict__ of,
                    const uint8_t* __restrict__ packedW, const float* __restrict__ gateBias,
                    half* __restrict__ qkvgOut, half* __restrict__ bias,
                    int n, int stride, int heads, int Wd, bool swapBias,
                    size_t q0, size_t count, size_t w0, size_t w1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
  constexpr int KS = C / 32, KC = C / 64;
  constexpr int WARP_X = 16 * C;
  extern __shared__ __align__(16) unsigned char smem[];
  const uint32_t smBase = gr80_sm(smem);
  const uint32_t sWbBase = smBase + (uint32_t)(64 * C);
  float* sRowScale = reinterpret_cast<float*>(smem + (size_t)(80 * C));

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int g = lane >> 2, tig = lane & 3;
  const int NQ = 4 * Wd, NT64 = NQ >> 6;

  const size_t row0 = q0 + (size_t)blockIdx.x * 128;
  const size_t qEnd = q0 + count;
  const bool needGemm = (row0 < w1) && (row0 + 128 > w0);
  if (!bias && !needGemm) return;

  const unsigned nu = (unsigned)n;
  const bool full = (row0 + 128 <= qEnd);
  auto srcOf = [&](size_t q) -> size_t {
    if constexpr (!TR) return q;
    const unsigned qu = (unsigned)q, rAtt = qu / nu, jAtt = qu - rAtt * nu;
    return (size_t)jAtt * nu + rAtt;
  };

  // Prefetch Wb (16 * C bytes <= 8 KB) into sWbBase while LN runs.
  if (bias) {
    const int8_t* WbSlab = reinterpret_cast<const int8_t*>(packedW + (size_t)NQ * C);
#pragma unroll
    for (int it = 0; it < (C + 127) / 128; ++it) {
      const int idx = it * 128 + tid;
      if (C % 128 == 0 || idx < C) {
        const int ks = idx >> 5, inK = idx & 31, h = inK >> 1, c16 = (inK & 1) * 16;
        gr80_cp16(sWbBase + (uint32_t)(ks * 512 + gr80_sw32(h, c16)), WbSlab + (size_t)idx * 16, true);
      }
    }
    gr80_cpCommit();
  }

  // Phase 1: Pipelined 2-pass FP32 LN -> warp-private int8 Xs -> ldsm4 into register-resident xa[2][KS][4].
  uint32_t xa[2][KS][4];
  unsigned char* myX = smem + (size_t)warp * WARP_X;
  const uint32_t myXBase = smBase + (uint32_t)(warp * WARP_X);
  const uint32_t aLdOff = (uint32_t)gr80_sw32(lane & 15, (lane >> 4) * 16);

  if constexpr (C % 256 == 0) {
    constexpr int V8 = C / 256;
    constexpr int B = (C == 256) ? 4 : 2;
    float sv[V8 * 8], ov[V8 * 8];
#pragma unroll
    for (int it = 0; it < V8; ++it) {
      const int ch = (lane + 32 * it) * 8, b = it * 8;
      float4 s0 = __ldg(reinterpret_cast<const float4*>(sc + ch));
      float4 o0 = __ldg(reinterpret_cast<const float4*>(of + ch));
      float4 s1 = __ldg(reinterpret_cast<const float4*>(sc + ch + 4));
      float4 o1 = __ldg(reinterpret_cast<const float4*>(of + ch + 4));
      sv[b+0]=s0.x; sv[b+1]=s0.y; sv[b+2]=s0.z; sv[b+3]=s0.w;
      sv[b+4]=s1.x; sv[b+5]=s1.y; sv[b+6]=s1.z; sv[b+7]=s1.w;
      ov[b+0]=o0.x; ov[b+1]=o0.y; ov[b+2]=o0.z; ov[b+3]=o0.w;
      ov[b+4]=o1.x; ov[b+5]=o1.y; ov[b+6]=o1.z; ov[b+7]=o1.w;
    }
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll 1
      for (int rr = 0; rr < 16; rr += B) {
        uint4 w[B][V8];
#pragma unroll
        for (int bi = 0; bi < B; ++bi) {
          const size_t q = row0 + (size_t)(warp * 32 + mt * 16 + rr + bi);
          const bool ok = full || (q < qEnd);
          const PT* xp = pair + (ok ? srcOf(q) * (size_t)C : 0);
#pragma unroll
          for (int it = 0; it < V8; ++it)
            w[bi][it] = ok ? __ldg(reinterpret_cast<const uint4*>(xp + (lane + 32 * it) * 8)) : make_uint4(0u, 0u, 0u, 0u);
        }
#pragma unroll
        for (int bi = 0; bi < B; ++bi) {
          const int rl = rr + bi, lr = warp * 32 + mt * 16 + rl;
          const size_t q = row0 + (size_t)lr;
          const bool ok = full || (q < qEnd);
          float v[V8 * 8], s = 0.f;
#pragma unroll
          for (int it = 0; it < V8; ++it) {
            const PT* h = reinterpret_cast<const PT*>(&w[bi][it]);
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              float2 f = gr80_ld2f<PT>(h + 2 * e);
              v[it * 8 + 2 * e] = f.x; v[it * 8 + 2 * e + 1] = f.y;
              s += f.x + f.y;
            }
          }
          for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
          const float mean = s * (1.f / C);
          float qd = 0.f;
#pragma unroll
          for (int k = 0; k < V8 * 8; ++k) { float d = v[k] - mean; qd += d * d; }
          for (int o = 16; o; o >>= 1) qd += __shfl_xor_sync(~0u, qd, o);
          const float inv = (qd == 0.f && isfinite(mean)) ? 0.f : rsqrtf(qd * (1.f / C) + 1e-5f);
          float mx = 0.f;
#pragma unroll
          for (int k = 0; k < V8 * 8; ++k) {
            v[k] = fmaf((v[k] - mean) * inv, sv[k], ov[k]);
            mx = fmaxf(mx, fabsf(v[k]));
          }
          for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
          const float qs = (ok && mx > 1e-30f && isfinite(mx)) ? 127.f / mx : 0.f;
          const float rs = (ok && mx > 1e-30f && isfinite(mx)) ? mx * (1.f / 127.f) : 0.f;
          if (lane == 0) sRowScale[lr] = rs;
#pragma unroll
          for (int it = 0; it < V8; ++it) {
            const int ch = (lane + 32 * it) * 8, b = it * 8;
            uint2 o2;
            o2.x = ok ? gr80_q4s8(v[b+0], v[b+1], v[b+2], v[b+3], qs) : 0u;
            o2.y = ok ? gr80_q4s8(v[b+4], v[b+5], v[b+6], v[b+7], qs) : 0u;
            const int ks = ch >> 5, inK = ch & 31, c16 = inK & 16, sub8 = inK & 8;
            *reinterpret_cast<uint2*>(myX + (size_t)ks * 512 + gr80_sw32(rl, c16) + sub8) = o2;
          }
        }
      }
      __syncwarp();
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) gr80_ldsm4(xa[mt][ks], myXBase + (uint32_t)(ks * 512) + aLdOff);
      __syncwarp();
    }
  } else {
    constexpr int V4 = C / 64;
    const int sub = lane >> 4, l16 = lane & 15;
    float sv[V4 * 4], ov[V4 * 4];
#pragma unroll
    for (int it = 0; it < V4; ++it) {
      const int ch = (l16 + 16 * it) * 4, b = it * 4;
      float4 s0 = __ldg(reinterpret_cast<const float4*>(sc + ch));
      float4 o0 = __ldg(reinterpret_cast<const float4*>(of + ch));
      sv[b+0]=s0.x; sv[b+1]=s0.y; sv[b+2]=s0.z; sv[b+3]=s0.w;
      ov[b+0]=o0.x; ov[b+1]=o0.y; ov[b+2]=o0.z; ov[b+3]=o0.w;
    }
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll 1
      for (int rr = 0; rr < 16; rr += 4) {
        uint2 w[2][V4];
#pragma unroll
        for (int bi = 0; bi < 2; ++bi) {
          const size_t q = row0 + (size_t)(warp * 32 + mt * 16 + rr + bi * 2 + sub);
          const bool ok = full || (q < qEnd);
          const PT* xp = pair + (ok ? srcOf(q) * (size_t)C : 0);
#pragma unroll
          for (int it = 0; it < V4; ++it)
            w[bi][it] = ok ? __ldg(reinterpret_cast<const uint2*>(xp + (l16 + 16 * it) * 4)) : make_uint2(0u, 0u);
        }
#pragma unroll
        for (int bi = 0; bi < 2; ++bi) {
          const int rl = rr + bi * 2 + sub, lr = warp * 32 + mt * 16 + rl;
          const size_t q = row0 + (size_t)lr;
          const bool ok = full || (q < qEnd);
          float v[V4 * 4], s = 0.f;
#pragma unroll
          for (int it = 0; it < V4; ++it) {
            const PT* h = reinterpret_cast<const PT*>(&w[bi][it]);
            float2 f0 = gr80_ld2f<PT>(h), f1 = gr80_ld2f<PT>(h + 2);
            v[it*4+0]=f0.x; v[it*4+1]=f0.y; v[it*4+2]=f1.x; v[it*4+3]=f1.y;
            s += f0.x + f0.y + f1.x + f1.y;
          }
          for (int o = 8; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o, 16);
          const float mean = __fdiv_rn(s, (float)C);
          float qd = 0.f;
#pragma unroll
          for (int k = 0; k < V4 * 4; ++k) { float d = v[k] - mean; qd += d * d; }
          for (int o = 8; o; o >>= 1) qd += __shfl_xor_sync(~0u, qd, o, 16);
          const float inv = (qd == 0.f && isfinite(mean)) ? 0.f : rsqrtf(qd * (1.f / C) + 1e-5f);
          float mx = 0.f;
#pragma unroll
          for (int k = 0; k < V4 * 4; ++k) {
            v[k] = fmaf((v[k] - mean) * inv, sv[k], ov[k]);
            mx = fmaxf(mx, fabsf(v[k]));
          }
          for (int o = 8; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o, 16));
          const float qs = (ok && mx > 1e-30f && isfinite(mx)) ? 127.f / mx : 0.f;
          const float rs = (ok && mx > 1e-30f && isfinite(mx)) ? mx * (1.f / 127.f) : 0.f;
          if (l16 == 0) sRowScale[lr] = rs;
#pragma unroll
          for (int it = 0; it < V4; ++it) {
            const int ch = (l16 + 16 * it) * 4, b = it * 4;
            const uint32_t u4 = ok ? gr80_q4s8(v[b+0], v[b+1], v[b+2], v[b+3], qs) : 0u;
            const int ks = ch >> 5, inK = ch & 31, c16 = inK & 16, sub4 = inK & 12;
            *reinterpret_cast<uint32_t*>(myX + (size_t)ks * 512 + gr80_sw32(rl, c16) + sub4) = u4;
          }
        }
      }
      __syncwarp();
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) gr80_ldsm4(xa[mt][ks], myXBase + (uint32_t)(ks * 512) + aLdOff);
      __syncwarp();
    }
  }

  // Load this lane's 4 row scales into registers before Phase 2/3 reuse all of smem[0..128*C).
  float rxs[2][2];
  rxs[0][0] = sRowScale[warp * 32 + g];
  rxs[0][1] = sRowScale[warp * 32 + g + 8];
  rxs[1][0] = sRowScale[warp * 32 + 16 + g];
  rxs[1][1] = sRowScale[warp * 32 + 16 + g + 8];

  // Phase 2: Direct 16-head Pair Bias from register-resident xa + coalesced SMEM-staged writes.
  if (bias) {
    gr80_cpWait<0>();
    __syncthreads();
    int bacc[2][2][4] = {};
    const int bbRow = (lane & 7) + 8 * (lane >> 4), bbC16 = ((lane >> 3) & 1) * 16;
    const uint32_t bLdB = (uint32_t)gr80_sw32(bbRow, bbC16);
#pragma unroll
    for (int ks = 0; ks < KS; ++ks) {
      uint32_t bf[4];
      gr80_ldsm4(bf, sWbBase + (uint32_t)(ks * 512) + bLdB);
      gr80_mmaS8(bacc[0][0], xa[0][ks], bf[0], bf[1]);
      gr80_mmaS8(bacc[0][1], xa[0][ks], bf[2], bf[3]);
      gr80_mmaS8(bacc[1][0], xa[1][ks], bf[0], bf[1]);
      gr80_mmaS8(bacc[1][1], xa[1][ks], bf[2], bf[3]);
    }
    __syncthreads();
    constexpr int LDO = 132;
    half* Os = reinterpret_cast<half*>(smem);
    const float* wbScale = reinterpret_cast<const float*>(packedW + (size_t)NQ * C + (size_t)16 * C + (size_t)NQ * sizeof(float));
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
      const int lr0 = warp * 32 + mt * 16 + g, lr1 = lr0 + 8;
      const float rs0 = rxs[mt][0] * GR80_LOG2E, rs1 = rxs[mt][1] * GR80_LOG2E;
#pragma unroll
      for (int nt = 0; nt < 2; ++nt) {
        const int hBase = nt * 8 + tig * 2;
        const float2 wbs = __ldg(reinterpret_cast<const float2*>(wbScale + hBase));
        Os[hBase * LDO + lr0]     = __float2half(gr80_fiC<C>(bacc[mt][nt][0]) * (rs0 * wbs.x));
        Os[(hBase+1) * LDO + lr0] = __float2half(gr80_fiC<C>(bacc[mt][nt][1]) * (rs0 * wbs.y));
        Os[hBase * LDO + lr1]     = __float2half(gr80_fiC<C>(bacc[mt][nt][2]) * (rs1 * wbs.x));
        Os[(hBase+1) * LDO + lr1] = __float2half(gr80_fiC<C>(bacc[mt][nt][3]) * (rs1 * wbs.y));
      }
    }
    __syncthreads();
    for (int h = warp; h < heads; h += 4) {
#pragma unroll
      for (int r = lane; r < 128; r += 32) {
        const size_t q = row0 + (size_t)r;
        if (full || q < qEnd) {
          const unsigned qu = (unsigned)q, qa = qu / nu, qb = qu - qa * nu;
          const unsigned a = TR ? qb : qa, b = TR ? qa : qb;
          const unsigned bi = swapBias ? b : a, bj = swapBias ? a : b;
          half* dstRow = bias + ((size_t)h * nu + bi) * stride;
          dstRow[bj] = Os[h * LDO + r];
          if (stride > n && bj + 1u == nu) {
#pragma unroll 1
            for (int pj = n; pj < stride; ++pj) dstRow[pj] = __float2half(0.f);
          }
        }
      }
    }
    if (!needGemm) return;
  }
  __syncthreads();

  // Phase 3: QKV/Gate IMMA.16832.S8 GEMM (BN=64, 4.00 IMMA/LDSM, zero LDSM(A), direct STG.128 + gateBias).
  const int pTid = threadIdx.x, pLane = pTid & 31;
  const int rB = pTid >> 2, cB = (pTid & 3) * 16;
  const uint32_t dB0 = (uint32_t)gr80_sw64(rB, cB);
  const int8_t* WBase = reinterpret_cast<const int8_t*>(packedW) + pTid * 16;
  const int bRow0 = (pLane & 7) + 8 * (pLane >> 4), bC16 = ((pLane >> 3) & 1) * 16;
  const uint32_t ldB0 = (uint32_t)gr80_sw64(bRow0, bC16);
  const uint32_t ldB1 = (uint32_t)gr80_sw64(bRow0, bC16 ^ 32);

  auto issueTileWhole = [&](int t, int st) {
    const uint32_t baseDst = smBase + (uint32_t)(st * (64 * C)) + dB0;
    const int8_t* baseSrc = WBase + (size_t)t * (64 * C);
#pragma unroll
    for (int kc = 0; kc < KC; ++kc) {
      gr80_cp16(baseDst + (uint32_t)(kc * 4096), baseSrc + (size_t)kc * 4096, true);
      gr80_cp16(baseDst + (uint32_t)(kc * 4096 + 2048), baseSrc + (size_t)kc * 4096 + 2048, true);
    }
    gr80_cpCommit();
  };
  const int totalSteps = NT64 * KC;
  auto issueSlice = [&](int step) {
    if (step < totalSteps) {
      const uint32_t dst = smBase + (uint32_t)((step & 3) * 4096) + dB0;
      const int8_t* src = WBase + (size_t)step * 4096;
      gr80_cp16(dst, src, true);
      gr80_cp16(dst + 2048u, src + 2048, true);
    }
    gr80_cpCommit();
  };

  if constexpr (WHOLE_K) {
    issueTileWhole(0, 0);
  } else {
    issueSlice(0); issueSlice(1); issueSlice(2);
  }

  for (int t = 0; t < NT64; ++t) {
    int acc[2][8][4];
#pragma unroll
    for (int m = 0; m < 2; ++m)
#pragma unroll
      for (int nj = 0; nj < 8; ++nj)
#pragma unroll
        for (int e = 0; e < 4; ++e) acc[m][nj][e] = 0;

    if constexpr (WHOLE_K) {
      const int st = t & 1;
      gr80_cpWait<0>();
      __syncthreads();
      if (t + 1 < NT64) issueTileWhole(t + 1, st ^ 1);
      const uint32_t tileBase = smBase + (uint32_t)(st * (64 * C));
#pragma unroll
      for (int kc = 0; kc < KC; ++kc) {
        const uint32_t stB = tileBase + (uint32_t)(kc * 4096);
        const int ks0 = kc * 2, ks1 = kc * 2 + 1;
        uint32_t bf[4][4];
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) gr80_ldsm4(bf[nj], stB + ldB0 + (uint32_t)(nj * 1024));
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
          gr80_mmaS8(acc[0][2 * nj],     xa[0][ks0], bf[nj][0], bf[nj][1]);
          gr80_mmaS8(acc[0][2 * nj + 1], xa[0][ks0], bf[nj][2], bf[nj][3]);
          gr80_mmaS8(acc[1][2 * nj],     xa[1][ks0], bf[nj][0], bf[nj][1]);
          gr80_mmaS8(acc[1][2 * nj + 1], xa[1][ks0], bf[nj][2], bf[nj][3]);
        }
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) gr80_ldsm4(bf[nj], stB + ldB1 + (uint32_t)(nj * 1024));
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
          gr80_mmaS8(acc[0][2 * nj],     xa[0][ks1], bf[nj][0], bf[nj][1]);
          gr80_mmaS8(acc[0][2 * nj + 1], xa[0][ks1], bf[nj][2], bf[nj][3]);
          gr80_mmaS8(acc[1][2 * nj],     xa[1][ks1], bf[nj][0], bf[nj][1]);
          gr80_mmaS8(acc[1][2 * nj + 1], xa[1][ks1], bf[nj][2], bf[nj][3]);
        }
      }
    } else {
      const int baseStep = t * KC;
#pragma unroll
      for (int kc = 0; kc < KC; ++kc) {
        const int step = baseStep + kc;
        gr80_cpWait<2>();
        __syncthreads();
        issueSlice(step + 3);
        const uint32_t stB = smBase + (uint32_t)((step & 3) * 4096);
        const int ks0 = kc * 2, ks1 = kc * 2 + 1;
        uint32_t bf[4][4];
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) gr80_ldsm4(bf[nj], stB + ldB0 + (uint32_t)(nj * 1024));
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
          gr80_mmaS8(acc[0][2 * nj],     xa[0][ks0], bf[nj][0], bf[nj][1]);
          gr80_mmaS8(acc[0][2 * nj + 1], xa[0][ks0], bf[nj][2], bf[nj][3]);
          gr80_mmaS8(acc[1][2 * nj],     xa[1][ks0], bf[nj][0], bf[nj][1]);
          gr80_mmaS8(acc[1][2 * nj + 1], xa[1][ks0], bf[nj][2], bf[nj][3]);
        }
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) gr80_ldsm4(bf[nj], stB + ldB1 + (uint32_t)(nj * 1024));
#pragma unroll
        for (int nj = 0; nj < 4; ++nj) {
          gr80_mmaS8(acc[0][2 * nj],     xa[0][ks1], bf[nj][0], bf[nj][1]);
          gr80_mmaS8(acc[0][2 * nj + 1], xa[0][ks1], bf[nj][2], bf[nj][3]);
          gr80_mmaS8(acc[1][2 * nj],     xa[1][ks1], bf[nj][0], bf[nj][1]);
          gr80_mmaS8(acc[1][2 * nj + 1], xa[1][ks1], bf[nj][2], bf[nj][3]);
        }
      }
    }

    const int eTid = threadIdx.x, eWarp = eTid >> 5, eLane = eTid & 31;
    const int eG = eLane >> 2, eTig = eLane & 3;
    const size_t eRow0 = q0 + (size_t)blockIdx.x * 128;
    const float* wScale = reinterpret_cast<const float*>(packedW + (size_t)NQ * C + (size_t)16 * C);
    const int gate0 = 3 * Wd;
    const int cBase = t * 64;
    const int c0 = cBase + eTig * 8, c1 = cBase + 32 + eTig * 8;
    const bool hasGb0 = (gateBias != nullptr) && (cBase >= gate0);
    const bool hasGb1 = (gateBias != nullptr) && (cBase + 32 >= gate0);

    auto emitHalf = [&](int cStart, bool hasGb, int jOff) {
      const float4 wsA = __ldg(reinterpret_cast<const float4*>(wScale + cStart));
      const float4 wsB = __ldg(reinterpret_cast<const float4*>(wScale + cStart + 4));
      const float4 gbA = hasGb ? __ldg(reinterpret_cast<const float4*>(gateBias + (cStart - gate0))) : make_float4(0.f, 0.f, 0.f, 0.f);
      const float4 gbB = hasGb ? __ldg(reinterpret_cast<const float4*>(gateBias + (cStart - gate0) + 4)) : make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int mt = 0; mt < 2; ++mt) {
        const size_t qA = eRow0 + (size_t)(eWarp * 32 + mt * 16 + eG);
        const size_t qB = qA + 8;
        if (qA >= w0 && qA < w1 && (full || qA < qEnd)) {
          const float xs = rxs[mt][0];
          uint4 o; half2* h = reinterpret_cast<half2*>(&o);
          h[0] = __floats2half2_rn(fmaf(gr80_fiC<C>(acc[mt][jOff+0][0]), xs * wsA.x, gbA.x), fmaf(gr80_fiC<C>(acc[mt][jOff+0][1]), xs * wsA.y, gbA.y));
          h[1] = __floats2half2_rn(fmaf(gr80_fiC<C>(acc[mt][jOff+1][0]), xs * wsA.z, gbA.z), fmaf(gr80_fiC<C>(acc[mt][jOff+1][1]), xs * wsA.w, gbA.w));
          h[2] = __floats2half2_rn(fmaf(gr80_fiC<C>(acc[mt][jOff+2][0]), xs * wsB.x, gbB.x), fmaf(gr80_fiC<C>(acc[mt][jOff+2][1]), xs * wsB.y, gbB.y));
          h[3] = __floats2half2_rn(fmaf(gr80_fiC<C>(acc[mt][jOff+3][0]), xs * wsB.z, gbB.z), fmaf(gr80_fiC<C>(acc[mt][jOff+3][1]), xs * wsB.w, gbB.w));
          *reinterpret_cast<uint4*>(qkvgOut + (qA - w0) * (size_t)NQ + cStart) = o;
        }
        if (qB >= w0 && qB < w1 && (full || qB < qEnd)) {
          const float xs = rxs[mt][1];
          uint4 o; half2* h = reinterpret_cast<half2*>(&o);
          h[0] = __floats2half2_rn(fmaf(gr80_fiC<C>(acc[mt][jOff+0][2]), xs * wsA.x, gbA.x), fmaf(gr80_fiC<C>(acc[mt][jOff+0][3]), xs * wsA.y, gbA.y));
          h[1] = __floats2half2_rn(fmaf(gr80_fiC<C>(acc[mt][jOff+1][2]), xs * wsA.z, gbA.z), fmaf(gr80_fiC<C>(acc[mt][jOff+1][3]), xs * wsA.w, gbA.w));
          h[2] = __floats2half2_rn(fmaf(gr80_fiC<C>(acc[mt][jOff+2][2]), xs * wsB.x, gbB.x), fmaf(gr80_fiC<C>(acc[mt][jOff+2][3]), xs * wsB.y, gbB.y));
          h[3] = __floats2half2_rn(fmaf(gr80_fiC<C>(acc[mt][jOff+3][2]), xs * wsB.z, gbB.z), fmaf(gr80_fiC<C>(acc[mt][jOff+3][3]), xs * wsB.w, gbB.w));
          *reinterpret_cast<uint4*>(qkvgOut + (qB - w0) * (size_t)NQ + cStart) = o;
        }
      }
    };
    emitHalf(c0, hasGb0, 0);
    emitHalf(c1, hasGb1, 4);
  }
  gr80_cpWait<0>();
#else
  (void)pair; (void)sc; (void)of; (void)packedW; (void)gateBias; (void)qkvgOut; (void)bias;
  (void)n; (void)stride; (void)heads; (void)Wd; (void)swapBias; (void)q0; (void)count; (void)w0; (void)w1;
  __trap();
#endif
}

// ============================================================================
// TRACK F16: Exact 0-ULP FP16 Wide-Pair Grid Input QKV/Gate GEMM (sm_80..sm_88)
// ============================================================================

__global__ void packWqF16SlabK(const half* __restrict__ Wq, const half* __restrict__ Wk,
                               const half* __restrict__ Wv, const half* __restrict__ Wg,
                               int C, int Wd, half* __restrict__ out) {
  const size_t e = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const int NQ = 4 * Wd;
  const size_t total = (size_t)NQ * (size_t)C;
  if (e >= total) return;
  const int kl = (int)(e & 31);
  const size_t r1 = e >> 5;
  const int cl = (int)(r1 & 127);
  const size_t r2 = r1 >> 7;
  const int KC = C >> 5;
  const int kc = (int)(r2 % (size_t)KC);
  const int t = (int)(r2 / (size_t)KC);
  const int srcCol = t * 128 + gr80_perm32(cl);
  const int k = kc * 32 + kl;
  const int sec = srcCol / Wd;
  const int c = srcCol - sec * Wd;
  half v;
  if (sec == 0)      v = Wq[(size_t)c * C + k];
  else if (sec == 1) v = Wk[(size_t)c * C + k];
  else if (sec == 2) v = Wv[(size_t)k * Wd + c];
  else               v = Wg[(size_t)c * C + k];
  out[e] = v;
}

// 4-warp 128x128x32 exact 0-ULP FP16-weight / F32-accum QKV/Gate GEMM:
// STAGES=5 (80 KB, 2 CTAs/SM on 164 KB sm_80), STAGES=3 (48 KB, 2 CTAs/SM on 100 KB sm_86).
// Supports both 2D grid dim3(NT, rowTiles) (rowTiles <= 65535) and 1D fallback dim3(rowTiles * NT, 1).
template <int C, int STAGES>
__global__ void __launch_bounds__(128, 2)
gridIn16Gemm80K(const half* __restrict__ X16, const half* __restrict__ Wslab,
                const float* __restrict__ gateBias, half* __restrict__ qkvgOut, size_t prs, int Wd) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890
  constexpr int KC = C / 32;
  extern __shared__ __align__(16) unsigned char smem[];

  const int NQ = 4 * Wd, NT = NQ >> 7;
  int t;
  size_t rTile;
  if (gridDim.y == 1 && (int)gridDim.x > NT) {
    rTile = (size_t)blockIdx.x / (size_t)NT;
    t = (int)((size_t)blockIdx.x - rTile * (size_t)NT);
  } else {
    t = (int)blockIdx.x;
    rTile = (size_t)blockIdx.y;
  }
  const size_t row0 = rTile * 128;
  if (row0 >= prs) return;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wm = warp & 1, wn = warp >> 1;

  const int rBase = tid >> 2, c8 = (tid & 3) * 8;
  const uint32_t dA0 = (uint32_t)(gr80_sw16(rBase, c8) * 2);
  const uint32_t dB0 = (uint32_t)(8192 + gr80_sw16(rBase, c8) * 2);

  const half* sA[4];
  bool okA[4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const size_t r = row0 + (size_t)(rBase + 32 * i);
    okA[i] = (r < prs);
    sA[i] = X16 + (okA[i] ? r * (size_t)C : 0) + c8;
  }
  const half* sB = Wslab + (size_t)t * 128 * C + tid * 8;
  const uint32_t smBase = gr80_sm(smem);

  const int aRow = wm * 64 + (lane & 15), aC8 = (lane >> 4) * 8;
  const int bRow = wn * 64 + (lane & 7) + 8 * (lane >> 4), bC8 = ((lane >> 3) & 1) * 8;
  const uint32_t ldA0 = (uint32_t)(gr80_sw16(aRow, aC8) * 2);
  const uint32_t ldA1 = (uint32_t)(gr80_sw16(aRow, aC8 ^ 16) * 2);
  const uint32_t ldB0 = (uint32_t)(8192 + gr80_sw16(bRow, bC8) * 2);
  const uint32_t ldB1 = (uint32_t)(8192 + gr80_sw16(bRow, bC8 ^ 16) * 2);

  auto issue = [&](int kc) {
    if (kc < KC) {
      const uint32_t stPtr = smBase + (uint32_t)((kc % STAGES) * F16_STAGE_BYTES);
#pragma unroll
      for (int i = 0; i < 4; ++i) gr80_cp16(stPtr + dA0 + (uint32_t)(i * 2048), sA[i] + kc * 32, okA[i]);
      const half* sbk = sB + (size_t)kc * 4096;
#pragma unroll
      for (int i = 0; i < 4; ++i) gr80_cp16(stPtr + dB0 + (uint32_t)(i * 2048), sbk + i * 1024, true);
    }
    gr80_cpCommit();
  };

#pragma unroll
  for (int s = 0; s < STAGES - 1; ++s) issue(s);

  float acc[4][8][4];
#pragma unroll
  for (int m = 0; m < 4; ++m)
#pragma unroll
    for (int nj = 0; nj < 8; ++nj)
#pragma unroll
      for (int e = 0; e < 4; ++e) acc[m][nj][e] = 0.f;

  uint32_t af[2][4][4], bf[2][4][4];
  auto loadHalf = [&](int buf, int kc, int ks) {
    const uint32_t stPtr = smBase + (uint32_t)((kc % STAGES) * F16_STAGE_BYTES);
    const uint32_t aOff = ks ? ldA1 : ldA0;
    const uint32_t bOff = ks ? ldB1 : ldB0;
#pragma unroll
    for (int m = 0; m < 4; ++m) gr80_ldsm4(af[buf][m], stPtr + aOff + (uint32_t)(m * 1024));
#pragma unroll
    for (int nj = 0; nj < 4; ++nj) gr80_ldsm4(bf[buf][nj], stPtr + bOff + (uint32_t)(nj * 1024));
  };
  auto runMma = [&](int buf) {
#pragma unroll
    for (int m = 0; m < 4; ++m)
#pragma unroll
      for (int nj = 0; nj < 4; ++nj) {
        gr80_mmaF16(acc[m][2 * nj],     af[buf][m], bf[buf][nj][0], bf[buf][nj][1]);
        gr80_mmaF16(acc[m][2 * nj + 1], af[buf][m], bf[buf][nj][2], bf[buf][nj][3]);
      }
  };

  gr80_cpWait<STAGES - 2>();
  __syncthreads();
  issue(STAGES - 1);
  loadHalf(0, 0, 0);

#pragma unroll
  for (int kc = 0; kc < KC; ++kc) {
    loadHalf(1, kc, 1);
    runMma(0);
    if (kc + 1 < KC) {
      gr80_cpWait<STAGES - 2>();
      __syncthreads();
      issue(kc + STAGES);
      loadHalf(0, kc + 1, 0);
    }
    runMma(1);
  }
  gr80_cpWait<0>();

  const int eTid = threadIdx.x, eWarp = eTid >> 5, eLane = eTid & 31;
  const int eG = eLane >> 2, eTig = eLane & 3;
  const int eWm = eWarp & 1, eWn = eWarp >> 1;
  int eT;
  size_t eRTile;
  if (gridDim.y == 1 && (int)gridDim.x > NT) {
    eRTile = (size_t)blockIdx.x / (size_t)NT;
    eT = (int)((size_t)blockIdx.x - eRTile * (size_t)NT);
  } else {
    eT = (int)blockIdx.x;
    eRTile = (size_t)blockIdx.y;
  }
  const size_t eRow0 = eRTile * 128;

  const int cBase = eT * 128 + eWn * 64;
  const int c0 = cBase + eTig * 8;
  const int c1 = cBase + 32 + eTig * 8;
  const int gate0 = 3 * Wd;

  float4 gb00 = make_float4(0.f, 0.f, 0.f, 0.f), gb01 = make_float4(0.f, 0.f, 0.f, 0.f);
  float4 gb10 = make_float4(0.f, 0.f, 0.f, 0.f), gb11 = make_float4(0.f, 0.f, 0.f, 0.f);
  if (gateBias) {
    if (cBase >= gate0) {
      gb00 = __ldg(reinterpret_cast<const float4*>(gateBias + (c0 - gate0)));
      gb01 = __ldg(reinterpret_cast<const float4*>(gateBias + (c0 - gate0) + 4));
    }
    if (cBase + 32 >= gate0) {
      gb10 = __ldg(reinterpret_cast<const float4*>(gateBias + (c1 - gate0)));
      gb11 = __ldg(reinterpret_cast<const float4*>(gateBias + (c1 - gate0) + 4));
    }
  }

#pragma unroll
  for (int mi = 0; mi < 4; ++mi) {
    const size_t r0 = eRow0 + (size_t)(eWm * 64 + mi * 16 + eG);
    const size_t r1 = r0 + 8;
    if (r0 < prs) {
      uint4 o0, o1;
      half2* h0 = reinterpret_cast<half2*>(&o0);
      half2* h1 = reinterpret_cast<half2*>(&o1);
      h0[0] = __floats2half2_rn(acc[mi][0][0] + gb00.x, acc[mi][0][1] + gb00.y);
      h0[1] = __floats2half2_rn(acc[mi][1][0] + gb00.z, acc[mi][1][1] + gb00.w);
      h0[2] = __floats2half2_rn(acc[mi][2][0] + gb01.x, acc[mi][2][1] + gb01.y);
      h0[3] = __floats2half2_rn(acc[mi][3][0] + gb01.z, acc[mi][3][1] + gb01.w);
      h1[0] = __floats2half2_rn(acc[mi][4][0] + gb10.x, acc[mi][4][1] + gb10.y);
      h1[1] = __floats2half2_rn(acc[mi][5][0] + gb10.z, acc[mi][5][1] + gb10.w);
      h1[2] = __floats2half2_rn(acc[mi][6][0] + gb11.x, acc[mi][6][1] + gb11.y);
      h1[3] = __floats2half2_rn(acc[mi][7][0] + gb11.z, acc[mi][7][1] + gb11.w);
      *reinterpret_cast<uint4*>(qkvgOut + r0 * (size_t)NQ + c0) = o0;
      *reinterpret_cast<uint4*>(qkvgOut + r0 * (size_t)NQ + c1) = o1;
    }
    if (r1 < prs) {
      uint4 o0, o1;
      half2* h0 = reinterpret_cast<half2*>(&o0);
      half2* h1 = reinterpret_cast<half2*>(&o1);
      h0[0] = __floats2half2_rn(acc[mi][0][2] + gb00.x, acc[mi][0][3] + gb00.y);
      h0[1] = __floats2half2_rn(acc[mi][1][2] + gb00.z, acc[mi][1][3] + gb00.w);
      h0[2] = __floats2half2_rn(acc[mi][2][2] + gb01.x, acc[mi][2][3] + gb01.y);
      h0[3] = __floats2half2_rn(acc[mi][3][2] + gb01.z, acc[mi][3][3] + gb01.w);
      h1[0] = __floats2half2_rn(acc[mi][4][2] + gb10.x, acc[mi][4][3] + gb10.y);
      h1[1] = __floats2half2_rn(acc[mi][5][2] + gb10.z, acc[mi][5][3] + gb10.w);
      h1[2] = __floats2half2_rn(acc[mi][6][2] + gb11.x, acc[mi][6][3] + gb11.y);
      h1[3] = __floats2half2_rn(acc[mi][7][2] + gb11.z, acc[mi][7][3] + gb11.w);
      *reinterpret_cast<uint4*>(qkvgOut + r1 * (size_t)NQ + c0) = o0;
      *reinterpret_cast<uint4*>(qkvgOut + r1 * (size_t)NQ + c1) = o1;
    }
  }
#else
  (void)X16; (void)Wslab; (void)gateBias; (void)qkvgOut; (void)prs; (void)Wd;
  __trap();
#endif
}

// ============================================================================
// HOST DISPATCH & WEIGHT CACHES (CUDA-12.8 explicit types, !capturingNow())
// ============================================================================
#ifndef LF_GRID80_STANDALONE

inline bool width(int C) { return C == 256 || C == 320 || C == 384 || C == 448 || C == 512; }

inline int deviceSms() {
  static const int sms = [] {
    int dev = 0, v = 0; CK(cudaGetDevice(&dev));
    CK(cudaDeviceGetAttribute(&v, cudaDevAttrMultiProcessorCount, dev));
    return v;
  }();
  return sms;
}

inline bool eligibleAmpereCard() {
  static const bool ok = bf16Kernels() && ccOf() >= 80 && ccOf() < 89;
  return ok;
}

template <class Fn>
inline void runPackSafe(Fn fn) {
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(STREAM, &cap));
  if (cap == cudaStreamCaptureStatusNone) {
    fn(STREAM);
    pdlMarkPack();
  } else {
    ::CaptureRelaxed scope;
    static LF_TLS cudaStream_t side = nullptr;
    if (!side) CK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
    fn(side);
    CK(cudaStreamSynchronize(side));
  }
}

// ---------- Track I8 Host Helpers ----------

inline bool i8Fills(int C, size_t pairs) {
  const int minB = (C <= 256) ? 3 : 2;
  const size_t minSm = (C <= 384) ? ((size_t)128 * C) : ((size_t)80 * C + 512);
  if (!smHolds(minB, minSm)) return false;
  return (pairs + 127) / 128 >= (size_t)deviceSms() * (size_t)minB;
}

inline bool canRunI8(int C, int Wd, int heads, size_t pairs) {
#if LF_GRID80_I8
  if (!eligibleAmpereCard() || !int8Asked() || !PAIR16) return false;
  if (!width(C) || heads < 1 || heads > 16 || Wd <= 0 || (Wd & 31) != 0) return false;
  if (pairs > (size_t)UINT32_MAX) return false;
  return i8Fills(C, pairs);
#else
  (void)C; (void)Wd; (void)heads; (void)pairs;
  return false;
#endif
}

template <int C>
inline const uint8_t* getPackedI8W(const std::string& pre, int Wd, int heads) {
  using Key = std::tuple<const half*, const half*, const half*, const half*, const half*, int, int, int>;
  static LF_TLS std::map<Key, uint8_t*> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& kv : cache) { if (kv.second) CK(cudaFreeAsync(kv.second, STREAM)); }
      cache.clear();
    });
    hooked = true;
  }
  const half* Wq = Wh(pre + ".qProjection");
  const half* Wk = Wh(pre + ".kProjection");
  const half* Wv = Wh(pre + ".vProjection");
  const half* Wg = Wh(pre + ".gatingQuery");
  const half* Wb = Wh(pre + ".pairBiasProjection");
  Key key{Wq, Wk, Wv, Wg, Wb, C, Wd, heads};
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  const size_t bytes = packedI8Bytes(C, Wd);
  uint8_t* d = nullptr;
  CK(keptMalloc(&d, bytes));
  runPackSafe([&](cudaStream_t st) { packRF80I8K<C><<<(unsigned)(4 * Wd + 16), C, 0, st>>>(Wq, Wk, Wv, Wg, Wb, Wd, heads, d); });
  return cache[key] = d;
}

template <int C, bool TR, bool WHOLE_K>
inline bool ensureI8Attr() {
  constexpr size_t smem = i8Smem<C, WHOLE_K>();
  static LF_TLS bool attr = false;
  if (!attr) {
    if (capturingNow()) return false;
#if LF_PAIR_FP16
    smemAttr((gridInI8RegFused80K<C, half, TR, WHOLE_K>), (int)smem);
#else
    smemAttr((gridInI8RegFused80K<C, __nv_bfloat16, TR, WHOLE_K>), (int)smem);
#endif
    attr = true;
  }
  return true;
}

template <int C, bool TR, bool WHOLE_K>
inline void launchI8Kernel(const float* pair, const float* sc, const float* of,
                           const uint8_t* packedW, const float* gateBias,
                           half* qkvgOut, half* bias,
                           int n, int stride, int heads, int Wd, bool swapBias,
                           size_t q0, size_t count, size_t w0, size_t w1) {
  constexpr size_t smem = i8Smem<C, WHOLE_K>();
  const unsigned grid = (unsigned)((count + 127) / 128);
#if LF_PAIR_FP16
  gridInI8RegFused80K<C, half, TR, WHOLE_K><<<grid, 128, smem, STREAM>>>(
    reinterpret_cast<const half*>(pair), sc, of, packedW, gateBias, qkvgOut, bias,
    n, stride, heads, Wd, swapBias, q0, count, w0, w1);
#else
  gridInI8RegFused80K<C, __nv_bfloat16, TR, WHOLE_K><<<grid, 128, smem, STREAM>>>(
    reinterpret_cast<const __nv_bfloat16*>(pair), sc, of, packedW, gateBias, qkvgOut, bias,
    n, stride, heads, Wd, swapBias, q0, count, w0, w1);
#endif
}

template <int C>
inline bool prepareI8Width(const std::string& pre, int Wd, int heads, bool tr) {
  bool attrOk = false;
  if constexpr (C >= 448) {
    const bool useWhole = smHolds(i8MinBlocks<C>(), i8Smem<C, true>());
    if (useWhole) attrOk = tr ? ensureI8Attr<C, true, true>() : ensureI8Attr<C, false, true>();
    else          attrOk = tr ? ensureI8Attr<C, true, false>() : ensureI8Attr<C, false, false>();
  } else {
    attrOk = tr ? ensureI8Attr<C, true, true>() : ensureI8Attr<C, false, true>();
  }
  return attrOk && getPackedI8W<C>(pre, Wd, heads) != nullptr;
}

inline bool prepareI8(const std::string& pre, int C, int Wd, int heads, size_t pairs, bool tr) {
#if LF_GRID80_I8
  if (!canRunI8(C, Wd, heads, pairs)) return false;
  switch (C) {
    case 256: return prepareI8Width<256>(pre, Wd, heads, tr);
    case 320: return prepareI8Width<320>(pre, Wd, heads, tr);
    case 384: return prepareI8Width<384>(pre, Wd, heads, tr);
    case 448: return prepareI8Width<448>(pre, Wd, heads, tr);
    case 512: return prepareI8Width<512>(pre, Wd, heads, tr);
    default:  return false;
  }
#else
  (void)pre; (void)C; (void)Wd; (void)heads; (void)pairs; (void)tr;
  return false;
#endif
}

template <int C>
inline void runI8Width(const float* pair, const std::string& pre, const float* gateBias,
                       half* qkvgOut, half* bias, int n, int stride, int heads, int Wd,
                       bool tr, bool biasSwap, size_t q0, size_t count, size_t w0, size_t w1) {
  const uint8_t* pw = getPackedI8W<C>(pre, Wd, heads);
  const float* sc = W(pre + ".actNormScale");
  const float* of = W(pre + ".actNormOffset");
  if constexpr (C >= 448) {
    const bool useWhole = smHolds(i8MinBlocks<C>(), i8Smem<C, true>());
    if (useWhole) {
      if (tr) launchI8Kernel<C, true,  true >(pair, sc, of, pw, gateBias, qkvgOut, bias, n, stride, heads, Wd, biasSwap, q0, count, w0, w1);
      else    launchI8Kernel<C, false, true >(pair, sc, of, pw, gateBias, qkvgOut, bias, n, stride, heads, Wd, biasSwap, q0, count, w0, w1);
    } else {
      if (tr) launchI8Kernel<C, true,  false>(pair, sc, of, pw, gateBias, qkvgOut, bias, n, stride, heads, Wd, biasSwap, q0, count, w0, w1);
      else    launchI8Kernel<C, false, false>(pair, sc, of, pw, gateBias, qkvgOut, bias, n, stride, heads, Wd, biasSwap, q0, count, w0, w1);
    }
  } else {
    if (tr) launchI8Kernel<C, true,  true >(pair, sc, of, pw, gateBias, qkvgOut, bias, n, stride, heads, Wd, biasSwap, q0, count, w0, w1);
    else    launchI8Kernel<C, false, true >(pair, sc, of, pw, gateBias, qkvgOut, bias, n, stride, heads, Wd, biasSwap, q0, count, w0, w1);
  }
}

inline void runI8(const float* pair, const std::string& pre, const float* gateBias,
                  half* qkvgOut, half* bias, int n, int C, int stride, int heads, int Wd,
                  bool tr, bool biasSwap, size_t q0, size_t count, size_t w0, size_t w1) {
#if LF_GRID80_I8
  switch (C) {
    case 256: runI8Width<256>(pair, pre, gateBias, qkvgOut, bias, n, stride, heads, Wd, tr, biasSwap, q0, count, w0, w1); break;
    case 320: runI8Width<320>(pair, pre, gateBias, qkvgOut, bias, n, stride, heads, Wd, tr, biasSwap, q0, count, w0, w1); break;
    case 384: runI8Width<384>(pair, pre, gateBias, qkvgOut, bias, n, stride, heads, Wd, tr, biasSwap, q0, count, w0, w1); break;
    case 448: runI8Width<448>(pair, pre, gateBias, qkvgOut, bias, n, stride, heads, Wd, tr, biasSwap, q0, count, w0, w1); break;
    case 512: runI8Width<512>(pair, pre, gateBias, qkvgOut, bias, n, stride, heads, Wd, tr, biasSwap, q0, count, w0, w1); break;
    default:  break;
  }
#else
  (void)pair; (void)pre; (void)gateBias; (void)qkvgOut; (void)bias;
  (void)n; (void)C; (void)stride; (void)heads; (void)Wd;
  (void)tr; (void)biasSwap; (void)q0; (void)count; (void)w0; (void)w1;
#endif
}

// ---------- Track F16 Host Helpers ----------

inline bool canRunF16(int C, int Wd, size_t pairs) {
#if LF_GRID80_F16
  if (!eligibleAmpereCard()) return false;
  if (!width(C) || Wd <= 0 || (Wd & 31) != 0) return false;
  if (pairs < 4096) return false;
  return fitsSmem(F16_SMEM_3);
#else
  (void)C; (void)Wd; (void)pairs;
  return false;
#endif
}

inline const half* getPackedF16W(const std::string& pre, int C, int Wd) {
  using Key = std::tuple<const half*, const half*, const half*, const half*, int, int>;
  static LF_TLS std::map<Key, half*> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& kv : cache) { if (kv.second) CK(cudaFreeAsync(kv.second, STREAM)); }
      cache.clear();
    });
    hooked = true;
  }
  const half* Wq = Wh(pre + ".qProjection");
  const half* Wk = Wh(pre + ".kProjection");
  const half* Wv = Wh(pre + ".vProjection");
  const half* Wg = Wh(pre + ".gatingQuery");
  Key key{Wq, Wk, Wv, Wg, C, Wd};
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  const size_t elems = (size_t)4 * Wd * C;
  half* d = nullptr;
  CK(keptMalloc(&d, elems * sizeof(half)));
  runPackSafe([&](cudaStream_t st) { packWqF16SlabK<<<(unsigned)((elems + 255) / 256), 256, 0, st>>>(Wq, Wk, Wv, Wg, C, Wd, d); });
  return cache[key] = d;
}

template <int C, int STAGES>
inline bool ensureF16Attr() {
  constexpr size_t smem = (STAGES == 5) ? F16_SMEM_5 : F16_SMEM_3;
  static LF_TLS bool attr = false;
  if (!attr) {
    if (capturingNow()) return false;
    smemAttr((gridIn16Gemm80K<C, STAGES>), (int)smem);
    attr = true;
  }
  return true;
}

template <int C, int STAGES>
inline void launchF16Kernel(const half* act, const half* Wslab, const float* gateBias,
                            half* qkvgOut, size_t prs, int Wd) {
  constexpr size_t smem = (STAGES == 5) ? F16_SMEM_5 : F16_SMEM_3;
  const int NT = (4 * Wd) >> 7;
  const size_t rowTiles = (prs + 127) / 128;
  const dim3 grid = (rowTiles <= 65535) ? dim3((unsigned)NT, (unsigned)rowTiles, 1u)
                                        : dim3((unsigned)(rowTiles * (size_t)NT), 1u, 1u);
  gridIn16Gemm80K<C, STAGES><<<grid, 128, smem, STREAM>>>(act, Wslab, gateBias, qkvgOut, prs, Wd);
}

inline bool prepareF16(const std::string& pre, int C, int Wd, size_t pairs) {
#if LF_GRID80_F16
  if (!canRunF16(C, Wd, pairs)) return false;
  static const bool useSt5 = smHolds(2, F16_SMEM_5);
  bool attrOk = false;
  switch (C) {
    case 256: attrOk = useSt5 ? ensureF16Attr<256, 5>() : ensureF16Attr<256, 3>(); break;
    case 320: attrOk = useSt5 ? ensureF16Attr<320, 5>() : ensureF16Attr<320, 3>(); break;
    case 384: attrOk = useSt5 ? ensureF16Attr<384, 5>() : ensureF16Attr<384, 3>(); break;
    case 448: attrOk = useSt5 ? ensureF16Attr<448, 5>() : ensureF16Attr<448, 3>(); break;
    case 512: attrOk = useSt5 ? ensureF16Attr<512, 5>() : ensureF16Attr<512, 3>(); break;
    default:  return false;
  }
  return attrOk && getPackedF16W(pre, C, Wd) != nullptr;
#else
  (void)pre; (void)C; (void)Wd; (void)pairs;
  return false;
#endif
}

template <int C>
inline void runF16Width(const half* act, const std::string& pre, const float* gateBias,
                        half* qkvgOut, size_t prs, int Wd) {
  const half* wslab = getPackedF16W(pre, C, Wd);
  static const bool useSt5 = smHolds(2, F16_SMEM_5);
  if (useSt5) launchF16Kernel<C, 5>(act, wslab, gateBias, qkvgOut, prs, Wd);
  else        launchF16Kernel<C, 3>(act, wslab, gateBias, qkvgOut, prs, Wd);
}

inline void runF16(const half* act, const std::string& pre, const float* gateBias,
                   half* qkvgOut, size_t prs, int C, int Wd) {
#if LF_GRID80_F16
  switch (C) {
    case 256: runF16Width<256>(act, pre, gateBias, qkvgOut, prs, Wd); break;
    case 320: runF16Width<320>(act, pre, gateBias, qkvgOut, prs, Wd); break;
    case 384: runF16Width<384>(act, pre, gateBias, qkvgOut, prs, Wd); break;
    case 448: runF16Width<448>(act, pre, gateBias, qkvgOut, prs, Wd); break;
    case 512: runF16Width<512>(act, pre, gateBias, qkvgOut, prs, Wd); break;
    default:  break;
  }
#else
  (void)act; (void)pre; (void)gateBias; (void)qkvgOut; (void)prs; (void)C; (void)Wd;
#endif
}

#endif  // LF_GRID80_STANDALONE

}  // namespace grid80

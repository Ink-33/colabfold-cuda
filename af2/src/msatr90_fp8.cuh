// msatr90_fp8.cuh - AlphaFold 2's FP8 MSA transition on Hopper (sm_90a), the MSA16 stack's (bf16 MSA, 256 channels, hidden 1,024):
//   msa += W2 relu(xn8 W1 + b1) + b2,   xn8 = e4m3(LN(msa) * XN_SCALE), as outLn256 emitted it
// in one persistent Hopper kernel using wgmma.m64n64k32.f32.e4m3.e4m3 (up, two 64-wide halves per 128-wide TMA slice to keep
// accumulator pressure <= 176 regs and avoid ptxas C7512 serialization) and wgmma.m64n256k32.f32.e4m3.e4m3 (down),
// eliminating the chunked cuBLASLt FP8 GEMMs and the [rows, 1024] intermediate e4m3 buffer traffic on Hopper.
// Keeps msatr90::msaTrans90K (16-bit) untouched. Off: --define=LF_AF2_MSATR90_FP8=0.
#pragma once
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cstdint>
#include <algorithm>
#include <map>
#include <utility>

#ifndef LF_AF2_MSATR90_FP8
#define LF_AF2_MSATR90_FP8 1
#endif

namespace msatr90f8 {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define LF_MSATR90F8_DEV 1
#else
#define LF_MSATR90F8_DEV 0
#endif

constexpr int C = 256, I = 1024, BM = 128, BH = 128, NHC = I / BH, KS = C / 32;
constexpr int NCWG = 2, NTHR = 128 * (NCWG + 1);
constexpr int SLOT = 32768, NSLOT = 4;                     // W1 slice [128 n][256 k] e4m3 or W2 slice [256 n][128 k] e4m3: 32 KB
constexpr int X_BYTES = BM * C;                            // xn8 tile: 2 slabs of [128 rows][128 ch] e4m3, 128B swizzled (32 KB)
constexpr int STG_LD = 36, STG_WARP = 16 * STG_LD * 4;     // warp epilogue staging: [16 rows][32 cols] f32
constexpr int B1_BYTES = I * 4, B2_BYTES = C * 4;          // cached b1 * MID_SCALE (4 KB) and b2 (1 KB)
constexpr int SMEM = X_BYTES + NSLOT * SLOT + 8 * STG_WARP + B1_BYTES + B2_BYTES + 128;
static_assert(SMEM <= 232448, "msatr90f8 shared memory");

struct Params {
  CUtensorMap tm_x;          // xn8 e4m3 [rows][C]: dims {C, rows, 1}, box {128, 128, 1}, 128B swizzle
  CUtensorMap tm_w1;         // W1 K-major e4m3 [I (n)][C (k)]: dims {C, I, 1}, box {128, 128, 1}, 128B swizzle
  CUtensorMap tm_w2;         // W2 K-major e4m3 [C (n)][I (k)] (K-permuted for RS A-fragment): dims {I, C, 1}, box {128, 256, 1}, 128B swizzle
  __nv_bfloat16* msa;        // [rows][C], residual updated in place
  const float* b1; const float* b2;
  float s1m, s2;             // s1m = (w1.inv / XN_SCALE) * MID_SCALE, s2 = w2.inv / MID_SCALE
  float midScale;            // f8m::MID_SCALE (exact power of 2 = 8.f)
  long long rows; int tiles;
};

#if LF_MSATR90F8_DEV
#define MTF8_DEVI __device__ __forceinline__
MTF8_DEVI uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
MTF8_DEVI void barInit(uint64_t* b, uint32_t c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(su(b)), "r"(c) : "memory"); }
MTF8_DEVI void barInitFence() { asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory"); }
MTF8_DEVI void barArrive(uint64_t* b) { asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" :: "r"(su(b)) : "memory"); }
MTF8_DEVI void barExpect(uint64_t* b, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n" :: "r"(su(b)), "r"(bytes) : "memory");
}
MTF8_DEVI void barWait(uint64_t* b, uint32_t phase) {
  uint32_t ok = 0;
  while (!ok)
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(su(b)), "r"(phase) : "memory");
}
MTF8_DEVI void tma3(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(0) : "memory");
}
MTF8_DEVI void prefetchMap(const CUtensorMap* m) { asm volatile("prefetch.tensormap [%0];\n" :: "l"(m) : "memory"); }
template <int N> MTF8_DEVI void regsInc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(N)); }
template <int N> MTF8_DEVI void regsDec() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(N)); }
MTF8_DEVI void wgFence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
MTF8_DEVI void wgCommit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
MTF8_DEVI void wgWait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
template <int N> MTF8_DEVI void fenceF(float (&a)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(a[i]) :: "memory");
}
MTF8_DEVI void fenceR4(uint32_t (&a)[4]) {
#pragma unroll
  for (int i = 0; i < 4; ++i) asm volatile("" : "+r"(a[i]) :: "memory");
}
MTF8_DEVI uint64_t desc(uint32_t a) {
  return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
MTF8_DEVI uint32_t e8x2(float lo, float hi) {
  uint16_t r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;\n" : "=h"(r) : "f"(lo), "f"(hi));
  return (uint32_t)r;
}
MTF8_DEVI uint32_t packB(float lo, float hi) { uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
MTF8_DEVI float bflo(uint32_t v) { return __uint_as_float(v << 16); }
MTF8_DEVI float bfhi(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }

// D[64 x 64 f32] (+)= A[64 x 32 e4m3] B[32 x 64 e4m3], SS
template <int OFFA, int OFFB, int SD>
MTF8_DEVI void mmaUpE8_64(float (&d)[32], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %32, %36;\nadd.u32 lb, %34, %37;\n"
      "mov.b64 da, {la, %33};\nmov.b64 db, {lb, %35};\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, da, db, 0, 1, 1;\n}\n"
      : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),
        "=f"(d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),
        "=f"(d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),
        "=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\nadd.u32 la, %32, %36;\nadd.u32 lb, %34, %37;\n"
      "mov.b64 da, {la, %33};\nmov.b64 db, {lb, %35};\n"
      "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
      "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
      "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, da, db, 1, 1, 1;\n}\n"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
        "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
        "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
        "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
      : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4));
  }
}
template <int... Is>
MTF8_DEVI void upChainE8_64_(float (&acc)[32], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi, std::integer_sequence<int, Is...>) {
  (mmaUpE8_64<(Is >> 2) * 16384 + (Is & 3) * 32, (Is >> 2) * 16384 + (Is & 3) * 32, Is == 0 ? 0 : 1>(acc, alo, ahi, blo, bhi), ...);
}
MTF8_DEVI void upChainE8_64(float (&acc)[32], uint64_t da, uint64_t db) {
  upChainE8_64_(acc, (uint32_t)da, (uint32_t)(da >> 32), (uint32_t)db, (uint32_t)(db >> 32), std::make_integer_sequence<int, KS>{});
}

// D[64 x 256 f32] += A[64 x 32 e4m3, registers] B[32 x 256 e4m3, SMEM descriptor + offset]
template <int OFF>
MTF8_DEVI void mmaDownE8(float (&d)[128], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %132, %134;\nmov.b64 ds, {l, %133};\n"
    "wgmma.mma_async.sync.aligned.m64n256k32.f32.e4m3.e4m3 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,"
    "%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,"
    "%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
    "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,%96,%97,%98,%99,%100,%101,%102,%103,%104,"
    "%105,%106,%107,%108,%109,%110,%111,%112,%113,%114,%115,%116,%117,%118,%119,%120,%121,%122,%123,%124,%125,%126,"
    "%127}, {%128,%129,%130,%131}, ds, 1, 1, 1;\n}\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
      "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
      "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
      "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),
      "+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]),
      "+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75]),"+f"(d[76]),"+f"(d[77]),"+f"(d[78]),"+f"(d[79]),
      "+f"(d[80]),"+f"(d[81]),"+f"(d[82]),"+f"(d[83]),"+f"(d[84]),"+f"(d[85]),"+f"(d[86]),"+f"(d[87]),
      "+f"(d[88]),"+f"(d[89]),"+f"(d[90]),"+f"(d[91]),"+f"(d[92]),"+f"(d[93]),"+f"(d[94]),"+f"(d[95]),
      "+f"(d[96]),"+f"(d[97]),"+f"(d[98]),"+f"(d[99]),"+f"(d[100]),"+f"(d[101]),"+f"(d[102]),"+f"(d[103]),
      "+f"(d[104]),"+f"(d[105]),"+f"(d[106]),"+f"(d[107]),"+f"(d[108]),"+f"(d[109]),"+f"(d[110]),"+f"(d[111]),
      "+f"(d[112]),"+f"(d[113]),"+f"(d[114]),"+f"(d[115]),"+f"(d[116]),"+f"(d[117]),"+f"(d[118]),"+f"(d[119]),
      "+f"(d[120]),"+f"(d[121]),"+f"(d[122]),"+f"(d[123]),"+f"(d[124]),"+f"(d[125]),"+f"(d[126]),"+f"(d[127])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
}

MTF8_DEVI void quantHalf(uint32_t (&hf)[2][4], const float (&a)[32], const float* sB1, int base, int q, float s1m) {
#pragma unroll
  for (int sl = 0; sl < 2; ++sl) {
#pragma unroll
    for (int hh = 0; hh < 2; ++hh) {
      const int c0 = 4 * sl + 2 * hh, c1 = c0 + 1;
      const float2 u0 = *reinterpret_cast<const float2*>(sB1 + base + 8 * c0 + 2 * q);
      const float2 u1 = *reinterpret_cast<const float2*>(sB1 + base + 8 * c1 + 2 * q);
      const float r00 = fmaxf(fmaf(a[4 * c0 + 0], s1m, u0.x), 0.f);
      const float r01 = fmaxf(fmaf(a[4 * c0 + 1], s1m, u0.y), 0.f);
      const float r10 = fmaxf(fmaf(a[4 * c1 + 0], s1m, u1.x), 0.f);
      const float r11 = fmaxf(fmaf(a[4 * c1 + 1], s1m, u1.y), 0.f);
      const float r20 = fmaxf(fmaf(a[4 * c0 + 2], s1m, u0.x), 0.f);
      const float r21 = fmaxf(fmaf(a[4 * c0 + 3], s1m, u0.y), 0.f);
      const float r30 = fmaxf(fmaf(a[4 * c1 + 2], s1m, u1.x), 0.f);
      const float r31 = fmaxf(fmaf(a[4 * c1 + 3], s1m, u1.y), 0.f);
      hf[sl][2 * hh]     = e8x2(r00, r01) | (e8x2(r10, r11) << 16);
      hf[sl][2 * hh + 1] = e8x2(r20, r21) | (e8x2(r30, r31) << 16);
    }
  }
}
#endif

__global__ void permE8W2K(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, int N, int K) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N * K) return;
  const int n = i / K, k = i % K;
  const int ch = (k & ~15) + 8 * ((k & 3) >> 1) + 2 * ((k >> 2) & 3) + (k & 1);
  dst[i] = src[n * K + ch];
}

__global__ void __launch_bounds__(NTHR, 1) msaTrans90Fp8K(const __grid_constant__ Params p) {
#if LF_MSATR90F8_DEV
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sX = smem;
  uint8_t* sW = smem + X_BYTES;
  float* sStg = reinterpret_cast<float*>(sW + NSLOT * SLOT);
  float* sB1 = reinterpret_cast<float*>(reinterpret_cast<uint8_t*>(sStg) + 8 * STG_WARP);
  float* sB2 = sB1 + I;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sB2 + C);
  uint64_t *wFull = bars, *wEmpty = bars + NSLOT, *xFull = bars + 2 * NSLOT, *xEmpty = xFull + 1;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int nIter = (p.tiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
  for (int i = tid; i < I; i += NTHR) sB1[i] = p.b1[i] * p.midScale;
  if (tid < C) sB2[tid] = p.b2[tid];
  if (tid == 0) {
    for (int s = 0; s < NSLOT; ++s) { barInit(wFull + s, 1); barInit(wEmpty + s, 4 * NCWG); }
    barInit(xFull, 1); barInit(xEmpty, NCWG);
    barInitFence();
    prefetchMap(&p.tm_x); prefetchMap(&p.tm_w1); prefetchMap(&p.tm_w2);
  }
  __syncthreads();
  if (wg == 0) {
    regsDec<40>();
    if (warp == 0 && lane == 0) {
      uint32_t w = 0;
      const uint32_t sWu = su(sW), sXu = su(sX);
      for (int t = 0; t < nIter; ++t) {
        const int row0 = ((int)blockIdx.x + t * (int)gridDim.x) * BM;
        if (t > 0) barWait(xEmpty, (t - 1) & 1);
        barExpect(xFull, X_BYTES);
        tma3(sXu,         &p.tm_x, xFull, 0,   row0);
        tma3(sXu + 16384, &p.tm_x, xFull, 128, row0);
        for (int j = 0; j < NHC; ++j) {
#pragma unroll
          for (int h = 0; h < 2; ++h, ++w) {
            const int s = w % NSLOT; const uint32_t u = w / NSLOT;
            if (u > 0) barWait(wEmpty + s, (u - 1) & 1);
            barExpect(wFull + s, SLOT);
            const uint32_t dst = sWu + s * SLOT;
            if (h == 0) {
              tma3(dst,         &p.tm_w1, wFull + s, 0,   BH * j);
              tma3(dst + 16384, &p.tm_w1, wFull + s, 128, BH * j);
            } else {
              tma3(dst, &p.tm_w2, wFull + s, BH * j, 0);
            }
          }
        }
      }
    }
    __syncwarp();
    return;
  }
  regsInc<232>();
  const int cw = wg - 1, wiw = warp & 3, g = lane >> 2, q = lane & 3;
  const uint32_t sWu = su(sW);
  const uint64_t dxa = desc(su(sX) + (uint32_t)(cw * 8192));
  float* stg = sStg + (cw * 4 + wiw) * (STG_WARP / 4);
  uint32_t w = 0;
  for (int t = 0; t < nIter; ++t) {
    const long long row0 = ((long long)blockIdx.x + (long long)t * gridDim.x) * BM;
    float out[128], a[32];
    uint32_t hf8[2][2][4];
#pragma unroll
    for (int e = 0; e < 128; ++e) out[e] = 0.f;
    fenceF(out);
    barWait(xFull, t & 1);
#pragma unroll 1
    for (int j = 0; j < NHC; ++j, w += 2) {
      const int s1 = w % NSLOT, s2 = (w + 1) % NSLOT;
      // ---- Half 0: hidden cols [BH*j .. BH*j + 63] ----
      barWait(wFull + s1, (w / NSLOT) & 1);
      wgFence();
      upChainE8_64(a, dxa, desc(sWu + s1 * SLOT));
      wgCommit();
      wgWait0();
      fenceF(a);
      if (j > 0) { fenceR4(hf8[1][0]); fenceR4(hf8[1][1]); }
      __syncwarp();
      if (j > 0 && lane == 0) barArrive(wEmpty + (w - 1) % NSLOT);
      quantHalf(hf8[0], a, sB1, BH * j, q, p.s1m);
      barWait(wFull + s2, ((w + 1) / NSLOT) & 1);
      const uint64_t d3 = desc(sWu + s2 * SLOT);
      const uint32_t lo = (uint32_t)d3, hi = (uint32_t)(d3 >> 32);
      wgFence();
      mmaDownE8<0>(out, hf8[0][0], lo, hi);
      mmaDownE8<32>(out, hf8[0][1], lo, hi);
      wgCommit();
      // ---- Half 1: hidden cols [BH*j + 64 .. BH*j + 127] (overlaps down of Half 0!) ----
      wgFence();
      upChainE8_64(a, dxa, desc(sWu + s1 * SLOT + 8192));
      wgCommit();
      wgWait0();
      fenceF(a);
      fenceR4(hf8[0][0]); fenceR4(hf8[0][1]);
      __syncwarp();
      if (lane == 0) barArrive(wEmpty + s1);
      if (j == NHC - 1) {
        asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
        if (wiw == 0 && lane == 0) barArrive(xEmpty);
      }
      quantHalf(hf8[1], a, sB1, BH * j + 64, q, p.s1m);
      wgFence();
      mmaDownE8<64>(out, hf8[1][0], lo, hi);
      mmaDownE8<96>(out, hf8[1][1], lo, hi);
      wgCommit();
    }
    wgWait0();
    fenceF(out);
    fenceR4(hf8[1][0]); fenceR4(hf8[1][1]);
    __syncwarp();
    if (lane == 0) barArrive(wEmpty + (w - 1) % NSLOT);
    const int er = lane >> 1, ec = (lane & 1) * 16;
    const long long rowE = row0 + 64 * cw + 16 * wiw + er;
#pragma unroll
    for (int h = 0; h < 8; ++h) {
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const int cc = 4 * h + c;
        *reinterpret_cast<float2*>(stg + g * STG_LD + 8 * c + 2 * q) = make_float2(out[4 * cc + 0], out[4 * cc + 1]);
        *reinterpret_cast<float2*>(stg + (g + 8) * STG_LD + 8 * c + 2 * q) = make_float2(out[4 * cc + 2], out[4 * cc + 3]);
      }
      __syncwarp();
      if (rowE < p.rows) {
        float o[16];
#pragma unroll
        for (int v = 0; v < 4; ++v) *reinterpret_cast<float4*>(o + 4 * v) = *reinterpret_cast<const float4*>(stg + er * STG_LD + ec + 4 * v);
        const int col = 32 * h + ec;
        float bb[16];
#pragma unroll
        for (int v = 0; v < 4; ++v) *reinterpret_cast<float4*>(bb + 4 * v) = *reinterpret_cast<const float4*>(sB2 + col + 4 * v);
        __nv_bfloat16* xp = p.msa + (size_t)rowE * C + col;
        uint4 xv[2] = {*reinterpret_cast<const uint4*>(xp), *reinterpret_cast<const uint4*>(xp + 8)};
        uint32_t* xw = reinterpret_cast<uint32_t*>(xv);
#pragma unroll
        for (int e = 0; e < 8; ++e)
          xw[e] = packB(bflo(xw[e]) + fmaf(o[2 * e], p.s2, bb[2 * e]), bfhi(xw[e]) + fmaf(o[2 * e + 1], p.s2, bb[2 * e + 1]));
        *reinterpret_cast<uint4*>(xp) = xv[0]; *reinterpret_cast<uint4*>(xp + 8) = xv[1];
      }
      __syncwarp();
    }
  }
#else
  if (threadIdx.x == 0) __trap();
#endif
}

#ifndef MSATR90F8_NO_HOST
inline bool on() { static const bool h = LF_AF2_MSATR90_FP8 && hopperKernels(); return h; }
inline const uint8_t* w2PermOf(const uint8_t* w2wt) {
  static LF_TLS std::map<const uint8_t*, uint8_t*> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { cache.clear(); }); hooked = true; }
  auto it = cache.find(w2wt);
  if (it != cache.end()) return it->second;
  cudaStreamCaptureStatus cs = cudaStreamCaptureStatusNone;
  if (cudaStreamIsCapturing(STREAM, &cs) == cudaSuccess && cs != cudaStreamCaptureStatusNone) return nullptr;
  uint8_t* dst = wpool<uint8_t>((size_t)C * I);
  permE8W2K<<<(C * I + 255) / 256, 256, 0, STREAM>>>(w2wt, dst, C, I);
  CK(cudaGetLastError());
  return cache[w2wt] = dst;
}
inline void warm(const f8m::W& w2) { if (on() && w2.wt) w2PermOf(reinterpret_cast<const uint8_t*>(w2.wt)); }
inline bool run(__nv_bfloat16* msa, const f8m::F8* xn8, size_t rows,
                const f8m::W& w1, const f8m::W& w2, const float* b1, const float* b2) {
  if (!on() || !xn8 || !w1.wt || !w2.wt || !b1 || !b2 || rows < (size_t)BM || rows > (size_t)0x7fffffff) return false;
  Params p;
  const uint8_t* w1p = reinterpret_cast<const uint8_t*>(w1.wt);
  const uint8_t* w2p = w2PermOf(reinterpret_cast<const uint8_t*>(w2.wt));
  if (!w2p) return false;
  p.tm_w1 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, w1p, { (uint64_t)C, (uint64_t)I, 1 }, { (uint64_t)C, (uint64_t)I * C },
                       { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_w2 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, w2p, { (uint64_t)I, (uint64_t)C, 1 }, { (uint64_t)I, (uint64_t)C * I },
                       { 128, 256, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_x = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, reinterpret_cast<const uint8_t*>(xn8), { (uint64_t)C, rows, 1 }, { (uint64_t)C, rows * C },
                      { 128, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.msa = msa; p.b1 = b1; p.b2 = b2;
  p.s1m = (w1.inv / f8m::XN_SCALE) * f8m::MID_SCALE;
  p.s2 = w2.inv / f8m::MID_SCALE;
  p.midScale = f8m::MID_SCALE;
  p.rows = (long long)rows; p.tiles = (int)((rows + BM - 1) / BM);
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  static LF_TLS bool attr = false;
  if (!attr) { smemAttrNamed(msaTrans90Fp8K, (size_t)SMEM, "msatr90f8::msaTrans90Fp8K"); attr = true; }
  msaTrans90Fp8K<<<(unsigned)std::min(p.tiles, sms), NTHR, SMEM, STREAM>>>(p);
  CK(cudaGetLastError());
  return true;
}
#endif
}  // namespace msatr90f8

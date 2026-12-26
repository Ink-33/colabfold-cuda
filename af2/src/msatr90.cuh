// msatr90.cuh - AlphaFold 2's MSA transition on Hopper (sm_90a), the MSA16 stack's (bf16 MSA, 256 channels, hidden 1,024):
//   msa += W2 relu(xn W1 + b1) + b2,   xn = LN(msa), as the column attention's output kernel emitted it (outLn256, bf16)
// in one kernel, where the A100's path is two cuBLASLt GEMMs with the [rows, 1,032] widened rows written and read back (1 GB a call
// at 1,000 residues x 508 rows; an H100 then ran them at ~400 TFLOP/s, 1.41 ms a call). Persistent CTAs of three warpgroups: one
// producer issuing TMA - the 128-row xn tile, then W1's and W2's 64-wide hidden slices through a 4-slot ring - and two consumers of
// 64 rows each. Per slice the up-projection is a 256-deep wgmma chain with both operands in shared memory (bf16, as the emitted rows
// are), its bias and ReLU are applied in registers that ARE the down projection's A fragments (f16), and the down projection
// accumulates over the slices in registers (m64n256): the widened rows never leave the multiprocessor. The epilogue adds b2 and the
// residual and rounds to the MSA's bf16 once, through a staging buffer of its own so the next tile's xn can land under it.
// The form is ESMFold2's transIn90K (ef2/src/pair90.cuh, after biohub's esm "fast" kernels) and AF3's trans90 ReLU mode (NEON's port)
// at this transition's widths; prior art for the MSA transition fused on the A100 is fable-52-opt-a100's 78cc0ca4 (int8).
// Off: --define=LF_AF2_MSATR90=0.
#pragma once
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <utility>

#ifndef LF_AF2_MSATR90
#define LF_AF2_MSATR90 1
#endif

namespace msatr90 {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
#define LF_MSATR90_DEV 1
#else
#define LF_MSATR90_DEV 0
#endif

constexpr int C = 256, I = 1024, BM = 128, BH = 64, NHC = I / BH, KS = C / 16;
constexpr int NCWG = 2, NTHR = 128 * (NCWG + 1);
constexpr int SLOT = 32768, NSLOT = 4;                     // a slot: W1's slice [64 n][256 k] or W2's [256 n][64 k], 16-bit: 32 KB
constexpr int X_BYTES = BM * C * 2;                        // the xn tile: 4 slabs of [128 rows][64 ch] bf16, 128-byte swizzled rows
constexpr int STG_LD = 36, STG_WARP = 16 * STG_LD * 4;     // a warp's epilogue staging: [16 rows][32 cols] f32, rows padded to 36
constexpr int SMEM = X_BYTES + NSLOT * SLOT + 8 * STG_WARP + 128;
static_assert(SMEM <= 232448, "msatr90 shared memory");

struct Params {
  CUtensorMap tm_x;          // xn bf16 [rows][C]: dims {C, rows, 1}, box {64, 128, 1}, 128B swizzle (rows past the end read as 0)
  CUtensorMap tm_w1;         // W1 K-major bf16 [I (n)][C (k)]: dims {C, I, 1}, box {64, 64, 1}, 128B swizzle
  CUtensorMap tm_w2;         // W2 K-major f16 [C (n)][I (k)]: dims {I, C, 1}, box {64, 256, 1}, 128B swizzle
  __nv_bfloat16* msa;        // [rows][C], the residual, updated in place
  const float* b1; const float* b2;
  long long rows; int tiles;
};

#if LF_MSATR90_DEV
#define MT90_DEVI __device__ __forceinline__
MT90_DEVI uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
MT90_DEVI void barInit(uint64_t* b, uint32_t c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(su(b)), "r"(c) : "memory"); }
MT90_DEVI void barInitFence() { asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory"); }
MT90_DEVI void barArrive(uint64_t* b) { asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" :: "r"(su(b)) : "memory"); }
MT90_DEVI void barExpect(uint64_t* b, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n" :: "r"(su(b)), "r"(bytes) : "memory");
}
MT90_DEVI void barWait(uint64_t* b, uint32_t phase) {
  uint32_t ok = 0;
  while (!ok)
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(su(b)), "r"(phase) : "memory");
}
MT90_DEVI void tma3(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(0) : "memory");
}
MT90_DEVI void prefetchMap(const CUtensorMap* m) { asm volatile("prefetch.tensormap [%0];\n" :: "l"(m) : "memory"); }
template <int N> MT90_DEVI void regsInc() { asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" :: "n"(N) : "memory"); }
template <int N> MT90_DEVI void regsDec() { asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" :: "n"(N) : "memory"); }
MT90_DEVI void wgFence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
MT90_DEVI void wgCommit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
MT90_DEVI void wgWait0() { asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory"); }
MT90_DEVI void wgWait1() { asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory"); }
template <int N> MT90_DEVI void fenceF(float (&a)[N]) {
#pragma unroll
  for (int i = 0; i < N; ++i) asm volatile("" : "+f"(a[i]) :: "memory");
}
MT90_DEVI void fenceR4(uint32_t (&a)[4]) {
#pragma unroll
  for (int i = 0; i < 4; ++i) asm volatile("" : "+r"(a[i]) :: "memory");
}
// K-major rows of 128 bytes under the 128B swizzle, 8-row groups 1,024 B apart
MT90_DEVI uint64_t desc(uint32_t a) {
  return (uint64_t)((a >> 4) & 0x3fffu) | ((uint64_t)(16 >> 4) << 16) | ((uint64_t)(1024 >> 4) << 32) | ((uint64_t)1 << 62);
}
MT90_DEVI uint32_t packH(float lo, float hi) { uint32_t r; asm("cvt.rn.f16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
MT90_DEVI uint32_t packB(float lo, float hi) { uint32_t r; asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo)); return r; }
MT90_DEVI float bflo(uint32_t v) { return __uint_as_float(v << 16); }
MT90_DEVI float bfhi(uint32_t v) { return __uint_as_float(v & 0xffff0000u); }

// D[64 x 64 f32] (+)= A[64 x 16] B[16 x 64], bf16, both shared-memory descriptors (lo, hi) and an immediate byte offset each
template <int OFFA, int OFFB, int SD>
MT90_DEVI void mmaBf(float (&d)[32], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi) {
  asm volatile(
    "{\n.reg .b32 la, lb;\n.reg .b64 da, db;\n.reg .pred p;\nadd.u32 la, %32, %36;\nadd.u32 lb, %34, %37;\n"
    "mov.b64 da, {la, %33};\nmov.b64 db, {lb, %35};\nsetp.ne.b32 p, %38, 0;\n"
    "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, "
    "%16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, da, db, p, 1, 1, 0, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]),
      "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]),
      "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]),
      "+f"(d[31])
    : "r"(alo), "r"(ahi), "r"(blo), "r"(bhi), "n"(OFFA >> 4), "n"(OFFB >> 4), "n"(SD));
}
// the slice's up-projection, 256 deep: A this warpgroup's rows of the tile (k-slabs 16 KB apart), B [64 n][256 k] (k-chunks 8 KB apart)
template <int... Is>
MT90_DEVI void upChain_(float (&acc)[32], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi, std::integer_sequence<int, Is...>) {
  (mmaBf<(Is >> 2) * 16384 + (Is & 3) * 32, (Is >> 2) * 8192 + (Is & 3) * 32, Is == 0 ? 0 : 1>(acc, alo, ahi, blo, bhi), ...);
}
MT90_DEVI void upChain(float (&acc)[32], uint64_t da, uint64_t db) {
  upChain_(acc, (uint32_t)da, (uint32_t)(da >> 32), (uint32_t)db, (uint32_t)(db >> 32), std::make_integer_sequence<int, KS>{});
}
// D[64 x 256 f32] += A[64 x 16 f16, registers] B[16 x 256 f16, shared-memory descriptor + immediate byte offset]
template <int OFF>
MT90_DEVI void mmaDown(float (&d)[128], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  asm volatile(
    "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %132, %134;\nmov.b64 ds, {l, %133};\n"
    "wgmma.mma_async.sync.aligned.m64n256k16.f32.f16.f16 "
    "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, "
    "%28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, "
    "%54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, "
    "%80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, "
    "%105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, "
    "%127}, {%128, %129, %130, %131}, ds, 1, 1, 1, 0;\n}\n"
    : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]),
      "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]),
      "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]),
      "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]),
      "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]),
      "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]),
      "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]),
      "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]),
      "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]),
      "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]),
      "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]),
      "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]),
      "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127])
    : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
}
#endif

__global__ void __launch_bounds__(NTHR, 1) msaTrans90K(const __grid_constant__ Params p) {
#if LF_MSATR90_DEV
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sX = smem;
  uint8_t* sW = smem + X_BYTES;
  float* sStg = reinterpret_cast<float*>(sW + NSLOT * SLOT);
  uint64_t* bars = reinterpret_cast<uint64_t*>(reinterpret_cast<uint8_t*>(sStg) + 8 * STG_WARP);
  uint64_t *wFull = bars, *wEmpty = bars + NSLOT, *xFull = bars + 2 * NSLOT, *xEmpty = xFull + 1;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int nIter = (p.tiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
  if (tid == 0) {
    for (int s = 0; s < NSLOT; ++s) { barInit(wFull + s, 1); barInit(wEmpty + s, 4 * NCWG); }
    barInit(xFull, 1); barInit(xEmpty, NCWG);
    barInitFence();
    prefetchMap(&p.tm_x); prefetchMap(&p.tm_w1); prefetchMap(&p.tm_w2);
  }
  __syncthreads();
  if (wg == 0) {                                          // ---- producer: the xn tile, then W1_j and W2_j for every slice, every tile
    regsDec<40>();
    if (warp == 0 && lane == 0) {
      uint32_t w = 0;
      const uint32_t sWu = su(sW), sXu = su(sX);
      for (int t = 0; t < nIter; ++t) {
        const int row0 = ((int)blockIdx.x + t * (int)gridDim.x) * BM;
        if (t > 0) barWait(xEmpty, (t - 1) & 1);          // both consumers' last up-projection of the tile before retired
        barExpect(xFull, X_BYTES);
#pragma unroll
        for (int kc = 0; kc < 4; ++kc) tma3(sXu + kc * 16384, &p.tm_x, xFull, 64 * kc, row0);
        for (int j = 0; j < NHC; ++j) {
#pragma unroll
          for (int h = 0; h < 2; ++h, ++w) {
            const int s = w % NSLOT; const uint32_t u = w / NSLOT;
            if (u > 0) barWait(wEmpty + s, (u - 1) & 1);
            barExpect(wFull + s, SLOT);
            const uint32_t dst = sWu + s * SLOT;
            if (h == 0) {                                 // [64 hidden (n)][256 ch (k)] as 4 chunks of 64 k
#pragma unroll
              for (int kc = 0; kc < 4; ++kc) tma3(dst + kc * 8192, &p.tm_w1, wFull + s, 64 * kc, BH * j);
            } else {
              tma3(dst, &p.tm_w2, wFull + s, BH * j, 0); // [256 ch (n)][64 hidden (k)]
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
#pragma unroll
    for (int e = 0; e < 128; ++e) out[e] = 0.f;            // (every accumulator defined before the pipeline, never inside it: ptxas
    fenceF(out);                                           //  serialises every wgmma of a kernel that does)
    barWait(xFull, t & 1);
#pragma unroll 1
    for (int j = 0; j < NHC; ++j, w += 2) {
      const int s1 = w % NSLOT, s2 = (w + 1) % NSLOT;
      barWait(wFull + s1, (w / NSLOT) & 1);
      wgFence();
      upChain(a, dxa, desc(sWu + s1 * SLOT));
      wgCommit();
      wgWait0();                                          // the slice's hidden rows retired (and the previous slice's down projection)
      fenceF(a);
      __syncwarp();
      if (lane == 0) { barArrive(wEmpty + s1); if (j > 0) barArrive(wEmpty + (w - 1) % NSLOT); }
      if (j == NHC - 1) {                                 // this warpgroup has read its rows of the xn tile for the last time
        asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + cw) : "memory");
        if (wiw == 0 && lane == 0) barArrive(xEmpty);
      }
      // relu(a + b1) as the m64k64 A fragment (element 4 c + e: row g or g + 8, hidden column 8 c + 2 q + (e & 1) of the slice)
      uint32_t hf[4][4];
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const int c0 = 2 * s, c1 = 2 * s + 1;
        const float2 u0 = __ldg(reinterpret_cast<const float2*>(p.b1 + BH * j + 8 * c0 + 2 * q));
        const float2 u1 = __ldg(reinterpret_cast<const float2*>(p.b1 + BH * j + 8 * c1 + 2 * q));
        hf[s][0] = packH(fmaxf(a[4 * c0 + 0] + u0.x, 0.f), fmaxf(a[4 * c0 + 1] + u0.y, 0.f));
        hf[s][1] = packH(fmaxf(a[4 * c0 + 2] + u0.x, 0.f), fmaxf(a[4 * c0 + 3] + u0.y, 0.f));
        hf[s][2] = packH(fmaxf(a[4 * c1 + 0] + u1.x, 0.f), fmaxf(a[4 * c1 + 1] + u1.y, 0.f));
        hf[s][3] = packH(fmaxf(a[4 * c1 + 2] + u1.x, 0.f), fmaxf(a[4 * c1 + 3] + u1.y, 0.f));
      }
      barWait(wFull + s2, ((w + 1) / NSLOT) & 1);
      wgFence();
      {
        const uint64_t d3 = desc(sWu + s2 * SLOT);
        const uint32_t lo = (uint32_t)d3, hi = (uint32_t)(d3 >> 32);
        mmaDown<0>(out, hf[0], lo, hi); mmaDown<32>(out, hf[1], lo, hi); mmaDown<64>(out, hf[2], lo, hi); mmaDown<96>(out, hf[3], lo, hi);
      }
      wgCommit();
#pragma unroll
      for (int s = 0; s < 4; ++s) fenceR4(hf[s]);
    }
    wgWait0();
    fenceF(out);
    __syncwarp();
    if (lane == 0) barArrive(wEmpty + (w - 1) % NSLOT);
    // ---- + b2 + the residual, rounded once to bf16: staged 32 columns a pass through this warp's own buffer, so a lane then owns 16
    //      consecutive channels of one row (er) and the MSA moves as whole 32-byte sectors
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
        for (int v = 0; v < 4; ++v) *reinterpret_cast<float4*>(bb + 4 * v) = __ldg(reinterpret_cast<const float4*>(p.b2 + col) + v);
        __nv_bfloat16* xp = p.msa + (size_t)rowE * C + col;
        uint4 xv[2] = {*reinterpret_cast<const uint4*>(xp), *reinterpret_cast<const uint4*>(xp + 8)};
        uint32_t* xw = reinterpret_cast<uint32_t*>(xv);
#pragma unroll
        for (int e = 0; e < 8; ++e) xw[e] = packB(bflo(xw[e]) + (o[2 * e] + bb[2 * e]), bfhi(xw[e]) + (o[2 * e + 1] + bb[2 * e + 1]));
        *reinterpret_cast<uint4*>(xp) = xv[0]; *reinterpret_cast<uint4*>(xp + 8) = xv[1];
      }
      __syncwarp();
    }
  }
#else
  if (threadIdx.x == 0) __trap();
#endif
}

#ifndef MSATR90_NO_HOST
// the MSA16 stack's transition on a Hopper card, from the emitted LayerNorm (xn); false where it does not apply (the caller's path then)
inline bool on() { static const bool h = LF_AF2_MSATR90 && hopperKernels(); return h; }
// the weights as the kernel reads them: W1 K-major in bf16 (as the emitted rows are), W2 K-major in f16 (as the A fragments are),
// each made once a weight and forgotten with the other derived weights (kMajor's hooks; bf16Of's copies are the weight pool's)
inline const __nv_bfloat16* w1Of(const half* W1) { return bf16Of(ptc::kMajor(W1, C, I), (size_t)C * I); }
inline const half* w2Of(const half* W2) { return ptc::kMajor(W2, I, C); }
inline void warm(const half* W1, const half* W2, int c, int i) { if (on() && c == C && i == I) { w1Of(W1); w2Of(W2); } }
inline bool run(__nv_bfloat16* msa, const __nv_bfloat16* xn, size_t rows, const half* W1, const half* W2, const float* b1, const float* b2) {
  if (!on() || !xn || !b1 || !b2 || rows < (size_t)BM || rows > (size_t)0x7fffffff) return false;
  Params p;
  const __nv_bfloat16* w1 = w1Of(W1);
  p.tm_w1 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, w1, { (uint64_t)C, (uint64_t)I, 1 }, { (uint64_t)C * 2, (uint64_t)I * C * 2 },
                       { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_w2 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, w2Of(W2), { (uint64_t)I, (uint64_t)C, 1 }, { (uint64_t)I * 2, (uint64_t)C * I * 2 },
                       { 64, 256, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.tm_x = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, xn, { (uint64_t)C, rows, 1 }, { (uint64_t)C * 2, rows * C * 2 }, { 64, 128, 1 },
                      CU_TENSOR_MAP_SWIZZLE_128B);
  p.msa = msa; p.b1 = b1; p.b2 = b2; p.rows = (long long)rows; p.tiles = (int)((rows + BM - 1) / BM);
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  static LF_TLS bool attr = false;
  if (!attr) { smemAttrNamed(msaTrans90K, (size_t)SMEM, "msatr90::msaTrans90K"); attr = true; }
  msaTrans90K<<<(unsigned)std::min(p.tiles, sms), NTHR, SMEM, STREAM>>>(p);
  CK(cudaGetLastError());
  return true;
}
#endif
}  // namespace msatr90

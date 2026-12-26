// 16-bit bit-exact fused outgoing triangle output (triOutG90K<0>) + incoming triangle input (triIn90K) on Hopper (sm_90a).
// Consumes transposed outgoing BF16 contraction Q[c][j][i] = P_out[c][i][j] and transposed BF16 pair[j][i][c], updates
// pair in sZ + TMA-stores back to DRAM, then immediately computes incoming triIn from sZ already in SMEM (zero incoming
// pair DRAM reads, zero FP8, f32 sums, SHA-256 bit-exact with triOutG90K<0> + triIn90K).
//
// SMEM layout (229,632 B <= 232,448 B on sm_90):
//   [  0.. 64 KB) : sZ      (Phase 1)  <->  sW128[0] (Phase 2: h=2, 5 -> zFree prefetches tile t+1's sZ)
//   [ 64..128 KB) : sX      (Phase 1, freed via xReadDone before b=0) <-> sW128[1] (Phase 2: h=0, 3, 6 -> xFree prefetches sX)
//   [128..192 KB) : sW[0,1] (Phase 1: 3x32 KB paired W_og+W_o) <-> sW128[2] (Phase 2: h=1, 4, 7 -> w2Empty[2] prefetches W_out)
//   [192..224 KB) : sW[2]   (Phase 1)  <->  sStage   (Phase 2: 2 WGs x 2 x 8 KB for 64-ch x 64-tok bf16 TMA stores)
//   [224..224.25) : bars (20 mbarriers = 160 B <= 256 B)
#define LF_EF2_BUILD 1
#define LF_TRI90_KERNELS_ONLY 1
#include "../../af3/src/tu_common.cuh"
#include <array>
#include <cuda_fp8.h>
#include "triin90.cuh"
#include "trioutin16.h"

namespace tri90 {
#if LF_EF2_OUTIN16

#if LF_TRI90
T90_DEVI void oi16_ldsm_x4_t(uint32_t (&r)[4], uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
template <int OFF, int SD = 1>
T90_DEVI void oi16_mma32(float (&d)[16], const uint32_t (&a)[4], uint32_t lo, uint32_t hi) {
  if constexpr (SD == 0) {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %20, %22;\nmov.b64 ds, {l, %21};\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.f16.f16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, ds, 0, 1, 1, 0;\n}\n"
      : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3]), "=f"(d[4]), "=f"(d[5]), "=f"(d[6]), "=f"(d[7]),
        "=f"(d[8]), "=f"(d[9]), "=f"(d[10]), "=f"(d[11]), "=f"(d[12]), "=f"(d[13]), "=f"(d[14]), "=f"(d[15])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  } else {
    asm volatile(
      "{\n.reg .b32 l;\n.reg .b64 ds;\nadd.u32 l, %20, %22;\nmov.b64 ds, {l, %21};\n"
      "wgmma.mma_async.sync.aligned.m64n32k16.f32.f16.f16 "
      "{%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16, %17, %18, %19}, ds, 1, 1, 1, 0;\n}\n"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]),
        "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
      : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(lo), "r"(hi), "n"(OFF >> 4));
  }
}
template <int... Is>
T90_DEVI void oi16_chain32_(float (&acc)[16], const uint32_t (&f)[KS][4], uint32_t lo, uint32_t hi, std::integer_sequence<int, Is...>) {
  (oi16_mma32<(Is >> 2) * 4096 + (Is & 3) * 32, Is ? 1 : 0>(acc, f[Is], lo, hi), ...);
}
T90_DEVI void oi16_chain32(float (&acc)[16], const uint32_t (&f)[KS][4], uint64_t desc) {
  oi16_chain32_(acc, f, (uint32_t)desc, (uint32_t)(desc >> 32), std::make_integer_sequence<int, KS>{});
}

T90_DEVI void oi16_ln_regs_ldg(uint32_t (&fa)[KS][4], const float* g, const float* b, int lane, float eps) {
  const int q = lane & 3;
  float sa = 0.f, sb = 0.f;
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    sa += (bflo(fa[ks][0]) + bfhi(fa[ks][0])) + (bflo(fa[ks][2]) + bfhi(fa[ks][2]));
    sb += (bflo(fa[ks][1]) + bfhi(fa[ks][1])) + (bflo(fa[ks][3]) + bfhi(fa[ks][3]));
  }
  const float mA = quad_sum(sa) * (1.f / CZ), mB = quad_sum(sb) * (1.f / CZ);
  float va = 0.f, vb = 0.f;
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    float d;
    d = bflo(fa[ks][0]) - mA; va = fmaf(d, d, va); d = bfhi(fa[ks][0]) - mA; va = fmaf(d, d, va);
    d = bflo(fa[ks][2]) - mA; va = fmaf(d, d, va); d = bfhi(fa[ks][2]) - mA; va = fmaf(d, d, va);
    d = bflo(fa[ks][1]) - mB; vb = fmaf(d, d, vb); d = bfhi(fa[ks][1]) - mB; vb = fmaf(d, d, vb);
    d = bflo(fa[ks][3]) - mB; vb = fmaf(d, d, vb); d = bfhi(fa[ks][3]) - mB; vb = fmaf(d, d, vb);
  }
  const float rA = rsqrtf_(quad_sum(va) * (1.f / CZ) + eps), rB = rsqrtf_(quad_sum(vb) * (1.f / CZ) + eps);
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    const int k0 = 16 * ks + 2 * q;
    const float2 g0 = __ldg(reinterpret_cast<const float2*>(g + k0)),     c0 = __ldg(reinterpret_cast<const float2*>(b + k0));
    const float2 g1 = __ldg(reinterpret_cast<const float2*>(g + k0 + 8)), c1 = __ldg(reinterpret_cast<const float2*>(b + k0 + 8));
    fa[ks][0] = pack_h2(fmaf((bflo(fa[ks][0]) - mA) * rA, g0.x, c0.x), fmaf((bfhi(fa[ks][0]) - mA) * rA, g0.y, c0.y));
    fa[ks][1] = pack_h2(fmaf((bflo(fa[ks][1]) - mB) * rB, g0.x, c0.x), fmaf((bfhi(fa[ks][1]) - mB) * rB, g0.y, c0.y));
    fa[ks][2] = pack_h2(fmaf((bflo(fa[ks][2]) - mA) * rA, g1.x, c1.x), fmaf((bfhi(fa[ks][2]) - mA) * rA, g1.y, c1.y));
    fa[ks][3] = pack_h2(fmaf((bflo(fa[ks][3]) - mB) * rB, g1.x, c1.x), fmaf((bfhi(fa[ks][3]) - mB) * rB, g1.y, c1.y));
  }
}

T90_DEVI void oi16_ln_frag_ldg(uint32_t (&fa)[KS][4], uint32_t sA, int rho0, const float* g, const float* b, int lane, float eps) {
  const int mat = lane >> 3, r8 = lane & 7, row = rho0 + r8 + ((mat & 1) ? 8 : 0);
#pragma unroll
  for (int ks = 0; ks < KS; ++ks)
    ldsm_x4(fa[ks], sA + (uint32_t)(ks >> 2) * CHUNK_BYTES + swz128((uint32_t)row, (uint32_t)(((ks & 3) * 16 + ((mat & 2) ? 8 : 0)) * 2)));
  oi16_ln_regs_ldg(fa, g, b, lane, eps);
}

// Phase-2 LayerNorm reusing pre-accumulated bit-exact sums (sa, sb) from Phase 1.
T90_DEVI void oi16_ln_frag_with_sum(uint32_t (&fa)[KS][4], uint32_t sA, int rho0, const float* g, const float* b, int lane, float eps, float sa, float sb) {
  const int mat = lane >> 3, r8 = lane & 7, row = rho0 + r8 + ((mat & 1) ? 8 : 0), q = lane & 3;
#pragma unroll
  for (int ks = 0; ks < KS; ++ks)
    ldsm_x4(fa[ks], sA + (uint32_t)(ks >> 2) * CHUNK_BYTES + swz128((uint32_t)row, (uint32_t)(((ks & 3) * 16 + ((mat & 2) ? 8 : 0)) * 2)));
  const float mA = quad_sum(sa) * (1.f / CZ), mB = quad_sum(sb) * (1.f / CZ);
  float va = 0.f, vb = 0.f;
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    float d;
    d = bflo(fa[ks][0]) - mA; va = fmaf(d, d, va); d = bfhi(fa[ks][0]) - mA; va = fmaf(d, d, va);
    d = bflo(fa[ks][2]) - mA; va = fmaf(d, d, va); d = bfhi(fa[ks][2]) - mA; va = fmaf(d, d, va);
    d = bflo(fa[ks][1]) - mB; vb = fmaf(d, d, vb); d = bfhi(fa[ks][1]) - mB; vb = fmaf(d, d, vb);
    d = bflo(fa[ks][3]) - mB; vb = fmaf(d, d, vb); d = bfhi(fa[ks][3]) - mB; vb = fmaf(d, d, vb);
  }
  const float rA = rsqrtf_(quad_sum(va) * (1.f / CZ) + eps), rB = rsqrtf_(quad_sum(vb) * (1.f / CZ) + eps);
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    const int k0 = 16 * ks + 2 * q;
    const float2 g0 = __ldg(reinterpret_cast<const float2*>(g + k0)),     c0 = __ldg(reinterpret_cast<const float2*>(b + k0));
    const float2 g1 = __ldg(reinterpret_cast<const float2*>(g + k0 + 8)), c1 = __ldg(reinterpret_cast<const float2*>(b + k0 + 8));
    fa[ks][0] = pack_h2(fmaf((bflo(fa[ks][0]) - mA) * rA, g0.x, c0.x), fmaf((bfhi(fa[ks][0]) - mA) * rA, g0.y, c0.y));
    fa[ks][1] = pack_h2(fmaf((bflo(fa[ks][1]) - mB) * rB, g0.x, c0.x), fmaf((bfhi(fa[ks][1]) - mB) * rB, g0.y, c0.y));
    fa[ks][2] = pack_h2(fmaf((bflo(fa[ks][2]) - mA) * rA, g1.x, c1.x), fmaf((bfhi(fa[ks][2]) - mA) * rA, g1.y, c1.y));
    fa[ks][3] = pack_h2(fmaf((bflo(fa[ks][3]) - mB) * rB, g1.x, c1.x), fmaf((bfhi(fa[ks][3]) - mB) * rB, g1.y, c1.y));
  }
}
#endif

struct OI16Params {
  CUtensorMap tm_x, tm_z, tm_zo, tm_w_out, tm_w_in, tm_ab;
  const float *gi, *bi, *go, *bo, *gin, *bin;
  int n, tiles_i, num_tiles;
  float eps;
};
struct OI16EParams : OI16Params {
  CUtensorMap tm_xe, tm_ze, tm_zoe, tm_abe;
  int body_tiles;
};

constexpr int OI16_SMEM = 65536 + 65536 + 3 * 32768 + 256;
static_assert(OI16_SMEM <= 232448, "triOutIn90F16K shared memory over sm_90's 227 KB");

template <class P>
__global__ void __launch_bounds__(NTHR, 1) triOutIn90F16K(const __grid_constant__ P p) {
#if LF_TRI90
  constexpr bool EDGE = std::is_same_v<P, OI16EParams>;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* sZ     = smem;                                   // [  0.. 64 KB) <-> sW128[0]
  uint8_t* sX     = smem + 65536;                           // [ 64..128 KB) <-> sW128[1] (WG-private: 2 x 32 KB)
  uint8_t* sW     = smem + 131072;                          // [128..224 KB): Phase 1 3 x 32 KB
  uint8_t* sW128  = smem;                                   // [  0..192 KB): Phase 2 3 x 64 KB
  uint8_t* sStage = smem + 196608;                          // [192..224 KB): Phase 2 2 WGs x 2 x 8 KB
  uint64_t* bars  = reinterpret_cast<uint64_t*>(sW + 3 * 32768);
  uint64_t *zFull = bars + 0,  *zEmpty = bars + 1,  *zFree = bars + 2;
  uint64_t *xFull = bars + 3,  *xReadDone = bars + 4, *xFree  = bars + 5;
  uint64_t *p1Full = bars + 6, *p1Empty = bars + 9, *p1Done = bars + 12;
  uint64_t *w2Full = bars + 13, *w2Empty = bars + 16, *stageDone = bars + 19;

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int nIter = (p.num_tiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
  if (tid == 0) {
    mbar_init(zFull, 1); mbar_init(zEmpty, 4 * NCWG); mbar_init(zFree, 4 * NCWG);
    mbar_init(xFull, 1); mbar_init(xReadDone, 4 * NCWG); mbar_init(xFree, 4 * NCWG);
    for (int s = 0; s < 3; ++s) { mbar_init(p1Full + s, 1); mbar_init(p1Empty + s, 4 * NCWG); }
    mbar_init(p1Done, 4 * NCWG);
    for (int s = 0; s < 3; ++s) { mbar_init(w2Full + s, 1); mbar_init(w2Empty + s, 4 * NCWG); }
    mbar_init(stageDone, 4 * NCWG);
    fence_barrier_init();
    prefetch_map(&p.tm_x); prefetch_map(&p.tm_z); prefetch_map(&p.tm_zo);
    prefetch_map(&p.tm_w_out); prefetch_map(&p.tm_w_in); prefetch_map(&p.tm_ab);
    if constexpr (EDGE) { prefetch_map(&p.tm_xe); prefetch_map(&p.tm_ze); prefetch_map(&p.tm_zoe); prefetch_map(&p.tm_abe); }
  }
  __syncthreads();

  auto decodeTile = [&](int tile, int& j0, int& i0) -> bool {
    if constexpr (EDGE) {
      if (tile >= p.body_tiles) {
        j0 = (tile - p.body_tiles) * 8;
        i0 = p.tiles_i * BJ;
        return true;
      }
    }
    j0 = (tile / p.tiles_i) * BI;
    i0 = (tile % p.tiles_i) * BJ;
    return false;
  };

  if (wg == 0) {
    setmaxnreg_dec<24>();
    if (warp == 0 && lane == 0) {
      for (int it = 0; it < nIter; ++it) {
        int j0, i0;
        const bool isEdge = decodeTile((int)blockIdx.x + it * (int)gridDim.x, j0, i0);
        if (it > 0) mbar_wait(zFree, (it - 1) & 1);
        mbar_expect(zFull, 65536);
        const CUtensorMap* zm = &p.tm_z;
        if constexpr (EDGE) { if (isEdge) zm = &p.tm_ze; }
#pragma unroll
        for (int kc = 0; kc < 4; ++kc) tma_load_3d(sZ + kc * 16384, zm, zFull, 64 * kc, i0, j0);
      }
    } else if (warp == 2 && lane == 0) {
      for (int it = 0; it < nIter; ++it) {
        int j0, i0;
        const bool isEdge = decodeTile((int)blockIdx.x + it * (int)gridDim.x, j0, i0);
        if (it > 0) mbar_wait(xFree, (it - 1) & 1);
        mbar_expect(xFull, 65536);
        const CUtensorMap* xm = &p.tm_x;
        int jStep = 1;
        if constexpr (EDGE) { if (isEdge) { xm = &p.tm_xe; jStep = 4; } }
#pragma unroll
        for (int cw = 0; cw < 2; ++cw) {
#pragma unroll
          for (int kc = 0; kc < 4; ++kc) tma_load_3d(sX + cw * 32768 + kc * 8192, xm, xFull, i0, j0 + jStep * cw, 64 * kc);
        }
      }
    } else if (warp == 1 && lane == 0) {
      for (int it = 0; it < nIter; ++it) {
        for (int b = 0; b < 8; ++b) {
          const int s = b % 3, k = b / 3;
          const int par = ((s == 2 ? 0 : it) + k) & 1;
          if (b >= 3) {
            mbar_wait(p1Empty + s, par ^ 1);
          } else if (it > 0 && s == 2) {
            mbar_wait(stageDone, (it - 1) & 1);
          }
          uint8_t* dst = sW + s * 32768;
          mbar_expect(p1Full + s, 32768);
#pragma unroll
          for (int kc = 0; kc < 4; ++kc) tma_load_3d(dst + kc * 4096, &p.tm_w_out, p1Full + s, 64 * kc, 32 * b, 0);
#pragma unroll
          for (int kc = 0; kc < 4; ++kc) tma_load_3d(dst + 16384 + kc * 4096, &p.tm_w_out, p1Full + s, 64 * kc, CZ + 32 * b, 0);
        }
        for (int h = 0; h < 8; ++h) {
          const int s = (h + 1) % 3, k = h / 3;
          const int par = ((s ? it : 0) + k) & 1;
          if (h == 0) {
            mbar_wait(xReadDone, it & 1);
          } else if (h == 1) {
            mbar_wait(p1Done, it & 1);
          } else if (h == 2) {
            mbar_wait(zEmpty, it & 1);
          } else {
            mbar_wait(w2Empty + s, par ^ 1);
          }
          uint8_t* dst = sW128 + s * 65536;
          mbar_expect(w2Full + s, 65536);
#pragma unroll
          for (int kc = 0; kc < 4; ++kc) tma_load_3d(dst + kc * 16384, &p.tm_w_in, w2Full + s, 64 * kc, 128 * h, 0);
        }
        if (it + 1 < nIter) mbar_wait(w2Empty + 2, it & 1);
      }
    }
    __syncwarp();
    return;
  }

  setmaxnreg_inc<240>();
  const int cw = wg - 1, wiw = warp & 3, m = lane >> 3, r8 = lane & 7;
  const uint32_t sZ_u = smem_u32(sZ), sW_u = smem_u32(sW);
  const int rho0 = 64 * cw + 16 * wiw, bar = 1 + cw;
  const bool elect = wiw == 0 && lane == 0;

  for (int t = 0; t < nIter; ++t) {
    int j0, i0;
    const bool isEdge = decodeTile((int)blockIdx.x + t * (int)gridDim.x, j0, i0);
    const int jw = isEdge ? (j0 + 4 * cw) : (j0 + cw);

    // ---- Phase 1: 16-bit RS-WGMMA outgoing triOutG<0> (8 x m64n32k16, fx in regs -> frees sX before b=0)
    float sa_in = 0.f, sb_in = 0.f;
    {
      uint32_t fz[KS][4];
      mbar_wait(zFull, t & 1);
      oi16_ln_frag_ldg(fz, sZ_u, rho0, p.gi, p.bi, lane, p.eps);

      float ag[16];
      auto issue_ag = [&](int b) {
        const int s = b % 3;
        mbar_wait(p1Full + s, ((s == 2 ? 0 : t) + b / 3) & 1);
        wgmma_fence();
        oi16_chain32(ag, fz, smem_desc(sW_u + (uint32_t)(s * 32768)));
        wgmma_commit();
      };
      if (t > 0) {
        if (elect) tma_wait_read0();
        named_bar_sync(bar, 128);
        if (lane == 0) mbar_arrive(stageDone);
      }

      uint32_t fx[KS][4];
      {
        const uint32_t xb = smem_u32(sX) + (uint32_t)(cw * 32768);
        mbar_wait(xFull, t & 1);
#pragma unroll
        for (int ks = 0; ks < KS; ++ks) {
          const int ch = 16 * ks + 8 * (m >> 1) + r8;
          const uint32_t col = (2 * wiw + (m & 1)) * 16u;
          const uint32_t offset = (EDGE && isEdge) ? ((uint32_t)(ch & 63) * 128u + col) : swz128((uint32_t)(ch & 63), col);
          oi16_ldsm_x4_t(fx[ks], xb + (uint32_t)(ch >> 6) * 8192u + offset);
        }
        fence_proxy_async();
        __syncwarp();
        if (lane == 0) mbar_arrive(xReadDone);
        oi16_ln_regs_ldg(fx, p.go, p.bo, lane, p.eps);
      }

      auto runP1 = [&](int b) {
        float ap[16];
        const int s = b % 3;
        issue_ag(b);
        wgmma_fence();
        oi16_chain32(ap, fx, smem_desc(sW_u + (uint32_t)(s * 32768 + 16384)));
        wgmma_commit();

        uint32_t r[2][4];
        const uint32_t row = (uint32_t)(rho0 + r8 + 8 * (m & 1));
        const uint32_t base = sZ_u + (uint32_t)(b >> 1) * CHUNK_BYTES;
        const uint32_t col0 = (uint32_t)((b & 1) * 64);
#pragma unroll
        for (int h = 0; h < 2; ++h)
          ldsm_x4(r[h], base + swz128(row, col0 + (uint32_t)(32 * h + 16 * (m >> 1))));

        wgmma_wait1();
        fence_regs(ag);
        float act[16];
#pragma unroll
        for (int e = 0; e < 16; ++e) act[e] = fmaf(0.5f, tanhf_(ag[e] * 0.5f), 0.5f);
        fence_regs(act); asm volatile("" ::: "memory");

        wgmma_wait0();
        fence_regs(ap);
        __syncwarp();
        if (lane == 0) {
          mbar_arrive(p1Empty + s);
          if (b == 7) mbar_arrive(p1Done);
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
          for (int j = 0; j < 4; ++j) {
            const int u = 8 * h + 2 * j;
            r[h][j] = pack_bf16(bflo(r[h][j]) + ap[u] * act[u], bfhi(r[h][j]) + ap[u + 1] * act[u + 1]);
          }
          sa_in += (bflo(r[h][0]) + bfhi(r[h][0])) + (bflo(r[h][2]) + bfhi(r[h][2]));
          sb_in += (bflo(r[h][1]) + bfhi(r[h][1])) + (bflo(r[h][3]) + bfhi(r[h][3]));
          stsm_x4(base + swz128(row, col0 + (uint32_t)(32 * h + 16 * (m >> 1))), r[h][0], r[h][1], r[h][2], r[h][3]);
        }
      };
#pragma unroll 1
      for (int b = 0; b < 8; ++b) runP1(b);
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) { fence_regs(fz[ks]); fence_regs(fx[ks]); }
      fence_proxy_async();
      named_bar_sync(bar, 128);
      if (elect) {
        const CUtensorMap* zom = &p.tm_zo;
        if constexpr (EDGE) { if (isEdge) zom = &p.tm_zoe; }
#pragma unroll
        for (int sl = 0; sl < 4; ++sl) tma_store_3d(zom, sZ + sl * 16384 + cw * 8192, 64 * sl, i0, jw);
        tma_commit();
      }
    }

    // ---- Phase 2: 16-bit WIDE128 incoming triIn (8 x m64n128k16 chain128f, unrolled 4x -> 0 C7517)
    {
      uint32_t fa[KS][4];
      oi16_ln_frag_with_sum(fa, sZ_u, rho0, p.gin, p.bin, lane, p.eps, sa_in, sb_in);

      const uint32_t sW128_u = smem_u32(sW128);
      const uint32_t stage_u = smem_u32(sStage) + (uint32_t)(cw * 16384);
      const int g = lane >> 2, rowA = rho0 + g;
      const int chRow = 8 * (m >> 1) + r8, tokGran = 2 * wiw + (m & 1);
      const uint32_t store0 = (EDGE && isEdge) ? (uint32_t)(chRow * 128 + tokGran * 16)
                                               : swz128((uint32_t)chRow, (uint32_t)tokGran * 16);
      const uint32_t store1 = (EDGE && isEdge) ? (store0 + 2048u)
                                               : swz128((uint32_t)(chRow + 16), (uint32_t)tokGran * 16);
      const int jA = isEdge ? (jw + wiw) : jw;
      const int iA = i0 + (isEdge ? g : (rowA & 63)), iB = iA + 8;
      const float mA = (jA < p.n && iA < p.n) ? 1.f : 0.f;
      const float mB = (jA < p.n && iB < p.n) ? 1.f : 0.f;
      const CUtensorMap* abm = &p.tm_ab;
      if constexpr (EDGE) { if (isEdge) abm = &p.tm_abe; }

      auto project = [&](float (&acc)[64], int h) {
        const int s = (h + 1) % 3;
        mbar_wait(w2Full + s, ((s ? t : 0) + h / 3) & 1);
        wgmma_fence();
        chain128f(acc, fa, smem_desc(sW128_u + (uint32_t)(s * 65536)), std::make_integer_sequence<int, KS>{});
        wgmma_commit();
      };

      float ac[64], bc[64];
      project(ac, 0);

      if (elect) tma_wait_read0();
      fence_proxy_async();
      named_bar_sync(bar, 128);
      if (lane == 0) mbar_arrive(zEmpty);

      auto retire = [&](float (&acc)[64], int h) {
        fence_regs(acc);
        __syncwarp();
        if (lane == 0) {
          const int s = (h + 1) % 3;
          mbar_arrive(w2Empty + s);
          if (h == 5) mbar_arrive(zFree);
          if (h == 6) mbar_arrive(xFree);
        }
        const int buf = h & 1;
        const uint32_t offS = (uint32_t)(buf * 8192);
#pragma unroll
        for (int half = 0; half < 2; ++half) {
          const int base = 32 * half;
          uint32_t pk[4][2];
#pragma unroll
          for (int q = 0; q < 4; ++q) {
            const float a0 = __fmul_rn(__fmul_rn(sigm(acc[base + 4 * q + 0]), acc[base + 4 * (q + 4) + 0]), mA);
            const float a1 = __fmul_rn(__fmul_rn(sigm(acc[base + 4 * q + 1]), acc[base + 4 * (q + 4) + 1]), mA);
            const float b0 = __fmul_rn(__fmul_rn(sigm(acc[base + 4 * q + 2]), acc[base + 4 * (q + 4) + 2]), mB);
            const float b1 = __fmul_rn(__fmul_rn(sigm(acc[base + 4 * q + 3]), acc[base + 4 * (q + 4) + 3]), mB);
            pk[q][0] = pack_bf16(a0, a1);
            pk[q][1] = pack_bf16(b0, b1);
          }
          const uint32_t sbuf = stage_u + offS + (uint32_t)(half * 4096);
          stsm_x4_t(sbuf + store0, pk[0][0], pk[0][1], pk[1][0], pk[1][1]);
          stsm_x4_t(sbuf + store1, pk[2][0], pk[2][1], pk[3][0], pk[3][1]);
        }
        fence_proxy_async();
        if (h >= 1 && elect) tma_wait_read0();
        named_bar_sync(bar, 128);
        if (elect) { tma_store_3d(abm, sStage + cw * 16384 + offS, i0, jw, 64 * h); tma_commit(); }
      };

#pragma unroll
      for (int h = 0; h < 8; h += 2) {
        project(bc, h + 1);
        wgmma_wait1();
        retire(ac, h);
        if (h + 2 < 8) {
          project(ac, h + 2);
          wgmma_wait1();
        } else {
          wgmma_wait0();
        }
        retire(bc, h + 1);
      }
#pragma unroll
      for (int ks = 0; ks < KS; ++ks) fence_regs(fa[ks]);
    }
  }
  if (elect) tma_wait_all();
#endif
}

template <class K, class P>
static void launchOI16(K k, const P& p, unsigned grid, cudaStream_t s, bool& ready) {
  lf_tu::setSmemOnce(k, ready, (size_t)OI16_SMEM, "tri90::triOutIn90F16K");
  k<<<grid, NTHR, OI16_SMEM, s>>>(p);
}

using OI16EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*, const cuuint64_t*,
                                  const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave, CUtensorMapSwizzle,
                                  CUtensorMapL2promotion, CUtensorMapFloatOOBfill);
static CUtensorMap oi16Map3(CUtensorMapDataType t, const void* ptr, std::array<uint64_t, 3> dims,
                            std::array<uint64_t, 2> strides, std::array<uint32_t, 3> box,
                            CUtensorMapSwizzle sw, CUtensorMapL2promotion l2 = CU_TENSOR_MAP_L2_PROMOTION_L2_256B) {
  static OI16EncodeFn fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    void* fp = nullptr;
#if CUDART_VERSION >= 12050
    cudaError_t ce = cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fp, 12000, cudaEnableDefault, &q);
#else
    cudaError_t ce = cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &fp, cudaEnableDefault, &q);
#endif
    if (ce != cudaSuccess || !fp || q != cudaDriverEntryPointSuccess) {
      fprintf(stderr, "triOutIn90F16K: cuTensorMapEncodeTiled not found\n"); exit(1);
    }
    fn = (OI16EncodeFn)fp;
  }
  CUtensorMap m;
  const cuuint32_t es[3] = {1, 1, 1};
  CUresult r = fn(&m, t, 3, const_cast<void*>(ptr), dims.data(), strides.data(), box.data(), es,
                  CU_TENSOR_MAP_INTERLEAVE_NONE, sw, l2, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) { fprintf(stderr, "triOutIn90F16K: cuTensorMapEncodeTiled failed (%d)\n", (int)r); exit(1); }
  return m;
}

void tu_triOutIn16Launch(const __nv_bfloat16* prod, float* pair, __nv_bfloat16* ab,
                         const half* wOut, const half* wIn,
                         const float* gi, const float* bi, const float* go, const float* bo,
                         const float* gin, const float* bin,
                         int L, int Lp, int sms, cudaStream_t s) {
  const uint64_t n = (uint64_t)L, np = (uint64_t)Lp;
  // Flat 1D contiguous path when Lp == L and 8 | L (so L*L is a multiple of 64): matches triIn90K/triOutG90K's
  // 1D grid (zero wasted right-edge tiles at e.g. 400/600/800/1200) and uses 100% contiguous pair TMA loads/stores.
  if (Lp == L && (L & 7) == 0) {
    const uint64_t n2 = n * n, nr = n2 / BJ;
    OI16Params p{};
    p.tm_x     = oi16Map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prod, {(uint64_t)BJ, nr, (uint64_t)CZ}, {(uint64_t)BJ * 2, n2 * 2},
                          {64, 1, 64}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.tm_z     = oi16Map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {(uint64_t)CZ, (uint64_t)BJ, nr},
                          {(uint64_t)CZ * 2, (uint64_t)BJ * CZ * 2}, {64, BJ, BI},
                          CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
    p.tm_zo    = oi16Map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {(uint64_t)CZ, (uint64_t)BJ, nr},
                          {(uint64_t)CZ * 2, (uint64_t)BJ * CZ * 2}, {64, BJ, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.tm_w_out = oi16Map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wOut, {(uint64_t)CZ, (uint64_t)2 * CZ, 1},
                          {(uint64_t)CZ * 2, (uint64_t)2 * CZ * CZ * 2}, {64, 32, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.tm_w_in  = oi16Map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wIn, {(uint64_t)CZ, (uint64_t)NAB * 64, 1},
                          {(uint64_t)CZ * 2, (uint64_t)NAB * 64 * CZ * 2}, {64, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.tm_ab    = oi16Map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, ab, {(uint64_t)BJ, nr, (uint64_t)2 * CZ}, {(uint64_t)BJ * 2, n2 * 2},
                          {64, 1, 64}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.gi = gi; p.bi = bi; p.go = go; p.bo = bo; p.gin = gin; p.bin = bin;
    p.n = (int)nr;
    p.tiles_i = 1;
    p.num_tiles = (int)((nr + BI - 1) / BI);
    p.eps = 1e-5f;
    static bool rF = false;
    launchOI16(triOutIn90F16K<OI16Params>, p, (unsigned)std::min(p.num_tiles, sms), s, rF);
    return;
  }
  const uint64_t sFast = n * CZ * 2, sSlow = (uint64_t)CZ * 2;
  auto fillBase = [&](OI16Params& p) {
    p.tm_x     = oi16Map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prod, {np, np, (uint64_t)CZ}, {np * 2, np * np * 2},
                          {64, 1, 64}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.tm_z     = oi16Map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {(uint64_t)CZ, n, n}, {sFast, sSlow},
                          {64, BJ, BI}, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
    p.tm_zo    = oi16Map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {(uint64_t)CZ, n, n}, {sFast, sSlow},
                          {64, BJ, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.tm_w_out = oi16Map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wOut, {(uint64_t)CZ, (uint64_t)2 * CZ, 1},
                          {(uint64_t)CZ * 2, (uint64_t)2 * CZ * CZ * 2}, {64, 32, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.tm_w_in  = oi16Map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, wIn, {(uint64_t)CZ, (uint64_t)NAB * 64, 1},
                          {(uint64_t)CZ * 2, (uint64_t)NAB * 64 * CZ * 2}, {64, 128, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.tm_ab    = oi16Map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, ab, {np, np, (uint64_t)2 * CZ}, {np * 2, np * np * 2},
                          {64, 1, 64}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.gi = gi; p.bi = bi; p.go = go; p.bo = bo; p.gin = gin; p.bin = bin;
    p.n = L;
    p.eps = 1e-5f;
  };
  const int rem = L & 63;
  const int full_tiles = (int)((n + BI - 1) / BI) * (int)((n + BJ - 1) / BJ);
  const int edge_body  = (int)((n + BI - 1) / BI) * (L / BJ);
  const int edge_tiles = edge_body + (L + 7) / 8;
  if (L > 192 && rem > 0 && rem <= 16 && Lp >= (L / BJ) * BJ + 16 &&
      (edge_tiles + sms - 1) / sms < (full_tiles + sms - 1) / sms) {
    OI16EParams p{};
    fillBase(p);
    p.tiles_i = L / BJ;
    p.body_tiles = edge_body;
    p.num_tiles = edge_tiles;
    p.tm_xe  = oi16Map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, prod, {np, np, (uint64_t)CZ}, {np * 2, np * np * 2},
                        {16, 4, 64}, CU_TENSOR_MAP_SWIZZLE_NONE);
    p.tm_ze  = oi16Map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {(uint64_t)CZ, n, n}, {sFast, sSlow},
                        {64, 16, 8}, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_128B);
    p.tm_zoe = oi16Map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, {(uint64_t)CZ, n, n}, {sFast, sSlow},
                        {64, 16, 4}, CU_TENSOR_MAP_SWIZZLE_128B);
    p.tm_abe = oi16Map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, ab, {np, np, (uint64_t)2 * CZ}, {np * 2, np * np * 2},
                        {16, 4, 64}, CU_TENSOR_MAP_SWIZZLE_NONE);
    static bool rE = false;
    launchOI16(triOutIn90F16K<OI16EParams>, p, (unsigned)std::min(p.num_tiles, sms), s, rE);
    return;
  }
  OI16Params p{};
  fillBase(p);
  p.tiles_i = (int)((n + BJ - 1) / BJ);
  p.num_tiles = full_tiles;
  static bool rB = false;
  launchOI16(triOutIn90F16K<OI16Params>, p, (unsigned)std::min(p.num_tiles, sms), s, rB);
}
#endif
}  // namespace tri90

// trans90.cuh - the pair transition on Hopper (sm_90a), AF3's form at 128 channels for a bf16 pair:
//   x += W2 (silu(LN(x) W1a) * (LN(x) W1b)), hidden 512
// in one kernel, in place of fusedTransitionK (fusedtransition.cuh): persistent blocks of three warpgroups - one streaming the weight
// slices by TMA through a ring, two of 64 rows each. A 128-row tile is LayerNormed into a shared f16 tile (the K-major A operand; the
// raw rows kept beside it for the residual); per 64-wide slice of the hidden layer the two up-projections are wgmma products with
// both operands in shared memory, silu * gate is formed in registers - which ARE the next product's A fragments - and the down
// projection accumulates over the slices in registers (m64n128k16): the [rows, 512] hidden activation never leaves the multiprocessor.
// The form is ESMFold2's transIn90K (ef2/src/pair90.cuh, 256 channels and 1,024 hidden) at this model's widths.
// On a GH200 against fusedTransitionK (test_trans90, ms a call): 261^2 rows 0.075 / 0.108, 512^2 0.211 / 0.361, 1,024^2 0.780 / 1.370,
// the update's relRMS from a float64 reference the same 2.1e-2 (the bf16 pair's rounding). The staged rows' 16-byte pieces are swizzled
// by the row: laid 256 B apart unswizzled, a quad's eight rows shared a bank and the residual cost 0.025 ms of the 512^2 call.
#pragma once
#include "tr90_ptx.cuh"

namespace tr90 {
constexpr int C = 128, I = 512, BM = 128, BH = 64, NHC = I / BH, KS = C / 16;
constexpr int SLOT = 16384, NSLOT = 5, NTHR = 384;
constexpr int X_B = BM * C * 2;                               // the f16 tile, two slabs of [128 rows][64 channels]: 32 KB; the raw tile the same
constexpr int SMEM_SINGLE = 2 * X_B + NSLOT * SLOT + 2 * C * 4 + 2 * NSLOT * 8 + 1024;
constexpr int RESIDUAL_STAGES = 3;
constexpr int SMEM = SMEM_SINGLE + (RESIDUAL_STAGES - 1) * X_B + RESIDUAL_STAGES * 2 * 8;
constexpr int SMEM_F32 = X_B + BM * C * 4 + NSLOT * SLOT + 2 * C * 4 + 2 * NSLOT * 8 + 1024;
static_assert(SMEM <= 232448 && SMEM_F32 <= 232448, "trans90 shared memory");

constexpr int C64 = 64, I64 = 256, NHC64 = I64 / BH, NTHR64 = 256;
// sX (NW*8 KB) + 2x sR (NW*32 KB, double-buffered for overlapped TMA store) + resident W1a/W1b/W2 (96 KB) + LN params
template <int NW> constexpr int SMEM64_T = (NW * 64) * C64 * 2 + 2 * (NW * 64) * C64 * 4 + 3 * (NHC64 * 8192) + 2 * C64 * 4 + 64 + 1024;
static_assert(SMEM64_T<2> <= 232448 && SMEM64_T<3> <= 232448, "trans64_90 shared memory");

struct Params {
  CUtensorMap m1;            // W1 K-major f16 [2I (n)][C (k)]: dims {C, 2I, 1}, box {64, 64, 1}, 128B swizzle - or (W8) e4m3
                             // [I / 64 slices][64 a rows, 64 b rows][C (k)]: dims {C, 2I, 1}, box {128, 128, 1}
  CUtensorMap mx;            // the pair bf16 [rows][C]: box {64, 64, 1}; or f32 [rows][C]: box {32, 64, 1}, 128B swizzle
  CUtensorMap m2;            // W2 K-major f16 [C (n)][I (k)]: dims {I, C, 1}, box {64, 128, 1} (or {64, 64, 1} for C64), 128B swizzle
  __nv_bfloat16* x; float* xf; const float* gamma; const float* beta;
  long long rows; int tiles; float eps;
  float inv;                 // W8: 1 / (16 x W1's scale)
  const float* b1; const float* b2;   // (MODE 2: the two biases)
  bool pk = false;           // (opus: silu(a) b in packed f16x2 - AF3_TR_PK, default on)
};

#if LF_TR90
// a 128-deep chain: A this warpgroup's rows of the tile (slabs 16 KB apart), B a [64 n][128 k] slice (chunks 8 KB apart)
template <int... Is>
TR90_DEVI void chain_(float (&acc)[32], uint32_t alo, uint32_t ahi, uint32_t blo, uint32_t bhi, std::integer_sequence<int, Is...>) {
  ([&] {
    if constexpr (Is == 0) mmaSS0<0, 0>(acc, alo, ahi, blo, bhi);
    else mmaSS<(Is >> 2) * 16384 + (Is & 3) * 32, (Is >> 2) * 8192 + (Is & 3) * 32>(acc, alo, ahi, blo, bhi);
  }(), ...);
}
TR90_DEVI void chain(float (&acc)[32], uint64_t da, uint64_t db) {
  chain_(acc, (uint32_t)da, (uint32_t)(da >> 32), (uint32_t)db, (uint32_t)(db >> 32), std::make_integer_sequence<int, KS>{});
}
#endif

// W8: the up-projections on e4m3 operands - the LayerNorm'd rows at x16 (a 128-byte row: one slab), W1 at a power-of-two scale, a
// slice's 64 a rows and 64 b rows one m64n128k32 product - at twice the tensor cores' rate; the down projection stays f16. The
// approximation the FP8 cards' transition makes (fp8kern.cuh's pairTransition8K)
// MODE 2: AlphaFold 2's transition - ONE up-projection of I columns, a bias and a ReLU where the others have a's SiLU times b, and
// a bias on the way out (p.b1 [I], p.b2 [C], read where they lie)
template <int MODE, bool F32 = false>
__global__ void __launch_bounds__(NTHR, 1) trans90K(const __grid_constant__ Params p) {
#if LF_TR90
  constexpr bool W8 = MODE == 1, RELU = MODE == 2;
  constexpr int R_B = F32 ? BM * C * 4 : X_B;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  uint8_t* sX = smem;                 // [2 slabs][128 rows][128 B] f16, swizzled rows
  uint8_t* sRaw = smem + X_B;         // [2 (bf16) or 4 (f32) slabs][128 rows][128 B], swizzled: raw rows, then x + update
  constexpr int NR = (MODE == 0 && !F32) ? RESIDUAL_STAGES : 1;
  uint8_t* sW = sRaw + NR * R_B;
  float* sG = reinterpret_cast<float*>(sW + NSLOT * SLOT);
  float* sB = sG + C;
  uint64_t* wFull = reinterpret_cast<uint64_t*>(sB + C);
  uint64_t* wEmpty = wFull + NSLOT;
  uint64_t* rFull = wEmpty + NSLOT;
  const int tid = threadIdx.x, wg = tid >> 7, lane = tid & 31;
  const int nIter = (p.tiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
  for (int i = tid; i < C; i += NTHR) { sG[i] = p.gamma[i]; sB[i] = p.beta[i]; }
  if (tid == 0) {
    if constexpr (NR > 1) { for (int s = 0; s < NR * 2; ++s) barInit(rFull + s, 1); }
    for (int s = 0; s < NSLOT; ++s) { barInit(wFull + s, 1); barInit(wEmpty + s, 8); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  if (wg == 0) {                      // ---- the weights: W1a_j, W1b_j, W2_j for every slice of every tile
    asm volatile("setmaxnreg.dec.sync.aligned.u32 24;\n" ::: "memory");
    if (tid == 0) {
      constexpr int PER = (W8 || RELU) ? 2 : 3;
      const uint32_t total = (uint32_t)nIter * NHC * PER;
      for (uint32_t w = 0; w < total; ++w) {
        const int s = w % NSLOT; const uint32_t u = w / NSLOT;
        if (u > 0) barWait(wEmpty + s, (u - 1) & 1);
        barExpect(wFull + s, SLOT);
        const int j = (w / PER) % NHC, h = w % PER;
        const uint32_t dst = su(sW) + s * SLOT;
        if constexpr (W8) {
          if (h == 0) tma3(dst, &p.m1, wFull + s, 0, 128 * j);
          else tma3(dst, &p.m2, wFull + s, BH * j, 0);
        } else if constexpr (RELU) {
          if (h == 0) { tma3(dst, &p.m1, wFull + s, 0, BH * j); tma3(dst + 8192, &p.m1, wFull + s, 64, BH * j); }
          else tma3(dst, &p.m2, wFull + s, BH * j, 0);
        } else {
          if (h < 2) { tma3(dst, &p.m1, wFull + s, 0, h * I + BH * j); tma3(dst + 8192, &p.m1, wFull + s, 64, h * I + BH * j); }
          else tma3(dst, &p.m2, wFull + s, BH * j, 0);
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
  const int cw = wg - 1, wiw = (tid >> 5) & 3, g = lane >> 2, q = lane & 3;
  const uint32_t sXu = su(sX), sWu = su(sW);
  const uint64_t dxa = desc(sXu + (uint32_t)(cw * 8192));
  const int l16 = lane & 15, half_ = lane >> 4;
  float gm[8], bt[8];
#pragma unroll
  for (int e = 0; e < 8; ++e) { gm[e] = sG[8 * l16 + e]; bt[e] = sB[8 * l16 + e]; }
  const bool issuer = wiw == 0 && lane == 0;
  // Each consumer owns 64 independent rows across a 3-slot TMA ring (retiring store, current, next input; H100A eedaa2c)
  auto loadRows = [&](int it) {
    const int slot = it % NR;
    const int row = ((int)blockIdx.x + it * (int)gridDim.x) * BM + cw * 64;
    const uint32_t addr = su(sRaw) + slot * X_B + cw * 8192;
    uint64_t* ready = rFull + slot * 2 + cw;
    barExpect(ready, 16384);
    tma3(addr, &p.mx, ready, 0, row);
    tma3(addr + 16384, &p.mx, ready, 64, row);
  };
  if constexpr (NR > 1) { if (issuer && nIter) loadRows(0); }
  uint32_t w = 0;
  for (int t = 0; t < nIter; ++t) {
    float out[64], a[32], b[32];
#pragma unroll
    for (int e = 0; e < 64; ++e) out[e] = 0.f;           // (defined before tile wait: ptxas C7515 20 -> 3 DEPBAR)
    fenceF(out);
    const long long row0 = ((long long)blockIdx.x + (long long)t * gridDim.x) * BM;
    uint8_t* sR = sRaw + (t % NR) * R_B;
    if constexpr (NR > 1) {
      if (issuer && t + 1 < nIter) {
        if (t) asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
        loadRows(t + 1);
      }
      barWait(rFull + (t % NR) * 2 + cw, (t / NR) & 1);
    } else if (cw == 0 && issuer) {
      const long long nrow0 = row0 + (long long)gridDim.x * BM;
      if (nrow0 < p.rows) {
        const long long rows = (p.rows - nrow0) < BM ? (p.rows - nrow0) : BM;
        if constexpr (F32) {
          asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" :: "l"(p.xf + nrow0 * C), "r"((uint32_t)(rows * C * 4)) : "memory");
        } else {
          asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" :: "l"(p.x + nrow0 * C), "r"((uint32_t)(rows * C * 2)) : "memory");
        }
      }
    }
    // ---- LayerNorm of this warp's 16 rows, two a pass (a half-warp a row, 8 channels a lane), every row's load in flight at once
    if constexpr (F32) {
#pragma unroll
      for (int blk = 0; blk < 2; ++blk) {
        float4 r0[4], r1[4];
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          const long long row = row0 + 64 * cw + 16 * wiw + 2 * (blk * 4 + u) + half_;
          if (row < p.rows) {
            r0[u] = *reinterpret_cast<const float4*>(p.xf + row * C + 8 * l16);
            r1[u] = *reinterpret_cast<const float4*>(p.xf + row * C + 8 * l16 + 4);
          } else {
            r0[u] = make_float4(0.f, 0.f, 0.f, 0.f);
            r1[u] = make_float4(0.f, 0.f, 0.f, 0.f);
          }
        }
#pragma unroll
        for (int u = 0; u < 4; ++u) {
          const float v[8] = {r0[u].x, r0[u].y, r0[u].z, r0[u].w, r1[u].x, r1[u].y, r1[u].z, r1[u].w};
          float s = 0.f;
#pragma unroll
          for (int e = 0; e < 8; ++e) { s += v[e]; }
#pragma unroll
          for (int o = 8; o; o >>= 1) { s += __shfl_xor_sync(0xffffffffu, s, o); }
          const float mean = s * (1.f / C);
          float ss = 0.f;
#pragma unroll
          for (int e = 0; e < 8; ++e) { const float d = v[e] - mean; ss = fmaf(d, d, ss); }
#pragma unroll
          for (int o = 8; o; o >>= 1) { ss += __shfl_xor_sync(0xffffffffu, ss, o); }
          const float r = rsqrtf(ss * (1.f / C) + p.eps);
          const uint32_t trow = 64 * cw + 16 * wiw + 2 * (blk * 4 + u) + half_;
          uint4 h;
          h.x = packH(fmaf((v[0] - mean) * r, gm[0], bt[0]), fmaf((v[1] - mean) * r, gm[1], bt[1]));
          h.y = packH(fmaf((v[2] - mean) * r, gm[2], bt[2]), fmaf((v[3] - mean) * r, gm[3], bt[3]));
          h.z = packH(fmaf((v[4] - mean) * r, gm[4], bt[4]), fmaf((v[5] - mean) * r, gm[5], bt[5]));
          h.w = packH(fmaf((v[6] - mean) * r, gm[6], bt[6]), fmaf((v[7] - mean) * r, gm[7], bt[7]));
          *reinterpret_cast<uint4*>(sX + (l16 >> 3) * 16384u + swz(trow, (uint32_t)((l16 & 7) * 16))) = h;
          const uint32_t sl = (uint32_t)(l16 >> 2), cb = (uint32_t)((l16 & 3) * 32);
          *reinterpret_cast<float4*>(sR + sl * 16384u + swz(trow, cb)) = r0[u];
          *reinterpret_cast<float4*>(sR + sl * 16384u + swz(trow, cb + 16u)) = r1[u];
        }
      }
    } else {
      uint4 raw[8];
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const long long row = row0 + 64 * cw + 16 * wiw + 2 * u + half_;
        if constexpr (NR > 1) {
          raw[u] = *reinterpret_cast<const uint4*>(sR + (l16 >> 3) * 16384 + swz(64 * cw + 16 * wiw + 2 * u + half_, (uint32_t)((l16 & 7) * 16)));
        } else {
          raw[u] = row < p.rows ? *reinterpret_cast<const uint4*>(p.x + row * C + 8 * l16) : make_uint4(0u, 0u, 0u, 0u);
        }
      }
#pragma unroll
      for (int u = 0; u < 8; ++u) {
        const uint4 x = raw[u];
        float v[8] = {bflo(x.x), bfhi(x.x), bflo(x.y), bfhi(x.y), bflo(x.z), bfhi(x.z), bflo(x.w), bfhi(x.w)};
        float s = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) { s += v[e]; }
#pragma unroll
        for (int o = 8; o; o >>= 1) { s += __shfl_xor_sync(0xffffffffu, s, o); }
        const float mean = s * (1.f / C);
        float ss = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) { const float d = v[e] - mean; ss = fmaf(d, d, ss); }
#pragma unroll
        for (int o = 8; o; o >>= 1) { ss += __shfl_xor_sync(0xffffffffu, ss, o); }
        const float r = rsqrtf(ss * (1.f / C) + p.eps);
        const uint32_t trow = 64 * cw + 16 * wiw + 2 * u + half_;      // channels 8 l16 .. +7: slab l16 / 8, 16-byte piece l16 % 8
        if constexpr (W8) {              // (e4m3 at x16: this lane's 8 channels are 8 bytes of the row's 128)
          const float r16 = 16.f * r;
          auto e2 = [](float x, float y) { const __nv_fp8x2_e4m3 e(make_float2(x, y)); return (uint32_t)(*reinterpret_cast<const uint16_t*>(&e)); };
          uint2 h8;
          h8.x = e2(fmaf((v[0] - mean) * r16, gm[0], 16.f * bt[0]), fmaf((v[1] - mean) * r16, gm[1], 16.f * bt[1])) |
                 (e2(fmaf((v[2] - mean) * r16, gm[2], 16.f * bt[2]), fmaf((v[3] - mean) * r16, gm[3], 16.f * bt[3])) << 16);
          h8.y = e2(fmaf((v[4] - mean) * r16, gm[4], 16.f * bt[4]), fmaf((v[5] - mean) * r16, gm[5], 16.f * bt[5])) |
                 (e2(fmaf((v[6] - mean) * r16, gm[6], 16.f * bt[6]), fmaf((v[7] - mean) * r16, gm[7], 16.f * bt[7])) << 16);
          *reinterpret_cast<uint2*>(sX + swz(trow, (uint32_t)((l16 >> 1) * 16)) + (l16 & 1) * 8) = h8;
        } else {
          uint4 h;
          h.x = packH(fmaf((v[0] - mean) * r, gm[0], bt[0]), fmaf((v[1] - mean) * r, gm[1], bt[1]));
          h.y = packH(fmaf((v[2] - mean) * r, gm[2], bt[2]), fmaf((v[3] - mean) * r, gm[3], bt[3]));
          h.z = packH(fmaf((v[4] - mean) * r, gm[4], bt[4]), fmaf((v[5] - mean) * r, gm[5], bt[5]));
          h.w = packH(fmaf((v[6] - mean) * r, gm[6], bt[6]), fmaf((v[7] - mean) * r, gm[7], bt[7]));
          *reinterpret_cast<uint4*>(sX + (l16 >> 3) * 16384 + swz(trow, (uint32_t)((l16 & 7) * 16))) = h;
        }
        if constexpr (NR == 1) {
          *reinterpret_cast<uint4*>(sR + (l16 >> 3) * 16384 + swz(trow, (uint32_t)((l16 & 7) * 16))) = x;
        }
      }
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");   // the tile's writes before the wgmma's reads of them
    barSync(1 + cw);
    if constexpr (W8) {
#pragma unroll 1
      for (int j = 0; j < NHC; ++j, w += 2) {
        const int s1 = w % NSLOT, s2 = (w + 1) % NSLOT;
        float ab[64];
#pragma unroll
        for (int e = 0; e < 64; ++e) ab[e] = 0.f;
        fenceF(ab);
        barWait(wFull + s1, (w / NSLOT) & 1);
        wgFence();
        {
          const uint64_t d1 = desc(sWu + s1 * SLOT);
          const uint32_t alo = (uint32_t)dxa, ahi = (uint32_t)(dxa >> 32), blo = (uint32_t)d1, bhi = (uint32_t)(d1 >> 32);
          mmaSS8<0>(ab, alo, ahi, blo, bhi); mmaSS8<32>(ab, alo, ahi, blo, bhi); mmaSS8<64>(ab, alo, ahi, blo, bhi); mmaSS8<96>(ab, alo, ahi, blo, bhi);
        }
        wgCommit();
        wgWait0();                                          // the slice's a and b retired (and the previous slice's down projection)
        fenceF(ab);
        __syncwarp();
        if (lane == 0) { barArrive(wEmpty + s1); if (j > 0) barArrive(wEmpty + (w - 1) % NSLOT); }
        // silu * gate as the m64k64 A fragment (columns 8 nb + 2 q of the product are a's, those + 64 b's)
        uint32_t hf[4][4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const int c0 = 2 * s, c1 = 2 * s + 1;
          auto hv = [&](int c, int e) { return silu(ab[4 * c + e] * p.inv) * (ab[4 * (c + 8) + e] * p.inv); };
          hf[s][0] = packH(hv(c0, 0), hv(c0, 1)); hf[s][1] = packH(hv(c0, 2), hv(c0, 3));
          hf[s][2] = packH(hv(c1, 0), hv(c1, 1)); hf[s][3] = packH(hv(c1, 2), hv(c1, 3));
        }
        barWait(wFull + s2, ((w + 1) / NSLOT) & 1);
        wgFence();
        {
          const uint64_t d3 = desc(sWu + s2 * SLOT);
          const uint32_t lo = (uint32_t)d3, hi = (uint32_t)(d3 >> 32);
          mmaRS<0>(out, hf[0], lo, hi); mmaRS<32>(out, hf[1], lo, hi); mmaRS<64>(out, hf[2], lo, hi); mmaRS<96>(out, hf[3], lo, hi);
        }
        wgCommit();
#pragma unroll
        for (int s = 0; s < 4; ++s) fenceR4(hf[s]);
      }
    } else if constexpr (RELU) {
#pragma unroll 1
      for (int j = 0; j < NHC; ++j, w += 2) {
        const int s1 = w % NSLOT, s2 = (w + 1) % NSLOT;
        barWait(wFull + s1, (w / NSLOT) & 1);
        wgFence();
        chain(a, dxa, desc(sWu + s1 * SLOT));
        wgCommit();
        wgWait0();                                          // the slice's hidden rows retired (and the previous slice's down projection)
        fenceF(a);
        __syncwarp();
        if (lane == 0) { barArrive(wEmpty + s1); if (j > 0) barArrive(wEmpty + (w - 1) % NSLOT); }
        // relu(a + b1) as the m64k64 A fragment (element 4 c + e: row g or g + 8, hidden column 8 c + 2 q + (e & 1) of the slice)
        uint32_t hf[4][4];
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const int c0 = 2 * s, c1 = 2 * s + 1;
          const float2 u0 = __ldg(reinterpret_cast<const float2*>(p.b1 + BH * j + 8 * c0 + 2 * q)), u1 = __ldg(reinterpret_cast<const float2*>(p.b1 + BH * j + 8 * c1 + 2 * q));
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
          mmaRS<0>(out, hf[0], lo, hi); mmaRS<32>(out, hf[1], lo, hi); mmaRS<64>(out, hf[2], lo, hi); mmaRS<96>(out, hf[3], lo, hi);
        }
        wgCommit();
#pragma unroll
        for (int s = 0; s < 4; ++s) fenceR4(hf[s]);
      }
    } else {
#pragma unroll 1
    for (int j = 0; j < NHC; ++j, w += 3) {
      const int s1 = w % NSLOT, s2 = (w + 1) % NSLOT, s3 = (w + 2) % NSLOT;
      barWait(wFull + s1, (w / NSLOT) & 1);
      wgFence();
      chain(a, dxa, desc(sWu + s1 * SLOT));
      wgCommit();                                         // (a's chain its own group: silu(a) runs under b's)
      barWait(wFull + s2, ((w + 1) / NSLOT) & 1);
      wgFence();
      chain(b, dxa, desc(sWu + s2 * SLOT));
      wgCommit();
      wgWait1();                                          // a retired (and the previous slice's down projection before it)
      fenceF(a);
      __syncwarp();
      if (lane == 0) { barArrive(wEmpty + s1); if (j > 0) barArrive(wEmpty + (w - 1) % NSLOT); }
      // (opus: p.pk - silu(a) as h + h tanh(h), h = a / 2, and its product with b in f16x2: two elements an instruction; the
      // fragment is f16 either way)
      float sl[32];
      uint32_t sh[16];
      if (p.pk) {
#pragma unroll
        for (int e = 0; e < 16; ++e) {
          uint32_t h = packH(0.5f * a[2 * e], 0.5f * a[2 * e + 1]), t;
          asm("tanh.approx.f16x2 %0, %1;\n" : "=r"(t) : "r"(h));
          asm("fma.rn.f16x2 %0, %1, %2, %1;\n" : "=r"(sh[e]) : "r"(h), "r"(t));
        }
      } else {
#pragma unroll
        for (int e = 0; e < 32; ++e) sl[e] = silu(a[e]);
      }
      wgWait0();
      fenceF(b);
      __syncwarp();
      if (lane == 0) barArrive(wEmpty + s2);
      // silu * gate as the m64k64 A fragment: k-step s holds hidden columns 16 s .. 16 s + 15 of the slice
      uint32_t hf[4][4];
      if (p.pk) {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
#pragma unroll
          for (int r = 0; r < 4; ++r) {
            const int e2 = 2 * (2 * s + (r >> 1)) + (r & 1);           // (element pair e2 = elements 2 e2, 2 e2 + 1)
            asm("mul.rn.f16x2 %0, %1, %2;\n" : "=r"(hf[s][r]) : "r"(sh[e2]), "r"(packH(b[2 * e2], b[2 * e2 + 1])));
          }
        }
      } else {
#pragma unroll
        for (int s = 0; s < 4; ++s) {
          const int c0 = 2 * s, c1 = 2 * s + 1;
          hf[s][0] = packH(sl[4 * c0 + 0] * b[4 * c0 + 0], sl[4 * c0 + 1] * b[4 * c0 + 1]);
          hf[s][1] = packH(sl[4 * c0 + 2] * b[4 * c0 + 2], sl[4 * c0 + 3] * b[4 * c0 + 3]);
          hf[s][2] = packH(sl[4 * c1 + 0] * b[4 * c1 + 0], sl[4 * c1 + 1] * b[4 * c1 + 1]);
          hf[s][3] = packH(sl[4 * c1 + 2] * b[4 * c1 + 2], sl[4 * c1 + 3] * b[4 * c1 + 3]);
        }
      }
      barWait(wFull + s3, ((w + 2) / NSLOT) & 1);
      wgFence();
      {
        const uint64_t d3 = desc(sWu + s3 * SLOT);
        const uint32_t lo = (uint32_t)d3, hi = (uint32_t)(d3 >> 32);
        mmaRS<0>(out, hf[0], lo, hi); mmaRS<32>(out, hf[1], lo, hi); mmaRS<64>(out, hf[2], lo, hi); mmaRS<96>(out, hf[3], lo, hi);
      }
      wgCommit();
#pragma unroll
      for (int s = 0; s < 4; ++s) fenceR4(hf[s]);
    }
    }
    wgWait0();
    fenceF(out);
    __syncwarp();
    if (lane == 0) barArrive(wEmpty + (w - 1) % NSLOT);
    // ---- the residual into the raw rows in shared memory (this thread rows g and g + 8, columns 8 nb + 2 q and one more; the rows'
    //      16-byte pieces swizzled as TMA's 128B mode has them, so the 4-byte updates spread over every bank), then this
    //      warpgroup's 64 finished rows stored by TMA, a 64-channel half a store
#pragma unroll
    for (int nb = 0; nb < 16; ++nb) {
      const uint32_t trow = 64 * cw + 16 * wiw + g;
      float2 b2 = make_float2(0.f, 0.f);
      if constexpr (RELU) { b2 = __ldg(reinterpret_cast<const float2*>(p.b2 + 8 * nb + 2 * q)); }
      if constexpr (F32) {
        float2* r0 = reinterpret_cast<float2*>(sR + (nb >> 2) * 16384u + swz(trow, (uint32_t)((nb & 3) * 32 + 8 * q)));
        float2* r1 = r0 + 8 * 128 / 8;
        const float2 x0 = *r0, x1 = *r1;
        *r0 = make_float2(x0.x + (out[4 * nb] + b2.x), x0.y + (out[4 * nb + 1] + b2.y));
        *r1 = make_float2(x1.x + (out[4 * nb + 2] + b2.x), x1.y + (out[4 * nb + 3] + b2.y));
      } else {
        uint32_t* r0 = reinterpret_cast<uint32_t*>(sR + (nb >> 3) * 16384 + swz(trow, (uint32_t)((nb & 7) * 16)) + 4 * q);
        uint32_t* r1 = r0 + 8 * 128 / 4;
        const uint32_t x0 = *r0, x1 = *r1;
        *r0 = packB(bflo(x0) + (out[4 * nb] + b2.x), bfhi(x0) + (out[4 * nb + 1] + b2.y));
        *r1 = packB(bflo(x1) + (out[4 * nb + 2] + b2.x), bfhi(x1) + (out[4 * nb + 3] + b2.y));
      }
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + cw);
    if (wiw == 0 && lane == 0) {
      if constexpr (F32) {
#pragma unroll
        for (int sl = 0; sl < 4; ++sl) {
          asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                       :: "l"(&p.mx), "r"(su(sR) + (uint32_t)(sl * 16384 + cw * 8192)), "r"(32 * sl), "r"((int)(row0 + 64 * cw)), "r"(0) : "memory");
        }
      } else {
#pragma unroll
        for (int sl = 0; sl < 2; ++sl) {
          asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                       :: "l"(&p.mx), "r"(su(sR) + (uint32_t)(sl * 16384 + cw * 8192)), "r"(64 * sl), "r"((int)(row0 + 64 * cw)), "r"(0) : "memory");
        }
      }
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      if constexpr (NR == 1) { asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory"); }     // (read before the next tile's rows are laid over them)
    }
    if constexpr (NR == 1) { barSync(1 + cw); }
  }
  if (wiw == 0 && lane == 0) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
#endif
}

// C = 64, I = 256 f32 rows (AF3/Boltz-2/Chai-1 MSA transition): all 96 KB of weights (W1a 32 KB + W1b 32 KB + W2 32 KB)
// fit resident in shared memory, loaded once by TMA before the persistent loop; NW compute warpgroups (2 or 3),
// double-buffered sR overlaps each tile's TMA store with the next tile's LayerNorm and wgmma.
template <int NW = 2>
__global__ void __launch_bounds__(NW * 128, 1) trans64_90K(const __grid_constant__ Params p) {
#if LF_TR90
  constexpr int BM64 = NW * 64;
  constexpr uint32_t SLAB_B = (uint32_t)(NW * 8192);
  constexpr uint32_t BUF_B = 2u * SLAB_B;
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  uint8_t* sX = smem;                       // [BM64 rows][64 f16 = 128 B] = NW*8 KB, 128B swizzle
  uint8_t* sR = sX + SLAB_B;                // [2 bufs][2 slabs][BM64 rows][32 f32 = 128 B] = NW*32 KB
  uint8_t* sW1a = sR + 2u * BUF_B;          // [4 slices][64 n][64 k] f16 = 32 KB
  uint8_t* sW1b = sW1a + 32768;             // 32 KB
  uint8_t* sW2  = sW1b + 32768;             // 32 KB
  float* sG = reinterpret_cast<float*>(sW2 + 32768);
  float* sB = sG + C64;
  uint64_t* wBar = reinterpret_cast<uint64_t*>(sB + C64);
  const int tid = threadIdx.x, cw = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  const int g = lane >> 2, q = lane & 3, l8 = lane & 7, r4 = lane >> 3;
  const int nIter = (p.tiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
  if (tid < C64) { sG[tid] = p.gamma[tid]; sB[tid] = p.beta[tid]; }
  if (tid == 0) {
    barInit(wBar, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wBar, 98304u);
#pragma unroll
    for (int j = 0; j < NHC64; ++j) {
      tma3(su(sW1a) + (uint32_t)(j * 8192), &p.m1, wBar, 0, BH * j);
      tma3(su(sW1b) + (uint32_t)(j * 8192), &p.m1, wBar, 0, I64 + BH * j);
      tma3(su(sW2)  + (uint32_t)(j * 8192), &p.m2, wBar, BH * j, 0);
    }
  }
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();
  const uint64_t dxa = desc(su(sX) + (uint32_t)(cw * 8192));
  const uint32_t sW1au = su(sW1a), sW1bu = su(sW1b), sW2u = su(sW2);
  barWait(wBar, 0);
  __syncthreads();
  for (int t = 0; t < nIter; ++t) {
    const long long row0 = ((long long)blockIdx.x + (long long)t * gridDim.x) * BM64;
    uint8_t* sRc = sR + (t & 1) * BUF_B;
    if (cw == 0 && wiw == 0 && lane == 0) {
      const long long nrow0 = row0 + (long long)gridDim.x * BM64;
      if (nrow0 < p.rows) {
        const long long rows = (p.rows - nrow0) < BM64 ? (p.rows - nrow0) : BM64;
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;\n" :: "l"(p.xf + nrow0 * C64), "r"((uint32_t)(rows * C64 * 4)) : "memory");
      }
    }
    // LayerNorm of this warp's 16 rows (4 passes x 4 rows/pass, 8 lanes/row, 8 floats/lane)
    {
      float4 r0[4], r1[4];
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const long long row = row0 + 64 * cw + 16 * wiw + 4 * u + r4;
        if (row < p.rows) {
          r0[u] = *reinterpret_cast<const float4*>(p.xf + row * C64 + 8 * l8);
          r1[u] = *reinterpret_cast<const float4*>(p.xf + row * C64 + 8 * l8 + 4);
        } else {
          r0[u] = make_float4(0.f, 0.f, 0.f, 0.f);
          r1[u] = make_float4(0.f, 0.f, 0.f, 0.f);
        }
      }
      const float4 gm0 = *reinterpret_cast<const float4*>(sG + 8 * l8);
      const float4 gm1 = *reinterpret_cast<const float4*>(sG + 8 * l8 + 4);
      const float4 bt0 = *reinterpret_cast<const float4*>(sB + 8 * l8);
      const float4 bt1 = *reinterpret_cast<const float4*>(sB + 8 * l8 + 4);
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const float v[8] = {r0[u].x, r0[u].y, r0[u].z, r0[u].w, r1[u].x, r1[u].y, r1[u].z, r1[u].w};
        float s = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) { s += v[e]; }
#pragma unroll
        for (int o = 4; o; o >>= 1) { s += __shfl_xor_sync(0xffffffffu, s, o); }
        const float mean = s * (1.f / C64);
        float ss = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) { const float d = v[e] - mean; ss = fmaf(d, d, ss); }
#pragma unroll
        for (int o = 4; o; o >>= 1) { ss += __shfl_xor_sync(0xffffffffu, ss, o); }
        const float r = rsqrtf(ss * (1.f / C64) + p.eps);
        const uint32_t trow = 64 * cw + 16 * wiw + 4 * u + r4;
        uint4 h;
        h.x = packH(fmaf((v[0] - mean) * r, gm0.x, bt0.x), fmaf((v[1] - mean) * r, gm0.y, bt0.y));
        h.y = packH(fmaf((v[2] - mean) * r, gm0.z, bt0.z), fmaf((v[3] - mean) * r, gm0.w, bt0.w));
        h.z = packH(fmaf((v[4] - mean) * r, gm1.x, bt1.x), fmaf((v[5] - mean) * r, gm1.y, bt1.y));
        h.w = packH(fmaf((v[6] - mean) * r, gm1.z, bt1.z), fmaf((v[7] - mean) * r, gm1.w, bt1.w));
        *reinterpret_cast<uint4*>(sX + swz(trow, (uint32_t)(l8 * 16))) = h;
        const uint32_t sl = (uint32_t)(l8 >> 2), cb = (uint32_t)((l8 & 3) * 32);
        *reinterpret_cast<float4*>(sRc + sl * SLAB_B + swz(trow, cb)) = r0[u];
        *reinterpret_cast<float4*>(sRc + sl * SLAB_B + swz(trow, cb + 16u)) = r1[u];
      }
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + cw);
    float out[32], a[32], b[32];
#pragma unroll
    for (int e = 0; e < 32; ++e) { out[e] = 0.f; }
    fenceF(out);
#pragma unroll 1
    for (int j = 0; j < NHC64; ++j) {
      wgFence();
      chain4(a, dxa, desc(sW1au + (uint32_t)(j * 8192)));
      wgCommit();
      wgFence();
      chain4(b, dxa, desc(sW1bu + (uint32_t)(j * 8192)));
      wgCommit();
      wgWait1();
      fenceF(a);
#pragma unroll
      for (int e = 0; e < 32; ++e) { a[e] = silu(a[e]); }
      wgWait0();
      fenceF(b);
      uint32_t hf[4][4];
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const int c0 = 2 * s, c1 = 2 * s + 1;
        hf[s][0] = packH(a[4 * c0 + 0] * b[4 * c0 + 0], a[4 * c0 + 1] * b[4 * c0 + 1]);
        hf[s][1] = packH(a[4 * c0 + 2] * b[4 * c0 + 2], a[4 * c0 + 3] * b[4 * c0 + 3]);
        hf[s][2] = packH(a[4 * c1 + 0] * b[4 * c1 + 0], a[4 * c1 + 1] * b[4 * c1 + 1]);
        hf[s][3] = packH(a[4 * c1 + 2] * b[4 * c1 + 2], a[4 * c1 + 3] * b[4 * c1 + 3]);
      }
      wgFence();
      {
        const uint64_t d3 = desc(sW2u + (uint32_t)(j * 8192));
        const uint32_t lo = (uint32_t)d3, hi = (uint32_t)(d3 >> 32);
        mmaRS64<0>(out, hf[0], lo, hi); mmaRS64<32>(out, hf[1], lo, hi);
        mmaRS64<64>(out, hf[2], lo, hi); mmaRS64<96>(out, hf[3], lo, hi);
      }
      wgCommit();
#pragma unroll
      for (int s = 0; s < 4; ++s) { fenceR4(hf[s]); }
    }
    wgWait0();
    fenceF(out);
#pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      const uint32_t trow = 64 * cw + 16 * wiw + g;
      float2* r0 = reinterpret_cast<float2*>(sRc + (nb >> 2) * SLAB_B + swz(trow, (uint32_t)((nb & 3) * 32 + 8 * q)));
      float2* r1 = r0 + 8 * 128 / 8;
      const float2 x0 = *r0, x1 = *r1;
      *r0 = make_float2(x0.x + out[4 * nb],     x0.y + out[4 * nb + 1]);
      *r1 = make_float2(x1.x + out[4 * nb + 2], x1.y + out[4 * nb + 3]);
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + cw);
    if (wiw == 0 && lane == 0) {
#pragma unroll
      for (int sl = 0; sl < 2; ++sl) {
        asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                     :: "l"(&p.mx), "r"(su(sRc) + (uint32_t)(sl * SLAB_B + cw * 8192u)), "r"(32 * sl), "r"((int)(row0 + 64 * cw)), "r"(0) : "memory");
      }
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
      asm volatile("cp.async.bulk.wait_group.read 1;\n" ::: "memory");
    }
    barSync(1 + cw);
  }
  if (wiw == 0 && lane == 0) { asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory"); }
#endif
}

// (opus) MSA attention's gated output projection + residual, then the MSA transition, one kernel (msaOutTrans64K): a warpgroup's tile
// is 64 alignment rows s of ONE token i - oh [h][i][s][8] is s-contiguous there - so the f32 msa rows between the two (68 MB at 261
// tokens, written and read back once each) stay in shared memory. Per tile: msa, gate and the 8 heads' oh by TMA; oh sigmoid(gate)
// rounded f16 (msa8::fromHeadsOutK's numbers) into an A tile; its 64x64 product with Wout (resident) added to msa in place; the
// transition's LayerNorm off those rows and trans64_90K's chain; the sum stored by TMA. Rows past S: zeros in, clipped out.
struct MotP {
  CUtensorMap m1, m2, mo, mm, mg, mh;      // W1, W2 (as run64), Wout K-major [64 n][64 k]; msa f32 {64, n, S} box {32, 1, 64};
                                           // gate f16 {64, n, S} box {64, 1, 64}; oh f16 {8, sc, 8 n} box {8, 64, 1}
  const float* gamma; const float* beta;
  const half* oh;
  int n, nsb, tiles, S; float eps;
};
template <int NW> constexpr int MOT_WG = 16384 + 8192 + 8192 + 8192;      // msa, gate, A tile, oh
template <int NW> constexpr int MOT_SMEM = NW * MOT_WG<NW> + 3 * (NHC64 * 8192) + 8192 + 2 * C64 * 4 + (2 * NW + 1) * 8 + 1024;
static_assert(MOT_SMEM<2> <= 232448 && MOT_SMEM<3> <= 232448, "msaOutTrans64 shared memory");
#if LF_TR90
TR90_DEVI void tma3c(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
TR90_DEVI void pf3(const CUtensorMap* m, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.prefetch.tensor.3d.L2.global.tile [%0, {%1, %2, %3}];\n" :: "l"(m), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
#endif
#ifndef MOT_PF
#define MOT_PF 1
#endif
#ifndef MOT_BANK
#define MOT_BANK 2
#endif
// (MOT_BANK 2: the A tile's row r at row P(r), row bits 0 and 2 exchanged - self-inverse, keeps +8 - so the products'
// fragment row g is logical row P(g), and the residual's half-warp g = 0..3 lands on rows 0, 4, 2, 6: eight distinct chunks
// with nb as it was, no selects)
TR90_DEVI uint32_t motP(uint32_t r) { return MOT_BANK == 2 ? ((r & ~5u) | ((r & 1u) << 2) | ((r & 4u) >> 2)) : r; }
template <int NW>
__global__ void __launch_bounds__(NW * 128, 1) msaOutTrans64K(const __grid_constant__ MotP p) {
#if LF_TR90
  extern __shared__ __align__(1024) uint8_t smem_raw[];
  uint8_t* smem = smem_raw + ((1024u - ((uint32_t)__cvta_generic_to_shared(smem_raw) & 1023u)) & 1023u);
  const int tid = threadIdx.x, cw = __shfl_sync(~0u, tid >> 7, 0), wt = tid & 127, wiw = (tid >> 5) & 3, lane = tid & 31;
  const int g = lane >> 2, q = lane & 3, l8 = lane & 7, r4 = lane >> 3;
  uint8_t* sM  = smem + cw * MOT_WG<NW>;   // [2 slabs][64 rows][32 f32], 128B swizzle
  uint8_t* sGt = sM + 16384;               // [64 rows][64 f16], 128B swizzle
  uint8_t* sX  = sGt + 8192;               // the A tile [64 rows][64 f16], 128B swizzle
  uint8_t* sOh = sX + 8192;                // [8 heads][64 rows][8 f16]
  uint8_t* sW1a = smem + NW * MOT_WG<NW>;
  uint8_t* sW1b = sW1a + 32768;
  uint8_t* sW2  = sW1b + 32768;
  uint8_t* sWo  = sW2 + 32768;
  float* sG = reinterpret_cast<float*>(sWo + 8192);
  float* sB = sG + C64;
  uint64_t* wBar = reinterpret_cast<uint64_t*>(sB + C64);
  uint64_t* inBar = wBar + 1 + cw;          // msa
  uint64_t* ghBar = wBar + 1 + NW + cw;     // gate and oh (the next tile's issued as soon as this one's A tile is built)
  if (tid < C64) { sG[tid] = p.gamma[tid]; sB[tid] = p.beta[tid]; }
  if (tid == 0) {
    barInit(wBar, 1);
    for (int w = 0; w < 2 * NW; ++w) barInit(wBar + 1 + w, 1);
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
    barExpect(wBar, 98304u + 8192u);
#pragma unroll
    for (int j = 0; j < NHC64; ++j) {
      tma3(su(sW1a) + (uint32_t)(j * 8192), &p.m1, wBar, 0, BH * j);
      tma3(su(sW1b) + (uint32_t)(j * 8192), &p.m1, wBar, 0, I64 + BH * j);
      tma3(su(sW2)  + (uint32_t)(j * 8192), &p.m2, wBar, BH * j, 0);
    }
    tma3(su(sWo), &p.mo, wBar, 0, 0);
  }
  __syncthreads();
  PDL_WAIT();
  PDL_TRIGGER();
  const uint64_t dxa = desc(su(sX));
  const uint32_t sW1au = su(sW1a), sW1bu = su(sW1b), sW2u = su(sW2);
  const bool issuer = wt == 0;
  auto issueGh = [&](int t) {
    const int ti = t / p.nsb, ts0 = (t - ti * p.nsb) * 64;
    const int rows = (p.S - ts0) < 64 ? (p.S - ts0) : 64;
    barExpect(ghBar, 8192u + 8u * 16u * (uint32_t)rows);
    tma3c(su(sGt), &p.mg, ghBar, 0, ti, ts0);
#pragma unroll
    for (int h = 0; h < 8; ++h)
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];\n"
                   :: "r"(su(sOh) + (uint32_t)(h * 1024)), "l"(p.oh + (((size_t)h * p.n + ti) * p.S + ts0) * 8), "r"((uint32_t)(rows * 16)),
                      "r"(su(ghBar)) : "memory");
  };
  if (issuer && (int)blockIdx.x * NW + cw < p.tiles) issueGh((int)blockIdx.x * NW + cw);
  barWait(wBar, 0);
  int k = 0;
  for (int tile = (int)blockIdx.x * NW + cw; tile < p.tiles; tile += (int)gridDim.x * NW, ++k) {
    const int i = tile / p.nsb, s0 = (tile - i * p.nsb) * 64;
    if (issuer) {
      asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");      // (the last tile's store has read sM)
      barExpect(inBar, 16384u);
      tma3c(su(sM), &p.mm, inBar, 0, i, s0); tma3c(su(sM) + 8192u, &p.mm, inBar, 32, i, s0);
      // (the next tile's boxes into L2 while this one computes: its loads then wait on L2, not on DRAM)
      const int nt = tile + (int)gridDim.x * NW;
      if (MOT_PF && nt < p.tiles) {
        const int ni = nt / p.nsb, ns0 = (nt - ni * p.nsb) * 64;
        pf3(&p.mm, 0, ni, ns0); pf3(&p.mm, 32, ni, ns0);
      }
    }
    barWait(ghBar, k & 1);
    // oh sigmoid(gate) -> the A tile (rounded f16, as fromHeadsOutK)
#pragma unroll
    for (int u = 0; u < 4; ++u) {
      // (MOT_BANK: a quarter-warp's eight lanes on eight rows of one head - 128 contiguous bytes of oh, eight distinct
      // swizzled chunks of gate and A; one row's eight heads, 1024 bytes apart, were an 8-way conflict on oh)
      const int it = wt + 128 * u, row = MOT_BANK ? (it & 63) : (it >> 3), h = MOT_BANK ? (it >> 6) : (it & 7);
      const uint4 ov = *reinterpret_cast<const uint4*>(sOh + h * 1024 + row * 16);
      const uint4 gv = *reinterpret_cast<const uint4*>(sGt + swz((uint32_t)row, (uint32_t)(h * 16)));
      const half2* o2 = reinterpret_cast<const half2*>(&ov);
      const half2* g2 = reinterpret_cast<const half2*>(&gv);
      uint4 rv; half2* r2 = reinterpret_cast<half2*>(&rv);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const float2 of = __half22float2(o2[e]), gf = __half22float2(g2[e]);
        r2[e] = __floats2half2_rn(of.x * sigmH(gf.x), of.y * sigmH(gf.y));
      }
      *reinterpret_cast<uint4*>(sX + swz(motP((uint32_t)row), (uint32_t)(h * 16))) = rv;
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + cw);
    if (issuer && tile + (int)gridDim.x * NW < p.tiles) issueGh(tile + (int)gridDim.x * NW);
    barWait(inBar, k & 1);
    {
      float o[32];
      wgFence();
      chain4(o, dxa, desc(su(sWo)));
      wgCommit();
      wgWait0();
      fenceF(o);
#pragma unroll
      for (int nb = 0; nb < 8; ++nb) {
        const bool od = MOT_BANK == 1 && (g & 1);
        const int nx = od ? (nb ^ 2) : nb;
        const uint32_t trow = 16 * wiw + motP((uint32_t)g);
        float2* r0 = reinterpret_cast<float2*>(sM + (nx >> 2) * 8192 + swz(trow, (uint32_t)((nx & 3) * 32 + 8 * q)));
        float2* r1 = r0 + 8 * 128 / 8;
        const float2 x0 = *r0, x1 = *r1;
        const float v0 = od ? o[4 * (nb ^ 2)] : o[4 * nb], v1 = od ? o[4 * (nb ^ 2) + 1] : o[4 * nb + 1];
        const float v2 = od ? o[4 * (nb ^ 2) + 2] : o[4 * nb + 2], v3 = od ? o[4 * (nb ^ 2) + 3] : o[4 * nb + 3];
        *r0 = make_float2(x0.x + v0, x0.y + v1);
        *r1 = make_float2(x1.x + v2, x1.y + v3);
      }
    }
    barSync(1 + cw);
    // the transition's LayerNorm off the summed rows (trans64_90K's, its rows from shared memory)
    {
      const float4 gm0 = *reinterpret_cast<const float4*>(sG + 8 * l8);
      const float4 gm1 = *reinterpret_cast<const float4*>(sG + 8 * l8 + 4);
      const float4 bt0 = *reinterpret_cast<const float4*>(sB + 8 * l8);
      const float4 bt1 = *reinterpret_cast<const float4*>(sB + 8 * l8 + 4);
#pragma unroll
      for (int u = 0; u < 4; ++u) {
        const uint32_t trow = 16 * wiw + 4 * u + r4;
        const uint32_t sl = (uint32_t)(l8 >> 2), cb = (uint32_t)((l8 & 3) * 32);
        const bool sw = MOT_BANK && sl;
        const float4 x0 = *reinterpret_cast<const float4*>(sM + sl * 8192 + swz(trow, sw ? cb + 16u : cb));
        const float4 x1 = *reinterpret_cast<const float4*>(sM + sl * 8192 + swz(trow, sw ? cb : cb + 16u));
        const float4 a0 = sw ? x1 : x0, a1 = sw ? x0 : x1;
        const float v[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
        float s = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) { s += v[e]; }
#pragma unroll
        for (int o = 4; o; o >>= 1) { s += __shfl_xor_sync(0xffffffffu, s, o); }
        const float mean = s * (1.f / C64);
        float ss = 0.f;
#pragma unroll
        for (int e = 0; e < 8; ++e) { const float d = v[e] - mean; ss = fmaf(d, d, ss); }
#pragma unroll
        for (int o = 4; o; o >>= 1) { ss += __shfl_xor_sync(0xffffffffu, ss, o); }
        const float r = rsqrtf(ss * (1.f / C64) + p.eps);
        uint4 hq;
        hq.x = packH(fmaf((v[0] - mean) * r, gm0.x, bt0.x), fmaf((v[1] - mean) * r, gm0.y, bt0.y));
        hq.y = packH(fmaf((v[2] - mean) * r, gm0.z, bt0.z), fmaf((v[3] - mean) * r, gm0.w, bt0.w));
        hq.z = packH(fmaf((v[4] - mean) * r, gm1.x, bt1.x), fmaf((v[5] - mean) * r, gm1.y, bt1.y));
        hq.w = packH(fmaf((v[6] - mean) * r, gm1.z, bt1.z), fmaf((v[7] - mean) * r, gm1.w, bt1.w));
        *reinterpret_cast<uint4*>(sX + swz(motP(trow), (uint32_t)(l8 * 16))) = hq;
      }
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + cw);
    float out[32], a[32], b[32];
#pragma unroll
    for (int e = 0; e < 32; ++e) { out[e] = 0.f; }
    fenceF(out);
#pragma unroll 1
    for (int j = 0; j < NHC64; ++j) {
      wgFence();
      chain4(a, dxa, desc(sW1au + (uint32_t)(j * 8192)));
      wgCommit();
      wgFence();
      chain4(b, dxa, desc(sW1bu + (uint32_t)(j * 8192)));
      wgCommit();
      wgWait1();
      fenceF(a);
#pragma unroll
      for (int e = 0; e < 32; ++e) { a[e] = silu(a[e]); }
      wgWait0();
      fenceF(b);
      uint32_t hf[4][4];
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const int c0 = 2 * s, c1 = 2 * s + 1;
        hf[s][0] = packH(a[4 * c0 + 0] * b[4 * c0 + 0], a[4 * c0 + 1] * b[4 * c0 + 1]);
        hf[s][1] = packH(a[4 * c0 + 2] * b[4 * c0 + 2], a[4 * c0 + 3] * b[4 * c0 + 3]);
        hf[s][2] = packH(a[4 * c1 + 0] * b[4 * c1 + 0], a[4 * c1 + 1] * b[4 * c1 + 1]);
        hf[s][3] = packH(a[4 * c1 + 2] * b[4 * c1 + 2], a[4 * c1 + 3] * b[4 * c1 + 3]);
      }
      wgFence();
      {
        const uint64_t d3 = desc(sW2u + (uint32_t)(j * 8192));
        const uint32_t lo = (uint32_t)d3, hi = (uint32_t)(d3 >> 32);
        mmaRS64<0>(out, hf[0], lo, hi); mmaRS64<32>(out, hf[1], lo, hi);
        mmaRS64<64>(out, hf[2], lo, hi); mmaRS64<96>(out, hf[3], lo, hi);
      }
      wgCommit();
#pragma unroll
      for (int s = 0; s < 4; ++s) { fenceR4(hf[s]); }
    }
    wgWait0();
    fenceF(out);
#pragma unroll
    for (int nb = 0; nb < 8; ++nb) {
      const bool od = MOT_BANK == 1 && (g & 1);
      const int nx = od ? (nb ^ 2) : nb;
      const uint32_t trow = 16 * wiw + motP((uint32_t)g);
      float2* r0 = reinterpret_cast<float2*>(sM + (nx >> 2) * 8192 + swz(trow, (uint32_t)((nx & 3) * 32 + 8 * q)));
      float2* r1 = r0 + 8 * 128 / 8;
      const float2 x0 = *r0, x1 = *r1;
      const float v0 = od ? out[4 * (nb ^ 2)] : out[4 * nb], v1 = od ? out[4 * (nb ^ 2) + 1] : out[4 * nb + 1];
      const float v2 = od ? out[4 * (nb ^ 2) + 2] : out[4 * nb + 2], v3 = od ? out[4 * (nb ^ 2) + 3] : out[4 * nb + 3];
      *r0 = make_float2(x0.x + v0, x0.y + v1);
      *r1 = make_float2(x1.x + v2, x1.y + v3);
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    barSync(1 + cw);
    if (issuer) {
#pragma unroll
      for (int sl = 0; sl < 2; ++sl) {
        asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                     :: "l"(&p.mm), "r"(su(sM) + (uint32_t)(sl * 8192)), "r"(32 * sl), "r"(i), "r"(s0) : "memory");
      }
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }
  }
  if (issuer) asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory");
#endif
}
// msa (f32 [S][n][64]) += oh sigmoid(gate) Wout, then the MSA transition on it - in place, one kernel. False where it does not run.
inline bool runMsaOutTrans64(const half* oh, const half* gate, const half* Wout, float* msa, int S, int n,
                             const float* lnScale, const float* lnOffset, const half* W1, const half* W2) {
  static const bool hopper = hopperKernels();
  static const int env = 3;
  if (!hopper || !env || S < 64 || ((uintptr_t)msa & 15) || ((uintptr_t)oh & 15) || ((uintptr_t)gate & 15)) return false;
  MotP p;
  p.m1 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(W1, C64, 2 * I64), { (uint64_t)C64, (uint64_t)2 * I64, 1 },
                    { (uint64_t)C64 * 2, (uint64_t)2 * I64 * C64 * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.m2 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(W2, I64, C64), { (uint64_t)I64, (uint64_t)C64, 1 },
                    { (uint64_t)I64 * 2, (uint64_t)C64 * I64 * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mo = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(Wout, C64, C64), { (uint64_t)C64, (uint64_t)C64, 1 },
                    { (uint64_t)C64 * 2, (uint64_t)C64 * C64 * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mm = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT32, msa, { (uint64_t)C64, (uint64_t)n, (uint64_t)S },
                    { (uint64_t)C64 * 4, (uint64_t)n * C64 * 4 }, { 32, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mg = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, gate, { (uint64_t)C64, (uint64_t)n, (uint64_t)S },
                    { (uint64_t)C64 * 2, (uint64_t)n * C64 * 2 }, { 64, 1, 64 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mh = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, oh, { 8, (uint64_t)S, (uint64_t)8 * n },
                    { 16, (uint64_t)S * 16 }, { 8, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
  p.oh = oh; p.S = S;
  p.gamma = lnScale; p.beta = lnOffset; p.n = n; p.nsb = (S + 63) / 64; p.tiles = n * p.nsb; p.eps = 1e-5f;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  if (env == 3) {
    static LF_TLS bool attr = false;
    if (!attr) { smemAttrNamed(msaOutTrans64K<3>, (size_t)MOT_SMEM<3>, "tr90::msaOutTrans64K<3>"); attr = true; }
    pdlLaunch(msaOutTrans64K<3>, dim3((unsigned)std::min((p.tiles + 2) / 3, sms)), dim3(384), (size_t)MOT_SMEM<3>, p);
  } else {
    static LF_TLS bool attr = false;
    if (!attr) { smemAttrNamed(msaOutTrans64K<2>, (size_t)MOT_SMEM<2>, "tr90::msaOutTrans64K<2>"); attr = true; }
    pdlLaunch(msaOutTrans64K<2>, dim3((unsigned)std::min((p.tiles + 1) / 2, sms)), dim3(256), (size_t)MOT_SMEM<2>, p);
  }
  return true;
}

inline bool f32On() {
  static const bool on = true;
  return on;
}

// where it runs: a compute capability 9.0 card in a build that holds the kernel, a bf16 pair (or f32 rows) at AF3's widths, enough rows to fill
// the persistent blocks
inline bool use(bool pair16, size_t rows, int Cin, int Iin) {
  static const bool hopper = hopperKernels();
  return hopper && (pair16 || f32On()) && Cin == C && Iin == I && rows >= (size_t)h90Min() * h90Min();
}
// W1 for the e4m3 up-projection: [I / 64 slices][64 a rows, then their 64 b rows][C (k)], at the largest power-of-two scale that keeps
// it in range - made once a weight
__global__ void packW1e4K(const half* __restrict__ w1t, uint8_t* __restrict__ out, float scale) {      // w1t: K-major [2I][C]
  const int e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= 2 * I * C) return;
  const int k = e % C, r = (e / C) % 128, j = e / (C * 128);
  const __nv_fp8_e4m3 v(__half2float(w1t[(size_t)(r < 64 ? j * 64 + r : I + j * 64 + (r - 64)) * C + k]) * scale);
  out[e] = *reinterpret_cast<const uint8_t*>(&v);
}
inline std::pair<const uint8_t*, float> w1e4(const half* W1) {
  static LF_TLS std::map<const half*, std::pair<uint8_t*, float>> made;
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { for (auto& [k, v] : made) CK(cudaFreeAsync(v.first, STREAM)); made.clear(); }); hooked = true; }
  auto it = made.find(W1);
  if (it != made.end()) return { it->second.first, it->second.second };
  const half* w1t = ptc::kMajor(W1, C, 2 * I);
  std::vector<half> h((size_t)2 * I * C);
  CK(cudaMemcpyAsync(h.data(), w1t, h.size() * 2, cudaMemcpyDeviceToHost, STREAM)); CK(cudaStreamSynchronize(STREAM));
  float mx = 0.f; for (half v : h) mx = std::max(mx, fabsf(__half2float(v)));
  const float scale = mx > 0 ? exp2f(floorf(log2f(448.f / mx))) : 1.f;
  uint8_t* d; CK(keptMalloc(&d, (size_t)2 * I * C));
  packW1e4K<<<(2 * I * C + 255) / 256, 256, 0, STREAM>>>(w1t, d, scale);
  pdlMarkPack();
  made[W1] = { d, scale };
  return { d, scale };
}
// fusedTransitionRaw's AF3 form (C 128, I 512, SwiGLU, no biases) for a bf16 pair: true where it ran.
// (Tried and not taken: a slice's a and b as ONE m64n128 product, W1 packed for it - 0.235 against 0.210 ms a call at 512^2 rows, 0.883
// against 0.780 at 1,024^2. Two chains let silu(a) run under b's; one product waits for both.)
// f8: the up-projections e4m3 - test_trans90's arm, NOT the fold's: on a GH200 0.181 against 0.211 ms a call at 512^2 rows and 0.668
// against 0.781 at 1,024^2 (6 and 23 ms of those folds, 0.8%), for an update 5.8e-2 from a float64 reference where the f16 form's
// is 2.1e-2 - too little for what it costs at this width (ESMFold2's 256-channel input kernel takes the same trade for 9% of its trunk)
inline bool run(bool pair16, float* x, size_t rows, int Cin, int Iin, const float* lnScale, const float* lnOffset, const half* W1, const half* W2,
                bool f8 = false) {
  if (!use(pair16, rows, Cin, Iin) || ((uintptr_t)x & 15)) return false;
  const bool w8 = f8 && pair16;
  Params p;
  if (w8) {
    const auto w = w1e4(W1);
    p.m1 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, w.first, { (uint64_t)C, (uint64_t)2 * I, 1 }, { (uint64_t)C, (uint64_t)2 * I * C }, { 128, 128, 1 },
                      CU_TENSOR_MAP_SWIZZLE_128B);
    p.inv = 1.f / (16.f * w.second);
  } else {
    p.m1 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(W1, C, 2 * I), { (uint64_t)C, (uint64_t)2 * I, 1 }, { (uint64_t)C * 2, (uint64_t)2 * I * C * 2 },
                      { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
    p.inv = 1.f;
  }
  p.m2 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(W2, I, C), { (uint64_t)I, (uint64_t)C, 1 }, { (uint64_t)I * 2, (uint64_t)C * I * 2 },
                    { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  if (pair16) {
    p.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, x, { (uint64_t)C, rows, 1 }, { (uint64_t)C * 2, rows * C * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  } else {
    p.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT32, x, { (uint64_t)C, rows, 1 }, { (uint64_t)C * 4, rows * C * 4 }, { 32, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  }
  p.x = reinterpret_cast<__nv_bfloat16*>(x); p.xf = x; p.gamma = lnScale; p.beta = lnOffset;
  p.rows = (long long)rows; p.tiles = (int)((rows + BM - 1) / BM); p.eps = 1e-5f;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  auto launch = [&](auto kern, bool& attr, int smemBytes) {
    if (!attr) { smemAttrNamed(kern, (size_t)smemBytes, "tr90::trans90K"); attr = true; }
    kern<<<(unsigned)std::min(p.tiles, sms), NTHR, smemBytes, STREAM>>>(p);
  };
  static LF_TLS bool attr8 = false, attr16 = false, attr32 = false;
  if (!pair16) launch(trans90K<0, true>, attr32, SMEM_F32);
  else if (w8) launch(trans90K<1, false>, attr8, SMEM_SINGLE);
  else {
    static const bool pk = true;
    p.pk = pk;
    launch(trans90K<0, false>, attr16, SMEM);
  }
  return true;
}
// C = 64, I = 256, f32 rows (AF3/Boltz-2/Chai-1 MSA transition), weights resident in SMEM
inline bool run64(float* x, size_t rows, int Cin, int Iin, const float* lnScale, const float* lnOffset, const half* W1, const half* W2) {
  static const bool hopper = hopperKernels();
  if (!hopper || !f32On() || Cin != C64 || Iin != I64 || rows < (size_t)h90Min() * h90Min() || ((uintptr_t)x & 15)) return false;
  Params p;
  p.m1 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(W1, C64, 2 * I64), { (uint64_t)C64, (uint64_t)2 * I64, 1 },
                    { (uint64_t)C64 * 2, (uint64_t)2 * I64 * C64 * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.m2 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(W2, I64, C64), { (uint64_t)I64, (uint64_t)C64, 1 },
                    { (uint64_t)I64 * 2, (uint64_t)C64 * I64 * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT32, x, { (uint64_t)C64, rows, 1 },
                    { (uint64_t)C64 * 4, rows * C64 * 4 }, { 32, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.x = nullptr; p.xf = x; p.gamma = lnScale; p.beta = lnOffset; p.inv = 1.f; p.b1 = nullptr; p.b2 = nullptr;
  p.rows = (long long)rows; p.eps = 1e-5f;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  static const bool use3Wg = true;
  if (use3Wg) {
    p.tiles = (int)((rows + 192 - 1) / 192);
    static LF_TLS bool attr3 = false;
    if (!attr3) { smemAttrNamed(trans64_90K<3>, (size_t)SMEM64_T<3>, "tr90::trans64_90K<3>"); attr3 = true; }
    pdlLaunch(trans64_90K<3>, dim3((unsigned)std::min(p.tiles, sms)), dim3(384), (size_t)SMEM64_T<3>, p);
  } else {
    p.tiles = (int)((rows + 128 - 1) / 128);
    static LF_TLS bool attr2 = false;
    if (!attr2) { smemAttrNamed(trans64_90K<2>, (size_t)SMEM64_T<2>, "tr90::trans64_90K<2>"); attr2 = true; }
    trans64_90K<2><<<(unsigned)std::min(p.tiles, sms), 256, SMEM64_T<2>, STREAM>>>(p);
  }
  return true;
}
// AlphaFold 2's: x += relu(LN(x) W1 + b1) W2 + b2, W1 [C][I] and W2 [I][C] f16 row-major
inline bool runRelu(bool pair16, float* x, size_t rows, int Cin, int Iin, const float* lnScale, const float* lnOffset, const half* W1, const half* W2,
                    const float* b1, const float* b2) {
  if (!pair16 || !use(pair16, rows, Cin, Iin) || !b1 || !b2) return false;
  Params p;
  p.m1 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(W1, C, I), { (uint64_t)C, (uint64_t)I, 1 }, { (uint64_t)C * 2, (uint64_t)I * C * 2 },
                    { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.m2 = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, ptc::kMajor(W2, I, C), { (uint64_t)I, (uint64_t)C, 1 }, { (uint64_t)I * 2, (uint64_t)C * I * 2 },
                    { 64, 128, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, x, { (uint64_t)C, rows, 1 }, { (uint64_t)C * 2, rows * C * 2 }, { 64, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  p.x = reinterpret_cast<__nv_bfloat16*>(x); p.xf = nullptr; p.gamma = lnScale; p.beta = lnOffset; p.inv = 1.f; p.b1 = b1; p.b2 = b2;
  p.rows = (long long)rows; p.tiles = (int)((rows + BM - 1) / BM); p.eps = 1e-5f;
  static const int sms = [] { int dev, s; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&s, cudaDevAttrMultiProcessorCount, dev)); return s; }();
  static LF_TLS bool attr = false;
  if (!attr) { smemAttrNamed((trans90K<2, false>), (size_t)SMEM_SINGLE, "tr90::trans90K"); attr = true; }
  trans90K<2, false><<<(unsigned)std::min(p.tiles, sms), NTHR, SMEM_SINGLE, STREAM>>>(p);
  return true;
}
}  // namespace tr90

// th16h.cuh - GeForce Blackwell (sm_120 / sm_121) triangle contraction on TMA + the 2x-rate f16-accumulating m16n8k16 MMA, with the
// operands' power-of-2 scale HOISTED out of the GEMM (--approx only; --define=LF_TRICONTRACT_H16_SM12=0 restores base bit-exact).
//
// The scale comes from the weights, not the data. triIn256K's a and b are, for channel c,
//     a_c = (x . Wp[:, 2c]) * sigmoid(.) * mask,   x_k = z_k g_k + o_k,   z the row LayerNorm'd over C channels
// and a LayerNorm'd row has sum_k z_k^2 = C var / (var + eps) < C for ANY finite input (lnRowsToShared: mean over C, 1/sqrt(var + 1e-5)).
// Cauchy-Schwarz then bounds every element of the plane, at every token count and for every input:
//     |a_c| <= sqrt(C) ||g o Wp[:, 2c]||_2 + sum_k |o_k Wp[k, 2c]|          (b_c: column 2c + 1)
// (sigmoid <= 1, mask <= 1; in normal f16 ranges, rounding x to f16 and the f32 sums add < 2^-9 relative: the bound is taken x 1.01).
// scalesK makes, once per weight set: mul[c] = 2^-s_c with s_c = floor(log2 B_c) - 3, so B_c 2^-s_c is in [8, 16). triIn256K<..., OSC>
// multiplies a and b by it in f32 (an exact exponent move) and writes them f16 - three mantissa bits finer than the bf16 they replace.
// In normal f16 ranges every operand element is < 16 in magnitude, so a 128-product f16 sum (PK=2) is < 128 * 16 * 16 = 32768 < 65504.
// The GEMM does no scanning and no conversion: TMA f16 tiles -> ldmatrix -> mma.f16.f16.f16.f16, 128-k f16 partial sums (PK=2)
// promoted into f32, and one per-plane factor alpha 2^(s_a + s_b) in the epilogue. Any non-finite input or subnormal-rounding overflow
// stays non-finite in f32, and the epilogue's check raises fl90::pvOvfDev() (af3.cu's pvRedo reruns the group in f32, where this is off).
#pragma once
#if LF_TRICONTRACT_H16_SM12
namespace th16 {
// ---------------------------------------------------------------- the weight-derived scales
// sc[0, C): a's 2^-s, sc[C, 2C): b's, sc[2C, 3C): 2^(s_a + s_b). One warp a projection column (2C columns, a then b interleaved).
__global__ void scalesK(const float* __restrict__ lnS, const float* __restrict__ lnO, const half* __restrict__ Wp, int C,
                        float* __restrict__ sc, int* __restrict__ sh) {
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
  for (int o = 16; o; o >>= 1) { ss += __shfl_xor_sync(~0u, ss, o); ob += __shfl_xor_sync(~0u, ob, o); }
  if (lane) return;
  const float B = 1.01f * (sqrtf((float)C * ss) + ob);
  int s = 0;                                         // (a dead column, B == 0, or a non-finite weight: no scale; the trap still guards)
  if (B > 0.f && B < 3.0e38f) {
    const int e = (int)((__float_as_uint(B) >> 23) & 0xFF) - 127;   // B in [2^e, 2^(e+1)) for a normal B
    s = e - 3;
    if (s < -40) s = -40;                            // (keeps 2^-s, 2^s and 2^(s_a + s_b) normal f32)
    if (s > 60) s = 60;
  }
  const int c = col >> 1, side = col & 1;            // column 2c: a's channel c, 2c + 1: b's
  sc[side * C + c] = __uint_as_float((uint32_t)(127 - s) << 23);
  sh[side * C + c] = s;
}
__global__ void scalesJoinK(const int* __restrict__ sh, int C, float* __restrict__ sc) {
  const int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
  if (c < C) sc[2 * C + c] = __uint_as_float((uint32_t)(127 + sh[c] + sh[C + c]) << 23);
}
// the scales of a weight set, made once (eager: the first pass) and kept with the weights; nullptr in a capture before then
inline const float* scales(const float* lnS, const float* lnO, const half* Wp, int C) {
  static LF_TLS std::map<const half*, float*> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) { FORGET_HOOKS.push_back([] { for (auto& [k, v] : cache) CK(cudaFreeAsync(v, STREAM)); cache.clear(); }); hooked = true; }
  auto it = cache.find(Wp);
  if (it != cache.end()) return it->second;
  if (capturingNow()) return nullptr;
  float* sc = poolAllocT<float>((size_t)5 * C);      // [3C] the scales, then [2C] the shifts (int)
  int* sh = reinterpret_cast<int*>(sc + 3 * C);
  scalesK<<<(unsigned)((2 * C + 7) / 8), 256, 0, STREAM>>>(lnS, lnO, Wp, C, sc, sh);
  scalesJoinK<<<(unsigned)((C + 127) / 128), 128, 0, STREAM>>>(sh, C, sc);
  CK(cudaGetLastError());
  return cache[Wp] = sc;
}


// ---------------------------------------------------------------- the GEMM
// A CTA computes a 128 x BN tile of one plane: BK = 64 (one 128-byte swizzled row a k-tile), ST stages of TMA'd X (rows) and Y
// (columns), WGM x WGN warps of (128 / WGM) x (BN / WGN), f16 partial sums over PK k-tiles (64 PK products, each operand < 16:
// < 16384 PK, PK <= 2) promoted into f32. GRP > 0: tiles visited in groups of GRP row tiles (L2 reuse of the column operand).
template <int BN_, int WGM_, int WGN_, int ST_, int PK_, int GRP_>
struct Cfg {
  static constexpr int BM = 128, BN = BN_, BK = 64, WGM = WGM_, WGN = WGN_, ST = ST_, PK = PK_, GRP = GRP_;
  static constexpr int NW = WGM * WGN, NTH = 32 * NW, WTM = BM / WGM, WTN = BN / WGN, MT = WTM / 16, NT = WTN / 8;
  static constexpr uint32_t TX = BM * BK * 2, TY = BN * BK * 2, STAGE = TX + TY, BOX128 = 128 * BK * 2, HALF = 64 * BK * 2;
  static constexpr int CLD = BN / 2 + 4;                     // the staged bf16 tile's row, in words (+4: conflict-free)
  static constexpr size_t SMEM = (size_t)ST * STAGE + 64 + 1024;     // the stages, their barriers, 1 KB to align the swizzle
  static constexpr bool MIX = false;
  static_assert(BN % 128 == 0 && WTM % 16 == 0 && NT % 2 == 0 && PK >= 1 && PK <= 2 && 2 * ST * 8 <= 64, "th16 tile");
  static_assert((size_t)BM * CLD * 4 <= (size_t)ST * STAGE, "th16: the epilogue's staging inside the stages");
};
// 128 x 256 tiles and a last 128-wide strip of 128 x 128 ones (th16MK)
template <class GW, class GN>
struct Mix {
  using W = GW; using N = GN;
  static constexpr int NTH = GW::NTH;
  static constexpr size_t SMEM = GW::SMEM > GN::SMEM ? GW::SMEM : GN::SMEM;
  static constexpr bool MIX = true;
};
// the configurations (Def: what cf-af3 runs - 128 x 256 tiles + 128 x 128 last strip, 128-k f16 partial sums; the rest for mb_th16h_shim's sweep)
using CfgDef = Mix<Cfg<256, 2, 4, 2, 2, 0>, Cfg<128, 2, 4, 3, 2, 0>>;
#define TH16_CFGS(X) /* X(index, configuration) */ \
  X(0, Cfg<128, 2, 4, 3, 1, 0>)   /* v2: 8 warps of 64x32 */                         \
  X(1, Cfg<128, 2, 4, 3, 2, 0>)   /* ...promoted every 128 k */                      \
  X(2, Cfg<128, 2, 4, 3, 1, 8>)   /* ...tiles in groups of 8 row tiles */            \
  X(3, Cfg<128, 4, 4, 3, 1, 0>)   /* 16 warps of 32x32 */                            \
  X(4, Cfg<128, 4, 4, 3, 2, 8>)   /* ...promote 128, groups of 8 */                  \
  X(5, Cfg<256, 2, 4, 2, 1, 0>)   /* 128x256, 8 warps of 64x64, 2 stages */          \
  X(6, Cfg<256, 2, 4, 2, 2, 8>)   /* ...promote 128, groups of 8 */                  \
  X(7, Mix<Cfg<256, 2, 4, 2, 1, 0>, Cfg<128, 2, 4, 3, 1, 0>>)   /* 128x256 + a 128x128 last strip */ \
  X(8, Mix<Cfg<256, 2, 4, 2, 2, 0>, Cfg<128, 2, 4, 3, 2, 0>>)   /* ...promote 128 */
constexpr int TH16_NCFG = 9;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210)
#define LF_TH16_DEVICE 1
__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void barInit(uint64_t* b, uint32_t n) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\n" :: "r"(su(b)), "r"(n) : "memory"); }
__device__ __forceinline__ void barArrive(uint64_t* b) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.shared::cta.b64 st, [%0];\n}\n" :: "r"(su(b)) : "memory");
}
__device__ __forceinline__ void barExpect(uint64_t* b, uint32_t bytes) {
  asm volatile("{\n .reg .b64 st;\n mbarrier.arrive.expect_tx.shared::cta.b64 st, [%0], %1;\n}\n" :: "r"(su(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void barWait(uint64_t* b, uint32_t phase) {
  uint32_t ok = 0;
  while (!ok)
    asm volatile("{\n .reg .pred p;\n mbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\n selp.u32 %0, 1, 0, p;\n}\n"
                 : "=r"(ok) : "r"(su(b)), "r"(phase) : "memory");
}
// (the .shared::cta destination: with .shared::cluster, ptxas guards the CTA-window address with a slow-path call - an 8-byte stack
// frame and a branch on every load)
__device__ __forceinline__ void tma3(uint32_t dst, const CUtensorMap* m, uint64_t* bar, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1, {%3, %4, %5}], [%2];\n"
               :: "r"(dst), "l"(m), "r"(su(bar)), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
__device__ __forceinline__ void ldsm4(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
__device__ __forceinline__ void ldsm4t(uint32_t* r, uint32_t a) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a) : "memory");
}
// d = a * b from zero, and d += a * b: the f16-accumulating f16 MMA (16x8x16); registers only, so not volatile (free to schedule)
__device__ __forceinline__ void mmaZ(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%8,%9};"
    : "=r"(d[0]), "=r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(0u), "r"(0u));
}
__device__ __forceinline__ void mmaC(uint32_t* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
    : "+r"(d[0]), "+r"(d[1]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void promote(float* f, uint32_t lo, uint32_t hi) {
  const float2 x = __half22float2(*reinterpret_cast<const __half2*>(&lo));
  const float2 y = __half22float2(*reinterpret_cast<const __half2*>(&hi));
  f[0] += x.x; f[1] += x.y; f[2] += y.x; f[3] += y.y;
}
#else
#define LF_TH16_DEVICE 0
#endif
// grid (tiles of a plane, 1, K planes); the TMA maps are __grid_constant__. IN: the incoming layout (operands [k][r] and [k][s], read
// with ldmatrix.trans). epi[c] = 2^(s_a + s_b): the operands' scales undone, with alpha, once.
//   outgoing  p[c][r][s] = alpha sum_k a[c][r][k] b[c][s][k]   (X = a, Y = b: boxes 64 k x 128 rows)
//   incoming  p[c][r][s] = alpha sum_k b[c][k][r] a[c][k][s]   (X = b, Y = a: boxes 64 wide x 64 k rows)
// one CTA's tile [m0, m0 + 128) x [n0, n0 + BN) of plane ch (the kernels below pick the tile)
template <bool IN, class G>
__device__ __forceinline__ void th16Tile(const CUtensorMap& mx, const CUtensorMap& my, __nv_bfloat16* __restrict__ p, int np,
                                         size_t csC, float alpha, const float* __restrict__ epi, unsigned* __restrict__ ovfp,
                                         int m0, int n0, int ch, unsigned char* smraw) {
#if LF_TH16_DEVICE
  constexpr int BM = G::BM, BN = G::BN, BK = G::BK, ST = G::ST, PK = G::PK, NTH = G::NTH, WTM = G::WTM, WTN = G::WTN;
  constexpr int MT = G::MT, NT = G::NT, CLD = G::CLD, WGN = G::WGN;
  constexpr uint32_t TX = G::TX, STAGE = G::STAGE, BOX128 = G::BOX128, HALF = G::HALF;
  const int tid = (int)threadIdx.x, lane = tid & 31, warp = tid >> 5, g = lane >> 2, t = lane & 3;
  const int wm = warp / WGN, wn = warp % WGN;
  const uint32_t raw = su(smraw), sb = (raw + 1023u) & ~1023u;     // (SWIZZLE_128B: 1 KB aligned)
  unsigned char* base = smraw + (sb - raw);
  uint64_t* full = reinterpret_cast<uint64_t*>(base + (size_t)ST * STAGE);
  uint64_t* empty = full + ST;                                   // a stage is free once every warp has arrived
  const int nk = (np + BK - 1) / BK;
  auto load = [&](int s, int kt) {
    barExpect(&full[s], STAGE);          // (a box that reaches past the plane still delivers its whole box, zeros included)
    const uint32_t sX = sb + s * STAGE, sY = sX + TX;
    if constexpr (IN) {
#pragma unroll
      for (int h = 0; h < BM / 64; ++h) tma3(sX + h * HALF, &mx, &full[s], m0 + 64 * h, kt * BK, ch);
#pragma unroll
      for (int h = 0; h < BN / 64; ++h) tma3(sY + h * HALF, &my, &full[s], n0 + 64 * h, kt * BK, ch);
    } else {
      tma3(sX, &mx, &full[s], kt * BK, m0, ch);
#pragma unroll
      for (int h = 0; h < BN / 128; ++h) tma3(sY + h * BOX128, &my, &full[s], kt * BK, n0 + 128 * h, ch);
    }
  };
  if (tid == 0) {
    for (int s = 0; s < ST; ++s) { barInit(&full[s], 1); barInit(&empty[s], NTH / 32); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  if (tid == 0)
    for (int s = 0; s < ST && s < nk; ++s) load(s, s);
  const int swz = lane & 7, mi = lane >> 3;                     // (a row's swizzle phase; this lane's 8x8 matrix of the x4)
  float acc[MT][NT][4] = {};
  uint32_t hc[MT][NT][2];
  for (int kt = 0; kt < nk; ++kt) {
    const int s = kt % ST;
    if (tid == 0 && kt >= 1 && kt - 1 + ST < nk) {               // refill the stage of tile kt-1 once every warp is done with it
      const int sp = (kt - 1) % ST;
      barWait(&empty[sp], (uint32_t)(((kt - 1) / ST) & 1));
      load(sp, kt - 1 + ST);
    }
    __syncwarp();
    barWait(&full[s], (uint32_t)((kt / ST) & 1));
    const uint32_t sX = sb + s * STAGE, sY = sX + TX;
    const bool first = PK == 1 || kt % PK == 0;                 // (this k-tile starts a group's f16 sums)
#pragma unroll
    for (int j = 0; j < 4; ++j) {              // four k16 steps
      if (j > 0 && kt * BK + 16 * j >= np) continue;     // (warp-uniform: the step is past k; TMA zero-filled it anyway)
      uint32_t fb[NT][2];
#pragma unroll
      for (int q = 0; q < NT / 2; ++q) {       // n tiles 2q, 2q+1: matrices (2q, k0-7), (2q, k8-15), (2q+1, k0-7), (2q+1, k8-15)
        uint32_t r[4];
        const int c0 = wn * WTN + q * 16;      // the pair's first column of the CTA tile
        if constexpr (IN) {                    // y [k][s] in 64-wide boxes: row k = 16j + (mi&1)*8 + lane&7, chunk (8 s) of the box
          const int ck = ((c0 & 63) >> 3) + (mi >> 1);
          ldsm4t(r, sY + (uint32_t)((c0 >> 6) * HALF + (16 * j + (mi & 1) * 8 + swz) * 128 + ((ck ^ swz) << 4)));
        } else {                               // y [s][k]: row s = c0 + (mi>>1)*8 + lane&7, chunk (8 k) = 2j + (mi&1)
          ldsm4(r, sY + (uint32_t)((c0 + (mi >> 1) * 8 + swz) * 128 + (((2 * j + (mi & 1)) ^ swz) << 4)));
        }
        fb[2 * q][0] = r[0]; fb[2 * q][1] = r[1]; fb[2 * q + 1][0] = r[2]; fb[2 * q + 1][1] = r[3];
      }
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {        // matrices (r0-7, k0-7), (r8-15, k0-7), (r0-7, k8-15), (r8-15, k8-15): a0..a3
        uint32_t fa[4];
        const int r0 = wm * WTM + mt * 16;
        if constexpr (IN) {                    // x [k][r] in 64-wide boxes: row k = 16j + (mi>>1)*8 + lane&7, chunk (8 r) of the box
          const int ck = ((r0 & 63) >> 3) + (mi & 1);
          ldsm4t(fa, sX + (uint32_t)((r0 >> 6) * HALF + (16 * j + (mi >> 1) * 8 + swz) * 128 + ((ck ^ swz) << 4)));
        } else {                               // x [r][k]: row r = r0 + (mi&1)*8 + lane&7, chunk (8 k) = 2j + (mi>>1)
          ldsm4(fa, sX + (uint32_t)((r0 + (mi & 1) * 8 + swz) * 128 + (((2 * j + (mi >> 1)) ^ swz) << 4)));
        }
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) {
          if (j == 0 && first) mmaZ(hc[mt][nt], fa, fb[nt][0], fb[nt][1]);
          else mmaC(hc[mt][nt], fa, fb[nt][0], fb[nt][1]);
        }
      }
    }
    // every lane's generic (ldmatrix) reads of stage s ordered before the async proxy's refill, then the warp says so (tid 0 refills)
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    __syncwarp();
    if (lane == 0) barArrive(&empty[s]);
    if (PK == 1 || kt % PK == PK - 1 || kt == nk - 1) {
#pragma unroll
      for (int mt = 0; mt < MT; ++mt)
#pragma unroll
        for (int nt = 0; nt < NT; ++nt) promote(acc[mt][nt], hc[mt][nt][0], hc[mt][nt][1]);
    }
  }
  // epilogue: the f32 sums scaled once (alpha 2^(s_a + s_b)) and checked - an f16 inf / NaN stays one in f32, and a finite sum the scale
  // pushes past f32 shows too - then to bf16, staged through the idle stages, 16 B rows out
  const float sc = alpha * epi[ch];
  int bad = 0;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt)
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        acc[mt][nt][e] *= sc;
        bad |= ((__float_as_uint(acc[mt][nt][e]) & 0x7F800000u) == 0x7F800000u);
      }
  if (__any_sync(0xffffffffu, bad) && lane == 0 && ovfp) atomicExch(ovfp, 1u);
  uint32_t* Cs = reinterpret_cast<uint32_t*>(base);
  __syncthreads();                             // Cs overlays the stages: every warp must be done reading the last one
#pragma unroll
  for (int mt = 0; mt < MT; ++mt)
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
      const int r = wm * WTM + mt * 16 + g, c = (wn * WTN + nt * 8) / 2 + t;
      const __nv_bfloat162 v0 = __floats2bfloat162_rn(acc[mt][nt][0], acc[mt][nt][1]);
      const __nv_bfloat162 v1 = __floats2bfloat162_rn(acc[mt][nt][2], acc[mt][nt][3]);
      Cs[r * CLD + c] = *reinterpret_cast<const uint32_t*>(&v0);
      Cs[(r + 8) * CLD + c] = *reinterpret_cast<const uint32_t*>(&v1);
    }
  __syncthreads();
  constexpr int CPR = BN / 8;                  // 16-byte chunks a row
#pragma unroll
  for (int it = 0; it < (BM * CPR) / NTH; ++it) {
    const int u = it * NTH + tid, r = u / CPR, cc = u % CPR;
    const int row = m0 + r, col = n0 + cc * 8;
    if (row < np && col < np)                  // (np % 8 == 0: a chunk starting inside the plane ends inside it)
      *reinterpret_cast<uint4*>(p + (size_t)ch * csC + (size_t)row * np + col) = *reinterpret_cast<const uint4*>(Cs + r * CLD + cc * 4);
  }
#endif
}
// grid (tiles of a plane, 1, K planes), one configuration: row-major over the plane, or in groups of GRP row tiles (each group
// sweeps its columns with GRP rows at a time)
template <bool IN, class G>
__global__ void __launch_bounds__(G::NTH, 1) th16K(const __grid_constant__ CUtensorMap mx, const __grid_constant__ CUtensorMap my,
    __nv_bfloat16* __restrict__ p, int np, size_t csC, float alpha, const float* __restrict__ epi, unsigned* __restrict__ ovfp) {
#if LF_TH16_DEVICE
  extern __shared__ unsigned char smraw[];
  const int tilesN = (np + G::BN - 1) / G::BN, tilesM = (np + G::BM - 1) / G::BM, lin = (int)blockIdx.x;
  int tm, tn;
  if constexpr (G::GRP > 0) {
    const int per = G::GRP * tilesN, grp = lin / per, first = grp * G::GRP, rows = min(tilesM - first, G::GRP), in = lin - grp * per;
    tm = first + in % rows; tn = in / rows;
  } else {
    tm = lin / tilesN; tn = lin - tm * tilesN;
  }
  th16Tile<IN, G>(mx, my, p, np, csC, alpha, epi, ovfp, tm * G::BM, tn * G::BN, (int)blockIdx.z, smraw);
#endif
}
// ...and two: 128 x 256 tiles (GW) over the plane's columns but a last strip <= 128 wide, which takes 128 x 128 tiles (GN) - the wide
// tile's L2 and ldmatrix economy without its tail (1,408 = 5 x 256 + 128: no column computed twice). Grid (wide tiles + strip, 1, K)
__host__ __device__ inline void th16Split(int np, int& nW, int& strip) {   // the wide tiles' columns, and whether a 128-wide strip ends
  nW = np / 256; const int rem = np - 256 * nW;
  strip = rem > 0 && rem <= 128;
  if (rem > 128) ++nW;
}
template <bool IN, class GW, class GN>
__global__ void __launch_bounds__(GW::NTH, 1) th16MK(const __grid_constant__ CUtensorMap mx, const __grid_constant__ CUtensorMap my,
    __nv_bfloat16* __restrict__ p, int np, size_t csC, float alpha, const float* __restrict__ epi, unsigned* __restrict__ ovfp) {
#if LF_TH16_DEVICE
  static_assert(GW::NTH == GN::NTH && GW::BN == 256 && GN::BN == 128 && GW::BM == GN::BM, "th16MK: one block shape, two tiles");
  extern __shared__ unsigned char smraw[];
  int nW, strip; th16Split(np, nW, strip);
  const int lin = (int)blockIdx.x, wide = ((np + 127) / 128) * nW;
  if (lin < wide) { const int tm = lin / nW, tn = lin - tm * nW; th16Tile<IN, GW>(mx, my, p, np, csC, alpha, epi, ovfp, tm * 128, tn * 256, (int)blockIdx.z, smraw); }
  else th16Tile<IN, GN>(mx, my, p, np, csC, alpha, epi, ovfp, (lin - wide) * 128, nW * 256, (int)blockIdx.z, smraw);
#endif
}
// the overflow flag (pvHaccAcquire's form): nullptr in a capture until an eager pass has fetched it, and under PV_HACC_OFF / HOLD
// (af3.cu's f32 rerun), where the contraction stays on cuBLASLt and the planes bf16
inline unsigned* acquire() {
  if (fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD) return nullptr;
  static LF_TLS unsigned* ovf = nullptr;
  if (!ovf) {
    if (capturingNow()) return nullptr;
    ovf = fl90::pvOvfDev();
  }
  return ovf;
}
// a configuration's kernel (one tile shape, or the mixed form)
template <bool IN, class G> constexpr auto th16Kern() {
  if constexpr (G::MIX) return th16MK<IN, typename G::W, typename G::N>;
  else return th16K<IN, G>;
}
template <class G> inline unsigned th16Tiles(int np) {
  if constexpr (G::MIX) { int nW, strip; th16Split(np, nW, strip); return (unsigned)(((np + 127) / 128) * (nW + strip)); }
  else return (unsigned)(((np + G::BM - 1) / G::BM) * ((np + G::BN - 1) / G::BN));
}
// a configuration's two kernels runnable here (a build that carries sm_120 only as another card's PTX has empty kernels), attributes set
template <class G> inline bool readyCfg() {
  static LF_TLS int r = -1;
  if (r < 0) {
    if (capturingNow()) return false;
    cudaFuncAttributes fa{};
    constexpr auto ko = th16Kern<false, G>(), ki = th16Kern<true, G>();
    r = (fitsSmem(G::SMEM) && cudaFuncGetAttributes(&fa, ko) == cudaSuccess && fa.ptxVersion >= 120 &&
         cudaFuncGetAttributes(&fa, ki) == cudaSuccess && fa.ptxVersion >= 120) ? 1 : 0;
    if (r) { smemAttr(ko, (int)G::SMEM); smemAttr(ki, (int)G::SMEM); }
  }
  return r == 1;
}
inline bool ready() { return readyCfg<CfgDef>(); }
// whether this pass takes the hoisted form (asked BEFORE the input kernel: it decides the planes' type). Returns the scales, or nullptr
// (the caller's bf16 planes and cuBLASLt). Sets *ovf.
inline const float* plan(int np, size_t cs, int C, const float* lnS, const float* lnO, const half* Wp, const void* a, const void* b,
                        const void* p, unsigned** ovf) {
  if (!lfmath::allowApprox() || !haccAllowed() || ccOf() != 120) return nullptr;
  if (np < 256 || (np & 7) || cs != (size_t)np * np || C < 1 || C > 65535) return nullptr;
  if (((uintptr_t)a | (uintptr_t)b | (uintptr_t)p) & 15) return nullptr;     // (TMA's 16-byte global alignment; the epilogue's uint4)
  if (!ready()) return nullptr;
  unsigned* o = acquire();
  if (!o) return nullptr;
  const float* sc = scales(lnS, lnO, Wp, C);
  if (!sc) return nullptr;
  fl90::PV_HACC_USED = true;
  *ovf = o;
  return sc;
}
template <class G>
inline void runCfg(bool outgoing, int np, size_t cs, int K, float alpha, const half* x, const half* y, __nv_bfloat16* p,
                   const float* epi, unsigned* ovf) {
  // (built every call: a tensor map holds its operands' addresses, and a cache keyed on them would outlive a job)
  // dim 0 is the contiguous one: k outgoing (box 64 k x 128 rows), r or s incoming (box 64 wide x 64 k rows)
  const std::array<uint32_t, 3> box = outgoing ? std::array<uint32_t, 3>{ 64u, 128u, 1u } : std::array<uint32_t, 3>{ 64u, 64u, 1u };
  const CUtensorMap mx = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, x, { (uint64_t)np, (uint64_t)np, (uint64_t)K },
                                    { (uint64_t)np * 2, (uint64_t)cs * 2 }, box, CU_TENSOR_MAP_SWIZZLE_128B);
  const CUtensorMap my = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, y, { (uint64_t)np, (uint64_t)np, (uint64_t)K },
                                    { (uint64_t)np * 2, (uint64_t)cs * 2 }, box, CU_TENSOR_MAP_SWIZZLE_128B);
  const dim3 grid(th16Tiles<G>(np), 1, (unsigned)K);
  if (outgoing) th16Kern<false, G>()<<<grid, G::NTH, G::SMEM, STREAM>>>(mx, my, p, np, cs, alpha, epi, ovf);
  else th16Kern<true, G>()<<<grid, G::NTH, G::SMEM, STREAM>>>(mx, my, p, np, cs, alpha, epi, ovf);
  CK(cudaGetLastError());
}
// the contraction of K planes of f16 a, b (scaled by plan's scales) into the bf16 product. cfg: a sweep's configuration (TH16_CFGS);
// -1 the default
inline void run(bool outgoing, int np, size_t cs, int K, float alpha, const half* a, const half* b, __nv_bfloat16* p,
                const float* sc, int C, unsigned* ovf, int cfg = -1) {
  if (K < 1) return;                           // (no live plane: nothing to contract, as cuBLAS's batch of 0)
  if (K > C || (((uintptr_t)a | (uintptr_t)b | (uintptr_t)p) & 15)) { fprintf(stderr, "th16::run: K %d of %d planes, or a misaligned plane\n", K, C); lfExit(1); }
  const half* x = outgoing ? a : b;
  const half* y = outgoing ? b : a;
  const float* epi = sc + 2 * C;
  if (cfg < 0) { runCfg<CfgDef>(outgoing, np, cs, K, alpha, x, y, p, epi, ovf); return; }
#if defined(TH16_SWEEP)                        // (mb_th16h_shim's sweep alone: cf-af3 carries the default's two kernels)
#define TH16_RUN(i, ...) if (cfg == i) { using G = __VA_ARGS__;                                                             \
    if (!readyCfg<G>()) { fprintf(stderr, "th16: configuration %d not runnable\n", i); lfExit(1); }                    \
    runCfg<G>(outgoing, np, cs, K, alpha, x, y, p, epi, ovf); return; }
  TH16_CFGS(TH16_RUN)
#undef TH16_RUN
#endif
  fprintf(stderr, "th16: no configuration %d\n", cfg); lfExit(1);
}
}  // namespace th16
#endif

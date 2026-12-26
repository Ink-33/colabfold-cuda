// ESMFold2's sm_120 E4M3 triangle-product output kernel (triOut8K256):
// Consumes the pass-0 calibrated E4M3 triangle contraction prod8 [C=256][Lp*Lp] (half the DRAM bytes of BF16 prod),
// computes exact scale-invariant centerNorm (rsqrt(var(sc*x) + 1e-5 * sc^2)) with zero shared-memory bank conflicts,
// and executes triangleOutK<VST>'s 32-column FP16->FP32 MMA + register-exchanged 16-byte P16 pair update.
#pragma once
#include <cuda_fp8.h>

#ifndef LF_EF2_PROD8_SM12
// (off: FoldBench, RTX PRO 6000, --approx against the bf16 product. Acceptable interfaces, points: ESMFold2 -0.56 [-2.12, +0.61]
// over two seeds, ESMFold2-Fast -0.83 [-3.03, +0.81] over four, where the bound is -2; mean DockQ -0.003 and -0.005, inside its bound)
#define LF_EF2_PROD8_SM12 0
#endif

namespace to8sm12 {
constexpr int C = 256, WARPS = 4, R = 16 * WARPS, NTH = 32 * WARPS, NC = 32, KS = C / 16;
constexpr int LDP = R + 16;                           // 80 B = 20 32-bit words (16 B cp.async aligned; 8-lane x 4-group zero bank conflicts)
constexpr size_t STAGE = (size_t)C * NC * 2;          // 16,384 B per 32-col weight stage
constexpr size_t PS = 2 * STAGE;                      // 32,768 B (holds Ps[256][80] = 20,480 B, then reused for 2 weight stages)
constexpr size_t SMEM = PS + 2 * (size_t)R * 4 + 2 * (size_t)C * 4;  // 35,328 B (2 blocks/SM on 100 KB sm_120)
static_assert((size_t)C * LDP <= PS, "E4M3 product tile fits inside weight-stage memory");

__global__ void __launch_bounds__(NTH, 2)
triOut8K256(const __nv_fp8_e4m3* __restrict__ prod8, const float* __restrict__ cnScale,
            const float* __restrict__ cnOffset, const half* __restrict__ Woutt,
            const __nv_fp8_e4m3* __restrict__ t2, float* __restrict__ pair,
            int L, int Lp, float prodScale) {
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
  extern __shared__ __align__(16) unsigned char smem[];
  __nv_fp8_e4m3* Ps = reinterpret_cast<__nv_fp8_e4m3*>(smem);
  float* stat = reinterpret_cast<float*>(smem + PS);
  float* nsc = stat + 2 * R;
  for (int c = threadIdx.x; c < C; c += NTH) { nsc[c] = cnScale[c]; nsc[C + c] = cnOffset[c]; }
  auto Ws = [&](int s) { return reinterpret_cast<half*>(smem + s * STAGE); };

  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  const size_t plane = (size_t)Lp * Lp;
  const size_t row0 = (size_t)blockIdx.x * R;

  // 16 rows per 16-byte cp.async copy (half the loads and half the DRAM traffic of BF16 prod)
#pragma unroll
  for (int t0_ = 0; t0_ < C * (R / 16); t0_ += NTH) {
    const int t = t0_ + (int)threadIdx.x, c = t / (R / 16), r = (t % (R / 16)) * 16;
    const size_t row = row0 + r;
    cpAsync16(Ps + c * LDP + r, prod8 + (size_t)c * plane + (row < plane ? row : 0), row < plane);
  }
  cpCommit(); cpWait<0>();
  __syncthreads();

  // Conflict-free 8-lane x 4-row-group LayerNorm stats: LDP = 20 u32 words -> all 32 lanes hit 32 distinct banks.
  // Scale identity: (s*x - mean(s*x)) / sqrt(var(s*x) + 1e-5 * s^2) == (x - mean(x)) / sqrt(var(x) + 1e-5).
  const float epsScaled = 1e-5f * prodScale * prodScale;
  constexpr int W = 8, G = 32 / W;
  auto reduce = [&](float (&s)[G]) {
#pragma unroll
    for (int d = G / 2; d; d >>= 1)
#pragma unroll
      for (int j = 0; j < d; ++j) s[j] += s[j + d];
    float v = s[0];
#pragma unroll
    for (int d = W / 2; d; d >>= 1) v += __shfl_xor_sync(~0u, v, d, W);
    return v;
  };
  {
    const int r = 4 * (warp * G + lane / W);   // 4 warps * 4 groups * 4 rows = all 64 rows in one pass!
    uint32_t words[G][C / 32];
#pragma unroll
    for (int j = 0; j < G; ++j)
#pragma unroll
      for (int k = 0; k < C / 32; ++k)
        words[j][k] = *reinterpret_cast<const uint32_t*>(Ps + (lane % W + W * j + 32 * k) * LDP + r);
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      float sum[G] = {}, sq[G] = {};
#pragma unroll
      for (int j = 0; j < G; ++j)
#pragma unroll
        for (int k = 0; k < C / 32; ++k) {
          __nv_fp8_e4m3 fv; fv.__x = (__nv_fp8_storage_t)((words[j][k] >> (8 * e)) & 0xFFu);
          sum[j] += float(fv);
        }
      const float mean = reduce(sum) / (float)C;
#pragma unroll
      for (int j = 0; j < G; ++j)
#pragma unroll
        for (int k = 0; k < C / 32; ++k) {
          __nv_fp8_e4m3 fv; fv.__x = (__nv_fp8_storage_t)((words[j][k] >> (8 * e)) & 0xFFu);
          const float x = float(fv) - mean;
          sq[j] += x * x;
        }
      const float var = reduce(sq) / (float)C;
      if (lane % W == 0) { stat[r + e] = mean; stat[R + r + e] = rsqrtf(var + epsScaled); }
    }
  }
  __syncthreads();

  const int ra = warp * 16 + g, rb = ra + 8;
  const float ma = stat[ra], ia = stat[R + ra], mb = stat[rb], ib = stat[R + rb];
  auto nrm = [&](int r, float m, float inv, int k) {
    return (float(Ps[k * LDP + r]) - m) * inv * nsc[k] + nsc[C + k];
  };
  uint32_t xa[KS][4];
#pragma unroll
  for (int ks = 0; ks < KS; ++ks) {
    const int k = ks * 16 + 2 * tig;
    const half2 a0 = __floats2half2_rn(nrm(ra, ma, ia, k),     nrm(ra, ma, ia, k + 1));
    const half2 a1 = __floats2half2_rn(nrm(rb, mb, ib, k),     nrm(rb, mb, ib, k + 1));
    const half2 a2 = __floats2half2_rn(nrm(ra, ma, ia, k + 8), nrm(ra, ma, ia, k + 9));
    const half2 a3 = __floats2half2_rn(nrm(rb, mb, ib, k + 8), nrm(rb, mb, ib, k + 9));
    xa[ks][0] = asU32(a0); xa[ks][1] = asU32(a1); xa[ks][2] = asU32(a2); xa[ks][3] = asU32(a3);
  }
  __syncthreads();

  // Reuse smem[0..2*STAGE) for double-buffered 32-column FP16 weight stages (exact triangleOutK<VST> epilogue)
  auto issue = [&](int n, int st) {
    half* dst = Ws(st);
    const half* src = Woutt + (size_t)n * C * NC;
#pragma unroll
    for (int it = 0; it < (C * NC / 8) / NTH; ++it) {
      const int idx = it * NTH + (int)threadIdx.x, k = idx / (NC / 8), c = (idx % (NC / 8)) * 8;
      cpAsync16(dst + stageSw<NC>(k, c), src + (size_t)k * NC + c, true);
    }
    cpCommit();
  };
  issue(0, 0);

  const P16* pr2[2];
  const __nv_fp8_e4m3* gr2[2];
  bool live[2];
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const size_t row = row0 + warp * 16 + g + 8 * h;
    size_t pr = SIZE_MAX;
    if (row < plane) {
      const unsigned u = (unsigned)row, i = u / (unsigned)Lp, j = u - i * (unsigned)Lp;
      if (i < (unsigned)L && j < (unsigned)L) pr = (size_t)i * L + j;
    }
    live[h] = pr != SIZE_MAX;
    pr2[h] = reinterpret_cast<const P16*>(pair) + (live[h] ? pr : 0) * C + tig * 8;
    gr2[h] = t2 + (live[h] ? row : 0) * C + tig * 8;
  }

  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
  for (int n = 0; n < C / NC; ++n) {
    uint4 pw[2]; uint2 gw[2];
#pragma unroll
    for (int h = 0; h < 2; ++h)
      if (live[h]) {
        gw[h] = *reinterpret_cast<const uint2*>(gr2[h] + n * NC);
        pw[h] = *reinterpret_cast<const uint4*>(pr2[h] + n * NC);
      }
    cpWait<0>();
    __syncthreads();
    if (n + 1 < C / NC) issue(n + 1, (n & 1) ^ 1);
    const half* w = Ws(n & 1);
    float acc[4][4] = {};
    uint32_t fb[2][4];
    ldsm4t(fb[0], w + stageSw<NC>(kl, cl));
#pragma unroll
    for (int s = 0; s < 2 * KS; ++s) {
      const int cur = s & 1, m = 2 * (s & 1);
      if (s + 1 < 2 * KS) ldsm4t(fb[cur ^ 1], w + stageSw<NC>(((s + 1) >> 1) * 16 + kl, ((s + 1) & 1) * 16 + cl));
      mma16816(acc[m], xa[s >> 1], fb[cur][0], fb[cur][1]);
      mma16816(acc[m + 1], xa[s >> 1], fb[cur][2], fb[cur][3]);
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      uint32_t ov[2][4];
#pragma unroll
      for (int e = 0; e < 2; ++e) {
#pragma unroll
        for (int s = 0; s < 4; ++s) ov[e][s] = __float_as_uint(acc[s][2 * h + e]);
        triangleOutTranspose(ov[e], lane);
      }
      if (!live[h]) continue;
      const uint32_t ps[4] = {pw[h].x, pw[h].y, pw[h].z, pw[h].w};
      uint32_t o[4];
#pragma unroll
      for (int s = 0; s < 4; ++s) {
        const uint32_t gwS = s < 2 ? gw[h].x : gw[h].y;
        __nv_fp8x2_e4m3 ge; ge.__x = (__nv_fp8x2_storage_t)((gwS >> ((s & 1) * 16)) & 0xffffu);
        const float2 g2 = float2(ge);
        float2 v = p2f(*reinterpret_cast<const P162*>(&ps[s]));
        v.x += __uint_as_float(ov[0][s]) * sigmH(g2.x); v.y += __uint_as_float(ov[1][s]) * sigmH(g2.y);
        const P162 b = f2p(v.x, v.y);
        o[s] = *reinterpret_cast<const uint32_t*>(&b);
      }
      *reinterpret_cast<uint4*>(const_cast<P16*>(pr2[h]) + n * NC) = make_uint4(o[0], o[1], o[2], o[3]);
    }
  }
#else
  (void)prod8; (void)cnScale; (void)cnOffset; (void)Woutt; (void)t2; (void)pair; (void)L; (void)Lp; (void)prodScale;
  __trap();
#endif
}

inline bool ready(int Lp) {
  if ((Lp & 15) != 0) return false;
  static LF_TLS const int ptx = [] {
    cudaFuncAttributes a{};
    CK(cudaFuncGetAttributes(&a, triOut8K256));
    if (a.ptxVersion >= 80) smemAttrNamed(triOut8K256, SMEM, "triOut8K256");
    return a.ptxVersion;
  }();
  return ptx >= 80;
}

inline void run(const uint8_t* prod8, const float* sc, const float* of, const half* Wout,
                const __nv_fp8_e4m3* t2, float* pair, int L, int Lp, float prodScale) {
  const size_t plane = (size_t)Lp * Lp;
  triOut8K256<<<(unsigned)((plane + R - 1) / R), NTH, SMEM, STREAM>>>(
    reinterpret_cast<const __nv_fp8_e4m3*>(prod8), sc, of, triangleOutTiles(Wout, C, NC), t2, pair, L, Lp, prodScale);
}
}  // namespace to8sm12

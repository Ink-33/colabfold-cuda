// stattn.cuh - the single track's attention in one kernel (merge review R50; the donor's singleAttnFusedK, opus-55-opt-h100
// c5e708ff, in its base form: no cp.async fill, one 16-query group a block, no logit prefetch, no persistent grid - those were
// tuned on a GH200). The query bias, Q K^T, the pair logits and the mask, the softmax, P V and the gate, where there were
// addQBiasK, two batched GEMMs through a [heads][n][ldn] f32 score and an f16 probability, singleSoftmaxK and gateK.
// A block is one head's 16 queries; its warps split the 64-key tiles, each with its own running max, sum and P V, merged at
// the end; the head's keys and values whole in shared memory. The mask (1e9 (m - 1)), expf and the gate's sigmH are the
// unfused kernels'; the probabilities enter P V unnormalised (f16) and are divided once at the end - an order-only change.
#pragma once
namespace stattn {

__device__ __forceinline__ void mma(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}
__device__ __forceinline__ void ldsmT2(uint32_t& b0, uint32_t& b1, const half* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  const uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1}, [%2];" : "=r"(b0), "=r"(b1) : "r"(a) : "memory");
#endif
}
__device__ __forceinline__ uint32_t pack(float a, float b) {
  __half2 h = __floats2half2_rn(a, b); return *reinterpret_cast<uint32_t*>(&h);
}

// D the head width (<= 32, a multiple of 8); qkvg [n][4 Wd] (q, k, v, g; q without its bias); pl [heads][n][n] the pair
// logits; o [n][Wd], gated
template <int D>
__global__ void __launch_bounds__(256) attnK(const half* __restrict__ qkvg, const float* __restrict__ qBias,
    const float* __restrict__ pl, const float* __restrict__ seqMask, half* __restrict__ o, int n, int heads, float scale,
    float gateBias) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  constexpr int KS = D;                          // key row stride in halves: 12 words at D = 24 - the fragment loads conflict-free
  const int Wd = heads * D, ld = 4 * Wd, NW = blockDim.x >> 5, h = blockIdx.y, NP = (n + 63) & ~63;
  const size_t pairs = (size_t)n * n;
  extern __shared__ __align__(16) uint8_t sm[];
  half* Ks = reinterpret_cast<half*>(sm);                       // [NP][KS]
  half* Vs = Ks + (size_t)NP * KS;                              // [NP][KS]: rows, read transposed by ldmatrix
  float* Mw = reinterpret_cast<float*>(Vs + (size_t)NP * KS);   // [NW][16]
  float* Lw = Mw + NW * 16;                                     // [NW][16]
  float* Aw = Lw + NW * 16;                                     // [NW][16][D]
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
  for (int idx = threadIdx.x; idx < NP * (D / 8); idx += blockDim.x) {
    const int j = idx / (D / 8), c = (idx % (D / 8)) * 8;
    uint4 kv = make_uint4(0, 0, 0, 0), vv = make_uint4(0, 0, 0, 0);
    if (j < n) {
      kv = *reinterpret_cast<const uint4*>(qkvg + (size_t)j * ld + Wd + h * D + c);
      vv = *reinterpret_cast<const uint4*>(qkvg + (size_t)j * ld + 2 * Wd + h * D + c);
    }
    *reinterpret_cast<uint4*>(Ks + (size_t)j * KS + c) = kv;
    *reinterpret_cast<uint4*>(Vs + (size_t)j * KS + c) = vv;
  }
  const int i0 = blockIdx.x * 16, r0 = i0 + g, r1 = i0 + g + 8;
  auto qp = [&](int r, int c) -> uint32_t {       // (the query with its bias, rounded to f16 as addQBiasK wrote it)
    if (r >= n || c >= D) return 0u;
    const float2 f = __half22float2(*reinterpret_cast<const __half2*>(qkvg + (size_t)r * ld + h * D + c));
    return pack(f.x + __ldg(qBias + h * D + c), f.y + __ldg(qBias + h * D + c + 1));
  };
  uint32_t qa[2][4];
#pragma unroll
  for (int ks = 0; ks < 2; ++ks) {
    const int c = ks * 16 + 2 * t;
    qa[ks][0] = qp(r0, c); qa[ks][1] = qp(r1, c); qa[ks][2] = qp(r0, c + 8); qa[ks][3] = qp(r1, c + 8);
  }
  const float* pl0 = pl + (size_t)h * pairs + (size_t)min(r0, n - 1) * n;
  const float* pl1 = pl + (size_t)h * pairs + (size_t)min(r1, n - 1) * n;
  __syncthreads();
  float m0 = -INFINITY, m1 = -INFINITY, l0 = 0.f, l1 = 0.f;
  float acc[D / 8][4];
#pragma unroll
  for (int dt = 0; dt < D / 8; ++dt) acc[dt][0] = acc[dt][1] = acc[dt][2] = acc[dt][3] = 0.f;
  for (int kt = warp * 64; kt < NP; kt += NW * 64) {
    float bz[8][4];      // the pair logits and mask first: their loads in flight under Q K^T
#pragma unroll
    for (int nt = 0; nt < 8; ++nt)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        const int j = kt + nt * 8 + 2 * t + e;
        if (j < n) {
          const float mk = 1e9f * (__ldg(seqMask + j) - 1.f);
          bz[nt][e] = __ldg(pl0 + j) + mk; bz[nt][2 + e] = __ldg(pl1 + j) + mk;
        } else bz[nt][e] = bz[nt][2 + e] = -INFINITY;
      }
    float S[8][4];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      S[nt][0] = S[nt][1] = S[nt][2] = S[nt][3] = 0.f;
      const half* kr = Ks + (size_t)(kt + nt * 8 + g) * KS;
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        const int c = ks * 16 + 2 * t;
        if (ks * 16 >= D) continue;
        const uint32_t b0 = c < D ? *reinterpret_cast<const uint32_t*>(kr + c) : 0u;
        const uint32_t b1 = c + 8 < D ? *reinterpret_cast<const uint32_t*>(kr + c + 8) : 0u;
        mma(S[nt], qa[ks][0], qa[ks][1], qa[ks][2], qa[ks][3], b0, b1);
      }
    }
    float mx0 = m0, mx1 = m1;
#pragma unroll
    for (int nt = 0; nt < 8; ++nt)
#pragma unroll
      for (int e = 0; e < 2; ++e) {
        S[nt][e] = bz[nt][e] == -INFINITY ? -INFINITY : S[nt][e] * scale + bz[nt][e];
        S[nt][2 + e] = bz[nt][2 + e] == -INFINITY ? -INFINITY : S[nt][2 + e] * scale + bz[nt][2 + e];
        mx0 = fmaxf(mx0, S[nt][e]); mx1 = fmaxf(mx1, S[nt][2 + e]);
      }
    mx0 = fmaxf(mx0, __shfl_xor_sync(~0u, mx0, 1)); mx0 = fmaxf(mx0, __shfl_xor_sync(~0u, mx0, 2));
    mx1 = fmaxf(mx1, __shfl_xor_sync(~0u, mx1, 1)); mx1 = fmaxf(mx1, __shfl_xor_sync(~0u, mx1, 2));
    const float c0 = expf(m0 - mx0), c1 = expf(m1 - mx1);
    m0 = mx0; m1 = mx1; l0 *= c0; l1 *= c1;
#pragma unroll
    for (int dt = 0; dt < D / 8; ++dt) { acc[dt][0] *= c0; acc[dt][1] *= c0; acc[dt][2] *= c1; acc[dt][3] *= c1; }
    uint32_t pa[8][2];
#pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
      const float e0 = expf(S[nt][0] - m0), e1 = expf(S[nt][1] - m0), e2 = expf(S[nt][2] - m1), e3 = expf(S[nt][3] - m1);
      l0 += e0 + e1; l1 += e2 + e3;
      pa[nt][0] = pack(e0, e1); pa[nt][1] = pack(e2, e3);
    }
#pragma unroll
    for (int kk = 0; kk < 4; ++kk)
#pragma unroll
      for (int dt = 0; dt < D / 8; ++dt) {
        uint32_t b0, b1;     // (lanes 0-15 address the 16 key rows; 16-31 repeat them - ignored by x2)
        ldsmT2(b0, b1, Vs + (size_t)(kt + kk * 16 + (lane & 15)) * KS + dt * 8);
        mma(acc[dt], pa[2 * kk][0], pa[2 * kk][1], pa[2 * kk + 1][0], pa[2 * kk + 1][1], b0, b1);
      }
  }
  l0 += __shfl_xor_sync(~0u, l0, 1); l0 += __shfl_xor_sync(~0u, l0, 2);
  l1 += __shfl_xor_sync(~0u, l1, 1); l1 += __shfl_xor_sync(~0u, l1, 2);
  if (t == 0) { Mw[warp * 16 + g] = m0; Mw[warp * 16 + g + 8] = m1; Lw[warp * 16 + g] = l0; Lw[warp * 16 + g + 8] = l1; }
#pragma unroll
  for (int dt = 0; dt < D / 8; ++dt) {
    const int c = dt * 8 + 2 * t;
    Aw[(warp * 16 + g) * D + c] = acc[dt][0]; Aw[(warp * 16 + g) * D + c + 1] = acc[dt][1];
    Aw[(warp * 16 + g + 8) * D + c] = acc[dt][2]; Aw[(warp * 16 + g + 8) * D + c + 1] = acc[dt][3];
  }
  __syncthreads();
  // the merge: a thread an output pair (row, two channels), then o rounded to f16 and gated as gateK
  for (int idx = threadIdx.x; idx < 16 * (D / 2); idx += blockDim.x) {
    const int rq = idx / (D / 2), c = (idx % (D / 2)) * 2, r = i0 + rq;
    if (r >= n) continue;
    float M = -INFINITY;
    for (int w = 0; w < NW; ++w) M = fmaxf(M, Mw[w * 16 + rq]);
    float L = 0.f, a0 = 0.f, a1 = 0.f;
    for (int w = 0; w < NW; ++w) {
      const float f = Mw[w * 16 + rq] == -INFINITY ? 0.f : expf(Mw[w * 16 + rq] - M);
      L += Lw[w * 16 + rq] * f; a0 += Aw[(w * 16 + rq) * D + c] * f; a1 += Aw[(w * 16 + rq) * D + c + 1] * f;
    }
    const float inv = 1.f / L;
    const float2 ov = __half22float2(__floats2half2_rn(a0 * inv, a1 * inv));
    const float2 gv = __half22float2(*reinterpret_cast<const __half2*>(qkvg + (size_t)r * ld + 3 * Wd + h * D + c));
    *reinterpret_cast<__half2*>(o + (size_t)r * Wd + h * D + c) =
        __floats2half2_rn(ov.x * sigmH(gv.x + gateBias), ov.y * sigmH(gv.y + gateBias));
  }
#endif
}

// the dynamic shared memory: K and V padded to 64 rows, a warp's max, sum and P V (NW warps, at most 8)
inline int warps(int n) { return std::min(8, ((n + 63) & ~63) / 64); }
inline size_t smem(int n, int d) { const int NP = (n + 63) & ~63; return (size_t)2 * NP * d * sizeof(half) + (size_t)warps(n) * 16 * (2 + d) * sizeof(float); }
inline bool applies(int n, int d) { return d == 24 && ccMajor() >= 8 && fitsSmem(smem(n, d)); }
inline void run(const half* qkvg, const float* qBias, const float* pl, const float* seqMask, half* o, int n, int heads, int d,
                float gateBias) {
  const size_t sz = smem(n, d);
  if (sz > 48 * 1024) smemAttr(attnK<24>, sz);
  attnK<24><<<dim3((unsigned)((n + 15) / 16), (unsigned)heads), 32 * warps(n), sz, STREAM>>>(qkvg, qBias, pl, seqMask, o, n,
                                                                                            heads, 1.f / sqrtf((float)d), gateBias);
  CK(cudaGetLastError());
}

}  // namespace stattn

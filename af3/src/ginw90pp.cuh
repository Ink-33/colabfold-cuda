// ginw90pp.cuh - ginw90F16K256's 16-bit writer with 32-bit sums, its two consumer warpgroups taking turns (Hopper, sm_90a): the same
// normalised rows, products and sums, so the same bytes. (ginw90_tu.cu's: after ginw90.cuh.)
//
// ginw90F16K256's warpgroups hold 64 rows each and take every 256-column block together: both multiply, then both store, and the tensor
// cores wait for the stores. Here both read all 128 normalised rows, and take 128-column blocks alternately: one's products run
// while the other stores. (Not at 256 channels, Chai-1's and Protenix-2's: gin256F16W128K in turns is 2-5% faster alone, and no fold was.)
#pragma once
namespace ginw90 {
template <int C> struct LayPP {
  static constexpr int SLOT = 128 * 64 * 2, STGN = 2, NSL = C <= 320 ? 7 : C <= 384 ? 6 : C <= 448 ? 5 : 4;
  static constexpr int W_O = BM * C * 2, STAGE_O = W_O + NSL * SLOT, BAR_O = STAGE_O + NCWG * STGN * STG_BUF, SMEM = BAR_O + 256;
};
static_assert(LayPP<320>::SMEM <= 232448 && LayPP<384>::SMEM <= 232448 && LayPP<448>::SMEM <= 232448 && LayPP<512>::SMEM <= 232448, "ginw90 turns shared memory");

template <int C>
__global__ void __launch_bounds__(NTHR, 1) ginw90F16TurnK(const __grid_constant__ Params p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  using L = LayPP<C>;
  constexpr int KC = C / 64, NB = C / 32, NSL = L::NSL, STGN = L::STGN, SLOT = L::SLOT;     // (NB: 4 C columns in blocks of 128)
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t *sX = smem, *sW = smem + L::W_O, *sStage = smem + L::STAGE_O;
  uint64_t* bars = reinterpret_cast<uint64_t*>(smem + L::BAR_O);
  uint64_t *wFull = bars, *wEmpty = bars + NSL, *order = wEmpty + NSL;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int wg = __shfl_sync(0xffffffffu, tid >> 7, 0);
  const int nIter = (p.tiles - (int)blockIdx.x + (int)gridDim.x - 1) / (int)gridDim.x;
  if (tid == 0) {
    for (int s = 0; s < NSL; ++s) { mbar_init(wFull + s, 1); mbar_init(wEmpty + s, 4); }
    mbar_init(order, 4); mbar_init(order + 1, 4);
    fence_barrier_init();
    prefetch_map(&p.tm_w); prefetch_map(&p.tm_o);
    if (p.bias) { prefetch_map(&p.tm_o8); }
  }
  __syncthreads();
  if (wg == 0) {
    setmaxnreg_dec<24>();
    if (warp == 0 && lane == 0) {
      uint32_t w = 0;
      for (int t = 0; t < nIter; ++t) {
        const size_t row0 = ((size_t)blockIdx.x + (size_t)t * gridDim.x) * BM;
        const int b0 = row0 < p.wRows ? 0 : NB, b1 = p.bias ? NB + 1 : NB;
        for (int b = b0; b < b1; ++b)
          for (int kc = 0; kc < KC; ++kc, ++w) {
            const int s = w % NSL; const uint32_t u = w / NSL;
            if (u > 0) { mbar_wait(wEmpty + s, (u - 1) & 1); }
            mbar_expect(wFull + s, b == NB ? 2048u : (uint32_t)SLOT);
            tma_load_3d(sW + s * SLOT, b == NB ? &p.tm_o8 : &p.tm_w, wFull + s, 64 * kc, b == NB ? 0 : 128 * b, 0);
          }
      }
    }
    __syncwarp();
    return;
  }
  setmaxnreg_inc<240>();
  const int cw = wg - 1, wiw = warp & 3, g = lane >> 2, q = lane & 3;
  const int sg = lane >> 3, slane = lane & 7;
  const unsigned sgMask = 0xffu << (sg * 8);
  const uint32_t sX_u = smem_u32(sX), sW_u = smem_u32(sW);
  const int bar = 1 + cw;
  const bool elect = wiw == 0 && lane == 0;
  const unsigned n = (unsigned)p.n;
  uint32_t w = 0, eb = 0, item = 0, mine = 0;
  for (int t = 0; t < nIter; ++t) {
    const size_t row0 = ((size_t)blockIdx.x + (size_t)t * gridDim.x) * BM;
    const size_t wg0 = row0 + 64 * cw;
    if (t > 0) named_bar_sync(3, 256);      // (the rows are both warpgroups': written again once neither multiplies by them)

    // ---- 8-lane/row LDG.128 -> STS.128 fused bf16 LayerNorm (4 rows/warp in parallel)
    {
      const size_t base = wg0 + 16 * wiw;
#pragma unroll
      for (int u4 = 0; u4 < 16; u4 += 4) {
        const size_t qq = base + u4 + sg;
        size_t src = p.q0 + qq;
        if (p.tr) { const unsigned U = (unsigned)src, a = U / n; src = (size_t)(U - a * n) * n + a; }
        const bool ok = qq < p.rows;
        const __nv_bfloat16* rp = p.pair + src * C;
        float v[KC][8];
        float s = 0.f, ss = 0.f;
#pragma unroll
        for (int sl = 0; sl < KC; ++sl) {
          const uint4 x = ok ? __ldg(reinterpret_cast<const uint4*>(rp + sl * 64 + (slane << 3))) : make_uint4(0u, 0u, 0u, 0u);
          v[sl][0] = bflo(x.x); v[sl][1] = bfhi(x.x);
          v[sl][2] = bflo(x.y); v[sl][3] = bfhi(x.y);
          v[sl][4] = bflo(x.z); v[sl][5] = bfhi(x.z);
          v[sl][6] = bflo(x.w); v[sl][7] = bfhi(x.w);
#pragma unroll
          for (int e = 0; e < 8; ++e) { s += v[sl][e]; ss = fmaf(v[sl][e], v[sl][e], ss); }
        }
#pragma unroll
        for (int o = 4; o; o >>= 1) {
          s += __shfl_xor_sync(sgMask, s, o);
          ss += __shfl_xor_sync(sgMask, ss, o);
        }
        const float mean = s * (1.f / C);
        const float r = rsqrtf(fmaxf(ss * (1.f / C) - mean * mean, 0.f) + 1e-5f);
        const float nmr = -mean * r;
        const uint32_t trow = (uint32_t)(64 * cw + 16 * wiw + u4 + sg);
        const uint32_t off = swz128(trow, (uint32_t)(slane << 4));
#pragma unroll
        for (int sl = 0; sl < KC; ++sl) {
          const int ch = sl * 64 + (slane << 3);
          const float4 g0 = __ldg(reinterpret_cast<const float4*>(p.gamma + ch));
          const float4 g1 = __ldg(reinterpret_cast<const float4*>(p.gamma + ch + 4));
          const float4 b0 = __ldg(reinterpret_cast<const float4*>(p.beta + ch));
          const float4 b1 = __ldg(reinterpret_cast<const float4*>(p.beta + ch + 4));
          const uint32_t h0 = pack_h2(fmaf(fmaf(v[sl][0], r, nmr), g0.x, b0.x), fmaf(fmaf(v[sl][1], r, nmr), g0.y, b0.y));
          const uint32_t h1 = pack_h2(fmaf(fmaf(v[sl][2], r, nmr), g0.z, b0.z), fmaf(fmaf(v[sl][3], r, nmr), g0.w, b0.w));
          const uint32_t h2 = pack_h2(fmaf(fmaf(v[sl][4], r, nmr), g1.x, b1.x), fmaf(fmaf(v[sl][5], r, nmr), g1.y, b1.y));
          const uint32_t h3 = pack_h2(fmaf(fmaf(v[sl][6], r, nmr), g1.z, b1.z), fmaf(fmaf(v[sl][7], r, nmr), g1.w, b1.w));
          asm volatile("st.shared.v4.b32 [%0], {%1,%2,%3,%4};\n"
                       :: "r"(sX_u + (uint32_t)sl * 16384u + off), "r"(h0), "r"(h1), "r"(h2), "r"(h3) : "memory");
        }
      }
    }
    fence_proxy_async();
    named_bar_sync(3, 256);

    // a block's products over all the channels: `one` is a 64-channel slab's, with the sums' start or without
    auto products = [&](auto one) {
      mbar_wait(order + cw, (mine & 1) ^ (cw == 0 ? 1u : 0u));
#pragma unroll
      for (int kc = 0; kc < KC; ++kc) {
        const int s = (w + kc) % NSL;
        mbar_wait(wFull + s, ((w + kc) / NSL) & 1);
        wgmma_fence();
        one(kc, sW_u + (uint32_t)(s * SLOT));
        wgmma_commit();
        if (kc) {
          wgmma_wait1();
          __syncwarp();
          if (lane == 0) { mbar_arrive(wEmpty + (w + kc - 1) % NSL); }
        }
      }
      if (lane == 0) { mbar_arrive(order + (1 - cw)); }
      wgmma_wait0();
      __syncwarp();
      if (lane == 0) { mbar_arrive(wEmpty + (w + KC - 1) % NSL); }
      ++mine;
    };
    const int b0 = row0 < p.wRows ? 0 : NB, b1 = p.bias ? NB + 1 : NB;
#pragma unroll 1
    for (int b = b0; b < b1; ++b, ++item, w += KC) {
      if ((int)(item & 1) != cw) continue;
      if (b < NB) {
        float a0[64], a1[64];
        products([&](int kc, uint32_t wa) {
          const uint64_t dx0 = smem_desc128(sX_u + (uint32_t)(kc * 16384)), dx1 = smem_desc128(sX_u + (uint32_t)(kc * 16384 + 8192)), dw = smem_desc128(wa);
          if (kc == 0) { chunk128f16<1>(a0, dx0, dw); chunk128f16<1>(a1, dx1, dw); }
          else         { chunk128f16<0>(a0, dx0, dw); chunk128f16<0>(a1, dx1, dw); }
        });
#pragma unroll
        for (int i = 0; i < 64; ++i) { asm volatile("" : "+f"(a0[i]), "+f"(a1[i]) :: "memory"); }
        const int mtx = lane >> 3, srow = 16 * wiw + (lane & 7) + 8 * (mtx & 1);
        const uint32_t sw = (uint32_t)(srow & 7);
#pragma unroll
        for (int h = 0; h < 4; ++h) {
          const int ch = h & 1, col0 = 128 * b + 64 * ch;
          const float (&acc)[64] = h < 2 ? a0 : a1;
          const bool gate = (p.qb != nullptr) && (col0 >= 3 * C);
          const int gateOff = col0 - 3 * C;
          const float m = (col0 >= 2 * C && col0 < 3 * C) ? p.vs : 1.f;
          uint8_t* sbuf = sStage + (cw * STGN + (eb % STGN)) * STG_BUF;
          ++eb;
          const uint32_t sb_u = smem_u32(sbuf);
          uint32_t hA[8], hB[8];
#pragma unroll
          for (int c = 0; c < 8; ++c) {
            const int cc = 8 * ch + c;
            float f0 = 0.f, f1 = 0.f;
            if (gate) {
              const float2 bv = __ldg(reinterpret_cast<const float2*>(p.qb + gateOff + 8 * c + 2 * q));
              f0 = bv.x; f1 = bv.y;
            }
            hA[c] = pack_h2(fmaf(acc[4 * cc], m, f0), fmaf(acc[4 * cc + 1], m, f1));
            hB[c] = pack_h2(fmaf(acc[4 * cc + 2], m, f0), fmaf(acc[4 * cc + 3], m, f1));
          }
          if (elect) { tma_wait_read1(); }
          named_bar_sync(bar, 128);
#pragma unroll
          for (int c2 = 0; c2 < 4; ++c2) {
            const uint32_t gran = (uint32_t)(2 * c2 + (mtx >> 1));
            stsm_x4(sb_u + (uint32_t)srow * 128u + ((gran ^ sw) << 4), hA[2 * c2], hB[2 * c2], hA[2 * c2 + 1], hB[2 * c2 + 1]);
          }
          fence_proxy_async();
          named_bar_sync(bar, 128);
          if (elect) { tma_store_3d(&p.tm_o, sbuf, col0, (int)(row0 + 64 * (h >> 1)), 0); tma_commit(); }
        }
      } else {
        float a0[8], a1[8];
        products([&](int kc, uint32_t wa) {
          const uint64_t dx0 = smem_desc128(sX_u + (uint32_t)(kc * 16384)), dx1 = smem_desc128(sX_u + (uint32_t)(kc * 16384 + 8192)), dw = smem_desc128(wa);
          if (kc == 0) { chunk16f16<1>(a0, dx0, dw); chunk16f16<1>(a1, dx1, dw); }
          else         { chunk16f16<0>(a0, dx0, dw); chunk16f16<0>(a1, dx1, dw); }
        });
#pragma unroll
        for (int i = 0; i < 8; ++i) { asm volatile("" : "+f"(a0[i]), "+f"(a1[i]) :: "memory"); }
        constexpr float L2E = 1.4426950408889634f;
#pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
          const float (&acc)[8] = rr < 2 ? a0 : a1;
          const size_t row = row0 + 64 * (rr >> 1) + 16 * wiw + g + 8 * (rr & 1);
          if (row >= p.rows) { continue; }
          const unsigned Q = (unsigned)(p.q0 + row), qa = Q / n, qb_ = Q - qa * n;
          const unsigned a = p.tr ? qb_ : qa, b_ = p.tr ? qa : qb_;
          const size_t i = p.swap ? b_ : a, jj = p.swap ? a : b_;
#pragma unroll
          for (int c = 0; c < 2; ++c) {
#pragma unroll
            for (int e = 0; e < 2; ++e) {
              const int h = 8 * c + 2 * q + e;
              if (h < p.heads) { p.bias[((size_t)h * n + i) * p.stride + jj] = __float2half(L2E * acc[4 * c + 2 * (rr & 1) + e]); }
            }
          }
        }
      }
    }
  }
  if (elect) tma_wait_all();
#else
  if (threadIdx.x == 0) __trap();
#endif
}

void launchF16TurnTU(int C, unsigned grid, const Params& p, cudaStream_t stream) {
  auto go = [&](auto cTag) {
    constexpr int CC = decltype(cTag)::value;
    static LF_TLS bool a = false;
    lf_tu::setSmemOnce(ginw90F16TurnK<CC>, a, (size_t)LayPP<CC>::SMEM, "ginw90::ginw90F16TurnK<C>");
    ginw90F16TurnK<CC><<<grid, NTHR, LayPP<CC>::SMEM, stream>>>(p);
  };
  if (C == 320) go(std::integral_constant<int, 320>{});
  else if (C == 384) go(std::integral_constant<int, 384>{});
  else if (C == 448) go(std::integral_constant<int, 448>{});
  else go(std::integral_constant<int, 512>{});
}
}  // namespace ginw90

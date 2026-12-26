// The denoiser's FP8 output and down projections on Hopper: C = X @ W^T, X [M][K] and W [768][K] e4m3, C [M][768] f16, f32 sums.
// From WARP's opus-55-opt-h100 (e149e7ab, fp8ZeroYTileK and its launchers), one kernel for every tile shape.
//
// W's output rows are packed permuted inside each 32 (zy8SrcRow, denoisegemm90.cuh), so the eight columns a lane of a quad holds in its wgmma registers
// are eight neighbours in memory: the epilogue is one 16-byte store a group, no shuffles, no shared memory. The weights are read
// before the wait on the kernel ahead, and a stage is handed back by its own barrier instead of a block-wide sync.
// Same products in the same order as the K-major forms in denoisegemm90.cuh: the same bytes.
//
// Included by denoisegemm90_tu.cu only (the launchers use that unit's stream).
#pragma once
namespace zy8 {
using namespace dgemm90;

struct P {
  CUtensorMap tmX, tmW;
  half* out;
  const uint8_t* warm;   // a byte of the weights, read ahead of the wait: this kernel's first global access is otherwise its last step
  int M, N, nFast;
  float alpha;
  const float *xSc, *wSc;   // SC: a scale a row of X (the kernel ahead writes it) and one a column of W, in place of alpha
};

template <int NW, int BN, int ST, int K, bool SC>
__global__ void __launch_bounds__(128 * NW, 1) outK(const __grid_constant__ P p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  static_assert(BN == 64 || BN == 96 || BN == 192 || BN == 256, "zy8 BN");
  constexpr int BM = 64 * NW, BK = 128, AB = BM * BK, BB = BN * BK, SB = AB + BB, CH = K / BK, PRE = NW == 1 ? 2 : 1;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sm + ST * AB;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + ST * SB);
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  const int m0 = (int)(p.nFast ? blockIdx.y : blockIdx.x) * BM, n0 = (int)(p.nFast ? blockIdx.x : blockIdx.y) * BN;
  constexpr int HB = BN > 128 ? BN / 2 : BN, HA = BM > 128 ? BM / 2 : BM;          // rows of one TMA box
  auto loadB = [&](int s, int ch) {
    tma_load_2d(sB + s * BB, &p.tmW, bars + s, ch * BK, n0);
    if constexpr (HB < BN) tma_load_2d(sB + s * BB + HB * BK, &p.tmW, bars + s, ch * BK, n0 + HB);
  };
  auto loadA = [&](int s, int ch) {
    tma_load_2d(sA + s * AB, &p.tmX, bars + s, ch * BK, m0);
    if constexpr (HA < BM) tma_load_2d(sA + s * AB + HA * BK, &p.tmX, bars + s, ch * BK, m0 + HA);
  };

  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.tmX), "l"(&p.tmW));
#pragma unroll
    for (int s = 0; s < ST; ++s) mbar_init(bars + s, 1);
    if constexpr (NW > 1) {
#pragma unroll
      for (int s = 0; s < ST; ++s) mbar_init(bars + ST + s, 4 * NW);
    }
    fence_barrier_init();
#pragma unroll
    for (int s = 0; s < PRE; ++s) { mbar_expect(bars + s, SB); loadB(s, s); }
  }
  static_assert((NW > 1 ? 2 : 1) * ST * 8 <= 96, "zy8 spare word");
  float* sSc = reinterpret_cast<float*>(sm + ST * SB + 128);
  if constexpr (SC) { for (int i = tid; i < BN; i += 128 * NW) sSc[i] = __ldg(p.wSc + n0 + i); }
  if (tid == 128 * NW - 1) {                       // the constant bank's epilogue lines, fetched while the kernel ahead still runs
    uint32_t w, t = (uint32_t)p.M;
    asm volatile("ld.global.u8 %0, [%1];\n" : "=r"(w) : "l"(p.warm) : "memory");
    t ^= w;
    asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(smem_u32(sm) + (uint32_t)(ST * SB + 96)), "r"(t) : "memory");
  }
  PDL_WAIT();
  PDL_TRIGGER();
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < PRE; ++s) loadA(s, s);
#pragma unroll
    for (int s = PRE; s < ST; ++s)
      if (s < CH) { mbar_expect(bars + s, SB); loadB(s, s); loadA(s, s); }
  }
  __syncthreads();

  const uint64_t dA0 = desc_sw128(smem_u32(sA) + (uint32_t)wg * (uint32_t)(64 * BK)), dB0 = desc_sw128(smem_u32(sB));
  constexpr bool TWO = BN == 256;                  // two n128 products: a 256-column one leaves too few registers
  float acc[TWO ? 64 : BN / 2], acc1[TWO ? 64 : 1];
  auto mma4 = [&](auto sdTag, uint64_t dA, uint64_t dB) {
    constexpr int SD = decltype(sdTag)::value;
    wgmma_fence();
    if constexpr (BN == 64) {
      wgmma_fp8_n64<SD>(acc, dA, dB);             wgmma_fp8_n64<1>(acc, dA + 2ull, dB + 2ull);
      wgmma_fp8_n64<1>(acc, dA + 4ull, dB + 4ull); wgmma_fp8_n64<1>(acc, dA + 6ull, dB + 6ull);
    } else if constexpr (BN == 96) {
      wgmma_fp8_n96<SD>(acc, dA, dB);             wgmma_fp8_n96<1>(acc, dA + 2ull, dB + 2ull);
      wgmma_fp8_n96<1>(acc, dA + 4ull, dB + 4ull); wgmma_fp8_n96<1>(acc, dA + 6ull, dB + 6ull);
    } else if constexpr (BN == 192) {
      wgmma_fp8_n192<SD>(acc, dA, dB);             wgmma_fp8_n192<1>(acc, dA + 2ull, dB + 2ull);
      wgmma_fp8_n192<1>(acc, dA + 4ull, dB + 4ull); wgmma_fp8_n192<1>(acc, dA + 6ull, dB + 6ull);
    } else {
      const uint64_t dB1 = dB + (uint64_t)((128u * BK) >> 4);
      wgmma_fp8_n128<SD>(acc, dA, dB);             wgmma_fp8_n128<SD>(acc1, dA, dB1);
      wgmma_fp8_n128<1>(acc, dA + 2ull, dB + 2ull); wgmma_fp8_n128<1>(acc1, dA + 2ull, dB1 + 2ull);
      wgmma_fp8_n128<1>(acc, dA + 4ull, dB + 4ull); wgmma_fp8_n128<1>(acc1, dA + 4ull, dB1 + 4ull);
      wgmma_fp8_n128<1>(acc, dA + 6ull, dB + 6ull); wgmma_fp8_n128<1>(acc1, dA + 6ull, dB1 + 6ull);
    }
    wgmma_commit();
  };
  mbar_wait(bars, 0);
  mma4(std::integral_constant<int, 0>{}, dA0, dB0);
  auto step = [&](int ch) {
    const int cur = ch % ST, old = ch - 1, nxt = old + ST;
    mbar_wait(bars + cur, (ch / ST) & 1);
    mma4(std::integral_constant<int, 1>{}, dA0 + (uint64_t)(cur * (AB >> 4)), dB0 + (uint64_t)(cur * (BB >> 4)));
    if (nxt < CH) {
      const int rs = old % ST;
      wgmma_wait<1>();                             // this warpgroup is done with stage rs
      if constexpr (NW > 1) { if (lane == 0) mbar_arrive_cta(bars + ST + rs); }
      if (tid == 0) {
        if constexpr (NW > 1) mbar_wait(bars + ST + rs, (uint32_t)(old / ST) & 1u);
        mbar_expect(bars + rs, SB);
        loadB(rs, nxt);
        loadA(rs, nxt);
      }
    }
  };
  if constexpr (CH <= 6) {
#pragma unroll
    for (int ch = 1; ch < CH; ++ch) step(ch);
  } else {
#pragma unroll 4
    for (int ch = 1; ch < CH; ++ch) step(ch);
  }
  wgmma_wait<0>();

  const float al = p.alpha;
  const int g = lane >> 2, tig = lane & 3, r0 = m0 + wg * 64 + wiw * 16 + g;
  auto store = [&](const float* a, half* dst, int o, const float* sc, float sx) {
#pragma unroll
    for (int gg = 0; gg < (TWO ? 4 : BN / 32); ++gg) {
      const int b = gg * 16 + o;
      if constexpr (SC) {
        const float4 w0 = *reinterpret_cast<const float4*>(sc + gg * 32), w1 = *reinterpret_cast<const float4*>(sc + gg * 32 + 4);
        *reinterpret_cast<uint4*>(dst + gg * 32) = make_uint4(pack_h2(a[b] * (w0.x * sx), a[b + 1] * (w0.y * sx)),
                                                              pack_h2(a[b + 4] * (w0.z * sx), a[b + 5] * (w0.w * sx)),
                                                              pack_h2(a[b + 8] * (w1.x * sx), a[b + 9] * (w1.y * sx)),
                                                              pack_h2(a[b + 12] * (w1.z * sx), a[b + 13] * (w1.w * sx)));
      } else
      *reinterpret_cast<uint4*>(dst + gg * 32) = make_uint4(pack_h2(a[b] * al, a[b + 1] * al), pack_h2(a[b + 4] * al, a[b + 5] * al),
                                                            pack_h2(a[b + 8] * al, a[b + 9] * al), pack_h2(a[b + 12] * al, a[b + 13] * al));
    }
  };
#pragma unroll
  for (int side = 0; side < 2; ++side) {
    const int row = r0 + 8 * side;
    if (row < p.M) {
      half* dst = p.out + (size_t)row * p.N + n0 + tig * 8;
      const float sx = SC ? p.xSc[row] : 0.f;
      store(acc, dst, 2 * side, sSc + tig * 8, sx);
      if constexpr (TWO) store(acc1, dst + 128, 2 * side, sSc + 128 + tig * 8, sx);
    }
  }
#endif
}

template <int NW, int BN, int ST, int K, bool SC = false>
inline void launch(const uint8_t* x8, const uint8_t* w8, half* out, int M, float alpha, int N = 768, const float* xSc = nullptr, const float* wSc = nullptr) {
  constexpr int BM = 64 * NW, smem = ST * (BM + BN) * 128 + 128 + (SC ? BN * 4 : 0);
  static_assert(smem <= 232448, "zy8 smem");
  static LF_TLS bool attr = false;
  if (!attr) { CK(cudaFuncSetAttribute(outK<NW, BN, ST, K, SC>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attr = true; }
  P p{};
  makeMap2D(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_UINT8, x8, K, M, (size_t)K, 128, BM > 128 ? BM / 2 : BM);
  makeMap2D(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_UINT8, w8, K, N, (size_t)K, 128, BN > 128 ? BN / 2 : BN);
  p.out = out; p.warm = w8; p.M = M; p.N = N; p.alpha = alpha; p.xSc = xSc; p.wSc = wSc;
  const unsigned mt = (unsigned)((M + BM - 1) / BM), nt = (unsigned)(N / BN);
  p.nFast = !SC && M > N && (nt & 1u);
  if (p.nFast) pdlLaunch(outK<NW, BN, ST, K, SC>, dim3(nt, mt), dim3(128 * NW), smem, p);
  else clusterLaunch2D(outK<NW, BN, ST, K, SC>, dim3(mt, nt), dim3(128 * NW), smem, 1, (nt & 1u) ? 1 : 2, true, p);
}

// The Q, K, V and G projection, [M][3072] in one launch, with a scale a row of X and one a column of W: the smallest tile that gives
// every tile its own SM (the caller has asked zy8QkvTakes: the largest one does). The same bytes as qkvAllE8_144WsPersistK.
inline void runQkv(const uint8_t* x8, const uint8_t* w8, const float* xSc, const float* wSc, half* out, int M, int sms) {
  const int m64 = (M + 63) / 64, m128 = (M + 127) / 128, m192 = (M + 191) / 192;
  if (m64 * 32 <= sms)       launch<1, 96, 4, 768, true>(x8, w8, out, M, 1.f, 3072, xSc, wSc);
  else if (m64 * 16 <= sms)  launch<1, 192, 4, 768, true>(x8, w8, out, M, 1.f, 3072, xSc, wSc);
  else if (m128 * 16 <= sms) launch<2, 192, 4, 768, true>(x8, w8, out, M, 1.f, 3072, xSc, wSc);
  else if (m192 * 16 <= sms) launch<3, 192, 4, 768, true>(x8, w8, out, M, 1.f, 3072, xSc, wSc);
  else                       launch<4, 192, 4, 768, true>(x8, w8, out, M, 1.f, 3072, xSc, wSc);
}

// The 16-bit Q, K, V and G projection in the same shape (WARP's f16Tile192ZeroYK and f16Tile192x256_3WgZeroYK, e149e7ab): X [M][768] and
// W [3072][768] f16, W's rows permuted inside each 32 (kMajor<true>), 64 of K a stage. HACC: f16 sums, else f32: in both the
// products and their order are those of f16CtK and launchF16ZeroY192, so the bytes are too.
template <int NW, int BN, int ST, bool HACC>
__global__ void __launch_bounds__(128 * NW, 1) qkv16K(const __grid_constant__ P p) {
#if defined(__CUDA_ARCH_FEAT_SM90_ALL)
  constexpr int BM = 64 * NW, BK = 64, AB = BM * BK * 2, BB = BN * BK * 2, SB = AB + BB, CH = 768 / BK, PRE = NW == 1 ? 2 : 1;
  extern __shared__ __align__(1024) uint8_t sm[];
  uint8_t* sA = sm;
  uint8_t* sB = sm + ST * AB;
  uint64_t* bars = reinterpret_cast<uint64_t*>(sm + ST * SB);
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  const int m0 = (int)blockIdx.x * BM, n0 = (int)blockIdx.y * BN;
  constexpr int HB = BN > 128 ? BN / 2 : BN, HA = BM > 128 ? BM / 2 : BM;
  auto loadB = [&](int s, int ch) {
    tma_load_2d(sB + s * BB, &p.tmW, bars + s, ch * BK, n0);
    if constexpr (HB < BN) tma_load_2d(sB + s * BB + HB * BK * 2, &p.tmW, bars + s, ch * BK, n0 + HB);
  };
  auto loadA = [&](int s, int ch) {
    tma_load_2d(sA + s * AB, &p.tmX, bars + s, ch * BK, m0);
    if constexpr (HA < BM) tma_load_2d(sA + s * AB + HA * BK * 2, &p.tmX, bars + s, ch * BK, m0 + HA);
  };
  if (tid == 0) {
    asm volatile("prefetch.tensormap [%0];\n prefetch.tensormap [%1];\n" :: "l"(&p.tmX), "l"(&p.tmW));
#pragma unroll
    for (int s = 0; s < ST; ++s) mbar_init(bars + s, 1);
    if constexpr (NW > 1) {
#pragma unroll
      for (int s = 0; s < ST; ++s) mbar_init(bars + ST + s, 4 * NW);
    }
    fence_barrier_init();
#pragma unroll
    for (int s = 0; s < PRE; ++s) { mbar_expect(bars + s, SB); loadB(s, s); }
  }
  static_assert((NW > 1 ? 2 : 1) * ST * 8 <= 96, "qkv16 spare word");
  if (tid == 128 * NW - 1) {
    uint32_t w, t = (uint32_t)p.M;
    asm volatile("ld.global.u8 %0, [%1];\n" : "=r"(w) : "l"(p.warm) : "memory");
    t ^= w;
    asm volatile("st.shared.u32 [%0], %1;\n" :: "r"(smem_u32(sm) + (uint32_t)(ST * SB + 96)), "r"(t) : "memory");
  }
  PDL_WAIT();
  PDL_TRIGGER();
  if (tid == 0) {
#pragma unroll
    for (int s = 0; s < PRE; ++s) loadA(s, s);
#pragma unroll
    for (int s = PRE; s < ST; ++s) { mbar_expect(bars + s, SB); loadB(s, s); loadA(s, s); }
  }
  __syncthreads();

  const uint64_t dA0 = desc_sw128(smem_u32(sA) + (uint32_t)wg * (uint32_t)(64 * BK * 2)), dB0 = desc_sw128(smem_u32(sB));
  std::conditional_t<HACC, uint32_t[BN / 4], float[BN / 2]> acc;
  auto mma4 = [&](auto sdTag, uint64_t dA, uint64_t dB) {
    constexpr int SD = decltype(sdTag)::value;
    wgmma_fence();
    auto one = [&](auto sd, uint64_t o) {
      constexpr int D = decltype(sd)::value;
      if constexpr (HACC) {
        if constexpr (BN == 96) wgmma_f16h_n96<D>(acc, dA + o, dB + o);
        else if constexpr (BN == 192) wgmma_f16h_n192<D>(acc, dA + o, dB + o);
        else wgmma_f16h_n256<D>(acc, dA + o, dB + o);
      } else {
        if constexpr (BN == 96) wgmma_f16_n96<D>(acc, dA + o, dB + o);
        else if constexpr (BN == 192) wgmma_f16_n192<D>(acc, dA + o, dB + o);
        else wgmma_f16_n256<D>(acc, dA + o, dB + o);
      }
    };
    one(std::integral_constant<int, SD>{}, 0ull);
    one(std::integral_constant<int, 1>{}, 2ull);
    one(std::integral_constant<int, 1>{}, 4ull);
    one(std::integral_constant<int, 1>{}, 6ull);
    wgmma_commit();
  };
  mbar_wait(bars, 0);
  mma4(std::integral_constant<int, 0>{}, dA0, dB0);
  auto step = [&](int ch) {
    const int cur = ch % ST, old = ch - 1, nxt = old + ST;
    mbar_wait(bars + cur, (ch / ST) & 1);
    mma4(std::integral_constant<int, 1>{}, dA0 + (uint64_t)(cur * (AB >> 4)), dB0 + (uint64_t)(cur * (BB >> 4)));
    if (nxt < CH) {
      const int rs = old % ST;
      wgmma_wait<1>();
      if constexpr (NW > 1) { if (lane == 0) mbar_arrive_cta(bars + ST + rs); }
      if (tid == 0) {
        if constexpr (NW > 1) mbar_wait(bars + ST + rs, (uint32_t)(old / ST) & 1u);
        mbar_expect(bars + rs, SB);
        loadB(rs, nxt);
        loadA(rs, nxt);
      }
    }
  };
#pragma unroll 4
  for (int ch = 1; ch < CH; ++ch) step(ch);
  wgmma_wait<0>();

  const int g = lane >> 2, tig = lane & 3, r0 = m0 + wg * 64 + wiw * 16 + g;
#pragma unroll
  for (int side = 0; side < 2; ++side) {
    const int row = r0 + 8 * side;
    if (row < p.M) {
      half* dst = p.out + (size_t)row * p.N + n0 + tig * 8;
#pragma unroll
      for (int gg = 0; gg < BN / 32; ++gg) {
        uint4 v;
        if constexpr (HACC) {
          const uint32_t* a = acc + gg * 8 + side;
          v = make_uint4(a[0], a[2], a[4], a[6]);
        } else {
          const float* a = acc + gg * 16 + 2 * side;
          v = make_uint4(pack_h2(a[0], a[1]), pack_h2(a[4], a[5]), pack_h2(a[8], a[9]), pack_h2(a[12], a[13]));
        }
        *reinterpret_cast<uint4*>(dst + gg * 32) = v;
      }
    }
  }
#endif
}

template <int NW, int BN, int ST, bool HACC>
inline void launchQkv16(const half* x, const half* w, half* out, int M) {
  constexpr int BM = 64 * NW, smem = ST * (BM + BN) * 128 + 128, K = 768, N = 3072;
  static_assert(smem <= 232448, "qkv16 smem");
  static LF_TLS bool attr = false;
  if (!attr) { CK(cudaFuncSetAttribute(qkv16K<NW, BN, ST, HACC>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem)); attr = true; }
  P p{};
  makeMap2D(&p.tmX, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, x, K, M, (size_t)K * 2, 64, BM > 128 ? BM / 2 : BM);
  makeMap2D(&p.tmW, CU_TENSOR_MAP_DATA_TYPE_FLOAT16, w, K, N, (size_t)K * 2, 64, BN > 128 ? BN / 2 : BN);
  p.out = out; p.warm = reinterpret_cast<const uint8_t*>(w); p.M = M; p.N = N;
  pdlLaunch(qkv16K<NW, BN, ST, HACC>, dim3((unsigned)((M + BM - 1) / BM), (unsigned)(N / BN)), dim3(128 * NW), smem, p);
}
// (the caller has asked qkv16Takes: the largest tile gives every tile its own SM)
template <bool HACC>
inline void runQkv16(const half* x, const half* w, half* out, int M, int sms) {
  const int m64 = (M + 63) / 64, m128 = (M + 127) / 128, m192 = (M + 191) / 192;
  if (m64 * 32 <= sms)       launchQkv16<1, 96, 6, HACC>(x, w, out, M);
  else if (m64 * 16 <= sms)  launchQkv16<1, 192, 5, HACC>(x, w, out, M);
  else if (m128 * 16 <= sms) launchQkv16<2, 192, 4, HACC>(x, w, out, M);
  else if (m192 * 16 <= sms) launchQkv16<3, 192, 4, HACC>(x, w, out, M);
  else                       launchQkv16<3, 256, 4, HACC>(x, w, out, M);
}

// The smallest tile that still gives every tile its own SM (the caller has asked fits(): the largest one does)
template <int K>
inline void run(const uint8_t* x8, const uint8_t* w8, half* out, int M, float alpha, int sms) {
  const int m64 = (M + 63) / 64, m128 = (M + 127) / 128, m192 = (M + 191) / 192, m256 = (M + 255) / 256;
  if (m64 * 8 <= sms)       launch<1, 96, K == 768 ? 7 : 6, K>(x8, w8, out, M, alpha);
  else if (m128 * 12 <= sms) launch<2, 64, 6, K>(x8, w8, out, M, alpha);
  else if (m128 * 8 <= sms) launch<2, 96, 5, K>(x8, w8, out, M, alpha);
  else if (m192 * 8 <= sms) launch<3, 96, 6, K>(x8, w8, out, M, alpha);
  else if (m128 * 4 <= sms) launch<2, 192, 5, K>(x8, w8, out, M, alpha);
  else if (m128 * 3 <= sms) launch<2, 256, 4, K>(x8, w8, out, M, alpha);
  else if (m192 * 4 <= sms) launch<3, 192, 4, K>(x8, w8, out, M, alpha);
  else if (m256 * 4 <= sms) launch<4, 192, 4, K>(x8, w8, out, M, alpha);
  else                      launch<3, 256, 4, K>(x8, w8, out, M, alpha);
}
}  // namespace zy8

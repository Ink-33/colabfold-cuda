// s2q80_tu.cu - Dedicated TU for BioEmu-2 Ampere (sm_80..sm_87) packed-weight s2qAtomSwigluK kernels.
// Compiles cleanly on sm_75, sm_80..sm_87, sm_89, sm_90a, sm_100a, sm_120a (empty stubs outside [800, 890)).
#include "s2q80.h"
#if LF_BE2_S2Q_SM80

namespace be2_s2q80 {

#if defined(__CUDA_ARCH__) && ((__CUDA_ARCH__ >= 800 && __CUDA_ARCH__ < 890) || \
    (LF_BE2_S2Q_SM89 && (__CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 1200)))
#define LF_BE2_S2Q_SM80_DEV 1
static __global__ void __launch_bounds__(32) s2q80ProbeK() {}
#else
#define LF_BE2_S2Q_SM80_DEV 0
static __global__ void s2q80ProbeK() {}
#endif

constexpr size_t SMEM_V1 = (((size_t)2 * 128 * 64 * sizeof(half) +
                             (size_t)2 * 128 * 64 * sizeof(half) +
                             (size_t)128 * 16 + 127u) / 128u) * 128u;  // 67,584 B
constexpr size_t SMEM_V5 = (((size_t)128 * 128 * sizeof(half) +
                             (size_t)2 * 64 * 64 * sizeof(half) +
                             (size_t)64 * 8 + 127u) / 128u) * 128u;    // 49,664 B
#if LF_BE2_S2Q_BM32
constexpr size_t SMEM_V5_BM32 = (((size_t)128 * 128 * sizeof(half) +
                                  (size_t)2 * 32 * 64 * sizeof(half) +
                                  (size_t)32 * 8 + 127u) / 128u) * 128u;  // 41,216 B
#endif

#if LF_BE2_S2Q_SM80_DEV

__device__ __forceinline__ float fastSigm(float x) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
  return 0.5f * t + 0.5f;
}

__device__ __forceinline__ float fastSiluF(float x) { return x * fastSigm(x); }

__device__ __forceinline__ void divModRow(size_t r, int d, size_t& q, size_t& rem) {
  if (r <= UINT32_MAX) {
    unsigned ur = (unsigned)r, ud = (unsigned)d;
    unsigned uq = ur / ud;
    q = uq;
    rem = ur - uq * ud;
  } else {
    q = r / (size_t)d;
    rem = r - q * (size_t)d;
  }
}

__device__ __forceinline__ void ldsm4(uint32_t* r, const void* p) {
  uint32_t a = (uint32_t)__cvta_generic_to_shared(p);
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
               : "r"(a)
               : "memory");
}

__device__ __forceinline__ void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void cpAsync16(void* dst, const void* src, bool live) {
  uint32_t d = (uint32_t)__cvta_generic_to_shared(dst);
  int sz = live ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
               :: "r"(d), "l"(src), "r"(sz) : "memory");
}

__device__ __forceinline__ void cpCommit() {
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N_WAIT>
__device__ __forceinline__ void cpWait() {
  asm volatile("cp.async.wait_group %0;\n" :: "n"(N_WAIT) : "memory");
}

// Conflict-free XOR swizzle for BK=64 (8 x 16B chunks per row).
__device__ __forceinline__ int swz64(int r, int c) {
  return r * 64 + (c ^ (((r & 3) << 4) | ((r & 4) << 1)));
}

// Bit-exact match to stock be2::s2qAtomSwigluK epilogue for one 8-half group.
__device__ __forceinline__ uint2 epilogueGroup(
    float a0x, float a0y, float a1x, float a1y,
    float b0x, float b0y, float b1x, float b1y,
    const uint4& u, const uint4& v, const uint4& b, float2 sc) {
  constexpr float invS = 1.f / 64.f;
  auto mix2 = [&](float ax, float ay, unsigned ub, unsigned vb, unsigned bb) -> float2 {
    const float2 uf = __half22float2(*reinterpret_cast<const __half2*>(&ub));
    const float2 vf = __half22float2(*reinterpret_cast<const __half2*>(&vb));
    const float2 bf = __half22float2(*reinterpret_cast<const __half2*>(&bb));
    return make_float2(ax + sc.x * uf.x + sc.y * vf.x + bf.x,
                       ay + sc.x * uf.y + sc.y * vf.y + bf.y);
  };
  auto gate2 = [&](float2 g0, float2 v0) -> unsigned {
    const __half2 y = __floats2half2_rn(fastSiluF(g0.x) * (v0.x * invS),
                                        fastSiluF(g0.y) * (v0.y * invS));
    return *reinterpret_cast<const unsigned*>(&y);
  };
  const unsigned lo = gate2(mix2(a0x, a0y, u.x, v.x, b.x), mix2(b0x, b0y, u.z, v.z, b.z));
  const unsigned hi = gate2(mix2(a1x, a1y, u.y, v.y, b.y), mix2(b1x, b1y, u.w, v.w, b.w));
  return make_uint2(lo, hi);
}

#endif  // LF_BE2_S2Q_SM80_DEV

// Pre-pack atom columns [768..895] of FP32 fc1[I, 896] and fc2[I, 896] directly into
// contiguous FP16 w12Atom[2*I, 128] with 4-row fc1/fc2 interleaving AND the 32-row wr
// permutation baked in (bit-exact to interleave4ToHalfK followed by the stock wr gather).
__global__ void __launch_bounds__(256, 4)
packW12AtomFromF32K(const float* __restrict__ w1, const float* __restrict__ w2,
                    half* __restrict__ w12Atom, int I) {
#if LF_BE2_S2Q_SM80_DEV
  const size_t total = (size_t)(2 * I) * 32u;  // 32 x float4 per row (128 elements)
  const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= total) return;
  const int row = (int)(idx >> 5);
  const int c = (int)((idx & 31u) << 2);
  const int wr = (row & ~30) | ((row & 6) << 2) | ((row & 24) >> 2);
  const float* src = ((wr >> 2) & 1) ? w2 : w1;
  const int srcRow = ((wr >> 3) << 2) | (wr & 3);
  const float* sp = src + (size_t)srcRow * 896u + 768u + (size_t)c;
  float4 v;
  if ((((uintptr_t)sp) & 15u) == 0u) {
    v = __ldg(reinterpret_cast<const float4*>(sp));
  } else {
    v = make_float4(__ldg(sp), __ldg(sp + 1), __ldg(sp + 2), __ldg(sp + 3));
  }
  const __half2 h0 = __floats2half2_rn(v.x, v.y);
  const __half2 h1 = __floats2half2_rn(v.z, v.w);
  uint2 u;
  u.x = *reinterpret_cast<const unsigned*>(&h0);
  u.y = *reinterpret_cast<const unsigned*>(&h1);
  *reinterpret_cast<uint2*>(w12Atom + (size_t)row * 128u + (size_t)c) = u;
#else
  (void)w1; (void)w2; (void)w12Atom; (void)I;
#endif
}

// V1: 2-stage cp.async BK=64 128x128 XOR-swizzled pipeline using pre-packed w12Atom.
// Dispatched when S < 4 or N <= 1024 (or when chunked over atoms).
__global__ void __launch_bounds__(256, 2)
s2qPipeV1K(const half* __restrict__ xa, const half* __restrict__ w12Atom,
           const half* __restrict__ h12U, const half* __restrict__ h12Vb,
           const float2* __restrict__ atomScale, const int* __restrict__ atomTok,
           const int* __restrict__ atomPad, half* __restrict__ g,
           size_t rBase, int rCount, int sBase, int N, int T, int I) {
#if LF_BE2_S2Q_SM80_DEV
  constexpr int BM = 128, BN = 128, BK = 64, ST = 2;
  constexpr int THREADS = 256, WM = 32, WN = 64, MT = 2, NB = 4, JMAX = 8;
  constexpr int K_TILES = 2, CH_K = 8;

  struct alignas(16) Row { float2 scale; int u, cr; };

  extern __shared__ __align__(16) unsigned char smemRaw[];
  half* AsAll = reinterpret_cast<half*>(smemRaw);
  half* WsAll = AsAll + ST * BM * BK;
  Row* meta = reinterpret_cast<Row*>(WsAll + ST * BN * BK);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int r0 = (int)blockIdx.y * BM, n0 = (int)blockIdx.x * BN;

  auto issueStage = [&](int st, int k0) {
    half* As = AsAll + st * BM * BK;
    half* Ws = WsAll + st * BN * BK;
#pragma unroll
    for (int p = tid; p < BM * CH_K; p += THREADS) {
      const int row = p >> 3, c = (p & 7) << 3;
      const bool live = (r0 + row < rCount);
      cpAsync16(As + swz64(row, c), xa + (size_t)(live ? (r0 + row) : 0) * 128u + k0 + c, live);
    }
#pragma unroll
    for (int p = tid; p < BN * CH_K; p += THREADS) {
      const int row = p >> 3, c = (p & 7) << 3;
      cpAsync16(Ws + swz64(row, c), w12Atom + (size_t)(n0 + row) * 128u + k0 + c, true);
    }
    cpCommit();
  };

  // Prefetch stage 0 (k0 = 0), overlapping row metadata gather with global->shared async copy.
  issueStage(0, 0);

  if (tid < BM && r0 + tid < rCount) {
    const size_t r = rBase + (size_t)(r0 + tid);
    size_t s, al;
    divModRow(r, N, s, al);
    const bool live = __ldg(atomPad + al) != 0;
    const int cr = live ? __ldg(atomTok + al) : T;
    const int uIdx = live ? (int)((s - (size_t)sBase) * (size_t)T + (size_t)cr) : -1;
    meta[tid] = Row{__ldg(atomScale + r), uIdx, cr};
  }
  cpWait<0>();
  __syncthreads();

  const int wm = warp & 3, wn = warp >> 2;
  float acc[MT][JMAX][4] = {};

#pragma unroll
  for (int kt = 0; kt < K_TILES; ++kt) {
    if (kt + 1 < K_TILES) {
      issueStage(1, BK);
    }

    const half* As = AsAll + kt * BM * BK;
    const half* Ws = WsAll + kt * BN * BK;
#pragma unroll
    for (int kk = 0; kk < BK; kk += 16) {
      uint32_t a[MT][4];
#pragma unroll
      for (int mt = 0; mt < MT; ++mt) {
        ldsm4(a[mt], As + swz64(wm * WM + mt * 16 + (lane & 15), kk + (lane >> 4) * 8));
      }
#pragma unroll
      for (int nb = 0; nb < NB; ++nb) {
        uint32_t b[4];
        ldsm4(b, Ws + swz64(wn * WN + nb * 16 + (lane & 7) + ((lane >> 4) << 3), kk + ((lane >> 3) & 1) * 8));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
          mma16816(acc[mt][2 * nb],     a[mt], b[0], b[1]);
          mma16816(acc[mt][2 * nb + 1], a[mt], b[2], b[3]);
        }
      }
    }

    if (kt + 1 < K_TILES) {
      cpWait<0>();
      __syncthreads();
    }
  }

  const int gq = lane >> 2, tig = lane & 3;
  const size_t W2 = (size_t)2 * (size_t)I;
#pragma unroll
  for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const int i = wm * WM + mt * 16 + gq + 8 * h, rl = r0 + i;
      if (rl >= rCount) continue;
      const Row m = meta[i];
#pragma unroll
      for (int j = 0; j < JMAX; j += 4) {
        const int col = n0 + wn * WN + j * 8 + tig * 8;
        const uint4 u = m.u >= 0 ? __ldg(reinterpret_cast<const uint4*>(h12U + (size_t)m.u * W2 + col))
                                 : make_uint4(0, 0, 0, 0);
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(h12Vb + (size_t)m.cr * W2 + col));
        const uint4 b = __ldg(reinterpret_cast<const uint4*>(h12Vb + (((size_t)T + 1) + (size_t)m.cr) * W2 + col));
        *reinterpret_cast<uint2*>(g + (size_t)rl * (size_t)I + col / 2) =
            epilogueGroup(acc[mt][j][2 * h],     acc[mt][j][2 * h + 1],
                          acc[mt][j + 1][2 * h], acc[mt][j + 1][2 * h + 1],
                          acc[mt][j + 2][2 * h], acc[mt][j + 2][2 * h + 1],
                          acc[mt][j + 3][2 * h], acc[mt][j + 3][2 * h + 1],
                          u, v, b, m.scale);
      }
    }
  }
#else
  (void)xa; (void)w12Atom; (void)h12U; (void)h12Vb; (void)atomScale;
  (void)atomTok; (void)atomPad; (void)g; (void)rBase; (void)rCount;
  (void)sBase; (void)N; (void)T; (void)I;
#endif
}

// V5: Persistent-weight sample-looping CTA with register-pinned h12Vb (V, B) across all S samples.
// Dispatched when S >= 4 && N > 1024 and all N atoms of the sample chunk are contiguous.
__global__ void __launch_bounds__(256, 2)
s2qPersistV5K(const half* __restrict__ xa, const half* __restrict__ w12Atom,
              const half* __restrict__ h12U, const half* __restrict__ h12Vb,
              const float2* __restrict__ atomScale, const int* __restrict__ atomTok,
              const int* __restrict__ atomPad, half* __restrict__ g,
              int S, int N, int T, int I) {
#if LF_BE2_S2Q_SM80_DEV
  constexpr int BM = 64, BN = 128, BK = 64;
  constexpr int THREADS = 256, WM = 16, WN = 64, NB = 4;
  constexpr int K_TILES = 2, CH_K = 8;

  extern __shared__ __align__(16) unsigned char smemRaw[];
  half* WsAll = reinterpret_cast<half*>(smemRaw);
  half* AsAll = WsAll + BN * 128;
  int2* alMeta = reinterpret_cast<int2*>(AsAll + 2 * BM * BK);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int n0 = (int)blockIdx.x * BN;
  const int al0 = (int)blockIdx.y * BM;
  const int wm = warp & 3, wn = warp >> 2;
  const int gq = lane >> 2, tig = lane & 3;
  const size_t W2 = (size_t)2 * (size_t)I;

  // 1. Load entire Ws[128 x 128] ONCE into SMEM (two XOR-swizzled [128, 64] halves).
#pragma unroll
  for (int kt = 0; kt < K_TILES; ++kt) {
    half* Ws = WsAll + kt * BN * BK;
#pragma unroll
    for (int p = tid; p < BN * CH_K; p += THREADS) {
      const int row = p >> 3, c = (p & 7) << 3;
      cpAsync16(Ws + swz64(row, c), w12Atom + (size_t)(n0 + row) * 128u + kt * BK + c, true);
    }
  }
  // 2. Simultaneously issue As[0] for sample 0, kt=0.
  {
    half* As0 = AsAll;
#pragma unroll
    for (int p = tid; p < BM * CH_K; p += THREADS) {
      const int row = p >> 3, c = (p & 7) << 3;
      const bool live = (al0 + row < N);
      cpAsync16(As0 + swz64(row, c), xa + (size_t)(live ? (al0 + row) : 0) * 128u + c, live);
    }
  }
  cpCommit();

  // 3. Overlap atom metadata load (invariant across S samples) with initial cp.async.
  if (tid < BM) {
    const int al = al0 + tid;
    if (al < N) {
      const int live = __ldg(atomPad + al) != 0 ? 1 : 0;
      const int cr = live ? __ldg(atomTok + al) : T;
      alMeta[tid] = make_int2(cr, live);
    } else {
      alMeta[tid] = make_int2(T, 0);
    }
  }
  cpWait<0>();
  __syncthreads();

  // Register-pin V and B across all S samples as explicit scalars (0 B stack/spills).
  uint4 vP00 = make_uint4(0, 0, 0, 0), vP01 = make_uint4(0, 0, 0, 0);
  uint4 vP10 = make_uint4(0, 0, 0, 0), vP11 = make_uint4(0, 0, 0, 0);
  uint4 bP00 = make_uint4(0, 0, 0, 0), bP01 = make_uint4(0, 0, 0, 0);
  uint4 bP10 = make_uint4(0, 0, 0, 0), bP11 = make_uint4(0, 0, 0, 0);
  int crP0 = T, crP1 = T, lvP0 = 0, lvP1 = 0;
  {
    const int i0 = wm * WM + gq;
    const int i1 = i0 + 8;
    const int col0 = n0 + wn * WN + tig * 8;
    const int col1 = col0 + 32;
    const int2 am0 = alMeta[i0];
    crP0 = am0.x; lvP0 = am0.y;
    if (al0 + i0 < N) {
      vP00 = __ldg(reinterpret_cast<const uint4*>(h12Vb + (size_t)crP0 * W2 + col0));
      bP00 = __ldg(reinterpret_cast<const uint4*>(h12Vb + (((size_t)T + 1) + (size_t)crP0) * W2 + col0));
      vP01 = __ldg(reinterpret_cast<const uint4*>(h12Vb + (size_t)crP0 * W2 + col1));
      bP01 = __ldg(reinterpret_cast<const uint4*>(h12Vb + (((size_t)T + 1) + (size_t)crP0) * W2 + col1));
    }
    const int2 am1 = alMeta[i1];
    crP1 = am1.x; lvP1 = am1.y;
    if (al0 + i1 < N) {
      vP10 = __ldg(reinterpret_cast<const uint4*>(h12Vb + (size_t)crP1 * W2 + col0));
      bP10 = __ldg(reinterpret_cast<const uint4*>(h12Vb + (((size_t)T + 1) + (size_t)crP1) * W2 + col0));
      vP11 = __ldg(reinterpret_cast<const uint4*>(h12Vb + (size_t)crP1 * W2 + col1));
      bP11 = __ldg(reinterpret_cast<const uint4*>(h12Vb + (((size_t)T + 1) + (size_t)crP1) * W2 + col1));
    }
  }

  auto issueA = [&](int st, int sIdx, int k0) {
    half* As = AsAll + st * BM * BK;
    const size_t sRowBase = (size_t)sIdx * (size_t)N + (size_t)al0;
#pragma unroll
    for (int p = tid; p < BM * CH_K; p += THREADS) {
      const int row = p >> 3, c = (p & 7) << 3;
      const bool live = (al0 + row < N);
      cpAsync16(As + swz64(row, c), xa + (live ? (sRowBase + (size_t)row) : 0u) * 128u + k0 + c, live);
    }
    cpCommit();
  };

  int curBuf = 0;
#pragma unroll 1
  for (int s = 0; s < S; ++s) {
    float acc[8][4] = {};

#pragma unroll
    for (int kt = 0; kt < K_TILES; ++kt) {
      const int nxtBuf = curBuf ^ 1;
      if (kt + 1 < K_TILES) {
        issueA(nxtBuf, s, BK);
      } else if (s + 1 < S) {
        issueA(nxtBuf, s + 1, 0);
      }

      const half* As = AsAll + curBuf * BM * BK;
      const half* Ws = WsAll + kt * BN * BK;
#pragma unroll
      for (int kk = 0; kk < BK; kk += 16) {
        uint32_t a[4];
        ldsm4(a, As + swz64(wm * WM + (lane & 15), kk + (lane >> 4) * 8));
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
          uint32_t b[4];
          ldsm4(b, Ws + swz64(wn * WN + nb * 16 + (lane & 7) + ((lane >> 4) << 3), kk + ((lane >> 3) & 1) * 8));
          mma16816(acc[2 * nb],     a, b[0], b[1]);
          mma16816(acc[2 * nb + 1], a, b[2], b[3]);
        }
      }

      curBuf = nxtBuf;
      if (kt + 1 < K_TILES) {
        cpWait<0>();
        __syncthreads();
      }
    }

    // SwiGLU epilogue for sample s (overlaps with cp.async prefetch of sample s+1, k0=0).
    const size_t sRowBase = (size_t)s * (size_t)N + (size_t)al0;
    const size_t sTokBase = (size_t)s * (size_t)T;
    const int col0 = n0 + wn * WN + tig * 8;
    const int col1 = col0 + 32;
    {
      const int i = wm * WM + gq;
      if (al0 + i < N) {
        const size_t rl = sRowBase + (size_t)i;
        const float2 sc = __ldg(atomScale + rl);
        uint4 tv0 = vP00, tb0 = bP00, tv1 = vP01, tb1 = bP01;
        asm volatile("" : "+r"(tv0.x), "+r"(tv0.y), "+r"(tv0.z), "+r"(tv0.w),
                          "+r"(tb0.x), "+r"(tb0.y), "+r"(tb0.z), "+r"(tb0.w) : "r"(s));
        const uint4 u0 = lvP0 ? __ldg(reinterpret_cast<const uint4*>(h12U + (sTokBase + (size_t)crP0) * W2 + col0))
                              : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint2*>(g + rl * (size_t)I + col0 / 2) =
            epilogueGroup(acc[0][0], acc[0][1], acc[1][0], acc[1][1],
                          acc[2][0], acc[2][1], acc[3][0], acc[3][1],
                          u0, tv0, tb0, sc);
        asm volatile("" : "+r"(tv1.x), "+r"(tv1.y), "+r"(tv1.z), "+r"(tv1.w),
                          "+r"(tb1.x), "+r"(tb1.y), "+r"(tb1.z), "+r"(tb1.w) : "r"(s));
        const uint4 u1 = lvP0 ? __ldg(reinterpret_cast<const uint4*>(h12U + (sTokBase + (size_t)crP0) * W2 + col1))
                              : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint2*>(g + rl * (size_t)I + col1 / 2) =
            epilogueGroup(acc[4][0], acc[4][1], acc[5][0], acc[5][1],
                          acc[6][0], acc[6][1], acc[7][0], acc[7][1],
                          u1, tv1, tb1, sc);
      }
    }
    {
      const int i = wm * WM + gq + 8;
      if (al0 + i < N) {
        const size_t rl = sRowBase + (size_t)i;
        const float2 sc = __ldg(atomScale + rl);
        uint4 tv0 = vP10, tb0 = bP10, tv1 = vP11, tb1 = bP11;
        asm volatile("" : "+r"(tv0.x), "+r"(tv0.y), "+r"(tv0.z), "+r"(tv0.w),
                          "+r"(tb0.x), "+r"(tb0.y), "+r"(tb0.z), "+r"(tb0.w) : "r"(s));
        const uint4 u0 = lvP1 ? __ldg(reinterpret_cast<const uint4*>(h12U + (sTokBase + (size_t)crP1) * W2 + col0))
                              : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint2*>(g + rl * (size_t)I + col0 / 2) =
            epilogueGroup(acc[0][2], acc[0][3], acc[1][2], acc[1][3],
                          acc[2][2], acc[2][3], acc[3][2], acc[3][3],
                          u0, tv0, tb0, sc);
        asm volatile("" : "+r"(tv1.x), "+r"(tv1.y), "+r"(tv1.z), "+r"(tv1.w),
                          "+r"(tb1.x), "+r"(tb1.y), "+r"(tb1.z), "+r"(tb1.w) : "r"(s));
        const uint4 u1 = lvP1 ? __ldg(reinterpret_cast<const uint4*>(h12U + (sTokBase + (size_t)crP1) * W2 + col1))
                              : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint2*>(g + rl * (size_t)I + col1 / 2) =
            epilogueGroup(acc[4][2], acc[4][3], acc[5][2], acc[5][3],
                          acc[6][2], acc[6][3], acc[7][2], acc[7][3],
                          u1, tv1, tb1, sc);
      }
    }

    if (s + 1 < S) {
      cpWait<0>();
      __syncthreads();
    }
  }
#else
  (void)xa; (void)w12Atom; (void)h12U; (void)h12Vb; (void)atomScale;
  (void)atomTok; (void)atomPad; (void)g; (void)S; (void)N; (void)T; (void)I;
#endif
}

#if LF_BE2_S2Q_BM32
// V5-BM32: Persistent-weight sample-looping CTA (BM=32, 128 thr, 4 warps, SMEM=41,216 B, stock W3).
__global__ void __launch_bounds__(128, 2)
s2qPersistV5BM32K(const half* __restrict__ xa, const half* __restrict__ w12Atom,
                  const half* __restrict__ h12U, const half* __restrict__ h12Vb,
                  const float2* __restrict__ atomScale, const int* __restrict__ atomTok,
                  const int* __restrict__ atomPad, half* __restrict__ g,
                  int S, int N, int T, int I) {
#if LF_BE2_S2Q_SM80_DEV
  constexpr int BM = 32, BN = 128, BK = 64;
  constexpr int THREADS = 128, WM = 16, WN = 64, NB = 4;
  constexpr int K_TILES = 2, CH_K = 8;

  extern __shared__ __align__(16) unsigned char smemRaw[];
  half* WsAll = reinterpret_cast<half*>(smemRaw);
  half* AsAll = WsAll + BN * 128;
  int2* alMeta = reinterpret_cast<int2*>(AsAll + 2 * BM * BK);

  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int n0 = (int)blockIdx.x * BN;
  const int al0 = (int)blockIdx.y * BM;
  const int wm = warp & 1, wn = warp >> 1;
  const int gq = lane >> 2, tig = lane & 3;
  const size_t W2 = (size_t)2 * (size_t)I;

#pragma unroll
  for (int kt = 0; kt < K_TILES; ++kt) {
    half* Ws = WsAll + kt * BN * BK;
#pragma unroll
    for (int p = tid; p < BN * CH_K; p += THREADS) {
      const int row = p >> 3, c = (p & 7) << 3;
      cpAsync16(Ws + swz64(row, c), w12Atom + (size_t)(n0 + row) * 128u + kt * BK + c, true);
    }
  }
  {
    half* As0 = AsAll;
#pragma unroll
    for (int p = tid; p < BM * CH_K; p += THREADS) {
      const int row = p >> 3, c = (p & 7) << 3;
      const bool live = (al0 + row < N);
      cpAsync16(As0 + swz64(row, c), xa + (size_t)(live ? (al0 + row) : 0) * 128u + c, live);
    }
  }
  cpCommit();

  if (tid < BM) {
    const int al = al0 + tid;
    if (al < N) {
      const int live = __ldg(atomPad + al) != 0 ? 1 : 0;
      const int cr = live ? __ldg(atomTok + al) : T;
      alMeta[tid] = make_int2(cr, live);
    } else {
      alMeta[tid] = make_int2(T, 0);
    }
  }
  cpWait<0>();
  __syncthreads();

  uint4 vP00 = make_uint4(0, 0, 0, 0), vP01 = make_uint4(0, 0, 0, 0);
  uint4 vP10 = make_uint4(0, 0, 0, 0), vP11 = make_uint4(0, 0, 0, 0);
  uint4 bP00 = make_uint4(0, 0, 0, 0), bP01 = make_uint4(0, 0, 0, 0);
  uint4 bP10 = make_uint4(0, 0, 0, 0), bP11 = make_uint4(0, 0, 0, 0);
  int crP0 = T, crP1 = T, lvP0 = 0, lvP1 = 0;
  {
    const int i0 = wm * WM + gq;
    const int i1 = i0 + 8;
    const int col0 = n0 + wn * WN + tig * 8;
    const int col1 = col0 + 32;
    const int2 am0 = alMeta[i0];
    crP0 = am0.x; lvP0 = am0.y;
    if (al0 + i0 < N) {
      vP00 = __ldg(reinterpret_cast<const uint4*>(h12Vb + (size_t)crP0 * W2 + col0));
      bP00 = __ldg(reinterpret_cast<const uint4*>(h12Vb + (((size_t)T + 1) + (size_t)crP0) * W2 + col0));
      vP01 = __ldg(reinterpret_cast<const uint4*>(h12Vb + (size_t)crP0 * W2 + col1));
      bP01 = __ldg(reinterpret_cast<const uint4*>(h12Vb + (((size_t)T + 1) + (size_t)crP0) * W2 + col1));
    }
    const int2 am1 = alMeta[i1];
    crP1 = am1.x; lvP1 = am1.y;
    if (al0 + i1 < N) {
      vP10 = __ldg(reinterpret_cast<const uint4*>(h12Vb + (size_t)crP1 * W2 + col0));
      bP10 = __ldg(reinterpret_cast<const uint4*>(h12Vb + (((size_t)T + 1) + (size_t)crP1) * W2 + col0));
      vP11 = __ldg(reinterpret_cast<const uint4*>(h12Vb + (size_t)crP1 * W2 + col1));
      bP11 = __ldg(reinterpret_cast<const uint4*>(h12Vb + (((size_t)T + 1) + (size_t)crP1) * W2 + col1));
    }
  }

  auto issueA = [&](int st, int sIdx, int k0) {
    half* As = AsAll + st * BM * BK;
    const size_t sRowBase = (size_t)sIdx * (size_t)N + (size_t)al0;
#pragma unroll
    for (int p = tid; p < BM * CH_K; p += THREADS) {
      const int row = p >> 3, c = (p & 7) << 3;
      const bool live = (al0 + row < N);
      cpAsync16(As + swz64(row, c), xa + (live ? (sRowBase + (size_t)row) : 0u) * 128u + k0 + c, live);
    }
    cpCommit();
  };

  int curBuf = 0;
#pragma unroll 1
  for (int s = 0; s < S; ++s) {
    float acc[8][4] = {};

#pragma unroll
    for (int kt = 0; kt < K_TILES; ++kt) {
      const int nxtBuf = curBuf ^ 1;
      if (kt + 1 < K_TILES) {
        issueA(nxtBuf, s, BK);
      } else if (s + 1 < S) {
        issueA(nxtBuf, s + 1, 0);
      }

      const half* As = AsAll + curBuf * BM * BK;
      const half* Ws = WsAll + kt * BN * BK;
#pragma unroll
      for (int kk = 0; kk < BK; kk += 16) {
        uint32_t a[4];
        ldsm4(a, As + swz64(wm * WM + (lane & 15), kk + (lane >> 4) * 8));
#pragma unroll
        for (int nb = 0; nb < NB; ++nb) {
          uint32_t b[4];
          ldsm4(b, Ws + swz64(wn * WN + nb * 16 + (lane & 7) + ((lane >> 4) << 3), kk + ((lane >> 3) & 1) * 8));
          mma16816(acc[2 * nb],     a, b[0], b[1]);
          mma16816(acc[2 * nb + 1], a, b[2], b[3]);
        }
      }

      curBuf = nxtBuf;
      if (kt + 1 < K_TILES) {
        cpWait<0>();
        __syncthreads();
      }
    }

    const size_t sRowBase = (size_t)s * (size_t)N + (size_t)al0;
    const size_t sTokBase = (size_t)s * (size_t)T;
    const int col0 = n0 + wn * WN + tig * 8;
    const int col1 = col0 + 32;
    {
      const int i = wm * WM + gq;
      if (al0 + i < N) {
        const size_t rl = sRowBase + (size_t)i;
        const float2 sc = __ldg(atomScale + rl);
        uint4 tv0 = vP00, tb0 = bP00, tv1 = vP01, tb1 = bP01;
        asm volatile("" : "+r"(tv0.x), "+r"(tv0.y), "+r"(tv0.z), "+r"(tv0.w),
                          "+r"(tb0.x), "+r"(tb0.y), "+r"(tb0.z), "+r"(tb0.w) : "r"(s));
        const uint4 u0 = lvP0 ? __ldg(reinterpret_cast<const uint4*>(h12U + (sTokBase + (size_t)crP0) * W2 + col0))
                              : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint2*>(g + rl * (size_t)I + col0 / 2) =
            epilogueGroup(acc[0][0], acc[0][1], acc[1][0], acc[1][1],
                          acc[2][0], acc[2][1], acc[3][0], acc[3][1],
                          u0, tv0, tb0, sc);
        asm volatile("" : "+r"(tv1.x), "+r"(tv1.y), "+r"(tv1.z), "+r"(tv1.w),
                          "+r"(tb1.x), "+r"(tb1.y), "+r"(tb1.z), "+r"(tb1.w) : "r"(s));
        const uint4 u1 = lvP0 ? __ldg(reinterpret_cast<const uint4*>(h12U + (sTokBase + (size_t)crP0) * W2 + col1))
                              : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint2*>(g + rl * (size_t)I + col1 / 2) =
            epilogueGroup(acc[4][0], acc[4][1], acc[5][0], acc[5][1],
                          acc[6][0], acc[6][1], acc[7][0], acc[7][1],
                          u1, tv1, tb1, sc);
      }
    }
    {
      const int i = wm * WM + gq + 8;
      if (al0 + i < N) {
        const size_t rl = sRowBase + (size_t)i;
        const float2 sc = __ldg(atomScale + rl);
        uint4 tv0 = vP10, tb0 = bP10, tv1 = vP11, tb1 = bP11;
        asm volatile("" : "+r"(tv0.x), "+r"(tv0.y), "+r"(tv0.z), "+r"(tv0.w),
                          "+r"(tb0.x), "+r"(tb0.y), "+r"(tb0.z), "+r"(tb0.w) : "r"(s));
        const uint4 u0 = lvP1 ? __ldg(reinterpret_cast<const uint4*>(h12U + (sTokBase + (size_t)crP1) * W2 + col0))
                              : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint2*>(g + rl * (size_t)I + col0 / 2) =
            epilogueGroup(acc[0][2], acc[0][3], acc[1][2], acc[1][3],
                          acc[2][2], acc[2][3], acc[3][2], acc[3][3],
                          u0, tv0, tb0, sc);
        asm volatile("" : "+r"(tv1.x), "+r"(tv1.y), "+r"(tv1.z), "+r"(tv1.w),
                          "+r"(tb1.x), "+r"(tb1.y), "+r"(tb1.z), "+r"(tb1.w) : "r"(s));
        const uint4 u1 = lvP1 ? __ldg(reinterpret_cast<const uint4*>(h12U + (sTokBase + (size_t)crP1) * W2 + col1))
                              : make_uint4(0, 0, 0, 0);
        *reinterpret_cast<uint2*>(g + rl * (size_t)I + col1 / 2) =
            epilogueGroup(acc[4][2], acc[4][3], acc[5][2], acc[5][3],
                          acc[6][2], acc[6][3], acc[7][2], acc[7][3],
                          u1, tv1, tb1, sc);
      }
    }

    if (s + 1 < S) {
      cpWait<0>();
      __syncthreads();
    }
  }
#else
  (void)xa; (void)w12Atom; (void)h12U; (void)h12Vb; (void)atomScale;
  (void)atomTok; (void)atomPad; (void)g; (void)S; (void)N; (void)T; (void)I;
#endif
}
#endif

Ready ready() {
  Ready out{};
  int dev = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return out;
  }
  int maj = 0, min = 0, maxOptin = 0;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess ||
      cudaDeviceGetAttribute(&maxOptin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess) {
    (void)cudaGetLastError();
    return out;
  }
  const int cc = maj * 10 + min;
  const bool ccOk = (cc >= 80 && cc < 89) || (LF_BE2_S2Q_SM89 && (cc == 89 || cc == 120));
  if (!ccOk) return out;
  // On CUDA 13, -arch=sm_89 reports ptxVersion=90 with binaryVersion=89 (cf. fg2rl2_tu.cu:754-757).
  auto attrOk = [&](const cudaFuncAttributes& a) {
    if (a.localSizeBytes != 0) return false;
    if (cc == 89) return LF_BE2_S2Q_SM89 && a.binaryVersion == 89 && a.ptxVersion >= 89;
    if (cc == 120) return LF_BE2_S2Q_SM89 && a.ptxVersion >= 120;
    return a.ptxVersion >= 80 && a.ptxVersion < 89;
  };

  cudaFuncAttributes p{}, pk{};
  if (cudaFuncGetAttributes(&p, s2q80ProbeK) != cudaSuccess ||
      p.maxThreadsPerBlock != 32 || !attrOk(p)) {
    (void)cudaGetLastError();
    return out;
  }
  if (cudaFuncGetAttributes(&pk, packW12AtomFromF32K) != cudaSuccess ||
      !attrOk(pk) || pk.numRegs <= 4) {
    (void)cudaGetLastError();
    return out;
  }

  cudaFuncAttributes a1{};
  if ((size_t)maxOptin >= SMEM_V1 &&
      cudaFuncGetAttributes(&a1, s2qPipeV1K) == cudaSuccess &&
      attrOk(a1) && a1.numRegs > 4 &&
      cudaFuncSetAttribute(s2qPipeV1K, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_V1) == cudaSuccess) {
    out.v1 = true;
  } else {
    (void)cudaGetLastError();
  }

  cudaFuncAttributes a5{};
  if ((size_t)maxOptin >= SMEM_V5 &&
      cudaFuncGetAttributes(&a5, s2qPersistV5K) == cudaSuccess &&
      attrOk(a5) && a5.numRegs > 4 &&
      cudaFuncSetAttribute(s2qPersistV5K, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_V5) == cudaSuccess) {
    out.v5 = true;
  } else {
    (void)cudaGetLastError();
  }

#if LF_BE2_S2Q_BM32
  cudaFuncAttributes a5_32{};
  if ((size_t)maxOptin >= SMEM_V5_BM32 &&
      cudaFuncGetAttributes(&a5_32, s2qPersistV5BM32K) == cudaSuccess &&
      attrOk(a5_32) && a5_32.numRegs > 4 &&
      cudaFuncSetAttribute(s2qPersistV5BM32K, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)SMEM_V5_BM32) == cudaSuccess) {
    out.v5_32 = true;
  } else {
    (void)cudaGetLastError();
  }
#endif

  return out;
}

size_t packedBytes(int I) {
  return (size_t)2 * (size_t)I * 128u * sizeof(half);
}

void packFromF32(const float* w1, const float* w2, half* out, int I, cudaStream_t stream) {
  const size_t total = (size_t)(2 * I) * 32u;
  const unsigned grid = (unsigned)((total + 255u) / 256u);
  packW12AtomFromF32K<<<grid, 256, 0, stream>>>(w1, w2, out, I);
}

void launchV1(const half* xa, const half* w12Atom, const half* h12U, const half* h12Vb,
              const float2* atomScale, const int* atomTok, const int* atomPad, half* g,
              size_t rBase, int rCount, int sBase, int N, int T, int I, cudaStream_t stream) {
  s2qPipeV1K<<<dim3((unsigned)(2 * I / 128), (unsigned)((rCount + 127) / 128)), 256, SMEM_V1, stream>>>(
      xa, w12Atom, h12U, h12Vb, atomScale, atomTok, atomPad, g, rBase, rCount, sBase, N, T, I);
}

void launchV5(const half* xa, const half* w12Atom, const half* h12U, const half* h12Vb,
              const float2* atomScale, const int* atomTok, const int* atomPad, half* g,
              int S, int N, int T, int I, cudaStream_t stream) {
  s2qPersistV5K<<<dim3((unsigned)(2 * I / 128), (unsigned)((N + 63) / 64)), 256, SMEM_V5, stream>>>(
      xa, w12Atom, h12U, h12Vb, atomScale, atomTok, atomPad, g, S, N, T, I);
}

#if LF_BE2_S2Q_BM32
void launchV5BM32(const half* xa, const half* w12Atom, const half* h12U, const half* h12Vb,
                  const float2* atomScale, const int* atomTok, const int* atomPad, half* g,
                  int S, int N, int T, int I, cudaStream_t stream) {
  s2qPersistV5BM32K<<<dim3((unsigned)(2 * I / 128), (unsigned)((N + 31) / 32)), 128, SMEM_V5_BM32, stream>>>(
      xa, w12Atom, h12U, h12Vb, atomScale, atomTok, atomPad, g, S, N, T, I);
}
#endif

}  // namespace be2_s2q80
#endif

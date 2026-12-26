// tc5fp8_tu.cu - Standalone translation unit for B200 (sm_100a) FP8-mode tcgen05 upgrades (LF_TC5_FP8).
// Auto-globbed by af3/build.sh. Compiles to an empty TU when -DLF_TC5_FP8=0, and minimal stubs on non-sm_100a arches.
// Strictly PTX 8.7 / CUDA 12.8.1 compatible; 0 B stack, 0 spills, 0 B static SMEM on sm_100a.
#include "tc5fp8.h"

#if LF_TC5_FP8
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cuda_bf16.h>

#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
#define LF_TC5FP8_DEV 1
#else
#define LF_TC5FP8_DEV 0
#endif

namespace tc5fp8 {
namespace {

constexpr int TM = 128;

struct GinVt8Lay {
  enum : uint32_t {
    A     = 0,            // 2 x 32 KB = 64 KB
    B     = 65536,        // 512 x 128 f16 = 128 KB
    BB    = B + 131072,   // 16 x 128 f16 = 4 KB
    ST    = BB + 4096,    // 2 x 8 KB = 16 KB (TMA staging & padded 32x144 vt8 transpose)
    LN    = ST + 16384,   // 1 KB
    BAR   = LN + 1024,    // 512 B (10 barriers + tmBase)
    BYTES = BAR + 512     // 218,624 B <= 232,448 B
  };
  static_assert(BYTES <= 232448, "GinVt8Lay SMEM exceeds B200 opt-in limit");
};

struct Tri2F8Lay {
  enum : uint32_t {
    A     = 0,            // 2 x 32 KB = 64 KB
    WP    = 65536,        // 128 x 128 f16 = 32 KB
    WG    = WP + 32768,   // 128 x 128 f16 = 32 KB
    WL    = WG + 32768,   // 64 x 128 f16 = 16 KB
    T2    = WL + 16384,   // 32 KB dedicated t2 TMA store staging
    AB    = T2 + 32768,   // 2 x (16 x 144 B) = 4,608 B padded to 5,120 B
    LN    = AB + 5120,    // 1 KB
    BAR   = LN + 1024,    // 512 B (12 barriers + tmBase)
    BYTES = BAR + 512     // 186,880 B <= 232,448 B
  };
  static_assert(BYTES <= 232448, "Tri2F8Lay SMEM exceeds B200 opt-in limit");
};

#if LF_TC5FP8_DEV
constexpr int C = 128;
constexpr int NQ = 512;
constexpr float LOG2E = 1.4426950408889634f;
constexpr uint32_t SW128 = 2;

__device__ __forceinline__ uint32_t sa(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ constexpr uint32_t idesc(int M, int N) {
  return (1u << 4) | ((uint32_t)(N >> 3) << 17) | ((uint32_t)(M >> 4) << 24);
}
__device__ __forceinline__ uint64_t sdesc(uint32_t addr, uint32_t lbo, uint32_t sbo, uint32_t layout = 0) {
  return ((uint64_t)(addr >> 4) & 0x3fff) | ((uint64_t)((lbo >> 4) & 0x3fff) << 16) |
         ((uint64_t)((sbo >> 4) & 0x3fff) << 32) | (1ull << 46) | ((uint64_t)layout << 61);
}
__device__ __forceinline__ uint32_t swOff(int r, int c, int rows) {
  return (c >> 3) * rows * 128 + r * 128 + (((c & 7) ^ (r & 7)) << 4);
}
__device__ __forceinline__ constexpr int vtKeyPos(int lk) {
  return (lk & 32) + (lk & 16) +
         ((lk & 15) < 8 ? ((lk & 7) >> 1) * 4 + (lk & 1) : ((lk & 7) >> 1) * 4 + 2 + (lk & 1));
}
__device__ __forceinline__ uint32_t f16x2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ unsigned short e4m3x2(float lo, float hi) {
  unsigned short r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ float sigmH(float x) {
  float t;
  asm("tanh.approx.f32 %0, %1;" : "=f"(t) : "f"(0.5f * x));
  return fmaf(0.5f, t, 0.5f);
}
__device__ __forceinline__ void barInit(uint64_t* m, int n) {
  asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(sa(m)), "r"(n) : "memory");
}
__device__ __forceinline__ void barArrive(uint64_t* m) {
  asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(sa(m)) : "memory");
}
__device__ __forceinline__ void barExpect(uint64_t* m, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(sa(m)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void barWait(uint64_t* m, uint32_t parity) {
  asm volatile("{\n\t.reg .pred p;\n\tW: mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, %2;\n\t@!p bra W;\n\t}\n"
               :: "r"(sa(m)), "r"(parity), "r"(0x989680u) : "memory");
}
__device__ __forceinline__ void fenceBefore() { asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory"); }
__device__ __forceinline__ void fenceAfter()  { asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory"); }
__device__ __forceinline__ void fenceProxy()  { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void epiSync()     { asm volatile("barrier.cta.sync 1, 128;" ::: "memory"); }
__device__ __forceinline__ void clusterSync() {
  asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
}
__device__ __forceinline__ void arriveEven(uint64_t* m) {
  asm volatile("{\n\t.reg .b32 a;\n\tmapa.shared::cluster.u32 a, %0, 0;\n\tmbarrier.arrive.release.cluster.shared::cluster.b64 _, [a];\n\t}\n"
               :: "r"(sa(m)) : "memory");
}
__device__ __forceinline__ void tma3(void* dst, const CUtensorMap* map, int c0, int c1, int c2, uint64_t* m) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
               :: "r"(sa(dst)), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(c2), "r"(sa(m)) : "memory");
}
__device__ __forceinline__ void tmaStore3(const CUtensorMap* map, const void* src, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];"
               :: "l"((uint64_t)map), "r"(sa(src)), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
__device__ __forceinline__ void bulkCommit() { asm volatile("cp.async.bulk.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void bulkWaitRead() {
  asm volatile("cp.async.bulk.wait_group.read %0;" :: "n"(N) : "memory");
}
template <int N> __device__ __forceinline__ void bulkWait() {
  asm volatile("cp.async.bulk.wait_group %0;" :: "n"(N) : "memory");
}
__device__ __forceinline__ void mma1F16(uint32_t d, uint64_t a, uint64_t b, uint32_t id, bool acc) {
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\ttcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n\t}\n"
               :: "r"(d), "l"(a), "l"(b), "r"(id), "r"((uint32_t)acc));
}
__device__ __forceinline__ void mma2F16(uint32_t d, uint64_t a, uint64_t b, uint32_t id, bool acc) {
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\ttcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p;\n\t}\n"
               :: "r"(d), "l"(a), "l"(b), "r"(id), "r"((uint32_t)acc));
}
__device__ __forceinline__ void commit1(uint64_t* m) {
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" :: "r"(sa(m)) : "memory");
}
__device__ __forceinline__ void commit2(uint64_t* m) {
  asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;"
               :: "r"(sa(m)), "h"((uint16_t)3) : "memory");
}
#define LF_TC5FP8_R32(r) "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]), \
  "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15]), \
  "=r"(r[16]), "=r"(r[17]), "=r"(r[18]), "=r"(r[19]), "=r"(r[20]), "=r"(r[21]), "=r"(r[22]), "=r"(r[23]), \
  "=r"(r[24]), "=r"(r[25]), "=r"(r[26]), "=r"(r[27]), "=r"(r[28]), "=r"(r[29]), "=r"(r[30]), "=r"(r[31])
__device__ __forceinline__ void ld32(uint32_t addr, uint32_t* r) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
               "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];" : LF_TC5FP8_R32(r) : "r"(addr));
}
__device__ __forceinline__ void ld16(uint32_t addr, uint32_t* r) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]),
                 "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15])
               : "r"(addr));
}
__device__ __forceinline__ void ldWait() { asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory"); }
#undef LF_TC5FP8_R32

// Stock pair_tc5 warp-a-row LayerNorm (bit-exact with ptc::gridInTc & ptc::triInTc; 40 regs/thread).
__device__ __forceinline__ void warpLnInPlace(unsigned char* Ab, const float sc[4], const float of[4], int warp, int lane) {
  for (int r0 = warp; r0 < TM; r0 += 32) {
    float v[8][4];
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      const uint2 w = *reinterpret_cast<const uint2*>(Ab + swOff(r0 + 4 * u, lane >> 1, TM) + (lane & 1) * 8);
      const float2 x = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.x));
      const float2 y = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&w.y));
      v[u][0] = x.x; v[u][1] = x.y; v[u][2] = y.x; v[u][3] = y.y;
    }
#pragma unroll
    for (int u = 0; u < 8; ++u) {
      float s = v[u][0] + v[u][1] + v[u][2] + v[u][3];
#pragma unroll
      for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
      const float mean = s / C;
      float qd = 0.f;
#pragma unroll
      for (int e = 0; e < 4; ++e) { const float d = v[u][e] - mean; qd += d * d; }
#pragma unroll
      for (int o = 16; o; o >>= 1) qd += __shfl_xor_sync(~0u, qd, o);
      const float inv = rsqrtf(qd / C + 1e-5f);
      uint2 w;
      w.x = f16x2((v[u][0] - mean) * inv * sc[0] + of[0], (v[u][1] - mean) * inv * sc[1] + of[1]);
      w.y = f16x2((v[u][2] - mean) * inv * sc[2] + of[2], (v[u][3] - mean) * inv * sc[3] + of[3]);
      *reinterpret_cast<uint2*>(Ab + swOff(r0 + 4 * u, lane >> 1, TM) + (lane & 1) * 8) = w;
    }
  }
}
#endif

// Capture-safe capability probe: maxThreadsPerBlock==32 only when sm_100a cubin is present.
__global__
#if LF_TC5FP8_DEV
__launch_bounds__(32)
#endif
void tc5fp8ProbeK() {}

// =================================================================================================
// Kernel 1: gridInTc1Vt8K — cta_group::1 warp-LN grid input projection with fused DIRECT_VT8 stores
// Bit-exact with ptc::gridInTc + fp8VtK while eliminating the separate fp8VtK kernel pass.
// =================================================================================================
__global__ void __launch_bounds__(320, 1)
gridInTc1Vt8K(const __grid_constant__ CUtensorMap mapP, const __grid_constant__ CUtensorMap mapO,
              const __grid_constant__ CUtensorMap mapK,
              const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
              const half* __restrict__ WqT, const half* __restrict__ WbT,
              half* __restrict__ bias, uint8_t* __restrict__ vt8,
              int n, int NK, int a0, int A, int wa0, int wA, bool tr,
              int heads, int stride, bool swap, const float* __restrict__ qb) {
#if LF_TC5FP8_DEV
  using L = GinVt8Lay;
  extern __shared__ __align__(1024) unsigned char sm[];
  uint64_t* bar = reinterpret_cast<uint64_t*>(sm + L::BAR);
  uint64_t *ldFull = bar, *aFull = bar + 2, *aFree = bar + 4, *dFull = bar + 6, *dFree = bar + 8;
  uint32_t& tmBase = *reinterpret_cast<uint32_t*>(bar + 10);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int nbt = (n + TM - 1) / TM;
  const size_t tiles = (size_t)A * nbt;
  const int mine = tiles > blockIdx.x ? (int)((tiles - blockIdx.x + gridDim.x - 1) / gridDim.x) : 0;
  const bool hasBias = bias != nullptr;
  if (warp == 8) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(sa(&tmBase)));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  }
  if (tid == 0) {
    for (int i = 0; i < 2; ++i) {
      barInit(ldFull + i, 1); barInit(aFull + i, 4); barInit(aFree + i, 1);
      barInit(dFull + i, 1);  barInit(dFree + i, 4);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  for (int i = tid; i < NQ * 16; i += 320) {
    const int r = i >> 4, c = i & 15;
    *reinterpret_cast<uint4*>(sm + L::B + swOff(r, c, NQ)) = *reinterpret_cast<const uint4*>(WqT + (size_t)r * C + c * 8);
  }
  if (hasBias) {
    for (int i = tid; i < 16 * 16; i += 320) {
      const int r = i >> 4, c = i & 15;
      *reinterpret_cast<uint4*>(sm + L::BB + swOff(r, c, 16)) = *reinterpret_cast<const uint4*>(WbT + (size_t)r * C + c * 8);
    }
  }
  float* lnS = reinterpret_cast<float*>(sm + L::LN);
  for (int i = tid; i < C; i += 320) { lnS[i] = lnScale[i]; lnS[C + i] = lnOffset[i]; }
  fenceProxy(); fenceBefore(); __syncthreads(); fenceAfter();
  const uint32_t tm = tmBase, base = sa(sm);
  auto tileOf = [&](int k, int& a, int& b0) {
    const size_t t = (size_t)blockIdx.x + (size_t)k * gridDim.x;
    a = (int)(t / nbt);
    b0 = (int)(t % nbt) * TM;
  };
  if (warp == 9) {
    if (lane == 0) {
      for (int k = 0; k < mine; ++k) {
        int a, b0; tileOf(k, a, b0);
        const int b = k & 1;
        if (k >= 2) barWait(aFree + b, ((k - 2) >> 1) & 1);
        barExpect(ldFull + b, 32768);
        unsigned char* Ab = sm + L::A + b * 32768;
        tma3(Ab,         &mapP, 0,  b0, a0 + a, ldFull + b);
        tma3(Ab + 16384, &mapP, 64, b0, a0 + a, ldFull + b);
      }
    }
  } else if (warp < 4) {
    float sc[4], of[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) { sc[e] = lnS[lane * 4 + e]; of[e] = lnS[C + lane * 4 + e]; }
    for (int k = 0; k < mine; ++k) {
      const int b = k & 1;
      barWait(ldFull + b, (k >> 1) & 1);
      warpLnInPlace(sm + L::A + b * 32768, sc, of, warp, lane);
      fenceProxy(); __syncwarp();
      if (lane == 0) barArrive(aFull + b);
    }
  } else if (warp == 8) {
    if (lane == 0) {
      constexpr uint32_t ID256 = idesc(TM, 256), ID16 = idesc(TM, 16);
      int u0 = 0, u1 = 0;
      auto take = [&](int h, int& u) { if (u > 0) barWait(dFree + h, (u - 1) & 1); fenceAfter(); ++u; };
      for (int k = 0; k < mine; ++k) {
        const int b = k & 1;
        barWait(aFull + b, (k >> 1) & 1);
        fenceAfter();
        const uint32_t Ab = base + L::A + b * 32768;
        auto prod = [&](uint32_t d, uint32_t bAddr, int bRows, uint32_t id) {
#pragma unroll
          for (int s = 0; s < 8; ++s)
            mma1F16(d, sdesc(Ab + (s >> 2) * TM * 128 + (s & 3) * 32, 16, 1024, SW128),
                    sdesc(bAddr + (s >> 2) * bRows * 128 + (s & 3) * 32, 16, 1024, SW128), id, s > 0);
        };
        take(0, u0); prod(tm,       base + L::B,            NQ, ID256); commit1(dFull + 0);
        take(1, u1); prod(tm + 256, base + L::B + 256 * 128, NQ, ID256); commit1(dFull + 1);
        if (hasBias) { take(0, u0); prod(tm, base + L::BB, 16, ID16); commit1(dFull + 0); }
        commit1(aFree + b);
      }
    }
  } else {
    const int sub = warp - 4, rl = sub * 32 + lane;
    const uint32_t lane0 = (uint32_t)(sub * 32) << 16;
    const bool T0 = rl == 0;
    int u0 = 0, u1 = 0, chunk = 0;
    auto wait = [&](int h, int& u) { barWait(dFull + h, u & 1); fenceAfter(); ++u; };
    auto release = [&](int h) { fenceBefore(); __syncwarp(); if (lane == 0) barArrive(dFree + h); };
    auto emit = [&](const uint32_t* x, bool f8, const float* add, const CUtensorMap* map, int col, int a, int b0) {
      unsigned char* S = sm + L::ST + (chunk & 1) * 8192;
      if (T0) bulkWaitRead<1>();
      epiSync();
      if (!f8) {
        uint32_t w[16];
#pragma unroll
        for (int e = 0; e < 16; ++e) {
          float a0f = __uint_as_float(x[2 * e]), a1f = __uint_as_float(x[2 * e + 1]);
          if (add) { a0f += add[2 * e]; a1f += add[2 * e + 1]; }
          w[e] = f16x2(a0f, a1f);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j)
          *reinterpret_cast<uint4*>(S + rl * 64 + ((j ^ ((rl >> 1) & 3)) << 4)) =
              make_uint4(w[4 * j], w[4 * j + 1], w[4 * j + 2], w[4 * j + 3]);
      } else {
        uint32_t w[8];
#pragma unroll
        for (int e = 0; e < 8; ++e)
          w[e] = e4m3x2(__uint_as_float(x[4 * e]), __uint_as_float(x[4 * e + 1])) |
                 (uint32_t)e4m3x2(__uint_as_float(x[4 * e + 2]), __uint_as_float(x[4 * e + 3])) << 16;
#pragma unroll
        for (int j = 0; j < 2; ++j)
          *reinterpret_cast<uint4*>(S + rl * 32 + ((j ^ ((rl >> 2) & 1)) << 4)) =
              make_uint4(w[4 * j], w[4 * j + 1], w[4 * j + 2], w[4 * j + 3]);
      }
      fenceProxy();
      epiSync();
      if (T0) { tmaStore3(map, S, col, b0, a - wa0); bulkCommit(); }
      ++chunk;
    };
    const int pk = (rl & 64) | vtKeyPos(rl & 63);
    for (int k = 0; k < mine; ++k) {
      int a, b0; tileOf(k, a, b0);
      wait(0, u0);
      for (int c = 0; c < 8; ++c) {
        uint32_t x[32];
        ld32(tm + lane0 + c * 32, x);
        ldWait();
        if (c == 7) release(0);
        if (c < 4) emit(x, false, nullptr, &mapO, c * 32, a, b0);
        else       emit(x, true,  nullptr, &mapK, (c - 4) * 32, a, b0);
      }
      wait(1, u1);
      const bool inWin = (a >= wa0 && a < wa0 + wA);
      const bool inN = (b0 + rl) < n;
      for (int c = 0; c < 8; ++c) {
        uint32_t x[32];
        ld32(tm + lane0 + 256 + c * 32, x);
        ldWait();
        if (c == 7) release(1);
        if (c < 4) {
          if (inWin) {
            // Direct transposed & vtKeyPos-permuted e4m3 V store into vt8[a-wa0][ch][NK] via padded 32x144 SMEM.
            unsigned char* svt = sm + L::ST + (chunk & 1) * 8192;
            if (c == 0) {
              if (T0) bulkWaitRead<1>();
              epiSync();
            }
#pragma unroll
            for (int e = 0; e < 16; ++e) {
              const unsigned short ab = inN ? e4m3x2(__uint_as_float(x[2 * e]), __uint_as_float(x[2 * e + 1])) : 0;
              svt[(2 * e) * 144 + pk]     = (uint8_t)(ab & 0xFF);
              svt[(2 * e + 1) * 144 + pk] = (uint8_t)(ab >> 8);
            }
            epiSync();
#pragma unroll
            for (int u = 0; u < 2; ++u) {
              const int idx = rl + u * 128;
              const int ch = idx >> 3, kblk = (idx & 7) * 16;
              if (b0 + kblk < NK) {
                const size_t off = ((size_t)(a - wa0) * C + (32 * c + ch)) * (size_t)NK + (size_t)(b0 + kblk);
                *reinterpret_cast<uint4*>(vt8 + off) = *reinterpret_cast<const uint4*>(svt + ch * 144 + kblk);
              }
            }
            epiSync();
          }
        } else {
          emit(x, false, qb ? qb + (c - 4) * 32 : nullptr, &mapO, 3 * C + (c - 4) * 32, a, b0);
        }
      }
      if (hasBias) {
        wait(0, u0);
        uint32_t x[16];
        ld16(tm + lane0, x);
        ldWait();
        release(0);
        const int bq = b0 + rl;
        if (bq < n) {
          const unsigned ga = (unsigned)(a0 + a), gb = (unsigned)bq;
          const unsigned p = tr ? gb : ga, qq = tr ? ga : gb;
          const size_t i = swap ? qq : p, jj = swap ? p : qq;
#pragma unroll
          for (int h = 0; h < 16; ++h)
            if (h < heads) bias[((size_t)h * n + i) * stride + jj] = __float2half(LOG2E * __uint_as_float(x[h]));
        }
      }
    }
    if (T0) bulkWait<0>();
  }
  fenceBefore(); __syncthreads();
  if (warp == 8) {
    fenceAfter();
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" :: "r"(tm));
  }
#endif
}

// =================================================================================================
// Kernel 2: triInTc2F8K — cta_group::2 warp-LN triangle input projection (e4m3 planes + f16 t2)
// Splits weights across 2-CTA cluster (80 KB/CTA), freeing SMEM for dedicated T2 staging and
// conflict-free coalesced uint4 e4m3 plane stores. Bit-exact LN/MMA math vs ptc::triInTc.
// =================================================================================================
__global__ void __launch_bounds__(320, 1)
triInTc2F8K(const __grid_constant__ CUtensorMap mapP, const __grid_constant__ CUtensorMap mapT,
            const float* __restrict__ mask, const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
            const half* __restrict__ WpT, const half* __restrict__ WgT, const half* __restrict__ WlT,
            uint8_t* __restrict__ a8, uint8_t* __restrict__ b8, int n, int np, size_t cs, bool T) {
#if LF_TC5FP8_DEV
  using L = Tri2F8Lay;
  extern __shared__ __align__(1024) unsigned char sm[];
  uint64_t* bar = reinterpret_cast<uint64_t*>(sm + L::BAR);
  uint64_t *ldFull = bar, *aFull = bar + 2, *aBoth = bar + 4, *aFree = bar + 6,
           *dFull = bar + 8, *dFree = bar + 10;
  uint32_t& tmBase = *reinterpret_cast<uint32_t*>(bar + 12);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const int rank = blockIdx.x & 1, cid = blockIdx.x >> 1, ncl = gridDim.x >> 1;
  const int nbt = (np + TM - 1) / TM;
  const size_t tiles = (size_t)np * nbt;
  const size_t pairsTot = (tiles + 1) / 2;
  const int mine = pairsTot > (size_t)cid ? (int)((pairsTot - cid + ncl - 1) / ncl) : 0;
  if (warp == 8) {
    asm volatile("tcgen05.alloc.cta_group::2.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(sa(&tmBase)));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::2.sync.aligned;");
  }
  if (tid == 0) {
    for (int i = 0; i < 2; ++i) {
      barInit(ldFull + i, 1); barInit(aFull + i, 4); barInit(aBoth + i, 2); barInit(aFree + i, 1);
      barInit(dFull + i, 1);  barInit(dFree + i, 8);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  for (int i = tid; i < 128 * 16; i += 320) {
    const int r = i >> 4, c = i & 15;
    *reinterpret_cast<uint4*>(sm + L::WP + swOff(r, c, 128)) =
        *reinterpret_cast<const uint4*>(WpT + (size_t)(rank * 128 + r) * C + c * 8);
    *reinterpret_cast<uint4*>(sm + L::WG + swOff(r, c, 128)) =
        *reinterpret_cast<const uint4*>(WgT + (size_t)(rank * 128 + r) * C + c * 8);
    if (r < 64)
      *reinterpret_cast<uint4*>(sm + L::WL + swOff(r, c, 64)) =
          *reinterpret_cast<const uint4*>(WlT + (size_t)(rank * 64 + r) * C + c * 8);
  }
  float* lnS = reinterpret_cast<float*>(sm + L::LN);
  for (int i = tid; i < C; i += 320) { lnS[i] = lnScale[i]; lnS[C + i] = lnOffset[i]; }
  fenceProxy(); fenceBefore(); __syncthreads(); clusterSync(); fenceAfter();
  const uint32_t tm = tmBase, base = sa(sm);
  auto tileOf = [&](int k, int& i, int& b0, bool& validTile) {
    const size_t t = ((size_t)cid + (size_t)k * ncl) * 2 + (size_t)rank;
    validTile = t < tiles;
    const size_t tc = validTile ? t : (tiles - 1);
    i = (int)(tc / nbt);
    b0 = (int)(tc % nbt) * TM;
  };
  if (warp == 9) {
    if (lane == 0) {
      for (int k = 0; k < mine; ++k) {
        int i, b0; bool vt; tileOf(k, i, b0, vt);
        const int b = k & 1;
        if (k >= 2) barWait(aFree + b, ((k - 2) >> 1) & 1);
        barExpect(ldFull + b, 32768);
        unsigned char* Ab = sm + L::A + b * 32768;
        tma3(Ab,         &mapP, 0,  b0, i, ldFull + b);
        tma3(Ab + 16384, &mapP, 64, b0, i, ldFull + b);
      }
    }
  } else if (warp < 4) {
    float sc[4], of[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) { sc[e] = lnS[lane * 4 + e]; of[e] = lnS[C + lane * 4 + e]; }
    for (int k = 0; k < mine; ++k) {
      const int b = k & 1;
      barWait(ldFull + b, (k >> 1) & 1);
      warpLnInPlace(sm + L::A + b * 32768, sc, of, warp, lane);
      fenceProxy(); __syncwarp();
      if (lane == 0) barArrive(aFull + b);
    }
  } else if (warp == 8) {
    if (lane == 0 && rank == 1) {
      for (int k = 0; k < mine; ++k) {
        const int b = k & 1;
        barWait(aFull + b, (k >> 1) & 1);
        arriveEven(aBoth + b);
      }
    }
    if (lane == 0 && rank == 0) {
      constexpr uint32_t ID256 = idesc(256, 256), ID128 = idesc(256, 128);
      int u0 = 0, u1 = 0;
      auto take = [&](int h, int& u) { if (u > 0) barWait(dFree + h, (u - 1) & 1); fenceAfter(); ++u; };
      for (int k = 0; k < mine; ++k) {
        const int b = k & 1;
        barWait(aFull + b, (k >> 1) & 1); arriveEven(aBoth + b); barWait(aBoth + b, (k >> 1) & 1);
        fenceAfter();
        const uint32_t Ab = base + L::A + b * 32768;
        auto prod = [&](uint32_t d, uint32_t bAddr, int bRows, uint32_t id) {
#pragma unroll
          for (int s = 0; s < 8; ++s)
            mma2F16(d, sdesc(Ab + (s >> 2) * TM * 128 + (s & 3) * 32, 16, 1024, SW128),
                    sdesc(bAddr + (s >> 2) * bRows * 128 + (s & 3) * 32, 16, 1024, SW128), id, s > 0);
        };
        take(0, u0); prod(tm,       base + L::WP, 128, ID256); commit2(dFull + 0);
        take(1, u1); prod(tm + 256, base + L::WG, 128, ID256); commit2(dFull + 1);
        take(0, u0); prod(tm,       base + L::WL, 64,  ID128); commit2(dFull + 0);
        commit2(aFree + b);
      }
    }
  } else {
    const int sub = warp - 4, rl = sub * 32 + lane;
    const uint32_t lane0 = (uint32_t)(sub * 32) << 16;
    const bool T0 = rl == 0;
    int u0 = 0, u1 = 0;
    auto wait = [&](int h, int& u) { barWait(dFull + h, u & 1); fenceAfter(); ++u; };
    auto release = [&](int h) { fenceBefore(); __syncwarp(); if (lane == 0) arriveEven(dFree + h); };
    uint8_t* sa8 = sm + L::AB;
    uint8_t* sb8 = sm + L::AB + 2304;
    for (int k = 0; k < mine; ++k) {
      int i, b0; bool vt; tileOf(k, i, b0, vt);
      const int j = b0 + rl;
      float m = 0.f;
      if (vt && i < n && j < n) m = mask ? mask[T ? (size_t)j * n + i : (size_t)i * n + j] : 1.f;
      wait(0, u0); wait(1, u1);
      for (int c = 0; c < 8; ++c) {
        uint32_t p[32], g[32];
        ld32(tm + lane0 + c * 32, p);
        ld32(tm + lane0 + 256 + c * 32, g);
        ldWait();
        if (c == 7) { release(1); release(0); }
#pragma unroll
        for (int e = 0; e < 16; ++e) {
          const float va = __uint_as_float(p[2 * e]) * sigmH(__uint_as_float(g[2 * e])) * m;
          const float vb = __uint_as_float(p[2 * e + 1]) * sigmH(__uint_as_float(g[2 * e + 1])) * m;
          const unsigned short ab = e4m3x2(va, vb);
          sa8[e * 144 + rl] = (uint8_t)(ab & 0xFF);
          sb8[e * 144 + rl] = (uint8_t)(ab >> 8);
        }
        epiSync();
        if (vt) {
          const int ch = rl >> 3, jblk = (rl & 7) * 16;
          if (b0 + jblk < np) {
            const size_t off = (size_t)(16 * c + ch) * cs + (size_t)i * np + (size_t)(b0 + jblk);
            *reinterpret_cast<uint4*>(a8 + off) = *reinterpret_cast<const uint4*>(sa8 + ch * 144 + jblk);
            *reinterpret_cast<uint4*>(b8 + off) = *reinterpret_cast<const uint4*>(sb8 + ch * 144 + jblk);
          }
        }
        epiSync();
      }
      wait(0, u0);
      if (T0) bulkWaitRead<0>();
      epiSync();
      unsigned char* S = sm + L::T2;
      for (int c = 0; c < 4; ++c) {
        uint32_t x[32];
        ld32(tm + lane0 + c * 32, x);
        ldWait();
        if (c == 3) release(0);
        uint32_t w[16];
#pragma unroll
        for (int e = 0; e < 16; ++e) w[e] = f16x2(__uint_as_float(x[2 * e]), __uint_as_float(x[2 * e + 1]));
#pragma unroll
        for (int e = 0; e < 4; ++e)
          *reinterpret_cast<uint4*>(S + swOff(rl, c * 4 + e, TM)) =
              make_uint4(w[4 * e], w[4 * e + 1], w[4 * e + 2], w[4 * e + 3]);
      }
      fenceProxy();
      epiSync();
      if (T0 && vt) {
        tmaStore3(&mapT, S, 0, b0, i);
        tmaStore3(&mapT, S + 16384, 64, b0, i);
        bulkCommit();
      }
    }
    if (T0) bulkWait<0>();
  }
  fenceBefore(); __syncthreads(); clusterSync();
  if (warp == 8) {
    fenceAfter();
    asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, 512;" :: "r"(tm));
  }
#endif
}

inline void ck(cudaError_t e, const char* what) {
  if (e != cudaSuccess) {
    fprintf(stderr, "tc5fp8: %s failed: %s\n", what, cudaGetErrorString(e));
    std::exit(1);
  }
}

}  // namespace

bool ready() {
  static thread_local int on = -1;
  if (on >= 0) return on != 0;
  on = 0;
  int dev = 0, maj = 0, min = 0;
  if (cudaGetDevice(&dev) != cudaSuccess) return false;
  if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return false;
  if (cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) return false;
  if (maj != 10 || min != 0) return false;
  cudaFuncAttributes a{};
  if (cudaFuncGetAttributes(&a, tc5fp8ProbeK) != cudaSuccess) return false;
  if (a.maxThreadsPerBlock != 32) return false;
  if (cudaFuncSetAttribute(gridInTc1Vt8K, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)GinVt8Lay::BYTES) != cudaSuccess)
    return false;
  if (cudaFuncSetAttribute(triInTc2F8K, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Tri2F8Lay::BYTES) != cudaSuccess)
    return false;
  on = 1;
  return true;
}

void gridInTc1Vt8Launch(const CUtensorMap& mapP, const CUtensorMap& mapO, const CUtensorMap& mapK,
                        const float* lnScale, const float* lnOffset, const half* WqT, const half* WbT,
                        half* bias, uint8_t* vt8, int n, int NK, int a0, int A, int wa0, int wA,
                        bool tr, int heads, int stride, bool swap, const float* qb,
                        int sms, cudaStream_t stream) {
  const int nbt = (n + TM - 1) / TM;
  const unsigned grid = (unsigned)std::min<size_t>((size_t)A * nbt, (size_t)sms);
  gridInTc1Vt8K<<<grid, 320, GinVt8Lay::BYTES, stream>>>(
      mapP, mapO, mapK, lnScale, lnOffset, WqT, WbT, bias, vt8,
      n, NK, a0, A, wa0, wA, tr, heads, stride, swap, qb);
  ck(cudaGetLastError(), "gridInTc1Vt8K");
}

void triInTc2F8Launch(const CUtensorMap& mapP, const CUtensorMap& mapT, const float* mask,
                      const float* lnScale, const float* lnOffset,
                      const half* WpT, const half* WgT, const half* WlT,
                      uint8_t* a8, uint8_t* b8, int n, int np, size_t cs, bool T,
                      int sms, cudaStream_t stream) {
  const size_t tiles = (size_t)np * ((np + TM - 1) / TM);
  const size_t pairsTot = (tiles + 1) / 2;
  const unsigned clusters = (unsigned)std::min<size_t>(pairsTot, (size_t)(sms / 2));
  const unsigned grid = clusters * 2;
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid, 1, 1);
  cfg.blockDim = dim3(320, 1, 1);
  cfg.dynamicSmemBytes = Tri2F8Lay::BYTES;
  cfg.stream = stream;
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeClusterDimension;
  attr[0].val.clusterDim.x = 2;
  attr[0].val.clusterDim.y = 1;
  attr[0].val.clusterDim.z = 1;
  cfg.attrs = attr;
  cfg.numAttrs = 1;
  ck(cudaLaunchKernelEx(&cfg, triInTc2F8K, mapP, mapT, mask, lnScale, lnOffset, WpT, WgT, WlT, a8, b8, n, np, cs, T),
     "triInTc2F8K");
}

}  // namespace tc5fp8
#endif  // LF_TC5_FP8

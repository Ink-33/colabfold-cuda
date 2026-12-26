// tc5f16_tu.cu - Separate translation unit for B200 (sm_100a, tcgen05) 16-bit pair-track kernels (--no-fp8*).
// Guarded by LF_TC5_FP16 (default 1; 0 compiles to an empty TU) and __CUDA_ARCH_FEAT_SM100_ALL (empty stubs on
// non-sm_100a architectures; ready() probes maxThreadsPerBlock==32 on sm_100a so plain compute_100 PTX stays off).
#include "tc5f16.h"

#if LF_TC5_FP16
#include <algorithm>
#include <cstdio>
#include <cstdlib>

namespace tc5f16 {

#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
#define LF_TC5F16_DEV 1
#else
#define LF_TC5F16_DEV 0
#endif

namespace {

constexpr int TQ = 128, TM = 128, TC_GROUP = 8;

#if LF_TC5F16_DEV
constexpr float LOG2E = 1.4426950408889634f;
constexpr int TK = 64, C128 = 128, NQ512 = 512;
constexpr uint32_t SW128 = 2, SW64 = 4;

__device__ __forceinline__ uint32_t sa(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__host__ __device__ constexpr uint32_t idesc(int M, int N) {
  return (1u << 4) | ((uint32_t)(N >> 3) << 17) | ((uint32_t)(M >> 4) << 24);
}
__device__ __forceinline__ uint64_t sdesc(uint32_t addr, uint32_t lbo, uint32_t sbo, uint32_t layout = 0) {
  return ((uint64_t)(addr >> 4) & 0x3fff) | ((uint64_t)((lbo >> 4) & 0x3fff) << 16) |
         ((uint64_t)((sbo >> 4) & 0x3fff) << 32) | (1ull << 46) | ((uint64_t)layout << 61);
}
__device__ __forceinline__ uint32_t f16x2(float lo, float hi) {
  const __half2 h = __floats2half2_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&h);
}
__device__ __forceinline__ float ex2f(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float2 sub2(float2 a, float b) { return make_float2(a.x - b, a.y - b); }
__device__ __forceinline__ float2 add2(float2 a, float2 b) { return make_float2(a.x + b.x, a.y + b.y); }
__device__ __forceinline__ float sigmH(float x) { return 1.f / (1.f + __expf(-x)); }
__device__ __forceinline__ uint32_t swOff(int r, int c, int rows) {
  return (c >> 3) * rows * 128 + r * 128 + (((c & 7) ^ (r & 7)) << 4);
}
__device__ __forceinline__ void mmaF16(uint32_t d, uint64_t a, uint64_t b, uint32_t id, bool acc) {
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\ttcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n\t}\n"
               :: "r"(d), "l"(a), "l"(b), "r"(id), "r"((uint32_t)acc));
}
__device__ __forceinline__ void mmaF16ts(uint32_t d, uint32_t a, uint64_t b, uint32_t id, bool acc) {
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\ttcgen05.mma.cta_group::1.kind::f16 [%0], [%1], %2, %3, p;\n\t}\n"
               :: "r"(d), "r"(a), "l"(b), "r"(id), "r"((uint32_t)acc));
}
__device__ __forceinline__ void mma2F16(uint32_t d, uint64_t a, uint64_t b, uint32_t id, bool acc) {
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\ttcgen05.mma.cta_group::2.kind::f16 [%0], %1, %2, %3, p;\n\t}\n"
               :: "r"(d), "l"(a), "l"(b), "r"(id), "r"((uint32_t)acc));
}
__device__ __forceinline__ void commit(uint64_t* m) {
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" :: "r"(sa(m)) : "memory");
}
__device__ __forceinline__ void commit2(uint64_t* m) {
  asm volatile("tcgen05.commit.cta_group::2.mbarrier::arrive::one.shared::cluster.multicast::cluster.b64 [%0], %1;"
               :: "r"(sa(m)), "h"((uint16_t)3) : "memory");
}
__device__ __forceinline__ void arriveEven(uint64_t* m) {
  asm volatile("{\n\t.reg .b32 a;\n\tmapa.shared::cluster.u32 a, %0, 0;\n\tmbarrier.arrive.release.cluster.shared::cluster.b64 _, [a];\n\t}\n"
               :: "r"(sa(m)) : "memory");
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
               :: "r"(sa(m)), "r"(parity), "r"((uint32_t)0x989680u) : "memory");
}
__device__ __forceinline__ void fenceBefore() { asm volatile("tcgen05.fence::before_thread_sync;" ::: "memory"); }
__device__ __forceinline__ void fenceAfter()  { asm volatile("tcgen05.fence::after_thread_sync;" ::: "memory"); }
__device__ __forceinline__ void fenceProxy()  { asm volatile("fence.proxy.async.shared::cta;" ::: "memory"); }
__device__ __forceinline__ void clusterSync() {
  asm volatile("barrier.cluster.arrive.release.aligned; barrier.cluster.wait.acquire.aligned;" ::: "memory");
}
__device__ __forceinline__ void epiSync() { asm volatile("barrier.cta.sync 1, 128;" ::: "memory"); }
__device__ __forceinline__ void tma3(void* dst, const CUtensorMap* map, int c0, int c1, int c2, uint64_t* m) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
               :: "r"(sa(dst)), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(c2), "r"(sa(m)) : "memory");
}
__device__ __forceinline__ void tmaStore3(const CUtensorMap* map, const void* src, int c0, int c1, int c2) {
  asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];"
               :: "l"((uint64_t)map), "r"(sa(src)), "r"(c0), "r"(c1), "r"(c2) : "memory");
}
__device__ __forceinline__ void bulkCommit() { asm volatile("cp.async.bulk.commit_group;" ::: "memory"); }
template <int N> __device__ __forceinline__ void bulkWaitRead() { asm volatile("cp.async.bulk.wait_group.read %0;" :: "n"(N) : "memory"); }
template <int N> __device__ __forceinline__ void bulkWait()     { asm volatile("cp.async.bulk.wait_group %0;" :: "n"(N) : "memory"); }

#define TC5F16_R32_OUT(r) "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]), \
  "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15]), \
  "=r"(r[16]), "=r"(r[17]), "=r"(r[18]), "=r"(r[19]), "=r"(r[20]), "=r"(r[21]), "=r"(r[22]), "=r"(r[23]), \
  "=r"(r[24]), "=r"(r[25]), "=r"(r[26]), "=r"(r[27]), "=r"(r[28]), "=r"(r[29]), "=r"(r[30]), "=r"(r[31])
#define TC5F16_R32_IN(r) "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]), "r"(r[4]), "r"(r[5]), "r"(r[6]), "r"(r[7]), \
  "r"(r[8]), "r"(r[9]), "r"(r[10]), "r"(r[11]), "r"(r[12]), "r"(r[13]), "r"(r[14]), "r"(r[15]), \
  "r"(r[16]), "r"(r[17]), "r"(r[18]), "r"(r[19]), "r"(r[20]), "r"(r[21]), "r"(r[22]), "r"(r[23]), \
  "r"(r[24]), "r"(r[25]), "r"(r[26]), "r"(r[27]), "r"(r[28]), "r"(r[29]), "r"(r[30]), "r"(r[31])

__device__ __forceinline__ void ld32(uint32_t addr, uint32_t* r) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
               "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];"
               : TC5F16_R32_OUT(r) : "r"(addr));
}
__device__ __forceinline__ void ld16(uint32_t addr, uint32_t* r) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x16.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, [%16];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]),
                 "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15])
               : "r"(addr));
}
__device__ __forceinline__ void st32(uint32_t addr, const uint32_t* r) {
  asm volatile("tcgen05.st.sync.aligned.32x32b.x32.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,"
               "%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32};"
               :: "r"(addr), TC5F16_R32_IN(r));
}
__device__ __forceinline__ void ldWait() { asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void stWait() { asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory"); }

struct QuadLn {
  float sc[32], of[32];
  __device__ void init(const float* lnS, int lane) {
    const int q = lane & 3;
#pragma unroll
    for (int i = 0; i < 32; ++i) { sc[i] = lnS[32 * q + i]; of[i] = lnS[C128 + 32 * q + i]; }
  }
  __device__ void run(unsigned char* R, int warpIdx, int nWarps, int lane) const {
    const int q = lane & 3;
    for (int r = warpIdx * 8 + (lane >> 2); r < TM; r += 8 * nWarps) {
      float v[32];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const uint4 w = *reinterpret_cast<const uint4*>(R + swOff(r, 4 * q + j, TM));
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float2 f = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&(&w.x)[e]));
          v[8 * j + 2 * e] = f.x; v[8 * j + 2 * e + 1] = f.y;
        }
      }
      float s0 = 0.f, s1 = 0.f;
#pragma unroll
      for (int i = 0; i < 32; i += 2) { s0 += v[i]; s1 += v[i + 1]; }
      float sum = s0 + s1;
      sum += __shfl_xor_sync(~0u, sum, 1); sum += __shfl_xor_sync(~0u, sum, 2);
      const float mean = sum * (1.f / C128);
      float q0 = 0.f, q1 = 0.f;
#pragma unroll
      for (int i = 0; i < 32; i += 2) { const float d0 = v[i] - mean, d1 = v[i + 1] - mean; q0 += d0 * d0; q1 += d1 * d1; }
      float qd = q0 + q1;
      qd += __shfl_xor_sync(~0u, qd, 1); qd += __shfl_xor_sync(~0u, qd, 2);
      const float inv = rsqrtf(qd * (1.f / C128) + 1e-5f);
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        uint4 w;
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const int i = 8 * j + 2 * e;
          (&w.x)[e] = f16x2((v[i] - mean) * inv * sc[i] + of[i], (v[i + 1] - mean) * inv * sc[i + 1] + of[i + 1]);
        }
        *reinterpret_cast<uint4*>(R + swOff(r, 4 * q + j, TM)) = w;
      }
    }
  }
};
#endif  // LF_TC5F16_DEV

// Runtime sm_100a architecture probe (no kernel launch required)
#if LF_TC5F16_DEV
__global__ void __launch_bounds__(32) tc5f16ProbeK() {}
#else
__global__ void tc5f16ProbeK() {}
#endif

// Exact K-major transpose (0 dropped mantissa bits under both --no-fp8 and --no-fp8 --approx)
__global__ void kMajorExactK(const half* __restrict__ w, half* __restrict__ t, int K, int N) {
#if LF_TC5F16_DEV
  const unsigned e = blockIdx.x * blockDim.x + threadIdx.x;
  if (e >= (unsigned)K * (unsigned)N) return;
  const unsigned n = e / (unsigned)K, k = e - n * (unsigned)K;
  t[e] = w[(size_t)k * N + n];
#endif
}

// =================================================================================================
// 1. flashTc16K: Exact FP16 D=32 tcgen05 pair attention with direct MN-major V from qkvg (0 vtHK!)
//    R=3, SB=1, TS=4, 16 warps (512 threads), 0 B static SMEM, 0 B stack / 0 spills.
// =================================================================================================
struct Fl16Lay {
  static constexpr int R = 3, WARPS = 16, TS = 4;
  static constexpr uint32_t Q = 0;
  static constexpr uint32_t STAGE = 16384 + R * 8192;  // bias 16KB + R*(K 4KB + V 4KB)
  static constexpr uint32_t ST = Q + 2 * R * 8192;
  static constexpr uint32_t ID = ST + TS * STAGE;
  static constexpr uint32_t MA = ID + 8192;
  static constexpr uint32_t MB = MA + 1024;
  static constexpr uint32_t BAR = MB + 2048;
  static constexpr uint32_t BYTES = BAR + 512;         // 223,744 B <= 232,448 B
  static_assert(BYTES <= 232448, "Fl16Lay SMEM > 232448");
};

__global__ void __launch_bounds__(32 * Fl16Lay::WARPS, 1)
flashTc16K(const __grid_constant__ CUtensorMap mapB, const __grid_constant__ CUtensorMap mapKV,
           const half* __restrict__ qkvg, half* __restrict__ out,
           int n, int heads, int rows, float scale, const float* __restrict__ qBias, int G) {
#if LF_TC5F16_DEV
  using L = Fl16Lay;
  constexpr int R = L::R, D = 32, MW = 4 * R, LW = 5 * R, TS = L::TS;
  constexpr float LAZYH = 8.f;
  constexpr uint32_t OCOL = 64 * R, PCOL = OCOL + 32 * R;
  extern __shared__ __align__(1024) unsigned char sm[];
  uint64_t* kvFull = reinterpret_cast<uint64_t*>(sm + L::BAR);
  uint64_t *kvFree = kvFull + TS, *sFull = kvFree + TS, *sRead = sFull + R,
           *pFull = sRead + R, *pFree = pFull + 2 * R, *qFull = pFree + 2 * R;
  uint32_t& tmBase = *reinterpret_cast<uint32_t*>(qFull + 2);
  const int W = heads * D, nqt = (n + TQ - 1) / TQ, nrg = (rows + R - 1) / R, nk = (n + TK - 1) / TK;
  const unsigned per = (unsigned)nqt * nrg, items = per * heads;
  const int mine = items > blockIdx.x ? (int)((items - blockIdx.x + gridDim.x - 1) / gridDim.x) : 0;
  auto decode = [&](int k, int& h, int& q0, int& rg) {
    const unsigned w = blockIdx.x + (unsigned)k * gridDim.x, r0 = w % per;
    h = (int)(w / per);
    const unsigned group = r0 / (G * nqt), within = r0 % (G * nqt), left = nrg - group * G, gsz = left < (unsigned)G ? left : G;
    rg = (int)(group * G + within % gsz);
    q0 = (int)(within / gsz) * TQ;
  };
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const uint32_t base = sa(sm);
  if (warp == MW) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 512;" :: "r"(sa(&tmBase)));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  }
  if (tid == 0) {
    for (int s = 0; s < TS; ++s) { barInit(kvFull + s, 1); barInit(kvFree + s, R); }
    for (int i = 0; i < R; ++i) { barInit(sFull + i, 1); barInit(sRead + i, 4); }
    for (int i = 0; i < 2 * R; ++i) { barInit(pFull + i, 4); barInit(pFree + i, 1); }
    for (int i = 0; i < 2; ++i) barInit(qFull + i, 4 * R);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  for (int i = tid; i < 8192 / 16; i += blockDim.x) {
    const int kc = i / 64, g = (i / 8) % 8, rr = i & 7, nn = (g * 8 + rr) & 63;
    uint4 v = make_uint4(0, 0, 0, 0);
    if (nn / 8 == kc) {
      const int k = nn & 7, slot = k >> 1;
      const uint32_t wv = (k & 1) ? 0x3C000000u : 0x3C00u;
      v = make_uint4(slot == 0 ? wv : 0u, slot == 1 ? wv : 0u, slot == 2 ? wv : 0u, slot == 3 ? wv : 0u);
    }
    *reinterpret_cast<uint4*>(sm + L::ID + i * 16) = v;
  }
  for (int i = tid; i < 16; i += blockDim.x)
    *reinterpret_cast<uint4*>(sm + L::MA + i * 16) = make_uint4(i < 8 ? 0x3C00u : 0u, 0, 0, 0);
  for (int i = tid; i < 2048 / 16; i += blockDim.x) {
    const int kc = i >> 6, u = i & 63, valid = n - (n - 1) / TK * TK;
    *reinterpret_cast<uint4*>(sm + L::MB + i * 16) = make_uint4(kc == 0 && u >= valid ? 0xF753u : 0u, 0, 0, 0);
  }
  fenceProxy(); fenceBefore(); __syncthreads(); fenceAfter();
  const uint32_t tm = tmBase;
  const int T = mine * nk;
  if (warp == LW) {
    if (lane == 0) {
      int s = 0, u = 0;
      for (int k = 0; k < mine; ++k) {
        int h, q0, rg; decode(k, h, q0, rg);
        int row[R];
#pragma unroll
        for (int r = 0; r < R; ++r) row[r] = min(rg * R + r, rows - 1);
        for (int j = 0; j < nk; ++j) {
          if (u > 0) barWait(kvFree + s, (u - 1) & 1);
          barExpect(kvFull + s, 16384 + R * 8192);
          unsigned char* st = sm + L::ST + s * L::STAGE;
          tma3(st, &mapB, j * TK, q0, h, kvFull + s);
#pragma unroll
          for (int r = 0; r < R; ++r) {
            tma3(st + 16384 + r * 8192,        &mapKV, W + h * D,     j * TK, row[r], kvFull + s);
            tma3(st + 16384 + r * 8192 + 4096, &mapKV, 2 * W + h * D, j * TK, row[r], kvFull + s);
          }
          if (++s == TS) { s = 0; ++u; }
        }
      }
    }
  } else if (warp >= MW) {
    if (lane == 0) {
      const int r = warp - MW;
      constexpr uint32_t IDB = idesc(TQ, TK), IDQK = idesc(TQ, TK);
      constexpr uint32_t IDPV_MN = idesc(TQ, D) | (1u << 16);
      const uint64_t dBias = sdesc(base + L::ST, 16, 1024, SW128), dId = sdesc(base + L::ID, 1024, 128),
                     dQ = sdesc(base + L::Q, 2048, 128),
                     dK = sdesc(base + L::ST + 16384, 16, 512, SW64),
                     dV = sdesc(base + L::ST + 16384 + 4096, 16, 512, SW64),
                     dMA = sdesc(base + L::MA, 128, 0), dMB = sdesc(base + L::MB, 1024, 128);
      int ts = 0, ks = 0, js = 0, ss = 0;
      auto S = [&]() {
        const int i = r;
        barWait(kvFull + ss, (ts / TS) & 1);
        if (js == 0) barWait(qFull + (ks & 1), (ks >> 1) & 1);
        if (ts >= 1) barWait(sRead + i, (ts - 1) & 1);
        fenceAfter();
        const uint32_t so = ss * L::STAGE >> 4, d = tm + i * TK;
#pragma unroll
        for (int c = 0; c < 4; ++c) mmaF16(d, dBias + so + c * 2, dId + c * (2 * 1024 >> 4), IDB, c > 0);
#pragma unroll
        for (int c = 0; c < 2; ++c)
          mmaF16(d, dQ + ((((ks & 1) * R + r) * 8192 + c * 4096) >> 4), dK + so + ((r * 8192 + c * 32) >> 4), IDQK, true);
        if (js == nk - 1 && n % TK) mmaF16(d, dMA, dMB, IDB, true);
        commit(sFull + i);
        ++ts; if (++ss == TS) ss = 0; if (++js == nk) { js = 0; ++ks; }
      };
      if (T > 0) S();
      int j = 0, s = 0;
      for (int t = 0; t < T; ++t) {
        if (t + 1 < T) S();
        const uint32_t so = s * L::STAGE >> 4;
        const int i = r * 2 + (t & 1);
        barWait(pFull + i, (t >> 1) & 1);
        fenceAfter();
#pragma unroll
        for (int c = 0; c < 4; ++c)
          mmaF16ts(tm + OCOL + 32 * r, tm + PCOL + 32 * i + 8 * c, dV + so + ((r * 8192 + c * 1024) >> 4), IDPV_MN, j > 0 || c > 0);
        commit(pFree + i);
        commit(kvFree + s);
        if (++s == TS) s = 0;
        if (++j == nk) j = 0;
      }
    }
  } else {
    const int r = warp >> 2, sub = warp & 3, ql = tid & 127;
    const uint32_t lane0 = (uint32_t)(sub * 32) << 16, tmO = tm + OCOL + 32 * r + lane0;
    const float qs = scale * LOG2E;
    auto convQ = [&](int k) {
      int h, q0, rg; decode(k, h, q0, rg);
      const int q = q0 + ql, row = min(rg * R + r, rows - 1);
      const half* p = qkvg + ((size_t)row * n + q) * (size_t)(4 * W) + h * D;
      unsigned char* Qs = sm + L::Q + ((k & 1) * R + r) * 8192 + (ql >> 3) * 128 + (ql & 7) * 16;
#pragma unroll
      for (int c = 0; c < 4; ++c) {
        const uint4 raw = q < n ? *reinterpret_cast<const uint4*>(p + 8 * c) : make_uint4(0, 0, 0, 0);
        uint32_t w[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          float2 f = __half22float2(*reinterpret_cast<const half2*>(&(&raw.x)[e]));
          if (qBias && q < n) { f.x += qBias[h * D + 8 * c + 2 * e]; f.y += qBias[h * D + 8 * c + 2 * e + 1]; }
          w[e] = f16x2(f.x * qs, f.y * qs);
        }
        *reinterpret_cast<uint4*>(Qs + c * 2048) = make_uint4(w[0], w[1], w[2], w[3]);
      }
      fenceProxy(); __syncwarp(); if (lane == 0) barArrive(qFull + (k & 1));
    };
    if (mine > 0) convQ(0);
    for (int k = 0; k < mine; ++k) {
      int h, q0, rg; decode(k, h, q0, rg);
      const int q = q0 + ql, row = rg * R + r;
      if (k + 1 < mine) convQ(k + 1);
      float mx = -INFINITY, lsum = 0.f;
      for (int j = 0; j < nk; ++j) {
        const int t = k * nk + j, i = r * 2 + (t & 1), is = r;
        barWait(sFull + is, t & 1);
        fenceAfter();
        uint32_t xr[TK]; ld32(tm + is * TK + lane0, xr); ld32(tm + is * TK + lane0 + 32, xr + 32); ldWait();
        fenceBefore(); __syncwarp(); if (lane == 0) barArrive(sRead + is);
        auto xf = [&](int idx) __attribute__((always_inline)) -> float { return __uint_as_float(xr[idx]); };
        float m8[8];
#pragma unroll
        for (int c = 0; c < 8; ++c) m8[c] = fmaxf(xf(c), xf(8 + c));
#pragma unroll
        for (int u = 16; u < TK; u += 16)
#pragma unroll
          for (int c = 0; c < 8; ++c) m8[c] = fmaxf(m8[c], fmaxf(xf(u + c), xf(u + 8 + c)));
        const float rmax = fmaxf(fmaxf(fmaxf(m8[0], m8[1]), fmaxf(m8[2], m8[3])), fmaxf(fmaxf(m8[4], m8[5]), fmaxf(m8[6], m8[7])));
        float alpha = 1.f;
        if (rmax > mx + LAZYH) {
          const float nm = __half2float(__float2half_rn(rmax));
          alpha = mx == -INFINITY ? 1.f : ex2f(mx - nm);
          mx = nm;
          lsum *= alpha;
        }
        if (j > 0 && __any_sync(~0u, alpha != 1.f)) {
          barWait(pFree + r * 2 + ((t - 1) & 1), ((t - 1) >> 1) & 1);
          fenceAfter();
          uint32_t ov[32]; ld32(tmO, ov); ldWait();
#pragma unroll
          for (int u = 0; u < 32; ++u) ov[u] = __float_as_uint(__uint_as_float(ov[u]) * alpha);
          st32(tmO, ov); stWait();
        }
        uint32_t pw[32];
        float2 ps = make_float2(0.f, 0.f);
#pragma unroll
        for (int c = 0; c < 32; ++c) {
          const float2 d = sub2(make_float2(xf(2 * c), xf(2 * c + 1)), mx);
          const float2 e = make_float2(ex2f(d.x), ex2f(d.y));
          pw[c] = f16x2(e.x, e.y);
          ps = add2(ps, e);
        }
        lsum += ps.x + ps.y;
        if (t >= 2) { barWait(pFree + i, ((t - 2) >> 1) & 1); fenceAfter(); }
        st32(tm + PCOL + 32 * i + lane0, pw); stWait();
        fenceBefore(); __syncwarp(); if (lane == 0) barArrive(pFull + i);
      }
      const int tl = k * nk + nk - 1;
      barWait(pFree + r * 2 + (tl & 1), (tl >> 1) & 1); fenceAfter();
      uint4 gv[4];
      const half* gp = qkvg + ((size_t)min(row, rows - 1) * n + min(q, n - 1)) * (size_t)(4 * W) + 3 * W + h * D;
#pragma unroll
      for (int c = 0; c < 4; ++c) gv[c] = *reinterpret_cast<const uint4*>(gp + 8 * c);
      uint32_t ov[32]; ld32(tmO, ov); ldWait();
      if (q < n && row < rows) {
        const float inv = 1.f / lsum;
        half* o = out + ((size_t)row * n + q) * (size_t)W + h * D;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          uint32_t res[4];
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const float2 a = __half22float2(*reinterpret_cast<const half2*>(&(&gv[c].x)[e]));
            const float v0 = __uint_as_float(ov[8 * c + 2 * e])     * inv / (1.f + __expf(-a.x));
            const float v1 = __uint_as_float(ov[8 * c + 2 * e + 1]) * inv / (1.f + __expf(-a.y));
            res[e] = f16x2(v0, v1);
          }
          *reinterpret_cast<uint4*>(o + 8 * c) = make_uint4(res[0], res[1], res[2], res[3]);
        }
      }
    }
  }
  fenceBefore(); __syncthreads();
  if (warp == MW) { fenceAfter(); asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" :: "r"(tm)); }
#endif
}

// =================================================================================================
// 2. gridInTc16K: Exact FP16 cta_group::1 tcgen05 grid input projection (warp-LN + Q/K/V/G + bias)
//    Replaces legacy mma.sync gridInK in --no-fp8* (-40..44% @ L=1400, -20..22% @ L=400).
// =================================================================================================
struct Gin16Lay {
  static constexpr uint32_t A   = 0;
  static constexpr uint32_t B   = A + 65536;      // 128 KB (512 rows x 128 K)
  static constexpr uint32_t BB  = B + 131072;     // 4 KB (16 rows x 128 K)
  static constexpr uint32_t ST  = BB + 4096;      // 16 KB (2 x 8 KB TMA store staging)
  static constexpr uint32_t LN  = ST + 16384;     // 1 KB
  static constexpr uint32_t BAR = LN + 1024;      // 512 B
  static constexpr uint32_t BYTES = BAR + 512;    // 218,624 B <= 232,448 B
  static_assert(BYTES <= 232448, "Gin16Lay SMEM > 232448");
};

__global__ void __launch_bounds__(320, 1)
gridInTc16K(const __grid_constant__ CUtensorMap mapP, const __grid_constant__ CUtensorMap mapO,
            const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
            const half* __restrict__ WqT, const half* __restrict__ WbT, half* __restrict__ bias,
            int n, int a0, int A, int wa0, bool tr, int heads, int stride, bool swap,
            const float* __restrict__ qb) {
#if LF_TC5F16_DEV
  using L = Gin16Lay;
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
    for (int i = 0; i < 2; ++i) { barInit(ldFull + i, 1); barInit(aFull + i, 4); barInit(aFree + i, 1); barInit(dFull + i, 1); barInit(dFree + i, 4); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  for (int i = tid; i < NQ512 * 16; i += 320) {
    const int r = i >> 4, c = i & 15;
    *reinterpret_cast<uint4*>(sm + L::B + swOff(r, c, NQ512)) = *reinterpret_cast<const uint4*>(WqT + (size_t)r * C128 + c * 8);
  }
  if (hasBias) {
    for (int i = tid; i < 16 * 16; i += 320) {
      const int r = i >> 4, c = i & 15;
      *reinterpret_cast<uint4*>(sm + L::BB + swOff(r, c, 16)) = *reinterpret_cast<const uint4*>(WbT + (size_t)r * C128 + c * 8);
    }
  }
  float* lnS = reinterpret_cast<float*>(sm + L::LN);
  for (int i = tid; i < C128; i += 320) { lnS[i] = lnScale[i]; lnS[C128 + i] = lnOffset[i]; }
  fenceProxy(); fenceBefore(); __syncthreads(); fenceAfter();
  const uint32_t tm = tmBase, base = sa(sm);
  auto tileOf = [&](int k, int& a, int& b0) {
    const size_t t = (size_t)blockIdx.x + (size_t)k * gridDim.x;
    a = (int)(t / nbt); b0 = (int)(t % nbt) * TM;
  };
  if (warp == 9) {
    if (lane == 0) {
      for (int k = 0; k < mine; ++k) {
        int a, b0; tileOf(k, a, b0);
        const int b = k & 1;
        if (k >= 2) barWait(aFree + b, ((k - 2) >> 1) & 1);
        barExpect(ldFull + b, 32768);
        unsigned char* Ab = sm + L::A + b * 32768;
        tma3(Ab, &mapP, 0, b0, a0 + a, ldFull + b);
        tma3(Ab + 16384, &mapP, 64, b0, a0 + a, ldFull + b);
      }
    }
  } else if (warp < 4) {
    // Stock warp-a-row LN (measured 5.9% faster than QuadLn on B200 gridInTc!)
    float sc[4], of[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) { sc[e] = lnS[lane * 4 + e]; of[e] = lnS[C128 + lane * 4 + e]; }
    for (int k = 0; k < mine; ++k) {
      const int b = k & 1;
      barWait(ldFull + b, (k >> 1) & 1);
      unsigned char* Ab = sm + L::A + b * 32768;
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
          for (int o = 16; o; o >>= 1) s += __shfl_xor_sync(~0u, s, o);
          const float mean = s * (1.f / C128);
          float qd = 0.f;
#pragma unroll
          for (int e = 0; e < 4; ++e) { const float d = v[u][e] - mean; qd += d * d; }
          for (int o = 16; o; o >>= 1) qd += __shfl_xor_sync(~0u, qd, o);
          const float inv = rsqrtf(qd * (1.f / C128) + 1e-5f);
          uint2 w;
          w.x = f16x2((v[u][0] - mean) * inv * sc[0] + of[0], (v[u][1] - mean) * inv * sc[1] + of[1]);
          w.y = f16x2((v[u][2] - mean) * inv * sc[2] + of[2], (v[u][3] - mean) * inv * sc[3] + of[3]);
          *reinterpret_cast<uint2*>(Ab + swOff(r0 + 4 * u, lane >> 1, TM) + (lane & 1) * 8) = w;
        }
      }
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
            mmaF16(d, sdesc(Ab + (s >> 2) * TM * 128 + (s & 3) * 32, 16, 1024, SW128),
                   sdesc(bAddr + (s >> 2) * bRows * 128 + (s & 3) * 32, 16, 1024, SW128), id, s > 0);
        };
        take(0, u0); prod(tm, base + L::B, NQ512, ID256); commit(dFull + 0);
        take(1, u1); prod(tm + 256, base + L::B + 256 * 128, NQ512, ID256); commit(dFull + 1);
        if (hasBias) { take(0, u0); prod(tm, base + L::BB, 16, ID16); commit(dFull + 0); }
        commit(aFree + b);
      }
    }
  } else {
    const int sub = warp - 4, rl = sub * 32 + lane;
    const uint32_t lane0 = (uint32_t)(sub * 32) << 16;
    const bool T0 = rl == 0;
    int u0 = 0, u1 = 0, chunk = 0;
    auto wait = [&](int h, int& u) { barWait(dFull + h, u & 1); fenceAfter(); ++u; };
    auto release = [&](int h) { fenceBefore(); __syncwarp(); if (lane == 0) barArrive(dFree + h); };
    auto emit = [&](const uint32_t* x, const float* add, int col, int a, int b0) {
      unsigned char* S = sm + L::ST + (chunk & 1) * 8192;
      if (T0) bulkWaitRead<1>();
      epiSync();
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
      fenceProxy();
      epiSync();
      if (T0) { tmaStore3(&mapO, S, col, b0, a - wa0); bulkCommit(); }
      ++chunk;
    };
    for (int k = 0; k < mine; ++k) {
      int a, b0; tileOf(k, a, b0);
      wait(0, u0);
      for (int c = 0; c < 8; ++c) {
        uint32_t x[32];
        ld32(tm + lane0 + c * 32, x);
        ldWait();
        if (c == 7) release(0);
        emit(x, nullptr, c * 32, a, b0);
      }
      wait(1, u1);
      for (int c = 0; c < 8; ++c) {
        uint32_t x[32];
        ld32(tm + lane0 + 256 + c * 32, x);
        ldWait();
        if (c == 7) release(1);
        emit(x, (c >= 4 && qb) ? qb + (c - 4) * 32 : nullptr, 2 * C128 + c * 32, a, b0);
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
  if (warp == 8) { fenceAfter(); asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" :: "r"(tm)); }
#endif
}

// =================================================================================================
// 3. triInTc16K: Exact BF16 cta_group::2 tcgen05 triangle input projection (QuadLn + coalesced uint4)
//    Replaces legacy mma.sync triIn256K in --no-fp8* (-36.5% @ L=1400, -19.1% @ L=400).
// =================================================================================================
struct Tri16Lay {
  static constexpr uint32_t A   = 0;             // 2 x 32 KB = 64 KB
  static constexpr uint32_t WP  = A + 65536;     // 32 KB (128 cols x 128 K per CTA)
  static constexpr uint32_t WG  = WP + 32768;    // 32 KB
  static constexpr uint32_t WL  = WG + 32768;    // 16 KB (64 cols x 128 K per CTA)
  static constexpr uint32_t T2  = WL + 16384;    // 32 KB dedicated t2 TMA staging
  static constexpr uint32_t AB  = T2 + 32768;    // 8 KB (16 ch x 128 bf16 x 2 planes)
  static constexpr uint32_t LN  = AB + 8192;     // 1 KB
  static constexpr uint32_t BAR = LN + 1024;     // 512 B
  static constexpr uint32_t BYTES = BAR + 512;   // 189,952 B <= 232,448 B
  static_assert(BYTES <= 232448, "Tri16Lay SMEM > 232448");
};

__global__ void __launch_bounds__(320, 1)
triInTc16K(const __grid_constant__ CUtensorMap mapP, const __grid_constant__ CUtensorMap mapT,
           const float* __restrict__ mask, const float* __restrict__ lnScale, const float* __restrict__ lnOffset,
           const half* __restrict__ WpT, const half* __restrict__ WgT, const half* __restrict__ WlT,
           __nv_bfloat16* __restrict__ aOut, __nv_bfloat16* __restrict__ bOut,
           int n, int np, size_t cs, bool T) {
#if LF_TC5F16_DEV
  using L = Tri16Lay;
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
      barInit(dFull + i, 1); barInit(dFree + i, 8);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  for (int i = tid; i < 128 * 16; i += 320) {
    const int r = i >> 4, c = i & 15;
    *reinterpret_cast<uint4*>(sm + L::WP + swOff(r, c, 128)) = *reinterpret_cast<const uint4*>(WpT + (size_t)(rank * 128 + r) * C128 + c * 8);
    *reinterpret_cast<uint4*>(sm + L::WG + swOff(r, c, 128)) = *reinterpret_cast<const uint4*>(WgT + (size_t)(rank * 128 + r) * C128 + c * 8);
    if (r < 64)
      *reinterpret_cast<uint4*>(sm + L::WL + swOff(r, c, 64)) = *reinterpret_cast<const uint4*>(WlT + (size_t)(rank * 64 + r) * C128 + c * 8);
  }
  float* lnS = reinterpret_cast<float*>(sm + L::LN);
  for (int i = tid; i < C128; i += 320) { lnS[i] = lnScale[i]; lnS[C128 + i] = lnOffset[i]; }
  fenceProxy(); fenceBefore(); __syncthreads(); clusterSync(); fenceAfter();
  const uint32_t tm = tmBase, base = sa(sm);
  auto tileOf = [&](int k, int& i, int& b0, bool& validTile) {
    const size_t t = ((size_t)cid + (size_t)k * ncl) * 2 + (size_t)rank;
    validTile = t < tiles;
    const size_t tc = validTile ? t : (tiles - 1);
    i = (int)(tc / nbt); b0 = (int)(tc % nbt) * TM;
  };
  if (warp == 9) {
    if (lane == 0) {
      for (int k = 0; k < mine; ++k) {
        int i, b0; bool vt; tileOf(k, i, b0, vt);
        const int b = k & 1;
        if (k >= 2) barWait(aFree + b, ((k - 2) >> 1) & 1);
        barExpect(ldFull + b, 32768);
        unsigned char* Ab = sm + L::A + b * 32768;
        tma3(Ab, &mapP, 0, b0, i, ldFull + b);
        tma3(Ab + 16384, &mapP, 64, b0, i, ldFull + b);
      }
    }
  } else if (warp < 4) {
    QuadLn ln; ln.init(lnS, lane);
    for (int k = 0; k < mine; ++k) {
      const int b = k & 1;
      barWait(ldFull + b, (k >> 1) & 1);
      ln.run(sm + L::A + b * 32768, warp, 4, lane);
      fenceProxy(); __syncwarp();
      if (lane == 0) barArrive(aFull + b);
    }
  } else if (warp == 8) {
    if (lane == 0 && rank == 1) {
      for (int k = 0; k < mine; ++k) { const int b = k & 1; barWait(aFull + b, (k >> 1) & 1); arriveEven(aBoth + b); }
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
    for (int k = 0; k < mine; ++k) {
      int i, b0; bool vt; tileOf(k, i, b0, vt);
      const int j = b0 + rl;
      float m = 0.f;
      if (vt && i < n && j < n) m = mask ? mask[T ? (size_t)j * n + i : (size_t)i * n + j] : 1.f;
      wait(0, u0); wait(1, u1);
      __nv_bfloat16* sa16 = reinterpret_cast<__nv_bfloat16*>(sm + L::AB);
      __nv_bfloat16* sb16 = reinterpret_cast<__nv_bfloat16*>(sm + L::AB + 4096);
      for (int c = 0; c < 8; ++c) {
        uint32_t p[32], g[32];
        ld32(tm + lane0 + c * 32, p);
        ld32(tm + lane0 + 256 + c * 32, g);
        ldWait();
        if (c == 7) { release(1); release(0); }
#pragma unroll
        for (int e = 0; e < 16; ++e) {
          const float va = __uint_as_float(p[2 * e])     * sigmH(__uint_as_float(g[2 * e]))     * m;
          const float vb = __uint_as_float(p[2 * e + 1]) * sigmH(__uint_as_float(g[2 * e + 1])) * m;
          sa16[e * 128 + rl] = __float2bfloat16_rn(va);
          sb16[e * 128 + rl] = __float2bfloat16_rn(vb);
        }
        epiSync();
        if (vt) {
#pragma unroll
          for (int u = 0; u < 2; ++u) {
            const int idx = rl + u * 128;
            const int ch = idx >> 4, jblk = (idx & 15) * 8;
            if (b0 + jblk < np) {
              const size_t off = (size_t)(16 * c + ch) * cs + (size_t)i * np + (size_t)(b0 + jblk);
              *reinterpret_cast<uint4*>(aOut + off) = *reinterpret_cast<const uint4*>(sa16 + ch * 128 + jblk);
              *reinterpret_cast<uint4*>(bOut + off) = *reinterpret_cast<const uint4*>(sb16 + ch * 128 + jblk);
            }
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
      fenceProxy(); epiSync();
      if (T0 && vt) {
        tmaStore3(&mapT, S, 0, b0, i);
        tmaStore3(&mapT, S + 16384, 64, b0, i);
        bulkCommit();
      }
    }
    if (T0) bulkWait<0>();
  }
  fenceBefore(); __syncthreads(); clusterSync();
  if (warp == 8) { fenceAfter(); asm volatile("tcgen05.dealloc.cta_group::2.sync.aligned.b32 %0, 512;" :: "r"(tm)); }
#endif
}

inline void ck(cudaError_t e, const char* what) {
  if (e != cudaSuccess) { fprintf(stderr, "tc5f16: %s: %s\n", what, cudaGetErrorString(e)); std::exit(1); }
}

}  // namespace

bool ready() {
  static thread_local int on = -1;
  if (on < 0) {
    on = 0;
    int dev = 0, maj = 0, min = 0;
    if (cudaGetDevice(&dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
        maj == 10 && min == 0) {
      cudaFuncAttributes a{};
      if (cudaFuncGetAttributes(&a, tc5f16ProbeK) == cudaSuccess && a.maxThreadsPerBlock == 32) on = 1;
    }
  }
  return on == 1;
}

void kMajorExactLaunch(const half* w, half* t, int K, int N, cudaStream_t stream) {
  const unsigned blocks = (unsigned)(((size_t)K * N + 255) / 256);
  kMajorExactK<<<blocks, 256, 0, stream>>>(w, t, K, N);
  ck(cudaGetLastError(), "kMajorExactK");
}

void flashTc16Launch(const CUtensorMap& mb, const CUtensorMap& mkv, const half* qkvg, half* out,
                     int n, int heads, int rows, float scale, const float* qBias, int sms, cudaStream_t stream) {
  static thread_local bool attr = false;
  if (!attr) { ck(cudaFuncSetAttribute(flashTc16K, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Fl16Lay::BYTES), "flashTc16K smem"); attr = true; }
  const unsigned items = (unsigned)((n + TQ - 1) / TQ) * (unsigned)((rows + Fl16Lay::R - 1) / Fl16Lay::R) * (unsigned)heads;
  const unsigned grid = std::min<unsigned>(items, (unsigned)sms);
  flashTc16K<<<grid, 32 * Fl16Lay::WARPS, Fl16Lay::BYTES, stream>>>(mb, mkv, qkvg, out, n, heads, rows, scale, qBias, TC_GROUP);
  ck(cudaGetLastError(), "flashTc16K");
}

void gridInTc16Launch(const CUtensorMap& mp, const CUtensorMap& mo,
                      const float* lnScale, const float* lnOffset,
                      const half* WqT, const half* WbT, half* bias,
                      int n, int a0, int A, int wa0, bool tr, int heads, int stride, bool swap,
                      const float* qb, int sms, cudaStream_t stream) {
  static thread_local bool attr = false;
  if (!attr) { ck(cudaFuncSetAttribute(gridInTc16K, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Gin16Lay::BYTES), "gridInTc16K smem"); attr = true; }
  const unsigned grid = (unsigned)std::min<size_t>((size_t)A * (size_t)((n + TM - 1) / TM), (size_t)sms);
  gridInTc16K<<<grid, 320, Gin16Lay::BYTES, stream>>>(mp, mo, lnScale, lnOffset, WqT, WbT, bias, n, a0, A, wa0, tr, heads, stride, swap, qb);
  ck(cudaGetLastError(), "gridInTc16K");
}

void triInTc16Launch(const CUtensorMap& mp, const CUtensorMap& mt,
                     const float* mask, const float* lnScale, const float* lnOffset,
                     const half* WpT, const half* WgT, const half* WlT,
                     __nv_bfloat16* aOut, __nv_bfloat16* bOut,
                     int n, int np, size_t cs, bool T, int sms, cudaStream_t stream) {
  static thread_local bool attr = false;
  if (!attr) { ck(cudaFuncSetAttribute(triInTc16K, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Tri16Lay::BYTES), "triInTc16K smem"); attr = true; }
  const size_t tiles = (size_t)np * (size_t)((np + TM - 1) / TM);
  const unsigned grid2 = (unsigned)(2 * std::min<size_t>((tiles + 1) / 2, (size_t)(sms / 2)));
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(grid2);
  cfg.blockDim = dim3(320);
  cfg.dynamicSmemBytes = Tri16Lay::BYTES;
  cfg.stream = stream;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim = {2, 1, 1};
  cfg.attrs = at;
  cfg.numAttrs = 1;
  ck(cudaLaunchKernelEx(&cfg, triInTc16K, mp, mt, mask, lnScale, lnOffset, WpT, WgT, WlT, aOut, bOut, n, np, cs, T), "triInTc16K");
}

}  // namespace tc5f16
#endif  // LF_TC5_FP16

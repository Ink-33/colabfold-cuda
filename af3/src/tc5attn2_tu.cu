// tc5attn2_tu.cu - Separate translation unit for B200 (sm_100a, tcgen05) Wave-2 attention kernels.
// Guarded by LF_TC5_ATTN2 (default 1; 0 compiles to an empty TU) and __CUDA_ARCH_FEAT_SM100_ALL (empty stubs on
// non-sm_100a architectures; ready() probes maxThreadsPerBlock==32 on sm_100a so plain compute_100 PTX stays off).
#include "tc5attn2.h"

#if LF_TC5_ATTN2
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

namespace tc5attn2 {

#if defined(__CUDA_ARCH_FEAT_SM100_ALL)
#define LF_TC5A2_DEV 1
#else
#define LF_TC5A2_DEV 0
#endif

namespace detail {

[[maybe_unused]] constexpr int TQ = 128;
[[maybe_unused]] constexpr int TK = 64;
[[maybe_unused]] constexpr int TC_GROUP = 8;

#if LF_TC5A2_DEV
constexpr float LOG2E = 1.4426950408889634f;
constexpr float LAZYH = 8.f;
constexpr float LAZY8 = 3.f;
constexpr float OFF8 = 5.f;
constexpr uint32_t SW128 = 2;
constexpr uint32_t SW64 = 4;
constexpr uint32_t SW32 = 6;

__device__ __forceinline__ uint32_t sa(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__host__ __device__ constexpr uint32_t idesc(int M, int N) {
  return (1u << 4) | ((uint32_t)(N >> 3) << 17) | ((uint32_t)(M >> 4) << 24);
}
__device__ __forceinline__ uint64_t sdesc(uint32_t addr, uint32_t lbo, uint32_t sbo, uint32_t layout = 0) {
  return ((uint64_t)(addr >> 4) & 0x3fff) | ((uint64_t)((lbo >> 4) & 0x3fff) << 16) |
         ((uint64_t)((sbo >> 4) & 0x3fff) << 32) | (1ull << 46) | ((uint64_t)layout << 61);
}
__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + __expf(-x)); }
__device__ __forceinline__ __half2 asH2(uint32_t u) { return *reinterpret_cast<__half2*>(&u); }
__device__ __forceinline__ uint32_t f16x2(float lo, float hi) {
  uint32_t r;
  asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ uint32_t bf16x2(float lo, float hi) {
  const __nv_bfloat162 b = __floats2bfloat162_rn(lo, hi);
  return *reinterpret_cast<const uint32_t*>(&b);
}
template <class OT>
__device__ __forceinline__ uint32_t out2(float lo, float hi) {
  if constexpr (std::is_same_v<OT, half>) return f16x2(lo, hi);
  else return bf16x2(lo, hi);
}
__device__ __forceinline__ float ex2f(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ unsigned short e4m3x2(float lo, float hi) {
  unsigned short r;
  asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(hi), "f"(lo));
  return r;
}
__device__ __forceinline__ float2 sub2(float2 a, float b) {
  uint64_t r;
  const uint64_t x = ((uint64_t)__float_as_uint(a.y) << 32) | __float_as_uint(a.x);
  const uint64_t y = ((uint64_t)__float_as_uint(-b) << 32) | __float_as_uint(-b);
  asm("add.rn.f32x2 %0, %1, %2;" : "=l"(r) : "l"(x), "l"(y));
  return make_float2(__uint_as_float((uint32_t)r), __uint_as_float((uint32_t)(r >> 32)));
}
__device__ __forceinline__ float2 add2(float2 a, float2 b) {
  uint64_t r;
  const uint64_t x = ((uint64_t)__float_as_uint(a.y) << 32) | __float_as_uint(a.x);
  const uint64_t y = ((uint64_t)__float_as_uint(b.y) << 32) | __float_as_uint(b.x);
  asm("add.rn.f32x2 %0, %1, %2;" : "=l"(r) : "l"(x), "l"(y));
  return make_float2(__uint_as_float((uint32_t)r), __uint_as_float((uint32_t)(r >> 32)));
}
// Raw IEEE bit checks (immune to --use_fast_math) for KITE !isfinite protection
__device__ __forceinline__ uint32_t nonFinH2(uint32_t u) {
  return (uint32_t)(((u & 0x7C00u) == 0x7C00u) | ((u & 0x7C000000u) == 0x7C000000u));
}
__device__ __forceinline__ uint32_t nonFinF32Bits(uint32_t bits) {
  return (uint32_t)((bits & 0x7F800000u) == 0x7F800000u);
}
__device__ __forceinline__ uint32_t nonFinF32(float v) {
  return nonFinF32Bits(__float_as_uint(v));
}

__device__ __forceinline__ void mmaF16(uint32_t d, uint64_t a, uint64_t b, uint32_t id, bool acc) {
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\ttcgen05.mma.cta_group::1.kind::f16 [%0], %1, %2, %3, p;\n\t}\n"
               :: "r"(d), "l"(a), "l"(b), "r"(id), "r"((uint32_t)acc));
}
__device__ __forceinline__ void mmaF16ts(uint32_t d, uint32_t a, uint64_t b, uint32_t id, bool acc) {
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\ttcgen05.mma.cta_group::1.kind::f16 [%0], [%1], %2, %3, p;\n\t}\n"
               :: "r"(d), "r"(a), "l"(b), "r"(id), "r"((uint32_t)acc));
}
__device__ __forceinline__ void mmaF8(uint32_t d, uint64_t a, uint64_t b, uint32_t id, bool acc) {
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\ttcgen05.mma.cta_group::1.kind::f8f6f4 [%0], %1, %2, %3, p;\n\t}\n"
               :: "r"(d), "l"(a), "l"(b), "r"(id), "r"((uint32_t)acc));
}
__device__ __forceinline__ void mmaF8ts(uint32_t d, uint32_t a, uint64_t b, uint32_t id, bool acc) {
  asm volatile("{\n\t.reg .pred p;\n\tsetp.ne.b32 p, %4, 0;\n\ttcgen05.mma.cta_group::1.kind::f8f6f4 [%0], [%1], %2, %3, p;\n\t}\n"
               :: "r"(d), "r"(a), "l"(b), "r"(id), "r"((uint32_t)acc));
}
__device__ __forceinline__ void commit(uint64_t* m) {
  asm volatile("tcgen05.commit.cta_group::1.mbarrier::arrive::one.shared::cluster.b64 [%0];" :: "r"(sa(m)) : "memory");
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
__device__ __forceinline__ void tma3(void* dst, const CUtensorMap* map, int c0, int c1, int c2, uint64_t* m) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
               :: "r"(sa(dst)), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(c2), "r"(sa(m)) : "memory");
}
#define TC5A2_R32_OUT(r) "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]), "=r"(r[4]), "=r"(r[5]), "=r"(r[6]), "=r"(r[7]), \
  "=r"(r[8]), "=r"(r[9]), "=r"(r[10]), "=r"(r[11]), "=r"(r[12]), "=r"(r[13]), "=r"(r[14]), "=r"(r[15]), \
  "=r"(r[16]), "=r"(r[17]), "=r"(r[18]), "=r"(r[19]), "=r"(r[20]), "=r"(r[21]), "=r"(r[22]), "=r"(r[23]), \
  "=r"(r[24]), "=r"(r[25]), "=r"(r[26]), "=r"(r[27]), "=r"(r[28]), "=r"(r[29]), "=r"(r[30]), "=r"(r[31])
#define TC5A2_R32_IN(r) "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]), "r"(r[4]), "r"(r[5]), "r"(r[6]), "r"(r[7]), \
  "r"(r[8]), "r"(r[9]), "r"(r[10]), "r"(r[11]), "r"(r[12]), "r"(r[13]), "r"(r[14]), "r"(r[15]), \
  "r"(r[16]), "r"(r[17]), "r"(r[18]), "r"(r[19]), "r"(r[20]), "r"(r[21]), "r"(r[22]), "r"(r[23]), \
  "r"(r[24]), "r"(r[25]), "r"(r[26]), "r"(r[27]), "r"(r[28]), "r"(r[29]), "r"(r[30]), "r"(r[31])
__device__ __forceinline__ void ld32(uint32_t addr, uint32_t* r) {
  asm volatile("tcgen05.ld.sync.aligned.32x32b.x32.b32 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
               "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, [%32];"
               : TC5A2_R32_OUT(r) : "r"(addr));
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
               :: "r"(addr), TC5A2_R32_IN(r) : "memory");
}
__device__ __forceinline__ void st16(uint32_t addr, const uint32_t* r) {
  asm volatile("tcgen05.st.sync.aligned.32x32b.x16.b32 [%0], {%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16};"
               :: "r"(addr), "r"(r[0]), "r"(r[1]), "r"(r[2]), "r"(r[3]), "r"(r[4]), "r"(r[5]), "r"(r[6]), "r"(r[7]),
                  "r"(r[8]), "r"(r[9]), "r"(r[10]), "r"(r[11]), "r"(r[12]), "r"(r[13]), "r"(r[14]), "r"(r[15]) : "memory");
}
__device__ __forceinline__ void ldWait() { asm volatile("tcgen05.wait::ld.sync.aligned;" ::: "memory"); }
__device__ __forceinline__ void stWait() { asm volatile("tcgen05.wait::st.sync.aligned;" ::: "memory"); }

__device__ __forceinline__ void initIdMask(unsigned char* sm, uint32_t offId, uint32_t offMa, uint32_t offMb, int n) {
  const int tid = threadIdx.x;
  for (int i = tid; i < 8192 / 16; i += blockDim.x) {
    const int kc = i / 64, g = (i / 8) % 8, rr = i & 7, nn = (g * 8 + rr) & 63;
    uint4 v = make_uint4(0, 0, 0, 0);
    if (nn / 8 == kc) {
      const int k = nn & 7, slot = k >> 1;
      const uint32_t wv = (k & 1) ? 0x3C000000u : 0x3C00u;
      v = make_uint4(slot == 0 ? wv : 0u, slot == 1 ? wv : 0u, slot == 2 ? wv : 0u, slot == 3 ? wv : 0u);
    }
    *reinterpret_cast<uint4*>(sm + offId + i * 16) = v;
  }
  for (int i = tid; i < 16; i += blockDim.x)
    *reinterpret_cast<uint4*>(sm + offMa + i * 16) = make_uint4(i < 8 ? 0x3C00u : 0u, 0, 0, 0);
  for (int i = tid; i < 2048 / 16; i += blockDim.x) {
    const int kc = i >> 6, u = i & 63, valid = n - (n - 1) / TK * TK;
    *reinterpret_cast<uint4*>(sm + offMb + i * 16) = make_uint4(kc == 0 && u >= valid ? 0xF753u : 0u, 0, 0, 0);
  }
}
#endif  // LF_TC5A2_DEV

// Runtime sm_100a probe (no kernel launch required)
#if LF_TC5A2_DEV
__global__ void __launch_bounds__(32) tc5attn2ProbeK() {}
#else
__global__ void tc5attn2ProbeK() {}
#endif

// =================================================================================================
// 1. A2: Exact FP16 D=64 tcgen05 (R=1, SB=2, TS=2, TV=2, 6w = 192t, 2 CTAs/SM, MN-major V SW128)
// =================================================================================================
struct Fl64F16R1Lay {
  static constexpr int D = 64, R = 1, SB = 2, TS = 2, TV = 2, WARPS = 6;
  static constexpr uint32_t Q = 0;
  static constexpr uint32_t STAGE = 16384 + 8192;
  static constexpr uint32_t VSTAGE = 8192;
  static constexpr uint32_t ST = 2 * 16384;
  static constexpr uint32_t VT = ST + TS * STAGE;
  static constexpr uint32_t ID = VT + TV * VSTAGE;
  static constexpr uint32_t MA = ID + 8192;
  static constexpr uint32_t MB = MA + 1024;
  static constexpr uint32_t BAR = MB + 2048;
  static constexpr uint32_t BYTES = BAR + 512;              // 110,080 B -> 2 CTAs/SM
  static_assert(BYTES <= 115712, "Fl64F16R1Lay must seat 2 CTAs/SM");
};

template <class OT>
#if LF_TC5A2_DEV
__global__ void __launch_bounds__(32 * Fl64F16R1Lay::WARPS, 2)
#else
__global__ void
#endif
flashTc64F16R1K(const __grid_constant__ CUtensorMap mapB, const __grid_constant__ CUtensorMap mapKV,
                const half* __restrict__ qkvg, OT* __restrict__ out,
                int n, int heads, int rows, float scale, const float* __restrict__ qBias,
                size_t outRowStride, size_t outPosStride, int G) {
#if LF_TC5A2_DEV
  using L = Fl64F16R1Lay;
  constexpr int D = L::D, SB = L::SB, TS = L::TS, TV = L::TV, MW = 4, LW = 5;
  constexpr uint32_t OCOL = 128, PCOL = 192;
  extern __shared__ __align__(1024) unsigned char sm[];
  uint64_t* kvFull = reinterpret_cast<uint64_t*>(sm + L::BAR);
  uint64_t *kvFree = kvFull + TS, *vFull = kvFree + TS, *vFree = vFull + TV,
           *sFull = vFree + TV, *sRead = sFull + SB, *pFull = sRead + SB, *pFree = pFull + 2, *qFull = pFree + 2;
  uint32_t& tmBase = *reinterpret_cast<uint32_t*>(qFull + 2);
  const int W = heads * D, nqt = (n + TQ - 1) / TQ, nk = (n + TK - 1) / TK;
  const unsigned per = (unsigned)nqt * (unsigned)rows, items = per * (unsigned)heads;
  const int mine = items > blockIdx.x ? (int)((items - blockIdx.x + gridDim.x - 1) / gridDim.x) : 0;
  auto decode = [&](int k, int& h, int& q0, int& row) {
    const unsigned w = blockIdx.x + (unsigned)k * gridDim.x, r0 = w % per;
    h = (int)(w / per);
    const unsigned group = r0 / ((unsigned)G * (unsigned)nqt), within = r0 % ((unsigned)G * (unsigned)nqt);
    const unsigned left = (unsigned)rows - group * (unsigned)G, gsz = left < (unsigned)G ? left : (unsigned)G;
    row = (int)(group * (unsigned)G + within % gsz);
    q0 = (int)(within / gsz) * TQ;
  };
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const uint32_t base = sa(sm);
  if (warp == MW) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 256;" :: "r"(sa(&tmBase)));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  }
  if (tid == 0) {
    for (int s = 0; s < TS; ++s) { barInit(kvFull + s, 1); barInit(kvFree + s, 1); }
    for (int s = 0; s < TV; ++s) { barInit(vFull + s, 1); barInit(vFree + s, 1); }
    for (int i = 0; i < SB; ++i) { barInit(sFull + i, 1); barInit(sRead + i, 4); }
    for (int i = 0; i < 2; ++i) { barInit(pFull + i, 4); barInit(pFree + i, 1); barInit(qFull + i, 4); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  initIdMask(sm, L::ID, L::MA, L::MB, n);
  fenceProxy(); fenceBefore(); __syncthreads(); fenceAfter();
  const uint32_t tm = tmBase;
  const int T = mine * nk;
  if (warp == LW) {
    if (lane == 0) {
      int s = 0, u = 0, sv = 0, uv = 0;
      for (int k = 0; k < mine; ++k) {
        int h, q0, row; decode(k, h, q0, row);
        for (int j = 0; j < nk; ++j) {
          if (u > 0) barWait(kvFree + s, (u - 1) & 1);
          barExpect(kvFull + s, 16384 + 8192);
          unsigned char* st = sm + L::ST + s * L::STAGE;
          tma3(st, &mapB, j * TK, q0, h, kvFull + s);
          tma3(st + 16384, &mapKV, W + h * D, j * TK, row, kvFull + s);
          if (++s == TS) { s = 0; ++u; }
          if (uv > 0) barWait(vFree + sv, (uv - 1) & 1);
          barExpect(vFull + sv, 8192);
          tma3(sm + L::VT + sv * L::VSTAGE, &mapKV, 2 * W + h * D, j * TK, row, vFull + sv);
          if (++sv == TV) { sv = 0; ++uv; }
        }
      }
    }
  } else if (warp == MW) {
    if (lane == 0) {
      constexpr uint32_t IDB = idesc(TQ, TK), IDQK = idesc(TQ, TK);
      constexpr uint32_t IDPV_MN = idesc(TQ, D) | (1u << 16);
      const uint64_t dBias = sdesc(base + L::ST, 16, 1024, SW128), dId = sdesc(base + L::ID, 1024, 128),
                     dQ = sdesc(base + L::Q, 2048, 128),
                     dK = sdesc(base + L::ST + 16384, 16, 1024, SW128),
                     dV = sdesc(base + L::VT, 16, 1024, SW128),
                     dMA = sdesc(base + L::MA, 128, 0), dMB = sdesc(base + L::MB, 1024, 128);
      int ts = 0, ks = 0, js = 0, ss = 0;
      auto S = [&]() {
        const int b = ts & 1;
        barWait(kvFull + ss, (ts / TS) & 1);
        if (js == 0) barWait(qFull + (ks & 1), (ks >> 1) & 1);
        if (ts >= SB) barWait(sRead + b, ((ts - SB) >> 1) & 1);
        fenceAfter();
        const uint32_t so = ss * L::STAGE >> 4, d = tm + b * TK;
#pragma unroll
        for (int c = 0; c < 4; ++c) mmaF16(d, dBias + so + c * 2, dId + c * (2 * 1024 >> 4), IDB, c > 0);
#pragma unroll
        for (int c = 0; c < 4; ++c)
          mmaF16(d, dQ + (((ks & 1) * 16384 + c * 4096) >> 4), dK + so + ((c * 32) >> 4), IDQK, true);
        if (js == nk - 1 && n % TK) mmaF16(d, dMA, dMB, IDB, true);
        commit(sFull + b);
        commit(kvFree + ss);
        ++ts; if (++ss == TS) ss = 0; if (++js == nk) { js = 0; ++ks; }
      };
      for (int t = 0; t < T && t < SB; ++t) S();
      int j = 0, sv = 0;
      for (int t = 0; t < T; ++t) {
        if (t + SB < T) S();
        const int i = t & 1;
        barWait(vFull + sv, (t / TV) & 1);
        barWait(pFull + i, (t >> 1) & 1);
        fenceAfter();
        const uint32_t vo = sv * L::VSTAGE >> 4;
#pragma unroll
        for (int c = 0; c < 4; ++c)
          mmaF16ts(tm + OCOL, tm + PCOL + 32 * i + 8 * c, dV + vo + ((c * 2048) >> 4), IDPV_MN, j > 0 || c > 0);
        commit(pFree + i);
        commit(vFree + sv);
        if (++sv == TV) sv = 0; if (++j == nk) j = 0;
      }
    }
  } else {
    const int ql = tid;
    const uint32_t lane0 = (uint32_t)(warp * 32) << 16, tmO = tm + OCOL + lane0;
    const float qs = scale * LOG2E;
    auto convQ = [&](int k) {
      int h, q0, row; decode(k, h, q0, row);
      const int q = q0 + ql;
      const half* p = qkvg + ((size_t)row * n + q) * (size_t)(4 * W) + h * D;
      unsigned char* Qs = sm + L::Q + (k & 1) * 16384 + (ql >> 3) * 128 + (ql & 7) * 16;
#pragma unroll
      for (int c = 0; c < 8; ++c) {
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
      int h, q0, row; decode(k, h, q0, row);
      const int q = q0 + ql;
      if (k + 1 < mine) convQ(k + 1);
      float mx = -INFINITY, lsum = 0.f;
      for (int j = 0; j < nk; ++j) {
        const int t = k * nk + j, i = t & 1;
        barWait(sFull + i, (t >> 1) & 1); fenceAfter();
        uint32_t xr[TK]; ld32(tm + i * TK + lane0, xr); ld32(tm + i * TK + lane0 + 32, xr + 32); ldWait();
        fenceBefore(); __syncwarp(); if (lane == 0) barArrive(sRead + i);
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
        if (j == 0 || rmax > mx + LAZYH) {
          const float nm = rmax;
          alpha = (j == 0) ? 1.f : ex2f(mx - nm);
          mx = nm;
          lsum *= alpha;
        }
        if (j > 0 && __any_sync(~0u, alpha != 1.f)) {
          barWait(pFree + ((t - 1) & 1), ((t - 1) >> 1) & 1); fenceAfter();
#pragma unroll
          for (int halfIdx = 0; halfIdx < 2; ++halfIdx) {
            uint32_t ov[32]; ld32(tmO + halfIdx * 32, ov); ldWait();
#pragma unroll
            for (int u = 0; u < 32; ++u) ov[u] = __float_as_uint(__uint_as_float(ov[u]) * alpha);
            st32(tmO + halfIdx * 32, ov); stWait();
          }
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
        st16(tm + PCOL + 32 * i + lane0, pw);
        st16(tm + PCOL + 32 * i + lane0 + 16, pw + 16);
        stWait();
        fenceBefore(); __syncwarp(); if (lane == 0) barArrive(pFull + i);
      }
      const int tl = k * nk + nk - 1;
      barWait(pFree + (tl & 1), (tl >> 1) & 1); fenceAfter();
      const half* gp = qkvg + ((size_t)row * n + min(q, n - 1)) * (size_t)(4 * W) + 3 * W + h * D;
      const float inv = 1.f / lsum;
      OT* o = out + (size_t)row * outRowStride + (size_t)q * outPosStride + h * D;
#pragma unroll
      for (int halfIdx = 0; halfIdx < 2; ++halfIdx) {
        uint4 gv[4];
#pragma unroll
        for (int c = 0; c < 4; ++c) gv[c] = *reinterpret_cast<const uint4*>(gp + halfIdx * 32 + 8 * c);
        uint32_t ov[32]; ld32(tmO + halfIdx * 32, ov); ldWait();
        if (q < n) {
#pragma unroll
          for (int c = 0; c < 4; ++c) {
            uint32_t res[4];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const float2 a = __half22float2(*reinterpret_cast<const half2*>(&(&gv[c].x)[e]));
              res[e] = out2<OT>(__uint_as_float(ov[8 * c + 2 * e]) * inv * sigm(a.x),
                                __uint_as_float(ov[8 * c + 2 * e + 1]) * inv * sigm(a.y));
            }
            *reinterpret_cast<uint4*>(o + halfIdx * 32 + 8 * c) = make_uint4(res[0], res[1], res[2], res[3]);
          }
        }
      }
    }
  }
  fenceBefore(); __syncthreads();
  if (warp == MW) {
    fenceAfter();
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 256;" :: "r"(tm));
  }
#else
  (void)mapB; (void)mapKV; (void)qkvg; (void)out; (void)n; (void)heads; (void)rows; (void)scale; (void)qBias;
  (void)outRowStride; (void)outPosStride; (void)G;
#endif
}

// =================================================================================================
// 2. A3: E4M3 D=64 tcgen05 (--fp8 --approx, packKv8D64K + R=3, MN-major V8 SW64, KITE pvOvf!)
// =================================================================================================
#if LF_TC5A2_DEV
__global__ void __launch_bounds__(256)
#else
__global__ void
#endif
packKv8D64K(const half* __restrict__ qkvg, uint8_t* __restrict__ k8, uint8_t* __restrict__ v8,
            size_t prs, int W, unsigned* __restrict__ pvOvf) {
#if LF_TC5A2_DEV
  const size_t g = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  const size_t chunksPerRow = (size_t)W >> 3;
  const bool active = g < prs * chunksPerRow;
  uint32_t bad = 0u;
  if (active) {
    const size_t p = g / chunksPerRow;
    const int c = (int)(g - p * chunksPerRow) * 8;
    const half* row = qkvg + p * (size_t)(4 * W);
    const uint4 hk = *reinterpret_cast<const uint4*>(row + W + c);
    const uint4 hv = *reinterpret_cast<const uint4*>(row + 2 * W + c);
    // KITE: check ALL 8 raw FP16 K and 8 raw FP16 V elements BEFORE satfinite E4M3 conversion
    bad = nonFinH2(hk.x) | nonFinH2(hk.y) | nonFinH2(hk.z) | nonFinH2(hk.w) |
          nonFinH2(hv.x) | nonFinH2(hv.y) | nonFinH2(hv.z) | nonFinH2(hv.w);
    auto cvt8 = [](uint4 h) -> uint2 {
      unsigned short b0, b1, b2, b3;
      asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(b0) : "r"(h.x));
      asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(b1) : "r"(h.y));
      asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(b2) : "r"(h.z));
      asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(b3) : "r"(h.w));
      return make_uint2((uint32_t)b0 | ((uint32_t)b1 << 16), (uint32_t)b2 | ((uint32_t)b3 << 16));
    };
    *reinterpret_cast<uint2*>(k8 + p * (size_t)W + c) = cvt8(hk);
    *reinterpret_cast<uint2*>(v8 + p * (size_t)W + c) = cvt8(hv);
  }
  if (__any_sync(0xFFFFFFFFu, bad != 0u) && (threadIdx.x & 31) == 0 && pvOvf) atomicExch(pvOvf, 1u);
#else
  (void)qkvg; (void)k8; (void)v8; (void)prs; (void)W; (void)pvOvf;
#endif
}

struct Fl64F8R3Lay {
  static constexpr int D = 64, R = 3, SB = 1, TS = 4, WARPS = 5 * R + 1;
  static constexpr uint32_t Q = 0;
  static constexpr uint32_t STAGE = 16384 + R * 8192;
  static constexpr uint32_t ST = 2 * R * 8192;
  static constexpr uint32_t ID = ST + TS * STAGE;
  static constexpr uint32_t MA = ID + 8192;
  static constexpr uint32_t MB = MA + 1024;
  static constexpr uint32_t BAR = MB + 2048;
  static constexpr uint32_t BYTES = BAR + 512;              // 224,768 B <= 232,448 B
  static_assert(BYTES <= 232448, "Fl64F8R3Lay SMEM > 232448");
};

template <class OT>
#if LF_TC5A2_DEV
__global__ void __launch_bounds__(32 * Fl64F8R3Lay::WARPS, 1)
#else
__global__ void
#endif
flashTc64F8R3K(const __grid_constant__ CUtensorMap mapB, const __grid_constant__ CUtensorMap mapK8,
               const __grid_constant__ CUtensorMap mapV8, const half* __restrict__ qkvg, OT* __restrict__ out,
               int n, int heads, int rows, float scale, const float* __restrict__ qBias,
               size_t outRowStride, size_t outPosStride, int G, unsigned* __restrict__ pvOvf) {
#if LF_TC5A2_DEV
  using L = Fl64F8R3Lay;
  constexpr int D = L::D, R = L::R, TS = L::TS, MW = 4 * R, LW = 5 * R;
  constexpr uint32_t OCOL = 64 * R, PCOL = OCOL + 64 * R;   // S 192, O 192, P 96 = 480 <= 512 cols
  extern __shared__ __align__(1024) unsigned char sm[];
  uint64_t* kvFull = reinterpret_cast<uint64_t*>(sm + L::BAR);
  uint64_t *kvFree = kvFull + TS, *sFull = kvFree + TS, *sRead = sFull + R,
           *pFull = sRead + R, *pFree = pFull + 2 * R, *qFull = pFree + 2 * R;
  uint32_t& tmBase = *reinterpret_cast<uint32_t*>(qFull + 2);
  const int W = heads * D, nqt = (n + TQ - 1) / TQ, nrg = (rows + R - 1) / R, nk = (n + TK - 1) / TK;
  const unsigned per = (unsigned)nqt * (unsigned)nrg, items = per * (unsigned)heads;
  const int mine = items > blockIdx.x ? (int)((items - blockIdx.x + gridDim.x - 1) / gridDim.x) : 0;
  auto decode = [&](int k, int& h, int& q0, int& rg) {
    const unsigned w = blockIdx.x + (unsigned)k * gridDim.x, r0 = w % per;
    h = (int)(w / per);
    const unsigned group = r0 / ((unsigned)G * (unsigned)nqt), within = r0 % ((unsigned)G * (unsigned)nqt);
    const unsigned left = (unsigned)nrg - group * (unsigned)G, gsz = left < (unsigned)G ? left : (unsigned)G;
    rg = (int)(group * (unsigned)G + within % gsz);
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
  initIdMask(sm, L::ID, L::MA, L::MB, n);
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
            tma3(st + 16384 + r * 8192,        &mapK8, h * D, j * TK, row[r], kvFull + s);
            tma3(st + 16384 + r * 8192 + 4096, &mapV8, h * D, j * TK, row[r], kvFull + s);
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
          mmaF8(d, dQ + ((((ks & 1) * R + r) * 8192 + c * 4096) >> 4),
                dK + so + ((r * 8192 + c * 32) >> 4), IDQK, true);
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
        barWait(pFull + i, (t >> 1) & 1); fenceAfter();
#pragma unroll
        for (int c = 0; c < 2; ++c)
          mmaF8ts(tm + OCOL + 64 * r, tm + PCOL + 16 * i + 8 * c,
                  dV + so + ((r * 8192 + c * 2048) >> 4), IDPV_MN, j > 0 || c > 0);
        commit(pFree + i);
        commit(kvFree + s);
        if (++s == TS) s = 0; if (++j == nk) j = 0;
      }
    }
  } else {
    const int r = warp >> 2, sub = warp & 3, ql = tid & 127;
    const uint32_t lane0 = (uint32_t)(sub * 32) << 16, tmO = tm + OCOL + 64 * r + lane0;
    const float qs = scale * LOG2E;
    uint32_t bad = 0u;
    auto convQ = [&](int k) {
      int h, q0, rg; decode(k, h, q0, rg);
      const int q = q0 + ql, row = min(rg * R + r, rows - 1);
      const bool liveQ = (q < n) && (rg * R + r < rows);
      const half* p = qkvg + ((size_t)row * n + q) * (size_t)(4 * W) + h * D;
      unsigned char* Qs = sm + L::Q + ((k & 1) * R + r) * 8192 + (ql >> 3) * 128 + (ql & 7) * 16;
#pragma unroll 1
      for (int grp = 0; grp < 4; ++grp) {
        uint32_t w[4];
#pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
          const uint4 raw = q < n ? *reinterpret_cast<const uint4*>(p + grp * 16 + pair * 8) : make_uint4(0, 0, 0, 0);
          if (liveQ) bad |= nonFinH2(raw.x) | nonFinH2(raw.y) | nonFinH2(raw.z) | nonFinH2(raw.w);
#pragma unroll
          for (int e = 0; e < 2; ++e) {
            const float2 x = __half22float2(*reinterpret_cast<const half2*>(&(&raw.x)[2 * e]));
            const float2 y = __half22float2(*reinterpret_cast<const half2*>(&(&raw.x)[2 * e + 1]));
            float a0 = x.x, a1 = x.y, a2 = y.x, a3 = y.y;
            if (qBias && q < n) {
              const int off = h * D + grp * 16 + pair * 8 + 4 * e;
              a0 += qBias[off]; a1 += qBias[off + 1]; a2 += qBias[off + 2]; a3 += qBias[off + 3];
            }
            const float s0 = a0 * qs, s1 = a1 * qs, s2 = a2 * qs, s3 = a3 * qs;
            if (liveQ) bad |= nonFinF32(s0) | nonFinF32(s1) | nonFinF32(s2) | nonFinF32(s3);
            unsigned short lo, hi;
            asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(lo) : "r"(f16x2(s0, s1)));
            asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(hi) : "r"(f16x2(s2, s3)));
            w[2 * pair + e] = (uint32_t)lo | ((uint32_t)hi << 16);
          }
        }
        *reinterpret_cast<uint4*>(Qs + grp * 2048) = make_uint4(w[0], w[1], w[2], w[3]);
      }
      fenceProxy(); __syncwarp(); if (lane == 0) barArrive(qFull + (k & 1));
    };
    if (mine > 0) convQ(0);
    for (int k = 0; k < mine; ++k) {
      int h, q0, rg; decode(k, h, q0, rg);
      const int q = q0 + ql, row = rg * R + r;
      const bool live = (q < n) && (row < rows);
      if (k + 1 < mine) convQ(k + 1);
      float mx = -INFINITY, lsum = 0.f;
      for (int j = 0; j < nk; ++j) {
        const int t = k * nk + j, i = r * 2 + (t & 1), is = r;
        barWait(sFull + is, t & 1); fenceAfter();
        uint32_t xr[TK]; ld32(tm + is * TK + lane0, xr); ld32(tm + is * TK + lane0 + 32, xr + 32); ldWait();
        fenceBefore(); __syncwarp(); if (lane == 0) barArrive(sRead + is);
        // KITE: inspect EVERY raw FP32 score strictly BEFORE fmaxf (so NaN/Inf in bias or QK^T cannot be dropped)
        if (live) {
          uint32_t sbad = 0u;
#pragma unroll
          for (int u = 0; u < TK; ++u) sbad |= nonFinF32Bits(xr[u]);
          bad |= sbad;
        }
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
        if (j == 0 || rmax > mx + LAZY8) {
          const float nm = rmax;
          alpha = (j == 0) ? 1.f : ex2f(mx - nm);
          mx = nm;
          lsum *= alpha;
        }
        if (j > 0 && __any_sync(~0u, alpha != 1.f)) {
          barWait(pFree + r * 2 + ((t - 1) & 1), ((t - 1) >> 1) & 1); fenceAfter();
          uint32_t ov[16];
#pragma unroll 1
          for (int qtr = 0; qtr < 4; ++qtr) {
            ld16(tmO + qtr * 16, ov); ldWait();
#pragma unroll
            for (int u = 0; u < 16; ++u) ov[u] = __float_as_uint(__uint_as_float(ov[u]) * alpha);
            st16(tmO + qtr * 16, ov); stWait();
          }
        }
        const float ref = mx - OFF8;
        uint32_t pw[16];
        float2 ps = make_float2(0.f, 0.f);
#pragma unroll
        for (int w = 0; w < 16; ++w) {
          const float2 d0 = sub2(make_float2(xf(4 * w), xf(4 * w + 1)), ref);
          const float2 d1 = sub2(make_float2(xf(4 * w + 2), xf(4 * w + 3)), ref);
          const unsigned short ep0 = e4m3x2(ex2f(d0.x), ex2f(d0.y));
          const unsigned short ep1 = e4m3x2(ex2f(d1.x), ex2f(d1.y));
          pw[w] = (uint32_t)ep0 | ((uint32_t)ep1 << 16);
          uint32_t h0, h1;
          asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0) : "h"(ep0));
          asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1) : "h"(ep1));
          ps = add2(ps, __half22float2(asH2(h0)));
          ps = add2(ps, __half22float2(asH2(h1)));
        }
        lsum += ps.x + ps.y;
        if (t >= 2) { barWait(pFree + i, ((t - 2) >> 1) & 1); fenceAfter(); }
        st16(tm + PCOL + 16 * i + lane0, pw); stWait();
        fenceBefore(); __syncwarp(); if (lane == 0) barArrive(pFull + i);
      }
      const int tl = k * nk + nk - 1;
      barWait(pFree + r * 2 + (tl & 1), (tl >> 1) & 1); fenceAfter();
      const half* gp = qkvg + ((size_t)min(row, rows - 1) * n + min(q, n - 1)) * (size_t)(4 * W) + 3 * W + h * D;
      const float inv = 1.f / lsum;
      if (live) bad |= nonFinF32(inv);
      OT* o = out + (size_t)row * outRowStride + (size_t)q * outPosStride + h * D;
      uint32_t ov[16];
#pragma unroll 1
      for (int qtr = 0; qtr < 4; ++qtr) {
        const uint4 gv0 = *reinterpret_cast<const uint4*>(gp + qtr * 16);
        const uint4 gv1 = *reinterpret_cast<const uint4*>(gp + qtr * 16 + 8);
        ld16(tmO + qtr * 16, ov); ldWait();
        if (live) {
          bad |= nonFinH2(gv0.x) | nonFinH2(gv0.y) | nonFinH2(gv0.z) | nonFinH2(gv0.w) |
                 nonFinH2(gv1.x) | nonFinH2(gv1.y) | nonFinH2(gv1.z) | nonFinH2(gv1.w);
          uint32_t r0[4], r1[4];
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const float2 a0 = __half22float2(*reinterpret_cast<const half2*>(&(&gv0.x)[e]));
            const float2 a1 = __half22float2(*reinterpret_cast<const half2*>(&(&gv1.x)[e]));
            const float v00 = __uint_as_float(ov[2 * e]) * inv * sigm(a0.x);
            const float v01 = __uint_as_float(ov[2 * e + 1]) * inv * sigm(a0.y);
            const float v10 = __uint_as_float(ov[8 + 2 * e]) * inv * sigm(a1.x);
            const float v11 = __uint_as_float(ov[8 + 2 * e + 1]) * inv * sigm(a1.y);
            bad |= nonFinF32(v00) | nonFinF32(v01) | nonFinF32(v10) | nonFinF32(v11);
            r0[e] = out2<OT>(v00, v01);
            r1[e] = out2<OT>(v10, v11);
          }
          *reinterpret_cast<uint4*>(o + qtr * 16) = make_uint4(r0[0], r0[1], r0[2], r0[3]);
          *reinterpret_cast<uint4*>(o + qtr * 16 + 8) = make_uint4(r1[0], r1[1], r1[2], r1[3]);
        }
      }
    }
    if (__any_sync(0xFFFFFFFFu, bad != 0u) && lane == 0 && pvOvf) atomicExch(pvOvf, 1u);
  }
  fenceBefore(); __syncthreads();
  if (warp == MW) {
    fenceAfter();
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" :: "r"(tm));
  }
#else
  (void)mapB; (void)mapK8; (void)mapV8; (void)qkvg; (void)out; (void)n; (void)heads; (void)rows; (void)scale; (void)qBias;
  (void)outRowStride; (void)outPosStride; (void)G; (void)pvOvf;
#endif
}

// =================================================================================================
// 3. B3: Exact FP16 D=48 Token Attn (R=1, SB=2, TS=2, TV=3, 6w = 192t, 2 CTAs/SM, MN-major V 3xSW32, 0 vtHK!)
// =================================================================================================
struct Dh1Lay {
  static constexpr int D = 48, R = 1, SB = 2, TS = 2, TV = 3, WARPS = 6;
  static constexpr uint32_t Q = 0;
  static constexpr uint32_t STAGE = 16384 + 6144;
  static constexpr uint32_t VSTAGE = 6144;
  static constexpr uint32_t ST = 2 * 12288;
  static constexpr uint32_t VT = ST + TS * STAGE;
  static constexpr uint32_t ID = VT + TV * VSTAGE;
  static constexpr uint32_t MA = ID + 8192;
  static constexpr uint32_t MB = MA + 1024;
  static constexpr uint32_t BAR = MB + 2048;
  static constexpr uint32_t BYTES = BAR + 512;              // 99,840 B -> 2 CTAs/SM
  static_assert(BYTES <= 115712, "Dh1Lay must seat 2 CTAs/SM");
};

#if LF_TC5A2_DEV
__global__ void __launch_bounds__(32 * Dh1Lay::WARPS, 2)
#else
__global__ void
#endif
flashTcH48F16R1K(const __grid_constant__ CUtensorMap mapB, const __grid_constant__ CUtensorMap mapKV,
                 const half* __restrict__ qkvg, half* __restrict__ out,
                 int n, int heads, int rows, float scale, const float* __restrict__ qBias) {
#if LF_TC5A2_DEV
  using L = Dh1Lay;
  constexpr int D = L::D, SB = L::SB, TS = L::TS, TV = L::TV, MW = 4, LW = 5;
  constexpr uint32_t OCOL = 128, PCOL = 192;
  extern __shared__ __align__(1024) unsigned char sm[];
  uint64_t* kvFull = reinterpret_cast<uint64_t*>(sm + L::BAR);
  uint64_t *kvFree = kvFull + TS, *vFull = kvFree + TS, *vFree = vFull + TV,
           *sFull = vFree + TV, *sRead = sFull + SB, *pFull = sRead + SB, *pFree = pFull + 2, *qFull = pFree + 2;
  uint32_t& tmBase = *reinterpret_cast<uint32_t*>(qFull + 2);
  const int W = heads * D, nqt = (n + TQ - 1) / TQ, nk = (n + TK - 1) / TK;
  const unsigned per = (unsigned)nqt * (unsigned)rows, items = per * (unsigned)heads;
  const int mine = items > blockIdx.x ? (int)((items - blockIdx.x + gridDim.x - 1) / gridDim.x) : 0;
  auto decode = [&](int k, int& h, int& q0, int& row) {
    const unsigned w = blockIdx.x + (unsigned)k * gridDim.x, r0 = w % per;
    h = (int)(w / per); row = (int)(r0 % (unsigned)rows); q0 = (int)(r0 / (unsigned)rows) * TQ;
  };
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  const uint32_t base = sa(sm);
  if (warp == MW) {
    asm volatile("tcgen05.alloc.cta_group::1.sync.aligned.shared::cta.b32 [%0], 256;" :: "r"(sa(&tmBase)));
    asm volatile("tcgen05.relinquish_alloc_permit.cta_group::1.sync.aligned;");
  }
  if (tid == 0) {
    for (int s = 0; s < TS; ++s) { barInit(kvFull + s, 1); barInit(kvFree + s, 1); }
    for (int s = 0; s < TV; ++s) { barInit(vFull + s, 1); barInit(vFree + s, 1); }
    for (int i = 0; i < SB; ++i) { barInit(sFull + i, 1); barInit(sRead + i, 4); }
    for (int i = 0; i < 2; ++i) { barInit(pFull + i, 4); barInit(pFree + i, 1); barInit(qFull + i, 4); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  initIdMask(sm, L::ID, L::MA, L::MB, n);
  fenceProxy(); fenceBefore(); __syncthreads(); fenceAfter();
  const uint32_t tm = tmBase;
  const int T = mine * nk;
  if (warp == LW) {
    if (lane == 0) {
      int s = 0, u = 0, sv = 0, uv = 0;
      for (int k = 0; k < mine; ++k) {
        int h, q0, row; decode(k, h, q0, row);
        for (int j = 0; j < nk; ++j) {
          if (u > 0) barWait(kvFree + s, (u - 1) & 1);
          barExpect(kvFull + s, 16384 + 6144);
          unsigned char* st = sm + L::ST + s * L::STAGE;
          tma3(st, &mapB, j * TK, q0, h, kvFull + s);
#pragma unroll
          for (int c = 0; c < 3; ++c)
            tma3(st + 16384 + c * 2048, &mapKV, W + h * D + 16 * c, j * TK, row, kvFull + s);
          if (++s == TS) { s = 0; ++u; }
          if (uv > 0) barWait(vFree + sv, (uv - 1) & 1);
          barExpect(vFull + sv, 6144);
#pragma unroll
          for (int c = 0; c < 3; ++c)
            tma3(sm + L::VT + sv * L::VSTAGE + c * 2048, &mapKV, 2 * W + h * D + 16 * c, j * TK, row, vFull + sv);
          if (++sv == TV) { sv = 0; ++uv; }
        }
      }
    }
  } else if (warp == MW) {
    if (lane == 0) {
      constexpr uint32_t IDB = idesc(TQ, TK), IDQK = idesc(TQ, TK);
      constexpr uint32_t IDPV_MN16 = idesc(TQ, 16) | (1u << 16);
      const uint64_t dBias = sdesc(base + L::ST, 16, 1024, SW128), dId = sdesc(base + L::ID, 1024, 128),
                     dQ = sdesc(base + L::Q, 2048, 128),
                     dK = sdesc(base + L::ST + 16384, 16, 256, SW32),
                     dV = sdesc(base + L::VT, 16, 256, SW32),
                     dMA = sdesc(base + L::MA, 128, 0), dMB = sdesc(base + L::MB, 1024, 128);
      int ts = 0, ks = 0, js = 0, ss = 0;
      auto S = [&]() {
        const int b = ts & 1;
        barWait(kvFull + ss, (ts / TS) & 1);
        if (js == 0) barWait(qFull + (ks & 1), (ks >> 1) & 1);
        if (ts >= SB) barWait(sRead + b, ((ts - SB) >> 1) & 1);
        fenceAfter();
        const uint32_t so = ss * L::STAGE >> 4, d = tm + b * TK;
#pragma unroll
        for (int c = 0; c < 4; ++c) mmaF16(d, dBias + so + c * 2, dId + c * (2 * 1024 >> 4), IDB, c > 0);
#pragma unroll
        for (int c = 0; c < 3; ++c)
          mmaF16(d, dQ + (((ks & 1) * 12288 + c * 4096) >> 4), dK + so + ((c * 2048) >> 4), IDQK, true);
        if (js == nk - 1 && n % TK) mmaF16(d, dMA, dMB, IDB, true);
        commit(sFull + b);
        commit(kvFree + ss);
        ++ts; if (++ss == TS) ss = 0; if (++js == nk) { js = 0; ++ks; }
      };
      for (int t = 0; t < T && t < SB; ++t) S();
      int j = 0, sv = 0;
      for (int t = 0; t < T; ++t) {
        if (t + SB < T) S();
        const int i = t & 1;
        barWait(vFull + sv, (t / TV) & 1);
        barWait(pFull + i, (t >> 1) & 1);
        fenceAfter();
        const uint32_t vo = sv * L::VSTAGE >> 4;
#pragma unroll
        for (int d = 0; d < 3; ++d) {
#pragma unroll
          for (int c = 0; c < 4; ++c)
            mmaF16ts(tm + OCOL + 16 * d, tm + PCOL + 32 * i + 8 * c,
                     dV + vo + ((d * 2048 + c * 512) >> 4), IDPV_MN16, j > 0 || c > 0);
        }
        commit(pFree + i);
        commit(vFree + sv);
        if (++sv == TV) sv = 0; if (++j == nk) j = 0;
      }
    }
  } else {
    const int ql = tid;
    const uint32_t lane0 = (uint32_t)(warp * 32) << 16, tmO = tm + OCOL + lane0;
    const float qs = scale * LOG2E;
    auto convQ = [&](int k) {
      int h, q0, row; decode(k, h, q0, row);
      const int q = q0 + ql;
      const half* p = qkvg + ((size_t)row * n + q) * (size_t)(4 * W) + h * D;
      unsigned char* Qs = sm + L::Q + (k & 1) * 12288 + (ql >> 3) * 128 + (ql & 7) * 16;
#pragma unroll
      for (int c = 0; c < 6; ++c) {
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
      int h, q0, row; decode(k, h, q0, row);
      const int q = q0 + ql;
      if (k + 1 < mine) convQ(k + 1);
      float mx = -INFINITY, lsum = 0.f;
      for (int j = 0; j < nk; ++j) {
        const int t = k * nk + j, i = t & 1;
        barWait(sFull + i, (t >> 1) & 1); fenceAfter();
        uint32_t xr[TK]; ld32(tm + i * TK + lane0, xr); ld32(tm + i * TK + lane0 + 32, xr + 32); ldWait();
        fenceBefore(); __syncwarp(); if (lane == 0) barArrive(sRead + i);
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
        if (j == 0 || rmax > mx + LAZYH) {
          const float nm = rmax;
          alpha = (j == 0) ? 1.f : ex2f(mx - nm);
          mx = nm;
          lsum *= alpha;
        }
        if (j > 0 && __any_sync(~0u, alpha != 1.f)) {
          barWait(pFree + ((t - 1) & 1), ((t - 1) >> 1) & 1); fenceAfter();
          uint32_t ov[32], o2[16];
          ld32(tmO, ov); ld16(tmO + 32, o2); ldWait();
#pragma unroll
          for (int u = 0; u < 32; ++u) ov[u] = __float_as_uint(__uint_as_float(ov[u]) * alpha);
#pragma unroll
          for (int u = 0; u < 16; ++u) o2[u] = __float_as_uint(__uint_as_float(o2[u]) * alpha);
          st32(tmO, ov); st16(tmO + 32, o2); stWait();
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
        st16(tm + PCOL + 32 * i + lane0, pw);
        st16(tm + PCOL + 32 * i + lane0 + 16, pw + 16);
        stWait();
        fenceBefore(); __syncwarp(); if (lane == 0) barArrive(pFull + i);
      }
      uint4 gv[6];
      const half* gp = qkvg + ((size_t)row * n + min(q, n - 1)) * (size_t)(4 * W) + 3 * W + h * D;
#pragma unroll
      for (int c = 0; c < 6; ++c) gv[c] = *reinterpret_cast<const uint4*>(gp + 8 * c);
      const int tl = k * nk + nk - 1;
      barWait(pFree + (tl & 1), (tl >> 1) & 1); fenceAfter();
      uint32_t ov[48];
      ld32(tmO, ov); ld16(tmO + 32, ov + 32); ldWait();
      if (q < n) {
        const float inv = 1.f / lsum;
        half* o = out + ((size_t)row * n + q) * (size_t)W + h * D;
#pragma unroll
        for (int c = 0; c < 6; ++c) {
          uint32_t res[4];
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const float2 a = __half22float2(*reinterpret_cast<const half2*>(&(&gv[c].x)[e]));
            res[e] = f16x2(__uint_as_float(ov[8 * c + 2 * e]) * inv * sigm(a.x),
                           __uint_as_float(ov[8 * c + 2 * e + 1]) * inv * sigm(a.y));
          }
          *reinterpret_cast<uint4*>(o + 8 * c) = make_uint4(res[0], res[1], res[2], res[3]);
        }
      }
    }
  }
  fenceBefore(); __syncthreads();
  if (warp == MW) {
    fenceAfter();
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 256;" :: "r"(tm));
  }
#else
  (void)mapB; (void)mapKV; (void)qkvg; (void)out; (void)n; (void)heads; (void)rows; (void)scale; (void)qBias;
#endif
}

// =================================================================================================
// 4. C1: Exact FP16 D=16 Template/MSA Attn (R=3, SB=1, TS=6, 16w = 512t, MN-major V SW32)
// =================================================================================================
struct Fl16D16Lay {
  static constexpr int D = 16, R = 3, TS = 6, WARPS = 5 * R + 1;
  static constexpr uint32_t Q = 0;
  static constexpr uint32_t STAGE = 16384 + R * 4096;
  static constexpr uint32_t ST = 2 * R * 4096;
  static constexpr uint32_t ID = ST + TS * STAGE;
  static constexpr uint32_t MA = ID + 8192;
  static constexpr uint32_t MB = MA + 1024;
  static constexpr uint32_t BAR = MB + 2048;
  static constexpr uint32_t BYTES = BAR + 512;              // 208,384 B <= 232,448 B
  static_assert(BYTES <= 232448, "Fl16D16Lay SMEM > 232448");
};

template <class OT>
#if LF_TC5A2_DEV
__global__ void __launch_bounds__(32 * Fl16D16Lay::WARPS, 1)
#else
__global__ void
#endif
flashTc16D16R3K(const __grid_constant__ CUtensorMap mapB, const __grid_constant__ CUtensorMap mapKV,
                const half* __restrict__ qkvg, OT* __restrict__ out,
                int n, int heads, int rows, float scale, const float* __restrict__ qBias,
                size_t outRowStride, size_t outPosStride, int G) {
#if LF_TC5A2_DEV
  using L = Fl16D16Lay;
  constexpr int D = L::D, R = L::R, TS = L::TS, MW = 4 * R, LW = 5 * R;
  constexpr uint32_t OCOL = 64 * R, PCOL = OCOL + 32 * R;
  extern __shared__ __align__(1024) unsigned char sm[];
  uint64_t* kvFull = reinterpret_cast<uint64_t*>(sm + L::BAR);
  uint64_t *kvFree = kvFull + TS, *sFull = kvFree + TS, *sRead = sFull + R,
           *pFull = sRead + R, *pFree = pFull + 2 * R, *qFull = pFree + 2 * R;
  uint32_t& tmBase = *reinterpret_cast<uint32_t*>(qFull + 2);
  const int W = heads * D, nqt = (n + TQ - 1) / TQ, nrg = (rows + R - 1) / R, nk = (n + TK - 1) / TK;
  const unsigned per = (unsigned)nqt * (unsigned)nrg, items = per * (unsigned)heads;
  const int mine = items > blockIdx.x ? (int)((items - blockIdx.x + gridDim.x - 1) / gridDim.x) : 0;
  auto decode = [&](int k, int& h, int& q0, int& rg) {
    const unsigned w = blockIdx.x + (unsigned)k * gridDim.x, r0 = w % per;
    h = (int)(w / per);
    const unsigned group = r0 / ((unsigned)G * (unsigned)nqt), within = r0 % ((unsigned)G * (unsigned)nqt);
    const unsigned left = (unsigned)nrg - group * (unsigned)G, gsz = left < (unsigned)G ? left : (unsigned)G;
    rg = (int)(group * (unsigned)G + within % gsz);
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
  initIdMask(sm, L::ID, L::MA, L::MB, n);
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
          barExpect(kvFull + s, 16384 + R * 4096);
          unsigned char* st = sm + L::ST + s * L::STAGE;
          tma3(st, &mapB, j * TK, q0, h, kvFull + s);
#pragma unroll
          for (int r = 0; r < R; ++r) {
            tma3(st + 16384 + r * 4096,        &mapKV, W + h * D,     j * TK, row[r], kvFull + s);
            tma3(st + 16384 + r * 4096 + 2048, &mapKV, 2 * W + h * D, j * TK, row[r], kvFull + s);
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
                     dK = sdesc(base + L::ST + 16384, 16, 256, SW32),
                     dV = sdesc(base + L::ST + 16384 + 2048, 16, 256, SW32),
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
        mmaF16(d, dQ + (((ks & 1) * R + r) * 4096 >> 4), dK + so + ((r * 4096) >> 4), IDQK, true);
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
        barWait(pFull + i, (t >> 1) & 1); fenceAfter();
#pragma unroll
        for (int c = 0; c < 4; ++c)
          mmaF16ts(tm + OCOL + 32 * r, tm + PCOL + 32 * i + 8 * c,
                   dV + so + ((r * 4096 + c * 512) >> 4), IDPV_MN, j > 0 || c > 0);
        commit(pFree + i);
        commit(kvFree + s);
        if (++s == TS) s = 0; if (++j == nk) j = 0;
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
      unsigned char* Qs = sm + L::Q + ((k & 1) * R + r) * 4096 + (ql >> 3) * 128 + (ql & 7) * 16;
#pragma unroll
      for (int c = 0; c < 2; ++c) {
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
        barWait(sFull + is, t & 1); fenceAfter();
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
        if (j == 0 || rmax > mx + LAZYH) {
          const float nm = rmax;
          alpha = (j == 0) ? 1.f : ex2f(mx - nm);
          mx = nm;
          lsum *= alpha;
        }
        if (j > 0 && __any_sync(~0u, alpha != 1.f)) {
          barWait(pFree + r * 2 + ((t - 1) & 1), ((t - 1) >> 1) & 1); fenceAfter();
          uint32_t ov[16]; ld16(tmO, ov); ldWait();
#pragma unroll
          for (int u = 0; u < 16; ++u) ov[u] = __float_as_uint(__uint_as_float(ov[u]) * alpha);
          st16(tmO, ov); stWait();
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
      uint4 gv[2];
      const half* gp = qkvg + ((size_t)min(row, rows - 1) * n + min(q, n - 1)) * (size_t)(4 * W) + 3 * W + h * D;
      gv[0] = *reinterpret_cast<const uint4*>(gp);
      gv[1] = *reinterpret_cast<const uint4*>(gp + 8);
      uint32_t ov[16]; ld16(tmO, ov); ldWait();
      if (q < n && row < rows) {
        const float inv = 1.f / lsum;
        OT* o = out + (size_t)row * outRowStride + (size_t)q * outPosStride + h * D;
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          uint32_t res[4];
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const float2 a = __half22float2(*reinterpret_cast<const half2*>(&(&gv[c].x)[e]));
            res[e] = out2<OT>(__uint_as_float(ov[8 * c + 2 * e]) * inv * sigm(a.x),
                              __uint_as_float(ov[8 * c + 2 * e + 1]) * inv * sigm(a.y));
          }
          *reinterpret_cast<uint4*>(o + 8 * c) = make_uint4(res[0], res[1], res[2], res[3]);
        }
      }
    }
  }
  fenceBefore(); __syncthreads();
  if (warp == MW) {
    fenceAfter();
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" :: "r"(tm));
  }
#else
  (void)mapB; (void)mapKV; (void)qkvg; (void)out; (void)n; (void)heads; (void)rows; (void)scale; (void)qBias;
  (void)outRowStride; (void)outPosStride; (void)G;
#endif
}

// =================================================================================================
// 5. D1: Exact FP16 D=32 Direct Pair Attn (R=3, SB=1, TS=4, 16w = 512t, OT=half/bf16, trOut, n>=512)
// =================================================================================================
struct Fl32R3Lay {
  static constexpr int D = 32, R = 3, TS = 4, WARPS = 5 * R + 1;
  static constexpr uint32_t Q = 0;
  static constexpr uint32_t STAGE = 16384 + R * 8192;
  static constexpr uint32_t ST = 2 * R * 8192;
  static constexpr uint32_t ID = ST + TS * STAGE;
  static constexpr uint32_t MA = ID + 8192;
  static constexpr uint32_t MB = MA + 1024;
  static constexpr uint32_t BAR = MB + 2048;
  static constexpr uint32_t BYTES = BAR + 512;              // 223,744 B <= 232,448 B
  static_assert(BYTES <= 232448, "Fl32R3Lay SMEM > 232448");
};

template <class OT>
#if LF_TC5A2_DEV
__global__ void __launch_bounds__(32 * Fl32R3Lay::WARPS, 1)
#else
__global__ void
#endif
flashTc32F16R3K(const __grid_constant__ CUtensorMap mapB, const __grid_constant__ CUtensorMap mapKV,
                const half* __restrict__ qkvg, OT* __restrict__ out,
                int n, int heads, int rows, float scale, const float* __restrict__ qBias,
                size_t outRowStride, size_t outPosStride, int G) {
#if LF_TC5A2_DEV
  using L = Fl32R3Lay;
  constexpr int D = L::D, R = L::R, TS = L::TS, MW = 4 * R, LW = 5 * R;
  constexpr uint32_t OCOL = 64 * R, PCOL = OCOL + 32 * R;
  extern __shared__ __align__(1024) unsigned char sm[];
  uint64_t* kvFull = reinterpret_cast<uint64_t*>(sm + L::BAR);
  uint64_t *kvFree = kvFull + TS, *sFull = kvFree + TS, *sRead = sFull + R,
           *pFull = sRead + R, *pFree = pFull + 2 * R, *qFull = pFree + 2 * R;
  uint32_t& tmBase = *reinterpret_cast<uint32_t*>(qFull + 2);
  const int W = heads * D, nqt = (n + TQ - 1) / TQ, nrg = (rows + R - 1) / R, nk = (n + TK - 1) / TK;
  const unsigned per = (unsigned)nqt * (unsigned)nrg, items = per * (unsigned)heads;
  const int mine = items > blockIdx.x ? (int)((items - blockIdx.x + gridDim.x - 1) / gridDim.x) : 0;
  auto decode = [&](int k, int& h, int& q0, int& rg) {
    const unsigned w = blockIdx.x + (unsigned)k * gridDim.x, r0 = w % per;
    h = (int)(w / per);
    const unsigned group = r0 / ((unsigned)G * (unsigned)nqt), within = r0 % ((unsigned)G * (unsigned)nqt);
    const unsigned left = (unsigned)nrg - group * (unsigned)G, gsz = left < (unsigned)G ? left : (unsigned)G;
    rg = (int)(group * (unsigned)G + within % gsz);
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
  initIdMask(sm, L::ID, L::MA, L::MB, n);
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
        barWait(pFull + i, (t >> 1) & 1); fenceAfter();
#pragma unroll
        for (int c = 0; c < 4; ++c)
          mmaF16ts(tm + OCOL + 32 * r, tm + PCOL + 32 * i + 8 * c, dV + so + ((r * 8192 + c * 1024) >> 4), IDPV_MN, j > 0 || c > 0);
        commit(pFree + i);
        commit(kvFree + s);
        if (++s == TS) s = 0; if (++j == nk) j = 0;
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
        barWait(sFull + is, t & 1); fenceAfter();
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
        if (j == 0 || rmax > mx + LAZYH) {
          const float nm = rmax;
          alpha = (j == 0) ? 1.f : ex2f(mx - nm);
          mx = nm;
          lsum *= alpha;
        }
        if (j > 0 && __any_sync(~0u, alpha != 1.f)) {
          barWait(pFree + r * 2 + ((t - 1) & 1), ((t - 1) >> 1) & 1); fenceAfter();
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
        OT* o = out + (size_t)row * outRowStride + (size_t)q * outPosStride + h * D;
#pragma unroll
        for (int c = 0; c < 4; ++c) {
          uint32_t res[4];
#pragma unroll
          for (int e = 0; e < 4; ++e) {
            const float2 a = __half22float2(*reinterpret_cast<const half2*>(&(&gv[c].x)[e]));
            res[e] = out2<OT>(__uint_as_float(ov[8 * c + 2 * e]) * inv * sigm(a.x),
                              __uint_as_float(ov[8 * c + 2 * e + 1]) * inv * sigm(a.y));
          }
          *reinterpret_cast<uint4*>(o + 8 * c) = make_uint4(res[0], res[1], res[2], res[3]);
        }
      }
    }
  }
  fenceBefore(); __syncthreads();
  if (warp == MW) {
    fenceAfter();
    asm volatile("tcgen05.dealloc.cta_group::1.sync.aligned.b32 %0, 512;" :: "r"(tm));
  }
#else
  (void)mapB; (void)mapKV; (void)qkvg; (void)out; (void)n; (void)heads; (void)rows; (void)scale; (void)qBias;
  (void)outRowStride; (void)outPosStride; (void)G;
#endif
}

inline void ck(cudaError_t e, const char* what) {
  if (e != cudaSuccess) { fprintf(stderr, "tc5attn2: %s: %s\n", what, cudaGetErrorString(e)); std::exit(1); }
}

}  // namespace detail

using namespace detail;

void initSmemAttrs() {
  static thread_local bool done = false;
  if (done) return;
  ck(cudaFuncSetAttribute(flashTc64F16R1K<half>,          cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Fl64F16R1Lay::BYTES), "d64f16h smem");
  ck(cudaFuncSetAttribute(flashTc64F16R1K<__nv_bfloat16>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Fl64F16R1Lay::BYTES), "d64f16b smem");
  ck(cudaFuncSetAttribute(flashTc64F8R3K<half>,           cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Fl64F8R3Lay::BYTES),  "d64f8h smem");
  ck(cudaFuncSetAttribute(flashTc64F8R3K<__nv_bfloat16>,  cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Fl64F8R3Lay::BYTES),  "d64f8b smem");
  ck(cudaFuncSetAttribute(flashTcH48F16R1K,               cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Dh1Lay::BYTES),       "d48f16 smem");
  ck(cudaFuncSetAttribute(flashTc16D16R3K<half>,          cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Fl16D16Lay::BYTES),   "d16f16h smem");
  ck(cudaFuncSetAttribute(flashTc16D16R3K<__nv_bfloat16>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Fl16D16Lay::BYTES),   "d16f16b smem");
  ck(cudaFuncSetAttribute(flashTc32F16R3K<half>,          cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Fl32R3Lay::BYTES),    "d32f16h smem");
  ck(cudaFuncSetAttribute(flashTc32F16R3K<__nv_bfloat16>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)Fl32R3Lay::BYTES),    "d32f16b smem");
  done = true;
}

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
      if (cudaFuncGetAttributes(&a, tc5attn2ProbeK) == cudaSuccess && a.maxThreadsPerBlock == 32) on = 1;
    }
  }
  return on == 1;
}

void launchD64F16Half(const CUtensorMap& mb, const CUtensorMap& mkv, const half* qkvg, half* out,
                      int n, int heads, int rows, float scale, const float* qBias,
                      size_t outRowStride, size_t outPosStride, int sms, cudaStream_t stream) {
  initSmemAttrs();
  const unsigned items = (unsigned)((n + TQ - 1) / TQ) * (unsigned)rows * (unsigned)heads;
  const unsigned grid = std::min<unsigned>(items, (unsigned)(2 * sms));
  flashTc64F16R1K<half><<<grid, 32 * Fl64F16R1Lay::WARPS, Fl64F16R1Lay::BYTES, stream>>>(
      mb, mkv, qkvg, out, n, heads, rows, scale, qBias, outRowStride, outPosStride, TC_GROUP);
  ck(cudaGetLastError(), "flashTc64F16R1K<half>");
}

void launchD64F16Bf16(const CUtensorMap& mb, const CUtensorMap& mkv, const half* qkvg, __nv_bfloat16* out,
                      int n, int heads, int rows, float scale, const float* qBias,
                      size_t outRowStride, size_t outPosStride, int sms, cudaStream_t stream) {
  initSmemAttrs();
  const unsigned items = (unsigned)((n + TQ - 1) / TQ) * (unsigned)rows * (unsigned)heads;
  const unsigned grid = std::min<unsigned>(items, (unsigned)(2 * sms));
  flashTc64F16R1K<__nv_bfloat16><<<grid, 32 * Fl64F16R1Lay::WARPS, Fl64F16R1Lay::BYTES, stream>>>(
      mb, mkv, qkvg, out, n, heads, rows, scale, qBias, outRowStride, outPosStride, TC_GROUP);
  ck(cudaGetLastError(), "flashTc64F16R1K<bf16>");
}

void launchPackKv8D64(const half* qkvg, uint8_t* k8, uint8_t* v8, size_t prs, int W,
                      unsigned* pvOvf, cudaStream_t stream) {
  const size_t chunks = prs * ((size_t)W >> 3);
  const unsigned grid = (unsigned)((chunks + 255) / 256);
  packKv8D64K<<<grid, 256, 0, stream>>>(qkvg, k8, v8, prs, W, pvOvf);
  ck(cudaGetLastError(), "packKv8D64K");
}

void launchD64F8Half(const CUtensorMap& mb, const CUtensorMap& mk8, const CUtensorMap& mv8,
                     const half* qkvg, half* out, int n, int heads, int rows, float scale,
                     const float* qBias, size_t outRowStride, size_t outPosStride,
                     int sms, unsigned* pvOvf, cudaStream_t stream) {
  initSmemAttrs();
  const unsigned items = (unsigned)((n + TQ - 1) / TQ) * (unsigned)((rows + Fl64F8R3Lay::R - 1) / Fl64F8R3Lay::R) * (unsigned)heads;
  const unsigned grid = std::min<unsigned>(items, (unsigned)sms);
  flashTc64F8R3K<half><<<grid, 32 * Fl64F8R3Lay::WARPS, Fl64F8R3Lay::BYTES, stream>>>(
      mb, mk8, mv8, qkvg, out, n, heads, rows, scale, qBias, outRowStride, outPosStride, TC_GROUP, pvOvf);
  ck(cudaGetLastError(), "flashTc64F8R3K<half>");
}

void launchD64F8Bf16(const CUtensorMap& mb, const CUtensorMap& mk8, const CUtensorMap& mv8,
                     const half* qkvg, __nv_bfloat16* out, int n, int heads, int rows, float scale,
                     const float* qBias, size_t outRowStride, size_t outPosStride,
                     int sms, unsigned* pvOvf, cudaStream_t stream) {
  initSmemAttrs();
  const unsigned items = (unsigned)((n + TQ - 1) / TQ) * (unsigned)((rows + Fl64F8R3Lay::R - 1) / Fl64F8R3Lay::R) * (unsigned)heads;
  const unsigned grid = std::min<unsigned>(items, (unsigned)sms);
  flashTc64F8R3K<__nv_bfloat16><<<grid, 32 * Fl64F8R3Lay::WARPS, Fl64F8R3Lay::BYTES, stream>>>(
      mb, mk8, mv8, qkvg, out, n, heads, rows, scale, qBias, outRowStride, outPosStride, TC_GROUP, pvOvf);
  ck(cudaGetLastError(), "flashTc64F8R3K<bf16>");
}

void launchD48F16(const CUtensorMap& mb, const CUtensorMap& mkv, const half* qkvg, half* out,
                  int n, int heads, int rows, float scale, const float* qBias,
                  int sms, cudaStream_t stream) {
  initSmemAttrs();
  const unsigned items = (unsigned)((n + TQ - 1) / TQ) * (unsigned)rows * (unsigned)heads;
  const unsigned grid = std::min<unsigned>(items, (unsigned)(2 * sms));
  flashTcH48F16R1K<<<grid, 32 * Dh1Lay::WARPS, Dh1Lay::BYTES, stream>>>(
      mb, mkv, qkvg, out, n, heads, rows, scale, qBias);
  ck(cudaGetLastError(), "flashTcH48F16R1K");
}

void launchD16F16Half(const CUtensorMap& mb, const CUtensorMap& mkv, const half* qkvg, half* out,
                      int n, int heads, int rows, float scale, const float* qBias,
                      size_t outRowStride, size_t outPosStride, int sms, cudaStream_t stream) {
  initSmemAttrs();
  const unsigned items = (unsigned)((n + TQ - 1) / TQ) * (unsigned)((rows + Fl16D16Lay::R - 1) / Fl16D16Lay::R) * (unsigned)heads;
  const unsigned grid = std::min<unsigned>(items, (unsigned)sms);
  flashTc16D16R3K<half><<<grid, 32 * Fl16D16Lay::WARPS, Fl16D16Lay::BYTES, stream>>>(
      mb, mkv, qkvg, out, n, heads, rows, scale, qBias, outRowStride, outPosStride, TC_GROUP);
  ck(cudaGetLastError(), "flashTc16D16R3K<half>");
}

void launchD16F16Bf16(const CUtensorMap& mb, const CUtensorMap& mkv, const half* qkvg, __nv_bfloat16* out,
                      int n, int heads, int rows, float scale, const float* qBias,
                      size_t outRowStride, size_t outPosStride, int sms, cudaStream_t stream) {
  initSmemAttrs();
  const unsigned items = (unsigned)((n + TQ - 1) / TQ) * (unsigned)((rows + Fl16D16Lay::R - 1) / Fl16D16Lay::R) * (unsigned)heads;
  const unsigned grid = std::min<unsigned>(items, (unsigned)sms);
  flashTc16D16R3K<__nv_bfloat16><<<grid, 32 * Fl16D16Lay::WARPS, Fl16D16Lay::BYTES, stream>>>(
      mb, mkv, qkvg, out, n, heads, rows, scale, qBias, outRowStride, outPosStride, TC_GROUP);
  ck(cudaGetLastError(), "flashTc16D16R3K<bf16>");
}

void launchD32F16Half(const CUtensorMap& mb, const CUtensorMap& mkv, const half* qkvg, half* out,
                      int n, int heads, int rows, float scale, const float* qBias,
                      size_t outRowStride, size_t outPosStride, int sms, cudaStream_t stream) {
  initSmemAttrs();
  const unsigned items = (unsigned)((n + TQ - 1) / TQ) * (unsigned)((rows + Fl32R3Lay::R - 1) / Fl32R3Lay::R) * (unsigned)heads;
  const unsigned grid = std::min<unsigned>(items, (unsigned)sms);
  flashTc32F16R3K<half><<<grid, 32 * Fl32R3Lay::WARPS, Fl32R3Lay::BYTES, stream>>>(
      mb, mkv, qkvg, out, n, heads, rows, scale, qBias, outRowStride, outPosStride, TC_GROUP);
  ck(cudaGetLastError(), "flashTc32F16R3K<half>");
}

void launchD32F16Bf16(const CUtensorMap& mb, const CUtensorMap& mkv, const half* qkvg, __nv_bfloat16* out,
                      int n, int heads, int rows, float scale, const float* qBias,
                      size_t outRowStride, size_t outPosStride, int sms, cudaStream_t stream) {
  initSmemAttrs();
  const unsigned items = (unsigned)((n + TQ - 1) / TQ) * (unsigned)((rows + Fl32R3Lay::R - 1) / Fl32R3Lay::R) * (unsigned)heads;
  const unsigned grid = std::min<unsigned>(items, (unsigned)sms);
  flashTc32F16R3K<__nv_bfloat16><<<grid, 32 * Fl32R3Lay::WARPS, Fl32R3Lay::BYTES, stream>>>(
      mb, mkv, qkvg, out, n, heads, rows, scale, qBias, outRowStride, outPosStride, TC_GROUP);
  ck(cudaGetLastError(), "flashTc32F16R3K<bf16>");
}

}  // namespace tc5attn2
#endif  // LF_TC5_ATTN2

// ctr400s.cuh - Hopper 16-bit triangle contraction on 400- and 416-row planes (L=385..416):
//   p[c][r][s] = alpha sum_k x[c][r][k] y[c][s][k]   (x, y bf16 [C][ldA][ldA], K contiguous; p bf16 [C][ldC][ldC], out-of-place; f32 accum)
// Persistent warp-specialized wgmma GEMM with 128 x 208 tiles (2 x 208 = 416 cols; TMA zero-pads/clamps past np),
// 4-stage [128x64 | 208x64] 128B-swizzled ring, 1 TMA loader + 2 consumer warpgroups (m64n208k16), overlapped TMA stores.
// Same k16 f32 accumulation order as cuBLASLt -> byte-identical output.
// Compile with -DLF_CTR400S=0 to fall back to cuBLASLt.
#pragma once
#include "tc8_90.cuh"

#ifndef LF_CTR400S
#define LF_CTR400S 1
#endif
#ifndef LF_CTR400S_ROT
#define LF_CTR400S_ROT 1
#endif

namespace ctr4s {
using namespace tc8;
#define CTR4S_DEVI __device__ __forceinline__
#if LF_TC8
CTR4S_DEVI void s208_0(float (&d)[104], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n208k16.f32.bf16.bf16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
    "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
    "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,"
    "%96,%97,%98,%99,%100,%101,%102,%103}, %104, %105, 0, 1, 1, 0, 0;\n"
    : "=f"(d[0]),"=f"(d[1]),"=f"(d[2]),"=f"(d[3]),"=f"(d[4]),"=f"(d[5]),"=f"(d[6]),"=f"(d[7]),
      "=f"(d[8]),"=f"(d[9]),"=f"(d[10]),"=f"(d[11]),"=f"(d[12]),"=f"(d[13]),"=f"(d[14]),"=f"(d[15]),
      "=f"(d[16]),"=f"(d[17]),"=f"(d[18]),"=f"(d[19]),"=f"(d[20]),"=f"(d[21]),"=f"(d[22]),"=f"(d[23]),
      "=f"(d[24]),"=f"(d[25]),"=f"(d[26]),"=f"(d[27]),"=f"(d[28]),"=f"(d[29]),"=f"(d[30]),"=f"(d[31]),
      "=f"(d[32]),"=f"(d[33]),"=f"(d[34]),"=f"(d[35]),"=f"(d[36]),"=f"(d[37]),"=f"(d[38]),"=f"(d[39]),
      "=f"(d[40]),"=f"(d[41]),"=f"(d[42]),"=f"(d[43]),"=f"(d[44]),"=f"(d[45]),"=f"(d[46]),"=f"(d[47]),
      "=f"(d[48]),"=f"(d[49]),"=f"(d[50]),"=f"(d[51]),"=f"(d[52]),"=f"(d[53]),"=f"(d[54]),"=f"(d[55]),
      "=f"(d[56]),"=f"(d[57]),"=f"(d[58]),"=f"(d[59]),"=f"(d[60]),"=f"(d[61]),"=f"(d[62]),"=f"(d[63]),
      "=f"(d[64]),"=f"(d[65]),"=f"(d[66]),"=f"(d[67]),"=f"(d[68]),"=f"(d[69]),"=f"(d[70]),"=f"(d[71]),
      "=f"(d[72]),"=f"(d[73]),"=f"(d[74]),"=f"(d[75]),"=f"(d[76]),"=f"(d[77]),"=f"(d[78]),"=f"(d[79]),
      "=f"(d[80]),"=f"(d[81]),"=f"(d[82]),"=f"(d[83]),"=f"(d[84]),"=f"(d[85]),"=f"(d[86]),"=f"(d[87]),
      "=f"(d[88]),"=f"(d[89]),"=f"(d[90]),"=f"(d[91]),"=f"(d[92]),"=f"(d[93]),"=f"(d[94]),"=f"(d[95]),
      "=f"(d[96]),"=f"(d[97]),"=f"(d[98]),"=f"(d[99]),"=f"(d[100]),"=f"(d[101]),"=f"(d[102]),"=f"(d[103])
    : "l"(da), "l"(db));
}
CTR4S_DEVI void s208_1(float (&d)[104], uint64_t da, uint64_t db) {
  asm volatile(
    "wgmma.mma_async.sync.aligned.m64n208k16.f32.bf16.bf16 "
    "{%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,"
    "%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,"
    "%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,"
    "%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63,"
    "%64,%65,%66,%67,%68,%69,%70,%71,%72,%73,%74,%75,%76,%77,%78,%79,"
    "%80,%81,%82,%83,%84,%85,%86,%87,%88,%89,%90,%91,%92,%93,%94,%95,"
    "%96,%97,%98,%99,%100,%101,%102,%103}, %104, %105, 1, 1, 1, 0, 0;\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35]),"+f"(d[36]),"+f"(d[37]),"+f"(d[38]),"+f"(d[39]),
      "+f"(d[40]),"+f"(d[41]),"+f"(d[42]),"+f"(d[43]),"+f"(d[44]),"+f"(d[45]),"+f"(d[46]),"+f"(d[47]),
      "+f"(d[48]),"+f"(d[49]),"+f"(d[50]),"+f"(d[51]),"+f"(d[52]),"+f"(d[53]),"+f"(d[54]),"+f"(d[55]),
      "+f"(d[56]),"+f"(d[57]),"+f"(d[58]),"+f"(d[59]),"+f"(d[60]),"+f"(d[61]),"+f"(d[62]),"+f"(d[63]),
      "+f"(d[64]),"+f"(d[65]),"+f"(d[66]),"+f"(d[67]),"+f"(d[68]),"+f"(d[69]),"+f"(d[70]),"+f"(d[71]),
      "+f"(d[72]),"+f"(d[73]),"+f"(d[74]),"+f"(d[75]),"+f"(d[76]),"+f"(d[77]),"+f"(d[78]),"+f"(d[79]),
      "+f"(d[80]),"+f"(d[81]),"+f"(d[82]),"+f"(d[83]),"+f"(d[84]),"+f"(d[85]),"+f"(d[86]),"+f"(d[87]),
      "+f"(d[88]),"+f"(d[89]),"+f"(d[90]),"+f"(d[91]),"+f"(d[92]),"+f"(d[93]),"+f"(d[94]),"+f"(d[95]),
      "+f"(d[96]),"+f"(d[97]),"+f"(d[98]),"+f"(d[99]),"+f"(d[100]),"+f"(d[101]),"+f"(d[102]),"+f"(d[103])
    : "l"(da), "l"(db));
}
#endif

constexpr int BM = 128, BN = 208, A_T = BM * 128, B_T = BN * 128, STAGE = A_T + B_T, STG = BM * BN * 2;
constexpr int NST_FIT = (232448 - 1024 - 512 - STG) / STAGE;
constexpr int NST = NST_FIT > 8 ? 8 : NST_FIT;           // 4 stages
constexpr int OFF_C = NST * STAGE, OFF_BAR = OFF_C + STG;
constexpr int SMEM = OFF_BAR + (2 * NST) * 8 + 1024;
static_assert(NST >= 2 && SMEM <= 232448 && (B_T % 1024) == 0, "ctr4s shared memory");

struct Params { CUtensorMap ma, mb, mp; int MT, NT, tiles, kt, trig; float alpha; };

inline bool applies(int np, int ldA, size_t csA, int ldC, size_t csC,
                    const __nv_bfloat16* x, const __nv_bfloat16* y, const __nv_bfloat16* p) {
  return LF_CTR400S && (np == 400 || np == 416) &&
         (ldA & 7) == 0 && (ldC & 7) == 0 && (csA & 7) == 0 && (csC & 7) == 0 &&
         ldA >= np && ldC >= np && p != x && p != y && hopperKernels();
}

template <int LAST_KS>
__global__ void __launch_bounds__(384, 1) contract4sK(const __grid_constant__ Params p) {
#if LF_TC8
  extern __shared__ __align__(1024) uint8_t smem[];
  uint64_t* full = reinterpret_cast<uint64_t*>(smem + OFF_BAR);
  uint64_t* empty = full + NST;
  const int tid = threadIdx.x, wg = __shfl_sync(~0u, tid >> 7, 0), wiw = (tid >> 5) & 3, lane = tid & 31;
  if (tid == 0) {
    pfTmaps(&p.ma, &p.mb, &p.mp);
    for (int i = 0; i < NST; ++i) { barInit(full + i, 1); barInit(empty + i, 2); }
    asm volatile("fence.mbarrier_init.release.cluster;\n" ::: "memory");
  }
  __syncthreads();
  PDL_WAIT();
  if (p.trig == 1) { PDL_TRIGGER(); }
  const int per = p.MT * p.NT;
  auto decodeTile = [&](int t, int& c, int& mt, int& nt) __attribute__((always_inline)) {
    if constexpr (LF_CTR400S_ROT) {
      // M-fast tile order with rotated M per plane (WARP/KITE): adjacent CTAs share 208-row B tiles,
      // and mt==3 rotates across passes so the alternating tail owner balances both consumer WGs.
      c = t >> 3;
      const int r = t & 7;
      nt = (r >> 2) & 1;
      mt = (r & 3) ^ (nt << 1) ^ (c & 1);
    } else {
      c = t / per;
      const int r = t % per;
      mt = r / p.NT;
      nt = r % p.NT;
    }
  };
  if (wg == 2) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 40;\n" ::: "memory");
    if (tid == 256) {
      int slot = 0, lap = 0, cnt = 0;
      for (int t = blockIdx.x; t < p.tiles; t += gridDim.x) {
        int c, mt, nt; decodeTile(t, c, mt, nt);
        for (int kt = 0; kt < p.kt; ++kt) {
          if (cnt >= NST) barWait(empty + slot, (uint32_t)((lap - 1) & 1));
          const uint32_t st = su(smem) + (uint32_t)(slot * STAGE);
          barExpect(full + slot, (uint32_t)STAGE);
          tma3(st, &p.ma, full + slot, kt * 64, mt * BM, c);
          tma3(st + A_T, &p.mb, full + slot, kt * 64, nt * BN, c);
          ++cnt; slot = (slot + 1 == NST) ? 0 : slot + 1; lap += (slot == 0);
        }
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 232;\n" ::: "memory");
  const int w = wg, g = lane >> 2, q = lane & 3;
  const bool lead = wiw == 0 && lane == 0;
  uint8_t* stg = smem + OFF_C + w * (64 * BN * 2);
  const float al = p.alpha;
  int slot = 0, lap = 0, pass = 0;
  bool stored = false;
  for (int t = blockIdx.x; t < p.tiles; t += gridDim.x, ++pass) {
    int c, mt, nt; decodeTile(t, c, mt, nt);
    if constexpr (LF_CTR400S_ROT) {
      // On mt == 3 (rows 384..447, at most 32 valid rows for np <= 416), rows 448..511 are empty.
      // Alternate which physical WG owns the valid half every 4 passes (KITE); the idle WG skips wgmma+epilogue.
      if (mt == 3 && w != ((pass >> 2) & 1)) {
        for (int kt = 0; kt < p.kt; ++kt) {
          barWait(full + slot, (uint32_t)(lap & 1));
          if (lead) barArrive(empty + slot);
          slot = (slot + 1 == NST) ? 0 : slot + 1; lap += (slot == 0);
        }
        continue;
      }
    }
    const int logicalW = (LF_CTR400S_ROT && mt == 3) ? 0 : w;
    float d[BN / 2];
    {
      barWait(full + slot, (uint32_t)(lap & 1));
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      const uint32_t a0 = su(smem) + (uint32_t)(slot * STAGE) + (uint32_t)(logicalW * 64 * 128);
      const uint32_t b0 = su(smem) + (uint32_t)(slot * STAGE + A_T);
      s208_0(d, desc128(a0),      desc128(b0));
      s208_1(d, desc128(a0 + 32), desc128(b0 + 32));
      s208_1(d, desc128(a0 + 64), desc128(b0 + 64));
      s208_1(d, desc128(a0 + 96), desc128(b0 + 96));
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      slot = (slot + 1 == NST) ? 0 : slot + 1; lap += (slot == 0);
    }
    for (int kt = 1; kt < p.kt - 1; ++kt) {
      barWait(full + slot, (uint32_t)(lap & 1));
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      const uint32_t a0 = su(smem) + (uint32_t)(slot * STAGE) + (uint32_t)(logicalW * 64 * 128);
      const uint32_t b0 = su(smem) + (uint32_t)(slot * STAGE + A_T);
#pragma unroll
      for (int ks = 0; ks < 4; ++ks) s208_1(d, desc128(a0 + ks * 32), desc128(b0 + ks * 32));
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
      if (lead) barArrive(empty + (slot == 0 ? NST - 1 : slot - 1));
      slot = (slot + 1 == NST) ? 0 : slot + 1; lap += (slot == 0);
    }
    {
      // Last K group (k = 384..np-1): only LAST_KS k16 sub-steps are non-zero (1 for 400, 2 for 416).
      barWait(full + slot, (uint32_t)(lap & 1));
      asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory");
      const uint32_t a0 = su(smem) + (uint32_t)(slot * STAGE) + (uint32_t)(logicalW * 64 * 128);
      const uint32_t b0 = su(smem) + (uint32_t)(slot * STAGE + A_T);
#pragma unroll
      for (int ks = 0; ks < LAST_KS; ++ks) s208_1(d, desc128(a0 + ks * 32), desc128(b0 + ks * 32));
      asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory");
      asm volatile("wgmma.wait_group.sync.aligned 1;\n" ::: "memory");
      if (lead) barArrive(empty + (slot == 0 ? NST - 1 : slot - 1));
      slot = (slot + 1 == NST) ? 0 : slot + 1; lap += (slot == 0);
    }
    asm volatile("wgmma.wait_group.sync.aligned 0;\n" ::: "memory");
    if (lead) barArrive(empty + (slot == 0 ? NST - 1 : slot - 1));
#pragma unroll
    for (int i = 0; i < BN / 2; ++i) { asm volatile("" : "+f"(d[i]) :: "memory"); }
    if (stored && lead) { asm volatile("cp.async.bulk.wait_group.read 0;\n" ::: "memory"); }
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + w) : "memory");
#pragma unroll
    for (int hr = 0; hr < 2; ++hr) {
      uint32_t* row = reinterpret_cast<uint32_t*>(stg + (16 * wiw + g + 8 * hr) * (BN * 2) + 4 * q);
#pragma unroll
      for (int j = 0; j < BN / 8; ++j) {
        const float v0 = d[4 * j + 2 * hr], v1 = d[4 * j + 2 * hr + 1];
        row[4 * j] = (al == 1.f) ? packB(v0, v1) : packB(al * v0, al * v1);
      }
    }
    asm volatile("fence.proxy.async.shared::cta;\n" ::: "memory");
    asm volatile("barrier.cta.sync %0, 128;\n" :: "r"(1 + w) : "memory");
    if (lead) {
      asm volatile("cp.async.bulk.tensor.3d.global.shared::cta.bulk_group [%0, {%2, %3, %4}], [%1];\n"
                   :: "l"(&p.mp), "r"(su(stg)), "r"(nt * BN), "r"(mt * BM + 64 * logicalW), "r"(c) : "memory");
      asm volatile("cp.async.bulk.commit_group;\n" ::: "memory");
    }
    stored = true;
  }
  if (lead) { asm volatile("cp.async.bulk.wait_group 0;\n" ::: "memory"); }
#endif
}

inline bool contract(int np, int ldA, size_t csA, int ldC, size_t csC, int C, float alpha,
                     const __nv_bfloat16* x, const __nv_bfloat16* y, __nv_bfloat16* p) {
  if (!applies(np, ldA, csA, ldC, csC, x, y, p)) return false;
  Params q;
  const std::array<uint64_t, 3> dims = { (uint64_t)np, (uint64_t)np, (uint64_t)C };
  const std::array<uint64_t, 2> strA = { (uint64_t)ldA * 2, (uint64_t)csA * 2 };
  const std::array<uint64_t, 2> strC = { (uint64_t)ldC * 2, (uint64_t)csC * 2 };
  const auto T = CU_TENSOR_MAP_DATA_TYPE_BFLOAT16;
  q.ma = tc5a::map3(T, x, dims, strA, { 64, (uint32_t)BM, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  q.mb = tc5a::map3(T, y, dims, strA, { 64, (uint32_t)BN, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  q.mp = tc5a::map3(T, p, dims, strC, { (uint32_t)BN, 64, 1 }, CU_TENSOR_MAP_SWIZZLE_NONE);
  q.MT = (np + BM - 1) / BM; q.NT = (np + BN - 1) / BN; q.tiles = C * q.MT * q.NT; q.kt = (np + 63) / 64;
  q.trig = 0; q.alpha = alpha;
  static const int sms = [] { int dev = 0, k = 114; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&k, cudaDevAttrMultiProcessorCount, dev)); return k; }();
  if constexpr (LF_CTR400S_ROT) {
    if (np == 400) {
      static LF_TLS bool a1 = false;
      if (!a1) { smemAttrNamed(contract4sK<1>, (size_t)SMEM, "ctr4s::contract4sK<1>"); a1 = true; }
      pdlLaunch(contract4sK<1>, dim3((unsigned)std::min(q.tiles, sms)), dim3(384), (size_t)SMEM, q);
    } else {
      static LF_TLS bool a2 = false;
      if (!a2) { smemAttrNamed(contract4sK<2>, (size_t)SMEM, "ctr4s::contract4sK<2>"); a2 = true; }
      pdlLaunch(contract4sK<2>, dim3((unsigned)std::min(q.tiles, sms)), dim3(384), (size_t)SMEM, q);
    }
  } else {
    static LF_TLS bool a4 = false;
    if (!a4) { smemAttrNamed(contract4sK<4>, (size_t)SMEM, "ctr4s::contract4sK<4>"); a4 = true; }
    pdlLaunch(contract4sK<4>, dim3((unsigned)std::min(q.tiles, sms)), dim3(384), (size_t)SMEM, q);
  }
  return true;
}

#undef CTR4S_DEVI
}  // namespace ctr4s

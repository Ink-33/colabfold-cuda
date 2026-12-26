// tc5fp8host.cuh - Host dispatchers for B200 (sm_100a) FP8-mode tcgen05 upgrades (LF_TC5_FP8).
// Included only when LF_TC5_FP8 && defined(LF_AF3_MAIN_TU). Reuses pair_tc5.cuh's ptc::kMajor weight cache.
#pragma once
#include "tc5fp8.h"
#include <algorithm>
#include <climits>
#include <cstdint>

namespace tc5fp8 {

inline int devSms() {
  static LF_TLS int sms = 0;
  if (!sms) { int dev = 0; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev)); }
  return sms;
}

// C=128 BF16-pair -> FP16 q/gate + e4m3 k + directly transposed/permuted e4m3 vt8 (eliminates fp8VtK).
inline bool gridInTc1Vt8Run(bool pair16, const float* pair, const float* lnScale, const float* lnOffset,
                            const half* Wq, const float* gateBias, half* out, int n, size_t q0, size_t rows, bool tr,
                            const half* Wb, half* bias, int heads, int stride, bool swap,
                            uint8_t* kv8, uint8_t* vt8, size_t wlo, size_t whi = SIZE_MAX) {
  const size_t wHi = std::min(whi, rows);
  if (!ready() || !pair16 || LF_PAIR_FP16 || !kv8 || !vt8 || n < 1 || rows == 0 ||
      (bias && (heads < 1 || heads > 16)) || q0 % n || rows % n || wlo % n || wHi % n || wHi <= wlo ||
      rows / n > (size_t)INT_MAX) return false;
  if (((uintptr_t)pair & 15) || ((uintptr_t)out & 15) || ((uintptr_t)kv8 & 15) || ((uintptr_t)vt8 & 15)) return false;
  constexpr int C = 128, NQ = 512, TM = 128;
  const half* WqT = ptc::kMajor(Wq, C, NQ);
  const half* WbT = bias ? ptc::kMajor(Wb, C, 16) : nullptr;
  const uint64_t N = (uint64_t)n, wA = (wHi - wlo) / n;
  const int NK = (n + 63) / 64 * 64;
  const CUtensorMap mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, N, N },
                                    { tr ? N * C * 2 : (uint64_t)C * 2, tr ? (uint64_t)C * 2 : N * C * 2 },
                                    { 64, TM, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  const CUtensorMap mo = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, out, { (uint64_t)NQ, N, wA },
                                    { (uint64_t)NQ * 2, N * NQ * 2 },
                                    { 32, TM, 1 }, CU_TENSOR_MAP_SWIZZLE_64B);
  const CUtensorMap mk = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_UINT8, kv8, { (uint64_t)C, N, wA },
                                    { (uint64_t)C, N * C },
                                    { 32, TM, 1 }, CU_TENSOR_MAP_SWIZZLE_32B);
  gridInTc1Vt8Launch(mp, mo, mk, lnScale, lnOffset, WqT, WbT, bias, vt8,
                     n, NK, (int)(q0 / n), (int)(rows / n), (int)(wlo / n), (int)wA,
                     tr, heads, stride, swap, gateBias, devSms(), STREAM);
  return true;
}

// C=128 BF16-pair -> e4m3 a8/b8 planes + FP16 t2 on B200 tcgen05 (cta_group::2 + coalesced uint4 plane stores).
inline bool triInTc2F8Run(bool pair16, const float* pair, const float* mask,
                          const float* lnScale, const float* lnOffset,
                          const half* Wp, const half* Wgate, const half* Wg,
                          uint8_t* a8, uint8_t* b8, half* t2,
                          int n, int np, size_t cs, bool T) {
  const int sms = devSms();
  if (!ready() || !pair16 || LF_PAIR_FP16 || sms < 2 || n < 1 || np < 16 || (np & 15) != 0 ||
      cs != (size_t)np * np || (cs & 15) != 0) return false;
  if (((uintptr_t)pair & 15) || ((uintptr_t)a8 & 15) || ((uintptr_t)b8 & 15) || ((uintptr_t)t2 & 15)) return false;
  constexpr int C = 128, TM = 128;
  const half *WpT = ptc::kMajor(Wp, C, 2 * C), *WgT = ptc::kMajor(Wgate, C, 2 * C), *WlT = ptc::kMajor(Wg, C, C);
  const uint64_t N = (uint64_t)n, NP = (uint64_t)np;
  const CUtensorMap mp = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, pair, { (uint64_t)C, N, N },
                                    { T ? N * C * 2 : (uint64_t)C * 2, T ? (uint64_t)C * 2 : N * C * 2 },
                                    { 64, TM, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  const CUtensorMap mt = tc5a::map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, t2, { (uint64_t)C, NP, NP },
                                    { T ? NP * C * 2 : (uint64_t)C * 2, T ? (uint64_t)C * 2 : NP * C * 2 },
                                    { 64, TM, 1 }, CU_TENSOR_MAP_SWIZZLE_128B);
  triInTc2F8Launch(mp, mt, mask, lnScale, lnOffset, WpT, WgT, WlT, a8, b8, n, np, cs, T, sms, STREAM);
  return true;
}

}  // namespace tc5fp8

// triinh16host.cuh - host dispatcher and per-weight prescale cache for triInH16Sm12K (triinh16_tu.cu).
// Included inside pairtrack.cuh when LF_AF3_MAIN_TU is defined and LF_TRIIN_H16_SM12 != 0.
#pragma once
#include "triinh16.h"
#if LF_TRIIN_H16_SM12
namespace triinh16 {
struct Packed {
  half* wtSc = nullptr;
  float* colUnsc = nullptr;
  const half *wp = nullptr, *wgate = nullptr, *wg = nullptr;
  const float *lnS = nullptr, *lnO = nullptr, *th16Sc = nullptr;
};

inline const Packed* weights(const std::string& key, const half* Wp, const half* Wgate, const half* Wg,
                             const float* lnS, const float* lnO, const float* th16Sc) {
  static LF_TLS std::map<std::string, Packed> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& [k, p] : cache) {
        if (p.wtSc) CK(cudaFreeAsync(p.wtSc, STREAM));
        if (p.colUnsc) CK(cudaFreeAsync(p.colUnsc, STREAM));
      }
      cache.clear();
    });
    hooked = true;
  }
  auto it = cache.find(key);
  if (it != cache.end() && it->second.wp == Wp && it->second.wgate == Wgate && it->second.wg == Wg &&
      it->second.lnS == lnS && it->second.lnO == lnO && it->second.th16Sc == th16Sc)
    return &it->second;
  if (capturingNow()) return nullptr;
  if (it != cache.end()) {
    if (it->second.wtSc) CK(cudaFreeAsync(it->second.wtSc, STREAM));
    if (it->second.colUnsc) CK(cudaFreeAsync(it->second.colUnsc, STREAM));
    cache.erase(it);
  }
  half* wtSc = poolAllocT<half>(WT_ELEMS);
  float* colUnsc = poolAllocT<float>(SC_ELEMS);
  packWeights(Wp, Wgate, Wg, lnS, lnO, th16Sc, wtSc, colUnsc, STREAM);
  pdlMarkPack();
  Packed p{ wtSc, colUnsc, Wp, Wgate, Wg, lnS, lnO, th16Sc };
  return &(cache[key] = p);
}

inline bool readyTls(unsigned*& ovfOut) {
  static LF_TLS int state = -1;
  static LF_TLS unsigned* ovf = nullptr;
  if (state < 0) {
    if (capturingNow()) return false;
    state = ready() ? 1 : 0;
    if (state) { ovf = fl90::pvOvfDev(); if (!ovf) state = 0; }
  }
  if (!state) return false;
  if (!ovfOut) ovfOut = ovf;
  return true;
}

template <class TA>
inline bool runImpl(const std::string& pre, const float* pair, const float* mask,
                    const float* lnS, const float* lnO,
                    const half* Wp, const half* Wgate, const half* Wg, const float* th16Sc,
                    TA* a, TA* b, half* t2, int n, int np, size_t cs, int K, unsigned* ovfIn) {
  if (!lfmath::allowApprox() || (ccOf() != 120 && ccOf() != 121)) return false;
  if (fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD) return false;
  if (!pair || !a || !b || !t2 || n <= 0 || np <= 0 || np > 65535 || (np & 7) != 0 || cs != (size_t)np * np) return false;
  if (K <= 0 || K > C || (K & 7) != 0) return false;
  if (!fitsSmem(SMEM)) return false;
  if (((uintptr_t)pair & (PAIR16 ? 7 : 15)) != 0 || (((uintptr_t)a | (uintptr_t)b | (uintptr_t)t2) & 15) != 0) return false;
  unsigned* ovf = ovfIn;
  if (!readyTls(ovf)) return false;
  const std::string key = pre + (th16Sc ? ".ti16osc" : ".ti16bf");
  const Packed* p = weights(key, Wp, Wgate, Wg, lnS, lnO, th16Sc);
  if (!p) return false;
  fl90::PV_HACC_USED = true;
  const int ab1 = K / CH;
  if constexpr (std::is_same_v<TA, half>)
    launchHalf(PAIR16, pair, mask, lnS, lnO, p->wtSc, p->colUnsc, a, b, t2, n, np, cs, ab1, ovf, STREAM);
  else
    launchBf16(PAIR16, pair, mask, lnS, lnO, p->wtSc, p->colUnsc, a, b, t2, n, np, cs, ab1, ovf, STREAM);
  return true;
}
}  // namespace triinh16
#endif

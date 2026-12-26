// triprod8hhost.cuh - Host dispatcher for Cauchy-Schwarz prescaled triIn8ScK + triProd8hK (triprod8h_tu.cu),
// included from pairtrack.cuh under #if LF_TRIPROD8H && defined(LF_AF3_MAIN_TU).
#pragma once
#include "triprod8h.h"
#if LF_TRIPROD8H && defined(LF_AF3_MAIN_TU)
namespace triprod8h {
static_assert(triprod8h::XN_SCALE == f8a::XN_SCALE, "XN_SCALE mismatch");
inline const float* scales(const float* lnS, const float* lnO, const half* Wp, int C) {
  // FORGET_HOOKS is registered for ef2 compatibility; in cf-af3 weights stay resident for process lifetime
  // (Wh is cached by name, keyed here on (Wp, lnS, lnO)).
  static LF_TLS std::map<std::tuple<const half*, const float*, const float*>, float*> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& [k, v] : cache) CK(cudaFreeAsync(v, STREAM));
      cache.clear();
    });
    hooked = true;
  }
  const auto key = std::make_tuple(Wp, lnS, lnO);
  auto it = cache.find(key);
  if (it != cache.end()) return it->second;
  if (capturingNow()) return nullptr;
  float* sc = poolAllocT<float>((size_t)5 * C);
  int* sh = reinterpret_cast<int*>(sc + 3 * C);
  computeScales(lnS, lnO, Wp, C, sc, sh, STREAM);
  CK(cudaGetLastError());
  return cache[key] = sc;
}

inline const float* plan(int np, size_t cs, int C, int K, const float* lnS, const float* lnO, const half* Wp,
                         const void* a, const void* b, const void* p, unsigned** ovfOut) {
  const int cc = ccOf();
  if (!(LF_HACC_SM89 && cc == 89 && gemm16Sms() <= 128)) return nullptr;
  if (!lfmath::allowApprox() || !haccAllowed() || fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD) return nullptr;
  if (C != 128 || K <= 0 || K > C || np <= 0 || np > 32768 || (np & 15) || cs < (size_t)np * np || (cs & 15)) return nullptr;
  if ((((uintptr_t)a | (uintptr_t)b | (uintptr_t)p) & 15) || !fitsSmem(smemProd()) || !fitsSmem(smemIn())) return nullptr;
  static LF_TLS int state = -1;
  static LF_TLS unsigned* ovf = nullptr;
  if (state < 0) {
    if (capturingNow()) return nullptr;
    state = ready(cc) ? 1 : 0;
    if (state) {
      ovf = fl90::pvOvfDev();
      if (!ovf) state = 0;
    }
  }
  if (!state) return nullptr;
  const float* sc = scales(lnS, lnO, Wp, C);
  if (!sc) return nullptr;
  fl90::PV_HACC_USED = true;
  *ovfOut = ovf;
  return sc;
}

inline bool runIn(const std::string& pre, const half* wt, const float* pair, const float* mask,
                  __nv_fp8_e4m3* a, __nv_fp8_e4m3* b, void* t2, bool t2e4m3, int n, int np, size_t cs,
                  RectMap rm, int C, const float* sc) {
  const f8a::E4& w = f8a::triTiles8(pre + ".triIn#8", wt, C);
  Rect r;
  r.i0 = rm.i0; r.J = rm.J; r.j0 = rm.j0; r.size = rm.size; r.T = rm.T; r.ab0 = rm.ab0; r.ab1 = rm.ab1;
  launchIn(PAIR16, pair, mask, W(pre + ".leftNormInputScale"), W(pre + ".leftNormInputOffset"),
           w.wt, w.inv / triprod8h::XN_SCALE, sc, a, b, t2, t2e4m3, n, np, cs, r, STREAM);
  CK(cudaGetLastError());
  return true;
}

inline void runProd(int np, size_t cs, int K, float alpha, const void* a, const void* b, __nv_bfloat16* p,
                    const float* epi, unsigned* ovf) {
  launchProd((const __nv_fp8_e4m3*)a, (const __nv_fp8_e4m3*)b, p, np, np, cs, np, cs, K, alpha, epi, ovf, STREAM);
  CK(cudaGetLastError());
}
}  // namespace triprod8h
#endif

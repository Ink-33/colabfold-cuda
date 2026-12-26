// opmfused12host.cuh - host dispatcher, weight cache, and scratch management for Single-Kernel Fused OPM (opmfused12_tu.cu).
// Included inside trunk.cuh when LF_OPM_FUSED_SM12 != 0 && defined(LF_AF3_MAIN_TU).
#pragma once
#include "opmfused12.h"
#if LF_OPM_FUSED_SM12 && defined(LF_AF3_MAIN_TU)
namespace opm12 {
struct WOutMx8 { uint8_t* w8 = nullptr; uint32_t* sfW = nullptr; };

inline const WOutMx8* packedWOutMx8(const half* wOut) {
  static LF_TLS std::map<const half*, WOutMx8> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& [k, v] : cache) {
        if (v.w8) CK(cudaFreeAsync(v.w8, STREAM));
        if (v.sfW) CK(cudaFreeAsync(v.sfW, STREAM));
      }
      cache.clear();
    });
    hooked = true;
  }
  auto it = cache.find(wOut);
  if (it != cache.end()) return &it->second;
  if (capturingNow()) return nullptr;
  WOutMx8 e;
  e.w8 = poolAllocT<uint8_t>((size_t)128 * 1024);
  e.sfW = poolAllocT<uint32_t>((size_t)8 * 128);
  packWOutMx8(wOut, e.w8, e.sfW, STREAM);
  pdlMarkPack();
  return &(cache[wOut] = e);
}

inline const half* packedWOutH16(const half* wOut) {
  static LF_TLS std::map<const half*, half*> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& [k, p] : cache) if (p) CK(cudaFreeAsync(p, STREAM));
      cache.clear();
    });
    hooked = true;
  }
  auto it = cache.find(wOut);
  if (it != cache.end()) return it->second;
  if (capturingNow()) return nullptr;
  half* w16 = poolAllocT<half>((size_t)128 * 1024);
  packWOutH16(wOut, w16, STREAM);
  pdlMarkPack();
  cache[wOut] = w16;
  return w16;
}

inline bool ensureReady(bool mx8, unsigned*& ovfOut) {
  static LF_TLS int stMx8 = -1, stH16 = -1;
  static LF_TLS unsigned* ovf = nullptr;
  int& st = mx8 ? stMx8 : stH16;
  if (st < 0) {
    if (capturingNow()) return false;
    st = (mx8 ? readyMx8() : readyH16()) ? 1 : 0;
    if (st && !ovf) { ovf = fl90::pvOvfDev(); if (!ovf) st = 0; }
  }
  if (!st || !ovf) return false;
  ovfOut = ovf;
  return true;
}

inline bool run(Trunk& t, const std::string& pre, const half* L, const half* R,
                const float* norm, bool after, bool keep0, int O) {
  // Active on sm_120 (RTX 5090 / RTX PRO 6000) for O=32, C=128, S > OPM_SHALLOW, unsharded.
  //   LF_OPM_FUSED_SM12==1: MXFP8 in `default` & `--fp8 --approx`; HMMA.F16 in `--no-fp8 --approx`.
  //   LF_OPM_FUSED_SM12==2: `--approx` only (MXFP8 in `--fp8 --approx`, HMMA.F16 in `--no-fp8 --approx`).
  // Leaves `--no-fp8`, `--f32`, and Chai-1 grouped OPM 100% untouched!
  const int n = t.n, S = t.S, C = t.C;
  if (ccOf() != 120 || sharded(t) || O != 32 || C != 128 || S <= OPM_SHALLOW || n < 1) return false;
  if (fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD) return false;
  const bool wantMx8 = MXFP8_MODEL && fp8Tensor() && (LF_OPM_FUSED_SM12 == 1 || lfmath::allowApprox());
  // (the 16-bit form is behind: --no-fp8 --approx, RTX PRO 6000, 1,000 and 1,400 tokens: OpenBind-0, Boltz-2 and RosettaFold3 folds
  // 0.9 to 1.4% longer with it. R, who wrote it, agrees)
  const bool wantH16 = LF_OPM_H16_SM12 && !fp8Tensor() && lfmath::allowApprox();
  if (!wantMx8 && !wantH16) return false;
  if (!L || !R || !norm || !pairBase(t)) return false;
  if ((((uintptr_t)L | (uintptr_t)R) & 15) != 0) return false;
  if (((uintptr_t)pairBase(t) & (t.p16 ? 7 : 15)) != 0) return false;
  const std::string wName = pre + ".outputW", bName = pre + ".outputB";
  if (lenW(wName) != (size_t)32 * 32 * 128 || lenW(bName) != 128) return false;
  if (!fitsSmem(wantMx8 ? MX_SMEM : H16_SMEM)) return false;

  unsigned* ovf = nullptr;
  if (!ensureReady(wantMx8, ovf)) return false;

  const int nI = (n + 15) / 16, nJ = (n + 3) / 4;
  const size_t nRows = (size_t)nI * 512 + (size_t)nJ * 128;
  const half* wOut = Wh(wName);
  const float* bias = W(bName);

  if (wantMx8) {
    const int Sp = (S + 127) & ~127;
    const size_t lrBytes = nRows * (size_t)Sp;
    const size_t sfElems = (size_t)(Sp >> 7) * nRows;
    const size_t needBytes = lrBytes + sfElems * sizeof(uint32_t);
    if (!roomFor(needBytes, {"opm.lr12", "opm.sf12", "opm.Pt", "opm.Pp", "opm.X"})) return false;
    const WOutMx8* we = packedWOutMx8(wOut);
    if (!we) return false;
    releaseScratch({"opm.Pt", "opm.Pp", "opm.X"});
    uint8_t* lrBuf = scratch<uint8_t>("opm.lr12", lrBytes);
    uint32_t* sfBuf = scratch<uint32_t>("opm.sf12", sfElems);
    float* keep = keep0 ? opm0::plane(t) : nullptr;
    fl90::PV_HACC_USED = true;
    runMx8(t.p16, L, R, lrBuf, sfBuf, we->w8, we->sfW, bias, norm, pairBase(t), keep, n, S, after, ovf, STREAM);
    if (keep) opm0::kept(t, true);
    return true;
  } else {
    const int Sp16 = (S + 31) & ~31;
    const size_t lrElems = nRows * (size_t)Sp16;
    const size_t needBytes = lrElems * sizeof(half);
    if (!roomFor(needBytes, {"opm.lr12", "opm.Pt", "opm.Pp", "opm.X"})) return false;
    const half* w16 = packedWOutH16(wOut);
    if (!w16) return false;
    releaseScratch({"opm.Pt", "opm.Pp", "opm.X"});
    half* lrBuf = scratch<half>("opm.lr12", lrElems);
    const int shift = (S > 32) ? (int)std::ceil(std::log2((double)S / 32)) : 0;
    const int shL = shift / 2, shR = shift - shL;
    const float scL = std::ldexp(1.f, -shL), scR = std::ldexp(1.f, -shR), up = std::ldexp(1.f, shift);
    float* keep = keep0 ? opm0::plane(t) : nullptr;
    fl90::PV_HACC_USED = true;
    runH16(t.p16, L, R, lrBuf, w16, bias, norm, pairBase(t), keep, n, S, scL, scR, up, after, ovf, STREAM);
    if (keep) opm0::kept(t, true);
    return true;
  }
}
}  // namespace opm12
#endif

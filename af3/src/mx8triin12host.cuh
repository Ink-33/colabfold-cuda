// mx8triin12host.cuh - host dispatcher, capture-safe per-weight cache, and scratch management for mx8triin12_tu.cu.
// Included inside pairtrack.cuh when LF_MXFP8_TRIIN_SM12 != 0 && defined(LF_AF3_MAIN_TU).
#pragma once
#include "mx8triin12.h"
#if LF_MXFP8_TRIIN_SM12 && defined(LF_AF3_MAIN_TU)
namespace mx8ti12 {
struct Packed {
  uint8_t* w8 = nullptr;
  uint16_t* sfW = nullptr;
  CUtensorMap tmW{};
  const half *wp = nullptr, *wgate = nullptr, *wgl = nullptr;
  int C = 0;
};

inline bool ensureReady(unsigned*& ovfOut) {
  static LF_TLS int state = -1;
  static LF_TLS unsigned* ovf = nullptr;
  if (state < 0) {
    if (capturingNow()) return false;
    state = ready() ? 1 : 0;
    if (state) { ovf = fl90::pvOvfDev(); if (!ovf) state = 0; }
  }
  if (!state || !ovf) return false;
  ovfOut = ovf;
  return true;
}

inline const Packed* packedWeights(const std::string& key, const half* Wp, const half* Wgate, const half* Wgl,
                                   int C, unsigned* ovf) {
  static LF_TLS std::map<std::string, Packed> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& [k, v] : cache) {
        if (v.w8) CK(cudaFree(v.w8));
        if (v.sfW) CK(cudaFree(v.sfW));
      }
      cache.clear();
    });
    hooked = true;
  }
  auto it = cache.find(key);
  if (it != cache.end() && it->second.wp == Wp && it->second.wgate == Wgate &&
      it->second.wgl == Wgl && it->second.C == C)
    return &it->second;
  if (it != cache.end()) {
    CaptureRelaxed scope;
    if (it->second.w8) CK(cudaFree(it->second.w8));
    if (it->second.sfW) CK(cudaFree(it->second.sfW));
    cache.erase(it);
  }
  const int ntot = (C >> 5) + ((C + 127) >> 7);
  const int nk64 = C >> 6;
  Packed p{};
  p.wp = Wp; p.wgate = Wgate; p.wgl = Wgl; p.C = C;
  CK(keptMalloc(&p.w8, (size_t)ntot * 128 * (size_t)C));
  CK(keptMalloc(&p.sfW, (size_t)ntot * (size_t)nk64 * 128 * sizeof(uint16_t)));
  if (!encodeWeightMap(&p.tmW, p.w8, C)) {
    CaptureRelaxed scope;
    CK(cudaFree(p.w8));
    CK(cudaFree(p.sfW));
    return nullptr;
  }
  cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
  CK(cudaStreamIsCapturing(STREAM, &cap));
  if (cap == cudaStreamCaptureStatusNone) {
    packWeights(Wp, Wgate, Wgl, p.w8, p.sfW, C, ovf, STREAM);
    pdlMarkPack();
  } else {
    CaptureRelaxed scope;
    static LF_TLS cudaStream_t side = nullptr;
    if (!side) CK(cudaStreamCreateWithFlags(&side, cudaStreamNonBlocking));
    packWeights(Wp, Wgate, Wgl, p.w8, p.sfW, C, ovf, side);
    CK(cudaStreamSynchronize(side));
  }
  return &(cache[key] = p);
}

inline bool run(const std::string& pre, const float* pair, const float* mask,
                const float* lnScale, const float* lnOffset,
                const half* Wp, const half* Wgate, const half* Wgl,
                __nv_fp8_e4m3* a8, __nv_fp8_e4m3* b8, half* t2,
                int n, int np, size_t cs, int C, int K, bool tr) {
  if (!fp8Tensor() || (ccOf() != 120 && ccOf() != 121)) return false;
  if (fl90::PV_HACC_OFF || fl90::PV_HACC_HOLD) return false;
  if (pre.compare(0, 11, "confidence.") == 0 || pre.compare(0, 14, "ddeConfidence.") == 0) return false;
  if (C != 256 && C != 320 && C != 384 && C != 448 && C != 512) return false;
  if (!pair || !lnScale || !lnOffset || !Wp || !Wgate || !Wgl || !a8 || !b8 || !t2) return false;
  if (n <= 0 || np <= 0 || np > 65535 || (np & 15) != 0 || cs != (size_t)np * (size_t)np) return false;
  if (K <= 0 || K > C) return false;
  if (!fitsSmem(SMEM)) return false;
  if (((uintptr_t)pair & (PAIR16 ? 7 : 15)) != 0 || (((uintptr_t)a8 | (uintptr_t)b8 | (uintptr_t)t2) & 15) != 0)
    return false;
  if (lenW(pre + ".projection") != (size_t)2 * C * C ||
      lenW(pre + ".gate") != (size_t)2 * C * C ||
      lenW(pre + ".gatingLinear") != (size_t)C * C)
    return false;
  unsigned* ovf = nullptr;
  if (!ensureReady(ovf)) return false;
  const Packed* p = packedWeights(pre + ".mx8ti12", Wp, Wgate, Wgl, C, ovf);
  if (!p) return false;

  const int rChunk = std::max(128, (int)((CHUNK_X8_BYTES / (size_t)C) / 128 * 128));
  const int allocRows = (int)std::min<size_t>((size_t)rChunk, cs);
  const int allocPad = (allocRows + 127) & ~127;
  uint8_t* x8 = scratch<uint8_t>("tri.mx8x", (size_t)allocPad * (size_t)C);
  uint16_t* sfX = scratch<uint16_t>("tri.mx8sfx", (size_t)(C >> 6) * (size_t)allocPad);
  if ((((uintptr_t)x8) & 15) != 0) return false;

  const int liveAb = (K + 31) / 32;
  fl90::PV_HACC_USED = true;
  return launch(PAIR16, tr, C, pair, mask, lnScale, lnOffset, &p->tmW, p->sfW,
                x8, sfX, rChunk, a8, b8, t2, n, np, cs, liveAb, ovf, STREAM);
}
}  // namespace mx8ti12
#endif

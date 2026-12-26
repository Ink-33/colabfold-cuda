// mx8diff12host.cuh - host dispatcher, weight cache, and scratch management for Hybrid MXFP8 Denoiser (mx8diff12_tu.cu).
// Included inside diffusion.cuh when LF_MXFP8_DIFF_SM12 != 0 && LF_AF3_MAIN_TU && LF_FL90 && !LF_EF2_BUILD.
#pragma once
#include "mx8diff12.h"
#if LF_MXFP8_DIFF_SM12 && defined(LF_AF3_MAIN_TU) && defined(LF_FL90) && !defined(LF_EF2_BUILD)
namespace mx8df12 {
struct WEntry { uint8_t* w8 = nullptr; uint32_t* sf = nullptr; int K = 0, N = 0, Np = 0; };

inline bool ensureReady(unsigned*& ovfOut) {
  static LF_TLS int state = -1;
  static LF_TLS unsigned* ovf = nullptr;
  if (state < 0) {
    if (capturingNow()) return false;
    state = ready() ? 1 : 0;
    if (state) { ovf = fl90::pvOvfDev(); if (!ovf) state = 0; }
  }
  if (!state) return false;
  ovfOut = ovf;
  return true;
}

inline const WEntry* packedWeight(const half* wPtr, int inK, int outN, int ldw, int colOff, int tag) {
  using Key = std::tuple<const half*, int, int>;
  static LF_TLS std::map<Key, WEntry> cache;
  static LF_TLS bool hooked = false;
  if (!hooked) {
    FORGET_HOOKS.push_back([] {
      for (auto& [k, v] : cache) {
        if (v.w8) CK(cudaFreeAsync(v.w8, STREAM));
        if (v.sf) CK(cudaFreeAsync(v.sf, STREAM));
      }
      cache.clear();
    });
    hooked = true;
  }
  const Key key{wPtr, colOff, tag};
  auto it = cache.find(key);
  if (it != cache.end() && it->second.K == inK && it->second.N == outN) return &it->second;
  if (capturingNow()) return nullptr;
  if (it != cache.end()) {
    if (it->second.w8) CK(cudaFreeAsync(it->second.w8, STREAM));
    if (it->second.sf) CK(cudaFreeAsync(it->second.sf, STREAM));
    cache.erase(it);
  }
  const int Np = (outN + 255) & ~255;
  WEntry e; e.K = inK; e.N = outN; e.Np = Np;
  e.w8 = poolAllocT<uint8_t>((size_t)outN * inK);
  e.sf = poolAllocT<uint32_t>((size_t)(inK >> 7) * Np);
  if (tag == 1) quantUpSwigluW(wPtr, e.w8, e.sf, inK, outN >> 1, Np, STREAM);
  else          quantWeightKM(wPtr, e.w8, e.sf, inK, outN, Np, ldw, colOff, STREAM);
  pdlMarkPack();
  return &(cache[key] = e);
}

inline bool active() {
  // Active on sm_120 (RTX 5090 / RTX PRO 6000) in `default` (--fp8, NO --approx, non-Chai-1).
  // Leaves --fp8 --approx (nvjet_qqhsh), --no-fp8, --no-fp8 --approx, --f32, and Chai-1 100% untouched!
  return MXFP8_MODEL && fp8Tensor() && !lfmath::allowApprox() && !DENOISER16 && !SCRATCH_DIRECT && ccOf() == 120 && !fl90::PV_HACC_OFF && !fl90::PV_HACC_HOLD;
}

inline bool runLinear(const half* X, half* Y, size_t rows, int inK, int outN, const std::string& wName, float alpha = 1.f) {
  if (!active() || (DT_FORK && STREAM == sideStream().s) || rows < 64 ||
      inK <= 0 || (inK & 127) != 0 || outN <= 0 || (outN & 15) != 0 || !X || !Y ||
      (((uintptr_t)X | (uintptr_t)Y) & 15) || lenW(wName) != (size_t)inK * outN)
    return false;
  unsigned* ovf = nullptr;
  if (!ensureReady(ovf)) return false;
  const half* wPtr = Wh(wName);
  const WEntry* we = packedWeight(wPtr, inK, outN, outN, 0, 0);
  if (!we) return false;
  const int M = (int)rows;
  const int Mp = (M + 127) & ~127;
  uint8_t* x8 = scratch<uint8_t>("dt.mx8x", (size_t)M * inK);
  uint32_t* sfX = scratch<uint32_t>("dt.mx8sfx", (size_t)(inK >> 7) * Mp);
  fl90::PV_HACC_USED = true;
  quantF16(X, x8, sfX, M, Mp, inK, ovf, STREAM);
  return launchGemm(x8, sfX, we->w8, we->sf, Y, M, outN, inK, Mp, we->Np, outN, alpha, ovf, STREAM);
}

// Hybrid QKVg: Q+K (cols [0 .. 2*Wd)) run in exact FP16 (CUBLAS_COMPUTE_32F, mirroring Hopper AF3_QKV_HYB),
// while V+G (cols [2*Wd .. 4*Wd)) run on MXFP8 with row stride 4*Wd (zero weight copies, zero output copies).
inline bool runQkvHybrid(const half* X, half* qkvg, size_t rows, int C, int Wd, const std::string& wqName) {
  if (!active() || (DT_FORK && STREAM == sideStream().s) || rows < 64 ||
      C <= 0 || (C & 127) != 0 || Wd <= 0 || (Wd & 15) != 0 || !X || !qkvg ||
      (((uintptr_t)X | (uintptr_t)qkvg) & 15) || lenW(wqName) != (size_t)C * 4 * Wd)
    return false;
  unsigned* ovf = nullptr;
  if (!ensureReady(ovf)) return false;
  const half* wPtr = Wh(wqName);
  const int nHalf = 2 * Wd, ldy = 4 * Wd;
  const WEntry* weVG = packedWeight(wPtr, C, nHalf, ldy, nHalf, 0);
  if (!weVG) return false;
  const int M = (int)rows;
  const int Mp = (M + 127) & ~127;
  uint8_t* x8 = scratch<uint8_t>("dt.mx8x", (size_t)M * C);
  uint32_t* sfX = scratch<uint32_t>("dt.mx8sfx", (size_t)(C >> 7) * Mp);
  // 1) Exact FP16-F32 Q+K directly into qkvg[:, 0..2*Wd)
  const float one = 1.f, zero = 0.f;
  CB(cublasGemmEx(H, CUBLAS_OP_N, CUBLAS_OP_N, nHalf, M, C, &one, wPtr, CUDA_R_16F, ldy,
                  X, CUDA_R_16F, C, &zero, qkvg, CUDA_R_16F, ldy, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
  // 2) MXFP8 V+G directly into qkvg[:, 2*Wd..4*Wd)
  fl90::PV_HACC_USED = true;
  quantF16(X, x8, sfX, M, Mp, C, ovf, STREAM);
  return launchGemm(x8, sfX, weVG->w8, weVG->sf, qkvg + nHalf, M, nHalf, C, Mp, weVG->Np, ldy, 1.f, ovf, STREAM);
}

// Fused FFW (standard 2-way SwiGLU, !up): quantF16(tn) -> mx8UpSwigluK -> mx8DiffGemmK(Down).
// Eliminates wide[M, 2*I], gated[M, I], swigluK, and quantF16K(gated).
inline bool runFusedFfw(const half* tn, half* proj, size_t rows, int C, int I,
                        const std::string& w1Name, const std::string& w2Name) {
  if (!active() || (DT_FORK && STREAM == sideStream().s) || rows < 64 ||
      C <= 0 || (C & 127) != 0 || I <= 0 || (I & 127) != 0 || !tn || !proj ||
      (((uintptr_t)tn | (uintptr_t)proj) & 15) ||
      lenW(w1Name) != (size_t)C * 2 * I || lenW(w2Name) != (size_t)I * C)
    return false;
  unsigned* ovf = nullptr;
  if (!ensureReady(ovf)) return false;
  const half* w1Ptr = Wh(w1Name);
  const half* w2Ptr = Wh(w2Name);
  const WEntry* we1 = packedWeight(w1Ptr, C, 2 * I, 2 * I, 0, 1);
  const WEntry* we2 = packedWeight(w2Ptr, I, C, C, 0, 0);
  if (!we1 || !we2) return false;
  const int M = (int)rows;
  const int Mp = (M + 127) & ~127;
  uint8_t* x8 = scratch<uint8_t>("dt.mx8x", (size_t)M * C);
  uint32_t* sfX = scratch<uint32_t>("dt.mx8sfx", (size_t)(C >> 7) * Mp);
  uint8_t* g8 = scratch<uint8_t>("dt.mx8g", (size_t)M * I);
  uint32_t* sfG = scratch<uint32_t>("dt.mx8sfg", (size_t)(I >> 7) * Mp);
  fl90::PV_HACC_USED = true;
  quantF16(tn, x8, sfX, M, Mp, C, ovf, STREAM);
  if (!launchUpSwiglu(x8, sfX, we1->w8, we1->sf, g8, sfG, M, I, C, Mp, we1->Np, ovf, STREAM)) return false;
  return launchGemm(g8, sfG, we2->w8, we2->sf, proj, M, C, I, Mp, we2->Np, C, 1.f, ovf, STREAM);
}
}  // namespace mx8df12
#endif

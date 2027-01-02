// s2q80.h - Ampere (sm_80..sm_87) packed-weight s2qAtomSwigluK kernels for BioEmu-2:
//   - V1 (s2qPipeV1K): 2-stage cp.async BK=64 128x128 XOR-swizzled pipeline (for S < 4 or N <= 1024)
//   - V5 (s2qPersistV5K): persistent-weight Ws[128x128] sample-looping CTA with register-pinned
//     h12Vb (V, B) across S samples (for S >= 4 && N > 1024)
// Both kernels are bit-exact to stock be2::s2qAtomSwigluK and preserve NaN/+-Inf propagation.
// Default: Ada only. An explicit SM80=1 selects Ampere, SM80=1 plus SM89=1
// also selects Ada and sm_120 as before. Either explicit 0 cancels automatic selection.
#pragma once
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>

#if !defined(LF_BE2_S2Q_SM80) && !defined(LF_BE2_S2Q_SM89)
#define LF_BE2_S2Q_ADA_AUTO 1
#define LF_BE2_S2Q_SM80 1
#define LF_BE2_S2Q_SM89 1
#else
#define LF_BE2_S2Q_ADA_AUTO 0
#endif
#ifndef LF_BE2_S2Q_SM80
#define LF_BE2_S2Q_SM80 0
#endif
#ifndef LF_BE2_S2Q_SM89
#define LF_BE2_S2Q_SM89 0
#endif
#ifndef LF_BE2_S2Q_BM32
#define LF_BE2_S2Q_BM32 0
#endif

#if LF_BE2_S2Q_SM80 != 0 && LF_BE2_S2Q_SM80 != 1
#error "LF_BE2_S2Q_SM80 must be 0 or 1"
#endif
#if LF_BE2_S2Q_SM80
#if LF_BE2_S2Q_SM89 != 0 && LF_BE2_S2Q_SM89 != 1
#error "LF_BE2_S2Q_SM89 must be 0 or 1"
#endif
#if LF_BE2_S2Q_BM32 != 0 && LF_BE2_S2Q_BM32 != 1
#error "LF_BE2_S2Q_BM32 must be 0 or 1"
#endif
namespace be2_s2q80 {

inline constexpr bool acceptsDevice(int cc) {
  if (LF_BE2_S2Q_ADA_AUTO) return cc == 89;
  return (cc >= 80 && cc < 89) || (LF_BE2_S2Q_SM89 && (cc == 89 || cc == 120));
}

struct Ready {
  bool v1 = false;
  bool v5 = false;
  bool v5_32 = false;
};

Ready ready();
size_t packedBytes(int I);
void packFromF32(const float* w1, const float* w2, half* out, int I, cudaStream_t stream);
void launchV1(const half* xa, const half* w12Atom, const half* h12U, const half* h12Vb,
              const float2* atomScale, const int* atomTok, const int* atomPad, half* g,
              size_t rBase, int rCount, int sBase, int N, int T, int I, cudaStream_t stream);
void launchV5(const half* xa, const half* w12Atom, const half* h12U, const half* h12Vb,
              const float2* atomScale, const int* atomTok, const int* atomPad, half* g,
              int S, int N, int T, int I, cudaStream_t stream);
#if LF_BE2_S2Q_BM32
void launchV5BM32(const half* xa, const half* w12Atom, const half* h12U, const half* h12Vb,
                  const float2* atomScale, const int* atomTok, const int* atomPad, half* g,
                  int S, int N, int T, int I, cudaStream_t stream);
#endif

}  // namespace be2_s2q80
#endif

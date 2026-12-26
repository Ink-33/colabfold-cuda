// Optional 1D biases on the Hopper grid chain. Keep the original parameter types
// and kernel instantiations for models without these biases (and for af2/ef2).
#pragma once
#include <type_traits>

#ifndef LF_RF3_FUSE
#define LF_RF3_FUSE 1
#endif

namespace gridbias90 {
static inline bool enabled() {
#if LF_RF3_FUSE && (defined(LF_AF3_MAIN_TU) || (defined(LF_PAIR90_TU_SPLIT) && (!defined(LF_AF2_PAIR_FUSE) || LF_AF2_PAIR_FUSE)))
  static const bool on = hopperKernels();
  return on;
#else
  return false;
#endif
}

template <class Base> struct Params : Base {
  const float* gateBias = nullptr;  // 128 elements, without the legacy qb - 384 offset
  const float* outBias = nullptr;
};
template <class T> inline constexpr bool biased = false;
template <class Base> inline constexpr bool biased<Params<Base>> = true;

// Explicit FP32 rounding: neither bias may be folded into a half weight or into
// the residual FMA. The unfused order is projection, bias, then sigmoid/residual.
__device__ __forceinline__ float add(float x, const float* b, int c) {
  return b ? __fadd_rn(x, __ldg(b + c)) : x;
}
__device__ __forceinline__ float gateHalf(float acc, float halfScale, const float* b, int c) {
  return 0.5f * add(__fmul_rn(acc, 2.f * halfScale), b, c);
}
__device__ __forceinline__ float residual(float x, float acc, float scale, const float* b, int c) {
  return __fadd_rn(x, add(__fmul_rn(acc, scale), b, c));
}
}  // namespace gridbias90

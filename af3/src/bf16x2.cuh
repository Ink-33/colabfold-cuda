#pragma once
#include <cuda_bf16.h>
// two floats to one word of bf16, the first in its high half (one instruction from Ampere on; a T4 has none)
__device__ __forceinline__ uint32_t cvtBf16x2(float hi, float lo) {
  uint32_t r;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
  asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(r) : "f"(hi), "f"(lo));
#else
  const __nv_bfloat162 b = __floats2bfloat162_rn(lo, hi); r = *reinterpret_cast<const uint32_t*>(&b);
#endif
  return r;
}

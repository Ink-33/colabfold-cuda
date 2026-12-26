// tc5f16.h - Datacenter Blackwell B200 (sm_100a, tcgen05) 16-bit pair-track kernels (--no-fp8 & --no-fp8 --approx):
//   - flashTc16:  exact FP16 D=32 tcgen05 pair attention with direct MN-major V from qkvg (ZERO vtHK)
//   - gridInTc16: exact FP16 cta_group::1 tcgen05 grid input projection (q, k, v, gate + bias)
//   - triInTc16:  exact BF16 cta_group::2 tcgen05 triangle input projection (QuadLn + coalesced uint4 stores)
// Compiled in separate TU tc5f16_tu.cu; -DLF_TC5_FP16=0 leaves the TU empty and keeps af3.cu SASS bit-exact.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#ifndef LF_TC5_FP16
#define LF_TC5_FP16 1
#endif

namespace tc5f16 {

bool ready();

void kMajorExactLaunch(const half* w, half* t, int K, int N, cudaStream_t stream);

void flashTc16Launch(const CUtensorMap& mb, const CUtensorMap& mkv, const half* qkvg, half* out,
                     int n, int heads, int rows, float scale, const float* qBias, int sms, cudaStream_t stream);

void gridInTc16Launch(const CUtensorMap& mp, const CUtensorMap& mo,
                      const float* lnScale, const float* lnOffset,
                      const half* WqT, const half* WbT, half* bias,
                      int n, int a0, int A, int wa0, bool tr, int heads, int stride, bool swap,
                      const float* qb, int sms, cudaStream_t stream);

void triInTc16Launch(const CUtensorMap& mp, const CUtensorMap& mt,
                     const float* mask, const float* lnScale, const float* lnOffset,
                     const half* WpT, const half* WgT, const half* WlT,
                     __nv_bfloat16* aOut, __nv_bfloat16* bOut,
                     int n, int np, size_t cs, bool T, int sms, cudaStream_t stream);

}  // namespace tc5f16

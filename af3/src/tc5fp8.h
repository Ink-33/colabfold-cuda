// tc5fp8.h - Datacenter Blackwell (B200, sm_100a) FP8-mode tcgen05 upgrades:
//   1. gridInTc1Vt8K: cta_group::1 warp-LN grid input projection with fused DIRECT_VT8 coalesced stores (eliminates fp8VtK).
//   2. triInTc2F8K:   cta_group::2 warp-LN triangle input projection with dedicated T2 staging and coalesced uint4 e4m3 plane stores.
// Build opt-out: -DLF_TC5_FP8=0 produces an empty TU and bit-exact stock SASS.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#ifndef LF_TC5_FP8
#define LF_TC5_FP8 1
#endif

namespace tc5fp8 {

bool ready();

void gridInTc1Vt8Launch(const CUtensorMap& mapP, const CUtensorMap& mapO, const CUtensorMap& mapK,
                        const float* lnScale, const float* lnOffset, const half* WqT, const half* WbT,
                        half* bias, uint8_t* vt8, int n, int NK, int a0, int A, int wa0, int wA,
                        bool tr, int heads, int stride, bool swap, const float* qb,
                        int sms, cudaStream_t stream);

void triInTc2F8Launch(const CUtensorMap& mapP, const CUtensorMap& mapT, const float* mask,
                      const float* lnScale, const float* lnOffset,
                      const half* WpT, const half* WgT, const half* WlT,
                      uint8_t* a8, uint8_t* b8, int n, int np, size_t cs, bool T,
                      int sms, cudaStream_t stream);

}  // namespace tc5fp8

// triprod8h.h - Ada (sm_89, <=128 SMs, LF_HACC_SM89) Cauchy-Schwarz prescaled mma8h e4m3
// triangle contraction (triIn8ScK + triProd8hK v1-opt).
// Isolated translation unit (triprod8h_tu.cu) so af3.cu, af2, ef2, fp8kern.cuh, and test_affinity.cu stay untouched.
// Default OFF (-DLF_TRIPROD8H=0).
#pragma once
#ifndef LF_TRIPROD8H
#define LF_TRIPROD8H 0
#endif
#if LF_TRIPROD8H
#include <cstddef>
#include <cstdint>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
namespace triprod8h {
struct Rect {
  int i0 = 0, J = 0, j0 = 0;
  size_t size = 0;
  bool T = false;
  int ab0 = 0, ab1 = -1;
};
inline constexpr float XN_SCALE = 16.f;
__host__ __device__ constexpr size_t smemIn() { return 16384u; }
__host__ __device__ constexpr size_t smemProd() { return 49152u; }
bool ready(int cc);
void computeScales(const float* lnS, const float* lnO, const half* Wp, int C, float* sc, int* sh, cudaStream_t stream);
void launchIn(bool pairBf16, const float* pair, const float* mask, const float* lnScale, const float* lnOffset,
              const __nv_fp8_e4m3* Wt8, float alpha, const float* sc, __nv_fp8_e4m3* a, __nv_fp8_e4m3* b,
              void* t2, bool t2e4m3, int n, int np, size_t cs, Rect rm, cudaStream_t stream);
void launchProd(const __nv_fp8_e4m3* a, const __nv_fp8_e4m3* b, __nv_bfloat16* p, int np, int ld, size_t csA,
                int ldC, size_t csC, int C, float alpha, const float* epi, unsigned* pvOvf, cudaStream_t stream);
}  // namespace triprod8h
#endif

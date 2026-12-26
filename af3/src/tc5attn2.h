// tc5attn2.h - Datacenter Blackwell B200 (sm_100a, tcgen05) Wave-2 attention kernels:
//   - flashTc64F16R1 (A2): exact FP16 D=64 (R=1, 2 CTAs/SM, Bias*I MMA, MN-major V SW128, 0 vtHK)
//   - flashTc64F8R3  (A3): E4M3 D=64 (--fp8 --approx, packKv8 + R=3, MN-major V8 SW64, 0 fp8VtK, KITE pvOvf)
//   - flashTcH48F16R1(B3): exact FP16 D=48 diffusion token attn (R=1, 2 CTAs/SM, Bias*I MMA, MN-major V 3xSW32, 0 vtHK)
//   - flashTc16D16R3 (C1): exact FP16 D=16 template/MSA attn (R=3, SB=1, TS=6, Bias*I MMA, MN-major V SW32)
//   - flashTc32F16R3 (D1): exact FP16 D=32 direct pair attn (R=3, SB=1, TS=4, OT=half/bf16, trOut=0/1, n>=512)
// Compiled in separate TU tc5attn2_tu.cu; -DLF_TC5_ATTN2=0 leaves the TU empty and keeps af3.cu SASS bit-exact.
#pragma once
#include <cstddef>
#include <cstdint>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#ifndef LF_TC5_ATTN2
#define LF_TC5_ATTN2 1
#endif

// (8-bit K and V with --fp8 --approx: off until FoldBench has scored it on Chai-1 and IntelliFold-2)
#ifndef LF_TC5_D64_F8
#define LF_TC5_D64_F8 0
#endif

namespace tc5attn2 {

bool ready();
void initSmemAttrs();

void launchD64F16Half(const CUtensorMap& mb, const CUtensorMap& mkv, const half* qkvg, half* out,
                      int n, int heads, int rows, float scale, const float* qBias,
                      size_t outRowStride, size_t outPosStride, int sms, cudaStream_t stream);
void launchD64F16Bf16(const CUtensorMap& mb, const CUtensorMap& mkv, const half* qkvg, __nv_bfloat16* out,
                      int n, int heads, int rows, float scale, const float* qBias,
                      size_t outRowStride, size_t outPosStride, int sms, cudaStream_t stream);

void launchPackKv8D64(const half* qkvg, uint8_t* k8, uint8_t* v8, size_t prs, int W,
                      unsigned* pvOvf, cudaStream_t stream);
void launchD64F8Half(const CUtensorMap& mb, const CUtensorMap& mk8, const CUtensorMap& mv8,
                     const half* qkvg, half* out, int n, int heads, int rows, float scale,
                     const float* qBias, size_t outRowStride, size_t outPosStride,
                     int sms, unsigned* pvOvf, cudaStream_t stream);
void launchD64F8Bf16(const CUtensorMap& mb, const CUtensorMap& mk8, const CUtensorMap& mv8,
                     const half* qkvg, __nv_bfloat16* out, int n, int heads, int rows, float scale,
                     const float* qBias, size_t outRowStride, size_t outPosStride,
                     int sms, unsigned* pvOvf, cudaStream_t stream);

void launchD48F16(const CUtensorMap& mb, const CUtensorMap& mkv, const half* qkvg, half* out,
                  int n, int heads, int rows, float scale, const float* qBias,
                  int sms, cudaStream_t stream);

void launchD16F16Half(const CUtensorMap& mb, const CUtensorMap& mkv, const half* qkvg, half* out,
                      int n, int heads, int rows, float scale, const float* qBias,
                      size_t outRowStride, size_t outPosStride, int sms, cudaStream_t stream);
void launchD16F16Bf16(const CUtensorMap& mb, const CUtensorMap& mkv, const half* qkvg, __nv_bfloat16* out,
                      int n, int heads, int rows, float scale, const float* qBias,
                      size_t outRowStride, size_t outPosStride, int sms, cudaStream_t stream);

void launchD32F16Half(const CUtensorMap& mb, const CUtensorMap& mkv, const half* qkvg, half* out,
                      int n, int heads, int rows, float scale, const float* qBias,
                      size_t outRowStride, size_t outPosStride, int sms, cudaStream_t stream);
void launchD32F16Bf16(const CUtensorMap& mb, const CUtensorMap& mkv, const half* qkvg, __nv_bfloat16* out,
                      int n, int heads, int rows, float scale, const float* qBias,
                      size_t outRowStride, size_t outPosStride, int sms, cudaStream_t stream);

}  // namespace tc5attn2

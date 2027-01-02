// EF2 uses the original inline denoiser dispatch, including the driver's PDL pack guard,
// stream, device eligibility and served-job error handler. No AF3 launch shims here.
// Part 1 (useF16Qkv, runF16Qkv, useF16Out, runF16Out, project -> f16CtK); Part 2 (ZeroY* kernels) lives in ef2gemm90_b_tu.cu.
#define LF_EF2_BUILD 1
#define LF_EF2_GEMM90_TU 1
#define LF_DENOISEGEMM90_PART 1
#define LF_DG90_SPLIT_ZYOUT 1
#ifndef LF_EF2_ONLY
#define LF_EF2_ONLY 1
#endif
#if LF_EF2_ONLY != 0 && LF_EF2_ONLY != 1
#error "LF_EF2_ONLY must be 0 or 1"
#endif
#define LF_COMMON_KERNEL_DECLS 1
#include "../../af3/src/common.cuh"
#include "../../af3/src/tma_encoder.cuh"
#include "ef2gemm90.cuh"

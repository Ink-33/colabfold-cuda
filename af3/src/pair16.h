// The element type of a pair held in 16 bits (PAIR16, t.p16, TRUNK_PAIR16): the STORAGE of the residual alone. The operands of the
// matrix products read from it keep their own types (bf16, f16, e4m3).
//   LF_PAIR_FP16=1  FP16: 11 significant bits, |x| <= 65,504
//   LF_PAIR_FP16=0  BF16: 8 significant bits, the range of a float (the default)
// Under measurement (build.sh --define=LF_PAIR_FP16=1): without an MSA, bf16's rounding in the first two passes tips OpenBind-0's
// streptavidin into a wrong fold in 34 of 64 exports, FP16's in none (A100). cf-af3 on an Ampere or Ada card only: the
// kernels of the others read bf16 alone, and there such a build runs --f32 and refuses the rest (af3.cu).
#pragma once
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#ifndef LF_PAIR_FP16
#define LF_PAIR_FP16 0
#endif
#if LF_PAIR_FP16
using P16 = __half; using P162 = __half2;
__host__ __device__ __forceinline__ float2 p2f(P162 v) { return __half22float2(v); }
__host__ __device__ __forceinline__ P162 f2p(float a, float b) { return __floats2half2_rn(a, b); }
__host__ __device__ __forceinline__ float p1f(P16 v) { return __half2float(v); }
__host__ __device__ __forceinline__ P16 f1p(float v) { return __float2half(v); }
#else
using P16 = __nv_bfloat16; using P162 = __nv_bfloat162;
__host__ __device__ __forceinline__ float2 p2f(P162 v) { return __bfloat1622float2(v); }
__host__ __device__ __forceinline__ P162 f2p(float a, float b) { return __floats2bfloat162_rn(a, b); }
__host__ __device__ __forceinline__ float p1f(P16 v) { return __bfloat162float(v); }
__host__ __device__ __forceinline__ P16 f1p(float v) { return __float2bfloat16(v); }
#endif

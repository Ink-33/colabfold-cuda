// ESMFold2's work around its trunk blocks, once a pass, on Hopper (pass90_tu.cu): what the unit offers ef2.cu.
#pragma once
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstddef>
#include <cstdint>
namespace pass90 {
struct Weights { const float *scale, *offset; const half *v, *g, *out; };       // the LayerNorm's; the three projections, packed
void pack(const float* value, const float* gate, const float* output, half* v, half* g, half* out, cudaStream_t s);   // [128][128] each
// rows [S][n][128] of m averaged over the pair weights tmW's planes hold and added back: v, sig, out are [S][n][128] of scratch (v to nPad)
void run(__nv_bfloat16* m, const Weights& w, const CUtensorMap& tmW, const CUtensorMap& tmV, half* v, half* sig, half* out,
         int S, int n, int nPad, cudaStream_t s);
inline bool wide(int n) { const int k = (n + 63) / 64; return k > 5 && k <= 10; }      // tmW's boxes: 256 rows, else 128 (msapwa90.cuh)
// The recycle's step over pairs [rows][256], z bf16: z = decay * z + projection(LayerNorm(lm + zInit)); W the projection packed by packProjection
void packProjection(const half* w, half* packed, cudaStream_t s);        // [256 in][256 out]
void recycle(const __nv_bfloat16* lm, const __nv_bfloat16* zInit, const float* scale, const float* offset, const half* W, const float* decay,
             __nv_bfloat16* z, size_t rows, cudaStream_t s);
void recycle(const __nv_bfloat16* lm, const float* zInit, const float* scale, const float* offset, const half* W, const float* decay,
             __nv_bfloat16* z, size_t rows, cudaStream_t s);
// in / (1 - p) as bf16, once a fold; and a pass's dropout of it (n a multiple of 256)
void dropoutScaled(const float* in, __nv_bfloat16* out, size_t n, float p, cudaStream_t s);
void dropout(const __nv_bfloat16* scaled, __nv_bfloat16* out, size_t n, float p, uint64_t seed, uint64_t stream, cudaStream_t s);
}  // namespace pass90

// opmin.cuh - the outer product mean's front end for a 64-channel MSA and 32 + 32 outer channels (AF3, Boltz-2, OpenBind-0,
// RoseTTAFold3 without its projection biases) in one kernel: the MSA's LayerNorm, both projections on the tensor cores, the
// alignment mask and the [row][32] L and R layouts - where there were a LayerNorm into a normalised f16 copy of the MSA, a batched
// GEMM and a mask pass over L and R (merge review R45; the donor's gopm::inK<32, false>, opus-55-opt-h100 c5e708ff).
// 🔴 THE LAYERNORM IS MAIN'S TO THE BIT: a warp a row, lane l holding channels l and l + 32, the same butterfly and E[x^2] - E[x]^2
// with 1e-5 (pairtrack.cuh layerNormK<float, half, 64>) - the donor's two-lanes-a-row sums in another order - so the normalised
// f16 rows are the ones the unfused path rounded; the products f32-accumulated as cuBLAS's, rounded to f16 once with the mask
// (0 or 1, so that the mask before or after the rounding is the same value).
#pragma once
namespace opmin {

constexpr int CM = 64, O = 32, NC = 2 * O, R = 64, LDA = CM * 2 + 16, LDB = NC * 2 + 16;
constexpr size_t SMEM = (size_t)R * LDA + (size_t)CM * LDB;      // 9,216 + 9,216 B

__global__ void __launch_bounds__(128, 6)
inK(const float* __restrict__ msa, const float* __restrict__ lnS, const float* __restrict__ lnO, const half* __restrict__ wl,
    const half* __restrict__ wr, const float* __restrict__ mask, half* __restrict__ L, half* __restrict__ Rr, size_t rows) {
  extern __shared__ __align__(16) unsigned char sm[];
  unsigned char* As = sm; unsigned char* Bs = sm + (size_t)R * LDA;
  const size_t row0 = (size_t)blockIdx.x * R;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, tig = lane & 3;
  // both weights [64][32] side by side as one [64][64] B tile: columns 0..31 left, 32..63 right
  for (int p = threadIdx.x; p < CM * NC / 8; p += 128) {
    const int k = p / (NC / 8), q = p % (NC / 8);
    cpAsync16(Bs + k * LDB + q * 16, (q < O / 8 ? wl : wr) + (size_t)k * O + (q % (O / 8)) * 8, true);
  }
  cpCommit();
  // the LayerNorm as layerNormK's: a warp a row, 16 rows a warp
  const float s0 = __ldg(lnS + lane), s1 = __ldg(lnS + lane + 32), o0 = __ldg(lnO + lane), o1 = __ldg(lnO + lane + 32);
  for (int lr = warp * 16; lr < warp * 16 + 16; ++lr) {
    const size_t r = row0 + lr;
    half* y = reinterpret_cast<half*>(As + lr * LDA);
    if (r >= rows) { y[lane] = __float2half_rn(0.f); y[lane + 32] = __float2half_rn(0.f); continue; }
    const float* x = msa + r * CM;
    float xv[2] = { x[lane], x[lane + 32] }, s = 0, ss = 0;
#pragma unroll
    for (int k = 0; k < 2; ++k) { s += xv[k]; ss += xv[k] * xv[k]; }
#pragma unroll
    for (int o = 16; o; o >>= 1) { s += __shfl_xor_sync(~0u, s, o); ss += __shfl_xor_sync(~0u, ss, o); }
    const float mean = s / CM, inv = rsqrtf(fmaxf(ss / CM - mean * mean, 0.f) + 1e-5f);
    y[lane] = __float2half_rn((xv[0] - mean) * inv * s0 + o0);
    y[lane + 32] = __float2half_rn((xv[1] - mean) * inv * s1 + o1);
  }
  cpWait<0>();
  __syncthreads();
  float acc[NC / 8][4];
#pragma unroll
  for (int nt = 0; nt < NC / 8; ++nt) { acc[nt][0] = 0.f; acc[nt][1] = 0.f; acc[nt][2] = 0.f; acc[nt][3] = 0.f; }
  const int kl = ((lane >> 3) & 1) * 8 + (lane & 7), cl = (lane >> 4) * 8;
#pragma unroll
  for (int ks = 0; ks < CM / 16; ++ks) {
    uint32_t a[4];
    ldsm4(a, As + (warp * 16 + (lane & 15)) * LDA + ks * 32 + (lane >> 4) * 16);
#pragma unroll
    for (int nt = 0; nt < NC / 8; nt += 2) {
      uint32_t vb[4];
      ldsm4t(vb, Bs + (ks * 16 + kl) * LDB + (nt * 8 + cl) * 2);
      mma16816(acc[nt], a, vb[0], vb[1]); mma16816(acc[nt + 1], a, vb[2], vb[3]);
    }
  }
  const size_t ra = row0 + warp * 16 + g, rb = ra + 8;
  const float ma = ra < rows ? __ldg(mask + ra) : 0.f, mb = rb < rows ? __ldg(mask + rb) : 0.f;
#pragma unroll
  for (int nt = 0; nt < NC / 8; ++nt) {
    const int c = nt * 8 + tig * 2, cc = c & (O - 1);
    half* dst = (c < O ? L : Rr) + cc;
    // (rounded to f16 first, as the GEMM wrote it, then masked: scaleRows' order)
    if (ra < rows) {
      const half2 v = __floats2half2_rn(acc[nt][0], acc[nt][1]);
      *reinterpret_cast<half2*>(dst + ra * O) = __floats2half2_rn(__low2float(v) * ma, __high2float(v) * ma);
    }
    if (rb < rows) {
      const half2 v = __floats2half2_rn(acc[nt][2], acc[nt][3]);
      *reinterpret_cast<half2*>(dst + rb * O) = __floats2half2_rn(__low2float(v) * mb, __high2float(v) * mb);
    }
  }
}

inline bool applies(int Cm, int o) { return ccMajor() >= 8 && Cm == CM && o == O; }
inline void run(const float* msa, const float* lnS, const float* lnO, const half* wl, const half* wr, const float* mask,
                half* L, half* Rr, size_t rows) {
  inK<<<(unsigned)((rows + R - 1) / R), 128, SMEM, STREAM>>>(msa, lnS, lnO, wl, wr, mask, L, Rr, rows);
  CK(cudaGetLastError());
}

}  // namespace opmin

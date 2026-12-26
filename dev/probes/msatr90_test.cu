// msatr90_test.cu - af2/src/msatr90.cuh's kernel alone against a reference, on a Hopper card:
//   nvcc -O1 -std=c++17 -gencode arch=compute_90a,code=sm_90a dev/probes/msatr90_test.cu -o /tmp/msatr90_test && /tmp/msatr90_test
// Random weights and rows at AF2's scales. The reference is the exact transition in f64 from the same rounded inputs (xn bf16, W1
// rounded to bf16, W2 f16), and the pass mark is the path this replaces: no further from it than that path's own arithmetic (the
// hidden rows rounded to bf16, the result to bf16), by the largest and the RMS error. (This kernel rounds the hidden rows to f16.)
// Row counts cover one tile, a partial last tile, more tiles than multiprocessors, and the 65k-row MSA of a 1,000-residue multimer.
// Then the time of a call at 65,024 rows, the path it replaces's chunk: its two cuBLASLt GEMMs took ~0.18 ms a chunk on the H100 profile
// (1.41 ms a call over the 508,000 rows of a 1,000-residue multimer, 8 chunks).
#define MSATR90_NO_HOST
#include "../../af2/src/msatr90.cuh"
#include <cudaTypedefs.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <random>
#include <algorithm>

#define CKT(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("CUDA %s at %d: %s\n", #x, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

static PFN_cuTensorMapEncodeTiled_v12000 enc() {
  static PFN_cuTensorMapEncodeTiled_v12000 f = nullptr;
  if (!f) {
    cudaDriverEntryPointQueryResult q;
    CKT(cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", (void**)&f, 12000, cudaEnableDefault, &q));
    if (!f) { printf("no cuTensorMapEncodeTiled\n"); exit(1); }
  }
  return f;
}
static CUtensorMap map3(CUtensorMapDataType t, const void* p, uint64_t d0, uint64_t d1, uint32_t b0, uint32_t b1) {
  CUtensorMap m;
  cuuint64_t dims[3] = { d0, d1, 1 }, str[2] = { d0 * 2, d0 * d1 * 2 };
  cuuint32_t box[3] = { b0, b1, 1 }, es[3] = { 1, 1, 1 };
  CUresult r = enc()(&m, t, 3, const_cast<void*>(p), dims, str, box, es, CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B,
                     CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  if (r != CUDA_SUCCESS) { printf("encode failed %d\n", (int)r); exit(1); }
  return m;
}
static float bf(float x) { return __bfloat162float(__float2bfloat16(x)); }
static float hf(float x) { return __half2float(__float2half(x)); }

int main(int argc, char**) {
  const bool quick = argc > 1;                             // (any argument: the small cases alone, for compute-sanitizer)
  using namespace msatr90;
  int dev; CKT(cudaGetDevice(&dev));
  cudaDeviceProp pr; CKT(cudaGetDeviceProperties(&pr, dev));
  printf("%s, sm_%d%d, %d SMs\n", pr.name, pr.major, pr.minor, pr.multiProcessorCount);
  if (pr.major != 9) { printf("not a Hopper card\n"); return 1; }
  std::mt19937 rng(7);
  std::normal_distribution<float> nd(0.f, 1.f);
  // W1 [C][I] and W2 [I][C] as the checkpoint has them (x W): AF2-like scales (fan-in), biases small
  std::vector<float> W1(C * I), W2(I * C), b1(I), b2(C);
  for (auto& v : W1) v = bf(nd(rng) / 16.f);
  for (auto& v : W2) v = hf(nd(rng) / 32.f);
  for (auto& v : b1) v = 0.1f * nd(rng);
  for (auto& v : b2) v = 0.1f * nd(rng);
#ifdef T_ZERO_B
  for (auto& v : b1) v = 0.f;
  for (auto& v : b2) v = 0.f;
#endif
  std::vector<__nv_bfloat16> w1k(I * C);                   // K-major: [n = I][k = C]
  std::vector<half> w2k(C * I);                            // K-major: [n = C][k = I]
  for (int k = 0; k < C; ++k) for (int n = 0; n < I; ++n) w1k[(size_t)n * C + k] = __float2bfloat16(W1[(size_t)k * I + n]);
  for (int k = 0; k < I; ++k) for (int n = 0; n < C; ++n) w2k[(size_t)n * I + k] = __float2half(W2[(size_t)k * C + n]);
  __nv_bfloat16* dW1; half* dW2; float *db1, *db2;
  CKT(cudaMalloc(&dW1, w1k.size() * 2)); CKT(cudaMalloc(&dW2, w2k.size() * 2));
  CKT(cudaMalloc(&db1, I * 4)); CKT(cudaMalloc(&db2, C * 4));
  CKT(cudaMemcpy(dW1, w1k.data(), w1k.size() * 2, cudaMemcpyHostToDevice));
  CKT(cudaMemcpy(dW2, w2k.data(), w2k.size() * 2, cudaMemcpyHostToDevice));
  CKT(cudaMemcpy(db1, b1.data(), I * 4, cudaMemcpyHostToDevice));
  CKT(cudaMemcpy(db2, b2.data(), C * 4, cudaMemcpyHostToDevice));
  CKT(cudaFuncSetAttribute(msaTrans90K, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
  bool allOk = true;
  for (long long rows : { 128LL, 300LL, 513LL, 128LL * 133 + 77, 65024LL }) {
    if (quick && rows > 1024) continue;
    std::vector<__nv_bfloat16> xn(rows * C), msa(rows * C), out(rows * C);
    for (auto& v : xn) v = __float2bfloat16(nd(rng));
    for (auto& v : msa) v = __float2bfloat16(3.f * nd(rng));
#ifdef T_ZERO_X
    for (auto& v : msa) v = __float2bfloat16(0.f);
#endif
    __nv_bfloat16 *dX, *dM;
    CKT(cudaMalloc(&dX, xn.size() * 2)); CKT(cudaMalloc(&dM, msa.size() * 2));
    CKT(cudaMemcpy(dX, xn.data(), xn.size() * 2, cudaMemcpyHostToDevice));
    CKT(cudaMemcpy(dM, msa.data(), msa.size() * 2, cudaMemcpyHostToDevice));
    Params p;
    p.tm_x = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, dX, C, rows, 64, 128);
    p.tm_w1 = map3(CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, dW1, C, I, 64, 64);
    p.tm_w2 = map3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, dW2, I, C, 64, 256);
    p.msa = dM; p.b1 = db1; p.b2 = db2; p.rows = rows; p.tiles = (int)((rows + BM - 1) / BM);
    const int grid = std::min(p.tiles, pr.multiProcessorCount);
    msaTrans90K<<<grid, NTHR, SMEM>>>(p);
    CKT(cudaGetLastError()); CKT(cudaDeviceSynchronize());
    CKT(cudaMemcpy(out.data(), dM, out.size() * 2, cudaMemcpyDeviceToHost));
    // the reference on every row of the small cases, on 2,000 rows spread over the big ones (the first and last tiles among them)
    std::vector<long long> check;
    if (rows <= 1024) for (long long r = 0; r < rows; ++r) check.push_back(r);
    else { for (int i = 0; i < 2000; ++i) check.push_back((long long)((double)i / 1999 * (rows - 1))); for (int i = 0; i < 128; ++i) { check.push_back(i); check.push_back(rows - 1 - i); } }
    // against the exact transition (f64, the hidden rows not rounded): this kernel, and the path it replaces as an f64 emulation
    // (the hidden rows rounded to bf16 - cuBLASLt's ReLU-bias output - and the sum rounded once to bf16). The kernel passes when
    // it is no further from exact than that path, by its largest and its RMS error
    double maxK = 0, maxC = 0, sqK = 0, sqC = 0; long long nEl = 0; double worst = 0; long long wr = 0; int wc = 0; double wx = 0, ws = 0, wg = 0;
    std::vector<double> h(I), hb(I);
    for (long long r : check) {
      for (int n = 0; n < I; ++n) {
        double s = b1[n];
        for (int k = 0; k < C; ++k) s += (double)__bfloat162float(xn[r * C + k]) * W1[(size_t)k * I + n];
        h[n] = std::max(s, 0.0); hb[n] = bf((float)h[n]);
      }
      for (int n = 0; n < C; ++n) {
        double s = b2[n], sb = b2[n];
        for (int k = 0; k < I; ++k) { s += h[k] * W2[(size_t)k * C + n]; sb += hb[k] * W2[(size_t)k * C + n]; }
        const double x = __bfloat162float(msa[r * C + n]);
        const double want = x + s, cur = bf((float)(x + sb)), got = __bfloat162float(out[r * C + n]);
        const double ek = std::fabs(got - want), ec = std::fabs(cur - want);
        maxK = std::max(maxK, ek); maxC = std::max(maxC, ec); sqK += ek * ek; sqC += ec * ec; ++nEl;
        if (ek > worst) { worst = ek; wr = r; wc = n; wx = x; ws = s; wg = got; }
      }
    }
    const double rmsK = std::sqrt(sqK / nEl), rmsC = std::sqrt(sqC / nEl);
    const bool ok = maxK <= maxC && rmsK <= rmsC;
    printf("rows %6lld: %zu rows checked; to exact: this kernel max %.3g rms %.3g, the cuBLAS path's arithmetic max %.3g rms %.3g  %s\n", rows,
           check.size(), maxK, rmsK, maxC, rmsC, ok ? "ok" : "FAIL");
    if (getenv("MT90_DETAIL")) printf("  worst: row %lld col %d: x %.5f update %.5f got %.5f\n", wr, wc, wx, ws, wg);
    allOk = allOk && ok;
    if (rows == 65024) {                                   // the time of a call, L2 not flushed between (as in the trunk's graph)
      cudaEvent_t a, b; CKT(cudaEventCreate(&a)); CKT(cudaEventCreate(&b));
      for (int i = 0; i < 20; ++i) msaTrans90K<<<grid, NTHR, SMEM>>>(p);
      CKT(cudaEventRecord(a));
      const int n = 200;
      for (int i = 0; i < n; ++i) msaTrans90K<<<grid, NTHR, SMEM>>>(p);
      CKT(cudaEventRecord(b)); CKT(cudaEventSynchronize(b));
      float ms; CKT(cudaEventElapsedTime(&ms, a, b));
      const double t = ms / n, fl = 4.0 * rows * C * I;
      printf("65,024 rows: %.3f ms a call, %.0f TFLOP/s (the two cuBLASLt GEMMs on a chunk this size: ~0.18 ms)\n", t, fl / t / 1e9);
    }
    CKT(cudaFree(dX)); CKT(cudaFree(dM));
  }
  printf(allOk ? "PASS\n" : "FAIL\n");
  return allOk ? 0 : 1;
}

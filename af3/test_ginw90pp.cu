// ginw90pp.cuh's writer against ginw90F16K256's: the same bytes at every width, rows and columns, and their times interleaved.
//   nvcc -std=c++17 -arch=sm_90a -O2 --default-stream per-thread af3/test_ginw90pp.cu -o test-ginw90pp -ldl ; ./test-ginw90pp [n ...]
#include <vector>
#include "src/ginw90_tu.cu"

int main(int argc, char** argv) {
  int dev, sms, bad = 0; cudaGetDevice(&dev); cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
  std::vector<int> ns; for (int i = 1; i < argc; ++i) ns.push_back(atoi(argv[i])); if (ns.empty()) ns = {203, 400, 1000};
  auto die = [](cudaError_t e, int l) { if (e) { printf("CUDA %s line %d\n", cudaGetErrorString(e), l); exit(1); } };
#define T(x) die((x), __LINE__)
  for (int n : ns) for (int C : {320, 384, 448, 512}) {
    using namespace ginw90; using B = __nv_bfloat16;
    const size_t rows = (size_t)n * n, whi = rows - (size_t)3 * n; const int NQ = 4 * C, heads = C / 32, stride = (n + 7) & ~7;      // (the last rows the bias's alone)
    uint64_t s = 11; auto rnd = [&] { s = s * 6364136223846793005ull + 1442695040888963407ull; return (s >> 40) / 16777216.f - 0.5f; };
    std::vector<B> hx(rows * C); for (auto& v : hx) v = __float2bfloat16(3.f * rnd());
    std::vector<half> hw((size_t)(NQ + 16) * C); for (auto& v : hw) v = __float2half(0.15f * rnd());
    std::vector<float> f(3 * C); for (int i = 0; i < C; ++i) { f[i] = 1.f + 0.3f * rnd(); f[C + i] = 0.2f * rnd(); f[2 * C + i] = rnd(); }
    B* x; half *w, *o[2], *b[2]; float* d;
    T(cudaMalloc(&x, rows * C * 2)); T(cudaMalloc(&w, hw.size() * 2)); T(cudaMalloc(&d, f.size() * 4));
    const size_t nb = (size_t)heads * n * stride;
    for (int i = 0; i < 2; ++i) { T(cudaMalloc(&o[i], rows * NQ * 2)); T(cudaMalloc(&b[i], nb * 2)); }
    T(cudaMemcpy(x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice)); T(cudaMemcpy(w, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice)); T(cudaMemcpy(d, f.data(), f.size() * 4, cudaMemcpyHostToDevice));
    for (int tr = 0; tr < 2; ++tr) {
      for (int i = 0; i < 2; ++i) { T(cudaMemset(o[i], 0x5a, rows * NQ * 2)); T(cudaMemset(b[i], 0x5a, nb * 2)); }
      std::vector<float> ms[2]; cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
      for (int r = 0; r < 12; ++r) for (int arm = 0; arm < 2; ++arm) {
        Params p{};
        auto mw = [&](uint32_t c) { return lf_tu::makeMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, w, {(uint64_t)C, (uint64_t)NQ, 1}, {(uint64_t)C * 2, (uint64_t)NQ * C * 2}, {64, c, 1}, CU_TENSOR_MAP_SWIZZLE_128B); };
        p.tm_w = mw(arm ? 128 : 256);
        p.tm_o8 = lf_tu::makeMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, w + (size_t)NQ * C, {(uint64_t)C, 16, 1}, {(uint64_t)C * 2, (uint64_t)16 * C * 2}, {64, 16, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
        p.tm_o = lf_tu::makeMap3(CU_TENSOR_MAP_DATA_TYPE_FLOAT16, o[arm], {(uint64_t)NQ, whi, 1}, {(uint64_t)NQ * 2, whi * NQ * 2}, {64, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B);
        p.pair = x; p.gamma = d; p.beta = d + C; p.qb = d + 2 * C; p.bias = b[arm]; p.q0 = 0; p.rows = rows; p.wRows = whi; p.n = n; p.heads = heads; p.stride = stride;
        p.tiles = (int)((rows + BM - 1) / BM); p.tr = tr; p.swap = tr; p.vs = tr ? 0.25f : 1.f;
        const unsigned grid = (unsigned)std::min(p.tiles, sms);
        T(cudaEventRecord(e0, cudaStreamPerThread));
        if (arm) launchF16TurnTU(C, grid, p, cudaStreamPerThread); else launchF16_256TU(C, grid, false, p, cudaStreamPerThread);
        T(cudaEventRecord(e1, cudaStreamPerThread)); T(cudaEventSynchronize(e1)); float t; T(cudaEventElapsedTime(&t, e0, e1)); ms[arm].push_back(t);
      }
      std::vector<uint16_t> h[2]; size_t diff = 0;
      for (auto pr : {0, 1}) {
        const size_t m = pr ? nb : rows * NQ; for (int i = 0; i < 2; ++i) { h[i].resize(m); T(cudaMemcpy(h[i].data(), pr ? b[i] : o[i], m * 2, cudaMemcpyDeviceToHost)); }
        for (size_t i = 0; i < m; ++i) diff += h[0][i] != h[1][i];
      }
      for (auto& v : ms) std::sort(v.begin(), v.end());
      const double a = ms[0][6], c = ms[1][6], fl = 2. * rows * C * (NQ + 16);
      printf("ginw C %d n %d %s: together %.3f ms (%.0f TFLOP/s), in turns %.3f (%.0f) %+.1f%%; values that differ %zu\n", C, n, tr ? "columns" : "rows", a, fl / a / 1e9, c, fl / c / 1e9, 100 * (c / a - 1), diff);
      bad |= diff != 0;
    }
    cudaFree(x); cudaFree(w); cudaFree(d); for (int i = 0; i < 2; ++i) { cudaFree(o[i]); cudaFree(b[i]); }
  }
  puts(bad ? "FAIL" : "PASS"); return bad;
}

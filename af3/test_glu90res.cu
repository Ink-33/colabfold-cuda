// glu90res.cuh's widening against glu90KOpt's and glu90Fp8CoopK's: the same bytes at every width, and their times interleaved.
//   nvcc -std=c++17 -arch=sm_90a -O2 --default-stream per-thread af3/test_glu90res.cu -o test-glu90res -ldl
//   ./test-glu90res [rows=1000000] [reps=10]
#include <vector>
#include <string>
#include <map>
#include "src/glu90_tu.cu"

int main(int argc, char** argv) {
  const size_t rows = argc > 1 ? atol(argv[1]) : 1000000; const int reps = argc > 2 ? atoi(argv[2]) : 10;
  int dev, sms; CK(cudaGetDevice(&dev)); CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
  int bad = 0;
  for (int form = 0; form < 3; ++form) for (int C : {192, 256, 320, 384, 448, 512}) {
    const int I = 4 * C; const bool f16 = form == glu90::RES16, o8 = form == glu90::RES8OUT8;
    uint64_t s = 11;
    auto rnd = [&] { s = s * 6364136223846793005ull + 1442695040888963407ull; return (s >> 40) / 16777216.f - 0.5f; };
    const uint64_t e = f16 ? 2 : 1, eo = o8 ? 1 : 2;
    std::vector<uint8_t> hx(rows * C * e), hw((size_t)2 * I * C * e);
    std::vector<float> st(2 * rows), cs(2 * I), bi(2 * I);
    auto fill = [&](std::vector<uint8_t>& v, float a) {
      for (size_t i = 0; i < v.size() / e; ++i) {
        if (f16) ((__nv_bfloat16*)v.data())[i] = __float2bfloat16(a * rnd());
        else { s = s * 6364136223846793005ull + 1442695040888963407ull; const uint8_t r = s >> 40; v[i] = (r & 0x80) | ((r & 0x7f) % 0x58); }   // (e4m3 up to 16, no NaN)
      }
    };
    fill(hx, 3.f); fill(hw, 0.15f);
    for (size_t r = 0; r < rows; ++r) { st[2 * r] = 0.1f * rnd(); st[2 * r + 1] = 1.f + 0.5f * rnd(); }
    for (auto& v : cs) v = rnd(); for (auto& v : bi) v = 0.3f * rnd();
    uint8_t *x, *w, *o[2]; float *ds, *dc, *db;
    const size_t used = rows * I * eo, on = used + 256 * I * eo;
    CK(cudaMalloc(&x, hx.size())); CK(cudaMalloc(&w, hw.size())); CK(cudaMalloc(&o[0], on)); CK(cudaMalloc(&o[1], on));
    CK(cudaMalloc(&ds, rows * 8)); CK(cudaMalloc(&dc, 8 * I)); CK(cudaMalloc(&db, 8 * I));
    CK(cudaMemcpy(x, hx.data(), hx.size(), cudaMemcpyHostToDevice)); CK(cudaMemcpy(w, hw.data(), hw.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(ds, st.data(), rows * 8, cudaMemcpyHostToDevice)); CK(cudaMemcpy(dc, cs.data(), 8 * I, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(db, bi.data(), 8 * I, cudaMemcpyHostToDevice));
    for (auto* q : o) CK(cudaMemset(q, 0x5a, on));
    const auto ty = f16 ? CU_TENSOR_MAP_DATA_TYPE_BFLOAT16 : CU_TENSOR_MAP_DATA_TYPE_UINT8;
    const auto to = o8 ? CU_TENSOR_MAP_DATA_TYPE_UINT8 : CU_TENSOR_MAP_DATA_TYPE_BFLOAT16;
    const uint32_t kb = f16 ? 64 : 128;
    auto mx = [&](uint32_t b) { return tc5a::map3(ty, x, {(uint64_t)C, rows, 1}, {C * e, rows * C * e}, {kb, b, 1}, CU_TENSOR_MAP_SWIZZLE_128B); };
    auto mw = [&](uint32_t b) { return tc5a::map3(ty, w, {(uint64_t)C, (uint64_t)2 * I, 1}, {C * e, (uint64_t)2 * I * C * e}, {kb, b, 1}, CU_TENSOR_MAP_SWIZZLE_128B); };
    auto mo = [&](int arm) { return tc5a::map3(to, o[arm], {(uint64_t)I, rows, 1}, {I * eo, rows * I * eo}, {o8 ? 128u : 64u, 64, 1}, CU_TENSOR_MAP_SWIZZLE_128B); };
    const float inv1 = 1.f / 64.f, hsc = 0.25f;
    auto run = [&](int arm) {
      using namespace glu90;
      if (arm) {
        ParamsR p{};
        p.tm_x = mx(f16 && C > 320 ? 128 : 64); p.tm_w = mw(64); p.tm_o = mo(1); p.stats = (const float2*)ds; p.colsum = dc; p.bias = db;
        p.inv1 = inv1; p.hsc = hsc; p.rows = (long long)rows; p.I = I;
        return tu_launchRes(form, C, p, sms, cudaStreamPerThread);
      }
      const int tn = 2 * I / BN, tm = (int)((rows + 63) / 64);
      if (f16) {
        Params p{}; p.tm_x = mx(64); p.tm_w = mw(256); p.tm_o = mo(0); p.stats = (const float2*)ds; p.colsum = dc; p.bias = db; p.out = (__nv_bfloat16*)o[0];
        p.rows = (long long)rows; p.I = I; p.kc = C / 64; p.tiles_n = tn; p.tiles_m = tm; p.num_tiles = tn * tm;
        glu90::tu_launchBf16(1, p, sms, cudaStreamPerThread);
      } else {
        Params8 p{}; p.tm_x = mx(64); p.tm_w = mw(256); p.tm_o = mo(0); p.inv1 = inv1; p.hsc = hsc;
        p.rows = (long long)rows; p.I = I; p.kc = (C + 127) / 128; p.tiles_n = tn; p.tiles_m = tm; p.num_tiles = tn * tm;
        glu90::tu_launchFp8Up(o8, p, rows, sms, cudaStreamPerThread);
      }
      return true;
    };
    std::vector<double> ms[2]; bool taken = true;
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    for (int r = 0; r < reps; ++r) for (int arm = 0; arm < 2; ++arm) {
      CK(cudaEventRecord(e0, cudaStreamPerThread)); taken &= run(arm);
      CK(cudaEventRecord(e1, cudaStreamPerThread)); CK(cudaEventSynchronize(e1));
      float t; CK(cudaEventElapsedTime(&t, e0, e1)); ms[arm].push_back(t);
    }
    std::vector<uint8_t> h0(on), h1(on);
    CK(cudaMemcpy(h0.data(), o[0], on, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(h1.data(), o[1], on, cudaMemcpyDeviceToHost));
    size_t diff = 0, guard = 0;
    for (size_t i = 0; i < used; ++i) diff += h0[i] != h1[i];
    for (size_t i = used; i < on; ++i) guard += h1[i] != 0x5a;
    for (auto& v : ms) std::sort(v.begin(), v.end());
    const double a = ms[0][reps / 2], b = ms[1][reps / 2], fl = 4. * rows * C * I;
    printf("%s C %d rows %zu on %d SMs: streamed %.3f ms (%.0f TFLOP/s), held %.3f ms (%.0f); bytes that differ %zu, guard %zu%s\n",
           f16 ? "bf16" : o8 ? "e4m3 out8" : "e4m3", C, rows, sms, a, fl / a / 1e9, b, fl / b / 1e9, diff, guard, taken ? "" : " NOT TAKEN");
    bad |= diff || guard || !taken;
    CK(cudaFree(x)); CK(cudaFree(w)); CK(cudaFree(o[0])); CK(cudaFree(o[1])); CK(cudaFree(ds)); CK(cudaFree(dc)); CK(cudaFree(db));
  }
  puts(bad ? "FAIL" : "PASS");
  return bad;
}

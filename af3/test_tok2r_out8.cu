// flashGrid2R<48>'s e4m3 output against RNE SATFINITE e4m3(2 x its f16 output) on the same inputs: every live byte,
// canaries past the end, samples that differ, and flashGridHalfOut8's dispatch.
//   nvcc -std=c++17 -arch=sm_120 -O2 --default-stream per-thread af3/test_tok2r_out8.cu -o test-tok2r-out8 -lcublas -lcublasLt -ldl
#include "src/common.cuh"
#include "src/flash.cuh"
static uint8_t e8(float x) { return __nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3); }
int main() {
  constexpr int D = 48, heads = 16, W = heads * D; constexpr size_t PAD = 128 * W; constexpr uint8_t CAN = 0xA5;
  const float scale = 1.f / sqrtf(48.f);     // (STREAM stays the per-thread default: the uploads and the canaries are ordered before the kernels)
  int bad = flashGrid2ROut8For(639, 5) || flashGrid2ROut8For(1279, 1);     // (below the crossovers: flashGridHalf's)
  if (bad) printf("dispatch below the crossover  FAIL\n");
  const int cs[][2] = {{640, 5}, {1000, 5}, {1279, 5}, {1280, 5}, {1281, 5}, {1281, 2}, {1281, 1}, {1400, 5}};
  for (auto& c : cs) {
    const int n = c[0], stride = (n + 7) / 8 * 8; const size_t rows = c[1], out = rows * n * W;
    const size_t nq = out * 4 + 128 * 4 * W, nb = (size_t)heads * n * stride;
    std::vector<half> hq(nq), hb(nb); std::vector<float> hqb(W); uint64_t s = 7 + n + rows;
    auto rnd = [&] { s = s * 6364136223846793005ull + 1442695040888963407ull; return (s >> 40) / 16777216.f - 0.5f; };
    for (size_t i = 0; i < nq; ++i) {      // (v over 2^-10..2^9 by dimension: zeros, subnormals and saturated bytes too)
      const int k = i % (4 * W); hq[i] = __float2half(k / W == 2 ? ldexpf(rnd(), k % 20 - 10) : 6.f * rnd());
    }
    for (auto& v : hqb) v = 0.5f * rnd();
    for (size_t i = 0; i < nb; ++i) hb[i] = __float2half((int)(i % stride) < n ? 8.f * rnd() : 0.f);
    half *q, *b, *oh; float* qb; uint8_t *o8, *od;
    CK(cudaMalloc(&q, nq * 2)); CK(cudaMalloc(&b, nb * 2)); CK(cudaMalloc(&qb, W * 4));
    CK(cudaMalloc(&oh, out * 2)); CK(cudaMalloc(&o8, out + PAD)); CK(cudaMalloc(&od, out + PAD));
    CK(cudaMemcpy(q, hq.data(), nq * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(b, hb.data(), nb * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(qb, hqb.data(), W * 4, cudaMemcpyHostToDevice)); CK(cudaMemset(o8, CAN, out + PAD)); CK(cudaMemset(od, CAN, out + PAD));
    flashGrid2RRun<48, 4, 48, 2, 1, false, false, half, true>(q, b, stride, oh, n, heads, rows, scale, qb);
    flashGrid2RRun<48, 4, 48, 2, 1, false, false, uint8_t, true>(q, b, stride, o8, n, heads, rows, scale, qb);
    const bool disp = flashGrid2ROut8For(n, rows); if (disp) flashGridHalfOut8(q, b, stride, od, n, heads, rows, scale, qb);
    CK(cudaStreamSynchronize(STREAM));
    std::vector<half> h(out); std::vector<uint8_t> a(out + PAD), d(out + PAD);
    CK(cudaMemcpy(h.data(), oh, out * 2, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(a.data(), o8, out + PAD, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(d.data(), od, out + PAD, cudaMemcpyDeviceToHost));
    size_t miss = 0, ctl = 0, sat = 0, nonfin = 0, can = 0, dm = 0, same = 0; bool seen[256] = {};
    for (size_t i = 0; i < out; ++i) {
      const float x = __half2float(h[i]); nonfin += !std::isfinite(x);
      miss += a[i] != e8(2.f * x); ctl += a[i] != e8(x); sat += (a[i] & 127) == 126; seen[a[i]] = true; dm += disp && d[i] != a[i];
      if (i >= (size_t)n * W) same += a[i] == a[i - (size_t)n * W];
    }
    for (size_t i = out; i < out + PAD; ++i) can += a[i] != CAN || (disp && d[i] != CAN);
    const int kinds = (int)std::count(seen, seen + 256, true);
    const bool ok = !miss && !nonfin && !can && !dm && disp && ctl > out / 2 && kinds > 200 && same < out / 2; bad += !ok;
    printf("n %4d rows %zu: %zu bytes, mismatched %zu, past the end %zu, non-finite %zu, dispatch %s (%zu differ); %d byte values, %zu saturated, "
           "equal to the sample before %.1f%%; control (no x2) mismatched %.1f%%  %s\n", n, rows, out, miss, can, nonfin, disp ? "2R" : "NOT 2R", dm,
           kinds, sat, 100.0 * same / out, 100.0 * ctl / out, ok ? "ok" : "FAIL");
    cudaFree(q); cudaFree(b); cudaFree(qb); cudaFree(oh); cudaFree(o8); cudaFree(od);
  }
  return bad != 0;
}

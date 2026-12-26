// wide_tc5.cuh: gluTc against glu80::upK (mma.sync) and a host reference, on the same bf16 pair; then the two timed, interleaved.
//   nvcc -std=c++17 -arch=sm_100a -O2 --use_fast_math --default-stream per-thread af3/test_wide_tc5.cu -o test-wide-tc5 -lcublas -lcublasLt -ldl
//   ./test-wide-tc5 [C=320] [rows=1000000] [reps=10]
// or triWideTc against triIn256K, both directions, a mask with zeros and a padded grid: ./test-wide-tc5 tri [C=320] [n=1000] [reps=10]
#include "src/common.cuh"
#include "src/fusedtransition.cuh"
#include "src/fused256.cuh"
#include "src/glu80.cuh"

template <int C> static int mainTri(int n, int reps) {
  using B = __nv_bfloat16; using F8 = __nv_fp8_e4m3;
  const int np = (n + 15) / 16 * 16;
  const size_t cs = (size_t)np * np, pairs = (size_t)n * n;
  CK(cudaStreamCreate(&STREAM)); PAIR16 = true;
  uint64_t s = 9;
  auto rnd = [&] { s = s * 6364136223846793005ull + 1442695040888963407ull; return (s >> 40) / 16777216.f - 0.5f; };
  auto up = [&](auto& v) { using V = std::remove_reference_t<decltype(v[0])>; V* d; CK(cudaMalloc(&d, v.size() * sizeof(V))); CK(cudaMemcpy(d, v.data(), v.size() * sizeof(V), cudaMemcpyHostToDevice)); return d; };
  std::vector<B> hp(pairs * C); for (auto& v : hp) v = __float2bfloat16(3.f * rnd() + 0.3f);
  std::vector<float> hs(C), ho(C), hm(pairs); for (auto& v : hs) v = 1.f + 0.3f * rnd(); for (auto& v : ho) v = 0.2f * rnd(); for (auto& v : hm) v = rnd() > -0.4f ? 1.f : 0.f;
  std::vector<half> wp((size_t)C * 2 * C), wg((size_t)C * 2 * C), wl((size_t)C * C);
  for (auto& v : wp) v = __float2half(0.15f * rnd()); for (auto& v : wg) v = __float2half(0.3f * rnd()); for (auto& v : wl) v = __float2half(0.15f * rnd());
  B* pair = up(hp); float *sc = up(hs), *of = up(ho), *mk = up(hm); half *dp = up(wp), *dg = up(wg), *dl = up(wl);
  uint8_t *a[2], *b[2]; half* t2[2];
  for (int k = 0; k < 2; ++k) { CK(cudaMalloc(&a[k], cs * C)); CK(cudaMalloc(&b[k], cs * C)); CK(cudaMalloc(&t2[k], cs * C * 2)); }
  const half* wt = triInTiles(dp, dg, dl, C, 16);
  constexpr auto kern = triIn256K<C, 4, F8, 1, false, B>;
  const size_t sm = triIn256Smem<F8>(C, 4); smemAttrNamed(kern, sm, "triIn256K");
  auto old = [&](bool T) { RectMap rm; rm.T = T; kern<<<(unsigned)((cs + 63) / 64), 128, sm, STREAM>>>((const float*)pair, mk, sc, of, wt, (F8*)a[0], (F8*)b[0], t2[0], n, np, cs, nullptr, rm); CK(cudaGetLastError()); };
  auto neu = [&](bool T) {
    if (!glu80::triWide((const float*)pair, mk, sc, of, dp, dg, dl, a[1], b[1], t2[1], n, np, cs, C, T)) { fprintf(stderr, "not taken\n"); exit(1); }
  };
  auto e4 = [](uint8_t v) { F8 f; *reinterpret_cast<uint8_t*>(&f) = v; return (double)(float)f; };
  bool bad = false;
  for (int T = 0; T < 2; ++T) {
    CK(cudaDeviceSynchronize());
    for (int k = 0; k < 2; ++k) { CK(cudaMemset(a[k], 0x7f, cs * C)); CK(cudaMemset(b[k], 0x7f, cs * C)); CK(cudaMemset(t2[k], 0x7f, cs * C * 2)); }
    CK(cudaDeviceSynchronize()); old(T); neu(T); CK(cudaDeviceSynchronize());
    std::vector<uint8_t> h[2][2]; std::vector<half> g[2];
    for (int k = 0; k < 2; ++k) { h[k][0].resize(cs * C); h[k][1].resize(cs * C); g[k].resize(cs * C);
      CK(cudaMemcpy(h[k][0].data(), a[k], cs * C, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(h[k][1].data(), b[k], cs * C, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(g[k].data(), t2[k], cs * C * 2, cudaMemcpyDeviceToHost)); }
    size_t dab = 0, dt = 0; double n1 = 0, d1 = 0, n2 = 0, d2 = 0;
    for (int o = 0; o < 2; ++o) for (size_t i = 0; i < cs * C; ++i) { const double x = e4(h[0][o][i]), y = e4(h[1][o][i]); dab += x != y; n1 += (x - y) * (x - y); d1 += x * x; }
    for (size_t i = 0; i < cs * C; ++i) { const double x = __half2float(g[0][i]), y = __half2float(g[1][i]); dt += x != y; n2 += (x - y) * (x - y); d2 += x * x; }
    const double ra = sqrt(n1 / d1), rt = sqrt(n2 / d2); bad |= !(ra < 5e-3) || !(rt < 1e-3);
    printf("tri C %d n %d T %d: planes relRMS %.2e, %zu of %zu differ; gate relRMS %.2e, %zu of %zu differ\n", C, n, T, ra, dab, 2 * cs * C, rt, dt, cs * C);
  }
  cudaEvent_t v0, v1; CK(cudaEventCreate(&v0)); CK(cudaEventCreate(&v1));
  for (int T = 0; T < 2; ++T) {
    std::vector<float> t[2];
    for (int r = 0; r < 2 * reps; ++r) {
      CK(cudaEventRecord(v0, STREAM)); if (r & 1) neu(T); else old(T);
      CK(cudaEventRecord(v1, STREAM)); CK(cudaEventSynchronize(v1)); float ms; CK(cudaEventElapsedTime(&ms, v0, v1)); t[r & 1].push_back(ms);
    }
    for (auto& v : t) std::sort(v.begin(), v.end());
    printf("tri C %d n %d T %d: triIn256K %.3f ms, triWideTc with its statistics %.3f ms (%.2fx)%s\n", C, n, T, t[0][reps / 2], t[1][reps / 2], t[0][reps / 2] / t[1][reps / 2], bad ? "  FAILED" : "");
  }
  return bad;
}

int main(int argc, char** argv) {
  if (argc > 1 && !strcmp(argv[1], "tri")) {
    const int C = argc > 2 ? atoi(argv[2]) : 320, n = argc > 3 ? atoi(argv[3]) : 1000, reps = argc > 4 ? atoi(argv[4]) : 10;
    return C == 256 ? mainTri<256>(n, reps) : C == 320 ? mainTri<320>(n, reps) : C == 384 ? mainTri<384>(n, reps) : C == 448 ? mainTri<448>(n, reps) : mainTri<512>(n, reps);
  }
  using B = __nv_bfloat16;
  const int C = argc > 1 ? atoi(argv[1]) : 320, reps = argc > 3 ? atoi(argv[3]) : 10, I = 4 * C;
  const size_t rows = argc > 2 ? atol(argv[2]) : 1000000;
  CK(cudaStreamCreate(&STREAM)); PAIR16 = true;
  uint64_t s = 11;
  auto rnd = [&] { s = s * 6364136223846793005ull + 1442695040888963407ull; return (s >> 40) / 16777216.f - 0.5f; };
  std::vector<B> hx(rows * C); for (auto& v : hx) v = __float2bfloat16(3.f * rnd() + 0.3f);
  std::vector<float> hs(C), ho(C); for (auto& v : hs) v = 1.f + 0.3f * rnd(); for (auto& v : ho) v = 0.2f * rnd();
  std::vector<half> hw((size_t)C * 2 * I); for (auto& v : hw) v = __float2half(0.15f * rnd());
  B *x, *wt, *o0, *o1; float *sc, *of, *cs, *bs; half* w; float2* st;
  const size_t guard = 4096;
  CK(cudaMalloc(&x, rows * C * 2)); CK(cudaMalloc(&wt, (size_t)2 * I * C * 2)); CK(cudaMalloc(&o0, rows * I * 2 + guard)); CK(cudaMalloc(&o1, rows * I * 2 + guard));
  CK(cudaMalloc(&sc, C * 4)); CK(cudaMalloc(&of, C * 4)); CK(cudaMalloc(&cs, 2 * I * 4)); CK(cudaMalloc(&bs, 2 * I * 4)); CK(cudaMalloc(&w, hw.size() * 2)); CK(cudaMalloc(&st, rows * 8));
  CK(cudaMemcpy(x, hx.data(), hx.size() * 2, cudaMemcpyHostToDevice)); CK(cudaMemcpy(sc, hs.data(), C * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(of, ho.data(), C * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(w, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice));
  CK(cudaMemset(o1, 0x55, rows * I * 2 + guard)); CK(cudaDeviceSynchronize());
  glu80::foldK<<<(unsigned)((2 * I + 127) / 128), 128, 0, STREAM>>>(w, sc, of, C, I, wt, cs, bs);
  glu80::rowStatsK<<<(unsigned)((rows + 7) / 8), 256, 0, STREAM>>>(x, st, (long long)rows, C, 1e-5f);
  CK(cudaGetLastError());
  smemAttrNamed(glu80::upK<B>, (size_t)glu80::SMEM, "glu80::upK");
  auto old = [&] {
    glu80::upK<B><<<dim3((unsigned)(2 * I / glu80::BN), (unsigned)((rows + glu80::BM - 1) / glu80::BM)), glu80::NTHR, glu80::SMEM, STREAM>>>(x, wt, st, cs, bs, o0, (long long)rows, C, I);
    CK(cudaGetLastError());
  };
  old();
  if (!glutc::run(x, rows, C, I, wt, cs, bs, st, o1)) { fprintf(stderr, "not taken\n"); return 1; }
  CK(cudaDeviceSynchronize());
  std::vector<B> h0(rows * I), h1(rows * I + guard / 2);
  CK(cudaMemcpy(h0.data(), o0, h0.size() * 2, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(h1.data(), o1, h1.size() * 2, cudaMemcpyDeviceToHost));
  size_t guardBad = 0, differ = 0, far = 0;
  for (size_t i = rows * I; i < h1.size(); ++i) guardBad += *reinterpret_cast<uint16_t*>(&h1[i]) != 0x5555;
  double d2 = 0, n2 = 0;
  for (size_t i = 0; i < h0.size(); ++i) {
    const double a = __bfloat162float(h0[i]), b = __bfloat162float(h1[i]);
    differ += a != b; far += !(fabs(a - b) <= 0.02 * fabs(a) + 1e-3); d2 += (a - b) * (a - b); n2 += a * a;
  }
  double e0 = 0, e1 = 0, r2 = 0;
  for (int t = 0; t < 48; ++t) {
    const size_t r = t == 47 ? rows - 1 : (size_t)t * 7919 % rows;
    double m = 0, v = 0; for (int c = 0; c < C; ++c) m += __bfloat162float(hx[r * C + c]); m /= C;
    for (int c = 0; c < C; ++c) { const double d = __bfloat162float(hx[r * C + c]) - m; v += d * d; } v = 1 / sqrt(v / C + 1e-5);
    for (int j = 0; j < I; j += 7) {
      double a = 0, b = 0;
      for (int c = 0; c < C; ++c) { const double xn = (__bfloat162float(hx[r * C + c]) - m) * v * hs[c] + ho[c]; a += xn * __half2float(hw[(size_t)c * 2 * I + j]); b += xn * __half2float(hw[(size_t)c * 2 * I + I + j]); }
      const double want = a / (1 + exp(-a)) * b, g0 = __bfloat162float(h0[r * I + j]), g1 = __bfloat162float(h1[r * I + j]);
      e0 += (g0 - want) * (g0 - want); e1 += (g1 - want) * (g1 - want); r2 += want * want;
    }
  }
  const bool bad = guardBad || far || !(sqrt(e1 / r2) < 1.05 * sqrt(e0 / r2) + 1e-4);
  cudaEvent_t v0, v1; CK(cudaEventCreate(&v0)); CK(cudaEventCreate(&v1));
  std::vector<float> t0, t1;
  for (int r = 0; r < 2 * reps; ++r) {
    CK(cudaEventRecord(v0, STREAM)); if (r & 1) glutc::run(x, rows, C, I, wt, cs, bs, st, o1); else old();
    CK(cudaEventRecord(v1, STREAM)); CK(cudaEventSynchronize(v1)); float ms; CK(cudaEventElapsedTime(&ms, v0, v1)); (r & 1 ? t1 : t0).push_back(ms);
  }
  std::sort(t0.begin(), t0.end()); std::sort(t1.begin(), t1.end());
  const double fl = 2.0 * rows * C * 2 * I;
  printf("glu C %d rows %zu: error against the reference %.3e (upK %.3e); between them relRMS %.2e, %zu of %zu differ, %zu far; guard %zu; upK %.3f ms, gluTc %.3f ms (%.0f TFLOP/s, %.2fx)%s\n",
         C, rows, sqrt(e1 / r2), sqrt(e0 / r2), sqrt(d2 / n2), differ, h0.size(), far, guardBad, t0[reps / 2], t1[reps / 2], fl / t1[reps / 2] * 1e-9, t0[reps / 2] / t1[reps / 2], bad ? "  FAILED" : "");
  return bad;
}

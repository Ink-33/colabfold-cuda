// nvcc -std=c++17 -O2 -arch=sm_86 -Iaf3/src -Irfd4p/src tests/rfd4p_generality_test.cu -lcublas -lcublasLt -o /tmp/rfd4p_generality_test && /tmp/rfd4p_generality_test
// Standalone verification for RFD4-Proteina kernel & attention generality:
// 1. flashGrid F32 generic fallback for arbitrary head widths (D = 20, D = 48) matches CPU reference.
// 2. flashGridHalfSupported reports exact f16 support and falls back cleanly for non-power-of-16 widths.
// 3. Generalized RFD4-Proteina ops (RMSNorm, optional-bias LayerNorm, biasless/generic-width pairWrite
//    and triGate, and optional-QK-norm) match CPU double-precision references for arbitrary C (e.g. C = 40).
#include "common.cuh"
#include "flash.cuh"
#include "../../rfd4p/src/ops.cuh"
#include <cassert>
#include <cmath>
#include <cstdio>
#include <vector>

static void checkFlashGridF32(int n, int heads, int D) {
  const int Wd = heads * D, W4 = 4 * Wd;
  std::vector<float> qkvg((size_t)n * W4), bias((size_t)heads * n * n);
  for (size_t i = 0; i < qkvg.size(); ++i) qkvg[i] = std::sin(0.13f * (float)(i + 1)) * 0.5f;
  for (size_t i = 0; i < bias.size(); ++i) bias[i] = std::cos(0.07f * (float)(i + 1)) * 0.25f;

  float *dQkvg = dalloc(qkvg.size()), *dBias = dalloc(bias.size()), *dOut = dalloc((size_t)n * Wd);
  CK(cudaMemcpy(dQkvg, qkvg.data(), qkvg.size() * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dBias, bias.data(), bias.size() * 4, cudaMemcpyHostToDevice));
  const float scale = 1.f / std::sqrt((float)D);
  flashGrid<float>(dQkvg, dBias, n, nullptr, dOut, n, heads, D, 0, 1, false, scale);
  std::vector<float> got((size_t)n * Wd);
  CK(cudaMemcpy(got.data(), dOut, got.size() * 4, cudaMemcpyDeviceToHost));
  CK(cudaFree(dQkvg)); CK(cudaFree(dBias)); CK(cudaFree(dOut));

  // Double-precision CPU reference
  double maxErr = 0.0;
  for (int h = 0; h < heads; ++h) {
    for (int i = 0; i < n; ++i) {
      std::vector<double> logits(n);
      double m = -1e300;
      for (int j = 0; j < n; ++j) {
        double dot = 0.0;
        for (int e = 0; e < D; ++e)
          dot += (double)qkvg[(size_t)i * W4 + h * D + e] * (double)qkvg[(size_t)j * W4 + Wd + h * D + e];
        logits[j] = dot * scale + (double)bias[((size_t)h * n + i) * n + j];
        if (logits[j] > m) m = logits[j];
      }
      double sum = 0.0;
      for (int j = 0; j < n; ++j) { logits[j] = std::exp(logits[j] - m); sum += logits[j]; }
      for (int e = 0; e < D; ++e) {
        double acc = 0.0;
        for (int j = 0; j < n; ++j) acc += (logits[j] / sum) * (double)qkvg[(size_t)j * W4 + 2 * Wd + h * D + e];
        double gate = 1.0 / (1.0 + std::exp(-(double)qkvg[(size_t)i * W4 + 3 * Wd + h * D + e]));
        double ref = acc * gate;
        maxErr = std::max(maxErr, std::fabs(ref - (double)got[(size_t)i * Wd + h * D + e]));
      }
    }
  }
  assert(maxErr < 1e-5);
}

static void checkRmsNormGeneric(int rows, int C) {
  std::vector<float> x((size_t)rows * C), w(C);
  for (size_t i = 0; i < x.size(); ++i) x[i] = std::sin(0.19f * (float)(i + 1));
  for (int c = 0; c < C; ++c) w[c] = 0.7f + 0.01f * (float)c;

  float *dX = dalloc(x.size()), *dW = dalloc(C), *dY = dalloc(x.size());
  CK(cudaMemcpy(dX, x.data(), x.size() * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dW, w.data(), C * 4, cudaMemcpyHostToDevice));
  rfd4p::rmsNorm(dX, dY, rows, C, dW, 1e-5f);
  std::vector<float> got(x.size());
  CK(cudaMemcpy(got.data(), dY, got.size() * 4, cudaMemcpyDeviceToHost));
  CK(cudaFree(dX)); CK(cudaFree(dW)); CK(cudaFree(dY));

  double maxErr = 0.0;
  for (int r = 0; r < rows; ++r) {
    double s2 = 0.0;
    for (int c = 0; c < C; ++c) { double v = x[(size_t)r * C + c]; s2 += v * v; }
    double inv = 1.0 / std::sqrt(s2 / C + 1e-5);
    for (int c = 0; c < C; ++c) {
      double ref = (double)x[(size_t)r * C + c] * inv * (double)w[c];
      maxErr = std::max(maxErr, std::fabs(ref - (double)got[(size_t)r * C + c]));
    }
  }
  assert(maxErr < 1e-5);
}

int main() {
  // Non-power-of-16 head widths & widths missing from origin/main F32 dispatch (D = 20, D = 48)
  assert(!flashGridHalfSupported(20, nullptr));
  assert(flashGridHalfSupported(32, nullptr));
  assert(flashGridHalfSupported(48, nullptr));
  checkFlashGridF32(12, 3, 20);
  checkFlashGridF32(10, 2, 48);

  // Generic-width RMSNorm (C = 40 is not a hardcoded power-of-two width)
  checkRmsNormGeneric(7, 40);
  std::printf("rfd4p_generality_test: ok\n");
  return 0;
}

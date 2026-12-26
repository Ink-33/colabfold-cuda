// Standalone CPU regression for non-finite reference positions in px::frames.
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>
#include "pxloss.h"

int main() {
  // Four single-atom tokens share one reference space. Atoms 1..3 form a 3-4-5 triangle.
  constexpr int n = 4, K = 4;
  const std::vector<int> names(4 * n, 0), zeros(n, 0), ligand(n, 1);
  const std::vector<float> exists(n, 1), mask{0, 1, 1, 1};
  const auto L = of3::makeLayout(n, 1, exists.data(), names.data(), zeros.data(), zeros.data(),
                                 ligand.data(), nullptr, zeros.data(), nullptr);
  std::vector<float> ref{0, 0, 100,  0, 0, 0,  3, 0, 0,  0, 4, 0};
  auto frames = [&] { return px::frames(L, names.data(), ref.data(), mask.data(), zeros.data()); };

  // Only the reference position varies. Prediction and truth coincide, so all nine live pairs target bin 0.
  const std::vector<double> x(ref.begin(), ref.end()), gm{0, 1, 1, 1}, logits(n * n * K, 0);
  const double den = 9 + 1e-6, expected = 9 * std::log(double(K)) / den;
  const float nan = std::numeric_limits<float>::quiet_NaN(), inf = std::numeric_limits<float>::infinity();
  for (float z : {100.0f, nan, inf, -inf}) {
    ref[2] = z;
    const auto F = frames();
    std::vector<double> g(logits.size(), 0);
    const double loss = px::paeLoss(F, n, x, x, gm, logits.data(), K, 1, g.data());
    if (F.has != std::vector<char>{0, 1, 1, 1} || F.centre != std::vector<int>{0, 1, 2, 3} ||
        F.f[1] != std::array<int, 3>{2, 1, 3} || F.f[2] != std::array<int, 3>{1, 2, 3} ||
        F.f[3] != std::array<int, 3>{1, 3, 2} || !(std::abs(loss - expected) < 1e-12)) {
      std::fprintf(stderr, "FAIL z=%g has=%d,%d,%d,%d PAE=%.15g (expected %.15g)\n",
                   z, F.has[0], F.has[1], F.has[2], F.has[3], loss, expected);
      return 1;
    }
    for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) for (int k = 0; k < K; ++k) {
      const double want = (i && j) ? (1.0 / K - (k == 0)) / den : 0;
      const double got = g[(i * n + j) * K + k];
      if (!(std::abs(got - want) < 1e-12)) {
        std::fprintf(stderr, "FAIL z=%g gradient[%d,%d,%d]=%.15g (expected %.15g)\n", z, i, j, k, got, want);
        return 1;
      }
    }
  }

  // A finite masked neighbour still invalidates the frame, even when a farther atom exists.
  ref[2] = 1;
  if (frames().has[1]) {
    std::fprintf(stderr, "FAIL skipped a finite masked nearest neighbour\n");
    return 1;
  }
  // Only two finite positions remain. Keep the centres but do not attempt a three-atom frame.
  ref[2] = nan;
  ref[4] = inf;
  const auto F = frames();
  if (F.has != std::vector<char>(n, 0) || F.centre != std::vector<int>{0, 1, 2, 3}) {
    std::fprintf(stderr, "FAIL fewer than three finite atoms\n");
    return 1;
  }
  std::puts("PASS pxloss_nonfinite_frames_test");
  return 0;
}

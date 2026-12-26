// Standalone pure-CPU test for of3::weightedAlign masked-NaN safety and of3::frames coincident-atom guards.
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>
#include "of3loss.h"

static void setName(std::vector<int>& names, int slot, const char* s) {
  for (int q = 0; q < 4 && s[q]; ++q) names[(size_t)slot * 4 + q] = (int)s[q] - 32;
}

int main() {
  // 1. Masked-out (w == 0 / gm == 0 / !exists) NaN coordinates must not poison weightedAlign or diffusionLoss.
  {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const int n = 2, D = 2;
    std::vector<float> exists = {1, 1, 1, 0};
    std::vector<int> names(n * D * 4, 0), zero(n, 0), asym = {0, 0}, ligand = {1, 1};
    setName(names, 0, "C1");
    setName(names, 1, "C2");
    setName(names, 2, "C3");
    auto L = of3::makeLayout(n, D, exists.data(), names.data(), zero.data(), zero.data(),
                             ligand.data(), nullptr, asym.data(), nullptr);
    std::vector<double> x = {0, 0, 0,  1.5, 0, 0,  0, 2.0, 0,  nan, nan, nan};
    std::vector<double> xt = {0.1, 0, 0,  1.5, 0.1, 0,  0, 2.1, 0,  nan, nan, nan};
    std::vector<double> gm = {1, 1, 1, 0};
    std::vector<double> dx(x.size(), 0.0);
    of3::DiffusionWeights W;
    auto D0 = of3::diffusionLoss(L, x, xt, gm, 1.0, W, &dx);
    if (!std::isfinite(D0.mse) || !std::isfinite(D0.total)) {
      fprintf(stderr, "FAIL masked_nan_diffusion: mse=%g total=%g\n", D0.mse, D0.total);
      return 1;
    }
    for (int i = 0; i < 9; ++i) {
      if (!std::isfinite(dx[i])) {
        fprintf(stderr, "FAIL masked_nan_diffusion: dx[%d]=%g\n", i, dx[i]);
        return 1;
      }
    }
  }

  // 2. Coincident earlier same-chain atom (i < s) must not produce fr = {s, s, c} or pass the frame angle guard.
  {
    const int n = 3, D = 1;
    std::vector<float> exists = {1, 1, 1};
    std::vector<int> names(n * D * 4, 0), zero(n, 0), asym = {0, 0, 0}, ligand = {1, 1, 1};
    setName(names, 0, "C1");
    setName(names, 1, "C2");
    setName(names, 2, "C3");
    auto L = of3::makeLayout(n, D, exists.data(), names.data(), zero.data(), zero.data(),
                             ligand.data(), nullptr, asym.data(), nullptr);
    // Atom 0 and atom 1 coincide at origin; atom 2 is at (3, 0, 0).
    std::vector<double> x = {0, 0, 0,  0, 0, 0,  3, 0, 0};
    std::vector<double> am = {1, 1, 1};
    std::vector<std::array<int, 3>> f;
    std::vector<char> valid;
    of3::frames(L, x, am, f, valid);
    if (valid[1] != 0) {
      fprintf(stderr, "FAIL coincident_frame: token 1 got valid=1 with f={%d,%d,%d}\n", f[1][0], f[1][1], f[1][2]);
      return 1;
    }
    // Non-coincident non-collinear triangle must still yield valid frames with distinct indices.
    std::vector<double> xok = {0, 0, 0,  2, 0, 0,  0, 2, 0};
    of3::frames(L, xok, am, f, valid);
    for (int t = 0; t < 3; ++t) {
      if (valid[t] != 1 || f[t][0] == f[t][1] || f[t][1] == f[t][2] || f[t][0] == f[t][2]) {
        fprintf(stderr, "FAIL valid_triangle: token %d valid=%d f={%d,%d,%d}\n",
                t, (int)valid[t], f[t][0], f[t][1], f[t][2]);
        return 1;
      }
    }
  }

  printf("PASS of3loss_safety_test\n");
  return 0;
}

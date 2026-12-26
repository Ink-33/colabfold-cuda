// Standalone CPU regression for b2::diffusionLoss at the two smooth LDDT corners.
#include "boltz2loss.h"
#include <array>
#include <cmath>
#include <cstdio>
#include <utility>
#include <vector>

// The four sigmoid scores and the magnitude of their mean slope, using tanh.
static std::pair<double, double> score(double error) {
  double value = 0, slope = 0;
  for (double cutoff : {0.5, 1.0, 2.0, 4.0}) {
    const double t = std::tanh((cutoff - error) / 2);
    value += (1 + t) / 8;
    slope += (1 - t * t) / 16;
  }
  return {value, slope};
}

int main() {
  // One nucleotide and one protein atom. Their directed cutoffs are 30 and 15.
  const float exists[] = {1, 1};
  const int names[] = {'C' - 32, '1' - 32, '\'' - 32, 0, 'C' - 32, 'A' - 32, 0, 0};
  const int dna[] = {1, 0}, none[] = {0, 0}, asym[] = {0, 1};
  const auto L = of3::makeLayout(2, 1, exists, names, dna, none, none, nullptr, asym, nullptr);
  const auto B = b2::makeLayout(L, names, nullptr, nullptr);
  b2::DiffusionWeights W;
  W.mse = 0;  // Isolate the host smooth LDDT term as in --check-step.
  const std::vector<double> gm = {1, 1};
  constexpr double eps = 1e-6, scale = 2.5, seed = 0.125;
  int failures = 0;
  auto check = [&](const char* name, const std::vector<double>& x, double truth, double loss,
                   std::array<double, 3> grad) {
    const std::vector<double> xt = {truth, 0, 0, 0, 0, 0};
    std::vector<double> dx(6, seed);
    const auto D = b2::diffusionLoss(B, x, xt, gm, 5, W, &dx, scale);
    if (!(std::fabs(D.lddt - loss) < 1e-14 && D.total == D.lddt)) {
      std::fprintf(stderr, "FAIL %s: lddt %.17g, total %.17g, expected %.17g\n", name, D.lddt, D.total, loss);
      ++failures;
    }
    for (int i = 0; i < 6; ++i) {
      const double expected = seed + (i < 3 ? scale : -scale) * grad[i % 3];
      if (!(std::fabs(dx[i] - expected) < 1e-14)) {
        std::fprintf(stderr, "FAIL %s: dx[%d] %.17g, expected %.17g\n", name, i, dx[i], expected);
        ++failures;
        break;
      }
    }
  };

  // The forward displacement cancels eps exactly. Both scores still count,
  // but only the reverse displacement (2 eps in each coordinate) has a gradient.
  const auto reverse = score(1 - 2 * std::sqrt(3.0) * eps);
  const double g = reverse.second / (std::sqrt(3.0) * (2 + 1e-5));
  check("zero norm", {-eps, -eps, -eps, 0, 0, 0}, 1,
        1 - (score(1).first + reverse.first) / (2 + 1e-5), {g, g, g});

  // Only the forward pair is in range. At a match |dp - dg| has zero
  // symmetric slope. Moving the target by one ulp must restore the full slope.
  const std::vector<double> x = {16 - eps, -eps, -eps, 0, 0, 0};
  check("exact match", x, 16, 1 - score(0).first / (1 + 1e-5), {0, 0, 0});
  for (double sign : {-1.0, 1.0}) {
    const double truth = std::nextafter(16.0, 16.0 - sign);
    const auto near = score(std::fabs(16 - truth));
    check(sign > 0 ? "above" : "below", x, truth, 1 - near.first / (1 + 1e-5),
          {sign * near.second / (1 + 1e-5), 0, 0});
  }
  if (failures) return 1;
  std::puts("PASS boltz2loss_smooth_lddt_test");
}

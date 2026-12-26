// Standalone CPU regression for the value and accumulated gradient of of3::crossEntropy.
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>
#include "of3loss.h"

static int failures = 0;

static void check(const char* what, double got, double want) {
  // A fixed absolute tolerance would accept zero for the small losses and gradients below.
  if (std::isfinite(got) && std::abs(got - want) <= 1e-13 * std::abs(want)) return;
  std::fprintf(stderr, "FAIL %s: got %.17g, expected %.17g\n", what, got, want);
  ++failures;
}

int main() {
  // One resolved slot selects bin 1. Both derivatives must survive even when 1 + exp(-40) rounds to 1.
  {
    of3::Layout L;
    L.n = L.dense = 1;
    L.exists = {1};
    const float logits[] = {-40, 0};
    double g[2] = {};
    const double p = 1 / (1 + std::exp(40.0));
    check("resolved loss", of3::resolvedLoss(L, {1}, logits, 2.5, g), -std::log1p(-p));
    check("resolved other gradient", g[0], 2.5 * p);
    check("resolved target gradient", g[1], -2.5 * p);
  }

  // Each competing term is below half an ulp at 1, but together they exceed one ulp.
  const int K = 64;
  for (int bin : {0, K - 1}) {
    std::vector<double> logits(K, -40), g(K, 0);
    logits[bin] = 0;
    const double p = (K - 1) / (std::exp(40.0) + (K - 1));
    const double expected = -std::log1p(-p);
    check(bin == 0 ? "64 bins, target first" : "64 bins, target last",
          of3::crossEntropy(logits.data(), K, bin, 1, g.data()), expected);
    check("64 bins without gradient", of3::crossEntropy(logits.data(), K, bin, 1, nullptr), expected);
    check("64-bin target gradient", g[bin], -p);
    for (int k = 0; k < K; ++k)
      if (k != bin) check("64-bin other gradient", g[k], p / (K - 1));
  }

  // Equal finite logits always give a uniform distribution, even below -1e300.
  {
    const double x = std::numeric_limits<double>::lowest();
    const double logits[] = {x, x};
    double g[2] = {};
    check("low tie", of3::crossEntropy(logits, 2, 0, 1, g), std::log(2.0));
    check("low tie target gradient", g[0], -0.5);
    check("low tie other gradient", g[1], 0.5);
  }

  // A non-maximal target with probabilities (2/5, 2/5, 1/5) and a prefilled gradient.
  {
    const double logits[] = {0, 0, -std::log(2.0)};
    double g[] = {0.5, -0.5, 1};
    check("non-maximal target", of3::crossEntropy(logits, 3, 2, 2.5, g), std::log(5.0));
    check("accumulate first", g[0], 1.5);
    check("accumulate second", g[1], 0.5);
    check("accumulate target", g[2], -1.0);
    const double far[] = {1000, -1000};
    check("large gap", of3::crossEntropy(far, 2, 1, 1, nullptr), 2000);
  }

  if (failures) return 1;
  std::puts("PASS of3loss_cross_entropy_test");
  return 0;
}

// Offline regression for float-cast-overflow -> INT_MIN OOB in b2::pdeLoss/b2::paeLoss and K==2 in b2::edgeBin.
// g++ -std=c++17 -O1 -fsanitize=address,undefined -pthread grad/boltz2loss_bin_overflow_test.cpp -o /tmp/boltz2loss_bin_overflow_test && /tmp/boltz2loss_bin_overflow_test
#include "boltz2loss.h"
#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>
#include <vector>

static void encodeName(std::vector<int>& names, size_t slot, const char* s) {
  for (int q = 0; q < 4 && s[q]; ++q) names[slot * 4 + q] = (int)s[q] - 32;
}

int main() {
  // 1. edgeBin with K == 2 must not divide by zero (K - 2 == 0).
  assert(b2::edgeBin(1.0, 2.0, 22.0, 2) == 0);
  assert(b2::edgeBin(5.0, 2.0, 22.0, 2) == 1);
  assert(b2::edgeBin(5.0, 2.0, 22.0, 1) == 0);

  // 2. b2::pdeLoss with finite huge error (1.5e9 A) and NaN must clamp to bin K-1 without float-cast-overflow UB/SIGSEGV.
  {
    const int n = 2, D = 1, K = 64;
    std::vector<float> exists = {1.0f, 1.0f};
    std::vector<int> names(n * D * 4, 0);
    encodeName(names, 0, "C1"); encodeName(names, 1, "C2");
    std::vector<int> isDna = {0, 0}, isRna = {0, 0}, isLig = {1, 1}, asym = {0, 1};
    of3::Layout L = of3::makeLayout(n, D, exists.data(), names.data(), isDna.data(), isRna.data(),
                                    isLig.data(), nullptr, asym.data(), nullptr);
    b2::Layout B = b2::makeLayout(L, names.data(), nullptr, nullptr);
    std::vector<double> xt = {0, 0, 0, 1, 0, 0};
    std::vector<double> gm = {1, 1};
    std::vector<double> logits(n * n * K, 0.0);

    std::vector<double> xHuge = {0, 0, 0, 1.5e9, 0, 0};
    std::vector<double> gHuge(logits.size(), 0.0);
    double lossHuge = b2::pdeLoss(B, xHuge, xt, gm, logits.data(), K, 1.0, gHuge.data());
    assert(std::isfinite(lossHuge) && lossHuge > 0.0);

    std::vector<double> xNan = {0, 0, 0, std::numeric_limits<double>::quiet_NaN(), 0, 0};
    std::vector<double> gNan(logits.size(), 0.0);
    double lossNan = b2::pdeLoss(B, xNan, xt, gm, logits.data(), K, 1.0, gNan.data());
    assert(std::isfinite(lossNan) && lossNan > 0.0);
  }

  // 3. b2::paeLoss with valid protein frame token 0 and finite huge / NaN target token 1 must not crash.
  {
    const int n = 2, D = 3, K = 64;
    std::vector<float> exists = {1, 1, 1, 1, 0, 0};
    std::vector<int> names(n * D * 4, 0);
    encodeName(names, 0, "N"); encodeName(names, 1, "CA"); encodeName(names, 2, "C");
    encodeName(names, 3, "C1");
    std::vector<int> isDna = {0, 0}, isRna = {0, 0}, isLig = {0, 1}, asym = {0, 1};
    of3::Layout L = of3::makeLayout(n, D, exists.data(), names.data(), isDna.data(), isRna.data(),
                                    isLig.data(), nullptr, asym.data(), nullptr);
    b2::Layout B = b2::makeLayout(L, names.data(), nullptr, nullptr);
    std::vector<double> xt = {
        0, 0, 0,   1.5, 0, 0,   1.5, 1.5, 0,
        3, 0, 0,   0, 0, 0,     0, 0, 0,
    };
    std::vector<double> gm = {1, 1, 1, 1, 0, 0};
    std::vector<double> logits(n * n * K, 0.0);

    std::vector<double> xHuge = xt;
    xHuge[3 * 3 + 0] = 1.5e9;
    std::vector<double> gHuge(logits.size(), 0.0);
    double lossHuge = b2::paeLoss(B, xHuge, xt, gm, logits.data(), K, 1.0, gHuge.data());
    assert(std::isfinite(lossHuge) && lossHuge > 0.0);

    std::vector<double> xNan = xt;
    xNan[3 * 3 + 0] = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> gNan(logits.size(), 0.0);
    double lossNan = b2::paeLoss(B, xNan, xt, gm, logits.data(), K, 1.0, gNan.data());
    assert(std::isfinite(lossNan) && lossNan > 0.0);
  }

  std::cout << "boltz2loss bin overflow tests passed\n";
  return 0;
}

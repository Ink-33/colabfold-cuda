// Standalone pure-CPU test for b2crop::interfaces and b2crop::crop bounds/finiteness guards.
#include <cmath>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <vector>
#include "boltz2crop.h"

int main() {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();

  // 1. interfaces(): cutoff <= 0, non-finite cutoff, and non-finite/huge coordinates must not trigger float-cast-overflow UB.
  {
    std::vector<std::array<double, 3>> pts = {{0, 0, 0}, {1, 0, 0}, {nan, 0, 0}, {inf, 0, 0}, {1e30, 0, 0}};
    std::vector<int> ch = {0, 1, 2, 3, 4};
    if (!b2crop::interfaces(pts, ch, 0.0).empty()) return 1;
    if (!b2crop::interfaces(pts, ch, -5.0).empty()) return 1;
    if (!b2crop::interfaces(pts, ch, nan).empty()) return 1;
    auto pairs = b2crop::interfaces(pts, ch, 5.0);
    if (pairs.size() != 1 || pairs[0] != std::pair<int, int>{0, 1}) {
      fprintf(stderr, "FAIL interfaces_nonfinite: got %zu pairs\n", pairs.size());
      return 1;
    }
  }

  // 2. crop(): inverted neighbourhood range must throw invalid_argument instead of OOB sizes[draw(0)].
  {
    b2crop::Entry E;
    E.tok.push_back({0, 0, {0, 0, 0}, true, 1});
    E.chains = {0};
    bool threw = false;
    try {
      (void)b2crop::crop(E, 10, 100, [](int) { return 0; }, -1, {-1, -1}, 10, 4);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    if (!threw) {
      fprintf(stderr, "FAIL inverted_neighbourhood: expected invalid_argument\n");
      return 1;
    }
  }

  // 3. crop(): empty E.chains with valid resolved tokens must not read chains[draw(0)] OOB.
  {
    b2crop::Entry E;
    E.tok.push_back({0, 0, {0, 0, 0}, true, 1});
    E.tok.push_back({0, 1, {3.8, 0, 0}, true, 1});
    auto keep = b2crop::crop(E, 10, 100, [](int) { return 0; });
    if (keep.size() != 2) {
      fprintf(stderr, "FAIL empty_chains: got %zu tokens\n", keep.size());
      return 1;
    }
  }

  // 4. crop(): NaN resolved coordinate must throw instead of violating strict weak ordering in std::stable_sort.
  {
    b2crop::Entry E;
    E.tok.push_back({0, 0, {0, 0, 0}, true, 1});
    E.tok.push_back({0, 1, {nan, 0, 0}, true, 1});
    E.chains = {0};
    bool threw = false;
    try {
      (void)b2crop::crop(E, 10, 100, [](int) { return 0; });
    } catch (const std::runtime_error&) {
      threw = true;
    }
    if (!threw) {
      fprintf(stderr, "FAIL nan_coord: expected runtime_error\n");
      return 1;
    }
  }

  printf("PASS boltz2crop_safety_test\n");
  return 0;
}

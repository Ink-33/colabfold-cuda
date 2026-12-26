// Standalone CPU regression for finite distances whose squares lose range.
#include <array>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <utility>
#include <vector>
#include "boltz2crop.h"

static bool check(double s) {
  const std::array<double, 3> origin{0, 0, 0}, near{s, 0, 0}, far{s, s / 2, 0};
  bool ok = true;
  // The vector (1, 2, 2) has length 3, exactly representable at every scale here.
  const double length = b2crop::dist(origin, {s, 2 * s, 2 * s});
  if (length != 3 * s) {
    std::fprintf(stderr, "FAIL dist at %a: expected %a, got %a\n", s, 3 * s, length);
    ok = false;
  }

  // The origin is exactly one radius from near, but strictly farther from far.
  const auto pairs = b2crop::interfaces({origin, near, far}, {0, 1, 2}, s);
  if (pairs != std::vector<std::pair<int, int>>{{0, 1}, {1, 2}}) {
    std::fprintf(stderr, "FAIL interfaces at %a: expected (0,1) (1,2), got", s);
    for (auto [a, b] : pairs) std::fprintf(stderr, " (%d,%d)", a, b);
    std::fprintf(stderr, "\n");
    ok = false;
  }

  // Choose the origin last in input order, so a false distance tie changes the crop.
  b2crop::Entry e;
  e.tok = {{0, 0, far, true, 1}, {0, 1, near, true, 1}, {0, 2, origin, true, 1}};
  e.chains = {0};
  try {
    const auto kept = b2crop::crop(e, 2, 2, [](int n) { return n - 1; }, 0, {-1, -1}, 0, 0);
    if (kept != std::vector<int>{1, 2}) {
      std::fprintf(stderr, "FAIL crop at %a: expected 1 2, got", s);
      for (int i : kept) std::fprintf(stderr, " %d", i);
      std::fprintf(stderr, "\n");
      ok = false;
    }
  } catch (const std::exception& ex) {
    std::fprintf(stderr, "FAIL crop at %a: %s\n", s, ex.what());
    ok = false;
  }
  return ok;
}

int main() {
  bool ok = true;
  for (double s : {1.0, 0x1p-537, 0x1p-600, 0x1p-1070, 0x1p512, 0x1p600, 0x1p1022})
    if (!check(s)) ok = false;
  if (!ok) return 1;
  std::puts("PASS boltz2crop_distance_test");
  return 0;
}

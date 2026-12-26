// Standalone CPU regression for non-finite centres in the two spatial crops.
#include "protenixcrop.h"
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <vector>

static pxcrop::Draws draws(int method) {
  pxcrop::Draws d;
  d.choice = [method](const std::vector<double>&) { return method; };
  d.randint = [](int lo, int) { return lo; };
  d.randperm = [](int n) { std::vector<int> p(n); for (int i = 0; i < n; ++i) p[i] = i; return p; };
  return d;
}

static bool rejects(pxcrop::Draws& d, const std::vector<pxcrop::Token>& tokens, int refChain, const char* what) {
  try {
    const auto c = pxcrop::crop(tokens, 1, {refChain}, d);
    std::fprintf(stderr, "FAIL %s accepted %s (reference=%d, kept=%d)\n",
                 c.method.c_str(), what, c.reference, c.keep.empty() ? -1 : c.keep.front());
    return false;
  } catch (const std::runtime_error&) {
    return true;
  }
}

int main() {
  const float nan = std::numeric_limits<float>::quiet_NaN();
  const float inf = std::numeric_limits<float>::infinity();
  const pxcrop::Token first{0, {0, 0, 0}, true, 0, 2};
  const pxcrop::Token second{1, {1, 0, 0}, true, 1, 2};
  const pxcrop::Token bad{0, {nan, 0, 0}, true, 0, 2};
  bool ok = true;
  for (int method : {1, 2}) {
    auto d = draws(method);
    // A leading NaN used to sort ahead of the only reference, even for a crop of one.
    ok &= rejects(d, {bad, second}, 1, "a NaN candidate");
    ok &= rejects(d, {{0, {0, inf, 0}, true, 0, 2}}, 0, "an infinite reference");
    ok &= rejects(d, {first, second, {1, {0, 0, -inf}, true, 2, 2}}, 0, "an infinite candidate");

    // An unresolved centre is never read. The two finite tokens form an interface.
    const auto c = pxcrop::crop({{0, {nan, inf, -inf}, false, 2, 2}, first, second}, 2, {0}, d);
    if (c.reference != 1 || c.keep != std::vector<int>{1, 2}) {
      std::fprintf(stderr, "FAIL %s did not ignore an unresolved centre\n", c.method.c_str());
      ok = false;
    }
  }

  // Contiguous cropping does not use coordinates.
  auto d = draws(0);
  if (pxcrop::crop({bad}, 1, {}, d).keep != std::vector<int>{0}) {
    std::fprintf(stderr, "FAIL contiguous crop changed\n");
    ok = false;
  }
  if (!ok) return 1;
  std::puts("PASS protenixcrop_nonfinite_test");
  return 0;
}

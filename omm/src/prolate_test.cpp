// Standalone pure-CPU test for omm::Prolate(0.0) and parameter validation.
#include <cmath>
#include <cstdio>
#include <stdexcept>
#include "prolate.h"

int main() {
  // 1. c == 0.0 previously produced 0/0 = NaN in Thomas solve, poisoning every output.
  omm::Prolate p0(0.0);
  if (!std::isfinite(p0.mass) || std::fabs(p0.mass - std::sqrt(2.0)) > 1e-12) {
    fprintf(stderr, "FAIL: Prolate(0).mass = %g (want sqrt(2))\n", p0.mass);
    return 1;
  }
  if (!std::isfinite(p0.chi(0.25)) || std::fabs(p0.chi(0.25) - 0.5) > 1e-12) {
    fprintf(stderr, "FAIL: Prolate(0).chi(0.25) = %g (want 0.5)\n", p0.chi(0.25));
    return 1;
  }
  if (!std::isfinite(p0.g(0.5)) || std::fabs(p0.g(0.5) - 0.5) > 1e-12) {
    fprintf(stderr, "FAIL: Prolate(0).g(0.5) = %g (want 0.5)\n", p0.g(0.5));
    return 1;
  }
  if (!std::isfinite(p0.chihat(0.0)) || std::fabs(p0.chihat(0.0) - 1.0) > 1e-12) {
    fprintf(stderr, "FAIL: Prolate(0).chihat(0) = %g (want 1.0)\n", p0.chihat(0.0));
    return 1;
  }
  if (!std::isfinite(p0.x2()) || std::fabs(p0.x2() - 1.0 / 3.0) > 1e-12) {
    fprintf(stderr, "FAIL: Prolate(0).x2() = %g (want 1/3)\n", p0.x2());
    return 1;
  }

  // 2. Nonzero c regression check.
  omm::Prolate p5(5.0);
  if (!std::isfinite(p5.mass) || std::fabs(p5.chihat(0.0) - 1.0) > 1e-11 || std::fabs(p5.g(1.0) - 1.0) > 1e-12) {
    fprintf(stderr, "FAIL: Prolate(5.0) regression\n");
    return 1;
  }

  // 3. Invalid parameters throw invalid_argument instead of OOB / NaN.
  for (int bad : {0, -1}) {
    bool caught = false;
    try { omm::Prolate x(5.0, bad); } catch (const std::invalid_argument&) { caught = true; }
    if (!caught) { fprintf(stderr, "FAIL: terms=%d did not throw\n", bad); return 1; }
  }
  bool caughtDeg = false;
  try { omm::Prolate x(5.0, 48, -1); } catch (const std::invalid_argument&) { caughtDeg = true; }
  if (!caughtDeg) { fprintf(stderr, "FAIL: degree=-1 did not throw\n"); return 1; }

  // 4. Tiny nonzero |c| previously overflowed y[0]^2 (e.g. 1e-80) or underflowed c^2 to 0/0 (1e-200) -> NaN.
  for (double tiny : {1e-80, -1e-80, 1e-200, 1e-16}) {
    omm::Prolate pt(tiny);
    if (!std::isfinite(pt.mass) || std::fabs(pt.mass - std::sqrt(2.0)) > 1e-12 ||
        !std::isfinite(pt.chi(0.25)) || std::fabs(pt.chi(0.25) - 0.5) > 1e-12 ||
        !std::isfinite(pt.x2()) || std::fabs(pt.x2() - 1.0 / 3.0) > 1e-12) {
      fprintf(stderr, "FAIL: Prolate(%g) produced non-finite or wrong output (mass=%g)\n", tiny, pt.mass);
      return 1;
    }
  }

  // 5. Huge finite |c| whose c^2 overflows double must throw invalid_argument instead of silently producing NaNs.
  for (double huge : {1e200, -1e200}) {
    bool caughtHuge = false;
    try { omm::Prolate ph(huge); } catch (const std::invalid_argument&) { caughtHuge = true; }
    if (!caughtHuge) { fprintf(stderr, "FAIL: Prolate(%g) did not throw\n", huge); return 1; }
  }

  printf("PASS prolate_test\n");
  return 0;
}

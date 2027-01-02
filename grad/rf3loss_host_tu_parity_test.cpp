// Pure-CPU 0-ULP split-TU parity and rounding-mode regression test for expanding
// LF_GRAD_RF3_PLDDT_HOST=1 across all RF3 losses (grad/rf3loss.h + grad/rf3loss_host.cpp).
//
// Build & compare header-only vs split host-TU (including -O0 ODR recursion check and nvcc):
//   g++ -std=c++17 -O2 -ffp-contract=off -frounding-math grad/rf3loss_host_tu_parity_test.cpp -o /tmp/rf3_hdr
//   g++ -std=c++17 -O2 -ffp-contract=off -frounding-math -DLF_GRAD_RF3_PLDDT_HOST=1 \
//       grad/rf3loss_host_tu_parity_test.cpp grad/rf3loss_host.cpp -o /tmp/rf3_split
//   nvcc -std=c++17 -O2 -arch=sm_89 -Xcompiler -frounding-math -DLF_GRAD_RF3_PLDDT_HOST=1 -x cu -c \
//       grad/rf3loss_host_tu_parity_test.cpp -o /tmp/rf3_cu.o
//   g++ -std=c++17 -O2 -ffp-contract=off -frounding-math -DLF_GRAD_RF3_PLDDT_HOST=1 -c grad/rf3loss_host.cpp -o /tmp/rf3_h.o
//   nvcc -std=c++17 -O2 -arch=sm_89 /tmp/rf3_cu.o /tmp/rf3_h.o -o /tmp/rf3_nvcc_split
#include "rf3loss.h"

#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

static uint64_t f64Bits(double v) noexcept {
  uint64_t u = 0;
  std::memcpy(&u, &v, sizeof(u));
  return u;
}

static uint64_t mix64(uint64_t h, uint64_t v) noexcept {
  h ^= v + 0x9e3779b97f4a7c15ull + (h << 6) + (h >> 2);
  return h;
}

struct Fixture {
  of3::Layout L;
  rf3::Frames F;
  std::vector<double> x, xt, gm;
  std::vector<float> lDgF, lPlF, lPdeF, lPaeF, lRsF;
  std::vector<double> lDgD, lPlD, lPdeD, lPaeD, lRsD;
};

static Fixture makeFixture(int nProt, int nNuc, uint32_t seed) {
  Fixture f;
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> uCoord(-20.0, 20.0);
  std::uniform_real_distribution<double> uPert(-2.0, 2.0);
  std::uniform_real_distribution<double> uLogit(-6.0, 6.0);

  const int n = nProt + nNuc;
  const int dense = 6;
  const size_t atoms = (size_t)n * (size_t)dense;
  std::vector<float> existsF(atoms, 0.0f);
  std::vector<int> names(atoms * 4, 0);
  std::vector<int> isDna((size_t)n, 0), isRna((size_t)n, 0), isLig((size_t)n, 0), isMod((size_t)n, 0);
  std::vector<int> asym((size_t)n, 0);
  auto setName = [&](int a, const char* s) {
    existsF[(size_t)a] = 1.0f;
    for (int q = 0; q < 4 && s[q]; ++q) names[(size_t)a * 4 + (size_t)q] = (int)(uint8_t)s[q] - 32;
  };

  for (int t = 0; t < nProt; ++t) {
    asym[(size_t)t] = 0;
    const int base = t * dense;
    setName(base + 0, "N");
    setName(base + 1, "CA");
    setName(base + 2, "C");
    setName(base + 3, "CB");
  }
  for (int k = 0; k < nNuc; ++k) {
    const int t = nProt + k;
    isRna[(size_t)t] = 1;
    asym[(size_t)t] = 1;
    const int base = t * dense;
    setName(base + 0, "C1'");
    setName(base + 1, "C3'");
    setName(base + 2, "C4'");
    setName(base + 3, "C4");
  }

  f.L = of3::makeLayout(n, dense, existsF.data(), names.data(), isDna.data(), isRna.data(),
                        isLig.data(), isMod.data(), asym.data(), nullptr);
  f.F = rf3::frames(f.L, names.data(), {});
  f.x.assign(atoms * 3, 0.0);
  f.xt.assign(atoms * 3, 0.0);
  f.gm.assign(atoms, 0.0);
  for (size_t a = 0; a < atoms; ++a) {
    if (!f.L.exists[a]) continue;
    f.gm[a] = (a % 23 == 0) ? 0.0 : 1.0;
    for (int p = 0; p < 3; ++p) {
      const double gt = uCoord(rng);
      f.xt[a * 3 + (size_t)p] = gt;
      f.x[a * 3 + (size_t)p] = gt + uPert(rng);
    }
  }

  auto fillLogits = [&](std::vector<float>& vf, std::vector<double>& vd, size_t cnt) {
    vf.resize(cnt);
    vd.resize(cnt);
    for (size_t i = 0; i < cnt; ++i) {
      const double v = uLogit(rng);
      vf[i] = (float)v;
      vd[i] = v;
    }
  };
  fillLogits(f.lDgF, f.lDgD, (size_t)n * (size_t)n * 65);
  fillLogits(f.lPlF, f.lPlD, atoms * 50);
  fillLogits(f.lPdeF, f.lPdeD, (size_t)n * (size_t)n * 64);
  fillLogits(f.lPaeF, f.lPaeD, (size_t)n * (size_t)n * 64);
  fillLogits(f.lRsF, f.lRsD, atoms * 2);
  return f;
}

static uint64_t hashVec(uint64_t h, const std::vector<double>& v, size_t& words) {
  for (double x : v) { h = mix64(h, f64Bits(x)); ++words; }
  return h;
}

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#endif
static uint64_t runAllLosses(const Fixture& f, size_t& words) {
  uint64_t h = 0xabcdef0123456789ull;
  const int n = f.L.n;

  // Distogram (65 bins, float + double)
  std::vector<double> gDgF(f.lDgF.size(), 0.1), gDgD(f.lDgD.size(), -0.1);
  h = mix64(h, f64Bits(rf3::distogramLoss(f.L, f.xt, f.gm, f.lDgF.data(), 65, 0.03, gDgF.data()))); ++words;
  h = mix64(h, f64Bits(rf3::distogramLoss(f.L, f.xt, f.gm, f.lDgD.data(), 65, 0.03, gDgD.data()))); ++words;
  h = hashVec(h, gDgF, words); h = hashVec(h, gDgD, words);

  // pLDDT (50 bins, float + double)
  std::vector<double> gPlF(f.lPlF.size(), 0.2), gPlD(f.lPlD.size(), -0.2);
  h = mix64(h, f64Bits(rf3::plddtLoss(f.L, f.x, f.xt, f.gm, f.lPlF.data(), 50, 1.0, gPlF.data()))); ++words;
  h = mix64(h, f64Bits(rf3::plddtLoss(f.L, f.x, f.xt, f.gm, f.lPlD.data(), 50, 1.0, gPlD.data()))); ++words;
  h = hashVec(h, gPlF, words); h = hashVec(h, gPlD, words);

  // Resolved (2 bins, float + double)
  std::vector<double> gRsF(f.lRsF.size(), 0.0), gRsD(f.lRsD.size(), 0.0);
  h = mix64(h, f64Bits(rf3::resolvedLoss(f.L, f.gm, f.lRsF.data(), 1.0, gRsF.data()))); ++words;
  h = mix64(h, f64Bits(rf3::resolvedLoss(f.L, f.gm, f.lRsD.data(), 1.0, gRsD.data()))); ++words;
  h = hashVec(h, gRsF, words); h = hashVec(h, gRsD, words);

  // PDE (64 bins, float + double)
  std::vector<double> gPdeF(f.lPdeF.size(), 0.0), gPdeD(f.lPdeD.size(), 0.0);
  h = mix64(h, f64Bits(rf3::pdeLoss(f.L, f.x, f.xt, f.gm, f.lPdeF.data(), 64, 1.0, gPdeF.data()))); ++words;
  h = mix64(h, f64Bits(rf3::pdeLoss(f.L, f.x, f.xt, f.gm, f.lPdeD.data(), 64, 1.0, gPdeD.data()))); ++words;
  h = hashVec(h, gPdeF, words); h = hashVec(h, gPdeD, words);

  // PAE (64 bins, float + double)
  std::vector<double> gPaeF(f.lPaeF.size(), 0.0), gPaeD(f.lPaeD.size(), 0.0);
  h = mix64(h, f64Bits(rf3::paeLoss(f.F, n, f.x, f.xt, f.gm, f.lPaeF.data(), 64, 1.0, gPaeF.data()))); ++words;
  h = mix64(h, f64Bits(rf3::paeLoss(f.F, n, f.x, f.xt, f.gm, f.lPaeD.data(), 64, 1.0, gPaeD.data()))); ++words;
  h = hashVec(h, gPaeF, words); h = hashVec(h, gPaeD, words);

  // Direct crossEntropyFast (float, double, non-standard K=37, and generic int32_t)
  std::vector<double> gCeF(65, 0.0), gCeD(65, 0.0), gCe37(37, 0.0);
  h = mix64(h, f64Bits(rf3::detail::crossEntropyFast<float, 65>(f.lDgF.data(), 65, 11, 0.5, gCeF.data()))); ++words;
  h = mix64(h, f64Bits(rf3::detail::crossEntropyFast<double, 65>(f.lDgD.data(), 65, 11, 0.5, gCeD.data()))); ++words;
  h = mix64(h, f64Bits(rf3::detail::crossEntropyFast(f.lDgD.data(), 37, 7, 0.5, gCe37.data()))); ++words;
  std::vector<int32_t> lDgI((size_t)n * (size_t)n * 65, 1);
  h = mix64(h, f64Bits(rf3::distogramLoss(f.L, f.xt, f.gm, lDgI.data(), 65, 0.03, nullptr))); ++words;
  h = hashVec(h, gCeF, words); h = hashVec(h, gCeD, words); h = hashVec(h, gCe37, words);
  return h;
}

}  // namespace

int main() {
  const Fixture f = makeFixture(32, 10, 20270102u);
  const int modes[4] = {FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO};
  const char* names[4] = {"TONEAREST", "DOWNWARD", "UPWARD", "TOWARDZERO"};

  std::printf("plddt_grid=%s(%d) exp_simd=%d host_split=%d cudacc=%d\n",
              rf3::detail::plddtGridDispatchName(), rf3::detail::plddtGridActiveMode(),
              rf3::detail::hwSimdExpMode(),
#if defined(LF_GRAD_RF3_PLDDT_HOST) && LF_GRAD_RF3_PLDDT_HOST
              1,
#else
              0,
#endif
#ifdef __CUDACC__
              1
#else
              0
#endif
  );

  for (int m = 0; m < 4; ++m) {
    if (std::fesetround(modes[m]) != 0) {
      std::fprintf(stderr, "fesetround failed for %s\n", names[m]);
      return 1;
    }
    size_t words = 0;
    const uint64_t digest = runAllLosses(f, words);
    std::printf("ROUND %-10s words=%zu digest=%016llx\n",
                names[m], words, (unsigned long long)digest);
  }
  std::fesetround(FE_TONEAREST);
  return 0;
}

// Pure-CPU 0-ULP split-TU parity and rounding-mode regression test for expanding
// LF_GRAD_B2_DIFF_HOST=1 across all Boltz-2 losses (grad/boltz2loss.h + grad/boltz2loss_host.cpp).
//
// Build & compare header-only vs split host-TU (including -O0 ODR recursion check and nvcc):
//   g++ -std=c++17 -O2 -ffp-contract=off grad/boltz2loss_host_tu_parity_test.cpp -o /tmp/b2_hdr
//   g++ -std=c++17 -O2 -ffp-contract=off -DLF_GRAD_B2_DIFF_HOST=1 \
//       grad/boltz2loss_host_tu_parity_test.cpp grad/boltz2loss_host.cpp -o /tmp/b2_split
//   nvcc -std=c++17 -O2 -arch=sm_89 -DLF_GRAD_B2_DIFF_HOST=1 -x cu -c \
//       grad/boltz2loss_host_tu_parity_test.cpp -o /tmp/b2_cu.o
//   g++ -std=c++17 -O2 -ffp-contract=off -DLF_GRAD_B2_DIFF_HOST=1 -c grad/boltz2loss_host.cpp -o /tmp/b2_h.o
//   nvcc -std=c++17 -O2 -arch=sm_89 /tmp/b2_cu.o /tmp/b2_h.o -o /tmp/b2_nvcc_split
#include "boltz2loss.h"

#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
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
  b2::Layout B;
  std::vector<double> x, xt, gm, bf;
  std::vector<float> lDgF, lPlF, lPdeF, lPaeF, lRsF, lBfF;
  std::vector<double> lDgD, lPlD, lPdeD, lPaeD, lRsD, lBfD;
  int K = 64, PB = 50;
};

static Fixture makeFixture(int nProt, int nNuc, int nLig, uint32_t seed) {
  Fixture f;
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> uCoord(-25.0, 25.0);
  std::uniform_real_distribution<double> uPert(-2.5, 2.5);
  std::uniform_real_distribution<double> uLogit(-6.0, 6.0);

  const int n = nProt + nNuc + nLig;
  const int dense = 6;
  const size_t atoms = (size_t)n * (size_t)dense;
  std::vector<float> existsF(atoms, 0.0f);
  std::vector<int> names(atoms * 4, 0);
  std::vector<int> isDna((size_t)n, 0), isRna((size_t)n, 0), isLig((size_t)n, 0), isMod((size_t)n, 0);
  std::vector<int> asym((size_t)n, 0), aatype((size_t)n, 0);
  auto setName = [&](int a, const char* s) {
    existsF[(size_t)a] = 1.0f;
    for (int q = 0; q < 4 && s[q]; ++q) names[(size_t)a * 4 + (size_t)q] = (int)(uint8_t)s[q] - 32;
  };

  for (int t = 0; t < nProt; ++t) {
    asym[(size_t)t] = 0;
    aatype[(size_t)t] = (t % 7 == 0) ? 7 : 0;  // mix GLY and ALA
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
    aatype[(size_t)t] = (k % 2 == 0) ? 22 : 24;  // purine vs pyrimidine
    const int base = t * dense;
    setName(base + 0, "C1'");
    setName(base + 1, "C3'");
    setName(base + 2, "C4'");
    setName(base + 3, (k % 2 == 0) ? "C4" : "C2");
  }
  for (int k = 0; k < nLig; ++k) {
    const int t = nProt + nNuc + k;
    isLig[(size_t)t] = 1;
    asym[(size_t)t] = 2;
    const int base = t * dense;
    setName(base + 0, "C1");
  }

  f.L = of3::makeLayout(n, dense, existsF.data(), names.data(), isDna.data(), isRna.data(),
                        isLig.data(), isMod.data(), asym.data(), nullptr);
  f.B = b2::makeLayout(f.L, names.data(), aatype.data(), isMod.data());
  f.x.assign(atoms * 3, 0.0);
  f.xt.assign(atoms * 3, 0.0);
  f.gm.assign(atoms, 0.0);
  f.bf.assign(atoms, 0.0);
  for (size_t a = 0; a < atoms; ++a) {
    if (!f.L.exists[a]) continue;
    f.gm[a] = (a % 19 == 0) ? 0.0 : 1.0;
    f.bf[a] = (a % 11 == 0) ? 0.0 : (5.0 + (double)(a % 90));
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
  fillLogits(f.lDgF, f.lDgD, (size_t)n * (size_t)n * (size_t)f.K);
  fillLogits(f.lPlF, f.lPlD, (size_t)n * (size_t)f.PB);
  fillLogits(f.lPdeF, f.lPdeD, (size_t)n * (size_t)n * (size_t)f.K);
  fillLogits(f.lPaeF, f.lPaeD, (size_t)n * (size_t)n * (size_t)f.K);
  fillLogits(f.lRsF, f.lRsD, (size_t)n * 2);
  fillLogits(f.lBfF, f.lBfD, (size_t)n * (size_t)f.K);
  return f;
}

static uint64_t hashVec(uint64_t h, const std::vector<double>& v, size_t& words) {
  for (double x : v) { h = mix64(h, f64Bits(x)); ++words; }
  return h;
}

static uint64_t runAllLosses(const Fixture& f, size_t& words) {
  uint64_t h = 0x123456789abcdef0ull;
  const int n = f.B.n;

  // Diffusion (both smoothLddt and MSE)
  b2::DiffusionWeights W{};
  std::vector<double> dx(f.x.size(), 0.25);
  const auto D = b2::diffusionLoss(f.B, f.x, f.xt, f.gm, 1.5, W, &dx, 0.75);
  h = mix64(h, f64Bits(D.mse)); h = mix64(h, f64Bits(D.lddt)); h = mix64(h, f64Bits(D.total)); words += 3;
  h = hashVec(h, dx, words);

  // Distogram (float + double)
  std::vector<double> gDgF(f.lDgF.size(), 0.125), gDgD(f.lDgD.size(), -0.125);
  h = mix64(h, f64Bits(b2::distogramLoss(f.B, f.xt, f.gm, f.lDgF.data(), f.K, 0.03, gDgF.data()))); ++words;
  h = mix64(h, f64Bits(b2::distogramLoss(f.B, f.xt, f.gm, f.lDgD.data(), f.K, 0.03, gDgD.data()))); ++words;
  h = hashVec(h, gDgF, words); h = hashVec(h, gDgD, words);

  // pLDDT (float + double, exercises filterPlddtBucketAvx512/Avx2 + crossEntropyFast)
  std::vector<double> gPlF(f.lPlF.size(), 0.5), gPlD(f.lPlD.size(), -0.5);
  h = mix64(h, f64Bits(b2::plddtLoss(f.B, f.x, f.xt, f.gm, f.lPlF.data(), f.PB, (size_t)f.PB, 0.3, gPlF.data()))); ++words;
  h = mix64(h, f64Bits(b2::plddtLoss(f.B, f.x, f.xt, f.gm, f.lPlD.data(), f.PB, (size_t)f.PB, 0.3, gPlD.data()))); ++words;
  h = hashVec(h, gPlF, words); h = hashVec(h, gPlD, words);

  // PDE (float + double)
  std::vector<double> gPdeF(f.lPdeF.size(), 0.0), gPdeD(f.lPdeD.size(), 0.0);
  h = mix64(h, f64Bits(b2::pdeLoss(f.B, f.x, f.xt, f.gm, f.lPdeF.data(), f.K, 0.3, gPdeF.data()))); ++words;
  h = mix64(h, f64Bits(b2::pdeLoss(f.B, f.x, f.xt, f.gm, f.lPdeD.data(), f.K, 0.3, gPdeD.data()))); ++words;
  h = hashVec(h, gPdeF, words); h = hashVec(h, gPdeD, words);

  // PAE (float + double)
  std::vector<double> gPaeF(f.lPaeF.size(), 0.0), gPaeD(f.lPaeD.size(), 0.0);
  h = mix64(h, f64Bits(b2::paeLoss(f.B, f.x, f.xt, f.gm, f.lPaeF.data(), f.K, 0.3, gPaeF.data()))); ++words;
  h = mix64(h, f64Bits(b2::paeLoss(f.B, f.x, f.xt, f.gm, f.lPaeD.data(), f.K, 0.3, gPaeD.data()))); ++words;
  h = hashVec(h, gPaeF, words); h = hashVec(h, gPaeD, words);

  // Resolved (float + double)
  std::vector<double> gRsF(f.lRsF.size(), 0.0), gRsD(f.lRsD.size(), 0.0);
  h = mix64(h, f64Bits(b2::resolvedLoss(f.B, f.gm, f.lRsF.data(), 2, 0.3, gRsF.data()))); ++words;
  h = mix64(h, f64Bits(b2::resolvedLoss(f.B, f.gm, f.lRsD.data(), 2, 0.3, gRsD.data()))); ++words;
  h = hashVec(h, gRsF, words); h = hashVec(h, gRsD, words);

  // B-factor (float + double)
  std::vector<double> gBfF(f.lBfF.size(), 0.0), gBfD(f.lBfD.size(), 0.0);
  h = mix64(h, f64Bits(b2::bfactorLoss(f.B, f.bf, f.lBfF.data(), f.K, 0.001, gBfF.data()))); ++words;
  h = mix64(h, f64Bits(b2::bfactorLoss(f.B, f.bf, f.lBfD.data(), f.K, 0.001, gBfD.data()))); ++words;
  h = hashVec(h, gBfF, words); h = hashVec(h, gBfD, words);

  // Direct detail::crossEntropyFast + exp4Fast + non-float/double int32_t generic template
  const double exIn[4] = {-0.125, -1.75, -3.5, -12.25};
  double exOut[4] = {};
  b2::detail::exp4Fast(exIn, exOut);
  for (int q = 0; q < 4; ++q) { h = mix64(h, f64Bits(exOut[q])); ++words; }
  std::vector<double> gCeF(64, 0.0), gCeD(64, 0.0), gCeI(16, 0.0);
  h = mix64(h, f64Bits(b2::detail::crossEntropyFast(f.lDgF.data(), 64, 17, 0.5, gCeF.data()))); ++words;
  h = mix64(h, f64Bits(b2::detail::crossEntropyFast(f.lDgD.data(), 64, 17, 0.5, gCeD.data()))); ++words;
  std::vector<int32_t> lInt(16, 1);
  for (int i = 0; i < 16; ++i) lInt[(size_t)i] = (i % 5) - 2;
  h = mix64(h, f64Bits(b2::detail::crossEntropyFast(lInt.data(), 16, 3, 0.5, gCeI.data()))); ++words;
  // Generic int32_t template instantiation of public loss in split-TU mode
  std::vector<int32_t> lRsI((size_t)n * 2, 1);
  h = mix64(h, f64Bits(b2::resolvedLoss(f.B, f.gm, lRsI.data(), 2, 0.3, nullptr))); ++words;
  h = hashVec(h, gCeF, words); h = hashVec(h, gCeD, words); h = hashVec(h, gCeI, words);
  return h;
}

}  // namespace

int main() {
  const Fixture f = makeFixture(36, 10, 6, 20270102u);
  const int modes[4] = {FE_TONEAREST, FE_DOWNWARD, FE_UPWARD, FE_TOWARDZERO};
  const char* names[4] = {"TONEAREST", "DOWNWARD", "UPWARD", "TOWARDZERO"};

  std::printf("diff_simd=%s(%d) loss_simd=%s(%d) host_split=%d cudacc=%d\n",
              b2::detail::diffSimdName(), b2::detail::diffSimdMode(),
              b2::detail::lossHostSimdName(), b2::detail::lossHostSimdMode(),
#if defined(LF_GRAD_B2_DIFF_HOST) && LF_GRAD_B2_DIFF_HOST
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

// Two-TU host-split 0-ULP parity (all 4 IEEE-754 rounding modes) and dispatch-tier
// benchmark for grad/of3loss.h + grad/of3loss_host.cpp.
//
// Single-TU header-only build (run_gates.sh default):
//   g++ -std=c++17 -O2 -pthread -I. -Igrad grad/of3loss_host_tu_parity_test.cpp -o /tmp/of3loss_tu
// Two-TU host-split build (float or -DGRAD_F64 double):
//   g++ -std=c++17 -O2 -DLF_GRAD_OF3_LOSS_HOST=1 -I. -Igrad -c grad/of3loss_host.cpp -o /tmp/of3loss_host.o
//   g++ -std=c++17 -O2 -DLF_GRAD_OF3_LOSS_HOST=1 -I. -Igrad grad/of3loss_host_tu_parity_test.cpp /tmp/of3loss_host.o -pthread -o /tmp/of3loss_tu
// Real nvcc host-split check (CPU execution only; no GPU kernels launched):
//   g++ -std=c++17 -O2 -DLF_GRAD_OF3_LOSS_HOST=1 -I. -Igrad -c grad/of3loss_host.cpp -o /tmp/of3loss_host.o
//   nvcc -std=c++17 -O2 -arch=sm_89 -DLF_GRAD_OF3_LOSS_HOST=1 -I. -Igrad -x cu -c grad/of3loss_host_tu_parity_test.cpp -o /tmp/of3loss_cu_split.o
//   nvcc -arch=sm_89 /tmp/of3loss_cu_split.o /tmp/of3loss_host.o -o /tmp/of3loss_cu_split
#include "of3loss.h"

#include <algorithm>
#include <array>
#include <cfenv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

#ifdef GRAD_F64
using ActiveReal = double;
static constexpr const char* kPrecisionLabel = "f64";
#else
using ActiveReal = float;
static constexpr const char* kPrecisionLabel = "f32";
#endif

uint64_t canonBits(double v) noexcept {
  if (std::isnan(v)) return 0x7ff8000000000000ULL;
  uint64_t u = 0;
  std::memcpy(&u, &v, sizeof(u));
  return u;
}

uint64_t fnvMix(uint64_t h, uint64_t v) noexcept {
  h ^= v;
  h *= 1099511628211ULL;
  return h;
}

void appendDouble(std::vector<uint64_t>& out, double v) {
  out.push_back(canonBits(v));
}

void packName4(const char* s, int* dst) noexcept {
  for (int q = 0; q < 4; ++q) dst[q] = 0;
  for (int q = 0; q < 4 && s[q] != '\0'; ++q) dst[q] = (int)(unsigned char)s[q] - 32;
}

struct Of3Case {
  of3::Layout L;
  int n = 0;
  int dense = 4;
  int K = 64;
  int KP = 50;
  std::vector<double> x;
  std::vector<double> xt;
  std::vector<double> gm;
  std::vector<double> lossAtom;
  std::vector<float> pairLogitsF;
  std::vector<double> pairLogitsD;
  std::vector<float> plddtLogitsF;
  std::vector<double> plddtLogitsD;
  std::vector<float> resLogitsF;
  std::vector<double> resLogitsD;
};

Of3Case buildCase(int n, int dense, int K, int KP, uint64_t seed, bool withHeadPerm, bool withEdgeLogits) {
  std::mt19937_64 rng(seed);
  std::uniform_real_distribution<double> posU(-14.0, 14.0);
  std::uniform_real_distribution<double> jitU(-1.8, 1.8);
  std::uniform_real_distribution<double> lgU(-4.0, 4.0);
  std::uniform_real_distribution<double> probU(0.0, 1.0);

  Of3Case C;
  C.n = n;
  C.dense = dense;
  C.K = K;
  C.KP = KP;
  const size_t A = (size_t)n * (size_t)dense;

  std::vector<float> exists(A, 0.0f);
  std::vector<int> names(A * 4u, 0);
  std::vector<int> isDna((size_t)n, 0), isRna((size_t)n, 0), isLig((size_t)n, 0), isMod((size_t)n, 0);
  std::vector<int> asym((size_t)n, 0);
  std::vector<float> bonds((size_t)n * (size_t)n, 0.0f);

  const int nProt = (n * 6) / 10;
  const int nDna = (n * 15) / 100;
  const int nRna = (n * 15) / 100;
  for (int t = 0; t < n; ++t) {
    const size_t base = (size_t)t * (size_t)dense;
    if (t < nProt) {
      asym[t] = (t < nProt / 2) ? 1 : 2;
      const bool gly = (t % 7 == 0);
      const bool mod = (t % 19 == 5);
      if (mod) isMod[t] = 1;
      const char* protNames[4] = {"N", "CA", "C", gly ? "O" : "CB"};
      for (int s = 0; s < std::min(dense, 4); ++s) {
        if (mod && s > 0) continue;
        exists[base + (size_t)s] = 1.0f;
        packName4(protNames[s], names.data() + (base + (size_t)s) * 4u);
      }
    } else if (t < nProt + nDna) {
      isDna[t] = 1;
      asym[t] = 3;
      const char* nucNames[4] = {"C3'", "C1'", "C4'", (t % 2 == 0) ? "N9" : "C2"};
      for (int s = 0; s < std::min(dense, 4); ++s) {
        exists[base + (size_t)s] = 1.0f;
        packName4(nucNames[s], names.data() + (base + (size_t)s) * 4u);
      }
      if (dense > 4 && t % 2 == 0) {
        exists[base + 4u] = 1.0f;
        packName4("C4", names.data() + (base + 4u) * 4u);
      }
    } else if (t < nProt + nDna + nRna) {
      isRna[t] = 1;
      asym[t] = 4;
      const char* nucNames[4] = {"C3'", "C1'", "C4'", (t % 2 == 0) ? "C4" : "C2"};
      for (int s = 0; s < std::min(dense, 4); ++s) {
        exists[base + (size_t)s] = 1.0f;
        packName4(nucNames[s], names.data() + (base + (size_t)s) * 4u);
      }
    } else {
      isLig[t] = 1;
      asym[t] = 5;
      exists[base] = 1.0f;
      packName4("C1", names.data() + base * 4u);
    }
  }

  // Add a few ligand-polymer bonds.
  for (int t = nProt + nDna + nRna; t < n; ++t) {
    const int p = t % std::max(1, nProt);
    bonds[(size_t)t * (size_t)n + (size_t)p] = 1.0f;
    bonds[(size_t)p * (size_t)n + (size_t)t] = 1.0f;
  }

  C.L = of3::makeLayout(n, dense, exists.data(), names.data(), isDna.data(), isRna.data(),
                        isLig.data(), isMod.data(), asym.data(), bonds.data());
  if (withHeadPerm && A > 0) {
    C.L.headRows.resize(A);
    for (size_t i = 0; i < A; ++i) C.L.headRows[i] = (int)i;
    std::shuffle(C.L.headRows.begin(), C.L.headRows.end(), rng);
  }

  C.xt.assign(A * 3u, 0.0);
  C.x.assign(A * 3u, 0.0);
  C.gm.assign(A, 0.0);
  C.lossAtom.assign(A, 1.0);

  for (int t = 0; t < n; ++t) {
    const double cx = posU(rng), cy = posU(rng), cz = posU(rng);
    for (int s = 0; s < dense; ++s) {
      const size_t i = (size_t)t * (size_t)dense + (size_t)s;
      if (!C.L.exists[i]) continue;
      // Place local frame atoms with non-degenerate geometry so frames() accepts polymer & atomized tokens.
      const double ox = (s == 0 ? -1.2 : (s == 2 ? 1.3 : (s == 3 ? 0.2 : 0.0)));
      const double oy = (s == 0 ? 0.5 : (s == 2 ? 0.6 : (s == 3 ? -1.1 : 0.0)));
      const double oz = (s == 3 ? 0.9 : (s == 4 ? -0.8 : 0.0));
      C.xt[i * 3 + 0] = cx + ox;
      C.xt[i * 3 + 1] = cy + oy;
      C.xt[i * 3 + 2] = cz + oz;
      C.x[i * 3 + 0] = C.xt[i * 3 + 0] + jitU(rng);
      C.x[i * 3 + 1] = C.xt[i * 3 + 1] + jitU(rng);
      C.x[i * 3 + 2] = C.xt[i * 3 + 2] + jitU(rng);
      C.gm[i] = (probU(rng) < 0.92) ? 1.0 : 0.0;
      C.lossAtom[i] = (probU(rng) < 0.88) ? 1.0 : 0.0;
    }
  }

  const size_t pairN = (size_t)n * (size_t)n * (size_t)K;
  const size_t plddtN = A * (size_t)KP;
  const size_t resN = A * 2u;
  C.pairLogitsF.resize(pairN);
  C.pairLogitsD.resize(pairN);
  C.plddtLogitsF.resize(plddtN);
  C.plddtLogitsD.resize(plddtN);
  C.resLogitsF.resize(resN);
  C.resLogitsD.resize(resN);

  auto fillLogits = [&](std::vector<float>& lf, std::vector<double>& ld, int width) {
    for (size_t i = 0; i < ld.size(); ++i) {
      const double v = lgU(rng);
      ld[i] = v;
      lf[i] = (float)v;
    }
    if (withEdgeLogits && width >= 4 && ld.size() >= (size_t)width * 4u) {
      // Row 0: dominating target (cancellation test).
      for (int k = 0; k < width; ++k) { ld[k] = -35.0; lf[k] = -35.0f; }
      ld[0] = 40.0; lf[0] = 40.0f;
      // Row 1: exact ties.
      for (int k = 0; k < width; ++k) { ld[(size_t)width + k] = 1.5; lf[(size_t)width + k] = 1.5f; }
      // Row 2: large negative underflow tail.
      for (int k = 0; k < width; ++k) { ld[(size_t)width * 2u + k] = -800.0 + (double)k * 12.0; lf[(size_t)width * 2u + k] = (float)ld[(size_t)width * 2u + k]; }
    }
  };
  fillLogits(C.pairLogitsF, C.pairLogitsD, K);
  fillLogits(C.plddtLogitsF, C.plddtLogitsD, KP);
  fillLogits(C.resLogitsF, C.resLogitsD, 2);
  return C;
}

template <class R>
void runCaseLogits(const Of3Case& C, const R* pairLg, const R* plddtLg, const R* resLg,
                   std::vector<uint64_t>& recorded) {
  const size_t pairN = (size_t)C.n * (size_t)C.n * (size_t)C.K;
  const size_t plddtN = C.L.atoms() * (size_t)C.KP;
  const size_t resN = C.L.atoms() * 2u;

  std::vector<double> gDg(pairN, 0.125);
  const double dg = of3::distogramLoss(C.L, C.xt, C.gm, pairLg, C.K, 0.75, gDg.data());
  const double dgNoG = of3::distogramLoss(C.L, C.xt, C.gm, pairLg, C.K, 0.75, nullptr);
  appendDouble(recorded, dg);
  appendDouble(recorded, dgNoG);
  for (double v : gDg) appendDouble(recorded, v);

  std::vector<double> gPl(plddtN, -0.25);
  const double pl = of3::plddtLoss(C.L, C.x, C.xt, C.gm, plddtLg, C.KP, 0.5, gPl.data());
  const double plNoG = of3::plddtLoss(C.L, C.x, C.xt, C.gm, plddtLg, C.KP, 0.5, nullptr);
  appendDouble(recorded, pl);
  appendDouble(recorded, plNoG);
  for (double v : gPl) appendDouble(recorded, v);

  std::vector<double> gPde(pairN, 0.0625);
  const double pde = of3::pdeLoss(C.L, C.x, C.xt, C.gm, pairLg, C.K, 1.25, gPde.data());
  const double pdeNoG = of3::pdeLoss(C.L, C.x, C.xt, C.gm, pairLg, C.K, 1.25, nullptr);
  appendDouble(recorded, pde);
  appendDouble(recorded, pdeNoG);
  for (double v : gPde) appendDouble(recorded, v);

  std::vector<double> gPae(pairN, -0.0625);
  const double pae = of3::paeLoss(C.L, C.x, C.xt, C.gm, pairLg, C.K, 0.9, gPae.data());
  const double paeNoG = of3::paeLoss(C.L, C.x, C.xt, C.gm, pairLg, C.K, 0.9, nullptr);
  appendDouble(recorded, pae);
  appendDouble(recorded, paeNoG);
  for (double v : gPae) appendDouble(recorded, v);

  std::vector<double> gRes(resN, 0.5);
  const double rs = of3::resolvedLoss(C.L, C.gm, resLg, 1.1, gRes.data());
  const double rsNoG = of3::resolvedLoss(C.L, C.gm, resLg, 1.1, nullptr);
  appendDouble(recorded, rs);
  appendDouble(recorded, rsNoG);
  for (double v : gRes) appendDouble(recorded, v);
}

int runBench() {
  const Of3Case C = buildCase(160, 5, 64, 50, 0xBEEF2027ULL, false, false);
  const size_t A = C.L.atoms();
  of3::DiffusionWeights W;
  W.bond = 1.0;
  std::vector<double> dx(A * 3u, 0.0);
  std::vector<double> gPl(A * (size_t)C.KP, 0.0);
  std::vector<double> gDg((size_t)C.n * (size_t)C.n * (size_t)C.K, 0.0);

  // Warmup
  (void)of3::diffusionLoss(C.L, C.x, C.xt, C.gm, 1.4, W, &dx, 0.5);
  (void)of3::lddt(C.L, C.x, C.xt, C.gm);
  (void)of3::plddtLoss(C.L, C.x, C.xt, C.gm, C.plddtLogitsF.data(), C.KP, 1.0, gPl.data());
  (void)of3::distogramLoss(C.L, C.xt, C.gm, C.pairLogitsF.data(), C.K, 1.0, gDg.data());

  auto timeMs = [](int reps, auto&& fn) {
    const auto t0 = std::chrono::steady_clock::now();
    volatile double sink = 0.0;
    for (int r = 0; r < reps; ++r) sink = sink + fn();
    const auto t1 = std::chrono::steady_clock::now();
    (void)sink;
    return std::chrono::duration<double, std::milli>(t1 - t0).count() / reps;
  };

  const double msDiff = timeMs(5, [&] {
    std::fill(dx.begin(), dx.end(), 0.0);
    return of3::diffusionLoss(C.L, C.x, C.xt, C.gm, 1.4, W, &dx, 0.5).total;
  });
  const double msLddt = timeMs(10, [&] {
    return of3::lddt(C.L, C.x, C.xt, C.gm);
  });
  const double msPlddt = timeMs(10, [&] {
    std::fill(gPl.begin(), gPl.end(), 0.0);
    return of3::plddtLoss(C.L, C.x, C.xt, C.gm, C.plddtLogitsF.data(), C.KP, 1.0, gPl.data());
  });
  const double msDisto = timeMs(5, [&] {
    std::fill(gDg.begin(), gDg.end(), 0.0);
    return of3::distogramLoss(C.L, C.xt, C.gm, C.pairLogitsF.data(), C.K, 1.0, gDg.data());
  });

  std::printf("BENCH precision=%s grid_tier=%s exp_tier=%s n=%d atoms=%zu diff_ms=%.3f lddt_ms=%.3f plddt_ms=%.3f disto_ms=%.3f\n",
              kPrecisionLabel, of3::detail::simdTier(), of3::detail::expSimdTier(),
              C.n, A, msDiff, msLddt, msPlddt, msDisto);
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  std::string dumpPath, comparePath, refDigestHex;
  bool doBench = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--dump-out") == 0 && i + 1 < argc) {
      dumpPath = argv[++i];
    } else if (std::strcmp(argv[i], "--compare-out") == 0 && i + 1 < argc) {
      comparePath = argv[++i];
    } else if (std::strcmp(argv[i], "--ref-digest") == 0 && i + 1 < argc) {
      refDigestHex = argv[++i];
    } else if (std::strcmp(argv[i], "--bench") == 0) {
      doBench = true;
    } else {
      std::fprintf(stderr, "unknown arg: %s\n", argv[i]);
      return 2;
    }
  }
  if (doBench) return runBench();

  std::vector<uint64_t> recorded;
  recorded.reserve(1u << 20);

  const int modes[4] = {FE_TONEAREST, FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO};
  const char* modeNames[4] = {"FE_TONEAREST", "FE_UPWARD", "FE_DOWNWARD", "FE_TOWARDZERO"};
  // Case 0: small (< 64 atoms, exercises scalar fallback in diffusionLoss/lddt/plddtLoss + edge logits).
  // Case 1: medium (>= 64 atoms, exercises LddtSubGrid + diffusionSmoothLddtGrid AVX2/AVX-512F + headRows perm).
  struct Shape { int n, dense, K, KP; bool headPerm, edgeLg; };
  const std::array<Shape, 2> shapes = {{
      {12, 4, 17, 13, false, true},
      {42, 5, 64, 50, true, false},
  }};

  for (int mi = 0; mi < 4; ++mi) {
    if (std::fesetround(modes[mi]) != 0) {
      std::fprintf(stderr, "FAIL: fesetround(%s) failed\n", modeNames[mi]);
      return 1;
    }

    // Direct crossEntropy coverage: float, double, exotic int32_t, K <= 128 and K > 128.
    for (int K : {2, 4, 17, 50, 64, 128, 130}) {
      std::mt19937_64 rng(0x123400ULL + (uint64_t)mi * 97ULL + (uint64_t)K);
      std::uniform_real_distribution<double> u(-8.0, 8.0);
      std::vector<float> lf((size_t)K);
      std::vector<double> ld((size_t)K);
      std::vector<int32_t> li((size_t)K);
      for (int k = 0; k < K; ++k) {
        ld[k] = u(rng);
        lf[k] = (float)ld[k];
        li[k] = (int32_t)(k % 9) - 4;
      }
      const int bin = K / 3;
      std::vector<double> gf((size_t)K, 0.25), gd((size_t)K, -0.5), gi((size_t)K, 0.125);
      appendDouble(recorded, of3::crossEntropy(lf.data(), K, bin, 0.7, gf.data()));
      appendDouble(recorded, of3::crossEntropy(lf.data(), K, bin, 0.7, nullptr));
      for (double v : gf) appendDouble(recorded, v);
      appendDouble(recorded, of3::crossEntropy(ld.data(), K, bin, -0.3, gd.data()));
      appendDouble(recorded, of3::crossEntropy(ld.data(), K, bin, -0.3, nullptr));
      for (double v : gd) appendDouble(recorded, v);
      appendDouble(recorded, of3::crossEntropy(li.data(), K, bin, 0.5, gi.data()));
      for (double v : gi) appendDouble(recorded, v);
    }

    for (size_t si = 0; si < shapes.size(); ++si) {
      const auto& sh = shapes[si];
      const Of3Case C = buildCase(sh.n, sh.dense, sh.K, sh.KP,
                                  0x5500ULL + (uint64_t)mi * 53ULL + (uint64_t)si,
                                  sh.headPerm, sh.edgeLg);

      // 1. diffusionLoss: OF3 smoothLddt (with & without dx, with bond + lossAtom) and rf3Lddt=true.
      for (bool rf3Mode : {false, true}) {
        of3::DiffusionWeights W;
        W.bond = rf3Mode ? 0.0 : 1.0;
        W.rf3Lddt = rf3Mode;
        std::vector<double> dx(C.L.atoms() * 3u, 0.125);
        const of3::Diffusion d = of3::diffusionLoss(C.L, C.x, C.xt, C.gm, 1.35, W, &dx, 0.6, {},
                                                    rf3Mode ? nullptr : &C.lossAtom);
        const of3::Diffusion dNoDx = of3::diffusionLoss(C.L, C.x, C.xt, C.gm, 1.35, W, nullptr, 0.6, {},
                                                        rf3Mode ? nullptr : &C.lossAtom);
        appendDouble(recorded, d.mse);
        appendDouble(recorded, d.bond);
        appendDouble(recorded, d.lddt);
        appendDouble(recorded, d.total);
        appendDouble(recorded, dNoDx.total);
        for (double v : dx) appendDouble(recorded, v);
      }

      // 2. lddt
      appendDouble(recorded, of3::lddt(C.L, C.x, C.xt, C.gm));

      // 3. distogramLoss, plddtLoss, pdeLoss, paeLoss, resolvedLoss (both float and double logits)
      runCaseLogits(C, C.pairLogitsF.data(), C.plddtLogitsF.data(), C.resLogitsF.data(), recorded);
      runCaseLogits(C, C.pairLogitsD.data(), C.plddtLogitsD.data(), C.resLogitsD.data(), recorded);
    }

    std::printf("MODE %-14s precision=%s grid_tier=%s exp_tier=%s\n",
                modeNames[mi], kPrecisionLabel, of3::detail::simdTier(), of3::detail::expSimdTier());
  }
  std::fesetround(FE_TONEAREST);

  uint64_t digest = 14695981039346656037ULL;
  for (uint64_t w : recorded) digest = fnvMix(digest, w);

  if (!dumpPath.empty()) {
    std::ofstream out(dumpPath, std::ios::binary);
    if (!out) { std::fprintf(stderr, "FAIL: cannot write %s\n", dumpPath.c_str()); return 1; }
    out.write((const char*)recorded.data(), (std::streamsize)(recorded.size() * sizeof(uint64_t)));
  }

  uint64_t extDiffs = 0;
  if (!comparePath.empty()) {
    std::ifstream in(comparePath, std::ios::binary);
    if (!in) { std::fprintf(stderr, "FAIL: cannot read %s\n", comparePath.c_str()); return 1; }
    in.seekg(0, std::ios::end);
    const std::streamoff sz = in.tellg();
    in.seekg(0, std::ios::beg);
    if (sz != (std::streamoff)(recorded.size() * sizeof(uint64_t))) {
      std::fprintf(stderr, "FAIL: size mismatch (%lld vs %zu)\n", (long long)sz, recorded.size() * sizeof(uint64_t));
      return 1;
    }
    std::vector<uint64_t> refWords(recorded.size());
    in.read((char*)refWords.data(), sz);
    for (size_t i = 0; i < recorded.size(); ++i) {
      if (recorded[i] != refWords[i]) ++extDiffs;
    }
  }

  if (!refDigestHex.empty()) {
    char got[32];
    std::snprintf(got, sizeof(got), "%016llx", (unsigned long long)digest);
    if (refDigestHex != got) {
      std::fprintf(stderr, "FAIL: digest mismatch got=%s want=%s\n", got, refDigestHex.c_str());
      return 1;
    }
  }

  std::printf("SUMMARY precision=%s grid_tier=%s exp_tier=%s words=%zu DIFFS=%llu digest=%016llx %s\n",
              kPrecisionLabel, of3::detail::simdTier(), of3::detail::expSimdTier(),
              recorded.size(), (unsigned long long)extDiffs, (unsigned long long)digest,
              extDiffs == 0 ? "PASS" : "FAIL");
  return extDiffs == 0 ? 0 : 1;
}

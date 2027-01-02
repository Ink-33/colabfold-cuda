// Standalone CPU regression for af3/src/sampler_pdb.cuh template slot parsing, tail slicing, and chain chars.
// g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -Iaf3/src tests/af3_sampler_pdb_test.cpp -o /tmp/af3_sampler_pdb_test && /tmp/af3_sampler_pdb_test
#define LF_SAMPLER_PDB_HELPERS_ONLY
#include "sampler_pdb.cuh"
#include <cfloat>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

static void refWriteFallbackPdbToFile(FILE* f, int n, int dense, const int* aatype, const int* names,
                                      const int* elem, const float* mask, const int* chain, const int* resIdx,
                                      bool ownIds, const std::vector<std::string>& chainLabels,
                                      const std::vector<float>& x, const float* bfactors,
                                      std::vector<size_t>& order) {
  static const char* RES[20] = {"ALA", "ARG", "ASN", "ASP", "CYS", "GLN", "GLU", "GLY", "HIS", "ILE",
                                "LEU", "LYS", "MET", "PHE", "PRO", "SER", "THR", "TRP", "TYR", "VAL"};
  static const char* ELEM[] = {"X", "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne", "Na", "Mg", "Al", "Si",
                               "P", "S", "Cl"};
  int serial = 1;
  for (int t = 0; t < n; ++t) {
    for (int a = 0; a < dense; ++a) {
      size_t i = (size_t)t * (size_t)dense + (size_t)a;
      if (!mask[i]) continue;
      order.push_back(i);
      char name[5] = {0};
      for (int k = 0; k < 4; ++k) {
        int c = names[i * 4 + k];
        name[k] = c > 0 ? (char)(c + 32) : 0;
      }
      int z = elem[i];
      const char* el = z >= 0 && z < 18 ? ELEM[z] : "X";
      const char* res = aatype[t] >= 0 && aatype[t] < 20 ? RES[aatype[t]] : "UNK";
      std::fprintf(f, "ATOM  %5d %-4s %3s %c%4d    %8.3f%8.3f%8.3f%6.2f%6.2f          %2s\n", serial++ % 100000,
                   std::strlen(name) < 4 ? (std::string(" ") + name).c_str() : name, res,
                   pdbChainChar(chain[t], ownIds, chainLabels), resIdx[t], x[i * 3], x[i * 3 + 1], x[i * 3 + 2],
                   1.0, bfactors ? bfactors[i] : 0.0, el);
    }
  }
  std::fprintf(f, "END\n");
}

static std::string refFormatFallbackPdb(int n, int dense, const int* aatype, const int* names, const int* elem,
                                        const float* mask, const int* chain, const int* resIdx, bool ownIds,
                                        const std::vector<std::string>& chainLabels, const std::vector<float>& x,
                                        const float* bfactors, std::vector<size_t>& order) {
  FILE* f = std::tmpfile();
  if (!f) std::abort();
  refWriteFallbackPdbToFile(f, n, dense, aatype, names, elem, mask, chain, resIdx, ownIds, chainLabels, x, bfactors,
                            order);
  std::rewind(f);
  std::string out;
  char buf[4096];
  for (size_t nr; (nr = std::fread(buf, 1, sizeof(buf), f)) > 0;) out.append(buf, nr);
  std::fclose(f);
  return out;
}

static std::string makeAtomLine(const std::string& xField, const std::string& rest = "   0.000   0.000  1.00  0.00           C") {
  // 30-char prefix (cols 0..29) + xField + rest
  return "ATOM      1  CA  ALA A   1    " + xField + rest;
}

int main(int argc, char** argv) {
  int failures = 0;

  // 1. Valid template slots (plain integer, fixed decimal, and spilled >99999).
  {
    const std::string l1 = makeAtomLine("     0.0");
    size_t slot = 999;
    if (!parseTemplateSlot(l1, templateSpill(l1), slot) || slot != 0) {
      std::fprintf(stderr, "FAIL valid slot 0\n");
      ++failures;
    }
    const std::string l2 = makeAtomLine("   123.0");
    if (!parseTemplateSlot(l2, templateSpill(l2), slot) || slot != 123) {
      std::fprintf(stderr, "FAIL valid slot 123\n");
      ++failures;
    }
    const std::string l3 = makeAtomLine("123456.000");
    if (templateSpill(l3) != 2 || !parseTemplateSlot(l3, templateSpill(l3), slot) || slot != 123456) {
      std::fprintf(stderr, "FAIL valid spilled slot 123456\n");
      ++failures;
    }
  }

  // 2. Non-finite, negative, out-of-range, blank, and trailing-garbage slots must be rejected (never UB in llround).
  if (templateSpill(makeAtomLine("        ")) != 0) {
    std::fprintf(stderr, "FAIL blank x-column spilled into y-column\n");
    ++failures;
  }
  for (const char* bad : {"     NaN", "     inf", "    -inf", "    -1.0", "    -0.4", "    -0.0", "   1e30 ", "   12abc", "        "}) {
    const std::string l = makeAtomLine(bad);
    size_t slot = 777;
    if (parseTemplateSlot(l, templateSpill(l), slot)) {
      std::fprintf(stderr, "FAIL bad slot '%s' was accepted as %zu\n", bad, slot);
      ++failures;
    }
  }

  // 3. templateFrameTail must not throw std::out_of_range when 54 + spill > line.size().
  {
    // 30-char prefix + 36 digits = 66-char ATOM line; templateSpill == 28, so 54 + 28 == 82 > 66.
    const std::string shortSpill = "ATOM      1  CA  ALA A   1    " + std::string(36, '1');
    if (shortSpill.size() != 66 || templateSpill(shortSpill) != 28) {
      std::fprintf(stderr, "FAIL unexpected setup for shortSpill\n");
      ++failures;
    }
    if (!templateFrameTail(shortSpill).empty()) {
      std::fprintf(stderr, "FAIL shortSpill expected empty tail\n");
      ++failures;
    }
    // Normal line keeps its exact tail from column 54 + spill.
    const std::string normal = makeAtomLine("   123.0", "   0.000   0.000  1.00 95.00           C");
    if (templateFrameTail(normal) != "  1.00 95.00           C") {
      std::fprintf(stderr, "FAIL normal tail mismatch: '%s'\n", templateFrameTail(normal).c_str());
      ++failures;
    }
  }

  // 4. pdbChainChar must not index before the chain table when asym <= 0.
  {
    const std::vector<std::string> noNames;
    if (pdbChainChar(0, false, noNames) != 'A' || pdbChainChar(-1, false, noNames) != 'A' ||
        pdbChainChar(-100, false, noNames) != 'A') {
      std::fprintf(stderr, "FAIL pdbChainChar non-positive asym\n");
      ++failures;
    }
    if (pdbChainChar(1, false, noNames) != 'A' || pdbChainChar(26, false, noNames) != 'Z' ||
        pdbChainChar(27, false, noNames) != 'a' || pdbChainChar(62, false, noNames) != '9' ||
        pdbChainChar(63, false, noNames) != 'A') {
      std::fprintf(stderr, "FAIL pdbChainChar positive asym mapping\n");
      ++failures;
    }
    const std::vector<std::string> own = {"X", "Y", ""};
    if (pdbChainChar(1, true, own) != 'X' || pdbChainChar(2, true, own) != 'Y' ||
        pdbChainChar(3, true, own) != 'C' || pdbChainChar(0, true, own) != 'A') {
      std::fprintf(stderr, "FAIL pdbChainChar ownIds mapping\n");
      ++failures;
    }
  }

  // 5. formatFallbackPdb parity against independent fprintf reference across all atom name lengths
  //    (0..4 including embedded NUL), all 21 residues, all 18+ elements, >62 chains, serial wrap >99999,
  //    null/non-null bfactors, and extreme floats (-0.0, ties, NaN, +/-Inf, +/-FLT_MAX).
  {
    const int n = 80, dense = 24;
    const size_t total = (size_t)n * (size_t)dense;
    std::vector<int> aatype(n), chain(n), resIdx(n), names(total * 4, 0), elem(total, 0);
    std::vector<float> mask(total, 0.0f), x(total * 3, 0.0f), bf(total, 0.0f);
    std::mt19937 rng(2027);
    std::uniform_real_distribution<float> cdist(-500.0f, 500.0f);
    std::uniform_real_distribution<float> bdist(0.0f, 100.0f);
    const char* sampleNames[] = {"", "N", "CA", "CG1", "HD21", "OXT"};
    size_t live = 0;
    for (int t = 0; t < n; ++t) {
      aatype[t] = (t == 0) ? -1 : (t == 1) ? 20 : (t % 20);
      chain[t] = t - 2;  // exercises <=0, 1..62, >62
      resIdx[t] = (t == 0) ? -123 : (t == 1) ? 12345 : t + 1;
      for (int a = 0; a < dense; ++a) {
        const size_t i = (size_t)t * (size_t)dense + (size_t)a;
        if (a < 10) {
          mask[i] = 1.0f;
          ++live;
          const char* nm = sampleNames[(t + a) % 6];
          for (int k = 0; k < 4 && nm[k]; ++k) names[i * 4 + k] = (int)(unsigned char)nm[k] - 32;
          if ((t + a) % 13 == 0) { names[i * 4 + 0] = 0; names[i * 4 + 1] = 'C' - 32; }  // embedded NUL
          elem[i] = (int)((t + a) % 20) - 1;  // exercises -1, 0..17, 18
          x[i * 3 + 0] = cdist(rng);
          x[i * 3 + 1] = cdist(rng);
          x[i * 3 + 2] = cdist(rng);
          bf[i] = bdist(rng);
        }
      }
    }
    // Inject extreme floats on live slots 0..3
    x[0] = -0.0f; x[1] = 0.0005f; x[2] = -0.0015f; bf[0] = -0.0f;
    x[3] = FLT_MAX; x[4] = -FLT_MAX; x[5] = 1e20f; bf[1] = 99.995f;
    x[6] = std::numeric_limits<float>::infinity();
    x[7] = -std::numeric_limits<float>::infinity();
    x[8] = std::numeric_limits<float>::quiet_NaN();
    bf[2] = std::numeric_limits<float>::quiet_NaN();

    const std::vector<std::string> noNames;
    std::vector<size_t> refOrd, gotOrd;
    const std::string ref1 = refFormatFallbackPdb(n, dense, aatype.data(), names.data(), elem.data(), mask.data(),
                                                  chain.data(), resIdx.data(), false, noNames, x, bf.data(), refOrd);
    const std::string got1 = formatFallbackPdb(n, dense, live, aatype.data(), names.data(), elem.data(), mask.data(),
                                               chain.data(), resIdx.data(), false, noNames, x, bf.data(), gotOrd);
    if (got1 != ref1 || gotOrd != refOrd) {
      std::fprintf(stderr, "FAIL formatFallbackPdb mismatch (with bfactors)\n");
      ++failures;
    }

    // Also test null bfactors and ownIds=true
    const std::vector<std::string> own = {"A", "B", "Z"};
    refOrd.clear(); gotOrd.clear();
    const std::string ref2 = refFormatFallbackPdb(n, dense, aatype.data(), names.data(), elem.data(), mask.data(),
                                                  chain.data(), resIdx.data(), true, own, x, nullptr, refOrd);
    const std::string got2 = formatFallbackPdb(n, dense, live, aatype.data(), names.data(), elem.data(), mask.data(),
                                               chain.data(), resIdx.data(), true, own, x, nullptr, gotOrd);
    if (got2 != ref2 || gotOrd != refOrd) {
      std::fprintf(stderr, "FAIL formatFallbackPdb mismatch (null bfactors / ownIds)\n");
      ++failures;
    }

    // Verify non-default rounding mode (FE_UPWARD) falls back cleanly to snprintf parity
    {
      const int prevRound = std::fegetround();
      if (std::fesetround(FE_UPWARD) == 0) {
        const std::vector<int> raa = {0}, rch = {1}, rri = {1}, rnm = {'C' - 32, 'A' - 32, 0, 0}, rel = {6};
        const std::vector<float> rm = {1.0f}, rx = {1.2341f, -1.2341f, 0.0001f}, rbf = {1.2341f};
        refOrd.clear(); gotOrd.clear();
        const std::string rr = refFormatFallbackPdb(1, 1, raa.data(), rnm.data(), rel.data(), rm.data(),
                                                    rch.data(), rri.data(), false, noNames, rx, rbf.data(), refOrd);
        const std::string rg = formatFallbackPdb(1, 1, 1, raa.data(), rnm.data(), rel.data(), rm.data(),
                                                 rch.data(), rri.data(), false, noNames, rx, rbf.data(), gotOrd);
        std::fesetround(prevRound);
        if (rg != rr || gotOrd != refOrd) {
          std::fprintf(stderr, "FAIL formatFallbackPdb FE_UPWARD rounding mismatch\n");
          ++failures;
        }
      }
    }

    // Verify 100,000+ serial wrapping
    {
      const int wn = 5000, wd = 21;  // 105,000 live atoms -> wraps 100,000
      const size_t wtot = (size_t)wn * (size_t)wd;
      std::vector<int> waa(wn, 0), wch(wn, 1), wri(wn, 1), wnm(wtot * 4, 0), wel(wtot, 6);
      std::vector<float> wm(wtot, 1.0f), wx(wtot * 3, 1.25f);
      for (size_t i = 0; i < wtot; ++i) { wnm[i * 4] = 'C' - 32; wnm[i * 4 + 1] = 'A' - 32; }
      refOrd.clear(); gotOrd.clear();
      const std::string wr = refFormatFallbackPdb(wn, wd, waa.data(), wnm.data(), wel.data(), wm.data(),
                                                  wch.data(), wri.data(), false, noNames, wx, nullptr, refOrd);
      const std::string wg = formatFallbackPdb(wn, wd, wtot, waa.data(), wnm.data(), wel.data(), wm.data(),
                                               wch.data(), wri.data(), false, noNames, wx, nullptr, gotOrd);
      if (wg != wr || gotOrd != refOrd) {
        std::fprintf(stderr, "FAIL formatFallbackPdb serial wrap mismatch\n");
        ++failures;
      }
    }
  }

  if (failures) return 1;

  if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
    const int bn = 1000, bd = 24;
    const size_t btot = (size_t)bn * (size_t)bd;
    std::vector<int> baa(bn), bch(bn), bri(bn), bnm(btot * 4, 0), bel(btot, 6);
    std::vector<float> bm(btot, 0.0f), bx(btot * 3), bbf(btot);
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> cdist(-200.0f, 200.0f);
    std::uniform_real_distribution<float> bdist(20.0f, 99.0f);
    size_t blive = 0;
    for (int t = 0; t < bn; ++t) {
      baa[t] = t % 20; bch[t] = 1 + t / 500; bri[t] = (t % 500) + 1;
      for (int a = 0; a < 10; ++a) {  // 10,000 live atoms
        const size_t i = (size_t)t * (size_t)bd + (size_t)a;
        bm[i] = 1.0f; ++blive;
        bnm[i * 4] = 'C' - 32; bnm[i * 4 + 1] = 'A' - 32;
        bx[i * 3 + 0] = cdist(rng); bx[i * 3 + 1] = cdist(rng); bx[i * 3 + 2] = cdist(rng);
        bbf[i] = bdist(rng);
      }
    }
    const std::vector<std::string> noNames;
    const int reps = 50;
    size_t rCount = 0, gCount = 0;
    auto t0 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps; ++r) {
      FILE* f = std::tmpfile();
      if (!f) std::abort();
      std::vector<size_t> ord;
      refWriteFallbackPdbToFile(f, bn, bd, baa.data(), bnm.data(), bel.data(), bm.data(),
                                bch.data(), bri.data(), false, noNames, bx, bbf.data(), ord);
      rCount += ord.size();
      std::fclose(f);
    }
    auto t1 = std::chrono::steady_clock::now();
    for (int r = 0; r < reps; ++r) {
      FILE* f = std::tmpfile();
      if (!f) std::abort();
      std::vector<size_t> ord;
      const std::string s = formatFallbackPdb(bn, bd, blive, baa.data(), bnm.data(), bel.data(), bm.data(),
                                              bch.data(), bri.data(), false, noNames, bx, bbf.data(), ord);
      if (std::fwrite(s.data(), 1, s.size(), f) != s.size()) std::abort();
      gCount += ord.size();
      std::fclose(f);
    }
    auto t2 = std::chrono::steady_clock::now();
    if (rCount != gCount) std::abort();
    const double refMs = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double gotMs = std::chrono::duration<double, std::milli>(t2 - t1).count();
    std::printf("BENCH writeFallbackPdb(10000 atoms x %d, equivalent tmpfile I/O): baseline=%.2f ms, opt=%.2f ms, speedup=%.2fx\n",
                reps, refMs, gotMs, refMs / gotMs);
  }

  std::puts("PASS af3_sampler_pdb_test");
  return 0;
}

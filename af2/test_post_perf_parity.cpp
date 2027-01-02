// Standalone 0-ULP / byte-for-byte parity & 7-round interleaved ABBA benchmark for af2/src/af2_post.cuh.
// Compile & run:
//   c++ -std=c++17 -O3 -ffp-contract=off -Wall -Wextra -Werror -I. af2/test_post_perf_parity.cpp -o /tmp/af2_post_build_test && /tmp/af2_post_build_test

#include "af2/src/af2_post.cuh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include <sys/stat.h>
#include <unistd.h>

namespace {

struct SplitMix64 {
  uint64_t state;
  explicit SplitMix64(uint64_t seed) noexcept : state(seed) {}
  uint64_t nextU64() noexcept {
    uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }
  uint32_t nextU32() noexcept { return (uint32_t)(nextU64() >> 32); }
  float nextUniform(float lo, float hi) noexcept {
    const double u = (double)(nextU64() >> 11) * (1.0 / 9007199254740992.0);
    return (float)(lo + (hi - lo) * u);
  }
};

struct TempDirGuard {
  std::string dir;
  explicit TempDirGuard(const char* prefix) {
    char tmpl[128];
    std::snprintf(tmpl, sizeof tmpl, "/tmp/af2_post_build_%s_%ld_XXXXXX", prefix, (long)::getpid());
    char* made = ::mkdtemp(tmpl);
    if (!made) throw std::runtime_error("mkdtemp failed");
    dir = made;
  }
  ~TempDirGuard() { cleanup(); }
  void removeFileIfExists(const std::string& p) const noexcept { ::unlink(p.c_str()); }
  void cleanup() noexcept {
    if (!dir.empty()) {
      ::rmdir(dir.c_str());
      dir.clear();
    }
  }
};

static std::string readFileBytes(const std::string& path) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) throw std::runtime_error("cannot read " + path);
  std::string out;
  char buf[65536];
  for (;;) {
    const size_t n = std::fread(buf, 1, sizeof buf, f);
    if (n > 0) out.append(buf, n);
    if (n < sizeof buf) break;
  }
  std::fclose(f);
  return out;
}

static FILE* openChecked(const std::string& path) {
  FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) throw std::runtime_error("cannot open for write: " + path);
  return f;
}

static void closeChecked(FILE* f, const std::string& path) {
  if (std::ferror(f) != 0 || std::fclose(f) != 0) {
    throw std::runtime_error("error closing " + path);
  }
}

// ============================================================================
// Verbatim Reference Oracles from af2/src/af2.cu
// ============================================================================

#if defined(__GNUC__) && !defined(__clang__)
__attribute__((noinline, optimize("O3", "fp-contract=off")))
#elif defined(__clang__)
__attribute__((noinline))
#endif
static double refCaPairChange(const std::vector<float>& a, const std::vector<float>& b,
                              const std::vector<float>& mask, int L) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  double sum = 0, weights = 0;
  for (int i = 0; i < L; ++i)
    for (int j = 0; j < L; ++j) {
      double w = (double)mask[i] * mask[j];
      if (w == 0) continue;
      double pa = 0, pb = 0;
      for (int x = 0; x < 3; ++x) {
        double da = a[((size_t)i * 37 + 1) * 3 + x] - a[((size_t)j * 37 + 1) * 3 + x];
        double db = b[((size_t)i * 37 + 1) * 3 + x] - b[((size_t)j * 37 + 1) * 3 + x];
        pa += da * da; pb += db * db;
      }
      double d = std::sqrt(pa) - std::sqrt(pb);
      sum += d * d * w; weights += w;
    }
  return std::sqrt(sum / weights + 1e-8);
}

static char refPdbChain(int k) {
  static const char CHAINS[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
  const int m = k % 62;
  return CHAINS[m < 0 ? m + 62 : m];
}

static void refAppendMatrix2(std::string& j, const float* m, int L) {
  const int parts = L >= 128 ? (int)std::min<unsigned>(8u, std::max<unsigned>(1u, std::thread::hardware_concurrency())) : 1;
  for (const auto& piece : matrixjson::renderParts(m, L, parts)) j += piece;
}

// Verbatim host serialization & summary reduction from af2/src/af2.cu:428-489.
static void refWriteConfidenceFiles(
    const std::string& pdb, const std::string& stem, int L, const float* mask37,
    const std::vector<int>& aatype, const std::vector<int>& asym, const std::vector<int>& ri,
    int firstAsym, const std::vector<float>& plddt, const std::vector<float>& contact,
    const std::vector<float>& pae, float ptm, float iptm, double mean,
    const ptm::Chains& cs, const ptm::Layout& chainLayout) {
  auto chainId = [&](int i) {
    return cifPath(pdb) ? chainLabel(asym[i] - firstAsym + 1) : std::string(1, refPdbChain(asym[i] - firstAsym));
  };
  auto matrix = [&](FILE* f, const std::vector<float>& m) {
    std::string j;
    refAppendMatrix2(j, m.empty() ? nullptr : m.data(), m.empty() ? 0 : L);
    std::fwrite(j.data(), 1, j.size(), f);
  };
  FILE* f = openChecked(stem + "_confidences.json");
  std::string chains, values;
  for (int i = 0; i < L; ++i) {
    int aa = std::min(std::max(aatype[i], 0), 20);
    for (int a = 0; a < 37; ++a) {
      if (mask37[aa * 37 + a] == 0) continue;
      char v[24];
      std::snprintf(v, sizeof v, "%.2f", plddt[i]);
      chains += std::string(chains.empty() ? "\"" : ", \"") + chainId(i) + "\"";
      values += std::string(values.empty() ? "" : ", ") + v;
    }
  }
  std::fprintf(f, "{\"atom_chain_ids\": [%s],\n \"atom_plddts\": [%s],\n", chains.c_str(), values.c_str());
  if (!contact.empty()) {
    std::fprintf(f, " \"contact_probs\": ");
    matrix(f, contact);
    std::fprintf(f, ",\n");
  }
  std::fprintf(f, " \"pae\": ");
  matrix(f, pae);
  std::fprintf(f, ",\n \"token_chain_ids\": [");
  for (int i = 0; i < L; ++i) std::fprintf(f, "%s\"%s\"", i ? ", " : "", chainId(i).c_str());
  std::fprintf(f, "],\n \"token_res_ids\": [");
  for (int i = 0; i < L; ++i) std::fprintf(f, "%s%d", i ? ", " : "", (int)((uint32_t)ri[i] + 1u));
  std::fprintf(f, "]}\n");
  closeChecked(f, stem + "_confidences.json");

  const int nc = chainLayout.nc();
  auto num = [](FILE* g, double v) {
    if (std::isfinite(v)) std::fprintf(g, "%.4f", v);
    else std::fprintf(g, "null");
  };
  auto list = [&](FILE* g, const char* key, const std::vector<double>& v) {
    std::fprintf(g, "\"%s\": [", key);
    for (int a = 0; a < (int)v.size(); ++a) {
      if (a) std::fprintf(g, ", ");
      num(g, v[a]);
    }
    std::fprintf(g, "], ");
  };
  auto square = [&](FILE* g, const char* key, const std::vector<double>& m) {
    std::fprintf(g, "\"%s\": [", key);
    for (int a = 0; a < nc; ++a) {
      std::fprintf(g, "%s[", a ? ", " : "");
      for (int b = 0; b < nc; ++b) {
        if (b) std::fprintf(g, ", ");
        num(g, m[(size_t)a * nc + b]);
      }
      std::fprintf(g, "]");
    }
    std::fprintf(g, "], ");
  };
  std::vector<double> paeMin((size_t)nc * nc, INFINITY), chainPlddt(nc, 0), count(nc, 0);
  for (int i = 0; i < L; ++i) {
    if (chainLayout.of[i] < 0 || chainLayout.of[i] >= nc) continue;
    chainPlddt[chainLayout.of[i]] += plddt[i];
    count[chainLayout.of[i]] += 1;
    if (pae.empty()) continue;
    for (int j = 0; j < L; ++j) {
      if (chainLayout.of[j] < 0 || chainLayout.of[j] >= nc) continue;
      double& m = paeMin[(size_t)chainLayout.of[i] * nc + chainLayout.of[j]];
      m = std::min(m, (double)pae[(size_t)i * L + j]);
    }
  }
  for (int a = 0; a < nc; ++a) chainPlddt[a] /= count[a];
  f = openChecked(stem + "_summary_confidences.json");
  std::fprintf(f, "{");
  list(f, "chain_ptm", cs.ptm);
  if (nc > 1) list(f, "chain_iptm", cs.iptm);
  square(f, "chain_pair_iptm", cs.pair);
  square(f, "chain_pair_pae_min", paeMin);
  list(f, "chain_plddt", chainPlddt);
  std::fprintf(f, "\"ptm\": %.4f, \"iptm\": %s, \"mean_plddt\": %.2f}\n", ptm,
               std::isfinite(iptm) ? std::to_string(iptm).c_str() : "null", mean);
  closeChecked(f, stem + "_summary_confidences.json");
}

// Verbatim raw confidences JSON oracle from af2/src/af2.cu:2104-2112.
static std::string refFormatRawConfidencesJson(const std::vector<float>& plddt, int L,
                                               const std::vector<float>& pae, size_t pairs,
                                               float ptm, float iptm) {
  std::string j = "{\"plddt\": [";
  char b[48];
  for (int i = 0; i < L; ++i) {
    std::snprintf(b, sizeof b, "%s%.9g", i ? ", " : "", plddt[i]);
    j += b;
  }
  j += "], \"pae\": [";
  for (size_t k = 0; k < pairs; ++k) {
    std::snprintf(b, sizeof b, "%s%.9g", k ? ", " : "", pae[k]);
    j += b;
  }
  std::snprintf(b, sizeof b, "%.9g", ptm);
  j += "], \"ptm\": " + std::string(b) + ", \"iptm\": ";
  std::snprintf(b, sizeof b, "%.9g", iptm);
  j += (std::isfinite(iptm) ? std::string(b) : std::string("null")) + "}\n";
  return j;
}

// ============================================================================
// Assertion helpers
// ============================================================================

static void assertBitExactDouble(double ref, double got, const char* impl, const char* scenario, int L) {
  if (std::memcmp(&ref, &got, sizeof(double)) != 0) {
    uint64_t ur = 0, ug = 0;
    std::memcpy(&ur, &ref, 8);
    std::memcpy(&ug, &got, 8);
    char msg[256];
    std::snprintf(msg, sizeof msg,
                  "0-ULP MISMATCH [%s] scenario='%s' L=%d: ref=%.17g (0x%016llx) vs got=%.17g (0x%016llx)",
                  impl, scenario, L, ref, (unsigned long long)ur, got, (unsigned long long)ug);
    throw std::runtime_error(msg);
  }
}

static void assertByteIdentical(const std::string& ref, const std::string& got, const char* label) {
  if (ref == got) return;
  size_t pos = 0;
  const size_t lim = std::min(ref.size(), got.size());
  while (pos < lim && ref[pos] == got[pos]) ++pos;
  const size_t ctx0 = pos > 24 ? pos - 24 : 0;
  const std::string rSub = ref.substr(ctx0, std::min<size_t>(64, ref.size() - ctx0));
  const std::string gSub = got.substr(ctx0, std::min<size_t>(64, got.size() - ctx0));
  std::ostringstream oss;
  oss << "BYTE MISMATCH [" << label << "] len ref=" << ref.size() << " vs got=" << got.size()
      << " first diff at byte " << pos << "\n  ref: '" << rSub << "'\n  got: '" << gSub << "'";
  throw std::runtime_error(oss.str());
}

// ============================================================================
// 1. caPairChange 0-ULP Verification (AVX-512 vs AVX2 vs Scalar vs Reference)
// ============================================================================

static void checkAllCaPairChangeKernels(const std::vector<float>& a, const std::vector<float>& b,
                                        const std::vector<float>& mask, int L, const char* scenario) {
  const double ref = refCaPairChange(a, b, mask, L);
  const float* ap = a.empty() ? nullptr : a.data();
  const float* bp = b.empty() ? nullptr : b.data();
  const float* mp = mask.empty() ? nullptr : mask.data();

  const double gotScalar = af2_post::caPairChangeScalar(ap, bp, mp, L);
  assertBitExactDouble(ref, gotScalar, "Scalar", scenario, L);

#if LF_AF2_POST_X86 && (defined(__GNUC__) || defined(__clang__))
  if (__builtin_cpu_supports("avx2")) {
    const double gotAvx2 = af2_post::caPairChangeAvx2(ap, bp, mp, L);
    assertBitExactDouble(ref, gotAvx2, "AVX2", scenario, L);
  }
  if (__builtin_cpu_supports("avx512f")) {
    const double gotAvx512 = af2_post::caPairChangeAvx512(ap, bp, mp, L);
    assertBitExactDouble(ref, gotAvx512, "AVX512F", scenario, L);
  }
#endif

  const double gotAuto = af2_post::caPairChange(a, b, mask, L);
  assertBitExactDouble(ref, gotAuto, "AutoDispatch", scenario, L);
}

static size_t runCaPairChangeTests() {
  SplitMix64 rng(0xAF2CA5120001ULL);
  size_t totalChecks = 0;

  const int lengths[] = {0, 1, 2, 7, 8, 9, 15, 16, 17, 63, 64, 65, 384, 1024, 2500};
  for (int L : lengths) {
    const size_t nFloats = (size_t)L * 37u * 3u;
    std::vector<float> a(nFloats), b(nFloats), maskOnes((size_t)L, 1.0f);
    for (size_t k = 0; k < nFloats; ++k) {
      a[k] = rng.nextUniform(-45.0f, 45.0f);
      b[k] = a[k] + rng.nextUniform(-2.5f, 2.5f);
    }
    checkAllCaPairChangeKernels(a, b, maskOnes, L, "all_ones_mask");
    ++totalChecks;

    // Identical a == b
    checkAllCaPairChangeKernels(a, a, maskOnes, L, "identical_a_eq_b");
    ++totalChecks;

    // Mixed fractional & zero mask
    if (L <= 1024) {
      std::vector<float> maskMixed((size_t)L);
      for (int i = 0; i < L; ++i) {
        const uint32_t r = rng.nextU32() % 5u;
        maskMixed[(size_t)i] = (r == 0) ? 0.0f : (r == 1) ? 1.0f : (r == 2) ? 0.5f : (r == 3) ? 1e-20f : 0.375f;
      }
      checkAllCaPairChangeKernels(a, b, maskMixed, L, "mixed_fractional_mask");
      ++totalChecks;
    }
  }

  // Adversarial cases across non-trivial SIMD boundary lengths
  const int advLengths[] = {1, 2, 7, 8, 9, 15, 16, 17, 63, 64, 65};
  for (int L : advLengths) {
    const size_t nFloats = (size_t)L * 37u * 3u;
    std::vector<float> a(nFloats), b(nFloats);
    for (size_t k = 0; k < nFloats; ++k) {
      a[k] = rng.nextUniform(-20.0f, 20.0f);
      b[k] = rng.nextUniform(-20.0f, 20.0f);
    }

    // 1. Masked residues carrying quiet NaN / +Inf / -Inf in a and b across all lane offsets
    {
      std::vector<float> aPoison = a, bPoison = b, mask((size_t)L, 1.0f);
      for (int i = 0; i < L; i += 3) {
        mask[(size_t)i] = (i & 1) ? -0.0f : 0.0f;
        const size_t ca = ((size_t)i * 37u + 1u) * 3u;
        aPoison[ca + 0] = std::numeric_limits<float>::quiet_NaN();
        aPoison[ca + 1] = std::numeric_limits<float>::infinity();
        aPoison[ca + 2] = -std::numeric_limits<float>::infinity();
        bPoison[ca + 0] = -std::numeric_limits<float>::quiet_NaN();
        bPoison[ca + 1] = -std::numeric_limits<float>::infinity();
        bPoison[ca + 2] = std::numeric_limits<float>::quiet_NaN();
      }
      // Also poison non-CA atoms on unmasked residues (stride-111 isolation check)
      for (int i = 0; i < L; ++i) {
        aPoison[((size_t)i * 37u + 0u) * 3u] = std::numeric_limits<float>::quiet_NaN();
        bPoison[((size_t)i * 37u + 2u) * 3u] = std::numeric_limits<float>::infinity();
      }
      checkAllCaPairChangeKernels(aPoison, bPoison, mask, L, "masked_nan_inf_poison");
      ++totalChecks;
    }

    // 2. Single masked lane sweep (lane 0..min(L-1, 16)) with NaN/Inf at that exact lane
    for (int bad = 0; bad < std::min(L, 17); ++bad) {
      std::vector<float> aP = a, bP = b, mask((size_t)L, 0.5f);
      mask[(size_t)bad] = 0.0f;
      const size_t ca = ((size_t)bad * 37u + 1u) * 3u;
      aP[ca] = std::numeric_limits<float>::quiet_NaN();
      bP[ca + 1] = std::numeric_limits<float>::infinity();
      checkAllCaPairChangeKernels(aP, bP, mask, L, "single_lane_masked_nan");
      ++totalChecks;
    }

    // 3. Zero weights (all mask == 0.0f and -0.0f)
    {
      std::vector<float> zeroMask((size_t)L, 0.0f);
      for (int i = 1; i < L; i += 2) zeroMask[(size_t)i] = -0.0f;
      checkAllCaPairChangeKernels(a, b, zeroMask, L, "zero_weights");
      ++totalChecks;
    }

    // 4. Tiny fractional masks (1e-20f) & subnormal coordinates
    {
      std::vector<float> aSub(nFloats), bSub(nFloats), tinyMask((size_t)L, 1e-20f);
      const float dmin = std::numeric_limits<float>::denorm_min();
      for (int i = 0; i < L; ++i) {
        const size_t ca = ((size_t)i * 37u + 1u) * 3u;
        aSub[ca + 0] = (float)(i + 1) * dmin;
        aSub[ca + 1] = -(float)(i * 3 + 1) * 1e-40f;
        aSub[ca + 2] = (float)(i + 2) * 1e-38f;
        bSub[ca + 0] = (float)(i * 2 + 1) * dmin;
        bSub[ca + 1] = (float)(i + 5) * 1e-40f;
        bSub[ca + 2] = -(float)(i + 1) * 1e-38f;
      }
      checkAllCaPairChangeKernels(aSub, bSub, tinyMask, L, "subnormal_coords_tiny_mask");
      ++totalChecks;
    }

    // 5. Large coordinates (1e5f)
    {
      std::vector<float> aBig(nFloats, 0.f), bBig(nFloats, 0.f), mask((size_t)L, 1.0f);
      for (int i = 0; i < L; ++i) {
        const size_t ca = ((size_t)i * 37u + 1u) * 3u;
        aBig[ca + 0] = 1e5f + rng.nextUniform(-50.0f, 50.0f);
        aBig[ca + 1] = -1e5f + rng.nextUniform(-50.0f, 50.0f);
        aBig[ca + 2] = 0.75e5f + rng.nextUniform(-50.0f, 50.0f);
        bBig[ca + 0] = aBig[ca + 0] + rng.nextUniform(-3.0f, 3.0f);
        bBig[ca + 1] = aBig[ca + 1] + rng.nextUniform(-3.0f, 3.0f);
        bBig[ca + 2] = aBig[ca + 2] + rng.nextUniform(-3.0f, 3.0f);
      }
      checkAllCaPairChangeKernels(aBig, bBig, mask, L, "large_coords_1e5");
      ++totalChecks;
    }
  }
  return totalChecks;
}

// ============================================================================
// 2. Exhaustive formatFixed2 == snprintf("%.2f") Sweep (250,000+ floats)
// ============================================================================

static void verifyOneFixed2(float fv) {
  char ref[24], got[24];
  std::snprintf(ref, sizeof ref, "%.2f", fv);
  const size_t n = af2_post::formatFixed2(got, fv);
  if (n != std::strlen(ref) || std::memcmp(ref, got, n + 1) != 0) {
    uint32_t bits = 0;
    std::memcpy(&bits, &fv, 4);
    char msg[256];
    std::snprintf(msg, sizeof msg, "formatFixed2 MISMATCH bits=0x%08x (%.9g): snprintf='%s' vs got='%s' (len=%zu)",
                  bits, (double)fv, ref, got, n);
    throw std::runtime_error(msg);
  }
}

static size_t runFormatFixed2Tests() {
  size_t tested = 0;
  auto check = [&](float v) {
    verifyOneFixed2(v);
    ++tested;
  };

  // Special IEEE-754 bit patterns
  check(0.0f);
  check(-0.0f);
  check(std::numeric_limits<float>::quiet_NaN());
  check(-std::numeric_limits<float>::quiet_NaN());
  check(std::numeric_limits<float>::infinity());
  check(-std::numeric_limits<float>::infinity());
  check(std::numeric_limits<float>::denorm_min());
  check(-std::numeric_limits<float>::denorm_min());
  check(std::numeric_limits<float>::min());
  check(-std::numeric_limits<float>::min());
  check(std::numeric_limits<float>::max());
  check(-std::numeric_limits<float>::max());

  // Half-way ties & ULP neighborhoods across [-250, 250] and around 99.99 / 100.00 / 1e6
  for (int k = -25000; k <= 25000; ++k) {
    const float tie = (float)k * 0.005f;
    check(tie);
    check(std::nextafter(tie, INFINITY));
    check(std::nextafter(tie, -INFINITY));
  }
  const float anchors[] = {-1e7f, -1e6f, -999999.995f, -100.005f, -99.995f, -99.99f, -99.985f,
                           -0.005f, -0.0049999f, -0.001f, -1e-9f, 1e-9f, 0.001f, 0.0049999f,
                           0.005f, 9.995f, 10.00f, 99.985f, 99.99f, 99.995f, 100.00f, 100.005f,
                           999999.995f, 1e6f, 1e7f, 1e15f, 1e25f, 1e30f, -1e30f};
  for (float a : anchors) {
    float v = a;
    for (int step = 0; step < 32; ++step) v = std::nextafter(v, -INFINITY);
    for (int step = 0; step < 65; ++step) {
      check(v);
      v = std::nextafter(v, INFINITY);
    }
  }

  // 150,000 random bit patterns + uniform pLDDT/PAE range floats
  SplitMix64 rng(0xF1CED2002027ULL);
  for (int i = 0; i < 100000; ++i) {
    const uint32_t bits = rng.nextU32();
    float fv = 0.f;
    std::memcpy(&fv, &bits, 4);
    check(fv);
  }
  for (int i = 0; i < 50000; ++i) {
    check(rng.nextUniform(-150.0f, 150.0f));
  }
  return tested;
}

// ============================================================================
// 3. writeConfidences / summary_confidences / raw_confidences Byte-Exact Parity
// ============================================================================

static std::vector<float> makeStandardMask37() {
  // Realistic 21 x 37 heavy-atom mask (GLY=4 atoms, ALA=5, TRP=14, UNK=3, etc.)
  std::vector<float> m(21u * 37u, 0.0f);
  const int counts[21] = {5, 11, 8, 8, 6, 9, 9, 4, 10, 8, 8, 9, 8, 11, 7, 6, 7, 14, 12, 7, 3};
  for (int aa = 0; aa < 21; ++aa) {
    for (int k = 0; k < counts[aa]; ++k) {
      m[(size_t)aa * 37u + (size_t)((k * 3) % 37)] = 1.0f;
    }
    m[(size_t)aa * 37u + 1u] = 1.0f;  // ensure CA present
  }
  return m;
}

struct ConfScenario {
  std::string name;
  bool isCif;
  int L;
  std::vector<float> mask37;
  std::vector<int> aatype;
  std::vector<int> asym;
  std::vector<int> ri;
  int firstAsym;
  std::vector<float> plddt;
  std::vector<float> contact;
  std::vector<float> pae;
  float ptm;
  float iptm;
  double mean;
  ptm::Chains cs;
  ptm::Layout layout;
};

static ConfScenario makeScenario(SplitMix64& rng, const std::string& name, int L, int nc,
                                 bool isCif, bool interleavedAsym, bool hasContact, bool hasPae,
                                 bool finiteIptm, bool adversarialFloats, bool missingAtomsMask) {
  ConfScenario sc;
  sc.name = name;
  sc.isCif = isCif;
  sc.L = L;
  sc.mask37 = makeStandardMask37();
  if (missingAtomsMask) {
    // Zero out all atoms for aa=4 (CYS) and aa=20 (UNK) to test 0-atom residue handling
    for (int a = 0; a < 37; ++a) {
      sc.mask37[4u * 37u + (size_t)a] = 0.0f;
      sc.mask37[20u * 37u + (size_t)a] = 0.0f;
    }
  }

  sc.aatype.resize((size_t)L);
  sc.asym.resize((size_t)L);
  sc.ri.resize((size_t)L);
  sc.plddt.resize((size_t)L);

  const int baseAsym = 10;
  for (int i = 0; i < L; ++i) {
    if (missingAtomsMask && (i % 11 == 0)) {
      sc.aatype[(size_t)i] = (i % 22 == 0) ? -3 : 42;  // out-of-bounds aatype clamping check
    } else {
      sc.aatype[(size_t)i] = (int)(rng.nextU32() % 21u);
    }
    int c = 0;
    if (nc > 0) {
      c = interleavedAsym ? ((i * 7 + i / 3) % nc) : std::min(nc - 1, (i * nc) / std::max(L, 1));
    }
    sc.asym[(size_t)i] = baseAsym + c;
    sc.ri[(size_t)i] = (i % 19 == 0) ? -1 : i;
    sc.plddt[(size_t)i] = rng.nextUniform(20.0f, 99.98f);
  }
  if (adversarialFloats && L > 0) {
    const float tricky[] = {0.0f, -0.0f, -0.001f, 0.125f, 0.375f, 1.005f, 99.985f, 99.99f, 99.995f,
                            100.0f, -12.345f, 1e6f, -1e6f, 1e12f, 1e30f,
                            std::numeric_limits<float>::quiet_NaN(),
                            -std::numeric_limits<float>::quiet_NaN(),
                            std::numeric_limits<float>::infinity(),
                            -std::numeric_limits<float>::infinity()};
    const size_t nt = sizeof(tricky) / sizeof(tricky[0]);
    for (size_t k = 0; k < nt && (int)k < L; ++k) sc.plddt[k] = tricky[k];
  }

  sc.firstAsym = L > 0 ? *std::min_element(sc.asym.begin(), sc.asym.end()) : 0;
  sc.layout = ptm::layout(L > 0 ? sc.asym.data() : nullptr, nullptr, L);
  const int realNc = sc.layout.nc();

  const size_t pairs = (size_t)L * (size_t)L;
  if (hasContact && L > 0) {
    sc.contact.resize(pairs);
    for (size_t k = 0; k < pairs; ++k) sc.contact[k] = rng.nextUniform(0.0f, 1.0f);
    if (adversarialFloats && pairs >= 8) {
      sc.contact[0] = -0.0f;
      sc.contact[1] = 0.125f;
      sc.contact[2] = std::numeric_limits<float>::quiet_NaN();
      sc.contact[3] = std::numeric_limits<float>::infinity();
      sc.contact[4] = -5.555f;
      sc.contact[5] = 100.0f;
    }
  }
  if (hasPae && L > 0) {
    sc.pae.resize(pairs);
    for (size_t k = 0; k < pairs; ++k) sc.pae[k] = rng.nextUniform(0.25f, 31.75f);
    if (adversarialFloats) {
      // Inject NaNs across all 16 SIMD lane offsets, plus [+0.0f, -0.0f] and [-0.0f, +0.0f] tie pairs
      for (size_t k = 0; k < pairs; k += 17) {
        sc.pae[k] = std::numeric_limits<float>::quiet_NaN();
      }
      if (pairs >= 40) {
        sc.pae[3] = -0.0f;
        sc.pae[19] = +0.0f;
        sc.pae[pairs - 5] = +0.0f;
        sc.pae[pairs - 2] = -0.0f;
        sc.pae[7] = 99.99f;
        sc.pae[8] = 100.005f;
        sc.pae[9] = -12.375f;
        sc.pae[10] = std::numeric_limits<float>::infinity();
      }
    }
  }

  sc.ptm = 0.8423f;
  sc.iptm = finiteIptm ? 0.7619f : std::numeric_limits<float>::quiet_NaN();
  double m = 0.0;
  for (float v : sc.plddt) {
    if (std::isfinite(v)) m += v;
  }
  sc.mean = L > 0 ? m / (double)L : 0.0;

  sc.cs.ptm.resize((size_t)realNc);
  sc.cs.iptm.resize((size_t)realNc);
  sc.cs.pair.resize((size_t)realNc * (size_t)realNc);
  for (int a = 0; a < realNc; ++a) {
    sc.cs.ptm[(size_t)a] = (adversarialFloats && a == realNc - 1) ? NAN : 0.75 + 0.01 * a;
    sc.cs.iptm[(size_t)a] = (realNc > 1 && !(adversarialFloats && a == 0)) ? (0.65 + 0.01 * a) : NAN;
    for (int b = 0; b < realNc; ++b) {
      sc.cs.pair[(size_t)a * (size_t)realNc + (size_t)b] =
          (adversarialFloats && ((a + b) % 5 == 0)) ? NAN : (0.55 + 0.02 * ((a + b) % 10));
    }
  }
  return sc;
}

static size_t runConfidenceParityTests(const TempDirGuard& tmpDir) {
  SplitMix64 rng(0xC0FFEE991234ULL);
  std::vector<ConfScenario> scenarios;

  // Monomer (nc=1), 2-chain (nc=2), 10-chain (nc=10), 65-chain (nc=65, PDB wrap + CIF AA/AB),
  // interleaved/non-contiguous asymId, missing atoms, contact empty vs present, PAE empty vs present,
  // iptm finite vs NaN, adversarial floats (NaN/-0.0f/ties/out-of-range), PDB vs CIF.
  scenarios.push_back(makeScenario(rng, "monomer_pdb_contact", 65, 1, false, false, true, true, false, false, false));
  scenarios.push_back(makeScenario(rng, "monomer_cif_nocontact", 65, 1, true, false, false, true, false, false, false));
  scenarios.push_back(makeScenario(rng, "dimer_pdb_iptm", 131, 2, false, false, true, true, true, false, false));
  scenarios.push_back(makeScenario(rng, "dimer_cif_nan_iptm", 129, 2, true, false, false, true, false, true, false));
  scenarios.push_back(makeScenario(rng, "ten_chain_pdb", 173, 10, false, false, true, true, true, true, true));
  scenarios.push_back(makeScenario(rng, "ten_chain_cif", 173, 10, true, false, false, true, true, true, true));
  scenarios.push_back(makeScenario(rng, "many_chain_65_pdb", 140, 65, false, false, false, true, true, false, false));
  scenarios.push_back(makeScenario(rng, "many_chain_65_cif", 140, 65, true, false, false, true, true, false, false));
  scenarios.push_back(makeScenario(rng, "interleaved_asym_pdb", 97, 4, false, true, true, true, true, true, true));
  scenarios.push_back(makeScenario(rng, "interleaved_asym_cif", 97, 4, true, true, false, true, false, true, true));
  scenarios.push_back(makeScenario(rng, "no_pae_hasPae_false", 49, 2, false, false, false, false, false, false, true));
  scenarios.push_back(makeScenario(rng, "multithread_matrix_260", 260, 3, false, false, true, true, true, true, false));
  scenarios.push_back(makeScenario(rng, "small_L1", 1, 1, false, false, true, true, false, true, false));

  // Short inputs whose matrix outgrows the first buffer: the bytes written so far must survive (AVX-512 path).
  for (int L : {2, 3, 7, 16, 17, 23}) {
    ConfScenario c = makeScenario(rng, "short_constant_L" + std::to_string(L), L, 1, false, false, true, true, false, false, false);
    std::fill(c.pae.begin(), c.pae.end(), 20.0f);
    std::fill(c.contact.begin(), c.contact.end(), 0.5f);
    scenarios.push_back(std::move(c));
  }

  // Explicit signed-zero order tests for chain_pair_pae_min ([+0.0, -0.0] vs [-0.0, +0.0])
  {
    ConfScenario zPosFirst = makeScenario(rng, "zero_sign_pos_first", 35, 2, false, false, false, true, true, false, false);
    zPosFirst.pae[2] = +0.0f;
    zPosFirst.pae[19] = -0.0f;
    scenarios.push_back(std::move(zPosFirst));

    ConfScenario zNegFirst = makeScenario(rng, "zero_sign_neg_first", 35, 2, false, false, false, true, true, false, false);
    zNegFirst.pae[2] = -0.0f;
    zNegFirst.pae[19] = +0.0f;
    scenarios.push_back(std::move(zNegFirst));

    ConfScenario allNanPae = makeScenario(rng, "all_nan_pae", 33, 2, false, false, false, true, false, false, false);
    std::fill(allNanPae.pae.begin(), allNanPae.pae.end(), std::numeric_limits<float>::quiet_NaN());
    scenarios.push_back(std::move(allNanPae));
  }

  const std::string refStem = tmpDir.dir + "/ref";
  const std::string optStem = tmpDir.dir + "/opt";

  for (const auto& sc : scenarios) {
    const std::string pdbName = sc.isCif ? (optStem + ".cif") : (optStem + ".pdb");
    const std::string refPdbName = sc.isCif ? (refStem + ".cif") : (refStem + ".pdb");

    refWriteConfidenceFiles(refPdbName, refStem, sc.L, sc.mask37.data(), sc.aatype, sc.asym, sc.ri,
                            sc.firstAsym, sc.plddt, sc.contact, sc.pae, sc.ptm, sc.iptm, sc.mean,
                            sc.cs, sc.layout);

    af2_post::writeConfidenceFiles(
        pdbName, optStem, sc.L, sc.mask37.data(),
        sc.aatype.empty() ? nullptr : sc.aatype.data(),
        sc.asym.empty() ? nullptr : sc.asym.data(),
        sc.ri.empty() ? nullptr : sc.ri.data(),
        sc.firstAsym,
        sc.plddt.empty() ? nullptr : sc.plddt.data(),
        sc.contact, sc.pae, sc.ptm, sc.iptm, sc.mean, sc.cs, sc.layout, refPdbChain,
        openChecked, closeChecked);

    const std::string refConf = readFileBytes(refStem + "_confidences.json");
    const std::string optConf = readFileBytes(optStem + "_confidences.json");
    const std::string refSum = readFileBytes(refStem + "_summary_confidences.json");
    const std::string optSum = readFileBytes(optStem + "_summary_confidences.json");

    tmpDir.removeFileIfExists(refStem + "_confidences.json");
    tmpDir.removeFileIfExists(optStem + "_confidences.json");
    tmpDir.removeFileIfExists(refStem + "_summary_confidences.json");
    tmpDir.removeFileIfExists(optStem + "_summary_confidences.json");

    assertByteIdentical(refConf, optConf, (sc.name + " [_confidences.json file]").c_str());
    assertByteIdentical(refSum, optSum, (sc.name + " [_summary_confidences.json file]").c_str());

    // Also verify single-string builders (buildConfidencesJson / buildSummaryConfidencesJson)
    const std::string builtConf = af2_post::buildConfidencesJson(
        pdbName, sc.L, sc.mask37.data(),
        sc.aatype.empty() ? nullptr : sc.aatype.data(),
        sc.asym.empty() ? nullptr : sc.asym.data(),
        sc.ri.empty() ? nullptr : sc.ri.data(),
        sc.firstAsym,
        sc.plddt.empty() ? nullptr : sc.plddt.data(),
        sc.contact, sc.pae, refPdbChain);
    const std::string builtSum = af2_post::buildSummaryConfidencesJson(
        sc.L,
        sc.plddt.empty() ? nullptr : sc.plddt.data(),
        sc.pae.empty() ? nullptr : sc.pae.data(),
        sc.ptm, sc.iptm, sc.mean, sc.cs, sc.layout);
    assertByteIdentical(refConf, builtConf, (sc.name + " [buildConfidencesJson]").c_str());
    assertByteIdentical(refSum, builtSum, (sc.name + " [buildSummaryConfidencesJson]").c_str());

    // Direct Scalar vs AVX2 vs AVX-512 bit-exact verification on computeChainPairPaeMin
    if (!sc.pae.empty()) {
      std::vector<double> pmS, cpS;
      af2_post::computeChainPairPaeMinScalar(sc.pae.data(), sc.plddt.data(), sc.L, sc.layout, pmS, cpS);
#if LF_AF2_POST_X86 && (defined(__GNUC__) || defined(__clang__))
      if (__builtin_cpu_supports("avx2")) {
        std::vector<double> pm2, cp2;
        af2_post::computeChainPairPaeMinAvx2(sc.pae.data(), sc.plddt.data(), sc.L, sc.layout, pm2, cp2);
        for (size_t k = 0; k < pmS.size(); ++k) {
          assertBitExactDouble(pmS[k], pm2[k], "paeMinAvx2", sc.name.c_str(), sc.L);
        }
      }
      if (__builtin_cpu_supports("avx512f")) {
        std::vector<double> pm5, cp5;
        af2_post::computeChainPairPaeMinAvx512(sc.pae.data(), sc.plddt.data(), sc.L, sc.layout, pm5, cp5);
        for (size_t k = 0; k < pmS.size(); ++k) {
          assertBitExactDouble(pmS[k], pm5[k], "paeMinAvx512", sc.name.c_str(), sc.L);
        }
      }
#endif
    }

    // Also test raw_confidences.json byte-for-byte parity when PAE is present
    if (!sc.pae.empty()) {
      const size_t pairs = (size_t)sc.L * (size_t)sc.L;
      const std::string refRaw = refFormatRawConfidencesJson(sc.plddt, sc.L, sc.pae, pairs, sc.ptm, sc.iptm);
      const std::string gotRaw = af2_post::formatRawConfidencesJson(
          sc.plddt.data(), sc.L, sc.pae.data(), pairs, sc.ptm, sc.iptm);
      assertByteIdentical(refRaw, gotRaw, (sc.name + " [formatRawConfidencesJson]").c_str());

      const std::string rawPath = optStem + "_raw_confidences.json";
      af2_post::writeRawConfidencesFile(rawPath, sc.plddt.data(), sc.L, sc.pae.data(), pairs,
                                        sc.ptm, sc.iptm, openChecked, closeChecked);
      const std::string fileRaw = readFileBytes(rawPath);
      tmpDir.removeFileIfExists(rawPath);
      assertByteIdentical(refRaw, fileRaw, (sc.name + " [writeRawConfidencesFile]").c_str());
    }
  }
  return scenarios.size();
}

// ============================================================================
// 4. 7-Round Interleaved ABBA Benchmark (L=1024 and L=2500)
// ============================================================================

template <class RefFn, class OptFn>
static void runAbba7(const char* label, RefFn&& refFn, OptFn&& optFn) {
  // Warmup both arms once
  refFn();
  optFn();

  std::vector<double> refMs(7), optMs(7);
  auto timeOnce = [](auto&& fn) -> double {
    const auto t0 = std::chrono::steady_clock::now();
    fn();
    const auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
  };

  for (int r = 0; r < 7; ++r) {
    // True paired ABBA within each round: cancels monotonic drift within every round.
    const double a1 = timeOnce(refFn);
    const double b1 = timeOnce(optFn);
    const double b2 = timeOnce(optFn);
    const double a2 = timeOnce(refFn);
    refMs[(size_t)r] = 0.5 * (a1 + a2);
    optMs[(size_t)r] = 0.5 * (b1 + b2);
  }

  std::vector<double> refSorted = refMs, optSorted = optMs;
  std::sort(refSorted.begin(), refSorted.end());
  std::sort(optSorted.begin(), optSorted.end());
  const double refMed = refSorted[3];
  const double optMed = optSorted[3];
  const double speedup = refMed / std::max(optMed, 1e-9);

  std::printf("  %-44s  ref=%7.2f ms [%7.2f..%7.2f]  opt=%7.2f ms [%7.2f..%7.2f]  speedup=%.2fx\n",
              label, refMed, refSorted.front(), refSorted.back(),
              optMed, optSorted.front(), optSorted.back(), speedup);
  std::fflush(stdout);
}

static void runBenchmarks(const TempDirGuard& tmpDir) {
  std::printf("\n=== 7-Round Interleaved ABBA Benchmark ===\n");
  SplitMix64 rng(0xBE4C8AF22027ULL);
  volatile double sink = 0.0;

  for (int L : {1024, 2500}) {
    const size_t nFloats = (size_t)L * 37u * 3u;
    std::vector<float> a(nFloats), b(nFloats), mask((size_t)L, 1.0f);
    for (size_t k = 0; k < nFloats; ++k) {
      a[k] = rng.nextUniform(-50.0f, 50.0f);
      b[k] = a[k] + rng.nextUniform(-1.5f, 1.5f);
    }
    // Verify 0-ULP on the exact benchmark fixture before timing
    const double rVal = refCaPairChange(a, b, mask, L);
    const double oVal = af2_post::caPairChange(a, b, mask, L);
    assertBitExactDouble(rVal, oVal, "BenchVerify", "abba_fixture", L);

    char lbl[96];
    std::snprintf(lbl, sizeof lbl, "40x caPairChange (20 recycles, L=%d)", L);
    runAbba7(lbl,
             [&]() {
               double acc = 0.0;
               for (int pass = 0; pass < 40; ++pass) acc += refCaPairChange(a, b, mask, L);
               sink = sink + acc;
             },
             [&]() {
               double acc = 0.0;
               for (int pass = 0; pass < 40; ++pass) acc += af2_post::caPairChange(a, b, mask, L);
               sink = sink + acc;
             });
  }

  for (int L : {1024, 2500}) {
    // 4-chain multimer with contact_probs + PAE (exercises atom arrays, 2x L^2 matrix JSON, and O(L^2) chain_pair_pae_min)
    ConfScenario sc = makeScenario(rng, "bench", L, 4, false, false, true, true, true, false, false);
    const std::string refStem = tmpDir.dir + "/bench_ref";
    const std::string optStem = tmpDir.dir + "/bench_opt";
    const std::string refPdb = refStem + ".pdb";
    const std::string optPdb = optStem + ".pdb";

    // Verify byte-for-byte parity on the exact benchmark fixture before timing
    refWriteConfidenceFiles(refPdb, refStem, sc.L, sc.mask37.data(), sc.aatype, sc.asym, sc.ri,
                            sc.firstAsym, sc.plddt, sc.contact, sc.pae, sc.ptm, sc.iptm, sc.mean,
                            sc.cs, sc.layout);
    af2_post::writeConfidenceFiles(optPdb, optStem, sc.L, sc.mask37.data(), sc.aatype.data(),
                                   sc.asym.data(), sc.ri.data(), sc.firstAsym, sc.plddt.data(),
                                   sc.contact, sc.pae, sc.ptm, sc.iptm, sc.mean, sc.cs, sc.layout,
                                   refPdbChain, openChecked, closeChecked);
    assertByteIdentical(readFileBytes(refStem + "_confidences.json"),
                        readFileBytes(optStem + "_confidences.json"), "bench_conf_verify");
    assertByteIdentical(readFileBytes(refStem + "_summary_confidences.json"),
                        readFileBytes(optStem + "_summary_confidences.json"), "bench_sum_verify");

    char lbl[96];
    std::snprintf(lbl, sizeof lbl, "writeConfidences (contact+pae+summary, L=%d)", L);
    runAbba7(lbl,
             [&]() {
               refWriteConfidenceFiles(refPdb, refStem, sc.L, sc.mask37.data(), sc.aatype, sc.asym, sc.ri,
                                       sc.firstAsym, sc.plddt, sc.contact, sc.pae, sc.ptm, sc.iptm, sc.mean,
                                       sc.cs, sc.layout);
             },
             [&]() {
               af2_post::writeConfidenceFiles(optPdb, optStem, sc.L, sc.mask37.data(), sc.aatype.data(),
                                              sc.asym.data(), sc.ri.data(), sc.firstAsym, sc.plddt.data(),
                                              sc.contact, sc.pae, sc.ptm, sc.iptm, sc.mean, sc.cs, sc.layout,
                                              refPdbChain, openChecked, closeChecked);
             });

    tmpDir.removeFileIfExists(refStem + "_confidences.json");
    tmpDir.removeFileIfExists(optStem + "_confidences.json");
    tmpDir.removeFileIfExists(refStem + "_summary_confidences.json");
    tmpDir.removeFileIfExists(optStem + "_summary_confidences.json");
  }
  (void)sink;
}

}  // namespace

int main(int argc, char** argv) {
  bool skipBench = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--skip-bench") == 0) skipBench = true;
  }
  try {
    TempDirGuard tmpDir("parity");
    const size_t nCa = runCaPairChangeTests();
    std::printf("[PASS] caPairChange 0-ULP parity (AVX-512 vs AVX2 vs Scalar vs Ref): %zu test suites\n", nCa);

    const size_t nF2 = runFormatFixed2Tests();
    std::printf("[PASS] formatFixed2 == snprintf(\"%%.2f\") byte-for-byte parity: %zu floats\n", nF2);

    const size_t nConf = runConfidenceParityTests(tmpDir);
    std::printf("[PASS] writeConfidences + summary + raw_confidences byte-for-byte parity: %zu scenarios\n", nConf);

    if (!skipBench) {
      runBenchmarks(tmpDir);
    }
    std::printf("\nALL AF2 POST PARITY TESTS PASSED.\n");
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
  }
}

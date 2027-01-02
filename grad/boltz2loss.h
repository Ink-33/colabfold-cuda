// Boltz-2's training losses (jwohlwend/boltz 2.2.1, boltz/model/loss: diffusionv2.py, distogramv2.py, confidencev2.py,
// bfactor.py; the atoms and frames they read from data/tokenize/boltz2.py and data/feature/featurizerv2.py), on the
// host in float64 as of3loss.h has OpenFold3's: each value and its gradient - into the denoised positions for the
// diffusion terms (the alignment and every target detached, as there), into the logits for the cross entropies. The
// layout is the trainer's dense one ([tokens][dense] slots, of3::Layout), and the weights are the checkpoint's
// training_args (diffusion 4, distogram 0.03, confidence 0.3, B-factor 0.001).
//
// Where Boltz-2 differs from OpenFold3 (of3loss.h), by function:
//   mse                 the truth weighted-rigid-aligned onto the prediction (weights 1 + 5 DNA/RNA + 10 NONPOLYMER),
//                       sum w |x - x_gt|^2 over the resolved atoms / (3 sum w + 1e-5) - a WEIGHTED mean, where
//                       OpenFold3 divides by the atom count; no bond term (add_bond_loss false)
//   smooth_lddt_loss    the same pairs and cutoffs; the predicted distance F.pairwise_distance's (1e-6 added to each
//                       difference), the count + 1e-5
//   distogram           63 edges linspace(2, 22) - bin = how many a distance exceeds - not 64 nearest centres; the
//                       diagonal out; the distogram atom (token_to_rep_atom: CB, CA for glycine, C4 a purine, C2 a
//                       pyrimidine, C1' an unknown base, a ligand's own atom, a modified residue's FIRST atom)
//   plddt (per token)   the token's distogram atom against the R set - the CENTRE atoms (CA, C1'; a modified residue's
//                       first) of resolved polymer tokens, no ligand - cutoff by the R atom's type (15, 30 nucleotide),
//                       l != m; floor(lddt * 50) bins, the lDDT in float32 as Boltz-2 has it; a token with no pair is out
//   pde                 |d - d_gt| of the distogram atoms, both resolved, the diagonal in; floor(e * 64 / 32) bins
//   pae                 Boltz's own frames: (N, CA, C) a standard protein residue, (C1', C3', C4') a nucleotide - its
//                       centre C3', not C1' - none for UNK or a modified amino acid (its "b" its first atom), a ligand
//                       atom (its nearest resolved same-chain atom, itself, the next) in chains of >= 3 atoms; the
//                       point is each token's frame centre b; valid where the truth's frame is resolved and both
//                       structures' are not collinear (|cos| < 0.9063, both arms > 0.01 A)
//   resolved (per token) its distogram atom resolved: class 0 resolved, 1 not - the opposite of OpenFold3's order
//   bfactor             64 bins a token on its distogram atom's B-factor, 63 edges linspace(0, 100), B > 1e-5 only
// Every confidence term is a mean over its own mask (+ 1e-7), and Boltz-2's confidence is the four summed
// (alpha_pae 1). The per-token heads are read and written at slot 0 of the port's per-slot logits: the bundle tiles
// Boltz-2's one token head across the 24 slots (af3-any-model converters/boltz2.py, put_tiled), so a slot's gradient
// is the head's, and train-of3 --source sums the slots back into Boltz-2's own tensor.
#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__GNUC__) && !defined(__CUDACC__)
#include <immintrin.h>
#elif defined(__SSE2__) && !defined(__CUDACC__)
#include <emmintrin.h>
#elif defined(__ARM_NEON) && (defined(__aarch64__) || defined(_M_ARM64)) && !defined(__CUDACC__)
#include <arm_neon.h>
#endif
#include "of3loss.h"

#if defined(LF_GRAD_B2_DIFF_HOST) && LF_GRAD_B2_DIFF_HOST && !defined(LF_GRAD_B2_DIFF_HOST_IMPL)
#define B2_LOSS_HOST_DECL_ONLY 1
#else
#define B2_LOSS_HOST_DECL_ONLY 0
#endif
#if defined(LF_GRAD_B2_DIFF_HOST_IMPL) && LF_GRAD_B2_DIFF_HOST_IMPL
#define B2_DIFF_API
#else
#define B2_DIFF_API inline
#endif
#define B2_LOSS_HOST_FULL 1

namespace b2 {

using of3::crossEntropy;
using of3::rowsInParallel;

namespace detail {

static constexpr uint32_t packLit4(const char* s) noexcept {
  uint32_t u = 0;
  for (int q = 0; q < 4 && s[q] != '\0'; ++q) u |= (uint32_t)(uint8_t)s[q] << (q * 8);
  return u;
}

static inline uint32_t packSlotName4(const int* names4, int& lenOut) noexcept {
  uint32_t u = 0;
  int len = 0;
  for (int q = 0; q < 4; ++q) {
    const int ch = names4[q];
    if (ch < 0 || ch > 95) {
      lenOut = 4;
      return 0xFFFFFFFFu;
    }
    if (ch > 0) {
      u |= (uint32_t)(uint8_t)(char)(ch + 32) << (len * 8);
      ++len;
    }
  }
  lenOut = len;
  return u;
}

struct FlatIntMap {
  std::vector<uint64_t> slots;
  size_t mask = 0;

  static inline uint64_t mix32(uint32_t x) noexcept {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
  }

  void init(size_t expected) {
    size_t cap = 16;
    while (cap < expected * 2 + 8) cap <<= 1;
    slots.assign(cap, 0ull);
    mask = cap - 1;
  }

  inline int findOrInsert(int key, int newVal, bool& inserted) noexcept {
    const uint32_t uk = (uint32_t)key;
    size_t pos = (size_t)mix32(uk) & mask;
    while (true) {
      const uint64_t s = slots[pos];
      if (s == 0ull) {
        slots[pos] = ((uint64_t)uk << 32) | (uint64_t)(uint32_t)(newVal + 1);
        inserted = true;
        return newVal;
      }
      if ((uint32_t)(s >> 32) == uk) {
        inserted = false;
        return (int)((uint32_t)s - 1u);
      }
      pos = (pos + 1) & mask;
    }
  }
};

static inline uint64_t hashVoxel(int64_t x, int64_t y, int64_t z) noexcept {
  uint64_t h = (uint64_t)x * 0x9e3779b97f4a7c15ull;
  h ^= (uint64_t)y * 0xbf58476d1ce4e5b9ull;
  h ^= (uint64_t)z * 0x94d049bb133111ebull;
  h ^= h >> 30;
  h *= 0xbf58476d1ce4e5b9ull;
  h ^= h >> 27;
  return h;
}

// IEEE-754 hardware sqrt for s >= 0 (or +Inf / NaN), bypassing -fmath-errno's branch in g++ -O3.
static inline double sqrtNonNeg(double s) noexcept {
#if defined(__SSE2__) && !defined(__CUDACC__)
  return _mm_cvtsd_f64(_mm_sqrt_sd(_mm_setzero_pd(), _mm_set_sd(s)));
#else
  return std::sqrt(s);
#endif
}

// Lightweight uninitialized POD growable buffer (avoids resize zero-fill and per-element push_back checks).
template <class T>
struct PodBuf {
  T* p = nullptr;
  size_t n = 0, cap = 0;
  PodBuf() = default;
  PodBuf(const PodBuf&) = delete;
  PodBuf& operator=(const PodBuf&) = delete;
  PodBuf(PodBuf&& o) noexcept : p(o.p), n(o.n), cap(o.cap) { o.p = nullptr; o.n = o.cap = 0; }
  PodBuf& operator=(PodBuf&& o) noexcept {
    if (this != &o) { std::free(p); p = o.p; n = o.n; cap = o.cap; o.p = nullptr; o.n = o.cap = 0; }
    return *this;
  }
  ~PodBuf() { std::free(p); }
  inline void clear() noexcept { n = 0; }
  inline void release() noexcept { std::free(p); p = nullptr; n = cap = 0; }
  inline T* reserveExtra(size_t extra) {
    if (n + extra > cap) {
      size_t nc = cap ? cap : 256;
      while (nc < n + extra) nc <<= 1;
      T* np = static_cast<T*>(std::realloc(p, nc * sizeof(T)));
      if (!np) throw std::bad_alloc();
      p = np;
      cap = nc;
    }
    return p + n;
  }
  inline size_t bytes() const noexcept { return cap * sizeof(T); }
};

// Ziv fast-path exp is certified against glibc >= 2.27 (max <= 0.502 ULP) and Apple libm; other libms use std::exp.
#if (defined(__GLIBC__) && (__GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 27))) || defined(__APPLE__)
#define B2_HAVE_ZIV_EXP 1
#else
#define B2_HAVE_ZIV_EXP 0
#endif

static inline bool zivExpOk() noexcept {
#if B2_HAVE_ZIV_EXP
  return std::fegetround() == FE_TONEAREST;
#else
  return false;
#endif
}

#if !B2_LOSS_HOST_DECL_ONLY
// Exact 128-entry double-double table for 2^(j/128), built via 7 double-double sqrts + binary exponentiation.
struct ExpTab128 {
  alignas(64) double hi[128];
  alignas(64) double lo[128];
  ExpTab128() {
    auto twoSum = [](double a, double b, double& s, double& e) {
      s = a + b;
      const double v = s - a;
      e = (a - (s - v)) + (b - v);
    };
    auto twoProd = [](double a, double b, double& p, double& e) {
      p = a * b;
      e = std::fma(a, b, -p);
    };
    auto ddMul = [&](double ah, double al, double bh, double bl, double& ch, double& cl) {
      double p, e;
      twoProd(ah, bh, p, e);
      e += ah * bl + al * bh;
      twoSum(p, e, ch, cl);
    };
    auto ddSqrt = [&](double ah, double al, double& sh, double& sl) {
      const double x = std::sqrt(ah);
      double ph, pe;
      twoProd(x, x, ph, pe);
      const double rem = ((ah - ph) - pe) + al;
      twoSum(x, rem / (2.0 * x), sh, sl);
    };
    double ph[7], pl[7];
    double rh = 2.0, rl = 0.0;
    for (int b = 6; b >= 0; --b) {
      ddSqrt(rh, rl, rh, rl);
      ph[b] = rh;
      pl[b] = rl;
    }
    for (int j = 0; j < 128; ++j) {
      double ch = 1.0, cl = 0.0;
      for (int b = 0; b < 7; ++b) {
        if ((j >> b) & 1) ddMul(ch, cl, ph[b], pl[b], ch, cl);
      }
      hi[j] = ch;
      lo[j] = cl;
    }
  }
};

static inline const ExpTab128& expTab128() {
  static const ExpTab128 tab;
  return tab;
}

static constexpr double kExpInvLn2_128 = 184.664965233787316180756757976;
static constexpr double kExpShift      = 6755399441055744.0;          // 1.5 * 2^52
static constexpr double kExpLn2Hi_128  = 0x1.62e42fefp-8;             // exact top 33 bits of ln(2)/128
static constexpr double kExpLn2Lo_128  = 0x1.473de6af278edp-41;       // exact residual of ln(2)/128

#if B2_HAVE_ZIV_EXP
// Ziv certification threshold: 0.94 * 2^-53 = 0.47 ULP on [1, 2), leaving a 0.03 ULP safety margin
// (>2x wider than worst Apple libm residual, >15x wider than glibc 2.28+ max 0.502 ULP error).
static constexpr double kExpZivThresh  = 0.94 * 0x1p-53;
#endif

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__GNUC__) && !defined(__CUDACC__)
static inline bool cpuHasAvx2Fma() noexcept {
  static const bool ok = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
  return ok;
}
static inline bool cpuHasAvx512() noexcept {
  static const bool ok = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq") &&
                         __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("fma");
  return ok;
}

#if B2_HAVE_ZIV_EXP
__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
static inline __m512d exp8Avx512ZivVec(__m512d vx, const ExpTab128& tab, uint32_t& badOut) noexcept {
  const __m512d vAbs = _mm512_abs_pd(vx);
  const __mmask8 inMask = _mm512_cmp_pd_mask(vAbs, _mm512_set1_pd(707.0), _CMP_LE_OQ);
  const __m512d cx = _mm512_maskz_mov_pd(inMask, vx);
  const __m512d vShift = _mm512_set1_pd(kExpShift);
  const __m512d vz = _mm512_fmadd_pd(cx, _mm512_set1_pd(kExpInvLn2_128), vShift);
  const __m512d vk = _mm512_sub_pd(vz, vShift);
  const __m512i vki = _mm512_castpd_si512(vz);
  const __m512i vj = _mm512_and_si512(vki, _mm512_set1_epi64(127));
  const __m512i vq = _mm512_slli_epi64(_mm512_srai_epi64(_mm512_slli_epi64(vki, 13), 20), 52);

  __m512d vr = _mm512_fnmadd_pd(vk, _mm512_set1_pd(kExpLn2Hi_128), cx);
  vr = _mm512_fnmadd_pd(vk, _mm512_set1_pd(kExpLn2Lo_128), vr);
  // Zero tiny |vr| < 2^-200 in the polynomial terms so vr*vr and Horner products never raise spurious FE_UNDERFLOW.
  const __mmask8 tinyR = _mm512_cmp_pd_mask(_mm512_abs_pd(vr), _mm512_set1_pd(0x1p-200), _CMP_LT_OQ);
  const __m512d vrp = _mm512_maskz_mov_pd((__mmask8)~tinyR, vr);
  const __m512d vr2 = _mm512_mul_pd(vrp, vrp);
  __m512d vp = _mm512_fmadd_pd(vrp, _mm512_set1_pd(1.0 / 120.0), _mm512_set1_pd(1.0 / 24.0));
  vp = _mm512_fmadd_pd(vrp, vp, _mm512_set1_pd(1.0 / 6.0));
  vp = _mm512_fmadd_pd(vrp, vp, _mm512_set1_pd(0.5));
  vp = _mm512_fmadd_pd(vr2, vp, vr);

  const __m512d vThi = _mm512_i64gather_pd(vj, tab.hi, 8);
  const __m512d vTlo = _mm512_i64gather_pd(vj, tab.lo, 8);
  const __m512d vylo = _mm512_fmadd_pd(vThi, vp, vTlo);
  const __m512d vs = _mm512_add_pd(vThi, vylo);
  const __m512d verr = _mm512_abs_pd(_mm512_add_pd(_mm512_sub_pd(vThi, vs), vylo));
  const __m512d vres = _mm512_castsi512_pd(_mm512_add_epi64(_mm512_castpd_si512(vs), vq));

  const __mmask8 jNz = _mm512_cmpneq_epi64_mask(vj, _mm512_setzero_si512());
  const __mmask8 okTiny = (__mmask8)~(tinyR & jNz);
  const __mmask8 okS = _mm512_cmp_pd_mask(vs, _mm512_set1_pd(1.0), _CMP_GE_OQ);
  const __mmask8 okE = _mm512_cmp_pd_mask(verr, _mm512_set1_pd(kExpZivThresh), _CMP_LT_OQ);
  badOut = (uint32_t)((uint8_t)~(inMask & okTiny & okS & okE));
  return vres;
}

__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
static inline uint32_t exp8Avx512Ziv(__m512d vx, double* __restrict__ ys, const ExpTab128& tab) noexcept {
  uint32_t bad = 0;
  _mm512_storeu_pd(ys, exp8Avx512ZivVec(vx, tab, bad));
  return bad;
}

__attribute__((target("avx2,fma")))
static inline __m256d exp4Avx2ZivVec(__m256d vx, const ExpTab128& tab, uint32_t& badOut) noexcept {
  const __m256d vAbsMask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7fffffffffffffffll));
  const __m256d vAbs = _mm256_and_pd(vx, vAbsMask);
  const __m256d vIn = _mm256_cmp_pd(vAbs, _mm256_set1_pd(707.0), _CMP_LE_OQ);
  const __m256d cx = _mm256_and_pd(vx, vIn);
  const __m256d vShift = _mm256_set1_pd(kExpShift);
  const __m256d vz = _mm256_fmadd_pd(cx, _mm256_set1_pd(kExpInvLn2_128), vShift);
  const __m256d vk = _mm256_sub_pd(vz, vShift);
  const __m256i vki = _mm256_castpd_si256(vz);
  const __m256i vj = _mm256_and_si256(vki, _mm256_set1_epi64x(127));
  // Signed arithmetic right shift of 51-bit offset integer k using double-to-int or sign bit arithmetic:
  // Since |k| < 132000 << 2^30, extract low 32 bits (two's complement of k!) via _mm256_srai_epi32 on even dwords!
  // Note: Shift = 1.5 * 2^52 has bit 51 = 1 and bits 0..50 = 0, so bits 0..31 of vki are exact int32_t(k)!
  const __m256i vq32 = _mm256_srai_epi32(vki, 7);
  const __m256i vq = _mm256_slli_epi64(vq32, 52);

  __m256d vr = _mm256_fnmadd_pd(vk, _mm256_set1_pd(kExpLn2Hi_128), cx);
  vr = _mm256_fnmadd_pd(vk, _mm256_set1_pd(kExpLn2Lo_128), vr);
  // Zero tiny |vr| < 2^-200 in the polynomial terms so vr*vr and Horner products never raise spurious FE_UNDERFLOW.
  const __m256d vTinyR = _mm256_cmp_pd(_mm256_and_pd(vr, vAbsMask), _mm256_set1_pd(0x1p-200), _CMP_LT_OQ);
  const __m256d vrp = _mm256_andnot_pd(vTinyR, vr);
  const __m256d vr2 = _mm256_mul_pd(vrp, vrp);
  __m256d vp = _mm256_fmadd_pd(vrp, _mm256_set1_pd(1.0 / 120.0), _mm256_set1_pd(1.0 / 24.0));
  vp = _mm256_fmadd_pd(vrp, vp, _mm256_set1_pd(1.0 / 6.0));
  vp = _mm256_fmadd_pd(vrp, vp, _mm256_set1_pd(0.5));
  vp = _mm256_fmadd_pd(vr2, vp, vr);

  const __m256d vThi = _mm256_i64gather_pd(tab.hi, vj, 8);
  const __m256d vTlo = _mm256_i64gather_pd(tab.lo, vj, 8);
  const __m256d vylo = _mm256_fmadd_pd(vThi, vp, vTlo);
  const __m256d vs = _mm256_add_pd(vThi, vylo);
  const __m256d verr = _mm256_and_pd(_mm256_add_pd(_mm256_sub_pd(vThi, vs), vylo), vAbsMask);
  const __m256d vres = _mm256_castsi256_pd(_mm256_add_epi64(_mm256_castpd_si256(vs), vq));

  const __m256d vJZero = _mm256_castsi256_pd(_mm256_cmpeq_epi64(vj, _mm256_setzero_si256()));
  const __m256d vBadTiny = _mm256_andnot_pd(vJZero, vTinyR);
  const __m256d okS = _mm256_cmp_pd(vs, _mm256_set1_pd(1.0), _CMP_GE_OQ);
  const __m256d okE = _mm256_cmp_pd(verr, _mm256_set1_pd(kExpZivThresh), _CMP_LT_OQ);
  const int okMask = _mm256_movemask_pd(_mm256_andnot_pd(vBadTiny, _mm256_and_pd(vIn, _mm256_and_pd(okS, okE))));
  badOut = (uint32_t)((~okMask) & 0xFu);
  return vres;
}

__attribute__((target("avx2,fma")))
static inline uint32_t exp4Avx2Ziv(__m256d vx, double* __restrict__ ys, const ExpTab128& tab) noexcept {
  uint32_t bad = 0;
  _mm256_storeu_pd(ys, exp4Avx2ZivVec(vx, tab, bad));
  return bad;
}

__attribute__((target("avx2,fma")))
static inline void exp4ScalarAvx2(const double x[4], double y[4]) noexcept {
  const uint32_t bad = exp4Avx2Ziv(_mm256_loadu_pd(x), y, expTab128());
  uint32_t m = bad;
  while (m) {
    const int k = __builtin_ctz(m);
    m &= m - 1u;
    y[k] = std::exp(x[k]);
  }
}
#endif

#if defined(__FMA__)
__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
#elif defined(__AVX512F__)
__attribute__((target("avx512f,avx512dq,avx512vl")))
#elif defined(__clang__)
__attribute__((target("avx512f,avx512dq,avx512vl")))
#else
__attribute__((target("avx512f,avx512dq,avx512vl"), optimize("fp-contract=off")))
#endif
static inline void xentGradAvx512(const double* __restrict__ ex, int K, double scale, double z, double* __restrict__ g) noexcept {
#if defined(__clang__) && !defined(__FMA__) && !defined(__AVX512F__)
#pragma clang fp contract(off)
#endif
  using v8d = double __attribute__((vector_size(64)));
  const __m512d vz = _mm512_set1_pd(z);
  const __m512d vsc = _mm512_set1_pd(scale);
  int k = 0;
  for (; k + 8 <= K; k += 8) {
    const __m512d q = _mm512_div_pd(_mm512_loadu_pd(ex + k), vz);
    const __m512d vg = _mm512_loadu_pd(g + k);
    _mm512_storeu_pd(g + k, (__m512d)((v8d)vg + (v8d)vsc * (v8d)q));
  }
  if (k < K) {
    const __mmask8 m = (unsigned char)((1u << (K - k)) - 1u);
    const __m512d q = _mm512_div_pd(_mm512_maskz_loadu_pd(m, ex + k), vz);
    const __m512d vg = _mm512_maskz_loadu_pd(m, g + k);
    _mm512_mask_storeu_pd(g + k, m, (__m512d)((v8d)vg + (v8d)vsc * (v8d)q));
  }
}

#if defined(__FMA__)
__attribute__((target("avx2,fma")))
#elif defined(__AVX512F__)
__attribute__((target("avx2")))
#elif defined(__clang__)
__attribute__((target("avx2")))
#else
__attribute__((target("avx2"), optimize("fp-contract=off")))
#endif
static inline void xentGradAvx2(const double* __restrict__ ex, int K, double scale, double z, double* __restrict__ g) noexcept {
#if defined(__clang__) && !defined(__FMA__) && !defined(__AVX512F__)
#pragma clang fp contract(off)
#endif
  using v4d = double __attribute__((vector_size(32)));
  const __m256d vz = _mm256_set1_pd(z);
  const __m256d vsc = _mm256_set1_pd(scale);
  int k = 0;
  for (; k + 4 <= K; k += 4) {
    const __m256d q = _mm256_div_pd(_mm256_loadu_pd(ex + k), vz);
    const __m256d vg = _mm256_loadu_pd(g + k);
    _mm256_storeu_pd(g + k, (__m256d)((v4d)vg + (v4d)vsc * (v4d)q));
  }
  for (; k < K; ++k) g[k] += scale * (ex[k] / z);
}

#if defined(__FMA__)
__attribute__((target("avx512f,fma")))
#elif defined(__AVX512F__)
__attribute__((target("avx512f")))
#elif defined(__clang__)
__attribute__((target("avx512f")))
#else
__attribute__((target("avx512f"), optimize("fp-contract=off")))
#endif
static inline void filterPlddtBucketAvx512(
    double tx, double ty, double tz, double px, double py, double pz, int l,
    double cut, double cut2,
    const double* __restrict__ btx, const double* __restrict__ bty, const double* __restrict__ btz,
    const double* __restrict__ bpx, const double* __restrict__ bpy, const double* __restrict__ bpz,
    const int* __restrict__ bm, int cntB, int& q4, int& cntI) noexcept {
#if defined(__clang__) && !defined(__FMA__) && !defined(__AVX512F__)
#pragma clang fp contract(off)
#endif
  const __m512d vtx = _mm512_set1_pd(tx);
  const __m512d vty = _mm512_set1_pd(ty);
  const __m512d vtz = _mm512_set1_pd(tz);
  const __m512d vcut2Hi = _mm512_set1_pd(cut2 + 1e-6);
  for (int p = 0; p < cntB; p += 8) {
    const int rem = cntB - p;
    const __mmask8 km = rem >= 8 ? (__mmask8)0xFFu : (__mmask8)((1u << rem) - 1u);
    const __m512d g0v = _mm512_sub_pd(vtx, _mm512_maskz_loadu_pd(km, btx + p));
    const __m512d g1v = _mm512_sub_pd(vty, _mm512_maskz_loadu_pd(km, bty + p));
    const __m512d g2v = _mm512_sub_pd(vtz, _mm512_maskz_loadu_pd(km, btz + p));
    const __m512d vsq = _mm512_add_pd(
        _mm512_add_pd(_mm512_mul_pd(g0v, g0v), _mm512_mul_pd(g1v, g1v)),
        _mm512_mul_pd(g2v, g2v));
    uint32_t m = (uint32_t)(_mm512_cmp_pd_mask(vsq, vcut2Hi, _CMP_LE_OQ) & km);
    while (m) {
      const int idx = p + __builtin_ctz(m);
      m &= m - 1u;
      if (bm[idx] == l) continue;
      const double g0 = tx - btx[idx], g1 = ty - bty[idx], g2 = tz - btz[idx];
      double sq = 0;
      sq += g0 * g0; sq += g1 * g1; sq += g2 * g2;
      if (!(sq <= cut2)) continue;
      const double dg = sqrtNonNeg(sq);
      if (!(dg < cut)) continue;
      const double p0 = px - bpx[idx], p1 = py - bpy[idx], p2 = pz - bpz[idx];
      double psq = 0;
      psq += p0 * p0; psq += p1 * p1; psq += p2 * p2;
      const double d = std::fabs(dg - sqrtNonNeg(psq));
      q4 += (d < 0.5) + (d < 1.0) + (d < 2.0) + (d < 4.0);
      ++cntI;
    }
  }
}

#if defined(__FMA__)
__attribute__((target("avx2,fma")))
#elif defined(__AVX512F__)
__attribute__((target("avx2")))
#elif defined(__clang__)
__attribute__((target("avx2")))
#else
__attribute__((target("avx2"), optimize("fp-contract=off")))
#endif
static inline void filterPlddtBucketAvx2(
    double tx, double ty, double tz, double px, double py, double pz, int l,
    double cut, double cut2,
    const double* __restrict__ btx, const double* __restrict__ bty, const double* __restrict__ btz,
    const double* __restrict__ bpx, const double* __restrict__ bpy, const double* __restrict__ bpz,
    const int* __restrict__ bm, int cntB, int& q4, int& cntI) noexcept {
#if defined(__clang__) && !defined(__FMA__) && !defined(__AVX512F__)
#pragma clang fp contract(off)
#endif
  const __m256d vtx = _mm256_set1_pd(tx);
  const __m256d vty = _mm256_set1_pd(ty);
  const __m256d vtz = _mm256_set1_pd(tz);
  const __m256d vcut2Hi = _mm256_set1_pd(cut2 + 1e-6);
  int p = 0;
  for (; p + 4 <= cntB; p += 4) {
    const __m256d g0v = _mm256_sub_pd(vtx, _mm256_loadu_pd(btx + p));
    const __m256d g1v = _mm256_sub_pd(vty, _mm256_loadu_pd(bty + p));
    const __m256d g2v = _mm256_sub_pd(vtz, _mm256_loadu_pd(btz + p));
    const __m256d vsq = _mm256_add_pd(
        _mm256_add_pd(_mm256_mul_pd(g0v, g0v), _mm256_mul_pd(g1v, g1v)),
        _mm256_mul_pd(g2v, g2v));
    uint32_t m = (uint32_t)_mm256_movemask_pd(_mm256_cmp_pd(vsq, vcut2Hi, _CMP_LE_OQ));
    while (m) {
      const int idx = p + __builtin_ctz(m);
      m &= m - 1u;
      if (bm[idx] == l) continue;
      const double g0 = tx - btx[idx], g1 = ty - bty[idx], g2 = tz - btz[idx];
      double sq = 0;
      sq += g0 * g0; sq += g1 * g1; sq += g2 * g2;
      if (!(sq <= cut2)) continue;
      const double dg = sqrtNonNeg(sq);
      if (!(dg < cut)) continue;
      const double p0 = px - bpx[idx], p1 = py - bpy[idx], p2 = pz - bpz[idx];
      double psq = 0;
      psq += p0 * p0; psq += p1 * p1; psq += p2 * p2;
      const double d = std::fabs(dg - sqrtNonNeg(psq));
      q4 += (d < 0.5) + (d < 1.0) + (d < 2.0) + (d < 4.0);
      ++cntI;
    }
  }
  for (; p < cntB; ++p) {
    if (bm[p] == l) continue;
    const double g0 = tx - btx[p], g1 = ty - bty[p], g2 = tz - btz[p];
    double sq = 0;
    sq += g0 * g0; sq += g1 * g1; sq += g2 * g2;
    if (!(sq <= cut2)) continue;
    const double dg = sqrtNonNeg(sq);
    if (!(dg < cut)) continue;
    const double p0 = px - bpx[p], p1 = py - bpy[p], p2 = pz - bpz[p];
    double psq = 0;
    psq += p0 * p0; psq += p1 * p1; psq += p2 * p2;
    const double d = std::fabs(dg - sqrtNonNeg(psq));
    q4 += (d < 0.5) + (d < 1.0) + (d < 2.0) + (d < 4.0);
    ++cntI;
  }
}

#if B2_HAVE_ZIV_EXP
template <class R>
__attribute__((target("avx512f,avx512dq,avx512vl,fma")))
static inline double crossEntropyExpAvx512(const R* __restrict__ lg, int K, int bin, double* __restrict__ ex,
                                           double& otherOut, double& zOut) {
  const ExpTab128& tab = expTab128();
  double mx = (double)lg[0];
  if constexpr (std::is_same_v<R, float>) {
    if (K >= 16) {
      __m512 v0 = _mm512_loadu_ps(lg);
      __m512 vm = v0;
      __mmask16 nm = _mm512_cmp_ps_mask(v0, v0, _CMP_UNORD_Q);
      int k = 16;
      for (; k + 16 <= K; k += 16) {
        const __m512 v = _mm512_loadu_ps(lg + k);
        vm = _mm512_max_ps(vm, v);
        nm |= _mm512_cmp_ps_mask(v, v, _CMP_UNORD_Q);
      }
      float mxf = _mm512_reduce_max_ps(vm);
      bool anyNan = (nm != 0) || !(mxf == mxf);
      for (; k < K; ++k) {
        const float v = lg[k];
        if (v > mxf) mxf = v;
        if (!(v == v)) anyNan = true;
      }
      mx = (double)mxf;
      if (__builtin_expect(anyNan, 0)) {
        mx = (double)lg[0];
        for (int i = 1; i < K; ++i) mx = std::max(mx, (double)lg[i]);
      }
    } else {
      for (int k = 1; k < K; ++k) mx = std::max(mx, (double)lg[k]);
    }
  } else {
    for (int k = 1; k < K; ++k) mx = std::max(mx, (double)lg[k]);
  }

  const __m512d vmx = _mm512_set1_pd(mx);
  for (int base = 0; base < K; base += 64) {
    const int lim = K - base < 64 ? K - base : 64;
    uint64_t bad = 0;
    int k = 0;
    if constexpr (std::is_same_v<R, float>) {
      for (; k + 8 <= lim; k += 8) {
        const __m512d vd = _mm512_sub_pd(_mm512_cvtps_pd(_mm256_loadu_ps(lg + base + k)), vmx);
        bad |= (uint64_t)exp8Avx512Ziv(vd, ex + base + k, tab) << k;
      }
    } else if constexpr (std::is_same_v<R, double>) {
      for (; k + 8 <= lim; k += 8) {
        const __m512d vd = _mm512_sub_pd(_mm512_loadu_pd(lg + base + k), vmx);
        bad |= (uint64_t)exp8Avx512Ziv(vd, ex + base + k, tab) << k;
      }
    }
    for (; k < lim; ++k) ex[base + k] = std::exp((double)lg[base + k] - mx);
    while (bad) {
      const int idx = __builtin_ctzll(bad);
      bad &= bad - 1ull;
      ex[base + idx] = std::exp((double)lg[base + idx] - mx);
    }
  }
  double other = 0;
  for (int k = 0; k < bin; ++k) other += ex[k];
  for (int k = bin + 1; k < K; ++k) other += ex[k];
  const double target = (double)lg[bin] - mx;
  const double z = ex[bin] + other;
  otherOut = other;
  zOut = z;
  return target == 0 ? std::log1p(other) : std::log(z) - target;
}

template <class R>
__attribute__((target("avx2,fma")))
static inline double crossEntropyExpAvx2(const R* __restrict__ lg, int K, int bin, double* __restrict__ ex,
                                         double& otherOut, double& zOut) {
  const ExpTab128& tab = expTab128();
  double mx = (double)lg[0];
  for (int k = 1; k < K; ++k) mx = std::max(mx, (double)lg[k]);
  const __m256d vmx = _mm256_set1_pd(mx);
  for (int base = 0; base < K; base += 64) {
    const int lim = K - base < 64 ? K - base : 64;
    uint64_t bad = 0;
    int k = 0;
    if constexpr (std::is_same_v<R, float>) {
      for (; k + 4 <= lim; k += 4) {
        const __m256d vd = _mm256_sub_pd(_mm256_cvtps_pd(_mm_loadu_ps(lg + base + k)), vmx);
        bad |= (uint64_t)exp4Avx2Ziv(vd, ex + base + k, tab) << k;
      }
    } else if constexpr (std::is_same_v<R, double>) {
      for (; k + 4 <= lim; k += 4) {
        const __m256d vd = _mm256_sub_pd(_mm256_loadu_pd(lg + base + k), vmx);
        bad |= (uint64_t)exp4Avx2Ziv(vd, ex + base + k, tab) << k;
      }
    }
    for (; k < lim; ++k) ex[base + k] = std::exp((double)lg[base + k] - mx);
    while (bad) {
      const int idx = __builtin_ctzll(bad);
      bad &= bad - 1ull;
      ex[base + idx] = std::exp((double)lg[base + idx] - mx);
    }
  }
  double other = 0;
  for (int k = 0; k < bin; ++k) other += ex[k];
  for (int k = bin + 1; k < K; ++k) other += ex[k];
  const double target = (double)lg[bin] - mx;
  const double z = ex[bin] + other;
  otherOut = other;
  zOut = z;
  return target == 0 ? std::log1p(other) : std::log(z) - target;
}
#endif
#elif defined(__ARM_NEON) && (defined(__aarch64__) || defined(_M_ARM64)) && !defined(__CUDACC__)
#if B2_HAVE_ZIV_EXP
static inline uint32_t exp4NeonZiv(float64x2_t vx0, float64x2_t vx1, double* __restrict__ ys, const ExpTab128& tab) noexcept {
  const float64x2_t vlim = vdupq_n_f64(707.0);
  const uint64x2_t in0 = vcaleq_f64(vx0, vlim), in1 = vcaleq_f64(vx1, vlim);
  const float64x2_t vzero = vdupq_n_f64(0.0);
  const float64x2_t cx0 = vbslq_f64(in0, vx0, vzero), cx1 = vbslq_f64(in1, vx1, vzero);

  const float64x2_t vShift = vdupq_n_f64(kExpShift);
  const float64x2_t vz0 = vfmaq_n_f64(vShift, cx0, kExpInvLn2_128);
  const float64x2_t vz1 = vfmaq_n_f64(vShift, cx1, kExpInvLn2_128);
  const float64x2_t vk0 = vsubq_f64(vz0, vShift), vk1 = vsubq_f64(vz1, vShift);
  const int64x2_t vki0 = vreinterpretq_s64_f64(vz0), vki1 = vreinterpretq_s64_f64(vz1);
  const int64_t ki0 = vgetq_lane_s64(vki0, 0), ki1 = vgetq_lane_s64(vki0, 1);
  const int64_t ki2 = vgetq_lane_s64(vki1, 0), ki3 = vgetq_lane_s64(vki1, 1);

  float64x2_t vr0 = vfmsq_n_f64(cx0, vk0, kExpLn2Hi_128), vr1 = vfmsq_n_f64(cx1, vk1, kExpLn2Hi_128);
  vr0 = vfmsq_n_f64(vr0, vk0, kExpLn2Lo_128);
  vr1 = vfmsq_n_f64(vr1, vk1, kExpLn2Lo_128);

  // Zero tiny |vr| < 2^-200 in the polynomial terms so vr*vr and Horner products never raise spurious FE_UNDERFLOW.
  const float64x2_t vTinyLim = vdupq_n_f64(0x1p-200);
  const uint64x2_t tR0 = vcltq_f64(vabsq_f64(vr0), vTinyLim), tR1 = vcltq_f64(vabsq_f64(vr1), vTinyLim);
  const float64x2_t vrp0 = vbslq_f64(tR0, vzero, vr0), vrp1 = vbslq_f64(tR1, vzero, vr1);
  const float64x2_t vr0_2 = vmulq_f64(vrp0, vrp0), vr1_2 = vmulq_f64(vrp1, vrp1);
  const float64x2_t c5 = vdupq_n_f64(1.0 / 120.0), c4 = vdupq_n_f64(1.0 / 24.0);
  const float64x2_t c3 = vdupq_n_f64(1.0 / 6.0), c2 = vdupq_n_f64(0.5);
  float64x2_t vp0 = vfmaq_f64(c4, vrp0, c5), vp1 = vfmaq_f64(c4, vrp1, c5);
  vp0 = vfmaq_f64(c3, vrp0, vp0); vp1 = vfmaq_f64(c3, vrp1, vp1);
  vp0 = vfmaq_f64(c2, vrp0, vp0); vp1 = vfmaq_f64(c2, vrp1, vp1);
  vp0 = vfmaq_f64(vr0, vr0_2, vp0); vp1 = vfmaq_f64(vr1, vr1_2, vp1);

  const int j0 = (int)(ki0 & 127), j1 = (int)(ki1 & 127), j2 = (int)(ki2 & 127), j3 = (int)(ki3 & 127);
  const float64x2_t vThi0 = {tab.hi[j0], tab.hi[j1]}, vTlo0 = {tab.lo[j0], tab.lo[j1]};
  const float64x2_t vThi1 = {tab.hi[j2], tab.hi[j3]}, vTlo1 = {tab.lo[j2], tab.lo[j3]};
  const float64x2_t vylo0 = vfmaq_f64(vTlo0, vThi0, vp0), vylo1 = vfmaq_f64(vTlo1, vThi1, vp1);
  const float64x2_t vs0 = vaddq_f64(vThi0, vylo0), vs1 = vaddq_f64(vThi1, vylo1);
  const float64x2_t verr0 = vabsq_f64(vaddq_f64(vsubq_f64(vThi0, vs0), vylo0));
  const float64x2_t verr1 = vabsq_f64(vaddq_f64(vsubq_f64(vThi1, vs1), vylo1));

  const int64x2_t vq0 = vshlq_n_s64(vshrq_n_s64(vshlq_n_s64(vki0, 13), 20), 52);
  const int64x2_t vq1 = vshlq_n_s64(vshrq_n_s64(vshlq_n_s64(vki1, 13), 20), 52);
  vst1q_f64(ys,     vreinterpretq_f64_s64(vaddq_s64(vreinterpretq_s64_f64(vs0), vq0)));
  vst1q_f64(ys + 2, vreinterpretq_f64_s64(vaddq_s64(vreinterpretq_s64_f64(vs1), vq1)));

  const uint64x2_t jZ0 = uint64x2_t{j0 == 0 ? ~0ull : 0ull, j1 == 0 ? ~0ull : 0ull};
  const uint64x2_t jZ1 = uint64x2_t{j2 == 0 ? ~0ull : 0ull, j3 == 0 ? ~0ull : 0ull};
  const uint64x2_t badTiny0 = vbicq_u64(tR0, jZ0), badTiny1 = vbicq_u64(tR1, jZ1);
  const float64x2_t vTh = vdupq_n_f64(kExpZivThresh), vOne = vdupq_n_f64(1.0);
  const uint64x2_t ok0 = vbicq_u64(vandq_u64(in0, vandq_u64(vcgeq_f64(vs0, vOne), vcltq_f64(verr0, vTh))), badTiny0);
  const uint64x2_t ok1 = vbicq_u64(vandq_u64(in1, vandq_u64(vcgeq_f64(vs1, vOne), vcltq_f64(verr1, vTh))), badTiny1);
  const uint64x2_t comb = vorrq_u64(vbicq_u64(uint64x2_t{1, 2}, ok0), vbicq_u64(uint64x2_t{4, 8}, ok1));
  return (uint32_t)(vgetq_lane_u64(comb, 0) | vgetq_lane_u64(comb, 1));
}
#endif
#endif

static inline void exp4FastImpl(const double x[4], double y[4], bool zivOk = zivExpOk()) noexcept {
#if B2_HAVE_ZIV_EXP
  if (zivOk) {
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__GNUC__) && !defined(__CUDACC__)
    if (cpuHasAvx2Fma()) {
      exp4ScalarAvx2(x, y);
      return;
    }
#elif defined(__ARM_NEON) && (defined(__aarch64__) || defined(_M_ARM64)) && !defined(__CUDACC__)
    uint32_t bad = exp4NeonZiv(vld1q_f64(x), vld1q_f64(x + 2), y, expTab128());
    while (bad) {
      const int k = __builtin_ctz(bad);
      bad &= bad - 1u;
      y[k] = std::exp(x[k]);
    }
    return;
#endif
  }
#else
  (void)zivOk;
#endif
  for (int k = 0; k < 4; ++k) y[k] = std::exp(x[k]);
}
#endif  // !B2_LOSS_HOST_DECL_ONLY

#if defined(LF_GRAD_B2_DIFF_HOST) && LF_GRAD_B2_DIFF_HOST
void exp4FastHost(const double x[4], double y[4], bool zivOk) noexcept;
#endif

static inline void exp4Fast(const double x[4], double y[4], bool zivOk = zivExpOk()) noexcept {
#if defined(LF_GRAD_B2_DIFF_HOST) && LF_GRAD_B2_DIFF_HOST
  exp4FastHost(x, y, zivOk);
#else
  exp4FastImpl(x, y, zivOk);
#endif
}

#define B2_DIFF_HAS_SIMD_DISPATCH 1

// With a host object (LF_GRAD_B2_DIFF_HOST=1), only boltz2loss_host.cpp sees
// the ISA-specific kernels and runtime dispatch; callers see declarations
// only. Keep the header-only path intact for standalone callers.
#if B2_LOSS_HOST_DECL_ONLY
void setDiffSimdTierCap(int maxTier) noexcept;
int diffSimdTierCap() noexcept;
bool diffTuContractsFma() noexcept;
int diffSimdMode() noexcept;
const char* diffSimdName(int mode) noexcept;
const char* diffSimdName() noexcept;
int lossHostSimdMode() noexcept;
const char* lossHostSimdName(int mode) noexcept;
const char* lossHostSimdName() noexcept;
#else
B2_DIFF_API int lossHostSimdMode() noexcept {
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__GNUC__) && !defined(__CUDACC__)
  if (cpuHasAvx512()) return 2;
  if (cpuHasAvx2Fma()) return 1;
#endif
  return 0;
}
B2_DIFF_API const char* lossHostSimdName(int mode) noexcept {
  switch (mode) {
    case 2: return "avx512";
    case 1: return "avx2";
    default: return "scalar";
  }
}
B2_DIFF_API const char* lossHostSimdName() noexcept { return lossHostSimdName(lossHostSimdMode()); }

struct DiffVox {
  int64_t cx, cy, cz;
  int start, count;
};

static inline void sortDiffHits(PodBuf<uint32_t>& hitB, PodBuf<double>& hitDg,
                                PodBuf<uint32_t>& tmpB, PodBuf<double>& tmpDg,
                                std::vector<uint64_t>& hitMask, std::vector<double>& hitDgDense,
                                size_t M) {
  const size_t nh = hitB.n;
  if (nh <= 1) return;
  if (nh <= 48) {
    uint32_t* __restrict__ bp = hitB.p;
    double* __restrict__ dp = hitDg.p;
    for (size_t i = 1; i < nh; ++i) {
      const uint32_t kb = bp[i];
      const double kd = dp[i];
      size_t j = i;
      while (j > 0 && bp[j - 1] > kb) {
        bp[j] = bp[j - 1];
        dp[j] = dp[j - 1];
        --j;
      }
      bp[j] = kb;
      dp[j] = kd;
    }
    return;
  }
  // L1-resident bitset + dense dg sort for M <= 8192 (all b are distinct and < M): O(nh + M/64), zero sort passes.
  if (M <= 8192) {
    const uint32_t* __restrict__ inB = hitB.p;
    const double* __restrict__ inDg = hitDg.p;
    uint64_t* __restrict__ maskP = hitMask.data();
    double* __restrict__ dgP = hitDgDense.data();
    uint32_t minW = (uint32_t)hitMask.size(), maxW = 0;
    for (size_t i = 0; i < nh; ++i) {
      const uint32_t b = inB[i];
      const uint32_t w = b >> 6;
      if (w < minW) minW = w;
      if (w > maxW) maxW = w;
      maskP[w] |= (1ull << (b & 63u));
      dgP[b] = inDg[i];
    }
    uint32_t* __restrict__ outB = hitB.p;
    double* __restrict__ outDg = hitDg.p;
    size_t k = 0;
    for (uint32_t w = minW; w <= maxW; ++w) {
      uint64_t m = maskP[w];
      if (!m) continue;
      maskP[w] = 0ull;
      const uint32_t base = w << 6;
      while (m) {
        const uint32_t b = base | (uint32_t)__builtin_ctzll(m);
        m &= m - 1ull;
        outB[k] = b;
        outDg[k] = dgP[b];
        ++k;
      }
    }
    return;
  }
  const uint32_t maxKey = (M > 0) ? (uint32_t)(M - 1) : 0u;
  int nPass = 1;
  if (maxKey >= 256u) nPass = 2;
  if (maxKey >= 65536u) nPass = 3;
  if (maxKey >= 16777216u) nPass = 4;

  uint32_t cnt[4][256];
  std::memset(cnt, 0, (size_t)nPass * 256u * sizeof(uint32_t));
  const uint32_t* __restrict__ initB = hitB.p;
  if (nPass == 2) {
    for (size_t i = 0; i < nh; ++i) {
      const uint32_t k = initB[i];
      ++cnt[0][k & 255u];
      ++cnt[1][(k >> 8) & 255u];
    }
  } else {
    for (size_t i = 0; i < nh; ++i) {
      const uint32_t k = initB[i];
      for (int p = 0; p < nPass; ++p) ++cnt[p][(k >> (p * 8)) & 255u];
    }
  }

  tmpB.clear();
  tmpDg.clear();
  tmpB.reserveExtra(nh);
  tmpDg.reserveExtra(nh);

  uint32_t* srcB = hitB.p;
  double* srcDg = hitDg.p;
  uint32_t* dstB = tmpB.p;
  double* dstDg = tmpDg.p;

  for (int p = 0; p < nPass; ++p) {
    const int shift = p * 8;
    const uint32_t topBin = (p + 1 == nPass) ? ((maxKey >> shift) & 255u) : 255u;
    uint32_t* __restrict__ cp = cnt[p];
    bool trivial = false;
    uint32_t sum = 0;
    for (uint32_t b = 0; b <= topBin; ++b) {
      const uint32_t c = cp[b];
      if (c == (uint32_t)nh) {
        trivial = true;
        break;
      }
      cp[b] = sum;
      sum += c;
    }
    if (trivial) continue;
    for (size_t i = 0; i < nh; ++i) {
      const uint32_t k = srcB[i];
      const uint32_t pos = cp[(k >> shift) & 255u]++;
      dstB[pos] = k;
      dstDg[pos] = srcDg[i];
    }
    std::swap(srcB, dstB);
    std::swap(srcDg, dstDg);
  }
  if (srcB != hitB.p) {
    tmpB.n = nh;
    tmpDg.n = nh;
    std::swap(hitB, tmpB);
    std::swap(hitDg, tmpDg);
  }
}

static inline void scanDiffNbrsScalar(
    double axt0, double axt1, double axt2, uint32_t a, double cut, double cut2,
    const DiffVox* __restrict__ buckets, const int* __restrict__ nbs, int nb0, int nb1,
    const double* __restrict__ cTx, const double* __restrict__ cTy, const double* __restrict__ cTz,
    const uint32_t* __restrict__ cB, PodBuf<uint32_t>& hitB, PodBuf<double>& hitDg) {
  for (int ni = nb0; ni < nb1; ++ni) {
    const auto& bk = buckets[(size_t)nbs[ni]];
    const int start = bk.start;
    const int cntB = bk.count;
    uint32_t* __restrict__ hbOut = hitB.reserveExtra((size_t)cntB);
    double* __restrict__ hdOut = hitDg.reserveExtra((size_t)cntB);
    size_t nh = 0;
    for (int p = 0; p < cntB; ++p) {
      const int idx = start + p;
      const uint32_t b = cB[idx];
      if (b == a) continue;
      const double d0 = axt0 - cTx[idx];
      const double d1 = axt1 - cTy[idx];
      const double d2 = axt2 - cTz[idx];
      double sq = 0;
      sq += d0 * d0;
      sq += d1 * d1;
      sq += d2 * d2;
      if (sq <= cut2) {
        const double dg = sqrtNonNeg(sq);
        if (dg < cut) {
          hbOut[nh] = b;
          hdOut[nh] = dg;
          ++nh;
        }
      }
    }
    hitB.n += nh;
    hitDg.n += nh;
  }
}

template <bool WantDx>
static inline uint32_t evalDiffHitsScalar(
    double ax0, double ax1, double ax2, double scale, bool zivOk,
    const double* __restrict__ lx0, const double* __restrict__ lx1, const double* __restrict__ lx2,
    const uint32_t* __restrict__ hitB, const double* __restrict__ hitDg, size_t nh,
    double* __restrict__ eP, uint32_t* __restrict__ mbP,
    double* __restrict__ u0P, double* __restrict__ u1P, double* __restrict__ u2P) noexcept {
  uint32_t gCnt = 0;
  for (size_t h = 0; h < nh; ++h) {
    const uint32_t b = hitB[h];
    const double dg = hitDg[h];
    const double v0 = ax0 - lx0[b] + 1e-6;
    const double v1 = ax1 - lx1[b] + 1e-6;
    const double v2 = ax2 - lx2[b] + 1e-6;
    double dp2 = 0;
    dp2 += v0 * v0;
    dp2 += v1 * v1;
    dp2 += v2 * v2;
    const double dp = sqrtNonNeg(dp2);
    const double del = std::fabs(dg - dp);
    const double exArg[4] = {-(0.5 - del), -(1.0 - del), -(2.0 - del), -(4.0 - del)};
    double exVal[4];
    exp4FastImpl(exArg, exVal, zivOk);
    double e = 0;
    if constexpr (WantDx) {
      double de = 0;
      for (int q = 0; q < 4; ++q) {
        const double s = 1.0 / (1.0 + exVal[q]);
        e += s / 4.0;
        de -= s * (1.0 - s) / 4.0;
      }
      eP[h] = e;
      if (dp != 0 && dp != dg) {
        const double g0 = de * (dp > dg ? 1.0 : -1.0);
        mbP[gCnt] = b;
        u0P[gCnt] = -scale * g0 * v0 / dp;
        u1P[gCnt] = -scale * g0 * v1 / dp;
        u2P[gCnt] = -scale * g0 * v2 / dp;
        ++gCnt;
      }
    } else {
      (void)scale; (void)mbP; (void)u0P; (void)u1P; (void)u2P;
      for (int q = 0; q < 4; ++q) e += (1.0 / (1.0 + exVal[q])) / 4.0;
      eP[h] = e;
    }
  }
  return gCnt;
}

inline std::atomic<int>& diffSimdTierCapStorage() noexcept {
  static std::atomic<int> cap{-1};
  return cap;
}

// Optional runtime SIMD tier cap for b2::diffusionLoss:
//   < 0 or >= 2 : uncapped (auto, up to AVX-512F when supported by CPU)
//   1           : cap at AVX2 (when supported by CPU, else scalar)
//   0           : force scalar
// CPU feature checks are always strictly enforced; capping can only lower the tier.
B2_DIFF_API void setDiffSimdTierCap(int maxTier) noexcept {
  diffSimdTierCapStorage().store(maxTier, std::memory_order_relaxed);
}

B2_DIFF_API int diffSimdTierCap() noexcept {
  return diffSimdTierCapStorage().load(std::memory_order_relaxed);
}

// Detect whether the current translation unit contracts a*a + c into FMA.
// Exact across all 4 IEEE-754 rounding modes: (1 + 2^-52)^2 - (1 + 2^-51) is
// 2^-104 with FMA and 0.0 (RN/RD/RZ) or 2^-52 (RU) without FMA.
B2_DIFF_API bool diffTuContractsFma() noexcept {
  static const bool yes = []() noexcept {
    volatile double a = 0x1.0000000000001p+0;
    volatile double c = -(1.0 + 0x1p-51);
    const double av = a, cv = c;
    const double r = av * av + cv;
    return r == 0x1p-104;
  }();
  return yes;
}

// Active runtime dispatch mode for b2::diffusionLoss:
//   0 = scalar, 1 = AVX2 (non-FMA), 2 = AVX-512F (non-FMA),
//   3 = AVX2 + FMA, 4 = AVX-512F + FMA.
B2_DIFF_API int diffSimdMode() noexcept {
#if defined(B2_DIFF_FORCE_SCALAR)
  return 0;
#elif (defined(__x86_64__) || defined(_M_X64)) && defined(__GNUC__) && !defined(__CUDACC__)
  const int cap = diffSimdTierCapStorage().load(std::memory_order_relaxed);
  if (cap == 0) return 0;
  const bool contract = diffTuContractsFma();
#if !defined(B2_DIFF_FORCE_AVX2)
  if ((cap < 0 || cap >= 2) && cpuHasAvx512()) return contract ? 4 : 2;
#endif
  if (cpuHasAvx2Fma()) return contract ? 3 : 1;
  return 0;
#else
  return 0;
#endif
}

B2_DIFF_API const char* diffSimdName(int mode) noexcept {
  switch (mode) {
    case 4: return "AVX-512F+FMA";
    case 3: return "AVX2+FMA";
    case 2: return "AVX-512F";
    case 1: return "AVX2";
    default: return "scalar";
  }
}

B2_DIFF_API const char* diffSimdName() noexcept {
  return diffSimdName(diffSimdMode());
}

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__GNUC__) && !defined(__CUDACC__)

#if defined(__GNUC__) && !defined(__clang__)
#define B2_DIFF_NO_CONTRACT_ATTR , optimize("fp-contract=off")
#define B2_DIFF_CLANG_FP_CONTRACT_OFF
#elif defined(__clang__)
#define B2_DIFF_NO_CONTRACT_ATTR
#define B2_DIFF_CLANG_FP_CONTRACT_OFF _Pragma("clang fp contract(off)")
#else
#define B2_DIFF_NO_CONTRACT_ATTR
#define B2_DIFF_CLANG_FP_CONTRACT_OFF
#endif

#define B2_DIFF_D2_512_NOFMA(d0, d1, d2) \
  _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(d0, d0), _mm512_mul_pd(d1, d1)), _mm512_mul_pd(d2, d2))
#define B2_DIFF_D2_512_FMA(d0, d1, d2) \
  _mm512_fmadd_pd(d2, d2, _mm512_fmadd_pd(d1, d1, _mm512_mul_pd(d0, d0)))
#define B2_DIFF_D2_256_NOFMA(d0, d1, d2) \
  _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(d0, d0), _mm256_mul_pd(d1, d1)), _mm256_mul_pd(d2, d2))
#define B2_DIFF_D2_256_FMA(d0, d1, d2) \
  _mm256_fmadd_pd(d2, d2, _mm256_fmadd_pd(d1, d1, _mm256_mul_pd(d0, d0)))
#define B2_DIFF_D2_SCALAR_NOFMA(v0, v1, v2) (((v0) * (v0) + (v1) * (v1)) + (v2) * (v2))
#define B2_DIFF_D2_SCALAR_FMA(v0, v1, v2) std::fma((v2), (v2), std::fma((v1), (v1), (v0) * (v0)))

#if B2_HAVE_ZIV_EXP
#define B2_DIFF_EXP8_VEC_AVX512(va, vexOut)                                                                        \
  __m512d vexOut;                                                                                                  \
  if (__builtin_expect(zivOk, 1)) {                                                                                \
    uint32_t bad_ = 0;                                                                                             \
    vexOut = exp8Avx512ZivVec(va, tab, bad_);                                                                      \
    if (__builtin_expect(bad_ != 0u, 0)) {                                                                         \
      alignas(64) double tmpA_[8], tmpY_[8];                                                                       \
      _mm512_store_pd(tmpA_, va);                                                                                  \
      _mm512_store_pd(tmpY_, vexOut);                                                                              \
      while (bad_) { int k_ = __builtin_ctz(bad_); bad_ &= bad_ - 1u; tmpY_[k_] = std::exp(tmpA_[k_]); }          \
      vexOut = _mm512_load_pd(tmpY_);                                                                              \
    }                                                                                                              \
  } else {                                                                                                         \
    alignas(64) double tmpA_[8], tmpY_[8];                                                                         \
    _mm512_store_pd(tmpA_, va);                                                                                    \
    for (int k_ = 0; k_ < 8; ++k_) tmpY_[k_] = std::exp(tmpA_[k_]);                                                \
    vexOut = _mm512_load_pd(tmpY_);                                                                                \
  }
#define B2_DIFF_EXP4_VEC_AVX2(va, vexOut)                                                                          \
  __m256d vexOut;                                                                                                  \
  if (__builtin_expect(zivOk, 1)) {                                                                                \
    uint32_t bad_ = 0;                                                                                             \
    vexOut = exp4Avx2ZivVec(va, tab, bad_);                                                                        \
    if (__builtin_expect(bad_ != 0u, 0)) {                                                                         \
      alignas(32) double tmpA_[4], tmpY_[4];                                                                       \
      _mm256_store_pd(tmpA_, va);                                                                                  \
      _mm256_store_pd(tmpY_, vexOut);                                                                              \
      while (bad_) { int k_ = __builtin_ctz(bad_); bad_ &= bad_ - 1u; tmpY_[k_] = std::exp(tmpA_[k_]); }          \
      vexOut = _mm256_load_pd(tmpY_);                                                                              \
    }                                                                                                              \
  } else {                                                                                                         \
    alignas(32) double tmpA_[4], tmpY_[4];                                                                         \
    _mm256_store_pd(tmpA_, va);                                                                                    \
    for (int k_ = 0; k_ < 4; ++k_) tmpY_[k_] = std::exp(tmpA_[k_]);                                                \
    vexOut = _mm256_load_pd(tmpY_);                                                                                \
  }
#define B2_DIFF_EXP4_TAIL(exArg, exVal)                                                                            \
  if (zivOk) {                                                                                                     \
    uint32_t bad = exp4Avx2Ziv(_mm256_loadu_pd(exArg), exVal, tab);                                                \
    while (bad) { int k = __builtin_ctz(bad); bad &= bad - 1u; exVal[k] = std::exp(exArg[k]); }                   \
  } else {                                                                                                         \
    for (int q = 0; q < 4; ++q) exVal[q] = std::exp(exArg[q]);                                                     \
  }
#else
#define B2_DIFF_EXP8_VEC_AVX512(va, vexOut)                                                                        \
  __m512d vexOut;                                                                                                  \
  {                                                                                                                \
    (void)zivOk;                                                                                                   \
    alignas(64) double tmpA_[8], tmpY_[8];                                                                         \
    _mm512_store_pd(tmpA_, va);                                                                                    \
    for (int k_ = 0; k_ < 8; ++k_) tmpY_[k_] = std::exp(tmpA_[k_]);                                                \
    vexOut = _mm512_load_pd(tmpY_);                                                                                \
  }
#define B2_DIFF_EXP4_VEC_AVX2(va, vexOut)                                                                          \
  __m256d vexOut;                                                                                                  \
  {                                                                                                                \
    (void)zivOk;                                                                                                   \
    alignas(32) double tmpA_[4], tmpY_[4];                                                                         \
    _mm256_store_pd(tmpA_, va);                                                                                    \
    for (int k_ = 0; k_ < 4; ++k_) tmpY_[k_] = std::exp(tmpA_[k_]);                                                \
    vexOut = _mm256_load_pd(tmpY_);                                                                                \
  }
#define B2_DIFF_EXP4_TAIL(exArg, exVal)                                                                            \
  do {                                                                                                             \
    for (int q = 0; q < 4; ++q) exVal[q] = std::exp(exArg[q]);                                                     \
  } while (0)
#endif

#define B2_DIFF_DEFINE_AVX512_KERNELS(SUFFIX, D2_VEC, D2_SCALAR)                                                   \
  __attribute__((noinline, target("avx512f,avx512dq,avx512vl,fma") B2_DIFF_NO_CONTRACT_ATTR))                     \
  static void scanDiffNbrsAvx512##SUFFIX(                                                                          \
      double axt0, double axt1, double axt2, uint32_t a, double cut, double cut2,                                  \
      const DiffVox* __restrict__ buckets, const int* __restrict__ nbs, int nb0, int nb1,                          \
      const double* __restrict__ cTx, const double* __restrict__ cTy, const double* __restrict__ cTz,              \
      const uint32_t* __restrict__ cB, PodBuf<uint32_t>& hitB, PodBuf<double>& hitDg) {                            \
    B2_DIFF_CLANG_FP_CONTRACT_OFF                                                                                  \
    const __m512d vax = _mm512_set1_pd(axt0);                                                                      \
    const __m512d vay = _mm512_set1_pd(axt1);                                                                      \
    const __m512d vaz = _mm512_set1_pd(axt2);                                                                      \
    const __m512d vcut2 = _mm512_set1_pd(cut2);                                                                    \
    const __m512d vcut = _mm512_set1_pd(cut);                                                                      \
    const __m256i va32 = _mm256_set1_epi32((int)a);                                                                \
    for (int ni = nb0; ni < nb1; ++ni) {                                                                           \
      const auto& bk = buckets[(size_t)nbs[ni]];                                                                   \
      const int start = bk.start;                                                                                  \
      const int cntB = bk.count;                                                                                   \
      uint32_t* __restrict__ hbOut = hitB.reserveExtra((size_t)cntB + 8u);                                         \
      double* __restrict__ hdOut = hitDg.reserveExtra((size_t)cntB + 8u);                                          \
      size_t nh = 0;                                                                                               \
      for (int p = 0; p < cntB; p += 8) {                                                                          \
        const int rem = cntB - p;                                                                                  \
        const uint32_t validMask = rem >= 8 ? 0xFFu : ((1u << rem) - 1u);                                          \
        const int idx = start + p;                                                                                 \
        const __m512d d0 = _mm512_sub_pd(vax, _mm512_loadu_pd(cTx + idx));                                         \
        const __m512d d1 = _mm512_sub_pd(vay, _mm512_loadu_pd(cTy + idx));                                         \
        const __m512d d2 = _mm512_sub_pd(vaz, _mm512_loadu_pd(cTz + idx));                                         \
        const __m512d vsq = D2_VEC(d0, d1, d2);                                                                    \
        uint32_t m = (uint32_t)_mm512_cmp_pd_mask(vsq, vcut2, _CMP_LE_OQ) & validMask;                             \
        if (m) {                                                                                                   \
          const __m512d vdg = _mm512_sqrt_pd(vsq);                                                                 \
          m &= (uint32_t)_mm512_cmp_pd_mask(vdg, vcut, _CMP_LT_OQ);                                                \
          if (m) {                                                                                                 \
            const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cB + idx));                     \
            const uint32_t selfM = (uint32_t)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(vb, va32)));\
            m &= ~selfM;                                                                                           \
            if (m == 0xFFu) {                                                                                      \
              _mm256_storeu_si256(reinterpret_cast<__m256i*>(hbOut + nh), vb);                                     \
              _mm512_storeu_pd(hdOut + nh, vdg);                                                                   \
              nh += 8;                                                                                             \
            } else if (m) {                                                                                        \
              _mm256_storeu_si256(reinterpret_cast<__m256i*>(hbOut + nh),                                          \
                                  _mm256_maskz_compress_epi32((__mmask8)m, vb));                                   \
              _mm512_storeu_pd(hdOut + nh, _mm512_maskz_compress_pd((__mmask8)m, vdg));                            \
              nh += (size_t)__builtin_popcount(m);                                                                 \
            }                                                                                                      \
          }                                                                                                        \
        }                                                                                                          \
      }                                                                                                            \
      hitB.n += nh;                                                                                                \
      hitDg.n += nh;                                                                                               \
    }                                                                                                              \
  }                                                                                                                \
                                                                                                                   \
  template <bool WantDx>                                                                                           \
  __attribute__((noinline, target("avx512f,avx512dq,avx512vl,fma") B2_DIFF_NO_CONTRACT_ATTR))                     \
  static uint32_t evalDiffHitsAvx512##SUFFIX(                                                                      \
      double ax0, double ax1, double ax2, double scale, bool zivOk,                                                \
      const double* __restrict__ lx0, const double* __restrict__ lx1, const double* __restrict__ lx2,              \
      const uint32_t* __restrict__ hitB, const double* __restrict__ hitDg, size_t nh,                              \
      double* __restrict__ eP, uint32_t* __restrict__ mbP,                                                         \
      double* __restrict__ u0P, double* __restrict__ u1P, double* __restrict__ u2P) noexcept {                     \
    B2_DIFF_CLANG_FP_CONTRACT_OFF                                                                                  \
    const ExpTab128& tab = expTab128();                                                                            \
    (void)tab;                                                                                                     \
    const __m512d vax0 = _mm512_set1_pd(ax0);                                                                      \
    const __m512d vax1 = _mm512_set1_pd(ax1);                                                                      \
    const __m512d vax2 = _mm512_set1_pd(ax2);                                                                      \
    const __m512d v1e6 = _mm512_set1_pd(1e-6);                                                                     \
    const __m512d vZero = _mm512_setzero_pd();                                                                     \
    const __m512d vOne = _mm512_set1_pd(1.0);                                                                      \
    const __m512d vNegOne = _mm512_set1_pd(-1.0);                                                                  \
    const __m512d v025 = _mm512_set1_pd(0.25);                                                                     \
    const __m512d vSignBit = _mm512_set1_pd(-0.0);                                                                 \
    const __m512d vNegScale = _mm512_set1_pd(-scale);                                                              \
    (void)vNegOne; (void)vNegScale;                                                                                \
    uint32_t gCnt = 0;                                                                                             \
    size_t h = 0;                                                                                                  \
    for (; h + 8 <= nh; h += 8) {                                                                                  \
      const uint32_t* bp = hitB + h;                                                                               \
      const uint32_t b0 = bp[0], b1 = bp[1], b2 = bp[2], b3 = bp[3];                                               \
      const uint32_t b4 = bp[4], b5 = bp[5], b6 = bp[6], b7 = bp[7];                                               \
      const __m512d vdg = _mm512_loadu_pd(hitDg + h);                                                              \
      const __m512d vbx0 = _mm512_setr_pd(lx0[b0], lx0[b1], lx0[b2], lx0[b3], lx0[b4], lx0[b5], lx0[b6], lx0[b7]); \
      const __m512d vbx1 = _mm512_setr_pd(lx1[b0], lx1[b1], lx1[b2], lx1[b3], lx1[b4], lx1[b5], lx1[b6], lx1[b7]); \
      const __m512d vbx2 = _mm512_setr_pd(lx2[b0], lx2[b1], lx2[b2], lx2[b3], lx2[b4], lx2[b5], lx2[b6], lx2[b7]); \
      const __m512d vv0 = _mm512_add_pd(_mm512_sub_pd(vax0, vbx0), v1e6);                                          \
      const __m512d vv1 = _mm512_add_pd(_mm512_sub_pd(vax1, vbx1), v1e6);                                          \
      const __m512d vv2 = _mm512_add_pd(_mm512_sub_pd(vax2, vbx2), v1e6);                                          \
      const __m512d vdp = _mm512_sqrt_pd(D2_VEC(vv0, vv1, vv2));                                                   \
      const __m512d vdel = _mm512_abs_pd(_mm512_sub_pd(vdg, vdp));                                                 \
      const __m512d va0 = _mm512_xor_pd(_mm512_sub_pd(_mm512_set1_pd(0.5), vdel), vSignBit);                       \
      const __m512d va1 = _mm512_xor_pd(_mm512_sub_pd(vOne, vdel), vSignBit);                                      \
      B2_DIFF_EXP8_VEC_AVX512(va0, vex0)                                                                           \
      B2_DIFF_EXP8_VEC_AVX512(va1, vex1)                                                                           \
      const __m512d vs0 = _mm512_div_pd(vOne, _mm512_add_pd(vOne, vex0));                                          \
      const __m512d vs1 = _mm512_div_pd(vOne, _mm512_add_pd(vOne, vex1));                                          \
      __m512d ve = _mm512_add_pd(_mm512_add_pd(vZero, _mm512_mul_pd(vs0, v025)), _mm512_mul_pd(vs1, v025));        \
      __m512d vde = vZero;                                                                                         \
      if constexpr (WantDx) {                                                                                      \
        vde = _mm512_sub_pd(vde, _mm512_mul_pd(_mm512_mul_pd(vs0, _mm512_sub_pd(vOne, vs0)), v025));               \
        vde = _mm512_sub_pd(vde, _mm512_mul_pd(_mm512_mul_pd(vs1, _mm512_sub_pd(vOne, vs1)), v025));               \
      }                                                                                                            \
      const __m512d va2 = _mm512_xor_pd(_mm512_sub_pd(_mm512_set1_pd(2.0), vdel), vSignBit);                       \
      const __m512d va3 = _mm512_xor_pd(_mm512_sub_pd(_mm512_set1_pd(4.0), vdel), vSignBit);                       \
      B2_DIFF_EXP8_VEC_AVX512(va2, vex2)                                                                           \
      B2_DIFF_EXP8_VEC_AVX512(va3, vex3)                                                                           \
      const __m512d vs2 = _mm512_div_pd(vOne, _mm512_add_pd(vOne, vex2));                                          \
      const __m512d vs3 = _mm512_div_pd(vOne, _mm512_add_pd(vOne, vex3));                                          \
      ve = _mm512_add_pd(_mm512_add_pd(ve, _mm512_mul_pd(vs2, v025)), _mm512_mul_pd(vs3, v025));                   \
      _mm512_storeu_pd(eP + h, ve);                                                                                \
      if constexpr (WantDx) {                                                                                      \
        vde = _mm512_sub_pd(vde, _mm512_mul_pd(_mm512_mul_pd(vs2, _mm512_sub_pd(vOne, vs2)), v025));               \
        vde = _mm512_sub_pd(vde, _mm512_mul_pd(_mm512_mul_pd(vs3, _mm512_sub_pd(vOne, vs3)), v025));               \
        const __mmask8 gm = (__mmask8)(_mm512_cmp_pd_mask(vdp, vZero, _CMP_NEQ_UQ) &                               \
                                       _mm512_cmp_pd_mask(vdp, vdg, _CMP_NEQ_UQ));                                 \
        if (__builtin_expect(gm != 0, 1)) {                                                                        \
          const __mmask8 gt = _mm512_cmp_pd_mask(vdp, vdg, _CMP_GT_OQ);                                            \
          const __m512d vg0 = _mm512_mul_pd(vde, _mm512_mask_blend_pd(gt, vNegOne, vOne));                         \
          const __m512d vsg = _mm512_mul_pd(vNegScale, vg0);                                                       \
          const __m512d vdpSafe = _mm512_mask_blend_pd(gm, vOne, vdp);                                             \
          const __m512d vu0 = _mm512_div_pd(_mm512_mul_pd(vsg, vv0), vdpSafe);                                     \
          const __m512d vu1 = _mm512_div_pd(_mm512_mul_pd(vsg, vv1), vdpSafe);                                     \
          const __m512d vu2 = _mm512_div_pd(_mm512_mul_pd(vsg, vv2), vdpSafe);                                     \
          if (__builtin_expect(gm == (__mmask8)0xFFu, 1)) {                                                        \
            _mm256_storeu_si256(reinterpret_cast<__m256i*>(mbP + gCnt),                                            \
                                _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bp)));                         \
            _mm512_storeu_pd(u0P + gCnt, vu0);                                                                     \
            _mm512_storeu_pd(u1P + gCnt, vu1);                                                                     \
            _mm512_storeu_pd(u2P + gCnt, vu2);                                                                     \
            gCnt += 8;                                                                                             \
          } else {                                                                                                 \
            alignas(64) double tu0[8], tu1[8], tu2[8];                                                             \
            _mm512_store_pd(tu0, vu0);                                                                             \
            _mm512_store_pd(tu1, vu1);                                                                             \
            _mm512_store_pd(tu2, vu2);                                                                             \
            uint32_t mm = (uint32_t)gm;                                                                            \
            while (mm) {                                                                                           \
              const int k = __builtin_ctz(mm);                                                                     \
              mm &= mm - 1u;                                                                                       \
              mbP[gCnt] = bp[k];                                                                                   \
              u0P[gCnt] = tu0[k];                                                                                  \
              u1P[gCnt] = tu1[k];                                                                                  \
              u2P[gCnt] = tu2[k];                                                                                  \
              ++gCnt;                                                                                              \
            }                                                                                                      \
          }                                                                                                        \
        }                                                                                                          \
      } else {                                                                                                     \
        (void)vde;                                                                                                 \
      }                                                                                                            \
    }                                                                                                              \
    for (; h < nh; ++h) {                                                                                          \
      const uint32_t b = hitB[h];                                                                                  \
      const double dg = hitDg[h];                                                                                  \
      const double v0 = ax0 - lx0[b] + 1e-6;                                                                       \
      const double v1 = ax1 - lx1[b] + 1e-6;                                                                       \
      const double v2 = ax2 - lx2[b] + 1e-6;                                                                       \
      const double dp = sqrtNonNeg(D2_SCALAR(v0, v1, v2));                                                         \
      const double del = std::fabs(dg - dp);                                                                       \
      const double exArg[4] = {-(0.5 - del), -(1.0 - del), -(2.0 - del), -(4.0 - del)};                            \
      double exVal[4];                                                                                             \
      B2_DIFF_EXP4_TAIL(exArg, exVal)                                                                              \
      double e = 0;                                                                                                \
      if constexpr (WantDx) {                                                                                      \
        double de = 0;                                                                                             \
        for (int q = 0; q < 4; ++q) {                                                                              \
          const double s = 1.0 / (1.0 + exVal[q]);                                                                 \
          e += s / 4.0;                                                                                            \
          de -= s * (1.0 - s) / 4.0;                                                                               \
        }                                                                                                          \
        eP[h] = e;                                                                                                 \
        if (dp != 0 && dp != dg) {                                                                                 \
          const double g0 = de * (dp > dg ? 1.0 : -1.0);                                                           \
          mbP[gCnt] = b;                                                                                           \
          u0P[gCnt] = -scale * g0 * v0 / dp;                                                                       \
          u1P[gCnt] = -scale * g0 * v1 / dp;                                                                       \
          u2P[gCnt] = -scale * g0 * v2 / dp;                                                                       \
          ++gCnt;                                                                                                  \
        }                                                                                                          \
      } else {                                                                                                     \
        (void)mbP; (void)u0P; (void)u1P; (void)u2P;                                                                \
        for (int q = 0; q < 4; ++q) e += (1.0 / (1.0 + exVal[q])) / 4.0;                                           \
        eP[h] = e;                                                                                                 \
      }                                                                                                            \
    }                                                                                                              \
    return gCnt;                                                                                                   \
  }

#define B2_DIFF_DEFINE_AVX2_KERNELS(SUFFIX, D2_VEC, D2_SCALAR)                                                     \
  __attribute__((noinline, target("avx2,fma") B2_DIFF_NO_CONTRACT_ATTR))                                           \
  static void scanDiffNbrsAvx2##SUFFIX(                                                                            \
      double axt0, double axt1, double axt2, uint32_t a, double cut, double cut2,                                  \
      const DiffVox* __restrict__ buckets, const int* __restrict__ nbs, int nb0, int nb1,                          \
      const double* __restrict__ cTx, const double* __restrict__ cTy, const double* __restrict__ cTz,              \
      const uint32_t* __restrict__ cB, PodBuf<uint32_t>& hitB, PodBuf<double>& hitDg) {                            \
    B2_DIFF_CLANG_FP_CONTRACT_OFF                                                                                  \
    const __m256d vax = _mm256_set1_pd(axt0);                                                                      \
    const __m256d vay = _mm256_set1_pd(axt1);                                                                      \
    const __m256d vaz = _mm256_set1_pd(axt2);                                                                      \
    const __m256d vcut2 = _mm256_set1_pd(cut2);                                                                    \
    const __m256d vcut = _mm256_set1_pd(cut);                                                                      \
    const __m128i va32 = _mm_set1_epi32((int)a);                                                                   \
    for (int ni = nb0; ni < nb1; ++ni) {                                                                           \
      const auto& bk = buckets[(size_t)nbs[ni]];                                                                   \
      const int start = bk.start;                                                                                  \
      const int cntB = bk.count;                                                                                   \
      uint32_t* __restrict__ hbOut = hitB.reserveExtra((size_t)cntB + 4u);                                         \
      double* __restrict__ hdOut = hitDg.reserveExtra((size_t)cntB + 4u);                                          \
      size_t nh = 0;                                                                                               \
      for (int p = 0; p < cntB; p += 4) {                                                                          \
        const int rem = cntB - p;                                                                                  \
        const uint32_t validMask = rem >= 4 ? 0xFu : ((1u << rem) - 1u);                                           \
        const int idx = start + p;                                                                                 \
        const __m256d d0 = _mm256_sub_pd(vax, _mm256_loadu_pd(cTx + idx));                                         \
        const __m256d d1 = _mm256_sub_pd(vay, _mm256_loadu_pd(cTy + idx));                                         \
        const __m256d d2 = _mm256_sub_pd(vaz, _mm256_loadu_pd(cTz + idx));                                         \
        const __m256d vsq = D2_VEC(d0, d1, d2);                                                                    \
        uint32_t m = (uint32_t)_mm256_movemask_pd(_mm256_cmp_pd(vsq, vcut2, _CMP_LE_OQ)) & validMask;              \
        if (m) {                                                                                                   \
          const __m256d vdg = _mm256_sqrt_pd(vsq);                                                                 \
          m &= (uint32_t)_mm256_movemask_pd(_mm256_cmp_pd(vdg, vcut, _CMP_LT_OQ));                                 \
          if (m) {                                                                                                 \
            const __m128i vb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(cB + idx));                        \
            const uint32_t selfM = (uint32_t)_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(vb, va32)));         \
            m &= ~selfM;                                                                                           \
            if (m == 0xFu) {                                                                                       \
              _mm_storeu_si128(reinterpret_cast<__m128i*>(hbOut + nh), vb);                                        \
              _mm256_storeu_pd(hdOut + nh, vdg);                                                                   \
              nh += 4;                                                                                             \
            } else if (m) {                                                                                        \
              alignas(32) double dgs[4];                                                                           \
              _mm256_store_pd(dgs, vdg);                                                                           \
              while (m) {                                                                                          \
                const int lane = __builtin_ctz(m);                                                                 \
                m &= m - 1u;                                                                                       \
                hbOut[nh] = cB[idx + lane];                                                                        \
                hdOut[nh] = dgs[lane];                                                                             \
                ++nh;                                                                                              \
              }                                                                                                    \
            }                                                                                                      \
          }                                                                                                        \
        }                                                                                                          \
      }                                                                                                            \
      hitB.n += nh;                                                                                                \
      hitDg.n += nh;                                                                                               \
    }                                                                                                              \
  }                                                                                                                \
                                                                                                                   \
  template <bool WantDx>                                                                                           \
  __attribute__((noinline, target("avx2,fma") B2_DIFF_NO_CONTRACT_ATTR))                                           \
  static uint32_t evalDiffHitsAvx2##SUFFIX(                                                                        \
      double ax0, double ax1, double ax2, double scale, bool zivOk,                                                \
      const double* __restrict__ lx0, const double* __restrict__ lx1, const double* __restrict__ lx2,              \
      const uint32_t* __restrict__ hitB, const double* __restrict__ hitDg, size_t nh,                              \
      double* __restrict__ eP, uint32_t* __restrict__ mbP,                                                         \
      double* __restrict__ u0P, double* __restrict__ u1P, double* __restrict__ u2P) noexcept {                     \
    B2_DIFF_CLANG_FP_CONTRACT_OFF                                                                                  \
    const ExpTab128& tab = expTab128();                                                                            \
    (void)tab;                                                                                                     \
    const __m256d vax0 = _mm256_set1_pd(ax0);                                                                      \
    const __m256d vax1 = _mm256_set1_pd(ax1);                                                                      \
    const __m256d vax2 = _mm256_set1_pd(ax2);                                                                      \
    const __m256d v1e6 = _mm256_set1_pd(1e-6);                                                                     \
    const __m256d vZero = _mm256_setzero_pd();                                                                     \
    const __m256d vOne = _mm256_set1_pd(1.0);                                                                      \
    const __m256d vNegOne = _mm256_set1_pd(-1.0);                                                                  \
    const __m256d v025 = _mm256_set1_pd(0.25);                                                                     \
    const __m256d vAbsMask = _mm256_castsi256_pd(_mm256_set1_epi64x(0x7fffffffffffffffll));                        \
    const __m256d vSignBit = _mm256_set1_pd(-0.0);                                                                 \
    const __m256d vNegScale = _mm256_set1_pd(-scale);                                                              \
    (void)vNegOne; (void)vNegScale;                                                                                \
    uint32_t gCnt = 0;                                                                                             \
    size_t h = 0;                                                                                                  \
    for (; h + 4 <= nh; h += 4) {                                                                                  \
      const uint32_t* bp = hitB + h;                                                                               \
      const uint32_t b0 = bp[0], b1 = bp[1], b2 = bp[2], b3 = bp[3];                                               \
      const __m256d vdg = _mm256_loadu_pd(hitDg + h);                                                              \
      const __m256d vbx0 = _mm256_setr_pd(lx0[b0], lx0[b1], lx0[b2], lx0[b3]);                                     \
      const __m256d vbx1 = _mm256_setr_pd(lx1[b0], lx1[b1], lx1[b2], lx1[b3]);                                     \
      const __m256d vbx2 = _mm256_setr_pd(lx2[b0], lx2[b1], lx2[b2], lx2[b3]);                                     \
      const __m256d vv0 = _mm256_add_pd(_mm256_sub_pd(vax0, vbx0), v1e6);                                          \
      const __m256d vv1 = _mm256_add_pd(_mm256_sub_pd(vax1, vbx1), v1e6);                                          \
      const __m256d vv2 = _mm256_add_pd(_mm256_sub_pd(vax2, vbx2), v1e6);                                          \
      const __m256d vdp = _mm256_sqrt_pd(D2_VEC(vv0, vv1, vv2));                                                   \
      const __m256d vdel = _mm256_and_pd(_mm256_sub_pd(vdg, vdp), vAbsMask);                                       \
      const __m256d va0 = _mm256_xor_pd(_mm256_sub_pd(_mm256_set1_pd(0.5), vdel), vSignBit);                       \
      const __m256d va1 = _mm256_xor_pd(_mm256_sub_pd(vOne, vdel), vSignBit);                                      \
      B2_DIFF_EXP4_VEC_AVX2(va0, vex0)                                                                             \
      B2_DIFF_EXP4_VEC_AVX2(va1, vex1)                                                                             \
      const __m256d vs0 = _mm256_div_pd(vOne, _mm256_add_pd(vOne, vex0));                                          \
      const __m256d vs1 = _mm256_div_pd(vOne, _mm256_add_pd(vOne, vex1));                                          \
      __m256d ve = _mm256_add_pd(_mm256_add_pd(vZero, _mm256_mul_pd(vs0, v025)), _mm256_mul_pd(vs1, v025));        \
      __m256d vde = vZero;                                                                                         \
      if constexpr (WantDx) {                                                                                      \
        vde = _mm256_sub_pd(vde, _mm256_mul_pd(_mm256_mul_pd(vs0, _mm256_sub_pd(vOne, vs0)), v025));               \
        vde = _mm256_sub_pd(vde, _mm256_mul_pd(_mm256_mul_pd(vs1, _mm256_sub_pd(vOne, vs1)), v025));               \
      }                                                                                                            \
      const __m256d va2 = _mm256_xor_pd(_mm256_sub_pd(_mm256_set1_pd(2.0), vdel), vSignBit);                       \
      const __m256d va3 = _mm256_xor_pd(_mm256_sub_pd(_mm256_set1_pd(4.0), vdel), vSignBit);                       \
      B2_DIFF_EXP4_VEC_AVX2(va2, vex2)                                                                             \
      B2_DIFF_EXP4_VEC_AVX2(va3, vex3)                                                                             \
      const __m256d vs2 = _mm256_div_pd(vOne, _mm256_add_pd(vOne, vex2));                                          \
      const __m256d vs3 = _mm256_div_pd(vOne, _mm256_add_pd(vOne, vex3));                                          \
      ve = _mm256_add_pd(_mm256_add_pd(ve, _mm256_mul_pd(vs2, v025)), _mm256_mul_pd(vs3, v025));                   \
      _mm256_storeu_pd(eP + h, ve);                                                                                \
      if constexpr (WantDx) {                                                                                      \
        vde = _mm256_sub_pd(vde, _mm256_mul_pd(_mm256_mul_pd(vs2, _mm256_sub_pd(vOne, vs2)), v025));               \
        vde = _mm256_sub_pd(vde, _mm256_mul_pd(_mm256_mul_pd(vs3, _mm256_sub_pd(vOne, vs3)), v025));               \
        const __m256d vgm = _mm256_and_pd(_mm256_cmp_pd(vdp, vZero, _CMP_NEQ_UQ),                                  \
                                          _mm256_cmp_pd(vdp, vdg, _CMP_NEQ_UQ));                                   \
        const int gm = _mm256_movemask_pd(vgm);                                                                    \
        if (__builtin_expect(gm != 0, 1)) {                                                                        \
          const __m256d vgt = _mm256_cmp_pd(vdp, vdg, _CMP_GT_OQ);                                                 \
          const __m256d vg0 = _mm256_mul_pd(vde, _mm256_blendv_pd(vNegOne, vOne, vgt));                            \
          const __m256d vsg = _mm256_mul_pd(vNegScale, vg0);                                                       \
          const __m256d vdpSafe = _mm256_blendv_pd(vOne, vdp, vgm);                                                \
          const __m256d vu0 = _mm256_div_pd(_mm256_mul_pd(vsg, vv0), vdpSafe);                                     \
          const __m256d vu1 = _mm256_div_pd(_mm256_mul_pd(vsg, vv1), vdpSafe);                                     \
          const __m256d vu2 = _mm256_div_pd(_mm256_mul_pd(vsg, vv2), vdpSafe);                                     \
          if (__builtin_expect(gm == 0xF, 1)) {                                                                    \
            _mm_storeu_si128(reinterpret_cast<__m128i*>(mbP + gCnt),                                               \
                             _mm_loadu_si128(reinterpret_cast<const __m128i*>(bp)));                             \
            _mm256_storeu_pd(u0P + gCnt, vu0);                                                                     \
            _mm256_storeu_pd(u1P + gCnt, vu1);                                                                     \
            _mm256_storeu_pd(u2P + gCnt, vu2);                                                                     \
            gCnt += 4;                                                                                             \
          } else {                                                                                                 \
            alignas(32) double tu0[4], tu1[4], tu2[4];                                                             \
            _mm256_store_pd(tu0, vu0);                                                                             \
            _mm256_store_pd(tu1, vu1);                                                                             \
            _mm256_store_pd(tu2, vu2);                                                                             \
            uint32_t mm = (uint32_t)gm;                                                                            \
            while (mm) {                                                                                           \
              const int k = __builtin_ctz(mm);                                                                     \
              mm &= mm - 1u;                                                                                       \
              mbP[gCnt] = bp[k];                                                                                   \
              u0P[gCnt] = tu0[k];                                                                                  \
              u1P[gCnt] = tu1[k];                                                                                  \
              u2P[gCnt] = tu2[k];                                                                                  \
              ++gCnt;                                                                                              \
            }                                                                                                      \
          }                                                                                                        \
        }                                                                                                          \
      } else {                                                                                                     \
        (void)vde;                                                                                                 \
      }                                                                                                            \
    }                                                                                                              \
    for (; h < nh; ++h) {                                                                                          \
      const uint32_t b = hitB[h];                                                                                  \
      const double dg = hitDg[h];                                                                                  \
      const double v0 = ax0 - lx0[b] + 1e-6;                                                                       \
      const double v1 = ax1 - lx1[b] + 1e-6;                                                                       \
      const double v2 = ax2 - lx2[b] + 1e-6;                                                                       \
      const double dp = sqrtNonNeg(D2_SCALAR(v0, v1, v2));                                                         \
      const double del = std::fabs(dg - dp);                                                                       \
      const double exArg[4] = {-(0.5 - del), -(1.0 - del), -(2.0 - del), -(4.0 - del)};                            \
      double exVal[4];                                                                                             \
      B2_DIFF_EXP4_TAIL(exArg, exVal)                                                                              \
      double e = 0;                                                                                                \
      if constexpr (WantDx) {                                                                                      \
        double de = 0;                                                                                             \
        for (int q = 0; q < 4; ++q) {                                                                              \
          const double s = 1.0 / (1.0 + exVal[q]);                                                                 \
          e += s / 4.0;                                                                                            \
          de -= s * (1.0 - s) / 4.0;                                                                               \
        }                                                                                                          \
        eP[h] = e;                                                                                                 \
        if (dp != 0 && dp != dg) {                                                                                 \
          const double g0 = de * (dp > dg ? 1.0 : -1.0);                                                           \
          mbP[gCnt] = b;                                                                                           \
          u0P[gCnt] = -scale * g0 * v0 / dp;                                                                       \
          u1P[gCnt] = -scale * g0 * v1 / dp;                                                                       \
          u2P[gCnt] = -scale * g0 * v2 / dp;                                                                       \
          ++gCnt;                                                                                                  \
        }                                                                                                          \
      } else {                                                                                                     \
        (void)mbP; (void)u0P; (void)u1P; (void)u2P;                                                                \
        for (int q = 0; q < 4; ++q) e += (1.0 / (1.0 + exVal[q])) / 4.0;                                           \
        eP[h] = e;                                                                                                 \
      }                                                                                                            \
    }                                                                                                              \
    return gCnt;                                                                                                   \
  }

B2_DIFF_DEFINE_AVX512_KERNELS(NoFma, B2_DIFF_D2_512_NOFMA, B2_DIFF_D2_SCALAR_NOFMA)
B2_DIFF_DEFINE_AVX512_KERNELS(Fma, B2_DIFF_D2_512_FMA, B2_DIFF_D2_SCALAR_FMA)
B2_DIFF_DEFINE_AVX2_KERNELS(NoFma, B2_DIFF_D2_256_NOFMA, B2_DIFF_D2_SCALAR_NOFMA)
B2_DIFF_DEFINE_AVX2_KERNELS(Fma, B2_DIFF_D2_256_FMA, B2_DIFF_D2_SCALAR_FMA)

__attribute__((noinline, target("avx512f") B2_DIFF_NO_CONTRACT_ATTR))
static void scatterDiffRowAvx512(const double* __restrict__ up, const uint32_t* __restrict__ mb,
                                 size_t pos, size_t end, double denLddt,
                                 double* __restrict__ dxa, uint32_t a) noexcept {
  B2_DIFF_CLANG_FP_CONTRACT_OFF
  const __m512d vden = _mm512_set1_pd(denLddt);
  double dla = dxa[a];
  for (; pos + 8 <= end; pos += 8) {
    alignas(64) double gs[8];
    _mm512_store_pd(gs, _mm512_div_pd(_mm512_loadu_pd(up + pos), vden));
    dla += gs[0]; dxa[mb[pos + 0]] -= gs[0];
    dla += gs[1]; dxa[mb[pos + 1]] -= gs[1];
    dla += gs[2]; dxa[mb[pos + 2]] -= gs[2];
    dla += gs[3]; dxa[mb[pos + 3]] -= gs[3];
    dla += gs[4]; dxa[mb[pos + 4]] -= gs[4];
    dla += gs[5]; dxa[mb[pos + 5]] -= gs[5];
    dla += gs[6]; dxa[mb[pos + 6]] -= gs[6];
    dla += gs[7]; dxa[mb[pos + 7]] -= gs[7];
  }
  for (; pos < end; ++pos) {
    const double g = up[pos] / denLddt;
    dla += g;
    dxa[mb[pos]] -= g;
  }
  dxa[a] = dla;
}

__attribute__((noinline, target("avx2") B2_DIFF_NO_CONTRACT_ATTR))
static void scatterDiffRowAvx2(const double* __restrict__ up, const uint32_t* __restrict__ mb,
                               size_t pos, size_t end, double denLddt,
                               double* __restrict__ dxa, uint32_t a) noexcept {
  B2_DIFF_CLANG_FP_CONTRACT_OFF
  const __m256d vden = _mm256_set1_pd(denLddt);
  double dla = dxa[a];
  for (; pos + 4 <= end; pos += 4) {
    alignas(32) double gs[4];
    _mm256_store_pd(gs, _mm256_div_pd(_mm256_loadu_pd(up + pos), vden));
    dla += gs[0]; dxa[mb[pos + 0]] -= gs[0];
    dla += gs[1]; dxa[mb[pos + 1]] -= gs[1];
    dla += gs[2]; dxa[mb[pos + 2]] -= gs[2];
    dla += gs[3]; dxa[mb[pos + 3]] -= gs[3];
  }
  for (; pos < end; ++pos) {
    const double g = up[pos] / denLddt;
    dla += g;
    dxa[mb[pos]] -= g;
  }
  dxa[a] = dla;
}

#undef B2_DIFF_DEFINE_AVX512_KERNELS
#undef B2_DIFF_DEFINE_AVX2_KERNELS
#undef B2_DIFF_EXP8_VEC_AVX512
#undef B2_DIFF_EXP4_VEC_AVX2
#undef B2_DIFF_EXP4_TAIL
#undef B2_DIFF_D2_512_NOFMA
#undef B2_DIFF_D2_512_FMA
#undef B2_DIFF_D2_256_NOFMA
#undef B2_DIFF_D2_256_FMA
#undef B2_DIFF_D2_SCALAR_NOFMA
#undef B2_DIFF_D2_SCALAR_FMA
#undef B2_DIFF_NO_CONTRACT_ATTR
#undef B2_DIFF_CLANG_FP_CONTRACT_OFF

#endif
#endif

// 0-ULP bit-identical crossEntropy using Ziv-certified SIMD exp (AVX-512 / AVX2 / NEON) and branchless SIMD gradient update.
template <class R>
static inline double crossEntropyFastImpl(const R* __restrict__ lg, int K, int bin, double scale, double* __restrict__ g) {
  if (K <= 0 || bin < 0 || bin >= K) return 0;
  if (K > 128) return of3::crossEntropy(lg, K, bin, scale, g);
  if constexpr (!std::is_same_v<R, float> && !std::is_same_v<R, double>) {
    return of3::crossEntropy(lg, K, bin, scale, g);
  }
#if B2_HAVE_ZIV_EXP && !B2_LOSS_HOST_DECL_ONLY
  if (!zivExpOk()) return of3::crossEntropy(lg, K, bin, scale, g);
  {
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__GNUC__) && !defined(__CUDACC__)
    if (K >= 8 && cpuHasAvx512()) {
      alignas(64) double ex[128];
      double other = 0, z = 0;
      const double loss = crossEntropyExpAvx512(lg, K, bin, ex, other, z);
      if (g) {
        ex[bin] = -other;
        xentGradAvx512(ex, K, scale, z, g);
      }
      return loss;
    }
    if (K >= 4 && cpuHasAvx2Fma()) {
      alignas(32) double ex[128];
      double other = 0, z = 0;
      const double loss = crossEntropyExpAvx2(lg, K, bin, ex, other, z);
      if (g) {
        ex[bin] = -other;
        xentGradAvx2(ex, K, scale, z, g);
      }
      return loss;
    }
#elif defined(__ARM_NEON) && (defined(__aarch64__) || defined(_M_ARM64)) && !defined(__CUDACC__)
    if (K >= 4) {
      const ExpTab128& tab = expTab128();
      double mx = (double)lg[0];
      if constexpr (std::is_same_v<R, float>) {
        float32x4_t vmax4 = vld1q_f32(lg);
        int k = 4;
        for (; k + 4 <= K; k += 4) vmax4 = vmaxq_f32(vmax4, vld1q_f32(lg + k));
        float mxF = vmaxvq_f32(vmax4);
        for (; k < K; ++k) { const float v = lg[k]; if (v > mxF) mxF = v; }
        mx = (double)mxF;
        if (__builtin_expect(!(mx == mx), 0)) {
          mx = (double)lg[0];
          for (int i = 1; i < K; ++i) mx = std::max(mx, (double)lg[i]);
        }
      } else {
        for (int k = 1; k < K; ++k) mx = std::max(mx, (double)lg[k]);
      }
      double ex[128];
      const float64x2_t vmx = vdupq_n_f64(mx);
      for (int base = 0; base < K; base += 64) {
        const int lim = K - base < 64 ? K - base : 64;
        uint64_t bad = 0;
        int k = 0;
        if constexpr (std::is_same_v<R, float>) {
          for (; k + 4 <= lim; k += 4) {
            const float32x4_t f4 = vld1q_f32(lg + base + k);
            bad |= (uint64_t)exp4NeonZiv(vsubq_f64(vcvt_f64_f32(vget_low_f32(f4)), vmx),
                                         vsubq_f64(vcvt_f64_f32(vget_high_f32(f4)), vmx), ex + base + k, tab) << k;
          }
        } else if constexpr (std::is_same_v<R, double>) {
          for (; k + 4 <= lim; k += 4) {
            bad |= (uint64_t)exp4NeonZiv(vsubq_f64(vld1q_f64(lg + base + k), vmx),
                                         vsubq_f64(vld1q_f64(lg + base + k + 2), vmx),
                                         ex + base + k, tab) << k;
          }
        }
        for (; k < lim; ++k) ex[base + k] = std::exp((double)lg[base + k] - mx);
        while (bad) {
          const int idx = __builtin_ctzll(bad);
          bad &= bad - 1ull;
          ex[base + idx] = std::exp((double)lg[base + idx] - mx);
        }
      }
      double other = 0;
      for (int k = 0; k < bin; ++k) other += ex[k];
      for (int k = bin + 1; k < K; ++k) other += ex[k];
      const double target = (double)lg[bin] - mx;
      const double z = ex[bin] + other;
      if (g) {
        ex[bin] = -other;
        const float64x2_t vz = vdupq_n_f64(z);
        const float64x2_t vsc = vdupq_n_f64(scale);
        int k = 0;
        for (; k + 4 <= K; k += 4) {
          const float64x2_t q0 = vdivq_f64(vld1q_f64(ex + k), vz);
          const float64x2_t q1 = vdivq_f64(vld1q_f64(ex + k + 2), vz);
#if defined(__GNUC__) || defined(__clang__)
          using v2d = double __attribute__((vector_size(16)));
          vst1q_f64(g + k,     (float64x2_t)((v2d)vld1q_f64(g + k)     + (v2d)vsc * (v2d)q0));
          vst1q_f64(g + k + 2, (float64x2_t)((v2d)vld1q_f64(g + k + 2) + (v2d)vsc * (v2d)q1));
#else
          vst1q_f64(g + k,     vaddq_f64(vld1q_f64(g + k),     vmulq_f64(vsc, q0)));
          vst1q_f64(g + k + 2, vaddq_f64(vld1q_f64(g + k + 2), vmulq_f64(vsc, q1)));
#endif
        }
        for (; k < K; ++k) g[k] += scale * (ex[k] / z);
      }
      return target == 0 ? std::log1p(other) : std::log(z) - target;
    }
#endif
  }
#endif
  double mx = (double)lg[0];
  for (int k = 1; k < K; ++k) mx = std::max(mx, (double)lg[k]);
  double ex[128];
  double other = 0;
  for (int k = 0; k < bin; ++k) {
    const double e = std::exp((double)lg[k] - mx);
    ex[k] = e;
    other += e;
  }
  for (int k = bin + 1; k < K; ++k) {
    const double e = std::exp((double)lg[k] - mx);
    ex[k] = e;
    other += e;
  }
  const double target = (double)lg[bin] - mx;
  const double z = std::exp(target) + other;
  if (g) {
    ex[bin] = -other;
    for (int k = 0; k < K; ++k) g[k] += scale * (ex[k] / z);
  }
  return target == 0 ? std::log1p(other) : std::log(z) - target;
}

#if defined(LF_GRAD_B2_DIFF_HOST) && LF_GRAD_B2_DIFF_HOST
double crossEntropyFastHost(const float* lg, int K, int bin, double scale, double* g);
double crossEntropyFastHost(const double* lg, int K, int bin, double scale, double* g);
#endif

template <class R>
inline double crossEntropyFast(const R* __restrict__ lg, int K, int bin, double scale, double* __restrict__ g) {
#if defined(LF_GRAD_B2_DIFF_HOST) && LF_GRAD_B2_DIFF_HOST
  if constexpr (std::is_same_v<R, float> || std::is_same_v<R, double>) {
    return crossEntropyFastHost(lg, K, bin, scale, g);
  } else {
    return crossEntropyFastImpl(lg, K, bin, scale, g);
  }
#else
  return crossEntropyFastImpl(lg, K, bin, scale, g);
#endif
}

struct EdgeBinTable {
  int K = 0;
  double lo = 0.0;
  std::vector<double> edges;

  EdgeBinTable(double loVal, double hiVal, int kBins) : K(kBins), lo(loVal) {
    if (K > 2) {
      edges.resize((size_t)(K - 1));
      for (int k = 0; k < K - 1; ++k) edges[(size_t)k] = loVal + (hiVal - loVal) * k / (K - 2);
    }
  }
  inline int operator()(double v) const noexcept {
    if (K <= 1 || std::isnan(v)) return 0;
    if (K == 2) return v > lo ? 1 : 0;
    // v > edges[k] holds iff edges[k] < v, i.e., for indices [0, lower_bound(v)).
    return (int)(std::lower_bound(edges.begin(), edges.end(), v) - edges.begin());
  }
};

struct B2FrameBasis {
  double e1[3], e2[3], e3[3], o[3];

  static inline B2FrameBasis make(const std::vector<double>& x, const std::array<int, 3>& fi) noexcept {
    B2FrameBasis B{};
    double w1[3], w2[3], n1 = 0, n2 = 0;
    for (int p = 0; p < 3; ++p) {
      B.o[p] = x[(size_t)fi[1] * 3 + (size_t)p];
      w1[p] = x[(size_t)fi[0] * 3 + (size_t)p] - B.o[p];
      w2[p] = x[(size_t)fi[2] * 3 + (size_t)p] - B.o[p];
      n1 += w1[p] * w1[p];
      n2 += w2[p] * w2[p];
    }
    n1 = std::sqrt(n1) + 1e-5;
    n2 = std::sqrt(n2) + 1e-5;
    double a = 0, b = 0;
    for (int p = 0; p < 3; ++p) {
      w1[p] /= n1;
      w2[p] /= n2;
      B.e1[p] = w1[p] + w2[p];
      B.e2[p] = w2[p] - w1[p];
      a += B.e1[p] * B.e1[p];
      b += B.e2[p] * B.e2[p];
    }
    a = std::sqrt(a) + 1e-5;
    b = std::sqrt(b) + 1e-5;
    for (int p = 0; p < 3; ++p) {
      B.e1[p] /= a;
      B.e2[p] /= b;
    }
    B.e3[0] = B.e1[1] * B.e2[2] - B.e1[2] * B.e2[1];
    B.e3[1] = B.e1[2] * B.e2[0] - B.e1[0] * B.e2[2];
    B.e3[2] = B.e1[0] * B.e2[1] - B.e1[1] * B.e2[0];
    return B;
  }

  inline void apply(const std::vector<double>& x, int bj, double out[3]) const noexcept {
    const size_t j3 = (size_t)bj * 3;
    const double d0 = x[j3] - o[0], d1 = x[j3 + 1] - o[1], d2 = x[j3 + 2] - o[2];
    out[0] = e1[0] * d0 + e1[1] * d1 + e1[2] * d2;
    out[1] = e2[0] * d0 + e2[1] * d1 + e2[2] * d2;
    out[2] = e3[0] * d0 + e3[1] * d1 + e3[2] * d2;
  }
};

}  // namespace detail

// the Boltz-2 token selections over of3::Layout (from the batch's slot names, aatype - AF3's alphabet, UNK 20, an
// unknown base 30 - and its modified flags)
struct Layout {
  const of3::Layout* L = nullptr;
  int n = 0, dense = 0;
  std::vector<int> rep, center;                 // [n]: the distogram atom and the centre atom, slots
  std::vector<char> polymer;                    // [n]: not NONPOLYMER (an R-set token, where its centre is resolved)
  std::vector<std::array<int, 3>> frame;        // [n]: a polymer token's (a, b, c); with no frame, its first atom x3
  std::vector<char> hasFrame;                   // [n]: the featuriser found one (a ligand's: per structure, below)
  std::vector<int> ligandChain;                 // [n]: a ligand token's chain in `chains` (>= 3 atoms), -1 none
  std::vector<std::vector<int>> chains;         // each such chain's atom slots, in order
  bool nucleotide(int t) const { return L->nucleotide(t); }
};

inline Layout makeLayout(const of3::Layout& L, const int* names, const int* aatype, const int* isModified) {
  if (L.n < 0 || L.dense < 0)
    throw std::invalid_argument("b2::makeLayout: negative token or dense slot count");
  Layout B; B.L = &L; B.n = L.n; B.dense = L.dense;
  const int n = L.n;
  size_t total = 0;
  if (n > 0) {
    if (L.start.size() < (size_t)n || L.ligand.size() < (size_t)n ||
        L.asym.size() < (size_t)n || L.protein.size() < (size_t)n)
      throw std::invalid_argument("b2::makeLayout: token metadata vector shorter than L.n");
    if (L.dense > 0) {
      if ((size_t)n > std::numeric_limits<size_t>::max() / (size_t)L.dense)
        throw std::invalid_argument("b2::makeLayout: L.n * L.dense overflows size_t");
      total = (size_t)n * (size_t)L.dense;
      if (L.exists.size() < total)
        throw std::invalid_argument("b2::makeLayout: exists shorter than L.n * L.dense");
    }
  }
  B.rep.assign((size_t)n, -1);
  B.center.assign((size_t)n, -1);
  B.polymer.assign((size_t)n, 0);
  B.hasFrame.assign((size_t)n, 0);
  B.frame.assign((size_t)n, {-1, -1, -1});
  B.ligandChain.assign((size_t)n, -1);

  detail::FlatIntMap ligAsymMap;
  ligAsymMap.init(32);
  std::vector<std::pair<int, std::vector<int>>> byAsym;

  constexpr uint32_t kN   = detail::packLit4("N");
  constexpr uint32_t kCA  = detail::packLit4("CA");
  constexpr uint32_t kC   = detail::packLit4("C");
  constexpr uint32_t kCB  = detail::packLit4("CB");
  constexpr uint32_t kC1p = detail::packLit4("C1'");
  constexpr uint32_t kC3p = detail::packLit4("C3'");
  constexpr uint32_t kC4p = detail::packLit4("C4'");
  constexpr uint32_t kC4  = detail::packLit4("C4");
  constexpr uint32_t kC2  = detail::packLit4("C2");

  for (int t = 0; t < n; ++t) {
    const int first = L.start[t];
    B.frame[t] = {first, first, first};
    if (L.ligand[t]) {
      B.rep[t] = B.center[t] = first;
      if ((byAsym.size() + 1) * 2 >= ligAsymMap.slots.size()) {
        detail::FlatIntMap grown;
        grown.init((byAsym.size() + 1) * 2);
        for (size_t i = 0; i < byAsym.size(); ++i) {
          bool ins = false;
          grown.findOrInsert(byAsym[i].first, (int)i, ins);
        }
        ligAsymMap = std::move(grown);
      }
      bool ins = false;
      const int cid = ligAsymMap.findOrInsert(L.asym[t], (int)byAsym.size(), ins);
      if (ins) byAsym.push_back({L.asym[t], {}});
      if (first >= 0) {
        if (L.dense <= 0)
          throw std::invalid_argument("b2::makeLayout: ligand atom requires positive L.dense");
        if ((size_t)first >= total)
          throw std::out_of_range("b2::makeLayout: ligand atom index out of range");
        byAsym[(size_t)cid].second.push_back(first);
      }
      continue;
    }

    B.polymer[t] = 1;
    const bool modified = isModified && isModified[t] > 0;
    const int aa = aatype ? aatype[t] : -1;
    if (L.protein[t]) {
      if (modified) { B.rep[t] = B.center[t] = first; continue; }
      int ca = -1, cb = -1, nn = -1, cc = -1;
      for (int k = 0; k < L.dense; ++k) {
        const size_t i = (size_t)t * (size_t)L.dense + (size_t)k;
        if (!L.exists[i]) continue;
        if (!names) throw std::invalid_argument("b2::makeLayout: null names for polymer atom");
        int len = 0;
        const uint32_t u = detail::packSlotName4(names + i * 4, len);
        if (len == 4) continue;
        if (ca < 0 && u == kCA) ca = (int)i;
        if (cb < 0 && u == kCB) cb = (int)i;
        if (nn < 0 && u == kN) nn = (int)i;
        if (cc < 0 && u == kC) cc = (int)i;
      }
      B.center[t] = ca;
      B.rep[t] = aa == 7 ? ca : cb >= 0 ? cb : ca;
      if (aa != 20 && nn >= 0 && ca >= 0 && cc >= 0) { B.frame[t] = {nn, ca, cc}; B.hasFrame[t] = 1; }
    } else {
      int c1 = -1, c3 = -1, c4p = -1, c4 = -1, c2 = -1;
      for (int k = 0; k < L.dense; ++k) {
        const size_t i = (size_t)t * (size_t)L.dense + (size_t)k;
        if (!L.exists[i]) continue;
        if (!names) throw std::invalid_argument("b2::makeLayout: null names for polymer atom");
        int len = 0;
        const uint32_t u = detail::packSlotName4(names + i * 4, len);
        if (len == 4) continue;
        if (c1 < 0 && u == kC1p) c1 = (int)i;
        if (c3 < 0 && u == kC3p) c3 = (int)i;
        if (c4p < 0 && u == kC4p) c4p = (int)i;
        if (c4 < 0 && u == kC4) c4 = (int)i;
        if (c2 < 0 && u == kC2) c2 = (int)i;
      }
      if (modified) B.rep[t] = B.center[t] = first;
      else {
        B.center[t] = c1;
        const bool purine = aa == 22 || aa == 23 || aa == 26 || aa == 27;
        B.rep[t] = aa == 30 ? c1 : purine ? c4 : c2;
      }
      if (c1 >= 0 && c3 >= 0 && c4p >= 0) { B.frame[t] = {c1, c3, c4p}; B.hasFrame[t] = 1; }
    }
  }
  for (auto& [asym, atoms] : byAsym) {
    (void)asym;
    if (atoms.size() < 3) continue;
    const int c = (int)B.chains.size();
    B.chains.push_back(atoms);
    for (int a : atoms) B.ligandChain[(size_t)(a / L.dense)] = c;
  }
  return B;
}

inline double dist(const std::vector<double>& x, size_t a, size_t b) {     // torch.cdist's: no eps
  double d2 = 0; for (int p = 0; p < 3; ++p) { double e = x[a * 3 + p] - x[b * 3 + p]; d2 += e * e; } return detail::sqrtNonNeg(d2);
}

// ---------------------------------------------------------------- diffusion (AtomDiffusion.compute_loss)
struct Diffusion { double mse = 0, lddt = 0, total = 0; };
struct DiffusionWeights { double dna = 5, rna = 5, ligand = 10, sigmaData = 16, mse = 1; };
// one diffusion sample: x the denoised positions, xt/gm the truth and its resolved mask, sigma its noise level;
// total = (sigma^2 + sd^2) / (sigma sd)^2 mse + (1 - smooth lddt), and dx += d total / d x * scale. `smoothLddt` (null:
// Boltz-2's own below) computes 1 - lddt and adds its scaled gradient - of3dev::SmoothLddt on the device, whose eps
// are OpenFold3's (test-boltz2loss says by how much that moves it)

#if defined(LF_GRAD_B2_DIFF_HOST) && LF_GRAD_B2_DIFF_HOST && !defined(LF_GRAD_B2_DIFF_HOST_IMPL)
Diffusion diffusionLoss(const Layout& B, const std::vector<double>& x, const std::vector<double>& xt,
                        const std::vector<double>& gm, double sigma, const DiffusionWeights& W,
                        std::vector<double>* dx, double scale = 1,
                        const std::function<double(double, std::vector<double>*)>& smoothLddt = {});
#else
B2_DIFF_API Diffusion diffusionLoss(const Layout& B, const std::vector<double>& x, const std::vector<double>& xt,
                                    const std::vector<double>& gm, double sigma, const DiffusionWeights& W,
                                    std::vector<double>* dx, double scale = 1,
                                    const std::function<double(double, std::vector<double>*)>& smoothLddt = {}) {
  Diffusion D;
  if (!B.L || B.L->n <= 0 || B.L->dense <= 0) {
    if (B.L && B.L->n == 0 && B.L->dense > 0) {
      D.lddt = smoothLddt ? smoothLddt(scale, dx) : 1.0;
      D.total = D.lddt;
    }
    return D;
  }
  const of3::Layout& L = *B.L;
  const size_t A = L.atoms();
  const size_t nValid = std::min({A, L.exists.size(), gm.size(), x.size() / 3, xt.size() / 3});
  const double lw = (sigma * sigma + W.sigmaData * W.sigmaData) / ((sigma * W.sigmaData) * (sigma * W.sigmaData));
  std::vector<double> wa(nValid, 0);
  std::vector<size_t> live;
  live.reserve(nValid);
  double sw = 0;
  for (size_t i = 0; i < nValid; ++i) {
    if (!L.exists[i] || !(gm[i] > 0)) continue;
    const int tk = (int)(i / (size_t)L.dense);
    wa[i] = 1 + W.dna * L.dna[tk] + W.rna * L.rna[tk] + W.ligand * L.ligand[tk];
    sw += wa[i];
    live.push_back(i);
  }
  {
    double R[3][3], tr[3];
    of3::weightedAlign(xt, x, wa, R, tr);
    const double den = 3 * sw + 1e-5;
    for (size_t i : live)
      for (int p = 0; p < 3; ++p) {
        double al = tr[p]; for (int c = 0; c < 3; ++c) al += R[p][c] * xt[i * 3 + c];
        const double e = x[i * 3 + p] - al;
        D.mse += wa[i] * e * e / den;
        if (dx && i * 3 + (size_t)p < dx->size()) (*dx)[i * 3 + p] += scale * W.mse * lw * 2 * wa[i] * e / den;
      }
  }
  if (smoothLddt) D.lddt = smoothLddt(scale, dx);
  else {
    const size_t M = live.size();
    struct LddtTerm { size_t l, m; double e; bool hasGrad; double u[3]; };
    bool gridSafe = (M >= 64);
    bool anyNuc = false;
    std::vector<uint8_t> isNuc(M, 0), xtFin(M, 0);
    std::vector<double> lx0(M), lx1(M), lx2(M), lxt0(M), lxt1(M), lxt2(M);
    for (size_t a = 0; a < M; ++a) {
      const size_t l = live[a];
      const uint8_t nuc = (uint8_t)L.nucleotide((int)(l / (size_t)L.dense));
      isNuc[a] = nuc;
      if (nuc) anyNuc = true;
      lx0[a] = x[l * 3]; lx1[a] = x[l * 3 + 1]; lx2[a] = x[l * 3 + 2];
      const double tx = xt[l * 3], ty = xt[l * 3 + 1], tz = xt[l * 3 + 2];
      lxt0[a] = tx; lxt1[a] = ty; lxt2[a] = tz;
      if (std::isfinite(tx) && std::isfinite(ty) && std::isfinite(tz)) {
        xtFin[a] = 1;
        if (!(std::fabs(tx) < 1e13 && std::fabs(ty) < 1e13 && std::fabs(tz) < 1e13)) gridSafe = false;
      }
    }

    if (!gridSafe) {
      std::vector<LddtTerm> terms;
      double num = 0, cnt = 0;
      for (size_t a = 0; a < M; ++a) {
        if (!xtFin[a]) continue;
        const size_t l = live[a];
        const double cut = isNuc[a] ? 30.0 : 15.0;
        const bool zivOk = detail::zivExpOk();
        for (size_t b = 0; b < M; ++b) {
          if (a == b || !xtFin[b]) continue;
          const size_t m = live[b];
          const double dg = dist(xt, l, m);
          if (!(dg < cut)) continue;
          LddtTerm lt{l, m, 0.0, false, {0.0, 0.0, 0.0}};
          double v[3], d2 = 0;
          for (int p = 0; p < 3; ++p) { v[p] = x[l * 3 + (size_t)p] - x[m * 3 + (size_t)p] + 1e-6; d2 += v[p] * v[p]; }
          const double dp = detail::sqrtNonNeg(d2);
          const double del = std::fabs(dg - dp);
          const double exArg[4] = {-(0.5 - del), -(1.0 - del), -(2.0 - del), -(4.0 - del)};
          double exVal[4];
          detail::exp4FastImpl(exArg, exVal, zivOk);
          double e = 0, de = 0;
          for (int q = 0; q < 4; ++q) {
            const double s = 1.0 / (1.0 + exVal[q]);
            e += s / 4.0;
            de -= s * (1.0 - s) / 4.0;
          }
          lt.e = e;
          // Count the pair, but take the zero subgradient of the shifted norm or absolute error at zero.
          if (dx && dp != 0 && dp != dg) {
            lt.hasGrad = true;
            const double g0 = de * (dp > dg ? 1.0 : -1.0);
            for (int p = 0; p < 3; ++p) lt.u[p] = -scale * g0 * v[p] / dp;
          }
          num += lt.e; cnt += 1;
          if (lt.hasGrad) terms.push_back(lt);
        }
      }
      const double denLddt = cnt + 1e-5;
      D.lddt = 1 - num / denLddt;
      if (dx) for (const auto& lt : terms)
        for (int p = 0; p < 3; ++p) {
          const double g = lt.u[p] / denLddt;
          if (lt.l * 3 + (size_t)p < dx->size()) (*dx)[lt.l * 3 + (size_t)p] += g;
          if (lt.m * 3 + (size_t)p < dx->size()) (*dx)[lt.m * 3 + (size_t)p] -= g;
        }
    } else {
      // Exact 15.0625 A (241/16) voxels: +-1 cells cover 15.0 A (protein/ligand) and +-2 cells cover 30.125 > 30.0 A (nucleotide).
      constexpr double invCell = 16.0 / 241.0;
      size_t hcap = 64;
      while (hcap < M * 2u + 16u) hcap <<= 1;
      const size_t hmask = hcap - 1;
      std::vector<uint32_t> htab(hcap, 0u);
      std::vector<detail::DiffVox> buckets;
      buckets.reserve(M / 4 + 16);
      std::vector<int> atomBid(M, -1);

      for (size_t b = 0; b < M; ++b) {
        if (!xtFin[b]) continue;
        const int64_t cx = (int64_t)std::floor(lxt0[b] * invCell);
        const int64_t cy = (int64_t)std::floor(lxt1[b] * invCell);
        const int64_t cz = (int64_t)std::floor(lxt2[b] * invCell);
        size_t pos = (size_t)detail::hashVoxel(cx, cy, cz) & hmask;
        while (true) {
          const uint32_t slot = htab[pos];
          if (slot == 0u) {
            const int bid = (int)buckets.size();
            htab[pos] = (uint32_t)(bid + 1);
            buckets.push_back({cx, cy, cz, 0, 1});
            atomBid[b] = bid;
            break;
          }
          auto& bk = buckets[(size_t)(slot - 1u)];
          if (bk.cx == cx && bk.cy == cy && bk.cz == cz) {
            ++bk.count;
            atomBid[b] = (int)(slot - 1u);
            break;
          }
          pos = (pos + 1) & hmask;
        }
      }
      int totalFin = 0;
      for (auto& bk : buckets) { bk.start = totalFin; totalFin += bk.count; bk.count = 0; }
      // SoA voxel coordinates + indices with 8-lane zero tail padding for safe unmasked AVX-512/AVX2 loads.
      std::vector<double> cTx((size_t)totalFin + 8, 0.0);
      std::vector<double> cTy((size_t)totalFin + 8, 0.0);
      std::vector<double> cTz((size_t)totalFin + 8, 0.0);
      std::vector<uint32_t> cB((size_t)totalFin + 8, 0u);
      for (size_t b = 0; b < M; ++b) {
        const int bid = atomBid[b];
        if (bid >= 0) {
          auto& bk = buckets[(size_t)bid];
          const size_t dst = (size_t)(bk.start + bk.count++);
          cTx[dst] = lxt0[b];
          cTy[dst] = lxt1[b];
          cTz[dst] = lxt2[b];
          cB[dst] = (uint32_t)b;
        }
      }

      // Precompute non-empty neighbor bucket lists once per bucket (eliminates all hash probes from the atom loop).
      const size_t nBk = buckets.size();
      std::vector<int> nbr1Off(nBk + 1, 0), nbr2Off(anyNuc ? nBk + 1 : 0, 0);
      std::vector<int> nbr1Ids, nbr2Ids;
      nbr1Ids.reserve(nBk * 27);
      if (anyNuc) nbr2Ids.reserve(nBk * 125);
      const int64_t maxR = anyNuc ? 2 : 1;
      for (size_t bid = 0; bid < nBk; ++bid) {
        const int64_t cx = buckets[bid].cx, cy = buckets[bid].cy, cz = buckets[bid].cz;
        for (int64_t dxi = -maxR; dxi <= maxR; ++dxi) {
          for (int64_t dyi = -maxR; dyi <= maxR; ++dyi) {
            for (int64_t dzi = -maxR; dzi <= maxR; ++dzi) {
              const int64_t qx = cx + dxi, qy = cy + dyi, qz = cz + dzi;
              size_t pos = (size_t)detail::hashVoxel(qx, qy, qz) & hmask;
              while (true) {
                const uint32_t slot = htab[pos];
                if (slot == 0u) break;
                const auto& bk = buckets[(size_t)(slot - 1u)];
                if (bk.cx == qx && bk.cy == qy && bk.cz == qz) {
                  const int nb = (int)(slot - 1u);
                  if (anyNuc) nbr2Ids.push_back(nb);
                  if (dxi >= -1 && dxi <= 1 && dyi >= -1 && dyi <= 1 && dzi >= -1 && dzi <= 1) nbr1Ids.push_back(nb);
                  break;
                }
                pos = (pos + 1) & hmask;
              }
            }
          }
        }
        nbr1Off[bid + 1] = (int)nbr1Ids.size();
        if (anyNuc) nbr2Off[bid + 1] = (int)nbr2Ids.size();
      }

      // Dynamic work-stealing over contiguous 16-row blocks into thread_local reusable SoA buffers
      // balances protein (15 A) vs nucleotide (30 A) rows while preserving exact lexicographic (a, b) reduction order.
      struct RowSpan { uint32_t a, count; };
      struct BlockOut {
        detail::PodBuf<double> e, u0, u1, u2;
        detail::PodBuf<uint32_t> mb;
        std::vector<RowSpan> rows;
        void clear() noexcept { e.clear(); u0.clear(); u1.clear(); u2.clear(); mb.clear(); rows.clear(); }
        size_t bytes() const noexcept { return e.bytes() + u0.bytes() + u1.bytes() + u2.bytes() + mb.bytes(); }
      };
      constexpr size_t BLK = 16;
      const size_t nBlk = (M + BLK - 1) / BLK;
      static thread_local std::vector<BlockOut> blockPool;
      if (blockPool.size() < nBlk) blockPool.resize(nBlk);
      auto& blocks = blockPool;

      const size_t hw = (size_t)std::max(1u, std::thread::hardware_concurrency());
      const int T = (int)std::min<size_t>((size_t)of3::LOSS_THREADS, std::min(hw, std::max<size_t>(nBlk, 1)));
      std::atomic<size_t> nextBlk{0};
      const bool wantDx = (dx != nullptr);

      const int simdMode = detail::diffSimdMode();

      of3::runLossParts(T, [&](int) {
        detail::PodBuf<uint32_t> hitB, tmpB;
        detail::PodBuf<double> hitDg, tmpDg;
        std::vector<uint64_t> hitMask(M <= 8192 ? (M + 63) / 64 : 0, 0ull);
        std::vector<double> hitDgDense(M <= 8192 ? M : 0);
        hitB.reserveExtra(1024);
        hitDg.reserveExtra(1024);
        const bool zivOk = detail::zivExpOk();
        const detail::DiffVox* const bkData = buckets.data();
        const double* const cTxP = cTx.data();
        const double* const cTyP = cTy.data();
        const double* const cTzP = cTz.data();
        const uint32_t* const cBP = cB.data();
        const double* const lx0P = lx0.data();
        const double* const lx1P = lx1.data();
        const double* const lx2P = lx2.data();
        while (true) {
          const size_t blk = nextBlk.fetch_add(1, std::memory_order_relaxed);
          if (blk >= nBlk) break;
          auto& out = blocks[blk];
          out.clear();
          const size_t a0 = blk * BLK, a1 = std::min(M, a0 + BLK);
          for (size_t a = a0; a < a1; ++a) {
            const int bidA = atomBid[a];
            if (bidA < 0) continue;
            const bool nuc = isNuc[a] != 0;
            const double cut = nuc ? 30.0 : 15.0;
            const double cut2 = cut * cut;
            const double axt0 = lxt0[a], axt1 = lxt1[a], axt2 = lxt2[a];
            const int* nbs = nuc ? nbr2Ids.data() : nbr1Ids.data();
            const int nb0 = nuc ? nbr2Off[(size_t)bidA] : nbr1Off[(size_t)bidA];
            const int nb1 = nuc ? nbr2Off[(size_t)bidA + 1] : nbr1Off[(size_t)bidA + 1];
            hitB.clear();
            hitDg.clear();
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__GNUC__) && !defined(__CUDACC__)
            if (simdMode == 4) {
              detail::scanDiffNbrsAvx512Fma(axt0, axt1, axt2, (uint32_t)a, cut, cut2,
                                            bkData, nbs, nb0, nb1, cTxP, cTyP, cTzP, cBP, hitB, hitDg);
            } else if (simdMode == 2) {
              detail::scanDiffNbrsAvx512NoFma(axt0, axt1, axt2, (uint32_t)a, cut, cut2,
                                              bkData, nbs, nb0, nb1, cTxP, cTyP, cTzP, cBP, hitB, hitDg);
            } else if (simdMode == 3) {
              detail::scanDiffNbrsAvx2Fma(axt0, axt1, axt2, (uint32_t)a, cut, cut2,
                                          bkData, nbs, nb0, nb1, cTxP, cTyP, cTzP, cBP, hitB, hitDg);
            } else if (simdMode == 1) {
              detail::scanDiffNbrsAvx2NoFma(axt0, axt1, axt2, (uint32_t)a, cut, cut2,
                                            bkData, nbs, nb0, nb1, cTxP, cTyP, cTzP, cBP, hitB, hitDg);
            } else
#endif
            {
              detail::scanDiffNbrsScalar(axt0, axt1, axt2, (uint32_t)a, cut, cut2,
                                         bkData, nbs, nb0, nb1, cTxP, cTyP, cTzP, cBP, hitB, hitDg);
            }
            const size_t nh = hitB.n;
            if (nh == 0) continue;
            if (nb1 - nb0 > 1) detail::sortDiffHits(hitB, hitDg, tmpB, tmpDg, hitMask, hitDgDense, M);
            const double ax0 = lx0[a], ax1 = lx1[a], ax2 = lx2[a];
            double* __restrict__ eP = out.e.reserveExtra(nh);
            uint32_t* __restrict__ mbP = wantDx ? out.mb.reserveExtra(nh) : nullptr;
            double* __restrict__ u0P = wantDx ? out.u0.reserveExtra(nh) : nullptr;
            double* __restrict__ u1P = wantDx ? out.u1.reserveExtra(nh) : nullptr;
            double* __restrict__ u2P = wantDx ? out.u2.reserveExtra(nh) : nullptr;
            uint32_t gCnt = 0;
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__GNUC__) && !defined(__CUDACC__)
            if (simdMode == 4) {
              gCnt = wantDx ? detail::evalDiffHitsAvx512Fma<true>(ax0, ax1, ax2, scale, zivOk, lx0P, lx1P, lx2P,
                                                                  hitB.p, hitDg.p, nh, eP, mbP, u0P, u1P, u2P)
                            : detail::evalDiffHitsAvx512Fma<false>(ax0, ax1, ax2, scale, zivOk, lx0P, lx1P, lx2P,
                                                                   hitB.p, hitDg.p, nh, eP, mbP, u0P, u1P, u2P);
            } else if (simdMode == 2) {
              gCnt = wantDx ? detail::evalDiffHitsAvx512NoFma<true>(ax0, ax1, ax2, scale, zivOk, lx0P, lx1P, lx2P,
                                                                    hitB.p, hitDg.p, nh, eP, mbP, u0P, u1P, u2P)
                            : detail::evalDiffHitsAvx512NoFma<false>(ax0, ax1, ax2, scale, zivOk, lx0P, lx1P, lx2P,
                                                                     hitB.p, hitDg.p, nh, eP, mbP, u0P, u1P, u2P);
            } else if (simdMode == 3) {
              gCnt = wantDx ? detail::evalDiffHitsAvx2Fma<true>(ax0, ax1, ax2, scale, zivOk, lx0P, lx1P, lx2P,
                                                                hitB.p, hitDg.p, nh, eP, mbP, u0P, u1P, u2P)
                            : detail::evalDiffHitsAvx2Fma<false>(ax0, ax1, ax2, scale, zivOk, lx0P, lx1P, lx2P,
                                                                 hitB.p, hitDg.p, nh, eP, mbP, u0P, u1P, u2P);
            } else if (simdMode == 1) {
              gCnt = wantDx ? detail::evalDiffHitsAvx2NoFma<true>(ax0, ax1, ax2, scale, zivOk, lx0P, lx1P, lx2P,
                                                                  hitB.p, hitDg.p, nh, eP, mbP, u0P, u1P, u2P)
                            : detail::evalDiffHitsAvx2NoFma<false>(ax0, ax1, ax2, scale, zivOk, lx0P, lx1P, lx2P,
                                                                   hitB.p, hitDg.p, nh, eP, mbP, u0P, u1P, u2P);
            } else
#endif
            {
              gCnt = wantDx ? detail::evalDiffHitsScalar<true>(ax0, ax1, ax2, scale, zivOk, lx0P, lx1P, lx2P,
                                                               hitB.p, hitDg.p, nh, eP, mbP, u0P, u1P, u2P)
                            : detail::evalDiffHitsScalar<false>(ax0, ax1, ax2, scale, zivOk, lx0P, lx1P, lx2P,
                                                                hitB.p, hitDg.p, nh, eP, mbP, u0P, u1P, u2P);
            }
            out.e.n += nh;
            if (wantDx && gCnt > 0) {
              out.mb.n += gCnt;
              out.u0.n += gCnt;
              out.u1.n += gCnt;
              out.u2.n += gCnt;
              out.rows.push_back({(uint32_t)a, gCnt});
            }
          }
        }
      });

      double num = 0, cnt = 0;
      for (size_t blk = 0; blk < nBlk; ++blk) {
        const auto& ev = blocks[blk].e;
        cnt += (double)ev.n;
        const double* __restrict__ ep = ev.p;
        for (size_t k = 0; k < ev.n; ++k) num += ep[k];
      }
      const double denLddt = cnt + 1e-5;
      D.lddt = 1 - num / denLddt;

      if (wantDx && cnt > 0) {
        // L1-resident SoA scatter fusing 4-wide pipelined `/ denLddt` with exact (a, b) accumulation order.
        std::vector<double> dx0(M, 0.0), dx1(M, 0.0), dx2(M, 0.0);
        for (size_t a = 0; a < M; ++a) {
          const size_t l3 = live[a] * 3;
          if (l3 + 2 < dx->size()) { dx0[a] = (*dx)[l3]; dx1[a] = (*dx)[l3 + 1]; dx2[a] = (*dx)[l3 + 2]; }
        }
        auto scatter = [&](int coord) {
          double* __restrict__ dxa = (coord == 0) ? dx0.data() : (coord == 1) ? dx1.data() : dx2.data();
          for (size_t blk = 0; blk < nBlk; ++blk) {
            const auto& out = blocks[blk];
            const uint32_t* __restrict__ mb = out.mb.p;
            const double* __restrict__ up = (coord == 0) ? out.u0.p : (coord == 1) ? out.u1.p : out.u2.p;
            size_t pos = 0;
            for (const auto& rs : out.rows) {
              const uint32_t a = rs.a;
              const size_t end = pos + rs.count;
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__GNUC__) && !defined(__CUDACC__)
              if (simdMode == 4 || simdMode == 2) {
                detail::scatterDiffRowAvx512(up, mb, pos, end, denLddt, dxa, a);
                pos = end;
              } else if (simdMode == 3 || simdMode == 1) {
                detail::scatterDiffRowAvx2(up, mb, pos, end, denLddt, dxa, a);
                pos = end;
              } else
#endif
              {
                double dla = dxa[a];
                for (; pos + 4 <= end; pos += 4) {
                  const double g0 = up[pos + 0] / denLddt;
                  const double g1 = up[pos + 1] / denLddt;
                  const double g2 = up[pos + 2] / denLddt;
                  const double g3 = up[pos + 3] / denLddt;
                  const uint32_t m0 = mb[pos + 0], m1 = mb[pos + 1], m2 = mb[pos + 2], m3 = mb[pos + 3];
                  dla += g0; dxa[m0] -= g0;
                  dla += g1; dxa[m1] -= g1;
                  dla += g2; dxa[m2] -= g2;
                  dla += g3; dxa[m3] -= g3;
                }
                for (; pos < end; ++pos) {
                  const double g = up[pos] / denLddt;
                  dla += g;
                  dxa[mb[pos]] -= g;
                }
                dxa[a] = dla;
              }
            }
          }
        };
        // The coordinates are independent. Keep the preceding pass's host limit
        // and do not start two more threads for a one-block input.
        const int workers = std::min(3, T);
        of3::runLossParts(workers, [&](int w) {
          for (int coord = w; coord < 3; coord += workers) scatter(coord);
        });
        for (size_t a = 0; a < M; ++a) {
          const size_t l3 = live[a] * 3;
          if (l3 + 2 < dx->size()) { (*dx)[l3] = dx0[a]; (*dx)[l3 + 1] = dx1[a]; (*dx)[l3 + 2] = dx2[a]; }
        }
      }

      // Cap retained thread_local scratch at 512 MiB so one-off huge inputs do not pin unbounded host RAM.
      size_t totCap = 0;
      for (const auto& b : blocks) totCap += b.bytes();
      if (totCap > ((size_t)512 << 20)) blocks.clear();
    }
  }
  D.total = W.mse * lw * D.mse + D.lddt;
  return D;
}
#endif

// ---------------------------------------------------------------- distogram (distogram_loss, one conformer)
inline int clampBin(double v, int K) {
  if (K <= 0) return -1;
  if (!(v >= 0.0)) return 0;
  const double f = std::floor(v);
  return f >= K - 1 ? K - 1 : (int)f;
}
inline int edgeBin(double v, double lo, double hi, int K) {      // (v > linspace(lo, hi, K - 1)).sum()
  if (K <= 1 || std::isnan(v)) return 0;
  if (K == 2) return v > lo ? 1 : 0;
  int b = 0; for (int k = 0; k < K - 1; ++k) b += v > lo + (hi - lo) * k / (K - 2);
  return b;
}

namespace detail {
template <class R> static inline double distogramLossImpl(const Layout& B, const std::vector<double>& xt, const std::vector<double>& gm,
                                                          const R* logits, int K, double scale, double* g) {
  const int n = B.n;
  if (n <= 0 || K <= 0) return 0.0;
  const size_t xtAtoms = xt.size() / 3;
  std::vector<char> ok((size_t)n, 0);
  std::vector<int> okIdx;
  okIdx.reserve((size_t)n);
  std::vector<double> rx, ry, rz;
  rx.reserve((size_t)n);
  ry.reserve((size_t)n);
  rz.reserve((size_t)n);
  for (int t = 0; t < n; ++t) {
    if ((size_t)t >= B.rep.size()) break;
    const int r = B.rep[(size_t)t];
    if (r >= 0 && (size_t)r < gm.size() && gm[(size_t)r] > 0 && (size_t)r < xtAtoms) {
      const size_t r3 = (size_t)r * 3;
      const double tx = xt[r3], ty = xt[r3 + 1], tz = xt[r3 + 2];
      if (!std::isfinite(tx) || !std::isfinite(ty) || !std::isfinite(tz)) continue;
      ok[(size_t)t] = 1;
      okIdx.push_back(t);
      rx.push_back(tx); ry.push_back(ty); rz.push_back(tz);
    }
  }
  const size_t nOk = okIdx.size();
  const double m = (double)nOk;
  const double cnt = m > 1.0 ? m * (m - 1.0) : 0.0;
  const double den = 1e-5 + cnt;
  const double sc = scale / den;
  const detail::EdgeBinTable binTab(2.0, 22.0, K);

  // Preserve exact rowsInParallel(n, ...) row partition so floating-point row-sum reduction is 0-ULP identical.
  const double sum = rowsInParallel((size_t)std::max(0, n), [&](size_t i0, size_t i1) {
    double part = 0;
    const int* __restrict__ ojp = okIdx.data();
    const double* __restrict__ px = rx.data();
    const double* __restrict__ py = ry.data();
    const double* __restrict__ pz = rz.data();
    for (int i = (int)i0; i < (int)i1; ++i) {
      if (!ok[(size_t)i]) continue;
      const size_t ri3 = (size_t)B.rep[i] * 3;
      const double ix = xt[ri3], iy = xt[ri3 + 1], iz = xt[ri3 + 2];
      const size_t rowOff = (size_t)i * (size_t)n;
      for (size_t jj = 0; jj < nOk; ++jj) {
        const int j = ojp[jj];
        if (i == j) continue;
        const double d0 = ix - px[jj], d1 = iy - py[jj], d2 = iz - pz[jj];
        double sq = 0;
        sq += d0 * d0;
        sq += d1 * d1;
        sq += d2 * d2;
        const size_t ij = rowOff + (size_t)j;
        part += detail::crossEntropyFastImpl(logits + ij * K, K, binTab(detail::sqrtNonNeg(sq)),
                                             sc, g ? g + ij * K : nullptr);
      }
    }
    return part;
  });
  return sum / den;
}
#if defined(LF_GRAD_B2_DIFF_HOST) && LF_GRAD_B2_DIFF_HOST
double distogramLossHost(const Layout& B, const std::vector<double>& xt, const std::vector<double>& gm,
                         const float* logits, int K, double scale, double* g);
double distogramLossHost(const Layout& B, const std::vector<double>& xt, const std::vector<double>& gm,
                         const double* logits, int K, double scale, double* g);
#endif
}  // namespace detail

template <class R> inline double distogramLoss(const Layout& B, const std::vector<double>& xt, const std::vector<double>& gm,
                                                const R* logits, int K, double scale, double* g) {
#if defined(LF_GRAD_B2_DIFF_HOST) && LF_GRAD_B2_DIFF_HOST
  if constexpr (std::is_same_v<R, float> || std::is_same_v<R, double>) {
    return detail::distogramLossHost(B, xt, gm, logits, K, scale, g);
  } else {
    return detail::distogramLossImpl(B, xt, gm, logits, K, scale, g);
  }
#else
  return detail::distogramLossImpl(B, xt, gm, logits, K, scale, g);
#endif
}

// ---------------------------------------------------------------- confidence (confidence_loss, token level)
// pLDDT: logits at [n * stride] (the token's at t * stride, K bins)
namespace detail {
template <class R> static inline double plddtLossImpl(const Layout& B, const std::vector<double>& x, const std::vector<double>& xt,
                                                      const std::vector<double>& gm, const R* logits, int K, size_t stride,
                                                      double scale, double* g) {
  const int n = B.n;
  if (!B.L || n <= 0 || K <= 0) return 0.0;
  const of3::Layout& L = *B.L;
  const size_t atomLim = std::min({gm.size(), x.size() / 3, xt.size() / 3});
  std::vector<std::pair<int, bool>> rset;
  rset.reserve((size_t)n);
  bool anyNuc = false;
  bool gridSafe = true;
  for (int t = 0; t < n; ++t) {
    if ((size_t)t < B.polymer.size() && (size_t)t < B.center.size() && B.polymer[(size_t)t] &&
        B.center[(size_t)t] >= 0 && (size_t)B.center[(size_t)t] < atomLim && gm[(size_t)B.center[(size_t)t]] > 0) {
      const int m = B.center[(size_t)t];
      const bool nuc = L.nucleotide(t);
      if (nuc) anyNuc = true;
      rset.push_back({m, nuc});
      const double tx = xt[(size_t)m * 3], ty = xt[(size_t)m * 3 + 1], tz = xt[(size_t)m * 3 + 2];
      if (std::isfinite(tx) && std::isfinite(ty) && std::isfinite(tz)) {
        if (!(std::fabs(tx) < 1e13 && std::fabs(ty) < 1e13 && std::fabs(tz) < 1e13)) gridSafe = false;
      }
    }
  }

  std::vector<int> bin((size_t)n, -1);
  if (!rset.empty()) {
    for (int t = 0; t < n && gridSafe; ++t) {
      if ((size_t)t >= B.rep.size()) break;
      const int l = B.rep[(size_t)t];
      if (l >= 0 && (size_t)l < atomLim && gm[(size_t)l] > 0) {
        const double tx = xt[(size_t)l * 3], ty = xt[(size_t)l * 3 + 1], tz = xt[(size_t)l * 3 + 2];
        if (std::isfinite(tx) && std::isfinite(ty) && std::isfinite(tz)) {
          if (!(std::fabs(tx) < 1e13 && std::fabs(ty) < 1e13 && std::fabs(tz) < 1e13)) gridSafe = false;
        }
      }
    }

    if (!gridSafe || rset.size() < 48) {
      of3::parallelLossRows((size_t)n, [&](size_t t0, size_t t1) {
        for (int t = (int)t0; t < (int)t1; ++t) {
          if ((size_t)t >= B.rep.size()) continue;
          const int l = B.rep[(size_t)t];
          if (l < 0 || (size_t)l >= atomLim || !(gm[(size_t)l] > 0)) continue;
          int q4 = 0, cntI = 0;
          for (auto [m, nuc] : rset) {
            if (m == l) continue;
            const double dg = dist(xt, (size_t)l, (size_t)m);
            if (!(dg < (nuc ? 30.0 : 15.0))) continue;
            const double d = std::fabs(dg - dist(x, (size_t)l, (size_t)m));
            q4 += (d < 0.5) + (d < 1.0) + (d < 2.0) + (d < 4.0);
            ++cntI;
          }
          if (cntI == 0) continue;
          const double s = 0.25 * (double)q4, c = (double)cntI;
          // (in float32, as lddt_dist computes it: an lDDT on a bin edge - a quarter-sum over a small count often is -
          // lands in the bin below where float64 would put it)
          const float norm = 1.0f / (1e-10f + (float)c), lddt = norm * (1e-10f + (float)s);
          bin[(size_t)t] = clampBin((double)(lddt * (float)K), K);
        }
      });
    } else {
      // Separate 15.0625 A CSR grid for 15 A polymer R-set atoms + 30.0625 A CSR grid for 30 A nucleotide R-set atoms,
      // both stored in SoA layout with runtime-dispatched AVX-512/AVX2 conservative distance pre-filtering.
      constexpr double invCell = 16.0 / 241.0;
      constexpr double invNucCell = 16.0 / 481.0;
      struct Vox { int64_t cx, cy, cz; int start, count; };
      struct SoaRSet {
        std::vector<double> tx, ty, tz, px, py, pz;
        std::vector<int> m;
        void resize(size_t k) {
          tx.resize(k); ty.resize(k); tz.resize(k);
          px.resize(k); py.resize(k); pz.resize(k);
          m.resize(k);
        }
        bool empty() const noexcept { return m.empty(); }
      };
      const size_t NR = rset.size();
      size_t hcap = 64;
      while (hcap < NR * 2u + 16u) hcap <<= 1;
      const size_t hmask = hcap - 1;
      std::vector<uint32_t> htab(hcap, 0u);
      std::vector<Vox> buckets;
      buckets.reserve(NR / 2 + 16);
      std::vector<int> rBid(NR, -1);
      std::vector<int> nucIndices;
      if (anyNuc) nucIndices.reserve(NR);

      for (size_t r = 0; r < NR; ++r) {
        const int m = rset[r].first;
        const size_t m3 = (size_t)m * 3;
        const double tx = xt[m3], ty = xt[m3 + 1], tz = xt[m3 + 2];
        if (!std::isfinite(tx) || !std::isfinite(ty) || !std::isfinite(tz)) continue;
        if (rset[r].second) {
          nucIndices.push_back((int)r);
          continue;
        }
        const int64_t cx = (int64_t)std::floor(tx * invCell);
        const int64_t cy = (int64_t)std::floor(ty * invCell);
        const int64_t cz = (int64_t)std::floor(tz * invCell);
        size_t pos = (size_t)detail::hashVoxel(cx, cy, cz) & hmask;
        while (true) {
          const uint32_t slot = htab[pos];
          if (slot == 0u) {
            const int bid = (int)buckets.size();
            htab[pos] = (uint32_t)(bid + 1);
            buckets.push_back({cx, cy, cz, 0, 1});
            rBid[r] = bid;
            break;
          }
          auto& bk = buckets[(size_t)(slot - 1u)];
          if (bk.cx == cx && bk.cy == cy && bk.cz == cz) {
            ++bk.count;
            rBid[r] = (int)(slot - 1u);
            break;
          }
          pos = (pos + 1) & hmask;
        }
      }
      int totalFin = 0;
      for (auto& bk : buckets) { bk.start = totalFin; totalFin += bk.count; bk.count = 0; }
      SoaRSet cellR;
      cellR.resize((size_t)totalFin);
      for (size_t r = 0; r < NR; ++r) {
        if (rBid[r] >= 0) {
          const int m = rset[r].first;
          const size_t m3 = (size_t)m * 3;
          auto& bk = buckets[(size_t)rBid[r]];
          const size_t dst = (size_t)(bk.start + bk.count++);
          cellR.tx[dst] = xt[m3]; cellR.ty[dst] = xt[m3 + 1]; cellR.tz[dst] = xt[m3 + 2];
          cellR.px[dst] = x[m3];  cellR.py[dst] = x[m3 + 1];  cellR.pz[dst] = x[m3 + 2];
          cellR.m[dst] = m;
        }
      }

      const size_t NN = nucIndices.size();
      double nucMinX = 1e300, nucMinY = 1e300, nucMinZ = 1e300;
      double nucMaxX = -1e300, nucMaxY = -1e300, nucMaxZ = -1e300;
      for (size_t i = 0; i < NN; ++i) {
        const size_t m3 = (size_t)rset[(size_t)nucIndices[i]].first * 3;
        const double x0 = xt[m3], y0 = xt[m3 + 1], z0 = xt[m3 + 2];
        nucMinX = std::min(nucMinX, x0);
        nucMaxX = std::max(nucMaxX, x0);
        nucMinY = std::min(nucMinY, y0);
        nucMaxY = std::max(nucMaxY, y0);
        nucMinZ = std::min(nucMinZ, z0);
        nucMaxZ = std::max(nucMaxZ, z0);
      }
      // Build the 30.0625 A voxel grid only when the nucleotide R-set spans > 3 voxels along at least one axis
      // (so +-1 voxel lookup actually prunes distant nucleotides rather than visiting the entire set).
      const bool useNucGrid = NN >= 256 &&
          ((nucMaxX - nucMinX) > 95.0 || (nucMaxY - nucMinY) > 95.0 || (nucMaxZ - nucMinZ) > 95.0);
      size_t nucHmask = 0;
      std::vector<uint32_t> nucHtab;
      std::vector<Vox> nucBuckets;
      SoaRSet nucR;
      if (useNucGrid) {
        size_t nucHcap = 64;
        while (nucHcap < NN * 2u + 16u) nucHcap <<= 1;
        nucHmask = nucHcap - 1;
        nucHtab.assign(nucHcap, 0u);
        nucBuckets.reserve(NN / 2 + 16);
        std::vector<int> nucBid(NN, -1);
        for (size_t i = 0; i < NN; ++i) {
          const int m = rset[(size_t)nucIndices[i]].first;
          const size_t m3 = (size_t)m * 3;
          const int64_t cx = (int64_t)std::floor(xt[m3] * invNucCell);
          const int64_t cy = (int64_t)std::floor(xt[m3 + 1] * invNucCell);
          const int64_t cz = (int64_t)std::floor(xt[m3 + 2] * invNucCell);
          size_t pos = (size_t)detail::hashVoxel(cx, cy, cz) & nucHmask;
          while (true) {
            const uint32_t slot = nucHtab[pos];
            if (slot == 0u) {
              const int bid = (int)nucBuckets.size();
              nucHtab[pos] = (uint32_t)(bid + 1);
              nucBuckets.push_back({cx, cy, cz, 0, 1});
              nucBid[i] = bid;
              break;
            }
            auto& bk = nucBuckets[(size_t)(slot - 1u)];
            if (bk.cx == cx && bk.cy == cy && bk.cz == cz) {
              ++bk.count;
              nucBid[i] = (int)(slot - 1u);
              break;
            }
            pos = (pos + 1) & nucHmask;
          }
        }
        int totalNuc = 0;
        for (auto& bk : nucBuckets) { bk.start = totalNuc; totalNuc += bk.count; bk.count = 0; }
        nucR.resize((size_t)totalNuc);
        for (size_t i = 0; i < NN; ++i) {
          const int m = rset[(size_t)nucIndices[i]].first;
          const size_t m3 = (size_t)m * 3;
          auto& bk = nucBuckets[(size_t)nucBid[i]];
          const size_t dst = (size_t)(bk.start + bk.count++);
          nucR.tx[dst] = xt[m3]; nucR.ty[dst] = xt[m3 + 1]; nucR.tz[dst] = xt[m3 + 2];
          nucR.px[dst] = x[m3];  nucR.py[dst] = x[m3 + 1];  nucR.pz[dst] = x[m3 + 2];
          nucR.m[dst] = m;
        }
      } else if (NN > 0) {
        nucR.resize(NN);
        for (size_t i = 0; i < NN; ++i) {
          const int m = rset[(size_t)nucIndices[i]].first;
          const size_t m3 = (size_t)m * 3;
          nucR.tx[i] = xt[m3]; nucR.ty[i] = xt[m3 + 1]; nucR.tz[i] = xt[m3 + 2];
          nucR.px[i] = x[m3];  nucR.py[i] = x[m3 + 1];  nucR.pz[i] = x[m3 + 2];
          nucR.m[i] = m;
        }
      }

#if (defined(__x86_64__) || defined(_M_X64)) && defined(__GNUC__) && !defined(__CUDACC__) && !B2_LOSS_HOST_DECL_ONLY
      const bool useAvx512 = detail::cpuHasAvx512();
      const bool useAvx2 = !useAvx512 && detail::cpuHasAvx2Fma();
#endif
      auto scanSoaRange = [&](const SoaRSet& sr, int start, int cntB,
                              double tx, double ty, double tz, double px, double py, double pz,
                              int l, double cut, double cut2, int& q4, int& cntI) noexcept {
        const double* btx = sr.tx.data() + start;
        const double* bty = sr.ty.data() + start;
        const double* btz = sr.tz.data() + start;
        const double* bpx = sr.px.data() + start;
        const double* bpy = sr.py.data() + start;
        const double* bpz = sr.pz.data() + start;
        const int* bm = sr.m.data() + start;
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__GNUC__) && !defined(__CUDACC__) && !B2_LOSS_HOST_DECL_ONLY
        if (useAvx512 && cntB >= 4) {
          detail::filterPlddtBucketAvx512(tx, ty, tz, px, py, pz, l, cut, cut2,
                                          btx, bty, btz, bpx, bpy, bpz, bm, cntB, q4, cntI);
          return;
        }
        if (useAvx2 && cntB >= 4) {
          detail::filterPlddtBucketAvx2(tx, ty, tz, px, py, pz, l, cut, cut2,
                                        btx, bty, btz, bpx, bpy, bpz, bm, cntB, q4, cntI);
          return;
        }
#endif
        for (int p = 0; p < cntB; ++p) {
          if (bm[p] == l) continue;
          const double g0 = tx - btx[p], g1 = ty - bty[p], g2 = tz - btz[p];
          double sq = 0;
          sq += g0 * g0; sq += g1 * g1; sq += g2 * g2;
          if (!(sq <= cut2)) continue;
          const double dg = detail::sqrtNonNeg(sq);
          if (!(dg < cut)) continue;
          const double p0 = px - bpx[p], p1 = py - bpy[p], p2 = pz - bpz[p];
          double psq = 0;
          psq += p0 * p0; psq += p1 * p1; psq += p2 * p2;
          const double d = std::fabs(dg - detail::sqrtNonNeg(psq));
          q4 += (d < 0.5) + (d < 1.0) + (d < 2.0) + (d < 4.0);
          ++cntI;
        }
      };

      of3::parallelLossRows((size_t)n, [&](size_t t0, size_t t1) {
        for (int t = (int)t0; t < (int)t1; ++t) {
          if ((size_t)t >= B.rep.size()) continue;
          const int l = B.rep[(size_t)t];
          if (l < 0 || (size_t)l >= atomLim || !(gm[(size_t)l] > 0)) continue;
          const size_t l3 = (size_t)l * 3;
          const double tx = xt[l3], ty = xt[l3 + 1], tz = xt[l3 + 2];
          if (!std::isfinite(tx) || !std::isfinite(ty) || !std::isfinite(tz)) continue;
          const double px = x[l3], py = x[l3 + 1], pz = x[l3 + 2];
          int q4 = 0, cntI = 0;
          if (!cellR.empty()) {
            const int64_t cx = (int64_t)std::floor(tx * invCell);
            const int64_t cy = (int64_t)std::floor(ty * invCell);
            const int64_t cz = (int64_t)std::floor(tz * invCell);
            for (int64_t dxi = -1; dxi <= 1; ++dxi) {
              for (int64_t dyi = -1; dyi <= 1; ++dyi) {
                for (int64_t dzi = -1; dzi <= 1; ++dzi) {
                  const int64_t qx = cx + dxi, qy = cy + dyi, qz = cz + dzi;
                  size_t pos = (size_t)detail::hashVoxel(qx, qy, qz) & hmask;
                  while (true) {
                    const uint32_t slot = htab[pos];
                    if (slot == 0u) break;
                    const auto& bk = buckets[(size_t)(slot - 1u)];
                    if (bk.cx == qx && bk.cy == qy && bk.cz == qz) {
                      scanSoaRange(cellR, bk.start, bk.count, tx, ty, tz, px, py, pz, l, 15.0, 225.0, q4, cntI);
                      break;
                    }
                    pos = (pos + 1) & hmask;
                  }
                }
              }
            }
          }
          if (useNucGrid) {
            const int64_t ncx = (int64_t)std::floor(tx * invNucCell);
            const int64_t ncy = (int64_t)std::floor(ty * invNucCell);
            const int64_t ncz = (int64_t)std::floor(tz * invNucCell);
            for (int64_t dxi = -1; dxi <= 1; ++dxi) {
              for (int64_t dyi = -1; dyi <= 1; ++dyi) {
                for (int64_t dzi = -1; dzi <= 1; ++dzi) {
                  const int64_t qx = ncx + dxi, qy = ncy + dyi, qz = ncz + dzi;
                  size_t pos = (size_t)detail::hashVoxel(qx, qy, qz) & nucHmask;
                  while (true) {
                    const uint32_t slot = nucHtab[pos];
                    if (slot == 0u) break;
                    const auto& bk = nucBuckets[(size_t)(slot - 1u)];
                    if (bk.cx == qx && bk.cy == qy && bk.cz == qz) {
                      scanSoaRange(nucR, bk.start, bk.count, tx, ty, tz, px, py, pz, l, 30.0, 900.0, q4, cntI);
                      break;
                    }
                    pos = (pos + 1) & nucHmask;
                  }
                }
              }
            }
          } else if (!nucR.empty()) {
            scanSoaRange(nucR, 0, (int)nucR.m.size(), tx, ty, tz, px, py, pz, l, 30.0, 900.0, q4, cntI);
          }
          if (cntI == 0) continue;
          const double s = 0.25 * (double)q4, c = (double)cntI;
          const float norm = 1.0f / (1e-10f + (float)c), lddt = norm * (1e-10f + (float)s);
          bin[(size_t)t] = clampBin((double)(lddt * (float)K), K);
        }
      });
    }
  }

  double cnt = 0;
  for (int t = 0; t < n; ++t) if (bin[(size_t)t] >= 0) cnt += 1;
  const double den = 1e-7 + cnt;
  const double sc = scale / den;
  double sum = 0;
  for (int t = 0; t < n; ++t) {
    if (bin[(size_t)t] >= 0) {
      sum += detail::crossEntropyFastImpl(logits + (size_t)t * stride, K, bin[(size_t)t], sc,
                                          g ? g + (size_t)t * stride : nullptr);
    }
  }
  return sum / den;
}
#if defined(LF_GRAD_B2_DIFF_HOST) && LF_GRAD_B2_DIFF_HOST
double plddtLossHost(const Layout& B, const std::vector<double>& x, const std::vector<double>& xt,
                     const std::vector<double>& gm, const float* logits, int K, size_t stride,
                     double scale, double* g);
double plddtLossHost(const Layout& B, const std::vector<double>& x, const std::vector<double>& xt,
                     const std::vector<double>& gm, const double* logits, int K, size_t stride,
                     double scale, double* g);
#endif
}  // namespace detail

template <class R> inline double plddtLoss(const Layout& B, const std::vector<double>& x, const std::vector<double>& xt,
                                            const std::vector<double>& gm, const R* logits, int K, size_t stride,
                                            double scale, double* g) {
#if defined(LF_GRAD_B2_DIFF_HOST) && LF_GRAD_B2_DIFF_HOST
  if constexpr (std::is_same_v<R, float> || std::is_same_v<R, double>) {
    return detail::plddtLossHost(B, x, xt, gm, logits, K, stride, scale, g);
  } else {
    return detail::plddtLossImpl(B, x, xt, gm, logits, K, stride, scale, g);
  }
#else
  return detail::plddtLossImpl(B, x, xt, gm, logits, K, stride, scale, g);
#endif
}

inline int errBin(double e, int K) {
  if (K <= 1) return 0;
  if (!(e >= 0)) return K - 1;
  const double scaled = e * K / 32.0;
  if (!std::isfinite(scaled) || scaled >= K - 1) return K - 1;
  return std::max(0, (int)std::floor(scaled));
}

// PDE: logits [n * n * K]
namespace detail {
template <class R> static inline double pdeLossImpl(const Layout& B, const std::vector<double>& x, const std::vector<double>& xt,
                                                    const std::vector<double>& gm, const R* logits, int K, double scale, double* g) {
  const int n = B.n;
  if (n <= 0 || K <= 0) return 0.0;
  const size_t atomLim = std::min({gm.size(), x.size() / 3, xt.size() / 3});
  std::vector<char> ok((size_t)n, 0);
  std::vector<int> okIdx;
  okIdx.reserve((size_t)n);
  std::vector<double> tx, ty, tz, px, py, pz;
  tx.reserve((size_t)n); ty.reserve((size_t)n); tz.reserve((size_t)n);
  px.reserve((size_t)n); py.reserve((size_t)n); pz.reserve((size_t)n);
  for (int t = 0; t < n; ++t) {
    if ((size_t)t >= B.rep.size()) break;
    const int r = B.rep[(size_t)t];
    if (r >= 0 && (size_t)r < atomLim && gm[(size_t)r] > 0) {
      ok[(size_t)t] = 1;
      okIdx.push_back(t);
      const size_t r3 = (size_t)r * 3;
      tx.push_back(xt[r3]); ty.push_back(xt[r3 + 1]); tz.push_back(xt[r3 + 2]);
      px.push_back(x[r3]);  py.push_back(x[r3 + 1]);  pz.push_back(x[r3 + 2]);
    }
  }
  const size_t nOk = okIdx.size();
  const double cnt = (double)nOk * (double)nOk;
  const double den = 1e-7 + cnt;
  const double sc = scale / den;
  const double sum = rowsInParallel((size_t)std::max(0, n), [&](size_t i0, size_t i1) {
    double part = 0;
    const int* __restrict__ ojp = okIdx.data();
    const double *txp = tx.data(), *typ = ty.data(), *tzp = tz.data();
    const double *pxp = px.data(), *pyp = py.data(), *pzp = pz.data();
    for (int i = (int)i0; i < (int)i1; ++i) {
      if (!ok[(size_t)i]) continue;
      const size_t ri3 = (size_t)B.rep[i] * 3;
      const double itx = xt[ri3], ity = xt[ri3 + 1], itz = xt[ri3 + 2];
      const double ipx = x[ri3],  ipy = x[ri3 + 1],  ipz = x[ri3 + 2];
      const size_t rowOff = (size_t)i * (size_t)n;
      for (size_t jj = 0; jj < nOk; ++jj) {
        const double g0 = itx - txp[jj], g1 = ity - typ[jj], g2 = itz - tzp[jj];
        double gsq = 0; gsq += g0 * g0; gsq += g1 * g1; gsq += g2 * g2;
        const double p0 = ipx - pxp[jj], p1 = ipy - pyp[jj], p2 = ipz - pzp[jj];
        double psq = 0; psq += p0 * p0; psq += p1 * p1; psq += p2 * p2;
        const double e = std::fabs(detail::sqrtNonNeg(gsq) - detail::sqrtNonNeg(psq));
        const size_t ij = rowOff + (size_t)ojp[jj];
        part += detail::crossEntropyFastImpl(logits + ij * K, K, errBin(e, K), sc, g ? g + ij * K : nullptr);
      }
    }
    return part;
  });
  return sum / den;
}
#if defined(LF_GRAD_B2_DIFF_HOST) && LF_GRAD_B2_DIFF_HOST
double pdeLossHost(const Layout& B, const std::vector<double>& x, const std::vector<double>& xt,
                   const std::vector<double>& gm, const float* logits, int K, double scale, double* g);
double pdeLossHost(const Layout& B, const std::vector<double>& x, const std::vector<double>& xt,
                   const std::vector<double>& gm, const double* logits, int K, double scale, double* g);
#endif
}  // namespace detail

template <class R> inline double pdeLoss(const Layout& B, const std::vector<double>& x, const std::vector<double>& xt,
                                          const std::vector<double>& gm, const R* logits, int K, double scale, double* g) {
#if defined(LF_GRAD_B2_DIFF_HOST) && LF_GRAD_B2_DIFF_HOST
  if constexpr (std::is_same_v<R, float> || std::is_same_v<R, double>) {
    return detail::pdeLossHost(B, x, xt, gm, logits, K, scale, g);
  } else {
    return detail::pdeLossImpl(B, x, xt, gm, logits, K, scale, g);
  }
#else
  return detail::pdeLossImpl(B, x, xt, gm, logits, K, scale, g);
#endif
}

// compute_collinear_mask: the arms b - a and b - c
inline bool notCollinear(const std::vector<double>& x, const std::array<int, 3>& f) {
  const size_t xAtoms = x.size() / 3;
  if (f[0] < 0 || f[1] < 0 || f[2] < 0 ||
      (size_t)f[0] >= xAtoms || (size_t)f[1] >= xAtoms || (size_t)f[2] >= xAtoms) return false;
  double v1[3], v2[3], n1 = 0, n2 = 0;
  for (int p = 0; p < 3; ++p) { v1[p] = x[(size_t)f[1] * 3 + (size_t)p] - x[(size_t)f[0] * 3 + (size_t)p]; v2[p] = x[(size_t)f[1] * 3 + (size_t)p] - x[(size_t)f[2] * 3 + (size_t)p]; n1 += v1[p] * v1[p]; n2 += v2[p] * v2[p]; }
  n1 = std::sqrt(n1); n2 = std::sqrt(n2);
  double c = 0; for (int p = 0; p < 3; ++p) c += v1[p] / (n1 + 1e-6) * v2[p] / (n2 + 1e-6);
  return std::fabs(c) < 0.9063 && n1 > 1e-2 && n2 > 1e-2;
}
// a structure's frames (compute_frame_pred): the polymer frames as found, each ligand atom's from its chain - its
// nearest atom, itself, the next, the distances +inf where either atom is unresolved in the truth (`gm`), ties in order.
// 🔴 AN UNRESOLVED LIGAND ATOM HAS NO FRAME HERE AND IS ITS OWN CENTRE. In Boltz-2 its row is all +inf, so its
// "nearest" atoms - and its centre b, which other tokens' PAE is measured to - are whatever order an argsort of equal
// values returns (numpy's in the featuriser, torch's in the loss), and can be three resolved atoms elsewhere in the
// chain: a frame for an atom that is not there. Its own unresolved atom as b masks it out as a point too, which is
// what every other unresolved token gets.

inline void frames(const Layout& B, const std::vector<double>& x, const std::vector<double>& gm,
                   std::vector<std::array<int, 3>>& f, std::vector<char>& collinearOk) {
  const int n = B.n;
  f = B.frame;
  if (n <= 0) { collinearOk.clear(); return; }
  if ((int)f.size() < n) f.resize((size_t)n, {-1, -1, -1});
  const size_t xAtoms = x.size() / 3;
  auto inBounds = [&](int a) {
    return a >= 0 && (size_t)a < gm.size() && (size_t)a < xAtoms;
  };
  auto finiteXYZ = [&](int a) {
    return inBounds(a) && std::isfinite(x[(size_t)a * 3]) && std::isfinite(x[(size_t)a * 3 + 1]) && std::isfinite(x[(size_t)a * 3 + 2]);
  };
  if (B.dense > 0) {
    for (const auto& atoms : B.chains) {
      const size_t k = atoms.size();
      if (k < 3) continue;
      for (size_t r = 0; r < k; ++r) {
        const int ar = atoms[r];
        if (ar < 0) continue;
        const int tk = ar / B.dense;
        if (tk < 0 || tk >= n) continue;
        if (!inBounds(ar) || !(gm[(size_t)ar] > 0) || !finiteXYZ(ar)) {
          f[(size_t)tk] = {ar, ar, ar};
          continue;
        }
        // O(k) top-2 distinct-neighbour selection with index tie-break matching std::stable_sort on (ds, s).
        std::pair<double, int> top0{INFINITY, INT32_MAX}, top1 = top0;
        for (size_t s = 0; s < k; ++s) {
          if (s == r) continue;
          double ds = INFINITY;
          if (inBounds(atoms[s]) && gm[(size_t)atoms[s]] > 0 && finiteXYZ(atoms[s])) {
            const double v = dist(x, (size_t)ar, (size_t)atoms[s]);
            if (std::isfinite(v)) ds = v;
          }
          const std::pair<double, int> cur{ds, (int)s};
          if (cur < top0) { top1 = top0; top0 = cur; }
          else if (cur < top1) { top1 = cur; }
        }
        f[(size_t)tk] = {atoms[(size_t)top0.second], ar, atoms[(size_t)top1.second]};
      }
    }
  }
  collinearOk.assign((size_t)n, 0);
  for (int t = 0; t < n; ++t) collinearOk[(size_t)t] = notCollinear(x, f[(size_t)t]);
}

// express_coordinate_in_frame: b_j - b_i in frame i's basis
inline void inFrame(const std::vector<double>& x, const std::array<int, 3>& fi, int bj, double out[3]) {
  const size_t xAtoms = x.size() / 3;
  if (fi[0] < 0 || fi[1] < 0 || fi[2] < 0 || bj < 0 ||
      (size_t)fi[0] >= xAtoms || (size_t)fi[1] >= xAtoms || (size_t)fi[2] >= xAtoms || (size_t)bj >= xAtoms) {
    out[0] = out[1] = out[2] = 0; return;
  }
  const auto basis = detail::B2FrameBasis::make(x, fi);
  basis.apply(x, bj, out);
}

// PAE: logits [n * n * K], i the frame token
namespace detail {
template <class R> static inline double paeLossImpl(const Layout& B, const std::vector<double>& x, const std::vector<double>& xt,
                                                    const std::vector<double>& gm, const R* logits, int K, double scale, double* g) {
  const int n = B.n;
  if (!B.L || n <= 0 || K <= 0) return 0.0;
  std::vector<std::array<int, 3>> fp, fg; std::vector<char> cp, cg;
  frames(B, x, gm, fp, cp); frames(B, xt, gm, fg, cg);
  const size_t xtAtoms = xt.size() / 3, xAtoms = x.size() / 3;
  auto gmOk = [&](int a) { return a >= 0 && (size_t)a < gm.size() && gm[(size_t)a] > 0; };
  auto validG = [&](int a) { return a >= 0 && (size_t)a < xtAtoms; };
  auto validP = [&](int a) { return a >= 0 && (size_t)a < xAtoms; };
  std::vector<char> rowOk((size_t)n, 0);
  std::vector<int> tjIdx;
  tjIdx.reserve((size_t)n);
  std::vector<double> tgx, tgy, tgz, tpx, tpy, tpz;
  tgx.reserve((size_t)n); tgy.reserve((size_t)n); tgz.reserve((size_t)n);
  tpx.reserve((size_t)n); tpy.reserve((size_t)n); tpz.reserve((size_t)n);
  int nRowOk = 0;
  for (int t = 0; t < n; ++t) {
    const bool isLig = (size_t)t < B.L->ligand.size() && B.L->ligand[(size_t)t];
    const bool found = isLig ? ((size_t)t < B.ligandChain.size() && B.ligandChain[(size_t)t] >= 0)
                             : ((size_t)t < B.hasFrame.size() && B.hasFrame[(size_t)t]);
    const bool valid = validG(fg[(size_t)t][0]) && validG(fg[(size_t)t][1]) && validG(fg[(size_t)t][2]) &&
                       validP(fp[(size_t)t][0]) && validP(fp[(size_t)t][1]) && validP(fp[(size_t)t][2]);
    const bool fOk = found && valid && gmOk(fg[(size_t)t][0]) && gmOk(fg[(size_t)t][1]) && gmOk(fg[(size_t)t][2]) && cg[(size_t)t];
    rowOk[(size_t)t] = fOk && cg[(size_t)t] && cp[(size_t)t];
    if (rowOk[(size_t)t]) ++nRowOk;
    if (validG(fg[(size_t)t][1]) && validP(fp[(size_t)t][1]) && gmOk(fg[(size_t)t][1])) {
      tjIdx.push_back(t);
      const size_t g3 = (size_t)fg[(size_t)t][1] * 3, p3 = (size_t)fp[(size_t)t][1] * 3;
      tgx.push_back(xt[g3]); tgy.push_back(xt[g3 + 1]); tgz.push_back(xt[g3 + 2]);
      tpx.push_back(x[p3]);  tpy.push_back(x[p3 + 1]);  tpz.push_back(x[p3 + 2]);
    }
  }
  const size_t nTj = tjIdx.size();
  const double cnt = (double)nRowOk * (double)nTj;
  const double den = 1e-7 + cnt;
  const double sc = scale / den;
  const double sum = rowsInParallel((size_t)std::max(0, n), [&](size_t i0, size_t i1) {
    double part = 0;
    const int* __restrict__ tjp = tjIdx.data();
    const double *gxp = tgx.data(), *gyp = tgy.data(), *gzp = tgz.data();
    const double *pxp = tpx.data(), *pyp = tpy.data(), *pzp = tpz.data();
    for (int i = (int)i0; i < (int)i1; ++i) {
      if (!rowOk[(size_t)i]) continue;
      // Hoist frame i's orthonormal bases once per row instead of recomputing 4 sqrts + 12 divs per target j.
      const auto bg = detail::B2FrameBasis::make(xt, fg[(size_t)i]);
      const auto bp = detail::B2FrameBasis::make(x, fp[(size_t)i]);
      const size_t rowOff = (size_t)i * (size_t)n;
      for (size_t jj = 0; jj < nTj; ++jj) {
        const double gd0 = gxp[jj] - bg.o[0], gd1 = gyp[jj] - bg.o[1], gd2 = gzp[jj] - bg.o[2];
        const double a0 = bg.e1[0] * gd0 + bg.e1[1] * gd1 + bg.e1[2] * gd2;
        const double a1 = bg.e2[0] * gd0 + bg.e2[1] * gd1 + bg.e2[2] * gd2;
        const double a2 = bg.e3[0] * gd0 + bg.e3[1] * gd1 + bg.e3[2] * gd2;
        const double pd0 = pxp[jj] - bp.o[0], pd1 = pyp[jj] - bp.o[1], pd2 = pzp[jj] - bp.o[2];
        const double b0 = bp.e1[0] * pd0 + bp.e1[1] * pd1 + bp.e1[2] * pd2;
        const double b1 = bp.e2[0] * pd0 + bp.e2[1] * pd1 + bp.e2[2] * pd2;
        const double b2 = bp.e3[0] * pd0 + bp.e3[1] * pd1 + bp.e3[2] * pd2;
        const double e = detail::sqrtNonNeg((a0 - b0) * (a0 - b0) + (a1 - b1) * (a1 - b1) + (a2 - b2) * (a2 - b2) + 1e-8);
        const size_t ij = rowOff + (size_t)tjp[jj];
        part += detail::crossEntropyFastImpl(logits + ij * K, K, errBin(e, K), sc, g ? g + ij * K : nullptr);
      }
    }
    return part;
  });
  return sum / den;
}
#if defined(LF_GRAD_B2_DIFF_HOST) && LF_GRAD_B2_DIFF_HOST
double paeLossHost(const Layout& B, const std::vector<double>& x, const std::vector<double>& xt,
                   const std::vector<double>& gm, const float* logits, int K, double scale, double* g);
double paeLossHost(const Layout& B, const std::vector<double>& x, const std::vector<double>& xt,
                   const std::vector<double>& gm, const double* logits, int K, double scale, double* g);
#endif
}  // namespace detail

template <class R> inline double paeLoss(const Layout& B, const std::vector<double>& x, const std::vector<double>& xt,
                                          const std::vector<double>& gm, const R* logits, int K, double scale, double* g) {
#if defined(LF_GRAD_B2_DIFF_HOST) && LF_GRAD_B2_DIFF_HOST
  if constexpr (std::is_same_v<R, float> || std::is_same_v<R, double>) {
    return detail::paeLossHost(B, x, xt, gm, logits, K, scale, g);
  } else {
    return detail::paeLossImpl(B, x, xt, gm, logits, K, scale, g);
  }
#else
  return detail::paeLossImpl(B, x, xt, gm, logits, K, scale, g);
#endif
}
// resolved: logits at [n * stride] (2 a token), class 0 where its distogram atom is resolved

namespace detail {
template <class R> static inline double resolvedLossImpl(const Layout& B, const std::vector<double>& gm, const R* logits, size_t stride,
                                                         double scale, double* g) {
  if (B.n <= 0) return 0.0;
  const double den = 1e-7 + B.n;
  const double sc = scale / den;
  double sum = 0;
  for (int t = 0; t < B.n; ++t) {
    const bool res = (size_t)t < B.rep.size() && B.rep[(size_t)t] >= 0 &&
                     (size_t)B.rep[(size_t)t] < gm.size() && gm[(size_t)B.rep[(size_t)t]] > 0;
    sum += detail::crossEntropyFastImpl(logits + (size_t)t * stride, 2, res ? 0 : 1, sc, g ? g + (size_t)t * stride : nullptr);
  }
  return sum / den;
}
#if defined(LF_GRAD_B2_DIFF_HOST) && LF_GRAD_B2_DIFF_HOST
double resolvedLossHost(const Layout& B, const std::vector<double>& gm, const float* logits, size_t stride,
                        double scale, double* g);
double resolvedLossHost(const Layout& B, const std::vector<double>& gm, const double* logits, size_t stride,
                        double scale, double* g);
#endif
}  // namespace detail

template <class R> inline double resolvedLoss(const Layout& B, const std::vector<double>& gm, const R* logits, size_t stride,
                                               double scale, double* g) {
#if defined(LF_GRAD_B2_DIFF_HOST) && LF_GRAD_B2_DIFF_HOST
  if constexpr (std::is_same_v<R, float> || std::is_same_v<R, double>) {
    return detail::resolvedLossHost(B, gm, logits, stride, scale, g);
  } else {
    return detail::resolvedLossImpl(B, gm, logits, stride, scale, g);
  }
#else
  return detail::resolvedLossImpl(B, gm, logits, stride, scale, g);
#endif
}

// ---------------------------------------------------------------- B-factor (bfactor_loss_fn)
// logits [n * K]; bf the per-slot B-factors
namespace detail {
template <class R> static inline double bfactorLossImpl(const Layout& B, const std::vector<double>& bf, const R* logits, int K, double scale,
                                                        double* g) {
  if (B.n <= 0 || K <= 0) return 0.0;
  auto okBf = [&](int t) {
    return (size_t)t < B.rep.size() && B.rep[(size_t)t] >= 0 &&
           (size_t)B.rep[(size_t)t] < bf.size() && bf[(size_t)B.rep[(size_t)t]] > 1e-5;
  };
  double cnt = 0;
  for (int t = 0; t < B.n; ++t) cnt += okBf(t);
  const double den = 1e-5 + cnt;
  const double sc = scale / den;
  const detail::EdgeBinTable binTab(0.0, 100.0, K);
  double sum = 0;
  for (int t = 0; t < B.n; ++t) {
    if (!okBf(t)) continue;
    sum += detail::crossEntropyFastImpl(logits + (size_t)t * K, K, binTab(bf[(size_t)B.rep[(size_t)t]]), sc, g ? g + (size_t)t * K : nullptr);
  }
  return sum / den;
}
#if defined(LF_GRAD_B2_DIFF_HOST) && LF_GRAD_B2_DIFF_HOST
double bfactorLossHost(const Layout& B, const std::vector<double>& bf, const float* logits, int K, double scale, double* g);
double bfactorLossHost(const Layout& B, const std::vector<double>& bf, const double* logits, int K, double scale, double* g);
#endif
}  // namespace detail

template <class R> inline double bfactorLoss(const Layout& B, const std::vector<double>& bf, const R* logits, int K, double scale,
                                              double* g) {
#if defined(LF_GRAD_B2_DIFF_HOST) && LF_GRAD_B2_DIFF_HOST
  if constexpr (std::is_same_v<R, float> || std::is_same_v<R, double>) {
    return detail::bfactorLossHost(B, bf, logits, K, scale, g);
  } else {
    return detail::bfactorLossImpl(B, bf, logits, K, scale, g);
  }
#else
  return detail::bfactorLossImpl(B, bf, logits, K, scale, g);
#endif
}

}  // namespace b2

#undef B2_LOSS_HOST_DECL_ONLY
#undef B2_DIFF_API

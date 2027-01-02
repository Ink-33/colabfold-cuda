// RoseTTAFold3's own where its losses are not OpenFold3's (RosettaCommons foundry, models/rf3/src/rf3/loss/):
//   distogram     af3_losses.py distogram_loss: 65 classes, a distance's the number of boundaries linspace(2, 22, 64)
//                 below it (torch.bucketize), over the representative atoms (CB, CA for glycine, C4 / C2, an atomised
//                 token's own - AF3's) both resolved, the cross entropy summed over the mask and divided by its sum
//                 + 1e-4. OpenFold3 bins by the nearest of 64 centres over 2-22.
//   smooth LDDT   in of3loss.h behind DiffusionWeights::rf3Lddt / of3dev::lddtPair (a token's own pairs out, the
//                 lower token's type for the cutoff, |d - d^ + 1e-6|); the mse is OpenFold3's as it stands (aligned
//                 with the type weights, over the resolved count), as is w(sigma) and the x4
// Held to RF3's own functions by rf3_loss_reference.py on test-rf3loss's case.
#pragma once
#include <algorithm>
#include <array>
#include <cfenv>
#include <cmath>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>
#if !defined(__CUDACC__) && (defined(__x86_64__) || defined(_M_X64))
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#elif defined(__ARM_NEON) && defined(__aarch64__) && !defined(__CUDACC__)
#include <arm_neon.h>
#endif
#if !defined(__CUDACC__) && defined(__x86_64__) && \
    ((defined(__GNUC__) && !defined(__clang__)) || (defined(__clang__) && __clang_major__ >= 10))
#define RF3_X86_RUNTIME_AVX2 1
#else
#define RF3_X86_RUNTIME_AVX2 0
#endif
#if RF3_X86_RUNTIME_AVX2 && \
    ((defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 9) || (defined(__clang__) && __clang_major__ >= 10))
#define RF3_X86_RUNTIME_AVX512 1
#else
#define RF3_X86_RUNTIME_AVX512 0
#endif
#define RF3_PLDDT_GRID_SIMD_DISPATCH 1
#define RF3_PLDDT_GRID_DISPATCH_QUERY 1
#define RF3_LOSS_HOST_FULL 1
#if defined(LF_GRAD_RF3_PLDDT_HOST) && LF_GRAD_RF3_PLDDT_HOST && !defined(LF_GRAD_RF3_PLDDT_HOST_IMPL)
#define RF3_PLDDT_HOST_DECL_ONLY 1
#else
#define RF3_PLDDT_HOST_DECL_ONLY 0
#endif
#if defined(LF_GRAD_RF3_PLDDT_HOST_IMPL) && LF_GRAD_RF3_PLDDT_HOST_IMPL
#define RF3_PLDDT_API
#else
#define RF3_PLDDT_API inline
#endif
#include "of3loss.h"

namespace rf3 {

namespace detail {

inline bool finiteXYZ(const std::vector<double>& xyz, size_t atom) {
  if (atom >= xyz.size() / 3) return false;
  const size_t i = atom * 3;
  return std::isfinite(xyz[i]) && std::isfinite(xyz[i + 1]) && std::isfinite(xyz[i + 2]);
}
inline bool resolvedXYZ(int atom, const std::vector<double>& gm, const std::vector<double>& xt) {
  return atom >= 0 && (size_t)atom < gm.size() && gm[atom] > 0 && finiteXYZ(xt, (size_t)atom);
}

// Sentinel-free open-addressed int -> non-negative int map: ((uint32_t)key << 32) | (uint32_t)(val + 1), 0 = empty.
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

// Pack up to 4 ASCII chars (from names[i*4 + 0..3], which store ch - 32, 0 = none) into a uint32_t for O(1) comparison.
static constexpr uint32_t packLit4(const char* s) noexcept {
  uint32_t u = 0;
  for (int q = 0; q < 4 && s[q] != '\0'; ++q) u |= (uint32_t)(uint8_t)s[q] << (q * 8);
  return u;
}
static inline uint32_t packSlotName4(const int* names4) noexcept {
  uint32_t u = 0;
  int shift = 0;
  for (int q = 0; q < 4; ++q) {
    const int ch = names4[q];
    if (ch < 0 || ch > 95) return 0xFFFFFFFFu;
    if (ch > 0) {
      u |= (uint32_t)(uint8_t)(char)(ch + 32) << shift;
      shift += 8;
    }
  }
  return u;
}

static inline double safeNorm3(double x, double y, double z) noexcept {
  const double s2 = x * x + y * y + z * z;
  if (std::isfinite(s2)) return std::sqrt(s2);
  const double m = std::max(std::fabs(x), std::max(std::fabs(y), std::fabs(z)));
  if (!(m > 0.0) || !std::isfinite(m)) return std::sqrt(s2);
  const double sx = x / m, sy = y / m, sz = z / m;
  return m * std::sqrt(sx * sx + sy * sy + sz * sz);
}

// Precomputed O(1) bucketize tables matching binOf / binOfF for every IEEE-754 value (including NaN -> 0).
struct BinTableD {
  int n = 0;
  double w = 0.0;
  double invStep = 0.0;
  std::vector<double> edges;

  BinTableD(double maxValue, int nBins) : n(nBins), w(nBins > 0 ? maxValue / nBins : 0.0) {
    if (n > 2) {
      edges.resize((size_t)(n - 1));
      for (int k = 0; k < n - 1; ++k) edges[(size_t)k] = w + (maxValue - 2 * w) * k / (n - 2);
      const double span = edges[(size_t)(n - 2)] - edges[0];
      if (span > 0.0 && std::isfinite(span)) invStep = (double)(n - 2) / span;
    }
  }
  inline int operator()(double v) const noexcept {
    if (n <= 1 || std::isnan(v)) return 0;
    if (n == 2) return w <= v ? 1 : 0;
    if (!(v >= edges[0])) return 0;
    if (v >= edges[(size_t)(n - 2)]) return n - 1;
    if (invStep > 0.0) {
      const double est = (v - edges[0]) * invStep;
      int k = est <= 0.0 ? 0 : (est >= (double)(n - 2) ? n - 2 : (int)est);
      while (k < n - 1 && edges[(size_t)k] <= v) ++k;
      while (k > 0 && !(edges[(size_t)(k - 1)] <= v)) --k;
      return k;
    }
    return (int)(std::upper_bound(edges.begin(), edges.end(), v) - edges.begin());
  }
};

struct BinTableF {
  int n = 0;
  float a = 0.f;
  float invStep = 0.f;
  std::vector<float> edges;

  BinTableF(double maxValue, int nBins) : n(nBins) {
    if (n <= 1) return;
    const double w = maxValue / n;
    a = (float)w;
    const float b = (float)(maxValue - w);
    if (n > 2) {
      const int m = n - 1;
      const float step = (b - a) / (float)(m - 1);
      edges.resize((size_t)m);
      for (int k = 0; k < m; ++k) {
        edges[(size_t)k] = k < m / 2 ? (float)((double)a + (double)step * k)
                                     : (float)((double)b - (double)step * (m - 1 - k));
      }
      const float span = edges[(size_t)(m - 1)] - edges[0];
      if (span > 0.f && std::isfinite(span)) invStep = (float)(m - 1) / span;
    }
  }
  inline int operator()(float v) const noexcept {
    if (n <= 1 || std::isnan(v)) return 0;
    if (n == 2) return a <= v ? 1 : 0;
    if (!(v >= edges[0])) return 0;
    if (v >= edges[(size_t)(n - 2)]) return n - 1;
    if (invStep > 0.f) {
      const float est = (v - edges[0]) * invStep;
      int k = est <= 0.f ? 0 : (est >= (float)(n - 2) ? n - 2 : (int)est);
      while (k < n - 1 && edges[(size_t)k] <= v) ++k;
      while (k > 0 && !(edges[(size_t)(k - 1)] <= v)) --k;
      return k;
    }
    return (int)(std::upper_bound(edges.begin(), edges.end(), v) - edges.begin());
  }
};

// 128-entry double-double 2^(j/128) table for Ziv-guarded 0-ULP SIMD exp(double).
// Any lane within the Ziv rounding margin of a midpoint (or outside (-708, 709]) falls back to std::exp.
static constexpr double EXP_INV_LN2_128 = 1.84664965233787314e+02;
static constexpr double EXP_LN2_128_HI  = 5.41521234812457255e-03;
static constexpr double EXP_LN2_128_LO  = 1.81175532331742153e-19;
#if defined(__GLIBC__) && (__GLIBC__ > 2 || (__GLIBC__ == 2 && __GLIBC_MINOR__ >= 27)) && !defined(__APPLE__)
// glibc >= 2.27 exp(double) has <= 0.502 ULP max error; 0.008 * 2^-52 * thi covers up to 0.506 ULP.
static constexpr double EXP_ZIV_DELTA = 0.008 * 2.22044604925031308e-16;
#define RF3_ZIV_EXP_OK 1
#elif defined(__APPLE__)
// Apple libSystem exp(double): 0.020 * 2^-52 * thi covers up to 0.518 ULP.
static constexpr double EXP_ZIV_DELTA = 0.020 * 2.22044604925031308e-16;
#define RF3_ZIV_EXP_OK 1
#else
// UCRT / musl / glibc < 2.27: fall back to scalar std::exp for 0-ULP parity.
#define RF3_ZIV_EXP_OK 0
#endif

static inline int ctz64(uint64_t m) noexcept {
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_ARM64))
  unsigned long idx = 0;
  _BitScanForward64(&idx, m);
  return (int)idx;
#elif defined(_MSC_VER)
  unsigned long idx = 0;
  if ((uint32_t)m != 0u) {
    _BitScanForward(&idx, (uint32_t)m);
    return (int)idx;
  }
  _BitScanForward(&idx, (uint32_t)(m >> 32));
  return (int)idx + 32;
#else
  return __builtin_ctzll(m);
#endif
}
#if !RF3_PLDDT_HOST_DECL_ONLY
alignas(64) static constexpr double EXP_T_HI[128] = {
  1.00000000000000000e+00, 1.00542990111280273e+00, 1.01088928605170048e+00, 1.01637831491095310e+00,
  1.02189714865411663e+00, 1.02744594911876375e+00, 1.03302487902122841e+00, 1.03863410196137873e+00,
  1.04427378242741375e+00, 1.04994408580068721e+00, 1.05564517836055716e+00, 1.06137722728926209e+00,
  1.06714040067682370e+00, 1.07293486752597556e+00, 1.07876079775711986e+00, 1.08461836221330921e+00,
  1.09050773266525769e+00, 1.09642908181637688e+00, 1.10238258330784089e+00, 1.10836841172367873e+00,
  1.11438674259589243e+00, 1.12043775240960675e+00, 1.12652161860824185e+00, 1.13263851959871920e+00,
  1.13878863475669156e+00, 1.14497214443180417e+00, 1.15118922995298267e+00, 1.15744007363375112e+00,
  1.16372485877757748e+00, 1.17004376968325019e+00, 1.17639699165028122e+00, 1.18278471098434101e+00,
  1.18920711500272103e+00, 1.19566439203982733e+00, 1.20215673145270308e+00, 1.20868432362658162e+00,
  1.21524735998046896e+00, 1.22184603297275762e+00, 1.22848053610687002e+00, 1.23515106393693341e+00,
  1.24185781207348400e+00, 1.24860097718920482e+00, 1.25538075702469110e+00, 1.26219735039425074e+00,
  1.26905095719173322e+00, 1.27594177839639200e+00, 1.28287001607877826e+00, 1.28983587340666572e+00,
  1.29683955465100964e+00, 1.30388126519193581e+00, 1.31096121152476441e+00, 1.31807960126606405e+00,
  1.32523664315974132e+00, 1.33243254708316150e+00, 1.33966752405330292e+00, 1.34694178623294580e+00,
  1.35425554693689265e+00, 1.36160902063822475e+00, 1.36900242297459052e+00, 1.37643597075453017e+00,
  1.38390988196383202e+00, 1.39142437577192624e+00, 1.39897967253831124e+00, 1.40657599381901544e+00,
  1.41421356237309515e+00, 1.42189260216916558e+00, 1.42961333839197002e+00, 1.43737599744898237e+00,
  1.44518080697704665e+00, 1.45302799584905262e+00, 1.46091779418064704e+00, 1.46885043333698184e+00,
  1.47682614593949935e+00, 1.48484516587275239e+00, 1.49290772829126484e+00, 1.50101406962642558e+00,
  1.50916442759342284e+00, 1.51735904119821474e+00, 1.52559815074453842e+00, 1.53388199784095591e+00,
  1.54221082540794074e+00, 1.55058487768499997e+00, 1.55900440023783693e+00, 1.56746963996555300e+00,
  1.57598084510788650e+00, 1.58453826525249375e+00, 1.59314215134226700e+00, 1.60179275568269341e+00,
  1.61049033194925428e+00, 1.61923513519486373e+00, 1.62802742185734783e+00, 1.63686744976696441e+00,
  1.64575547815396495e+00, 1.65469176765619430e+00, 1.66367658032673638e+00, 1.67271017964159663e+00,
  1.68179283050742900e+00, 1.69092479926930528e+00, 1.70010635371852348e+00, 1.70933776310046293e+00,
  1.71861929812247793e+00, 1.72795123096183767e+00, 1.73733383527370622e+00, 1.74676738619916905e+00,
  1.75625216037329945e+00, 1.76578843593327273e+00, 1.77537649252652119e+00, 1.78501661131893496e+00,
  1.79470907500310717e+00, 1.80445416780662393e+00, 1.81425217550039886e+00, 1.82410338540705341e+00,
  1.83400808640934243e+00, 1.84396656895862598e+00, 1.85397912508338547e+00, 1.86404604839778898e+00,
  1.87416763411029996e+00, 1.88434417903233453e+00, 1.89457598158696561e+00, 1.90486334181767414e+00,
  1.91520656139714740e+00, 1.92560594363612503e+00, 1.93606179349229435e+00, 1.94657441757923322e+00,
  1.95714412417540018e+00, 1.96777122323317588e+00, 1.97845602638795093e+00, 1.98919884696726634e+00,
};
alignas(64) static constexpr double EXP_T_LO[128] = {
  0.00000000000000000e+00, 9.49918653545503176e-17, -1.52347786033685772e-17, -5.77217007319966003e-17,
  5.10922502897344389e-17, -4.95607417464537044e-17, 7.60083887402708849e-18, 5.99627378885251062e-17,
  8.55188970553796489e-17, 5.59293784812700259e-17, 1.75932573877209198e-18, -1.19735370853656576e-17,
  -7.89985396684158212e-17, -3.83966884335882381e-18, -6.65666043605659260e-17, 3.16615284581634612e-17,
  -3.04678207981247115e-17, -5.91993348444931582e-17, 5.26603687157069439e-17, -8.78681384518052662e-17,
  1.04102784568455710e-16, -6.20108590655417875e-17, 5.16585675879545674e-17, 3.23735616673800026e-17,
  8.91281267602540778e-17, 4.64128989217001066e-17, 3.25071021886382721e-17, -9.12387123113440029e-17,
  3.82920483692409350e-17, -1.84774420179000469e-18, 5.55420325421807896e-17, 1.54297543007907606e-17,
  3.98201523146564611e-17, 4.61660367048148140e-17, 6.64498149925230124e-17, -4.74672594522898410e-17,
  -7.71263069268148813e-17, -1.06110212114026912e-16, -1.89878163130252995e-17, -1.07552443443078414e-16,
  4.65802759183693679e-17, -8.26181099902196355e-17, -6.71138982129687842e-18, -3.08446488747384647e-17,
  2.66793213134218610e-18, 9.91543024421429033e-17, 1.71359491824356097e-17, 8.94925753089759172e-17,
  2.53825027948883150e-17, 8.64767559826787118e-17, -7.18153613551945386e-17, -5.45795582714915350e-17,
  -2.85873121003886137e-17, -5.10158663091674396e-17, 8.92728259483173198e-17, 3.22406510125467917e-17,
  7.70094837980298946e-17, 1.53378766127066805e-18, 9.59379791911884877e-17, -6.89858893587180104e-17,
  -6.77051165879478629e-17, -4.90617486528898932e-17, -9.61421320905132307e-17, 7.03491481213642219e-18,
  -9.66729331345291345e-17, -1.60778289158902441e-17, -1.20316424890536552e-17, -4.20403401646755661e-17,
  -3.02375813499398732e-17, -5.77994860939610610e-17, -5.60037718607521580e-17, 8.46588275653362761e-17,
  -3.48399455689279580e-17, 1.07800867644074808e-16, 1.41929201542840358e-17, -6.41376727579023504e-17,
  -1.01645532775429504e-16, -4.30869947204334080e-17, -1.10249417123425609e-16, 8.87522684443844614e-17,
  7.94983480969762086e-17, -1.46007065906893852e-17, 3.78120705335752750e-17, -1.03520617688497220e-16,
  -1.01369164712783040e-17, -1.93377170345857029e-17, -1.00944065423119637e-16, -6.05491745352778434e-17,
  2.47071925697978879e-17, 2.09413341542290924e-17, -6.71295508470708409e-17, 7.69832507131987557e-17,
  -1.01256799136747726e-16, 9.64329430319602866e-17, 5.89099269671309967e-17, -5.47671596459956308e-17,
  8.19901002058149652e-17, -9.66967147439488017e-17, -8.02371937039770025e-18, -9.86877945663293108e-17,
  -1.85138041826311099e-17, -1.07509818612046424e-16, 3.16438929929295695e-17, -1.07522904835075145e-16,
  2.96014069544887331e-17, 9.46131501808326787e-17, 6.42973179655657203e-17, 1.53304001210313138e-17,
  1.82274584279120868e-17, -5.17722240879331788e-17, -9.96953153892034882e-17, -1.01596278622770831e-16,
  3.28310722424562720e-17, -5.93974202694996455e-17, 9.76188749072759354e-17, 6.54091268062057171e-17,
  -6.12276341300414256e-17, -8.22659312553371091e-17, 3.40340353521652967e-17, 6.53385751471827863e-17,
  -1.06199460561959626e-16, -9.91496376969374093e-17, 1.03323859606763257e-16, 6.81102234953387718e-17,
  8.96076779103666777e-17, -1.03149280115311315e-16, 4.03887531092781666e-17, 8.20513263836919942e-18,
};

// Runtime x86-64 rounding-mode & ISA dispatch helpers so portable -O3 builds execute AVX-512F / AVX2+FMA
// Ziv-guarded exp(double) without calling glibc fegetround() per row.
static inline bool isRoundNearest() noexcept {
#if !defined(__CUDACC__) && (defined(__x86_64__) || defined(_M_X64))
  return (_mm_getcsr() & _MM_ROUND_MASK) == _MM_ROUND_NEAREST;
#else
  return std::fegetround() == FE_TONEAREST;
#endif
}

#if RF3_ZIV_EXP_OK && !defined(__CUDACC__) && (RF3_X86_RUNTIME_AVX512 || defined(__AVX512F__))
template <class R, int K_FIXED>
#if RF3_X86_RUNTIME_AVX512
__attribute__((target("avx512f")))
#endif
static inline double fillExpAvx512(const R* __restrict__ lg, int K_arg, double* __restrict__ ex) noexcept {
  const int K = K_FIXED > 0 ? K_FIXED : K_arg;
  double mx = (double)lg[0];
  {
    int k = 0;
    if constexpr (std::is_same_v<R, float>) {
      if (K >= 16) {
        __m512 vm = _mm512_set1_ps(lg[0]);
        for (; k + 15 < K; k += 16) {
          __m512 v = _mm512_loadu_ps(lg + k);
          vm = _mm512_mask_mov_ps(vm, _mm512_cmp_ps_mask(v, vm, _CMP_GT_OQ), v);
        }
        alignas(64) float tmp[16];
        _mm512_storeu_ps(tmp, vm);
        float mf = tmp[0];
        for (int i = 1; i < 16; ++i) mf = std::max(mf, tmp[i]);
        mx = (double)mf;
      }
    } else if constexpr (std::is_same_v<R, double>) {
      if (K >= 8) {
        __m512d vm = _mm512_set1_pd(lg[0]);
        for (; k + 7 < K; k += 8) {
          __m512d v = _mm512_loadu_pd(lg + k);
          vm = _mm512_mask_mov_pd(vm, _mm512_cmp_pd_mask(v, vm, _CMP_GT_OQ), v);
        }
        alignas(64) double tmp[8];
        _mm512_storeu_pd(tmp, vm);
        mx = tmp[0];
        for (int i = 1; i < 8; ++i) mx = std::max(mx, tmp[i]);
      }
    }
    for (; k < K; ++k) mx = std::max(mx, (double)lg[k]);
  }
  {
    const __m512d vmx = _mm512_set1_pd(mx);
    const __m512d inv_ln2 = _mm512_set1_pd(EXP_INV_LN2_128);
    const __m512d c1 = _mm512_set1_pd(EXP_LN2_128_HI);
    const __m512d c2 = _mm512_set1_pd(EXP_LN2_128_LO);
    const __m512d lo_lim = _mm512_set1_pd(-708.0);
    const __m512d hi_lim = _mm512_set1_pd(709.0);
    const __m512d k6 = _mm512_set1_pd(1.0 / 720.0);
    const __m512d k5 = _mm512_set1_pd(1.0 / 120.0);
    const __m512d k4 = _mm512_set1_pd(1.0 / 24.0);
    const __m512d k3 = _mm512_set1_pd(1.0 / 6.0);
    const __m512d k2 = _mm512_set1_pd(0.5);
    const __m512d cdelta = _mm512_set1_pd(EXP_ZIV_DELTA);
    const __m512d vtiny = _mm512_set1_pd(0x1p-64);
    const __m512i vabs_mask = _mm512_set1_epi64(0x7fffffffffffffffLL);
    const __m512i mask127 = _mm512_set1_epi32(127);

    uint64_t badLo = 0, badHi = 0;
    int k = 0;
    for (; k + 7 < K; k += 8) {
      __m512d xv;
      if constexpr (std::is_same_v<R, float>) {
        xv = _mm512_cvtps_pd(_mm256_loadu_ps(lg + k));
      } else {
        xv = _mm512_loadu_pd(lg + k);
      }
      __m512d x = _mm512_sub_pd(xv, vmx);
      __mmask8 rng = _mm512_cmp_pd_mask(x, lo_lim, _CMP_GT_OQ) & _mm512_cmp_pd_mask(x, hi_lim, _CMP_LE_OQ);
      __m512d ax = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(x), vabs_mask));
      __mmask8 bigX = _mm512_cmp_pd_mask(ax, vtiny, _CMP_GE_OQ);
      __m512d xs = _mm512_maskz_mov_pd(rng & bigX, x);
      __m512d kf = _mm512_roundscale_pd(_mm512_mul_pd(xs, inv_ln2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
      __m512i ki = _mm512_castsi256_si512(_mm512_cvtpd_epi32(kf));
      __m256i ji = _mm512_castsi512_si256(_mm512_and_si512(ki, mask127));
      __m256i mi = _mm512_castsi512_si256(_mm512_srai_epi32(ki, 7));

      __m512d r = _mm512_fnmadd_pd(kf, c2, _mm512_fnmadd_pd(kf, c1, xs));
      __m512d ar = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(r), vabs_mask));
      r = _mm512_maskz_mov_pd(_mm512_cmp_pd_mask(ar, vtiny, _CMP_GE_OQ), r);
      __m512d r2 = _mm512_mul_pd(r, r);
      __m512d q0 = _mm512_fmadd_pd(r, k3, k2);
      __m512d q1 = _mm512_fmadd_pd(r2, k6, _mm512_fmadd_pd(r, k5, k4));
      __m512d poly = _mm512_fmadd_pd(r2, _mm512_fmadd_pd(r2, q1, q0), r);

      __m512d thi = _mm512_i32gather_pd(ji, EXP_T_HI, 8);
      __m512d tlo = _mm512_i32gather_pd(ji, EXP_T_LO, 8);
      __m512d tail = _mm512_fmadd_pd(thi, poly, tlo);
      __m512d delta = _mm512_mul_pd(thi, cdelta);
      __m512d up = _mm512_add_pd(thi, _mm512_add_pd(tail, delta));
      __m512d dn = _mm512_add_pd(thi, _mm512_sub_pd(tail, delta));

      __mmask8 ok = rng & _mm512_cmp_pd_mask(up, dn, _CMP_EQ_OQ);
      __m512i exp_add = _mm512_slli_epi64(_mm512_cvtepi32_epi64(mi), 52);
      __m512d res = _mm512_castsi512_pd(_mm512_add_epi64(_mm512_castpd_si512(up), exp_add));
      _mm512_storeu_pd(ex + k, res);

      const uint8_t bm = (uint8_t)(~ok);
      if (k < 64) badLo |= ((uint64_t)bm << k);
      else badHi |= ((uint64_t)bm << (k - 64));
    }
    if constexpr (K_FIXED == 0 || (K_FIXED % 8) != 0) {
      for (; k < K; ++k) ex[k] = std::exp((double)lg[k] - mx);
    }
    while (badLo) { const int idx = ctz64(badLo); badLo &= badLo - 1; ex[idx] = std::exp((double)lg[idx] - mx); }
    if constexpr (K_FIXED == 0 || K_FIXED > 64) {
      while (badHi) { const int idx = ctz64(badHi) + 64; badHi &= badHi - 1; ex[idx] = std::exp((double)lg[idx] - mx); }
    }
  }
  return mx;
}
#endif

#if RF3_ZIV_EXP_OK && !defined(__CUDACC__) && (RF3_X86_RUNTIME_AVX2 || (defined(__AVX2__) && defined(__FMA__)))
template <class R, int K_FIXED>
#if RF3_X86_RUNTIME_AVX2
__attribute__((target("avx2,fma")))
#endif
static inline double fillExpAvx2Fma(const R* __restrict__ lg, int K_arg, double* __restrict__ ex) noexcept {
  const int K = K_FIXED > 0 ? K_FIXED : K_arg;
  double mx = (double)lg[0];
  {
    int k = 0;
    if constexpr (std::is_same_v<R, float>) {
      if (K >= 8) {
        __m256 vm = _mm256_set1_ps(lg[0]);
        for (; k + 7 < K; k += 8) {
          __m256 v = _mm256_loadu_ps(lg + k);
          vm = _mm256_blendv_ps(vm, v, _mm256_cmp_ps(v, vm, _CMP_GT_OQ));
        }
        alignas(32) float tmp[8];
        _mm256_storeu_ps(tmp, vm);
        float mf = tmp[0];
        for (int i = 1; i < 8; ++i) mf = std::max(mf, tmp[i]);
        mx = (double)mf;
      }
    } else if constexpr (std::is_same_v<R, double>) {
      if (K >= 4) {
        __m256d vm = _mm256_set1_pd(lg[0]);
        for (; k + 3 < K; k += 4) {
          __m256d v = _mm256_loadu_pd(lg + k);
          vm = _mm256_blendv_pd(vm, v, _mm256_cmp_pd(v, vm, _CMP_GT_OQ));
        }
        alignas(32) double tmp[4];
        _mm256_storeu_pd(tmp, vm);
        mx = std::max(std::max(tmp[0], tmp[1]), std::max(tmp[2], tmp[3]));
      }
    }
    for (; k < K; ++k) mx = std::max(mx, (double)lg[k]);
  }
  {
    const __m256d vmx = _mm256_set1_pd(mx);
    const __m256d inv_ln2 = _mm256_set1_pd(EXP_INV_LN2_128);
    const __m256d c1 = _mm256_set1_pd(EXP_LN2_128_HI);
    const __m256d c2 = _mm256_set1_pd(EXP_LN2_128_LO);
    const __m256d lo_lim = _mm256_set1_pd(-708.0);
    const __m256d hi_lim = _mm256_set1_pd(709.0);
    const __m256d k6 = _mm256_set1_pd(1.0 / 720.0);
    const __m256d k5 = _mm256_set1_pd(1.0 / 120.0);
    const __m256d k4 = _mm256_set1_pd(1.0 / 24.0);
    const __m256d k3 = _mm256_set1_pd(1.0 / 6.0);
    const __m256d k2 = _mm256_set1_pd(0.5);
    const __m256d cdelta = _mm256_set1_pd(EXP_ZIV_DELTA);
    const __m256d vtiny = _mm256_set1_pd(0x1p-64);
    const __m256d vsign = _mm256_set1_pd(-0.0);
    const __m128i mask127 = _mm_set1_epi32(127);

    uint64_t badLo = 0, badHi = 0;
    int k = 0;
    for (; k + 3 < K; k += 4) {
      __m256d xv;
      if constexpr (std::is_same_v<R, float>) {
        xv = _mm256_cvtps_pd(_mm_loadu_ps(lg + k));
      } else {
        xv = _mm256_loadu_pd(lg + k);
      }
      __m256d x = _mm256_sub_pd(xv, vmx);
      __m256d rng = _mm256_and_pd(_mm256_cmp_pd(x, lo_lim, _CMP_GT_OQ), _mm256_cmp_pd(x, hi_lim, _CMP_LE_OQ));
      __m256d bigX = _mm256_cmp_pd(_mm256_andnot_pd(vsign, x), vtiny, _CMP_GE_OQ);
      __m256d xs = _mm256_and_pd(x, _mm256_and_pd(rng, bigX));
      __m256d kf = _mm256_round_pd(_mm256_mul_pd(xs, inv_ln2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
      __m128i ki = _mm256_cvtpd_epi32(kf);
      __m128i ji = _mm_and_si128(ki, mask127);
      __m128i mi = _mm_srai_epi32(ki, 7);

      __m256d r = _mm256_fnmadd_pd(kf, c2, _mm256_fnmadd_pd(kf, c1, xs));
      r = _mm256_and_pd(r, _mm256_cmp_pd(_mm256_andnot_pd(vsign, r), vtiny, _CMP_GE_OQ));
      __m256d r2 = _mm256_mul_pd(r, r);
      __m256d q0 = _mm256_fmadd_pd(r, k3, k2);
      __m256d q1 = _mm256_fmadd_pd(r2, k6, _mm256_fmadd_pd(r, k5, k4));
      __m256d poly = _mm256_fmadd_pd(r2, _mm256_fmadd_pd(r2, q1, q0), r);

      __m256d thi = _mm256_i32gather_pd(EXP_T_HI, ji, 8);
      __m256d tlo = _mm256_i32gather_pd(EXP_T_LO, ji, 8);
      __m256d tail = _mm256_fmadd_pd(thi, poly, tlo);
      __m256d delta = _mm256_mul_pd(thi, cdelta);
      __m256d up = _mm256_add_pd(thi, _mm256_add_pd(tail, delta));
      __m256d dn = _mm256_add_pd(thi, _mm256_sub_pd(tail, delta));

      __m256d ok = _mm256_and_pd(rng, _mm256_cmp_pd(up, dn, _CMP_EQ_OQ));
      __m256i exp_add = _mm256_slli_epi64(_mm256_cvtepi32_epi64(mi), 52);
      __m256d res = _mm256_castsi256_pd(_mm256_add_epi64(_mm256_castpd_si256(up), exp_add));
      _mm256_storeu_pd(ex + k, res);

      const uint64_t bm = (uint64_t)((~_mm256_movemask_pd(ok)) & 15);
      if (k < 64) badLo |= (bm << k);
      else badHi |= (bm << (k - 64));
    }
    if constexpr (K_FIXED == 0 || (K_FIXED % 4) != 0) {
      for (; k < K; ++k) ex[k] = std::exp((double)lg[k] - mx);
    }
    while (badLo) { const int idx = ctz64(badLo); badLo &= badLo - 1; ex[idx] = std::exp((double)lg[idx] - mx); }
    if constexpr (K_FIXED == 0 || K_FIXED > 64) {
      while (badHi) { const int idx = ctz64(badHi) + 64; badHi &= badHi - 1; ex[idx] = std::exp((double)lg[idx] - mx); }
    }
  }
  return mx;
}
#endif
#endif  // !RF3_PLDDT_HOST_DECL_ONLY

#if RF3_PLDDT_HOST_DECL_ONLY
// With a host object (grad/rf3loss_host.cpp), only that translation unit compiles the
// per-function SIMD targets and runtime dispatch; callers see declarations only.
int& plddtGridSimdOverride() noexcept;
int plddtGridHwMode() noexcept;
int plddtGridActiveMode() noexcept;
const char* plddtGridDispatchName() noexcept;
int hwSimdExpModeHost() noexcept;
#else
static inline float distSq3F(float ex, float ey, float ez) noexcept {
  return ex * ex + ey * ey + ez * ez;
}

// Detect once whether distSq3F() in this TU contracts into FMA and in which operand order:
//   0: ((ex * ex) + (ey * ey)) + (ez * ez)          (no FMA contraction)
//   1: fmaf(ez, ez, fmaf(ey, ey, ex * ex))           (FMA contracting y into x*x)
//   2: fmaf(ez, ez, fmaf(ex, ex, ey * ey))           (FMA contracting x into y*y)
// Three (u, v) pairs with exact v^2 separate all three modes across all four IEEE-754 rounding modes.
static inline int probeDistSq3FFmaMode() noexcept {
  volatile float vz = 0.0f;
  volatile float vu1a = 1.0f + 0x1p-12f + 0x1p-23f, vv1a = 0x1p-12f;
  const float r1_xy = distSq3F(vu1a, vv1a, vz);
  volatile float vu1b = 1.0f + 0x1p-12f + 0x1p-23f, vv1b = 0x1p-12f;
  const float r1_yx = distSq3F(vv1b, vu1b, vz);

  volatile float vu2a = 1.0f + 3.0f * 0x1p-13f, vv2a = 5.0f * 0x1p-13f;
  const float r2_xy = distSq3F(vu2a, vv2a, vz);
  volatile float vu2b = 1.0f + 3.0f * 0x1p-13f, vv2b = 5.0f * 0x1p-13f;
  const float r2_yx = distSq3F(vv2b, vu2b, vz);

  volatile float vu3a = 1.0f + 7.0f * 0x1p-13f, vv3a = 5.0f * 0x1p-13f;
  const float r3_xy = distSq3F(vu3a, vv3a, vz);
  volatile float vu3b = 1.0f + 7.0f * 0x1p-13f, vv3b = 5.0f * 0x1p-13f;
  const float r3_yx = distSq3F(vv3b, vu3b, vz);

  const float u1 = vu1a, v1 = vv1a;
  const float u2 = vu2a, v2 = vv2a;
  const float u3 = vu3a, v3 = vv3a;
  const float fma1 = std::fma(u1, u1, v1 * v1);
  const float fma2 = std::fma(u2, u2, v2 * v2);
  const float fma3 = std::fma(u3, u3, v3 * v3);
  const float sep1 = std::fma(v1, v1, u1 * u1);
  const float sep2 = std::fma(v2, v2, u2 * u2);
  const float sep3 = std::fma(v3, v3, u3 * u3);

  const bool m2 = (r1_xy == fma1 && r2_xy == fma2 && r3_xy == fma3) &&
                  (r1_xy != sep1 || r2_xy != sep2 || r3_xy != sep3);
  const bool m1 = (r1_yx == fma1 && r2_yx == fma2 && r3_yx == fma3) &&
                  (r1_yx != sep1 || r2_yx != sep2 || r3_yx != sep3);
  if (m2 && !m1) return 2;
  if (m1 && !m2) return 1;
  return 0;
}

static inline int distSq3FFmaMode() noexcept {
  static const int mode = probeDistSq3FFmaMode();
  return mode;
}

// Optional test override for plddtLoss spatial-grid SIMD dispatch: -1 = auto, 0 = scalar, 1 = AVX2, 2 = AVX-512F.
RF3_PLDDT_API int& plddtGridSimdOverride() noexcept {
  static int ov = -1;
  return ov;
}

static inline int hwSimdPlddtGridMode() noexcept {
#if !defined(__CUDACC__) && (defined(__x86_64__) || defined(_M_X64))
#if defined(__AVX512F__)
  return 2;
#elif RF3_X86_RUNTIME_AVX512
  static const int mode = [] {
#if defined(__GNUC__) && !defined(__clang__)
    __builtin_cpu_init();
#endif
    return (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("popcnt")) ? 2 :
           __builtin_cpu_supports("avx2") ? 1 : 0;
  }();
  return mode;
#elif defined(__AVX2__)
  return 1;
#elif RF3_X86_RUNTIME_AVX2
  static const int mode = [] {
#if defined(__GNUC__) && !defined(__clang__)
    __builtin_cpu_init();
#endif
    return __builtin_cpu_supports("avx2") ? 1 : 0;
  }();
  return mode;
#else
  return 0;
#endif
#else
  return 0;
#endif
}

static inline bool hwSimdHasFma() noexcept {
#if !defined(__CUDACC__) && (defined(__x86_64__) || defined(_M_X64))
#if defined(__FMA__) || defined(__AVX512F__)
  return true;
#elif RF3_X86_RUNTIME_AVX2
  static const bool has = [] {
#if defined(__GNUC__) && !defined(__clang__)
    __builtin_cpu_init();
#endif
    return __builtin_cpu_supports("fma") != 0;
  }();
  return has;
#else
  return false;
#endif
#else
  return false;
#endif
}

RF3_PLDDT_API int plddtGridHwMode() noexcept {
  return hwSimdPlddtGridMode();
}

RF3_PLDDT_API int plddtGridActiveMode() noexcept {
  const int hw = hwSimdPlddtGridMode();
  const int ov = plddtGridSimdOverride();
  int m = (ov >= 0) ? std::min(ov, hw) : hw;
  if (m == 1 && distSq3FFmaMode() != 0 && !hwSimdHasFma()) m = 0;
  return m;
}

RF3_PLDDT_API const char* plddtGridDispatchName() noexcept {
  const int m = plddtGridActiveMode();
  if (m == 2) return "AVX-512F";
  if (m == 1) return (distSq3FFmaMode() != 0 && hwSimdHasFma()) ? "AVX2+FMA" : "AVX2";
  return "scalar";
}

struct PlddtVox {
  int64_t cx, cy, cz;
  int start, count;
  float minX, maxX, minY, maxY, minZ, maxZ;
};

struct PlddtPairTask {
  int bA, bB;
  uint64_t cost;
};

#if !defined(__CUDACC__) && (defined(__x86_64__) || defined(_M_X64)) && (RF3_X86_RUNTIME_AVX512 || defined(__AVX512F__))
template <int FmaMode>
#if RF3_X86_RUNTIME_AVX512
#if defined(__clang__)
__attribute__((target("avx512f,popcnt")))
#else
__attribute__((target("avx512f,popcnt"), optimize("fp-contract=off")))
#endif
#endif
static inline void plddtGridWorkerAvx512(
    const PlddtVox* __restrict__ buckets, const PlddtPairTask* __restrict__ tasks, size_t ti0, size_t ti1,
    const float* __restrict__ pTx, const float* __restrict__ pTy, const float* __restrict__ pTz,
    const float* __restrict__ pPx, const float* __restrict__ pPy, const float* __restrict__ pPz,
    const int* __restrict__ pTok, int* __restrict__ q4W, int* __restrict__ cntW) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const __m512 v225 = _mm512_set1_ps(225.0f);
  const __m512 v15 = _mm512_set1_ps(15.0f);
  const __m512 v40 = _mm512_set1_ps(4.0f);
  const __m512 v20 = _mm512_set1_ps(2.0f);
  const __m512 v10 = _mm512_set1_ps(1.0f);
  const __m512 v05 = _mm512_set1_ps(0.5f);
  const __m512i vAbsMask = _mm512_set1_epi32(0x7fffffff);
  const __m512i vOne = _mm512_set1_epi32(1);

  for (size_t ti = ti0; ti < ti1; ++ti) {
    const PlddtVox& bkA = buckets[(size_t)tasks[ti].bA];
    const PlddtVox& bkB = buckets[(size_t)tasks[ti].bB];
    const bool self = (tasks[ti].bA == tasks[ti].bB);
    const int sA = bkA.start, eA = sA + bkA.count;
    const int sB = bkB.start, eB = sB + bkB.count;

    for (int pA = sA; pA < eA; ++pA) {
      const float tx = pTx[pA], ty = pTy[pA], tz = pTz[pA];
      if (!self) {
        const float dxB = tx < bkB.minX ? bkB.minX - tx : (tx > bkB.maxX ? tx - bkB.maxX : 0.f);
        const float dyB = ty < bkB.minY ? bkB.minY - ty : (ty > bkB.maxY ? ty - bkB.maxY : 0.f);
        const float dzB = tz < bkB.minZ ? bkB.minZ - tz : (tz > bkB.maxZ ? tz - bkB.maxZ : 0.f);
        if (dxB * dxB + dyB * dyB + dzB * dzB > 225.5f) continue;
      }
      const int ta = pTok[pA];
      const float px = pPx[pA], py = pPy[pA], pz = pPz[pA];
      const __m512 vtx = _mm512_set1_ps(tx), vty = _mm512_set1_ps(ty), vtz = _mm512_set1_ps(tz);
      const __m512 vpx = _mm512_set1_ps(px), vpy = _mm512_set1_ps(py), vpz = _mm512_set1_ps(pz);
      const __m512i vta = _mm512_set1_epi32(ta);
      int q4A = 0, cntA = 0;

      int pB = self ? (pA + 1) : sB;
      for (; pB + 16 <= eB; pB += 16) {
        const __m512 ex = _mm512_sub_ps(vtx, _mm512_loadu_ps(pTx + pB));
        const __m512 ey = _mm512_sub_ps(vty, _mm512_loadu_ps(pTy + pB));
        const __m512 ez = _mm512_sub_ps(vtz, _mm512_loadu_ps(pTz + pB));
        __m512 g2;
        if constexpr (FmaMode == 2) {
          g2 = _mm512_fmadd_ps(ez, ez, _mm512_fmadd_ps(ex, ex, _mm512_mul_ps(ey, ey)));
        } else if constexpr (FmaMode == 1) {
          g2 = _mm512_fmadd_ps(ez, ez, _mm512_fmadd_ps(ey, ey, _mm512_mul_ps(ex, ex)));
        } else {
          g2 = _mm512_add_ps(_mm512_add_ps(_mm512_mul_ps(ex, ex), _mm512_mul_ps(ey, ey)), _mm512_mul_ps(ez, ez));
        }
        __mmask16 kCand = _mm512_cmp_ps_mask(g2, v225, _CMP_LT_OQ);
        if (kCand == 0u) continue;
        const __m512i vtok = _mm512_loadu_si512(static_cast<const void*>(pTok + pB));
        kCand = _mm512_mask_cmpneq_epi32_mask(kCand, vtok, vta);
        if (kCand == 0u) continue;
        const __m512 dg = _mm512_maskz_sqrt_ps(kCand, g2);
        const __mmask16 kAct = _mm512_mask_cmp_ps_mask(kCand, dg, v15, _CMP_LT_OQ);
        if (kAct == 0u) continue;
        const __m512 fx = _mm512_sub_ps(vpx, _mm512_loadu_ps(pPx + pB));
        const __m512 fy = _mm512_sub_ps(vpy, _mm512_loadu_ps(pPy + pB));
        const __m512 fz = _mm512_sub_ps(vpz, _mm512_loadu_ps(pPz + pB));
        __m512 p2;
        if constexpr (FmaMode == 2) {
          p2 = _mm512_fmadd_ps(fz, fz, _mm512_fmadd_ps(fx, fx, _mm512_mul_ps(fy, fy)));
        } else if constexpr (FmaMode == 1) {
          p2 = _mm512_fmadd_ps(fz, fz, _mm512_fmadd_ps(fy, fy, _mm512_mul_ps(fx, fx)));
        } else {
          p2 = _mm512_add_ps(_mm512_add_ps(_mm512_mul_ps(fx, fx), _mm512_mul_ps(fy, fy)), _mm512_mul_ps(fz, fz));
        }
        const __m512 dp = _mm512_maskz_sqrt_ps(kAct, p2);
        const __m512 diff = _mm512_sub_ps(dg, dp);
        const __m512 del = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(diff), vAbsMask));
        const __mmask16 m40 = _mm512_mask_cmp_ps_mask(kAct, del, v40, _CMP_LT_OQ);
        const __mmask16 m20 = _mm512_mask_cmp_ps_mask(kAct, del, v20, _CMP_LT_OQ);
        const __mmask16 m10 = _mm512_mask_cmp_ps_mask(kAct, del, v10, _CMP_LT_OQ);
        const __mmask16 m05 = _mm512_mask_cmp_ps_mask(kAct, del, v05, _CMP_LT_OQ);
        const uint64_t packed = (uint64_t)(uint16_t)m40 |
                                ((uint64_t)(uint16_t)m20 << 16) |
                                ((uint64_t)(uint16_t)m10 << 32) |
                                ((uint64_t)(uint16_t)m05 << 48);
#if defined(_MSC_VER)
        q4A += (int)__popcnt64(packed);
        cntA += (int)__popcnt((uint32_t)(uint16_t)kAct);
#else
        q4A += __builtin_popcountll(packed);
        cntA += __builtin_popcount((uint32_t)(uint16_t)kAct);
#endif
        __m512i vh = _mm512_maskz_mov_epi32(m40, vOne);
        vh = _mm512_mask_add_epi32(vh, m20, vh, vOne);
        vh = _mm512_mask_add_epi32(vh, m10, vh, vOne);
        vh = _mm512_mask_add_epi32(vh, m05, vh, vOne);
        const __m512i curQ4 = _mm512_loadu_si512(static_cast<const void*>(q4W + pB));
        _mm512_storeu_si512(static_cast<void*>(q4W + pB), _mm512_add_epi32(curQ4, vh));
        const __m512i curCnt = _mm512_loadu_si512(static_cast<const void*>(cntW + pB));
        _mm512_storeu_si512(static_cast<void*>(cntW + pB), _mm512_mask_add_epi32(curCnt, kAct, curCnt, vOne));
      }
      if (pB < eB) {
        const __mmask16 kTail = (__mmask16)((1u << (eB - pB)) - 1u);
        const __m512 ex = _mm512_sub_ps(vtx, _mm512_maskz_loadu_ps(kTail, pTx + pB));
        const __m512 ey = _mm512_sub_ps(vty, _mm512_maskz_loadu_ps(kTail, pTy + pB));
        const __m512 ez = _mm512_sub_ps(vtz, _mm512_maskz_loadu_ps(kTail, pTz + pB));
        __m512 g2;
        if constexpr (FmaMode == 2) {
          g2 = _mm512_fmadd_ps(ez, ez, _mm512_fmadd_ps(ex, ex, _mm512_mul_ps(ey, ey)));
        } else if constexpr (FmaMode == 1) {
          g2 = _mm512_fmadd_ps(ez, ez, _mm512_fmadd_ps(ey, ey, _mm512_mul_ps(ex, ex)));
        } else {
          g2 = _mm512_add_ps(_mm512_add_ps(_mm512_mul_ps(ex, ex), _mm512_mul_ps(ey, ey)), _mm512_mul_ps(ez, ez));
        }
        __mmask16 kCand = _mm512_mask_cmp_ps_mask(kTail, g2, v225, _CMP_LT_OQ);
        if (kCand != 0u) {
          const __m512i vtok = _mm512_maskz_loadu_epi32(kTail, pTok + pB);
          kCand = _mm512_mask_cmpneq_epi32_mask(kCand, vtok, vta);
          if (kCand != 0u) {
            const __m512 dg = _mm512_maskz_sqrt_ps(kCand, g2);
            const __mmask16 kAct = _mm512_mask_cmp_ps_mask(kCand, dg, v15, _CMP_LT_OQ);
            if (kAct != 0u) {
              const __m512 fx = _mm512_sub_ps(vpx, _mm512_maskz_loadu_ps(kAct, pPx + pB));
              const __m512 fy = _mm512_sub_ps(vpy, _mm512_maskz_loadu_ps(kAct, pPy + pB));
              const __m512 fz = _mm512_sub_ps(vpz, _mm512_maskz_loadu_ps(kAct, pPz + pB));
              __m512 p2;
              if constexpr (FmaMode == 2) {
                p2 = _mm512_fmadd_ps(fz, fz, _mm512_fmadd_ps(fx, fx, _mm512_mul_ps(fy, fy)));
              } else if constexpr (FmaMode == 1) {
                p2 = _mm512_fmadd_ps(fz, fz, _mm512_fmadd_ps(fy, fy, _mm512_mul_ps(fx, fx)));
              } else {
                p2 = _mm512_add_ps(_mm512_add_ps(_mm512_mul_ps(fx, fx), _mm512_mul_ps(fy, fy)), _mm512_mul_ps(fz, fz));
              }
              const __m512 dp = _mm512_maskz_sqrt_ps(kAct, p2);
              const __m512 diff = _mm512_sub_ps(dg, dp);
              const __m512 del = _mm512_castsi512_ps(_mm512_and_si512(_mm512_castps_si512(diff), vAbsMask));
              const __mmask16 m40 = _mm512_mask_cmp_ps_mask(kAct, del, v40, _CMP_LT_OQ);
              const __mmask16 m20 = _mm512_mask_cmp_ps_mask(kAct, del, v20, _CMP_LT_OQ);
              const __mmask16 m10 = _mm512_mask_cmp_ps_mask(kAct, del, v10, _CMP_LT_OQ);
              const __mmask16 m05 = _mm512_mask_cmp_ps_mask(kAct, del, v05, _CMP_LT_OQ);
              const uint64_t packed = (uint64_t)(uint16_t)m40 |
                                      ((uint64_t)(uint16_t)m20 << 16) |
                                      ((uint64_t)(uint16_t)m10 << 32) |
                                      ((uint64_t)(uint16_t)m05 << 48);
#if defined(_MSC_VER)
              q4A += (int)__popcnt64(packed);
              cntA += (int)__popcnt((uint32_t)(uint16_t)kAct);
#else
              q4A += __builtin_popcountll(packed);
              cntA += __builtin_popcount((uint32_t)(uint16_t)kAct);
#endif
              __m512i vh = _mm512_maskz_mov_epi32(m40, vOne);
              vh = _mm512_mask_add_epi32(vh, m20, vh, vOne);
              vh = _mm512_mask_add_epi32(vh, m10, vh, vOne);
              vh = _mm512_mask_add_epi32(vh, m05, vh, vOne);
              const __m512i curQ4 = _mm512_maskz_loadu_epi32(kAct, q4W + pB);
              _mm512_mask_storeu_epi32(q4W + pB, kAct, _mm512_add_epi32(curQ4, vh));
              const __m512i curCnt = _mm512_maskz_loadu_epi32(kAct, cntW + pB);
              _mm512_mask_storeu_epi32(cntW + pB, kAct, _mm512_add_epi32(curCnt, vOne));
            }
          }
        }
      }
      q4W[pA] += q4A;
      cntW[pA] += cntA;
    }
  }
}
#endif

#if !defined(__CUDACC__) && (defined(__x86_64__) || defined(_M_X64)) && (RF3_X86_RUNTIME_AVX2 || defined(__AVX2__))
#if RF3_X86_RUNTIME_AVX2
#if defined(__clang__)
__attribute__((target("avx2")))
#else
__attribute__((target("avx2"), optimize("fp-contract=off")))
#endif
#endif
static inline void plddtGridWorkerAvx2NoFma(
    const PlddtVox* __restrict__ buckets, const PlddtPairTask* __restrict__ tasks, size_t ti0, size_t ti1,
    const float* __restrict__ pTx, const float* __restrict__ pTy, const float* __restrict__ pTz,
    const float* __restrict__ pPx, const float* __restrict__ pPy, const float* __restrict__ pPz,
    const int* __restrict__ pTok, int* __restrict__ q4W, int* __restrict__ cntW) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const __m256 v225 = _mm256_set1_ps(225.0f);
  const __m256 v15 = _mm256_set1_ps(15.0f);
  const __m256 v40 = _mm256_set1_ps(4.0f);
  const __m256 v20 = _mm256_set1_ps(2.0f);
  const __m256 v10 = _mm256_set1_ps(1.0f);
  const __m256 v05 = _mm256_set1_ps(0.5f);
  const __m256 vSign = _mm256_set1_ps(-0.0f);

  for (size_t ti = ti0; ti < ti1; ++ti) {
    const PlddtVox& bkA = buckets[(size_t)tasks[ti].bA];
    const PlddtVox& bkB = buckets[(size_t)tasks[ti].bB];
    const bool self = (tasks[ti].bA == tasks[ti].bB);
    const int sA = bkA.start, eA = sA + bkA.count;
    const int sB = bkB.start, eB = sB + bkB.count;

    for (int pA = sA; pA < eA; ++pA) {
      const float tx = pTx[pA], ty = pTy[pA], tz = pTz[pA];
      if (!self) {
        const float dxB = tx < bkB.minX ? bkB.minX - tx : (tx > bkB.maxX ? tx - bkB.maxX : 0.f);
        const float dyB = ty < bkB.minY ? bkB.minY - ty : (ty > bkB.maxY ? ty - bkB.maxY : 0.f);
        const float dzB = tz < bkB.minZ ? bkB.minZ - tz : (tz > bkB.maxZ ? tz - bkB.maxZ : 0.f);
        if (dxB * dxB + dyB * dyB + dzB * dzB > 225.5f) continue;
      }
      const int ta = pTok[pA];
      const float px = pPx[pA], py = pPy[pA], pz = pPz[pA];
      const __m256 vtx = _mm256_set1_ps(tx), vty = _mm256_set1_ps(ty), vtz = _mm256_set1_ps(tz);
      const __m256 vpx = _mm256_set1_ps(px), vpy = _mm256_set1_ps(py), vpz = _mm256_set1_ps(pz);
      const __m256i vta = _mm256_set1_epi32(ta);
      __m256i vQ4A = _mm256_setzero_si256();
      __m256i vCntA = _mm256_setzero_si256();

      int pB = self ? (pA + 1) : sB;
      for (; pB + 8 <= eB; pB += 8) {
        const __m256 ex = _mm256_sub_ps(vtx, _mm256_loadu_ps(pTx + pB));
        const __m256 ey = _mm256_sub_ps(vty, _mm256_loadu_ps(pTy + pB));
        const __m256 ez = _mm256_sub_ps(vtz, _mm256_loadu_ps(pTz + pB));
        const __m256 g2 = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(ex, ex), _mm256_mul_ps(ey, ey)), _mm256_mul_ps(ez, ez));
        const __m256 mDist2 = _mm256_cmp_ps(g2, v225, _CMP_LT_OQ);
        if (_mm256_movemask_ps(mDist2) == 0) continue;
        const __m256i vtok = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pTok + pB));
        const __m256i mCand = _mm256_andnot_si256(_mm256_cmpeq_epi32(vtok, vta), _mm256_castps_si256(mDist2));
        if (_mm256_testz_si256(mCand, mCand)) continue;
        const __m256 dg = _mm256_sqrt_ps(g2);
        const __m256i mAct = _mm256_and_si256(mCand, _mm256_castps_si256(_mm256_cmp_ps(dg, v15, _CMP_LT_OQ)));
        if (_mm256_testz_si256(mAct, mAct)) continue;
        const __m256 fx = _mm256_sub_ps(vpx, _mm256_loadu_ps(pPx + pB));
        const __m256 fy = _mm256_sub_ps(vpy, _mm256_loadu_ps(pPy + pB));
        const __m256 fz = _mm256_sub_ps(vpz, _mm256_loadu_ps(pPz + pB));
        const __m256 p2 = _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(fx, fx), _mm256_mul_ps(fy, fy)), _mm256_mul_ps(fz, fz));
        const __m256 dp = _mm256_sqrt_ps(p2);
        const __m256 del = _mm256_andnot_ps(vSign, _mm256_sub_ps(dg, dp));
        const __m256i m40 = _mm256_and_si256(mAct, _mm256_castps_si256(_mm256_cmp_ps(del, v40, _CMP_LT_OQ)));
        const __m256i m20 = _mm256_and_si256(mAct, _mm256_castps_si256(_mm256_cmp_ps(del, v20, _CMP_LT_OQ)));
        const __m256i m10 = _mm256_and_si256(mAct, _mm256_castps_si256(_mm256_cmp_ps(del, v10, _CMP_LT_OQ)));
        const __m256i m05 = _mm256_and_si256(mAct, _mm256_castps_si256(_mm256_cmp_ps(del, v05, _CMP_LT_OQ)));
        const __m256i negH = _mm256_add_epi32(_mm256_add_epi32(m40, m20), _mm256_add_epi32(m10, m05));
        vQ4A = _mm256_sub_epi32(vQ4A, negH);
        vCntA = _mm256_sub_epi32(vCntA, mAct);
        const __m256i curQ4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q4W + pB));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q4W + pB), _mm256_sub_epi32(curQ4, negH));
        const __m256i curCnt = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cntW + pB));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(cntW + pB), _mm256_sub_epi32(curCnt, mAct));
      }
      __m128i qS = _mm_add_epi32(_mm256_castsi256_si128(vQ4A), _mm256_extracti128_si256(vQ4A, 1));
      qS = _mm_add_epi32(qS, _mm_shuffle_epi32(qS, _MM_SHUFFLE(1, 0, 3, 2)));
      qS = _mm_add_epi32(qS, _mm_shuffle_epi32(qS, _MM_SHUFFLE(2, 3, 0, 1)));
      int q4A = _mm_cvtsi128_si32(qS);
      __m128i cS = _mm_add_epi32(_mm256_castsi256_si128(vCntA), _mm256_extracti128_si256(vCntA, 1));
      cS = _mm_add_epi32(cS, _mm_shuffle_epi32(cS, _MM_SHUFFLE(1, 0, 3, 2)));
      cS = _mm_add_epi32(cS, _mm_shuffle_epi32(cS, _MM_SHUFFLE(2, 3, 0, 1)));
      int cntA = _mm_cvtsi128_si32(cS);

      for (; pB < eB; ++pB) {
        if (ta == pTok[pB]) continue;
        const float ex = tx - pTx[pB], ey = ty - pTy[pB], ez = tz - pTz[pB];
        const float g2 = ((ex * ex) + (ey * ey)) + (ez * ez);
        if (g2 < 225.0f) {
          const float dg = std::sqrt(g2);
          if (dg < 15.0f) {
            const float fx = px - pPx[pB], fy = py - pPy[pB], fz = pz - pPz[pB];
            const float p2 = ((fx * fx) + (fy * fy)) + (fz * fz);
            const float del = std::fabs(dg - std::sqrt(p2));
            const int h = (del < 4.0f) + (del < 2.0f) + (del < 1.0f) + (del < 0.5f);
            q4A += h;
            ++cntA;
            q4W[pB] += h;
            ++cntW[pB];
          }
        }
      }
      q4W[pA] += q4A;
      cntW[pA] += cntA;
    }
  }
}
#endif

#if !defined(__CUDACC__) && (defined(__x86_64__) || defined(_M_X64)) && (RF3_X86_RUNTIME_AVX2 || (defined(__AVX2__) && defined(__FMA__)))
template <int FmaMode>
#if RF3_X86_RUNTIME_AVX2
#if defined(__clang__)
__attribute__((target("avx2,fma")))
#else
__attribute__((target("avx2,fma"), optimize("fp-contract=off")))
#endif
#endif
static inline void plddtGridWorkerAvx2Fma(
    const PlddtVox* __restrict__ buckets, const PlddtPairTask* __restrict__ tasks, size_t ti0, size_t ti1,
    const float* __restrict__ pTx, const float* __restrict__ pTy, const float* __restrict__ pTz,
    const float* __restrict__ pPx, const float* __restrict__ pPy, const float* __restrict__ pPz,
    const int* __restrict__ pTok, int* __restrict__ q4W, int* __restrict__ cntW) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const __m256 v225 = _mm256_set1_ps(225.0f);
  const __m256 v15 = _mm256_set1_ps(15.0f);
  const __m256 v40 = _mm256_set1_ps(4.0f);
  const __m256 v20 = _mm256_set1_ps(2.0f);
  const __m256 v10 = _mm256_set1_ps(1.0f);
  const __m256 v05 = _mm256_set1_ps(0.5f);
  const __m256 vSign = _mm256_set1_ps(-0.0f);

  for (size_t ti = ti0; ti < ti1; ++ti) {
    const PlddtVox& bkA = buckets[(size_t)tasks[ti].bA];
    const PlddtVox& bkB = buckets[(size_t)tasks[ti].bB];
    const bool self = (tasks[ti].bA == tasks[ti].bB);
    const int sA = bkA.start, eA = sA + bkA.count;
    const int sB = bkB.start, eB = sB + bkB.count;

    for (int pA = sA; pA < eA; ++pA) {
      const float tx = pTx[pA], ty = pTy[pA], tz = pTz[pA];
      if (!self) {
        const float dxB = tx < bkB.minX ? bkB.minX - tx : (tx > bkB.maxX ? tx - bkB.maxX : 0.f);
        const float dyB = ty < bkB.minY ? bkB.minY - ty : (ty > bkB.maxY ? ty - bkB.maxY : 0.f);
        const float dzB = tz < bkB.minZ ? bkB.minZ - tz : (tz > bkB.maxZ ? tz - bkB.maxZ : 0.f);
        if (dxB * dxB + dyB * dyB + dzB * dzB > 225.5f) continue;
      }
      const int ta = pTok[pA];
      const float px = pPx[pA], py = pPy[pA], pz = pPz[pA];
      const __m256 vtx = _mm256_set1_ps(tx), vty = _mm256_set1_ps(ty), vtz = _mm256_set1_ps(tz);
      const __m256 vpx = _mm256_set1_ps(px), vpy = _mm256_set1_ps(py), vpz = _mm256_set1_ps(pz);
      const __m256i vta = _mm256_set1_epi32(ta);
      __m256i vQ4A = _mm256_setzero_si256();
      __m256i vCntA = _mm256_setzero_si256();

      int pB = self ? (pA + 1) : sB;
      for (; pB + 8 <= eB; pB += 8) {
        const __m256 ex = _mm256_sub_ps(vtx, _mm256_loadu_ps(pTx + pB));
        const __m256 ey = _mm256_sub_ps(vty, _mm256_loadu_ps(pTy + pB));
        const __m256 ez = _mm256_sub_ps(vtz, _mm256_loadu_ps(pTz + pB));
        __m256 g2;
        if constexpr (FmaMode == 2) {
          g2 = _mm256_fmadd_ps(ez, ez, _mm256_fmadd_ps(ex, ex, _mm256_mul_ps(ey, ey)));
        } else {
          g2 = _mm256_fmadd_ps(ez, ez, _mm256_fmadd_ps(ey, ey, _mm256_mul_ps(ex, ex)));
        }
        const __m256 mDist2 = _mm256_cmp_ps(g2, v225, _CMP_LT_OQ);
        if (_mm256_movemask_ps(mDist2) == 0) continue;
        const __m256i vtok = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pTok + pB));
        const __m256i mCand = _mm256_andnot_si256(_mm256_cmpeq_epi32(vtok, vta), _mm256_castps_si256(mDist2));
        if (_mm256_testz_si256(mCand, mCand)) continue;
        const __m256 dg = _mm256_sqrt_ps(g2);
        const __m256i mAct = _mm256_and_si256(mCand, _mm256_castps_si256(_mm256_cmp_ps(dg, v15, _CMP_LT_OQ)));
        if (_mm256_testz_si256(mAct, mAct)) continue;
        const __m256 fx = _mm256_sub_ps(vpx, _mm256_loadu_ps(pPx + pB));
        const __m256 fy = _mm256_sub_ps(vpy, _mm256_loadu_ps(pPy + pB));
        const __m256 fz = _mm256_sub_ps(vpz, _mm256_loadu_ps(pPz + pB));
        __m256 p2;
        if constexpr (FmaMode == 2) {
          p2 = _mm256_fmadd_ps(fz, fz, _mm256_fmadd_ps(fx, fx, _mm256_mul_ps(fy, fy)));
        } else {
          p2 = _mm256_fmadd_ps(fz, fz, _mm256_fmadd_ps(fy, fy, _mm256_mul_ps(fx, fx)));
        }
        const __m256 dp = _mm256_sqrt_ps(p2);
        const __m256 del = _mm256_andnot_ps(vSign, _mm256_sub_ps(dg, dp));
        const __m256i m40 = _mm256_and_si256(mAct, _mm256_castps_si256(_mm256_cmp_ps(del, v40, _CMP_LT_OQ)));
        const __m256i m20 = _mm256_and_si256(mAct, _mm256_castps_si256(_mm256_cmp_ps(del, v20, _CMP_LT_OQ)));
        const __m256i m10 = _mm256_and_si256(mAct, _mm256_castps_si256(_mm256_cmp_ps(del, v10, _CMP_LT_OQ)));
        const __m256i m05 = _mm256_and_si256(mAct, _mm256_castps_si256(_mm256_cmp_ps(del, v05, _CMP_LT_OQ)));
        const __m256i negH = _mm256_add_epi32(_mm256_add_epi32(m40, m20), _mm256_add_epi32(m10, m05));
        vQ4A = _mm256_sub_epi32(vQ4A, negH);
        vCntA = _mm256_sub_epi32(vCntA, mAct);
        const __m256i curQ4 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(q4W + pB));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(q4W + pB), _mm256_sub_epi32(curQ4, negH));
        const __m256i curCnt = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cntW + pB));
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(cntW + pB), _mm256_sub_epi32(curCnt, mAct));
      }
      __m128i qS = _mm_add_epi32(_mm256_castsi256_si128(vQ4A), _mm256_extracti128_si256(vQ4A, 1));
      qS = _mm_add_epi32(qS, _mm_shuffle_epi32(qS, _MM_SHUFFLE(1, 0, 3, 2)));
      qS = _mm_add_epi32(qS, _mm_shuffle_epi32(qS, _MM_SHUFFLE(2, 3, 0, 1)));
      int q4A = _mm_cvtsi128_si32(qS);
      __m128i cS = _mm_add_epi32(_mm256_castsi256_si128(vCntA), _mm256_extracti128_si256(vCntA, 1));
      cS = _mm_add_epi32(cS, _mm_shuffle_epi32(cS, _MM_SHUFFLE(1, 0, 3, 2)));
      cS = _mm_add_epi32(cS, _mm_shuffle_epi32(cS, _MM_SHUFFLE(2, 3, 0, 1)));
      int cntA = _mm_cvtsi128_si32(cS);

      for (; pB < eB; ++pB) {
        if (ta == pTok[pB]) continue;
        const float ex = tx - pTx[pB], ey = ty - pTy[pB], ez = tz - pTz[pB];
        float g2;
        if constexpr (FmaMode == 2) {
          g2 = std::fma(ez, ez, std::fma(ex, ex, ey * ey));
        } else {
          g2 = std::fma(ez, ez, std::fma(ey, ey, ex * ex));
        }
        if (g2 < 225.0f) {
          const float dg = std::sqrt(g2);
          if (dg < 15.0f) {
            const float fx = px - pPx[pB], fy = py - pPy[pB], fz = pz - pPz[pB];
            float p2;
            if constexpr (FmaMode == 2) {
              p2 = std::fma(fz, fz, std::fma(fx, fx, fy * fy));
            } else {
              p2 = std::fma(fz, fz, std::fma(fy, fy, fx * fx));
            }
            const float del = std::fabs(dg - std::sqrt(p2));
            const int h = (del < 4.0f) + (del < 2.0f) + (del < 1.0f) + (del < 0.5f);
            q4A += h;
            ++cntA;
            q4W[pB] += h;
            ++cntW[pB];
          }
        }
      }
      q4W[pA] += q4A;
      cntW[pA] += cntA;
    }
  }
}
#endif

static inline void plddtGridWorkerScalar(
    const PlddtVox* __restrict__ buckets, const PlddtPairTask* __restrict__ tasks, size_t ti0, size_t ti1,
    const float* __restrict__ pTx, const float* __restrict__ pTy, const float* __restrict__ pTz,
    const float* __restrict__ pPx, const float* __restrict__ pPy, const float* __restrict__ pPz,
    const int* __restrict__ pTok, int* __restrict__ q4W, int* __restrict__ cntW) noexcept {
  for (size_t ti = ti0; ti < ti1; ++ti) {
    const PlddtVox& bkA = buckets[(size_t)tasks[ti].bA];
    const PlddtVox& bkB = buckets[(size_t)tasks[ti].bB];
    const bool self = (tasks[ti].bA == tasks[ti].bB);
    const int sA = bkA.start, eA = sA + bkA.count;
    const int sB = bkB.start, eB = sB + bkB.count;

    for (int pA = sA; pA < eA; ++pA) {
      const float tx = pTx[pA], ty = pTy[pA], tz = pTz[pA];
      if (!self) {
        const float dxB = tx < bkB.minX ? bkB.minX - tx : (tx > bkB.maxX ? tx - bkB.maxX : 0.f);
        const float dyB = ty < bkB.minY ? bkB.minY - ty : (ty > bkB.maxY ? ty - bkB.maxY : 0.f);
        const float dzB = tz < bkB.minZ ? bkB.minZ - tz : (tz > bkB.maxZ ? tz - bkB.maxZ : 0.f);
        if (dxB * dxB + dyB * dyB + dzB * dzB > 225.5f) continue;
      }
      const int ta = pTok[pA];
      const float px = pPx[pA], py = pPy[pA], pz = pPz[pA];
      int q4A = 0, cntA = 0;

      for (int pB = self ? (pA + 1) : sB; pB < eB; ++pB) {
        if (ta == pTok[pB]) continue;
        const float ex = tx - pTx[pB], ey = ty - pTy[pB], ez = tz - pTz[pB];
        const float g2 = distSq3F(ex, ey, ez);
        if (g2 < 225.0f) {
          const float dg = std::sqrt(g2);
          if (dg < 15.0f) {
            const float fx = px - pPx[pB], fy = py - pPy[pB], fz = pz - pPz[pB];
            const float p2 = distSq3F(fx, fy, fz);
            const float del = std::fabs(dg - std::sqrt(p2));
            const int h = (del < 4.0f) + (del < 2.0f) + (del < 1.0f) + (del < 0.5f);
            q4A += h;
            ++cntA;
            q4W[pB] += h;
            ++cntW[pB];
          }
        }
      }
      q4W[pA] += q4A;
      cntW[pA] += cntA;
    }
  }
}

static inline void dispatchPlddtGridWorker(
    int simdMode, int fmaMode,
    const PlddtVox* __restrict__ buckets, const PlddtPairTask* __restrict__ tasks, size_t ti0, size_t ti1,
    const float* __restrict__ pTx, const float* __restrict__ pTy, const float* __restrict__ pTz,
    const float* __restrict__ pPx, const float* __restrict__ pPy, const float* __restrict__ pPz,
    const int* __restrict__ pTok, int* __restrict__ q4W, int* __restrict__ cntW) noexcept {
#if !defined(__CUDACC__) && (defined(__x86_64__) || defined(_M_X64)) && (RF3_X86_RUNTIME_AVX512 || defined(__AVX512F__))
  if (simdMode == 2) {
    if (fmaMode == 2) {
      plddtGridWorkerAvx512<2>(buckets, tasks, ti0, ti1, pTx, pTy, pTz, pPx, pPy, pPz, pTok, q4W, cntW);
    } else if (fmaMode == 1) {
      plddtGridWorkerAvx512<1>(buckets, tasks, ti0, ti1, pTx, pTy, pTz, pPx, pPy, pPz, pTok, q4W, cntW);
    } else {
      plddtGridWorkerAvx512<0>(buckets, tasks, ti0, ti1, pTx, pTy, pTz, pPx, pPy, pPz, pTok, q4W, cntW);
    }
    return;
  }
#endif
#if !defined(__CUDACC__) && (defined(__x86_64__) || defined(_M_X64)) && (RF3_X86_RUNTIME_AVX2 || defined(__AVX2__))
  if (simdMode == 1) {
    if (fmaMode == 0) {
      plddtGridWorkerAvx2NoFma(buckets, tasks, ti0, ti1, pTx, pTy, pTz, pPx, pPy, pPz, pTok, q4W, cntW);
      return;
    }
#if RF3_X86_RUNTIME_AVX2 || (defined(__AVX2__) && defined(__FMA__))
    if (hwSimdHasFma()) {
      if (fmaMode == 2) {
        plddtGridWorkerAvx2Fma<2>(buckets, tasks, ti0, ti1, pTx, pTy, pTz, pPx, pPy, pPz, pTok, q4W, cntW);
      } else {
        plddtGridWorkerAvx2Fma<1>(buckets, tasks, ti0, ti1, pTx, pTy, pTz, pPx, pPy, pPz, pTok, q4W, cntW);
      }
      return;
    }
#endif
  }
#endif
  (void)simdMode;
  (void)fmaMode;
  plddtGridWorkerScalar(buckets, tasks, ti0, ti1, pTx, pTy, pTz, pPx, pPy, pPz, pTok, q4W, cntW);
}
#endif  // !RF3_PLDDT_HOST_DECL_ONLY

#if !RF3_PLDDT_HOST_DECL_ONLY
static inline int hwSimdExpModeImpl() noexcept {
#if RF3_ZIV_EXP_OK && !defined(__CUDACC__)
#if defined(__AVX512F__)
  return 2;
#elif RF3_X86_RUNTIME_AVX512
  static const int mode = __builtin_cpu_supports("avx512f") ? 2 :
                          (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) ? 1 : 0;
  return mode;
#elif defined(__AVX2__) && defined(__FMA__)
  return 1;
#elif RF3_X86_RUNTIME_AVX2
  static const int mode = (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) ? 1 : 0;
  return mode;
#else
  return 0;
#endif
#else
  return 0;
#endif
}
#if defined(LF_GRAD_RF3_PLDDT_HOST) && LF_GRAD_RF3_PLDDT_HOST
int hwSimdExpModeHost() noexcept;
#endif
#endif  // !RF3_PLDDT_HOST_DECL_ONLY

static inline int hwSimdExpMode() noexcept {
#if defined(LF_GRAD_RF3_PLDDT_HOST) && LF_GRAD_RF3_PLDDT_HOST
  return hwSimdExpModeHost();
#else
  return hwSimdExpModeImpl();
#endif
}

// 0-ULP bit-identical crossEntropy using Ziv-guarded SIMD exp(double) and branchless auto-vectorized grad updates.
// Internal linkage avoids mixed nvcc/host-C++ ODR conflicts when __CUDACC__ and host TUs both instantiate <R, 0>.
template <class R, int K_FIXED = 0>
static inline double crossEntropyFastImpl(const R* __restrict__ lg, int K_arg, int bin, double scale, double* __restrict__ g) {
  const int K = K_FIXED > 0 ? K_FIXED : K_arg;
  if (K <= 0 || bin < 0 || bin >= K) return 0;
  if (K == 2) {
    const double a = (double)lg[0], b = (double)lg[1];
    const double mx = std::max(a, b);
    const double dOther = (bin == 0 ? b : a) - mx;
    const double other = dOther == 0.0 ? 1.0 : std::exp(dOther);
    const double target = (bin == 0 ? a : b) - mx;
    const double eTarget = target == 0.0 ? 1.0 : std::exp(target);
    const double z = eTarget + other;
    if (g) {
      const double q0 = (bin == 0 ? -other : other) / z;
      const double q1 = (bin == 1 ? -other : other) / z;
      g[0] += scale * q0;
#if defined(__GNUC__) && !defined(__clang__) && !defined(__CUDACC__)
      // Prevent GCC SLP from splitting scale*q0 + g[0] into scalar mul + packed add (breaking FMA parity).
      asm volatile("" : "+m"(g[0]));
#endif
      g[1] += scale * q1;
    }
    return target == 0 ? std::log1p(other) : std::log(z) - target;
  }
  if (K > 128) return of3::crossEntropy(lg, K, bin, scale, g);
  if constexpr (!std::is_same_v<R, float> && !std::is_same_v<R, double>) {
    return of3::crossEntropy(lg, K, bin, scale, g);
  } else {

  alignas(64) double ex[128];
  double mx = (double)lg[0];

#if RF3_ZIV_EXP_OK && !defined(__CUDACC__) && !RF3_PLDDT_HOST_DECL_ONLY && \
    (RF3_X86_RUNTIME_AVX512 || RF3_X86_RUNTIME_AVX2 || defined(__AVX512F__) || (defined(__AVX2__) && defined(__FMA__)))
  const int mode = isRoundNearest() ? hwSimdExpModeImpl() : 0;
#if RF3_X86_RUNTIME_AVX512 || defined(__AVX512F__)
  if (mode == 2) {
    mx = fillExpAvx512<R, K_FIXED>(lg, K, ex);
  } else
#endif
#if RF3_X86_RUNTIME_AVX2 || (defined(__AVX2__) && defined(__FMA__))
  if (mode == 1) {
    mx = fillExpAvx2Fma<R, K_FIXED>(lg, K, ex);
  } else
#endif
  {
    for (int k = 1; k < K; ++k) mx = std::max(mx, (double)lg[k]);
    for (int k = 0; k < K; ++k) ex[k] = std::exp((double)lg[k] - mx);
  }
#elif RF3_ZIV_EXP_OK && defined(__ARM_NEON) && defined(__aarch64__) && !defined(__CUDACC__) && !RF3_PLDDT_HOST_DECL_ONLY
  if (std::fegetround() != FE_TONEAREST) {
    for (int k = 1; k < K; ++k) mx = std::max(mx, (double)lg[k]);
    for (int k = 0; k < K; ++k) ex[k] = std::exp((double)lg[k] - mx);
  } else {
    {
      int k = 0;
      if constexpr (std::is_same_v<R, float>) {
        if (K >= 8) {
          float32x4_t m0 = vdupq_n_f32(lg[0]), m1 = m0;
          for (; k + 7 < K; k += 8) {
            float32x4_t a = vld1q_f32(lg + k), b = vld1q_f32(lg + k + 4);
            m0 = vbslq_f32(vcgtq_f32(a, m0), a, m0);
            m1 = vbslq_f32(vcgtq_f32(b, m1), b, m1);
          }
          m0 = vbslq_f32(vcgtq_f32(m1, m0), m1, m0);
          float tmp[4]; vst1q_f32(tmp, m0);
          mx = (double)std::max(std::max(tmp[0], tmp[1]), std::max(tmp[2], tmp[3]));
        }
      } else if constexpr (std::is_same_v<R, double>) {
        if (K >= 4) {
          float64x2_t m0 = vdupq_n_f64(lg[0]), m1 = m0;
          for (; k + 3 < K; k += 4) {
            float64x2_t a = vld1q_f64(lg + k), b = vld1q_f64(lg + k + 2);
            m0 = vbslq_f64(vcgtq_f64(a, m0), a, m0);
            m1 = vbslq_f64(vcgtq_f64(b, m1), b, m1);
          }
          m0 = vbslq_f64(vcgtq_f64(m1, m0), m1, m0);
          mx = std::max(vgetq_lane_f64(m0, 0), vgetq_lane_f64(m0, 1));
        }
      }
      for (; k < K; ++k) mx = std::max(mx, (double)lg[k]);
    }
    {
      const float64x2_t vmx = vdupq_n_f64(mx);
      const float64x2_t inv_ln2 = vdupq_n_f64(EXP_INV_LN2_128);
      const float64x2_t c1 = vdupq_n_f64(EXP_LN2_128_HI);
      const float64x2_t c2 = vdupq_n_f64(EXP_LN2_128_LO);
      const float64x2_t lo_lim = vdupq_n_f64(-708.0);
      const float64x2_t hi_lim = vdupq_n_f64(709.0);
      const float64x2_t k6 = vdupq_n_f64(1.0 / 720.0);
      const float64x2_t k5 = vdupq_n_f64(1.0 / 120.0);
      const float64x2_t k4 = vdupq_n_f64(1.0 / 24.0);
      const float64x2_t k3 = vdupq_n_f64(1.0 / 6.0);
      const float64x2_t k2 = vdupq_n_f64(0.5);
      const float64x2_t cdelta = vdupq_n_f64(EXP_ZIV_DELTA);
      const float64x2_t vtiny = vdupq_n_f64(0x1p-64);
      const int64x2_t mask127 = vdupq_n_s64(127);
      const uint64x2_t bit01 = {1ull, 2ull};
      const uint64x2_t bit23 = {4ull, 8ull};

      uint64_t badLo = 0, badHi = 0;
      int k = 0;
      for (; k + 3 < K; k += 4) {
        float64x2_t x0, x1;
        if constexpr (std::is_same_v<R, float>) {
          float32x4_t f4 = vld1q_f32(lg + k);
          x0 = vsubq_f64(vcvt_f64_f32(vget_low_f32(f4)), vmx);
          x1 = vsubq_f64(vcvt_high_f64_f32(f4), vmx);
        } else {
          x0 = vsubq_f64(vld1q_f64(lg + k), vmx);
          x1 = vsubq_f64(vld1q_f64(lg + k + 2), vmx);
        }

        uint64x2_t rng0 = vandq_u64(vcgtq_f64(x0, lo_lim), vcleq_f64(x0, hi_lim));
        uint64x2_t rng1 = vandq_u64(vcgtq_f64(x1, lo_lim), vcleq_f64(x1, hi_lim));
        float64x2_t xs0 = vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(x0), vandq_u64(rng0, vcageq_f64(x0, vtiny))));
        float64x2_t xs1 = vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(x1), vandq_u64(rng1, vcageq_f64(x1, vtiny))));

        float64x2_t kf0 = vrndnq_f64(vmulq_f64(xs0, inv_ln2));
        float64x2_t kf1 = vrndnq_f64(vmulq_f64(xs1, inv_ln2));
        int64x2_t ki0 = vcvtq_s64_f64(kf0), ki1 = vcvtq_s64_f64(kf1);
        int64x2_t ji0 = vandq_s64(ki0, mask127), ji1 = vandq_s64(ki1, mask127);

        float64x2_t r0 = vfmsq_f64(vfmsq_f64(xs0, kf0, c1), kf0, c2);
        float64x2_t r1 = vfmsq_f64(vfmsq_f64(xs1, kf1, c1), kf1, c2);
        r0 = vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(r0), vcageq_f64(r0, vtiny)));
        r1 = vreinterpretq_f64_u64(vandq_u64(vreinterpretq_u64_f64(r1), vcageq_f64(r1, vtiny)));
        float64x2_t r2_0 = vmulq_f64(r0, r0), r2_1 = vmulq_f64(r1, r1);
        float64x2_t q0_0 = vfmaq_f64(k2, r0, k3), q0_1 = vfmaq_f64(k2, r1, k3);
        float64x2_t q1_0 = vfmaq_f64(vfmaq_f64(k4, r0, k5), r2_0, k6);
        float64x2_t q1_1 = vfmaq_f64(vfmaq_f64(k4, r1, k5), r2_1, k6);
        float64x2_t poly0 = vfmaq_f64(r0, r2_0, vfmaq_f64(q0_0, r2_0, q1_0));
        float64x2_t poly1 = vfmaq_f64(r1, r2_1, vfmaq_f64(q0_1, r2_1, q1_1));

        const int j00 = (int)vgetq_lane_s64(ji0, 0), j01 = (int)vgetq_lane_s64(ji0, 1);
        const int j10 = (int)vgetq_lane_s64(ji1, 0), j11 = (int)vgetq_lane_s64(ji1, 1);
        float64x2_t thi0 = {EXP_T_HI[j00], EXP_T_HI[j01]}, tlo0 = {EXP_T_LO[j00], EXP_T_LO[j01]};
        float64x2_t thi1 = {EXP_T_HI[j10], EXP_T_HI[j11]}, tlo1 = {EXP_T_LO[j10], EXP_T_LO[j11]};

        float64x2_t tail0 = vfmaq_f64(tlo0, thi0, poly0);
        float64x2_t tail1 = vfmaq_f64(tlo1, thi1, poly1);
        float64x2_t d0 = vmulq_f64(thi0, cdelta), d1 = vmulq_f64(thi1, cdelta);
        float64x2_t up0 = vaddq_f64(thi0, vaddq_f64(tail0, d0)), dn0 = vaddq_f64(thi0, vsubq_f64(tail0, d0));
        float64x2_t up1 = vaddq_f64(thi1, vaddq_f64(tail1, d1)), dn1 = vaddq_f64(thi1, vsubq_f64(tail1, d1));

        uint64x2_t ok0 = vandq_u64(rng0, vceqq_f64(up0, dn0));
        uint64x2_t ok1 = vandq_u64(rng1, vceqq_f64(up1, dn1));

        float64x2_t res0 = vreinterpretq_f64_s64(vaddq_s64(vreinterpretq_s64_f64(up0), vshlq_n_s64(vshrq_n_s64(ki0, 7), 52)));
        float64x2_t res1 = vreinterpretq_f64_s64(vaddq_s64(vreinterpretq_s64_f64(up1), vshlq_n_s64(vshrq_n_s64(ki1, 7), 52)));
        vst1q_f64(ex + k, res0);
        vst1q_f64(ex + k + 2, res1);

        uint64x2_t bm = vorrq_u64(vbicq_u64(bit01, ok0), vbicq_u64(bit23, ok1));
        const uint64_t nib = vaddvq_u64(bm);
        if (k < 64) badLo |= (nib << k);
        else badHi |= (nib << (k - 64));
      }
      if constexpr (K_FIXED == 0 || (K_FIXED % 4) != 0) {
        for (; k < K; ++k) ex[k] = std::exp((double)lg[k] - mx);
      }
      while (badLo) { const int idx = ctz64(badLo); badLo &= badLo - 1; ex[idx] = std::exp((double)lg[idx] - mx); }
      if constexpr (K_FIXED == 0 || K_FIXED > 64) {
        while (badHi) { const int idx = ctz64(badHi) + 64; badHi &= badHi - 1; ex[idx] = std::exp((double)lg[idx] - mx); }
      }
    }
  }
#else
  for (int k = 1; k < K; ++k) mx = std::max(mx, (double)lg[k]);
  for (int k = 0; k < K; ++k) ex[k] = std::exp((double)lg[k] - mx);
#endif

  double other = 0;
  for (int k = 0; k < bin; ++k) other += ex[k];
  for (int k = bin + 1; k < K; ++k) other += ex[k];
  const double target = (double)lg[bin] - mx;
  const double z = ex[bin] + other;
  if (g) {
    ex[bin] = -other;
    for (int k = 0; k < K; ++k) g[k] += scale * (ex[k] / z);
  }
  return target == 0 ? std::log1p(other) : std::log(z) - target;
  }
}

#if defined(LF_GRAD_RF3_PLDDT_HOST) && LF_GRAD_RF3_PLDDT_HOST
double crossEntropyFastHost(const float* lg, int K, int bin, double scale, double* g);
double crossEntropyFastHost(const double* lg, int K, int bin, double scale, double* g);
#endif

template <class R, int K_FIXED = 0>
static inline double crossEntropyFast(const R* __restrict__ lg, int K_arg, int bin, double scale, double* __restrict__ g) {
#if defined(LF_GRAD_RF3_PLDDT_HOST) && LF_GRAD_RF3_PLDDT_HOST
  if constexpr (std::is_same_v<R, float> || std::is_same_v<R, double>) {
    return crossEntropyFastHost(lg, K_FIXED > 0 ? K_FIXED : K_arg, bin, scale, g);
  } else {
    return crossEntropyFastImpl<R, K_FIXED>(lg, K_arg, bin, scale, g);
  }
#else
  return crossEntropyFastImpl<R, K_FIXED>(lg, K_arg, bin, scale, g);
#endif
}

template <class R> static inline double distogramLossImpl(const of3::Layout& L, const std::vector<double>& xt, const std::vector<double>& gm,
                                                          const R* logits, int K, double scale, double* g) {
  if (K != 65) { fprintf(stderr, "rf3::distogramLoss: RF3's head has 65 bins, this one %d\n", K); exit(1); }
  if (L.n <= 0) return 0.0;
  std::vector<int> ri; std::vector<char> ok; of3::reps(L, gm, ri, ok);
  std::vector<int> okIdx;
  okIdx.reserve((size_t)L.n);
  for (int i = 0; i < L.n; ++i) {
    if (ok[i] && detail::resolvedXYZ(ri[i], gm, xt)) okIdx.push_back(i);
  }
  const size_t M = okIdx.size();
  const double cnt = (double)M * (double)M;
  const double den = cnt + 1e-4;
  if (M == 0) return 0.0;

  double edges[64];
  for (int k = 0; k < 64; ++k) edges[k] = 2.0 + 20.0 * k / 63;
  constexpr double INV_STEP = 63.0 / 20.0;

  std::vector<double> rx(M), ry(M), rz(M);
  for (size_t u = 0; u < M; ++u) {
    const size_t s = (size_t)ri[(size_t)okIdx[u]] * 3;
    rx[u] = xt[s + 0]; ry[u] = xt[s + 1]; rz[u] = xt[s + 2];
  }
  const double* __restrict__ pRx = rx.data();
  const double* __restrict__ pRy = ry.data();
  const double* __restrict__ pRz = rz.data();

  auto binOfDist = [&](double d) noexcept -> int {
    if (!(d > 2.0)) return 0;
    if (d > 22.0) return 64;
    const double est = (d - 2.0) * INV_STEP;
    int b = est <= 0.0 ? 0 : (est >= 63.0 ? 63 : (int)est);
    while (b < 64 && edges[b] < d) ++b;
    while (b > 0 && !(edges[b - 1] < d)) --b;
    return b;
  };

  const double sc = scale / den;
  if (M < 16) {
    double sum = 0;
    for (size_t u = 0; u < M; ++u) {
      const int i = okIdx[u];
      const double xi = pRx[u], yi = pRy[u], zi = pRz[u];
      const size_t rowBase = (size_t)i * (size_t)L.n;
      for (size_t v = 0; v < M; ++v) {
        const double ex = xi - pRx[v], ey = yi - pRy[v], ez = zi - pRz[v];
        const double d = std::sqrt(ex * ex + ey * ey + ez * ez);
        const size_t ij = rowBase + (size_t)okIdx[v];
        sum += detail::crossEntropyFastImpl<R, 65>(logits + ij * 65, 65, binOfDist(d), sc, g ? g + ij * 65 : nullptr);
      }
    }
    return sum / den;
  }

  // Evaluate disjoint crossEntropy + gradient writes in parallel, then accumulate ceBuf in exact (i, j) order for 0-ULP parity.
  std::vector<double> ceBuf(M * M);
  of3::parallelLossRows(M, [&](size_t u0, size_t u1) {
    for (size_t u = u0; u < u1; ++u) {
      const int i = okIdx[u];
      const double xi = pRx[u], yi = pRy[u], zi = pRz[u];
      const size_t rowBase = (size_t)i * (size_t)L.n;
      double* ceRow = ceBuf.data() + u * M;
      for (size_t v = 0; v < M; ++v) {
        const double ex = xi - pRx[v], ey = yi - pRy[v], ez = zi - pRz[v];
        const double d = std::sqrt(ex * ex + ey * ey + ez * ez);
        const size_t ij = rowBase + (size_t)okIdx[v];
        ceRow[v] = detail::crossEntropyFastImpl<R, 65>(logits + ij * 65, 65, binOfDist(d), sc, g ? g + ij * 65 : nullptr);
      }
    }
  });
  double sum = 0;
  for (size_t uv = 0; uv < M * M; ++uv) sum += ceBuf[uv];
  return sum / den;
}
#if defined(LF_GRAD_RF3_PLDDT_HOST) && LF_GRAD_RF3_PLDDT_HOST
double distogramLossHost(const of3::Layout& L, const std::vector<double>& xt, const std::vector<double>& gm,
                         const float* logits, int K, double scale, double* g);
double distogramLossHost(const of3::Layout& L, const std::vector<double>& xt, const std::vector<double>& gm,
                         const double* logits, int K, double scale, double* g);
#endif

}  // namespace detail

template <class R> inline double distogramLoss(const of3::Layout& L, const std::vector<double>& xt, const std::vector<double>& gm,
                                               const R* logits, int K, double scale, double* g) {
#if defined(LF_GRAD_RF3_PLDDT_HOST) && LF_GRAD_RF3_PLDDT_HOST
  if constexpr (std::is_same_v<R, float> || std::is_same_v<R, double>) {
    return detail::distogramLossHost(L, xt, gm, logits, K, scale, g);
  } else {
    return detail::distogramLossImpl(L, xt, gm, logits, K, scale, g);
  }
#else
  return detail::distogramLossImpl(L, xt, gm, logits, K, scale, g);
#endif
}

// the start the noise is added to (atomworks' featurize_unresolved_residues.py, RF3's pipeline): an unresolved atom of
// a polymer token placed on its token's representative atom - its centre atom (CA, C1') where that is unresolved too;
// then every atom of a token with none resolved on the representative of its chain's nearest resolved token in
// sequence, a tie to the left; a chain with none resolved at 0, as the NaN it had. The resolved atoms are the truth.
inline std::vector<double> noiseStart(const of3::Layout& L, const std::vector<int>& asym, const std::vector<double>& xt,
                                      const std::vector<double>& gm) {
  if (L.n <= 0 || L.dense <= 0) return {};
  const size_t A = L.atoms();
  const double NaN = std::nan("");
  std::vector<double> rf3Start(A * 3, NaN);
  const size_t copyLim = std::min({A, gm.size(), xt.size() / 3});
  for (size_t i = 0; i < copyLim; ++i) {
    if (gm[i] > 0) {
      rf3Start[i * 3 + 0] = xt[i * 3 + 0];
      rf3Start[i * 3 + 1] = xt[i * 3 + 1];
      rf3Start[i * 3 + 2] = xt[i * 3 + 2];
    }
  }
  auto existsAt = [&](size_t i) { return i < L.exists.size() && L.exists[i] != 0; };
  auto gmPos = [&](size_t i) { return i < gm.size() && gm[i] > 0; };
  for (int t = 0; t < L.n; ++t) {
    if ((size_t)t < L.atomized.size() && L.atomized[(size_t)t]) continue;
    bool any = false;
    for (int k = 0; k < L.dense; ++k) {
      const size_t i = (size_t)t * (size_t)L.dense + (size_t)k;
      any = any || (existsAt(i) && !gmPos(i));
    }
    if (!any) continue;
    const int rep = (size_t)t < L.rep.size() ? L.rep[(size_t)t] : -1;
    const int cen = (size_t)t < L.lddtRep.size() ? L.lddtRep[(size_t)t] : -1;
    const int at = (rep >= 0 && (size_t)rep < A && gmPos((size_t)rep)) ? rep : cen;
    const bool validAt = at >= 0 && (size_t)at < A;
    for (int k = 0; k < L.dense; ++k) {
      const size_t i = (size_t)t * (size_t)L.dense + (size_t)k;
      if (existsAt(i) && !gmPos(i)) {
        for (int q = 0; q < 3; ++q) rf3Start[i * 3 + q] = validAt ? rf3Start[(size_t)at * 3 + q] : NaN;
      }
    }
  }

  const int nChainTok = (int)std::min<size_t>((size_t)L.n, asym.size());
  if (nChainTok > 0) {
    detail::FlatIntMap asymToCid;
    asymToCid.init(64);
    std::vector<int> chainCount;
    std::vector<int> tokCid((size_t)nChainTok);
    int lastAsym = 0, lastCid = -1;
    for (int t = 0; t < nChainTok; ++t) {
      const int a = asym[(size_t)t];
      int cid;
      if (lastCid >= 0 && a == lastAsym) {
        cid = lastCid;
      } else {
        if ((chainCount.size() + 1) * 2 >= asymToCid.slots.size()) {
          detail::FlatIntMap grown;
          grown.init((chainCount.size() + 1) * 2);
          for (uint64_t s : asymToCid.slots) {
            if (s != 0ull) {
              bool ins = false;
              grown.findOrInsert((int)(uint32_t)(s >> 32), (int)((uint32_t)s - 1u), ins);
            }
          }
          asymToCid = std::move(grown);
        }
        bool ins = false;
        cid = asymToCid.findOrInsert(a, (int)chainCount.size(), ins);
        if (ins) chainCount.push_back(0);
        lastAsym = a;
        lastCid = cid;
      }
      ++chainCount[(size_t)cid];
      tokCid[(size_t)t] = cid;
    }

    const size_t nC = chainCount.size();
    std::vector<int> cStart(nC, 0), cWrite(nC, 0);
    int off = 0;
    for (size_t c = 0; c < nC; ++c) { cStart[c] = cWrite[c] = off; off += chainCount[c]; }
    std::vector<int> chainToks((size_t)nChainTok);
    for (int t = 0; t < nChainTok; ++t) chainToks[(size_t)cWrite[(size_t)tokCid[(size_t)t]]++] = t;

    std::vector<uint8_t> res;
    std::vector<size_t> yes;
    for (size_t c = 0; c < nC; ++c) {
      const size_t m = (size_t)chainCount[c];
      const int* toks = chainToks.data() + cStart[c];
      res.assign(m, 0);
      yes.clear();
      for (size_t u = 0; u < m; ++u) {
        const size_t base = (size_t)toks[u] * (size_t)L.dense;
        uint8_t ok = 0;
        for (int k = 0; k < L.dense; ++k) {
          if (existsAt(base + (size_t)k) && gmPos(base + (size_t)k)) { ok = 1; break; }
        }
        res[u] = ok;
        if (ok) yes.push_back(u);
      }
      if (yes.size() == m || yes.empty()) continue;

      // Monotonic O(m) two-pointer nearest-resolved sweep preserving strict tie-to-the-left.
      size_t cur = 0;
      for (size_t u = 0; u < m; ++u) {
        if (res[u]) continue;
        while (cur + 1 < yes.size() && yes[cur + 1] <= u) ++cur;
        size_t best = yes[cur];
        const size_t dBest = best > u ? best - u : u - best;
        if (cur + 1 < yes.size()) {
          const size_t dNext = yes[cur + 1] > u ? yes[cur + 1] - u : u - yes[cur + 1];
          if (dNext < dBest) best = yes[cur + 1];
        }
        const int src = (size_t)toks[best] < L.rep.size() ? L.rep[(size_t)toks[best]] : -1;
        const bool validSrc = src >= 0 && (size_t)src < A;
        const size_t base = (size_t)toks[u] * (size_t)L.dense;
        for (int k = 0; k < L.dense; ++k) {
          const size_t i = base + (size_t)k;
          if (existsAt(i)) {
            for (int q = 0; q < 3; ++q) rf3Start[i * 3 + q] = validSrc ? rf3Start[(size_t)src * 3 + q] : NaN;
          }
        }
      }
    }
  }
  for (double& v : rf3Start) if (std::isnan(v)) v = 0;
  return rf3Start;
}

// ---- the confidence losses (af3_confidence_loss.py ConfidenceLoss, its config confidence_loss.yaml: each weight 1,
// pLDDT 50 bins to 1, PAE and PDE 64 bins to 32, resolved 2), on one rollout sample - RF3 pools its D samples' sums
// over their counts, which is each sample's mean averaged while the counts agree (the truth's masks: the same every
// sample), and divides the resolved term by D once more, which is each sample's mean averaged too. bin_values:
// torch.bucketize(v, linspace(w, max - w, n - 1), right=True), w = max / n - the boundaries at or below v
// (pLDDT's in float32, as RF3 computes it - its lDDT a fraction of quarter-counts that lands on its bins' edges, so the
// float rounding decides the bin: torch.linspace's float32 edges exactly - the step in float, (end - start) / (n - 1),
// each edge start + step k (end - step (n - 1 - k) past halfway) in double, then float; all 49 of torch's reproduced)
inline int binOfF(float v, double maxValue, int n) {
  if (n <= 1) return 0;
  const double w = maxValue / n;
  const float a = (float)w, b = (float)(maxValue - w);
  if (n == 2) return a <= v ? 1 : 0;
  const int m = n - 1;
  const float step = (b - a) / (float)(m - 1);
  int bin = 0;
  for (int k = 0; k < m; ++k) {
    const float e = k < m / 2 ? (float)((double)a + (double)step * k) : (float)((double)b - (double)step * (m - 1 - k));
    bin += e <= v;
  }
  return bin;
}
inline int binOf(double v, double maxValue, int n) {
  if (n <= 1) return 0;
  const double w = maxValue / n;
  if (n == 2) return w <= v ? 1 : 0;
  int b = 0; for (int k = 0; k < n - 1; ++k) b += w + (maxValue - 2 * w) * k / (n - 2) <= v;
  return b;
}

// RF3's crop cap (atomworks crop.py resize_crop_info_if_too_many_atoms, max_atoms_in_crop 5000), after either crop and
// with none: past maxAtoms atoms, the tokens nearest the crop's centre atom - a spatial crop's (its centre token's centre
// atom), else the mean of the kept tokens' centres - while their atoms fit. A token's centre its centre atom (CA, C1',
// an atomised token's own); an unresolved one's distance is NaN, which numpy's argsort puts last in an order of its own
// (unstable, by size and platform): here last in crop order - and so, a mean taken over one, every token in crop order.
// keep ascending; atomsIn (optional) the crop's atoms before
inline std::vector<int> capAtoms(const of3::Layout& L, const std::vector<int>& keep, int centre, const std::vector<double>& xt,
                                 const std::vector<double>& gm, int maxAtoms, int* atomsIn = nullptr) {
  const int D = L.dense;
  const size_t K = keep.size();
  std::vector<int> tokAtoms(K, 0);
  int atoms = 0;
  for (size_t k = 0; k < K; ++k) {
    int cnt = 0;
    if (D > 0 && keep[k] >= 0 && keep[k] < L.n) {
      const size_t base = (size_t)keep[k] * (size_t)D;
      for (int q = 0; q < D && base + (size_t)q < L.exists.size(); ++q) cnt += L.exists[base + (size_t)q] ? 1 : 0;
    }
    tokAtoms[k] = cnt;
    atoms += cnt;
  }
  if (atomsIn) *atomsIn = atoms;
  if (atoms <= maxAtoms) return keep;

  auto cAtom = [&](int t) -> int {
    if (t < 0 || t >= L.n) return -1;
    const bool isAtom = (size_t)t < L.atomized.size() && L.atomized[(size_t)t] != 0;
    if (isAtom) return (size_t)t < L.start.size() ? L.start[(size_t)t] : -1;
    return (size_t)t < L.lddtRep.size() ? L.lddtRep[(size_t)t] : -1;
  };
  // Keep missing and non-finite centres on the unresolved path. NaN is not a valid sort key.
  auto resolved = [&](int t) { return detail::resolvedXYZ(cAtom(t), gm, xt); };
  double c[3] = {0, 0, 0}; bool cOk = true;
  if (centre >= 0) {
    if (centre >= L.n || !resolved(centre)) cOk = false;
    else for (int q = 0; q < 3; ++q) c[q] = xt[(size_t)cAtom(centre) * 3 + q];
  } else {
    for (int t : keep) {
      if (!resolved(t)) { cOk = false; break; }
      for (int q = 0; q < 3; ++q) c[q] += xt[(size_t)cAtom(t) * 3 + q] / K;
    }
  }
  std::vector<std::pair<double, size_t>> by(K);
  for (size_t k = 0; k < K; ++k) {
    double d = std::numeric_limits<double>::infinity();
    if (cOk && resolved(keep[k])) {
      const size_t i = (size_t)cAtom(keep[k]) * 3;
      const double dx = xt[i] - c[0], dy = xt[i + 1] - c[1], dz = xt[i + 2] - c[2];
      const double d2 = dx * dx + dy * dy + dz * dz;
      // Keep the usual rounding, but avoid false ties with zero or infinity when squaring loses range.
      d = std::isnormal(d2) ? std::sqrt(d2) : std::hypot(std::hypot(dx, dy), dz);
    }
    by[k] = {d, k};
  }
  std::sort(by.begin(), by.end(), [](const auto& a, const auto& b) {
    return (a.first < b.first) || (a.first == b.first && a.second < b.second);
  });
  std::vector<char> in(K, 0);
  int used = 0;
  for (const auto& [d, k] : by) {
    (void)d;
    const int na = tokAtoms[k];
    if (used + na > maxAtoms) break;
    used += na;
    in[k] = 1;
  }
  std::vector<int> out;
  out.reserve(K);
  for (size_t k = 0; k < K; ++k) if (in[k]) out.push_back(keep[k]);
  return out;
}

// RF2AA's atom frames (atomworks atom_frames.py AddAtomFrames / get_rf2aa_atom_frames), for the atomised tokens: each
// chain's atomised tokens one molecule, its graph their token bonds, nodes and edges in token order; every path of
// three bonded atoms, each oriented first < last, made unique by a Python set - and the set's order is the tie-break
// among equal priorities (sorted() is stable over it), so CPython 3.12's is reproduced here: the tuple's xxHash-style
// hash and the set's open-addressed table (LINEAR_PROBES 9, PERTURB_SHIFT 5, resized at fill*5 >= mask*3 to used*4).
// An atom's frame the first by its two other atoms' element priorities (sorted, FRAME_PRIORITY_TO_ATOM, ATM for an
// element RF2AA does not code) among the paths through it as their centre, else among those it ends; none when it is
// in none. Returns (token, a, b, c) - the tokens of the frame's atoms - for each framed atomised token. Held to
// atomworks' own function (rf3_frames.py) by test-of3loss --frames=.
namespace py312 {
inline uint64_t tupleHash(const std::array<int, 3>& t) {
  const uint64_t P1 = 11400714785074694791ull, P2 = 14029467366897019727ull, P5 = 2870177450012600261ull;
  uint64_t acc = P5;
  for (int v : t) {
    uint64_t lane = (uint64_t)(int64_t)(v == -1 ? -2 : v);
    acc += lane * P2; acc = (acc << 31) | (acc >> 33); acc *= P1;
  }
  acc += (uint64_t)3 ^ (P5 ^ 3527539ull);
  if (acc == ~0ull) return 1546275796ull;
  return acc;
}
// set(list): the distinct items in the set's iteration order
inline std::vector<std::array<int, 3>> setOrder(const std::vector<std::array<int, 3>>& items) {
  struct E { bool used = false; uint64_t h = 0; std::array<int, 3> k{}; };
  std::vector<E> table(8); size_t fill = 0;
  auto insertClean = [](std::vector<E>& tb, const E& e) {
    const size_t mask = tb.size() - 1; size_t perturb = e.h, i = e.h & mask;
    while (true) {
      if (!tb[i].used) { tb[i] = e; return; }
      if (i + 9 <= mask) for (size_t j = 1; j <= 9; ++j) if (!tb[i + j].used) { tb[i + j] = e; return; }
      perturb >>= 5; i = (i * 5 + 1 + perturb) & mask;
    }
  };
  for (const auto& k : items) {
    const uint64_t h = tupleHash(k);
    const size_t mask = table.size() - 1; size_t perturb = h, i = h & mask;
    bool present = false, placed = false;
    while (!present && !placed) {
      const size_t probes = i + 9 <= mask ? 9 : 0;
      for (size_t j = 0; j <= probes; ++j) {
        E& e = table[i + j];
        if (!e.used) { e.used = true; e.h = h; e.k = k; placed = true; break; }
        if (e.h == h && e.k == k) { present = true; break; }
      }
      if (present || placed) break;
      perturb >>= 5; i = (i * 5 + 1 + perturb) & mask;
    }
    if (present) continue;
    if (++fill * 5 < mask * 3) continue;
    size_t size = 8; while (size <= fill * 4) size <<= 1;
    std::vector<E> nt(size);
    for (const auto& e : table) if (e.used) insertClean(nt, e);
    table.swap(nt);
  }
  std::vector<std::array<int, 3>> out;
  out.reserve(fill);
  for (const auto& e : table) if (e.used) out.push_back(e.k);
  return out;
}
}  // namespace py312

// the element's frame priority (z the atomic number, the input's refElement) - O(1) lookup table
inline int framePriority(int z) {
  static constexpr int8_t LUT[93] = {
      46,  // 0: ATM
      46, 46, 44, 41, 16, 12,  8,  4,  0, 46,  // 1..10:  H He Li Be B C N O F Ne
      46, 42, 17, 13,  9,  5,  1, 46, 45, 43,  // 11..20: Na Mg Al Si P S Cl Ar K Ca
      46, 46, 37, 34, 32, 29, 25, 22, 20, 18,  // 21..30: Sc Ti V Cr Mn Fe Co Ni Cu Zn
      46, 46, 10,  6,  2, 46, 46, 46, 40, 46,  // 31..40: Ga Ge As Se Br Kr Rb Sr Y Zr
      46, 35, 46, 30, 26, 23, 46, 46, 46, 14,  // 41..50: Nb Mo Tc Ru Rh Pd Ag Cd In Sn
      11,  7,  3, 46, 46, 46, 46, 46, 28, 46,  // 51..60: Sb Te I Xe Cs Ba La Ce Pr Nd
      46, 46, 46, 46, 39, 46, 46, 46, 46, 46,  // 61..70: Pm Sm Eu Gd Tb Dy Ho Er Tm Yb
      46, 46, 46, 36, 33, 31, 27, 24, 21, 19,  // 71..80: Lu Hf Ta W Re Os Ir Pt Au Hg
      46, 15, 46, 46, 46, 46, 46, 46, 46, 46,  // 81..90: Tl Pb Bi Po At Rn Fr Ra Ac Th
      46, 38                                   // 91..92: Pa U
  };
  return (z >= 1 && z <= 92) ? (int)LUT[z] : 46;
}

// tokens' atomised flags (a ligand's or a modified residue's: one atom a token), asym, element, bond matrix [n * n]
inline std::vector<std::array<int, 4>> atomFrames(int n, int dense, const float* predMask, const int* element, const int* asym,
                                                  const int* isLigand, const int* isMod, const float* bonds) {
  std::vector<std::array<int, 4>> out;
  if (dense < 0) throw std::invalid_argument("rf3::atomFrames: negative dense");
  if (n <= 0) return out;
  if (dense > 0 && (size_t)n > std::numeric_limits<size_t>::max() / (size_t)dense)
    throw std::invalid_argument("rf3::atomFrames: slot count overflow");
  if (!isLigand || !isMod || !asym)
    throw std::invalid_argument("rf3::atomFrames: null token metadata pointer");

  // Group atomised tokens by asym in O(n + C log C) instead of O(C * n).
  detail::FlatIntMap asymMap;
  asymMap.init(64);
  std::vector<int> rawAsym;
  std::vector<std::vector<int>> byChain;
  for (int t = 0; t < n; ++t) {
    if (!(isLigand[t] || isMod[t])) continue;
    if ((rawAsym.size() + 1) * 2 >= asymMap.slots.size()) {
      detail::FlatIntMap grown;
      grown.init((rawAsym.size() + 1) * 2);
      for (size_t i = 0; i < rawAsym.size(); ++i) {
        bool ins = false;
        grown.findOrInsert(rawAsym[i], (int)i, ins);
      }
      asymMap = std::move(grown);
    }
    bool ins = false;
    const int cid = asymMap.findOrInsert(asym[t], (int)rawAsym.size(), ins);
    if (ins) {
      rawAsym.push_back(asym[t]);
      byChain.emplace_back();
    }
    byChain[(size_t)cid].push_back(t);
  }
  if (rawAsym.empty()) return out;
  if (!predMask || !element) throw std::invalid_argument("rf3::atomFrames: null predMask or element pointer");

  std::vector<size_t> cOrder(rawAsym.size());
  for (size_t i = 0; i < cOrder.size(); ++i) cOrder[i] = i;
  std::sort(cOrder.begin(), cOrder.end(), [&](size_t a, size_t b) { return rawAsym[a] < rawAsym[b]; });

  std::vector<int> pri, nodes, bestMid, bestEnd;
  std::vector<std::pair<int, int>> keyMid, keyEnd;
  std::vector<char> seen;
  std::vector<std::array<int, 3>> paths;

  for (size_t ci : cOrder) {
    const auto& toks = byChain[ci];
    const int m = (int)toks.size();
    pri.resize((size_t)m);
    for (int a = 0; a < m; ++a) {
      int live = -1, count = 0;
      const size_t base = (size_t)toks[(size_t)a] * (size_t)dense;
      for (int k = 0; k < dense; ++k) {
        if (predMask[base + (size_t)k] > 0) { live = k; ++count; }
      }
      if (count != 1) { fprintf(stderr, "rf3::atomFrames: token %d, an atomised token of %d atoms\n", toks[(size_t)a], count); exit(1); }
      pri[(size_t)a] = framePriority(element[base + (size_t)live]);
    }
    if (!bonds || m < 3) continue;

    // (networkx: nodes in the order an edge first names them, each node's neighbours in edge order)
    nodes.clear();
    seen.assign((size_t)m, 0);
    std::vector<std::vector<int>> adj((size_t)m);
    for (int a = 0; a < m; ++a) {
      const float* bRow = bonds + (size_t)toks[(size_t)a] * (size_t)n;
      for (int b = a + 1; b < m; ++b) {
        if (!(bRow[toks[(size_t)b]] > 0)) continue;
        if (!seen[(size_t)a]) { seen[(size_t)a] = 1; nodes.push_back(a); }
        if (!seen[(size_t)b]) { seen[(size_t)b] = 1; nodes.push_back(b); }
        adj[(size_t)a].push_back(b);
        adj[(size_t)b].push_back(a);
      }
    }
    paths.clear();
    for (int u : nodes) {
      for (int v : adj[(size_t)u]) {
        for (int w : adj[(size_t)v]) {
          if (w == u) continue;
          paths.push_back(u < w ? std::array<int, 3>{u, v, w} : std::array<int, 3>{w, v, u});
        }
      }
    }
    if (paths.empty()) continue;
    const auto frames = py312::setOrder(paths);

    // Every path {f[0], f[1], f[2]} has 3 distinct vertices, so excluding `a` leaves exactly 2 priorities.
    // Single O(|frames|) pass tracks each atom's best centre-path and endpoint-path with exact first-appearance tie-break.
    bestMid.assign((size_t)m, -1);
    bestEnd.assign((size_t)m, -1);
    keyMid.assign((size_t)m, {INT32_MAX, INT32_MAX});
    keyEnd.assign((size_t)m, {INT32_MAX, INT32_MAX});
    for (int i = 0; i < (int)frames.size(); ++i) {
      const auto& f = frames[(size_t)i];
      const int f0 = f[0], f1 = f[1], f2 = f[2];
      const int p0 = pri[(size_t)f0], p1 = pri[(size_t)f1], p2 = pri[(size_t)f2];
      const std::pair<int, int> km{std::min(p0, p2), std::max(p0, p2)};
      if (km < keyMid[(size_t)f1]) { keyMid[(size_t)f1] = km; bestMid[(size_t)f1] = i; }
      const std::pair<int, int> k0{std::min(p1, p2), std::max(p1, p2)};
      if (k0 < keyEnd[(size_t)f0]) { keyEnd[(size_t)f0] = k0; bestEnd[(size_t)f0] = i; }
      const std::pair<int, int> k2{std::min(p0, p1), std::max(p0, p1)};
      if (k2 < keyEnd[(size_t)f2]) { keyEnd[(size_t)f2] = k2; bestEnd[(size_t)f2] = i; }
    }
    for (int a = 0; a < m; ++a) {
      const int idx = bestMid[(size_t)a] >= 0 ? bestMid[(size_t)a] : bestEnd[(size_t)a];
      if (idx < 0) continue;
      const auto& f = frames[(size_t)idx];
      out.push_back({toks[(size_t)a], toks[(size_t)f[0]], toks[(size_t)f[1]], toks[(size_t)f[2]]});
    }
  }
  return out;
}
// each token's frame (atom_frames.py AddPolymerFrameIndices / AddAtomFrames, frames.py get_frames): three atom slots
// - (N, CA, C), (O4', C1', C2'), or an atomised token's chosen bonded triple (has false where it has none) - and the
// atom every frame expresses (CA, C1', the atomised token's own: the faux atom-36's slot 1)
struct Frames { std::vector<std::array<int, 3>> f; std::vector<char> has; std::vector<int> ca; };
// a cropped example's frames: a polymer token's by atom name ((N, CA, C), (O4', C1', C2')), an atomised token's from
// rf3_frames.py's (token a b c, the crop's token indices - each token's one atom), none otherwise

inline Frames frames(const of3::Layout& L, const int* names, const std::vector<std::array<int, 4>>& lig) {
  if (L.n < 0 || L.dense < 0)
    throw std::invalid_argument("rf3::frames: negative token or dense count");
  const int n = L.n, D = L.dense;
  if (D > 0 && (size_t)n > std::numeric_limits<size_t>::max() / (size_t)D)
    throw std::invalid_argument("rf3::frames: slot count overflow");
  const size_t nSlots = (size_t)n * (size_t)D;
  if (L.atomized.size() < (size_t)n || L.start.size() < (size_t)n ||
      L.protein.size() < (size_t)n || L.exists.size() < nSlots)
    throw std::invalid_argument("rf3::frames: Layout vectors shorter than n / n * dense");
  Frames F; F.f.assign((size_t)std::max(0, n), {-1, -1, -1}); F.has.assign((size_t)std::max(0, n), 0); F.ca.assign((size_t)std::max(0, n), -1);
  constexpr uint32_t kN   = detail::packLit4("N");
  constexpr uint32_t kCA  = detail::packLit4("CA");
  constexpr uint32_t kC   = detail::packLit4("C");
  constexpr uint32_t kO4p = detail::packLit4("O4'");
  constexpr uint32_t kC1p = detail::packLit4("C1'");
  constexpr uint32_t kC2p = detail::packLit4("C2'");

  for (int t = 0; t < n; ++t) {
    if (L.atomized[t]) { F.ca[t] = L.start[t]; continue; }
    const bool prot = L.protein[t];
    const uint32_t w0 = prot ? kN : kO4p;
    const uint32_t w1 = prot ? kCA : kC1p;
    const uint32_t w2 = prot ? kC : kC2p;
    int s0 = -1, s1 = -1, s2 = -1;
    for (int k = 0; k < D; ++k) {
      const size_t i = (size_t)t * (size_t)D + (size_t)k;
      if (!L.exists[i]) continue;
      if (!names) throw std::invalid_argument("rf3::frames: null atom names for existing polymer atom");
      if (names[i * 4 + 3] > 0) {
        // Guard rare 4+ non-zero char edge case identically to baseline string match (none of N/CA/C/O4'/C1'/C2' is 4 chars).
        int nonZero = 0;
        for (int q = 0; q < 4; ++q) nonZero += (names[i * 4 + q] > 0);
        if (nonZero == 4) continue;
      }
      const uint32_t u = detail::packSlotName4(names + i * 4);
      if (s0 < 0 && u == w0) s0 = (int)i;
      if (s1 < 0 && u == w1) s1 = (int)i;
      if (s2 < 0 && u == w2) s2 = (int)i;
    }
    F.ca[t] = s1;
    if (s0 >= 0 && s1 >= 0 && s2 >= 0) {
      F.f[t] = {s0, s1, s2};
      F.has[t] = 1;
    }
  }
  for (const auto& q : lig) {
    if (q[0] < 0 || q[0] >= n || q[1] < 0 || q[1] >= n || q[2] < 0 || q[2] >= n || q[3] < 0 || q[3] >= n) continue;
    const std::array<int, 3> fr = {L.start[q[1]], L.start[q[2]], L.start[q[3]]};
    if (fr[0] >= 0 && fr[1] >= 0 && fr[2] >= 0) { F.f[q[0]] = fr; F.has[q[0]] = 1; }
  }
  return F;
}

// pLDDT: logits [atoms * 50] (by headRow); per atom l, its lDDT over the resolved atoms m of other tokens within 15 A
// in the truth (every type: no 30 A case), thresholds 0.5 / 1 / 2 / 4 as hard steps; over the resolved atoms
#if RF3_PLDDT_HOST_DECL_ONLY
// Single host-C++ definitions for float and double live in grad/rf3loss_host.cpp.
template <class R>
double plddtLoss(const of3::Layout& L, const std::vector<double>& x, const std::vector<double>& xt,
                 const std::vector<double>& gm, const R* logits, int K, double scale, double* g);
#else
template <class R> RF3_PLDDT_API double plddtLoss(const of3::Layout& L, const std::vector<double>& x, const std::vector<double>& xt,
                                                  const std::vector<double>& gm, const R* logits, int K, double scale, double* g) {
  if (K <= 0) return 0.0;
  const size_t A = std::min({L.atoms(), L.exists.size(), gm.size(), x.size() / 3, xt.size() / 3});
  std::vector<size_t> live;
  live.reserve(A);
  for (size_t i = 0; i < A; ++i) if (L.exists[i] && gm[i] > 0) live.push_back(i);
  const size_t M = live.size();
  const double den = (double)M + 1e-6;
  if (M == 0) return 0.0;

  const detail::BinTableF binTab(1.0, K);
  const double sc = scale / den;

  // (in float32 throughout, as RF3 runs it - its cdist and its thresholds - since its quarter-count fractions sit on
  // the bins' edges and a distance's last bit can move an atom a bin: 1 atom of 672 did on the kitchen sink in double)
  // Pre-cast coordinates to float32 once and build an exact 15.0625f 3D CSR voxel grid over finite truth atoms.
  std::vector<float> xtF(M * 3), xF(M * 3);
  std::vector<int> tokOf(M);
  std::vector<uint8_t> xtFin(M, 0);
  bool gridSafe = (M >= 64);
  for (size_t a = 0; a < M; ++a) {
    const size_t sl = live[a];
    tokOf[a] = (int)(sl / (size_t)L.dense);
    const float tx = (float)xt[sl * 3 + 0], ty = (float)xt[sl * 3 + 1], tz = (float)xt[sl * 3 + 2];
    xtF[a * 3 + 0] = tx; xtF[a * 3 + 1] = ty; xtF[a * 3 + 2] = tz;
    xF[a * 3 + 0] = (float)x[sl * 3 + 0]; xF[a * 3 + 1] = (float)x[sl * 3 + 1]; xF[a * 3 + 2] = (float)x[sl * 3 + 2];
    if (std::isfinite(tx) && std::isfinite(ty) && std::isfinite(tz)) {
      xtFin[a] = 1;
      if (!(std::fabs((double)tx) < 1e13 && std::fabs((double)ty) < 1e13 && std::fabs((double)tz) < 1e13)) gridSafe = false;
    }
  }

  if (!gridSafe) {
    return of3::rowsInParallel(M, [&](size_t a0, size_t a1) {
      double part = 0;
      for (size_t a = a0; a < a1; ++a) {
        int q4 = 0, cntI = 0;
        if (xtFin[a]) {
          const int ta = tokOf[a];
          const float tx = xtF[a * 3 + 0], ty = xtF[a * 3 + 1], tz = xtF[a * 3 + 2];
          const float px = xF[a * 3 + 0], py = xF[a * 3 + 1], pz = xF[a * 3 + 2];
          for (size_t b = 0; b < M; ++b) {
            if (ta == tokOf[b] || !xtFin[b]) continue;
            const float ex = tx - xtF[b * 3 + 0], ey = ty - xtF[b * 3 + 1], ez = tz - xtF[b * 3 + 2];
            const float g2 = ex * ex + ey * ey + ez * ez;
            const float dg = std::sqrt(g2);
            if (!(dg < 15.0f)) continue;
            const float fx = px - xF[b * 3 + 0], fy = py - xF[b * 3 + 1], fz = pz - xF[b * 3 + 2];
            const float del = std::fabs(dg - std::sqrt(fx * fx + fy * fy + fz * fz));
            q4 += (del < 4.0f) + (del < 2.0f) + (del < 1.0f) + (del < 0.5f);
            ++cntI;
          }
        }
        const double num = 0.25 * (double)q4, cnt = (double)cntI;
        const int bin = binTab((float)num / ((float)cnt + 1e-6f));
        const size_t hr = L.headRow(live[a]);
        part += K == 50 ? detail::crossEntropyFast<R, 50>(logits + hr * 50, 50, bin, sc, g ? g + hr * 50 : nullptr)
                        : detail::crossEntropyFast(logits + hr * K, K, bin, sc, g ? g + hr * K : nullptr);
      }
      return part;
    }) / den;
  }

  constexpr double INV_CELL = 16.0 / 241.0;  // CELL = 15.0625 A > 15.0 A
  size_t hcap = 64;
  while (hcap < M * 2u + 16u) hcap <<= 1;
  const size_t hmask = hcap - 1;
  std::vector<uint32_t> htab(hcap, 0u);
  std::vector<detail::PlddtVox> buckets;
  buckets.reserve(M / 4 + 16);
  std::vector<int> atomBid(M, -1);

  for (size_t b = 0; b < M; ++b) {
    if (!xtFin[b]) continue;
    const float tx = xtF[b * 3 + 0], ty = xtF[b * 3 + 1], tz = xtF[b * 3 + 2];
    const int64_t cx = (int64_t)std::floor((double)tx * INV_CELL);
    const int64_t cy = (int64_t)std::floor((double)ty * INV_CELL);
    const int64_t cz = (int64_t)std::floor((double)tz * INV_CELL);
    size_t pos = (size_t)detail::hashVoxel(cx, cy, cz) & hmask;
    while (true) {
      const uint32_t slot = htab[pos];
      if (slot == 0u) {
        const int bid = (int)buckets.size();
        htab[pos] = (uint32_t)(bid + 1);
        buckets.push_back({cx, cy, cz, 0, 1, tx, tx, ty, ty, tz, tz});
        atomBid[b] = bid;
        break;
      }
      auto& bk = buckets[(size_t)(slot - 1u)];
      if (bk.cx == cx && bk.cy == cy && bk.cz == cz) {
        ++bk.count;
        if (tx < bk.minX) bk.minX = tx; else if (tx > bk.maxX) bk.maxX = tx;
        if (ty < bk.minY) bk.minY = ty; else if (ty > bk.maxY) bk.maxY = ty;
        if (tz < bk.minZ) bk.minZ = tz; else if (tz > bk.maxZ) bk.maxZ = tz;
        atomBid[b] = (int)(slot - 1u);
        break;
      }
      pos = (pos + 1) & hmask;
    }
  }
  int totalFin = 0;
  for (auto& bk : buckets) { bk.start = totalFin; totalFin += bk.count; bk.count = 0; }

  // Permute finite truth atoms into contiguous SoA arrays in CSR cell order (+16 zeroed tail for masked AVX-512 loads).
  const size_t padFin = (size_t)totalFin + 16u;
  std::vector<float> cTx(padFin, 0.0f), cTy(padFin, 0.0f), cTz(padFin, 0.0f);
  std::vector<float> cPx(padFin, 0.0f), cPy(padFin, 0.0f), cPz(padFin, 0.0f);
  std::vector<int> cTok(padFin, 0);
  std::vector<uint32_t> cIdx((size_t)totalFin);
  for (size_t b = 0; b < M; ++b) {
    const int bid = atomBid[b];
    if (bid >= 0) {
      auto& bk = buckets[(size_t)bid];
      const size_t p = (size_t)(bk.start + bk.count++);
      cTx[p] = xtF[b * 3 + 0]; cTy[p] = xtF[b * 3 + 1]; cTz[p] = xtF[b * 3 + 2];
      cPx[p] = xF[b * 3 + 0];  cPy[p] = xF[b * 3 + 1];  cPz[p] = xF[b * 3 + 2];
      cTok[p] = tokOf[b];
      cIdx[p] = (uint32_t)b;
    }
  }

  // Symmetric half-space voxel pairs (self + 13 forward offsets) with conservative AABB pruning (> 225.5 > 15^2).
  static constexpr int8_t FWD13[13][3] = {
      {0, 0, 1}, {0, 1, -1}, {0, 1, 0}, {0, 1, 1},
      {1, -1, -1}, {1, -1, 0}, {1, -1, 1}, {1, 0, -1}, {1, 0, 0}, {1, 0, 1}, {1, 1, -1}, {1, 1, 0}, {1, 1, 1}
  };
  const size_t nB = buckets.size();
  std::vector<detail::PlddtPairTask> tasks;
  tasks.reserve(nB * 8);
  for (size_t bid = 0; bid < nB; ++bid) {
    const auto& bkA = buckets[bid];
    if (bkA.count > 1) tasks.push_back({(int)bid, (int)bid, (uint64_t)bkA.count * (uint64_t)(bkA.count - 1) / 2});
    for (int d = 0; d < 13; ++d) {
      const int64_t qx = bkA.cx + FWD13[d][0], qy = bkA.cy + FWD13[d][1], qz = bkA.cz + FWD13[d][2];
      size_t pos = (size_t)detail::hashVoxel(qx, qy, qz) & hmask;
      while (true) {
        const uint32_t slot = htab[pos];
        if (slot == 0u) break;
        const int bidB = (int)(slot - 1u);
        const auto& bkB = buckets[(size_t)bidB];
        if (bkB.cx == qx && bkB.cy == qy && bkB.cz == qz) {
          const double ddx = bkA.maxX < bkB.minX ? (double)bkB.minX - bkA.maxX : (bkB.maxX < bkA.minX ? (double)bkA.minX - bkB.maxX : 0.0);
          const double ddy = bkA.maxY < bkB.minY ? (double)bkB.minY - bkA.maxY : (bkB.maxY < bkA.minY ? (double)bkA.minY - bkB.maxY : 0.0);
          const double ddz = bkA.maxZ < bkB.minZ ? (double)bkB.minZ - bkA.maxZ : (bkB.maxZ < bkA.minZ ? (double)bkA.minZ - bkB.maxZ : 0.0);
          if (ddx * ddx + ddy * ddy + ddz * ddz <= 225.5) {
            tasks.push_back({(int)bid, bidB, (uint64_t)bkA.count * (uint64_t)bkB.count});
          }
          break;
        }
        pos = (pos + 1) & hmask;
      }
    }
  }

  const int gridSimd = detail::plddtGridActiveMode();
  std::vector<int> q4Atom(M, 0), cntAtom(M, 0);
  if (!tasks.empty()) {
    const int fmaMode = detail::distSq3FFmaMode();

    uint64_t totalCost = 0;
    for (const auto& t : tasks) totalCost += t.cost;
    const size_t hw = (size_t)std::max(1u, std::thread::hardware_concurrency());
    int W = 1;
    if (gridSimd == 0) {
      // Preserve the baseline scalar worker-count rule when running scalar (including single-file nvcc builds).
      W = totalCost < 20000ull ? 1 : (int)std::min<size_t>(of3::LOSS_THREADS, std::min(hw, tasks.size()));
    } else {
      const uint64_t costPerThread = (gridSimd == 2) ? 1500000ull : 800000ull;
      const size_t wantW = (totalCost < costPerThread) ? 1u : (size_t)((totalCost + costPerThread - 1u) / costPerThread);
      W = (int)std::min<size_t>(of3::LOSS_THREADS, std::min(hw, std::min(tasks.size(), wantW)));
    }
    std::vector<int> q4All((size_t)W * padFin, 0);
    std::vector<int> cntAll((size_t)W * padFin, 0);

    std::vector<size_t> tSplit((size_t)W + 1, 0);
    {
      uint64_t cur = 0;
      size_t idx = 0;
      for (int w = 1; w < W; ++w) {
        const uint64_t target = (totalCost * (uint64_t)w) / (uint64_t)W;
        while (idx < tasks.size() && cur < target) cur += tasks[idx++].cost;
        tSplit[(size_t)w] = idx;
      }
      tSplit[(size_t)W] = tasks.size();
    }

    const detail::PlddtVox* __restrict__ pBuckets = buckets.data();
    const detail::PlddtPairTask* __restrict__ pTasks = tasks.data();
    const float* __restrict__ pTx = cTx.data();
    const float* __restrict__ pTy = cTy.data();
    const float* __restrict__ pTz = cTz.data();
    const float* __restrict__ pPx = cPx.data();
    const float* __restrict__ pPy = cPy.data();
    const float* __restrict__ pPz = cPz.data();
    const int* __restrict__ pTok = cTok.data();
    const int callerRound = (W > 1) ? std::fegetround() : FE_TONEAREST;

    of3::runLossParts(W, [&](int w) {
      if (W > 1 && callerRound != FE_TONEAREST) std::fesetround(callerRound);
      int* __restrict__ q4W = q4All.data() + (size_t)w * padFin;
      int* __restrict__ cntW = cntAll.data() + (size_t)w * padFin;
      detail::dispatchPlddtGridWorker(gridSimd, fmaMode, pBuckets, pTasks, tSplit[(size_t)w], tSplit[(size_t)w + 1],
                                      pTx, pTy, pTz, pPx, pPy, pPz, pTok, q4W, cntW);
    });

    if (W == 1) {
      for (int p = 0; p < totalFin; ++p) {
        const uint32_t a = cIdx[(size_t)p];
        q4Atom[a] = q4All[(size_t)p];
        cntAtom[a] = cntAll[(size_t)p];
      }
    } else {
      for (int p = 0; p < totalFin; ++p) {
        int qSum = 0, cSum = 0;
        for (int w = 0; w < W; ++w) {
          qSum += q4All[(size_t)w * padFin + (size_t)p];
          cSum += cntAll[(size_t)w * padFin + (size_t)p];
        }
        const uint32_t a = cIdx[(size_t)p];
        q4Atom[a] = qSum;
        cntAtom[a] = cSum;
      }
    }
  }

  auto evalChunk = [&](size_t a0, size_t a1) {
    double part = 0;
    for (size_t a = a0; a < a1; ++a) {
      // Exact dyadic quarter-integer sum (0.25 * q4) has 0 rounding error in IEEE-754 double regardless of pair visit order.
      const double num = 0.25 * (double)q4Atom[a], cnt = (double)cntAtom[a];
      const int bin = binTab((float)num / ((float)cnt + 1e-6f));
      const size_t hr = L.headRow(live[a]);
      part += K == 50 ? detail::crossEntropyFastImpl<R, 50>(logits + hr * 50, 50, bin, sc, g ? g + hr * 50 : nullptr)
                      : detail::crossEntropyFastImpl(logits + hr * K, K, bin, sc, g ? g + hr * K : nullptr);
    }
    return part;
  };
  // Preserve the baseline M < 1024 serial-tail cutoff on the scalar path; SIMD paths amortize wider chunks.
  if (M < (gridSimd == 0 ? size_t(1024) : size_t(16384))) {
    // Preserve exact rowsInParallel(M, ...) chunk reduction order on 1 thread to avoid a second thread spawn.
    const int T = (int)std::min<size_t>(of3::LOSS_THREADS, std::max<size_t>(M, 1));
    double sum = 0;
    for (int t = 0; t < T; ++t) sum += evalChunk(M * (size_t)t / (size_t)T, M * (size_t)(t + 1) / (size_t)T);
    return sum / den;
  }
  return of3::rowsInParallel(M, evalChunk) / den;
}
#endif  // RF3_PLDDT_HOST_DECL_ONLY

// experimentally resolved: logits [atoms * 2] over every real atom
namespace detail {
template <class R> static inline double resolvedLossImpl(const of3::Layout& L, const std::vector<double>& gm, const R* logits, double scale, double* g) {
  const size_t A = std::min({L.atoms(), L.exists.size(), gm.size()});
  size_t M = 0;
  for (size_t i = 0; i < A; ++i) M += (size_t)(L.exists[i] != 0);
  const double den = (double)M + 1e-6;
  if (M == 0) return 0.0;
  const double sc = scale / den;
  if (M < 65536) {
    double sum = 0;
    for (size_t i = 0; i < A; ++i) {
      if (L.exists[i]) {
        const size_t hr = L.headRow(i) * 2;
        sum += detail::crossEntropyFastImpl<R, 2>(logits + hr, 2, gm[i] > 0 ? 1 : 0, sc, g ? g + hr : nullptr);
      }
    }
    return sum / den;
  }
  std::vector<size_t> live;
  live.reserve(M);
  for (size_t i = 0; i < A; ++i) if (L.exists[i]) live.push_back(i);
  std::vector<double> ceBuf(M);
  of3::parallelLossRows(M, [&](size_t u0, size_t u1) {
    for (size_t u = u0; u < u1; ++u) {
      const size_t i = live[u];
      const size_t hr = L.headRow(i) * 2;
      ceBuf[u] = detail::crossEntropyFastImpl<R, 2>(logits + hr, 2, gm[i] > 0 ? 1 : 0, sc, g ? g + hr : nullptr);
    }
  });
  double sum = 0;
  for (size_t u = 0; u < M; ++u) sum += ceBuf[u];
  return sum / den;
}
#if defined(LF_GRAD_RF3_PLDDT_HOST) && LF_GRAD_RF3_PLDDT_HOST
double resolvedLossHost(const of3::Layout& L, const std::vector<double>& gm, const float* logits, double scale, double* g);
double resolvedLossHost(const of3::Layout& L, const std::vector<double>& gm, const double* logits, double scale, double* g);
#endif
}  // namespace detail

template <class R> inline double resolvedLoss(const of3::Layout& L, const std::vector<double>& gm, const R* logits, double scale, double* g) {
#if defined(LF_GRAD_RF3_PLDDT_HOST) && LF_GRAD_RF3_PLDDT_HOST
  if constexpr (std::is_same_v<R, float> || std::is_same_v<R, double>) {
    return detail::resolvedLossHost(L, gm, logits, scale, g);
  } else {
    return detail::resolvedLossImpl(L, gm, logits, scale, g);
  }
#else
  return detail::resolvedLossImpl(L, gm, logits, scale, g);
#endif
}

// PDE: logits [n * n * K] over the representative atoms both resolved, the diagonal too
namespace detail {
template <class R> static inline double pdeLossImpl(const of3::Layout& L, const std::vector<double>& x, const std::vector<double>& xt,
                                                    const std::vector<double>& gm, const R* logits, int K, double scale, double* g) {
  if (L.n <= 0 || K <= 0) return 0.0;
  std::vector<int> ri; std::vector<char> ok; of3::reps(L, gm, ri, ok);
  std::vector<int> okIdx;
  okIdx.reserve((size_t)L.n);
  for (int i = 0; i < L.n; ++i) {
    if (ok[i] && detail::resolvedXYZ(ri[i], gm, xt) && detail::finiteXYZ(x, (size_t)ri[i])) okIdx.push_back(i);
  }
  const size_t M = okIdx.size();
  const double cnt = (double)M * (double)M;
  const double den = cnt + 1e-6;
  if (M == 0) return 0.0;

  const detail::BinTableD binTab(32.0, K);
  std::vector<double> tX(M), tY(M), tZ(M), pX(M), pY(M), pZ(M);
  for (size_t u = 0; u < M; ++u) {
    const size_t s = (size_t)ri[(size_t)okIdx[u]] * 3;
    tX[u] = xt[s + 0]; tY[u] = xt[s + 1]; tZ[u] = xt[s + 2];
    pX[u] = x[s + 0];  pY[u] = x[s + 1];  pZ[u] = x[s + 2];
  }
  const double* __restrict__ ptX = tX.data();
  const double* __restrict__ ptY = tY.data();
  const double* __restrict__ ptZ = tZ.data();
  const double* __restrict__ ppX = pX.data();
  const double* __restrict__ ppY = pY.data();
  const double* __restrict__ ppZ = pZ.data();

  const double sc = scale / den;
  auto evalRow = [&](size_t u, double* ceRow, double* sumPtr) {
    const int i = okIdx[u];
    const double txi = ptX[u], tyi = ptY[u], tzi = ptZ[u];
    const double pxi = ppX[u], pyi = ppY[u], pzi = ppZ[u];
    const size_t rowBase = (size_t)i * (size_t)L.n;
    if (K == 64) {
      for (size_t v = 0; v < M; ++v) {
        const double ex = txi - ptX[v], ey = tyi - ptY[v], ez = tzi - ptZ[v];
        const double fx = pxi - ppX[v], fy = pyi - ppY[v], fz = pzi - ppZ[v];
        const double gd = detail::safeNorm3(ex, ey, ez);
        const double pd = detail::safeNorm3(fx, fy, fz);
        const size_t ij = rowBase + (size_t)okIdx[v];
        const double ce = detail::crossEntropyFastImpl<R, 64>(logits + ij * 64, 64, binTab(std::fabs(gd - pd)),
                                                              sc, g ? g + ij * 64 : nullptr);
        if (ceRow) ceRow[v] = ce;
        else *sumPtr += ce;
      }
    } else {
      for (size_t v = 0; v < M; ++v) {
        const double ex = txi - ptX[v], ey = tyi - ptY[v], ez = tzi - ptZ[v];
        const double fx = pxi - ppX[v], fy = pyi - ppY[v], fz = pzi - ppZ[v];
        const double gd = detail::safeNorm3(ex, ey, ez);
        const double pd = detail::safeNorm3(fx, fy, fz);
        const size_t ij = rowBase + (size_t)okIdx[v];
        const double ce = detail::crossEntropyFastImpl(logits + ij * K, K, binTab(std::fabs(gd - pd)),
                                                       sc, g ? g + ij * K : nullptr);
        if (ceRow) ceRow[v] = ce;
        else *sumPtr += ce;
      }
    }
  };

  if (M < 16) {
    double sum = 0;
    for (size_t u = 0; u < M; ++u) evalRow(u, nullptr, &sum);
    return sum / den;
  }

  std::vector<double> ceBuf(M * M);
  of3::parallelLossRows(M, [&](size_t u0, size_t u1) {
    for (size_t u = u0; u < u1; ++u) evalRow(u, ceBuf.data() + u * M, nullptr);
  });
  double sum = 0;
  for (size_t uv = 0; uv < M * M; ++uv) sum += ceBuf[uv];
  return sum / den;
}
#if defined(LF_GRAD_RF3_PLDDT_HOST) && LF_GRAD_RF3_PLDDT_HOST
double pdeLossHost(const of3::Layout& L, const std::vector<double>& x, const std::vector<double>& xt,
                   const std::vector<double>& gm, const float* logits, int K, double scale, double* g);
double pdeLossHost(const of3::Layout& L, const std::vector<double>& x, const std::vector<double>& xt,
                   const std::vector<double>& gm, const double* logits, int K, double scale, double* g);
#endif
}  // namespace detail

template <class R> inline double pdeLoss(const of3::Layout& L, const std::vector<double>& x, const std::vector<double>& xt,
                                         const std::vector<double>& gm, const R* logits, int K, double scale, double* g) {
#if defined(LF_GRAD_RF3_PLDDT_HOST) && LF_GRAD_RF3_PLDDT_HOST
  if constexpr (std::is_same_v<R, float> || std::is_same_v<R, double>) {
    return detail::pdeLossHost(L, x, xt, gm, logits, K, scale, g);
  } else {
    return detail::pdeLossImpl(L, x, xt, gm, logits, K, scale, g);
  }
#else
  return detail::pdeLossImpl(L, x, xt, gm, logits, K, scale, g);
#endif
}

// frames.py rigid_from_3_points (RF2's: Gram-Schmidt on C - CA and N - CA, then a turn about e3 that puts the N-CA-C
// angle at its ideal, cos -0.3616 - the protein's, for every frame, as the PAE calls it without is_na), eps 1e-4
inline void rigidFrom3(const double* N, const double* Ca, const double* C, double Rm[3][3]) {
  const double eps = 1e-4;
  double v1[3], v2[3], n1 = 0, n2 = 0;
  for (int q = 0; q < 3; ++q) { v1[q] = C[q] - Ca[q]; v2[q] = N[q] - Ca[q]; n1 += v1[q] * v1[q]; n2 += v2[q] * v2[q]; }
  double e1[3], u2[3], e2[3], e3[3], d = 0, nu = 0;
  if (!std::isfinite(n1)) {
    const double m1 = std::max(std::fabs(v1[0]), std::max(std::fabs(v1[1]), std::fabs(v1[2])));
    if (m1 > 0.0 && std::isfinite(m1)) {
      const double s0 = v1[0] / m1, s1 = v1[1] / m1, s2 = v1[2] / m1;
      const double sn = std::sqrt(s0 * s0 + s1 * s1 + s2 * s2);
      e1[0] = s0 / sn; e1[1] = s1 / sn; e1[2] = s2 / sn;
    } else {
      n1 = std::sqrt(n1);
      for (int q = 0; q < 3; ++q) e1[q] = v1[q] / (n1 + eps);
    }
  } else {
    n1 = std::sqrt(n1);
    for (int q = 0; q < 3; ++q) e1[q] = v1[q] / (n1 + eps);
  }
  double v2s[3] = {v2[0], v2[1], v2[2]};
  double s2m = 1.0;
  if (!std::isfinite(n2)) {
    const double m2 = std::max(std::fabs(v2[0]), std::max(std::fabs(v2[1]), std::fabs(v2[2])));
    if (m2 > 0.0 && std::isfinite(m2)) {
      s2m = m2;
      for (int q = 0; q < 3; ++q) v2s[q] = v2[q] / m2;
      n2 = std::sqrt(v2s[0] * v2s[0] + v2s[1] * v2s[1] + v2s[2] * v2s[2]);
    } else {
      n2 = std::sqrt(n2);
    }
  } else {
    n2 = std::sqrt(n2);
  }
  for (int q = 0; q < 3; ++q) d += e1[q] * v2s[q];
  for (int q = 0; q < 3; ++q) { u2[q] = v2s[q] - d * e1[q]; nu += u2[q] * u2[q]; }
  // Scaling the second vector can leave a perfectly ordinary orthogonal
  // component smaller than sqrt(DBL_MIN). Keep its norm in the scaled units.
  nu = s2m != 1.0 && nu < std::numeric_limits<double>::min()
         ? std::hypot(std::hypot(u2[0], u2[1]), u2[2]) : std::sqrt(nu);
  const double eps2 = (s2m == 1.0) ? eps : (eps / s2m);
  for (int q = 0; q < 3; ++q) e2[q] = u2[q] / (nu + eps2);
  e3[0] = e1[1] * e2[2] - e1[2] * e2[1]; e3[1] = e1[2] * e2[0] - e1[0] * e2[2]; e3[2] = e1[0] * e2[1] - e1[1] * e2[0];
  double cosref = 0; for (int q = 0; q < 3; ++q) cosref += e1[q] * v2s[q] / (n2 + eps2);
  const double costgt = -0.3616;
  const double cos2del = std::min(1.0, std::max(-1.0, cosref * costgt + std::sqrt((1 - cosref * cosref) * (1 - costgt * costgt) + eps)));
  const double cosdel = std::sqrt(0.5 * (1 + cos2del) + eps);
  const double sg = costgt - cosref > 0 ? 1.0 : costgt - cosref < 0 ? -1.0 : 0.0;
  const double sindel = sg * std::sqrt(1 - 0.5 * (1 + cos2del) + eps);
  const double B[3][3] = {{e1[0], e2[0], e3[0]}, {e1[1], e2[1], e3[1]}, {e1[2], e2[2], e3[2]}};
  const double P[3][3] = {{cosdel, -sindel, 0}, {sindel, cosdel, 0}, {0, 0, 1}};
  for (int i = 0; i < 3; ++i) for (int k = 0; k < 3; ++k) { Rm[i][k] = 0; for (int j = 0; j < 3; ++j) Rm[i][k] += B[i][j] * P[j][k]; }
}

// PAE: logits [n * n * K], i the frame token; token j's frame-slot-1 atom in frame i, R^T (x_j - x_mid), the error
// sqrt(|e|^2 + 1e-4) between the prediction's and the truth's; a pair counts where i's three frame atoms and j's atom
// are resolved
namespace detail {
template <class R> static inline double paeLossImpl(const Frames& F, int n, const std::vector<double>& x, const std::vector<double>& xt,
                                                    const std::vector<double>& gm, const R* logits, int K, double scale, double* g) {
  if (n <= 0 || K <= 0) return 0.0;
  // Exclude unusable frames and targets before counting pairs. A NaN error would land in bin zero.
  auto usable = [&](int a) { return detail::resolvedXYZ(a, gm, xt) && detail::finiteXYZ(x, (size_t)a); };
  std::vector<int> fiIdx, tjIdx;
  fiIdx.reserve((size_t)n);
  tjIdx.reserve((size_t)n);
  for (int t = 0; t < n; ++t) {
    if ((size_t)t < F.has.size() && (size_t)t < F.f.size() && F.has[t] &&
        usable(F.f[t][0]) && usable(F.f[t][1]) && usable(F.f[t][2])) {
      fiIdx.push_back(t);
    }
    if ((size_t)t < F.ca.size() && usable(F.ca[t])) {
      tjIdx.push_back(t);
    }
  }
  const size_t Mi = fiIdx.size(), Mj = tjIdx.size();
  const double cnt = (double)Mi * (double)Mj;
  const double den = cnt + 1e-6;
  if (Mi == 0 || Mj == 0) return 0.0;

  const detail::BinTableD binTab(32.0, K);
  const double sc = scale / den;

  std::vector<double> pX(Mj), pY(Mj), pZ(Mj), tX(Mj), tY(Mj), tZ(Mj);
  for (size_t v = 0; v < Mj; ++v) {
    const size_t c = (size_t)F.ca[(size_t)tjIdx[v]] * 3;
    pX[v] = x[c + 0];  pY[v] = x[c + 1];  pZ[v] = x[c + 2];
    tX[v] = xt[c + 0]; tY[v] = xt[c + 1]; tZ[v] = xt[c + 2];
  }
  const double* __restrict__ ppX = pX.data();
  const double* __restrict__ ppY = pY.data();
  const double* __restrict__ ppZ = pZ.data();
  const double* __restrict__ ptX = tX.data();
  const double* __restrict__ ptY = tY.data();
  const double* __restrict__ ptZ = tZ.data();

  auto evalRow = [&](size_t u, double* ceRow, double* sumPtr) {
    const int i = fiIdx[u];
    double Rp[3][3], Rt[3][3];
    rigidFrom3(&x[(size_t)F.f[i][0] * 3], &x[(size_t)F.f[i][1] * 3], &x[(size_t)F.f[i][2] * 3], Rp);
    rigidFrom3(&xt[(size_t)F.f[i][0] * 3], &xt[(size_t)F.f[i][1] * 3], &xt[(size_t)F.f[i][2] * 3], Rt);
    const size_t o = (size_t)F.f[i][1] * 3;
    const double ox0 = x[o], ox1 = x[o + 1], ox2 = x[o + 2];
    const double ot0 = xt[o], ot1 = xt[o + 1], ot2 = xt[o + 2];
    const double rp00 = Rp[0][0], rp10 = Rp[1][0], rp20 = Rp[2][0];
    const double rp01 = Rp[0][1], rp11 = Rp[1][1], rp21 = Rp[2][1];
    const double rp02 = Rp[0][2], rp12 = Rp[1][2], rp22 = Rp[2][2];
    const double rt00 = Rt[0][0], rt10 = Rt[1][0], rt20 = Rt[2][0];
    const double rt01 = Rt[0][1], rt11 = Rt[1][1], rt21 = Rt[2][1];
    const double rt02 = Rt[0][2], rt12 = Rt[1][2], rt22 = Rt[2][2];
    const size_t rowBase = (size_t)i * (size_t)n;
    auto pairErr = [&](size_t v) noexcept -> double {
      const double dx0 = ppX[v] - ox0, dx1 = ppY[v] - ox1, dx2 = ppZ[v] - ox2;
      const double dt0 = ptX[v] - ot0, dt1 = ptY[v] - ot1, dt2 = ptZ[v] - ot2;
      const double a0 = rp00 * dx0 + rp10 * dx1 + rp20 * dx2, b0 = rt00 * dt0 + rt10 * dt1 + rt20 * dt2;
      const double a1 = rp01 * dx0 + rp11 * dx1 + rp21 * dx2, b1 = rt01 * dt0 + rt11 * dt1 + rt21 * dt2;
      const double a2 = rp02 * dx0 + rp12 * dx1 + rp22 * dx2, b2 = rt02 * dt0 + rt12 * dt1 + rt22 * dt2;
      const double d0 = a0 - b0, d1 = a1 - b1, d2 = a2 - b2;
      const double sq = d0 * d0 + d1 * d1 + d2 * d2 + 1e-4;
      return std::isfinite(sq) ? std::sqrt(sq) : detail::safeNorm3(d0, d1, d2);
    };
    if (K == 64) {
      for (size_t v = 0; v < Mj; ++v) {
        const size_t ij = rowBase + (size_t)tjIdx[v];
        const double ce = detail::crossEntropyFastImpl<R, 64>(logits + ij * 64, 64, binTab(pairErr(v)), sc, g ? g + ij * 64 : nullptr);
        if (ceRow) ceRow[v] = ce;
        else *sumPtr += ce;
      }
    } else {
      for (size_t v = 0; v < Mj; ++v) {
        const size_t ij = rowBase + (size_t)tjIdx[v];
        const double ce = detail::crossEntropyFastImpl(logits + ij * K, K, binTab(pairErr(v)), sc, g ? g + ij * K : nullptr);
        if (ceRow) ceRow[v] = ce;
        else *sumPtr += ce;
      }
    }
  };

  if (Mi < 16) {
    double sum = 0;
    for (size_t u = 0; u < Mi; ++u) evalRow(u, nullptr, &sum);
    return sum / den;
  }

  std::vector<double> ceBuf(Mi * Mj);
  of3::parallelLossRows(Mi, [&](size_t u0, size_t u1) {
    for (size_t u = u0; u < u1; ++u) evalRow(u, ceBuf.data() + u * Mj, nullptr);
  });
  double sum = 0;
  for (size_t uv = 0; uv < Mi * Mj; ++uv) sum += ceBuf[uv];
  return sum / den;
}
#if defined(LF_GRAD_RF3_PLDDT_HOST) && LF_GRAD_RF3_PLDDT_HOST
double paeLossHost(const Frames& F, int n, const std::vector<double>& x, const std::vector<double>& xt,
                   const std::vector<double>& gm, const float* logits, int K, double scale, double* g);
double paeLossHost(const Frames& F, int n, const std::vector<double>& x, const std::vector<double>& xt,
                   const std::vector<double>& gm, const double* logits, int K, double scale, double* g);
#endif
}  // namespace detail

template <class R> inline double paeLoss(const Frames& F, int n, const std::vector<double>& x, const std::vector<double>& xt,
                                         const std::vector<double>& gm, const R* logits, int K, double scale, double* g) {
#if defined(LF_GRAD_RF3_PLDDT_HOST) && LF_GRAD_RF3_PLDDT_HOST
  if constexpr (std::is_same_v<R, float> || std::is_same_v<R, double>) {
    return detail::paeLossHost(F, n, x, xt, gm, logits, K, scale, g);
  } else {
    return detail::paeLossImpl(F, n, x, xt, gm, logits, K, scale, g);
  }
#else
  return detail::paeLossImpl(F, n, x, xt, gm, logits, K, scale, g);
#endif
}

}  // namespace rf3

#undef RF3_PLDDT_HOST_DECL_ONLY
#undef RF3_PLDDT_API

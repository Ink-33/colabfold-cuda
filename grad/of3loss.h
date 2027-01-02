// OpenFold3's training losses (openfold3/core/loss: diffusion.py, distogram.py, confidence.py), on the host in float64:
// each one's value and its gradient - into the atom positions for the diffusion terms (the alignment and every
// target detached, as there), into the logits for the cross entropies. The layout is the trainer's dense one,
// [tokens][dense] slots, and an atom is a slot whose `exists` is set (the batch's predDenseAtomMask).
//
// What each follows, by OpenFold3 function:
//   mse_loss            AF3 eq. 3: the truth weighted-rigid-aligned onto the prediction (Algorithm 28, weights
//                       1 + 5 DNA + 5 RNA + 10 ligand), 1/3 sum w |x - x_gt|^2 over the resolved atoms / their COUNT
//   bond_loss           AF3 eq. 5: every atom pair of a token pair (ligand i, polymer j) the token bonds join, the
//                       squared difference of their distances, a mean over the pairs
//   smooth_lddt_loss    Algorithm 27: atom pairs l != m both resolved, cutoff 30 A where l is a nucleotide's, else 15
//   diffusion_loss      (t^2 + sd^2) / (t sd)^2 (w_mse mse + w_bond bond) + w_lddt smooth_lddt
//   distogram           64 bins over [2, 22] by nearest centre, representative atoms (CB, CA for glycine, C4 for a
//                       purine, C2 a pyrimidine, an atomised token's own atom), every pair of resolved ones
//   all_atom_plddt_loss each resolved atom's LDDT against the resolved CA / C1' of standard polymer tokens, l != m,
//                       cutoff by m's type (15 protein, 30 nucleotide); an atom with none reads 0; 50 bins on [0, 1]
//   pde_loss            |d - d_gt| of the representative atoms, pairs both resolved in the truth, 64 bins on [0, 32]
//   pae_loss            Algorithm 30 over the token frames (N CA C; C3' C1' C4'; an atomised token's two nearest
//                       same-chain atoms, the angle between 25 and 155 degrees), valid in both structures
//   experimentally_resolved  2 bins a slot, the truth's resolved flag, every existing atom
#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <exception>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>
#include <cfenv>
#include <type_traits>
#if !(defined(LF_GRAD_OF3_LOSS_HOST) && LF_GRAD_OF3_LOSS_HOST && !defined(LF_GRAD_OF3_LOSS_HOST_IMPL))
#if !defined(__CUDACC__) && (defined(__x86_64__) || defined(_M_X64))
#include <immintrin.h>
#if defined(_MSC_VER)
#include <intrin.h>
#endif
#endif
#if !defined(__CUDACC__) && defined(__x86_64__) && \
    ((defined(__GNUC__) && !defined(__clang__)) || (defined(__clang__) && __clang_major__ >= 10))
#define OF3_X86_RUNTIME_AVX2 1
#else
#define OF3_X86_RUNTIME_AVX2 0
#endif
#if OF3_X86_RUNTIME_AVX2 && \
    ((defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 9) || (defined(__clang__) && __clang_major__ >= 10))
#define OF3_X86_RUNTIME_AVX512 1
#else
#define OF3_X86_RUNTIME_AVX512 0
#endif
#if defined(__GLIBC__) || defined(__APPLE__)
#define OF3_ZIV_EXP_OK 1
#else
#define OF3_ZIV_EXP_OK 0
#endif
#endif

namespace of3 {

constexpr double EPS = 1e-8;
// a count OpenFold3 sums in float32 (`torch.sum(mask, dtype=torch.float32) + eps`): there the eps is below the
// count's precision and vanishes - the bond loss over one bonded pair shows it at 1e-8
inline double den32(double count) { return (double)((float)count + 1e-8f); }
constexpr int LOSS_THREADS = 16;

// Keep the original part boundaries even if the host cannot start all helpers.
// A part may add directly to gradients, so never re-run a started part.
template <class F>
inline void runLossParts(int count, const F& fn) {
  if (count <= 1) { fn(0); return; }
  std::vector<std::exception_ptr> errors((size_t)count);
  std::vector<std::thread> th;
  th.reserve((size_t)(count - 1));
  auto run = [&](int t) noexcept {
    try { fn(t); }
    catch (...) { errors[(size_t)t] = std::current_exception(); }
  };
  int next = 1;
  for (; next < count; ++next) {
    // The catch covers thread construction only. Work errors propagate below.
    try { th.emplace_back(run, next); }
    catch (...) { break; }
  }
  run(0);
  for (; next < count; ++next) run(next);
  for (auto& h : th) h.join();
  for (const auto& e : errors) if (e) std::rethrow_exception(e);
}

// For disjoint writes with no per-part reduction, cap the team at hardware concurrency.
template <class F>
inline void parallelLossRows(size_t n, const F& fn) {
  const size_t hw = (size_t)std::max(1u, std::thread::hardware_concurrency());
  const int T = (int)std::min<size_t>(LOSS_THREADS, std::min(hw, std::max<size_t>(n, 1)));
  runLossParts(T, [&](int t) { fn(n * (size_t)t / T, n * (size_t)(t + 1) / T); });
}

// Fixed contiguous parts and reduction order keep the sum independent of the machine.
inline double rowsInParallel(size_t n, const std::function<double(size_t, size_t)>& f) {
  const int T = (int)std::min<size_t>(LOSS_THREADS, std::max<size_t>(n, 1));
  const size_t hw = (size_t)std::max(1u, std::thread::hardware_concurrency());
  const int W = (int)std::min<size_t>(T, hw);
  std::vector<double> part((size_t)T, 0.0);
  auto runWorker = [&](int w) {
    for (int t = w; t < T; t += W) {
      part[(size_t)t] = f(n * (size_t)t / (size_t)T, n * (size_t)(t + 1) / (size_t)T);
    }
  };
  runLossParts(W, runWorker);
  double sum = 0;
  for (double v : part) sum += v;
  return sum;
}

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
      lenOut = -1;
      return 0u;
    }
    if (ch > 0) {
      u |= (uint32_t)(uint8_t)(char)(ch + 32) << (len * 8);
      ++len;
    }
  }
  lenOut = len;
  return u;
}

static inline void evalLddt4(double del, double& eOut, double& deOut) noexcept {
  double e = 0.0, de = 0.0;
  for (double c : {0.5, 1.0, 2.0, 4.0}) {
    const double s = 1.0 / (1.0 + std::exp(-(c - del)));
    e += s / 4.0;
    de -= s * (1.0 - s) / 4.0;
  }
  eOut = e;
  deOut = de;
}

#if !(defined(LF_GRAD_OF3_LOSS_HOST) && LF_GRAD_OF3_LOSS_HOST && !defined(LF_GRAD_OF3_LOSS_HOST_IMPL))
static constexpr double EXP_INV_LN2_128 = 184.66496523378731618097;
static constexpr double EXP_LN2_128_HI = 0x1.62e42fefa39efp-8;
static constexpr double EXP_LN2_128_LO = 0x1.abc9e3b39803fp-63;
#if defined(__GLIBC__)
// Double-double Ziv residual thresholds matching glibc >= 2.27 (<= 0.502 ULP max error):
// 0.94 * 2^-53 = 0.47 ULP on [1, 2) and 0.94 * 2^-54 on [0.5, 1), leaving >15x safety margin.
static constexpr double EXP_ZIV_THR_GE1 = 0.94 * 0x1p-53;
static constexpr double EXP_ZIV_THR_LT1 = 0.94 * 0x1p-54;
#else
static constexpr double EXP_ZIV_THR_GE1 = 0.90 * 0x1p-53;
static constexpr double EXP_ZIV_THR_LT1 = 0.90 * 0x1p-54;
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

static inline bool isRoundNearest() noexcept {
#if !defined(__CUDACC__) && (defined(__x86_64__) || defined(_M_X64))
  return (_mm_getcsr() & _MM_ROUND_MASK) == _MM_ROUND_NEAREST;
#else
  return std::fegetround() == FE_TONEAREST;
#endif
}

static inline int hwSimdExpMode() noexcept {
#if OF3_ZIV_EXP_OK && !defined(__CUDACC__)
#if defined(__AVX512F__)
  return 2;
#elif OF3_X86_RUNTIME_AVX512
  static const int mode = __builtin_cpu_supports("avx512f") ? 2 :
                          (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) ? 1 : 0;
  return mode;
#elif defined(__AVX2__) && defined(__FMA__)
  return 1;
#elif OF3_X86_RUNTIME_AVX2
  static const int mode = (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma")) ? 1 : 0;
  return mode;
#else
  return 0;
#endif
#else
  return 0;
#endif
}

#if OF3_ZIV_EXP_OK && !defined(__CUDACC__) && (OF3_X86_RUNTIME_AVX512 || defined(__AVX512F__))
struct alignas(64) ZivExpTable16 {
  double hi[16];
  double lo[16];
  ZivExpTable16() {
    auto twoSum = [](double a, double b, double& s, double& e) {
      s = a + b;
      const double v = s - a;
      e = (a - (s - v)) + (b - v);
    };
    auto twoProd = [](double a, double b, double& p, double& e) {
      p = a * b;
      e = std::fma(a, b, -p);
    };
    auto ddAdd = [&](double a0, double a1, double b0, double b1, double& r0, double& r1) {
      double s, e;
      twoSum(a0, b0, s, e);
      e += a1 + b1;
      twoSum(s, e, r0, r1);
    };
    auto ddMul = [&](double a0, double a1, double b0, double b1, double& r0, double& r1) {
      double p, e;
      twoProd(a0, b0, p, e);
      e += a0 * b1 + a1 * b0;
      twoSum(p, e, r0, r1);
    };
    const double x0 = 0x1.62e42fefa39efp-1 / 16.0;
    const double x1 = 0x1.abc9e3b39803fp-56 / 16.0;
    double s0 = 1.0, s1 = 0.0, t0 = 1.0, t1 = 0.0;
    for (int k = 1; k <= 18; ++k) {
      ddMul(t0, t1, x0, x1, t0, t1);
      const double q0 = t0 / (double)k;
      double p0, p1, rem0, rem1;
      twoProd(q0, (double)k, p0, p1);
      ddAdd(t0, t1, -p0, -p1, rem0, rem1);
      twoSum(q0, (rem0 + rem1) / (double)k, t0, t1);
      ddAdd(s0, s1, t0, t1, s0, s1);
    }
    hi[0] = 1.0; lo[0] = 0.0;
    for (int j = 1; j < 16; ++j) ddMul(hi[j - 1], lo[j - 1], s0, s1, hi[j], lo[j]);
  }
};

inline const ZivExpTable16& zivExpTable16() {
  static const ZivExpTable16 tbl;
  return tbl;
}

#if OF3_X86_RUNTIME_AVX512
#if defined(__FMA__)
__attribute__((target("avx512f")))
#elif defined(__clang__)
__attribute__((target("avx512f")))
#else
__attribute__((target("avx512f"), optimize("fp-contract=off")))
#endif
#endif
static inline void evalLddt4BatchAvx512(const double* __restrict__ dels, size_t count,
                                        double* __restrict__ eOut, double* __restrict__ deOut) noexcept {
#if OF3_X86_RUNTIME_AVX512 && defined(__clang__) && !defined(__FMA__)
#pragma clang fp contract(off)
#endif
  const auto& tbl = zivExpTable16();
  const __m512d vc = _mm512_setr_pd(0.5, 1.0, 2.0, 4.0, 0.5, 1.0, 2.0, 4.0);
  const __m512d kLoRange = _mm512_set1_pd(-708.0), kHiRange = _mm512_set1_pd(709.0);
  const __m512d kZero = _mm512_setzero_pd();
  const __m512d kInv = _mm512_set1_pd(0x1.71547652b82fep+4);
  const __m512d kHi = _mm512_set1_pd(0x1.62e42fef00000p-5), kLo = _mm512_set1_pd(0x1.473de6af278edp-38);
  const __m512d c2 = _mm512_set1_pd(0.5);
  const __m512d c3 = _mm512_set1_pd(0.16666666666666666);
  const __m512d c4 = _mm512_set1_pd(0.041666666666666664);
  const __m512d c5 = _mm512_set1_pd(0.0083333333333333332);
  const __m512d c6 = _mm512_set1_pd(0.0013888888888888889);
  const __m512d c7 = _mm512_set1_pd(0.00019841269841269841);
  const __m512d c8 = _mm512_set1_pd(2.4801587301587302e-05);
  const __m512d kOne = _mm512_set1_pd(1.0);
#ifdef __GLIBC__
  const __m512d kTgt = _mm512_set1_pd(0.97 * 0x1p-53), kTle = _mm512_set1_pd(0.97 * 0x1p-54);
#else
  const __m512d kTgt = _mm512_set1_pd(0.92 * 0x1p-53), kTle = _mm512_set1_pd(0.92 * 0x1p-54);
#endif
  const __m512i kMask15 = _mm512_set1_epi64(15);
  const __m512i kAbsMask = _mm512_set1_epi64(0x7fffffffffffffffLL);
  const __m512i vsign_mask = _mm512_set1_epi64(static_cast<long long>(0x8000000000000000ULL));
  const __m512d th0 = _mm512_load_pd(tbl.hi), th1 = _mm512_load_pd(tbl.hi + 8);
  const __m512d tl0 = _mm512_load_pd(tbl.lo), tl1 = _mm512_load_pd(tbl.lo + 8);

  size_t i = 0;
  for (; i + 1 < count; i += 2) {
    const __m512d vd = _mm512_setr_pd(dels[i], dels[i], dels[i], dels[i],
                                      dels[i + 1], dels[i + 1], dels[i + 1], dels[i + 1]);
    const __m512d vx = _mm512_castsi512_pd(_mm512_xor_si512(_mm512_castpd_si512(_mm512_sub_pd(vc, vd)), vsign_mask));
    // Tiny nonzero shifts round exp(x) to one, but r^2 or r^4 can underflow.
    const __m512i mag = _mm512_and_si512(_mm512_castpd_si512(vx), kAbsMask);
    const __mmask8 safe = _mm512_cmpeq_epi64_mask(mag, _mm512_setzero_si512()) |
                          _mm512_cmp_epu64_mask(mag, _mm512_castpd_si512(_mm512_set1_pd(0x1p-128)), _MM_CMPINT_GE);
    const __mmask8 okR = safe & _mm512_cmp_pd_mask(vx, kLoRange, _CMP_GE_OQ) &
                         _mm512_cmp_pd_mask(vx, kHiRange, _CMP_LE_OQ);
    const __m512d vxs = _mm512_mask_mov_pd(kZero, okR, vx);
    const __m512d kd = _mm512_roundscale_pd(_mm512_mul_pd(vxs, kInv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m512i ki = _mm512_cvtepi32_epi64(_mm512_cvtpd_epi32(kd));
    const __m512i j = _mm512_and_si512(ki, kMask15);
    const __m512i m = _mm512_srai_epi64(ki, 4);
    const __m512d rhi = _mm512_fnmadd_pd(kd, kHi, vxs);
    const __m512d r = _mm512_fnmadd_pd(kd, kLo, rhi);
    const __m512d rlo = _mm512_fnmadd_pd(kd, kLo, _mm512_sub_pd(rhi, r));
    const __m512d r2 = _mm512_mul_pd(r, r);
    const __m512d r4 = _mm512_mul_pd(r2, r2);
    const __m512d p01 = _mm512_fmadd_pd(r, c3, c2);
    const __m512d p23 = _mm512_fmadd_pd(r, c5, c4);
    const __m512d p45 = _mm512_fmadd_pd(r, _mm512_fmadd_pd(r, c8, c7), c6);
    const __m512d q = _mm512_fmadd_pd(r2, _mm512_fmadd_pd(r4, p45, _mm512_fmadd_pd(r2, p23, p01)), rlo);
    const __m512d th = _mm512_permutex2var_pd(th0, j, th1);
    const __m512d tl = _mm512_permutex2var_pd(tl0, j, tl1);
    const __m512d hr = _mm512_mul_pd(th, r);
    const __m512d hre = _mm512_fmsub_pd(th, r, hr);
    const __m512d dlo = _mm512_fmadd_pd(th, q, _mm512_add_pd(_mm512_fmadd_pd(tl, r, tl), hre));
    const __m512d s1 = _mm512_add_pd(th, hr);
    const __m512d e1 = _mm512_add_pd(_mm512_sub_pd(th, s1), hr);
    const __m512d tot = _mm512_add_pd(e1, dlo);
    const __m512d res = _mm512_add_pd(s1, tot);
    const __m512d err = _mm512_add_pd(_mm512_sub_pd(s1, res), tot);
    const __m512d absErr = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(err), kAbsMask));
    const __mmask8 gt1 = _mm512_cmp_pd_mask(res, kOne, _CMP_GT_OQ);
    const __m512d thr = _mm512_mask_blend_pd(gt1, kTle, kTgt);
    const __mmask8 okE = _mm512_cmp_pd_mask(absErr, thr, _CMP_LT_OQ);
    uint8_t bm = (uint8_t)(~(okR & okE));
    const __m512d sc = _mm512_castsi512_pd(_mm512_add_epi64(_mm512_castpd_si512(res), _mm512_slli_epi64(m, 52)));

    alignas(64) double ex[8];
    _mm512_store_pd(ex, sc);
    if (__builtin_expect(bm != 0, 0)) {
      alignas(64) double xv[8];
      _mm512_store_pd(xv, vx);
      while (bm) {
        const int lane = ctz64(bm);
        bm &= (uint8_t)(bm - 1);
        ex[lane] = std::exp(xv[lane]);
      }
    }
    double e0 = 0.0, de0 = 0.0, e1s = 0.0, de1s = 0.0;
    for (int lane = 0; lane < 4; ++lane) {
      const double s0 = 1.0 / (1.0 + ex[lane]);
      e0 += s0 / 4.0;
      de0 -= s0 * (1.0 - s0) / 4.0;
      const double s1v = 1.0 / (1.0 + ex[lane + 4]);
      e1s += s1v / 4.0;
      de1s -= s1v * (1.0 - s1v) / 4.0;
    }
    eOut[i] = e0;
    deOut[i] = de0;
    eOut[i + 1] = e1s;
    deOut[i + 1] = de1s;
  }
  if (i < count) evalLddt4(dels[i], eOut[i], deOut[i]);
}

template <class R>
#if OF3_X86_RUNTIME_AVX512
__attribute__((target("avx512f")))
#endif
static inline double fillExpAvx512(const R* __restrict__ lg, int K, double* __restrict__ ex) noexcept {
  double mx = (double)lg[0];
  {
    int k = 0;
    if constexpr (std::is_same_v<R, float>) {
      if (K >= 16) {
        __m512 vm = _mm512_set1_ps(lg[0]);
        for (; k + 15 < K; k += 16) {
          const __m512 v = _mm512_loadu_ps(lg + k);
          vm = _mm512_mask_mov_ps(vm, _mm512_cmp_ps_mask(v, vm, _CMP_GT_OQ), v);
        }
        alignas(64) float tmp[16];
        _mm512_store_ps(tmp, vm);
        float mf = tmp[0];
        for (int i = 1; i < 16; ++i) mf = std::max(mf, tmp[i]);
        mx = (double)mf;
      }
    } else if constexpr (std::is_same_v<R, double>) {
      if (K >= 8) {
        __m512d vm = _mm512_set1_pd(lg[0]);
        for (; k + 7 < K; k += 8) {
          const __m512d v = _mm512_loadu_pd(lg + k);
          vm = _mm512_mask_mov_pd(vm, _mm512_cmp_pd_mask(v, vm, _CMP_GT_OQ), v);
        }
        alignas(64) double tmp[8];
        _mm512_store_pd(tmp, vm);
        mx = tmp[0];
        for (int i = 1; i < 8; ++i) mx = std::max(mx, tmp[i]);
      }
    }
    for (; k < K; ++k) mx = std::max(mx, (double)lg[k]);
  }
  const auto& tbl = zivExpTable16();
  const __m512d vmx = _mm512_set1_pd(mx);
  const __m512d kLoRange = _mm512_set1_pd(-708.0), kHiRange = _mm512_set1_pd(709.0);
  const __m512d kZero = _mm512_setzero_pd();
  const __m512d kInv = _mm512_set1_pd(0x1.71547652b82fep+4);
  const __m512d kHi = _mm512_set1_pd(0x1.62e42fef00000p-5), kLo = _mm512_set1_pd(0x1.473de6af278edp-38);
  const __m512d c2 = _mm512_set1_pd(0.5);
  const __m512d c3 = _mm512_set1_pd(0.16666666666666666);
  const __m512d c4 = _mm512_set1_pd(0.041666666666666664);
  const __m512d c5 = _mm512_set1_pd(0.0083333333333333332);
  const __m512d c6 = _mm512_set1_pd(0.0013888888888888889);
  const __m512d c7 = _mm512_set1_pd(0.00019841269841269841);
  const __m512d c8 = _mm512_set1_pd(2.4801587301587302e-05);
  const __m512d kOne = _mm512_set1_pd(1.0);
#ifdef __GLIBC__
  const __m512d kTgt = _mm512_set1_pd(0.97 * 0x1p-53), kTle = _mm512_set1_pd(0.97 * 0x1p-54);
#else
  const __m512d kTgt = _mm512_set1_pd(0.92 * 0x1p-53), kTle = _mm512_set1_pd(0.92 * 0x1p-54);
#endif
  const __m512i kMask15 = _mm512_set1_epi64(15);
  const __m512i kAbsMask = _mm512_set1_epi64(0x7fffffffffffffffLL);
  const __m512d th0 = _mm512_load_pd(tbl.hi), th1 = _mm512_load_pd(tbl.hi + 8);
  const __m512d tl0 = _mm512_load_pd(tbl.lo), tl1 = _mm512_load_pd(tbl.lo + 8);

  uint64_t badLo = 0, badHi = 0;
  int k = 0;
  for (; k + 7 < K; k += 8) {
    __m512d raw;
    if constexpr (std::is_same_v<R, float>) raw = _mm512_cvtps_pd(_mm256_loadu_ps(lg + k));
    else raw = _mm512_loadu_pd(lg + k);
    const __m512d vx = _mm512_sub_pd(raw, vmx);
    // Tiny nonzero shifts round exp(x) to one, but r^2 or r^4 can underflow.
    const __m512i mag = _mm512_and_si512(_mm512_castpd_si512(vx), kAbsMask);
    const __mmask8 safe = _mm512_cmpeq_epi64_mask(mag, _mm512_setzero_si512()) |
                          _mm512_cmp_epu64_mask(mag, _mm512_castpd_si512(_mm512_set1_pd(0x1p-128)), _MM_CMPINT_GE);
    const __mmask8 okR = safe & _mm512_cmp_pd_mask(vx, kLoRange, _CMP_GE_OQ) &
                         _mm512_cmp_pd_mask(vx, kHiRange, _CMP_LE_OQ);
    const __m512d vxs = _mm512_mask_mov_pd(kZero, okR, vx);
    const __m512d kd = _mm512_roundscale_pd(_mm512_mul_pd(vxs, kInv), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m512i ki = _mm512_cvtepi32_epi64(_mm512_cvtpd_epi32(kd));
    const __m512i j = _mm512_and_si512(ki, kMask15);
    const __m512i m = _mm512_srai_epi64(ki, 4);
    const __m512d rhi = _mm512_fnmadd_pd(kd, kHi, vxs);
    const __m512d r = _mm512_fnmadd_pd(kd, kLo, rhi);
    const __m512d rlo = _mm512_fnmadd_pd(kd, kLo, _mm512_sub_pd(rhi, r));
    const __m512d r2 = _mm512_mul_pd(r, r);
    const __m512d r4 = _mm512_mul_pd(r2, r2);
    const __m512d p01 = _mm512_fmadd_pd(r, c3, c2);
    const __m512d p23 = _mm512_fmadd_pd(r, c5, c4);
    const __m512d p45 = _mm512_fmadd_pd(r, _mm512_fmadd_pd(r, c8, c7), c6);
    const __m512d q = _mm512_fmadd_pd(r2, _mm512_fmadd_pd(r4, p45, _mm512_fmadd_pd(r2, p23, p01)), rlo);
    const __m512d th = _mm512_permutex2var_pd(th0, j, th1);
    const __m512d tl = _mm512_permutex2var_pd(tl0, j, tl1);
    const __m512d hr = _mm512_mul_pd(th, r);
    const __m512d hre = _mm512_fmsub_pd(th, r, hr);
    const __m512d dlo = _mm512_fmadd_pd(th, q, _mm512_add_pd(_mm512_fmadd_pd(tl, r, tl), hre));
    const __m512d s1 = _mm512_add_pd(th, hr);
    const __m512d e1 = _mm512_add_pd(_mm512_sub_pd(th, s1), hr);
    const __m512d tot = _mm512_add_pd(e1, dlo);
    const __m512d res = _mm512_add_pd(s1, tot);
    const __m512d err = _mm512_add_pd(_mm512_sub_pd(s1, res), tot);
    const __m512d absErr = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(err), kAbsMask));
    const __mmask8 gt1 = _mm512_cmp_pd_mask(res, kOne, _CMP_GT_OQ);
    const __m512d thr = _mm512_mask_blend_pd(gt1, kTle, kTgt);
    const __mmask8 okE = _mm512_cmp_pd_mask(absErr, thr, _CMP_LT_OQ);
    const uint8_t bm = (uint8_t)(~(okR & okE));
    const __m512d sc = _mm512_castsi512_pd(_mm512_add_epi64(_mm512_castpd_si512(res), _mm512_slli_epi64(m, 52)));
    _mm512_storeu_pd(ex + k, sc);

    if (k < 64) badLo |= ((uint64_t)bm << k);
    else badHi |= ((uint64_t)bm << (k - 64));
  }
  for (; k < K; ++k) ex[k] = std::exp((double)lg[k] - mx);
  while (badLo) { const int idx = ctz64(badLo); badLo &= badLo - 1; ex[idx] = std::exp((double)lg[idx] - mx); }
  while (badHi) { const int idx = ctz64(badHi) + 64; badHi &= badHi - 1; ex[idx] = std::exp((double)lg[idx] - mx); }
  return mx;
}
#endif

#if OF3_ZIV_EXP_OK && !defined(__CUDACC__) && (OF3_X86_RUNTIME_AVX2 || (defined(__AVX2__) && defined(__FMA__)))
#if OF3_X86_RUNTIME_AVX2
#if defined(__FMA__)
__attribute__((target("avx2,fma")))
#elif defined(__clang__)
__attribute__((target("avx2,fma")))
#else
__attribute__((target("avx2,fma"), optimize("fp-contract=off")))
#endif
#endif
static inline void evalLddt4BatchAvx2(const double* __restrict__ dels, size_t count,
                                      double* __restrict__ eOut, double* __restrict__ deOut) noexcept {
#if OF3_X86_RUNTIME_AVX2 && defined(__clang__) && !defined(__FMA__)
#pragma clang fp contract(off)
#endif
  const __m256d vc = _mm256_setr_pd(0.5, 1.0, 2.0, 4.0);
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
  const __m256d kOne = _mm256_set1_pd(1.0);
  const __m256d kThrGe1 = _mm256_set1_pd(EXP_ZIV_THR_GE1);
  const __m256d kThrLt1 = _mm256_set1_pd(EXP_ZIV_THR_LT1);
  const __m256d vtiny = _mm256_set1_pd(0x1p-64);
  const __m256d vsign = _mm256_set1_pd(-0.0);
  const __m128i mask127 = _mm_set1_epi32(127);

  for (size_t i = 0; i < count; ++i) {
    const __m256d vd = _mm256_set1_pd(dels[i]);
    const __m256d x = _mm256_xor_pd(_mm256_sub_pd(vc, vd), vsign);
    const __m256d rng = _mm256_and_pd(_mm256_cmp_pd(x, lo_lim, _CMP_GT_OQ), _mm256_cmp_pd(x, hi_lim, _CMP_LE_OQ));
    const __m256d bigX = _mm256_cmp_pd(_mm256_andnot_pd(vsign, x), vtiny, _CMP_GE_OQ);
    const __m256d xs = _mm256_and_pd(x, _mm256_and_pd(rng, bigX));
    const __m256d kf = _mm256_round_pd(_mm256_mul_pd(xs, inv_ln2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m128i ki = _mm256_cvtpd_epi32(kf);
    const __m128i ji = _mm_and_si128(ki, mask127);
    const __m128i mi = _mm_srai_epi32(ki, 7);

    __m256d r = _mm256_fnmadd_pd(kf, c2, _mm256_fnmadd_pd(kf, c1, xs));
    r = _mm256_and_pd(r, _mm256_cmp_pd(_mm256_andnot_pd(vsign, r), vtiny, _CMP_GE_OQ));
    const __m256d r2 = _mm256_mul_pd(r, r);
    const __m256d q0 = _mm256_fmadd_pd(r, k3, k2);
    const __m256d q1 = _mm256_fmadd_pd(r2, k6, _mm256_fmadd_pd(r, k5, k4));
    const __m256d poly = _mm256_fmadd_pd(r2, _mm256_fmadd_pd(r2, q1, q0), r);

    const __m256d thi = _mm256_i32gather_pd(EXP_T_HI, ji, 8);
    const __m256d tlo = _mm256_i32gather_pd(EXP_T_LO, ji, 8);
    const __m256d tail = _mm256_fmadd_pd(thi, poly, tlo);
    const __m256d s = _mm256_add_pd(thi, tail);
    const __m256d err = _mm256_andnot_pd(vsign, _mm256_add_pd(_mm256_sub_pd(thi, s), tail));
    const __m256d thr = _mm256_blendv_pd(kThrLt1, kThrGe1, _mm256_cmp_pd(s, kOne, _CMP_GE_OQ));

    const __m256d ok = _mm256_and_pd(rng, _mm256_cmp_pd(err, thr, _CMP_LT_OQ));
    const __m256i exp_add = _mm256_slli_epi64(_mm256_cvtepi32_epi64(mi), 52);
    const __m256d res = _mm256_castsi256_pd(_mm256_add_epi64(_mm256_castpd_si256(s), exp_add));

    alignas(32) double ex[4];
    _mm256_store_pd(ex, res);
    uint8_t bm = (uint8_t)((~_mm256_movemask_pd(ok)) & 15);
    if (__builtin_expect(bm != 0, 0)) {
      alignas(32) double xv[4];
      _mm256_store_pd(xv, x);
      while (bm) {
        const int lane = ctz64(bm);
        bm &= (uint8_t)(bm - 1);
        ex[lane] = std::exp(xv[lane]);
      }
    }
    double e = 0.0, de = 0.0;
    for (int lane = 0; lane < 4; ++lane) {
      const double s = 1.0 / (1.0 + ex[lane]);
      e += s / 4.0;
      de -= s * (1.0 - s) / 4.0;
    }
    eOut[i] = e;
    deOut[i] = de;
  }
}

template <class R>
#if OF3_X86_RUNTIME_AVX2
__attribute__((target("avx2,fma")))
#endif
static inline double fillExpAvx2Fma(const R* __restrict__ lg, int K, double* __restrict__ ex) noexcept {
  double mx = (double)lg[0];
  {
    int k = 0;
    if constexpr (std::is_same_v<R, float>) {
      if (K >= 8) {
        __m256 vm = _mm256_set1_ps(lg[0]);
        for (; k + 7 < K; k += 8) {
          const __m256 v = _mm256_loadu_ps(lg + k);
          vm = _mm256_blendv_ps(vm, v, _mm256_cmp_ps(v, vm, _CMP_GT_OQ));
        }
        alignas(32) float tmp[8];
        _mm256_store_ps(tmp, vm);
        float mf = tmp[0];
        for (int i = 1; i < 8; ++i) mf = std::max(mf, tmp[i]);
        mx = (double)mf;
      }
    } else if constexpr (std::is_same_v<R, double>) {
      if (K >= 4) {
        __m256d vm = _mm256_set1_pd(lg[0]);
        for (; k + 3 < K; k += 4) {
          const __m256d v = _mm256_loadu_pd(lg + k);
          vm = _mm256_blendv_pd(vm, v, _mm256_cmp_pd(v, vm, _CMP_GT_OQ));
        }
        alignas(32) double tmp[4];
        _mm256_store_pd(tmp, vm);
        mx = std::max(std::max(tmp[0], tmp[1]), std::max(tmp[2], tmp[3]));
      }
    }
    for (; k < K; ++k) mx = std::max(mx, (double)lg[k]);
  }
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
  const __m256d kOne = _mm256_set1_pd(1.0);
  const __m256d kThrGe1 = _mm256_set1_pd(EXP_ZIV_THR_GE1);
  const __m256d kThrLt1 = _mm256_set1_pd(EXP_ZIV_THR_LT1);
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
    const __m256d x = _mm256_sub_pd(xv, vmx);
    const __m256d rng = _mm256_and_pd(_mm256_cmp_pd(x, lo_lim, _CMP_GT_OQ), _mm256_cmp_pd(x, hi_lim, _CMP_LE_OQ));
    const __m256d bigX = _mm256_cmp_pd(_mm256_andnot_pd(vsign, x), vtiny, _CMP_GE_OQ);
    const __m256d xs = _mm256_and_pd(x, _mm256_and_pd(rng, bigX));
    const __m256d kf = _mm256_round_pd(_mm256_mul_pd(xs, inv_ln2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m128i ki = _mm256_cvtpd_epi32(kf);
    const __m128i ji = _mm_and_si128(ki, mask127);
    const __m128i mi = _mm_srai_epi32(ki, 7);

    __m256d r = _mm256_fnmadd_pd(kf, c2, _mm256_fnmadd_pd(kf, c1, xs));
    r = _mm256_and_pd(r, _mm256_cmp_pd(_mm256_andnot_pd(vsign, r), vtiny, _CMP_GE_OQ));
    const __m256d r2 = _mm256_mul_pd(r, r);
    const __m256d q0 = _mm256_fmadd_pd(r, k3, k2);
    const __m256d q1 = _mm256_fmadd_pd(r2, k6, _mm256_fmadd_pd(r, k5, k4));
    const __m256d poly = _mm256_fmadd_pd(r2, _mm256_fmadd_pd(r2, q1, q0), r);

    const __m256d thi = _mm256_i32gather_pd(EXP_T_HI, ji, 8);
    const __m256d tlo = _mm256_i32gather_pd(EXP_T_LO, ji, 8);
    const __m256d tail = _mm256_fmadd_pd(thi, poly, tlo);
    const __m256d s = _mm256_add_pd(thi, tail);
    const __m256d err = _mm256_andnot_pd(vsign, _mm256_add_pd(_mm256_sub_pd(thi, s), tail));
    const __m256d thr = _mm256_blendv_pd(kThrLt1, kThrGe1, _mm256_cmp_pd(s, kOne, _CMP_GE_OQ));

    const __m256d ok = _mm256_and_pd(rng, _mm256_cmp_pd(err, thr, _CMP_LT_OQ));
    const __m256i exp_add = _mm256_slli_epi64(_mm256_cvtepi32_epi64(mi), 52);
    const __m256d res = _mm256_castsi256_pd(_mm256_add_epi64(_mm256_castpd_si256(s), exp_add));
    _mm256_storeu_pd(ex + k, res);

    const uint64_t bm = (uint64_t)((~_mm256_movemask_pd(ok)) & 15);
    if (k < 64) badLo |= (bm << k);
    else badHi |= (bm << (k - 64));
  }
  for (; k < K; ++k) ex[k] = std::exp((double)lg[k] - mx);
  while (badLo) { const int idx = ctz64(badLo); badLo &= badLo - 1; ex[idx] = std::exp((double)lg[idx] - mx); }
  while (badHi) { const int idx = ctz64(badHi) + 64; badHi &= badHi - 1; ex[idx] = std::exp((double)lg[idx] - mx); }
  return mx;
}
#endif

static inline void evalLddt4Batch(const double* __restrict__ dels, size_t count,
                                  double* __restrict__ eOut, double* __restrict__ deOut,
                                  int simdMode) noexcept {
#if OF3_ZIV_EXP_OK && !defined(__CUDACC__)
  if (simdMode > 0 && isRoundNearest()) {
#if OF3_X86_RUNTIME_AVX512 || defined(__AVX512F__)
    if (simdMode == 2 && count >= 2) {
      evalLddt4BatchAvx512(dels, count, eOut, deOut);
      return;
    }
#endif
#if OF3_X86_RUNTIME_AVX2 || (defined(__AVX2__) && defined(__FMA__))
    if (simdMode >= 1) {
      evalLddt4BatchAvx2(dels, count, eOut, deOut);
      return;
    }
#endif
  }
#else
  (void)simdMode;
#endif
  for (size_t i = 0; i < count; ++i) evalLddt4(dels[i], eOut[i], deOut[i]);
}
#endif

static inline uint64_t hashVoxel(int64_t x, int64_t y, int64_t z) noexcept {
  uint64_t h = (uint64_t)x * 0x9e3779b97f4a7c15ull;
  h ^= (uint64_t)y * 0xbf58476d1ce4e5b9ull;
  h ^= (uint64_t)z * 0x94d049bb133111ebull;
  h ^= h >> 30;
  h *= 0xbf58476d1ce4e5b9ull;
  h ^= h >> 27;
  return h;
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

  inline int find(int key) const noexcept {
    if (slots.empty()) return -1;
    const uint32_t uk = (uint32_t)key;
    size_t pos = (size_t)mix32(uk) & mask;
    while (true) {
      const uint64_t s = slots[pos];
      if (s == 0ull) return -1;
      if ((uint32_t)(s >> 32) == uk) return (int)((uint32_t)s - 1u);
      pos = (pos + 1) & mask;
    }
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

template <class F>
inline void parallelChunks(size_t n, int& outT, const F& fn) {
  const size_t hw = (size_t)std::max(1u, std::thread::hardware_concurrency());
  const int T = (int)std::min<size_t>((size_t)LOSS_THREADS, std::min(hw, std::max<size_t>(n, 1)));
  outT = T;
  runLossParts(T, [&](int t) {
    fn(t, n * (size_t)t / (size_t)T, n * (size_t)(t + 1) / (size_t)T);
  });
}

struct FrameBasis {
  double e1[3], e2[3], e3[3], o[3];

  static inline FrameBasis make(const std::vector<double>& x, const std::array<int, 3>& f) noexcept {
    FrameBasis B{};
    double w1[3], w2[3], n1 = EPS, n2 = EPS;
    for (int p = 0; p < 3; ++p) {
      B.o[p] = x[(size_t)f[1] * 3 + (size_t)p];
      w1[p] = x[(size_t)f[0] * 3 + (size_t)p] - B.o[p];
      w2[p] = x[(size_t)f[2] * 3 + (size_t)p] - B.o[p];
      n1 += w1[p] * w1[p];
      n2 += w2[p] * w2[p];
    }
    n1 = std::sqrt(n1);
    n2 = std::sqrt(n2);
    double a = EPS, b = EPS;
    for (int p = 0; p < 3; ++p) {
      w1[p] /= n1;
      w2[p] /= n2;
      B.e1[p] = w1[p] + w2[p];
      B.e2[p] = w2[p] - w1[p];
      a += B.e1[p] * B.e1[p];
      b += B.e2[p] * B.e2[p];
    }
    a = std::sqrt(a);
    b = std::sqrt(b);
    for (int p = 0; p < 3; ++p) {
      B.e1[p] /= a;
      B.e2[p] /= b;
    }
    B.e3[0] = B.e1[1] * B.e2[2] - B.e1[2] * B.e2[1];
    B.e3[1] = B.e1[2] * B.e2[0] - B.e1[0] * B.e2[2];
    B.e3[2] = B.e1[0] * B.e2[1] - B.e1[1] * B.e2[0];
    return B;
  }

  inline void apply(const double* pt, double out[3]) const noexcept {
    const double d0 = pt[0] - o[0], d1 = pt[1] - o[1], d2 = pt[2] - o[2];
    out[0] = e1[0] * d0 + e1[1] * d1 + e1[2] * d2;
    out[1] = e2[0] * d0 + e2[1] * d1 + e2[2] * d2;
    out[2] = e3[0] * d0 + e3[1] * d1 + e3[2] * d2;
  }
};

}  // namespace detail

struct Layout {
  int n = 0, dense = 0;
  std::vector<char> exists;                         // [n * dense]
  std::vector<char> protein, dna, rna, ligand, atomized;   // [n]
  std::vector<int> asym;                            // [n]
  std::vector<int> rep, lddtRep;                    // [n]: the representative and the LDDT reference slot, -1 none
  std::vector<std::array<int, 3>> frame;            // [n]: a polymer token's (a, b, c) slots; atomised: chosen per structure
  std::vector<int> start;                           // [n]: an atomised token's atom (its first existing slot)
  std::vector<double> bondTok;                      // [n * n]: the token bonds (token_bonds), 0/1; empty without any
  std::vector<int> headRows;                        // [n * dense]: a slot's row of the pLDDT and resolved logits; empty: its own
  size_t headRow(size_t i) const {
    if (headRows.empty()) return i;
    if (i >= headRows.size() || headRows[i] < 0) {
      throw std::out_of_range("of3::Layout::headRow: index out of range or negative row");
    }
    return (size_t)headRows[i];
  }
  size_t atoms() const { return n > 0 && dense > 0 ? (size_t)n * (size_t)dense : 0; }
  bool nucleotide(int t) const {
    if (t < 0) return false;
    const size_t idx = (size_t)t;
    return (idx < dna.size() && dna[idx]) || (idx < rna.size() && rna[idx]);
  }
};

// the layout from the batch's per-slot atom names (four chars each, 32 subtracted, 0 for none) and its token types
inline Layout makeLayout(int n, int dense, const float* exists, const int* names, const int* isDna, const int* isRna,
                         const int* isLigand, const int* isModified, const int* asym, const float* bonds) {
  Layout L; L.n = n; L.dense = dense;
  if (n <= 0 || dense <= 0) return L;
  if ((size_t)n > SIZE_MAX / (size_t)dense || (size_t)n * (size_t)dense > SIZE_MAX / 4u) {
    throw std::invalid_argument("of3::makeLayout: n * dense overflows size_t");
  }
  if (bonds && (size_t)n > SIZE_MAX / (size_t)n) {
    throw std::invalid_argument("of3::makeLayout: n * n overflows size_t");
  }
  if (!exists || !names || !asym) {
    throw std::invalid_argument("of3::makeLayout: null exists, names, or asym pointer");
  }
  L.exists.assign((size_t)n * (size_t)dense, 0);
  for (size_t i = 0; i < L.exists.size(); ++i) L.exists[i] = exists[i] > 0;
  L.protein.assign((size_t)n, 0); L.dna.assign((size_t)n, 0); L.rna.assign((size_t)n, 0);
  L.ligand.assign((size_t)n, 0); L.atomized.assign((size_t)n, 0);
  L.asym.assign(asym, asym + n); L.rep.assign((size_t)n, -1); L.lddtRep.assign((size_t)n, -1); L.start.assign((size_t)n, -1);
  L.frame.assign((size_t)n, {-1, -1, -1});
  // (only with bonds to hold: n x n doubles is 580 MB at 8,500 tokens, ~300 ms of page faults for a layout whose
  // reader only wants the per-token fields)
  if (bonds) {
    L.bondTok.assign((size_t)n * (size_t)n, 0);
    for (size_t i = 0; i < (size_t)n * (size_t)n; ++i) L.bondTok[i] = bonds[i] > 0;
  }

  constexpr uint32_t kN   = detail::packLit4("N");
  constexpr uint32_t kCA  = detail::packLit4("CA");
  constexpr uint32_t kC   = detail::packLit4("C");
  constexpr uint32_t kCB  = detail::packLit4("CB");
  constexpr uint32_t kN9  = detail::packLit4("N9");
  constexpr uint32_t kC4  = detail::packLit4("C4");
  constexpr uint32_t kC2  = detail::packLit4("C2");
  constexpr uint32_t kC1p = detail::packLit4("C1'");
  constexpr uint32_t kC3p = detail::packLit4("C3'");
  constexpr uint32_t kC4p = detail::packLit4("C4'");

  for (int t = 0; t < n; ++t) {
    L.dna[t] = isDna && isDna[t] > 0; L.rna[t] = isRna && isRna[t] > 0; L.ligand[t] = isLigand && isLigand[t] > 0;
    L.protein[t] = !L.dna[t] && !L.rna[t] && !L.ligand[t];
    // an atomised token: a ligand's atom or a modified residue's (one atom a token)
    int count = 0;
    int nn = -1, ca = -1, cc = -1, cb = -1;
    int n9 = -1, c4 = -1, c2 = -1, c1p = -1, c3p = -1, c4p = -1;
    for (int k = 0; k < dense; ++k) {
      const size_t i = (size_t)t * (size_t)dense + (size_t)k;
      if (!L.exists[i]) continue;
      if (L.start[t] < 0) L.start[t] = (int)i;
      ++count;
      int len = 0;
      const uint32_t u = detail::packSlotName4(names + i * 4, len);
      if (len <= 0 || len == 4) continue;
      if (L.protein[t]) {
        if (cb < 0 && u == kCB) cb = (int)i;
        if (ca < 0 && u == kCA) ca = (int)i;
        if (nn < 0 && u == kN) nn = (int)i;
        if (cc < 0 && u == kC) cc = (int)i;
      } else if (!L.ligand[t]) {
        if (n9 < 0 && u == kN9) n9 = (int)i;
        if (c4 < 0 && u == kC4) c4 = (int)i;
        if (c2 < 0 && u == kC2) c2 = (int)i;
        if (c1p < 0 && u == kC1p) c1p = (int)i;
        if (c3p < 0 && u == kC3p) c3p = (int)i;
        if (c4p < 0 && u == kC4p) c4p = (int)i;
      }
    }
    L.atomized[t] = L.ligand[t] || (isModified && isModified[t] > 0) || count == 1;
    if (L.atomized[t]) { L.rep[t] = L.start[t]; continue; }
    if (L.protein[t]) {
      L.rep[t] = cb >= 0 ? cb : ca;            // (glycine: CA)
      L.lddtRep[t] = ca;
      L.frame[t] = {nn, ca, cc};
    } else {
      const bool purine = n9 >= 0;
      L.rep[t] = purine ? c4 : c2;
      L.lddtRep[t] = c1p;
      L.frame[t] = {c3p, c1p, c4p};
    }
  }
  return L;
}

inline bool finiteXYZ(const std::vector<double>& xyz, int atom) {
  if (atom < 0 || (size_t)atom >= xyz.size() / 3) return false;
  const size_t i = (size_t)atom * 3;
  return std::isfinite(xyz[i]) && std::isfinite(xyz[i + 1]) && std::isfinite(xyz[i + 2]);
}

inline double dist(const std::vector<double>& x, size_t a, size_t b) {
  double d2 = 0; for (int p = 0; p < 3; ++p) { double e = x[a * 3 + p] - x[b * 3 + p]; d2 += e * e; } return std::sqrt(EPS + d2);
}
// Match dist()'s rolled 3-term sum so -O2 -mfma and -O3 -march=native agree bit-for-bit with dist().
inline double distSq3(double e0, double e1, double e2) {
  const double e[3] = {e0, e1, e2};
  double d2 = 0;
  for (int p = 0; p < 3; ++p) d2 += e[p] * e[p];
  return d2;
}

namespace detail {

// Detect once whether dist()/distSq3() in this TU contracted into FMA.
// Pair 1 separates FMA vs non-FMA in FE_TONEAREST and FE_UPWARD; pair 2 separates in FE_TONEAREST, FE_DOWNWARD, FE_TOWARDZERO.
static inline bool probeDistSq3UsesFma() noexcept {
  volatile double va1 = 0x1p-27;
  volatile double vb1 = 1.0 + 0x1p-27 + 0x1p-52;
  const double a1 = va1, b1 = vb1;
  volatile double va2 = 3.0 * 0x1p-28;
  volatile double vb2 = 1.0 + 3.0 * 0x1p-28;
  const double a2 = va2, b2 = vb2;
  const bool fma1 = (distSq3(a1, b1, 0.0) == std::fma(b1, b1, a1 * a1));
  const bool fma2 = (distSq3(a2, b2, 0.0) == std::fma(b2, b2, a2 * a2));
  return fma1 && fma2;
}

static inline bool distSq3UsesFma() noexcept {
  static const bool uses = probeDistSq3UsesFma();
  return uses;
}

#if !(defined(LF_GRAD_OF3_LOSS_HOST) && LF_GRAD_OF3_LOSS_HOST && !defined(LF_GRAD_OF3_LOSS_HOST_IMPL))
static inline int hwSimdGridMode() noexcept {
#if !defined(__CUDACC__)
#if defined(__AVX512F__)
  return 2;
#elif OF3_X86_RUNTIME_AVX512
  static const int mode = (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("popcnt")) ? 2 :
                          (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("popcnt")) ? 1 : 0;
  return mode;
#elif defined(__AVX2__)
  return 1;
#elif OF3_X86_RUNTIME_AVX2
  static const int mode = (__builtin_cpu_supports("avx2") && __builtin_cpu_supports("popcnt")) ? 1 : 0;
  return mode;
#else
  return 0;
#endif
#else
  return 0;
#endif
}

static inline uint32_t popcnt32(uint32_t x) noexcept {
#if defined(_MSC_VER)
  return (uint32_t)__popcnt(x);
#else
  return (uint32_t)__builtin_popcount(x);
#endif
}

// Slab-backed bump buffer avoiding std::vector realloc/memcpy/munmap storms across worker threads.
template <class T>
struct PagedBuf {
  // Keep slabs <= 64 KB (below glibc's 128 KB mmap threshold) so per-thread arenas reuse pages without mmap/munmap lock contention.
  static constexpr size_t kSlab = 8192;
  struct Slab {
    std::unique_ptr<T[]> data;
    size_t used = 0;
    size_t cap = 0;
  };
  std::vector<Slab> slabs;
  size_t total = 0;

  T* alloc(size_t n) {
    if (n == 0) return nullptr;
    if (slabs.empty() || slabs.back().cap - slabs.back().used < n) {
      const size_t cap = n > kSlab ? n : kSlab;
      slabs.push_back({std::unique_ptr<T[]>(new T[cap]), 0, cap});
    }
    Slab& s = slabs.back();
    T* ptr = s.data.get() + s.used;
    s.used += n;
    total += n;
    return ptr;
  }
};

struct LddtVox { int64_t cx, cy, cz; int start, count; };
struct DiffVox { int64_t cx, cy, cz; int start, count, minNucTok; };
struct AtomGradSlice { const uint32_t* b = nullptr; const double* g = nullptr; uint32_t count = 0; };

// Exact ascending sort of (b, dg) pairs by b using insertion sort for small n and 8-bit LSD radix sort for larger n.
static inline void sortHitsByB(uint32_t* b, double* dg, size_t n, uint32_t maxB,
                               std::vector<uint32_t>& tmpB, std::vector<double>& tmpDg) {
  if (n <= 1) return;
  if (n < 64) {
    for (size_t i = 1; i < n; ++i) {
      const uint32_t kb = b[i];
      const double kd = dg[i];
      size_t j = i;
      while (j > 0 && b[j - 1] > kb) {
        b[j] = b[j - 1];
        dg[j] = dg[j - 1];
        --j;
      }
      b[j] = kb;
      dg[j] = kd;
    }
    return;
  }
  const int passes = (maxB <= 0xFFu) ? 1 : (maxB <= 0xFFFFu) ? 2 : (maxB <= 0xFFFFFFu) ? 3 : 4;
  if (tmpB.size() < n) tmpB.resize(n);
  if (tmpDg.size() < n) tmpDg.resize(n);
  uint32_t* srcB = b;
  double* srcD = dg;
  uint32_t* dstB = tmpB.data();
  double* dstD = tmpDg.data();
  uint32_t cnt[256];
  for (int pass = 0; pass < passes; ++pass) {
    const unsigned shift = (unsigned)(pass * 8);
    for (int i = 0; i < 256; ++i) cnt[i] = 0u;
    for (size_t i = 0; i < n; ++i) ++cnt[(srcB[i] >> shift) & 255u];
    uint32_t sum = 0u;
    for (int i = 0; i < 256; ++i) {
      const uint32_t c = cnt[i];
      cnt[i] = sum;
      sum += c;
    }
    for (size_t i = 0; i < n; ++i) {
      const uint32_t idx = cnt[(srcB[i] >> shift) & 255u]++;
      dstB[idx] = srcB[i];
      dstD[idx] = srcD[i];
    }
    std::swap(srcB, dstB);
    std::swap(srcD, dstD);
  }
  if (srcB != b) {
    std::copy(srcB, srcB + n, b);
    std::copy(srcD, srcD + n, dg);
  }
}

#if !defined(__CUDACC__) && (OF3_X86_RUNTIME_AVX512 || defined(__AVX512F__))
template <bool DgMinusDp, bool PerAtom, bool UseFma>
#if OF3_X86_RUNTIME_AVX512
#if defined(__clang__)
__attribute__((target("avx512f,popcnt")))
#else
__attribute__((target("avx512f,popcnt"), optimize("fp-contract=off")))
#endif
#endif
static inline void queryLddtRangeAvx512(size_t a0, size_t a1, const size_t* __restrict__ live,
                                        const double* __restrict__ x, const double* __restrict__ xt,
                                        const uint32_t* __restrict__ htab, size_t hmask,
                                        const LddtVox* __restrict__ buckets,
                                        double invCell, double cut, double cutSq,
                                        const double* __restrict__ tx, const double* __restrict__ ty, const double* __restrict__ tz,
                                        const double* __restrict__ px, const double* __restrict__ py, const double* __restrict__ pz,
                                        const uint64_t* __restrict__ idx,
                                        uint64_t* __restrict__ q4Out, uint64_t* __restrict__ cntOut) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const __m512d vEps = _mm512_set1_pd(EPS);
  const __m512d vCutSq = _mm512_set1_pd(cutSq), vCut = _mm512_set1_pd(cut);
  const __m512d v05 = _mm512_set1_pd(0.5), v10 = _mm512_set1_pd(1.0);
  const __m512d v20 = _mm512_set1_pd(2.0), v40 = _mm512_set1_pd(4.0);
  const __m512i kAbsMask = _mm512_set1_epi64(0x7fffffffffffffffLL);
  uint64_t totQ4 = PerAtom ? 0ull : *q4Out;
  uint64_t totCnt = PerAtom ? 0ull : *cntOut;

  for (size_t a = a0; a < a1; ++a) {
    const size_t l = live[a];
    const double lx = xt[l * 3 + 0], ly = xt[l * 3 + 1], lz = xt[l * 3 + 2];
    const double plx = x[l * 3 + 0], ply = x[l * 3 + 1], plz = x[l * 3 + 2];
    const int64_t cx = (int64_t)std::floor(lx * invCell);
    const int64_t cy = (int64_t)std::floor(ly * invCell);
    const int64_t cz = (int64_t)std::floor(lz * invCell);
    const __m512d vlx = _mm512_set1_pd(lx), vly = _mm512_set1_pd(ly), vlz = _mm512_set1_pd(lz);
    const __m512d vplx = _mm512_set1_pd(plx), vply = _mm512_set1_pd(ply), vplz = _mm512_set1_pd(plz);
    const __m512i vl = _mm512_set1_epi64((long long)l);
    uint64_t q4 = PerAtom ? q4Out[a - a0] : totQ4;
    uint64_t cnt = PerAtom ? cntOut[a - a0] : totCnt;

    for (int64_t dxi = -1; dxi <= 1; ++dxi) {
      for (int64_t dyi = -1; dyi <= 1; ++dyi) {
        for (int64_t dzi = -1; dzi <= 1; ++dzi) {
          const int64_t qx = cx + dxi, qy = cy + dyi, qz = cz + dzi;
          size_t pos = (size_t)hashVoxel(qx, qy, qz) & hmask;
          while (true) {
            const uint32_t slot = htab[pos];
            if (slot == 0u) break;
            const LddtVox& bk = buckets[(size_t)(slot - 1u)];
            if (bk.cx == qx && bk.cy == qy && bk.cz == qz) {
              int p = bk.start;
              const int end = bk.start + bk.count;
              for (; p + 8 <= end; p += 8) {
                const __m512d dx = _mm512_sub_pd(vlx, _mm512_loadu_pd(tx + p));
                const __m512d dy = _mm512_sub_pd(vly, _mm512_loadu_pd(ty + p));
                const __m512d dz = _mm512_sub_pd(vlz, _mm512_loadu_pd(tz + p));
                __m512d d2;
                if constexpr (UseFma) {
                  d2 = _mm512_fmadd_pd(dz, dz, _mm512_fmadd_pd(dy, dy, _mm512_mul_pd(dx, dx)));
                } else {
                  d2 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(dx, dx), _mm512_mul_pd(dy, dy)), _mm512_mul_pd(dz, dz));
                }
                const __m512d g2 = _mm512_add_pd(vEps, d2);
                __mmask8 mCut2 = _mm512_cmp_pd_mask(g2, vCutSq, _CMP_LT_OQ);
                if (mCut2 == 0) continue;
                const __m512i vidx = _mm512_loadu_si512(static_cast<const void*>(idx + p));
                mCut2 &= _mm512_cmpneq_epi64_mask(vidx, vl);
                if (mCut2 == 0) continue;
                const __m512d dg = _mm512_sqrt_pd(g2);
                const __mmask8 active = _mm512_mask_cmp_pd_mask(mCut2, dg, vCut, _CMP_LT_OQ);
                if (active == 0) continue;
                const __m512d pdx = _mm512_sub_pd(vplx, _mm512_loadu_pd(px + p));
                const __m512d pdy = _mm512_sub_pd(vply, _mm512_loadu_pd(py + p));
                const __m512d pdz = _mm512_sub_pd(vplz, _mm512_loadu_pd(pz + p));
                __m512d pd2;
                if constexpr (UseFma) {
                  pd2 = _mm512_fmadd_pd(pdz, pdz, _mm512_fmadd_pd(pdy, pdy, _mm512_mul_pd(pdx, pdx)));
                } else {
                  pd2 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(pdx, pdx), _mm512_mul_pd(pdy, pdy)), _mm512_mul_pd(pdz, pdz));
                }
                const __m512d dp = _mm512_sqrt_pd(_mm512_add_pd(vEps, pd2));
                const __m512d diff = DgMinusDp ? _mm512_sub_pd(dg, dp) : _mm512_sub_pd(dp, dg);
                const __m512d d = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(diff), kAbsMask));
                const __mmask8 m05 = _mm512_mask_cmp_pd_mask(active, d, v05, _CMP_LT_OQ);
                const __mmask8 m10 = _mm512_mask_cmp_pd_mask(active, d, v10, _CMP_LT_OQ);
                const __mmask8 m20 = _mm512_mask_cmp_pd_mask(active, d, v20, _CMP_LT_OQ);
                const __mmask8 m40 = _mm512_mask_cmp_pd_mask(active, d, v40, _CMP_LT_OQ);
                const uint32_t packed = (uint32_t)m05 | ((uint32_t)m10 << 8) | ((uint32_t)m20 << 16) | ((uint32_t)m40 << 24);
                q4 += (uint64_t)popcnt32(packed);
                cnt += (uint64_t)popcnt32((uint32_t)active);
              }
              if (p < end) {
                const __mmask8 kTail = (__mmask8)((1u << (end - p)) - 1u);
                const __m512d dx = _mm512_sub_pd(vlx, _mm512_loadu_pd(tx + p));
                const __m512d dy = _mm512_sub_pd(vly, _mm512_loadu_pd(ty + p));
                const __m512d dz = _mm512_sub_pd(vlz, _mm512_loadu_pd(tz + p));
                __m512d d2;
                if constexpr (UseFma) {
                  d2 = _mm512_fmadd_pd(dz, dz, _mm512_fmadd_pd(dy, dy, _mm512_mul_pd(dx, dx)));
                } else {
                  d2 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(dx, dx), _mm512_mul_pd(dy, dy)), _mm512_mul_pd(dz, dz));
                }
                const __m512d g2 = _mm512_add_pd(vEps, d2);
                __mmask8 mCut2 = _mm512_mask_cmp_pd_mask(kTail, g2, vCutSq, _CMP_LT_OQ);
                if (mCut2 != 0) {
                  const __m512i vidx = _mm512_loadu_si512(static_cast<const void*>(idx + p));
                  mCut2 &= _mm512_cmpneq_epi64_mask(vidx, vl);
                  if (mCut2 != 0) {
                    const __m512d dg = _mm512_sqrt_pd(g2);
                    const __mmask8 active = _mm512_mask_cmp_pd_mask(mCut2, dg, vCut, _CMP_LT_OQ);
                    if (active != 0) {
                      const __m512d pdx = _mm512_sub_pd(vplx, _mm512_loadu_pd(px + p));
                      const __m512d pdy = _mm512_sub_pd(vply, _mm512_loadu_pd(py + p));
                      const __m512d pdz = _mm512_sub_pd(vplz, _mm512_loadu_pd(pz + p));
                      __m512d pd2;
                      if constexpr (UseFma) {
                        pd2 = _mm512_fmadd_pd(pdz, pdz, _mm512_fmadd_pd(pdy, pdy, _mm512_mul_pd(pdx, pdx)));
                      } else {
                        pd2 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(pdx, pdx), _mm512_mul_pd(pdy, pdy)), _mm512_mul_pd(pdz, pdz));
                      }
                      const __m512d dp = _mm512_sqrt_pd(_mm512_add_pd(vEps, pd2));
                      const __m512d diff = DgMinusDp ? _mm512_sub_pd(dg, dp) : _mm512_sub_pd(dp, dg);
                      const __m512d d = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(diff), kAbsMask));
                      const __mmask8 m05 = _mm512_mask_cmp_pd_mask(active, d, v05, _CMP_LT_OQ);
                      const __mmask8 m10 = _mm512_mask_cmp_pd_mask(active, d, v10, _CMP_LT_OQ);
                      const __mmask8 m20 = _mm512_mask_cmp_pd_mask(active, d, v20, _CMP_LT_OQ);
                      const __mmask8 m40 = _mm512_mask_cmp_pd_mask(active, d, v40, _CMP_LT_OQ);
                      const uint32_t packed = (uint32_t)m05 | ((uint32_t)m10 << 8) | ((uint32_t)m20 << 16) | ((uint32_t)m40 << 24);
                      q4 += (uint64_t)popcnt32(packed);
                      cnt += (uint64_t)popcnt32((uint32_t)active);
                    }
                  }
                }
              }
              break;
            }
            pos = (pos + 1) & hmask;
          }
        }
      }
    }
    if constexpr (PerAtom) {
      q4Out[a - a0] = q4;
      cntOut[a - a0] = cnt;
    } else {
      totQ4 = q4;
      totCnt = cnt;
    }
  }
  if constexpr (!PerAtom) {
    *q4Out = totQ4;
    *cntOut = totCnt;
  }
}

template <bool UseFma>
#if OF3_X86_RUNTIME_AVX512
#if defined(__clang__)
__attribute__((target("avx512f,popcnt")))
#else
__attribute__((target("avx512f,popcnt"), optimize("fp-contract=off")))
#endif
#endif
static inline size_t scanDiffAtomAvx512(uint32_t a, int tl, bool rf3, bool nucA, bool can30,
                                        double ax, double ay, double az,
                                        int64_t cx, int64_t cy, int64_t cz,
                                        const uint32_t* __restrict__ htab, size_t hmask,
                                        const DiffVox* __restrict__ buckets,
                                        const double* __restrict__ tx, const double* __restrict__ ty, const double* __restrict__ tz,
                                        const uint32_t* __restrict__ cellB, const int* __restrict__ cellTok,
                                        const uint8_t* __restrict__ cellNuc,
                                        uint32_t* __restrict__ outB, double* __restrict__ outDg) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const __m512d vax = _mm512_set1_pd(ax), vay = _mm512_set1_pd(ay), vaz = _mm512_set1_pd(az);
  const __m512d vEps = _mm512_set1_pd(EPS);
  const __m256i va = _mm256_set1_epi32((int)a);
  const __m256i vtl = _mm256_set1_epi32(tl);
  const int64_t rad = can30 ? 2 : 1;
  const bool uniformCut = !rf3 || !can30;
  size_t nH = 0;

  if (uniformCut) {
    const double uCut = nucA ? 30.0 : 15.0;
    const __m512d vCut = _mm512_set1_pd(uCut), vCutSq = _mm512_set1_pd(uCut * uCut);
    for (int64_t dxi = -rad; dxi <= rad; ++dxi) {
      for (int64_t dyi = -rad; dyi <= rad; ++dyi) {
        for (int64_t dzi = -rad; dzi <= rad; ++dzi) {
          const int64_t qx = cx + dxi, qy = cy + dyi, qz = cz + dzi;
          size_t pos = (size_t)hashVoxel(qx, qy, qz) & hmask;
          while (true) {
            const uint32_t slot = htab[pos];
            if (slot == 0u) break;
            const DiffVox& bk = buckets[(size_t)(slot - 1u)];
            if (bk.cx == qx && bk.cy == qy && bk.cz == qz) {
              int p = bk.start;
              const int end = bk.start + bk.count;
              for (; p + 8 <= end; p += 8) {
                const __m512d dx = _mm512_sub_pd(vax, _mm512_loadu_pd(tx + p));
                const __m512d dy = _mm512_sub_pd(vay, _mm512_loadu_pd(ty + p));
                const __m512d dz = _mm512_sub_pd(vaz, _mm512_loadu_pd(tz + p));
                __m512d d2;
                if constexpr (UseFma) {
                  d2 = _mm512_fmadd_pd(dz, dz, _mm512_fmadd_pd(dy, dy, _mm512_mul_pd(dx, dx)));
                } else {
                  d2 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(dx, dx), _mm512_mul_pd(dy, dy)), _mm512_mul_pd(dz, dz));
                }
                const __m512d g2 = _mm512_add_pd(vEps, d2);
                __mmask8 mCut2 = _mm512_cmp_pd_mask(g2, vCutSq, _CMP_LT_OQ);
                if (mCut2 == 0) continue;
                const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cellB + p));
                const unsigned eqA = (unsigned)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(vb, va)));
                mCut2 &= (__mmask8)(~eqA);
                if (rf3) {
                  const __m256i vtok = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cellTok + p));
                  const unsigned eqT = (unsigned)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(vtok, vtl)));
                  mCut2 &= (__mmask8)(~eqT);
                }
                if (mCut2 == 0) continue;
                const __m512d dg = _mm512_sqrt_pd(g2);
                uint32_t active = (uint32_t)_mm512_mask_cmp_pd_mask(mCut2, dg, vCut, _CMP_LT_OQ);
                if (active == 0u) continue;
                alignas(64) double dgBuf[8];
                _mm512_store_pd(dgBuf, dg);
                while (active) {
                  const int lane = ctz64((uint64_t)active);
                  active &= active - 1u;
                  outB[nH] = cellB[p + lane];
                  outDg[nH] = dgBuf[lane];
                  ++nH;
                }
              }
              if (p < end) {
                const __mmask8 kTail = (__mmask8)((1u << (end - p)) - 1u);
                const __m512d dx = _mm512_sub_pd(vax, _mm512_loadu_pd(tx + p));
                const __m512d dy = _mm512_sub_pd(vay, _mm512_loadu_pd(ty + p));
                const __m512d dz = _mm512_sub_pd(vaz, _mm512_loadu_pd(tz + p));
                __m512d d2;
                if constexpr (UseFma) {
                  d2 = _mm512_fmadd_pd(dz, dz, _mm512_fmadd_pd(dy, dy, _mm512_mul_pd(dx, dx)));
                } else {
                  d2 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(dx, dx), _mm512_mul_pd(dy, dy)), _mm512_mul_pd(dz, dz));
                }
                const __m512d g2 = _mm512_add_pd(vEps, d2);
                __mmask8 mCut2 = _mm512_mask_cmp_pd_mask(kTail, g2, vCutSq, _CMP_LT_OQ);
                if (mCut2 != 0) {
                  const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cellB + p));
                  const unsigned eqA = (unsigned)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(vb, va)));
                  mCut2 &= (__mmask8)(~eqA);
                  if (rf3) {
                    const __m256i vtok = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cellTok + p));
                    const unsigned eqT = (unsigned)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(vtok, vtl)));
                    mCut2 &= (__mmask8)(~eqT);
                  }
                  if (mCut2 != 0) {
                    const __m512d dg = _mm512_sqrt_pd(g2);
                    uint32_t active = (uint32_t)_mm512_mask_cmp_pd_mask(mCut2, dg, vCut, _CMP_LT_OQ);
                    if (active != 0u) {
                      alignas(64) double dgBuf[8];
                      _mm512_store_pd(dgBuf, dg);
                      while (active) {
                        const int lane = ctz64((uint64_t)active);
                        active &= active - 1u;
                        outB[nH] = cellB[p + lane];
                        outDg[nH] = dgBuf[lane];
                        ++nH;
                      }
                    }
                  }
                }
              }
              break;
            }
            pos = (pos + 1) & hmask;
          }
        }
      }
    }
    return nH;
  }

  const __m512d vCutSqMax = _mm512_set1_pd(900.0);
  for (int64_t dxi = -2; dxi <= 2; ++dxi) {
    const bool ox = (dxi == -2 || dxi == 2);
    for (int64_t dyi = -2; dyi <= 2; ++dyi) {
      const bool oxy = ox || (dyi == -2 || dyi == 2);
      for (int64_t dzi = -2; dzi <= 2; ++dzi) {
        const bool outerShell = oxy || (dzi == -2 || dzi == 2);
        const int64_t qx = cx + dxi, qy = cy + dyi, qz = cz + dzi;
        size_t pos = (size_t)hashVoxel(qx, qy, qz) & hmask;
        while (true) {
          const uint32_t slot = htab[pos];
          if (slot == 0u) break;
          const DiffVox& bk = buckets[(size_t)(slot - 1u)];
          if (bk.cx == qx && bk.cy == qy && bk.cz == qz) {
            if (!nucA && outerShell && bk.minNucTok >= tl) break;
            const int end = bk.start + bk.count;
            for (int p = bk.start; p < end; p += 8) {
              const int rem = end - p;
              const __mmask8 kTail = rem >= 8 ? (__mmask8)0xFFu : (__mmask8)((1u << rem) - 1u);
              const __m512d dx = _mm512_sub_pd(vax, _mm512_loadu_pd(tx + p));
              const __m512d dy = _mm512_sub_pd(vay, _mm512_loadu_pd(ty + p));
              const __m512d dz = _mm512_sub_pd(vaz, _mm512_loadu_pd(tz + p));
              __m512d d2;
              if constexpr (UseFma) {
                d2 = _mm512_fmadd_pd(dz, dz, _mm512_fmadd_pd(dy, dy, _mm512_mul_pd(dx, dx)));
              } else {
                d2 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(dx, dx), _mm512_mul_pd(dy, dy)), _mm512_mul_pd(dz, dz));
              }
              const __m512d g2 = _mm512_add_pd(vEps, d2);
              __mmask8 mMax = _mm512_mask_cmp_pd_mask(kTail, g2, vCutSqMax, _CMP_LT_OQ);
              if (mMax == 0) continue;
              const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cellB + p));
              const unsigned eqA = (unsigned)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(vb, va)));
              const __m256i vtok = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(cellTok + p));
              const unsigned eqT = (unsigned)_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(vtok, vtl)));
              uint32_t cand = (uint32_t)(mMax & (__mmask8)(~(eqA | eqT)));
              if (cand == 0u) continue;
              alignas(64) double g2Buf[8];
              _mm512_store_pd(g2Buf, g2);
              uint32_t pass2 = 0u;
              alignas(64) double cutBuf[8] = {15.0, 15.0, 15.0, 15.0, 15.0, 15.0, 15.0, 15.0};
              uint32_t tmpC = cand;
              while (tmpC) {
                const int lane = ctz64((uint64_t)tmpC);
                tmpC &= tmpC - 1u;
                const int ctok = cellTok[p + lane];
                const bool is30 = (ctok < tl) ? (cellNuc[p + lane] != 0) : nucA;
                const double c = is30 ? 30.0 : 15.0;
                if (g2Buf[lane] < c * c) {
                  cutBuf[lane] = c;
                  pass2 |= (1u << lane);
                }
              }
              if (pass2 == 0u) continue;
              const __m512d dg = _mm512_sqrt_pd(g2);
              uint32_t active = (uint32_t)_mm512_mask_cmp_pd_mask((__mmask8)pass2, dg, _mm512_load_pd(cutBuf), _CMP_LT_OQ);
              if (active == 0u) continue;
              alignas(64) double dgBuf[8];
              _mm512_store_pd(dgBuf, dg);
              while (active) {
                const int lane = ctz64((uint64_t)active);
                active &= active - 1u;
                outB[nH] = cellB[p + lane];
                outDg[nH] = dgBuf[lane];
                ++nH;
              }
            }
            break;
          }
          pos = (pos + 1) & hmask;
        }
      }
    }
  }
  return nH;
}

template <bool UseFma>
#if OF3_X86_RUNTIME_AVX512
#if defined(__clang__)
__attribute__((target("avx512f")))
#else
__attribute__((target("avx512f"), optimize("fp-contract=off")))
#endif
#endif
static inline void computeDiffDpAvx512(double px0, double px1, double px2, double sh, bool wantGrad,
                                       const uint32_t* __restrict__ hitB, const double* __restrict__ hitDg, size_t nH,
                                       const double* __restrict__ xpL, const double* __restrict__ ypL, const double* __restrict__ zpL,
                                       double* __restrict__ hitDel, double* __restrict__ hitDp, double* __restrict__ hitDiff) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const __m512d vp0 = _mm512_set1_pd(px0), vp1 = _mm512_set1_pd(px1), vp2 = _mm512_set1_pd(px2);
  const __m512d vEps = _mm512_set1_pd(EPS), vSh = _mm512_set1_pd(sh);
  const __m512i kAbsMask = _mm512_set1_epi64(0x7fffffffffffffffLL);
  size_t h = 0;
  for (; h + 8 <= nH; h += 8) {
    const uint32_t b0 = hitB[h + 0], b1 = hitB[h + 1], b2 = hitB[h + 2], b3 = hitB[h + 3];
    const uint32_t b4 = hitB[h + 4], b5 = hitB[h + 5], b6 = hitB[h + 6], b7 = hitB[h + 7];
    const __m512d bx = _mm512_setr_pd(xpL[b0], xpL[b1], xpL[b2], xpL[b3], xpL[b4], xpL[b5], xpL[b6], xpL[b7]);
    const __m512d by = _mm512_setr_pd(ypL[b0], ypL[b1], ypL[b2], ypL[b3], ypL[b4], ypL[b5], ypL[b6], ypL[b7]);
    const __m512d bz = _mm512_setr_pd(zpL[b0], zpL[b1], zpL[b2], zpL[b3], zpL[b4], zpL[b5], zpL[b6], zpL[b7]);
    const __m512d dx = _mm512_sub_pd(vp0, bx);
    const __m512d dy = _mm512_sub_pd(vp1, by);
    const __m512d dz = _mm512_sub_pd(vp2, bz);
    __m512d d2;
    if constexpr (UseFma) {
      d2 = _mm512_fmadd_pd(dz, dz, _mm512_fmadd_pd(dy, dy, _mm512_mul_pd(dx, dx)));
    } else {
      d2 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(dx, dx), _mm512_mul_pd(dy, dy)), _mm512_mul_pd(dz, dz));
    }
    const __m512d dp = _mm512_sqrt_pd(_mm512_add_pd(vEps, d2));
    const __m512d dg = _mm512_loadu_pd(hitDg + h);
    const __m512d diff = _mm512_add_pd(_mm512_sub_pd(dp, dg), vSh);
    const __m512d del = _mm512_castsi512_pd(_mm512_and_si512(_mm512_castpd_si512(diff), kAbsMask));
    _mm512_storeu_pd(hitDel + h, del);
    if (wantGrad) {
      _mm512_storeu_pd(hitDp + h, dp);
      _mm512_storeu_pd(hitDiff + h, diff);
    }
  }
  for (; h < nH; ++h) {
    const uint32_t b = hitB[h];
    const double dx = px0 - xpL[b], dy = px1 - ypL[b], dz = px2 - zpL[b];
    double d2;
    if constexpr (UseFma) {
      d2 = std::fma(dz, dz, std::fma(dy, dy, dx * dx));
    } else {
      d2 = ((dx * dx) + (dy * dy)) + (dz * dz);
    }
    const double dp = std::sqrt(EPS + d2);
    const double diff = dp - hitDg[h] + sh;
    hitDel[h] = std::fabs(diff);
    if (wantGrad) {
      hitDp[h] = dp;
      hitDiff[h] = diff;
    }
  }
}

#if OF3_X86_RUNTIME_AVX512
#if defined(__clang__)
__attribute__((target("avx512f")))
#else
__attribute__((target("avx512f"), optimize("fp-contract=off")))
#endif
#endif
static inline void computeDiffGradGAvx512(const double* __restrict__ hitDe, const double* __restrict__ hitDiff,
                                          const double* __restrict__ hitDp, double* __restrict__ gradG, size_t nH) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const __m512d vZero = _mm512_setzero_pd();
  const __m512d vPos1 = _mm512_set1_pd(1.0);
  const __m512d vNeg1 = _mm512_set1_pd(-1.0);
  size_t h = 0;
  for (; h + 8 <= nH; h += 8) {
    const __m512d de = _mm512_loadu_pd(hitDe + h);
    const __m512d diff = _mm512_loadu_pd(hitDiff + h);
    const __m512d dp = _mm512_loadu_pd(hitDp + h);
    const __mmask8 pos = _mm512_cmp_pd_mask(diff, vZero, _CMP_GT_OQ);
    const __m512d sgn = _mm512_mask_blend_pd(pos, vNeg1, vPos1);
    _mm512_storeu_pd(gradG + h, _mm512_div_pd(_mm512_mul_pd(de, sgn), dp));
  }
  for (; h < nH; ++h) {
    gradG[h] = hitDe[h] * (hitDiff[h] > 0 ? 1 : -1) / hitDp[h];
  }
}

#if OF3_X86_RUNTIME_AVX512
#if defined(__clang__)
__attribute__((target("avx512f")))
#else
__attribute__((target("avx512f"), optimize("fp-contract=off")))
#endif
#endif
static inline void scatterDiffPartitionAvx512(size_t M, size_t k0, size_t k1, double negScaleW, double denEps,
                                              const AtomGradSlice* __restrict__ atomSlices,
                                              const size_t* __restrict__ live,
                                              const double* __restrict__ xpL, const double* __restrict__ ypL, const double* __restrict__ zpL,
                                              double* __restrict__ dxPtr) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const __m512d vNegScaleW = _mm512_set1_pd(negScaleW);
  const __m512d vDenEps = _mm512_set1_pd(denEps);
  alignas(64) double gxBuf[8], gyBuf[8], gzBuf[8];
  for (size_t a = 0; a < M; ++a) {
    const AtomGradSlice& sl = atomSlices[a];
    const size_t nH = sl.count;
    if (nH == 0) continue;
    const uint32_t* sb = sl.b;
    const double* sg = sl.g;
    if (a >= k0 && a < k1) {
      const double ax = xpL[a], ay = ypL[a], az = zpL[a];
      const __m512d vax = _mm512_set1_pd(ax), vay = _mm512_set1_pd(ay), vaz = _mm512_set1_pd(az);
      const size_t ll = live[a] * 3;
      double dx0 = dxPtr[ll + 0], dx1 = dxPtr[ll + 1], dx2 = dxPtr[ll + 2];
      size_t h = 0;
      for (; h + 8 <= nH; h += 8) {
        const uint32_t b0 = sb[h + 0], b1 = sb[h + 1], b2 = sb[h + 2], b3 = sb[h + 3];
        const uint32_t b4 = sb[h + 4], b5 = sb[h + 5], b6 = sb[h + 6], b7 = sb[h + 7];
        const __m512d bx = _mm512_setr_pd(xpL[b0], xpL[b1], xpL[b2], xpL[b3], xpL[b4], xpL[b5], xpL[b6], xpL[b7]);
        const __m512d by = _mm512_setr_pd(ypL[b0], ypL[b1], ypL[b2], ypL[b3], ypL[b4], ypL[b5], ypL[b6], ypL[b7]);
        const __m512d bz = _mm512_setr_pd(zpL[b0], zpL[b1], zpL[b2], zpL[b3], zpL[b4], zpL[b5], zpL[b6], zpL[b7]);
        const __m512d c = _mm512_mul_pd(vNegScaleW, _mm512_loadu_pd(sg + h));
        _mm512_store_pd(gxBuf, _mm512_div_pd(_mm512_mul_pd(c, _mm512_sub_pd(vax, bx)), vDenEps));
        _mm512_store_pd(gyBuf, _mm512_div_pd(_mm512_mul_pd(c, _mm512_sub_pd(vay, by)), vDenEps));
        _mm512_store_pd(gzBuf, _mm512_div_pd(_mm512_mul_pd(c, _mm512_sub_pd(vaz, bz)), vDenEps));
        for (int j = 0; j < 8; ++j) {
          dx0 += gxBuf[j];
          dx1 += gyBuf[j];
          dx2 += gzBuf[j];
          const uint32_t b = sb[h + (size_t)j];
          if ((size_t)b >= k0 && (size_t)b < k1) {
            const size_t mm = live[b] * 3;
            dxPtr[mm + 0] -= gxBuf[j];
            dxPtr[mm + 1] -= gyBuf[j];
            dxPtr[mm + 2] -= gzBuf[j];
          }
        }
      }
      for (; h < nH; ++h) {
        const uint32_t b = sb[h];
        const double c = negScaleW * sg[h];
        const double gx = c * (ax - xpL[b]) / denEps;
        const double gy = c * (ay - ypL[b]) / denEps;
        const double gz = c * (az - zpL[b]) / denEps;
        dx0 += gx;
        dx1 += gy;
        dx2 += gz;
        if ((size_t)b >= k0 && (size_t)b < k1) {
          const size_t mm = live[b] * 3;
          dxPtr[mm + 0] -= gx;
          dxPtr[mm + 1] -= gy;
          dxPtr[mm + 2] -= gz;
        }
      }
      dxPtr[ll + 0] = dx0;
      dxPtr[ll + 1] = dx1;
      dxPtr[ll + 2] = dx2;
    } else {
      if ((size_t)sb[nH - 1] < k0 || (size_t)sb[0] >= k1) continue;
      size_t lo = 0, hi = nH;
      while (lo < hi) {
        const size_t mid = lo + ((hi - lo) >> 1);
        if ((size_t)sb[mid] < k0) lo = mid + 1;
        else hi = mid;
      }
      const size_t hLo = lo;
      hi = nH;
      while (lo < hi) {
        const size_t mid = lo + ((hi - lo) >> 1);
        if ((size_t)sb[mid] < k1) lo = mid + 1;
        else hi = mid;
      }
      const size_t hHi = lo;
      if (hLo >= hHi) continue;
      const double ax = xpL[a], ay = ypL[a], az = zpL[a];
      const __m512d vax = _mm512_set1_pd(ax), vay = _mm512_set1_pd(ay), vaz = _mm512_set1_pd(az);
      size_t h = hLo;
      for (; h + 8 <= hHi; h += 8) {
        const uint32_t b0 = sb[h + 0], b1 = sb[h + 1], b2 = sb[h + 2], b3 = sb[h + 3];
        const uint32_t b4 = sb[h + 4], b5 = sb[h + 5], b6 = sb[h + 6], b7 = sb[h + 7];
        const __m512d bx = _mm512_setr_pd(xpL[b0], xpL[b1], xpL[b2], xpL[b3], xpL[b4], xpL[b5], xpL[b6], xpL[b7]);
        const __m512d by = _mm512_setr_pd(ypL[b0], ypL[b1], ypL[b2], ypL[b3], ypL[b4], ypL[b5], ypL[b6], ypL[b7]);
        const __m512d bz = _mm512_setr_pd(zpL[b0], zpL[b1], zpL[b2], zpL[b3], zpL[b4], zpL[b5], zpL[b6], zpL[b7]);
        const __m512d c = _mm512_mul_pd(vNegScaleW, _mm512_loadu_pd(sg + h));
        _mm512_store_pd(gxBuf, _mm512_div_pd(_mm512_mul_pd(c, _mm512_sub_pd(vax, bx)), vDenEps));
        _mm512_store_pd(gyBuf, _mm512_div_pd(_mm512_mul_pd(c, _mm512_sub_pd(vay, by)), vDenEps));
        _mm512_store_pd(gzBuf, _mm512_div_pd(_mm512_mul_pd(c, _mm512_sub_pd(vaz, bz)), vDenEps));
        for (int j = 0; j < 8; ++j) {
          const size_t mm = live[sb[h + (size_t)j]] * 3;
          dxPtr[mm + 0] -= gxBuf[j];
          dxPtr[mm + 1] -= gyBuf[j];
          dxPtr[mm + 2] -= gzBuf[j];
        }
      }
      for (; h < hHi; ++h) {
        const uint32_t b = sb[h];
        const double c = negScaleW * sg[h];
        const size_t mm = live[b] * 3;
        dxPtr[mm + 0] -= c * (ax - xpL[b]) / denEps;
        dxPtr[mm + 1] -= c * (ay - ypL[b]) / denEps;
        dxPtr[mm + 2] -= c * (az - zpL[b]) / denEps;
      }
    }
  }
}
#endif  // AVX512

#if !defined(__CUDACC__) && (OF3_X86_RUNTIME_AVX2 || defined(__AVX2__))
template <bool DgMinusDp, bool PerAtom, bool UseFma>
#if OF3_X86_RUNTIME_AVX2
#if defined(__FMA__)
#if defined(__clang__)
__attribute__((target("avx2,fma,popcnt")))
#else
__attribute__((target("avx2,fma,popcnt"), optimize("fp-contract=off")))
#endif
#else
#if defined(__clang__)
__attribute__((target("avx2,popcnt")))
#else
__attribute__((target("avx2,popcnt"), optimize("fp-contract=off")))
#endif
#endif
#endif
static inline void queryLddtRangeAvx2(size_t a0, size_t a1, const size_t* __restrict__ live,
                                      const double* __restrict__ x, const double* __restrict__ xt,
                                      const uint32_t* __restrict__ htab, size_t hmask,
                                      const LddtVox* __restrict__ buckets,
                                      double invCell, double cut, double cutSq,
                                      const double* __restrict__ tx, const double* __restrict__ ty, const double* __restrict__ tz,
                                      const double* __restrict__ px, const double* __restrict__ py, const double* __restrict__ pz,
                                      const uint64_t* __restrict__ idx,
                                      uint64_t* __restrict__ q4Out, uint64_t* __restrict__ cntOut) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const __m256d vEps = _mm256_set1_pd(EPS);
  const __m256d vCutSq = _mm256_set1_pd(cutSq), vCut = _mm256_set1_pd(cut);
  const __m256d v05 = _mm256_set1_pd(0.5), v10 = _mm256_set1_pd(1.0);
  const __m256d v20 = _mm256_set1_pd(2.0), v40 = _mm256_set1_pd(4.0);
  const __m256d vSign = _mm256_set1_pd(-0.0);
  uint64_t totQ4 = PerAtom ? 0ull : *q4Out;
  uint64_t totCnt = PerAtom ? 0ull : *cntOut;

  for (size_t a = a0; a < a1; ++a) {
    const size_t l = live[a];
    const double lx = xt[l * 3 + 0], ly = xt[l * 3 + 1], lz = xt[l * 3 + 2];
    const double plx = x[l * 3 + 0], ply = x[l * 3 + 1], plz = x[l * 3 + 2];
    const int64_t cx = (int64_t)std::floor(lx * invCell);
    const int64_t cy = (int64_t)std::floor(ly * invCell);
    const int64_t cz = (int64_t)std::floor(lz * invCell);
    const __m256d vlx = _mm256_set1_pd(lx), vly = _mm256_set1_pd(ly), vlz = _mm256_set1_pd(lz);
    const __m256d vplx = _mm256_set1_pd(plx), vply = _mm256_set1_pd(ply), vplz = _mm256_set1_pd(plz);
    const __m256i vl = _mm256_set1_epi64x((long long)l);
    uint64_t q4 = PerAtom ? q4Out[a - a0] : totQ4;
    uint64_t cnt = PerAtom ? cntOut[a - a0] : totCnt;

    for (int64_t dxi = -1; dxi <= 1; ++dxi) {
      for (int64_t dyi = -1; dyi <= 1; ++dyi) {
        for (int64_t dzi = -1; dzi <= 1; ++dzi) {
          const int64_t qx = cx + dxi, qy = cy + dyi, qz = cz + dzi;
          size_t pos = (size_t)hashVoxel(qx, qy, qz) & hmask;
          while (true) {
            const uint32_t slot = htab[pos];
            if (slot == 0u) break;
            const LddtVox& bk = buckets[(size_t)(slot - 1u)];
            if (bk.cx == qx && bk.cy == qy && bk.cz == qz) {
              int p = bk.start;
              const int end = bk.start + bk.count;
              for (; p + 4 <= end; p += 4) {
                const __m256d dx = _mm256_sub_pd(vlx, _mm256_loadu_pd(tx + p));
                const __m256d dy = _mm256_sub_pd(vly, _mm256_loadu_pd(ty + p));
                const __m256d dz = _mm256_sub_pd(vlz, _mm256_loadu_pd(tz + p));
                __m256d d2;
                if constexpr (UseFma) {
#if defined(__FMA__)
                  d2 = _mm256_fmadd_pd(dz, dz, _mm256_fmadd_pd(dy, dy, _mm256_mul_pd(dx, dx)));
#endif
                } else {
                  d2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(dx, dx), _mm256_mul_pd(dy, dy)), _mm256_mul_pd(dz, dz));
                }
                const __m256d g2 = _mm256_add_pd(vEps, d2);
                uint32_t mCut2 = (uint32_t)_mm256_movemask_pd(_mm256_cmp_pd(g2, vCutSq, _CMP_LT_OQ));
                if (mCut2 == 0u) continue;
                const __m256i vidx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(idx + p));
                const uint32_t eqL = (uint32_t)_mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(vidx, vl)));
                mCut2 &= (~eqL) & 15u;
                if (mCut2 == 0u) continue;
                const __m256d dg = _mm256_sqrt_pd(g2);
                const uint32_t active = mCut2 & (uint32_t)_mm256_movemask_pd(_mm256_cmp_pd(dg, vCut, _CMP_LT_OQ));
                if (active == 0u) continue;
                const __m256d pdx = _mm256_sub_pd(vplx, _mm256_loadu_pd(px + p));
                const __m256d pdy = _mm256_sub_pd(vply, _mm256_loadu_pd(py + p));
                const __m256d pdz = _mm256_sub_pd(vplz, _mm256_loadu_pd(pz + p));
                __m256d pd2;
                if constexpr (UseFma) {
#if defined(__FMA__)
                  pd2 = _mm256_fmadd_pd(pdz, pdz, _mm256_fmadd_pd(pdy, pdy, _mm256_mul_pd(pdx, pdx)));
#endif
                } else {
                  pd2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(pdx, pdx), _mm256_mul_pd(pdy, pdy)), _mm256_mul_pd(pdz, pdz));
                }
                const __m256d dp = _mm256_sqrt_pd(_mm256_add_pd(vEps, pd2));
                const __m256d diff = DgMinusDp ? _mm256_sub_pd(dg, dp) : _mm256_sub_pd(dp, dg);
                const __m256d d = _mm256_andnot_pd(vSign, diff);
                const uint32_t m05 = (uint32_t)_mm256_movemask_pd(_mm256_cmp_pd(d, v05, _CMP_LT_OQ)) & active;
                const uint32_t m10 = (uint32_t)_mm256_movemask_pd(_mm256_cmp_pd(d, v10, _CMP_LT_OQ)) & active;
                const uint32_t m20 = (uint32_t)_mm256_movemask_pd(_mm256_cmp_pd(d, v20, _CMP_LT_OQ)) & active;
                const uint32_t m40 = (uint32_t)_mm256_movemask_pd(_mm256_cmp_pd(d, v40, _CMP_LT_OQ)) & active;
                const uint32_t packed = m05 | (m10 << 4) | (m20 << 8) | (m40 << 12);
                q4 += (uint64_t)popcnt32(packed);
                cnt += (uint64_t)popcnt32(active);
              }
              if (p < end) {
                const uint32_t kTail = (1u << (end - p)) - 1u;
                const __m256d dx = _mm256_sub_pd(vlx, _mm256_loadu_pd(tx + p));
                const __m256d dy = _mm256_sub_pd(vly, _mm256_loadu_pd(ty + p));
                const __m256d dz = _mm256_sub_pd(vlz, _mm256_loadu_pd(tz + p));
                __m256d d2;
                if constexpr (UseFma) {
#if defined(__FMA__)
                  d2 = _mm256_fmadd_pd(dz, dz, _mm256_fmadd_pd(dy, dy, _mm256_mul_pd(dx, dx)));
#endif
                } else {
                  d2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(dx, dx), _mm256_mul_pd(dy, dy)), _mm256_mul_pd(dz, dz));
                }
                const __m256d g2 = _mm256_add_pd(vEps, d2);
                uint32_t mCut2 = (uint32_t)_mm256_movemask_pd(_mm256_cmp_pd(g2, vCutSq, _CMP_LT_OQ)) & kTail;
                if (mCut2 != 0u) {
                  const __m256i vidx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(idx + p));
                  const uint32_t eqL = (uint32_t)_mm256_movemask_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64(vidx, vl)));
                  mCut2 &= (~eqL) & 15u;
                  if (mCut2 != 0u) {
                    const __m256d dg = _mm256_sqrt_pd(g2);
                    const uint32_t active = mCut2 & (uint32_t)_mm256_movemask_pd(_mm256_cmp_pd(dg, vCut, _CMP_LT_OQ));
                    if (active != 0u) {
                      const __m256d pdx = _mm256_sub_pd(vplx, _mm256_loadu_pd(px + p));
                      const __m256d pdy = _mm256_sub_pd(vply, _mm256_loadu_pd(py + p));
                      const __m256d pdz = _mm256_sub_pd(vplz, _mm256_loadu_pd(pz + p));
                      __m256d pd2;
                      if constexpr (UseFma) {
#if defined(__FMA__)
                        pd2 = _mm256_fmadd_pd(pdz, pdz, _mm256_fmadd_pd(pdy, pdy, _mm256_mul_pd(pdx, pdx)));
#endif
                      } else {
                        pd2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(pdx, pdx), _mm256_mul_pd(pdy, pdy)), _mm256_mul_pd(pdz, pdz));
                      }
                      const __m256d dp = _mm256_sqrt_pd(_mm256_add_pd(vEps, pd2));
                      const __m256d diff = DgMinusDp ? _mm256_sub_pd(dg, dp) : _mm256_sub_pd(dp, dg);
                      const __m256d d = _mm256_andnot_pd(vSign, diff);
                      const uint32_t m05 = (uint32_t)_mm256_movemask_pd(_mm256_cmp_pd(d, v05, _CMP_LT_OQ)) & active;
                      const uint32_t m10 = (uint32_t)_mm256_movemask_pd(_mm256_cmp_pd(d, v10, _CMP_LT_OQ)) & active;
                      const uint32_t m20 = (uint32_t)_mm256_movemask_pd(_mm256_cmp_pd(d, v20, _CMP_LT_OQ)) & active;
                      const uint32_t m40 = (uint32_t)_mm256_movemask_pd(_mm256_cmp_pd(d, v40, _CMP_LT_OQ)) & active;
                      const uint32_t packed = m05 | (m10 << 4) | (m20 << 8) | (m40 << 12);
                      q4 += (uint64_t)popcnt32(packed);
                      cnt += (uint64_t)popcnt32(active);
                    }
                  }
                }
              }
              break;
            }
            pos = (pos + 1) & hmask;
          }
        }
      }
    }
    if constexpr (PerAtom) {
      q4Out[a - a0] = q4;
      cntOut[a - a0] = cnt;
    } else {
      totQ4 = q4;
      totCnt = cnt;
    }
  }
  if constexpr (!PerAtom) {
    *q4Out = totQ4;
    *cntOut = totCnt;
  }
}

template <bool UseFma>
#if OF3_X86_RUNTIME_AVX2
#if defined(__FMA__)
#if defined(__clang__)
__attribute__((target("avx2,fma,popcnt")))
#else
__attribute__((target("avx2,fma,popcnt"), optimize("fp-contract=off")))
#endif
#else
#if defined(__clang__)
__attribute__((target("avx2,popcnt")))
#else
__attribute__((target("avx2,popcnt"), optimize("fp-contract=off")))
#endif
#endif
#endif
static inline size_t scanDiffAtomAvx2(uint32_t a, int tl, bool rf3, bool nucA, bool can30,
                                      double ax, double ay, double az,
                                      int64_t cx, int64_t cy, int64_t cz,
                                      const uint32_t* __restrict__ htab, size_t hmask,
                                      const DiffVox* __restrict__ buckets,
                                      const double* __restrict__ tx, const double* __restrict__ ty, const double* __restrict__ tz,
                                      const uint32_t* __restrict__ cellB, const int* __restrict__ cellTok,
                                      const uint8_t* __restrict__ cellNuc,
                                      uint32_t* __restrict__ outB, double* __restrict__ outDg) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const __m256d vax = _mm256_set1_pd(ax), vay = _mm256_set1_pd(ay), vaz = _mm256_set1_pd(az);
  const __m256d vEps = _mm256_set1_pd(EPS);
  const __m128i va = _mm_set1_epi32((int)a);
  const __m128i vtl = _mm_set1_epi32(tl);
  const int64_t rad = can30 ? 2 : 1;
  const bool uniformCut = !rf3 || !can30;
  size_t nH = 0;

  if (uniformCut) {
    const double uCut = nucA ? 30.0 : 15.0;
    const __m256d vCut = _mm256_set1_pd(uCut), vCutSq = _mm256_set1_pd(uCut * uCut);
    for (int64_t dxi = -rad; dxi <= rad; ++dxi) {
      for (int64_t dyi = -rad; dyi <= rad; ++dyi) {
        for (int64_t dzi = -rad; dzi <= rad; ++dzi) {
          const int64_t qx = cx + dxi, qy = cy + dyi, qz = cz + dzi;
          size_t pos = (size_t)hashVoxel(qx, qy, qz) & hmask;
          while (true) {
            const uint32_t slot = htab[pos];
            if (slot == 0u) break;
            const DiffVox& bk = buckets[(size_t)(slot - 1u)];
            if (bk.cx == qx && bk.cy == qy && bk.cz == qz) {
              int p = bk.start;
              const int end = bk.start + bk.count;
              for (; p + 4 <= end; p += 4) {
                const __m256d dx = _mm256_sub_pd(vax, _mm256_loadu_pd(tx + p));
                const __m256d dy = _mm256_sub_pd(vay, _mm256_loadu_pd(ty + p));
                const __m256d dz = _mm256_sub_pd(vaz, _mm256_loadu_pd(tz + p));
                __m256d d2;
                if constexpr (UseFma) {
#if defined(__FMA__)
                  d2 = _mm256_fmadd_pd(dz, dz, _mm256_fmadd_pd(dy, dy, _mm256_mul_pd(dx, dx)));
#endif
                } else {
                  d2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(dx, dx), _mm256_mul_pd(dy, dy)), _mm256_mul_pd(dz, dz));
                }
                const __m256d g2 = _mm256_add_pd(vEps, d2);
                uint32_t mCut2 = (uint32_t)_mm256_movemask_pd(_mm256_cmp_pd(g2, vCutSq, _CMP_LT_OQ));
                if (mCut2 == 0u) continue;
                const __m128i vb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(cellB + p));
                const uint32_t eqA = (uint32_t)_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(vb, va)));
                mCut2 &= (~eqA) & 15u;
                if (rf3) {
                  const __m128i vtok = _mm_loadu_si128(reinterpret_cast<const __m128i*>(cellTok + p));
                  const uint32_t eqT = (uint32_t)_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(vtok, vtl)));
                  mCut2 &= (~eqT) & 15u;
                }
                if (mCut2 == 0u) continue;
                const __m256d dg = _mm256_sqrt_pd(g2);
                uint32_t active = mCut2 & (uint32_t)_mm256_movemask_pd(_mm256_cmp_pd(dg, vCut, _CMP_LT_OQ));
                if (active == 0u) continue;
                alignas(32) double dgBuf[4];
                _mm256_store_pd(dgBuf, dg);
                while (active) {
                  const int lane = ctz64((uint64_t)active);
                  active &= active - 1u;
                  outB[nH] = cellB[p + lane];
                  outDg[nH] = dgBuf[lane];
                  ++nH;
                }
              }
              if (p < end) {
                const uint32_t kTail = (1u << (end - p)) - 1u;
                const __m256d dx = _mm256_sub_pd(vax, _mm256_loadu_pd(tx + p));
                const __m256d dy = _mm256_sub_pd(vay, _mm256_loadu_pd(ty + p));
                const __m256d dz = _mm256_sub_pd(vaz, _mm256_loadu_pd(tz + p));
                __m256d d2;
                if constexpr (UseFma) {
#if defined(__FMA__)
                  d2 = _mm256_fmadd_pd(dz, dz, _mm256_fmadd_pd(dy, dy, _mm256_mul_pd(dx, dx)));
#endif
                } else {
                  d2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(dx, dx), _mm256_mul_pd(dy, dy)), _mm256_mul_pd(dz, dz));
                }
                const __m256d g2 = _mm256_add_pd(vEps, d2);
                uint32_t mCut2 = (uint32_t)_mm256_movemask_pd(_mm256_cmp_pd(g2, vCutSq, _CMP_LT_OQ)) & kTail;
                if (mCut2 != 0u) {
                  const __m128i vb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(cellB + p));
                  const uint32_t eqA = (uint32_t)_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(vb, va)));
                  mCut2 &= (~eqA) & 15u;
                  if (rf3) {
                    const __m128i vtok = _mm_loadu_si128(reinterpret_cast<const __m128i*>(cellTok + p));
                    const uint32_t eqT = (uint32_t)_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(vtok, vtl)));
                    mCut2 &= (~eqT) & 15u;
                  }
                  if (mCut2 != 0u) {
                    const __m256d dg = _mm256_sqrt_pd(g2);
                    uint32_t active = mCut2 & (uint32_t)_mm256_movemask_pd(_mm256_cmp_pd(dg, vCut, _CMP_LT_OQ));
                    if (active != 0u) {
                      alignas(32) double dgBuf[4];
                      _mm256_store_pd(dgBuf, dg);
                      while (active) {
                        const int lane = ctz64((uint64_t)active);
                        active &= active - 1u;
                        outB[nH] = cellB[p + lane];
                        outDg[nH] = dgBuf[lane];
                        ++nH;
                      }
                    }
                  }
                }
              }
              break;
            }
            pos = (pos + 1) & hmask;
          }
        }
      }
    }
    return nH;
  }

  const __m256d vCutSqMax = _mm256_set1_pd(900.0);
  for (int64_t dxi = -2; dxi <= 2; ++dxi) {
    const bool ox = (dxi == -2 || dxi == 2);
    for (int64_t dyi = -2; dyi <= 2; ++dyi) {
      const bool oxy = ox || (dyi == -2 || dyi == 2);
      for (int64_t dzi = -2; dzi <= 2; ++dzi) {
        const bool outerShell = oxy || (dzi == -2 || dzi == 2);
        const int64_t qx = cx + dxi, qy = cy + dyi, qz = cz + dzi;
        size_t pos = (size_t)hashVoxel(qx, qy, qz) & hmask;
        while (true) {
          const uint32_t slot = htab[pos];
          if (slot == 0u) break;
          const DiffVox& bk = buckets[(size_t)(slot - 1u)];
          if (bk.cx == qx && bk.cy == qy && bk.cz == qz) {
            if (!nucA && outerShell && bk.minNucTok >= tl) break;
            const int end = bk.start + bk.count;
            for (int p = bk.start; p < end; p += 4) {
              const int rem = end - p;
              const uint32_t kTail = rem >= 4 ? 15u : ((1u << rem) - 1u);
              const __m256d dx = _mm256_sub_pd(vax, _mm256_loadu_pd(tx + p));
              const __m256d dy = _mm256_sub_pd(vay, _mm256_loadu_pd(ty + p));
              const __m256d dz = _mm256_sub_pd(vaz, _mm256_loadu_pd(tz + p));
              __m256d d2;
              if constexpr (UseFma) {
#if defined(__FMA__)
                d2 = _mm256_fmadd_pd(dz, dz, _mm256_fmadd_pd(dy, dy, _mm256_mul_pd(dx, dx)));
#endif
              } else {
                d2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(dx, dx), _mm256_mul_pd(dy, dy)), _mm256_mul_pd(dz, dz));
              }
              const __m256d g2 = _mm256_add_pd(vEps, d2);
              uint32_t mMax = (uint32_t)_mm256_movemask_pd(_mm256_cmp_pd(g2, vCutSqMax, _CMP_LT_OQ)) & kTail;
              if (mMax == 0u) continue;
              const __m128i vb = _mm_loadu_si128(reinterpret_cast<const __m128i*>(cellB + p));
              const uint32_t eqA = (uint32_t)_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(vb, va)));
              const __m128i vtok = _mm_loadu_si128(reinterpret_cast<const __m128i*>(cellTok + p));
              const uint32_t eqT = (uint32_t)_mm_movemask_ps(_mm_castsi128_ps(_mm_cmpeq_epi32(vtok, vtl)));
              uint32_t cand = mMax & (~(eqA | eqT)) & 15u;
              if (cand == 0u) continue;
              alignas(32) double g2Buf[4];
              _mm256_store_pd(g2Buf, g2);
              uint32_t pass2 = 0u;
              alignas(32) double cutBuf[4] = {15.0, 15.0, 15.0, 15.0};
              uint32_t tmpC = cand;
              while (tmpC) {
                const int lane = ctz64((uint64_t)tmpC);
                tmpC &= tmpC - 1u;
                const int ctok = cellTok[p + lane];
                const bool is30 = (ctok < tl) ? (cellNuc[p + lane] != 0) : nucA;
                const double c = is30 ? 30.0 : 15.0;
                if (g2Buf[lane] < c * c) {
                  cutBuf[lane] = c;
                  pass2 |= (1u << lane);
                }
              }
              if (pass2 == 0u) continue;
              const __m256d dg = _mm256_sqrt_pd(g2);
              uint32_t active = pass2 & (uint32_t)_mm256_movemask_pd(_mm256_cmp_pd(dg, _mm256_load_pd(cutBuf), _CMP_LT_OQ));
              if (active == 0u) continue;
              alignas(32) double dgBuf[4];
              _mm256_store_pd(dgBuf, dg);
              while (active) {
                const int lane = ctz64((uint64_t)active);
                active &= active - 1u;
                outB[nH] = cellB[p + lane];
                outDg[nH] = dgBuf[lane];
                ++nH;
              }
            }
            break;
          }
          pos = (pos + 1) & hmask;
        }
      }
    }
  }
  return nH;
}

template <bool UseFma>
#if OF3_X86_RUNTIME_AVX2
#if defined(__FMA__)
#if defined(__clang__)
__attribute__((target("avx2,fma")))
#else
__attribute__((target("avx2,fma"), optimize("fp-contract=off")))
#endif
#else
#if defined(__clang__)
__attribute__((target("avx2")))
#else
__attribute__((target("avx2"), optimize("fp-contract=off")))
#endif
#endif
#endif
static inline void computeDiffDpAvx2(double px0, double px1, double px2, double sh, bool wantGrad,
                                     const uint32_t* __restrict__ hitB, const double* __restrict__ hitDg, size_t nH,
                                     const double* __restrict__ xpL, const double* __restrict__ ypL, const double* __restrict__ zpL,
                                     double* __restrict__ hitDel, double* __restrict__ hitDp, double* __restrict__ hitDiff) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const __m256d vp0 = _mm256_set1_pd(px0), vp1 = _mm256_set1_pd(px1), vp2 = _mm256_set1_pd(px2);
  const __m256d vEps = _mm256_set1_pd(EPS), vSh = _mm256_set1_pd(sh);
  const __m256d vSign = _mm256_set1_pd(-0.0);
  size_t h = 0;
  for (; h + 4 <= nH; h += 4) {
    const uint32_t b0 = hitB[h + 0], b1 = hitB[h + 1], b2 = hitB[h + 2], b3 = hitB[h + 3];
    const __m256d bx = _mm256_setr_pd(xpL[b0], xpL[b1], xpL[b2], xpL[b3]);
    const __m256d by = _mm256_setr_pd(ypL[b0], ypL[b1], ypL[b2], ypL[b3]);
    const __m256d bz = _mm256_setr_pd(zpL[b0], zpL[b1], zpL[b2], zpL[b3]);
    const __m256d dx = _mm256_sub_pd(vp0, bx);
    const __m256d dy = _mm256_sub_pd(vp1, by);
    const __m256d dz = _mm256_sub_pd(vp2, bz);
    __m256d d2;
    if constexpr (UseFma) {
#if defined(__FMA__)
      d2 = _mm256_fmadd_pd(dz, dz, _mm256_fmadd_pd(dy, dy, _mm256_mul_pd(dx, dx)));
#endif
    } else {
      d2 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(dx, dx), _mm256_mul_pd(dy, dy)), _mm256_mul_pd(dz, dz));
    }
    const __m256d dp = _mm256_sqrt_pd(_mm256_add_pd(vEps, d2));
    const __m256d dg = _mm256_loadu_pd(hitDg + h);
    const __m256d diff = _mm256_add_pd(_mm256_sub_pd(dp, dg), vSh);
    const __m256d del = _mm256_andnot_pd(vSign, diff);
    _mm256_storeu_pd(hitDel + h, del);
    if (wantGrad) {
      _mm256_storeu_pd(hitDp + h, dp);
      _mm256_storeu_pd(hitDiff + h, diff);
    }
  }
  for (; h < nH; ++h) {
    const uint32_t b = hitB[h];
    const double dx = px0 - xpL[b], dy = px1 - ypL[b], dz = px2 - zpL[b];
    double d2;
    if constexpr (UseFma) {
      d2 = std::fma(dz, dz, std::fma(dy, dy, dx * dx));
    } else {
      d2 = ((dx * dx) + (dy * dy)) + (dz * dz);
    }
    const double dp = std::sqrt(EPS + d2);
    const double diff = dp - hitDg[h] + sh;
    hitDel[h] = std::fabs(diff);
    if (wantGrad) {
      hitDp[h] = dp;
      hitDiff[h] = diff;
    }
  }
}

#if OF3_X86_RUNTIME_AVX2
#if defined(__clang__)
__attribute__((target("avx2")))
#else
__attribute__((target("avx2"), optimize("fp-contract=off")))
#endif
#endif
static inline void computeDiffGradGAvx2(const double* __restrict__ hitDe, const double* __restrict__ hitDiff,
                                        const double* __restrict__ hitDp, double* __restrict__ gradG, size_t nH) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const __m256d vZero = _mm256_setzero_pd();
  const __m256d vPos1 = _mm256_set1_pd(1.0);
  const __m256d vNeg1 = _mm256_set1_pd(-1.0);
  size_t h = 0;
  for (; h + 4 <= nH; h += 4) {
    const __m256d de = _mm256_loadu_pd(hitDe + h);
    const __m256d diff = _mm256_loadu_pd(hitDiff + h);
    const __m256d dp = _mm256_loadu_pd(hitDp + h);
    const __m256d sgn = _mm256_blendv_pd(vNeg1, vPos1, _mm256_cmp_pd(diff, vZero, _CMP_GT_OQ));
    _mm256_storeu_pd(gradG + h, _mm256_div_pd(_mm256_mul_pd(de, sgn), dp));
  }
  for (; h < nH; ++h) {
    gradG[h] = hitDe[h] * (hitDiff[h] > 0 ? 1 : -1) / hitDp[h];
  }
}

#if OF3_X86_RUNTIME_AVX2
#if defined(__clang__)
__attribute__((target("avx2")))
#else
__attribute__((target("avx2"), optimize("fp-contract=off")))
#endif
#endif
static inline void scatterDiffPartitionAvx2(size_t M, size_t k0, size_t k1, double negScaleW, double denEps,
                                            const AtomGradSlice* __restrict__ atomSlices,
                                            const size_t* __restrict__ live,
                                            const double* __restrict__ xpL, const double* __restrict__ ypL, const double* __restrict__ zpL,
                                            double* __restrict__ dxPtr) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  const __m256d vNegScaleW = _mm256_set1_pd(negScaleW);
  const __m256d vDenEps = _mm256_set1_pd(denEps);
  alignas(32) double gxBuf[4], gyBuf[4], gzBuf[4];
  for (size_t a = 0; a < M; ++a) {
    const AtomGradSlice& sl = atomSlices[a];
    const size_t nH = sl.count;
    if (nH == 0) continue;
    const uint32_t* sb = sl.b;
    const double* sg = sl.g;
    if (a >= k0 && a < k1) {
      const double ax = xpL[a], ay = ypL[a], az = zpL[a];
      const __m256d vax = _mm256_set1_pd(ax), vay = _mm256_set1_pd(ay), vaz = _mm256_set1_pd(az);
      const size_t ll = live[a] * 3;
      double dx0 = dxPtr[ll + 0], dx1 = dxPtr[ll + 1], dx2 = dxPtr[ll + 2];
      size_t h = 0;
      for (; h + 4 <= nH; h += 4) {
        const uint32_t b0 = sb[h + 0], b1 = sb[h + 1], b2 = sb[h + 2], b3 = sb[h + 3];
        const __m256d bx = _mm256_setr_pd(xpL[b0], xpL[b1], xpL[b2], xpL[b3]);
        const __m256d by = _mm256_setr_pd(ypL[b0], ypL[b1], ypL[b2], ypL[b3]);
        const __m256d bz = _mm256_setr_pd(zpL[b0], zpL[b1], zpL[b2], zpL[b3]);
        const __m256d c = _mm256_mul_pd(vNegScaleW, _mm256_loadu_pd(sg + h));
        _mm256_store_pd(gxBuf, _mm256_div_pd(_mm256_mul_pd(c, _mm256_sub_pd(vax, bx)), vDenEps));
        _mm256_store_pd(gyBuf, _mm256_div_pd(_mm256_mul_pd(c, _mm256_sub_pd(vay, by)), vDenEps));
        _mm256_store_pd(gzBuf, _mm256_div_pd(_mm256_mul_pd(c, _mm256_sub_pd(vaz, bz)), vDenEps));
        for (int j = 0; j < 4; ++j) {
          dx0 += gxBuf[j];
          dx1 += gyBuf[j];
          dx2 += gzBuf[j];
          const uint32_t b = sb[h + (size_t)j];
          if ((size_t)b >= k0 && (size_t)b < k1) {
            const size_t mm = live[b] * 3;
            dxPtr[mm + 0] -= gxBuf[j];
            dxPtr[mm + 1] -= gyBuf[j];
            dxPtr[mm + 2] -= gzBuf[j];
          }
        }
      }
      for (; h < nH; ++h) {
        const uint32_t b = sb[h];
        const double c = negScaleW * sg[h];
        const double gx = c * (ax - xpL[b]) / denEps;
        const double gy = c * (ay - ypL[b]) / denEps;
        const double gz = c * (az - zpL[b]) / denEps;
        dx0 += gx;
        dx1 += gy;
        dx2 += gz;
        if ((size_t)b >= k0 && (size_t)b < k1) {
          const size_t mm = live[b] * 3;
          dxPtr[mm + 0] -= gx;
          dxPtr[mm + 1] -= gy;
          dxPtr[mm + 2] -= gz;
        }
      }
      dxPtr[ll + 0] = dx0;
      dxPtr[ll + 1] = dx1;
      dxPtr[ll + 2] = dx2;
    } else {
      if ((size_t)sb[nH - 1] < k0 || (size_t)sb[0] >= k1) continue;
      size_t lo = 0, hi = nH;
      while (lo < hi) {
        const size_t mid = lo + ((hi - lo) >> 1);
        if ((size_t)sb[mid] < k0) lo = mid + 1;
        else hi = mid;
      }
      const size_t hLo = lo;
      hi = nH;
      while (lo < hi) {
        const size_t mid = lo + ((hi - lo) >> 1);
        if ((size_t)sb[mid] < k1) lo = mid + 1;
        else hi = mid;
      }
      const size_t hHi = lo;
      if (hLo >= hHi) continue;
      const double ax = xpL[a], ay = ypL[a], az = zpL[a];
      const __m256d vax = _mm256_set1_pd(ax), vay = _mm256_set1_pd(ay), vaz = _mm256_set1_pd(az);
      size_t h = hLo;
      for (; h + 4 <= hHi; h += 4) {
        const uint32_t b0 = sb[h + 0], b1 = sb[h + 1], b2 = sb[h + 2], b3 = sb[h + 3];
        const __m256d bx = _mm256_setr_pd(xpL[b0], xpL[b1], xpL[b2], xpL[b3]);
        const __m256d by = _mm256_setr_pd(ypL[b0], ypL[b1], ypL[b2], ypL[b3]);
        const __m256d bz = _mm256_setr_pd(zpL[b0], zpL[b1], zpL[b2], zpL[b3]);
        const __m256d c = _mm256_mul_pd(vNegScaleW, _mm256_loadu_pd(sg + h));
        _mm256_store_pd(gxBuf, _mm256_div_pd(_mm256_mul_pd(c, _mm256_sub_pd(vax, bx)), vDenEps));
        _mm256_store_pd(gyBuf, _mm256_div_pd(_mm256_mul_pd(c, _mm256_sub_pd(vay, by)), vDenEps));
        _mm256_store_pd(gzBuf, _mm256_div_pd(_mm256_mul_pd(c, _mm256_sub_pd(vaz, bz)), vDenEps));
        for (int j = 0; j < 4; ++j) {
          const size_t mm = live[sb[h + (size_t)j]] * 3;
          dxPtr[mm + 0] -= gxBuf[j];
          dxPtr[mm + 1] -= gyBuf[j];
          dxPtr[mm + 2] -= gzBuf[j];
        }
      }
      for (; h < hHi; ++h) {
        const uint32_t b = sb[h];
        const double c = negScaleW * sg[h];
        const size_t mm = live[b] * 3;
        dxPtr[mm + 0] -= c * (ax - xpL[b]) / denEps;
        dxPtr[mm + 1] -= c * (ay - ypL[b]) / denEps;
        dxPtr[mm + 2] -= c * (az - zpL[b]) / denEps;
      }
    }
  }
}
#endif  // AVX2

// Shared SoA 3D voxel grid for lddt() and plddtLoss() with per-thread hoisted AVX2/AVX-512F cutoff & 4-threshold kernels.
template <bool DgMinusDp>
struct LddtSubGrid {
  double invCell = 1.0, cut = 15.0, cutSq = 225.0;
  size_t hmask = 0;
  std::vector<uint32_t> htab;
  std::vector<LddtVox> buckets;
  std::vector<double> tx, ty, tz, px, py, pz;
  std::vector<uint64_t> idx;

  void build(const std::vector<size_t>& src, const std::vector<double>& x, const std::vector<double>& xt,
             double invC, double cutVal) {
    invCell = invC;
    cut = cutVal;
    cutSq = cutVal * cutVal;
    const size_t N = src.size();
    if (N == 0) return;
    size_t hcap = 64;
    while (hcap < N * 2u + 16u) hcap <<= 1;
    hmask = hcap - 1;
    htab.assign(hcap, 0u);
    buckets.clear();
    buckets.reserve(N / 3 + 16);
    std::vector<int> bid(N, -1);
    for (size_t i = 0; i < N; ++i) {
      const size_t m = src[i];
      const int64_t cx = (int64_t)std::floor(xt[m * 3] * invCell);
      const int64_t cy = (int64_t)std::floor(xt[m * 3 + 1] * invCell);
      const int64_t cz = (int64_t)std::floor(xt[m * 3 + 2] * invCell);
      size_t pos = (size_t)hashVoxel(cx, cy, cz) & hmask;
      while (true) {
        const uint32_t slot = htab[pos];
        if (slot == 0u) {
          const int id = (int)buckets.size();
          htab[pos] = (uint32_t)(id + 1);
          buckets.push_back({cx, cy, cz, 0, 1});
          bid[i] = id;
          break;
        }
        auto& bk = buckets[(size_t)(slot - 1u)];
        if (bk.cx == cx && bk.cy == cy && bk.cz == cz) { ++bk.count; bid[i] = (int)(slot - 1u); break; }
        pos = (pos + 1) & hmask;
      }
    }
    int tot = 0;
    for (auto& bk : buckets) { bk.start = tot; tot += bk.count; bk.count = 0; }
    // Pad by 8 zeroed elements so masked SIMD tail loads stay strictly within bounds under sanitizers.
    const size_t allocN = (size_t)tot + 8u;
    tx.assign(allocN, 0.0); ty.assign(allocN, 0.0); tz.assign(allocN, 0.0);
    px.assign(allocN, 0.0); py.assign(allocN, 0.0); pz.assign(allocN, 0.0);
    idx.assign(allocN, 0ull);
    for (size_t i = 0; i < N; ++i) {
      const size_t m = src[i];
      auto& bk = buckets[(size_t)bid[i]];
      const size_t pos = (size_t)(bk.start + bk.count++);
      tx[pos] = xt[m * 3 + 0]; ty[pos] = xt[m * 3 + 1]; tz[pos] = xt[m * 3 + 2];
      px[pos] = x[m * 3 + 0];  py[pos] = x[m * 3 + 1];  pz[pos] = x[m * 3 + 2];
      idx[pos] = (uint64_t)m;
    }
  }

  template <bool PerAtom>
  inline void queryRange(size_t a0, size_t a1, const size_t* live,
                         const double* x, const double* xt,
                         uint64_t* q4Out, uint64_t* cntOut, int gridSimd, bool useFma) const noexcept {
    if (buckets.empty() || a0 >= a1) return;
#if !defined(__CUDACC__) && (OF3_X86_RUNTIME_AVX512 || defined(__AVX512F__))
    if (gridSimd == 2) {
#if defined(__FMA__)
      if (useFma) {
        queryLddtRangeAvx512<DgMinusDp, PerAtom, true>(a0, a1, live, x, xt, htab.data(), hmask, buckets.data(),
                                                       invCell, cut, cutSq, tx.data(), ty.data(), tz.data(),
                                                       px.data(), py.data(), pz.data(), idx.data(), q4Out, cntOut);
        return;
      }
#endif
      queryLddtRangeAvx512<DgMinusDp, PerAtom, false>(a0, a1, live, x, xt, htab.data(), hmask, buckets.data(),
                                                      invCell, cut, cutSq, tx.data(), ty.data(), tz.data(),
                                                      px.data(), py.data(), pz.data(), idx.data(), q4Out, cntOut);
      return;
    }
#endif
#if !defined(__CUDACC__) && (OF3_X86_RUNTIME_AVX2 || defined(__AVX2__))
    if (gridSimd >= 1) {
#if defined(__FMA__)
      if (useFma) {
        queryLddtRangeAvx2<DgMinusDp, PerAtom, true>(a0, a1, live, x, xt, htab.data(), hmask, buckets.data(),
                                                     invCell, cut, cutSq, tx.data(), ty.data(), tz.data(),
                                                     px.data(), py.data(), pz.data(), idx.data(), q4Out, cntOut);
        return;
      }
#endif
      queryLddtRangeAvx2<DgMinusDp, PerAtom, false>(a0, a1, live, x, xt, htab.data(), hmask, buckets.data(),
                                                    invCell, cut, cutSq, tx.data(), ty.data(), tz.data(),
                                                    px.data(), py.data(), pz.data(), idx.data(), q4Out, cntOut);
      return;
    }
#endif
    (void)gridSimd;
    (void)useFma;
    const double* txP = tx.data();
    const double* tyP = ty.data();
    const double* tzP = tz.data();
    const double* pxP = px.data();
    const double* pyP = py.data();
    const double* pzP = pz.data();
    const uint64_t* idxP = idx.data();
    uint64_t totQ4 = PerAtom ? 0ull : *q4Out;
    uint64_t totCnt = PerAtom ? 0ull : *cntOut;
    for (size_t a = a0; a < a1; ++a) {
      const size_t l = live[a];
      const double lx = xt[l * 3], ly = xt[l * 3 + 1], lz = xt[l * 3 + 2];
      const double plx = x[l * 3], ply = x[l * 3 + 1], plz = x[l * 3 + 2];
      const int64_t cx = (int64_t)std::floor(lx * invCell);
      const int64_t cy = (int64_t)std::floor(ly * invCell);
      const int64_t cz = (int64_t)std::floor(lz * invCell);
      uint64_t q4 = PerAtom ? q4Out[a - a0] : totQ4;
      uint64_t cnt = PerAtom ? cntOut[a - a0] : totCnt;
      for (int64_t dxi = -1; dxi <= 1; ++dxi) {
        for (int64_t dyi = -1; dyi <= 1; ++dyi) {
          for (int64_t dzi = -1; dzi <= 1; ++dzi) {
            const int64_t qx = cx + dxi, qy = cy + dyi, qz = cz + dzi;
            size_t pos = (size_t)hashVoxel(qx, qy, qz) & hmask;
            while (true) {
              const uint32_t slot = htab[pos];
              if (slot == 0u) break;
              const LddtVox& bk = buckets[(size_t)(slot - 1u)];
              if (bk.cx == qx && bk.cy == qy && bk.cz == qz) {
                const int end = bk.start + bk.count;
                for (int p = bk.start; p < end; ++p) {
                  if (idxP[p] == (uint64_t)l) continue;
                  const double d2 = distSq3(lx - txP[p], ly - tyP[p], lz - tzP[p]);
                  const double g2 = EPS + d2;
                  if (!(g2 < cutSq)) continue;
                  const double dg = std::sqrt(g2);
                  if (!(dg < cut)) continue;
                  const double dp = std::sqrt(EPS + distSq3(plx - pxP[p], ply - pyP[p], plz - pzP[p]));
                  const double d = std::fabs(DgMinusDp ? (dg - dp) : (dp - dg));
                  q4 += (uint64_t)((d < 0.5) + (d < 1.0) + (d < 2.0) + (d < 4.0));
                  ++cnt;
                }
                break;
              }
              pos = (pos + 1) & hmask;
            }
          }
        }
      }
      if constexpr (PerAtom) {
        q4Out[a - a0] = q4;
        cntOut[a - a0] = cnt;
      } else {
        totQ4 = q4;
        totCnt = cnt;
      }
    }
    if constexpr (!PerAtom) {
      *q4Out = totQ4;
      *cntOut = totCnt;
    }
  }
};
#endif

}  // namespace detail

// Algorithm 28: the rotation R and translation t that map `a` onto `b` (weights w), by Horn's quaternion method
inline void weightedAlign(const std::vector<double>& a, const std::vector<double>& b, const std::vector<double>& w,
                          double R[3][3], double t[3]) {
  double ca[3] = {0, 0, 0}, cb[3] = {0, 0, 0};
  const size_t n = w.size();
  double maxW = 0, maxCoordA = 0, maxCoordB = 0;
  bool hasWA[3] = {false, false, false}, hasWB[3] = {false, false, false};
  int maxExpWA[3] = {0, 0, 0}, maxExpWB[3] = {0, 0, 0};
  for (size_t i = 0; i < n; ++i) {
    if (!(w[i] > 0) || !std::isfinite(w[i]) || !finiteXYZ(a, (int)i) || !finiteXYZ(b, (int)i)) continue;
    if (w[i] > maxW) maxW = w[i];
    int ew = 0;
    std::frexp(w[i], &ew);
    for (int c = 0; c < 3; ++c) {
      const double ac = a[i * 3 + c], bc = b[i * 3 + c];
      const double aa = std::fabs(ac), bb = std::fabs(bc);
      if (aa > maxCoordA) maxCoordA = aa;
      if (bb > maxCoordB) maxCoordB = bb;
      if (aa > 0) {
        int ea = 0;
        std::frexp(ac, &ea);
        const int e = ew + ea;
        if (!hasWA[c] || e > maxExpWA[c]) { maxExpWA[c] = e; hasWA[c] = true; }
      }
      if (bb > 0) {
        int eb = 0;
        std::frexp(bc, &eb);
        const int e = ew + eb;
        if (!hasWB[c] || e > maxExpWB[c]) { maxExpWB[c] = e; hasWB[c] = true; }
      }
    }
  }
  auto setIdentity = [&]() {
    for (int p = 0; p < 3; ++p) for (int q = 0; q < 3; ++q) R[p][q] = p == q ? 1.0 : 0.0;
    for (int p = 0; p < 3; ++p) {
      const double diff = (std::isfinite(ca[p]) && std::isfinite(cb[p])) ? (cb[p] - ca[p]) : 0.0;
      t[p] = std::isfinite(diff) ? diff : 0.0;
    }
  };
  if (!(maxW > 0)) {
    setIdentity();
    return;
  }
  int expW = 0;
  std::frexp(maxW, &expW);
  double swScaled = 0, caScaled[3] = {0, 0, 0}, cbScaled[3] = {0, 0, 0};
  for (size_t i = 0; i < n; ++i) {
    if (!(w[i] > 0) || !std::isfinite(w[i]) || !finiteXYZ(a, (int)i) || !finiteXYZ(b, (int)i)) continue;
    int ew = 0;
    const double mw = std::frexp(w[i], &ew);
    const int swShift = ew - expW;
    if (swShift >= -1074) swScaled += std::ldexp(mw, swShift);
    for (int c = 0; c < 3; ++c) {
      const double ac = a[i * 3 + c], bc = b[i * 3 + c];
      if (ac != 0 && hasWA[c]) {
        int ea = 0;
        const double ma = std::frexp(ac, &ea);
        const int sh = (ew + ea) - maxExpWA[c];
        if (sh >= -1074) caScaled[c] += std::ldexp(mw * ma, sh);
      }
      if (bc != 0 && hasWB[c]) {
        int eb = 0;
        const double mb = std::frexp(bc, &eb);
        const int sh = (ew + eb) - maxExpWB[c];
        if (sh >= -1074) cbScaled[c] += std::ldexp(mw * mb, sh);
      }
    }
  }
  auto scaledCentroid = [](double numScaled, double denom, int expShift) -> double {
    const double ratio = numScaled / denom;
    const double val = std::ldexp(ratio, expShift);
    if (!std::isfinite(val) && std::isfinite(numScaled) && std::isfinite(denom) && denom > 0.0 && std::isfinite(ratio)) {
      return std::copysign(std::numeric_limits<double>::max(), ratio);
    }
    return val;
  };
  if (maxW >= EPS) {
    const double denomScaled = swScaled + std::ldexp(EPS, -expW);
    for (int c = 0; c < 3; ++c) {
      ca[c] = hasWA[c] ? scaledCentroid(caScaled[c], denomScaled, maxExpWA[c] - expW) : 0.0;
      cb[c] = hasWB[c] ? scaledCentroid(cbScaled[c], denomScaled, maxExpWB[c] - expW) : 0.0;
    }
  } else {
    const double denom = std::ldexp(swScaled, expW) + EPS;
    for (int c = 0; c < 3; ++c) {
      ca[c] = hasWA[c] ? scaledCentroid(caScaled[c], denom, maxExpWA[c]) : 0.0;
      cb[c] = hasWB[c] ? scaledCentroid(cbScaled[c], denom, maxExpWB[c]) : 0.0;
    }
  }
  if (!std::isfinite(ca[0]) || !std::isfinite(ca[1]) || !std::isfinite(ca[2]) ||
      !std::isfinite(cb[0]) || !std::isfinite(cb[1]) || !std::isfinite(cb[2])) {
    setIdentity();
    return;
  }
  const double halfA = maxCoordA > 1e300 ? 0.5 : 1.0;
  const double halfB = maxCoordB > 1e300 ? 0.5 : 1.0;
  bool anyTerm = false;
  int maxExpS = std::numeric_limits<int>::min();
  for (size_t i = 0; i < n; ++i) {
    if (!(w[i] > 0) || !std::isfinite(w[i]) || !finiteXYZ(a, (int)i) || !finiteXYZ(b, (int)i)) continue;
    double aMag = 0, bMag = 0;
    for (int c = 0; c < 3; ++c) {
      aMag = std::max(aMag, std::fabs(a[i * 3 + c] * halfA - ca[c] * halfA));
      bMag = std::max(bMag, std::fabs(b[i * 3 + c] * halfB - cb[c] * halfB));
    }
    if (!(aMag > 0) || !(bMag > 0)) continue;
    int ew = 0, ea = 0, eb = 0;
    std::frexp(w[i], &ew);
    std::frexp(aMag, &ea);
    std::frexp(bMag, &eb);
    const int termExp = ew + ea + eb;
    if (!anyTerm || termExp > maxExpS) { maxExpS = termExp; anyTerm = true; }
  }
  if (!anyTerm) {
    setIdentity();
    return;
  }
  double S[3][3] = {{0}};
  for (size_t i = 0; i < n; ++i) {
    if (!(w[i] > 0) || !std::isfinite(w[i]) || !finiteXYZ(a, (int)i) || !finiteXYZ(b, (int)i)) continue;
    const double daRaw[3] = {a[i * 3 + 0] * halfA - ca[0] * halfA, a[i * 3 + 1] * halfA - ca[1] * halfA, a[i * 3 + 2] * halfA - ca[2] * halfA};
    const double dbRaw[3] = {b[i * 3 + 0] * halfB - cb[0] * halfB, b[i * 3 + 1] * halfB - cb[1] * halfB, b[i * 3 + 2] * halfB - cb[2] * halfB};
    const double aMag = std::max(std::fabs(daRaw[0]), std::max(std::fabs(daRaw[1]), std::fabs(daRaw[2])));
    const double bMag = std::max(std::fabs(dbRaw[0]), std::max(std::fabs(dbRaw[1]), std::fabs(dbRaw[2])));
    if (!(aMag > 0) || !(bMag > 0)) continue;
    int ew = 0, ea = 0, eb = 0;
    const double mw = std::frexp(w[i], &ew);
    std::frexp(aMag, &ea);
    std::frexp(bMag, &eb);
    const int shift = (ew + ea + eb) - maxExpS;
    if (shift < -1074) continue;
    const double wScaled = std::ldexp(mw, shift);
    const double da[3] = {std::ldexp(daRaw[0], -ea), std::ldexp(daRaw[1], -ea), std::ldexp(daRaw[2], -ea)};
    const double db[3] = {std::ldexp(dbRaw[0], -eb), std::ldexp(dbRaw[1], -eb), std::ldexp(dbRaw[2], -eb)};
    for (int p = 0; p < 3; ++p) for (int q = 0; q < 3; ++q) S[p][q] += wScaled * da[p] * db[q];
  }
  const double N[4][4] = {{S[0][0] + S[1][1] + S[2][2], S[1][2] - S[2][1], S[2][0] - S[0][2], S[0][1] - S[1][0]},
                          {S[1][2] - S[2][1], S[0][0] - S[1][1] - S[2][2], S[0][1] + S[1][0], S[2][0] + S[0][2]},
                          {S[2][0] - S[0][2], S[0][1] + S[1][0], -S[0][0] + S[1][1] - S[2][2], S[1][2] + S[2][1]},
                          {S[0][1] - S[1][0], S[2][0] + S[0][2], S[1][2] + S[2][1], -S[0][0] - S[1][1] + S[2][2]}};
  double maxAbsN = 0;
  for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) maxAbsN = std::max(maxAbsN, std::fabs(N[i][j]));
  if (!(maxAbsN > 0) || !std::isfinite(maxAbsN)) {
    setIdentity();
    return;
  }
  // the largest eigenvector of N (Jacobi)
  double A[4][4], V[4][4];
  for (int i = 0; i < 4; ++i) for (int j = 0; j < 4; ++j) { A[i][j] = N[i][j] / maxAbsN; V[i][j] = i == j; }
  for (int sweep = 0; sweep < 60; ++sweep) {
    double off = 0; for (int i = 0; i < 4; ++i) for (int j = i + 1; j < 4; ++j) off += A[i][j] * A[i][j];
    if (off < 1e-30) break;
    for (int p = 0; p < 4; ++p) for (int q = p + 1; q < 4; ++q) {
      if (std::fabs(A[p][q]) < 1e-300) continue;
      const double th = (A[q][q] - A[p][p]) / (2 * A[p][q]);
      const double tt = (th >= 0 ? 1 : -1) / (std::fabs(th) + std::hypot(th, 1.0)), c = 1 / std::hypot(tt, 1.0), s = tt * c;
      for (int k = 0; k < 4; ++k) { const double x = A[k][p], y = A[k][q]; A[k][p] = c * x - s * y; A[k][q] = s * x + c * y; }
      for (int k = 0; k < 4; ++k) { const double x = A[p][k], y = A[q][k]; A[p][k] = c * x - s * y; A[q][k] = s * x + c * y; }
      for (int k = 0; k < 4; ++k) { const double x = V[k][p], y = V[k][q]; V[k][p] = c * x - s * y; V[k][q] = s * x + c * y; }
    }
  }
  int best = 0; for (int i = 1; i < 4; ++i) if (A[i][i] > A[best][best]) best = i;
  const double q0 = V[0][best], q1 = V[1][best], q2 = V[2][best], q3 = V[3][best];
  const double Rm[3][3] = {{q0 * q0 + q1 * q1 - q2 * q2 - q3 * q3, 2 * (q1 * q2 - q0 * q3), 2 * (q1 * q3 + q0 * q2)},
                           {2 * (q1 * q2 + q0 * q3), q0 * q0 - q1 * q1 + q2 * q2 - q3 * q3, 2 * (q2 * q3 - q0 * q1)},
                           {2 * (q1 * q3 - q0 * q2), 2 * (q2 * q3 + q0 * q1), q0 * q0 - q1 * q1 - q2 * q2 + q3 * q3}};
  for (int p = 0; p < 3; ++p) { for (int q = 0; q < 3; ++q) R[p][q] = Rm[p][q]; }
  // A partial subtraction in cb - R * ca can overflow before a later term cancels it.
  // Four quarter-sized terms fit. Use the same finite fallback as setIdentity for a
  // component whose final value cannot be represented.
  const double scaleT = (halfA < 1.0 || halfB < 1.0) ? 0.25 : 1.0;
  for (int p = 0; p < 3; ++p) {
    double v = cb[p] * scaleT;
    for (int q = 0; q < 3; ++q) v -= R[p][q] * (ca[q] * scaleT);
    t[p] = std::fabs(v) <= std::numeric_limits<double>::max() * scaleT ? v / scaleT : 0.0;
  }
}

struct Diffusion { double mse = 0, bond = 0, lddt = 0, total = 0; };
struct DiffusionWeights { double mse = 4, bond = 0, lddt = 4, dna = 5, rna = 5, ligand = 10, sigmaData = 16; bool rf3Lddt = false; };   // (rf3Lddt: smooth LDDT's pairs as RF3 takes them, of3dev::lddtPair)

// the nearest of K bin centres lo + (k + 1/2) (hi - lo) / K (binned_one_hot)
inline int nearestBin(double v, double lo, double hi, int K) {
  if (K <= 0 || std::isnan(v)) return -1;
  if (K == 1) return 0;
  if (v >= hi) return K - 1;
  if (v <= lo) return 0;
  const double w = (hi - lo) / K;
  // For tiny bins on a large offset, multiple centres can round to the same
  // value. Keep the scan's first tie when rounding can span a bin.
  const double resolution = 16 * std::numeric_limits<double>::epsilon() * std::max(std::fabs(lo), std::fabs(hi));
  if (w >= std::numeric_limits<double>::min() && std::isfinite(w) && w > resolution) {
    const double q = std::floor((v - lo) / w);
    const int k0 = q <= 0 ? 0 : (q >= (double)(K - 1) ? K - 1 : (int)q);
    const int loK = std::max(0, k0 - 1), hiK = std::min(K - 1, k0 + 1);
    int best = loK;
    double bd = std::fabs(v - (lo + w / 2 + loK * w));
    for (int k = loK + 1; k <= hiK; ++k) {
      const double d = std::fabs(v - (lo + w / 2 + k * w));
      if (d < bd) { bd = d; best = k; }
    }
    return best;
  }
  int best = 0; double bd = std::numeric_limits<double>::infinity();
  for (int k = 0; k < K; ++k) { const double d = std::fabs(v - (lo + w / 2 + k * w)); if (d < bd) { bd = d; best = k; } }
  return best;
}

// the representative atoms' positions and masks under a structure's atom mask
inline void reps(const Layout& L, const std::vector<double>& am, std::vector<int>& idx, std::vector<char>& ok,
                 const std::vector<double>* xyz = nullptr) {
  const int n = std::max(0, L.n);
  idx.assign((size_t)n, -1); ok.assign((size_t)n, 0);
  for (int t = 0; t < n; ++t) {
    idx[t] = t < (int)L.rep.size() ? L.rep[t] : -1;
    ok[t] = idx[t] >= 0 && (size_t)idx[t] < am.size() && am[idx[t]] > 0 && (!xyz || finiteXYZ(*xyz, idx[t]));
  }
}

// a structure's token frames (get_token_frame_atoms): (a, b, c) slots and validity
inline void frames(const Layout& L, const std::vector<double>& x, const std::vector<double>& am,
                   std::vector<std::array<int, 3>>& f, std::vector<char>& valid, double angle = 25) {
  const int n = std::max(0, L.n);
  f.assign((size_t)n, {-1, -1, -1}); valid.assign((size_t)n, 0);
  auto hasMask = [&](int a) { return a >= 0 && (size_t)a < am.size() && am[a] > 0; };
  const double cmax = std::cos(angle * M_PI / 180), cmin = std::cos((180 - angle) * M_PI / 180);
  const size_t A = std::min(L.atoms(), L.exists.size());

  bool anyAtomized = false;
  for (int t = 0; t < n; ++t) {
    if (t < (int)L.atomized.size() && L.atomized[t]) { anyAtomized = true; break; }
  }

  // Group valid resolved finite atoms by asym ID once in CSR layout so atomized tokens scan only their own chain.
  detail::FlatIntMap asymMap;
  std::vector<int> cStart, cCount, cAtoms;
  if (anyAtomized && A > 0 && L.dense > 0) {
    asymMap.init(32);
    int nChains = 0;
    std::vector<int> asymKeys;
    for (int t = 0; t < n && t < (int)L.asym.size(); ++t) {
      if (!(t < (int)L.atomized.size() && L.atomized[t])) continue;
      if (((size_t)nChains + 1) * 2 >= asymMap.slots.size()) {
        detail::FlatIntMap grown;
        grown.init(((size_t)nChains + 1) * 2);
        for (int c = 0; c < nChains; ++c) { bool ins = false; grown.findOrInsert(asymKeys[(size_t)c], c, ins); }
        asymMap = std::move(grown);
      }
      bool ins = false;
      asymMap.findOrInsert(L.asym[(size_t)t], nChains, ins);
      if (ins) { asymKeys.push_back(L.asym[(size_t)t]); ++nChains; }
    }
    cCount.assign((size_t)nChains, 0);
    for (size_t i = 0; i < A; ++i) {
      const size_t tk = i / (size_t)L.dense;
      if (tk >= L.asym.size() || !L.exists[i] || !hasMask((int)i) || !finiteXYZ(x, (int)i)) continue;
      const int cid = asymMap.find(L.asym[tk]);
      if (cid >= 0) ++cCount[(size_t)cid];
    }
    cStart.assign((size_t)nChains, 0);
    int total = 0;
    for (int c = 0; c < nChains; ++c) { cStart[(size_t)c] = total; total += cCount[(size_t)c]; cCount[(size_t)c] = 0; }
    cAtoms.resize((size_t)total);
    for (size_t i = 0; i < A; ++i) {
      const size_t tk = i / (size_t)L.dense;
      if (tk >= L.asym.size() || !L.exists[i] || !hasMask((int)i) || !finiteXYZ(x, (int)i)) continue;
      const int cid = asymMap.find(L.asym[tk]);
      if (cid >= 0) cAtoms[(size_t)(cStart[(size_t)cid] + cCount[(size_t)cid]++)] = (int)i;
    }
  }

  for (int t = 0; t < n; ++t) {
    std::array<int, 3> fr = t < (int)L.frame.size() ? L.frame[t] : std::array<int, 3>{-1, -1, -1};
    const bool isAtomized = t < (int)L.atomized.size() && L.atomized[t];
    if (isAtomized) {
      // the start atom's two nearest other same-chain atoms
      const int s = t < (int)L.start.size() ? L.start[t] : -1;
      if (!hasMask(s) || !finiteXYZ(x, s) || t >= (int)L.asym.size()) continue;
      const int cid = asymMap.find(L.asym[(size_t)t]);
      if (cid < 0 || cCount[(size_t)cid] < 3) continue;
      std::pair<double, int> best0{std::numeric_limits<double>::infinity(), -1}, best1 = best0;
      const int beg = cStart[(size_t)cid], end = beg + cCount[(size_t)cid];
      for (int pIdx = beg; pIdx < end; ++pIdx) {
        const int i = cAtoms[(size_t)pIdx];
        if (i == s) continue;
        double s2 = 0;
        for (int p = 0; p < 3; ++p) { double e = x[(size_t)s * 3 + p] - x[(size_t)i * 3 + p]; s2 += EPS + e * e; }
        const double distVal = std::sqrt(s2);
        if (!std::isfinite(distVal)) continue;
        const std::pair<double, int> cur{distVal, i};
        if (cur < best0) { best1 = best0; best0 = cur; }
        else if (cur < best1) { best1 = cur; }
      }
      if (best1.second < 0) continue;
      fr = {best0.second, s, best1.second};
    }
    if (!hasMask(fr[0]) || !hasMask(fr[1]) || !hasMask(fr[2])) continue;
    if (!finiteXYZ(x, fr[0]) || !finiteXYZ(x, fr[1]) || !finiteXYZ(x, fr[2])) continue;
    if (isAtomized) {
      double u[3], v[3], uv = 0, uu = EPS, vv = EPS;
      for (int p = 0; p < 3; ++p) { u[p] = x[(size_t)fr[0] * 3 + p] - x[(size_t)fr[1] * 3 + p]; v[p] = x[(size_t)fr[2] * 3 + p] - x[(size_t)fr[1] * 3 + p]; }
      for (int p = 0; p < 3; ++p) { uv += u[p] * v[p]; uu += u[p] * u[p]; vv += v[p] * v[p]; }
      if (uu - EPS <= 1e-16 || vv - EPS <= 1e-16) continue;
      const double c = uv / (std::sqrt(uu) * std::sqrt(vv));
      if (!(c < cmax && c > cmin)) continue;
    }
    f[t] = fr; valid[t] = 1;
  }
}

// Algorithm 29: point x_j expressed in frame (a, b, c)
inline void inFrame(const std::vector<double>& x, const std::array<int, 3>& f, const double* pt, double out[3]) {
  const size_t nAtoms = x.size() / 3;
  if (f[0] < 0 || f[1] < 0 || f[2] < 0 ||
      (size_t)f[0] >= nAtoms || (size_t)f[1] >= nAtoms || (size_t)f[2] >= nAtoms) {
    out[0] = out[1] = out[2] = 0;
    return;
  }
  const auto B = detail::FrameBasis::make(x, f);
  B.apply(pt, out);
}

// With a host object, only that translation unit sees the ISA-specific
// implementation. Keep the header-only path for standalone callers.
#if defined(LF_GRAD_OF3_LOSS_HOST) && LF_GRAD_OF3_LOSS_HOST
namespace detail {
template <class R>
static inline double crossEntropyScalar(const R* lg, int K, int bin, double scale, double* g) {
  if (K <= 0 || bin < 0 || bin >= K) return 0;
  if (K <= 128) {
    double ex[128];
    double mx = (double)lg[0];
    for (int k = 1; k < K; ++k) mx = std::max(mx, (double)lg[k]);
    double other = 0;
    for (int k = 0; k < bin; ++k) {
      ex[k] = std::exp((double)lg[k] - mx);
      other += ex[k];
    }
    for (int k = bin + 1; k < K; ++k) {
      ex[k] = std::exp((double)lg[k] - mx);
      other += ex[k];
    }
    const double target = (double)lg[bin] - mx;
    if (target != 0) ex[bin] = std::exp(target);
    const double z = (target == 0 ? 1.0 : ex[bin]) + other;
    if (g) {
      ex[bin] = -other;
      for (int k = 0; k < K; ++k) g[k] += scale * (ex[k] / z);
    }
    return target == 0 ? std::log1p(other) : std::log(z) - target;
  }
  double mx = (double)lg[0];
  for (int k = 1; k < K; ++k) mx = std::max(mx, (double)lg[k]);
  double other = 0;
  for (int k = 0; k < K; ++k) if (k != bin) other += std::exp((double)lg[k] - mx);
  const double target = (double)lg[bin] - mx, z = std::exp(target) + other;
  if (g) for (int k = 0; k < K; ++k)
    g[k] += scale * ((k == bin ? -other : std::exp((double)lg[k] - mx)) / z);
  return target == 0 ? std::log1p(other) : std::log(z) - target;
}
double crossEntropyHost(const float* lg, int K, int bin, double scale, double* g);
double crossEntropyHost(const double* lg, int K, int bin, double scale, double* g);
}  // namespace detail

// cross entropy against a one-hot bin; its gradient (softmax - onehot) * scale added into g
template <class R> inline double crossEntropy(const R* lg, int K, int bin, double scale, double* g) {
  if constexpr (std::is_same_v<R, float> || std::is_same_v<R, double>) {
    return detail::crossEntropyHost(lg, K, bin, scale, g);
  } else {
    return detail::crossEntropyScalar(lg, K, bin, scale, g);
  }
}
#endif

#if defined(LF_GRAD_OF3_LOSS_HOST) && LF_GRAD_OF3_LOSS_HOST && !defined(LF_GRAD_OF3_LOSS_HOST_IMPL)
namespace detail {
const char* simdTier() noexcept;
const char* expSimdTier() noexcept;
}  // namespace detail

Diffusion diffusionLoss(const Layout& L, const std::vector<double>& x, const std::vector<double>& xt,
                        const std::vector<double>& gm, double t, const DiffusionWeights& W, std::vector<double>* dx,
                        double scale = 1,
                        const std::function<double(double, std::vector<double>*)>& smoothLddt = {},
                        const std::vector<double>* lossAtom = nullptr);
double lddt(const Layout& L, const std::vector<double>& x, const std::vector<double>& xt, const std::vector<double>& gm);
template <class R>
double distogramLoss(const Layout& L, const std::vector<double>& xt, const std::vector<double>& gm,
                     const R* logits, int K, double scale, double* g);
extern template double distogramLoss<float>(const Layout&, const std::vector<double>&, const std::vector<double>&,
                                            const float*, int, double, double*);
extern template double distogramLoss<double>(const Layout&, const std::vector<double>&, const std::vector<double>&,
                                             const double*, int, double, double*);
template <class R>
double plddtLoss(const Layout& L, const std::vector<double>& x, const std::vector<double>& xt,
                 const std::vector<double>& gm, const R* logits, int K, double scale, double* g);
extern template double plddtLoss<float>(const Layout&, const std::vector<double>&, const std::vector<double>&,
                                        const std::vector<double>&, const float*, int, double, double*);
extern template double plddtLoss<double>(const Layout&, const std::vector<double>&, const std::vector<double>&,
                                         const std::vector<double>&, const double*, int, double, double*);
template <class R>
double pdeLoss(const Layout& L, const std::vector<double>& x, const std::vector<double>& xt,
               const std::vector<double>& gm, const R* logits, int K, double scale, double* g);
extern template double pdeLoss<float>(const Layout&, const std::vector<double>&, const std::vector<double>&,
                                      const std::vector<double>&, const float*, int, double, double*);
extern template double pdeLoss<double>(const Layout&, const std::vector<double>&, const std::vector<double>&,
                                       const std::vector<double>&, const double*, int, double, double*);
template <class R>
double paeLoss(const Layout& L, const std::vector<double>& x, const std::vector<double>& xt,
               const std::vector<double>& gm, const R* logits, int K, double scale, double* g);
extern template double paeLoss<float>(const Layout&, const std::vector<double>&, const std::vector<double>&,
                                      const std::vector<double>&, const float*, int, double, double*);
extern template double paeLoss<double>(const Layout&, const std::vector<double>&, const std::vector<double>&,
                                       const std::vector<double>&, const double*, int, double, double*);
template <class R>
double resolvedLoss(const Layout& L, const std::vector<double>& gm, const R* logits, double scale, double* g);
extern template double resolvedLoss<float>(const Layout&, const std::vector<double>&, const float*, double, double*);
extern template double resolvedLoss<double>(const Layout&, const std::vector<double>&, const double*, double, double*);
#else
#ifdef LF_GRAD_OF3_LOSS_HOST_IMPL
#define OF3_LOSS_API
#else
#define OF3_LOSS_API inline
#endif

namespace detail {

OF3_LOSS_API const char* simdTier() noexcept {
  const int lvl = hwSimdGridMode();
  return lvl >= 2 ? "AVX-512F" : (lvl == 1 ? "AVX2" : "scalar");
}

OF3_LOSS_API const char* expSimdTier() noexcept {
  const int lvl = hwSimdExpMode();
  return lvl >= 2 ? "AVX-512F" : (lvl == 1 ? "AVX2" : "scalar");
}

#if !defined(__CUDACC__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((noinline))
#endif
static inline double diffusionSmoothLddtGrid(const std::vector<double>& x, const std::vector<double>& xt,
                                             const std::vector<size_t>& live, const std::vector<int>& tok,
                                             const std::vector<uint8_t>& isNuc, int firstNucTok,
                                             const DiffusionWeights& W, double scale, double sh,
                                             std::vector<double>* dx) {
  const size_t M = live.size();
  // Exact 15.0625 A (241/16) CSR 3D voxel grid: +-1 cells cover 15.0 A and +-2 cells cover 30.125 > 30.0 A.
  constexpr double invCell = 16.0 / 241.0;
  size_t hcap = 64;
  while (hcap < M * 2u + 16u) hcap <<= 1;
  const size_t hmask = hcap - 1;
  std::vector<uint32_t> htab(hcap, 0u);
  std::vector<DiffVox> buckets;
  buckets.reserve(M / 4 + 16);
  std::vector<int> atomBid(M, -1);

  std::vector<double> xtL(M), ytL(M), ztL(M), xpL(M), ypL(M), zpL(M);
  for (size_t b = 0; b < M; ++b) {
    const size_t sl = live[b];
    const double bx = xt[sl * 3], by = xt[sl * 3 + 1], bz = xt[sl * 3 + 2];
    xtL[b] = bx; ytL[b] = by; ztL[b] = bz;
    xpL[b] = x[sl * 3]; ypL[b] = x[sl * 3 + 1]; zpL[b] = x[sl * 3 + 2];
    const int64_t cx = (int64_t)std::floor(bx * invCell);
    const int64_t cy = (int64_t)std::floor(by * invCell);
    const int64_t cz = (int64_t)std::floor(bz * invCell);
    size_t pos = (size_t)hashVoxel(cx, cy, cz) & hmask;
    while (true) {
      const uint32_t slot = htab[pos];
      if (slot == 0u) {
        const int bid = (int)buckets.size();
        htab[pos] = (uint32_t)(bid + 1);
        buckets.push_back({cx, cy, cz, 0, 1, isNuc[b] ? tok[b] : std::numeric_limits<int>::max()});
        atomBid[b] = bid;
        break;
      }
      auto& bk = buckets[(size_t)(slot - 1u)];
      if (bk.cx == cx && bk.cy == cy && bk.cz == cz) {
        ++bk.count;
        if (isNuc[b] && tok[b] < bk.minNucTok) bk.minNucTok = tok[b];
        atomBid[b] = (int)(slot - 1u);
        break;
      }
      pos = (pos + 1) & hmask;
    }
  }
  int totalAtoms = 0;
  for (auto& bk : buckets) { bk.start = totalAtoms; totalAtoms += bk.count; bk.count = 0; }
  const size_t allocN = (size_t)totalAtoms + 8u;
  std::vector<double> cellTx(allocN, 0.0), cellTy(allocN, 0.0), cellTz(allocN, 0.0);
  std::vector<uint32_t> cellB(allocN, 0u);
  std::vector<int> cellTok(allocN, 0);
  std::vector<uint8_t> cellNuc(allocN, 0u);
  for (size_t b = 0; b < M; ++b) {
    auto& bk = buckets[(size_t)atomBid[b]];
    const size_t pos = (size_t)(bk.start + bk.count++);
    cellTx[pos] = xtL[b];
    cellTy[pos] = ytL[b];
    cellTz[pos] = ztL[b];
    cellB[pos] = (uint32_t)b;
    cellTok[pos] = tok[b];
    cellNuc[pos] = isNuc[b];
  }

  // Store compact per-atom gradient slices (when dx != nullptr) and per-pair e in slab buffers
  // so num sums and dx accumulates in exact baseline order without vector realloc/munmap overhead.
  std::vector<PagedBuf<double>> chunkEs((size_t)LOSS_THREADS);
  std::vector<PagedBuf<uint32_t>> chunkGradB((size_t)LOSS_THREADS);
  std::vector<PagedBuf<double>> chunkGradG((size_t)LOSS_THREADS);
  const bool wantGrad = (dx != nullptr);
  std::vector<AtomGradSlice> atomSlices(wantGrad ? M : 0u);
  int usedT = 0;
  const int simdMode = hwSimdExpMode();
  const int gridSimd = hwSimdGridMode();
  const bool useFma = distSq3UsesFma();
  (void)gridSimd;
  (void)useFma;
  const uint32_t maxB = (uint32_t)(M - 1);
  const uint32_t* htabP = htab.data();
  const DiffVox* bucketsP = buckets.data();
  const double* cellTxP = cellTx.data();
  const double* cellTyP = cellTy.data();
  const double* cellTzP = cellTz.data();
  const uint32_t* cellBP = cellB.data();
  const int* cellTokP = cellTok.data();
  const uint8_t* cellNucP = cellNuc.data();
  const double* xpLP = xpL.data();
  const double* ypLP = ypL.data();
  const double* zpLP = zpL.data();
  parallelChunks(M, usedT, [&](int tid, size_t a0, size_t a1) {
    auto& es = chunkEs[(size_t)tid];
    auto& gB = chunkGradB[(size_t)tid];
    auto& gG = chunkGradG[(size_t)tid];
    std::vector<uint32_t> hitB(M), tmpB;
    std::vector<double> hitDg(M), tmpDg, hitDel, hitDp, hitDiff, hitDe;
    hitDel.reserve(512);
    hitDe.reserve(512);
    if (wantGrad) {
      hitDp.reserve(512);
      hitDiff.reserve(512);
    }
    uint32_t* hitBP = hitB.data();
    double* hitDgP = hitDg.data();
    for (size_t a = a0; a < a1; ++a) {
      const int tl = tok[a];
      const double ax = xtL[a], ay = ytL[a], az = ztL[a];
      const bool nucA = isNuc[a] != 0;
      const bool can30 = nucA || (W.rf3Lddt && firstNucTok < tl);
      const int64_t cx = bucketsP[(size_t)atomBid[a]].cx;
      const int64_t cy = bucketsP[(size_t)atomBid[a]].cy;
      const int64_t cz = bucketsP[(size_t)atomBid[a]].cz;
      size_t nH = 0;
      bool scanSimdDone = false;
#if !defined(__CUDACC__) && (OF3_X86_RUNTIME_AVX512 || defined(__AVX512F__))
      if (gridSimd == 2) {
#if defined(__FMA__)
        if (useFma) {
          nH = scanDiffAtomAvx512<true>((uint32_t)a, tl, W.rf3Lddt, nucA, can30, ax, ay, az, cx, cy, cz,
                                        htabP, hmask, bucketsP, cellTxP, cellTyP, cellTzP,
                                        cellBP, cellTokP, cellNucP, hitBP, hitDgP);
        } else {
          nH = scanDiffAtomAvx512<false>((uint32_t)a, tl, W.rf3Lddt, nucA, can30, ax, ay, az, cx, cy, cz,
                                         htabP, hmask, bucketsP, cellTxP, cellTyP, cellTzP,
                                         cellBP, cellTokP, cellNucP, hitBP, hitDgP);
        }
#else
        nH = scanDiffAtomAvx512<false>((uint32_t)a, tl, W.rf3Lddt, nucA, can30, ax, ay, az, cx, cy, cz,
                                       htabP, hmask, bucketsP, cellTxP, cellTyP, cellTzP,
                                       cellBP, cellTokP, cellNucP, hitBP, hitDgP);
#endif
        scanSimdDone = true;
      }
#endif
#if !defined(__CUDACC__) && (OF3_X86_RUNTIME_AVX2 || defined(__AVX2__))
      if (!scanSimdDone && gridSimd >= 1) {
#if defined(__FMA__)
        if (useFma) {
          nH = scanDiffAtomAvx2<true>((uint32_t)a, tl, W.rf3Lddt, nucA, can30, ax, ay, az, cx, cy, cz,
                                      htabP, hmask, bucketsP, cellTxP, cellTyP, cellTzP,
                                      cellBP, cellTokP, cellNucP, hitBP, hitDgP);
        } else {
          nH = scanDiffAtomAvx2<false>((uint32_t)a, tl, W.rf3Lddt, nucA, can30, ax, ay, az, cx, cy, cz,
                                       htabP, hmask, bucketsP, cellTxP, cellTyP, cellTzP,
                                       cellBP, cellTokP, cellNucP, hitBP, hitDgP);
        }
#else
        nH = scanDiffAtomAvx2<false>((uint32_t)a, tl, W.rf3Lddt, nucA, can30, ax, ay, az, cx, cy, cz,
                                     htabP, hmask, bucketsP, cellTxP, cellTyP, cellTzP,
                                     cellBP, cellTokP, cellNucP, hitBP, hitDgP);
#endif
        scanSimdDone = true;
      }
#endif
      if (!scanSimdDone) {
        const int64_t rad = can30 ? 2 : 1;
        for (int64_t dxi = -rad; dxi <= rad; ++dxi) {
          for (int64_t dyi = -rad; dyi <= rad; ++dyi) {
            for (int64_t dzi = -rad; dzi <= rad; ++dzi) {
              const int64_t qx = cx + dxi, qy = cy + dyi, qz = cz + dzi;
              size_t pos = (size_t)hashVoxel(qx, qy, qz) & hmask;
              while (true) {
                const uint32_t slot = htabP[pos];
                if (slot == 0u) break;
                const auto& bk = bucketsP[(size_t)(slot - 1u)];
                if (bk.cx == qx && bk.cy == qy && bk.cz == qz) {
                  const int end = bk.start + bk.count;
                  for (int p = bk.start; p < end; ++p) {
                    const uint32_t cb = cellBP[p];
                    if (cb == (uint32_t)a) continue;
                    const int ctok = cellTokP[p];
                    if (W.rf3Lddt && tl == ctok) continue;
                    const double cut = (W.rf3Lddt ? (ctok < tl ? (cellNucP[p] != 0) : nucA) : nucA) ? 30.0 : 15.0;
                    const double d2 = distSq3(ax - cellTxP[p], ay - cellTyP[p], az - cellTzP[p]);
                    const double g2 = EPS + d2;
                    if (!(g2 < cut * cut)) continue;
                    const double dg = std::sqrt(g2);
                    if (dg < cut) {
                      hitBP[nH] = cb;
                      hitDgP[nH] = dg;
                      ++nH;
                    }
                  }
                  break;
                }
                pos = (pos + 1) & hmask;
              }
            }
          }
        }
      }
      if (nH == 0) continue;
      sortHitsByB(hitBP, hitDgP, nH, maxB, tmpB, tmpDg);
      double* esPtr = es.alloc(nH);
      hitDel.resize(nH);
      hitDe.resize(nH);
      if (wantGrad) {
        hitDp.resize(nH);
        hitDiff.resize(nH);
      }
      const double px0 = xpLP[a], px1 = ypLP[a], px2 = zpLP[a];
      bool dpSimdDone = false;
#if !defined(__CUDACC__) && (OF3_X86_RUNTIME_AVX512 || defined(__AVX512F__))
      if (gridSimd == 2) {
#if defined(__FMA__)
        if (useFma) {
          computeDiffDpAvx512<true>(px0, px1, px2, sh, wantGrad, hitBP, hitDgP, nH,
                                    xpLP, ypLP, zpLP, hitDel.data(),
                                    wantGrad ? hitDp.data() : nullptr, wantGrad ? hitDiff.data() : nullptr);
        } else {
          computeDiffDpAvx512<false>(px0, px1, px2, sh, wantGrad, hitBP, hitDgP, nH,
                                     xpLP, ypLP, zpLP, hitDel.data(),
                                     wantGrad ? hitDp.data() : nullptr, wantGrad ? hitDiff.data() : nullptr);
        }
#else
        computeDiffDpAvx512<false>(px0, px1, px2, sh, wantGrad, hitBP, hitDgP, nH,
                                   xpLP, ypLP, zpLP, hitDel.data(),
                                   wantGrad ? hitDp.data() : nullptr, wantGrad ? hitDiff.data() : nullptr);
#endif
        dpSimdDone = true;
      }
#endif
#if !defined(__CUDACC__) && (OF3_X86_RUNTIME_AVX2 || defined(__AVX2__))
      if (!dpSimdDone && gridSimd >= 1) {
#if defined(__FMA__)
        if (useFma) {
          computeDiffDpAvx2<true>(px0, px1, px2, sh, wantGrad, hitBP, hitDgP, nH,
                                  xpLP, ypLP, zpLP, hitDel.data(),
                                  wantGrad ? hitDp.data() : nullptr, wantGrad ? hitDiff.data() : nullptr);
        } else {
          computeDiffDpAvx2<false>(px0, px1, px2, sh, wantGrad, hitBP, hitDgP, nH,
                                   xpLP, ypLP, zpLP, hitDel.data(),
                                   wantGrad ? hitDp.data() : nullptr, wantGrad ? hitDiff.data() : nullptr);
        }
#else
        computeDiffDpAvx2<false>(px0, px1, px2, sh, wantGrad, hitBP, hitDgP, nH,
                                 xpLP, ypLP, zpLP, hitDel.data(),
                                 wantGrad ? hitDp.data() : nullptr, wantGrad ? hitDiff.data() : nullptr);
#endif
        dpSimdDone = true;
      }
#endif
      if (!dpSimdDone) {
        for (size_t h = 0; h < nH; ++h) {
          const uint32_t b = hitBP[h];
          const double dp = std::sqrt(EPS + distSq3(px0 - xpLP[b], px1 - ypLP[b], px2 - zpLP[b]));
          const double diff = dp - hitDgP[h] + sh;
          hitDel[h] = std::fabs(diff);
          if (wantGrad) {
            hitDp[h] = dp;
            hitDiff[h] = diff;
          }
        }
      }
      evalLddt4Batch(hitDel.data(), nH, esPtr, hitDe.data(), simdMode);
      if (wantGrad) {
        uint32_t* outB = gB.alloc(nH);
        double* outG = gG.alloc(nH);
        std::copy(hitBP, hitBP + nH, outB);
        bool gSimdDone = false;
#if !defined(__CUDACC__) && (OF3_X86_RUNTIME_AVX512 || defined(__AVX512F__))
        if (gridSimd == 2) {
          computeDiffGradGAvx512(hitDe.data(), hitDiff.data(), hitDp.data(), outG, nH);
          gSimdDone = true;
        }
#endif
#if !defined(__CUDACC__) && (OF3_X86_RUNTIME_AVX2 || defined(__AVX2__))
        if (!gSimdDone && gridSimd >= 1) {
          computeDiffGradGAvx2(hitDe.data(), hitDiff.data(), hitDp.data(), outG, nH);
          gSimdDone = true;
        }
#endif
        if (!gSimdDone) {
          for (size_t h = 0; h < nH; ++h) {
            outG[h] = hitDe[h] * (hitDiff[h] > 0 ? 1 : -1) / hitDp[h];
          }
        }
        atomSlices[a] = {outB, outG, (uint32_t)nH};
      }
    }
  });

  double num = 0;
  uint64_t denCnt = 0;
  for (int tid = 0; tid < usedT; ++tid) {
    for (const auto& sl : chunkEs[(size_t)tid].slabs) {
      const double* p = sl.data.get();
      const size_t n = sl.used;
      for (size_t i = 0; i < n; ++i) num += p[i];
    }
    denCnt += chunkEs[(size_t)tid].total;
  }
  const double den = (double)denCnt;
  const double denEps = den + EPS;
  const double lddtLossVal = 1 - num / denEps;
  if (dx && denCnt > 0) {
    const double negScaleW = (-scale) * W.lddt;
    double* dxPtr = dx->data();
    const size_t* liveP = live.data();
    const AtomGradSlice* slicesP = atomSlices.data();
    int scatterT = 0;
    parallelChunks(M, scatterT, [&](int /*tid*/, size_t k0, size_t k1) {
#if !defined(__CUDACC__) && (OF3_X86_RUNTIME_AVX512 || defined(__AVX512F__))
      if (gridSimd == 2) {
        scatterDiffPartitionAvx512(M, k0, k1, negScaleW, denEps, slicesP, liveP, xpLP, ypLP, zpLP, dxPtr);
        return;
      }
#endif
#if !defined(__CUDACC__) && (OF3_X86_RUNTIME_AVX2 || defined(__AVX2__))
      if (gridSimd >= 1) {
        scatterDiffPartitionAvx2(M, k0, k1, negScaleW, denEps, slicesP, liveP, xpLP, ypLP, zpLP, dxPtr);
        return;
      }
#endif
      for (size_t a = 0; a < M; ++a) {
        const auto& sl = slicesP[a];
        const size_t nH = sl.count;
        if (nH == 0) continue;
        const uint32_t* sb = sl.b;
        const double* sg = sl.g;
        const double ax = xpLP[a], ay = ypLP[a], az = zpLP[a];
        if (a >= k0 && a < k1) {
          const size_t ll = liveP[a] * 3;
          double dx0 = dxPtr[ll + 0], dx1 = dxPtr[ll + 1], dx2 = dxPtr[ll + 2];
          for (size_t h = 0; h < nH; ++h) {
            const uint32_t b = sb[h];
            const double c = negScaleW * sg[h];
            const double gx = c * (ax - xpLP[b]) / denEps;
            const double gy = c * (ay - ypLP[b]) / denEps;
            const double gz = c * (az - zpLP[b]) / denEps;
            dx0 += gx;
            dx1 += gy;
            dx2 += gz;
            if ((size_t)b >= k0 && (size_t)b < k1) {
              const size_t mm = liveP[b] * 3;
              dxPtr[mm + 0] -= gx;
              dxPtr[mm + 1] -= gy;
              dxPtr[mm + 2] -= gz;
            }
          }
          dxPtr[ll + 0] = dx0;
          dxPtr[ll + 1] = dx1;
          dxPtr[ll + 2] = dx2;
        } else {
          if ((size_t)sb[nH - 1] < k0 || (size_t)sb[0] >= k1) continue;
          const size_t hLo = (size_t)(std::lower_bound(sb, sb + nH, (uint32_t)k0) - sb);
          const size_t hHi = (size_t)(std::lower_bound(sb + hLo, sb + nH, (uint32_t)k1) - sb);
          for (size_t h = hLo; h < hHi; ++h) {
            const uint32_t b = sb[h];
            const double c = negScaleW * sg[h];
            const size_t mm = liveP[b] * 3;
            dxPtr[mm + 0] -= c * (ax - xpLP[b]) / denEps;
            dxPtr[mm + 1] -= c * (ay - ypLP[b]) / denEps;
            dxPtr[mm + 2] -= c * (az - zpLP[b]) / denEps;
          }
        }
      }
    });
  }
  return lddtLossVal;
}

}  // namespace detail

// one diffusion sample: x the denoised positions, xt/gm the truth and its resolved mask; dx += d total / d x * scale
// `smoothLddt` (null: the host's below) computes 1 - lddt and adds its scaled gradient - of3dev::SmoothLddt on the device
OF3_LOSS_API Diffusion diffusionLoss(const Layout& L, const std::vector<double>& x, const std::vector<double>& xt,
                               const std::vector<double>& gm, double t, const DiffusionWeights& W, std::vector<double>* dx,
                               double scale = 1,
                               const std::function<double(double, std::vector<double>*)>& smoothLddt = {},
                               const std::vector<double>* lossAtom = nullptr) {
  // (lossAtom: OpenFold3's loss_token_mask on atoms - the disordered set's protein-only diffusion terms; the alignment
  // still weighs every resolved atom)
  Diffusion D;
  const size_t A = L.atoms();
  if (A == 0) return D;
  if (!std::isfinite(t) || !(t > 0) || !std::isfinite(W.sigmaData) || !(W.sigmaData > 0) || !std::isfinite(scale)) {
    return D;
  }
  const double wt = (t * t + W.sigmaData * W.sigmaData) / ((t * W.sigmaData) * (t * W.sigmaData));
  if (!std::isfinite(wt)) return D;
  if (dx && dx->size() / 3 < A) {
    throw std::invalid_argument("of3::diffusionLoss: gradient buffer dx is too small for layout atoms");
  }
  std::vector<double> w(A, 0), m(A, 0);
  std::vector<size_t> live;
  live.reserve(A);
  for (size_t i = 0; i < A && i < L.exists.size(); ++i) {
    if (!L.exists[i]) continue;
    const size_t tk = i / (size_t)L.dense;
    w[i] = 1 + W.dna * (tk < L.dna.size() ? L.dna[tk] : 0)
             + W.rna * (tk < L.rna.size() ? L.rna[tk] : 0)
             + W.ligand * (tk < L.ligand.size() ? L.ligand[tk] : 0);
    m[i] = i < gm.size() && gm[i] > 0 && finiteXYZ(xt, (int)i) && finiteXYZ(x, (int)i);
    if (m[i] && (!lossAtom || (i < lossAtom->size() && (*lossAtom)[i] > 0))) live.push_back(i);
  }
  // mse: the truth aligned onto the prediction (detached)
  {
    std::vector<double> wa(A); for (size_t i = 0; i < A; ++i) wa[i] = w[i] * m[i];
    double R[3][3], tr[3];
    weightedAlign(xt, x, wa, R, tr);
    const double cnt = (double)live.size();
    for (size_t i : live) {
      for (int p = 0; p < 3; ++p) {
        double al = tr[p]; for (int c = 0; c < 3; ++c) al += R[p][c] * xt[i * 3 + c];
        const double e = x[i * 3 + p] - al;
        D.mse += e * e * w[i] / 3.0 / (cnt + EPS);
        if (dx) (*dx)[i * 3 + p] += scale * wt * W.mse * 2 * e * w[i] / 3.0 / (cnt + EPS);
      }
    }
  }
  // bond: atom pairs (l of a ligand token i, m of a polymer token j bonded to it), both resolved
  if (W.bond != 0 && !L.bondTok.empty()) {
    std::vector<std::pair<size_t, size_t>> pairs;
    const size_t nEx = L.exists.size();
    const size_t nLig = L.ligand.size();
    const size_t nBt = L.bondTok.size();
    for (int i = 0; i < L.n; ++i) {
      if ((size_t)i >= nLig || !L.ligand[i]) continue;
      for (int j = 0; j < L.n; ++j) {
        const size_t ij = (size_t)i * (size_t)L.n + (size_t)j;
        if (((size_t)j < nLig && L.ligand[j]) || ij >= nBt || !L.bondTok[ij]) continue;
        for (int a = 0; a < L.dense; ++a) for (int b = 0; b < L.dense; ++b) {
          const size_t l = (size_t)i * (size_t)L.dense + (size_t)a, mm = (size_t)j * (size_t)L.dense + (size_t)b;
          if (l < nEx && mm < nEx && L.exists[l] && L.exists[mm] && m[l] && m[mm]) pairs.push_back({l, mm});
        }
      }
    }
    for (auto [l, mm] : pairs) {
      const double dp = dist(x, l, mm), dg = dist(xt, l, mm), e = dp - dg;
      D.bond += e * e / den32((double)pairs.size());
      if (dx) for (int p = 0; p < 3; ++p) {
        const double g = scale * wt * W.bond * 2 * e / den32((double)pairs.size()) * (x[l * 3 + p] - x[mm * 3 + p]) / dp;
        (*dx)[l * 3 + p] += g; (*dx)[mm * 3 + p] -= g;
      }
    }
  }
  // smooth LDDT
  if (smoothLddt) D.lddt = smoothLddt(scale * W.lddt, dx);
  else {
    const size_t M = live.size();
    bool gridSafe = (M >= 64);
    std::vector<int> tok(M);
    std::vector<uint8_t> isNuc(M, 0);
    int firstNucTok = std::numeric_limits<int>::max();
    for (size_t a = 0; a < M; ++a) {
      const size_t l = live[a];
      const int tl = (int)(l / (size_t)L.dense);
      tok[a] = tl;
      isNuc[a] = (uint8_t)L.nucleotide(tl);
      if (isNuc[a] && tl < firstNucTok) firstNucTok = tl;
      if (!(std::fabs(xt[l * 3]) < 1e13 && std::fabs(xt[l * 3 + 1]) < 1e13 && std::fabs(xt[l * 3 + 2]) < 1e13)) {
        gridSafe = false;
      }
    }

    struct LddtTerm { size_t l, m; double e, g; };
    const double sh = W.rf3Lddt ? 1e-6 : 0.0;
    auto evalPair = [&](size_t l, size_t mm, double dg, LddtTerm& out) {
      const double dp = dist(x, l, mm), del = std::fabs(dp - dg + sh);
      double e = 0, de = 0;
      detail::evalLddt4(del, e, de);
      out.l = l;
      out.m = mm;
      out.e = e;
      out.g = de * (dp - dg + sh > 0 ? 1 : -1) / dp;
    };

    if (!gridSafe) {
      double num = 0, den = 0;
      struct T { size_t l, m; double g; };
      std::vector<T> terms;
      for (size_t a = 0; a < M; ++a) {
        const size_t l = live[a];
        const int tl = tok[a];
        const bool nuc = isNuc[a] != 0;
        for (size_t b = 0; b < M; ++b) {
          if (a == b) continue;
          const size_t mm = live[b];
          const int tm = tok[b];
          const double cut = (W.rf3Lddt ? L.nucleotide(std::min(tl, tm)) : nuc) ? 30.0 : 15.0;
          if (W.rf3Lddt && tl == tm) continue;
          const double dg = dist(xt, l, mm);
          if (!(dg < cut)) continue;
          LddtTerm lt{};
          evalPair(l, mm, dg, lt);
          num += lt.e; den += 1;
          if (dx) terms.push_back({l, mm, lt.g});
        }
      }
      D.lddt = 1 - num / (den + EPS);
      if (dx) for (auto& T_ : terms)
        for (int p = 0; p < 3; ++p) {
          const double g = -scale * W.lddt * T_.g * (x[T_.l * 3 + p] - x[T_.m * 3 + p]) / (den + EPS);
          (*dx)[T_.l * 3 + p] += g; (*dx)[T_.m * 3 + p] -= g;
        }
    } else {
      D.lddt = detail::diffusionSmoothLddtGrid(x, xt, live, tok, isNuc, firstNucTok, W, scale, sh, dx);
    }
  }
  D.total = wt * (W.mse * D.mse + W.bond * D.bond) + W.lddt * D.lddt;
  return D;
}

// lDDT (all atoms, as a validation metric): over resolved atom pairs l != m within 15 A in the truth (30 where m is a
// nucleotide's), the mean over thresholds 0.5, 1, 2, 4 of |d - d_true| below it, averaged over the pairs
OF3_LOSS_API double lddt(const Layout& L, const std::vector<double>& x, const std::vector<double>& xt, const std::vector<double>& gm) {
  const size_t A = L.atoms();
  std::vector<size_t> live;
  for (size_t i = 0; i < A && i < L.exists.size() && i < gm.size(); ++i)
    if (L.exists[i] && gm[i] > 0 && finiteXYZ(xt, (int)i) && finiteXYZ(x, (int)i)) live.push_back(i);
  const size_t M = live.size();
  if (M <= 1) return 0;

  bool gridSafe = (M >= 64);
  bool anyNuc = false;
  for (size_t b = 0; b < M; ++b) {
    const size_t m = live[b];
    if (L.nucleotide((int)(m / (size_t)L.dense))) anyNuc = true;
    if (!(std::fabs(xt[m * 3]) < 1e13 && std::fabs(xt[m * 3 + 1]) < 1e13 && std::fabs(xt[m * 3 + 2]) < 1e13)) gridSafe = false;
  }

  if (!gridSafe) {
    double num = 0, den = 0;
    for (size_t l : live) for (size_t m : live) {
      if (l == m) continue;
      const double dg = dist(xt, l, m);
      if (!(dg < (L.nucleotide((int)(m / L.dense)) ? 30 : 15))) continue;
      const double d = std::fabs(dist(x, l, m) - dg);
      num += 0.25 * ((d < 0.5) + (d < 1) + (d < 2) + (d < 4)); den += 1;
    }
    return den > 0 ? num / den : 0;
  }

  // Exact quarter-integer counts (k * 0.25) have zero rounding error in IEEE-754 double up to 2^51 pairs.
  // Separate 27-cell (+-1) SoA CSR grids for 15 A non-nucleotide targets (15.0625 A = 241/16) and 30 A nucleotide targets
  // (30.125 A = 241/8) avoid scanning 125 (+-2) cells when mixed protein/nucleotide complexes are evaluated.
  std::vector<size_t> live15, live30;
  live15.reserve(M);
  if (anyNuc) live30.reserve(M);
  for (size_t m : live) {
    if (L.nucleotide((int)(m / (size_t)L.dense))) live30.push_back(m);
    else live15.push_back(m);
  }
  detail::LddtSubGrid<false> g15, g30;
  g15.build(live15, x, xt, 16.0 / 241.0, 15.0);
  g30.build(live30, x, xt, 8.0 / 241.0, 30.0);

  uint64_t chunkQ4[LOSS_THREADS] = {};
  uint64_t chunkDen[LOSS_THREADS] = {};
  int usedT = 0;
  const int gridSimd = detail::hwSimdGridMode();
  const bool useFma = detail::distSq3UsesFma();
  const size_t* liveP = live.data();
  const double* xP = x.data();
  const double* xtP = xt.data();
  detail::parallelChunks(M, usedT, [&](int tid, size_t a0, size_t a1) {
    uint64_t q4 = 0, cnt = 0;
    g15.queryRange<false>(a0, a1, liveP, xP, xtP, &q4, &cnt, gridSimd, useFma);
    g30.queryRange<false>(a0, a1, liveP, xP, xtP, &q4, &cnt, gridSimd, useFma);
    chunkQ4[tid] = q4;
    chunkDen[tid] = cnt;
  });
  uint64_t totQ4 = 0, totDen = 0;
  for (int tid = 0; tid < usedT; ++tid) { totQ4 += chunkQ4[tid]; totDen += chunkDen[tid]; }
  return totDen > 0 ? (0.25 * (double)totQ4) / (double)totDen : 0;
}

// cross entropy against a one-hot bin; its gradient (softmax - onehot) * scale added into g
namespace detail {
template <class R> static inline double crossEntropyImpl(const R* lg, int K, int bin, double scale, double* g) {
  if (K <= 0 || bin < 0 || bin >= K) return 0;
  // Keep the other bins separate: when the target dominates, z can round to 1 and p_target - 1 to 0.
  if (K <= 128) {
    alignas(64) double ex[128];
    double mx = 0.0;
    double other = 0;
    bool simdDone = false;
#if OF3_ZIV_EXP_OK && !defined(__CUDACC__)
    if constexpr (std::is_same_v<R, float> || std::is_same_v<R, double>) {
      const int mode = hwSimdExpMode();
      if (mode > 0 && K >= 4 && isRoundNearest()) {
#if OF3_X86_RUNTIME_AVX512 || defined(__AVX512F__)
        if (mode == 2 && K >= 8) {
          mx = fillExpAvx512(lg, K, ex);
          simdDone = true;
        }
#endif
#if OF3_X86_RUNTIME_AVX2 || (defined(__AVX2__) && defined(__FMA__))
        if (!simdDone) {
          mx = fillExpAvx2Fma(lg, K, ex);
          simdDone = true;
        }
#endif
      }
    }
#endif
    if (simdDone) {
      for (int k = 0; k < bin; ++k) other += ex[k];
      for (int k = bin + 1; k < K; ++k) other += ex[k];
    } else {
      mx = (double)lg[0];
      for (int k = 1; k < K; ++k) mx = std::max(mx, (double)lg[k]);
      for (int k = 0; k < bin; ++k) {
        ex[k] = std::exp((double)lg[k] - mx);
        other += ex[k];
      }
      for (int k = bin + 1; k < K; ++k) {
        ex[k] = std::exp((double)lg[k] - mx);
        other += ex[k];
      }
      const double t0 = (double)lg[bin] - mx;
      if (t0 != 0) ex[bin] = std::exp(t0);
    }
    const double target = (double)lg[bin] - mx;
    const double z = (target == 0 ? 1.0 : ex[bin]) + other;
    if (g) {
      // Store -other in ex[bin] before the branchless loop: preserves cancellation precision
      // and avoids compilers rewriting g[bin] + scale * (-other / z) to g[bin] - scale * (other / z) in RU/RD.
      ex[bin] = -other;
      for (int k = 0; k < K; ++k) g[k] += scale * (ex[k] / z);
    }
    return target == 0 ? std::log1p(other) : std::log(z) - target;
  }
  double mx = (double)lg[0];
  for (int k = 1; k < K; ++k) mx = std::max(mx, (double)lg[k]);
  double other = 0;
  for (int k = 0; k < K; ++k) if (k != bin) other += std::exp((double)lg[k] - mx);
  const double target = (double)lg[bin] - mx, z = std::exp(target) + other;
  if (g) for (int k = 0; k < K; ++k)
    g[k] += scale * ((k == bin ? -other : std::exp((double)lg[k] - mx)) / z);
  return target == 0 ? std::log1p(other) : std::log(z) - target;
}

#if defined(LF_GRAD_OF3_LOSS_HOST) && LF_GRAD_OF3_LOSS_HOST
OF3_LOSS_API double crossEntropyHost(const float* lg, int K, int bin, double scale, double* g) {
  return crossEntropyImpl<float>(lg, K, bin, scale, g);
}
OF3_LOSS_API double crossEntropyHost(const double* lg, int K, int bin, double scale, double* g) {
  return crossEntropyImpl<double>(lg, K, bin, scale, g);
}
#endif
}  // namespace detail

#if !(defined(LF_GRAD_OF3_LOSS_HOST) && LF_GRAD_OF3_LOSS_HOST)
template <class R> inline double crossEntropy(const R* lg, int K, int bin, double scale, double* g) {
  return detail::crossEntropyImpl(lg, K, bin, scale, g);
}
#endif

// distogram: logits [n * n * K] (K 64), gradient * scale into g [n * n * K]
template <class R> OF3_LOSS_API double distogramLoss(const Layout& L, const std::vector<double>& xt, const std::vector<double>& gm,
                                                const R* logits, int K, double scale, double* g) {
  if (K <= 0 || L.n <= 0 || !logits) return 0;
  std::vector<int> ri; std::vector<char> ok; reps(L, gm, ri, ok, &xt);
  std::vector<int> okJ;
  okJ.reserve((size_t)L.n);
  for (int t = 0; t < L.n; ++t) if (ok[t]) okJ.push_back(t);
  const double cnt = (double)okJ.size() * (double)okJ.size();
  if (cnt == 0) return 0;
  const size_t nOk = okJ.size();
  std::vector<double> rxt0(nOk), rxt1(nOk), rxt2(nOk);
  for (size_t q = 0; q < nOk; ++q) {
    const size_t rjj = (size_t)ri[okJ[q]] * 3;
    rxt0[q] = xt[rjj]; rxt1[q] = xt[rjj + 1]; rxt2[q] = xt[rjj + 2];
  }
  const double sc = scale / den32(cnt);
  const double sum = rowsInParallel((size_t)L.n, [&](size_t i0, size_t i1) {
    double part = 0;
    for (int i = (int)i0; i < (int)i1; ++i) {
      if (!ok[i]) continue;
      const size_t rii = (size_t)ri[i] * 3;
      const double xi0 = xt[rii], xi1 = xt[rii + 1], xi2 = xt[rii + 2];
      const size_t rowBase = (size_t)i * (size_t)L.n;
      for (size_t q = 0; q < nOk; ++q) {
        const double e0 = xi0 - rxt0[q], e1 = xi1 - rxt1[q], e2 = xi2 - rxt2[q];
        const double d2 = e0 * e0 + e1 * e1 + e2 * e2;
        const int bin = nearestBin(std::sqrt(d2), 2, 22, K);
        if (bin < 0) continue;
        const size_t ij = rowBase + (size_t)okJ[q];
        part += detail::crossEntropyImpl(logits + ij * K, K, bin, sc, g ? g + ij * K : nullptr);
      }
    }
    return part;
  });
  return sum / den32(cnt);
}

// pLDDT: logits [atoms * K] (a slot's at its headRow, K 50)
template <class R> OF3_LOSS_API double plddtLoss(const Layout& L, const std::vector<double>& x, const std::vector<double>& xt,
                                            const std::vector<double>& gm, const R* logits, int K, double scale, double* g) {
  if (K <= 0 || L.n <= 0 || !logits) return 0;
  const size_t A = L.atoms();
  std::vector<size_t> live;
  for (size_t i = 0; i < A && i < L.exists.size() && i < gm.size(); ++i)
    if (L.exists[i] && gm[i] > 0 && finiteXYZ(xt, (int)i) && finiteXYZ(x, (int)i)) live.push_back(i);
  if (live.empty()) return 0;
  std::vector<std::pair<size_t, bool>> refs;    // the reference atoms m, and whether a nucleotide's
  bool anyNuc = false;
  bool gridSafe = true;
  for (int t = 0; t < L.n && t < (int)L.atomized.size() && t < (int)L.lddtRep.size(); ++t) {
    const int r = L.lddtRep[t];
    if (!L.atomized[t] && r >= 0 && (size_t)r < gm.size() && gm[r] > 0 && finiteXYZ(xt, r) && finiteXYZ(x, r)) {
      const bool nuc = L.nucleotide(t);
      if (nuc) anyNuc = true;
      refs.push_back({(size_t)r, nuc});
      if (!(std::fabs(xt[(size_t)r * 3]) < 1e13 && std::fabs(xt[(size_t)r * 3 + 1]) < 1e13 && std::fabs(xt[(size_t)r * 3 + 2]) < 1e13))
        gridSafe = false;
    }
  }
  if (refs.size() < 32 || live.size() < 32) gridSafe = false;
  for (size_t k = 0; k < live.size() && gridSafe; ++k) {
    const size_t l = live[k];
    if (!(std::fabs(xt[l * 3]) < 1e13 && std::fabs(xt[l * 3 + 1]) < 1e13 && std::fabs(xt[l * 3 + 2]) < 1e13))
      gridSafe = false;
  }

  const double denLive = den32((double)live.size());
  const double sc = scale / denLive;

  if (!gridSafe) {
    const double sum = rowsInParallel(live.size(), [&](size_t k0, size_t k1) {
      double part = 0;
      for (size_t k = k0; k < k1; ++k) {
        const size_t l = live[k];
        double acc = 0, cnt = 0;
        for (auto [mm, nuc] : refs) {
          if (mm == l) continue;
          const double dg = dist(xt, l, mm);
          if (!(dg < (nuc ? 30 : 15))) continue;
          const double d = std::fabs(dg - dist(x, l, mm));
          acc += 0.25 * ((d < 0.5) + (d < 1) + (d < 2) + (d < 4)); cnt += 1;
        }
        const double lddtVal = acc / den32(cnt);
        const int bin = nearestBin(lddtVal, 0, 1, K);
        if (bin < 0) continue;
        part += detail::crossEntropyImpl(logits + L.headRow(l) * K, K, bin, sc, g ? g + L.headRow(l) * K : nullptr);
      }
      return part;
    });
    return sum / denLive;
  }

  std::vector<size_t> protRefs, nucRefs;
  protRefs.reserve(refs.size());
  if (anyNuc) nucRefs.reserve(refs.size());
  for (const auto& [mm, nuc] : refs) {
    if (nuc) nucRefs.push_back(mm);
    else protRefs.push_back(mm);
  }
  detail::LddtSubGrid<true> g15, g30;
  g15.build(protRefs, x, xt, 16.0 / 241.0, 15.0);
  g30.build(nucRefs, x, xt, 8.0 / 241.0, 30.0);

  const int gridSimd = detail::hwSimdGridMode();
  const bool useFma = detail::distSq3UsesFma();
  const size_t* liveP = live.data();
  const double* xP = x.data();
  const double* xtP = xt.data();
  const double sum = rowsInParallel(live.size(), [&](size_t k0, size_t k1) {
    const size_t nChunk = k1 - k0;
    std::vector<uint64_t> q4Arr(nChunk, 0ull), cntArr(nChunk, 0ull);
    g15.queryRange<true>(k0, k1, liveP, xP, xtP, q4Arr.data(), cntArr.data(), gridSimd, useFma);
    g30.queryRange<true>(k0, k1, liveP, xP, xtP, q4Arr.data(), cntArr.data(), gridSimd, useFma);
    double part = 0;
    for (size_t i = 0; i < nChunk; ++i) {
      const size_t l = liveP[k0 + i];
      const double lddtVal = (0.25 * (double)q4Arr[i]) / den32((double)cntArr[i]);
      const int bin = nearestBin(lddtVal, 0, 1, K);
      if (bin < 0) continue;
      part += detail::crossEntropyImpl(logits + L.headRow(l) * K, K, bin, sc, g ? g + L.headRow(l) * K : nullptr);
    }
    return part;
  });
  return sum / denLive;
}

// PDE: logits [n * n * K]; the prediction's representatives under every existing atom
template <class R> OF3_LOSS_API double pdeLoss(const Layout& L, const std::vector<double>& x, const std::vector<double>& xt,
                                          const std::vector<double>& gm, const R* logits, int K, double scale, double* g) {
  if (K <= 0 || L.n <= 0 || !logits) return 0;
  std::vector<int> ri; std::vector<char> ok; reps(L, gm, ri, ok, &xt);
  std::vector<int> okJ;
  okJ.reserve((size_t)L.n);
  for (int t = 0; t < L.n; ++t) {
    ok[t] = ok[t] && finiteXYZ(x, ri[t]);
    if (ok[t]) okJ.push_back(t);
  }
  const double cnt = (double)okJ.size() * (double)okJ.size();
  if (cnt == 0) return 0;
  const size_t nOk = okJ.size();
  std::vector<double> rx0(nOk), rx1(nOk), rx2(nOk), rxt0(nOk), rxt1(nOk), rxt2(nOk);
  for (size_t q = 0; q < nOk; ++q) {
    const size_t rjj = (size_t)ri[okJ[q]] * 3;
    rx0[q] = x[rjj]; rx1[q] = x[rjj + 1]; rx2[q] = x[rjj + 2];
    rxt0[q] = xt[rjj]; rxt1[q] = xt[rjj + 1]; rxt2[q] = xt[rjj + 2];
  }
  const double sc = scale / den32(cnt);
  const double sum = rowsInParallel((size_t)L.n, [&](size_t i0, size_t i1) {
    double part = 0;
    for (int i = (int)i0; i < (int)i1; ++i) {
      if (!ok[i]) continue;
      const size_t rii = (size_t)ri[i] * 3;
      const double xi0 = x[rii], xi1 = x[rii + 1], xi2 = x[rii + 2];
      const double ti0 = xt[rii], ti1 = xt[rii + 1], ti2 = xt[rii + 2];
      const size_t rowBase = (size_t)i * (size_t)L.n;
      for (size_t q = 0; q < nOk; ++q) {
        const double px0 = xi0 - rx0[q], px1 = xi1 - rx1[q], px2 = xi2 - rx2[q];
        const double tx0 = ti0 - rxt0[q], tx1 = ti1 - rxt1[q], tx2 = ti2 - rxt2[q];
        const double pd2 = distSq3(px0, px1, px2);
        const double td2 = distSq3(tx0, tx1, tx2);
        const double dp = std::sqrt(EPS + pd2);
        const double dg = std::sqrt(EPS + td2);
        const int bin = nearestBin(std::fabs(dp - dg), 0, 32, K);
        if (bin < 0) continue;
        const size_t ij = rowBase + (size_t)okJ[q];
        part += detail::crossEntropyImpl(logits + ij * K, K, bin, sc, g ? g + ij * K : nullptr);
      }
    }
    return part;
  });
  return sum / den32(cnt);
}

// PAE: logits [n * n * K], i the frame token
template <class R> OF3_LOSS_API double paeLoss(const Layout& L, const std::vector<double>& x, const std::vector<double>& xt,
                                          const std::vector<double>& gm, const R* logits, int K, double scale, double* g) {
  if (K <= 0 || L.n <= 0 || !logits) return 0;
  const size_t A = L.atoms();
  std::vector<double> all(A, 0); for (size_t i = 0; i < A && i < L.exists.size(); ++i) all[i] = L.exists[i];
  std::vector<std::array<int, 3>> fp, fg; std::vector<char> vp, vg;
  frames(L, x, all, fp, vp); frames(L, xt, gm, fg, vg);
  std::vector<int> rp, rg; std::vector<char> op, og; reps(L, all, rp, op, &x); reps(L, gm, rg, og, &xt);
  int nValidI = 0;
  std::vector<int> okJ;
  okJ.reserve((size_t)L.n);
  for (int t = 0; t < L.n; ++t) {
    if (vp[t] && vg[t]) ++nValidI;
    if (op[t] && og[t]) okJ.push_back(t);
  }
  const double cnt = (double)nValidI * (double)okJ.size();
  if (cnt == 0) return 0;
  const size_t nOk = okJ.size();
  std::vector<double> rpx0(nOk), rpx1(nOk), rpx2(nOk), rgx0(nOk), rgx1(nOk), rgx2(nOk);
  for (size_t q = 0; q < nOk; ++q) {
    const size_t pp = (size_t)rp[(size_t)okJ[q]] * 3, gg = (size_t)rg[(size_t)okJ[q]] * 3;
    rpx0[q] = x[pp]; rpx1[q] = x[pp + 1]; rpx2[q] = x[pp + 2];
    rgx0[q] = xt[gg]; rgx1[q] = xt[gg + 1]; rgx2[q] = xt[gg + 2];
  }
  const double sc = scale / (cnt + EPS);
  const double sum = rowsInParallel((size_t)L.n, [&](size_t i0, size_t i1) {
    double part = 0;
    for (int i = (int)i0; i < (int)i1; ++i) {
      if (!vp[i] || !vg[i]) continue;
      // Hoist frame i's orthonormal bases once per row instead of recomputing 4 sqrts + 12 divs per target j.
      const auto bp = detail::FrameBasis::make(x, fp[(size_t)i]);
      const auto bg = detail::FrameBasis::make(xt, fg[(size_t)i]);
      const size_t rowBase = (size_t)i * (size_t)L.n;
      for (size_t q = 0; q < nOk; ++q) {
        const double p[3] = {rpx0[q], rpx1[q], rpx2[q]};
        const double tpt[3] = {rgx0[q], rgx1[q], rgx2[q]};
        double a[3], b[3];
        bp.apply(p, a);
        bg.apply(tpt, b);
        const double e = std::sqrt(EPS + (a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) + (a[2] - b[2]) * (a[2] - b[2]));
        const int bin = nearestBin(e, 0, 32, K);
        if (bin < 0) continue;
        const size_t ij = rowBase + (size_t)okJ[q];
        part += detail::crossEntropyImpl(logits + ij * K, K, bin, sc, g ? g + ij * K : nullptr);
      }
    }
    return part;
  });
  return sum / (cnt + EPS);
}

// experimentally resolved: logits [atoms * 2]
template <class R> OF3_LOSS_API double resolvedLoss(const Layout& L, const std::vector<double>& gm, const R* logits, double scale,
                                                     double* g) {
  if (!logits) return 0;
  const size_t A = std::min(L.atoms(), std::min(L.exists.size(), gm.size()));
  double sum = 0, cnt = 0;
  for (size_t i = 0; i < A; ++i) cnt += L.exists[i] != 0;
  for (size_t i = 0; i < A; ++i)
    if (L.exists[i]) sum += detail::crossEntropyImpl(logits + L.headRow(i) * 2, 2, gm[i] > 0, scale / den32(cnt), g ? g + L.headRow(i) * 2 : nullptr);
  return sum / den32(cnt);
}

#undef OF3_LOSS_API
#endif

}  // namespace of3

#ifdef __CUDACC__
// ---- smooth LDDT on the device (diffusionLoss's quadratic part: at a 384-token crop ~3,000 atoms, 9 M pairs a
// sample, 48 samples a step). The same arithmetic in float64; held to the host's by test-of3loss.
namespace of3dev {
// pass 1: num = sum c e, den = sum c over pairs l != m, both resolved (`live`), the cutoff by l's type. With `tok` (each
// live atom's token: RF3's rule, af3_losses.py smoothed_lddt_loss) a token's own pairs are out, the cutoff is the
// LOWER token's type - its pairs unordered, the lower index's, which with a token's own pairs out is the lower token -
// and the difference is |d - d^ + 1e-6|; counted both ways, the ratio is the unordered one
__device__ __forceinline__ bool lddtPair(const int* tok, const char* nuc, int a, int b, double dg, double& shift) {
  if (!tok) { shift = 0; return dg < (nuc[a] ? 30.0 : 15.0); }
  shift = 1e-6;
  if (tok[a] == tok[b]) return false;
  return dg < (nuc[tok[a] < tok[b] ? a : b] ? 30.0 : 15.0);
}
__global__ void smoothLddtK(const double* __restrict__ x, const double* __restrict__ xt, const int* __restrict__ live,
                            const char* __restrict__ nuc, int L, double* __restrict__ sums, const int* __restrict__ tok = nullptr) {
  double num = 0, den = 0;
  for (size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x; t < (size_t)L * L; t += (size_t)gridDim.x * blockDim.x) {
    const int a = (int)(t / L), b = (int)(t % L);
    if (a == b) continue;
    const int l = live[a], m = live[b];
    double g2 = of3::EPS, p2 = of3::EPS;
    for (int q = 0; q < 3; ++q) { const double e = xt[l * 3 + q] - xt[m * 3 + q], f = x[l * 3 + q] - x[m * 3 + q]; g2 += e * e; p2 += f * f; }
    const double dg = sqrt(g2);
    double sh;
    if (!lddtPair(tok, nuc, a, b, dg, sh)) continue;
    const double del = fabs(sqrt(p2) - dg + sh);
    double e = 0;
    for (double c : {0.5, 1.0, 2.0, 4.0}) e += 0.25 / (1 + exp(-(c - del)));
    num += e; den += 1;
  }
  for (int o = 16; o; o >>= 1) { num += __shfl_xor_sync(~0u, num, o); den += __shfl_xor_sync(~0u, den, o); }
  if ((threadIdx.x & 31) == 0) { atomicAdd(sums, num); atomicAdd(sums + 1, den); }
}
// pass 2: dx_l += -scale * de/dd (x_l - x_m) / d / den over m: a block a row l, its threads over m, reduced in the
// block (no atomics: l's own sum). A pair beyond both cutoffs is no term and skipped before its exponentials.
__global__ void smoothLddtGradK(const double* __restrict__ x, const double* __restrict__ xt, const int* __restrict__ live,
                                const char* __restrict__ nuc, int L, const double* __restrict__ sums, double scale,
                                double* __restrict__ dx, const int* __restrict__ tok = nullptr) {
  const int a = blockIdx.x;
  const int l = live[a];
  const double cut = nuc[a] ? 30.0 : 15.0;
  double xl[3], tl[3];
  for (int q = 0; q < 3; ++q) { xl[q] = x[l * 3 + q]; tl[q] = xt[l * 3 + q]; }
  double g[3] = {0, 0, 0};
  for (int b = threadIdx.x; b < L; b += blockDim.x) {
    if (a == b) continue;
    const int m = live[b];
    // (l, m) and (m, l) are both terms, each with its own cutoff by its first atom's type
    double dvec[3], g2 = of3::EPS;
    for (int q = 0; q < 3; ++q) { const double e = tl[q] - xt[m * 3 + q]; g2 += e * e; }
    const double dg = sqrt(g2);
    double sh = 0;
    const int terms = tok ? 2 * lddtPair(tok, nuc, a, b, dg, sh) : (dg < cut) + (dg < (nuc[b] ? 30.0 : 15.0));
    if (!terms) continue;
    double p2 = of3::EPS;
    for (int q = 0; q < 3; ++q) { dvec[q] = xl[q] - x[m * 3 + q]; p2 += dvec[q] * dvec[q]; }
    const double dp = sqrt(p2), del = fabs(dp - dg + sh);
    double de = 0;
    for (double c : {0.5, 1.0, 2.0, 4.0}) { const double s = 1 / (1 + exp(-(c - del))); de -= 0.25 * s * (1 - s); }
    const double k = de * (dp - dg + sh > 0 ? 1 : -1) / dp;
    for (int q = 0; q < 3; ++q) g[q] -= terms * k * dvec[q];
  }
  __shared__ double part[3][32];
  for (int q = 0; q < 3; ++q) {
    for (int o = 16; o; o >>= 1) g[q] += __shfl_xor_sync(~0u, g[q], o);
    if ((threadIdx.x & 31) == 0) part[q][threadIdx.x >> 5] = g[q];
  }
  __syncthreads();
  if (threadIdx.x < 3) {
    double t = 0;
    for (int w = 0; w < (int)(blockDim.x >> 5); ++w) t += part[threadIdx.x][w];
    dx[l * 3 + threadIdx.x] += scale / (sums[1] + of3::EPS) * t;
  }
}
// ---- the batched form (train-of3's): every sample of a diffusion chunk in one launch, each read where the denoiser
// left it (float), the pair terms in float and their sums in double - at 48 samples a 512-token step, the float64
// kernels a sample at a time were ~58 ms of the RTX PRO 6000's step (its float64 is a sliver of its float32), and 48
// round trips through the host. xs [S] device pointers; sums [S][2]; dx [S][A 3] (unscaled: 1/den folded in)
template <class T>
__global__ void smoothLddtBatchK(const T* const* __restrict__ xs, const float* __restrict__ xt, const int* __restrict__ live,
                                 const char* __restrict__ nuc, int L, double* __restrict__ sums, const int* __restrict__ tok) {
  const int k = blockIdx.y;
  const T* x = xs[k];
  float num = 0, den = 0;
  for (size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x; t < (size_t)L * L; t += (size_t)gridDim.x * blockDim.x) {
    const int a = (int)(t / L), b = (int)(t % L);
    if (a == b) continue;
    const int l = live[a], m = live[b];
    float g2 = (float)of3::EPS, p2 = (float)of3::EPS;
    for (int q = 0; q < 3; ++q) { const float e = xt[l * 3 + q] - xt[m * 3 + q], f = (float)x[l * 3 + q] - (float)x[m * 3 + q]; g2 += e * e; p2 += f * f; }
    const float dg = sqrtf(g2);
    double sh;
    if (!lddtPair(tok, nuc, a, b, dg, sh)) continue;
    const float del = fabsf(sqrtf(p2) - dg + (float)sh);
    float e = 0;
    for (float c : {0.5f, 1.f, 2.f, 4.f}) e += 0.25f / (1 + __expf(-(c - del)));
    num += e; den += 1;
  }
  double dn = num, dd = den;
  for (int o = 16; o; o >>= 1) { dn += __shfl_xor_sync(~0u, dn, o); dd += __shfl_xor_sync(~0u, dd, o); }
  if ((threadIdx.x & 31) == 0) { atomicAdd(sums + 2 * k, dn); atomicAdd(sums + 2 * k + 1, dd); }
}
template <class T>
__global__ void smoothLddtGradBatchK(const T* const* __restrict__ xs, const float* __restrict__ xt, const int* __restrict__ live,
                                     const char* __restrict__ nuc, int L, size_t A, const double* __restrict__ sums,
                                     float* __restrict__ dxs, const int* __restrict__ tok) {
  const int a = blockIdx.x, k = blockIdx.y;
  const T* x = xs[k];
  const int l = live[a];
  const float cut = nuc[a] ? 30.f : 15.f;
  float xl[3], tl[3];
  for (int q = 0; q < 3; ++q) { xl[q] = (float)x[l * 3 + q]; tl[q] = xt[l * 3 + q]; }
  float g[3] = {0, 0, 0};
  for (int b = threadIdx.x; b < L; b += blockDim.x) {
    if (a == b) continue;
    const int m = live[b];
    float dvec[3], g2 = (float)of3::EPS;
    for (int q = 0; q < 3; ++q) { const float e = tl[q] - xt[m * 3 + q]; g2 += e * e; }
    const float dg = sqrtf(g2);
    double sh = 0;
    const int terms = tok ? 2 * lddtPair(tok, nuc, a, b, dg, sh) : (dg < cut) + (dg < (nuc[b] ? 30.f : 15.f));
    if (!terms) continue;
    float p2 = (float)of3::EPS;
    for (int q = 0; q < 3; ++q) { dvec[q] = xl[q] - (float)x[m * 3 + q]; p2 += dvec[q] * dvec[q]; }
    const float dp = sqrtf(p2), del = fabsf(dp - dg + (float)sh);
    float de = 0;
    for (float c : {0.5f, 1.f, 2.f, 4.f}) { const float sg = 1 / (1 + __expf(-(c - del))); de -= 0.25f * sg * (1 - sg); }
    const float kk = de * (dp - dg + (float)sh > 0 ? 1 : -1) / dp;
    for (int q = 0; q < 3; ++q) g[q] -= terms * kk * dvec[q];
  }
  __shared__ float part[3][32];
  for (int q = 0; q < 3; ++q) {
    for (int o = 16; o; o >>= 1) g[q] += __shfl_xor_sync(~0u, g[q], o);
    if ((threadIdx.x & 31) == 0) part[q][threadIdx.x >> 5] = g[q];
  }
  __syncthreads();
  if (threadIdx.x < 3) {
    float t = 0;
    for (int w = 0; w < (int)(blockDim.x >> 5); ++w) t += part[threadIdx.x][w];
    dxs[(size_t)k * A * 3 + l * 3 + threadIdx.x] = (float)(t / (sums[2 * k + 1] + of3::EPS));
  }
}
static inline void ck(cudaError_t e, const char* file, int line) {
  if (e != cudaSuccess) { fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e), file, line); std::exit(1); }
}
#define OF3_CK(x) of3dev::ck((x), __FILE__, __LINE__)
struct SmoothLddt {
  int L = 0; int* live = nullptr; char* nuc = nullptr; double *x = nullptr, *xt = nullptr, *dx = nullptr, *sums = nullptr; size_t A = 0;
  int* tok = nullptr;   // (RF3's pair rule: each live atom's token; null for AF3's)
  // the batched form's: the truth in float, the chunk's pointers, sums and gradients (device), and their host copies
  float* xtf = nullptr; const void** xsD = nullptr; double* sumsB = nullptr; float* dxB = nullptr; int capS = 0;
  std::vector<double> sumsH; std::vector<float> dxH;
  // once an example: its resolved atoms and their types, and the truth
  void init(const of3::Layout& Lay, const std::vector<double>& xtH, const std::vector<double>& gm, bool rf3 = false) {
    release();
    A = Lay.atoms();
    std::vector<int> lv, tk; std::vector<char> nc;
    for (size_t i = 0; i < A; ++i) if (Lay.exists[i] && gm[i] > 0) { lv.push_back((int)i); nc.push_back(Lay.nucleotide((int)(i / Lay.dense))); tk.push_back((int)(i / Lay.dense)); }
    L = (int)lv.size();
    if (rf3) { OF3_CK(cudaMalloc(&tok, std::max(1, L) * sizeof(int))); if (L) OF3_CK(cudaMemcpy(tok, tk.data(), L * sizeof(int), cudaMemcpyHostToDevice)); }
    OF3_CK(cudaMalloc(&live, std::max(1, L) * sizeof(int))); OF3_CK(cudaMalloc(&nuc, std::max(1, L)));
    OF3_CK(cudaMalloc(&x, A * 3 * 8)); OF3_CK(cudaMalloc(&xt, A * 3 * 8)); OF3_CK(cudaMalloc(&dx, A * 3 * 8)); OF3_CK(cudaMalloc(&sums, 16));
    if (L) { OF3_CK(cudaMemcpy(live, lv.data(), L * sizeof(int), cudaMemcpyHostToDevice)); OF3_CK(cudaMemcpy(nuc, nc.data(), L, cudaMemcpyHostToDevice)); }
    OF3_CK(cudaMemcpy(xt, xtH.data(), A * 3 * 8, cudaMemcpyHostToDevice));
    std::vector<float> xtF(xtH.begin(), xtH.end());
    OF3_CK(cudaMalloc(&xtf, A * 3 * 4)); OF3_CK(cudaMemcpy(xtf, xtF.data(), A * 3 * 4, cudaMemcpyHostToDevice));
  }
  // every sample of a chunk at once (xs: S device arrays of float positions [A][3]), the results copied back on s -
  // read by value(k) and addGrad(k, ...) once s is synchronised
  template <class T>
  void runBatch(const std::vector<const T*>& xs, bool grad, cudaStream_t s) {
    const int S = (int)xs.size();
    if (S <= 0) { sumsH.clear(); dxH.clear(); return; }
    if (S > capS) {
      for (void* p : {(void*)xsD, (void*)sumsB, (void*)dxB}) if (p) OF3_CK(cudaFree(p));
      OF3_CK(cudaMalloc(&xsD, S * sizeof(void*))); OF3_CK(cudaMalloc(&sumsB, S * 16)); OF3_CK(cudaMalloc(&dxB, (size_t)S * A * 3 * 4));
      capS = S;
    }
    OF3_CK(cudaMemcpyAsync(xsD, xs.data(), S * sizeof(void*), cudaMemcpyHostToDevice, s));
    const T* const* xp = reinterpret_cast<const T* const*>(xsD);
    OF3_CK(cudaMemsetAsync(sumsB, 0, S * 16, s));
    // (blocks a sample fixed, whatever S: a sample's float sums in the same order batched or alone - --check-batch)
    const unsigned bx = (unsigned)std::max<size_t>(1, std::min<size_t>(((size_t)L * L + 255) / 256, 1024));
    if (L) {
      smoothLddtBatchK<T><<<dim3(bx, S), 256, 0, s>>>(xp, xtf, live, nuc, L, sumsB, tok);
      OF3_CK(cudaGetLastError());
    }
    sumsH.resize(2 * S);
    OF3_CK(cudaMemcpyAsync(sumsH.data(), sumsB, S * 16, cudaMemcpyDeviceToHost, s));
    if (grad) {
      OF3_CK(cudaMemsetAsync(dxB, 0, (size_t)S * A * 3 * 4, s));
      if (L) {
        smoothLddtGradBatchK<T><<<dim3(L, S), 256, 0, s>>>(xp, xtf, live, nuc, L, A, sumsB, dxB, tok);
        OF3_CK(cudaGetLastError());
      }
      dxH.resize((size_t)S * A * 3);
      OF3_CK(cudaMemcpyAsync(dxH.data(), dxB, (size_t)S * A * 3 * 4, cudaMemcpyDeviceToHost, s));
    }
  }
  double value(int k) const { return 1 - sumsH[2 * k] / (sumsH[2 * k + 1] + of3::EPS); }
  void addGrad(int k, double scale, std::vector<double>& g) const {
    const float* d = dxH.data() + (size_t)k * A * 3;
    for (size_t i = 0; i < A * 3; ++i) g[i] += scale * d[i];
  }
  // 1 - lddt, and scale * d(1 - lddt)/dx added into dxH
  double run(const std::vector<double>& xH, double scale, std::vector<double>* dxH, cudaStream_t s) {
    OF3_CK(cudaMemcpyAsync(x, xH.data(), A * 3 * 8, cudaMemcpyHostToDevice, s));
    OF3_CK(cudaMemsetAsync(sums, 0, 16, s));
    if (L) {
      smoothLddtK<<<std::min<size_t>(((size_t)L * L + 255) / 256, 4096), 256, 0, s>>>(x, xt, live, nuc, L, sums, tok);
      OF3_CK(cudaGetLastError());
    }
    if (dxH) {
      OF3_CK(cudaMemsetAsync(dx, 0, A * 3 * 8, s));
      if (L) {
        smoothLddtGradK<<<L, 256, 0, s>>>(x, xt, live, nuc, L, sums, scale, dx, tok);
        OF3_CK(cudaGetLastError());
      }
      std::vector<double> h(A * 3);
      OF3_CK(cudaMemcpyAsync(h.data(), dx, A * 3 * 8, cudaMemcpyDeviceToHost, s));
      double sh[2]; OF3_CK(cudaMemcpyAsync(sh, sums, 16, cudaMemcpyDeviceToHost, s)); OF3_CK(cudaStreamSynchronize(s));
      for (size_t i = 0; i < A * 3; ++i) (*dxH)[i] += h[i];
      return 1 - sh[0] / (sh[1] + of3::EPS);
    }
    double sh[2]; OF3_CK(cudaMemcpyAsync(sh, sums, 16, cudaMemcpyDeviceToHost, s)); OF3_CK(cudaStreamSynchronize(s));
    return 1 - sh[0] / (sh[1] + of3::EPS);
  }
  void release() {
    for (void* p : {(void*)live, (void*)nuc, (void*)x, (void*)xt, (void*)dx, (void*)sums, (void*)xtf, (void*)xsD, (void*)sumsB, (void*)dxB, (void*)tok}) if (p) cudaFree(p);
    tok = nullptr; live = nullptr; nuc = nullptr; x = xt = dx = sums = nullptr; xtf = nullptr; xsD = nullptr; sumsB = nullptr; dxB = nullptr; capS = 0;
  }
};
#undef OF3_CK
}  // namespace of3dev
#endif

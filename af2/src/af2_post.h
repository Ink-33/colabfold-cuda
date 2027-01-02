// Fast, bit-exact AlphaFold2 host post-processing & per-recycle caPairChange metric
// (shared by af2.cu and standalone CPU parity/benchmark tests).
#pragma once

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#include "../../af3/src/matrixjson.cuh"
#include "../../cpp/featurise/ptm.h"
#include "../../cpp/structure.h"

#ifndef LF_AF2_FAST_POST
#define LF_AF2_FAST_POST 1
#endif

#if defined(__x86_64__) && !defined(__CUDA_ARCH__)
#if defined(__CUDACC__) && defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 13 && !defined(_AMXTILEINTRIN_H_INCLUDED)
#define _AMXTILEINTRIN_H_INCLUDED 1  // (nvcc 12.4 does not know GCC 13's AMX builtins; nothing here uses AMX)
#endif
#include <immintrin.h>
#define LF_AF2_POST_X86 1
#else
#define LF_AF2_POST_X86 0
#endif

#if defined(__GNUC__) && !defined(__clang__) && !defined(__CUDA_ARCH__)
#define LF_AF2_POST_O3 __attribute__((optimize("O3")))
#define LF_AF2_POST_O3_NOFMA __attribute__((optimize("O3", "fp-contract=off")))
#else
#define LF_AF2_POST_O3
#define LF_AF2_POST_O3_NOFMA
#endif

namespace af2_post {

inline char defaultPdbChain(int k) noexcept {
  static constexpr char kChains[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789";
  const int m = k % 62;
  return kChains[m < 0 ? m + 62 : m];
}

namespace detail {

inline int simdLevel() noexcept {
#if LF_AF2_POST_X86 && (defined(__GNUC__) || defined(__clang__))
  static const int lvl = []() noexcept -> int {
    if (__builtin_cpu_supports("avx512f")) return 2;
    if (__builtin_cpu_supports("avx2")) return 1;
    return 0;
  }();
  return lvl;
#else
  return 0;
#endif
}

// Evaluate final sqrt(sum / weights + 1e-8) at runtime (prevents compile-time constant folding of
// 0.0 / 0.0 to +qNaN when L == 0 or weights == 0, matching hardware vdivsd's -qNaN bit-for-bit).
#if defined(__GNUC__) && !defined(__clang__) && !defined(__CUDA_ARCH__)
__attribute__((noinline, optimize("O3", "fp-contract=off")))
#elif defined(__clang__) && !defined(__CUDA_ARCH__)
__attribute__((noinline))
#endif
inline double finishCaRms(double sum, double weights) noexcept {
#if defined(__clang__) && !defined(__CUDA_ARCH__)
#pragma clang fp contract(off)
#endif
  return std::sqrt(sum / weights + 1e-8);
}

struct PackedCaSoa {
  const float* ax = nullptr;
  const float* ay = nullptr;
  const float* az = nullptr;
  const float* bx = nullptr;
  const float* by = nullptr;
  const float* bz = nullptr;
  bool allOnes = false;
  bool allMaskFinite = false;
  bool anyMaskNonZero = false;
};

// Pre-packs C-alpha coordinates ((i * 37 + 1) * 3 + {0,1,2}) from stride-111 pos37 arrays into
// 64-byte-aligned contiguous SoA buffers in thread-local scratch (zero heap allocations after first pass).
LF_AF2_POST_O3 inline PackedCaSoa packCaSoa(const float* a, const float* b, const float* mask, int L) {
  PackedCaSoa out;
  if (L <= 0) {
    out.allMaskFinite = true;
    return out;
  }
  static thread_local std::vector<float> scratch;
  const size_t stride = ((size_t)L + 15u) & ~15u;  // multiple of 16 floats (64 bytes)
  const size_t needed = 6u * stride + 16u;
  if (scratch.size() < needed) scratch.resize(needed);

  const uintptr_t raw = reinterpret_cast<uintptr_t>(scratch.data());
  const uintptr_t aligned = (raw + 63u) & ~(uintptr_t)63u;
  float* base = reinterpret_cast<float*>(aligned);
  float* ax = base;
  float* ay = base + stride;
  float* az = base + 2u * stride;
  float* bx = base + 3u * stride;
  float* by = base + 4u * stride;
  float* bz = base + 5u * stride;

  bool allOnes = ((size_t)L <= 67108864u);  // L^2 <= 2^52 < 2^53 (exact integer in binary64)
  bool allFinite = true;
  bool anyNonZero = false;
  for (int k = 0; k < L; ++k) {
    const size_t idx = ((size_t)k * 37u + 1u) * 3u;
    ax[k] = a[idx];
    ay[k] = a[idx + 1u];
    az[k] = a[idx + 2u];
    bx[k] = b[idx];
    by[k] = b[idx + 1u];
    bz[k] = b[idx + 2u];
    uint32_t mb = 0;
    std::memcpy(&mb, &mask[k], sizeof(mb));
    allOnes = allOnes && (mb == 0x3f800000u);
    allFinite = allFinite && ((mb & 0x7f800000u) != 0x7f800000u);
    anyNonZero = anyNonZero || ((mb & 0x7fffffffu) != 0u);
  }
  out.ax = ax;
  out.ay = ay;
  out.az = az;
  out.bx = bx;
  out.by = by;
  out.bz = bz;
  out.allOnes = allOnes;
  out.allMaskFinite = allFinite;
  out.anyMaskNonZero = anyNonZero;
  return out;
}

inline char* writeUIntRev(char* p, uint64_t v) noexcept {
  do {
    *--p = (char)('0' + (v % 10ULL));
    v /= 10ULL;
  } while (v != 0ULL);
  return p;
}

inline char* writeIntToBuf(char* out, int v) noexcept {
  char buf[16];
  char* end = buf + sizeof(buf);
  char* p;
  if (v < 0) {
    p = writeUIntRev(end, (uint64_t)(-(int64_t)v));
    *--p = '-';
  } else {
    p = writeUIntRev(end, (uint64_t)v);
  }
  const size_t len = (size_t)(end - p);
  std::memcpy(out, p, len);
  return out + len;
}

// Pre-shifted 8-byte lookup table for [0.00, 99.99] -> "d.dd, " (6 bytes) or "dd.dd, " (7 bytes),
// allowing a single 8-byte store per matrix element with zero variable source-offset arithmetic.
struct FastFields2 {
  alignas(64) uint64_t word[10000]{};
  FastFields2() noexcept {
    for (unsigned i = 0; i < 10000u; ++i) {
      char tmp[8] = {};
      if (i < 1000u) {
        tmp[0] = (char)('0' + (i / 100u));
        tmp[1] = '.';
        tmp[2] = (char)('0' + ((i / 10u) % 10u));
        tmp[3] = (char)('0' + (i % 10u));
        tmp[4] = ',';
        tmp[5] = ' ';
      } else {
        tmp[0] = (char)('0' + (i / 1000u));
        tmp[1] = (char)('0' + ((i / 100u) % 10u));
        tmp[2] = '.';
        tmp[3] = (char)('0' + ((i / 10u) % 10u));
        tmp[4] = (char)('0' + (i % 10u));
        tmp[5] = ',';
        tmp[6] = ' ';
      }
      std::memcpy(&word[i], tmp, 8);
    }
  }
};

inline const FastFields2& fastFields2() noexcept {
  static const FastFields2 tbl;
  return tbl;
}

// Uninitialized resizable char buffer (avoids std::string::resize zero-fill on 30-80 MB JSON matrices).
struct CharBuf {
  std::unique_ptr<char[]> data;
  size_t size = 0;
  size_t cap = 0;

  void reserveUninit(size_t need) {
    if (need <= cap) return;
    const size_t nextCap = std::max(need, cap + (cap >> 1) + 256u);
    std::unique_ptr<char[]> next(new char[nextCap]);
    if (size > 0) std::memcpy(next.get(), data.get(), size);
    data = std::move(next);
    cap = nextCap;
  }

  char* ensureExtra(char* cur, size_t extra) {
    const size_t used = (size_t)(cur - data.get());
    if (used + extra <= cap) return cur;
    // During rendering cur owns the live length. Preserve the prefix when growing.
    size = used;
    reserveUninit(used + extra);
    return data.get() + used;
  }
};

#if LF_AF2_POST_X86 && (defined(__GNUC__) || defined(__clang__))
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC target("avx512f")
#pragma GCC optimize("O3")
#endif
__attribute__((target("avx512f"), noinline))
inline void renderMatrixRowsAvx512(CharBuf& dst, const float* values, int n, int i0, int i1,
                                   bool openBracket, bool closeBracket) {
  const FastFields2& ff = fastFields2();
  const matrixjson::Fields& mf = matrixjson::fieldsTable();
  const size_t initCap = (size_t)(i1 - i0) * ((size_t)n * 7u + 8u) + 128u;
  dst.reserveUninit(initCap);
  char* out = dst.data.get();

  const __m256i vNeg1 = _mm256_set1_epi32(-1);
  const __m256i vLim = _mm256_set1_epi32(0x42c7fae1);  // 99.99f in IEEE-754 binary32
  const __m512d v100 = _mm512_set1_pd(100.0);

  if (openBracket) *out++ = '[';
  for (int i = i0; i < i1; ++i) {
    out = dst.ensureExtra(out, (size_t)n * 7u + 128u);
    if (i == 0) {
      *out++ = '[';
    } else {
      std::memcpy(out, ",\n  [", 5);
      out += 5;
    }
    const float* row = values + (size_t)i * (size_t)n;
    int k = 0;
    for (; k + 8 <= n; k += 8) {
      const __m256i vs = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(row + k));
      const __m256i ok = _mm256_and_si256(_mm256_cmpgt_epi32(vs, vNeg1), _mm256_cmpgt_epi32(vLim, vs));
      if (__builtin_expect(_mm256_movemask_ps(_mm256_castsi256_ps(ok)) == 0xFF, 1)) {
        const __m512d xd = _mm512_mul_pd(_mm512_cvtps_pd(_mm256_castsi256_ps(vs)), v100);
        const __m256i qi = _mm512_cvtpd_epi32(_mm512_roundscale_pd(xd, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        alignas(32) uint32_t qb[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(qb), qi);
        for (int m = 0; m < 8; ++m) {
          const uint32_t q = qb[m];
          std::memcpy(out, &ff.word[q], 8);
          out += 7u - (uint32_t)(q < 1000u);
        }
      } else {
        out = dst.ensureExtra(out, (size_t)(n - k) * 7u + 512u);
        for (int m = 0; m < 8; ++m) out = matrixjson::appendField(out, row[k + m], mf);
      }
    }
    if (k < n) {
      out = dst.ensureExtra(out, (size_t)(n - k) * 64u + 64u);
      for (; k < n; ++k) out = matrixjson::appendField(out, row[k], mf);
    }
    if (n > 0) out -= 2;
    *out++ = ']';
  }
  if (closeBracket) *out++ = ']';
  dst.size = (size_t)(out - dst.data.get());
}
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC target("avx2")
#pragma GCC optimize("O3")
#endif
__attribute__((target("avx2"), noinline))
inline void renderMatrixRowsAvx2(CharBuf& dst, const float* values, int n, int i0, int i1,
                                 bool openBracket, bool closeBracket) {
  const FastFields2& ff = fastFields2();
  const matrixjson::Fields& mf = matrixjson::fieldsTable();
  const size_t initCap = (size_t)(i1 - i0) * ((size_t)n * 7u + 8u) + 128u;
  dst.reserveUninit(initCap);
  char* out = dst.data.get();

  const __m128i vNeg1 = _mm_set1_epi32(-1);
  const __m128i vLim = _mm_set1_epi32(0x42c7fae1);
  const __m256d v100 = _mm256_set1_pd(100.0);

  if (openBracket) *out++ = '[';
  for (int i = i0; i < i1; ++i) {
    out = dst.ensureExtra(out, (size_t)n * 7u + 128u);
    if (i == 0) {
      *out++ = '[';
    } else {
      std::memcpy(out, ",\n  [", 5);
      out += 5;
    }
    const float* row = values + (size_t)i * (size_t)n;
    int k = 0;
    for (; k + 4 <= n; k += 4) {
      const __m128i vs = _mm_loadu_si128(reinterpret_cast<const __m128i*>(row + k));
      const __m128i ok = _mm_and_si128(_mm_cmpgt_epi32(vs, vNeg1), _mm_cmpgt_epi32(vLim, vs));
      if (__builtin_expect(_mm_movemask_ps(_mm_castsi128_ps(ok)) == 0xF, 1)) {
        const __m256d xd = _mm256_mul_pd(_mm256_cvtps_pd(_mm_castsi128_ps(vs)), v100);
        const __m128i qi = _mm256_cvtpd_epi32(_mm256_round_pd(xd, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        alignas(16) uint32_t qb[4];
        _mm_store_si128(reinterpret_cast<__m128i*>(qb), qi);
        for (int m = 0; m < 4; ++m) {
          const uint32_t q = qb[m];
          std::memcpy(out, &ff.word[q], 8);
          out += 7u - (uint32_t)(q < 1000u);
        }
      } else {
        out = dst.ensureExtra(out, (size_t)(n - k) * 7u + 256u);
        for (int m = 0; m < 4; ++m) out = matrixjson::appendField(out, row[k + m], mf);
      }
    }
    if (k < n) {
      out = dst.ensureExtra(out, (size_t)(n - k) * 64u + 64u);
      for (; k < n; ++k) out = matrixjson::appendField(out, row[k], mf);
    }
    if (n > 0) out -= 2;
    *out++ = ']';
  }
  if (closeBracket) *out++ = ']';
  dst.size = (size_t)(out - dst.data.get());
}
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif
#endif  // LF_AF2_POST_X86

LF_AF2_POST_O3 inline void renderMatrixRowsScalar(CharBuf& dst, const float* values, int n, int i0, int i1,
                                                  bool openBracket, bool closeBracket) {
  const FastFields2& ff = fastFields2();
  const matrixjson::Fields& mf = matrixjson::fieldsTable();
  const size_t initCap = (size_t)(i1 - i0) * ((size_t)n * 7u + 8u) + 128u;
  dst.reserveUninit(initCap);
  char* out = dst.data.get();

  if (openBracket) *out++ = '[';
  for (int i = i0; i < i1; ++i) {
    out = dst.ensureExtra(out, (size_t)n * 7u + 128u);
    if (i == 0) {
      *out++ = '[';
    } else {
      std::memcpy(out, ",\n  [", 5);
      out += 5;
    }
    const float* row = values + (size_t)i * (size_t)n;
    for (int k = 0; k < n; ++k) {
      const float v = row[k];
      uint32_t bits = 0;
      std::memcpy(&bits, &v, 4);
      if (__builtin_expect(bits < 0x42c7fae1u, 1)) {
        const double x = (double)v * 100.0;
        uint32_t q = (uint32_t)(x + 0.5);
        q -= (uint32_t)(q - x == 0.5) & (q & 1u);
        std::memcpy(out, &ff.word[q], 8);
        out += 7u - (uint32_t)(q < 1000u);
      } else {
        out = dst.ensureExtra(out, (size_t)(n - k) * 7u + 128u);
        out = matrixjson::appendField(out, v, mf);
      }
    }
    if (n > 0) out -= 2;
    *out++ = ']';
  }
  if (closeBracket) *out++ = ']';
  dst.size = (size_t)(out - dst.data.get());
}

inline std::vector<CharBuf> renderMatrixParts(const float* values, int L) {
  if (L <= 0) {
    std::vector<CharBuf> single(1);
    single[0].reserveUninit(8);
    single[0].data[0] = '[';
    single[0].data[1] = ']';
    single[0].size = 2;
    return single;
  }
  const int maxThreads = L >= 128 ? (int)std::min<unsigned>(8u, std::max<unsigned>(1u, std::thread::hardware_concurrency())) : 1;
  const int parts = std::max(1, std::min(maxThreads, L));
  const int lvl = simdLevel();
  std::vector<CharBuf> pieces((size_t)parts);
  matrixjson::forRanges(L, parts, [&](int k, int i0, int i1) {
    const bool openB = (k == 0);
    const bool closeB = (k == parts - 1);
#if LF_AF2_POST_X86 && (defined(__GNUC__) || defined(__clang__))
    if (lvl == 2) {
      renderMatrixRowsAvx512(pieces[(size_t)k], values, L, i0, i1, openB, closeB);
      return;
    }
    if (lvl == 1) {
      renderMatrixRowsAvx2(pieces[(size_t)k], values, L, i0, i1, openB, closeB);
      return;
    }
#else
    (void)lvl;
#endif
    renderMatrixRowsScalar(pieces[(size_t)k], values, L, i0, i1, openB, closeB);
  });
  return pieces;
}

// Contiguous chain-span checker: returns true iff every 0 <= i < L has 0 <= of[i] < nc
// and each chain c occupies at most one contiguous residue span [beg[c], end[c]).
inline bool checkContiguousChainSpans(const ptm::Layout& chainLayout, int L, int nc,
                                      std::vector<int>& beg, std::vector<int>& end) {
  beg.assign((size_t)nc, -1);
  end.assign((size_t)nc, -1);
  if ((int)chainLayout.of.size() < L) return false;
  for (int i = 0; i < L; ++i) {
    const int c = chainLayout.of[(size_t)i];
    if (c < 0 || c >= nc) return false;
    if (beg[(size_t)c] < 0) {
      beg[(size_t)c] = i;
      end[(size_t)c] = i + 1;
    } else if (end[(size_t)c] == i) {
      end[(size_t)c] = i + 1;
    } else {
      return false;
    }
  }
  return true;
}

// Resolve exact +0.0 vs -0.0 sign bit in (i, j) row-major order when minimum equals 0.0.
inline double resolveZeroSignExact(const float* pae, int L, int i0, int i1, int j0, int j1) noexcept {
  for (int i = i0; i < i1; ++i) {
    const float* row = pae + (size_t)i * (size_t)L;
    for (int j = j0; j < j1; ++j) {
      if (row[j] == 0.0f) return (double)row[j];
    }
  }
  return 0.0;
}

#if LF_AF2_POST_X86 && (defined(__GNUC__) || defined(__clang__))
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC target("avx512f")
#pragma GCC optimize("O3", "fp-contract=off")
#endif
__attribute__((target("avx512f"), noinline))
inline double blockMinPaeAvx512(const float* pae, int L, int i0, int i1, int j0, int j1) noexcept {
#if defined(__clang__) && !defined(__CUDA_ARCH__)
#pragma clang fp contract(off)
#endif
  const int len = j1 - j0;
  __m512 vmin = _mm512_set1_ps(INFINITY);
  float tailMin = INFINITY;
  for (int i = i0; i < i1; ++i) {
    const float* p = pae + (size_t)i * (size_t)L + j0;
    int k = 0;
    // Note operand order: VMINPS(src1=v, src2=vmin) returns src2 (vmin) when src1 (v) is NaN,
    // preserving exact std::min(m, v) semantics ((v < m) ? v : m) where NaN < m is false!
    for (; k + 16 <= len; k += 16) {
      vmin = _mm512_min_ps(_mm512_loadu_ps(p + k), vmin);
    }
    for (; k < len; ++k) {
      const float v = p[k];
      if (v < tailMin) tailMin = v;
    }
  }
  alignas(64) float lanes[16];
  _mm512_store_ps(lanes, vmin);
  float m = INFINITY;
  for (int k = 0; k < 16; ++k) {
    if (lanes[k] < m) m = lanes[k];
  }
  if (tailMin < m) m = tailMin;
  if (m == 0.0f) return resolveZeroSignExact(pae, L, i0, i1, j0, j1);
  return (double)m;
}
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC target("avx2")
#pragma GCC optimize("O3", "fp-contract=off")
#endif
__attribute__((target("avx2"), noinline))
inline double blockMinPaeAvx2(const float* pae, int L, int i0, int i1, int j0, int j1) noexcept {
#if defined(__clang__) && !defined(__CUDA_ARCH__)
#pragma clang fp contract(off)
#endif
  const int len = j1 - j0;
  __m256 vmin = _mm256_set1_ps(INFINITY);
  float tailMin = INFINITY;
  for (int i = i0; i < i1; ++i) {
    const float* p = pae + (size_t)i * (size_t)L + j0;
    int k = 0;
    for (; k + 8 <= len; k += 8) {
      vmin = _mm256_min_ps(_mm256_loadu_ps(p + k), vmin);
    }
    for (; k < len; ++k) {
      const float v = p[k];
      if (v < tailMin) tailMin = v;
    }
  }
  alignas(32) float lanes[8];
  _mm256_store_ps(lanes, vmin);
  float m = INFINITY;
  for (int k = 0; k < 8; ++k) {
    if (lanes[k] < m) m = lanes[k];
  }
  if (tailMin < m) m = tailMin;
  if (m == 0.0f) return resolveZeroSignExact(pae, L, i0, i1, j0, j1);
  return (double)m;
}
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif
#endif  // LF_AF2_POST_X86

LF_AF2_POST_O3_NOFMA inline double blockMinPaeScalar(const float* pae, int L, int i0, int i1, int j0, int j1) noexcept {
  double m = INFINITY;
  for (int i = i0; i < i1; ++i) {
    const float* row = pae + (size_t)i * (size_t)L;
    for (int j = j0; j < j1; ++j) {
      m = std::min(m, (double)row[j]);
    }
  }
  return m;
}

}  // namespace detail

// ============================================================================
// 1. caPairChange: 0-ULP IEEE-754 bit-exact per-recycle C-alpha RMS change
// ============================================================================

#if defined(__GNUC__) && !defined(__clang__) && !defined(__CUDA_ARCH__)
__attribute__((noinline, optimize("O3", "fp-contract=off")))
#elif defined(__clang__) && !defined(__CUDA_ARCH__)
__attribute__((noinline))
#endif
inline double caPairChangeScalar(const float* a, const float* b, const float* mask, int L) {
#if defined(__clang__) && !defined(__CUDA_ARCH__)
#pragma clang fp contract(off)
#endif
  if (L <= 0) return detail::finishCaRms(0.0, 0.0);
  const detail::PackedCaSoa soa = detail::packCaSoa(a, b, mask, L);
  if (soa.allMaskFinite && !soa.anyMaskNonZero) return detail::finishCaRms(0.0, 0.0);

  const float *ax = soa.ax, *ay = soa.ay, *az = soa.az;
  const float *bx = soa.bx, *by = soa.by, *bz = soa.bz;
  double sum = 0.0, weights = 0.0;

  if (soa.allOnes) {
    weights = (double)((uint64_t)L * (uint64_t)L);
    for (int i = 0; i < L; ++i) {
      const float aix = ax[i], aiy = ay[i], aiz = az[i];
      const float bix = bx[i], biy = by[i], biz = bz[i];
      for (int j = 0; j < L; ++j) {
        const double dax = (double)(aix - ax[j]);
        const double day = (double)(aiy - ay[j]);
        const double daz = (double)(aiz - az[j]);
        const double dbx = (double)(bix - bx[j]);
        const double dby = (double)(biy - by[j]);
        const double dbz = (double)(biz - bz[j]);
        const double pa = ((dax * dax) + (day * day)) + (daz * daz);
        const double pb = ((dbx * dbx) + (dby * dby)) + (dbz * dbz);
        const double d = std::sqrt(pa) - std::sqrt(pb);
        sum += d * d;
      }
    }
    return detail::finishCaRms(sum, weights);
  }

  for (int i = 0; i < L; ++i) {
    const double mi = (double)mask[i];
    if (soa.allMaskFinite && mi == 0.0) continue;
    const float aix = ax[i], aiy = ay[i], aiz = az[i];
    const float bix = bx[i], biy = by[i], biz = bz[i];
    for (int j = 0; j < L; ++j) {
      const double w = mi * (double)mask[j];
      if (w == 0.0) continue;
      const double dax = (double)(aix - ax[j]);
      const double day = (double)(aiy - ay[j]);
      const double daz = (double)(aiz - az[j]);
      const double dbx = (double)(bix - bx[j]);
      const double dby = (double)(biy - by[j]);
      const double dbz = (double)(biz - bz[j]);
      const double pa = ((dax * dax) + (day * day)) + (daz * daz);
      const double pb = ((dbx * dbx) + (dby * dby)) + (dbz * dbz);
      const double d = std::sqrt(pa) - std::sqrt(pb);
      sum += (d * d) * w;
      weights += w;
    }
  }
  return detail::finishCaRms(sum, weights);
}

#if LF_AF2_POST_X86 && (defined(__GNUC__) || defined(__clang__))
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC target("avx2")
#pragma GCC optimize("O3", "fp-contract=off")
#endif
__attribute__((target("avx2"), noinline))
inline double caPairChangeAvx2(const float* a, const float* b, const float* mask, int L) {
#if defined(__clang__) && !defined(__CUDA_ARCH__)
#pragma clang fp contract(off)
#endif
  if (L <= 0) return detail::finishCaRms(0.0, 0.0);
  const detail::PackedCaSoa soa = detail::packCaSoa(a, b, mask, L);
  if (soa.allMaskFinite && !soa.anyMaskNonZero) return detail::finishCaRms(0.0, 0.0);

  const float *ax = soa.ax, *ay = soa.ay, *az = soa.az;
  const float *bx = soa.bx, *by = soa.by, *bz = soa.bz;
  double sum = 0.0, weights = 0.0;

  if (soa.allOnes) {
    weights = (double)((uint64_t)L * (uint64_t)L);
    for (int i = 0; i < L; ++i) {
      const float aix = ax[i], aiy = ay[i], aiz = az[i];
      const float bix = bx[i], biy = by[i], biz = bz[i];
      const __m128 vaix = _mm_set1_ps(aix), vaiy = _mm_set1_ps(aiy), vaiz = _mm_set1_ps(aiz);
      const __m128 vbix = _mm_set1_ps(bix), vbiy = _mm_set1_ps(biy), vbiz = _mm_set1_ps(biz);
      int j = 0;
      for (; j + 8 <= L; j += 8) {
        const __m256d vdax0 = _mm256_cvtps_pd(_mm_sub_ps(vaix, _mm_load_ps(ax + j)));
        const __m256d vday0 = _mm256_cvtps_pd(_mm_sub_ps(vaiy, _mm_load_ps(ay + j)));
        const __m256d vdaz0 = _mm256_cvtps_pd(_mm_sub_ps(vaiz, _mm_load_ps(az + j)));
        const __m256d vpa0 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(vdax0, vdax0), _mm256_mul_pd(vday0, vday0)),
                                           _mm256_mul_pd(vdaz0, vdaz0));
        const __m256d vdbx0 = _mm256_cvtps_pd(_mm_sub_ps(vbix, _mm_load_ps(bx + j)));
        const __m256d vdby0 = _mm256_cvtps_pd(_mm_sub_ps(vbiy, _mm_load_ps(by + j)));
        const __m256d vdbz0 = _mm256_cvtps_pd(_mm_sub_ps(vbiz, _mm_load_ps(bz + j)));
        const __m256d vpb0 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(vdbx0, vdbx0), _mm256_mul_pd(vdby0, vdby0)),
                                           _mm256_mul_pd(vdbz0, vdbz0));
        const __m256d vd0 = _mm256_sub_pd(_mm256_sqrt_pd(vpa0), _mm256_sqrt_pd(vpb0));
        const __m256d vdd0 = _mm256_mul_pd(vd0, vd0);

        const __m256d vdax1 = _mm256_cvtps_pd(_mm_sub_ps(vaix, _mm_load_ps(ax + j + 4)));
        const __m256d vday1 = _mm256_cvtps_pd(_mm_sub_ps(vaiy, _mm_load_ps(ay + j + 4)));
        const __m256d vdaz1 = _mm256_cvtps_pd(_mm_sub_ps(vaiz, _mm_load_ps(az + j + 4)));
        const __m256d vpa1 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(vdax1, vdax1), _mm256_mul_pd(vday1, vday1)),
                                           _mm256_mul_pd(vdaz1, vdaz1));
        const __m256d vdbx1 = _mm256_cvtps_pd(_mm_sub_ps(vbix, _mm_load_ps(bx + j + 4)));
        const __m256d vdby1 = _mm256_cvtps_pd(_mm_sub_ps(vbiy, _mm_load_ps(by + j + 4)));
        const __m256d vdbz1 = _mm256_cvtps_pd(_mm_sub_ps(vbiz, _mm_load_ps(bz + j + 4)));
        const __m256d vpb1 = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(vdbx1, vdbx1), _mm256_mul_pd(vdby1, vdby1)),
                                           _mm256_mul_pd(vdbz1, vdbz1));
        const __m256d vd1 = _mm256_sub_pd(_mm256_sqrt_pd(vpa1), _mm256_sqrt_pd(vpb1));
        const __m256d vdd1 = _mm256_mul_pd(vd1, vd1);

        alignas(32) double t0[4], t1[4];
        _mm256_store_pd(t0, vdd0);
        _mm256_store_pd(t1, vdd1);
        sum += t0[0]; sum += t0[1]; sum += t0[2]; sum += t0[3];
        sum += t1[0]; sum += t1[1]; sum += t1[2]; sum += t1[3];
      }
      for (; j + 4 <= L; j += 4) {
        const __m256d vdax = _mm256_cvtps_pd(_mm_sub_ps(vaix, _mm_load_ps(ax + j)));
        const __m256d vday = _mm256_cvtps_pd(_mm_sub_ps(vaiy, _mm_load_ps(ay + j)));
        const __m256d vdaz = _mm256_cvtps_pd(_mm_sub_ps(vaiz, _mm_load_ps(az + j)));
        const __m256d vpa = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(vdax, vdax), _mm256_mul_pd(vday, vday)),
                                          _mm256_mul_pd(vdaz, vdaz));
        const __m256d vdbx = _mm256_cvtps_pd(_mm_sub_ps(vbix, _mm_load_ps(bx + j)));
        const __m256d vdby = _mm256_cvtps_pd(_mm_sub_ps(vbiy, _mm_load_ps(by + j)));
        const __m256d vdbz = _mm256_cvtps_pd(_mm_sub_ps(vbiz, _mm_load_ps(bz + j)));
        const __m256d vpb = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(vdbx, vdbx), _mm256_mul_pd(vdby, vdby)),
                                          _mm256_mul_pd(vdbz, vdbz));
        const __m256d vd = _mm256_sub_pd(_mm256_sqrt_pd(vpa), _mm256_sqrt_pd(vpb));
        const __m256d vdd = _mm256_mul_pd(vd, vd);
        alignas(32) double t[4];
        _mm256_store_pd(t, vdd);
        sum += t[0]; sum += t[1]; sum += t[2]; sum += t[3];
      }
      for (; j < L; ++j) {
        const double dax = (double)(aix - ax[j]);
        const double day = (double)(aiy - ay[j]);
        const double daz = (double)(aiz - az[j]);
        const double dbx = (double)(bix - bx[j]);
        const double dby = (double)(biy - by[j]);
        const double dbz = (double)(biz - bz[j]);
        const double pa = ((dax * dax) + (day * day)) + (daz * daz);
        const double pb = ((dbx * dbx) + (dby * dby)) + (dbz * dbz);
        const double d = std::sqrt(pa) - std::sqrt(pb);
        sum += d * d;
      }
    }
    return detail::finishCaRms(sum, weights);
  }

  const __m256d vzero = _mm256_setzero_pd();
  for (int i = 0; i < L; ++i) {
    const double mi = (double)mask[i];
    if (soa.allMaskFinite && mi == 0.0) continue;
    const __m256d vmi = _mm256_set1_pd(mi);
    const float aix = ax[i], aiy = ay[i], aiz = az[i];
    const float bix = bx[i], biy = by[i], biz = bz[i];
    const __m128 vaix = _mm_set1_ps(aix), vaiy = _mm_set1_ps(aiy), vaiz = _mm_set1_ps(aiz);
    const __m128 vbix = _mm_set1_ps(bix), vbiy = _mm_set1_ps(biy), vbiz = _mm_set1_ps(biz);
    int j = 0;
    for (; j + 4 <= L; j += 4) {
      const __m256d vw = _mm256_mul_pd(vmi, _mm256_cvtps_pd(_mm_loadu_ps(mask + j)));
      const int active = _mm256_movemask_pd(_mm256_cmp_pd(vw, vzero, _CMP_NEQ_UQ));
      if (!active) continue;
      const __m256d vdax = _mm256_cvtps_pd(_mm_sub_ps(vaix, _mm_load_ps(ax + j)));
      const __m256d vday = _mm256_cvtps_pd(_mm_sub_ps(vaiy, _mm_load_ps(ay + j)));
      const __m256d vdaz = _mm256_cvtps_pd(_mm_sub_ps(vaiz, _mm_load_ps(az + j)));
      const __m256d vpa = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(vdax, vdax), _mm256_mul_pd(vday, vday)),
                                        _mm256_mul_pd(vdaz, vdaz));
      const __m256d vdbx = _mm256_cvtps_pd(_mm_sub_ps(vbix, _mm_load_ps(bx + j)));
      const __m256d vdby = _mm256_cvtps_pd(_mm_sub_ps(vbiy, _mm_load_ps(by + j)));
      const __m256d vdbz = _mm256_cvtps_pd(_mm_sub_ps(vbiz, _mm_load_ps(bz + j)));
      const __m256d vpb = _mm256_add_pd(_mm256_add_pd(_mm256_mul_pd(vdbx, vdbx), _mm256_mul_pd(vdby, vdby)),
                                        _mm256_mul_pd(vdbz, vdbz));
      const __m256d vd = _mm256_sub_pd(_mm256_sqrt_pd(vpa), _mm256_sqrt_pd(vpb));
      const __m256d vterm = _mm256_mul_pd(_mm256_mul_pd(vd, vd), vw);
      alignas(32) double tBuf[4], wBuf[4];
      _mm256_store_pd(tBuf, vterm);
      _mm256_store_pd(wBuf, vw);
      if (active == 0xF) {
        sum += tBuf[0]; weights += wBuf[0];
        sum += tBuf[1]; weights += wBuf[1];
        sum += tBuf[2]; weights += wBuf[2];
        sum += tBuf[3]; weights += wBuf[3];
      } else {
        for (int k = 0; k < 4; ++k) {
          if ((active >> k) & 1) {
            sum += tBuf[k];
            weights += wBuf[k];
          }
        }
      }
    }
    for (; j < L; ++j) {
      const double w = mi * (double)mask[j];
      if (w == 0.0) continue;
      const double dax = (double)(aix - ax[j]);
      const double day = (double)(aiy - ay[j]);
      const double daz = (double)(aiz - az[j]);
      const double dbx = (double)(bix - bx[j]);
      const double dby = (double)(biy - by[j]);
      const double dbz = (double)(biz - bz[j]);
      const double pa = ((dax * dax) + (day * day)) + (daz * daz);
      const double pb = ((dbx * dbx) + (dby * dby)) + (dbz * dbz);
      const double d = std::sqrt(pa) - std::sqrt(pb);
      sum += (d * d) * w;
      weights += w;
    }
  }
  return detail::finishCaRms(sum, weights);
}
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC target("avx512f")
#pragma GCC optimize("O3", "fp-contract=off")
#endif
__attribute__((target("avx512f"), noinline))
inline double caPairChangeAvx512(const float* a, const float* b, const float* mask, int L) {
#if defined(__clang__) && !defined(__CUDA_ARCH__)
#pragma clang fp contract(off)
#endif
  if (L <= 0) return detail::finishCaRms(0.0, 0.0);
  const detail::PackedCaSoa soa = detail::packCaSoa(a, b, mask, L);
  if (soa.allMaskFinite && !soa.anyMaskNonZero) return detail::finishCaRms(0.0, 0.0);

  const float *ax = soa.ax, *ay = soa.ay, *az = soa.az;
  const float *bx = soa.bx, *by = soa.by, *bz = soa.bz;
  double sum = 0.0, weights = 0.0;

  if (soa.allOnes) {
    weights = (double)((uint64_t)L * (uint64_t)L);
    for (int i = 0; i < L; ++i) {
      const float aix = ax[i], aiy = ay[i], aiz = az[i];
      const float bix = bx[i], biy = by[i], biz = bz[i];
      const __m256 vaix = _mm256_set1_ps(aix), vaiy = _mm256_set1_ps(aiy), vaiz = _mm256_set1_ps(aiz);
      const __m256 vbix = _mm256_set1_ps(bix), vbiy = _mm256_set1_ps(biy), vbiz = _mm256_set1_ps(biz);
      int j = 0;
      for (; j + 16 <= L; j += 16) {
        const __m512d vdax0 = _mm512_cvtps_pd(_mm256_sub_ps(vaix, _mm256_load_ps(ax + j)));
        const __m512d vday0 = _mm512_cvtps_pd(_mm256_sub_ps(vaiy, _mm256_load_ps(ay + j)));
        const __m512d vdaz0 = _mm512_cvtps_pd(_mm256_sub_ps(vaiz, _mm256_load_ps(az + j)));
        const __m512d vpa0 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(vdax0, vdax0), _mm512_mul_pd(vday0, vday0)),
                                           _mm512_mul_pd(vdaz0, vdaz0));
        const __m512d vdbx0 = _mm512_cvtps_pd(_mm256_sub_ps(vbix, _mm256_load_ps(bx + j)));
        const __m512d vdby0 = _mm512_cvtps_pd(_mm256_sub_ps(vbiy, _mm256_load_ps(by + j)));
        const __m512d vdbz0 = _mm512_cvtps_pd(_mm256_sub_ps(vbiz, _mm256_load_ps(bz + j)));
        const __m512d vpb0 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(vdbx0, vdbx0), _mm512_mul_pd(vdby0, vdby0)),
                                           _mm512_mul_pd(vdbz0, vdbz0));
        const __m512d vd0 = _mm512_sub_pd(_mm512_sqrt_pd(vpa0), _mm512_sqrt_pd(vpb0));
        const __m512d vdd0 = _mm512_mul_pd(vd0, vd0);

        const __m512d vdax1 = _mm512_cvtps_pd(_mm256_sub_ps(vaix, _mm256_load_ps(ax + j + 8)));
        const __m512d vday1 = _mm512_cvtps_pd(_mm256_sub_ps(vaiy, _mm256_load_ps(ay + j + 8)));
        const __m512d vdaz1 = _mm512_cvtps_pd(_mm256_sub_ps(vaiz, _mm256_load_ps(az + j + 8)));
        const __m512d vpa1 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(vdax1, vdax1), _mm512_mul_pd(vday1, vday1)),
                                           _mm512_mul_pd(vdaz1, vdaz1));
        const __m512d vdbx1 = _mm512_cvtps_pd(_mm256_sub_ps(vbix, _mm256_load_ps(bx + j + 8)));
        const __m512d vdby1 = _mm512_cvtps_pd(_mm256_sub_ps(vbiy, _mm256_load_ps(by + j + 8)));
        const __m512d vdbz1 = _mm512_cvtps_pd(_mm256_sub_ps(vbiz, _mm256_load_ps(bz + j + 8)));
        const __m512d vpb1 = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(vdbx1, vdbx1), _mm512_mul_pd(vdby1, vdby1)),
                                           _mm512_mul_pd(vdbz1, vdbz1));
        const __m512d vd1 = _mm512_sub_pd(_mm512_sqrt_pd(vpa1), _mm512_sqrt_pd(vpb1));
        const __m512d vdd1 = _mm512_mul_pd(vd1, vd1);

        alignas(64) double t0[8], t1[8];
        _mm512_store_pd(t0, vdd0);
        _mm512_store_pd(t1, vdd1);
        sum += t0[0]; sum += t0[1]; sum += t0[2]; sum += t0[3];
        sum += t0[4]; sum += t0[5]; sum += t0[6]; sum += t0[7];
        sum += t1[0]; sum += t1[1]; sum += t1[2]; sum += t1[3];
        sum += t1[4]; sum += t1[5]; sum += t1[6]; sum += t1[7];
      }
      for (; j + 8 <= L; j += 8) {
        const __m512d vdax = _mm512_cvtps_pd(_mm256_sub_ps(vaix, _mm256_load_ps(ax + j)));
        const __m512d vday = _mm512_cvtps_pd(_mm256_sub_ps(vaiy, _mm256_load_ps(ay + j)));
        const __m512d vdaz = _mm512_cvtps_pd(_mm256_sub_ps(vaiz, _mm256_load_ps(az + j)));
        const __m512d vpa = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(vdax, vdax), _mm512_mul_pd(vday, vday)),
                                          _mm512_mul_pd(vdaz, vdaz));
        const __m512d vdbx = _mm512_cvtps_pd(_mm256_sub_ps(vbix, _mm256_load_ps(bx + j)));
        const __m512d vdby = _mm512_cvtps_pd(_mm256_sub_ps(vbiy, _mm256_load_ps(by + j)));
        const __m512d vdbz = _mm512_cvtps_pd(_mm256_sub_ps(vbiz, _mm256_load_ps(bz + j)));
        const __m512d vpb = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(vdbx, vdbx), _mm512_mul_pd(vdby, vdby)),
                                          _mm512_mul_pd(vdbz, vdbz));
        const __m512d vd = _mm512_sub_pd(_mm512_sqrt_pd(vpa), _mm512_sqrt_pd(vpb));
        const __m512d vdd = _mm512_mul_pd(vd, vd);
        alignas(64) double t[8];
        _mm512_store_pd(t, vdd);
        sum += t[0]; sum += t[1]; sum += t[2]; sum += t[3];
        sum += t[4]; sum += t[5]; sum += t[6]; sum += t[7];
      }
      for (; j < L; ++j) {
        const double dax = (double)(aix - ax[j]);
        const double day = (double)(aiy - ay[j]);
        const double daz = (double)(aiz - az[j]);
        const double dbx = (double)(bix - bx[j]);
        const double dby = (double)(biy - by[j]);
        const double dbz = (double)(biz - bz[j]);
        const double pa = ((dax * dax) + (day * day)) + (daz * daz);
        const double pb = ((dbx * dbx) + (dby * dby)) + (dbz * dbz);
        const double d = std::sqrt(pa) - std::sqrt(pb);
        sum += d * d;
      }
    }
    return detail::finishCaRms(sum, weights);
  }

  const __m512d vzero = _mm512_setzero_pd();
  for (int i = 0; i < L; ++i) {
    const double mi = (double)mask[i];
    if (soa.allMaskFinite && mi == 0.0) continue;
    const __m512d vmi = _mm512_set1_pd(mi);
    const float aix = ax[i], aiy = ay[i], aiz = az[i];
    const float bix = bx[i], biy = by[i], biz = bz[i];
    const __m256 vaix = _mm256_set1_ps(aix), vaiy = _mm256_set1_ps(aiy), vaiz = _mm256_set1_ps(aiz);
    const __m256 vbix = _mm256_set1_ps(bix), vbiy = _mm256_set1_ps(biy), vbiz = _mm256_set1_ps(biz);
    int j = 0;
    for (; j + 8 <= L; j += 8) {
      const __m512d vw = _mm512_mul_pd(vmi, _mm512_cvtps_pd(_mm256_loadu_ps(mask + j)));
      const __mmask8 active = _mm512_cmp_pd_mask(vw, vzero, _CMP_NEQ_UQ);
      if (!active) continue;
      const __m512d vdax = _mm512_cvtps_pd(_mm256_sub_ps(vaix, _mm256_load_ps(ax + j)));
      const __m512d vday = _mm512_cvtps_pd(_mm256_sub_ps(vaiy, _mm256_load_ps(ay + j)));
      const __m512d vdaz = _mm512_cvtps_pd(_mm256_sub_ps(vaiz, _mm256_load_ps(az + j)));
      const __m512d vpa = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(vdax, vdax), _mm512_mul_pd(vday, vday)),
                                        _mm512_mul_pd(vdaz, vdaz));
      const __m512d vdbx = _mm512_cvtps_pd(_mm256_sub_ps(vbix, _mm256_load_ps(bx + j)));
      const __m512d vdby = _mm512_cvtps_pd(_mm256_sub_ps(vbiy, _mm256_load_ps(by + j)));
      const __m512d vdbz = _mm512_cvtps_pd(_mm256_sub_ps(vbiz, _mm256_load_ps(bz + j)));
      const __m512d vpb = _mm512_add_pd(_mm512_add_pd(_mm512_mul_pd(vdbx, vdbx), _mm512_mul_pd(vdby, vdby)),
                                        _mm512_mul_pd(vdbz, vdbz));
      const __m512d vd = _mm512_sub_pd(_mm512_sqrt_pd(vpa), _mm512_sqrt_pd(vpb));
      const __m512d vterm = _mm512_mul_pd(_mm512_mul_pd(vd, vd), vw);
      alignas(64) double tBuf[8], wBuf[8];
      _mm512_store_pd(tBuf, vterm);
      _mm512_store_pd(wBuf, vw);
      if (active == 0xFFu) {
        sum += tBuf[0]; weights += wBuf[0];
        sum += tBuf[1]; weights += wBuf[1];
        sum += tBuf[2]; weights += wBuf[2];
        sum += tBuf[3]; weights += wBuf[3];
        sum += tBuf[4]; weights += wBuf[4];
        sum += tBuf[5]; weights += wBuf[5];
        sum += tBuf[6]; weights += wBuf[6];
        sum += tBuf[7]; weights += wBuf[7];
      } else {
        for (int k = 0; k < 8; ++k) {
          if ((active >> k) & 1u) {
            sum += tBuf[k];
            weights += wBuf[k];
          }
        }
      }
    }
    for (; j < L; ++j) {
      const double w = mi * (double)mask[j];
      if (w == 0.0) continue;
      const double dax = (double)(aix - ax[j]);
      const double day = (double)(aiy - ay[j]);
      const double daz = (double)(aiz - az[j]);
      const double dbx = (double)(bix - bx[j]);
      const double dby = (double)(biy - by[j]);
      const double dbz = (double)(biz - bz[j]);
      const double pa = ((dax * dax) + (day * day)) + (daz * daz);
      const double pb = ((dbx * dbx) + (dby * dby)) + (dbz * dbz);
      const double d = std::sqrt(pa) - std::sqrt(pb);
      sum += (d * d) * w;
      weights += w;
    }
  }
  return detail::finishCaRms(sum, weights);
}
#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif
#endif  // LF_AF2_POST_X86

inline double caPairChange(const float* a, const float* b, const float* mask, int L) {
#if LF_AF2_POST_X86 && (defined(__GNUC__) || defined(__clang__))
  const int lvl = detail::simdLevel();
  if (lvl == 2) return caPairChangeAvx512(a, b, mask, L);
  if (lvl == 1) return caPairChangeAvx2(a, b, mask, L);
#endif
  return caPairChangeScalar(a, b, mask, L);
}

inline double caPairChange(const std::vector<float>& a, const std::vector<float>& b,
                           const std::vector<float>& mask, int L) {
  return caPairChange(a.data(), b.data(), mask.data(), L);
}

// ============================================================================
// 2. Byte-exact "%.2f" float formatter & zero-temp-alloc confidence JSON writer
// ============================================================================

// Byte-for-byte identical to: char v[24]; std::snprintf(v, sizeof v, "%.2f", fv);
LF_AF2_POST_O3 inline size_t formatFixed2(char out[24], float fv) noexcept {
  uint32_t bits = 0;
  std::memcpy(&bits, &fv, sizeof(bits));
  if (__builtin_expect(bits < 0x42c7fae1u, 1)) {
    const double x = (double)fv * 100.0;
    unsigned q = (unsigned)(x + 0.5);
    q -= (unsigned)(q - x == 0.5) & (q & 1u);
    const unsigned skip = (unsigned)(q < 1000u);
    const size_t len = 5u - skip;
    std::memcpy(out, matrixjson::fieldsTable().text[q] + skip, len);
    out[len] = '\0';
    return len;
  }
  const double dv = (double)fv;
  if (std::isfinite(dv) && dv >= -1e6 && dv <= 1e6) {
    const double scaled = std::fabs(dv) * 100.0;
    const double fl = std::floor(scaled);
    const double frac = scaled - fl;
    if (std::fabs(frac - 0.5) >= 1e-5) {
      const uint64_t n = (uint64_t)(frac > 0.5 ? fl + 1.0 : fl);
      const uint64_t r = n % 100ULL;
      char buf[24];
      char* end = buf + sizeof(buf);
      char* p = end;
      *--p = (char)('0' + (r % 10ULL));
      *--p = (char)('0' + (r / 10ULL));
      *--p = '.';
      p = detail::writeUIntRev(p, n / 100ULL);
      if (std::signbit(dv)) *--p = '-';
      const size_t len = (size_t)(end - p);
      std::memcpy(out, p, len);
      out[len] = '\0';
      return len;
    }
  }
  const int n = std::snprintf(out, 24, "%.2f", dv);
  if (n <= 0) {
    out[0] = '\0';
    return 0;
  }
  return (size_t)n < 24u ? (size_t)n : 23u;
}

inline void appendFixed2(std::string& dst, float fv) {
  char buf[24];
  const size_t n = formatFixed2(buf, fv);
  dst.append(buf, n);
}

// Builds head ("{\"atom_chain_ids\": [...],\n \"atom_plddts\": [...],\n") and tail
// (",\n \"token_chain_ids\": [...],\n \"token_res_ids\": [...]}\n") with:
//   - plddt[i] formatted at most ONCE per residue i (L calls instead of ~8*L heavy atoms)
//   - ", \"<chainLabel>\"" cached once per unique asym[i]
//   - exact single pre-reserved buffer allocation for head and tail (zero temporary std::strings).
LF_AF2_POST_O3 inline void buildConfidencesHeadAndTail(
    const std::string& pdbPath, int L, const float* mask37, const int* aatype, const int* asym,
    const int* ri, int firstAsym, const float* plddt, char (*pdbChainFn)(int),
    std::string& headOut, std::string& tailOut) {
  const bool isCif = cifPath(pdbPath);
  if (!pdbChainFn) pdbChainFn = defaultPdbChain;

  // Precompute heavy-atom count per clamped aatype [0..20] in 21*37 = 777 checks.
  uint8_t aaAtomCount[21] = {};
  for (int aa = 0; aa < 21; ++aa) {
    uint8_t cnt = 0;
    const float* m = mask37 + aa * 37;
    for (int a = 0; a < 37; ++a) {
      if (!(m[a] == 0.0f)) ++cnt;
    }
    aaAtomCount[aa] = cnt;
  }

  // Cache ", \"<chainId>\"" in a flat pool indexed per residue.
  struct ChainCacheEntry {
    int asymVal;
    uint32_t poolOff;  // points to ", \"<id>\""
    uint32_t lenWithSep;
  };
  std::vector<ChainCacheEntry> uniqueChains;
  uniqueChains.reserve(16);
  std::string chainPool;
  chainPool.reserve(256);

  std::vector<uint32_t> resChainIdx((size_t)std::max(L, 0));
  int lastAsym = 0;
  uint32_t lastIdx = 0;
  bool haveLast = false;

  for (int i = 0; i < L; ++i) {
    const int aVal = asym[i];
    if (haveLast && aVal == lastAsym) {
      resChainIdx[(size_t)i] = lastIdx;
      continue;
    }
    uint32_t found = UINT32_MAX;
    for (size_t u = 0; u < uniqueChains.size(); ++u) {
      if (uniqueChains[u].asymVal == aVal) {
        found = (uint32_t)u;
        break;
      }
    }
    if (found == UINT32_MAX) {
      const uint32_t off = (uint32_t)chainPool.size();
      chainPool.append(", \"", 3);
      if (isCif) {
        const std::string lbl = chainLabel(aVal - firstAsym + 1);
        chainPool.append(lbl.data(), lbl.size());
      } else {
        chainPool.push_back(pdbChainFn(aVal - firstAsym));
      }
      chainPool.push_back('"');
      const uint32_t len = (uint32_t)chainPool.size() - off;
      found = (uint32_t)uniqueChains.size();
      uniqueChains.push_back({aVal, off, len});
    }
    lastAsym = aVal;
    lastIdx = found;
    haveLast = true;
    resChainIdx[(size_t)i] = found;
  }

  // Format plddt[i] ONCE per residue (storing ", <val>" in a flat 28-byte slot per residue)
  // and compute exact byte lengths of atom_chain_ids and atom_plddts in the same O(L) pass.
  struct PlddtSlot {
    char text[28];      // ", <%.2f>"
    uint8_t lenWithSep; // 2 + formatted length
    uint8_t atoms;      // aaAtomCount[aa]
  };
  std::vector<PlddtSlot> pSlots((size_t)std::max(L, 0));
  size_t atomChainsBytes = 0;
  size_t atomPlddtsBytes = 0;
  size_t totalAtoms = 0;
  size_t tokChainsBytes = 0;

  for (int i = 0; i < L; ++i) {
    const int aa = std::min(std::max(aatype[i], 0), 20);
    const uint8_t cnt = aaAtomCount[aa];
    const auto& ce = uniqueChains[resChainIdx[(size_t)i]];
    tokChainsBytes += (i == 0) ? (size_t)(ce.lenWithSep - 2u) : (size_t)ce.lenWithSep;

    PlddtSlot& ps = pSlots[(size_t)i];
    ps.atoms = cnt;
    if (cnt > 0) {
      ps.text[0] = ',';
      ps.text[1] = ' ';
      const size_t vlen = formatFixed2(ps.text + 2, plddt[i]);
      ps.lenWithSep = (uint8_t)(vlen + 2u);
      atomChainsBytes += (size_t)cnt * (size_t)ce.lenWithSep;
      atomPlddtsBytes += (size_t)cnt * (size_t)ps.lenWithSep;
      totalAtoms += (size_t)cnt;
    } else {
      ps.lenWithSep = 0;
    }
  }
  if (totalAtoms > 0) {
    atomChainsBytes -= 2u;  // first atom has no leading ", "
    atomPlddtsBytes -= 2u;
  }

  static constexpr char kHeadPfx1[] = "{\"atom_chain_ids\": [";
  static constexpr char kHeadMid[]  = "],\n \"atom_plddts\": [";
  static constexpr char kHeadSfx[]  = "],\n";
  const size_t headTotal = (sizeof(kHeadPfx1) - 1u) + atomChainsBytes +
                           (sizeof(kHeadMid) - 1u) + atomPlddtsBytes + (sizeof(kHeadSfx) - 1u);
  headOut.resize(headTotal);
  char* hp = &headOut[0];
  std::memcpy(hp, kHeadPfx1, sizeof(kHeadPfx1) - 1u);
  hp += sizeof(kHeadPfx1) - 1u;

  const char* poolBase = chainPool.data();
  bool firstAtom = true;
  for (int i = 0; i < L; ++i) {
    const uint8_t cnt = pSlots[(size_t)i].atoms;
    if (!cnt) continue;
    const auto& ce = uniqueChains[resChainIdx[(size_t)i]];
    const char* src = poolBase + ce.poolOff;
    const size_t len = ce.lenWithSep;
    uint8_t rem = cnt;
    if (firstAtom) {
      std::memcpy(hp, src + 2, len - 2u);
      hp += len - 2u;
      firstAtom = false;
      --rem;
    }
    for (uint8_t a = 0; a < rem; ++a) {
      std::memcpy(hp, src, len);
      hp += len;
    }
  }

  std::memcpy(hp, kHeadMid, sizeof(kHeadMid) - 1u);
  hp += sizeof(kHeadMid) - 1u;

  firstAtom = true;
  for (int i = 0; i < L; ++i) {
    const PlddtSlot& ps = pSlots[(size_t)i];
    if (!ps.atoms) continue;
    const size_t len = ps.lenWithSep;
    uint8_t rem = ps.atoms;
    if (firstAtom) {
      std::memcpy(hp, ps.text + 2, len - 2u);
      hp += len - 2u;
      firstAtom = false;
      --rem;
    }
    for (uint8_t a = 0; a < rem; ++a) {
      std::memcpy(hp, ps.text, len);
      hp += len;
    }
  }
  std::memcpy(hp, kHeadSfx, sizeof(kHeadSfx) - 1u);
  hp += sizeof(kHeadSfx) - 1u;

  // Build tail: ",\n \"token_chain_ids\": [...],\n \"token_res_ids\": [...]}\n"
  static constexpr char kTailPfx[] = ",\n \"token_chain_ids\": [";
  static constexpr char kTailMid[] = "],\n \"token_res_ids\": [";
  static constexpr char kTailSfx[] = "]}\n";
  detail::CharBuf tailBuf;
  tailBuf.reserveUninit((sizeof(kTailPfx) - 1u) + tokChainsBytes + (sizeof(kTailMid) - 1u) +
                        (size_t)std::max(L, 0) * 14u + (sizeof(kTailSfx) - 1u) + 32u);
  char* tp = tailBuf.data.get();
  std::memcpy(tp, kTailPfx, sizeof(kTailPfx) - 1u);
  tp += sizeof(kTailPfx) - 1u;
  for (int i = 0; i < L; ++i) {
    const auto& ce = uniqueChains[resChainIdx[(size_t)i]];
    const char* src = poolBase + ce.poolOff;
    const size_t len = ce.lenWithSep;
    if (i == 0) {
      std::memcpy(tp, src + 2, len - 2u);
      tp += len - 2u;
    } else {
      std::memcpy(tp, src, len);
      tp += len;
    }
  }
  std::memcpy(tp, kTailMid, sizeof(kTailMid) - 1u);
  tp += sizeof(kTailMid) - 1u;
  for (int i = 0; i < L; ++i) {
    if (i > 0) {
      tp[0] = ',';
      tp[1] = ' ';
      tp += 2;
    }
    // Promote (int64_t)ri[i] + 1 matching signed int ri[i] + 1 (and avoiding UB if ri[i] == INT_MAX in tests;
    // note in af2.cu:449 fprintf("%d", ri[i] + 1) prints (int)((uint32_t)ri[i] + 1u)).
    const int resId = (int)((uint32_t)ri[i] + 1u);
    tp = detail::writeIntToBuf(tp, resId);
  }
  std::memcpy(tp, kTailSfx, sizeof(kTailSfx) - 1u);
  tp += sizeof(kTailSfx) - 1u;
  tailOut.assign(tailBuf.data.get(), (size_t)(tp - tailBuf.data.get()));
}

// Builds the entire <stem>_confidences.json in a single pre-reserved std::string (zero intermediate matrix string copies).
inline std::string buildConfidencesJson(
    const std::string& pdbPath, int L, const float* mask37, const int* aatype, const int* asym,
    const int* ri, int firstAsym, const float* plddt,
    const std::vector<float>& contact, const std::vector<float>& pae,
    char (*pdbChainFn)(int) = defaultPdbChain) {
  std::string head, tail;
  buildConfidencesHeadAndTail(pdbPath, L, mask37, aatype, asym, ri, firstAsym, plddt, pdbChainFn, head, tail);

  std::vector<detail::CharBuf> contactParts;
  size_t contactBytes = 0;
  if (!contact.empty()) {
    contactParts = detail::renderMatrixParts(contact.data(), L);
    for (const auto& p : contactParts) contactBytes += p.size;
  }
  std::vector<detail::CharBuf> paeParts =
      detail::renderMatrixParts(pae.empty() ? nullptr : pae.data(), pae.empty() ? 0 : L);
  size_t paeBytes = 0;
  for (const auto& p : paeParts) paeBytes += p.size;

  static constexpr char kContactKey[] = " \"contact_probs\": ";
  static constexpr char kAfterContact[] = ",\n \"pae\": ";
  static constexpr char kPaeKey[] = " \"pae\": ";

  const size_t midLen = !contact.empty() ? ((sizeof(kContactKey) - 1u) + contactBytes + (sizeof(kAfterContact) - 1u))
                                         : (sizeof(kPaeKey) - 1u);
  std::string out;
  out.reserve(head.size() + midLen + paeBytes + tail.size());
  out.append(head);
  if (!contact.empty()) {
    out.append(kContactKey, sizeof(kContactKey) - 1u);
    for (const auto& p : contactParts) out.append(p.data.get(), p.size);
    out.append(kAfterContact, sizeof(kAfterContact) - 1u);
  } else {
    out.append(kPaeKey, sizeof(kPaeKey) - 1u);
  }
  for (const auto& p : paeParts) out.append(p.data.get(), p.size);
  out.append(tail);
  return out;
}

// ============================================================================
// 3. chain_pair_pae_min & <stem>_summary_confidences.json
// ============================================================================

inline void computeChainPairPaeMinImpl(const float* pae, const float* plddt, int L,
                                       const ptm::Layout& chainLayout,
                                       std::vector<double>& paeMin, std::vector<double>& chainPlddt,
                                       int forcedSimdLevel) {
  const int nc = chainLayout.nc();
  paeMin.assign((size_t)nc * (size_t)nc, INFINITY);
  chainPlddt.assign((size_t)nc, 0.0);
  if (nc <= 0) return;

  std::vector<double> count((size_t)nc, 0.0);
  std::vector<int> beg, end;
  if (L > 0 && pae != nullptr && detail::checkContiguousChainSpans(chainLayout, L, nc, beg, end)) {
    for (int a = 0; a < nc; ++a) {
      if (beg[(size_t)a] < 0) continue;
      double s = 0.0;
      for (int i = beg[(size_t)a]; i < end[(size_t)a]; ++i) s += (double)plddt[i];
      chainPlddt[(size_t)a] = s;
      count[(size_t)a] = (double)(end[(size_t)a] - beg[(size_t)a]);
      for (int b = 0; b < nc; ++b) {
        if (beg[(size_t)b] < 0) continue;
        double m = INFINITY;
#if LF_AF2_POST_X86 && (defined(__GNUC__) || defined(__clang__))
        if (forcedSimdLevel == 2) {
          m = detail::blockMinPaeAvx512(pae, L, beg[(size_t)a], end[(size_t)a], beg[(size_t)b], end[(size_t)b]);
        } else if (forcedSimdLevel == 1) {
          m = detail::blockMinPaeAvx2(pae, L, beg[(size_t)a], end[(size_t)a], beg[(size_t)b], end[(size_t)b]);
        } else
#else
        (void)forcedSimdLevel;
#endif
        {
          m = detail::blockMinPaeScalar(pae, L, beg[(size_t)a], end[(size_t)a], beg[(size_t)b], end[(size_t)b]);
        }
        paeMin[(size_t)a * (size_t)nc + (size_t)b] = m;
      }
    }
    for (int a = 0; a < nc; ++a) chainPlddt[(size_t)a] /= count[(size_t)a];
    return;
  }

  // Exact fallback for non-contiguous / interleaved asymId layouts (or null pae).
  for (int i = 0; i < L; ++i) {
    const int a = chainLayout.of[(size_t)i];
    if (a < 0 || a >= nc) continue;
    chainPlddt[(size_t)a] += (double)plddt[i];
    count[(size_t)a] += 1.0;
    if (!pae) continue;
    const float* row = pae + (size_t)i * (size_t)L;
    for (int j = 0; j < L; ++j) {
      const int b = chainLayout.of[(size_t)j];
      if (b < 0 || b >= nc) continue;
      double& m = paeMin[(size_t)a * (size_t)nc + (size_t)b];
      m = std::min(m, (double)row[j]);
    }
  }
  for (int a = 0; a < nc; ++a) chainPlddt[(size_t)a] /= count[(size_t)a];
}

inline void computeChainPairPaeMinScalar(const float* pae, const float* plddt, int L,
                                         const ptm::Layout& chainLayout,
                                         std::vector<double>& paeMin, std::vector<double>& chainPlddt) {
  computeChainPairPaeMinImpl(pae, plddt, L, chainLayout, paeMin, chainPlddt, 0);
}

#if LF_AF2_POST_X86 && (defined(__GNUC__) || defined(__clang__))
inline void computeChainPairPaeMinAvx2(const float* pae, const float* plddt, int L,
                                       const ptm::Layout& chainLayout,
                                       std::vector<double>& paeMin, std::vector<double>& chainPlddt) {
  computeChainPairPaeMinImpl(pae, plddt, L, chainLayout, paeMin, chainPlddt, 1);
}

inline void computeChainPairPaeMinAvx512(const float* pae, const float* plddt, int L,
                                         const ptm::Layout& chainLayout,
                                         std::vector<double>& paeMin, std::vector<double>& chainPlddt) {
  computeChainPairPaeMinImpl(pae, plddt, L, chainLayout, paeMin, chainPlddt, 2);
}
#endif

inline void computeChainPairPaeMin(const float* pae, const float* plddt, int L,
                                   const ptm::Layout& chainLayout,
                                   std::vector<double>& paeMin, std::vector<double>& chainPlddt) {
  computeChainPairPaeMinImpl(pae, plddt, L, chainLayout, paeMin, chainPlddt, detail::simdLevel());
}

inline std::string buildSummaryConfidencesJson(
    int L, const float* plddt, const float* pae, float ptm, float iptm, double mean,
    const ptm::Chains& cs, const ptm::Layout& chainLayout) {
  const int nc = chainLayout.nc();
  std::vector<double> paeMin, chainPlddt;
  computeChainPairPaeMin(pae, plddt, L, chainLayout, paeMin, chainPlddt);

  std::string out;
  out.reserve((size_t)nc * (size_t)nc * 24u + (size_t)nc * 48u + 256u);
  out.push_back('{');

  auto appendNum4 = [&](double v) {
    if (std::isfinite(v)) {
      char buf[64];
      const int n = std::snprintf(buf, sizeof buf, "%.4f", v);
      if (n > 0) out.append(buf, std::min<size_t>((size_t)n, sizeof(buf) - 1u));
    } else {
      out.append("null", 4);
    }
  };
  auto appendList = [&](const char* key, const std::vector<double>& v) {
    out.push_back('"');
    out.append(key);
    out.append("\": [", 4);
    for (size_t a = 0; a < v.size(); ++a) {
      if (a) out.append(", ", 2);
      appendNum4(v[a]);
    }
    out.append("], ", 3);
  };
  auto appendSquare = [&](const char* key, const std::vector<double>& m) {
    out.push_back('"');
    out.append(key);
    out.append("\": [", 4);
    for (int a = 0; a < nc; ++a) {
      if (a) out.append(", ", 2);
      out.push_back('[');
      for (int b = 0; b < nc; ++b) {
        if (b) out.append(", ", 2);
        appendNum4(m[(size_t)a * (size_t)nc + (size_t)b]);
      }
      out.push_back(']');
    }
    out.append("], ", 3);
  };

  appendList("chain_ptm", cs.ptm);
  if (nc > 1) appendList("chain_iptm", cs.iptm);
  appendSquare("chain_pair_iptm", cs.pair);
  appendSquare("chain_pair_pae_min", paeMin);
  appendList("chain_plddt", chainPlddt);

  char tail[256];
  const std::string iptmStr = std::isfinite(iptm) ? std::to_string(iptm) : std::string("null");
  const int tn = std::snprintf(tail, sizeof tail, "\"ptm\": %.4f, \"iptm\": %s, \"mean_plddt\": %.2f}\n",
                               (double)ptm, iptmStr.c_str(), mean);
  if (tn > 0) out.append(tail, std::min<size_t>((size_t)tn, sizeof(tail) - 1u));
  return out;
}

template <class OpenFn, class CloseFn>
inline void writeConfidenceFiles(
    const std::string& pdbPath, const std::string& stem, int L, const float* mask37,
    const int* aatype, const int* asym, const int* ri, int firstAsym,
    const float* plddt, const std::vector<float>& contact, const std::vector<float>& pae,
    float ptm, float iptm, double mean, const ptm::Chains& cs, const ptm::Layout& chainLayout,
    char (*pdbChainFn)(int), OpenFn&& openFn, CloseFn&& closeFn) {
  std::string head, tail;
  buildConfidencesHeadAndTail(pdbPath, L, mask37, aatype, asym, ri, firstAsym, plddt, pdbChainFn, head, tail);

  std::vector<detail::CharBuf> contactParts;
  if (!contact.empty()) contactParts = detail::renderMatrixParts(contact.data(), L);
  std::vector<detail::CharBuf> paeParts =
      detail::renderMatrixParts(pae.empty() ? nullptr : pae.data(), pae.empty() ? 0 : L);

  const std::string confPath = stem + "_confidences.json";
  FILE* f = openFn(confPath);
  std::fwrite(head.data(), 1, head.size(), f);
  if (!contact.empty()) {
    static constexpr char kContactKey[] = " \"contact_probs\": ";
    static constexpr char kAfterContact[] = ",\n \"pae\": ";
    std::fwrite(kContactKey, 1, sizeof(kContactKey) - 1u, f);
    for (const auto& p : contactParts) std::fwrite(p.data.get(), 1, p.size, f);
    std::fwrite(kAfterContact, 1, sizeof(kAfterContact) - 1u, f);
  } else {
    static constexpr char kPaeKey[] = " \"pae\": ";
    std::fwrite(kPaeKey, 1, sizeof(kPaeKey) - 1u, f);
  }
  for (const auto& p : paeParts) std::fwrite(p.data.get(), 1, p.size, f);
  std::fwrite(tail.data(), 1, tail.size(), f);
  closeFn(f, confPath);

  const std::string summary = buildSummaryConfidencesJson(
      L, plddt, pae.empty() ? nullptr : pae.data(), ptm, iptm, mean, cs, chainLayout);
  const std::string sumPath = stem + "_summary_confidences.json";
  FILE* sf = openFn(sumPath);
  std::fwrite(summary.data(), 1, summary.size(), sf);
  closeFn(sf, sumPath);
}

// ============================================================================
// 4. Fast, byte-exact "%.9g" raw PAE & _raw_confidences.json serialization
// ============================================================================

namespace detail {

LF_AF2_POST_O3 inline char* appendGeneral9(char* out, float fv) noexcept {
  if (__builtin_expect(std::isfinite(fv), 1)) {
    return std::to_chars(out, out + 32, (double)fv, std::chars_format::general, 9).ptr;
  }
  const int n = std::snprintf(out, 32, "%.9g", (double)fv);
  return n > 0 ? out + std::min<size_t>((size_t)n, 31u) : out;
}

LF_AF2_POST_O3 inline void renderRawGeneral9Range(CharBuf& dst, const float* vals, size_t k0, size_t k1) {
  const size_t count = k1 - k0;
  dst.reserveUninit(count * 14u + 64u);
  char* out = dst.data.get();
  for (size_t k = k0; k < k1; ++k) {
    out = dst.ensureExtra(out, 40u);
    if (k > 0) {
      out[0] = ',';
      out[1] = ' ';
      out += 2;
    }
    out = appendGeneral9(out, vals[k]);
  }
  dst.size = (size_t)(out - dst.data.get());
}

inline std::vector<CharBuf> renderRawGeneral9Parts(const float* vals, size_t count) {
  if (count == 0) return {};
  const int maxThreads = count >= 16384u ? (int)std::min<unsigned>(8u, std::max<unsigned>(1u, std::thread::hardware_concurrency())) : 1;
  const int parts = std::max(1, (int)std::min<size_t>((size_t)maxThreads, count));
  std::vector<CharBuf> pieces((size_t)parts);
  matrixjson::forRanges(parts, parts, [&](int p, int, int) {
    const size_t k0 = (count * (size_t)p) / (size_t)parts;
    const size_t k1 = (count * (size_t)(p + 1)) / (size_t)parts;
    renderRawGeneral9Range(pieces[(size_t)p], vals, k0, k1);
  });
  return pieces;
}

}  // namespace detail

// Formats the ", "-joined "%.9g" body of pae[0..pairs) (matching af2.cu:2108).
inline std::string formatRawPaeJson(const float* pae, size_t pairs) {
  auto parts = detail::renderRawGeneral9Parts(pae, pairs);
  size_t total = 0;
  for (const auto& p : parts) total += p.size;
  std::string out;
  out.reserve(total);
  for (const auto& p : parts) out.append(p.data.get(), p.size);
  return out;
}

// Formats the entire <stem>_raw_confidences.json byte-identically to af2.cu:2104-2112.
inline std::string formatRawConfidencesJson(const float* plddt, int L, const float* pae, size_t pairs,
                                            float ptm, float iptm) {
  detail::CharBuf plddtBuf;
  if (L > 0) detail::renderRawGeneral9Range(plddtBuf, plddt, 0, (size_t)L);
  auto paeParts = detail::renderRawGeneral9Parts(pae, pairs);
  size_t paeBytes = 0;
  for (const auto& p : paeParts) paeBytes += p.size;

  char ptmBuf[48], iptmBuf[48];
  std::snprintf(ptmBuf, sizeof ptmBuf, "%.9g", (double)ptm);
  std::snprintf(iptmBuf, sizeof iptmBuf, "%.9g", (double)iptm);
  const char* iptmStr = std::isfinite(iptm) ? iptmBuf : "null";

  std::string out;
  out.reserve(plddtBuf.size + paeBytes + 128u);
  out.append("{\"plddt\": [", 11);
  if (plddtBuf.size > 0) out.append(plddtBuf.data.get(), plddtBuf.size);
  out.append("], \"pae\": [", 11);
  for (const auto& p : paeParts) out.append(p.data.get(), p.size);
  out.append("], \"ptm\": ", 10);
  out.append(ptmBuf);
  out.append(", \"iptm\": ", 10);
  out.append(iptmStr);
  out.append("}\n", 2);
  return out;
}

template <class OpenFn, class CloseFn>
inline void writeRawConfidencesFile(const std::string& path, const float* plddt, int L,
                                    const float* pae, size_t pairs, float ptm, float iptm,
                                    OpenFn&& openFn, CloseFn&& closeFn) {
  detail::CharBuf plddtBuf;
  if (L > 0) detail::renderRawGeneral9Range(plddtBuf, plddt, 0, (size_t)L);
  auto paeParts = detail::renderRawGeneral9Parts(pae, pairs);

  char tailBuf[128];
  char ptmBuf[48], iptmBuf[48];
  std::snprintf(ptmBuf, sizeof ptmBuf, "%.9g", (double)ptm);
  std::snprintf(iptmBuf, sizeof iptmBuf, "%.9g", (double)iptm);
  const int tn = std::snprintf(tailBuf, sizeof tailBuf, "], \"ptm\": %s, \"iptm\": %s}\n",
                               ptmBuf, std::isfinite(iptm) ? iptmBuf : "null");

  FILE* jf = openFn(path);
  std::fwrite("{\"plddt\": [", 1, 11, jf);
  if (plddtBuf.size > 0) std::fwrite(plddtBuf.data.get(), 1, plddtBuf.size, jf);
  std::fwrite("], \"pae\": [", 1, 11, jf);
  for (const auto& p : paeParts) std::fwrite(p.data.get(), 1, p.size, jf);
  if (tn > 0) std::fwrite(tailBuf, 1, std::min<size_t>((size_t)tn, sizeof(tailBuf) - 1u), jf);
  closeFn(jf, path);
}

}  // namespace af2_post

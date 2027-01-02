// MSA Pairformer's input: an A3M read, filtered and subsampled to the model's depth, tokenised. Host C++, no CUDA.
//
// The reference (MSA_Pairformer.dataset.MSA) removes insertions (lowercase, '.', '*'), keeps the query first, then
// subsamples with hhfilter -id 90 -diff N -cov 70 -qid 30 -qsc -20 and greedily to N by the mean Hamming distance
// to the rows already chosen. Here filterRows adapts msa-tools' coverage and query identity filter
// (github.com/sokrypton/msa-tools) with inclusive thresholds. The greedy stage is the reference's own
// (msap.cu, greedyRows on the device).
#pragma once
#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#ifndef LF_MSAP_FAST_SELECT
#define LF_MSAP_FAST_SELECT 1
#endif

#if defined(__x86_64__) && !defined(__CUDA_ARCH__)
#if defined(__CUDACC__) && defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 13 && !defined(_AMXTILEINTRIN_H_INCLUDED)
#define _AMXTILEINTRIN_H_INCLUDED 1      // (nvcc 12.4 does not know the builtins of GCC 13.4's AMX header; nothing here uses AMX)
#endif
#include <immintrin.h>
#endif

#if defined(__GNUC__) && !defined(__clang__)
#define LF_MSAP_SELECT_O3 __attribute__((optimize("O3")))
#else
#define LF_MSAP_SELECT_O3
#endif

struct Alignment {
  std::vector<std::string> rows;      // insertions removed, every row the query's length
  std::vector<int> chainBreaks;       // the residue each chain after the first starts at (an A3M's '#' header)
};
// the reference's tokens (aa2tok_d): 20 amino acids, X B Z U O, '-'; anything else reads as X
inline int msapToken(char c) {
  static const std::array<unsigned char, 256> T = [] {      // (a table: the row choice reads millions of letters)
    std::array<unsigned char, 256> t; t.fill(20);
    const char* A = "ARNDCEQGHILKMFPSTWYVXBZUO-";
    for (int k = 0; A[k]; ++k) t[(unsigned char)A[k]] = (unsigned char)k;
    return t;
  }();
  return T[(unsigned char)c];
}

// Borrow the decimal digits from argv or a literal for exact comparisons at the cutoff.
struct RowPercent {
  const char* text;
  int64_t whole = 0;
  const char* fraction;

  explicit RowPercent(const char* value) : text(value) {
    const char* start = *value == '+' ? value + 1 : value;
    const char* p = start;
    while (*p >= '0' && *p <= '9' && whole <= 100) whole = 10 * whole + (*p++ - '0');
    fraction = *p == '.' ? p + 1 : p;
    const size_t n = strspn(fraction, "0123456789");
    if ((p == start && !n) || fraction[n] || whole > 100 || (whole == 100 && strspn(fraction, "0") != n)) {
      fprintf(stderr, "--cov and --qid take decimal percentages from 0 to 100, got '%s'\n", value);
      lfExit(1);
    }
  }

  bool accepts(int count, int total) const {
    int64_t margin = 100LL * count - whole * total;
    // Extend the cross product one digit at a time. Only a margin in [0, total) can still change sign,
    // so the intermediate stays bounded even for a long decimal.
    for (const char* p = fraction; *p && margin >= 0 && margin < total; ++p)
      margin = 10 * margin - int64_t(*p - '0') * total;
    return margin >= 0;
  }
};

namespace msap_detail {

inline void parseA3mPairedHeader(const char* p, std::vector<int>& lens, std::vector<int>& cards) {
  auto parsePosList = [](const char*& q, std::vector<int>& out) -> bool {
    out.clear();
    for (;;) {
      if (*q < '0' || *q > '9') return false;
      errno = 0;
      char* end = nullptr;
      long val = strtol(q, &end, 10);
      if (end == q || errno == ERANGE || val <= 0 || val > INT_MAX) return false;
      out.push_back((int)val);
      q = end;
      if (*q == ',') { ++q; continue; }
      return *q == '\0' || *q == ' ' || *q == '\t';
    }
  };
  bool ok = parsePosList(p, lens);
  if (ok) {
    while (*p == ' ' || *p == '\t') ++p;
    if (*p) {
      ok = parsePosList(p, cards) && cards.size() == lens.size();
      while (ok && (*p == ' ' || *p == '\t')) ++p;
      if (*p) ok = false;
    }
  }
  if (!ok) { lens.clear(); cards.clear(); }
}

inline void finalizeChainBreaks(const std::vector<int>& lens, const std::vector<int>& cards,
                                size_t L, std::vector<int>& chainBreaks) {
  if (lens.empty()) return;
  auto checkedAdd = [](size_t& acc, size_t v) {
    if (v > std::numeric_limits<size_t>::max() - acc) return false;
    acc += v;
    return true;
  };
  auto checkedMul = [](size_t x, size_t y, size_t& out) {
    if (x != 0 && y > std::numeric_limits<size_t>::max() / x) return false;
    out = x * y;
    return true;
  };
  size_t singleSum = 0, whole = 0;
  bool singleOk = true, wholeOk = !cards.empty();
  for (size_t i = 0; i < lens.size(); ++i) {
    const size_t len = (size_t)lens[i];
    singleOk = singleOk && checkedAdd(singleSum, len);
    if (wholeOk) {
      size_t prod = 0;
      wholeOk = checkedMul(len, (size_t)cards[i], prod) && checkedAdd(whole, prod);
    }
  }
  const bool copied = wholeOk && whole == L;
  const bool distinct = singleOk && singleSum == L;
  if (copied || distinct) {
    size_t at = 0;
    for (size_t i = 0; i < lens.size(); ++i) {
      const int reps = copied ? cards[i] : 1;
      for (int k = 0; k < reps; ++k) {
        if (at > 0 && at < L && at <= (size_t)INT_MAX) chainBreaks.push_back((int)at);
        at += (size_t)lens[i];
      }
    }
  }
}

// Original std::getline + per-char reference implementation (used when LF_MSAP_FAST_SELECT == 0 and in parity tests).
inline Alignment readA3mReference(const std::string& path) {
  std::ifstream in(path);
  if (!in) { fprintf(stderr, "cannot read %s\n", path.c_str()); lfExit(1); }
  Alignment a; std::string line, cur; bool inRecord = false, sawHeader = false;
  std::vector<int> lens, cards;
  auto flush = [&]() {
    if (!inRecord) return;
    if (!a.rows.empty() && cur.size() != a.rows[0].size()) {
      fprintf(stderr, "%s: row %zu is %zu columns against the query's %zu\n", path.c_str(), a.rows.size(), cur.size(), a.rows[0].size());
      lfExit(1);
    }
    a.rows.push_back(cur); cur.clear();
  };
  while (std::getline(in, line)) {
    line.erase(std::remove(line.begin(), line.end(), '\0'), line.end());     // (MMseqs2 ends an alignment with a NUL)
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.empty()) continue;
    if (line[0] == '#') {               // ColabFold's paired header: "#len1,len2[\t ]card1,card2"
      if (a.rows.empty() && !inRecord && !sawHeader) {
        sawHeader = true;
        parseA3mPairedHeader(line.c_str() + 1, lens, cards);
      }
      continue;
    }
    if (line[0] == '>') { flush(); inRecord = true; continue; }
    if (!inRecord) continue;
    for (char c : line)
      if (!(c >= 'a' && c <= 'z') && c != '.' && c != '*' && !std::isspace((unsigned char)c))
        cur.push_back((char)toupper((unsigned char)c));
  }
  flush();
  if (a.rows.empty() || a.rows[0].empty()) { fprintf(stderr, "%s holds no non-empty query sequence\n", path.c_str()); lfExit(1); }
  // Where each chain after the first starts. ColabFold's own rows hold every distinct chain once whatever the header's copies
  // say (msa_to_str); an alignment written out copy by copy is told by its length
  finalizeChainBreaks(lens, cards, a.rows[0].size(), a.chainBreaks);
  return a;
}

inline std::vector<int> filterRowsReference(const std::vector<std::string>& rows, RowPercent cov, RowPercent qid) {
  if (rows.empty()) return {};
  const int n = (int)rows.size(), L = (int)rows[0].size();
  const std::string& q = rows[0];
  std::vector<int> keep{0};
  for (int k = 1; k < n; ++k) {
    const std::string& s = rows[k];
    if (s.size() != q.size()) continue;
    int nongap = 0, same = 0;
    for (int i = 0; i < L; ++i) {
      if (s[i] == '-') continue;
      ++nongap; same += s[i] == q[i];
    }
    if (!cov.accepts(nongap, L) || !qid.accepts(same, std::max(nongap, 1))) continue;
    keep.push_back(k);
  }
  return keep;
}

// Lookup table matching: b != '\0' && !(b >= 'a' && b <= 'z') && b != '.' && b != '*' && !isspace_C(b).
// In the "C" locale isspace(b) is {0x09..0x0D, 0x20}, and toupper(b) is identity on all bytes outside 'a'..'z'.
inline const std::array<unsigned char, 256>& seqKeepTable() {
  static const std::array<unsigned char, 256> T = [] {
    std::array<unsigned char, 256> t{};
    t.fill(1);
    t[0x00] = 0;  // '\0'
    t[0x09] = 0;  // '\t'
    t[0x0A] = 0;  // '\n'
    t[0x0B] = 0;  // '\v'
    t[0x0C] = 0;  // '\f'
    t[0x0D] = 0;  // '\r'
    t[0x20] = 0;  // ' '
    t[(unsigned char)'*'] = 0;
    t[(unsigned char)'.'] = 0;
    for (int c = 'a'; c <= 'z'; ++c) t[(unsigned char)c] = 0;
    return t;
  }();
  return T;
}

// dst must have at least len + 1 writable bytes.
LF_MSAP_SELECT_O3 inline size_t appendSeqBytesScalar(char* dst, const char* src, size_t len) {
  const unsigned char* const K = seqKeepTable().data();
  char* out = dst;
  for (size_t i = 0; i < len; ++i) {
    const unsigned char c = (unsigned char)src[i];
    *out = (char)c;
    out += K[c];
  }
  return (size_t)(out - dst);
}

LF_MSAP_SELECT_O3 inline void countRowScalar(const char* qp, const char* sp, int L, int& nongapOut, int& sameOut) {
  int ng = 0, sm = 0;
  for (int i = 0; i < L; ++i) {
    const int nonGap = (sp[i] != '-');
    ng += nonGap;
    sm += nonGap & (sp[i] == qp[i]);
  }
  nongapOut = ng;
  sameOut = sm;
}

#if defined(__x86_64__) && !defined(__CUDA_ARCH__) && defined(__GNUC__) && !defined(__clang__)
#define LF_MSAP_SELECT_X86_SIMD 1

#pragma GCC push_options
#pragma GCC target("avx2")
__attribute__((target("avx2"), optimize("O3"), noinline))
inline void countRowAvx2(const char* qp, const char* sp, int L, int& nongapOut, int& sameOut) {
  const __m256i vdash = _mm256_set1_epi8('-');
  int ng = 0, sm = 0;
  int i = 0;
  for (; i + 32 <= L; i += 32) {
    const __m256i vs = _mm256_loadu_si256((const __m256i*)(sp + i));
    const __m256i vq = _mm256_loadu_si256((const __m256i*)(qp + i));
    const uint32_t gapMask = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(vs, vdash));
    const uint32_t eqMask  = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(vs, vq));
    const uint32_t ngMask  = ~gapMask;
    const uint32_t smMask  = ngMask & eqMask;
    ng += __builtin_popcount(ngMask);
    sm += __builtin_popcount(smMask);
  }
  for (; i < L; ++i) {
    const int nonGap = (sp[i] != '-');
    ng += nonGap;
    sm += nonGap & (sp[i] == qp[i]);
  }
  nongapOut = ng;
  sameOut = sm;
}

// Universal 256-byte drop-set classifier via nibble-decomposed vpshufb:
// Drop set S = {0x00, 0x09..0x0D, 0x20, 0x2A ('*'), 0x2E ('.'), 0x61..0x7A ('a'..'z')}.
// High nibbles present in S: 0 -> bit0 (0x01), 2 -> bit1 (0x02), 6 -> bit2 (0x04), 7 -> bit3 (0x08).
__attribute__((target("avx2"), optimize("O3"), noinline))
inline size_t appendSeqBytesAvx2(char* dst, const char* src, size_t len) {
  const __m256i lutLo = _mm256_broadcastsi128_si256(_mm_setr_epi8(
      0x0B, 0x0C, 0x0C, 0x0C, 0x0C, 0x0C, 0x0C, 0x0C,
      0x0C, 0x0D, 0x0F, 0x05, 0x05, 0x05, 0x06, 0x04));
  const __m256i lutHi = _mm256_broadcastsi128_si256(_mm_setr_epi8(
      0x01, 0x00, 0x02, 0x00, 0x00, 0x00, 0x04, 0x08,
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00));
  const __m256i m0F = _mm256_set1_epi8(0x0F);
  const __m256i vZero = _mm256_setzero_si256();
  char* out = dst;
  size_t i = 0;
  for (; i + 32 <= len; i += 32) {
    const __m256i v = _mm256_loadu_si256((const __m256i*)(src + i));
    const __m256i lo = _mm256_and_si256(v, m0F);
    const __m256i hi = _mm256_and_si256(_mm256_srli_epi16(v, 4), m0F);
    const __m256i hit = _mm256_and_si256(_mm256_shuffle_epi8(lutLo, lo), _mm256_shuffle_epi8(lutHi, hi));
    const uint32_t keep = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(hit, vZero));
    if (keep == 0xFFFFFFFFu) {
      _mm256_storeu_si256((__m256i*)out, v);
      out += 32;
    } else if (keep) {
      const char* p = src + i;
      uint32_t mLo = keep & 0xFFFFu;
      if (mLo == 0xFFFFu) {
        _mm_storeu_si128((__m128i*)out, _mm256_castsi256_si128(v));
        out += 16;
      } else {
        while (mLo) {
          *out++ = p[__builtin_ctz(mLo)];
          mLo &= mLo - 1u;
        }
      }
      uint32_t mHi = keep >> 16;
      if (mHi == 0xFFFFu) {
        _mm_storeu_si128((__m128i*)out, _mm256_extracti128_si256(v, 1));
        out += 16;
      } else {
        const char* pHi = p + 16;
        while (mHi) {
          *out++ = pHi[__builtin_ctz(mHi)];
          mHi &= mHi - 1u;
        }
      }
    }
  }
  if (i < len) out += appendSeqBytesScalar(out, src + i, len - i);
  return (size_t)(out - dst);
}
#pragma GCC pop_options

#pragma GCC push_options
#pragma GCC target("avx512f,avx512bw")
__attribute__((target("avx512f,avx512bw"), optimize("O3"), noinline))
inline void countRowAvx512(const char* qp, const char* sp, int L, int& nongapOut, int& sameOut) {
  const __m512i vdash = _mm512_set1_epi8('-');
  int ng = 0, sm = 0;
  int i = 0;
  for (; i + 64 <= L; i += 64) {
    const __m512i vs = _mm512_loadu_si512((const void*)(sp + i));
    const __m512i vq = _mm512_loadu_si512((const void*)(qp + i));
    const __mmask64 ngMask = _mm512_cmpneq_epi8_mask(vs, vdash);
    const __mmask64 smMask = _mm512_mask_cmpeq_epi8_mask(ngMask, vs, vq);
    ng += __builtin_popcountll((unsigned long long)ngMask);
    sm += __builtin_popcountll((unsigned long long)smMask);
  }
  if (i + 32 <= L) {
    const __m256i vs = _mm256_loadu_si256((const __m256i*)(sp + i));
    const __m256i vq = _mm256_loadu_si256((const __m256i*)(qp + i));
    const uint32_t gapMask = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(vs, _mm256_set1_epi8('-')));
    const uint32_t eqMask  = (uint32_t)_mm256_movemask_epi8(_mm256_cmpeq_epi8(vs, vq));
    const uint32_t ngMask  = ~gapMask;
    ng += __builtin_popcount(ngMask);
    sm += __builtin_popcount(ngMask & eqMask);
    i += 32;
  }
  for (; i < L; ++i) {
    const int nonGap = (sp[i] != '-');
    ng += nonGap;
    sm += nonGap & (sp[i] == qp[i]);
  }
  nongapOut = ng;
  sameOut = sm;
}

__attribute__((target("avx512f,avx512bw"), optimize("O3"), noinline))
inline size_t appendSeqBytesAvx512Bw(char* dst, const char* src, size_t len) {
  const __m512i lutLo = _mm512_broadcast_i32x4(_mm_setr_epi8(
      0x0B, 0x0C, 0x0C, 0x0C, 0x0C, 0x0C, 0x0C, 0x0C,
      0x0C, 0x0D, 0x0F, 0x05, 0x05, 0x05, 0x06, 0x04));
  const __m512i lutHi = _mm512_broadcast_i32x4(_mm_setr_epi8(
      0x01, 0x00, 0x02, 0x00, 0x00, 0x00, 0x04, 0x08,
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00));
  const __m512i m0F = _mm512_set1_epi8(0x0F);
  char* out = dst;
  size_t i = 0;
  for (; i + 64 <= len; i += 64) {
    const __m512i v = _mm512_loadu_si512((const void*)(src + i));
    const __m512i lo = _mm512_and_si512(v, m0F);
    const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(v, 4), m0F);
    const uint64_t keep = (uint64_t)_mm512_testn_epi8_mask(_mm512_shuffle_epi8(lutLo, lo), _mm512_shuffle_epi8(lutHi, hi));
    if (keep == ~0ULL) {
      _mm512_storeu_si512((void*)out, v);
      out += 64;
    } else if (keep) {
      const char* p = src + i;
      uint64_t m = keep;
      while (m) {
        *out++ = p[__builtin_ctzll(m)];
        m &= m - 1ULL;
      }
    }
  }
  if (i < len) out += appendSeqBytesScalar(out, src + i, len - i);
  return (size_t)(out - dst);
}
#pragma GCC pop_options

#pragma GCC push_options
#pragma GCC target("avx512f,avx512bw,avx512vbmi2")
__attribute__((target("avx512f,avx512bw,avx512vbmi2"), optimize("O3"), noinline))
inline size_t appendSeqBytesAvx512Vbmi2(char* dst, const char* src, size_t len) {
  const __m512i lutLo = _mm512_broadcast_i32x4(_mm_setr_epi8(
      0x0B, 0x0C, 0x0C, 0x0C, 0x0C, 0x0C, 0x0C, 0x0C,
      0x0C, 0x0D, 0x0F, 0x05, 0x05, 0x05, 0x06, 0x04));
  const __m512i lutHi = _mm512_broadcast_i32x4(_mm_setr_epi8(
      0x01, 0x00, 0x02, 0x00, 0x00, 0x00, 0x04, 0x08,
      0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00));
  const __m512i m0F = _mm512_set1_epi8(0x0F);
  char* out = dst;
  size_t i = 0;
  for (; i + 64 <= len; i += 64) {
    const __m512i v = _mm512_loadu_si512((const void*)(src + i));
    const __m512i lo = _mm512_and_si512(v, m0F);
    const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(v, 4), m0F);
    const __mmask64 keep = _mm512_testn_epi8_mask(_mm512_shuffle_epi8(lutLo, lo), _mm512_shuffle_epi8(lutHi, hi));
    if (keep == ~(__mmask64)0) {
      _mm512_storeu_si512((void*)out, v);
      out += 64;
    } else if (keep) {
      _mm512_mask_compressstoreu_epi8((void*)out, keep, v);
      out += __builtin_popcountll((unsigned long long)keep);
    }
  }
  if (i < len) out += appendSeqBytesScalar(out, src + i, len - i);
  return (size_t)(out - dst);
}
#pragma GCC pop_options

inline bool selectHasVbmi2() noexcept {
  static const bool yes = [] {
    __builtin_cpu_init();
    return __builtin_cpu_supports("avx512f") &&
           __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("avx512vbmi2");
  }();
  return yes;
}

inline int selectSimdMode() noexcept {
  static const int mode = [] {
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw")) {
      return __builtin_cpu_supports("avx512vbmi2") ? 3 : 2;
    }
    if (__builtin_cpu_supports("avx2")) return 1;
    return 0;
  }();
  return mode;
}

#else
#define LF_MSAP_SELECT_X86_SIMD 0
inline bool selectHasVbmi2() noexcept { return false; }
inline int selectSimdMode() noexcept { return 0; }
#endif

LF_MSAP_SELECT_O3 inline Alignment readA3mMode(const std::string& path, int mode) {
  if (mode < 0) return readA3mReference(path);
  FILE* fp = std::fopen(path.c_str(), "rb");
  if (!fp) { fprintf(stderr, "cannot read %s\n", path.c_str()); lfExit(1); }

  Alignment a;
  bool inRecord = false, sawHeader = false;
  std::vector<int> lens, cards;
  std::vector<char> rowBuf(4096);
  size_t rowLen = 0;
  std::string cleanLine;

#if LF_MSAP_SELECT_X86_SIMD
  const bool useVbmi2 = (mode >= 3) && selectHasVbmi2();
#endif

  auto appendSeq = [&](const char* p, size_t len) {
    if (len == 0) return;
    if (rowLen + len + 64 > rowBuf.size()) {
      rowBuf.resize(std::max(rowBuf.size() * 2, rowLen + len + 64));
    }
#if LF_MSAP_SELECT_X86_SIMD
    if (mode >= 2) {
      rowLen += useVbmi2 ? appendSeqBytesAvx512Vbmi2(rowBuf.data() + rowLen, p, len)
                         : appendSeqBytesAvx512Bw(rowBuf.data() + rowLen, p, len);
      return;
    }
    if (mode == 1) {
      rowLen += appendSeqBytesAvx2(rowBuf.data() + rowLen, p, len);
      return;
    }
#endif
    rowLen += appendSeqBytesScalar(rowBuf.data() + rowLen, p, len);
  };

  auto flush = [&]() {
    if (!inRecord) return;
    if (!a.rows.empty() && rowLen != a.rows[0].size()) {
      std::fclose(fp);
      fprintf(stderr, "%s: row %zu is %zu columns against the query's %zu\n",
              path.c_str(), a.rows.size(), rowLen, a.rows[0].size());
      lfExit(1);
    }
    a.rows.emplace_back(rowBuf.data(), rowLen);
    rowLen = 0;
  };

  auto processLine = [&](const char* p, size_t len) {
    if (len == 0) return;
    if (p[0] == '>') {
      flush();
      inRecord = true;
      return;
    }
    if (p[0] != '#' && p[0] != '\0') {
      if (!inRecord) return;
      appendSeq(p, len);
      return;
    }
    if (p[0] == '#' && !(a.rows.empty() && !inRecord && !sawHeader)) return;
    // Line begins with '#' (before first record) or '\0': materialize NUL-free, trailing-'\r'-trimmed line
    // to preserve 100% parity with std::getline + std::remove('\0') + pop_back('\r').
    cleanLine.clear();
    cleanLine.reserve(len);
    for (size_t i = 0; i < len; ++i) {
      if (p[i] != '\0') cleanLine.push_back(p[i]);
    }
    if (!cleanLine.empty() && cleanLine.back() == '\r') cleanLine.pop_back();
    if (cleanLine.empty()) return;
    if (cleanLine[0] == '#') {
      if (a.rows.empty() && !inRecord && !sawHeader) {
        sawHeader = true;
        parseA3mPairedHeader(cleanLine.c_str() + 1, lens, cards);
      }
      return;
    }
    if (cleanLine[0] == '>') {
      flush();
      inRecord = true;
      return;
    }
    if (!inRecord) return;
    appendSeq(cleanLine.data(), cleanLine.size());
  };

  std::vector<char> buf(256 * 1024);
  size_t carry = 0;
  for (;;) {
    if (carry == buf.size()) buf.resize(buf.size() * 2);
    const size_t n = std::fread(buf.data() + carry, 1, buf.size() - carry, fp);
    const size_t total = carry + n;
    size_t pos = 0;
    while (pos < total) {
      const void* nl = std::memchr(buf.data() + pos, '\n', total - pos);
      if (!nl) break;
      const size_t end = (size_t)((const char*)nl - buf.data());
      processLine(buf.data() + pos, end - pos);
      pos = end + 1;
    }
    if (n == 0) {
      if (pos < total) processLine(buf.data() + pos, total - pos);
      break;
    }
    carry = total - pos;
    if (carry > 0 && pos > 0) std::memmove(buf.data(), buf.data() + pos, carry);
  }
  flush();
  std::fclose(fp);

  if (a.rows.empty() || a.rows[0].empty()) {
    fprintf(stderr, "%s holds no non-empty query sequence\n", path.c_str());
    lfExit(1);
  }
  finalizeChainBreaks(lens, cards, a.rows[0].size(), a.chainBreaks);
  return a;
}

LF_MSAP_SELECT_O3 inline std::vector<int> filterRowsMode(const std::vector<std::string>& rows,
                                                         RowPercent cov, RowPercent qid, int mode) {
  if (mode < 0) return filterRowsReference(rows, cov, qid);
  if (rows.empty()) return {};
  const int n = (int)rows.size(), L = (int)rows[0].size();
  const std::string& q = rows[0];
  const char* const qp = q.data();
  std::vector<int> keep;
  keep.reserve((size_t)n);
  keep.push_back(0);
  for (int k = 1; k < n; ++k) {
    const std::string& s = rows[k];
    if (s.size() != q.size()) continue;
    int nongap = 0, same = 0;
#if LF_MSAP_SELECT_X86_SIMD
    if (mode >= 2) {
      countRowAvx512(qp, s.data(), L, nongap, same);
    } else if (mode == 1) {
      countRowAvx2(qp, s.data(), L, nongap, same);
    } else {
      countRowScalar(qp, s.data(), L, nongap, same);
    }
#else
    countRowScalar(qp, s.data(), L, nongap, same);
#endif
    if (!cov.accepts(nongap, L) || !qid.accepts(same, std::max(nongap, 1))) continue;
    keep.push_back(k);
  }
  return keep;
}

}  // namespace msap_detail

inline Alignment readA3m(const std::string& path) {
#if LF_MSAP_FAST_SELECT
  return msap_detail::readA3mMode(path, msap_detail::selectSimdMode());
#else
  return msap_detail::readA3mReference(path);
#endif
}

// The rows the greedy stage chooses from: coverage of the query's columns and identity to the query over the row's own
// residues (a query gap a difference), the query always first. The authors' notebook
// (MSA_Pairformer_with_MMseqs2.ipynb) defaults to 70 and 15, the README's example to 70 and 30. hhfilter's -id 90 and
// -diff are left out: measured with the reference model on 5CAJ, 1TIM and 5K9P (Cb contacts, top-L long range against
// the crystal) the reference's subsample reads 0.885 / 0.891 / 0.853 and this one with the greedy stage after it
// 0.858 / 0.895 / 0.813 before exact thresholding, where the alignment's first 512 rows read 0.724 / 0.781 / 0.240 - the
// greedy stage does the selecting, and a redundancy cut before it is quadratic in the depth (10,836 rows of 1TIM's
// 16,469 kept, 134 s in numpy)
inline std::vector<int> filterRows(const std::vector<std::string>& rows, RowPercent cov, RowPercent qid) {
#if LF_MSAP_FAST_SELECT
  return msap_detail::filterRowsMode(rows, cov, qid, msap_detail::selectSimdMode());
#else
  return msap_detail::filterRowsReference(rows, cov, qid);
#endif
}

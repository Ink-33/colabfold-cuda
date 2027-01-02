// Pure-host AVX-512F / AVX2 / Scalar O(T^2) pair & relative-bucket plane builders for ofo::buildCtx,
// and zero-temp-alloc confidence JSON formatters + vectorized paeMin / maxContact / chainScores reductions for
// ofo::writeOfoldConfidences and ofo::graph80::writeOfoldConfidencesCached.
// 100% 0-ULP / byte-identical to the scalar reference implementation.
#pragma once

#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#endif

#include "matrixjson.cuh"
#include "../../cpp/featurise/ptm.h"

#ifndef LF_OFOLD_FAST_HOST
#define LF_OFOLD_FAST_HOST 1
#endif

#if defined(__x86_64__) && !defined(__CUDA_ARCH__) && (defined(__GNUC__) || defined(__clang__))
#if defined(__CUDACC__) && defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 13 && !defined(_AMXTILEINTRIN_H_INCLUDED)
#define _AMXTILEINTRIN_H_INCLUDED 1  // nvcc 12.x does not know GCC 13+ AMX builtins; nothing here uses AMX
#endif
#include <immintrin.h>
#define LF_OFOLD_HOST_X86_SIMD 1
#else
#define LF_OFOLD_HOST_X86_SIMD 0
#endif

#if defined(__GNUC__) && !defined(__clang__)
#define LF_OFOLD_HOST_O3 __attribute__((optimize("O3")))
#define LF_OFOLD_HOST_AVX512_ATTR __attribute__((target("avx512f"), optimize("O3"), noinline))
#define LF_OFOLD_HOST_AVX2_ATTR __attribute__((target("avx2"), optimize("O3"), noinline))
#elif defined(__clang__)
#define LF_OFOLD_HOST_O3
#define LF_OFOLD_HOST_AVX512_ATTR __attribute__((target("avx512f"), noinline))
#define LF_OFOLD_HOST_AVX2_ATTR __attribute__((target("avx2"), noinline))
#else
#define LF_OFOLD_HOST_O3
#define LF_OFOLD_HOST_AVX512_ATTR
#define LF_OFOLD_HOST_AVX2_ATTR
#endif

namespace ofo {
namespace host {

enum class SimdLevel : int {
  Scalar = 0,
  Avx2 = 1,
  Avx512F = 2,
};

inline SimdLevel detectSimdLevel() noexcept {
#if LF_OFOLD_HOST_X86_SIMD
  if (__builtin_cpu_supports("avx512f")) return SimdLevel::Avx512F;
  if (__builtin_cpu_supports("avx2")) return SimdLevel::Avx2;
#endif
  return SimdLevel::Scalar;
}

inline SimdLevel activeSimdLevel() noexcept {
  static const SimdLevel kLevel = detectSimdLevel();
  return kLevel;
}

inline SimdLevel clampSimdLevel(SimdLevel req) noexcept {
  const int avail = static_cast<int>(activeSimdLevel());
  const int want = static_cast<int>(req);
  return static_cast<SimdLevel>(want < avail ? want : avail);
}

// Non-initializing POD buffer compatible with ofo::put(const V&) (value_type, data(), size(), empty()).
// Eliminates hundreds of MB of dead zero-fill memsets before full-plane overwrites in buildCtx, and
// requests 2 MiB transparent huge pages on large (>= 2 MiB) planes to collapse 16k+ 4 KiB page faults / DTLB misses.
template <class T>
struct PodView {
  using value_type = T;
  const T* ptr = nullptr;
  size_t len = 0;
  const T* data() const noexcept { return ptr; }
  size_t size() const noexcept { return len; }
  bool empty() const noexcept { return len == 0; }
};

template <class T>
class PodBuf {
  static_assert(std::is_trivially_copyable<T>::value, "PodBuf requires trivially copyable POD elements");

 public:
  using value_type = T;
  PodBuf() noexcept = default;
  explicit PodBuf(size_t n) : ptr_(allocRaw(n)), size_(n) {}
  ~PodBuf() { std::free(ptr_); }
  PodBuf(const PodBuf&) = delete;
  PodBuf& operator=(const PodBuf&) = delete;
  PodBuf(PodBuf&& o) noexcept : ptr_(o.ptr_), size_(o.size_) {
    o.ptr_ = nullptr;
    o.size_ = 0;
  }
  PodBuf& operator=(PodBuf&& o) noexcept {
    if (this != &o) {
      std::free(ptr_);
      ptr_ = o.ptr_;
      size_ = o.size_;
      o.ptr_ = nullptr;
      o.size_ = 0;
    }
    return *this;
  }
  void reset() noexcept {
    std::free(ptr_);
    ptr_ = nullptr;
    size_ = 0;
  }
  T* data() noexcept { return ptr_; }
  const T* data() const noexcept { return ptr_; }
  size_t size() const noexcept { return size_; }
  bool empty() const noexcept { return size_ == 0; }
  T& operator[](size_t i) noexcept { return ptr_[i]; }
  const T& operator[](size_t i) const noexcept { return ptr_[i]; }
  PodView<T> prefix(size_t n) const noexcept { return PodView<T>{ptr_, n}; }

 private:
  static T* allocRaw(size_t n) {
    if (n == 0) return nullptr;
    const size_t bytes = n * sizeof(T);
    constexpr size_t kHugeAlign = 2u << 20;  // 2 MiB THP boundary
    void* p = nullptr;
    if (bytes >= kHugeAlign && ::posix_memalign(&p, kHugeAlign, bytes) == 0 && p) {
#if defined(__linux__) && defined(MADV_HUGEPAGE)
      (void)::madvise(p, bytes, MADV_HUGEPAGE);
#endif
      return static_cast<T*>(p);
    }
    p = std::malloc(bytes);
    if (!p) throw std::bad_alloc();
    return static_cast<T*>(p);
  }

  T* ptr_ = nullptr;
  size_t size_ = 0;
};

inline constexpr int kInterPair[4][4] = {
    {4, 5, 6, 7},
    {5, 8, 9, 10},
    {6, 9, 11, 12},
    {7, 10, 12, 13},
};

// ============================================================================
// 1. Single-Stream O(T^2) buildCtx Host Pair & Bucket Plane Assembly
// ============================================================================

LF_OFOLD_HOST_O3 inline void fillPairMaskRangeScalar(
    const float* tokMask, int T, int i0, int i1, float* out) noexcept {
  for (int i = i0; i < i1; ++i) {
    const float ti = tokMask[i];
    float* row = out + (size_t)i * (size_t)T;
    for (int j = 0; j < T; ++j) row[j] = ti * tokMask[j];
  }
}

LF_OFOLD_HOST_O3 inline void fillSameChainMaskRangeScalar(
    const float* tokMask, const int* chain, int T, int i0, int i1, float* out) noexcept {
  for (int i = i0; i < i1; ++i) {
    const float ti = tokMask[i];
    const int ci = chain[i];
    float* row = out + (size_t)i * (size_t)T;
    for (int j = 0; j < T; ++j) {
      const float pm = ti * tokMask[j];
      row[j] = (ci == chain[j]) ? pm : 0.f;
    }
  }
}

LF_OFOLD_HOST_O3 inline void fillPairGroupRangeScalar(
    const int* modSafe, const int* chain, int T, int i0, int i1, int* out) noexcept {
  for (int i = i0; i < i1; ++i) {
    const int ci = chain[i];
    const int mi = modSafe[i] & 3;
    const int* lut = kInterPair[mi];
    int* row = out + (size_t)i * (size_t)T;
    for (int j = 0; j < T; ++j) {
      row[j] = (ci == chain[j]) ? mi : lut[modSafe[j] & 3];
    }
  }
}

LF_OFOLD_HOST_O3 inline void fillRelativeBucketsRangeScalar(
    const int* chain, const int* resIdx, const int* entity, const int* tokIdx, const int* sym,
    const int* cyc, bool anyCyc, int T, int i0, int i1, int* bk) noexcept {
  const size_t P = (size_t)T * (size_t)T;
  int* bk0 = bk;
  int* bk1 = bk + P;
  int* bk2 = bk + 2 * P;
  int* bk3 = bk + 3 * P;

  // Plane 0: sc ? clamp(d + 32, 0, 64) : 65 (with cyclic float32 nearbyintf wrap when cyc[j] > 0)
  for (int i = i0; i < i1; ++i) {
    const int ci = chain[i];
    const int ri = resIdx[i];
    int* row = bk0 + (size_t)i * (size_t)T;
    if (!anyCyc) {
      for (int j = 0; j < T; ++j) {
        row[j] = (ci == chain[j]) ? std::clamp(ri - resIdx[j] + 32, 0, 64) : 65;
      }
    } else {
      for (int j = 0; j < T; ++j) {
        if (ci != chain[j]) {
          row[j] = 65;
        } else {
          int d = ri - resIdx[j];
          if (cyc[j] > 0) {
            const float p = (float)cyc[j];
            d = (int)((float)d - p * std::nearbyintf((float)d / p));
          }
          row[j] = std::clamp(d + 32, 0, 64);
        }
      }
    }
  }

  // Plane 1: (sc && sr) ? clamp(tokIdx[i] - tokIdx[j] + 32, 0, 64) : 65
  for (int i = i0; i < i1; ++i) {
    const int ci = chain[i];
    const int ri = resIdx[i];
    const int ti = tokIdx[i];
    int* row = bk1 + (size_t)i * (size_t)T;
    for (int j = 0; j < T; ++j) {
      row[j] = (ci == chain[j] && ri == resIdx[j]) ? std::clamp(ti - tokIdx[j] + 32, 0, 64) : 65;
    }
  }

  // Plane 2: se ? 1 : 0
  for (int i = i0; i < i1; ++i) {
    const int ei = entity[i];
    int* row = bk2 + (size_t)i * (size_t)T;
    for (int j = 0; j < T; ++j) row[j] = (ei == entity[j]) ? 1 : 0;
  }

  // Plane 3: se ? clamp(sym[i] - sym[j] + 2, 0, 4) : 5
  for (int i = i0; i < i1; ++i) {
    const int ei = entity[i];
    const int si = sym[i];
    int* row = bk3 + (size_t)i * (size_t)T;
    for (int j = 0; j < T; ++j) {
      row[j] = (ei == entity[j]) ? std::clamp(si - sym[j] + 2, 0, 4) : 5;
    }
  }
}

#if LF_OFOLD_HOST_X86_SIMD

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC target("avx512f")
#endif

LF_OFOLD_HOST_AVX512_ATTR inline void fillPairMaskRangeAvx512(
    const float* tokMask, int T, int i0, int i1, float* out) noexcept {
  for (int i = i0; i < i1; ++i) {
    const float ti = tokMask[i];
    const __m512 vTi = _mm512_set1_ps(ti);
    float* row = out + (size_t)i * (size_t)T;
    int j = 0;
    for (; j + 16 <= T; j += 16) {
      _mm512_storeu_ps(row + j, _mm512_mul_ps(vTi, _mm512_loadu_ps(tokMask + j)));
    }
    for (; j < T; ++j) row[j] = ti * tokMask[j];
  }
}

LF_OFOLD_HOST_AVX512_ATTR inline void fillSameChainMaskRangeAvx512(
    const float* tokMask, const int* chain, int T, int i0, int i1, float* out) noexcept {
  const __m512 vZero = _mm512_setzero_ps();
  for (int i = i0; i < i1; ++i) {
    const float ti = tokMask[i];
    const int ci = chain[i];
    const __m512 vTi = _mm512_set1_ps(ti);
    const __m512i vCi = _mm512_set1_epi32(ci);
    float* row = out + (size_t)i * (size_t)T;
    int j = 0;
    for (; j + 16 <= T; j += 16) {
      const __mmask16 mSame = _mm512_cmpeq_epi32_mask(vCi, _mm512_loadu_si512((const void*)(chain + j)));
      const __m512 vRes = mSame ? _mm512_maskz_mul_ps(mSame, vTi, _mm512_loadu_ps(tokMask + j)) : vZero;
      _mm512_storeu_ps(row + j, vRes);
    }
    for (; j < T; ++j) {
      const float pm = ti * tokMask[j];
      row[j] = (ci == chain[j]) ? pm : 0.f;
    }
  }
}

LF_OFOLD_HOST_AVX512_ATTR inline void fillPairGroupRangeAvx512(
    const int* modSafe, const int* chain, int T, int i0, int i1, int* out) noexcept {
  const __m512i vMask3 = _mm512_set1_epi32(3);
  for (int i = i0; i < i1; ++i) {
    const int ci = chain[i];
    const int mi = modSafe[i] & 3;
    const int* lut = kInterPair[mi];
    const __m512i vCi = _mm512_set1_epi32(ci);
    const __m512i vMi = _mm512_set1_epi32(mi);
    const __m512i vLut = _mm512_setr_epi32(
        lut[0], lut[1], lut[2], lut[3],
        lut[0], lut[1], lut[2], lut[3],
        lut[0], lut[1], lut[2], lut[3],
        lut[0], lut[1], lut[2], lut[3]);
    int* row = out + (size_t)i * (size_t)T;
    int j = 0;
    for (; j + 16 <= T; j += 16) {
      const __mmask16 mSame = _mm512_cmpeq_epi32_mask(vCi, _mm512_loadu_si512((const void*)(chain + j)));
      __m512i vRes = vMi;
      if (mSame != 0xFFFFu) {
        const __m512i vMj = _mm512_and_si512(_mm512_loadu_si512((const void*)(modSafe + j)), vMask3);
        const __m512i vInter = _mm512_permutexvar_epi32(vMj, vLut);
        vRes = _mm512_mask_mov_epi32(vInter, mSame, vMi);
      }
      _mm512_storeu_si512((void*)(row + j), vRes);
    }
    for (; j < T; ++j) row[j] = (ci == chain[j]) ? mi : lut[modSafe[j] & 3];
  }
}

LF_OFOLD_HOST_AVX512_ATTR inline void fillRelativeBucketsRangeAvx512(
    const int* chain, const int* resIdx, const int* entity, const int* tokIdx, const int* sym,
    const int* cyc, bool anyCyc, int T, int i0, int i1, int* bk) noexcept {
  const size_t P = (size_t)T * (size_t)T;
  int* bk0 = bk;
  int* bk1 = bk + P;
  int* bk2 = bk + 2 * P;
  int* bk3 = bk + 3 * P;

  const __m512i v0 = _mm512_setzero_si512();
  const __m512i v1 = _mm512_set1_epi32(1);
  const __m512i v2 = _mm512_set1_epi32(2);
  const __m512i v4 = _mm512_set1_epi32(4);
  const __m512i v5 = _mm512_set1_epi32(5);
  const __m512i v32 = _mm512_set1_epi32(32);
  const __m512i v64 = _mm512_set1_epi32(64);
  const __m512i v65 = _mm512_set1_epi32(65);

  // Plane 0: sc ? clamp(d + 32, 0, 64) : 65
  for (int i = i0; i < i1; ++i) {
    const int ci = chain[i];
    const int ri = resIdx[i];
    const __m512i vCi = _mm512_set1_epi32(ci);
    const __m512i vRi = _mm512_set1_epi32(ri);
    int* row = bk0 + (size_t)i * (size_t)T;
    int j = 0;
    if (!anyCyc) {
      for (; j + 16 <= T; j += 16) {
        const __mmask16 mSc = _mm512_cmpeq_epi32_mask(vCi, _mm512_loadu_si512((const void*)(chain + j)));
        __m512i vOut = v65;
        if (mSc) {
          const __m512i vD = _mm512_sub_epi32(vRi, _mm512_loadu_si512((const void*)(resIdx + j)));
          const __m512i vR = _mm512_min_epi32(_mm512_max_epi32(_mm512_add_epi32(vD, v32), v0), v64);
          vOut = _mm512_mask_mov_epi32(v65, mSc, vR);
        }
        _mm512_storeu_si512((void*)(row + j), vOut);
      }
      for (; j < T; ++j) {
        row[j] = (ci == chain[j]) ? std::clamp(ri - resIdx[j] + 32, 0, 64) : 65;
      }
    } else {
      for (; j + 16 <= T; j += 16) {
        const __mmask16 mSc = _mm512_cmpeq_epi32_mask(vCi, _mm512_loadu_si512((const void*)(chain + j)));
        __m512i vOut = v65;
        if (mSc) {
          __m512i vD = _mm512_sub_epi32(vRi, _mm512_loadu_si512((const void*)(resIdx + j)));
          const __m512i vCycJ = _mm512_loadu_si512((const void*)(cyc + j));
          const __mmask16 mCyc = _mm512_mask_cmpgt_epi32_mask(mSc, vCycJ, v0);
          if (mCyc) {
            const __m512i vSafeCyc = _mm512_mask_mov_epi32(v1, mCyc, vCycJ);
            const __m512 vFd = _mm512_cvtepi32_ps(vD);
            const __m512 vP = _mm512_cvtepi32_ps(vSafeCyc);
            const __m512 vDiv = _mm512_div_ps(vFd, vP);
            const __m512 vNear = _mm512_roundscale_ps(vDiv, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            const __m512 vProd = _mm512_mul_ps(vP, vNear);
            const __m512 vDiff = _mm512_sub_ps(vFd, vProd);
            vD = _mm512_mask_mov_epi32(vD, mCyc, _mm512_cvttps_epi32(vDiff));
          }
          const __m512i vR = _mm512_min_epi32(_mm512_max_epi32(_mm512_add_epi32(vD, v32), v0), v64);
          vOut = _mm512_mask_mov_epi32(v65, mSc, vR);
        }
        _mm512_storeu_si512((void*)(row + j), vOut);
      }
      for (; j < T; ++j) {
        if (ci != chain[j]) {
          row[j] = 65;
        } else {
          int d = ri - resIdx[j];
          if (cyc[j] > 0) {
            const float p = (float)cyc[j];
            const float near = _mm_cvtss_f32(_mm_round_ss(_mm_setzero_ps(), _mm_set_ss((float)d / p),
                                                          _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
            const float prod = _mm_cvtss_f32(_mm_mul_ss(_mm_set_ss(p), _mm_set_ss(near)));
            const float diff = _mm_cvtss_f32(_mm_sub_ss(_mm_set_ss((float)d), _mm_set_ss(prod)));
            d = (int)diff;
          }
          row[j] = std::clamp(d + 32, 0, 64);
        }
      }
    }
  }

  // Plane 1: (sc && sr) ? clamp(tokIdx[i] - tokIdx[j] + 32, 0, 64) : 65
  for (int i = i0; i < i1; ++i) {
    const int ci = chain[i];
    const int ri = resIdx[i];
    const int ti = tokIdx[i];
    const __m512i vCi = _mm512_set1_epi32(ci);
    const __m512i vRi = _mm512_set1_epi32(ri);
    const __m512i vTi = _mm512_set1_epi32(ti);
    int* row = bk1 + (size_t)i * (size_t)T;
    int j = 0;
    for (; j + 16 <= T; j += 16) {
      const __mmask16 mSc = _mm512_cmpeq_epi32_mask(vCi, _mm512_loadu_si512((const void*)(chain + j)));
      __m512i vOut = v65;
      if (mSc) {
        const __mmask16 mScSr = _mm512_mask_cmpeq_epi32_mask(mSc, vRi, _mm512_loadu_si512((const void*)(resIdx + j)));
        if (mScSr) {
          const __m512i vDt = _mm512_sub_epi32(vTi, _mm512_loadu_si512((const void*)(tokIdx + j)));
          const __m512i vTt = _mm512_min_epi32(_mm512_max_epi32(_mm512_add_epi32(vDt, v32), v0), v64);
          vOut = _mm512_mask_mov_epi32(v65, mScSr, vTt);
        }
      }
      _mm512_storeu_si512((void*)(row + j), vOut);
    }
    for (; j < T; ++j) {
      row[j] = (ci == chain[j] && ri == resIdx[j]) ? std::clamp(ti - tokIdx[j] + 32, 0, 64) : 65;
    }
  }

  // Plane 2: se ? 1 : 0
  for (int i = i0; i < i1; ++i) {
    const int ei = entity[i];
    const __m512i vEi = _mm512_set1_epi32(ei);
    int* row = bk2 + (size_t)i * (size_t)T;
    int j = 0;
    for (; j + 16 <= T; j += 16) {
      const __mmask16 mSe = _mm512_cmpeq_epi32_mask(vEi, _mm512_loadu_si512((const void*)(entity + j)));
      _mm512_storeu_si512((void*)(row + j), _mm512_maskz_mov_epi32(mSe, v1));
    }
    for (; j < T; ++j) row[j] = (ei == entity[j]) ? 1 : 0;
  }

  // Plane 3: se ? clamp(sym[i] - sym[j] + 2, 0, 4) : 5
  for (int i = i0; i < i1; ++i) {
    const int ei = entity[i];
    const int si = sym[i];
    const __m512i vEi = _mm512_set1_epi32(ei);
    const __m512i vSi = _mm512_set1_epi32(si);
    int* row = bk3 + (size_t)i * (size_t)T;
    int j = 0;
    for (; j + 16 <= T; j += 16) {
      const __mmask16 mSe = _mm512_cmpeq_epi32_mask(vEi, _mm512_loadu_si512((const void*)(entity + j)));
      __m512i vOut = v5;
      if (mSe) {
        const __m512i vDs = _mm512_sub_epi32(vSi, _mm512_loadu_si512((const void*)(sym + j)));
        const __m512i vCc = _mm512_min_epi32(_mm512_max_epi32(_mm512_add_epi32(vDs, v2), v0), v4);
        vOut = _mm512_mask_mov_epi32(v5, mSe, vCc);
      }
      _mm512_storeu_si512((void*)(row + j), vOut);
    }
    for (; j < T; ++j) {
      row[j] = (ei == entity[j]) ? std::clamp(si - sym[j] + 2, 0, 4) : 5;
    }
  }
}

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#pragma GCC push_options
#pragma GCC target("avx2")
#endif

LF_OFOLD_HOST_AVX2_ATTR inline void fillPairMaskRangeAvx2(
    const float* tokMask, int T, int i0, int i1, float* out) noexcept {
  for (int i = i0; i < i1; ++i) {
    const float ti = tokMask[i];
    const __m256 vTi = _mm256_set1_ps(ti);
    float* row = out + (size_t)i * (size_t)T;
    int j = 0;
    for (; j + 8 <= T; j += 8) {
      _mm256_storeu_ps(row + j, _mm256_mul_ps(vTi, _mm256_loadu_ps(tokMask + j)));
    }
    for (; j < T; ++j) row[j] = ti * tokMask[j];
  }
}

LF_OFOLD_HOST_AVX2_ATTR inline void fillSameChainMaskRangeAvx2(
    const float* tokMask, const int* chain, int T, int i0, int i1, float* out) noexcept {
  const __m256 vZero = _mm256_setzero_ps();
  for (int i = i0; i < i1; ++i) {
    const float ti = tokMask[i];
    const int ci = chain[i];
    const __m256 vTi = _mm256_set1_ps(ti);
    const __m256i vCi = _mm256_set1_epi32(ci);
    float* row = out + (size_t)i * (size_t)T;
    int j = 0;
    for (; j + 8 <= T; j += 8) {
      const __m256i mSame = _mm256_cmpeq_epi32(vCi, _mm256_loadu_si256((const __m256i*)(chain + j)));
      __m256 vRes = vZero;
      if (!_mm256_testz_si256(mSame, mSame)) {
        const __m256 vPm = _mm256_mul_ps(vTi, _mm256_loadu_ps(tokMask + j));
        vRes = _mm256_and_ps(_mm256_castsi256_ps(mSame), vPm);
      }
      _mm256_storeu_ps(row + j, vRes);
    }
    for (; j < T; ++j) {
      const float pm = ti * tokMask[j];
      row[j] = (ci == chain[j]) ? pm : 0.f;
    }
  }
}

LF_OFOLD_HOST_AVX2_ATTR inline void fillPairGroupRangeAvx2(
    const int* modSafe, const int* chain, int T, int i0, int i1, int* out) noexcept {
  const __m256i vMask3 = _mm256_set1_epi32(3);
  for (int i = i0; i < i1; ++i) {
    const int ci = chain[i];
    const int mi = modSafe[i] & 3;
    const int* lut = kInterPair[mi];
    const __m256i vCi = _mm256_set1_epi32(ci);
    const __m256i vMi = _mm256_set1_epi32(mi);
    const __m256i vLut = _mm256_setr_epi32(lut[0], lut[1], lut[2], lut[3], lut[0], lut[1], lut[2], lut[3]);
    int* row = out + (size_t)i * (size_t)T;
    int j = 0;
    for (; j + 8 <= T; j += 8) {
      const __m256i mSame = _mm256_cmpeq_epi32(vCi, _mm256_loadu_si256((const __m256i*)(chain + j)));
      __m256i vRes = vMi;
      if (_mm256_movemask_epi8(mSame) != -1) {
        const __m256i vMj = _mm256_and_si256(_mm256_loadu_si256((const __m256i*)(modSafe + j)), vMask3);
        const __m256i vInter = _mm256_permutevar8x32_epi32(vLut, vMj);
        vRes = _mm256_blendv_epi8(vInter, vMi, mSame);
      }
      _mm256_storeu_si256((__m256i*)(row + j), vRes);
    }
    for (; j < T; ++j) row[j] = (ci == chain[j]) ? mi : lut[modSafe[j] & 3];
  }
}

LF_OFOLD_HOST_AVX2_ATTR inline void fillRelativeBucketsRangeAvx2(
    const int* chain, const int* resIdx, const int* entity, const int* tokIdx, const int* sym,
    const int* cyc, bool anyCyc, int T, int i0, int i1, int* bk) noexcept {
  const size_t P = (size_t)T * (size_t)T;
  int* bk0 = bk;
  int* bk1 = bk + P;
  int* bk2 = bk + 2 * P;
  int* bk3 = bk + 3 * P;

  const __m256i v0 = _mm256_setzero_si256();
  const __m256i v1 = _mm256_set1_epi32(1);
  const __m256i v2 = _mm256_set1_epi32(2);
  const __m256i v4 = _mm256_set1_epi32(4);
  const __m256i v5 = _mm256_set1_epi32(5);
  const __m256i v32 = _mm256_set1_epi32(32);
  const __m256i v64 = _mm256_set1_epi32(64);
  const __m256i v65 = _mm256_set1_epi32(65);

  // Plane 0: sc ? clamp(d + 32, 0, 64) : 65
  for (int i = i0; i < i1; ++i) {
    const int ci = chain[i];
    const int ri = resIdx[i];
    const __m256i vCi = _mm256_set1_epi32(ci);
    const __m256i vRi = _mm256_set1_epi32(ri);
    int* row = bk0 + (size_t)i * (size_t)T;
    int j = 0;
    if (!anyCyc) {
      for (; j + 8 <= T; j += 8) {
        const __m256i mSc = _mm256_cmpeq_epi32(vCi, _mm256_loadu_si256((const __m256i*)(chain + j)));
        __m256i vOut = v65;
        if (!_mm256_testz_si256(mSc, mSc)) {
          const __m256i vD = _mm256_sub_epi32(vRi, _mm256_loadu_si256((const __m256i*)(resIdx + j)));
          const __m256i vR = _mm256_min_epi32(_mm256_max_epi32(_mm256_add_epi32(vD, v32), v0), v64);
          vOut = _mm256_blendv_epi8(v65, vR, mSc);
        }
        _mm256_storeu_si256((__m256i*)(row + j), vOut);
      }
      for (; j < T; ++j) {
        row[j] = (ci == chain[j]) ? std::clamp(ri - resIdx[j] + 32, 0, 64) : 65;
      }
    } else {
      for (; j + 8 <= T; j += 8) {
        const __m256i mSc = _mm256_cmpeq_epi32(vCi, _mm256_loadu_si256((const __m256i*)(chain + j)));
        __m256i vOut = v65;
        if (!_mm256_testz_si256(mSc, mSc)) {
          __m256i vD = _mm256_sub_epi32(vRi, _mm256_loadu_si256((const __m256i*)(resIdx + j)));
          const __m256i vCycJ = _mm256_loadu_si256((const __m256i*)(cyc + j));
          const __m256i mCyc = _mm256_and_si256(mSc, _mm256_cmpgt_epi32(vCycJ, v0));
          if (!_mm256_testz_si256(mCyc, mCyc)) {
            const __m256i vSafeCyc = _mm256_blendv_epi8(v1, vCycJ, mCyc);
            const __m256 vFd = _mm256_cvtepi32_ps(vD);
            const __m256 vP = _mm256_cvtepi32_ps(vSafeCyc);
            const __m256 vDiv = _mm256_div_ps(vFd, vP);
            const __m256 vNear = _mm256_round_ps(vDiv, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
            const __m256 vProd = _mm256_mul_ps(vP, vNear);
            const __m256 vDiff = _mm256_sub_ps(vFd, vProd);
            vD = _mm256_blendv_epi8(vD, _mm256_cvttps_epi32(vDiff), mCyc);
          }
          const __m256i vR = _mm256_min_epi32(_mm256_max_epi32(_mm256_add_epi32(vD, v32), v0), v64);
          vOut = _mm256_blendv_epi8(v65, vR, mSc);
        }
        _mm256_storeu_si256((__m256i*)(row + j), vOut);
      }
      for (; j < T; ++j) {
        if (ci != chain[j]) {
          row[j] = 65;
        } else {
          int d = ri - resIdx[j];
          if (cyc[j] > 0) {
            const float p = (float)cyc[j];
            const float near = _mm_cvtss_f32(_mm_round_ss(_mm_setzero_ps(), _mm_set_ss((float)d / p),
                                                          _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
            const float prod = _mm_cvtss_f32(_mm_mul_ss(_mm_set_ss(p), _mm_set_ss(near)));
            const float diff = _mm_cvtss_f32(_mm_sub_ss(_mm_set_ss((float)d), _mm_set_ss(prod)));
            d = (int)diff;
          }
          row[j] = std::clamp(d + 32, 0, 64);
        }
      }
    }
  }

  // Plane 1: (sc && sr) ? clamp(tokIdx[i] - tokIdx[j] + 32, 0, 64) : 65
  for (int i = i0; i < i1; ++i) {
    const int ci = chain[i];
    const int ri = resIdx[i];
    const int ti = tokIdx[i];
    const __m256i vCi = _mm256_set1_epi32(ci);
    const __m256i vRi = _mm256_set1_epi32(ri);
    const __m256i vTi = _mm256_set1_epi32(ti);
    int* row = bk1 + (size_t)i * (size_t)T;
    int j = 0;
    for (; j + 8 <= T; j += 8) {
      const __m256i mSc = _mm256_cmpeq_epi32(vCi, _mm256_loadu_si256((const __m256i*)(chain + j)));
      __m256i vOut = v65;
      if (!_mm256_testz_si256(mSc, mSc)) {
        const __m256i mScSr = _mm256_and_si256(mSc, _mm256_cmpeq_epi32(vRi, _mm256_loadu_si256((const __m256i*)(resIdx + j))));
        if (!_mm256_testz_si256(mScSr, mScSr)) {
          const __m256i vDt = _mm256_sub_epi32(vTi, _mm256_loadu_si256((const __m256i*)(tokIdx + j)));
          const __m256i vTt = _mm256_min_epi32(_mm256_max_epi32(_mm256_add_epi32(vDt, v32), v0), v64);
          vOut = _mm256_blendv_epi8(v65, vTt, mScSr);
        }
      }
      _mm256_storeu_si256((__m256i*)(row + j), vOut);
    }
    for (; j < T; ++j) {
      row[j] = (ci == chain[j] && ri == resIdx[j]) ? std::clamp(ti - tokIdx[j] + 32, 0, 64) : 65;
    }
  }

  // Plane 2: se ? 1 : 0
  for (int i = i0; i < i1; ++i) {
    const int ei = entity[i];
    const __m256i vEi = _mm256_set1_epi32(ei);
    int* row = bk2 + (size_t)i * (size_t)T;
    int j = 0;
    for (; j + 8 <= T; j += 8) {
      const __m256i mSe = _mm256_cmpeq_epi32(vEi, _mm256_loadu_si256((const __m256i*)(entity + j)));
      _mm256_storeu_si256((__m256i*)(row + j), _mm256_srli_epi32(mSe, 31));
    }
    for (; j < T; ++j) row[j] = (ei == entity[j]) ? 1 : 0;
  }

  // Plane 3: se ? clamp(sym[i] - sym[j] + 2, 0, 4) : 5
  for (int i = i0; i < i1; ++i) {
    const int ei = entity[i];
    const int si = sym[i];
    const __m256i vEi = _mm256_set1_epi32(ei);
    const __m256i vSi = _mm256_set1_epi32(si);
    int* row = bk3 + (size_t)i * (size_t)T;
    int j = 0;
    for (; j + 8 <= T; j += 8) {
      const __m256i mSe = _mm256_cmpeq_epi32(vEi, _mm256_loadu_si256((const __m256i*)(entity + j)));
      __m256i vOut = v5;
      if (!_mm256_testz_si256(mSe, mSe)) {
        const __m256i vDs = _mm256_sub_epi32(vSi, _mm256_loadu_si256((const __m256i*)(sym + j)));
        const __m256i vCc = _mm256_min_epi32(_mm256_max_epi32(_mm256_add_epi32(vDs, v2), v0), v4);
        vOut = _mm256_blendv_epi8(v5, vCc, mSe);
      }
      _mm256_storeu_si256((__m256i*)(row + j), vOut);
    }
    for (; j < T; ++j) {
      row[j] = (ei == entity[j]) ? std::clamp(si - sym[j] + 2, 0, 4) : 5;
    }
  }
}

// 8-row transposed AVX2 left-to-right IEEE-754 double accumulator (nvcc-safe twin of ptm::detail::accumSpan8Avx2).
LF_OFOLD_HOST_AVX2_ATTR inline void accumSpan8DoubleAvx2(
    const float* const p[8], int len, double acc[8]) noexcept {
  __m256d a0 = _mm256_loadu_pd(acc);
  __m256d a1 = _mm256_loadu_pd(acc + 4);
  const float *p0 = p[0], *p1 = p[1], *p2 = p[2], *p3 = p[3];
  const float *p4 = p[4], *p5 = p[5], *p6 = p[6], *p7 = p[7];
  int j = 0;
  for (; j + 4 <= len; j += 4) {
    const __m128 r0 = _mm_loadu_ps(p0 + j), r1 = _mm_loadu_ps(p1 + j);
    const __m128 r2 = _mm_loadu_ps(p2 + j), r3 = _mm_loadu_ps(p3 + j);
    const __m128 t0 = _mm_unpacklo_ps(r0, r1), t1 = _mm_unpackhi_ps(r0, r1);
    const __m128 t2 = _mm_unpacklo_ps(r2, r3), t3 = _mm_unpackhi_ps(r2, r3);
    const __m128 c0 = _mm_movelh_ps(t0, t2), c1 = _mm_movehl_ps(t2, t0);
    const __m128 c2 = _mm_movelh_ps(t1, t3), c3 = _mm_movehl_ps(t3, t1);

    const __m128 q0 = _mm_loadu_ps(p4 + j), q1 = _mm_loadu_ps(p5 + j);
    const __m128 q2 = _mm_loadu_ps(p6 + j), q3 = _mm_loadu_ps(p7 + j);
    const __m128 u0 = _mm_unpacklo_ps(q0, q1), u1 = _mm_unpackhi_ps(q0, q1);
    const __m128 u2 = _mm_unpacklo_ps(q2, q3), u3 = _mm_unpackhi_ps(q2, q3);
    const __m128 d0 = _mm_movelh_ps(u0, u2), d1 = _mm_movehl_ps(u2, u0);
    const __m128 d2 = _mm_movelh_ps(u1, u3), d3 = _mm_movehl_ps(u3, u1);

    a0 = _mm256_add_pd(a0, _mm256_cvtps_pd(c0));
    a1 = _mm256_add_pd(a1, _mm256_cvtps_pd(d0));
    a0 = _mm256_add_pd(a0, _mm256_cvtps_pd(c1));
    a1 = _mm256_add_pd(a1, _mm256_cvtps_pd(d1));
    a0 = _mm256_add_pd(a0, _mm256_cvtps_pd(c2));
    a1 = _mm256_add_pd(a1, _mm256_cvtps_pd(d2));
    a0 = _mm256_add_pd(a0, _mm256_cvtps_pd(c3));
    a1 = _mm256_add_pd(a1, _mm256_cvtps_pd(d3));
  }
  _mm256_storeu_pd(acc, a0);
  _mm256_storeu_pd(acc + 4, a1);
  for (; j < len; ++j) {
    acc[0] += (double)p0[j]; acc[1] += (double)p1[j]; acc[2] += (double)p2[j]; acc[3] += (double)p3[j];
    acc[4] += (double)p4[j]; acc[5] += (double)p5[j]; acc[6] += (double)p6[j]; acc[7] += (double)p7[j];
  }
}

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif

#endif  // LF_OFOLD_HOST_X86_SIMD

inline int planeThreads(int T) {
  const size_t P = (size_t)T * (size_t)T;
  return P >= 2097152 ? matrixjson::hostThreads(P, 1048576) : 1;
}

inline void fillPairMask(const float* tokMask, int T, float* out, SimdLevel req = activeSimdLevel()) {
  if (T <= 0) return;
  const SimdLevel lvl = clampSimdLevel(req);
  matrixjson::forRanges(T, planeThreads(T), [&](int, int i0, int i1) {
#if LF_OFOLD_HOST_X86_SIMD
    if (lvl == SimdLevel::Avx512F) { fillPairMaskRangeAvx512(tokMask, T, i0, i1, out); return; }
    if (lvl == SimdLevel::Avx2) { fillPairMaskRangeAvx2(tokMask, T, i0, i1, out); return; }
#else
    (void)lvl;
#endif
    fillPairMaskRangeScalar(tokMask, T, i0, i1, out);
  });
}

inline void fillSameChainMask(
    const float* tokMask, const int* chain, int T, float* out, SimdLevel req = activeSimdLevel()) {
  if (T <= 0) return;
  const SimdLevel lvl = clampSimdLevel(req);
  matrixjson::forRanges(T, planeThreads(T), [&](int, int i0, int i1) {
#if LF_OFOLD_HOST_X86_SIMD
    if (lvl == SimdLevel::Avx512F) { fillSameChainMaskRangeAvx512(tokMask, chain, T, i0, i1, out); return; }
    if (lvl == SimdLevel::Avx2) { fillSameChainMaskRangeAvx2(tokMask, chain, T, i0, i1, out); return; }
#else
    (void)lvl;
#endif
    fillSameChainMaskRangeScalar(tokMask, chain, T, i0, i1, out);
  });
}

inline void fillPairGroup(
    const int* modSafe, const int* chain, int T, int* out, SimdLevel req = activeSimdLevel()) {
  if (T <= 0) return;
  const SimdLevel lvl = clampSimdLevel(req);
  matrixjson::forRanges(T, planeThreads(T), [&](int, int i0, int i1) {
#if LF_OFOLD_HOST_X86_SIMD
    if (lvl == SimdLevel::Avx512F) { fillPairGroupRangeAvx512(modSafe, chain, T, i0, i1, out); return; }
    if (lvl == SimdLevel::Avx2) { fillPairGroupRangeAvx2(modSafe, chain, T, i0, i1, out); return; }
#else
    (void)lvl;
#endif
    fillPairGroupRangeScalar(modSafe, chain, T, i0, i1, out);
  });
}

inline void fillRelativeBuckets(
    const int* chain, const int* resIdx, const int* entity, const int* tokIdx, const int* sym,
    const int* cyc, size_t cycLen, int T, int* bk, SimdLevel req = activeSimdLevel()) {
  if (T <= 0) return;
  bool anyCyc = false;
  if (cyc && cycLen >= (size_t)T) {
    for (int j = 0; j < T; ++j) {
      if (cyc[j] > 0) { anyCyc = true; break; }
    }
  }
  const SimdLevel lvl = clampSimdLevel(req);
  matrixjson::forRanges(T, planeThreads(T), [&](int, int i0, int i1) {
#if LF_OFOLD_HOST_X86_SIMD
    if (lvl == SimdLevel::Avx512F) {
      fillRelativeBucketsRangeAvx512(chain, resIdx, entity, tokIdx, sym, cyc, anyCyc, T, i0, i1, bk);
      return;
    }
    if (lvl == SimdLevel::Avx2) {
      fillRelativeBucketsRangeAvx2(chain, resIdx, entity, tokIdx, sym, cyc, anyCyc, T, i0, i1, bk);
      return;
    }
#else
    (void)lvl;
#endif
    fillRelativeBucketsRangeScalar(chain, resIdx, entity, tokIdx, sym, cyc, anyCyc, T, i0, i1, bk);
  });
}

// ============================================================================
// 2. Vectorized O(T^2) paeMin, maxContact & chainScores Reductions
// ============================================================================

struct ChainSpan {
  int chain;
  int beg;
  int end;
  bool monoRes;  // single contiguous span for this chain AND non-decreasing resIdx
};

inline std::vector<ChainSpan> buildChainSpans(const int* chainOf, const int* resIdx, int T, int nc) {
  std::vector<ChainSpan> spans;
  if (T <= 0 || nc <= 0) return spans;
  spans.reserve((size_t)std::min(nc, T) + 4);
  std::vector<int> counts((size_t)nc, 0);
  for (int j = 0; j < T;) {
    const int c = chainOf[j];
    if (c < 0 || c >= nc) {
      ++j;
      continue;
    }
    int end = j + 1;
    bool mono = (resIdx != nullptr);
    while (end < T && chainOf[end] == c) {
      if (mono && resIdx[end] < resIdx[end - 1]) mono = false;
      ++end;
    }
    counts[(size_t)c]++;
    spans.push_back({c, j, end, mono});
    j = end;
  }
  for (auto& sp : spans) {
    if (counts[(size_t)sp.chain] != 1) sp.monoRes = false;
  }
  return spans;
}

LF_OFOLD_HOST_O3 inline void updatePaeMinSpanScalar(
    const float* row, int k0, int k1, double& curMin) noexcept {
  double mn = curMin;
  for (int k = k0; k < k1; ++k) {
    const double v = (double)row[k];
    if (v < mn) mn = v;
  }
  curMin = mn;
}

LF_OFOLD_HOST_O3 inline void updateMaxContactSpanScalar(
    const float* row, int k0, int k1, double* maxContact, uint8_t* resetByNan,
    int nc, int a, int b) noexcept {
  const size_t ab = (size_t)a * (size_t)nc + (size_t)b;
  const size_t ba = (size_t)b * (size_t)nc + (size_t)a;
  double m = maxContact[ab];
  uint8_t rst = resetByNan ? resetByNan[ab] : 0;
  for (int k = k0; k < k1; ++k) {
    const double v = (double)row[k];
    if (std::isnan(v)) rst = 1;
    if (!(m >= v)) m = v;
  }
  maxContact[ab] = m;
  maxContact[ba] = m;
  if (resetByNan) {
    resetByNan[ab] = rst;
    resetByNan[ba] = rst;
  }
}

#if LF_OFOLD_HOST_X86_SIMD

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC push_options
#pragma GCC target("avx512f")
#endif

LF_OFOLD_HOST_AVX512_ATTR inline void updatePaeMinSpanAvx512(
    const float* row, int k0, int k1, double& curMin) noexcept {
  __m512 vAcc = _mm512_set1_ps(INFINITY);
  int k = k0;
  for (; k + 16 <= k1; k += 16) {
    // Operand order (src1=vRow, src2=vAcc): if vRow is NaN, (NaN < vAcc) is false -> keeps non-NaN vAcc.
    vAcc = _mm512_min_ps(_mm512_loadu_ps(row + k), vAcc);
  }
  const __m256 lo256 = _mm512_castps512_ps256(vAcc);
  const __m256 hi256 = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(vAcc), 1));
  const __m256 m256 = _mm256_min_ps(lo256, hi256);
  const __m128 lo128 = _mm256_castps256_ps128(m256);
  const __m128 hi128 = _mm256_extractf128_ps(m256, 1);
  __m128 m128 = _mm_min_ps(lo128, hi128);
  m128 = _mm_min_ps(m128, _mm_movehl_ps(m128, m128));
  m128 = _mm_min_ss(m128, _mm_shuffle_ps(m128, m128, 1));
  float m = _mm_cvtss_f32(m128);
  for (; k < k1; ++k) {
    const float v = row[k];
    if (v < m) m = v;
  }
  if (m == 0.0f) {
    if (curMin > 0.0) updatePaeMinSpanScalar(row, k0, k1, curMin);
  } else if ((double)m < curMin) {
    curMin = (double)m;
  }
}

LF_OFOLD_HOST_AVX512_ATTR inline void updateMaxContactSpanAvx512(
    const float* row, int k0, int k1, double* maxContact, uint8_t* resetByNan,
    int nc, int a, int b) noexcept {
  if (k0 >= k1) return;
  __m512 vAcc = _mm512_set1_ps(-INFINITY);
  __mmask16 anyNan = 0;
  int k = k0;
  for (; k + 16 <= k1; k += 16) {
    const __m512 v = _mm512_loadu_ps(row + k);
    anyNan |= _mm512_cmp_ps_mask(v, v, _CMP_UNORD_Q);
    vAcc = _mm512_max_ps(v, vAcc);
  }
  if (anyNan) {
    updateMaxContactSpanScalar(row, k0, k1, maxContact, resetByNan, nc, a, b);
    return;
  }
  const __m256 lo256 = _mm512_castps512_ps256(vAcc);
  const __m256 hi256 = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(vAcc), 1));
  const __m256 m256 = _mm256_max_ps(lo256, hi256);
  const __m128 lo128 = _mm256_castps256_ps128(m256);
  const __m128 hi128 = _mm256_extractf128_ps(m256, 1);
  __m128 m128 = _mm_max_ps(lo128, hi128);
  m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
  m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
  float m = _mm_cvtss_f32(m128);
  for (; k < k1; ++k) {
    const float v = row[k];
    if (std::isnan(v)) {
      updateMaxContactSpanScalar(row, k0, k1, maxContact, resetByNan, nc, a, b);
      return;
    }
    if (v > m) m = v;
  }
  double& dstAB = maxContact[(size_t)a * (size_t)nc + (size_t)b];
  if (m == 0.0f) {
    if (std::isnan(dstAB) || dstAB < 0.0) {
      updateMaxContactSpanScalar(row, k0, k1, maxContact, resetByNan, nc, a, b);
    }
  } else {
    const double dm = (double)m;
    if (!(dstAB >= dm)) {
      dstAB = dm;
      maxContact[(size_t)b * (size_t)nc + (size_t)a] = dm;
    }
  }
}

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#pragma GCC push_options
#pragma GCC target("avx2")
#endif

LF_OFOLD_HOST_AVX2_ATTR inline void updatePaeMinSpanAvx2(
    const float* row, int k0, int k1, double& curMin) noexcept {
  __m256 vAcc = _mm256_set1_ps(INFINITY);
  int k = k0;
  for (; k + 8 <= k1; k += 8) {
    vAcc = _mm256_min_ps(_mm256_loadu_ps(row + k), vAcc);
  }
  const __m128 lo128 = _mm256_castps256_ps128(vAcc);
  const __m128 hi128 = _mm256_extractf128_ps(vAcc, 1);
  __m128 m128 = _mm_min_ps(lo128, hi128);
  m128 = _mm_min_ps(m128, _mm_movehl_ps(m128, m128));
  m128 = _mm_min_ss(m128, _mm_shuffle_ps(m128, m128, 1));
  float m = _mm_cvtss_f32(m128);
  for (; k < k1; ++k) {
    const float v = row[k];
    if (v < m) m = v;
  }
  if (m == 0.0f) {
    if (curMin > 0.0) updatePaeMinSpanScalar(row, k0, k1, curMin);
  } else if ((double)m < curMin) {
    curMin = (double)m;
  }
}

LF_OFOLD_HOST_AVX2_ATTR inline void updateMaxContactSpanAvx2(
    const float* row, int k0, int k1, double* maxContact, uint8_t* resetByNan,
    int nc, int a, int b) noexcept {
  if (k0 >= k1) return;
  __m256 vAcc = _mm256_set1_ps(-INFINITY);
  __m256 vUnord = _mm256_setzero_ps();
  int k = k0;
  for (; k + 8 <= k1; k += 8) {
    const __m256 v = _mm256_loadu_ps(row + k);
    vUnord = _mm256_or_ps(vUnord, _mm256_cmp_ps(v, v, _CMP_UNORD_Q));
    vAcc = _mm256_max_ps(v, vAcc);
  }
  if (_mm256_movemask_ps(vUnord) != 0) {
    updateMaxContactSpanScalar(row, k0, k1, maxContact, resetByNan, nc, a, b);
    return;
  }
  const __m128 lo128 = _mm256_castps256_ps128(vAcc);
  const __m128 hi128 = _mm256_extractf128_ps(vAcc, 1);
  __m128 m128 = _mm_max_ps(lo128, hi128);
  m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
  m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
  float m = _mm_cvtss_f32(m128);
  for (; k < k1; ++k) {
    const float v = row[k];
    if (std::isnan(v)) {
      updateMaxContactSpanScalar(row, k0, k1, maxContact, resetByNan, nc, a, b);
      return;
    }
    if (v > m) m = v;
  }
  double& dstAB = maxContact[(size_t)a * (size_t)nc + (size_t)b];
  if (m == 0.0f) {
    if (std::isnan(dstAB) || dstAB < 0.0) {
      updateMaxContactSpanScalar(row, k0, k1, maxContact, resetByNan, nc, a, b);
    }
  } else {
    const double dm = (double)m;
    if (!(dstAB >= dm)) {
      dstAB = dm;
      maxContact[(size_t)b * (size_t)nc + (size_t)a] = dm;
    }
  }
}

#if defined(__GNUC__) && !defined(__clang__)
#pragma GCC pop_options
#endif

#endif  // LF_OFOLD_HOST_X86_SIMD

LF_OFOLD_HOST_O3 inline void reducePaeMinRange(
    const float* pae, const int* chainOf, const char* hasFrame, int T, int nc,
    int i0, int i1, const std::vector<ChainSpan>& spans, bool useSpans, SimdLevel lvl,
    double* outMin) noexcept {
  if (!useSpans) {
    for (int i = i0; i < i1; ++i) {
      const int a = chainOf[i];
      if (a < 0 || a >= nc || !hasFrame[i]) continue;
      const float* prow = pae + (size_t)i * (size_t)T;
      double* aRow = outMin + (size_t)a * (size_t)nc;
      for (int k = 0; k < T; ++k) {
        const int b = chainOf[k];
        if (b < 0 || b >= nc) continue;
        const double v = (double)prow[k];
        if (v < aRow[b]) aRow[b] = v;
      }
    }
    return;
  }

  for (int i = i0; i < i1; ++i) {
    const int a = chainOf[i];
    if (a < 0 || a >= nc || !hasFrame[i]) continue;
    const float* prow = pae + (size_t)i * (size_t)T;
    double* aRow = outMin + (size_t)a * (size_t)nc;
    for (const auto& sp : spans) {
#if LF_OFOLD_HOST_X86_SIMD
      if (lvl == SimdLevel::Avx512F) {
        updatePaeMinSpanAvx512(prow, sp.beg, sp.end, aRow[sp.chain]);
      } else {
        updatePaeMinSpanAvx2(prow, sp.beg, sp.end, aRow[sp.chain]);
      }
#else
      (void)lvl;
      updatePaeMinSpanScalar(prow, sp.beg, sp.end, aRow[sp.chain]);
#endif
    }
  }
}

LF_OFOLD_HOST_O3 inline std::vector<double> computePaeMin(
    const float* pae, const int* chainOf, const char* hasFrame, int T, int nc,
    const std::vector<ChainSpan>* preSpans = nullptr,
    SimdLevel req = activeSimdLevel()) {
  const size_t nn = (size_t)nc * (size_t)nc;
  std::vector<double> paeMin(nn, INFINITY);
  if (T <= 0 || nc <= 0) return paeMin;

  std::vector<ChainSpan> ownedSpans;
  const std::vector<ChainSpan>& spans = preSpans ? *preSpans : (ownedSpans = buildChainSpans(chainOf, nullptr, T, nc));
  if (spans.empty()) return paeMin;

  const SimdLevel lvl = clampSimdLevel(req);
  const bool useSpans = (lvl != SimdLevel::Scalar) && ((int)spans.size() <= 64 || (int)spans.size() <= T / 8);
  const size_t P = (size_t)T * (size_t)T;
  const int parts = (nn <= 4096 && P >= 8388608) ? matrixjson::hostThreads(P, 4194304) : 1;

  if (parts <= 1) {
    reducePaeMinRange(pae, chainOf, hasFrame, T, nc, 0, T, spans, useSpans, lvl, paeMin.data());
    return paeMin;
  }

  std::vector<std::vector<double>> partMin((size_t)parts, std::vector<double>(nn, INFINITY));
  matrixjson::forRanges(T, parts, [&](int p, int i0, int i1) {
    reducePaeMinRange(pae, chainOf, hasFrame, T, nc, i0, i1, spans, useSpans, lvl, partMin[(size_t)p].data());
  });
  paeMin = std::move(partMin[0]);
  for (int p = 1; p < parts; ++p) {
    const double* src = partMin[(size_t)p].data();
    for (size_t q = 0; q < nn; ++q) {
      if (src[q] < paeMin[q]) paeMin[q] = src[q];
    }
  }
  return paeMin;
}

LF_OFOLD_HOST_O3 inline void reduceMaxContactRange(
    const float* contact, const int* chainOf, const int* resIdx, int T, int nc,
    int i0, int i1, const std::vector<ChainSpan>& spans, bool useSpans, SimdLevel lvl,
    double* outMax, uint8_t* resetByNan) noexcept {
  if (!useSpans) {
    for (int i = i0; i < i1; ++i) {
      const int a = chainOf[i];
      if (a < 0 || a >= nc) continue;
      const int ri = resIdx[i];
      const float* crow = contact + (size_t)i * (size_t)T;
      for (int k = i + 1; k < T; ++k) {
        const int b = chainOf[k];
        if (b < 0 || b >= nc || (a == b && std::abs(ri - resIdx[k]) <= 6)) continue;
        const size_t ab = (size_t)a * (size_t)nc + (size_t)b;
        const size_t ba = (size_t)b * (size_t)nc + (size_t)a;
        const double v = (double)crow[k];
        if (resetByNan && std::isnan(v)) {
          resetByNan[ab] = 1;
          resetByNan[ba] = 1;
        }
        double& m = outMax[ab];
        if (!(m >= v)) {
          m = v;
          outMax[ba] = v;
        }
      }
    }
    return;
  }

  for (int i = i0; i < i1; ++i) {
    const int a = chainOf[i];
    if (a < 0 || a >= nc) continue;
    const int ri = resIdx[i];
    const float* crow = contact + (size_t)i * (size_t)T;
    for (const auto& sp : spans) {
      if (sp.end <= i + 1) continue;
      int k0 = std::max(sp.beg, i + 1);
      const int k1 = sp.end;
      if (sp.chain == a) {
        if (sp.monoRes) {
          while (k0 < k1 && resIdx[k0] - ri <= 6) ++k0;
          if (k0 >= k1) continue;
        } else {
          const size_t aa = (size_t)a * (size_t)nc + (size_t)a;
          double m = outMax[aa];
          uint8_t rst = resetByNan ? resetByNan[aa] : 0;
          for (int k = k0; k < k1; ++k) {
            if (std::abs(ri - resIdx[k]) <= 6) continue;
            const double v = (double)crow[k];
            if (std::isnan(v)) rst = 1;
            if (!(m >= v)) m = v;
          }
          outMax[aa] = m;
          if (resetByNan) resetByNan[aa] = rst;
          continue;
        }
      }
#if LF_OFOLD_HOST_X86_SIMD
      if (lvl == SimdLevel::Avx512F) {
        updateMaxContactSpanAvx512(crow, k0, k1, outMax, resetByNan, nc, a, sp.chain);
      } else {
        updateMaxContactSpanAvx2(crow, k0, k1, outMax, resetByNan, nc, a, sp.chain);
      }
#else
      (void)lvl;
      updateMaxContactSpanScalar(crow, k0, k1, outMax, resetByNan, nc, a, sp.chain);
#endif
    }
  }
}

LF_OFOLD_HOST_O3 inline std::vector<double> computeMaxContact(
    const float* contact, const int* chainOf, const int* resIdx, int T, int nc,
    const std::vector<ChainSpan>* preSpans = nullptr,
    SimdLevel req = activeSimdLevel()) {
  const size_t nn = (size_t)nc * (size_t)nc;
  std::vector<double> maxContact(nn, NAN);
  if (T <= 0 || nc <= 0) return maxContact;

  std::vector<ChainSpan> ownedSpans;
  const std::vector<ChainSpan>& spans = preSpans ? *preSpans : (ownedSpans = buildChainSpans(chainOf, resIdx, T, nc));
  if (spans.empty()) return maxContact;

  const SimdLevel lvl = clampSimdLevel(req);
  const bool useSpans = (lvl != SimdLevel::Scalar) && ((int)spans.size() <= 64 || (int)spans.size() <= T / 8);
  const int threads = (nn <= 4096) ? planeThreads(T) : 1;

  if (threads <= 1) {
    reduceMaxContactRange(contact, chainOf, resIdx, T, nc, 0, T, spans, useSpans, lvl, maxContact.data(), nullptr);
    return maxContact;
  }

  // Dynamic work-stealing over fine row chunks balances the upper-triangle k > i load.
  const int chunks = std::min(T, threads * 4);
  std::vector<std::vector<double>> partMax((size_t)chunks, std::vector<double>(nn, NAN));
  std::vector<std::vector<uint8_t>> partReset((size_t)chunks, std::vector<uint8_t>(nn, 0));
  matrixjson::forRanges(T, chunks, [&](int p, int i0, int i1) {
    reduceMaxContactRange(
        contact, chainOf, resIdx, T, nc, i0, i1, spans, useSpans, lvl,
        partMax[(size_t)p].data(), partReset[(size_t)p].data());
  });
  maxContact = std::move(partMax[0]);
  for (int p = 1; p < chunks; ++p) {
    const double* srcM = partMax[(size_t)p].data();
    const uint8_t* srcR = partReset[(size_t)p].data();
    for (size_t q = 0; q < nn; ++q) {
      if (srcR[q]) {
        maxContact[q] = srcM[q];
      } else if (!std::isnan(srcM[q])) {
        if (!(maxContact[q] >= srcM[q])) maxContact[q] = srcM[q];
      }
    }
  }
  return maxContact;
}

// Parallel + nvcc-safe AVX2 exact twin of ptm::chainScores(term, T, L, frame):
// accumulates each anchor row's per-chain sum in exact left-to-right IEEE-754 double order,
// then calls ptm::reduceRows (0-ULP identical to ptm::chainScores).
LF_OFOLD_HOST_O3 inline ptm::Chains computeChainScoresCudaFast(
    const float* term, int T, const ptm::Layout& L, const char* frame,
    SimdLevel req = activeSimdLevel()) {
  const int nc = L.nc();
  if (T < 64 || nc <= 0) return ptm::chainScores(term, T, L, frame);
  const int parts = planeThreads(T);
  const SimdLevel lvl = clampSimdLevel(req);
  const auto spans = ptm::detail::chainSpans(L.of.data(), T, nc, L.count.data());
  if (spans.empty() || (spans.size() > (size_t)T / 2 && T >= 16)) {
    return ptm::chainScores(term, T, L, frame);
  }
  std::vector<double> rows((size_t)T * (size_t)nc, 0.0);
  matrixjson::forRanges(T, parts, [&](int, int i0, int i1) {
    int batch[8];
    int nb = 0;
    auto flush8 = [&]() {
#if LF_OFOLD_HOST_X86_SIMD
      if (lvl != SimdLevel::Scalar) {
        for (const auto& sp : spans) {
          const int c = sp.chain, beg = sp.beg, len = sp.end - beg;
          const float* ptrs[8] = {
              term + (size_t)batch[0] * (size_t)T + beg, term + (size_t)batch[1] * (size_t)T + beg,
              term + (size_t)batch[2] * (size_t)T + beg, term + (size_t)batch[3] * (size_t)T + beg,
              term + (size_t)batch[4] * (size_t)T + beg, term + (size_t)batch[5] * (size_t)T + beg,
              term + (size_t)batch[6] * (size_t)T + beg, term + (size_t)batch[7] * (size_t)T + beg,
          };
          double acc[8] = {
              rows[(size_t)batch[0] * (size_t)nc + c], rows[(size_t)batch[1] * (size_t)nc + c],
              rows[(size_t)batch[2] * (size_t)nc + c], rows[(size_t)batch[3] * (size_t)nc + c],
              rows[(size_t)batch[4] * (size_t)nc + c], rows[(size_t)batch[5] * (size_t)nc + c],
              rows[(size_t)batch[6] * (size_t)nc + c], rows[(size_t)batch[7] * (size_t)nc + c],
          };
          accumSpan8DoubleAvx2(ptrs, len, acc);
          for (int k = 0; k < 8; ++k) rows[(size_t)batch[k] * (size_t)nc + c] = acc[k];
        }
        return;
      }
#else
      (void)lvl;
#endif
      for (int k = 0; k < 8; ++k) {
        const float* row = term + (size_t)batch[k] * (size_t)T;
        double* dst = rows.data() + (size_t)batch[k] * (size_t)nc;
        for (const auto& sp : spans) {
          double acc = dst[sp.chain];
          for (int j = sp.beg; j < sp.end; ++j) acc += (double)row[j];
          dst[sp.chain] = acc;
        }
      }
    };

    for (int i = i0; i < i1; ++i) {
      const int a = L.of[i];
      if (a < 0 || a >= nc || (frame && !frame[i])) continue;
      batch[nb++] = i;
      if (nb == 8) {
        flush8();
        nb = 0;
      }
    }
    for (int k = 0; k < nb; ++k) {
      const float* row = term + (size_t)batch[k] * (size_t)T;
      double* dst = rows.data() + (size_t)batch[k] * (size_t)nc;
      for (const auto& sp : spans) {
        double acc = dst[sp.chain];
        for (int j = sp.beg; j < sp.end; ++j) acc += (double)row[j];
        dst[sp.chain] = acc;
      }
    }
  });
  return ptm::reduceRows(rows.data(), T, L, frame);
}

LF_OFOLD_HOST_O3 inline ptm::Chains computeChainScoresFast(
    const float* term, int T, const ptm::Layout& L, const char* frame,
    SimdLevel req = activeSimdLevel()) {
#if defined(__CUDACC__)
  return computeChainScoresCudaFast(term, T, L, frame, req);
#else
  (void)req;
  return ptm::chainScores(term, T, L, frame);
#endif
}

// ============================================================================
// 3. Zero-Temp-Alloc JSON Number / Array / Confidence File Formatters
// ============================================================================

// Byte-for-byte identical to std::to_chars(b, e, fv, std::chars_format::fixed, 2) across all IEEE-754 floats
// (verified exhaustively across all 1.12B binary32 floats in [0.0f, 99.99f) + signed zero / NaN / Inf / negatives).
LF_OFOLD_HOST_O3 inline char* appendToCharsFixed2Field(
    char* out, float v, const matrixjson::Fields& fields) noexcept {
  if (v >= 0.f && v < 99.99f && !std::signbit(v)) {
    const double x = (double)v * 100.0;
    unsigned q = (unsigned)(x + 0.5);
    q -= (q - x == 0.5) & (q & 1u);
    const unsigned skip = q < 1000u;
    std::memcpy(out, fields.text[q] + skip, 7);
    return out + 7 - skip;
  }
  out = std::to_chars(out, out + 64, v, std::chars_format::fixed, 2).ptr;
  *out++ = ',';
  *out++ = ' ';
  return out;
}

template <class AtomVec>
LF_OFOLD_HOST_O3 inline void appendAtomPlddtsFromAtoms(
    std::string& dst, const AtomVec& atoms, const float* plddt) {
  const size_t n = atoms.size();
  if (n == 0) return;
  const matrixjson::Fields& fields = matrixjson::fieldsTable();
  char buf[8192];
  char* out = buf;
  for (size_t k = 0; k < n; ++k) {
    if (out - buf > (int)sizeof(buf) - 72) {
      dst.append(buf, out);
      out = buf;
    }
    out = appendToCharsFixed2Field(out, plddt[atoms[k].slot], fields);
  }
  if (out - buf >= 2) dst.append(buf, out - 2);
}

LF_OFOLD_HOST_O3 inline void appendAtomPlddtsFromSlots(
    std::string& dst, const size_t* slots, size_t n, const float* plddt) {
  if (n == 0) return;
  const matrixjson::Fields& fields = matrixjson::fieldsTable();
  char buf[8192];
  char* out = buf;
  for (size_t k = 0; k < n; ++k) {
    if (out - buf > (int)sizeof(buf) - 72) {
      dst.append(buf, out);
      out = buf;
    }
    out = appendToCharsFixed2Field(out, plddt[slots[k]], fields);
  }
  if (out - buf >= 2) dst.append(buf, out - 2);
}

template <class AtomVec>
inline void buildAtomChainPrefix(std::string& dst, const AtomVec& atoms) {
  dst.clear();
  dst.reserve(atoms.size() * 6 + 48);
  dst.append("{\"atom_chain_ids\": [", 20);
  for (size_t k = 0; k < atoms.size(); ++k) {
    if (k) dst.append(", \"", 3);
    else dst.push_back('"');
    dst.append(atoms[k].chain);
    dst.push_back('"');
  }
  dst.append("],\n \"atom_plddts\": [", 20);
}

template <class JsonArr>
inline void buildConfidencesTail(std::string& tail, const JsonArr& ids, const JsonArr& res, int T) {
  tail.clear();
  tail.reserve((size_t)T * 12 + 64);
  tail.append(",\n \"token_chain_ids\": [", 23);
  for (int i = 0; i < T; ++i) {
    if (i) tail.append(", \"", 3);
    else tail.push_back('"');
    tail.append(ids[(size_t)i].str);
    tail.push_back('"');
  }
  tail.append("],\n \"token_res_ids\": [", 22);
  char buf[8192];
  char* out = buf;
  for (int i = 0; i < T; ++i) {
    if (out - buf > (int)sizeof(buf) - 32) {
      tail.append(buf, out);
      out = buf;
    }
    if (i) {
      *out++ = ',';
      *out++ = ' ';
    }
    out = std::to_chars(out, out + 16, (int)res[(size_t)i].num).ptr;
  }
  if (out != buf) tail.append(buf, out);
  tail.append("]}\n", 3);
}

// Byte-for-byte identical to:
//   if (std::isfinite(v)) snprintf(b, sizeof b, "%.2f", v); else "null";
// across all IEEE-754 doubles (including -0.0 -> "-0.00", half-way ties via snprintf fallback, NaN/Inf -> "null").
LF_OFOLD_HOST_O3 inline void appendSummaryNum(
    std::string& dst, double v, const matrixjson::Fields& fields) {
  if (!std::isfinite(v)) {
    dst.append("null", 4);
    return;
  }
  const bool neg = std::signbit(v);
  const double a = std::fabs(v);
  if (a < 99.99) {
    const double scaled = a * 100.0;
    const double fl = std::floor(scaled);
    const double rem = scaled - fl;
    if (std::fabs(rem - 0.5) > 1e-5) {
      const unsigned q = (unsigned)fl + (rem > 0.5 ? 1u : 0u);
      if (q < 10000u) {
        if (neg) dst.push_back('-');
        const unsigned skip = q < 1000u;
        dst.append(fields.text[q] + skip, 5 - skip);
        return;
      }
    }
  }
  char b[64];
  const int n = std::snprintf(b, sizeof b, "%.2f", v);
  if (n > 0) dst.append(b, std::min<size_t>((size_t)n, sizeof(b) - 1));
}

inline void appendSummaryList(
    std::string& dst, const std::vector<double>& v, const matrixjson::Fields& fields) {
  dst.push_back('[');
  for (size_t a = 0; a < v.size(); ++a) {
    if (a) dst.append(", ", 2);
    appendSummaryNum(dst, v[a], fields);
  }
  dst.push_back(']');
}

inline void appendSummaryMat(
    std::string& dst, const std::vector<double>& v, int nc, const matrixjson::Fields& fields) {
  dst.push_back('[');
  for (int a = 0; a < nc; ++a) {
    if (a) dst.append(", [", 3);
    else dst.push_back('[');
    for (int b = 0; b < nc; ++b) {
      if (b) dst.append(", ", 2);
      appendSummaryNum(dst, v[(size_t)a * (size_t)nc + (size_t)b], fields);
    }
    dst.push_back(']');
  }
  dst.push_back(']');
}

template <class ScoresT>
inline void buildSummaryJson(
    std::string& s, int nc, const std::vector<std::string>& chainIds,
    const ptm::Chains& cs, const std::vector<double>& maxContact,
    const std::vector<double>& chainPl, const std::vector<double>& paeMin,
    const ScoresT& r) {
  const matrixjson::Fields& fields = matrixjson::fieldsTable();
  s.clear();
  s.reserve((size_t)nc * (size_t)nc * 24 + (size_t)nc * 32 + 512);
  s.append("{\n  \"chain_ids\": [", 18);
  for (int a = 0; a < nc; ++a) {
    if (a) s.append(", \"", 3);
    else s.push_back('"');
    s.append(chainIds[(size_t)a]);
    s.push_back('"');
  }
  s.append("],\n  \"chain_pair_iptm\": ", 24);
  appendSummaryMat(s, cs.pair, nc, fields);
  s.append(",\n  \"chain_pair_max_contact\": ", 30);
  appendSummaryMat(s, maxContact, nc, fields);
  s.append(",\n  \"chain_plddt\": ", 19);
  appendSummaryList(s, chainPl, fields);
  s.append(",\n  \"chain_ptm\": ", 17);
  appendSummaryList(s, cs.ptm, fields);
  s.append(",\n", 2);
  if (nc > 1) {
    s.append("  \"chain_iptm\": ", 16);
    appendSummaryList(s, cs.iptm, fields);
    s.append(",\n", 2);
  }
  s.append("  \"chain_pair_pae_min\": ", 24);
  appendSummaryMat(s, paeMin, nc, fields);
  s.append(",\n", 2);
  if (std::isfinite(r.iptm)) {
    s.append("  \"iptm\": ", 10);
    appendSummaryNum(s, r.iptm, fields);
    s.append(",\n", 2);
  }
  char tailBuf[256];
  const int tn = std::snprintf(
      tailBuf, sizeof tailBuf,
      "  \"ptm\": %.2f,\n  \"ranking_score\": %.2f,\n  \"fraction_disordered\": %.2f,\n  \"has_clash\": %.1f,\n  \"mean_plddt\": %.2f\n}\n",
      r.ptm, r.ranking, r.ss.disordered, r.ss.clash ? 1.0 : 0.0, r.meanPlddt);
  if (tn > 0) s.append(tailBuf, std::min<size_t>((size_t)tn, sizeof(tailBuf) - 1));
}

// Per-fold precomputed atom metadata & chain spans for ConfTextCache / writeOfoldConfidencesCached.
struct ConfFastMeta {
  std::string atomChainPrefix;
  std::vector<size_t> atomSlots;
  std::vector<int> atomChainIdx;
  std::vector<ChainSpan> spans;
};

template <class HostT, class OutT, class CacheT, class MatrixTextFn>
inline void buildConfTextCacheFast(
    CacheT& tc, ConfFastMeta& meta, const HostT& h, const OutT& o,
    MatrixTextFn&& matrixTextFn, SimdLevel req = activeSimdLevel()) {
  const int T = h.T;
  tc.order.clear();
  tc.order.reserve((size_t)T);
  for (const auto& v : o.ref.get("tokens")->arr) tc.order.push_back((int)v.num);
  tc.contactText = matrixTextFn(o.contact, tc.order);

  const auto& ids = o.ref.get("token_chain_ids")->arr;
  const auto& res = o.ref.get("token_res_ids")->arr;
  buildConfidencesTail(tc.tail, ids, res, T);

  tc.nc = o.L.nc();
  tc.chainIds.assign((size_t)tc.nc, std::string{});
  for (int t = 0; t < T; ++t) {
    const int c = o.L.of[tc.order[(size_t)t]];
    if (c >= 0) tc.chainIds[(size_t)c] = ids[(size_t)t].str;
  }

  buildAtomChainPrefix(meta.atomChainPrefix, o.atoms);
  const size_t na = o.atoms.size();
  meta.atomSlots.resize(na);
  meta.atomChainIdx.resize(na);
  for (size_t idx = 0; idx < na; ++idx) {
    const size_t slot = o.atoms[idx].slot;
    meta.atomSlots[idx] = slot;
    meta.atomChainIdx[idx] = o.L.of[h.atomTok[slot]];
  }
  meta.spans = buildChainSpans(o.L.of.data(), h.resIdx.data(), T, tc.nc);
  tc.maxContact = computeMaxContact(
      o.contact.data(), o.L.of.data(), h.resIdx.data(), T, tc.nc, &meta.spans, req);
}

template <class HostT, class OutT, class ScoresT, class MatrixTextFn, class OpenFn, class CloseFn>
inline void writeOfoldConfidencesFast(
    const std::string& stem, const HostT& h, const OutT& o, const ScoresT& r,
    MatrixTextFn&& matrixTextFn, OpenFn&& openFn, CloseFn&& closeFn,
    SimdLevel req = activeSimdLevel()) {
  const int T = h.T;
  std::vector<int> order;
  const auto& tokArr = o.ref.get("tokens")->arr;
  order.reserve(tokArr.size());
  for (const auto& v : tokArr) order.push_back((int)v.num);
  const auto& ids = o.ref.get("token_chain_ids")->arr;
  const auto& res = o.ref.get("token_res_ids")->arr;

  const auto contactPieces = matrixTextFn(o.contact, order);
  const auto paePieces = matrixTextFn(r.pae, order);

  std::string head;
  buildAtomChainPrefix(head, o.atoms);
  head.reserve(head.size() + o.atoms.size() * 8 + 32);
  appendAtomPlddtsFromAtoms(head, o.atoms, r.plddt.data());
  head.append("],\n \"contact_probs\": ", 21);

  std::string tail;
  buildConfidencesTail(tail, ids, res, T);

  const std::string confPath = stem + "_confidences.json";
  FILE* f = openFn(confPath);
  std::fwrite(head.data(), 1, head.size(), f);
  for (const auto& piece : contactPieces) std::fwrite(piece.data(), 1, piece.size(), f);
  static constexpr char kMid[] = ",\n \"pae\": ";
  std::fwrite(kMid, 1, sizeof(kMid) - 1, f);
  for (const auto& piece : paePieces) std::fwrite(piece.data(), 1, piece.size(), f);
  std::fwrite(tail.data(), 1, tail.size(), f);
  closeFn(f, confPath);

  const int nc = o.L.nc();
  std::vector<std::string> cid((size_t)nc);
  for (int t = 0; t < T; ++t) {
    const int c = o.L.of[order[(size_t)t]];
    if (c >= 0) cid[(size_t)c] = ids[(size_t)t].str;
  }
  const ptm::Chains cs = computeChainScoresFast(r.term.data(), T, o.L, o.frame.data(), req);

  std::vector<double> chainPl((size_t)nc, 0.0), cnt((size_t)nc, 0.0);
  for (const auto& a : o.atoms) {
    const int t = h.atomTok[a.slot], k = o.L.of[t];
    if (k >= 0) {
      chainPl[(size_t)k] += r.plddt[a.slot];
      cnt[(size_t)k] += 1.0;
    }
  }
  for (int k = 0; k < nc; ++k) chainPl[(size_t)k] = cnt[(size_t)k] ? chainPl[(size_t)k] / cnt[(size_t)k] : NAN;

  const std::vector<ChainSpan> spans = buildChainSpans(o.L.of.data(), h.resIdx.data(), T, nc);
  const std::vector<double> paeMin = computePaeMin(
      r.pae.data(), o.L.of.data(), o.frame.data(), T, nc, &spans, req);
  const std::vector<double> maxContact = computeMaxContact(
      o.contact.data(), o.L.of.data(), h.resIdx.data(), T, nc, &spans, req);

  std::string summary;
  buildSummaryJson(summary, nc, cid, cs, maxContact, chainPl, paeMin, r);

  const std::string sumPath = stem + "_summary_confidences.json";
  f = openFn(sumPath);
  std::fwrite(summary.data(), 1, summary.size(), f);
  closeFn(f, sumPath);
}

template <class HostT, class OutT, class ScoresT, class CacheT, class MatrixTextFn, class OpenFn, class CloseFn>
inline void writeOfoldConfidencesCachedFast(
    const std::string& stem, const HostT& h, const OutT& o, const ScoresT& r,
    const CacheT& tc, const ConfFastMeta& meta,
    MatrixTextFn&& matrixTextFn, OpenFn&& openFn, CloseFn&& closeFn,
    SimdLevel req = activeSimdLevel()) {
  const int T = h.T;
  const auto paePieces = matrixTextFn(r.pae, tc.order);

  std::string head;
  const size_t na = o.atoms.size();
  if (!meta.atomChainPrefix.empty()) {
    head.reserve(meta.atomChainPrefix.size() + na * 8 + 32);
    head.append(meta.atomChainPrefix);
  } else {
    buildAtomChainPrefix(head, o.atoms);
    head.reserve(head.size() + na * 8 + 32);
  }
  if (meta.atomSlots.size() == na) {
    appendAtomPlddtsFromSlots(head, meta.atomSlots.data(), na, r.plddt.data());
  } else {
    appendAtomPlddtsFromAtoms(head, o.atoms, r.plddt.data());
  }
  head.append("],\n \"contact_probs\": ", 21);

  const std::string confPath = stem + "_confidences.json";
  FILE* f = openFn(confPath);
  std::fwrite(head.data(), 1, head.size(), f);
  for (const auto& piece : tc.contactText) std::fwrite(piece.data(), 1, piece.size(), f);
  static constexpr char kMid[] = ",\n \"pae\": ";
  std::fwrite(kMid, 1, sizeof(kMid) - 1, f);
  for (const auto& piece : paePieces) std::fwrite(piece.data(), 1, piece.size(), f);
  std::fwrite(tc.tail.data(), 1, tc.tail.size(), f);
  closeFn(f, confPath);

  const int nc = tc.nc;
  const ptm::Chains cs = computeChainScoresFast(r.term.data(), T, o.L, o.frame.data(), req);

  std::vector<double> chainPl((size_t)nc, 0.0), cnt((size_t)nc, 0.0);
  if (meta.atomSlots.size() == na && meta.atomChainIdx.size() == na) {
    for (size_t idx = 0; idx < na; ++idx) {
      const int k = meta.atomChainIdx[idx];
      if (k >= 0) {
        chainPl[(size_t)k] += r.plddt[meta.atomSlots[idx]];
        cnt[(size_t)k] += 1.0;
      }
    }
  } else {
    for (const auto& a : o.atoms) {
      const int t = h.atomTok[a.slot], k = o.L.of[t];
      if (k >= 0) {
        chainPl[(size_t)k] += r.plddt[a.slot];
        cnt[(size_t)k] += 1.0;
      }
    }
  }
  for (int k = 0; k < nc; ++k) chainPl[(size_t)k] = cnt[(size_t)k] ? chainPl[(size_t)k] / cnt[(size_t)k] : NAN;

  const std::vector<ChainSpan>* preSpans = meta.spans.empty() ? nullptr : &meta.spans;
  const std::vector<double> paeMin = computePaeMin(
      r.pae.data(), o.L.of.data(), o.frame.data(), T, nc, preSpans, req);

  std::string summary;
  buildSummaryJson(summary, nc, tc.chainIds, cs, tc.maxContact, chainPl, paeMin, r);

  const std::string sumPath = stem + "_summary_confidences.json";
  f = openFn(sumPath);
  std::fwrite(summary.data(), 1, summary.size(), f);
  closeFn(f, sumPath);
}

}  // namespace host
}  // namespace ofo

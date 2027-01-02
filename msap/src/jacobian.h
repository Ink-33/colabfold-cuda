// MSA Pairformer's host categorical Jacobian -> contact map (jac_to_con(J, symm_before=False, symm_after=True)):
// J [L][K][L][20] centred along each axis in turn in-place, Frobenius norm over the 20 amino acids, symmetrised,
// diagonal zeroed, APC, diagonal zeroed again. Pure host C++17, 0-ULP bit-exact with the scalar reference on both
// the returned float [L*L] contact map and the centred in-place double [L*K*L*20] Jacobian tensor.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#ifndef LF_MSAP_FAST_JACOBIAN
#define LF_MSAP_FAST_JACOBIAN 1
#endif

#if defined(__x86_64__) && !defined(__CUDA_ARCH__)
#if defined(__CUDACC__) && defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 13 && !defined(_AMXTILEINTRIN_H_INCLUDED)
#define _AMXTILEINTRIN_H_INCLUDED 1      // (nvcc 12.4 does not know the builtins of GCC 13.4's AMX header; nothing here uses AMX)
#endif
#include <immintrin.h>
#endif

#if defined(__GNUC__) && !defined(__clang__)
#define LF_MSAP_JAC_NO_FMA __attribute__((optimize("O3,fp-contract=off")))
#else
#define LF_MSAP_JAC_NO_FMA
#endif

namespace msap_detail {

constexpr size_t kJacTile = 2048;

LF_MSAP_JAC_NO_FMA inline std::vector<float> jacobianSymApc(std::vector<double>& c, int L) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  for (double& v : c) v = std::sqrt(v);
  std::vector<double> sym((size_t)L * (size_t)L);
  for (int i = 0; i < L; ++i)
    for (int j = 0; j < L; ++j)
      sym[(size_t)i * (size_t)L + (size_t)j] = c[(size_t)i * (size_t)L + (size_t)j] + c[(size_t)j * (size_t)L + (size_t)i];
  for (int i = 0; i < L; ++i) sym[(size_t)i * (size_t)L + (size_t)i] = 0.0;
  std::vector<double> row((size_t)L, 0.0);
  double total = 0.0;
  for (int i = 0; i < L; ++i) {
    for (int j = 0; j < L; ++j) {
      const double v = sym[(size_t)i * (size_t)L + (size_t)j];
      row[(size_t)i] += v;
      total += v;
    }
  }
  std::vector<float> out((size_t)L * (size_t)L);
  for (int i = 0; i < L; ++i) {
    for (int j = 0; j < L; ++j) {
      out[(size_t)i * (size_t)L + (size_t)j] =
          (i == j || total == 0.0) ? 0.f : (float)(sym[(size_t)i * (size_t)L + (size_t)j] - row[(size_t)i] * row[(size_t)j] / total);
    }
  }
  return out;
}

// Original un-tiled 9-pass reference implementation (used when LF_MSAP_FAST_JACOBIAN == 0 and in parity tests).
LF_MSAP_JAC_NO_FMA inline std::vector<float> jacobianContactsReference(std::vector<double>& X, int L, int K) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  if (L <= 0) return {};
  if (K <= 0) return std::vector<float>((size_t)L * (size_t)L, 0.f);
  const size_t A = 20;
  auto at = [&](size_t i, size_t k, size_t j, size_t a) -> double& { return X[((i * (size_t)K + k) * (size_t)L + j) * A + a]; };
  const size_t dims[4] = { (size_t)L, (size_t)K, (size_t)L, A };
  for (int ax = 0; ax < 4; ++ax) {
    if (dims[ax] <= 1) continue;
    std::vector<double> mean(X.size() / dims[ax], 0.0);
    auto key = [&](size_t i, size_t k, size_t j, size_t a) {
      size_t idx[4] = { i, k, j, a }, r = 0;
      for (int d = 0; d < 4; ++d) if (d != ax) r = r * dims[d] + idx[d];
      return r;
    };
    for (size_t i = 0; i < dims[0]; ++i) for (size_t k = 0; k < dims[1]; ++k) for (size_t j = 0; j < dims[2]; ++j)
      for (size_t a = 0; a < A; ++a) mean[key(i, k, j, a)] += at(i, k, j, a);
    for (double& v : mean) v /= dims[ax];
    for (size_t i = 0; i < dims[0]; ++i) for (size_t k = 0; k < dims[1]; ++k) for (size_t j = 0; j < dims[2]; ++j)
      for (size_t a = 0; a < A; ++a) at(i, k, j, a) -= mean[key(i, k, j, a)];
  }
  std::vector<double> c((size_t)L * (size_t)L, 0.0);
  for (size_t i = 0; i < (size_t)L; ++i) for (size_t k = 0; k < (size_t)K; ++k) for (size_t j = 0; j < (size_t)L; ++j)
    for (size_t a = 0; a < A; ++a) { double v = at(i, k, j, a); c[i * (size_t)L + j] += v * v; }
  return jacobianSymApc(c, L);
}

// Cache-tiled, zero-mean-heap-alloc, outer-i/k fused scalar implementation (0-ULP identical to reference).
LF_MSAP_JAC_NO_FMA inline std::vector<float> jacobianContactsScalar(std::vector<double>& X, int L, int K) {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
  if (L <= 0) return {};
  if (K <= 0) return std::vector<float>((size_t)L * (size_t)L, 0.f);
  const size_t Lu = (size_t)L, Ku = (size_t)K, A = 20;
  double* const xp = X.data();
  alignas(64) double meanTile[kJacTile];

  // ax = 0: mean over i = 0..L-1 for contiguous m in [0, K*L*20)
  if (Lu > 1) {
    const size_t M = Ku * Lu * A;
    const double dL = (double)Lu;
    for (size_t m0 = 0; m0 < M; m0 += kJacTile) {
      const size_t len = std::min(kJacTile, M - m0);
      for (size_t t = 0; t < len; ++t) meanTile[t] = 0.0;
      for (size_t i = 0; i < Lu; ++i) {
        const double* row = xp + i * M + m0;
        for (size_t t = 0; t < len; ++t) meanTile[t] += row[t];
      }
      for (size_t t = 0; t < len; ++t) meanTile[t] /= dL;
      for (size_t i = 0; i < Lu; ++i) {
        double* row = xp + i * M + m0;
        for (size_t t = 0; t < len; ++t) row[t] -= meanTile[t];
      }
    }
  }

  // Outer-i loop fuses ax = 1 -> ax = 2 -> ax = 3 + Frobenius while slice i / (i, k) stays cache-resident.
  std::vector<double> c(Lu * Lu, 0.0);
  double* const cp = c.data();
  const size_t N = Lu * A;
  const double dK = (double)Ku;
  const double dL = (double)Lu;

  for (size_t i = 0; i < Lu; ++i) {
    double* const ibase = xp + i * Ku * N;

    // ax = 1: mean over k = 0..K-1 across contiguous n in [0, L*20)
    if (Ku > 1) {
      for (size_t n0 = 0; n0 < N; n0 += kJacTile) {
        const size_t len = std::min(kJacTile, N - n0);
        for (size_t t = 0; t < len; ++t) meanTile[t] = 0.0;
        for (size_t k = 0; k < Ku; ++k) {
          const double* row = ibase + k * N + n0;
          for (size_t t = 0; t < len; ++t) meanTile[t] += row[t];
        }
        for (size_t t = 0; t < len; ++t) meanTile[t] /= dK;
        for (size_t k = 0; k < Ku; ++k) {
          double* row = ibase + k * N + n0;
          for (size_t t = 0; t < len; ++t) row[t] -= meanTile[t];
        }
      }
    }

    double* const ci = cp + i * Lu;
    for (size_t k = 0; k < Ku; ++k) {
      double* const base = ibase + k * N;

      // ax = 2: mean over j = 0..L-1 across a = 0..19
      if (Lu > 1) {
        double m[20] = {};
        for (size_t j = 0; j < Lu; ++j) {
          const double* row = base + j * A;
          for (size_t a = 0; a < A; ++a) m[a] += row[a];
        }
        for (size_t a = 0; a < A; ++a) m[a] /= dL;
        for (size_t j = 0; j < Lu; ++j) {
          double* row = base + j * A;
          for (size_t a = 0; a < A; ++a) row[a] -= m[a];
        }
      }

      // Fused ax = 3 (mean over a = 0..19) + Frobenius accumulation into c[i*L + j]
      for (size_t j = 0; j < Lu; ++j) {
        double* const p = base + j * A;
        double s = 0.0;
        for (size_t a = 0; a < A; ++a) s += p[a];
        const double mu = s / 20.0;
        double acc = ci[j];
        for (size_t a = 0; a < A; ++a) {
          const double v = p[a] - mu;
          p[a] = v;
          acc += v * v;
        }
        ci[j] = acc;
      }
    }
  }
  return jacobianSymApc(c, L);
}

#if defined(__x86_64__) && !defined(__CUDA_ARCH__) && defined(__GNUC__) && !defined(__clang__)
#define LF_MSAP_JAC_X86_SIMD 1

#pragma GCC push_options
#pragma GCC target("avx2")
__attribute__((target("avx2"), optimize("O3,fp-contract=off"), always_inline))
inline void transpose4x4Pd(__m256d& r0, __m256d& r1, __m256d& r2, __m256d& r3) {
  const __m256d t0 = _mm256_unpacklo_pd(r0, r1);
  const __m256d t1 = _mm256_unpackhi_pd(r0, r1);
  const __m256d t2 = _mm256_unpacklo_pd(r2, r3);
  const __m256d t3 = _mm256_unpackhi_pd(r2, r3);
  r0 = _mm256_permute2f128_pd(t0, t2, 0x20);
  r1 = _mm256_permute2f128_pd(t1, t3, 0x20);
  r2 = _mm256_permute2f128_pd(t0, t2, 0x31);
  r3 = _mm256_permute2f128_pd(t1, t3, 0x31);
}

__attribute__((target("avx2"), optimize("O3,fp-contract=off"), always_inline))
inline void centerColsAvx2(double* base, size_t rows, size_t stride, double denom, double* meanTile) {
  const __m256d vDenom = _mm256_set1_pd(denom);
  const __m256d vZero = _mm256_setzero_pd();
  size_t c0 = 0;
  // Register-resident 32-double (8 x __m256d) column blocks: zero stack load/store traffic
  for (; c0 + 32 <= stride; c0 += 32) {
    __m256d a0 = vZero, a1 = vZero, a2 = vZero, a3 = vZero;
    __m256d a4 = vZero, a5 = vZero, a6 = vZero, a7 = vZero;
    for (size_t r = 0; r < rows; ++r) {
      const double* p = base + r * stride + c0;
      a0 = _mm256_add_pd(a0, _mm256_loadu_pd(p + 0));
      a1 = _mm256_add_pd(a1, _mm256_loadu_pd(p + 4));
      a2 = _mm256_add_pd(a2, _mm256_loadu_pd(p + 8));
      a3 = _mm256_add_pd(a3, _mm256_loadu_pd(p + 12));
      a4 = _mm256_add_pd(a4, _mm256_loadu_pd(p + 16));
      a5 = _mm256_add_pd(a5, _mm256_loadu_pd(p + 20));
      a6 = _mm256_add_pd(a6, _mm256_loadu_pd(p + 24));
      a7 = _mm256_add_pd(a7, _mm256_loadu_pd(p + 28));
    }
    a0 = _mm256_div_pd(a0, vDenom); a1 = _mm256_div_pd(a1, vDenom);
    a2 = _mm256_div_pd(a2, vDenom); a3 = _mm256_div_pd(a3, vDenom);
    a4 = _mm256_div_pd(a4, vDenom); a5 = _mm256_div_pd(a5, vDenom);
    a6 = _mm256_div_pd(a6, vDenom); a7 = _mm256_div_pd(a7, vDenom);
    for (size_t r = 0; r < rows; ++r) {
      double* p = base + r * stride + c0;
      _mm256_storeu_pd(p + 0,  _mm256_sub_pd(_mm256_loadu_pd(p + 0),  a0));
      _mm256_storeu_pd(p + 4,  _mm256_sub_pd(_mm256_loadu_pd(p + 4),  a1));
      _mm256_storeu_pd(p + 8,  _mm256_sub_pd(_mm256_loadu_pd(p + 8),  a2));
      _mm256_storeu_pd(p + 12, _mm256_sub_pd(_mm256_loadu_pd(p + 12), a3));
      _mm256_storeu_pd(p + 16, _mm256_sub_pd(_mm256_loadu_pd(p + 16), a4));
      _mm256_storeu_pd(p + 20, _mm256_sub_pd(_mm256_loadu_pd(p + 20), a5));
      _mm256_storeu_pd(p + 24, _mm256_sub_pd(_mm256_loadu_pd(p + 24), a6));
      _mm256_storeu_pd(p + 28, _mm256_sub_pd(_mm256_loadu_pd(p + 28), a7));
    }
  }
  if (c0 < stride) {
    const size_t len = stride - c0;
    size_t t = 0;
    for (; t + 4 <= len; t += 4) _mm256_store_pd(meanTile + t, vZero);
    for (; t < len; ++t) meanTile[t] = 0.0;
    for (size_t r = 0; r < rows; ++r) {
      const double* p = base + r * stride + c0;
      size_t u = 0;
      for (; u + 4 <= len; u += 4)
        _mm256_store_pd(meanTile + u, _mm256_add_pd(_mm256_load_pd(meanTile + u), _mm256_loadu_pd(p + u)));
      for (; u < len; ++u) meanTile[u] += p[u];
    }
    t = 0;
    for (; t + 4 <= len; t += 4) _mm256_store_pd(meanTile + t, _mm256_div_pd(_mm256_load_pd(meanTile + t), vDenom));
    for (; t < len; ++t) meanTile[t] /= denom;
    for (size_t r = 0; r < rows; ++r) {
      double* p = base + r * stride + c0;
      size_t u = 0;
      for (; u + 4 <= len; u += 4)
        _mm256_storeu_pd(p + u, _mm256_sub_pd(_mm256_loadu_pd(p + u), _mm256_load_pd(meanTile + u)));
      for (; u < len; ++u) p[u] -= meanTile[u];
    }
  }
}

__attribute__((target("avx2"), optimize("O3,fp-contract=off"), noinline))
inline std::vector<float> jacobianContactsAvx2(std::vector<double>& X, int L, int K) {
  if (L <= 0) return {};
  if (K <= 0) return std::vector<float>((size_t)L * (size_t)L, 0.f);
  const size_t Lu = (size_t)L, Ku = (size_t)K, A = 20;
  double* const xp = X.data();
  alignas(64) double meanTile[kJacTile];

  // ax = 0
  if (Lu > 1) {
    centerColsAvx2(xp, Lu, Ku * Lu * A, (double)Lu, meanTile);
  }

  // Outer-i loop fuses ax = 1 -> ax = 2 -> ax = 3 + Frobenius while slice i / (i, k) stays cache-resident.
  std::vector<double> c(Lu * Lu, 0.0);
  double* const cp = c.data();
  const size_t N = Lu * A;
  const __m256d vdL = _mm256_set1_pd((double)Lu);
  const __m256d v20 = _mm256_set1_pd(20.0);

  for (size_t i = 0; i < Lu; ++i) {
    double* const ibase = xp + i * Ku * N;

    // ax = 1
    if (Ku > 1) {
      centerColsAvx2(ibase, Ku, N, (double)Ku, meanTile);
    }

    double* const ci = cp + i * Lu;
    for (size_t k = 0; k < Ku; ++k) {
      double* const base = ibase + k * N;

      // ax = 2: 20 column accumulators in five __m256d registers
      if (Lu > 1) {
        __m256d m0 = _mm256_setzero_pd();
        __m256d m1 = _mm256_setzero_pd();
        __m256d m2 = _mm256_setzero_pd();
        __m256d m3 = _mm256_setzero_pd();
        __m256d m4 = _mm256_setzero_pd();
        for (size_t j = 0; j < Lu; ++j) {
          const double* row = base + j * A;
          m0 = _mm256_add_pd(m0, _mm256_loadu_pd(row));
          m1 = _mm256_add_pd(m1, _mm256_loadu_pd(row + 4));
          m2 = _mm256_add_pd(m2, _mm256_loadu_pd(row + 8));
          m3 = _mm256_add_pd(m3, _mm256_loadu_pd(row + 12));
          m4 = _mm256_add_pd(m4, _mm256_loadu_pd(row + 16));
        }
        m0 = _mm256_div_pd(m0, vdL);
        m1 = _mm256_div_pd(m1, vdL);
        m2 = _mm256_div_pd(m2, vdL);
        m3 = _mm256_div_pd(m3, vdL);
        m4 = _mm256_div_pd(m4, vdL);
        for (size_t j = 0; j < Lu; ++j) {
          double* row = base + j * A;
          _mm256_storeu_pd(row,      _mm256_sub_pd(_mm256_loadu_pd(row),      m0));
          _mm256_storeu_pd(row + 4,  _mm256_sub_pd(_mm256_loadu_pd(row + 4),  m1));
          _mm256_storeu_pd(row + 8,  _mm256_sub_pd(_mm256_loadu_pd(row + 8),  m2));
          _mm256_storeu_pd(row + 12, _mm256_sub_pd(_mm256_loadu_pd(row + 12), m3));
          _mm256_storeu_pd(row + 16, _mm256_sub_pd(_mm256_loadu_pd(row + 16), m4));
        }
      }

      // Fused ax = 3 + Frobenius accumulation: 4 j-rows in parallel via 4x4 register transposes
      size_t j = 0;
      for (; j + 4 <= Lu; j += 4) {
        double* const p0 = base + j * A;
        double* const p1 = p0 + A;
        double* const p2 = p1 + A;
        double* const p3 = p2 + A;
        __m256d s = _mm256_setzero_pd();
        for (size_t a0 = 0; a0 < 20; a0 += 4) {
          __m256d c0 = _mm256_loadu_pd(p0 + a0);
          __m256d c1 = _mm256_loadu_pd(p1 + a0);
          __m256d c2 = _mm256_loadu_pd(p2 + a0);
          __m256d c3 = _mm256_loadu_pd(p3 + a0);
          transpose4x4Pd(c0, c1, c2, c3);
          s = _mm256_add_pd(s, c0);
          s = _mm256_add_pd(s, c1);
          s = _mm256_add_pd(s, c2);
          s = _mm256_add_pd(s, c3);
        }
        const __m256d mu = _mm256_div_pd(s, v20);
        __m256d acc = _mm256_loadu_pd(ci + j);
        for (size_t a0 = 0; a0 < 20; a0 += 4) {
          __m256d c0 = _mm256_loadu_pd(p0 + a0);
          __m256d c1 = _mm256_loadu_pd(p1 + a0);
          __m256d c2 = _mm256_loadu_pd(p2 + a0);
          __m256d c3 = _mm256_loadu_pd(p3 + a0);
          transpose4x4Pd(c0, c1, c2, c3);
          c0 = _mm256_sub_pd(c0, mu);
          c1 = _mm256_sub_pd(c1, mu);
          c2 = _mm256_sub_pd(c2, mu);
          c3 = _mm256_sub_pd(c3, mu);
          acc = _mm256_add_pd(acc, _mm256_mul_pd(c0, c0));
          acc = _mm256_add_pd(acc, _mm256_mul_pd(c1, c1));
          acc = _mm256_add_pd(acc, _mm256_mul_pd(c2, c2));
          acc = _mm256_add_pd(acc, _mm256_mul_pd(c3, c3));
          transpose4x4Pd(c0, c1, c2, c3);
          _mm256_storeu_pd(p0 + a0, c0);
          _mm256_storeu_pd(p1 + a0, c1);
          _mm256_storeu_pd(p2 + a0, c2);
          _mm256_storeu_pd(p3 + a0, c3);
        }
        _mm256_storeu_pd(ci + j, acc);
      }
      for (; j < Lu; ++j) {
        double* const p = base + j * A;
        double s = 0.0;
        for (size_t a = 0; a < A; ++a) s += p[a];
        const double mu = s / 20.0;
        const __m256d vmu = _mm256_set1_pd(mu);
        const __m256d v0 = _mm256_sub_pd(_mm256_loadu_pd(p),      vmu);
        const __m256d v1 = _mm256_sub_pd(_mm256_loadu_pd(p + 4),  vmu);
        const __m256d v2 = _mm256_sub_pd(_mm256_loadu_pd(p + 8),  vmu);
        const __m256d v3 = _mm256_sub_pd(_mm256_loadu_pd(p + 12), vmu);
        const __m256d v4 = _mm256_sub_pd(_mm256_loadu_pd(p + 16), vmu);
        _mm256_storeu_pd(p,      v0);
        _mm256_storeu_pd(p + 4,  v1);
        _mm256_storeu_pd(p + 8,  v2);
        _mm256_storeu_pd(p + 12, v3);
        _mm256_storeu_pd(p + 16, v4);
        alignas(32) double sq[20];
        _mm256_store_pd(sq,      _mm256_mul_pd(v0, v0));
        _mm256_store_pd(sq + 4,  _mm256_mul_pd(v1, v1));
        _mm256_store_pd(sq + 8,  _mm256_mul_pd(v2, v2));
        _mm256_store_pd(sq + 12, _mm256_mul_pd(v3, v3));
        _mm256_store_pd(sq + 16, _mm256_mul_pd(v4, v4));
        double acc = ci[j];
        for (size_t a = 0; a < A; ++a) acc += sq[a];
        ci[j] = acc;
      }
    }
  }
  return jacobianSymApc(c, L);
}
#pragma GCC pop_options

#pragma GCC push_options
#pragma GCC target("avx512f")
__attribute__((target("avx512f"), optimize("O3,fp-contract=off"), always_inline))
inline void transpose8x8Pd(__m512d& r0, __m512d& r1, __m512d& r2, __m512d& r3,
                           __m512d& r4, __m512d& r5, __m512d& r6, __m512d& r7) {
  const __m512d u0 = _mm512_unpacklo_pd(r0, r1);
  const __m512d u1 = _mm512_unpackhi_pd(r0, r1);
  const __m512d u2 = _mm512_unpacklo_pd(r2, r3);
  const __m512d u3 = _mm512_unpackhi_pd(r2, r3);
  const __m512d u4 = _mm512_unpacklo_pd(r4, r5);
  const __m512d u5 = _mm512_unpackhi_pd(r4, r5);
  const __m512d u6 = _mm512_unpacklo_pd(r6, r7);
  const __m512d u7 = _mm512_unpackhi_pd(r6, r7);

  const __m512d v0 = _mm512_shuffle_f64x2(u0, u2, 0x88);
  const __m512d v1 = _mm512_shuffle_f64x2(u0, u2, 0xDD);
  const __m512d v2 = _mm512_shuffle_f64x2(u1, u3, 0x88);
  const __m512d v3 = _mm512_shuffle_f64x2(u1, u3, 0xDD);
  const __m512d v4 = _mm512_shuffle_f64x2(u4, u6, 0x88);
  const __m512d v5 = _mm512_shuffle_f64x2(u4, u6, 0xDD);
  const __m512d v6 = _mm512_shuffle_f64x2(u5, u7, 0x88);
  const __m512d v7 = _mm512_shuffle_f64x2(u5, u7, 0xDD);

  r0 = _mm512_shuffle_f64x2(v0, v4, 0x88);
  r1 = _mm512_shuffle_f64x2(v2, v6, 0x88);
  r2 = _mm512_shuffle_f64x2(v1, v5, 0x88);
  r3 = _mm512_shuffle_f64x2(v3, v7, 0x88);
  r4 = _mm512_shuffle_f64x2(v0, v4, 0xDD);
  r5 = _mm512_shuffle_f64x2(v2, v6, 0xDD);
  r6 = _mm512_shuffle_f64x2(v1, v5, 0xDD);
  r7 = _mm512_shuffle_f64x2(v3, v7, 0xDD);
}

__attribute__((target("avx512f"), optimize("O3,fp-contract=off"), always_inline))
inline void transpose4x4Pd512(__m256d& r0, __m256d& r1, __m256d& r2, __m256d& r3) {
  const __m256d t0 = _mm256_unpacklo_pd(r0, r1);
  const __m256d t1 = _mm256_unpackhi_pd(r0, r1);
  const __m256d t2 = _mm256_unpacklo_pd(r2, r3);
  const __m256d t3 = _mm256_unpackhi_pd(r2, r3);
  r0 = _mm256_permute2f128_pd(t0, t2, 0x20);
  r1 = _mm256_permute2f128_pd(t1, t3, 0x20);
  r2 = _mm256_permute2f128_pd(t0, t2, 0x31);
  r3 = _mm256_permute2f128_pd(t1, t3, 0x31);
}

__attribute__((target("avx512f"), optimize("O3,fp-contract=off"), always_inline))
inline void centerColsAvx512(double* base, size_t rows, size_t stride, double denom, double* meanTile) {
  const __m512d vDenom = _mm512_set1_pd(denom);
  const __m512d vZero = _mm512_setzero_pd();
  size_t c0 = 0;
  // Register-resident 128-double (16 x __m512d) column blocks: zero stack load/store traffic,
  // 1 KB/row working set fits inside L2/STLB across i=0..L-1
  for (; c0 + 128 <= stride; c0 += 128) {
    __m512d a0  = vZero, a1  = vZero, a2  = vZero, a3  = vZero;
    __m512d a4  = vZero, a5  = vZero, a6  = vZero, a7  = vZero;
    __m512d a8  = vZero, a9  = vZero, a10 = vZero, a11 = vZero;
    __m512d a12 = vZero, a13 = vZero, a14 = vZero, a15 = vZero;
    for (size_t r = 0; r < rows; ++r) {
      const double* p = base + r * stride + c0;
      a0  = _mm512_add_pd(a0,  _mm512_loadu_pd(p + 0));
      a1  = _mm512_add_pd(a1,  _mm512_loadu_pd(p + 8));
      a2  = _mm512_add_pd(a2,  _mm512_loadu_pd(p + 16));
      a3  = _mm512_add_pd(a3,  _mm512_loadu_pd(p + 24));
      a4  = _mm512_add_pd(a4,  _mm512_loadu_pd(p + 32));
      a5  = _mm512_add_pd(a5,  _mm512_loadu_pd(p + 40));
      a6  = _mm512_add_pd(a6,  _mm512_loadu_pd(p + 48));
      a7  = _mm512_add_pd(a7,  _mm512_loadu_pd(p + 56));
      a8  = _mm512_add_pd(a8,  _mm512_loadu_pd(p + 64));
      a9  = _mm512_add_pd(a9,  _mm512_loadu_pd(p + 72));
      a10 = _mm512_add_pd(a10, _mm512_loadu_pd(p + 80));
      a11 = _mm512_add_pd(a11, _mm512_loadu_pd(p + 88));
      a12 = _mm512_add_pd(a12, _mm512_loadu_pd(p + 96));
      a13 = _mm512_add_pd(a13, _mm512_loadu_pd(p + 104));
      a14 = _mm512_add_pd(a14, _mm512_loadu_pd(p + 112));
      a15 = _mm512_add_pd(a15, _mm512_loadu_pd(p + 120));
    }
    a0  = _mm512_div_pd(a0,  vDenom); a1  = _mm512_div_pd(a1,  vDenom);
    a2  = _mm512_div_pd(a2,  vDenom); a3  = _mm512_div_pd(a3,  vDenom);
    a4  = _mm512_div_pd(a4,  vDenom); a5  = _mm512_div_pd(a5,  vDenom);
    a6  = _mm512_div_pd(a6,  vDenom); a7  = _mm512_div_pd(a7,  vDenom);
    a8  = _mm512_div_pd(a8,  vDenom); a9  = _mm512_div_pd(a9,  vDenom);
    a10 = _mm512_div_pd(a10, vDenom); a11 = _mm512_div_pd(a11, vDenom);
    a12 = _mm512_div_pd(a12, vDenom); a13 = _mm512_div_pd(a13, vDenom);
    a14 = _mm512_div_pd(a14, vDenom); a15 = _mm512_div_pd(a15, vDenom);
    for (size_t r = 0; r < rows; ++r) {
      double* p = base + r * stride + c0;
      _mm512_storeu_pd(p + 0,   _mm512_sub_pd(_mm512_loadu_pd(p + 0),   a0));
      _mm512_storeu_pd(p + 8,   _mm512_sub_pd(_mm512_loadu_pd(p + 8),   a1));
      _mm512_storeu_pd(p + 16,  _mm512_sub_pd(_mm512_loadu_pd(p + 16),  a2));
      _mm512_storeu_pd(p + 24,  _mm512_sub_pd(_mm512_loadu_pd(p + 24),  a3));
      _mm512_storeu_pd(p + 32,  _mm512_sub_pd(_mm512_loadu_pd(p + 32),  a4));
      _mm512_storeu_pd(p + 40,  _mm512_sub_pd(_mm512_loadu_pd(p + 40),  a5));
      _mm512_storeu_pd(p + 48,  _mm512_sub_pd(_mm512_loadu_pd(p + 48),  a6));
      _mm512_storeu_pd(p + 56,  _mm512_sub_pd(_mm512_loadu_pd(p + 56),  a7));
      _mm512_storeu_pd(p + 64,  _mm512_sub_pd(_mm512_loadu_pd(p + 64),  a8));
      _mm512_storeu_pd(p + 72,  _mm512_sub_pd(_mm512_loadu_pd(p + 72),  a9));
      _mm512_storeu_pd(p + 80,  _mm512_sub_pd(_mm512_loadu_pd(p + 80),  a10));
      _mm512_storeu_pd(p + 88,  _mm512_sub_pd(_mm512_loadu_pd(p + 88),  a11));
      _mm512_storeu_pd(p + 96,  _mm512_sub_pd(_mm512_loadu_pd(p + 96),  a12));
      _mm512_storeu_pd(p + 104, _mm512_sub_pd(_mm512_loadu_pd(p + 104), a13));
      _mm512_storeu_pd(p + 112, _mm512_sub_pd(_mm512_loadu_pd(p + 112), a14));
      _mm512_storeu_pd(p + 120, _mm512_sub_pd(_mm512_loadu_pd(p + 120), a15));
    }
  }
  if (c0 < stride) {
    const size_t len = stride - c0;
    size_t t = 0;
    for (; t + 8 <= len; t += 8) _mm512_store_pd(meanTile + t, vZero);
    for (; t < len; ++t) meanTile[t] = 0.0;
    for (size_t r = 0; r < rows; ++r) {
      const double* p = base + r * stride + c0;
      size_t u = 0;
      for (; u + 8 <= len; u += 8)
        _mm512_store_pd(meanTile + u, _mm512_add_pd(_mm512_load_pd(meanTile + u), _mm512_loadu_pd(p + u)));
      for (; u < len; ++u) meanTile[u] += p[u];
    }
    t = 0;
    for (; t + 8 <= len; t += 8) _mm512_store_pd(meanTile + t, _mm512_div_pd(_mm512_load_pd(meanTile + t), vDenom));
    for (; t < len; ++t) meanTile[t] /= denom;
    for (size_t r = 0; r < rows; ++r) {
      double* p = base + r * stride + c0;
      size_t u = 0;
      for (; u + 8 <= len; u += 8)
        _mm512_storeu_pd(p + u, _mm512_sub_pd(_mm512_loadu_pd(p + u), _mm512_load_pd(meanTile + u)));
      for (; u < len; ++u) p[u] -= meanTile[u];
    }
  }
}

__attribute__((target("avx512f"), optimize("O3,fp-contract=off"), noinline))
inline std::vector<float> jacobianContactsAvx512(std::vector<double>& X, int L, int K) {
  if (L <= 0) return {};
  if (K <= 0) return std::vector<float>((size_t)L * (size_t)L, 0.f);
  const size_t Lu = (size_t)L, Ku = (size_t)K, A = 20;
  double* const xp = X.data();
  alignas(64) double meanTile[kJacTile];

  // ax = 0
  if (Lu > 1) {
    centerColsAvx512(xp, Lu, Ku * Lu * A, (double)Lu, meanTile);
  }

  // Outer-i loop fuses ax = 1 -> ax = 2 -> ax = 3 + Frobenius while slice i / (i, k) stays cache-resident.
  std::vector<double> c(Lu * Lu, 0.0);
  double* const cp = c.data();
  const size_t N = Lu * A;
  const __m512d vdL512 = _mm512_set1_pd((double)Lu);
  const __m256d vdL256 = _mm256_set1_pd((double)Lu);
  const __m512d v20 = _mm512_set1_pd(20.0);

  for (size_t i = 0; i < Lu; ++i) {
    double* const ibase = xp + i * Ku * N;

    // ax = 1
    if (Ku > 1) {
      centerColsAvx512(ibase, Ku, N, (double)Ku, meanTile);
    }

    double* const ci = cp + i * Lu;
    for (size_t k = 0; k < Ku; ++k) {
      double* const base = ibase + k * N;

      // ax = 2: all 20 column accumulators in SIMD registers (8 + 8 + 4)
      if (Lu > 1) {
        __m512d m0 = _mm512_setzero_pd();
        __m512d m1 = _mm512_setzero_pd();
        __m256d m2 = _mm256_setzero_pd();
        for (size_t j = 0; j < Lu; ++j) {
          const double* row = base + j * A;
          m0 = _mm512_add_pd(m0, _mm512_loadu_pd(row));
          m1 = _mm512_add_pd(m1, _mm512_loadu_pd(row + 8));
          m2 = _mm256_add_pd(m2, _mm256_loadu_pd(row + 16));
        }
        m0 = _mm512_div_pd(m0, vdL512);
        m1 = _mm512_div_pd(m1, vdL512);
        m2 = _mm256_div_pd(m2, vdL256);
        for (size_t j = 0; j < Lu; ++j) {
          double* row = base + j * A;
          _mm512_storeu_pd(row,      _mm512_sub_pd(_mm512_loadu_pd(row),      m0));
          _mm512_storeu_pd(row + 8,  _mm512_sub_pd(_mm512_loadu_pd(row + 8),  m1));
          _mm256_storeu_pd(row + 16, _mm256_sub_pd(_mm256_loadu_pd(row + 16), m2));
        }
      }

      // Fused ax = 3 + Frobenius accumulation: 8 j-rows in parallel via 8x8 + 8x4 register transposes
      size_t j = 0;
      for (; j + 8 <= Lu; j += 8) {
        double* const p0 = base + (j + 0) * A;
        double* const p1 = base + (j + 1) * A;
        double* const p2 = base + (j + 2) * A;
        double* const p3 = base + (j + 3) * A;
        double* const p4 = base + (j + 4) * A;
        double* const p5 = base + (j + 5) * A;
        double* const p6 = base + (j + 6) * A;
        double* const p7 = base + (j + 7) * A;

        // Block 0: columns 0..7
        __m512d c0  = _mm512_loadu_pd(p0);
        __m512d c1  = _mm512_loadu_pd(p1);
        __m512d c2  = _mm512_loadu_pd(p2);
        __m512d c3  = _mm512_loadu_pd(p3);
        __m512d c4  = _mm512_loadu_pd(p4);
        __m512d c5  = _mm512_loadu_pd(p5);
        __m512d c6  = _mm512_loadu_pd(p6);
        __m512d c7  = _mm512_loadu_pd(p7);
        transpose8x8Pd(c0, c1, c2, c3, c4, c5, c6, c7);

        // Block 1: columns 8..15
        __m512d c8  = _mm512_loadu_pd(p0 + 8);
        __m512d c9  = _mm512_loadu_pd(p1 + 8);
        __m512d c10 = _mm512_loadu_pd(p2 + 8);
        __m512d c11 = _mm512_loadu_pd(p3 + 8);
        __m512d c12 = _mm512_loadu_pd(p4 + 8);
        __m512d c13 = _mm512_loadu_pd(p5 + 8);
        __m512d c14 = _mm512_loadu_pd(p6 + 8);
        __m512d c15 = _mm512_loadu_pd(p7 + 8);
        transpose8x8Pd(c8, c9, c10, c11, c12, c13, c14, c15);

        // Block 2: columns 16..19
        __m256d t0 = _mm256_loadu_pd(p0 + 16);
        __m256d t1 = _mm256_loadu_pd(p1 + 16);
        __m256d t2 = _mm256_loadu_pd(p2 + 16);
        __m256d t3 = _mm256_loadu_pd(p3 + 16);
        transpose4x4Pd512(t0, t1, t2, t3);
        __m256d b0 = _mm256_loadu_pd(p4 + 16);
        __m256d b1 = _mm256_loadu_pd(p5 + 16);
        __m256d b2 = _mm256_loadu_pd(p6 + 16);
        __m256d b3 = _mm256_loadu_pd(p7 + 16);
        transpose4x4Pd512(b0, b1, b2, b3);
        __m512d c16 = _mm512_insertf64x4(_mm512_castpd256_pd512(t0), b0, 1);
        __m512d c17 = _mm512_insertf64x4(_mm512_castpd256_pd512(t1), b1, 1);
        __m512d c18 = _mm512_insertf64x4(_mm512_castpd256_pd512(t2), b2, 1);
        __m512d c19 = _mm512_insertf64x4(_mm512_castpd256_pd512(t3), b3, 1);

        // Exact left-to-right 0.0 + p[0] + ... + p[19]
        __m512d s = _mm512_setzero_pd();
        s = _mm512_add_pd(s, c0);  s = _mm512_add_pd(s, c1);  s = _mm512_add_pd(s, c2);  s = _mm512_add_pd(s, c3);
        s = _mm512_add_pd(s, c4);  s = _mm512_add_pd(s, c5);  s = _mm512_add_pd(s, c6);  s = _mm512_add_pd(s, c7);
        s = _mm512_add_pd(s, c8);  s = _mm512_add_pd(s, c9);  s = _mm512_add_pd(s, c10); s = _mm512_add_pd(s, c11);
        s = _mm512_add_pd(s, c12); s = _mm512_add_pd(s, c13); s = _mm512_add_pd(s, c14); s = _mm512_add_pd(s, c15);
        s = _mm512_add_pd(s, c16); s = _mm512_add_pd(s, c17); s = _mm512_add_pd(s, c18); s = _mm512_add_pd(s, c19);
        const __m512d mu = _mm512_div_pd(s, v20);

        c0  = _mm512_sub_pd(c0,  mu); c1  = _mm512_sub_pd(c1,  mu); c2  = _mm512_sub_pd(c2,  mu); c3  = _mm512_sub_pd(c3,  mu);
        c4  = _mm512_sub_pd(c4,  mu); c5  = _mm512_sub_pd(c5,  mu); c6  = _mm512_sub_pd(c6,  mu); c7  = _mm512_sub_pd(c7,  mu);
        c8  = _mm512_sub_pd(c8,  mu); c9  = _mm512_sub_pd(c9,  mu); c10 = _mm512_sub_pd(c10, mu); c11 = _mm512_sub_pd(c11, mu);
        c12 = _mm512_sub_pd(c12, mu); c13 = _mm512_sub_pd(c13, mu); c14 = _mm512_sub_pd(c14, mu); c15 = _mm512_sub_pd(c15, mu);
        c16 = _mm512_sub_pd(c16, mu); c17 = _mm512_sub_pd(c17, mu); c18 = _mm512_sub_pd(c18, mu); c19 = _mm512_sub_pd(c19, mu);

        // Exact left-to-right (((acc + v0*v0) + v1*v1) + ... + v19*v19), NO FMA
        __m512d acc = _mm512_loadu_pd(ci + j);
        acc = _mm512_add_pd(acc, _mm512_mul_pd(c0,  c0));  acc = _mm512_add_pd(acc, _mm512_mul_pd(c1,  c1));
        acc = _mm512_add_pd(acc, _mm512_mul_pd(c2,  c2));  acc = _mm512_add_pd(acc, _mm512_mul_pd(c3,  c3));
        acc = _mm512_add_pd(acc, _mm512_mul_pd(c4,  c4));  acc = _mm512_add_pd(acc, _mm512_mul_pd(c5,  c5));
        acc = _mm512_add_pd(acc, _mm512_mul_pd(c6,  c6));  acc = _mm512_add_pd(acc, _mm512_mul_pd(c7,  c7));
        acc = _mm512_add_pd(acc, _mm512_mul_pd(c8,  c8));  acc = _mm512_add_pd(acc, _mm512_mul_pd(c9,  c9));
        acc = _mm512_add_pd(acc, _mm512_mul_pd(c10, c10)); acc = _mm512_add_pd(acc, _mm512_mul_pd(c11, c11));
        acc = _mm512_add_pd(acc, _mm512_mul_pd(c12, c12)); acc = _mm512_add_pd(acc, _mm512_mul_pd(c13, c13));
        acc = _mm512_add_pd(acc, _mm512_mul_pd(c14, c14)); acc = _mm512_add_pd(acc, _mm512_mul_pd(c15, c15));
        acc = _mm512_add_pd(acc, _mm512_mul_pd(c16, c16)); acc = _mm512_add_pd(acc, _mm512_mul_pd(c17, c17));
        acc = _mm512_add_pd(acc, _mm512_mul_pd(c18, c18)); acc = _mm512_add_pd(acc, _mm512_mul_pd(c19, c19));
        _mm512_storeu_pd(ci + j, acc);

        // Transpose back and store centred X in-place
        transpose8x8Pd(c0, c1, c2, c3, c4, c5, c6, c7);
        _mm512_storeu_pd(p0, c0); _mm512_storeu_pd(p1, c1); _mm512_storeu_pd(p2, c2); _mm512_storeu_pd(p3, c3);
        _mm512_storeu_pd(p4, c4); _mm512_storeu_pd(p5, c5); _mm512_storeu_pd(p6, c6); _mm512_storeu_pd(p7, c7);

        transpose8x8Pd(c8, c9, c10, c11, c12, c13, c14, c15);
        _mm512_storeu_pd(p0 + 8, c8);  _mm512_storeu_pd(p1 + 8, c9);  _mm512_storeu_pd(p2 + 8, c10); _mm512_storeu_pd(p3 + 8, c11);
        _mm512_storeu_pd(p4 + 8, c12); _mm512_storeu_pd(p5 + 8, c13); _mm512_storeu_pd(p6 + 8, c14); _mm512_storeu_pd(p7 + 8, c15);

        t0 = _mm512_castpd512_pd256(c16); b0 = _mm512_extractf64x4_pd(c16, 1);
        t1 = _mm512_castpd512_pd256(c17); b1 = _mm512_extractf64x4_pd(c17, 1);
        t2 = _mm512_castpd512_pd256(c18); b2 = _mm512_extractf64x4_pd(c18, 1);
        t3 = _mm512_castpd512_pd256(c19); b3 = _mm512_extractf64x4_pd(c19, 1);
        transpose4x4Pd512(t0, t1, t2, t3);
        transpose4x4Pd512(b0, b1, b2, b3);
        _mm256_storeu_pd(p0 + 16, t0); _mm256_storeu_pd(p1 + 16, t1);
        _mm256_storeu_pd(p2 + 16, t2); _mm256_storeu_pd(p3 + 16, t3);
        _mm256_storeu_pd(p4 + 16, b0); _mm256_storeu_pd(p5 + 16, b1);
        _mm256_storeu_pd(p6 + 16, b2); _mm256_storeu_pd(p7 + 16, b3);
      }
      for (; j < Lu; ++j) {
        double* const p = base + j * A;
        double s = 0.0;
        for (size_t a = 0; a < A; ++a) s += p[a];
        const double mu = s / 20.0;
        const __m512d vmu0 = _mm512_set1_pd(mu);
        const __m256d vmu2 = _mm256_set1_pd(mu);
        const __m512d v0 = _mm512_sub_pd(_mm512_loadu_pd(p),      vmu0);
        const __m512d v1 = _mm512_sub_pd(_mm512_loadu_pd(p + 8),  vmu0);
        const __m256d v2 = _mm256_sub_pd(_mm256_loadu_pd(p + 16), vmu2);
        _mm512_storeu_pd(p,      v0);
        _mm512_storeu_pd(p + 8,  v1);
        _mm256_storeu_pd(p + 16, v2);
        alignas(64) double sq[20];
        _mm512_store_pd(sq,      _mm512_mul_pd(v0, v0));
        _mm512_store_pd(sq + 8,  _mm512_mul_pd(v1, v1));
        _mm256_store_pd(sq + 16, _mm256_mul_pd(v2, v2));
        double acc = ci[j];
        for (size_t a = 0; a < A; ++a) acc += sq[a];
        ci[j] = acc;
      }
    }
  }
  return jacobianSymApc(c, L);
}
#pragma GCC pop_options

inline int jacobianSimdMode() noexcept {
  static const int mode = [] {
    __builtin_cpu_init();
    if (__builtin_cpu_supports("avx512f")) return 2;
    if (__builtin_cpu_supports("avx2")) return 1;
    return 0;
  }();
  return mode;
}

#else
#define LF_MSAP_JAC_X86_SIMD 0
inline int jacobianSimdMode() noexcept { return 0; }
#endif

inline std::vector<float> jacobianContactsMode(std::vector<double>& X, int L, int K, int mode) {
  if (mode < 0) return jacobianContactsReference(X, L, K);
#if LF_MSAP_JAC_X86_SIMD
  if (mode >= 2) return jacobianContactsAvx512(X, L, K);
  if (mode == 1) return jacobianContactsAvx2(X, L, K);
#endif
  return jacobianContactsScalar(X, L, K);
}

}  // namespace msap_detail

inline std::vector<float> jacobianContacts(std::vector<double>& X, int L, int K) {
#if LF_MSAP_FAST_JACOBIAN
  return msap_detail::jacobianContactsMode(X, L, K, msap_detail::jacobianSimdMode());
#else
  return msap_detail::jacobianContactsReference(X, L, K);
#endif
}

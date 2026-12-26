// Standalone pure-CPU test for rf3sym::svd3 / rf3sym::rmsAlign on rank-0 and rank-1 point clouds.
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include "rf3sym.h"

static bool checkRotation(const double R[3][3], const char* label) {
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j)
      if (!std::isfinite(R[i][j])) {
        fprintf(stderr, "FAIL %s: non-finite R[%d][%d]=%g\n", label, i, j, R[i][j]);
        return false;
      }
  for (int i = 0; i < 3; ++i)
    for (int j = 0; j < 3; ++j) {
      double dot = 0;
      for (int k = 0; k < 3; ++k) dot += R[k][i] * R[k][j];
      const double want = i == j ? 1.0 : 0.0;
      if (std::fabs(dot - want) > 1e-9) {
        fprintf(stderr, "FAIL %s: (R^T R)[%d][%d]=%g (want %g)\n", label, i, j, dot, want);
        return false;
      }
    }
  const double det = R[0][0] * (R[1][1] * R[2][2] - R[1][2] * R[2][1]) -
                     R[0][1] * (R[1][0] * R[2][2] - R[1][2] * R[2][0]) +
                     R[0][2] * (R[1][0] * R[2][1] - R[1][1] * R[2][0]);
  if (std::fabs(det - 1.0) > 1e-9) {
    fprintf(stderr, "FAIL %s: det(R)=%g (want +1)\n", label, det);
    return false;
  }
  return true;
}

int main() {
  // 1. Rank-0 covariance (all points identical): previously read uninitialized U and produced NaN.
  {
    std::vector<std::array<double, 3>> pts(4, {1.0, 2.0, 3.0});
    double mm[3], R[3][3], mf[3];
    rf3sym::rmsAlign(pts, pts, mm, R, mf);
    if (!checkRotation(R, "rank0")) return 1;
  }
  // 2. Rank-1 covariance (collinear points): previously read uninitialized U[*][2] and produced NaN.
  {
    std::vector<std::array<double, 3>> moving = {{0, 0, 0}, {1, 0, 0}, {2, 0, 0}, {3, 0, 0}};
    std::vector<std::array<double, 3>> fixed = {{0, 0, 0}, {0, 1, 0}, {0, 2, 0}, {0, 3, 0}};
    double mm[3], R[3][3], mf[3];
    rf3sym::rmsAlign(fixed, moving, mm, R, mf);
    if (!checkRotation(R, "rank1")) return 1;
    // Aligned moving points must match fixed points to machine precision.
    for (size_t i = 0; i < moving.size(); ++i) {
      double p[3];
      for (int q = 0; q < 3; ++q) {
        p[q] = mf[q];
        for (int c = 0; c < 3; ++c) p[q] += (moving[i][c] - mm[c]) * R[c][q];
        if (std::fabs(p[q] - fixed[i][q]) > 1e-9) {
          fprintf(stderr, "FAIL rank1 alignment point %zu coord %d: got %g want %g\n", i, q, p[q], fixed[i][q]);
          return 1;
        }
      }
    }
  }
  // 3. Rank-2 covariance (coplanar points): regression check.
  {
    std::vector<std::array<double, 3>> moving = {{0, 0, 0}, {1, 0, 0}, {0, 2, 0}, {1, 2, 0}};
    std::vector<std::array<double, 3>> fixed = {{0, 0, 0}, {0, 1, 0}, {-2, 0, 0}, {-2, 1, 0}};
    double mm[3], R[3][3], mf[3];
    rf3sym::rmsAlign(fixed, moving, mm, R, mf);
    if (!checkRotation(R, "rank2")) return 1;
  }
  // 4. Empty point cloud: returns identity without 0/0.
  {
    std::vector<std::array<double, 3>> empty;
    double mm[3], R[3][3], mf[3];
    rf3sym::rmsAlign(empty, empty, mm, R, mf);
    if (!checkRotation(R, "empty")) return 1;
  }
  // 5. Small-scale and large-scale point clouds (previously failed Jacobi off<1e-30 cutoff or C^T C overflow).
  {
    const std::vector<std::array<double, 3>> base = {{0, 0, 0}, {1, 0, 0}, {0, 2, 0}, {0, 0, 3}};
    for (double scale : {1e-4, 1e-5, 1e-100, 1e100}) {
      std::vector<std::array<double, 3>> pts = base;
      for (auto& p : pts) for (double& c : p) c *= scale;
      double mm[3], R[3][3], mf[3];
      rf3sym::rmsAlign(pts, pts, mm, R, mf);
      if (!checkRotation(R, "scale_self")) return 1;
      for (int i = 0; i < 3; ++i)
        for (int j = 0; j < 3; ++j) {
          const double want = i == j ? 1.0 : 0.0;
          if (std::fabs(R[i][j] - want) > 1e-9) {
            fprintf(stderr, "FAIL scale=%g: R[%d][%d]=%g want %g\n", scale, i, j, R[i][j], want);
            return 1;
          }
        }
    }
  }
  // 6. Rotated near-degenerate matrix diag(1, 1e-9, 0): must preserve descending S and orthonormal U, V.
  {
    const double Q[3][3] = {
      { 0.36,  0.48, -0.80},
      {-0.80,  0.60,  0.00},
      { 0.48,  0.64,  0.60},
    };
    const double D[3] = {1.0, 1e-9, 0.0};
    double C[3][3] = {{0}};
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j)
        for (int k = 0; k < 3; ++k) C[i][j] += Q[i][k] * D[k] * Q[j][k];
    double U[3][3], S[3], V[3][3];
    rf3sym::svd3(C, U, S, V);
    if (!(S[0] >= S[1] && S[1] >= S[2] && S[2] >= 0.0)) {
      fprintf(stderr, "FAIL near_degen order: S={%g, %g, %g}\n", S[0], S[1], S[2]);
      return 1;
    }
    if (std::fabs(S[0] - 1.0) > 1e-12 || std::fabs(S[1] - 1e-9) > 1e-12 || S[2] > 1e-12) {
      fprintf(stderr, "FAIL near_degen values: S={%g, %g, %g}\n", S[0], S[1], S[2]);
      return 1;
    }
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j) {
        double du = 0, dv = 0, rec = 0;
        for (int k = 0; k < 3; ++k) {
          du += U[k][i] * U[k][j];
          dv += V[k][i] * V[k][j];
          rec += U[i][k] * S[k] * V[j][k];
        }
        const double want = i == j ? 1.0 : 0.0;
        if (std::fabs(du - want) > 1e-9 || std::fabs(dv - want) > 1e-9 || std::fabs(rec - C[i][j]) > 1e-12) {
          fprintf(stderr, "FAIL near_degen ortho/rec (%d,%d): du=%g dv=%g rec=%g want=%g\n", i, j, du, dv, rec, C[i][j]);
          return 1;
        }
      }
  }
  // 7. Non-finite inputs (NaN / Inf) must propagate NaN rather than silently returning R = I.
  {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    const double inf = std::numeric_limits<double>::infinity();
    for (double bad : {nan, inf, -inf}) {
      std::vector<std::array<double, 3>> fixed = {{0, 0, 0}, {1, 0, 0}, {0, 2, 0}, {0, 0, 3}};
      std::vector<std::array<double, 3>> moving = fixed;
      moving[0][0] = bad;
      double mm[3], R[3][3], mf[3];
      rf3sym::rmsAlign(fixed, moving, mm, R, mf);
      if (!std::isnan(R[0][0])) {
        fprintf(stderr, "FAIL nonfinite bad=%g: expected NaN R[0][0], got %g\n", bad, R[0][0]);
        return 1;
      }
    }
  }
  // 8. Non-identical noisy biological-scale cloud with general SO(3) rotation.
  {
    const double Rtrue[3][3] = {
      { 0.36, -0.80,  0.48},
      { 0.48,  0.60,  0.64},
      {-0.80,  0.00,  0.60},
    };
    std::vector<std::array<double, 3>> moving, fixed;
    for (int i = 0; i < 64; ++i) {
      const double x = 10.0 * std::sin(0.37 * i) + 0.5 * i;
      const double y = 12.0 * std::cos(0.53 * i) - 0.2 * i;
      const double z = 8.0 * std::sin(0.91 * i + 1.0);
      moving.push_back({x, y, z});
      double fx = 5.0 + x * Rtrue[0][0] + y * Rtrue[1][0] + z * Rtrue[2][0];
      double fy = -3.0 + x * Rtrue[0][1] + y * Rtrue[1][1] + z * Rtrue[2][1];
      double fz = 7.0 + x * Rtrue[0][2] + y * Rtrue[1][2] + z * Rtrue[2][2];
      fixed.push_back({fx, fy, fz});
    }
    double mm[3], R[3][3], mf[3];
    rf3sym::rmsAlign(fixed, moving, mm, R, mf);
    if (!checkRotation(R, "bio_so3")) return 1;
    for (int i = 0; i < 3; ++i)
      for (int j = 0; j < 3; ++j)
        if (std::fabs(R[i][j] - Rtrue[i][j]) > 1e-12) {
          fprintf(stderr, "FAIL bio_so3 R[%d][%d]=%g want %g\n", i, j, R[i][j], Rtrue[i][j]);
          return 1;
        }
  }
  printf("PASS rf3sym_svd3_test\n");
  return 0;
}

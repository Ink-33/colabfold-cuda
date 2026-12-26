// Standalone pure-CPU test for af2loss: symmetric unresolved NaN isolation, negative aatype clamping, and layers<=0 guard.
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>
#include "af2loss.h"

static void setIdentityFrame(double* f, double x, double y, double z) {
  for (int k = 0; k < 12; ++k) f[k] = 0.0;
  f[0] = 1.0; f[4] = 1.0; f[8] = 1.0;
  f[9] = x; f[10] = y; f[11] = z;
}

int main() {
  using namespace grad::af2loss;
  const double nan = std::numeric_limits<double>::quiet_NaN();

  // 1. Unresolved NaN in a symmetric ASP sidechain (OD2, atom37 index 17) must not poison resolved OD1 (16) in scFape.
  {
    const int L = 1;
    std::vector<int> aatype = {3};  // ASP
    std::vector<double> resIdx = {0.0};
    std::vector<double> pos37(111, 0.0), mask37(37, 0.0);
    auto setAtom = [&](int idx37, double x, double y, double z, double m) {
      pos37[idx37 * 3 + 0] = x; pos37[idx37 * 3 + 1] = y; pos37[idx37 * 3 + 2] = z;
      mask37[idx37] = m;
    };
    setAtom(0, 0.0, 1.4, 0.0, 1.0);   // N
    setAtom(1, 0.0, 0.0, 0.0, 1.0);   // CA
    setAtom(2, 1.5, 0.0, 0.0, 1.0);   // C
    setAtom(3, 0.0, -1.5, 0.5, 1.0);  // CB
    setAtom(4, 2.0, 1.0, 0.0, 1.0);   // O
    setAtom(5, 0.5, -2.5, 1.2, 1.0);  // CG
    setAtom(16, 1.5, -3.0, 1.2, 1.0); // OD1 (resolved)
    setAtom(17, nan, nan, nan, 0.0);  // OD2 (unresolved NaN)
    Truth T = makeTruth(L, aatype, resIdx, pos37, mask37, 2.0);
    std::vector<double> traj(12, 0.0), scFrames(96, 0.0), pos14(42, 0.0), angles(14, 0.0), unnorm(14, 0.0);
    setIdentityFrame(traj.data(), 0.0, 0.0, 0.0);
    for (int g = 0; g < 8; ++g) setIdentityFrame(&scFrames[g * 12], 0.0, 0.0, 0.0);
    for (int k = 0; k < 14; ++k) { pos14[k * 3] = 0.2 * k; pos14[k * 3 + 1] = 0.1 * k; }
    Pred P; P.layers = 1; P.traj = traj.data(); P.scFrames = scFrames.data(); P.pos14 = pos14.data();
    P.angles = angles.data(); P.unnormAngles = unnorm.data();
    Weights W; Grads G;
    Terms out = af2Loss(T, P, W, G);
    if (!std::isfinite(out.scFape) || !std::isfinite(out.total)) {
      fprintf(stderr, "FAIL sym_nan: scFape=%g total=%g\n", out.scFape, out.total);
      return 1;
    }
    for (double v : G.pos14) if (!std::isfinite(v)) { fprintf(stderr, "FAIL sym_nan: non-finite G.pos14\n"); return 1; }
  }

  // 2. Negative aatype must clamp safely instead of reading before static AF2T_* tables (ASan global-buffer-overflow).
  {
    const int L = 2;
    std::vector<int> aatype = {-1, -5};
    std::vector<double> resIdx = {0.0, 1.0}, pos37(L * 111, 0.0), mask37(L * 37, 0.0);
    Truth T = makeTruth(L, aatype, resIdx, pos37, mask37, 2.0);
    std::vector<double> traj(L * 12, 0.0), scFrames(L * 96, 0.0), pos14(L * 42, 0.0), angles(L * 14, 0.0), unnorm(L * 14, 0.0);
    for (int i = 0; i < L; ++i) {
      setIdentityFrame(&traj[i * 12], i * 3.8, 0.0, 0.0);
      for (int g = 0; g < 8; ++g) setIdentityFrame(&scFrames[i * 96 + g * 12], i * 3.8, 0.0, 0.0);
    }
    Pred P; P.layers = 1; P.traj = traj.data(); P.scFrames = scFrames.data(); P.pos14 = pos14.data();
    P.angles = angles.data(); P.unnormAngles = unnorm.data();
    Weights W; Grads G;
    Terms out = af2Loss(T, P, W, G);
    auto lddt = lddtCa(T, pos14.data());
    if (!std::isfinite(out.total) || lddt.size() != 2 || !std::isfinite(lddt[0])) {
      fprintf(stderr, "FAIL neg_aatype: total=%g\n", out.total);
      return 1;
    }
  }

  // 3. P.layers <= 0 with non-null P.pae must not divide by zero or wrap (NL - 1) unsigned.
  {
    const int L = 1;
    std::vector<int> aatype = {0};
    std::vector<double> resIdx = {0.0}, pos37(111, 0.0), mask37(37, 0.0);
    Truth T = makeTruth(L, aatype, resIdx, pos37, mask37, 2.0);
    std::vector<double> scFrames(96, 0.0), pos14(42, 0.0), pae(64, 0.0);
    for (int g = 0; g < 8; ++g) setIdentityFrame(&scFrames[g * 12], 0.0, 0.0, 0.0);
    Pred P; P.layers = 0; P.scFrames = scFrames.data(); P.pos14 = pos14.data(); P.pae = pae.data();
    Weights W; Grads G;
    Terms out = af2Loss(T, P, W, G);
    if (!std::isfinite(out.total) || !std::isfinite(out.bbFape)) {
      fprintf(stderr, "FAIL zero_layers: total=%g bbFape=%g\n", out.total, out.bbFape);
      return 1;
    }
  }

  printf("PASS af2loss_safety_test\n");
  return 0;
}

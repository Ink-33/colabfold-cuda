// Standalone CPU regression for the AF2 cross-entropy heads.
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>
#include "af2loss.h"

using namespace grad::af2loss;

static int failures = 0;

static void check(bool ok, const char* name) {
  if (!ok) {
    std::fprintf(stderr, "FAIL %s\n", name);
    ++failures;
  }
}

// A fixed absolute tolerance would accept zero for the small but representable tails.
static void nearValue(const char* name, double got, double want) {
  if (!std::isfinite(got) || std::abs(got - want) > 1e-13 * std::abs(want)) {
    std::fprintf(stderr, "FAIL %s got %.17g, expected %.17g\n", name, got, want);
    ++failures;
  }
}

static void softmaxRows() {
  // A common offset leaves both probabilities at 1/2. Check scaled accumulation too.
  const double tied[] = {0x1p56, 0x1p56};
  double g[] = {0.25, -0.25};
  nearValue("shifted loss", softmaxXent(tied, 2, 1, 2, g), std::log(2.0));
  nearValue("shifted gradient 0", g[0], 1.25);
  nearValue("shifted gradient 1", g[1], -1.25);

  const double confident[] = {-40, 0};
  const double t = std::exp(-40.0);
  double d[2] = {};
  nearValue("confident loss", softmaxXent(confident, 2, 1, 1, d), std::log1p(t));
  nearValue("other gradient", d[0], t / (1 + t));
  nearValue("target gradient", d[1], -t / (1 + t));
}

static void heads() {
  // Two alanines with five atom slots each. Only the first has a backbone and CB.
  std::vector<double> xyz(2 * 111), mask(2 * 37);
  xyz[1] = xyz[6] = xyz[11] = 1;
  mask[0] = mask[1] = mask[2] = mask[3] = 1;
  Truth T = makeTruth(2, {0, 0}, {0, 1}, xyz, mask, 2.0);
  double traj[24] = {}, angles[28] = {}, resolved[74] = {};
  traj[0] = traj[4] = traj[8] = traj[12] = traj[16] = traj[20] = 1;
  Pred P;
  P.L = 2; P.layers = 1; P.traj = traj; P.angles = P.unnormAngles = angles;
  P.pos14 = T.pos14.data(); P.scFrames = T.gtFrames.data();
  P.resolved = resolved;
  Weights W;
  W.structure = 0; W.resolved = 0.5; W.pae = 0.1;
  Grads G;

  // All ten binary labels are correctly predicted with the same margin.
  for (int k = 0; k < 74; ++k) resolved[k] = mask[k] ? 40 : -40;
  const Terms confident = af2Loss(T, P, W, G);
  const double t = std::exp(-40.0), den = 10 + 1e-8;
  nearValue("resolved loss", confident.resolved, 10 * std::log1p(t) / den);
  nearValue("resolved positive", G.resolved.at(0), -W.resolved * t / ((1 + t) * den));
  nearValue("resolved negative", G.resolved.at(4), W.resolved * t / ((1 + t) * den));

  double distogram[4 * 64] = {}, pae[4 * 64] = {}, plddt[2 * 50] = {}, msa[2 * 23] = {};
  const double bert[] = {1, 0};
  const int labels[] = {2, 0};
  for (double& z : resolved) z = 0;
  P.distogram = distogram; P.plddt = plddt; P.pae = pae;
  P.msaRows = 1; P.maskedMsa = msa; P.bertMask = bert; P.trueMsa = labels;
  const Terms clean = af2Loss(T, P, W, G);
  const Grads ref = G;
  nearValue("live distogram", clean.distogram, std::log(64.0) / (1 + 1e-6));
  nearValue("live pLDDT", clean.plddt, std::log(50.0) / (1 + 1e-8));
  nearValue("live PAE", clean.pae, std::log(64.0) / (1 + 1e-8));
  nearValue("live resolved", clean.resolved, 10 * std::log(2.0) / den);
  nearValue("live MSA gradient", ref.maskedMsa.at(2), -W.maskedMsa * (22.0 / 23) / (1 + 1e-8));

  // Omitted heads, including PAE with no final layer, must match a fresh Grads.
  Pred reduced = P;
  reduced.distogram = reduced.maskedMsa = reduced.plddt = reduced.resolved = nullptr;
  reduced.layers = 0;
  af2Loss(T, reduced, W, G);
  check(G.distogram.empty() && G.maskedMsa.empty() && G.plddt.empty() && G.resolved.empty(), "stale heads");
  check(G.pae.empty(), "stale PAE without layers");

  const double nan = std::numeric_limits<double>::quiet_NaN();
  distogram[64] = plddt[50] = resolved[5] = nan;
  pae[128] = std::numeric_limits<double>::infinity();
  const Terms masked = af2Loss(T, P, W, G);
  check(masked.distogram == clean.distogram && G.distogram == ref.distogram, "masked distogram");
  check(masked.plddt == clean.plddt && G.plddt == ref.plddt, "masked pLDDT");
  check(masked.pae == clean.pae && G.pae == ref.pae, "masked PAE");
  check(masked.resolved == clean.resolved && G.resolved == ref.resolved, "absent atom slot");
  check(masked.total == clean.total, "masked total");

  // Resolution filtering suppresses entire heads but preserves their gradient shapes.
  distogram[64] = plddt[50] = resolved[5] = pae[128] = 0;
  plddt[0] = resolved[0] = pae[0] = nan;
  T.resolution = 0;
  const Terms filtered = af2Loss(T, P, W, G);
  check(filtered.plddt == 0 && G.plddt == std::vector<double>(100), "filtered pLDDT");
  check(filtered.resolved == 0 && G.resolved == std::vector<double>(74), "filtered resolved");
  check(filtered.pae == 0 && G.pae == std::vector<double>(256), "filtered PAE");
  nearValue("filtered total", filtered.total, W.distogram * clean.distogram + W.maskedMsa * clean.maskedMsa);
  T.resolution = 2;
  const Terms active = af2Loss(T, P, W, G);
  check(std::isnan(active.plddt) && std::isnan(active.resolved) && std::isnan(active.pae) &&
        std::isnan(active.total), "active NaNs must remain visible");
}

int main() {
  softmaxRows();
  heads();
  if (failures) return 1;
  std::puts("PASS af2loss_heads_test");
  return 0;
}

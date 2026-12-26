// Standalone pure-CPU test for pxperm::permuteTruth centre bounds, swappable entities, and masked NaN safety.
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>
#include "protenixperm.h"

static of3::PermInput makeHomodimer(int n0, int n1, int D) {
  of3::PermInput P;
  P.n = n0 + n1;
  P.dense = D;
  P.asym.resize(P.n);
  P.ent.assign(P.n, 0);
  P.molTok.resize(P.n);
  P.ri.resize(P.n);
  P.ligand.assign(P.n, 0);
  P.centre.assign(P.n, -1);
  P.name.assign((size_t)P.n * D, "");
  P.xt.assign((size_t)P.n * D * 3, 0.0);
  P.gm.assign((size_t)P.n * D, 0.0);
  for (int t = 0; t < P.n; ++t) {
    const int c = t < n0 ? 0 : 1;
    const int idx = t < n0 ? t : t - n0;
    P.asym[t] = c;
    P.molTok[t] = idx;
    P.ri[t] = idx;
    const size_t base = (size_t)t * D;
    P.name[base] = "CA";
    P.centre[t] = (int)base;
    P.gm[base] = 1.0;
    const double shift = c == 0 ? 0.0 : 50.0;
    P.xt[base * 3 + 0] = shift + idx * 3.8;
    P.xt[base * 3 + 1] = (idx % 2) * 2.0;
    P.xt[base * 3 + 2] = (idx % 3) * 1.5;
  }
  return P;
}

int main() {
  // 1. Out-of-bounds and cross-token P.centre[t] must not trigger OOB reads in P.gm, P.xt, or xp.
  {
    auto P = makeHomodimer(4, 4, 4);
    P.centre[1] = 2;     // belongs to token 0 (centreSlot = -2 -> unsigned wrap in pdAt)
    P.centre[0] = 9999;  // past P.gm.size()
    std::vector<int> keep = {1, 2, 3, 4, 5, 6, 7};
    std::vector<double> xp(keep.size() * P.dense * 3, 0.0), xtOut, gmOut;
    auto R = pxperm::permuteTruth(P, keep, xp, xtOut, gmOut, [](int) { return 0; }, false);
    if (xtOut.size() != keep.size() * P.dense * 3) {
      fprintf(stderr, "FAIL bad_centre: unexpected output size\n");
      return 1;
    }
    (void)R;
  }

  // 2. Asymmetrically tokenized copies (5 tokens with uncentred extra token vs 4 tokens):
  // previously threw uncaught std::out_of_range in labelTok.at({1, 4}).
  {
    auto P = makeHomodimer(5, 4, 4);
    P.centre[4] = -1;
    P.name[4 * P.dense] = "X";
    std::vector<int> keep = {0, 1, 2, 3, 4, 5, 6, 7, 8};
    std::vector<double> xp(keep.size() * P.dense * 3, 0.0), xtOut, gmOut;
    // Place predicted chain 0 near truth chain 1 and vice versa.
    for (int k = 0; k < 4; ++k) {
      for (int q = 0; q < 3; ++q) {
        xp[(k * P.dense) * 3 + q] = P.xt[((5 + k) * P.dense) * 3 + q];
        xp[((5 + k) * P.dense) * 3 + q] = P.xt[(k * P.dense) * 3 + q];
      }
    }
    auto R = pxperm::permuteTruth(P, keep, xp, xtOut, gmOut, [](int) { return 0; }, false);
    if (R.permuted) {
      fprintf(stderr, "FAIL asym_tok: incompatible copies should not swap\n");
      return 1;
    }
  }

  // 3. Masked-out (gm == 0) NaN coordinates must not poison kabsch, alignedRmsd, or atom permutation.
  {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    auto P = makeHomodimer(4, 4, 4);
    // Add a second slot atom that is unresolved (gm == 0) with NaN truth coords.
    P.name[0 * P.dense + 1] = "CB";
    P.gm[0 * P.dense + 1] = 0.0;
    P.xt[(0 * P.dense + 1) * 3 + 0] = nan;
    P.name[4 * P.dense + 1] = "CB";
    P.gm[4 * P.dense + 1] = 0.0;
    P.xt[(4 * P.dense + 1) * 3 + 0] = nan;
    std::vector<int> keep = {0, 1, 2, 3, 4, 5, 6, 7};
    std::vector<double> xp(keep.size() * P.dense * 3, 0.0), xtOut, gmOut;
    // Predicted chain 0 matches truth chain 1, predicted chain 1 matches truth chain 0 (distinct shapes).
    P.xt[(4 * P.dense) * 3 + 1] += 4.0;
    for (int k = 0; k < 4; ++k) {
      for (int q = 0; q < 3; ++q) {
        xp[(k * P.dense) * 3 + q] = P.xt[((4 + k) * P.dense) * 3 + q];
        xp[((4 + k) * P.dense) * 3 + q] = P.xt[(k * P.dense) * 3 + q];
      }
    }
    auto R = pxperm::permuteTruth(P, keep, xp, xtOut, gmOut, [](int) { return 0; }, false);
    if (!std::isfinite(R.permutedRmsd) || !std::isfinite(R.unpermutedRmsd) || !R.permuted || R.reverted) {
      fprintf(stderr, "FAIL masked_nan: perm=%d rev=%d pRmsd=%g uRmsd=%g\n",
              (int)R.permuted, (int)R.reverted, R.permutedRmsd, R.unpermutedRmsd);
      return 1;
    }
    // Also verify kabsch with all-zero weights returns identity without 0/0 NaN.
    auto id = pxperm::kabsch({{1, 2, 3}}, {{4, 5, 6}}, {0.0});
    if (!std::isfinite(id.R[0][0]) || !std::isfinite(id.t[0])) {
      fprintf(stderr, "FAIL zero_weight_kabsch: non-finite rigid transform\n");
      return 1;
    }
  }

  printf("PASS protenixperm_safety_test\n");
  return 0;
}

// CPU regression for RF3 atom slots used by crop ranking and PAE targets.
#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>
#include "rf3loss.h"

int main() {
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const double inf = std::numeric_limits<double>::infinity();
  bool ok = true;

  of3::Layout L;
  L.n = 4; L.dense = 1;
  L.exists = {1, 1, 1, 1}; L.atomized = {1, 0, 0, 0};
  L.start = {0, 1, 2, 3}; L.lddtRep = {-1, 1, 2, 3};
  std::vector<double> gm(4, 1.0);
  std::vector<double> pos = {0, 0, nan,  5, 0, 0,  6, 0, 0,  4, 0, 0};
  auto crop = [&](const char* name, const std::vector<int>& keep, int centre, int cap, const std::vector<int>& want) {
    int count = -1;
    const auto got = rf3::capAtoms(L, keep, centre, pos, gm, cap, &count);
    if (got != want || count != (int)keep.size()) {
      std::fprintf(stderr, "FAIL %s, got", name);
      for (int t : got) std::fprintf(stderr, " %d", t);
      std::fprintf(stderr, " (atoms %d), expected", count);
      for (int t : want) std::fprintf(stderr, " %d", t);
      std::fprintf(stderr, " (atoms %zu)\n", keep.size());
      ok = false;
    }
  };
  crop("NaN before centre", {0, 1}, 1, 1, {1});
  crop("finite tie", {0, 1, 2, 3}, 1, 2, {1, 2});
  crop("invalid mean", {0, 1, 2, 3}, -1, 2, {0, 1});
  pos[2] = inf;
  crop("invalid centre", {0, 1, 2, 3}, 0, 2, {0, 1});
  gm[0] = 0; pos[4] = nan;
  crop("masked and NaN tie", {0, 1, 2, 3}, 2, 3, {0, 2, 3});

  // A representable distance can square to infinity (tied with masked token 0)
  // or to zero (tied with the centre).
  pos = {0, 0, 0,  1e180, 0, 0,  0, 0, 0,  4, 0, 0};
  crop("overflowing square", {0, 1, 2}, 2, 2, {1, 2});
  pos[3] = 1e-180;
  crop("underflowing square", {1, 2}, 2, 1, {2});
  gm[0] = 1;

  // Only token 0 has a frame. The first 'pairs' targets are usable and match
  // exactly, so uniform logits give log(K) per pair and target bin zero.
  rf3::Frames F;
  F.has = {1, 0}; F.f = {{0, 1, 2}, {-1, -1, -1}}; F.ca = {1, 3};
  const std::vector<double> xyz = {0, 1, 0,  0, 0, 0,  1, 0, 0,  0, 0, 2};
  auto x = xyz, xt = xyz;
  const int K = 64;
  const std::vector<double> logits(4 * K, 0.0);
  auto pae = [&](const char* name, int pairs) {
    std::vector<double> g(logits.size(), 0.0);
    const double loss = rf3::paeLoss(F, 2, x, xt, gm, logits.data(), K, 1.0, g.data());
    const double den = pairs + 1e-6, want = pairs * std::log(double(K)) / den;
    bool pass = std::abs(loss - want) < 1e-12;
    for (int p = 0; p < 4; ++p) for (int k = 0; k < K; ++k) {
      const double grad = (1.0 / K - (k == 0)) / den;
      pass &= p < pairs ? std::abs(g[p * K + k] - grad) < 1e-12 : g[p * K + k] == 0;
    }
    if (!pass) {
      std::fprintf(stderr, "FAIL %s, loss %.12g expected %.12g, bin-zero gradients %.12g %.12g\n",
                   name, loss, want, g[0], g[K]);
      ok = false;
    }
  };
  pae("finite pairs", 2);
  xt[1] = nan;
  pae("NaN truth frame", 0);
  xt = xyz; x[8] = -inf;
  pae("infinite predicted frame", 0);
  x = xyz; xt[11] = inf;
  pae("infinite truth target", 1);
  xt = xyz; x[9] = nan;
  pae("NaN predicted target", 1);
  if (!ok) return 1;

  // Positive one-past slots and incomplete triples must be treated as missing.
  L.start[0] = 4;
  crop("missing crop slot", {0, 1}, 1, 1, {1});
  pos.pop_back();
  crop("partial crop position", {1, 2, 3}, 3, 1, {1});
  x = xyz; F.f[0][2] = 4;
  pae("missing frame slot", 0);
  F.f[0][2] = 2; F.ca[1] = 4;
  pae("missing target slot", 1);
  F.ca[1] = 3; x.pop_back();
  pae("partial prediction", 1);
  x = xyz; xt.pop_back();
  pae("partial truth", 1);
  if (!ok) return 1;
  std::puts("PASS rf3loss_atom_validity_test");
  return 0;
}

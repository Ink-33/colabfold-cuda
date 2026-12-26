// CPU regression for pxperm::permuteTruth copying truth by dense slot.
#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>
#include "protenixperm.h"

// Four centres per copy. The prediction fits the other copy, even with only
// the first chain in the crop (the two shapes differ at the last centre).
static bool check(const char* label, const std::string& nameB, int slotB, bool resolvedB, bool expectSwap) {
  constexpr int D = 3;
  of3::PermInput P;
  P.n = 8;
  P.dense = D;
  P.ent.assign(P.n, 1);
  P.ligand.assign(P.n, 0);
  P.name.resize(P.n * D);
  P.gm.assign(P.n * D, 0);
  P.xt.assign(P.n * D * 3, 0);
  std::vector<double> xp(P.xt.size(), 0);
  for (int t = 0; t < P.n; ++t) {
    const int a = t / 4, r = t % 4;
    P.asym.push_back(a);
    P.sym.push_back(a);
    P.molTok.push_back(r);
    P.ri.push_back(r);
    P.centre.push_back(t * D);
    auto atom = [&](int slot, const std::string& name, bool resolved) {
      const int i = t * D + slot;
      P.name[i] = name;
      P.gm[i] = resolved;
      auto place = [&](std::vector<double>& x, int copy) {
        x[3 * i] = 20 * copy + (r >= 1 ? 4 : 0);
        x[3 * i + 1] = (r >= 2 ? 3 : 0) + (slot ? 1 : 0);
        x[3 * i + 2] = r == 3 ? 3 + 2 * copy : 0;
      };
      if (resolved) place(P.xt, a);
      place(xp, 1 - a);
    };
    atom(0, "CA", true);
    if (t == 3) atom(1, "OXT", true);
    if (t == 7 && !nameB.empty()) atom(slotB, nameB, resolvedB);
  }

  auto run = [&](int n, bool swap, const char* what) {
    std::vector<int> keep;
    for (int t = 0; t < n; ++t) keep.push_back(t);
    const std::vector<double> pred(xp.begin(), xp.begin() + n * D * 3);
    std::vector<double> xt, gm;
    const auto report = pxperm::permuteTruth(P, keep, pred, xt, gm, [](int) { return 0; }, false);
    auto expected = [&](std::vector<double> v) {
      if (swap) std::rotate(v.begin(), v.begin() + v.size() / 2, v.end());
      v.resize(v.size() * n / P.n);
      return v;
    };
    const auto mask = expected(P.gm);
    if (report.permuted == swap && gm == mask && xt == expected(P.xt)) return true;
    std::fprintf(stderr, "FAIL %s (%d tokens): swapped %d, expected %d, resolved %d, expected %d\n",
                 what, n, int(report.permuted), int(swap), int(std::count(gm.begin(), gm.end(), 1.0)),
                 int(std::count(mask.begin(), mask.end(), 1.0)));
    return false;
  };
  bool ok = run(8, expectSwap, label);
  ok &= run(4, expectSwap, label);
  if (expectSwap && resolvedB) {
    // The uncropped copy is still a candidate, but its layout is unknown.
    P.name.resize(4 * D);
    ok &= run(4, false, "missing donor rows");
  }
  return ok;
}

int main() {
  bool ok = check("padding", "", 1, false, false);
  ok &= check("different name", "CB", 1, true, false);
  ok &= check("different slot", "OXT", 2, true, false);
  ok &= check("same layout, different masks", "OXT", 1, false, true);
  ok &= check("same layout, all resolved", "OXT", 1, true, true);
  if (!ok) return 1;
  std::puts("PASS protenixperm_slot_layout_test");
  return 0;
}

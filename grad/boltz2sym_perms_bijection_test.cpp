// Standalone CPU regression for ligand permutations in b2::symmetryTruth.
#include "boltz2sym.h"
#include <algorithm>
#include <cstdio>
#include <random>
#include <string>
#include <vector>

using Row = std::vector<std::string>;
static const Row id = {"A", "B", "C", "D", "E"};
static const std::vector<double> positions = {0, 5, 9, 6, 7};

static std::vector<double> xyz(const std::vector<double>& x) {
  std::vector<double> out;
  for (double v : x) out.insert(out.end(), {v, 0, 0});
  return out;
}

// One atom per token. Each expected index identifies the source of both xyz and mask.
static bool check(const char* label, const std::vector<Row>& rows, const std::vector<int>& keep,
                  const std::vector<double>& prediction, const std::vector<int>& expected, int unresolved = -1) {
  of3::PermInput P;
  P.n = 5; P.dense = 1;
  P.ent = P.sym = P.asym = {0, 0, 0, 0, 0};
  P.molTok = P.centre = {0, 1, 2, 3, 4};
  P.ri.assign(P.n, 1); P.ligand.assign(P.n, 1);
  P.name = id;
  P.xt = xyz(positions);
  P.gm.assign(P.n, 1);
  if (unresolved >= 0) P.gm[unresolved] = 0;
  P.perms[{0, 1}] = rows;

  std::mt19937_64 gen(7);
  std::vector<double> xt, gm;
  const auto rep = b2::symmetryTruth(P, keep, xyz(prediction), Row(keep.size()), gen, xt, gm);
  std::vector<double> wantX, wantMask;
  for (int i : expected) {
    wantX.push_back(P.xt[3 * i]);
    wantMask.push_back(P.gm[i]);
  }
  const int swaps = expected == keep ? 0 : 1;
  if (xt == xyz(wantX) && gm == wantMask && rep.atomSwaps == swaps) return true;
  if (!label) return false;
  std::fprintf(stderr, "FAIL %s: expected %d swap(s), got %d, x/mask:", label, swaps, rep.atomSwaps);
  for (size_t i = 0; i < gm.size() && 3 * i < xt.size(); ++i) std::fprintf(stderr, " %g/%g", xt[3 * i], gm[i]);
  std::fprintf(stderr, "\n");
  return false;
}

// Keep A fixed at zero so any move changes a distance to A. Try every permutation
// and subset of B through E. Predict a perfect fit to the proposed copies, then
// check the source multiset of the whole crop, including atoms left in place.
static bool checkCrops() {
  std::vector<int> p = {0, 1, 2, 3, 4};
  int failures = 0, total = 0;
  do {
    Row alt;
    for (int i : p) alt.push_back(id[i]);
    for (int mask = 1; mask < 32; mask += 2) {
      std::vector<int> keep, sources;
      std::vector<double> prediction;
      for (int i = 0; i < 5; ++i) if (mask & (1 << i)) {
        keep.push_back(i);
        sources.push_back((mask & (1 << p[i])) ? p[i] : i);
        prediction.push_back(positions[sources.back()]);
      }
      const bool valid = std::is_permutation(keep.begin(), keep.end(), sources.begin(), sources.end());
      if (!check(nullptr, {id, alt}, keep, prediction, valid ? sources : keep)) ++failures;
      ++total;
    }
  } while (std::next_permutation(p.begin() + 1, p.end()));
  if (failures) std::fprintf(stderr, "FAIL %d of %d cropped permutations\n", failures, total);
  return failures == 0;
}

int main() {
  const Row cycle = {"B", "C", "A", "D", "E"};
  const std::vector<int> full = {0, 1, 2, 3, 4}, crop = {0, 1, 3, 4};
  bool ok = true;

  // Without C, the common columns are A,D,E. Copying B to A improves lDDT
  // but leaves B in place, duplicating its coordinates or its zero mask.
  ok &= check("open cycle", {id, cycle}, crop, {4, 5, 6, 7}, crop);
  ok &= check("open cycle with unresolved B", {id, cycle}, crop, {4, 5, 6, 7}, crop, 1);
  ok &= check("repeated source", {id, {"B", "B", "C", "D", "E"}}, full, {4, 5, 9, 6, 7}, full);
  ok &= check("repeated destination", {{"A", "A", "C", "D", "E"}, id}, full, {4, 5, 9, 6, 7}, full);

  // A foreign name in one row must not remove A from a valid A/B swap.
  const Row swapAB = {"B", "A", "C", "D", "E"};
  ok &= check("foreign name", {id, {"X", "B", "C", "D", "E"}, swapAB}, full,
              {5, 0, 9, 6, 7}, {1, 0, 2, 3, 4}, 1);

  // A full cycle and a closed swap on the common columns must still win.
  ok &= check("full cycle", {id, cycle}, full, {5, 9, 0, 6, 7}, {1, 2, 0, 3, 4}, 1);
  ok &= check("closed swap in crop", {id, cycle, {"A", "B", "C", "E", "D"}}, crop,
              {0, 5, 7, 6}, {0, 1, 4, 3}, 3);
  ok &= checkCrops();
  if (!ok) return 1;
  std::puts("PASS boltz2sym_perms_bijection_test");
}

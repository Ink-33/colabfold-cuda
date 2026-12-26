// Standalone regression for one-to-one truth relabelling in a crop.
#include <cstdio>
#include <string>
#include <vector>
#include "rf3sym.h"

using Values = std::vector<double>;

// The first four points fix the transform. The crop sees only the first
// point of each remaining copy. Both copies have a resolved point outside it.
static bool copies(bool left, bool right, double a, double b, bool swap) {
  of3::PermInput p;
  p.n = 8;
  p.dense = 1;
  p.ent = {1, 1, 1, 1, 2, 2, 2, 2};
  p.asym = {1, 1, 1, 1, 2, 2, 3, 3};
  p.name = {"A", "B", "C", "D", "X", "Y", "X", "Y"};
  p.xt = {0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 3,
          10, 0, 0, 11, 0, 0, 20, 0, 0, 21, 0, 0};
  p.gm = {1, 1, 1, 1, double(left), 1, double(right), 1};

  Values x(p.xt.begin(), p.xt.begin() + 12);
  Values want = x;
  x.insert(x.end(), {a, 0, 0, b, 0, 0});
  const double l = left ? 10 : 0, r = right ? 20 : 0;
  want.insert(want.end(), {swap ? r : l, 0, 0, swap ? l : r, 0, 0});
  const Values mask = {1, 1, 1, 1, double(swap ? right : left), double(swap ? left : right)};
  Values xt(x.size()), gm(mask.size());
  rf3sym::subunits(p, {0, 1, 2, 3, 4, 6}, x, xt, gm);
  if (xt == want && gm == mask) return true;
  std::fprintf(stderr, "copy x=(%g,%g) mask=(%g,%g), expected x=(%g,%g) mask=(%g,%g)\n",
               xt[12], xt[15], gm[4], gm[5], want[12], want[15], mask[4], mask[5]);
  return false;
}

static bool empty() {
  of3::PermInput p;
  p.n = p.dense = 1;
  p.ent = p.asym = {1};
  p.name = {""};
  p.xt = {1, 2, 3};
  p.gm = {0};
  Values xt = p.xt, gm = p.gm;
  rf3sym::subunits(p, {0}, p.xt, xt, gm);
  return xt == p.xt && gm == p.gm;
}

static of3::PermInput component() {
  of3::PermInput p;
  p.n = 3;
  p.dense = 1;
  p.asym = {1, 1, 2};
  p.ri = {1, 1, 1};
  p.name = {"A", "B", "R"};
  p.xt = {1, 0, 0, 6, 0, 0, 0, 0, 0};
  p.gm = {1, 1, 1};
  return p;
}

static bool duplicate() {
  auto p = component();
  p.perms[{1, 1}] = {{"A", "B"}, {"A", "A"}};
  Values xt = p.xt, gm = p.gm;
  const Values x = {1, 0, 0, 2, 0, 0, 0, 0, 0};
  rf3sym::residues(rf3sym::groups(p, {0, 1, 2}), {1, 1, 1}, x, xt, gm);
  if (xt == p.xt && gm == p.gm) return true;
  std::fprintf(stderr, "residue x=(%g,%g), expected x=(1,6)\n", xt[0], xt[3]);
  return false;
}

static bool naming(const std::vector<std::string>& bad) {
  auto p = component();
  // C is outside the crop. Keep the valid swap in its original order.
  p.perms[{1, 1}] = {{"A", "B", "C"}, bad, {"B", "A", "C"}};
  const auto gs = rf3sym::groups(p, {0, 1, 2});
  const std::vector<std::vector<std::vector<int>>> expected = {{{0, 1}, {1, 0}}};
  if (gs != expected) {
    std::fprintf(stderr, "unexpected group for naming of width %zu\n", bad.size());
    return false;
  }
  Values xt = p.xt, gm = {1, 0, 1};
  const Values x = {6, 0, 0, 1, 0, 0, 0, 0, 0};
  rf3sym::residues(gs, {1, 1, 1}, x, xt, gm);
  return xt == x && gm == Values{0, 1, 1};
}

int main(int argc, char** argv) {
  const std::string which = argc > 1 ? argv[1] : "all";
  bool ok = true, ran = false;
  auto check = [&](const char* name, auto test) {
    if (which != "all" && which != name) return;
    ran = true;
    if (!test()) { std::fprintf(stderr, "FAIL %s\n", name); ok = false; }
  };
  check("masked", [] { return copies(true, false, 20, 10, true); });
  check("reverse", [] { return copies(false, true, 20, 10, true); });
  check("far", [] { return copies(true, true, 2000020, 10, true); });
  check("swap", [] { return copies(true, true, 20, 10, true); });
  check("identity", [] { return copies(true, true, 10, 20, false); });
  check("duplicate", duplicate);
  check("base", [] {
    auto p = component();
    p.perms[{1, 1}] = {{"A", "A"}, {"A", "B"}};
    return rf3sym::groups(p, {0, 1, 2}).empty();
  });
  check("foreign", [] {
    auto p = component();
    p.asym[2] = 1;   // R exists in this component, outside the identity's slots.
    p.perms[{1, 1}] = {{"A", "B"}, {"B", "R"}};
    return rf3sym::groups(p, {0, 1, 2}).empty();
  });
  check("short", [] { return naming({"B"}); });
  check("long", [] { return naming({"B", "A", "C", "D"}); });
  check("partial", [] { return naming({"B", "C", "A"}); });
  check("empty", empty);
  if (!ok || !ran) return 1;
  std::printf("PASS %s\n", which.c_str());
  return 0;
}

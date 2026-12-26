// CPU regression for file-chain identity and bijective atom namings in of3::permuteTruth.
#include "of3perm.h"
#include <cstdio>
#include <initializer_list>
#include <vector>

static std::vector<double> xyz(std::initializer_list<double> xs) {
  std::vector<double> points;
  for (double x : xs) points.insert(points.end(), {x, 0, 0});
  return points;
}

// Matching can rotate the prediction for scoring, but must copy the original truth slots exactly.
static int check(const char* label, const of3::PermInput& p, const std::vector<int>& keep,
                 const std::vector<double>& xp, const std::vector<double>& want,
                 const std::vector<double>& mask) {
  std::vector<double> xt, gm;
  of3::permuteTruth(p, keep, xp, xt, gm);
  if (xt == want && gm == mask) return 0;
  std::fprintf(stderr, "FAIL %s: got x", label);
  for (size_t i = 0; i < xt.size(); i += 3) std::fprintf(stderr, " %g", xt[i]);
  std::fprintf(stderr, ", mask");
  for (double v : gm) std::fprintf(stderr, " %g", v);
  std::fprintf(stderr, "\n");
  return 1;
}

static of3::PermInput twoAtoms() {
  of3::PermInput p;
  p.n = 2; p.dense = 1;
  p.ent = {1, 1}; p.sym = {0, 0}; p.asym = {4, 4};
  p.molTok = {0, 1}; p.ri = {7, 7}; p.ligand = {1, 1};
  p.centre = {-1, -1};  // no fitted transform, so only the naming affects the score
  p.name = {"A", "B"}; p.xt = xyz({1, 5}); p.gm = {1, 1};
  return p;
}

int main() {
  int failures = 0;
  {
    // Two file chains share a feature chain, residue index and atom name.
    auto p = twoAtoms();
    p.keyAsym = {11, 22}; p.name = {"A", "A"}; p.gm = {1, 0};
    failures += check("distinct components", p, {0, 1}, p.xt, p.xt, p.gm);
    failures += check("cropped component", p, {0}, xyz({1}), xyz({1}), {1});
  }
  {
    // The centres force a copy swap. Only the matched truth copy on file chain 22 can exchange A/B.
    of3::PermInput p;
    p.n = 2; p.dense = 3;
    p.ent = {1, 1}; p.sym = {0, 1}; p.asym = {4, 5}; p.keyAsym = {11, 22};
    p.molTok = {0, 0}; p.ri = {7, 7}; p.ligand = {0, 0}; p.centre = {0, 3};
    p.name = {"C", "A", "B", "C", "A", "B"};
    p.xt = xyz({0, 1, 5, 10, 11, 15}); p.gm = {1, 1, 1, 1, 1, 0};
    p.perms[{22, 7}] = {{"C", "A", "B"}, {"C", "B", "A"}};
    const auto xp = xyz({10, 15, 11, 0, 1, 5});
    failures += check("matched file chain", p, {0, 1}, xp, xp, {1, 0, 1, 1, 1, 1});
  }
  {
    auto p = twoAtoms();
    auto& rows = p.perms[{4, 7}];
    // A repeated target would score better by counting the same resolved slot twice.
    rows = {{"A", "B"}, {"A", "A"}};
    p.gm = {1, 0};
    failures += check("duplicate target", p, {0, 1}, xyz({2, 1}), p.xt, p.gm);
    p.gm = {1, 1};
    rows.push_back({"B", "A"});
    failures += check("later valid swap", p, {0, 1}, xyz({2, 1}), xyz({5, 1}), p.gm);
    rows = {{"A", "B", "A"}, {"A", "A", "B"}};
    failures += check("duplicate source", p, {0, 1}, xyz({5, 1}), p.xt, p.gm);

    // Check the whole permutation before restricting to B. A remains a legal truth target.
    rows = {{"A", "B"}, {"A", "A"}};
    failures += check("duplicate outside crop", p, {1}, xyz({1}), xyz({5}), {1});
    rows = {{"A", "B"}, {"X", "A"}};
    failures += check("foreign name outside crop", p, {1}, xyz({1}), xyz({5}), {1});
    rows = {{"A", "B"}, {"B", "A"}};
    failures += check("valid cropped swap", p, {1}, xyz({1}), xyz({1}), {1});
  }
  if (failures) return 1;
  std::puts("PASS of3perm_component_naming_test");
}

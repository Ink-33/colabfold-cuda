// Offline regression for empty and mismatched-length P.perms entries in b2::symmetryTruth.
// g++ -std=c++17 -O1 -fsanitize=address,undefined grad/boltz2sym_perms_bounds_test.cpp -o /tmp/boltz2sym_perms_bounds_test && /tmp/boltz2sym_perms_bounds_test
#include "boltz2sym.h"
#include <cassert>
#include <iostream>
#include <random>
#include <vector>

static of3::PermInput makeLigand() {
  of3::PermInput P;
  P.n = 2; P.dense = 1;
  P.ent = {0, 0}; P.sym = {0, 0}; P.asym = {0, 0}; P.molTok = {0, 1}; P.ri = {1, 1};
  P.centre = {0, 1}; P.ligand = {1, 1};
  P.name = {"C1", "C2"};
  P.xt = {0, 0, 0, 2, 0, 0};
  P.gm = {1, 1};
  return P;
}

int main() {
  const std::vector<int> keep = {0, 1};
  const std::vector<double> xp = {0, 0, 0, 2, 0, 0};
  const std::vector<std::string> standard = {"", ""};
  std::mt19937_64 gen(7);

  // 1. Empty P.perms[mol] entry must not dereference namings[0].
  {
    of3::PermInput P = makeLigand();
    P.perms[{0, 1}] = {};
    std::vector<double> xtOut, gmOut;
    (void)b2::symmetryTruth(P, keep, xp, standard, gen, xtOut, gmOut);
    assert(xtOut == P.xt && gmOut == P.gm);
  }

  // 2. Mismatched-length naming in P.perms[mol] must not read past nm[q].
  {
    of3::PermInput P = makeLigand();
    P.perms[{0, 1}] = {{"C1", "C2"}, {"C1"}};
    std::vector<double> xtOut, gmOut;
    (void)b2::symmetryTruth(P, keep, xp, standard, gen, xtOut, gmOut);
    assert(xtOut == P.xt && gmOut == P.gm);
  }

  // 3. Empty first naming entry must also be skipped safely.
  {
    of3::PermInput P = makeLigand();
    P.perms[{0, 1}] = {{}, {"C1", "C2"}};
    std::vector<double> xtOut, gmOut;
    (void)b2::symmetryTruth(P, keep, xp, standard, gen, xtOut, gmOut);
    assert(xtOut == P.xt && gmOut == P.gm);
  }

  std::cout << "boltz2sym P.perms bounds tests passed\n";
  return 0;
}

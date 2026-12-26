// Offline regression for chain-copy bijection violation on NaN/Inf d2 and std::out_of_range on rmsd == +Inf in of3::permuteTruth.
// g++ -std=c++17 -O1 -fsanitize=address,undefined grad/of3perm_bijection_overflow_test.cpp -o /tmp/of3perm_bijection_overflow_test && /tmp/of3perm_bijection_overflow_test
#include "of3perm.h"
#include <cassert>
#include <cmath>
#include <iostream>
#include <limits>
#include <vector>

static of3::PermInput makeHomodimer(const std::vector<double>& xt) {
  of3::PermInput P;
  P.n = 2; P.dense = 1;
  P.ent = {1, 1}; P.sym = {0, 1}; P.asym = {0, 1}; P.molTok = {0, 0}; P.ri = {0, 0};
  P.centre = {0, 1}; P.ligand = {0, 0};
  P.name = {"CA", "CA"};
  P.xt = xt;
  P.gm = {1, 1};
  return P;
}

int main() {
  const std::vector<int> keep = {0, 1};

  // 1. Predicted copy 1 with NaN coordinate must still map to the unused truth copy 1 (preserving bijection).
  {
    of3::PermInput P = makeHomodimer({0, 0, 0, 10, 0, 0});
    const double qnan = std::numeric_limits<double>::quiet_NaN();
    std::vector<double> xp = {0, 0, 0, qnan, 0, 0};
    std::vector<double> xtOut, gmOut;
    of3::permuteTruth(P, keep, xp, xtOut, gmOut);
    // Truth copies 0 (x=0) and 1 (x=10) must both appear once (not {0, 0}).
    assert((xtOut[0] == 0.0 && xtOut[3] == 10.0) || (xtOut[0] == 10.0 && xtOut[3] == 0.0));
  }

  // 2. Finite huge coordinates causing sum overflow to +Inf (rmsd == +Inf) must not leave `best` empty and throw std::out_of_range.
  {
    of3::PermInput P = makeHomodimer({-5e153, 0, 0, -5e153, 0, 0});
    std::vector<double> xp = {5e153, 0, 0, 5e153, 0, 0};
    std::vector<double> xtOut, gmOut;
    of3::permuteTruth(P, keep, xp, xtOut, gmOut);
    assert(xtOut.size() == 6 && gmOut.size() == 2);
    assert(xtOut[0] == -5e153 && xtOut[3] == -5e153);
  }

  std::cout << "of3perm bijection and overflow tests passed\n";
  return 0;
}

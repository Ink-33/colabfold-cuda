// Offline regression for empty-token/OOB ligand frames in rf3::frames/rf3::paeLoss and n==2 in binOf/binOfF.
// g++ -std=c++17 -O1 -fsanitize=address,undefined -pthread grad/rf3loss_frames_bounds_test.cpp -o /tmp/rf3loss_frames_bounds_test && /tmp/rf3loss_frames_bounds_test
#include "rf3loss.h"
#include <cassert>
#include <cmath>
#include <iostream>
#include <vector>

int main() {
  // 1. binOf / binOfF must not divide by zero when n == 2 or n <= 1.
  assert(rf3::binOf(10.0, 32.0, 2) == 0);
  assert(rf3::binOf(20.0, 32.0, 2) == 1);
  assert(rf3::binOfF(10.0f, 32.0, 2) == 0);
  assert(rf3::binOfF(20.0f, 32.0, 2) == 1);
  assert(rf3::binOf(10.0, 32.0, 1) == 0);
  assert(rf3::binOfF(10.0f, 32.0, 1) == 0);

  // 2. Ligand frame referencing an empty token (L.start[2] == -1) or out-of-range token index must not cause OOB.
  of3::Layout L;
  L.n = 3; L.dense = 1;
  L.exists = {1, 1, 0};
  L.protein = {0, 0, 0}; L.dna = {0, 0, 0}; L.rna = {0, 0, 0}; L.ligand = {1, 1, 1}; L.atomized = {1, 1, 1};
  L.start = {0, 1, -1}; L.asym = {0, 0, 0};
  std::vector<int> names(3 * 4, 0);
  std::vector<std::array<int, 4>> lig = {{0, 0, 1, 2}, {3, 0, 1, 1}, {-1, 0, 1, 1}};
  rf3::Frames F = rf3::frames(L, names.data(), lig);
  assert(F.has[0] == 0);

  // 3. Even if a caller manually builds Frames with has[0]==1 and a negative atom slot, paeLoss must not read gm[-1].
  F.has[0] = 1;
  F.f[0] = {0, 1, -1};
  std::vector<double> x(3 * 3, 0.0), xt(3 * 3, 0.0), gm = {1.0, 1.0, 0.0};
  const int K = 64;
  std::vector<double> logits(3 * 3 * K, 0.0);
  double loss = rf3::paeLoss(F, 3, x, xt, gm, logits.data(), K, 1.0, nullptr);
  assert(std::isfinite(loss) && loss == 0.0);

  std::cout << "rf3loss frames bounds tests passed\n";
  return 0;
}

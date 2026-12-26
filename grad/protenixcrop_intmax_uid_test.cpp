// Offline regression for INT_MAX chain overflow, invalid crop method index, and uid == -1 collision in pxcrop::crop.
// g++ -std=c++17 -O1 -fsanitize=address,undefined grad/protenixcrop_intmax_uid_test.cpp -o /tmp/protenixcrop_intmax_uid_test && /tmp/protenixcrop_intmax_uid_test
#include "protenixcrop.h"
#include <cassert>
#include <climits>
#include <iostream>
#include <vector>

static pxcrop::Draws fixedDraws(int method, int pickSize, int pickStart) {
  pxcrop::Draws D;
  D.choice = [method](const std::vector<double>&) { return method; };
  int call = 0;
  D.randint = [pickSize, pickStart, call](int lo, int hi) mutable {
    if (call == 0) { ++call; return std::max(lo, std::min(hi - 1, pickSize)); }
    if (call == 1) { ++call; return std::max(lo, std::min(hi - 1, pickStart)); }
    return lo;
  };
  D.randperm = [](int m) { std::vector<int> p(m); for (int i = 0; i < m; ++i) p[i] = i; return p; };
  return D;
}

int main() {
  // 1. Chain ID == INT_MAX must not trigger signed overflow (INT_MAX + 1) or OOM.
  {
    std::vector<pxcrop::Token> tok = {{INT_MAX, {0, 0, 0}, true, 0, 2}};
    auto D = fixedDraws(0, 1, 0);
    auto c = pxcrop::crop(tok, 1, {INT_MAX}, D);
    assert(c.keep == std::vector<int>({0}));
  }

  // 2. Out-of-range method index from D.choice must throw instead of reading names[method] OOB.
  for (int bad : {-1, 3}) {
    std::vector<pxcrop::Token> tok = {{0, {0, 0, 0}, true, 0, 2}};
    auto D = fixedDraws(bad, 1, 0);
    bool threw = false;
    try { (void)pxcrop::crop(tok, 1, {0}, D); } catch (const std::runtime_error&) { threw = true; }
    assert(threw);
  }

  // 3. Multiple non-adjacent empty tokens (uid == -1) must not collide into one span and throw "invalid crop indices".
  {
    std::vector<pxcrop::Token> tok = {
        {0, {0, 0, 0}, false, -1, 0},
        {0, {1, 0, 0}, true, 1, 2},
        {0, {2, 0, 0}, false, -1, 0},
        {0, {3, 0, 0}, false, -1, 0},
    };
    auto D = fixedDraws(0, 2, 1);
    auto c = pxcrop::crop(tok, 2, {0}, D);
    assert(c.keep == std::vector<int>({1, 2}));
  }

  // 4. Spatial crop with an excluded empty token (uid == -1) must not drop unrelated included empty tokens.
  {
    std::vector<pxcrop::Token> tok = {
        {0, {0, 0, 0}, true, 1, 2},
        {0, {1, 0, 0}, false, -1, 0},
        {0, {2, 0, 0}, false, -1, 0},
    };
    auto D = fixedDraws(1, 0, 0);
    auto c = pxcrop::crop(tok, 2, {0}, D);
    assert(c.keep == std::vector<int>({0, 1}));
  }

  std::cout << "protenixcrop INT_MAX, method, and uid == -1 tests passed\n";
  return 0;
}

// g++ -std=c++17 -O3 -Ief2/src tests/ef2_pae_min_test.cpp -o /tmp/ef2_pae_min_test && /tmp/ef2_pae_min_test
#include "pae_min.cuh"
#include <cstdio>
#include <cstring>
#include <random>

static bool check(const std::vector<float>& pae, const std::vector<int>& chain, const std::vector<char>& frame) {
  const int n = (int)chain.size(), nc = 1 + *std::max_element(chain.begin(), chain.end());
  std::vector<double> ref((size_t)nc * nc, INFINITY);
  for (int i = 0; i < n; ++i) for (int j = 0; j < n; ++j) {
    double& m = ref[(size_t)chain[i] * nc + chain[j]];
    if (frame[i]) m = std::min(m, (double)pae[(size_t)i * n + j]);
  }
  auto got = ef2_output::chainPairPaeMin(pae.data(), n, nc, chain, frame);
  return got.size() == ref.size() && !std::memcmp(got.data(), ref.data(), ref.size() * sizeof(double));
}

int main() {
  std::mt19937 rng(71);
  for (int n : {1, 3, 4, 15, 16, 279, 678, 1000, 1357}) {
    std::vector<float> pae((size_t)n * n);
    for (auto& x : pae) x = (float)rng() / 134217728.f;
    std::vector<int> chain(n);
    std::vector<char> frame(n, 0);
    if (!check(pae, chain, frame)) return 1;
    std::fill(frame.begin(), frame.end(), 1);
    if (!check(pae, chain, frame)) return 2;
    if (n >= 4) {
      pae[0] = NAN; pae[1] = -0.f; pae[2] = 0.f; pae[3] = INFINITY;
      if (!check(pae, chain, frame)) return 3;
    }
    for (int run : {1, 3, 4, 5, 31, 128}) {
      for (int i = 0; i < n; ++i) {
        chain[i] = (i / run) % 3;
        frame[i] = chain[i] != 1 && i % 7 != 4;
      }
      if (!check(pae, chain, frame)) return 4;
    }
  }
  std::puts("PASS ef2_pae_min_test");
}

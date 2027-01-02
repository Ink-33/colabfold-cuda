#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace ef2_output {
inline std::vector<double> chainPairPaeMin(const float* pae, int n, int nc,
                                          const std::vector<int>& chain, const std::vector<char>& frame) {
  std::vector<double> result((size_t)nc * nc, INFINITY);
  // A chain can occur in multiple runs. Only the row token needs a frame.
  std::vector<int> ends;
  for (int j = 1; j <= n; ++j)
    if (j == n || chain[j] != chain[j - 1]) ends.push_back(j);
  for (int i = 0; i < n; ++i) {
    if (!frame[i]) continue;
    const float* row = pae + (size_t)i * n;
    double* dst = result.data() + (size_t)chain[i] * nc;
    // For fragmented layouts direct indexing is cheaper than walking short runs.
    if (ends.size() * 4 > (size_t)n) {
      for (int j = 0; j < n; ++j) {
        double& cell = dst[chain[j]];
        cell = std::min(cell, (double)row[j]);
      }
      continue;
    }
    int start = 0;
    for (int end : ends) {
      double& cell = dst[chain[start]];
      float m = (float)cell;
      for (int j = start; j < end; ++j) m = std::min(m, row[j]);
      cell = m;
      start = end;
    }
  }
  return result;
}
}  // namespace ef2_output

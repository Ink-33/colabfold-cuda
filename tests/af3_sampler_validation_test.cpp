// g++ -std=c++17 -O2 -fsanitize=address,undefined -Iaf3/src tests/af3_sampler_validation_test.cpp -o /tmp/af3_sampler_validation_test && /tmp/af3_sampler_validation_test
// Regression test for validateDiffusionOptions(opt, steps) in af3/src/sampler.cuh:
// verifies incompatible per-job sampler flags return false instead of terminating --serve via lfExit(1).
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

struct MockModel {
  std::map<std::string, double> values;
  bool flag(const std::string& k) const {
    auto it = values.find(k);
    return it != values.end() && it->second != 0.0;
  }
  bool has(const std::string& k) const { return values.count(k) != 0; }
  double meta(const std::string& k) const { return values.at(k); }
};
static MockModel M;

#define LF_SAMPLER_OPTIONS_ONLY
#include "sampler.cuh"

int main() {
  // 1. Chai-1 dialect rejects --update=multistep and --schedule-split.
  M.values.clear();
  M.values["trunk.dialect.chaiSampler"] = 1.0;
  {
    DiffusionOptions opt;
    assert(validateDiffusionOptions(opt, 25));

    DiffusionOptions ms;
    assert(diffusionFlag("--update=multistep", ms) == 1);
    assert(!validateDiffusionOptions(ms, 25));

    DiffusionOptions sp;
    assert(diffusionFlag("--schedule-split=5.0:10", sp) == 1);
    assert(!validateDiffusionOptions(sp, 25));
  }

  // 2. AF3 dialect (scheduleTail == 0) checks splitAbove < steps.
  M.values.clear();
  {
    DiffusionOptions sp;
    assert(diffusionFlag("--schedule-split=5.0:10", sp) == 1);
    assert(!validateDiffusionOptions(sp, 10));  // splitAbove == steps -> invalid
    assert(!validateDiffusionOptions(sp, 5));   // splitAbove > steps  -> invalid
    assert(validateDiffusionOptions(sp, 11));   // splitAbove < steps  -> valid
  }

  // 3. Non-AF3 scheduleTail (e.g. Boltz=1, Protenix=2, IntelliFold=3) rejects --schedule-split, allows default.
  for (int tail : {1, 2, 3}) {
    M.values.clear();
    M.values["trunk.dialect.sampler.scheduleTail"] = (double)tail;
    DiffusionOptions def;
    assert(validateDiffusionOptions(def, 25));

    DiffusionOptions sp;
    assert(diffusionFlag("--schedule-split=5.0:10", sp) == 1);
    assert(!validateDiffusionOptions(sp, 25));
  }

  std::printf("af3_sampler_validation_test: ok\n");
  return 0;
}

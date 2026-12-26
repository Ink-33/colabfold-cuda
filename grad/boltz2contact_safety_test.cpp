// Standalone pure-CPU safety tests for grad/boltz2contact.h.
#include <climits>
#include <cmath>
#include <cstdio>
#include <limits>
#include <random>
#include <stdexcept>
#include <vector>
#include "boltz2contact.h"

static b2contact::Token makeToken(int asym, int res, int mol, std::vector<std::array<float, 3>> atoms) {
  b2contact::Token t;
  t.asym = asym;
  t.res = res;
  t.mol = mol;
  t.resolved = true;
  t.atoms = std::move(atoms);
  return t;
}

int main() {
  using namespace b2contact;

  // 1. within64 must propagate NaN coordinates (returning false like numpy np.min(cdist) < cutoff).
  {
    std::vector<std::array<float, 3>> a = {{{0.f, 0.f, 0.f}}, {{NAN, 0.f, 0.f}}};
    std::vector<std::array<float, 3>> b = {{{1.f, 0.f, 0.f}}};
    if (within64(a, b, 5.0)) {
      fprintf(stderr, "FAIL: within64 silently ignored NaN coordinate\n");
      return 1;
    }
  }

  // 2. Pocket distance check must also reject tokens containing NaN coordinates.
  {
    std::vector<Token> T = {
        makeToken(0, 0, NONPOLYMER, {{{0.f, 0.f, 0.f}}}),
        makeToken(1, 0, PROTEIN, {{{1.f, 0.f, 0.f}}, {{NAN, 0.f, 0.f}}}),
    };
    Options o;
    o.pocketProp = 0.5;
    o.contactProp = 0.0;
    o.geometricP = 0.0;
    int calls = 0;
    Rng r;
    r.random = [&calls] { return calls++ == 0 ? 0.1 : 0.9; };
    r.pick = [](int) { return 0; };
    r.geometric = [](double) { return 1L; };
    r.sample = [](int, int k) { std::vector<int> v(k); for (int i = 0; i < k; ++i) v[i] = i; return v; };
    Conditioning c = sample(T, o, r);
    if (c.conditioned()) {
      fprintf(stderr, "FAIL: pocket distance loop accepted token with NaN coordinate\n");
      return 1;
    }
  }

  // 3. contactProp >= 1.0 must throw invalid_argument instead of looping forever.
  {
    std::vector<Token> T = {makeToken(0, 0, PROTEIN, {{{0.f, 0.f, 0.f}}})};
    Options o;
    o.pocketProp = 0.0;
    o.contactProp = 1.0;
    int draws = 0;
    Rng r;
    r.random = [&draws] {
      if (++draws > 16) throw std::runtime_error("infinite contact loop");
      return 0.5;
    };
    r.pick = [](int) { return 0; };
    r.geometric = [](double) { return 1L; };
    r.sample = [](int, int) { return std::vector<int>{}; };
    bool caught = false;
    try { (void)sample(T, o, r); } catch (const std::invalid_argument&) { caught = true; }
    if (!caught) {
      fprintf(stderr, "FAIL: contactProp=1.0 did not throw invalid_argument\n");
      return 1;
    }
  }

  // 4. engineRng geometric(1.0) must return 1 (matching NumPy) without std::geometric_distribution UB,
  //    and invalid geometricP / LONG_MAX geometric draws must be handled safely.
  {
    std::mt19937_64 g(42);
    Rng r = engineRng(g);
    if (r.geometric(1.0) != 1L) {
      fprintf(stderr, "FAIL: engineRng.geometric(1.0) != 1\n");
      return 1;
    }
    bool caughtBadP = false;
    try { (void)r.geometric(1.5); } catch (const std::invalid_argument&) { caughtBadP = true; }
    if (!caughtBadP) {
      fprintf(stderr, "FAIL: engineRng.geometric(1.5) did not throw\n");
      return 1;
    }
    std::vector<Token> T = {
        makeToken(0, 0, NONPOLYMER, {{{0.f, 0.f, 0.f}}}),
        makeToken(1, 0, PROTEIN, {{{1.f, 0.f, 0.f}}}),
        makeToken(1, 1, PROTEIN, {{{1.5f, 0.f, 0.f}}}),
    };
    Options o;
    o.pocketProp = 0.5;
    o.contactProp = 0.0;
    o.geometricP = 1.0;
    int calls = 0;
    Rng rMax;
    rMax.random = [&calls] { return calls++ == 0 ? 0.1 : 0.9; };
    rMax.pick = [](int) { return 0; };
    rMax.geometric = [](double) { return std::numeric_limits<long>::max(); };
    rMax.sample = [](int, int k) { std::vector<int> v(k); for (int i = 0; i < k; ++i) v[i] = i; return v; };
    Conditioning c = sample(T, o, rMax);
    if (!c.conditioned()) {
      fprintf(stderr, "FAIL: LONG_MAX geometric draw failed to select pocket\n");
      return 1;
    }
  }

  // 5. Single-chain residue separation must not suffer signed int overflow UB on INT_MIN / INT_MAX.
  {
    std::vector<Token> T = {
        makeToken(0, INT_MIN, PROTEIN, {{{0.f, 0.f, 0.f}}}),
        makeToken(0, 0, PROTEIN, {{{1.f, 0.f, 0.f}}}),
    };
    Options o;
    o.pocketProp = 0.0;
    o.contactProp = 0.5;
    int calls = 0;
    Rng r;
    r.random = [&calls] { return calls++ == 0 ? 0.1 : 0.9; };
    r.pick = [](int) { return 0; };
    r.geometric = [](double) { return 1L; };
    r.sample = [](int, int) { return std::vector<int>{}; };
    Conditioning c = sample(T, o, r);
    if (c.cls[1] != CONTACT || c.cls[2] != CONTACT) {
      fprintf(stderr, "FAIL: single-chain INT_MIN residue separation skipped valid contact\n");
      return 1;
    }
  }

  // 6. tokens() must reject negative counts and out-of-range center indices.
  {
    int asym[1] = {0}, res[1] = {0}, mol[1] = {0};
    bool caughtNeg = false;
    try { (void)tokens(-1, 1, asym, res, mol, {}, {}, {}, {}); } catch (const std::invalid_argument&) { caughtNeg = true; }
    bool caughtOob = false;
    try { (void)tokens(1, 1, asym, res, mol, {5}, {1}, {0, 0, 0}, {1}); } catch (const std::out_of_range&) { caughtOob = true; }
    if (!caughtNeg || !caughtOob) {
      fprintf(stderr, "FAIL: tokens() bounds validation missing (neg=%d oob=%d)\n", caughtNeg, caughtOob);
      return 1;
    }
  }

  printf("PASS boltz2contact_safety_test\n");
  return 0;
}

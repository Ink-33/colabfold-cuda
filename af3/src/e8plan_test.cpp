// Pure-CPU test of af3/src/e8plan.h, the table of LF_DIFF_E8PLAN_OB0_SM89 (common.cuh): its parser, its lookup, the blocks it
// counts for a fold's memory plan (E8Plan::e8) and the blocks a fold's levels ask (e8pNeeds).
//   1. Spellings the parser must refuse, each with a reason: signs, spaces, 0x, hex floats, inf and nan, overflow and underflow,
//      a bound without digits on both sides of its point, LO >= HI, empty fields, a trailing or doubled comma, a mask of no or of
//      more than six hex digits, a NUL inside the string.
//   2. The lookup: the first listed band that holds tHat, LO <= tHat < HI at the float on each edge; the compiled table has no
//      band at or above 1e9.
//   3. The count: what the lookup leaves out of a mask at some float of 0 <= tHat < 1e9 - nothing for a band the earlier ones
//      hide or one that holds no float, all 24 where a float of the span is in no band - also on 200,000 tables drawn at random,
//      against the lookup at the floats on and around every bound.
//   4. A fold's levels against the count: inside the span no level asks a block that was not counted. At 1e9 and above a level
//      asks what the lookup gives there: all 24 under the compiled table, which has no band there and did not count two of them;
//      the blocks a band that reaches higher leaves out, counted where that band is a level's inside the span too (2e9:0@000180)
//      and not where an earlier band hides it there (1e9:0@ffffff,2e9:0@0: no pack counted, all 24 asked); all 24 under `none`,
//      which counted them.
//
// Build & run on pure CPU (no CUDA toolkit required):
//   g++ -std=c++17 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all -Iaf3/src af3/src/e8plan_test.cpp -o /tmp/e8plan_test && /tmp/e8plan_test

#include "e8plan.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace {

int gFails = 0, gChecks = 0;

void check(bool cond, const char* what, const std::string& text) {
  ++gChecks;
  if (!cond) {
    std::fprintf(stderr, "FAIL e8plan_test: %s [%s]\n", what, text.c_str());
    ++gFails;
  }
}

void bad(const char* text) {
  E8Plan p;
  std::string why;
  const bool refused = !e8pParse(text, p, why);
  check(refused && !why.empty() && p.bands.empty() && p.e8 == 0, "refused with a reason", std::string(text) + "] [" + why);
}

bool good(const char* text, size_t bands, uint32_t e8, E8Plan& p) {
  std::string why;
  const bool ok = e8pParse(text, p, why) && p.bands.size() == bands && p.e8 == e8 && p.text == text;
  char got[64];
  std::snprintf(got, sizeof got, "] [%zu bands, e8 %06x", p.bands.size(), (unsigned)p.e8);
  check(ok, "accepted with its bands and count", std::string(text) + got + (why.empty() ? "" : "] [" + why));
  return ok;
}

void at(const E8Plan& p, float tHat, uint32_t mask, int band) {
  int b = -2;
  const uint32_t m = e8pMaskAt(p, tHat, b);
  char line[200];
  std::snprintf(line, sizeof line, "%s at %.9g: f16=%06x band=%d, want %06x %d", p.text.c_str(), (double)tHat, (unsigned)m, b, (unsigned)mask, band);
  check(m == mask && b == band, "lookup", line);
}

void needs(const E8Plan& p, std::initializer_list<float> levels, uint32_t want, bool within) {
  const std::vector<float> l(levels);
  const uint32_t n = e8pNeeds(p, l.data(), (int)l.size());
  char line[240];
  std::snprintf(line, sizeof line, "%s over %zu levels up to %.9g: needs %06x (counted %06x), want %06x, inside the count %d", p.text.c_str(),
                l.size(), (double)*std::max_element(l.begin(), l.end()), (unsigned)n, (unsigned)p.e8, (unsigned)want, within ? 1 : 0);
  check(n == want && ((n & ~p.e8) == 0) == within, "levels", line);
}

// Tables drawn from bounds and masks that meet, nest, hide one another and leave gaps: the count must be exactly what the lookup
// leaves out of a mask at the floats on and around every bound of the span, between which its answer cannot change.
void randomTables() {
  const char* bound[] = {"0", "0.001", "1", "2", "2.0", "5.0000001", "5.0000002", "8", "8.0", "160", "4608", "999999000", "999999999", "1e9", "2e9", "1e12"};
  const char* mask[] = {"0", "ffffff", "000180", "000181", "1", "800000", "fffe7f", "a5a5a5"};
  const int nb = (int)(sizeof bound / sizeof *bound), nm = (int)(sizeof mask / sizeof *mask);
  std::mt19937 rng(12345);
  int tables = 0, hidden = 0, gaps = 0;
  for (int it = 0; it < 200000 && gFails < 20; ++it) {
    const int bands = 1 + (int)(rng() % 5);
    std::string text;
    for (int b = 0; b < bands; ++b) {
      const int hi = (int)(rng() % nb), lo = (int)(rng() % nb);
      text += std::string(b ? "," : "") + bound[hi] + ":" + bound[lo] + "@" + mask[rng() % nm];
    }
    E8Plan p;
    std::string why;
    if (!e8pParse(text, p, why)) { continue; }      // (LO >= HI by value)
    ++tables;
    uint32_t seen = 0, all = 0;
    bool gap = false;
    std::vector<double> cut = {0, E8P_TOP};
    for (const E8Plan::Band& b : p.bands) { cut.push_back(b.lo); cut.push_back(b.hi); all |= ~b.f16 & 0xffffffu; }
    for (double c : cut) {
      float around[7];
      around[0] = (float)c;
      for (int k = 1; k <= 3; ++k) {
        around[k] = std::nextafter(around[k - 1], std::numeric_limits<float>::infinity());
        around[3 + k] = std::nextafter(k == 1 ? around[0] : around[2 + k], -std::numeric_limits<float>::infinity());
      }
      for (float a : around) {
        if (!((double)a >= 0 && (double)a < E8P_TOP)) { continue; }
        int band = -1;
        seen |= ~e8pMaskAt(p, a, band) & 0xffffffu;
        gap = gap || band < 0;
        if (e8pNeeds(p, &a, 1) & ~p.e8) { check(false, "a level of the span asks a block that was not counted", text); }
      }
    }
    char got[64];
    std::snprintf(got, sizeof got, "] [the floats ask %06x, counted %06x", (unsigned)seen, (unsigned)p.e8);
    check(seen == p.e8, "the count is what the lookup asks", text + got);
    hidden += (all & ~p.e8) != 0;
    gaps += gap;
  }
  // (the draw must have reached the cases it is for: tables with a level in no band, and tables where the masks of all bands
  //  taken together hold more blocks than the lookup can ask)
  check(tables > 10000 && gaps > 1000 && hidden > 100, "the random tables cover gaps and hidden bands",
        std::to_string(tables) + " tables, " + std::to_string(gaps) + " with a gap, " + std::to_string(hidden) + " with a hidden band");
  std::printf("e8plan_test: %d of 200000 random tables valid, %d with a gap, %d with a hidden band\n", tables, gaps, hidden);
}

}  // namespace

int main() {
  // 1. refused: values a looser parser read as a mask or a bound...
  bad("8:0@-ffffffffffffffff");
  bad("8:0@123456,");
  bad("inf:-inf@ffffff");
  bad("1e999:1e-999@f");
  bad("0x1p3:0@0x181");
  // ...and the spellings strtod and strtoul take beyond decimal digits and hex digits
  bad(" 8:0@f"); bad("8: 0@f"); bad("8:0@ f"); bad("8:0@f "); bad("\t8:0@f");
  bad("+8:0@f"); bad("8:+0@f"); bad("-8:0@f"); bad("8:-1@f"); bad("8:-0@f"); bad("8:0@+f"); bad("8:0@-1");
  bad("8:0@0x181"); bad("0x8:0@f"); bad("8:0x0@f"); bad("0x1p3:0@f");
  bad("infinity:0@f"); bad("8:-inf@f"); bad("nan:0@f"); bad("8:nan@f"); bad("NAN:0@f");
  bad("1e999:0@f"); bad("8:1e-999@f"); bad("1e-400:0@f");
  bad("8.:0@f"); bad(".5:0@f"); bad("8e:0@f"); bad("8e+:0@f"); bad("8:0.@f"); bad("8,0:0@f");
  // bounds, fields, commas, the mask's width
  bad("8:8@f"); bad("2:8@f"); bad("0:0@f");
  bad(""); bad("bad"); bad("None"); bad("none "); bad("none,8:0@f"); bad("8:0@f,none");
  bad("8:0"); bad("8@f"); bad(":0@f"); bad("8:@f"); bad("8:0@"); bad("8"); bad("8:"); bad("8:0@f@f"); bad("8:0:0@f");
  bad("8:2@f,,2:0@f"); bad(",8:0@f"); bad("8:0@f,"); bad("8:0@f,8"); bad("8:0@f,8:0"); bad("8:0@f,8:0@"); bad("8:2@f;2:0@f");
  bad("8:0@1000000"); bad("8:0@0ffffff"); bad("8:0@fg"); bad("8:0@g"); bad("8:0@ffffffffffffffff");
  // a NUL inside the string: the text up to it is a table, the string is not
  for (const std::string& nul : {std::string("8:0@1\0junk", 10), std::string("8:0@1\0", 6), std::string("none\0", 5), std::string("\0", 1)}) {
    E8Plan q;
    std::string why;
    check(!e8pParse(nul, q, why) && !why.empty() && q.bands.empty() && q.e8 == 0 && q.text.size() == nul.size(), "a NUL refused with a reason", why);
  }

  // 2. the lookup. The compiled table: [8, 1e9) blocks 7 and 8, [2, 8) all 24, [0, 2) blocks 0, 7 and 8; 22 blocks counted
  E8Plan p;
  if (good("1e9:8.0@000180,8.0:2.0@ffffff,2.0:0@000181", 3, 0xfffe7fu, p)) {
    at(p, 4608.f, 0x000180u, 0); at(p, 8.28901768f, 0x000180u, 0); at(p, 8.f, 0x000180u, 0);
    at(p, std::nextafter(8.f, 0.f), 0xffffffu, 1); at(p, 7.7712841f, 0xffffffu, 1); at(p, 2.00574851f, 0xffffffu, 1); at(p, 2.f, 0xffffffu, 1);
    at(p, std::nextafter(2.f, 0.f), 0x000181u, 2); at(p, 1.04470503f, 0x000181u, 2); at(p, 0.00682637701f, 0x000181u, 2); at(p, 0.f, 0x000181u, 2);
    at(p, 1e9f, 0u, -1); at(p, std::nextafter(1e9f, 0.f), 0x000180u, 0); at(p, 3e38f, 0u, -1);      // (at and above the top: no band)
  }
  if (good("1e9:0@ffffff", 1, 0u, p)) { at(p, 4608.f, 0xffffffu, 0); at(p, 0.f, 0xffffffu, 0); at(p, 1e9f, 0u, -1); }   // (every block f16: no pack)
  if (good("none", 0, 0xffffffu, p)) { at(p, 4608.f, 0u, -1); at(p, 0.f, 0u, -1); }
  if (good("8:2@f,9:0@3", 2, 0xffffffu, p)) { at(p, 2.f, 0xfu, 0); at(p, 8.f, 0x3u, 1); at(p, 1.f, 0x3u, 1); at(p, 9.f, 0u, -1); }   // (first listed wins)
  if (good("0.7:0@1", 1, 0xffffffu, p)) { at(p, 0.7f, 0x1u, 0); at(p, std::nextafter(0.7f, 1.f), 0u, -1); }   // (0.7f is below the double 0.7)
  if (good("2.5e-1:0@A", 1, 0xffffffu, p)) { at(p, 0.125f, 0xau, 0); at(p, 0.25f, 0u, -1); }
  if (good("1E+2:1e1@AbCdEf,10:00.50@0", 2, 0xffffffu, p)) { at(p, 50.f, 0xabcdefu, 0); at(p, 10.f, 0xabcdefu, 0); at(p, 0.5f, 0u, 1); at(p, 0.25f, 0u, -1); }
  if (good("8:2@000000", 1, 0xffffffu, p)) { at(p, 4.f, 0u, 0); }

  // 3. the count
  good("1e9:8@000180,8:2@ffffff,2:0@000181", 3, 0xfffe7fu, p);      // (the whole span: 22 blocks)
  good("2:0@000181,8:2@ffffff,1e9:8@000180", 3, 0xfffe7fu, p);      // (listed upwards)
  good("1e10:0@000180", 1, 0xfffe7fu, p);                           // (past the top)
  good("1e9:2@ffffff,8:0@ffffff", 2, 0u, p);                        // (overlapping, the whole span, every block f16)
  good("8:0@ffffff", 1, 0xffffffu, p);                              // (nothing from 8 A up)
  good("1e9:8@ffffff,2:0@ffffff", 2, 0xffffffu, p);                 // (a gap from 2 to 8 A)
  good("1e9:1@ffffff", 1, 0xffffffu, p);                            // (nothing below 1 A)
  good("5:0@ffffff,1e9:5.000001@ffffff", 2, 0xffffffu, p);          // (a gap of 1e-6 A)
  good("999999999:0@ffffff", 1, 0u, p);                             // (1 A short of the top: no float in that stretch)
  good("999999000:0@ffffff", 1, 0xffffffu, p);                      // (1000 A short of it: floats there, in no band)
  good("5:0@ffffff,1e9:5@ffffff", 2, 0u, p);                        // (bands that meet)
  good("1e9:0@ffffff,8:2@000000", 2, 0u, p);                        // (a band the earlier one hides)
  good("1e9:2@ffffff,8:0@fffffe", 2, 0x000001u, p);                 // (hidden in part: counted where it shows)
  good("8:0@ffffff,8:0@000000,1e9:8@ffffff", 3, 0u, p);
  good("1e9:8@000180,8:2@ffffff,2:0@000181,1e9:0@000000", 4, 0xfffe7fu, p);
  good("5.0000001:0@ffffff,5.0000002:5.0000001@000000,1e9:5.0000002@ffffff", 3, 0u, p);      // (a band that holds no float)
  randomTables();

  // 4. a fold's levels against the count
  if (good("1e9:8.0@000180,8.0:2.0@ffffff,2.0:0@000181", 3, 0xfffe7fu, p)) {
    needs(p, {4608.f, 8.28901768f, 7.7712841f, 2.00574851f, 1.04470503f, 0.00682637701f}, 0xfffe7fu, true);
    needs(p, {7.7712841f, 2.00574851f}, 0u, true);
    needs(p, {2e9f, 4608.f, 1.f}, 0xffffffu, false);
    needs(p, {1e9f}, 0xffffffu, false);
    needs(p, {std::nextafter(1e9f, 0.f)}, 0xfffe7fu, true);
  }
  if (good("1e9:0@ffffff", 1, 0u, p)) { needs(p, {4608.f, 0.f}, 0u, true); needs(p, {2e9f, 4608.f}, 0xffffffu, false); }
  if (good("none", 0, 0xffffffu, p)) { needs(p, {2e9f, 4608.f, 0.f}, 0xffffffu, true); }
  if (good("8:0@ffffff", 1, 0xffffffu, p)) { needs(p, {4608.f, 1.f}, 0xffffffu, true); }
  // (levels of 1e9 and more under a band that holds them. Where the band is a level's inside the span too, what it leaves out
  //  was counted; at its HI, as in a gap, all 24. Where an earlier band hides it inside the span, nothing of it was counted)
  if (good("2e9:0@000180", 1, 0xfffe7fu, p)) { needs(p, {1.152e9f, 1.015e9f, 4608.f}, 0xfffe7fu, true); needs(p, {2e9f}, 0xffffffu, false); }
  if (good("1e9:0@ffffff,2e9:0@0", 2, 0u, p)) { needs(p, {4608.f, 1.f}, 0u, true); needs(p, {1.152e9f, 4608.f}, 0xffffffu, false); }
  // (every block f16 down to 2 A, none below: the 24 packs are counted, and first asked in the middle of the fold)
  if (good("1e9:2@ffffff,2:0@0", 2, 0xffffffu, p)) {
    needs(p, {4608.f, 2.00574851f}, 0u, true); needs(p, {4608.f, 1.04470503f}, 0xffffffu, true); needs(p, {1.152e9f, 4608.f}, 0xffffffu, true);
  }

  if (gFails != 0) {
    std::fprintf(stderr, "FAILED %d of %d check(s)\n", gFails, gChecks);
    return 1;
  }
  std::printf("PASS e8plan_test (%d checks)\n", gChecks);
  return 0;
}

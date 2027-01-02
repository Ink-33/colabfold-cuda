// e8plan.h - LF_DIFF_E8PLAN_OB0_SM89's table of noise bands (common.cuh), each with the blocks that keep the default step's f16
// query/key/value/gate. Host code alone - no CUDA, no environment, no exit - so that a test compiles this file by itself.
//   TABLE = none | BAND[,BAND...]        BAND = HI:LO@HEX
//   HI, LO  A. Decimal digits, then optionally a point and digits, then optionally e or E, an optional sign and digits: 8, 8.0, 2.5e-1, 1e9.
//           Nothing else strtod would take: no sign, no space, no inf or nan, no hex float. Finite, in a double's range, LO < HI.
//   HEX     one to six hex digits, no sign and no 0x: bit b is block b.
// A band holds the steps with LO <= tHat < HI. Where bands overlap, the first listed one that holds a tHat is that step's. A tHat that
// no band holds keeps no block f16, and `none` is the table without a band. Every comma is followed by a whole band.
// A table speaks for 0 <= tHat < 1e9 A (E8P_TOP, the compiled table's span). The blocks it can give the e4m3 projection there
// (E8Plan::e8) are what the lookup itself leaves out of a mask at some level of that span: a band the earlier ones hide adds none, a
// level in no band adds all 24. The span is what the count covers, not a cutoff of levels: the plan is on for a fold only where no
// level asks a block that was not counted (e8pNeeds). A level of 1e9 A or more is in no band of the compiled table and asks all
// 24, so that table's fold is off. Under a band that reaches higher the fold stays on only where that band asks nothing uncounted:
// 2e9:0@000180 asks there what it asks below; 1e9:0@ffffff,2e9:0@0 counted no pack and asks all 24 there, so its fold is off.
// `none` counted all 24 and stays on.
#ifndef LF_E8PLAN_H
#define LF_E8PLAN_H
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string>
#include <vector>

inline constexpr double E8P_TOP = 1e9;
struct E8Plan {
  struct Band { double hi, lo; uint32_t f16; };
  std::vector<Band> bands;
  std::string text;
  uint32_t e8 = 0;      // (the blocks the table can give the e4m3 projection - all 24 for `none`: the packs a fold's memory plan counts)
};
// (the step's mask: the first listed band that holds its tHat, as the denoiser is given it; `band`: that band's index, -1 outside every one)
inline uint32_t e8pMaskAt(const E8Plan& p, float tHat, int& band) {
  for (size_t i = 0; i < p.bands.size(); ++i) {
    if ((double)tHat >= p.bands[i].lo && (double)tHat < p.bands[i].hi) { band = (int)i; return p.bands[i].f16; }
  }
  band = -1;
  return 0;
}
// (the blocks the steps at these levels ask the e4m3 projection for)
inline uint32_t e8pNeeds(const E8Plan& p, const float* tHats, int steps) {
  uint32_t e8 = 0;
  for (int s = 0; s < steps; ++s) {
    int band = -1;
    e8 |= ~e8pMaskAt(p, tHats[s], band) & 0xffffffu;
  }
  return e8;
}
// (one bound at s: the spelling above and no other, `end` after it. The conversion is strtod's, which must stop where the spelling
//  does: under a numeric locale whose decimal point is not '.', it would not, and the bound - the compiled table's too - is refused
//  with its reason. Nothing in af3/src sets a locale, so the process has C's)
inline bool e8pBound(const char* s, const char*& end, double& v) {
  auto digits = [](const char*& p) { const char* p0 = p; while (*p >= '0' && *p <= '9') { ++p; } return p > p0; };
  const char* p = s;
  if (!digits(p)) { return false; }
  if (*p == '.') { ++p; if (!digits(p)) { return false; } }
  if (*p == 'e' || *p == 'E') {
    ++p;
    if (*p == '+' || *p == '-') { ++p; }
    if (!digits(p)) { return false; }
  }
  errno = 0;
  char* stop = nullptr;
  v = std::strtod(s, &stop);
  end = p;
  return stop == p && errno != ERANGE && std::isfinite(v);
}
// (false, and what is wrong in `why`, where `text` is not a table: `p` then holds the text alone)
inline bool e8pParse(const std::string& text, E8Plan& p, std::string& why) {
  p = E8Plan{};
  p.text = text;
  // (a std::string can hold a NUL, which the walk below would take for the end: a table up to it is not the text)
  if (text.find('\0') != std::string::npos) { why = "a NUL character in the text"; return false; }
  if (text == "none") { p.e8 = 0xffffffu; return true; }
  std::vector<E8Plan::Band> bands;
  for (const char* s = text.c_str();;) {
    const std::string at = "band " + std::to_string(bands.size() + 1) + ": ";
    E8Plan::Band b{};
    const char* end = nullptr;
    if (!e8pBound(s, end, b.hi) || *end != ':') { why = at + "HI is not a finite decimal number followed by ':'"; return false; }
    s = end + 1;
    if (!e8pBound(s, end, b.lo) || *end != '@') { why = at + "LO is not a finite decimal number followed by '@'"; return false; }
    if (!(b.lo < b.hi)) { why = at + "LO is not below HI"; return false; }
    s = end + 1;
    int n = 0;
    for (;; ++n, ++s) {
      const int d = *s >= '0' && *s <= '9' ? *s - '0' : *s >= 'a' && *s <= 'f' ? *s - 'a' + 10 : *s >= 'A' && *s <= 'F' ? *s - 'A' + 10 : -1;
      if (d < 0 || n == 6) { break; }
      b.f16 = b.f16 * 16u + (uint32_t)d;
    }
    if (n == 0 || (*s != ',' && *s != 0)) { why = at + "HEX is not one to six hex digits followed by ',' or the end"; return false; }
    bands.push_back(b);
    if (*s == 0) { break; }
    ++s;
  }
  p.bands = bands;
  // (E8Plan::e8. Between two neighbouring bounds of the span every level has one mask, that of the least float there - asked of
  //  the lookup, so the count has its precedence - and a stretch that holds no float counts nothing)
  std::vector<double> cut = {0, E8P_TOP};
  for (const E8Plan::Band& b : bands) {
    if (b.lo > 0 && b.lo < E8P_TOP) { cut.push_back(b.lo); }
    if (b.hi > 0 && b.hi < E8P_TOP) { cut.push_back(b.hi); }
  }
  std::sort(cut.begin(), cut.end());
  for (size_t i = 0; i + 1 < cut.size(); ++i) {
    float t = (float)cut[i];
    if ((double)t < cut[i]) { t = std::nextafter(t, std::numeric_limits<float>::infinity()); }
    int band = -1;
    if ((double)t < cut[i + 1]) { p.e8 |= ~e8pMaskAt(p, t, band) & 0xffffffu; }
  }
  return true;
}
#endif

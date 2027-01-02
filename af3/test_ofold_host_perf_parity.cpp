// Standalone CPU parity & 7-round ABBA benchmark test for af3/src/ofold_host.cuh:
//   c++ -std=c++17 -O3 -ffp-contract=off -Wall -Wextra -Werror -pthread -I. af3/test_ofold_host_perf_parity.cpp -o /tmp/ofold_host_build_test && /tmp/ofold_host_build_test
#undef NDEBUG

#include "af3/src/ofold_host.cuh"

#include <algorithm>
#include <cassert>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <random>
#include <string>
#include <thread>
#include <unistd.h>
#include <vector>

namespace {

// Minimal pure-CPU stand-ins matching ofold.cuh's Host / Json / ScoreAtom / StructureScores / OfoldOut / OfoldScores.
struct TestJson {
  double num = 0.0;
  std::string str;
  std::vector<TestJson> arr;
  std::map<std::string, TestJson> obj;
  const TestJson* get(const std::string& k) const {
    auto it = obj.find(k);
    return it == obj.end() ? nullptr : &it->second;
  }
};

struct TestScoreAtom {
  size_t slot = 0;
  std::string chain;
};

struct TestStructureScores {
  bool clash = false;
  double disordered = 0.0;
};

struct TestHost {
  int T = 0;
  int A = 0;
  std::vector<int> tokMask, resIdx, chain, entity, sym, tokIdx, atomTok, cyc;
};

struct TestOfoldOut {
  TestJson ref;
  std::vector<TestScoreAtom> atoms;
  std::vector<char> frame;
  std::vector<float> live, contact;
  ptm::Layout L;
};

struct TestOfoldScores {
  std::vector<float> plddt, pae, term;
  double ptm = NAN;
  double iptm = NAN;
  double meanPlddt = 0.0;
  double ranking = 0.0;
  TestStructureScores ss{};
};

FILE* openOutTest(const std::string& path) {
  FILE* f = std::fopen(path.c_str(), "w");
  if (!f) {
    std::perror(path.c_str());
    std::abort();
  }
  return f;
}

void closeOutTest(FILE* f, const std::string& path) {
  const bool bad = std::ferror(f) != 0;
  if (std::fclose(f) != 0 || bad) {
    std::perror(path.c_str());
    std::abort();
  }
}

std::string readWholeFile(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  assert(in.good());
  return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

// Verbatim matrixText2 + ofoldMatrixText from common.cuh:4993 and ofold.cuh:620.
std::vector<std::string> matrixText2Ref(const float* m, int L) {
  return matrixjson::renderParts(
      m, L, L >= 128 ? (int)std::min<unsigned>(8, std::max<unsigned>(1, std::thread::hardware_concurrency())) : 1);
}

std::vector<std::string> ofoldMatrixTextRef(const std::vector<float>& m, const std::vector<int>& order) {
  const int n = (int)order.size();
  int i = 0;
  while (i < n && order[i] == i) ++i;
  if (i == n) return matrixText2Ref(m.data(), n);
  const int parts =
      n >= 128 ? (int)std::min<unsigned>(8, std::max<unsigned>(1, std::thread::hardware_concurrency())) : 1;
  std::vector<std::string> pieces(parts);
  matrixjson::forRanges(n, parts, [&](int k, int first, int end) {
    auto& text = pieces[k];
    text.reserve((size_t)(end - first) * n * 7 + 16);
    std::vector<float> row(n);
    if (first == 0) text += '[';
    for (int r = first; r < end; ++r) {
      const float* src = m.data() + (size_t)order[r] * n;
      for (int c = 0; c < n; ++c) row[c] = src[order[c]];
      text += r ? ",\n  [" : "[";
      matrixjson::appendRow(text, row.data(), n);
      text += ']';
    }
    if (end == n) text += ']';
  });
  return pieces;
}

// ============================================================================
// Verbatim Original Reference Oracles from ofold.cuh & ofold_graph80.cuh
// ============================================================================

struct RefCtxPlanes {
  std::vector<float> pairMask;
  std::vector<float> sameChain;
  std::vector<int> pairGroup;
  std::vector<int> bk;
};

constexpr int REF_INTER_PAIR[4][4] = {{4, 5, 6, 7}, {5, 8, 9, 10}, {6, 9, 11, 12}, {7, 10, 12, 13}};

RefCtxPlanes buildCtxPlanesReference(
    const TestHost& h, const std::vector<float>& tokMask, const std::vector<int>& modSafe) {
  const int T = h.T;
  RefCtxPlanes out;
  out.pairMask.assign((size_t)T * T, 0.f);
  out.sameChain.assign((size_t)T * T, 0.f);
  out.pairGroup.assign((size_t)T * T, 0);
  for (int i = 0; i < T; ++i) {
    for (int j = 0; j < T; ++j) {
      const size_t q = (size_t)i * T + j;
      out.pairMask[q] = tokMask[i] * tokMask[j];
      const bool same = h.chain[i] == h.chain[j];
      out.sameChain[q] = same ? out.pairMask[q] : 0.f;
      out.pairGroup[q] = same ? modSafe[i] : REF_INTER_PAIR[modSafe[i]][modSafe[j]];
    }
  }
  out.bk.assign((size_t)4 * T * T, 0);
  const size_t P = (size_t)T * T;
  for (int i = 0; i < T; ++i) {
    for (int j = 0; j < T; ++j) {
      const size_t q = (size_t)i * T + j;
      const bool sc = h.chain[i] == h.chain[j], sr = h.resIdx[i] == h.resIdx[j], se = h.entity[i] == h.entity[j];
      int d = h.resIdx[i] - h.resIdx[j];
      if (!h.cyc.empty() && h.cyc[j] > 0) {
        const float p = (float)h.cyc[j];
        d = (int)((float)d - p * std::nearbyintf((float)d / p));
      }
      const int r = std::clamp(d + 32, 0, 64), tt = std::clamp(h.tokIdx[i] - h.tokIdx[j] + 32, 0, 64);
      const int cc = std::clamp(h.sym[i] - h.sym[j] + 2, 0, 4);
      out.bk[q] = sc ? r : 65;
      out.bk[P + q] = sc && sr ? tt : 65;
      out.bk[2 * P + q] = se ? 1 : 0;
      out.bk[3 * P + q] = se ? cc : 5;
    }
  }
  return out;
}

void writeOfoldConfidencesReference(
    const std::string& stem, const TestHost& h, const TestOfoldOut& o, const TestOfoldScores& r) {
  const int T = h.T;
  std::vector<int> order;
  for (const auto& v : o.ref.get("tokens")->arr) order.push_back((int)v.num);
  const auto& ids = o.ref.get("token_chain_ids")->arr;
  const auto& res = o.ref.get("token_res_ids")->arr;

  std::string j = "{\"atom_chain_ids\": [";
  for (size_t k = 0; k < o.atoms.size(); ++k) {
    if (k) j += ", ";
    j += "\"" + o.atoms[k].chain + "\"";
  }
  j += "],\n \"atom_plddts\": [";
  for (size_t k = 0; k < o.atoms.size(); ++k) {
    if (k) j += ", ";
    char b[64];
    auto e = std::to_chars(b, b + sizeof b, r.plddt[o.atoms[k].slot], std::chars_format::fixed, 2);
    j.append(b, e.ptr);
  }
  j += "],\n \"contact_probs\": ";
  for (const auto& piece : ofoldMatrixTextRef(o.contact, order)) j += piece;
  j += ",\n \"pae\": ";
  for (const auto& piece : ofoldMatrixTextRef(r.pae, order)) j += piece;
  j += ",\n \"token_chain_ids\": [";
  for (int i = 0; i < T; ++i) {
    if (i) j += ", ";
    j += "\"" + ids[i].str + "\"";
  }
  j += "],\n \"token_res_ids\": [";
  for (int i = 0; i < T; ++i) {
    if (i) j += ", ";
    j += std::to_string((int)res[i].num);
  }
  j += "]}\n";
  FILE* f = openOutTest(stem + "_confidences.json");
  std::fwrite(j.data(), 1, j.size(), f);
  closeOutTest(f, stem + "_confidences.json");

  const int nc = o.L.nc();
  std::vector<std::string> cid(nc);
  for (int t = 0; t < T; ++t) {
    if (o.L.of[order[t]] >= 0) cid[o.L.of[order[t]]] = ids[t].str;
  }
  const ptm::Chains cs = ptm::chainScores(r.term.data(), T, o.L, o.frame.data());
  auto num = [](double v) {
    char b[32];
    if (std::isfinite(v)) std::snprintf(b, sizeof b, "%.2f", v);
    else std::snprintf(b, sizeof b, "null");
    return std::string(b);
  };
  auto list = [&](const std::vector<double>& v) {
    std::string s = "[";
    for (size_t a = 0; a < v.size(); ++a) s += (a ? ", " : "") + num(v[a]);
    return s + "]";
  };
  auto mat = [&](const std::vector<double>& v) {
    std::string s = "[";
    for (int a = 0; a < nc; ++a) {
      s += a ? ", [" : "[";
      for (int b = 0; b < nc; ++b) s += (b ? ", " : "") + num(v[(size_t)a * nc + b]);
      s += "]";
    }
    return s + "]";
  };
  std::vector<double> chainPl(nc, 0), cnt(nc, 0), paeMin((size_t)nc * nc, INFINITY), maxContact((size_t)nc * nc, NAN);
  for (const auto& a : o.atoms) {
    const int t = h.atomTok[a.slot], k = o.L.of[t];
    if (k >= 0) {
      chainPl[k] += r.plddt[a.slot];
      cnt[k] += 1;
    }
  }
  for (int k = 0; k < nc; ++k) chainPl[k] = cnt[k] ? chainPl[k] / cnt[k] : NAN;
  for (int i = 0; i < T; ++i) {
    for (int k = 0; k < T; ++k) {
      const int a = o.L.of[i], b = o.L.of[k];
      if (a < 0 || b < 0) continue;
      if (o.frame[i]) paeMin[(size_t)a * nc + b] = std::min(paeMin[(size_t)a * nc + b], (double)r.pae[(size_t)i * T + k]);
      if (k > i && !(a == b && std::abs(h.resIdx[i] - h.resIdx[k]) <= 6)) {
        double& m = maxContact[(size_t)a * nc + b];
        const double v = o.contact[(size_t)i * T + k];
        if (!(m >= v)) {
          m = v;
          maxContact[(size_t)b * nc + a] = v;
        }
      }
    }
  }
  std::string s = "{\n  \"chain_ids\": [";
  for (int a = 0; a < nc; ++a) s += (a ? ", \"" : "\"") + cid[a] + "\"";
  s += "],\n  \"chain_pair_iptm\": " + mat(cs.pair) + ",\n  \"chain_pair_max_contact\": " + mat(maxContact) +
       ",\n  \"chain_plddt\": " + list(chainPl) + ",\n  \"chain_ptm\": " + list(cs.ptm) + ",\n";
  if (nc > 1) s += "  \"chain_iptm\": " + list(cs.iptm) + ",\n";
  s += "  \"chain_pair_pae_min\": " + mat(paeMin) + ",\n";
  if (std::isfinite(r.iptm)) s += "  \"iptm\": " + num(r.iptm) + ",\n";
  char tail[256];
  std::snprintf(
      tail, sizeof tail,
      "  \"ptm\": %.2f,\n  \"ranking_score\": %.2f,\n  \"fraction_disordered\": %.2f,\n  \"has_clash\": %.1f,\n  \"mean_plddt\": %.2f\n}\n",
      r.ptm, r.ranking, r.ss.disordered, r.ss.clash ? 1.0 : 0.0, r.meanPlddt);
  s += tail;
  f = openOutTest(stem + "_summary_confidences.json");
  std::fwrite(s.data(), 1, s.size(), f);
  closeOutTest(f, stem + "_summary_confidences.json");
}

struct RefConfTextCache {
  std::vector<int> order;
  std::vector<std::string> contactText;
  std::string tail;
  std::vector<double> maxContact;
  std::vector<std::string> chainIds;
  int nc = 0;

  void build(const TestHost& h, const TestOfoldOut& o) {
    const int T = h.T;
    order.clear();
    order.reserve(T);
    for (const auto& v : o.ref.get("tokens")->arr) order.push_back((int)v.num);
    contactText = ofoldMatrixTextRef(o.contact, order);

    const auto& ids = o.ref.get("token_chain_ids")->arr;
    const auto& res = o.ref.get("token_res_ids")->arr;
    tail = ",\n \"token_chain_ids\": [";
    for (int i = 0; i < T; ++i) {
      if (i) tail += ", ";
      tail += "\"" + ids[i].str + "\"";
    }
    tail += "],\n \"token_res_ids\": [";
    for (int i = 0; i < T; ++i) {
      if (i) tail += ", ";
      tail += std::to_string((int)res[i].num);
    }
    tail += "]}\n";

    nc = o.L.nc();
    chainIds.resize(nc);
    for (int t = 0; t < T; ++t) {
      if (o.L.of[order[t]] >= 0) chainIds[o.L.of[order[t]]] = ids[t].str;
    }

    maxContact.assign((size_t)nc * (size_t)nc, NAN);
    for (int i = 0; i < T; ++i) {
      const int a = o.L.of[i];
      if (a < 0) continue;
      for (int k = i + 1; k < T; ++k) {
        const int b = o.L.of[k];
        if (b < 0 || (a == b && std::abs(h.resIdx[i] - h.resIdx[k]) <= 6)) continue;
        double& m = maxContact[(size_t)a * (size_t)nc + (size_t)b];
        const double v = o.contact[(size_t)i * (size_t)T + (size_t)k];
        if (!(m >= v)) {
          m = v;
          maxContact[(size_t)b * (size_t)nc + (size_t)a] = v;
        }
      }
    }
  }
};

void writeOfoldConfidencesCachedReference(
    const std::string& stem, const TestHost& h, const TestOfoldOut& o, const TestOfoldScores& r,
    const RefConfTextCache& tc) {
  const int T = h.T;
  const auto paeText = ofoldMatrixTextRef(r.pae, tc.order);

  std::string head;
  head.reserve(o.atoms.size() * 16 + 128);
  head += "{\"atom_chain_ids\": [";
  for (size_t k = 0; k < o.atoms.size(); ++k) {
    if (k) head += ", ";
    head += "\"" + o.atoms[k].chain + "\"";
  }
  head += "],\n \"atom_plddts\": [";
  for (size_t k = 0; k < o.atoms.size(); ++k) {
    if (k) head += ", ";
    char b[64];
    auto e = std::to_chars(b, b + sizeof b, r.plddt[o.atoms[k].slot], std::chars_format::fixed, 2);
    head.append(b, e.ptr);
  }
  head += "],\n \"contact_probs\": ";

  FILE* f = openOutTest(stem + "_confidences.json");
  std::fwrite(head.data(), 1, head.size(), f);
  for (const auto& piece : tc.contactText) std::fwrite(piece.data(), 1, piece.size(), f);
  const char* mid = ",\n \"pae\": ";
  std::fwrite(mid, 1, std::strlen(mid), f);
  for (const auto& piece : paeText) std::fwrite(piece.data(), 1, piece.size(), f);
  std::fwrite(tc.tail.data(), 1, tc.tail.size(), f);
  closeOutTest(f, stem + "_confidences.json");

  const int nc = tc.nc;
  const ptm::Chains cs = ptm::chainScores(r.term.data(), T, o.L, o.frame.data());
  auto num = [](double v) {
    char b[32];
    if (std::isfinite(v)) std::snprintf(b, sizeof b, "%.2f", v);
    else std::snprintf(b, sizeof b, "null");
    return std::string(b);
  };
  auto list = [&](const std::vector<double>& v) {
    std::string s = "[";
    for (size_t a = 0; a < v.size(); ++a) s += (a ? ", " : "") + num(v[a]);
    return s + "]";
  };
  auto mat = [&](const std::vector<double>& v) {
    std::string s = "[";
    for (int a = 0; a < nc; ++a) {
      s += a ? ", [" : "[";
      for (int b = 0; b < nc; ++b) s += (b ? ", " : "") + num(v[(size_t)a * (size_t)nc + (size_t)b]);
      s += "]";
    }
    return s + "]";
  };
  std::vector<double> chainPl(nc, 0.0), cnt(nc, 0.0), paeMin((size_t)nc * (size_t)nc, INFINITY);
  for (const auto& a : o.atoms) {
    const int t = h.atomTok[a.slot], k = o.L.of[t];
    if (k >= 0) {
      chainPl[k] += r.plddt[a.slot];
      cnt[k] += 1.0;
    }
  }
  for (int k = 0; k < nc; ++k) chainPl[k] = cnt[k] ? chainPl[k] / cnt[k] : NAN;
  for (int i = 0; i < T; ++i) {
    const int a = o.L.of[i];
    if (a < 0 || !o.frame[i]) continue;
    const float* prow = r.pae.data() + (size_t)i * (size_t)T;
    for (int k = 0; k < T; ++k) {
      const int b = o.L.of[k];
      if (b < 0) continue;
      double& mn = paeMin[(size_t)a * (size_t)nc + (size_t)b];
      if ((double)prow[k] < mn) mn = (double)prow[k];
    }
  }
  std::string s = "{\n  \"chain_ids\": [";
  for (int a = 0; a < nc; ++a) s += (a ? ", \"" : "\"") + tc.chainIds[a] + "\"";
  s += "],\n  \"chain_pair_iptm\": " + mat(cs.pair) + ",\n  \"chain_pair_max_contact\": " + mat(tc.maxContact) +
       ",\n  \"chain_plddt\": " + list(chainPl) + ",\n  \"chain_ptm\": " + list(cs.ptm) + ",\n";
  if (nc > 1) s += "  \"chain_iptm\": " + list(cs.iptm) + ",\n";
  s += "  \"chain_pair_pae_min\": " + mat(paeMin) + ",\n";
  if (std::isfinite(r.iptm)) s += "  \"iptm\": " + num(r.iptm) + ",\n";
  char tailBuf[256];
  std::snprintf(
      tailBuf, sizeof tailBuf,
      "  \"ptm\": %.2f,\n  \"ranking_score\": %.2f,\n  \"fraction_disordered\": %.2f,\n  \"has_clash\": %.1f,\n  \"mean_plddt\": %.2f\n}\n",
      r.ptm, r.ranking, r.ss.disordered, r.ss.clash ? 1.0 : 0.0, r.meanPlddt);
  s += tailBuf;
  f = openOutTest(stem + "_summary_confidences.json");
  std::fwrite(s.data(), 1, s.size(), f);
  closeOutTest(f, stem + "_summary_confidences.json");
}

// ============================================================================
// Synthetic Complex / Adversarial Scenario Builder
// ============================================================================

enum class ChainLayoutKind {
  Contiguous,
  CoarseInterleaved,
  FineInterleaved,
};

struct Scenario {
  TestHost h;
  std::vector<float> tokMaskF;
  std::vector<int> modSafe;
  TestOfoldOut o;
  TestOfoldScores r0, r1;
};

Scenario makeScenario(
    int T, uint64_t seed, ChainLayoutKind layoutKind, bool withCyclicTies,
    bool withSpecialFloats, bool permuteOrder) {
  std::mt19937_64 rng(seed);
  Scenario sc;
  sc.h.T = T;
  const int atomsPerTok = (T <= 256) ? 9 : 8;
  sc.h.A = T * atomsPerTok;

  sc.h.tokMask.resize(T);
  sc.h.resIdx.resize(T);
  sc.h.chain.resize(T);
  sc.h.entity.resize(T);
  sc.h.sym.resize(T);
  sc.h.tokIdx.resize(T);
  sc.tokMaskF.resize(T);
  sc.modSafe.resize(T);

  const int nChains = (T == 0) ? 0 : (T < 4 ? 2 : 5);  // polymer + RNA + DNA + multi-atom ligand + masked/empty
  static const char* kChainNames[6] = {"A", "B", "C_lig", "D1", "E_ion", "Z"};
  if (withCyclicTies && T > 0) sc.h.cyc.assign(T, 0);

  int curRes = 1;
  int curTokInRes = 0;
  for (int t = 0; t < T; ++t) {
    int c = 0;
    if (layoutKind == ChainLayoutKind::Contiguous) {
      c = (int)((int64_t)t * std::max(1, nChains) / std::max(1, T));
    } else if (layoutKind == ChainLayoutKind::CoarseInterleaved) {
      const int blk = std::max(1, T / 9);
      c = (t / blk) % std::max(1, nChains);
    } else {
      c = t % std::max(1, nChains);
    }
    sc.h.chain[t] = c * 3 + 1;  // non-0-based chain IDs
    sc.h.entity[t] = c / 2;     // shared entities for symmetry copies
    sc.h.sym[t] = (c % 3) * 2 - 1;

    // Mask out ~6% of tokens and test multi-token ligand residues (same chain & resIdx, distinct tokIdx)
    const bool masked = (T >= 7 && (t % 17 == 5));
    sc.h.tokMask[t] = masked ? 0 : 1;
    sc.tokMaskF[t] = sc.h.tokMask[t] ? 1.f : 0.f;
    const int rawMod = (c == 2) ? 3 : (c % 4);
    sc.modSafe[t] = sc.h.tokMask[t] ? rawMod : 0;

    if (c == 2 && (t % 4 != 0)) {
      // Multi-atom ligand tokens sharing the same residue index
      curTokInRes++;
    } else {
      if (withSpecialFloats && (t % 29 == 11)) {
        curRes -= 3;  // non-monotonic residue numbering edge case
      } else {
        curRes += 1 + (int)(rng() % 2);
      }
      curTokInRes = 0;
    }
    sc.h.resIdx[t] = curRes;
    sc.h.tokIdx[t] = t + curTokInRes * 3;

    if (withCyclicTies) {
      // Mix even & odd cyclic periods (producing exact .5f ties like d/p = +-0.5, +-1.5, +-2.5, +-3.5) and linear (0)
      static constexpr int kPeriods[6] = {0, 4, 6, 8, 12, 16};
      sc.h.cyc[t] = kPeriods[(size_t)(c + (t % 2)) % 6];
    }
  }

  sc.o.live = sc.tokMaskF;
  sc.o.L = ptm::layout(sc.h.chain.data(), sc.o.live.data(), T);
  sc.o.frame.resize(T);
  for (int t = 0; t < T; ++t) {
    // Chain index 1 has NO frames at all; other chains have mixed frame/!frame tokens
    const int lc = (T > 0) ? sc.o.L.of[t] : -1;
    if (lc < 0 || !sc.h.tokMask[t] || lc == 1) sc.o.frame[t] = 0;
    else sc.o.frame[t] = (t % 5 != 2) ? 1 : 0;
  }

  // Atoms: shuffled slots, leaving one chain with 0 atoms when nChains >= 5 to test cnt[k] == 0 -> NAN chain_plddt
  sc.h.atomTok.resize(sc.h.A);
  for (int a = 0; a < sc.h.A; ++a) sc.h.atomTok[a] = a / atomsPerTok;

  std::vector<int> permSlots(sc.h.A);
  for (int a = 0; a < sc.h.A; ++a) permSlots[a] = a;
  std::shuffle(permSlots.begin(), permSlots.end(), rng);
  for (int a = 0; a < sc.h.A; ++a) {
    const int slot = permSlots[a];
    const int tok = sc.h.atomTok[slot];
    const int cIdx = std::min(5, (sc.h.chain[tok] - 1) / 3);
    if (nChains >= 5 && cIdx == 4) continue;  // 0 emitted atoms for chain E_ion -> chainPl = NAN
    sc.o.atoms.push_back(TestScoreAtom{(size_t)slot, kChainNames[cIdx]});
  }

  // Build ref JSON ("tokens", "token_chain_ids", "token_res_ids")
  std::vector<int> order(T);
  for (int t = 0; t < T; ++t) order[t] = t;
  if (permuteOrder && T > 1) std::shuffle(order.begin(), order.end(), rng);

  TestJson tokArr, idArr, resArr;
  tokArr.arr.resize(T);
  idArr.arr.resize(T);
  resArr.arr.resize(T);
  for (int i = 0; i < T; ++i) {
    const int tok = order[i];
    tokArr.arr[i].num = (double)tok;
    const int cIdx = std::min(5, (sc.h.chain[tok] - 1) / 3);
    idArr.arr[i].str = kChainNames[cIdx];
    resArr.arr[i].num = (double)sc.h.resIdx[tok];
  }
  sc.o.ref.obj["tokens"] = std::move(tokArr);
  sc.o.ref.obj["token_chain_ids"] = std::move(idArr);
  sc.o.ref.obj["token_res_ids"] = std::move(resArr);

  // Matrices: contact, pae, term, plddt
  const size_t P = (size_t)T * (size_t)T;
  sc.o.contact.resize(P);
  sc.r0.pae.resize(P);
  sc.r1.pae.resize(P);
  sc.r0.term.resize(P);
  sc.r1.term.resize(P);
  sc.r0.plddt.resize(sc.h.A);
  sc.r1.plddt.resize(sc.h.A);

  std::uniform_real_distribution<float> u01(0.0f, 1.0f);
  std::uniform_real_distribution<float> uPae(0.0f, 31.75f);
  std::uniform_real_distribution<float> uPl(0.0f, 100.0f);

  for (size_t q = 0; q < P; ++q) {
    sc.o.contact[q] = u01(rng);
    sc.r0.pae[q] = uPae(rng);
    sc.r1.pae[q] = uPae(rng);
    sc.r0.term[q] = u01(rng);
    sc.r1.term[q] = u01(rng);
  }
  for (int a = 0; a < sc.h.A; ++a) {
    sc.r0.plddt[a] = uPl(rng);
    sc.r1.plddt[a] = uPl(rng);
  }

  if (withSpecialFloats && T > 0) {
    // Boundary floats, signed zeros (+0.0f / -0.0f), NaNs (including [0.8, NaN, 0.2] reset!), +-Inf
    static const float kSpecials[] = {
        0.0f, -0.0f, 0.005f, 0.015f, 0.125f, 0.375f, 9.9949999f, 9.995f, 9.9950008f,
        99.984993f, 99.985f, 99.98999f, 99.99f, 99.995f, 100.0f, -0.004f, -12.345f,
        NAN, -NAN, INFINITY, -INFINITY};
    const size_t nSpec = sizeof(kSpecials) / sizeof(kSpecials[0]);
    for (size_t k = 0; k < std::min<size_t>(P, 256); ++k) {
      const size_t idx = (k * 37) % P;
      sc.r0.pae[idx] = kSpecials[k % nSpec];
      sc.o.contact[idx] = kSpecials[(k + 5) % nSpec];
    }
    // Explicit [0.8f, NaN, 0.2f] sequence in upper triangle for maxContact NaN-reset parity
    if (T >= 16) {
      sc.o.contact[0 * T + 8] = 0.85f;
      sc.o.contact[0 * T + 9] = NAN;
      sc.o.contact[0 * T + 10] = 0.23f;
      // Signed-zero pairs [-0.0f, +0.0f] and [+0.0f, -0.0f]
      for (int j = 0; j < T; ++j) {
        sc.r1.pae[0 * T + j] = (j % 2 == 0) ? -0.0f : +0.0f;
        if (T > 1) sc.r1.pae[1 * T + j] = (j % 2 == 0) ? +0.0f : -0.0f;
      }
    }
    for (int a = 0; a < std::min(sc.h.A, 64); ++a) {
      sc.r0.plddt[a] = kSpecials[(size_t)a % nSpec];
    }
  }

  auto fillScalarScores = [&](TestOfoldScores& r, bool special) {
    r.ptm = special ? -0.0 : 0.785;
    r.iptm = (sc.o.L.nc() > 1) ? (special ? 0.625 : 0.7123) : NAN;
    r.meanPlddt = special ? 99.995 : 84.375;
    r.ranking = special ? -0.125 : 0.735;
    r.ss.clash = (seed & 1) != 0;
    r.ss.disordered = special ? 0.005 : 0.142;
  };
  fillScalarScores(sc.r0, withSpecialFloats);
  fillScalarScores(sc.r1, false);
  return sc;
}

template <class T>
void assertBitIdenticalVec(const char* label, const T* got, const T* ref, size_t n) {
  if (n == 0) return;
  if (std::memcmp(got, ref, n * sizeof(T)) != 0) {
    for (size_t i = 0; i < n; ++i) {
      if (std::memcmp(got + i, ref + i, sizeof(T)) != 0) {
        std::fprintf(stderr, "PARITY FAILURE in %s at index %zu (of %zu)\n", label, i, n);
        std::abort();
      }
    }
  }
}

void assertStringEqual(const char* label, const std::string& got, const std::string& ref) {
  if (got != ref) {
    const size_t lim = std::min(got.size(), ref.size());
    size_t pos = 0;
    while (pos < lim && got[pos] == ref[pos]) ++pos;
    std::fprintf(
        stderr,
        "BYTE PARITY FAILURE in %s: got.size=%zu ref.size=%zu first_diff_at=%zu\n"
        "  got: '%.*s'\n  ref: '%.*s'\n",
        label, got.size(), ref.size(), pos,
        (int)std::min<size_t>(48, got.size() - std::min(pos, got.size())), got.data() + std::min(pos, got.size()),
        (int)std::min<size_t>(48, ref.size() - std::min(pos, ref.size())), ref.data() + std::min(pos, ref.size()));
    std::abort();
  }
}

void verifyScenarioAllModes(const Scenario& sc, const std::string& tmpDir, const char* tag) {
  const int T = sc.h.T;
  const size_t P = (size_t)T * (size_t)T;

  // 1. Reference buildCtx planes
  const RefCtxPlanes refPlanes = buildCtxPlanesReference(sc.h, sc.tokMaskF, sc.modSafe);

  // 2. Reference JSON files (both uncached writeOfoldConfidences & cached ConfTextCache + writeOfoldConfidencesCached)
  const std::string refUncachedStem = tmpDir + "/ref_uncached";
  writeOfoldConfidencesReference(refUncachedStem, sc.h, sc.o, sc.r0);
  const std::string refUncachedConf = readWholeFile(refUncachedStem + "_confidences.json");
  const std::string refUncachedSum = readWholeFile(refUncachedStem + "_summary_confidences.json");

  RefConfTextCache refTc;
  refTc.build(sc.h, sc.o);
  const std::string refCachedStem0 = tmpDir + "/ref_cached0";
  const std::string refCachedStem1 = tmpDir + "/ref_cached1";
  writeOfoldConfidencesCachedReference(refCachedStem0, sc.h, sc.o, sc.r0, refTc);
  writeOfoldConfidencesCachedReference(refCachedStem1, sc.h, sc.o, sc.r1, refTc);
  const std::string refCachedConf0 = readWholeFile(refCachedStem0 + "_confidences.json");
  const std::string refCachedSum0 = readWholeFile(refCachedStem0 + "_summary_confidences.json");
  const std::string refCachedConf1 = readWholeFile(refCachedStem1 + "_confidences.json");
  const std::string refCachedSum1 = readWholeFile(refCachedStem1 + "_summary_confidences.json");

  // Also check uncached == cached sample 0 in the reference itself!
  assertStringEqual("ref_uncached_vs_cached_conf0", refUncachedConf, refCachedConf0);
  assertStringEqual("ref_uncached_vs_cached_sum0", refUncachedSum, refCachedSum0);

  static constexpr ofo::host::SimdLevel kLevels[3] = {
      ofo::host::SimdLevel::Scalar,
      ofo::host::SimdLevel::Avx2,
      ofo::host::SimdLevel::Avx512F,
  };
  static const char* kLevelNames[3] = {"Scalar", "AVX2", "AVX-512F"};

  for (int li = 0; li < 3; ++li) {
    const auto lvl = kLevels[li];
    const std::string prefix = std::string(tag) + "[" + kLevelNames[li] + ",T=" + std::to_string(T) + "]";

    // Test buildCtx planes (0-ULP memcmp == 0)
    ofo::host::PodBuf<float> pm(P), scMask(P);
    ofo::host::PodBuf<int> pg(P), bk((size_t)4 * P);
    // Pre-poison buffers with 0xCD to prove every byte is overwritten without relying on zero-init!
    if (P > 0) {
      std::memset(pm.data(), 0xCD, P * sizeof(float));
      std::memset(scMask.data(), 0xCD, P * sizeof(float));
      std::memset(pg.data(), 0xCD, P * sizeof(int));
      std::memset(bk.data(), 0xCD, 4 * P * sizeof(int));
    }

    ofo::host::fillPairMask(sc.tokMaskF.data(), T, pm.data(), lvl);
    ofo::host::fillSameChainMask(sc.tokMaskF.data(), sc.h.chain.data(), T, scMask.data(), lvl);
    ofo::host::fillPairGroup(sc.modSafe.data(), sc.h.chain.data(), T, pg.data(), lvl);
    ofo::host::fillRelativeBuckets(
        sc.h.chain.data(), sc.h.resIdx.data(), sc.h.entity.data(), sc.h.tokIdx.data(), sc.h.sym.data(),
        sc.h.cyc.empty() ? nullptr : sc.h.cyc.data(), sc.h.cyc.size(), T, bk.data(), lvl);

    assertBitIdenticalVec((prefix + ":pairMask").c_str(), pm.data(), refPlanes.pairMask.data(), P);
    assertBitIdenticalVec((prefix + ":sameChain").c_str(), scMask.data(), refPlanes.sameChain.data(), P);
    assertBitIdenticalVec((prefix + ":pairGroup").c_str(), pg.data(), refPlanes.pairGroup.data(), P);
    assertBitIdenticalVec((prefix + ":buckets").c_str(), bk.data(), refPlanes.bk.data(), 4 * P);

    // Test maxContact, paeMin, and computeChainScoresFast direct 0-ULP bit parity (including NaN / signed zero)
    const int nc = sc.o.L.nc();
    const auto gotMaxContact = ofo::host::computeMaxContact(
        sc.o.contact.data(), sc.o.L.of.data(), sc.h.resIdx.data(), T, nc, nullptr, lvl);
    assert(gotMaxContact.size() == refTc.maxContact.size());
    for (size_t idx = 0; idx < gotMaxContact.size(); ++idx) {
      if (std::isnan(refTc.maxContact[idx])) {
        assert(std::isnan(gotMaxContact[idx]));
      } else {
        assertBitIdenticalVec(
            (prefix + ":maxContact").c_str(), &gotMaxContact[idx], &refTc.maxContact[idx], 1);
      }
    }

    std::vector<double> refPaeMin((size_t)nc * nc, INFINITY);
    for (int i = 0; i < T; ++i) {
      const int a = sc.o.L.of[i];
      if (a < 0 || !sc.o.frame[i]) continue;
      for (int k = 0; k < T; ++k) {
        const int b = sc.o.L.of[k];
        if (b < 0) continue;
        refPaeMin[(size_t)a * nc + b] = std::min(refPaeMin[(size_t)a * nc + b], (double)sc.r0.pae[(size_t)i * T + k]);
      }
    }
    const auto gotPaeMin = ofo::host::computePaeMin(
        sc.r0.pae.data(), sc.o.L.of.data(), sc.o.frame.data(), T, nc, nullptr, lvl);
    assertBitIdenticalVec((prefix + ":paeMin").c_str(), gotPaeMin.data(), refPaeMin.data(), refPaeMin.size());

    const ptm::Chains refCs = ptm::chainScores(sc.r0.term.data(), T, sc.o.L, sc.o.frame.data());
    const ptm::Chains gotCs = ofo::host::computeChainScoresCudaFast(sc.r0.term.data(), T, sc.o.L, sc.o.frame.data(), lvl);
    auto checkDoubleVec0Ulp = [&](const char* sub, const std::vector<double>& got, const std::vector<double>& ref) {
      assert(got.size() == ref.size());
      for (size_t idx = 0; idx < got.size(); ++idx) {
        if (std::isnan(ref[idx])) assert(std::isnan(got[idx]));
        else assertBitIdenticalVec((prefix + sub).c_str(), &got[idx], &ref[idx], 1);
      }
    };
    checkDoubleVec0Ulp(":cs.pair", gotCs.pair, refCs.pair);
    checkDoubleVec0Ulp(":cs.ptm", gotCs.ptm, refCs.ptm);
    checkDoubleVec0Ulp(":cs.iptm", gotCs.iptm, refCs.iptm);

    // Test writeOfoldConfidencesFast byte-for-byte
    const std::string fastUncachedStem = tmpDir + "/fast_uncached_" + std::to_string(li);
    ofo::host::writeOfoldConfidencesFast(
        fastUncachedStem, sc.h, sc.o, sc.r0, ofoldMatrixTextRef, openOutTest, closeOutTest, lvl);
    assertStringEqual(
        (prefix + ":uncached_conf").c_str(),
        readWholeFile(fastUncachedStem + "_confidences.json"), refUncachedConf);
    assertStringEqual(
        (prefix + ":uncached_sum").c_str(),
        readWholeFile(fastUncachedStem + "_summary_confidences.json"), refUncachedSum);

    // Test buildConfTextCacheFast + writeOfoldConfidencesCachedFast across 2 samples byte-for-byte
    RefConfTextCache fastTc;
    ofo::host::ConfFastMeta fastMeta;
    ofo::host::buildConfTextCacheFast(fastTc, fastMeta, sc.h, sc.o, ofoldMatrixTextRef, lvl);

    const std::string fastCachedStem0 = tmpDir + "/fast_cached0_" + std::to_string(li);
    const std::string fastCachedStem1 = tmpDir + "/fast_cached1_" + std::to_string(li);
    ofo::host::writeOfoldConfidencesCachedFast(
        fastCachedStem0, sc.h, sc.o, sc.r0, fastTc, fastMeta, ofoldMatrixTextRef, openOutTest, closeOutTest, lvl);
    ofo::host::writeOfoldConfidencesCachedFast(
        fastCachedStem1, sc.h, sc.o, sc.r1, fastTc, fastMeta, ofoldMatrixTextRef, openOutTest, closeOutTest, lvl);

    assertStringEqual(
        (prefix + ":cached0_conf").c_str(),
        readWholeFile(fastCachedStem0 + "_confidences.json"), refCachedConf0);
    assertStringEqual(
        (prefix + ":cached0_sum").c_str(),
        readWholeFile(fastCachedStem0 + "_summary_confidences.json"), refCachedSum0);
    assertStringEqual(
        (prefix + ":cached1_conf").c_str(),
        readWholeFile(fastCachedStem1 + "_confidences.json"), refCachedConf1);
    assertStringEqual(
        (prefix + ":cached1_sum").c_str(),
        readWholeFile(fastCachedStem1 + "_summary_confidences.json"), refCachedSum1);
  }
}

// Targeted exhaustive edge-case unit test for .5f half-to-even ties in cyclic nearbyintf wrap
// and signed-zero / NaN-reset / non-finite summary formatting.
void testTargetedEdgeCases(const std::string& tmpDir) {
  // 1. Direct cyclic wrap .5f half-integer ties across positive & negative d and periods 2..64
  {
    const int T = 65;
    TestHost h;
    h.T = T;
    h.chain.assign(T, 7);
    h.entity.assign(T, 2);
    h.sym.assign(T, 0);
    h.resIdx.resize(T);
    h.tokIdx.resize(T);
    h.cyc.resize(T);
    std::vector<float> tokMask(T, 1.f);
    std::vector<int> modSafe(T, 0);
    for (int t = 0; t < T; ++t) {
      h.resIdx[t] = t * 3 - 48;  // spans negative & positive d across .5f ties for even periods
      h.tokIdx[t] = t;
      h.cyc[t] = (t % 5 == 0) ? 0 : (2 * ((t % 16) + 1));  // even periods 2, 4, ..., 32 + linear 0
      modSafe[t] = t & 3;
    }
    const RefCtxPlanes ref = buildCtxPlanesReference(h, tokMask, modSafe);
    for (auto lvl : {ofo::host::SimdLevel::Scalar, ofo::host::SimdLevel::Avx2, ofo::host::SimdLevel::Avx512F}) {
      const size_t P = (size_t)T * T;
      ofo::host::PodBuf<int> bk(4 * P);
      ofo::host::fillRelativeBuckets(
          h.chain.data(), h.resIdx.data(), h.entity.data(), h.tokIdx.data(), h.sym.data(),
          h.cyc.data(), h.cyc.size(), T, bk.data(), lvl);
      assertBitIdenticalVec("cyclic_half_ties", bk.data(), ref.bk.data(), 4 * P);
    }
  }

  // 2. appendSummaryNum vs snprintf("%.2f") across tricky IEEE-754 doubles (ties, -0.0, NaN, Inf, >100, negatives)
  {
    const auto& fields = matrixjson::fieldsTable();
    static const double kVals[] = {
        0.0, -0.0, 0.005, -0.005, 0.015, -0.015, 0.125, -0.125, 0.995, 1.005,
        9.994999999999, 9.995, 9.995000000001, 99.98499999999, 99.985, 99.989999,
        99.99, 99.995, 100.0, -99.985, -100.0, 123456.789, -123456.789,
        1e20, -1e20, NAN, -NAN, INFINITY, -INFINITY};
    for (double v : kVals) {
      std::string got;
      ofo::host::appendSummaryNum(got, v, fields);
      char b[128];
      if (std::isfinite(v)) std::snprintf(b, sizeof b, "%.2f", v);
      else std::snprintf(b, sizeof b, "null");
      assertStringEqual("appendSummaryNum_edge", got, std::string(b));
    }
  }

  // 3. Explicit non-finite scalar summary fields (ptm=NAN, ranking=INFINITY) parity
  {
    Scenario sc = makeScenario(17, 0xBEEF1234ULL, ChainLayoutKind::Contiguous, true, true, true);
    sc.r0.ptm = NAN;
    sc.r0.iptm = INFINITY;
    sc.r0.ranking = -0.0;
    sc.r0.meanPlddt = NAN;
    verifyScenarioAllModes(sc, tmpDir, "nonfinite_tail");
  }
}

// ============================================================================
// 7-Round Interleaved ABBA Benchmark at T = 1024 and T = 2048
// ============================================================================

template <class Fn>
double measureMs(Fn&& fn, int iters) {
  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < iters; ++i) fn();
  const auto t1 = std::chrono::steady_clock::now();
  return std::chrono::duration<double, std::milli>(t1 - t0).count() / std::max(1, iters);
}

double medianOf(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

template <class RefFn, class FastFn>
void runAbba7(const char* name, int T, int iters, RefFn&& refFn, FastFn&& fastFn) {
  // Warmup both
  refFn();
  fastFn();

  std::vector<double> refTimes, fastTimes;
  refTimes.reserve(7);
  fastTimes.reserve(7);
  for (int round = 0; round < 7; ++round) {
    if (round % 2 == 0) {
      // A -> B
      refTimes.push_back(measureMs(refFn, iters));
      fastTimes.push_back(measureMs(fastFn, iters));
    } else {
      // B -> A
      fastTimes.push_back(measureMs(fastFn, iters));
      refTimes.push_back(measureMs(refFn, iters));
    }
  }
  const double medRef = medianOf(refTimes);
  const double medFast = medianOf(fastTimes);
  std::printf(
      "  %-42s T=%-4d | ref %8.3f ms | fast %8.3f ms | speedup %6.2fx\n",
      name, T, medRef, medFast, medRef / std::max(1e-6, medFast));
}

void runBenchmarks(const std::string& tmpDir) {
  const auto lvl = ofo::host::activeSimdLevel();
  const char* lvlName =
      lvl == ofo::host::SimdLevel::Avx512F ? "AVX-512F" : (lvl == ofo::host::SimdLevel::Avx2 ? "AVX2" : "Scalar");
  std::printf("\n7-Round Interleaved ABBA Benchmark (active SIMD: %s)\n", lvlName);
  std::printf("------------------------------------------------------------------------------------------\n");

  for (int T : {1024, 2048}) {
    const int itersCtx = (T == 1024) ? 5 : 2;
    Scenario scLin = makeScenario(T, 0xCAFE0000ULL + (uint64_t)T, ChainLayoutKind::Contiguous, false, false, false);
    Scenario scCyc = makeScenario(T, 0xFACE0000ULL + (uint64_t)T, ChainLayoutKind::Contiguous, true, false, false);
    const size_t P = (size_t)T * (size_t)T;

    volatile uint64_t sink = 0;

    // 1(a) buildCtx pair & bucket planes (linear complex, matching buildCtx reuse lifecycle)
    runAbba7(
        "buildCtx planes (linear 5-chain)", T, itersCtx,
        [&] {
          RefCtxPlanes r = buildCtxPlanesReference(scLin.h, scLin.tokMaskF, scLin.modSafe);
          sink ^= (uint64_t)r.bk[P - 1] + (uint64_t)r.pairGroup[P - 1] + (uint64_t)r.sameChain[0];
        },
        [&] {
          ofo::host::PodBuf<float> fplane(P);
          ofo::host::fillPairMask(scLin.tokMaskF.data(), T, fplane.data());
          sink ^= (uint64_t)fplane[0];
          ofo::host::fillSameChainMask(scLin.tokMaskF.data(), scLin.h.chain.data(), T, fplane.data());
          sink ^= (uint64_t)fplane[P - 1];
          fplane.reset();
          ofo::host::PodBuf<int> bk((size_t)4 * P);
          ofo::host::fillPairGroup(scLin.modSafe.data(), scLin.h.chain.data(), T, bk.data());
          sink ^= (uint64_t)bk[P - 1];
          ofo::host::fillRelativeBuckets(
              scLin.h.chain.data(), scLin.h.resIdx.data(), scLin.h.entity.data(), scLin.h.tokIdx.data(),
              scLin.h.sym.data(), nullptr, 0, T, bk.data());
          sink ^= (uint64_t)bk[4 * P - 1];
        });

    // 1(b) buildCtx pair & bucket planes (cyclic complex with nearbyintf wrap)
    runAbba7(
        "buildCtx planes (cyclic nearbyintf)", T, itersCtx,
        [&] {
          RefCtxPlanes r = buildCtxPlanesReference(scCyc.h, scCyc.tokMaskF, scCyc.modSafe);
          sink ^= (uint64_t)r.bk[P - 1] + (uint64_t)r.pairGroup[P - 1];
        },
        [&] {
          ofo::host::PodBuf<float> fplane(P);
          ofo::host::fillPairMask(scCyc.tokMaskF.data(), T, fplane.data());
          sink ^= (uint64_t)fplane[0];
          ofo::host::fillSameChainMask(scCyc.tokMaskF.data(), scCyc.h.chain.data(), T, fplane.data());
          sink ^= (uint64_t)fplane[P - 1];
          fplane.reset();
          ofo::host::PodBuf<int> bk((size_t)4 * P);
          ofo::host::fillPairGroup(scCyc.modSafe.data(), scCyc.h.chain.data(), T, bk.data());
          sink ^= (uint64_t)bk[P - 1];
          ofo::host::fillRelativeBuckets(
              scCyc.h.chain.data(), scCyc.h.resIdx.data(), scCyc.h.entity.data(), scCyc.h.tokIdx.data(),
              scCyc.h.sym.data(), scCyc.h.cyc.data(), scCyc.h.cyc.size(), T, bk.data());
          sink ^= (uint64_t)bk[4 * P - 1];
        });

    // 2(a) paeMin + maxContact O(T^2) host summary reductions alone
    const int nc = scLin.o.L.nc();
    const auto spans = ofo::host::buildChainSpans(scLin.o.L.of.data(), scLin.h.resIdx.data(), T, nc);
    runAbba7(
        "paeMin + maxContact reductions", T, (T == 1024) ? 10 : 4,
        [&] {
          std::vector<double> paeMin((size_t)nc * nc, INFINITY), maxContact((size_t)nc * nc, NAN);
          for (int i = 0; i < T; ++i) {
            for (int k = 0; k < T; ++k) {
              const int a = scLin.o.L.of[i], b = scLin.o.L.of[k];
              if (a < 0 || b < 0) continue;
              if (scLin.o.frame[i]) {
                paeMin[(size_t)a * nc + b] =
                    std::min(paeMin[(size_t)a * nc + b], (double)scLin.r0.pae[(size_t)i * T + k]);
              }
              if (k > i && !(a == b && std::abs(scLin.h.resIdx[i] - scLin.h.resIdx[k]) <= 6)) {
                double& m = maxContact[(size_t)a * nc + b];
                const double v = scLin.o.contact[(size_t)i * T + k];
                if (!(m >= v)) {
                  m = v;
                  maxContact[(size_t)b * nc + a] = v;
                }
              }
            }
          }
          sink ^= (uint64_t)(paeMin[0] * 1000.0 + (std::isnan(maxContact[0]) ? 0.0 : maxContact[0] * 1000.0));
        },
        [&] {
          auto paeMin = ofo::host::computePaeMin(
              scLin.r0.pae.data(), scLin.o.L.of.data(), scLin.o.frame.data(), T, nc, &spans);
          auto maxContact = ofo::host::computeMaxContact(
              scLin.o.contact.data(), scLin.o.L.of.data(), scLin.h.resIdx.data(), T, nc, &spans);
          sink ^= (uint64_t)(paeMin[0] * 1000.0 + (std::isnan(maxContact[0]) ? 0.0 : maxContact[0] * 1000.0));
        });

    // 2(b) Isolated confidence JSON header + tail + summary reductions/formatting (excl. matrixText2 & disk I/O)
    runAbba7(
        "confidences head+tail+summary (CPU)", T, (T == 1024) ? 8 : 4,
        [&] {
          const auto& ids = scLin.o.ref.get("token_chain_ids")->arr;
          const auto& res = scLin.o.ref.get("token_res_ids")->arr;
          std::string j = "{\"atom_chain_ids\": [";
          for (size_t k = 0; k < scLin.o.atoms.size(); ++k) {
            if (k) j += ", ";
            j += "\"" + scLin.o.atoms[k].chain + "\"";
          }
          j += "],\n \"atom_plddts\": [";
          for (size_t k = 0; k < scLin.o.atoms.size(); ++k) {
            if (k) j += ", ";
            char b[64];
            auto e = std::to_chars(b, b + sizeof b, scLin.r0.plddt[scLin.o.atoms[k].slot], std::chars_format::fixed, 2);
            j.append(b, e.ptr);
          }
          j += "],\n \"token_chain_ids\": [";
          for (int i = 0; i < T; ++i) {
            if (i) j += ", ";
            j += "\"" + ids[i].str + "\"";
          }
          j += "],\n \"token_res_ids\": [";
          for (int i = 0; i < T; ++i) {
            if (i) j += ", ";
            j += std::to_string((int)res[i].num);
          }
          j += "]}\n";
          std::vector<double> chainPl(nc, 0), cnt(nc, 0), paeMin((size_t)nc * nc, INFINITY), maxContact((size_t)nc * nc, NAN);
          for (const auto& a : scLin.o.atoms) {
            const int t = scLin.h.atomTok[a.slot], k = scLin.o.L.of[t];
            if (k >= 0) { chainPl[k] += scLin.r0.plddt[a.slot]; cnt[k] += 1; }
          }
          for (int k = 0; k < nc; ++k) chainPl[k] = cnt[k] ? chainPl[k] / cnt[k] : NAN;
          for (int i = 0; i < T; ++i) {
            for (int k = 0; k < T; ++k) {
              const int a = scLin.o.L.of[i], b = scLin.o.L.of[k];
              if (a < 0 || b < 0) continue;
              if (scLin.o.frame[i]) paeMin[(size_t)a * nc + b] = std::min(paeMin[(size_t)a * nc + b], (double)scLin.r0.pae[(size_t)i * T + k]);
              if (k > i && !(a == b && std::abs(scLin.h.resIdx[i] - scLin.h.resIdx[k]) <= 6)) {
                double& m = maxContact[(size_t)a * nc + b];
                const double v = scLin.o.contact[(size_t)i * T + k];
                if (!(m >= v)) { m = v; maxContact[(size_t)b * nc + a] = v; }
              }
            }
          }
          sink ^= (uint64_t)j.size() + (uint64_t)(paeMin[0] * 100.0);
        },
        [&] {
          const auto& ids = scLin.o.ref.get("token_chain_ids")->arr;
          const auto& res = scLin.o.ref.get("token_res_ids")->arr;
          std::string head, tail, summary;
          ofo::host::buildAtomChainPrefix(head, scLin.o.atoms);
          head.reserve(head.size() + scLin.o.atoms.size() * 8 + 32);
          ofo::host::appendAtomPlddtsFromAtoms(head, scLin.o.atoms, scLin.r0.plddt.data());
          ofo::host::buildConfidencesTail(tail, ids, res, T);
          std::vector<double> chainPl((size_t)nc, 0.0), cnt((size_t)nc, 0.0);
          for (const auto& a : scLin.o.atoms) {
            const int t = scLin.h.atomTok[a.slot], k = scLin.o.L.of[t];
            if (k >= 0) { chainPl[(size_t)k] += scLin.r0.plddt[a.slot]; cnt[(size_t)k] += 1.0; }
          }
          for (int k = 0; k < nc; ++k) chainPl[(size_t)k] = cnt[(size_t)k] ? chainPl[(size_t)k] / cnt[(size_t)k] : NAN;
          auto paeMin = ofo::host::computePaeMin(
              scLin.r0.pae.data(), scLin.o.L.of.data(), scLin.o.frame.data(), T, nc, &spans);
          auto maxContact = ofo::host::computeMaxContact(
              scLin.o.contact.data(), scLin.o.L.of.data(), scLin.h.resIdx.data(), T, nc, &spans);
          ptm::Chains dummyCs;
          dummyCs.pair.assign((size_t)nc * nc, 0.75);
          dummyCs.ptm.assign((size_t)nc, 0.82);
          dummyCs.iptm.assign((size_t)nc, 0.71);
          std::vector<std::string> cid((size_t)nc, "A");
          ofo::host::buildSummaryJson(summary, nc, cid, dummyCs, maxContact, chainPl, paeMin, scLin.r0);
          sink ^= (uint64_t)(head.size() + tail.size() + summary.size()) + (uint64_t)(paeMin[0] * 100.0);
        });

    // 2(c) Full end-to-end writeOfoldConfidences (both JSON files to /tmp)
    const std::string benchRefStem = tmpDir + "/bench_ref";
    const std::string benchFastStem = tmpDir + "/bench_fast";
    runAbba7(
        "writeOfoldConfidences (end-to-end)", T, (T == 1024) ? 3 : 1,
        [&] { writeOfoldConfidencesReference(benchRefStem, scLin.h, scLin.o, scLin.r0); },
        [&] {
          ofo::host::writeOfoldConfidencesFast(
              benchFastStem, scLin.h, scLin.o, scLin.r0, ofoldMatrixTextRef, openOutTest, closeOutTest);
        });

    // 2(c) ConfTextCache::build + writeOfoldConfidencesCached (cache build + sample write)
    runAbba7(
        "ConfTextCache + writeCached (1-sample)", T, (T == 1024) ? 3 : 1,
        [&] {
          RefConfTextCache refTc;
          refTc.build(scLin.h, scLin.o);
          writeOfoldConfidencesCachedReference(benchRefStem, scLin.h, scLin.o, scLin.r0, refTc);
        },
        [&] {
          RefConfTextCache fastTc;
          ofo::host::ConfFastMeta fastMeta;
          ofo::host::buildConfTextCacheFast(fastTc, fastMeta, scLin.h, scLin.o, ofoldMatrixTextRef);
          ofo::host::writeOfoldConfidencesCachedFast(
              benchFastStem, scLin.h, scLin.o, scLin.r0, fastTc, fastMeta,
              ofoldMatrixTextRef, openOutTest, closeOutTest);
        });

    // 2(d) Per-sample writeOfoldConfidencesCached (warm cache)
    RefConfTextCache refTc, fastTc;
    refTc.build(scLin.h, scLin.o);
    ofo::host::ConfFastMeta fastMeta;
    ofo::host::buildConfTextCacheFast(fastTc, fastMeta, scLin.h, scLin.o, ofoldMatrixTextRef);
    runAbba7(
        "writeOfoldConfidencesCached (per-sample)", T, (T == 1024) ? 4 : 2,
        [&] { writeOfoldConfidencesCachedReference(benchRefStem, scLin.h, scLin.o, scLin.r0, refTc); },
        [&] {
          ofo::host::writeOfoldConfidencesCachedFast(
              benchFastStem, scLin.h, scLin.o, scLin.r0, fastTc, fastMeta,
              ofoldMatrixTextRef, openOutTest, closeOutTest);
        });

    (void)sink;
    std::printf("------------------------------------------------------------------------------------------\n");
  }
}

// 2897 is the first size with two PAE row partitions on a host with
// four or more hardware threads. Cover the merge without two full scenarios.
void testPaeMinPartitions() {
  constexpr int T = 2897, mid = T / 2;
  std::vector<int> chain(T, 1);
  std::vector<char> frame(T, 0);
  std::vector<float> pae((size_t)T * T, 9.0f);
  for (int i = 0; i < 32; ++i) {
    chain[i] = 0;
    chain[mid + i] = 0;
  }
  frame[0] = frame[32] = frame[mid] = frame[mid + 32] = 1;
  // Rows in the second partition improve (0,1), leave (1,0) alone
  // and tie the diagonal entries with the opposite sign of zero.
  pae[0] = -0.0f;
  pae[32] = 7.0f;
  pae[(size_t)32 * T] = 4.0f;
  pae[(size_t)32 * T + 32] = 0.0f;
  pae[(size_t)mid * T] = 0.0f;
  pae[(size_t)mid * T + T - 1] = 3.0f;
  pae[(size_t)(mid + 32) * T] = NAN;
  pae[(size_t)(mid + 32) * T + T - 1] = -0.0f;
  pae[(size_t)(T - 1) * T] = -1.0f;  // no frame on the final row
  const double want[] = {-0.0, 3.0, 4.0, 0.0};
  using Level = ofo::host::SimdLevel;
  for (const auto lvl : {Level::Scalar, Level::Avx2, Level::Avx512F}) {
    const auto got = ofo::host::computePaeMin(pae.data(), chain.data(), frame.data(), T, 2, nullptr, lvl);
    assertBitIdenticalVec("paeMin_partition_boundary", got.data(), want, 4);
  }
}

}  // namespace

int main(int argc, char** argv) {
  bool forceBench = false;
  bool skipBench = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--bench") == 0) forceBench = true;
    if (std::strcmp(argv[i], "--no-bench") == 0) skipBench = true;
  }

  char dirTpl[] = "/tmp/ofold_host_build_parity_XXXXXX";
  char* dirPtr = ::mkdtemp(dirTpl);
  if (!dirPtr) {
    std::perror("mkdtemp");
    return 1;
  }
  const std::string tmpDir(dirPtr);

  testTargetedEdgeCases(tmpDir);
  testPaeMinPartitions();

  static constexpr int kSizes[] = {0, 1, 7, 15, 16, 17, 63, 256, 1024, 2048};
  for (int T : kSizes) {
    // 1. Contiguous multi-chain polymer + multi-atom ligand + cyclic ties + special floats
    {
      Scenario sc = makeScenario(
          T, 0x1000ULL + (uint64_t)T, ChainLayoutKind::Contiguous,
          /*withCyclicTies=*/true, /*withSpecialFloats=*/true, /*permuteOrder=*/false);
      verifyScenarioAllModes(sc, tmpDir, "contiguous_cyclic_special");
    }
    // 2. Interleaved chains + permuted token order (including T=1024 above parallel threshold)
    if (T <= 1024) {
      Scenario scCoarse = makeScenario(
          T, 0x2000ULL + (uint64_t)T, ChainLayoutKind::CoarseInterleaved,
          /*withCyclicTies=*/false, /*withSpecialFloats=*/true, /*permuteOrder=*/true);
      verifyScenarioAllModes(scCoarse, tmpDir, "coarse_interleaved_permuted");

      Scenario scFine = makeScenario(
          T, 0x3000ULL + (uint64_t)T, ChainLayoutKind::FineInterleaved,
          /*withCyclicTies=*/true, /*withSpecialFloats=*/true, /*permuteOrder=*/false);
      verifyScenarioAllModes(scFine, tmpDir, "fine_interleaved_cyclic");
    }
  }

  std::printf("PASS test_ofold_host_perf_parity (Scalar / AVX2 / AVX-512F 0-ULP & byte-identical across T=0..2048)\n");

#if defined(__SANITIZE_ADDRESS__)
  const bool doBench = forceBench && !skipBench;
#else
  const bool doBench = !skipBench || forceBench;
#endif
  if (doBench) runBenchmarks(tmpDir);

  // Clean up temporary JSON files in /tmp/ofold_host_build_parity_*
  std::error_code ec;
  std::filesystem::remove_all(tmpDir, ec);
  return 0;
}

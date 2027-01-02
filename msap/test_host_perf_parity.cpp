// Standalone host parity + 7-round interleaved ABBA benchmark for cf-msap host kernels:
//   - jacobianContacts (msap/src/jacobian.h): Reference (9-pass) vs Scalar (4-pass tiled) vs AVX2 vs AVX-512F
//     0-ULP (memcmp == 0) on BOTH returned float [L*L] contacts AND mutated in-place double [L*K*L*20] X.
//   - readA3m & filterRows (msap/src/select.cuh): Reference vs Scalar vs AVX2 vs AVX-512BW(/VBMI2)
//     across adversarial A3M inputs, boundary thresholds, L in {0,1,31,32,33,63,64,65,511,1024}, and error paths.
//
// Build & run:
//   c++ -std=c++17 -O3 -ffp-contract=off -Wall -Wextra -Werror -I. msap/test_host_perf_parity.cpp -o /tmp/msap_build_test && /tmp/msap_build_test
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

struct LfExitException {
  int code;
};
static bool gTrapLfExit = false;
static void lfExit(int code) {
  if (gTrapLfExit) throw LfExitException{code};
  std::exit(code);
}

#include "msap/src/jacobian.h"
#include "msap/src/select.cuh"

namespace {

void requireTrue(bool cond, const char* msg) {
  if (!cond) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
  }
}

std::string writeTempBytes(const std::string& bytes) {
  char tmpl[] = "/tmp/msap_build_a3m_XXXXXX.a3m";
  const int fd = mkstemps(tmpl, 4);
  requireTrue(fd >= 0, "mkstemps failed");
  const char* p = bytes.data();
  size_t rem = bytes.size();
  while (rem > 0) {
    const ssize_t w = ::write(fd, p, rem);
    requireTrue(w > 0, "write temp a3m failed");
    p += (size_t)w;
    rem -= (size_t)w;
  }
  ::close(fd);
  return std::string(tmpl);
}

struct CapturedExit {
  bool exited = false;
  int code = 0;
  std::string err;
};

template <typename Fn>
CapturedExit captureLfExit(Fn&& fn) {
  std::fflush(stderr);
  int pipefd[2] = {-1, -1};
  requireTrue(::pipe(pipefd) == 0, "pipe failed");
  const int savedStderr = ::dup(STDERR_FILENO);
  requireTrue(savedStderr >= 0, "dup stderr failed");
  requireTrue(::dup2(pipefd[1], STDERR_FILENO) >= 0, "dup2 stderr failed");
  ::close(pipefd[1]);

  CapturedExit out;
  gTrapLfExit = true;
  try {
    fn();
  } catch (const LfExitException& ex) {
    out.exited = true;
    out.code = ex.code;
  }
  gTrapLfExit = false;

  std::fflush(stderr);
  requireTrue(::dup2(savedStderr, STDERR_FILENO) >= 0, "restore stderr failed");
  ::close(savedStderr);

  char buf[512];
  for (;;) {
    const ssize_t n = ::read(pipefd[0], buf, sizeof(buf));
    if (n <= 0) break;
    out.err.append(buf, (size_t)n);
  }
  ::close(pipefd[0]);
  return out;
}

void assertZeroUlpJacobian(const char* label, const std::vector<double>& initX, int L, int K,
                           const std::vector<int>& modes) {
  std::vector<double> xRef = initX;
  const std::vector<float> cRef = msap_detail::jacobianContactsReference(xRef, L, K);

  for (int mode : modes) {
    std::vector<double> xGot = initX;
    const std::vector<float> cGot =
        (mode == 99) ? jacobianContacts(xGot, L, K) : msap_detail::jacobianContactsMode(xGot, L, K, mode);
    if (cGot.size() != cRef.size() ||
        (!cRef.empty() && std::memcmp(cGot.data(), cRef.data(), cRef.size() * sizeof(float)) != 0)) {
      std::fprintf(stderr, "FAIL jacobian contacts 0-ULP mismatch (%s, L=%d, K=%d, mode=%d)\n", label, L, K, mode);
      for (size_t idx = 0; idx < cRef.size(); ++idx) {
        uint32_t br = 0, bg = 0;
        std::memcpy(&br, &cRef[idx], 4);
        std::memcpy(&bg, &cGot[idx], 4);
        if (br != bg) {
          std::fprintf(stderr, "  first contact diff at idx=%zu: ref=%.9g (0x%08x) got=%.9g (0x%08x)\n",
                       idx, (double)cRef[idx], br, (double)cGot[idx], bg);
          break;
        }
      }
      std::exit(1);
    }
    if (xGot.size() != xRef.size() ||
        (!xRef.empty() && std::memcmp(xGot.data(), xRef.data(), xRef.size() * sizeof(double)) != 0)) {
      std::fprintf(stderr, "FAIL jacobian mutated X 0-ULP mismatch (%s, L=%d, K=%d, mode=%d)\n", label, L, K, mode);
      for (size_t idx = 0; idx < xRef.size(); ++idx) {
        uint64_t br = 0, bg = 0;
        std::memcpy(&br, &xRef[idx], 8);
        std::memcpy(&bg, &xGot[idx], 8);
        if (br != bg) {
          std::fprintf(stderr, "  first X diff at idx=%zu: ref=%.17g (0x%016llx) got=%.17g (0x%016llx)\n",
                       idx, xRef[idx], (unsigned long long)br, xGot[idx], (unsigned long long)bg);
          break;
        }
      }
      std::exit(1);
    }
  }
}

void runJacobianParityTests() {
  const int maxMode = msap_detail::jacobianSimdMode();
  std::vector<int> modes = {0};
  if (maxMode >= 1) modes.push_back(1);
  if (maxMode >= 2) modes.push_back(2);
  modes.push_back(99);  // public entry point

  std::printf("[parity] jacobianContacts (detected SIMD tier=%d: testing Reference vs Scalar%s%s + default)...\n",
              maxMode, maxMode >= 1 ? " vs AVX2" : "", maxMode >= 2 ? " vs AVX-512F" : "");

  // 1. Standard & unaligned dimensions with adversarial mixed values (-0.0, +0.0, subnormals, dynamic range)
  const std::pair<int, int> shapes[] = {
      {1, 1}, {1, 5}, {5, 1}, {5, 3}, {17, 7}, {64, 20}, {129, 20}, {256, 20},
  };
  std::mt19937_64 rng(0xC01AB512ULL);
  std::normal_distribution<double> norm(0.0, 3.5);
  const double denorm = std::numeric_limits<double>::denorm_min();

  for (auto [L, K] : shapes) {
    const size_t n = (size_t)L * (size_t)K * (size_t)L * 20;

    // 1a. Realistic + adversarial mixed (-0.0, subnormals, large dynamic range)
    {
      std::vector<double> X(n);
      for (size_t idx = 0; idx < n; ++idx) {
        const uint64_t r = rng();
        const int bucket = (int)(r & 31ULL);
        if (bucket == 0) {
          X[idx] = -0.0;
        } else if (bucket == 1) {
          X[idx] = +0.0;
        } else if (bucket == 2) {
          X[idx] = ((r & 32ULL) ? -1.0 : 1.0) * denorm * (double)((r >> 8) & 1023ULL);
        } else if (bucket == 3) {
          X[idx] = ((r & 32ULL) ? -1.0 : 1.0) * 1e-312 * (double)(((r >> 8) & 255ULL) + 1ULL);
        } else if (bucket == 4 && L <= 64) {
          // Large dynamic range cancellation stress
          X[idx] = ((r & 32ULL) ? -1.0 : 1.0) * std::ldexp(1.0 + (double)(r & 0xFFFFULL) / 65536.0, (int)((r >> 20) % 90) - 45);
        } else {
          X[idx] = norm(rng);
        }
      }
      assertZeroUlpJacobian("mixed_adversarial", X, L, K, modes);
    }

    // 1b. Pure -0.0 tensor (tests IEEE-754 signed zero preservation in both X and contacts)
    if (L <= 64) {
      std::vector<double> negZero(n, -0.0);
      assertZeroUlpJacobian("all_neg_zero", negZero, L, K, modes);

      // Pure subnormals
      std::vector<double> subOnly(n);
      for (size_t idx = 0; idx < n; ++idx) {
        subOnly[idx] = ((idx & 1) ? -1.0 : 1.0) * denorm * (double)((idx % 997) + 1);
      }
      assertZeroUlpJacobian("pure_subnormals", subOnly, L, K, modes);

      // Wide dynamic range up to 1e120
      std::vector<double> wide(n);
      for (size_t idx = 0; idx < n; ++idx) {
        const int exp10 = (int)(idx % 5) * 30 - 60;  // 1e-60 .. 1e+60
        wide[idx] = ((idx % 3 == 0) ? -1.0 : 1.0) * std::pow(10.0, (double)exp10) * (1.0 + 0.125 * (double)(idx % 7));
      }
      assertZeroUlpJacobian("wide_dynamic_range", wide, L, K, modes);
    }
  }

  // 2. Full (512, 20) 838.86 MB 0-ULP parity check (both contacts and mutated X!)
  {
    const int L = 512, K = 20;
    const size_t n = (size_t)L * (size_t)K * (size_t)L * 20;
    std::vector<double> X(n);
    uint64_t s = 0x9E3779B97F4A7C15ULL;
    for (size_t idx = 0; idx < n; ++idx) {
      s ^= s >> 12;
      s ^= s << 25;
      s ^= s >> 27;
      const uint64_t v = s * 0x2545F4914F6CDD1DULL;
      if ((v & 255ULL) == 0ULL) {
        X[idx] = -0.0;
      } else {
        X[idx] = ((double)(int64_t)(v >> 11) * (1.0 / 9007199254740992.0)) * 8.0;
      }
    }
    assertZeroUlpJacobian("full_512x20", X, L, K, modes);
  }

  std::printf("[parity] jacobianContacts PASSED 0-ULP memcmp==0 on contacts and mutated X across all shapes!\n");
}

void runSelectByteClassifierParity() {
  // Verify all 256 byte values [0x00..0xFF] across every alignment offset and tail length.
  for (int b = 0; b < 256; ++b) {
    const unsigned char uc = (unsigned char)b;
    const char c = (char)uc;
    const bool refKeep =
        (c != '\0') && !(c >= 'a' && c <= 'z') && c != '.' && c != '*' && !std::isspace(uc);
    const bool tblKeep = msap_detail::seqKeepTable()[uc] != 0;
    requireTrue(refKeep == tblKeep, "seqKeepTable 256-byte parity mismatch");
    if (refKeep) {
      requireTrue((char)std::toupper(uc) == c, "toupper non-identity on kept byte in C locale");
    }
  }

  std::vector<char> allBytes(512);
  for (size_t i = 0; i < allBytes.size(); ++i) allBytes[i] = (char)((i * 73 + 19) & 0xFF);

  const int maxMode = msap_detail::selectSimdMode();
  for (size_t off = 0; off < 64; ++off) {
    for (size_t len = 0; len <= 200; ++len) {
      std::string want;
      for (size_t i = 0; i < len; ++i) {
        const char c = allBytes[off + i];
        if (c != '\0' && !(c >= 'a' && c <= 'z') && c != '.' && c != '*' && !std::isspace((unsigned char)c)) {
          want.push_back((char)std::toupper((unsigned char)c));
        }
      }
      std::vector<char> dst(len + 64, '\x7f');
      const size_t n0 = msap_detail::appendSeqBytesScalar(dst.data(), allBytes.data() + off, len);
      requireTrue(std::string(dst.data(), n0) == want, "appendSeqBytesScalar mismatch");
#if LF_MSAP_SELECT_X86_SIMD
      if (maxMode >= 1) {
        std::fill(dst.begin(), dst.end(), '\x7f');
        const size_t n1 = msap_detail::appendSeqBytesAvx2(dst.data(), allBytes.data() + off, len);
        requireTrue(std::string(dst.data(), n1) == want, "appendSeqBytesAvx2 mismatch");
      }
      if (maxMode >= 2) {
        std::fill(dst.begin(), dst.end(), '\x7f');
        const size_t n2 = msap_detail::appendSeqBytesAvx512Bw(dst.data(), allBytes.data() + off, len);
        requireTrue(std::string(dst.data(), n2) == want, "appendSeqBytesAvx512Bw mismatch");
      }
      if (maxMode >= 3) {
        std::fill(dst.begin(), dst.end(), '\x7f');
        const size_t n3 = msap_detail::appendSeqBytesAvx512Vbmi2(dst.data(), allBytes.data() + off, len);
        requireTrue(std::string(dst.data(), n3) == want, "appendSeqBytesAvx512Vbmi2 mismatch");
      }
#endif
    }
  }
}

void assertReadA3mParity(const char* label, const std::string& rawBytes, const std::vector<int>& modes) {
  const std::string path = writeTempBytes(rawBytes);
  const Alignment ref = msap_detail::readA3mReference(path);
  for (int m : modes) {
    const Alignment got = (m == 99) ? readA3m(path) : msap_detail::readA3mMode(path, m);
    if (got.rows != ref.rows || got.chainBreaks != ref.chainBreaks) {
      std::remove(path.c_str());
      std::fprintf(stderr, "FAIL readA3m mismatch on '%s' (mode=%d): rows %zu vs %zu, breaks %zu vs %zu\n",
                   label, m, got.rows.size(), ref.rows.size(), got.chainBreaks.size(), ref.chainBreaks.size());
      std::exit(1);
    }
  }
  std::remove(path.c_str());
}

void assertReadA3mErrorParity(const char* label, const std::string& rawBytes, bool missingFile,
                              const std::vector<int>& modes) {
  const std::string path = missingFile ? "/tmp/msap_build_nonexistent_file_99887766.a3m" : writeTempBytes(rawBytes);
  const CapturedExit ref = captureLfExit([&] { (void)msap_detail::readA3mReference(path); });
  requireTrue(ref.exited && ref.code == 1, "expected Reference readA3m to call lfExit(1)");
  for (int m : modes) {
    const CapturedExit got = captureLfExit([&] {
      if (m == 99) (void)readA3m(path);
      else (void)msap_detail::readA3mMode(path, m);
    });
    if (!got.exited || got.code != ref.code || got.err != ref.err) {
      if (!missingFile) std::remove(path.c_str());
      std::fprintf(stderr, "FAIL readA3m error mismatch on '%s' (mode=%d):\n  ref(code=%d): %s\n  got(code=%d): %s\n",
                   label, m, ref.code, ref.err.c_str(), got.code, got.err.c_str());
      std::exit(1);
    }
  }
  if (!missingFile) std::remove(path.c_str());
}

void assertFilterRowsParity(const char* label, const std::vector<std::string>& rows,
                            const char* covStr, const char* qidStr, const std::vector<int>& modes) {
  const RowPercent cov(covStr), qid(qidStr);
  const std::vector<int> ref = msap_detail::filterRowsReference(rows, cov, qid);
  for (int m : modes) {
    const std::vector<int> got =
        (m == 99) ? filterRows(rows, cov, qid) : msap_detail::filterRowsMode(rows, cov, qid, m);
    if (got != ref) {
      std::fprintf(stderr, "FAIL filterRows mismatch on '%s' (cov=%s, qid=%s, mode=%d): got %zu kept vs ref %zu\n",
                   label, covStr, qidStr, m, got.size(), ref.size());
      std::exit(1);
    }
  }
}

void runSelectParityTests() {
  const int maxMode = msap_detail::selectSimdMode();
  std::vector<int> readModes = {0};
  std::vector<int> filterModes = {0};
  if (maxMode >= 1) { readModes.push_back(1); filterModes.push_back(1); }
  if (maxMode >= 2) { readModes.push_back(2); filterModes.push_back(2); }
  if (maxMode >= 3) { readModes.push_back(3); }
  readModes.push_back(99);
  filterModes.push_back(99);

  std::printf("[parity] readA3m & filterRows (detected SIMD tier=%d)...\n", maxMode);
  runSelectByteClassifierParity();

  auto lit = [](const auto& arr) { return std::string(arr, sizeof(arr) - 1); };

  // 1. Adversarial embedded '\0', '\r\n', all 6 whitespace chars, lowercase, '.', '*', trailing/no-trailing '\n'
  {
    std::string s;
    s += lit("\0#4\0,3\t2,1\r\0\n");
    s += lit(">query\0_with_nul\r\n");
    s += lit("A\0C D\tE\va\fb\rc*d.A-D*E.f\0gFGH*\r\n");  // 11 cols: ACDEA-DEFGH -> chainBreaks {4, 8}
    s += lit("\0>hit1_leading_nul\r\0\n");
    s += lit("acdeACDE----FGHxyz.*\t \v\f\r");  // 11 cols, no trailing newline + trailing whitespace
    assertReadA3mParity("adversarial_nuls_whitespace_no_trailing_nl", s, readModes);

    s.push_back('\0');  // MMseqs2 trailing NUL without newline
    assertReadA3mParity("mmseqs2_trailing_nul", s, readModes);

    s.push_back('\n');
    assertReadA3mParity("mmseqs2_trailing_nul_with_nl", s, readModes);

    // Line starting with leading space before '>' while inRecord (not a header in reference!)
    std::string sp = ">q\nACDEF>\n>h1\n >xyzACDEF\n";
    assertReadA3mParity("leading_space_gt_in_record", sp, readModes);

    // Preamble junk & NUL-only lines before first '>'
    std::string pre;
    pre += lit("\0\0\r\n");
    pre += "ignored_preamble_before_record\n";
    pre += ">q\nACDEF\n";
    assertReadA3mParity("preamble_and_nul_cr_lines", pre, readModes);

    // Ultra-long single line (> 300 KB, crossing 256 KB fread chunk boundary) with lowercase insertions & NULs
    std::string huge = ">q\n";
    std::string qRow(1024, 'A');
    huge += qRow + "\n>huge_insertions_across_chunk\n";
    for (int i = 0; i < 1024; ++i) {
      huge.push_back('A');
      huge.append(300, 'a');  // 307,200 lowercase insertion bytes on ONE single line!
      if ((i & 15) == 0) huge.push_back('\0');
    }
    assertReadA3mParity("chunk_crossing_300kb_line", huge, readModes);
  }

  // 2. Lengths L in {0, 1, 31, 32, 33, 63, 64, 65, 511, 1024} for BOTH readA3m and filterRows,
  //    including queries containing '-' and exact boundary thresholds!
  const int lengths[] = {0, 1, 31, 32, 33, 63, 64, 65, 511, 1024};
  const char* kAA = "ARNDCEQGHILKMFPSTWYV";
  std::mt19937 rng(0x5E1EC7u);

  for (int L : lengths) {
    if (L == 0) {
      // L == 0 in readA3m must error identically
      assertReadA3mErrorParity("empty_query_L0", ">q\n\n>h1\n\n", false, readModes);
      // L == 0 in filterRows (empty strings, empty vector)
      assertFilterRowsParity("empty_vec", {}, "70", "30", filterModes);
      assertFilterRowsParity("zero_len_rows_qid0", {"", "", ""}, "70", "0", filterModes);
      assertFilterRowsParity("zero_len_rows_qid30", {"", "", ""}, "70", "30", filterModes);
      continue;
    }

    // Construct query with '-' at ~15% of columns (critical check for (s[i] != '-') & (s[i] == q[i])!)
    std::string q((size_t)L, 'A');
    for (int i = 0; i < L; ++i) {
      q[(size_t)i] = (i % 7 == 0) ? '-' : kAA[(size_t)(i * 13 + 5) % 20];
    }

    // Build A3M file with insertions, all 6 whitespace chars, embedded NULs, CRLF, and boundary coverage/identity rows
    std::vector<std::string> expectedRows;
    expectedRows.push_back(q);

    // Generate 48 diverse rows hitting exact cov and qid boundaries
    for (int r = 0; r < 48; ++r) {
      std::string row = q;
      const int targetNongap = (r < 16) ? std::min(L, std::max(0, (70 * L) / 100 + (r - 8))) : (int)(rng() % (uint32_t)(L + 1));
      // First make every position non-gap (replacing query '-' with 'A')
      for (int i = 0; i < L; ++i) {
        if (row[(size_t)i] == '-') row[(size_t)i] = kAA[(size_t)(i + r) % 20];
      }
      // Place (L - targetNongap) gaps, preferring some positions where q[i] == '-' and some where q[i] != '-'
      int gapsToPlace = L - targetNongap;
      for (int i = 0; i < L && gapsToPlace > 0; ++i) {
        const int pos = (i * 17 + r * 3) % L;
        if (row[(size_t)pos] != '-') {
          row[(size_t)pos] = '-';
          --gapsToPlace;
        }
      }
      // Mutate a subset of non-gap residues to test exact qid cutoffs
      const int mutGoal = (r * 3) % (L + 1);
      int mutated = 0;
      for (int i = 0; i < L && mutated < mutGoal; ++i) {
        const int pos = (i * 11 + r * 5) % L;
        if (row[(size_t)pos] != '-' && row[(size_t)pos] == q[(size_t)pos]) {
          row[(size_t)pos] = (q[(size_t)pos] == 'A') ? 'R' : 'A';
          ++mutated;
        }
      }
      expectedRows.push_back(row);
    }

    // Serialize into adversarial A3M text (half with trailing '\n', half without)
    for (int trailingNl = 0; trailingNl <= 1; ++trailingNl) {
      std::string a3m;
      if (L >= 4) {
        a3m += "#" + std::to_string(L / 2) + "," + std::to_string(L - L / 2) + "\t1,1\r\n";
      }
      for (size_t r = 0; r < expectedRows.size(); ++r) {
        a3m += ">seq_" + std::to_string(r);
        if ((r & 3) == 1) a3m.push_back('\0');
        a3m += ((r & 1) ? "\r\n" : "\n");
        const std::string& seq = expectedRows[r];
        for (int i = 0; i < L; ++i) {
          if (((i + (int)r) % 19) == 0) a3m += "ac*";
          if (((i + (int)r) % 29) == 0) a3m.push_back(" \t\v\f"[(i + r) & 3]);
          if (((i + (int)r) % 47) == 0) a3m.push_back('\0');
          if (i == L / 2 && (r & 2)) a3m += "\r\n";  // wrapped multiline sequence
          a3m.push_back(seq[(size_t)i]);
        }
        if (r + 1 < expectedRows.size() || trailingNl) {
          a3m += ((r & 1) ? "\r\n" : "\n");
        }
      }
      const std::string lbl = "a3m_L" + std::to_string(L) + (trailingNl ? "_nl" : "_nonl");
      assertReadA3mParity(lbl.c_str(), a3m, readModes);
    }

    // Also include a mismatched-length row inside filterRows input (filterRows skips s.size() != q.size())
    std::vector<std::string> filterInput = expectedRows;
    filterInput.push_back(q + "A");
    if (L > 1) filterInput.push_back(q.substr(0, (size_t)(L - 1)));

    const char* covCutoffs[] = {"0", "50", "70", "70.0000000000000001", "100"};
    const char* qidCutoffs[] = {"0", "15", "30", "33.3333333333333333", "75.5", "100"};
    for (const char* cv : covCutoffs) {
      for (const char* qi : qidCutoffs) {
        const std::string lbl = "filter_L" + std::to_string(L);
        assertFilterRowsParity(lbl.c_str(), filterInput, cv, qi, filterModes);
      }
    }
  }

  // 3. Error cases: missing file, empty file, whitespace/comment-only file, length mismatch
  assertReadA3mErrorParity("missing_file", "", true, readModes);
  assertReadA3mErrorParity("empty_0_bytes", "", false, readModes);
  assertReadA3mErrorParity("only_nuls_and_ws", lit("\0\0\r\n  \t\r\n"), false, readModes);
  assertReadA3mErrorParity("header_only_no_records", "#3,4\t1,1\n", false, readModes);
  assertReadA3mErrorParity("length_mismatch_row1", ">q\nACDEF\n>h1\nACDE\n", false, readModes);
  assertReadA3mErrorParity("length_mismatch_row2_longer", ">q\nACDEF\n>h1\nacACDEF*\n>h2\nACDEFG\n", false, readModes);

  std::printf("[parity] readA3m & filterRows PASSED all adversarial, boundary, and error parity tests!\n");
}

struct AbbaStats {
  double medianA, meanA, minA, maxA;
  double medianB, meanB, minB, maxB;
};

template <typename PrepFn, typename FnA, typename FnB>
AbbaStats runAbba7Prep(PrepFn&& prep, FnA&& fnA, FnB&& fnB) {
  auto measureMs = [&](auto&& f) -> double {
    prep();
    const auto t0 = std::chrono::steady_clock::now();
    f();
    const auto t1 = std::chrono::steady_clock::now();
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
  };

  // Warmup
  prep();
  fnA();
  prep();
  fnB();

  std::vector<double> aTimes(7), bTimes(7);
  for (int r = 0; r < 7; ++r) {
    // Interleaved A-B-B-A within each round cancels linear thermal/boost drift
    const double a1 = measureMs(fnA);
    const double b1 = measureMs(fnB);
    const double b2 = measureMs(fnB);
    const double a2 = measureMs(fnA);
    aTimes[(size_t)r] = 0.5 * (a1 + a2);
    bTimes[(size_t)r] = 0.5 * (b1 + b2);
  }

  auto summarize = [](std::vector<double> v, double& med, double& mean, double& mn, double& mx) {
    std::sort(v.begin(), v.end());
    med = v[v.size() / 2];
    mean = std::accumulate(v.begin(), v.end(), 0.0) / (double)v.size();
    mn = v.front();
    mx = v.back();
  };

  AbbaStats st{};
  summarize(aTimes, st.medianA, st.meanA, st.minA, st.maxA);
  summarize(bTimes, st.medianB, st.meanB, st.minB, st.maxB);
  return st;
}

template <typename FnA, typename FnB>
AbbaStats runAbba7(FnA&& fnA, FnB&& fnB) {
  return runAbba7Prep([] {}, std::forward<FnA>(fnA), std::forward<FnB>(fnB));
}

void printAbba(const char* title, const AbbaStats& s) {
  std::printf("  %-42s | Ref: %8.2f ms (mean %8.2f, [%7.2f..%7.2f]) | Opt: %8.2f ms (mean %8.2f, [%7.2f..%7.2f]) | %5.2fx\n",
              title,
              s.medianA, s.meanA, s.minA, s.maxA,
              s.medianB, s.meanB, s.minB, s.maxB,
              s.medianA / std::max(s.medianB, 1e-9));
}

void runBenchmarks() {
  std::printf("\n[bench] 7-round interleaved ABBA benchmarks (Ref = original upstream, Opt = runtime-dispatched SIMD):\n");
  volatile float sinkF = 0.f;
  volatile size_t sinkZ = 0;

  // 1. jacobianContacts (L=256, K=20) — 104.86 MB
  {
    const int L = 256, K = 20;
    const size_t n = (size_t)L * (size_t)K * (size_t)L * 20;
    std::vector<double> src(n), work(n);
    for (size_t i = 0; i < n; ++i) src[i] = (double)((int)(i % 97) - 48) * 0.03125;

    const AbbaStats st = runAbba7Prep(
        [&] { std::memcpy(work.data(), src.data(), n * sizeof(double)); },
        [&] {
          auto c = msap_detail::jacobianContactsReference(work, L, K);
          sinkF = c[1] + (float)work[0];
        },
        [&] {
          auto c = jacobianContacts(work, L, K);
          sinkF = c[1] + (float)work[0];
        });
    printAbba("jacobianContacts (L=256, K=20, 105 MB)", st);
  }

  // 2. jacobianContacts (L=512, K=20) — 838.86 MB
  {
    const int L = 512, K = 20;
    const size_t n = (size_t)L * (size_t)K * (size_t)L * 20;
    std::vector<double> src(n), work(n);
    for (size_t i = 0; i < n; ++i) src[i] = (double)((int)(i % 97) - 48) * 0.03125;

    const AbbaStats st = runAbba7Prep(
        [&] { std::memcpy(work.data(), src.data(), n * sizeof(double)); },
        [&] {
          auto c = msap_detail::jacobianContactsReference(work, L, K);
          sinkF = c[1] + (float)work[0];
        },
        [&] {
          auto c = jacobianContacts(work, L, K);
          sinkF = c[1] + (float)work[0];
        });
    printAbba("jacobianContacts (L=512, K=20, 839 MB)", st);
  }

  // 3. readA3m & filterRows at N=30000, L=1024
  {
    const int N = 30000, L = 1024;
    const char* kAA = "ARNDCEQGHILKMFPSTWYV";
    std::string q((size_t)L, 'A');
    for (int i = 0; i < L; ++i) q[(size_t)i] = kAA[(size_t)(i * 7 + 3) % 20];

    std::string a3mContent;
    a3mContent.reserve((size_t)N * (size_t)(L + 40));
    a3mContent += ">query_0\n" + q + "\n";
    for (int r = 1; r < N; ++r) {
      a3mContent += ">homolog_" + std::to_string(r) + " UniRef100_test\n";
      const int gapStart = (r * 37) % L;
      const int gapLen = (r % 5 == 0) ? 360 : ((r % 3 == 0) ? 180 : 40);
      for (int i = 0; i < L; ++i) {
        if ((i + r) % 61 == 0) a3mContent += "acde";  // realistic A3M lowercase insertions
        const int rel = (i - gapStart + L) % L;
        if (rel < gapLen) {
          a3mContent.push_back('-');
        } else if (((i * 13 + r * 7) & 3) != 0) {
          a3mContent.push_back(kAA[(size_t)(i + r) % 20]);
        } else {
          a3mContent.push_back(q[(size_t)i]);
        }
      }
      a3mContent.push_back('\n');
    }

    const std::string path = writeTempBytes(a3mContent);
    const Alignment parsedRef = msap_detail::readA3mReference(path);
    const Alignment parsedOpt = readA3m(path);
    requireTrue(parsedRef.rows == parsedOpt.rows, "30000x1024 readA3m benchmark parity check failed");

    const RowPercent cov("70"), qid("15");
    const std::vector<int> keptRef = msap_detail::filterRowsReference(parsedOpt.rows, cov, qid);
    const std::vector<int> keptOpt = filterRows(parsedOpt.rows, cov, qid);
    requireTrue(keptRef == keptOpt, "30000x1024 filterRows benchmark parity check failed");

    const AbbaStats stFilter = runAbba7(
        [&] {
          auto k = msap_detail::filterRowsReference(parsedOpt.rows, cov, qid);
          sinkZ = k.size();
        },
        [&] {
          auto k = filterRows(parsedOpt.rows, cov, qid);
          sinkZ = k.size();
        });
    printAbba("filterRows (N=30000, L=1024)", stFilter);

    const AbbaStats stRead = runAbba7(
        [&] {
          auto a = msap_detail::readA3mReference(path);
          sinkZ = a.rows.size();
        },
        [&] {
          auto a = readA3m(path);
          sinkZ = a.rows.size();
        });
    printAbba("readA3m (N=30000, L=1024)", stRead);

    const AbbaStats stBoth = runAbba7(
        [&] {
          auto a = msap_detail::readA3mReference(path);
          auto k = msap_detail::filterRowsReference(a.rows, cov, qid);
          sinkZ = k.size();
        },
        [&] {
          auto a = readA3m(path);
          auto k = filterRows(a.rows, cov, qid);
          sinkZ = k.size();
        });
    printAbba("readA3m + filterRows (N=30000, L=1024)", stBoth);

    std::remove(path.c_str());
  }

  (void)sinkF;
  (void)sinkZ;
}

}  // namespace

int main(int argc, char** argv) {
  bool parityOnly = false;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--parity-only") == 0) parityOnly = true;
  }
  runJacobianParityTests();
  runSelectParityTests();
  if (!parityOnly) runBenchmarks();
  std::puts("\nALL PARITY TESTS AND BENCHMARKS PASSED");
  return 0;
}

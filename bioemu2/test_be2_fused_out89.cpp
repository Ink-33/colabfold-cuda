// Pure C++17 host unit test for BioEmu-2 be2fusedout89_policy.h.
// Build: g++-14 -std=c++17 -O2 -Wall -Wextra -Werror bioemu2/test_be2_fused_out89.cpp -o /tmp/test_fo89
#include <array>
#include <cassert>
#include <cstdio>
#include <set>
#include "src/be2fusedout89_policy.h"

using namespace be2_fused_out89;

int main() {
  // 1. SMEM budgets for 2 CTAs/SM on sm_89 (101,376 B opt-in)
  static_assert(PostLayoutCp::TOTAL_B == 40960u);
  static_assert(PostLayoutLdgB::TOTAL_B == 32768u);
  assert((PostLayoutCp::TOTAL_B + STATIC_SMEM_RESERVE) * 2u <= SM89_MAX_OPTIN);
  assert((PostLayoutLdgB::TOTAL_B + STATIC_SMEM_RESERVE) * 2u <= SM89_MAX_OPTIN);

  // 2. swz64 bijectivity and 8-half alignment on all [64, 64] entries
  {
    std::set<int> seen;
    for (int r = 0; r < 64; ++r) {
      for (int c = 0; c < 64; ++c) {
        int idx = swz64(r, c);
        assert(idx >= r * 64 && idx < (r + 1) * 64);
        assert(seen.insert(idx).second);
      }
      for (int ch = 0; ch < 8; ++ch) {
        assert((swz64(r, ch * 8) & 7) == 0);
      }
    }
    assert(seen.size() == 64u * 64u);
  }

  // 3. swz32 bijectivity, 8-half alignment, and ldsm4 bank-conflict-free proof (8 rows x 16B)
  {
    std::set<int> seen;
    for (int r = 0; r < 128; ++r) {
      for (int c = 0; c < 32; ++c) {
        int idx = swz32(r, c);
        assert(idx >= r * 32 && idx < (r + 1) * 32);
        assert(seen.insert(idx).second);
      }
      for (int ch = 0; ch < 4; ++ch) {
        assert((swz32(r, ch * 8) & 7) == 0);
      }
    }
    assert(seen.size() == 128u * 32u);
    for (int rBase = 0; rBase < 128; rBase += 8) {
      for (int ch = 0; ch < 4; ++ch) {
        std::array<bool, 32> banks{};
        for (int dr = 0; dr < 8; ++dr) {
          int byteOff = swz32(rBase + dr, ch * 8) * 2;
          for (int w = 0; w < 4; ++w) {
            int b = ((byteOff / 4) + w) & 31;
            assert(!banks[b]);
            banks[b] = true;
          }
        }
      }
    }
  }

  // 4. interleaved-4 row mapping
  for (int i = 0; i < 64; ++i) {
    int g = i / 4, l = i % 4;
    assert(interleaved4W1Row(i) == 8 * g + l);
    assert(interleaved4W2Row(i) == 8 * g + 4 + l);
  }

  // 5. CUDA 13 probe & kernel attributes matrix
  assert(eligibleDeviceCC(89));
  assert(eligibleDeviceCC(120));
  assert(!eligibleDeviceCC(80));
  assert(!eligibleDeviceCC(86));
  assert(!eligibleDeviceCC(90));
  assert(!eligibleDeviceCC(100));

  assert(eligibleProbeAttr(89, 89, 89, 0, 32));
  assert(eligibleProbeAttr(89, 89, 90, 0, 32));   // CUDA 13 ptxVersion=90, binaryVersion=89
  assert(!eligibleProbeAttr(89, 89, 80, 0, 32));
  assert(!eligibleProbeAttr(89, 80, 89, 0, 32));
  assert(eligibleProbeAttr(120, 120, 120, 0, 32));
  assert(!eligibleProbeAttr(120, 89, 89, 0, 32));
  assert(!eligibleProbeAttr(120, 89, 90, 0, 32));
  assert(!eligibleProbeAttr(89, 89, 89, 8, 32));  // localSizeBytes != 0
  assert(!eligibleProbeAttr(89, 89, 89, 0, 64));

  assert(eligibleKernelAttr(89, 89, 90, 0, 128, 256, 0, PostLayoutCp::TOTAL_B, SM89_MAX_OPTIN));
  assert(eligibleKernelAttr(120, 120, 120, 0, 128, 256, 1024, PostLayoutLdgB::TOTAL_B, SM89_MAX_OPTIN));
  assert(!eligibleKernelAttr(89, 89, 89, 16, 128, 256, 0, PostLayoutCp::TOTAL_B, SM89_MAX_OPTIN));
  assert(eligibleKernelAttr(89, 89, 89, 0, 128, 256, 0, 101376u, 101376u));
  assert(!eligibleKernelAttr(89, 89, 89, 0, 128, 256, 1024, 101376u, 101376u));
  assert(!eligibleKernelAttr(89, 89, 89, 0, 4, 256, 0, PostLayoutCp::TOTAL_B, SM89_MAX_OPTIN));
  assert(!eligibleKernelAttr(89, 89, 89, 0, 128, 128, 0, PostLayoutCp::TOTAL_B, SM89_MAX_OPTIN));

  // 6. Shape & launch spec & alignment
  assert(eligiblePostShape(4096, 128, 512, 128));
  assert(!eligiblePostShape(4095, 128, 512, 128));
  assert(eligiblePostShape(64, 128, 512, 128, 64));
  assert(!eligiblePostShape(4096, 768, 512, 128));
  assert(!eligiblePostShape(4096, 128, 512, 768));
  assert(!eligiblePostShape(4096, 128, 96, 128));
  assert(!eligiblePostShape(static_cast<size_t>(65536) * 64, 128, 512, 128));
  LaunchSpec lsCp = postLaunchSpec(4161, false);
  assert(lsCp.gridX == 66u && lsCp.bm == 64 && lsCp.threads == 256 && lsCp.smemBytes == 40960u);
  LaunchSpec lsLd = postLaunchSpec(4161, true);
  assert(lsLd.gridX == 66u && lsLd.bm == 64 && lsLd.threads == 256 && lsLd.smemBytes == 32768u);
  assert(isAligned16Addr(16) && !isAligned16Addr(8));
  assert(isAligned8Addr(8) && !isAligned8Addr(4));

  std::printf("TEST_BE2_FUSED_OUT89_HOST: PASS\n");
  return 0;
}

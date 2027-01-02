// Pure C++17 layout, swizzle, CUDA 13 probe guard, and tile policy for BioEmu-2
// sm_89 / sm_120a fused post-attention atom-stream mma.m16n8k16 kernels
// (LF_BE2_FUSED_OUT_SM89, cp.async vs LDG_B). Zero CUDA runtime dependencies.
#pragma once

#include <cstddef>
#include <cstdint>

namespace be2_fused_out89 {

#ifdef __CUDACC__
#define BE2_FO89_HD __host__ __device__
#else
#define BE2_FO89_HD
#endif

static constexpr int D_ATOM = 128;
static constexpr int BM = 64;
static constexpr int BN = 128;
static constexpr int BK = 64;
static constexpr int BK_W = 32;
static constexpr int NTHR = 256;
static constexpr int MIN_BLOCKS = 2;
static constexpr size_t MIN_ROWS = 4096u;
static constexpr int MAX_GRID_DIM = 65535;
static constexpr uint32_t SM89_MAX_OPTIN = 101376u;
static constexpr uint32_t STATIC_SMEM_RESERVE = 1024u;

// 2-stage cp.async layout (40,960 B/CTA -> 2 CTAs/SM on 101,376 B opt-in SMEM):
//   HH_K0 (8 KiB) | HH_K1 (8 KiB) | G0 (8 KiB) | W0 (8 KiB) | W1 (8 KiB)
struct PostLayoutCp {
  static constexpr uint32_t HH_TILE_B = static_cast<uint32_t>(BM * BK * 2);     // 8,192 B
  static constexpr uint32_t G_TILE_B  = static_cast<uint32_t>(BM * BK * 2);     // 8,192 B
  static constexpr uint32_t W_STAGE_B = static_cast<uint32_t>(BN * BK_W * 2);   // 8,192 B
  static constexpr uint32_t HH_K0_OFF = 0u;
  static constexpr uint32_t HH_K1_OFF = HH_K0_OFF + HH_TILE_B;
  static constexpr uint32_t G0_OFF    = HH_K1_OFF + HH_TILE_B;
  static constexpr uint32_t W0_OFF    = G0_OFF    + G_TILE_B;
  static constexpr uint32_t W1_OFF    = W0_OFF    + W_STAGE_B;
  static constexpr uint32_t TOTAL_B   = W1_OFF    + W_STAGE_B;                  // 40,960 B

  static_assert((TOTAL_B + STATIC_SMEM_RESERVE) * MIN_BLOCKS <= SM89_MAX_OPTIN,
                "PostLayoutCp exceeds sm_89 2 CTAs/SM SMEM budget");
};

// LDG_B layout (32,768 B/CTA -> 2 CTAs/SM on 101,376 B opt-in SMEM, zero cp.async):
//   HH_K0 (8 KiB) | HH_K1 (8 KiB) | G0 (8 KiB) | G1 (8 KiB)
struct PostLayoutLdgB {
  static constexpr uint32_t HH_TILE_B = static_cast<uint32_t>(BM * BK * 2);     // 8,192 B
  static constexpr uint32_t G_TILE_B  = static_cast<uint32_t>(BM * BK * 2);     // 8,192 B
  static constexpr uint32_t HH_K0_OFF = 0u;
  static constexpr uint32_t HH_K1_OFF = HH_K0_OFF + HH_TILE_B;
  static constexpr uint32_t G0_OFF    = HH_K1_OFF + HH_TILE_B;
  static constexpr uint32_t G1_OFF    = G0_OFF    + G_TILE_B;
  static constexpr uint32_t TOTAL_B   = G1_OFF    + G_TILE_B;                   // 32,768 B

  static_assert((TOTAL_B + STATIC_SMEM_RESERVE) * MIN_BLOCKS <= SM89_MAX_OPTIN,
                "PostLayoutLdgB exceeds sm_89 2 CTAs/SM SMEM budget");
};

// Conflict-free XOR swizzle for [R, 64] half tiles (8 x 16B chunks per row).
BE2_FO89_HD constexpr int swz64(int r, int c) noexcept {
  return r * 64 + (c ^ (((r & 3) << 4) | ((r & 4) << 1)));
}

// Conflict-free XOR swizzle for [R, 32] half tiles (4 x 16B chunks per row).
BE2_FO89_HD constexpr int swz32(int r, int c) noexcept {
  return r * 32 + (c ^ (((r >> 1) & 3) << 3));
}

// BioEmu-2 interleaved-4 weight mirror layout ([I/4, 2, 4, C] half).
BE2_FO89_HD constexpr int interleaved4W1Row(int n) noexcept {
  return ((n & ~3) << 1) | (n & 3);
}

BE2_FO89_HD constexpr int interleaved4W2Row(int n) noexcept {
  return interleaved4W1Row(n) + 4;
}

BE2_FO89_HD constexpr bool isAligned16Addr(uintptr_t addr) noexcept {
  return (addr & 15u) == 0u;
}

BE2_FO89_HD constexpr bool isAligned8Addr(uintptr_t addr) noexcept {
  return (addr & 7u) == 0u;
}

BE2_FO89_HD inline bool isAligned16Ptr(const void* p) noexcept {
  return isAligned16Addr(reinterpret_cast<uintptr_t>(p));
}

BE2_FO89_HD inline bool isAligned8Ptr(const void* p) noexcept {
  return isAligned8Addr(reinterpret_cast<uintptr_t>(p));
}

BE2_FO89_HD constexpr bool eligibleDeviceCC(int cc) noexcept {
  return cc == 89 || cc == 120;
}

// CUDA 13 -arch=sm_89 reports ptxVersion=90 with binaryVersion=89 (cf. fg2rl2_tu.cu:754-757).
BE2_FO89_HD constexpr bool eligibleArchAttr(int cc, int binVer, int ptxVer) noexcept {
  if (cc == 89) return binVer == 89 && ptxVer >= 89;
  if (cc == 120) return ptxVer >= 120;
  return false;
}

BE2_FO89_HD constexpr bool eligibleProbeAttr(int cc, int binVer, int ptxVer,
                                             size_t localBytes, int maxThr) noexcept {
  return eligibleArchAttr(cc, binVer, ptxVer) && localBytes == 0u && maxThr == 32;
}

BE2_FO89_HD constexpr bool eligibleKernelAttr(int cc, int binVer, int ptxVer,
                                              size_t localBytes, int numRegs, int maxThr,
                                              size_t staticSmem, uint32_t dynSmem,
                                              uint32_t maxOptin) noexcept {
  return eligibleArchAttr(cc, binVer, ptxVer) && localBytes == 0u &&
         numRegs > 8 && maxThr >= NTHR &&
         staticSmem <= STATIC_SMEM_RESERVE &&
         static_cast<uint64_t>(dynSmem) + static_cast<uint64_t>(staticSmem) <=
             static_cast<uint64_t>(maxOptin);
}

BE2_FO89_HD constexpr bool eligiblePostShape(size_t rows, int D, int I, int Co,
                                             size_t minRows = MIN_ROWS) noexcept {
  if (rows == 0u || rows < minRows || D != D_ATOM || Co != D_ATOM) return false;
  if (I < 64 || (I % 64) != 0) return false;
  const size_t m64 = (rows + 63u) / 64u;
  if (m64 == 0u || m64 > static_cast<size_t>(MAX_GRID_DIM)) return false;
  return true;
}

struct LaunchSpec {
  unsigned gridX;
  int bm;
  int threads;
  uint32_t smemBytes;
};

BE2_FO89_HD constexpr LaunchSpec postLaunchSpec(size_t rows, bool ldgB) noexcept {
  if (rows == 0u) return {0u, 0, 0, 0u};
  const size_t m64 = (rows + 63u) / 64u;
  if (m64 > static_cast<size_t>(MAX_GRID_DIM)) return {0u, 0, 0, 0u};
  return {static_cast<unsigned>(m64), BM, NTHR,
          ldgB ? PostLayoutLdgB::TOTAL_B : PostLayoutCp::TOTAL_B};
}

}  // namespace be2_fused_out89

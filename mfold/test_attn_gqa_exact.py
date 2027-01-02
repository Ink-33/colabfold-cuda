#!/usr/bin/env python3
"""GPU 0-ULP bitwise-identity edge test for MarinFold GQA attention kernels in mfold/src/qwen3.cuh.

Compiles a small CUDA harness directly against mfold/src/qwen3.cuh with
-DLF_MFOLD_GQA_16R=1 -DLF_MFOLD_GQA_8R=1 and verifies exact 0-ULP bitwise
equality of attnGqa4TwoRowsK, attnGqa4EightRowsK, and attnGqa4SixteenRowsK
against attnGqa4K across 30 edge cases (non-multiple row counts, own=nullptr,
last-layer own[0]=-1, mixed own within a warp, lim=0, wild unsorted limits,
and NaN/Inf-poisoned unreferenced K/V cache slots).
"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

HARNESS = r"""
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#include "af3/src/common.cuh"
#include "mfold/src/qwen3.cuh"

static void verifyExact(const char* kname, const char* label, int rows,
                        const std::vector<float>& ref, const std::vector<float>& got) {
  int diffs = 0;
  for (size_t i = 0; i < ref.size(); ++i) {
    uint32_t a, b;
    std::memcpy(&a, &ref[i], 4);
    std::memcpy(&b, &got[i], 4);
    if (a != b) ++diffs;
  }
  if (diffs != 0) {
    fprintf(stderr, "FAIL [%s] %-32s rows=%-4d diffs=%d / %zu\n", kname, label, rows, diffs, ref.size());
    std::exit(1);
  }
}

static void runCase(const char* label, int rows, int cacheRows, const std::vector<int>& hLim,
                    const std::vector<int>* hOwn, bool poisonUnused, bool test8, bool test16) {
  constexpr int heads = 32, kvHeads = 8, D = 64;
  constexpr int qStride = (heads + 2 * kvHeads) * D, kStride = kvHeads * D;
  const float scale = 1.f / std::sqrt((float)D);
  std::mt19937 rng(12345 + rows + (hOwn ? 1 : 0) + (poisonUnused ? 7 : 0));
  std::normal_distribution<float> dist(0.f, 1.f);
  std::vector<float> hQkv((size_t)rows * qStride), hK((size_t)cacheRows * kStride), hV((size_t)cacheRows * kStride);
  for (auto& x : hQkv) x = dist(rng);
  for (auto& x : hK) x = dist(rng);
  for (auto& x : hV) x = dist(rng);

  if (poisonUnused) {
    std::vector<bool> used(cacheRows, false);
    for (int r = 0; r < rows; ++r) {
      for (int k = 0; k < hLim[r]; ++k) used[k] = true;
      if (hOwn && (*hOwn)[r] >= 0) used[(*hOwn)[r]] = true;
    }
    for (int k = 0; k < cacheRows; ++k) {
      if (!used[k]) {
        for (int c = 0; c < kStride; ++c) {
          hV[(size_t)k * kStride + c] = std::numeric_limits<float>::quiet_NaN();
          hK[(size_t)k * kStride + c] = std::numeric_limits<float>::infinity();
        }
      }
    }
  }

  float *dQkv = nullptr, *dK = nullptr, *dV = nullptr, *dRef = nullptr, *dGot = nullptr;
  int *dLim = nullptr, *dOwn = nullptr;
  const size_t outN = (size_t)rows * heads * D;
  CK(cudaMalloc(&dQkv, hQkv.size() * 4));
  CK(cudaMalloc(&dK, hK.size() * 4));
  CK(cudaMalloc(&dV, hV.size() * 4));
  CK(cudaMalloc(&dRef, outN * 4));
  CK(cudaMalloc(&dGot, outN * 4));
  CK(cudaMalloc(&dLim, rows * 4));
  CK(cudaMemcpy(dQkv, hQkv.data(), hQkv.size() * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dK, hK.data(), hK.size() * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dV, hV.data(), hV.size() * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(dLim, hLim.data(), rows * 4, cudaMemcpyHostToDevice));
  if (hOwn) {
    CK(cudaMalloc(&dOwn, rows * 4));
    CK(cudaMemcpy(dOwn, hOwn->data(), rows * 4, cudaMemcpyHostToDevice));
  }

  std::vector<float> ref(outN), got(outN);
  // Keep +0 as the expected zero-limit value. A missing candidate write must differ.
  CK(cudaMemset(dRef, 0, outN * 4));
  mfold::attnGqa4K<<<dim3(rows, kvHeads), dim3(64, 4)>>>(dQkv, dK, dV, dRef, dLim, dOwn, heads, qStride, kStride, scale);
  CK(cudaDeviceSynchronize());
  CK(cudaMemcpy(ref.data(), dRef, outN * 4, cudaMemcpyDeviceToHost));

  CK(cudaMemset(dGot, 0xa5, outN * 4));
  mfold::attnGqa4TwoRowsK<<<dim3(blocks(rows, 2), kvHeads), dim3(32, 8)>>>(
      dQkv, dK, dV, dGot, dLim, dOwn, rows, heads, qStride, kStride, scale);
  CK(cudaDeviceSynchronize());
  CK(cudaMemcpy(got.data(), dGot, outN * 4, cudaMemcpyDeviceToHost));
  verifyExact("2R", label, rows, ref, got);

  if (test8) {
    CK(cudaMemset(dGot, 0xa5, outN * 4));
    mfold::attnGqa4EightRowsK<<<dim3(kvHeads, blocks(rows, 8)), 128, mfold::ATTN_GQA8_SMEM>>>(
        dQkv, dK, dV, dGot, dLim, dOwn, rows, heads, qStride, kStride, scale);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(got.data(), dGot, outN * 4, cudaMemcpyDeviceToHost));
    verifyExact("8R", label, rows, ref, got);
  }

  if (test16) {
    CK(cudaMemset(dGot, 0xa5, outN * 4));
    mfold::attnGqa4SixteenRowsK<<<dim3(kvHeads, blocks(rows, 16)), 128, mfold::ATTN_GQA16_SMEM>>>(
        dQkv, dK, dV, dGot, dLim, dOwn, rows, heads, qStride, kStride, scale);
    CK(cudaDeviceSynchronize());
    CK(cudaMemcpy(got.data(), dGot, outN * 4, cudaMemcpyDeviceToHost));
    verifyExact("16R", label, rows, ref, got);
  }

  printf("  PASS %-32s rows=%-4d (2R%s%s: 0 bit-diffs)\n", label, rows,
         test8 ? "+8R" : "", test16 ? "+16R" : "");

  CK(cudaFree(dQkv));
  CK(cudaFree(dK));
  CK(cudaFree(dV));
  CK(cudaFree(dRef));
  CK(cudaFree(dGot));
  CK(cudaFree(dLim));
  if (dOwn) CK(cudaFree(dOwn));
}

int main() {
  const bool test8 = fitsSmem(mfold::ATTN_GQA8_SMEM);
  const bool test16 = fitsSmem(mfold::ATTN_GQA16_SMEM);
  if (test8) smemAttr(mfold::attnGqa4EightRowsK, mfold::ATTN_GQA8_SMEM);
  if (test16) smemAttr(mfold::attnGqa4SixteenRowsK, mfold::ATTN_GQA16_SMEM);
  printf("smemLimit=%zu B  testing: 2R%s%s\n", smemLimit(), test8 ? " 8R" : "", test16 ? " 16R" : "");

  // 1. Causal prefill (own=nullptr) across non-multiple row counts (16 cases)
  for (int rows : {1, 2, 7, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 201}) {
    std::vector<int> lim(rows);
    for (int r = 0; r < rows; ++r) lim[r] = r + 1;
    runCase("causal own=null", rows, rows + 16, lim, nullptr, true, test8, test16);
  }

  // 2. Last-layer shape: row 0 own=-1, rows 1..L own=P..P+L-1 (same-warp own divergence, 8 cases)
  for (int L : {1, 7, 15, 16, 17, 68, 200, 205}) {
    int P = 2 * L + 8, rows = L + 1;
    std::vector<int> lim(rows, P), own(rows);
    own[0] = -1;
    for (int r = 1; r < rows; ++r) own[r] = P + r - 1;
    runCase("last-layer own[0]=-1", rows, P + L + 8, lim, &own, true, test8, test16);
  }

  // 3. Mixed own + lim=0 + unsorted limits across 37 rows
  {
    int rows = 37, cacheRows = 260;
    std::vector<int> lim(rows), own(rows);
    for (int r = 0; r < rows; ++r) {
      lim[r] = (r % 5 == 0) ? 0 : ((r * 37) % 197);
      own[r] = (r % 3 == 0) ? -1 : (200 + r);
    }
    runCase("mixed own + lim=0 + unsorted", rows, cacheRows, lim, &own, true, test8, test16);
  }

  // 4. All lim=0, own=null (all-zero output)
  {
    int rows = 33;
    std::vector<int> lim(rows, 0);
    runCase("all lim=0 own=null", rows, 64, lim, nullptr, true, test8, test16);
  }

  // 5. All lim=0, own=self (only self key active)
  {
    int rows = 33;
    std::vector<int> lim(rows, 0), own(rows);
    for (int r = 0; r < rows; ++r) own[r] = r;
    runCase("all lim=0 own=self", rows, 64, lim, &own, true, test8, test16);
  }

  // 6. Single 16-row CTA with wild unsorted limits spanning 0..200 and NaN/Inf in unused K/V
  {
    int rows = 16;
    std::vector<int> lim = {0, 1, 63, 64, 65, 127, 128, 129, 200, 3, 0, 199, 64, 65, 1, 130};
    std::vector<int> own = {-1, 201, -1, 202, 203, -1, -1, 204, 205, -1, 206, -1, 207, 208, -1, -1};
    runCase("single CTA wild unsorted", rows, 220, lim, &own, true, test8, test16);
  }

  // 7. Full MarinFold joint prefix+candidates shape (even and odd L)
  for (int L : {200, 203}) {
    int P = 2 * L + 8, rows = P + L;
    std::vector<int> lim(rows), own(rows);
    for (int r = 0; r < P; ++r) { lim[r] = r + 1; own[r] = -1; }
    for (int r = 0; r < L; ++r) { lim[P + r] = P; own[P + r] = P + r; }
    runCase("joint MarinFold shape", rows, P + L + 8, lim, &own, true, test8, test16);
  }

  printf("PASS: all 30 MarinFold GQA attention edge cases matched attnGqa4K with 0 bit-diffs.\n");
  return 0;
}
"""


def find_nvcc() -> str:
    nvcc = shutil.which("nvcc")
    if nvcc:
        return nvcc
    for cand in ("/usr/local/cuda/bin/nvcc",):
        if os.path.exists(cand):
            return cand
    raise RuntimeError("nvcc not found on PATH or /usr/local/cuda/bin/nvcc")


def main():
    ap = argparse.ArgumentParser(description="Run 30-case 0-ULP edge test for MarinFold GQA attention kernels.")
    ap.add_argument("--arch", default="native", help="nvcc -arch value (default: native)")
    ap.add_argument("--tmp", default=None, help="Optional temp directory")
    args = ap.parse_args()

    root = Path(__file__).resolve().parents[1]
    nvcc = find_nvcc()
    with tempfile.TemporaryDirectory(dir=args.tmp) as td:
        cu = Path(td, "test_attn_gqa_exact.cu")
        exe = Path(td, "test_attn_gqa_exact")
        cu.write_text(HARNESS, encoding="utf-8")
        cmd = [
            nvcc,
            "-O3",
            "-std=c++17",
            f"-arch={args.arch}",
            "-DLF_MFOLD_GQA_16R=1",
            "-DLF_MFOLD_GQA_8R=1",
            f"-I{root}",
            str(cu),
            "-lcublas",
            "-o",
            str(exe),
        ]
        subprocess.run(cmd, check=True)
        subprocess.run([str(exe)], check=True)


if __name__ == "__main__":
    main()

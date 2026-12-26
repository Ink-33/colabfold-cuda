// nvcc -std=c++17 -O2 -arch=sm_86 -Iaf2/src -Iaf3/src tests/af2_bias_padding_test.cu -lcublas -lcublasLt -o /tmp/af2_bias_padding_test && /tmp/af2_bias_padding_test
// Regression test for zeroTriangleBiasPadding: verifies padding columns [L, stride) are re-zeroed when
// (1) fbias.bias is aliased to a shared scratch slot and overwritten by another family,
// (2) L changes to a smaller length with different padding columns inside the same buffer, and
// (3) releaseScratch() bumps SCRATCH_RELEASES and the allocator returns the same address.
#include "evoformer.cuh"
#include <cassert>
#include <cstdio>
#include <vector>

static void fillAll(half* dev, size_t n, float v) {
  std::vector<half> h(n, __float2half(v));
  CK(cudaMemcpy(dev, h.data(), n * sizeof(half), cudaMemcpyHostToDevice));
}

static void assertPaddingZero(const half* dev, int H, int L, int stride) {
  std::vector<half> h((size_t)H * L * stride);
  CK(cudaMemcpy(h.data(), dev, h.size() * sizeof(half), cudaMemcpyDeviceToHost));
  for (int row = 0; row < H * L; ++row) {
    for (int col = L; col < stride; ++col) {
      assert(__half2float(h[(size_t)row * stride + col]) == 0.f);
    }
  }
}

int main() {
  const int H = 4;

  // Case 1: Private buffer shrinks from L=13 (stride=16) to L=11 (stride=16).
  // Previously (bias == zeroedBias && biasN <= zeroedBiasN) skipped zeroing columns [11, 13).
  {
    int L1 = 13, s1 = 16;
    half* b1 = scratch<half>("fbias.bias", (size_t)H * L1 * s1);
    fillAll(b1, (size_t)H * L1 * s1, 7.f);
    zeroTriangleBiasPadding(b1, H, L1, s1);
    CK(cudaStreamSynchronize(STREAM));
    assertPaddingZero(b1, H, L1, s1);

    int L2 = 11, s2 = 16;
    half* b2 = scratch<half>("fbias.bias", (size_t)H * L2 * s2);
    assert(b2 == b1);
    // Simulate previous active columns [0, 13) holding non-zero bias values.
    fillAll(b2, (size_t)H * L2 * s2, 5.f);
    zeroTriangleBiasPadding(b2, H, L2, s2);
    CK(cudaStreamSynchronize(STREAM));
    assertPaddingZero(b2, H, L2, s2);
  }

  // Case 2: Shared scratch slot overwritten between calls at the same L.
  {
    SHARED_SLOT["fbias.bias"] = 0;
    int L = 10, s = 16;
    half* b = scratch<half>("fbias.bias", (size_t)H * L * s);
    fillAll(b, (size_t)H * L * s, 3.f);
    zeroTriangleBiasPadding(b, H, L, s);
    CK(cudaStreamSynchronize(STREAM));
    assertPaddingZero(b, H, L, s);

    // Another module sharing the slot scribbles over the entire buffer.
    fillAll(b, (size_t)H * L * s, 9.f);
    zeroTriangleBiasPadding(b, H, L, s);
    CK(cudaStreamSynchronize(STREAM));
    assertPaddingZero(b, H, L, s);
    SHARED_SLOT.erase("fbias.bias");
  }

  // Case 3: releaseScratch() bumps SCRATCH_RELEASES and next allocation may reuse the address.
  {
    int L = 10, s = 16;
    half* b = scratch<half>("fbias.bias", (size_t)H * L * s);
    fillAll(b, (size_t)H * L * s, 4.f);
    zeroTriangleBiasPadding(b, H, L, s);
    CK(cudaStreamSynchronize(STREAM));
    assertPaddingZero(b, H, L, s);

    releaseScratch();
    half* b2 = scratch<half>("fbias.bias", (size_t)H * L * s);
    fillAll(b2, (size_t)H * L * s, 6.f);
    zeroTriangleBiasPadding(b2, H, L, s);
    CK(cudaStreamSynchronize(STREAM));
    assertPaddingZero(b2, H, L, s);
    releaseScratch();
  }

  std::printf("af2_bias_padding_test: ok\n");
  return 0;
}

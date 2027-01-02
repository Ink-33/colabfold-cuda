// Empty-device host driver for EF2's atom embedder, diffusion denoiser, sampler, and confidence head.
// Device pass stays empty (LF_KSHARD == -1 <= 0 in ef2.cu); all kernels live in kshard1..8_tu.cu or standalone *_tu.cu.
#define LF_KSHARD -1
#define LF_EF2_HEADS_HOST 1
#include "ef2.cu"

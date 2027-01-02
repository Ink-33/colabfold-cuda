// Separate host driver unit for ESMFold2's folding trunk (trunk.cuh, pair90.cuh, triin90.cuh).
// Empty device pass: every kernel stands in kshard1..8_tu.cu or standalone *_tu.cu.
#define LF_KSHARD -1
#define LF_EF2_TRUNK_HOST 1
#include "ef2.cu"

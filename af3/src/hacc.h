// Whether a GEMM may hold its sums in f16 (--approx: cf-af3's main sets it once, before any fold). In a header of its own because
// the Hopper kernels' separate units (*_tu.cu, tu_common.cuh) ask it as well as the port. Attention kernels do not ask: an f16 sum
// of softmax weights times values is part of the 16-bit path.
#pragma once
inline bool& haccFlag() { static bool on = false; return on; }
inline bool haccAllowed() { return haccFlag(); }

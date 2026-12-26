// Separate translation unit for Hopper C=128 triangle-input kernels (tin90.cuh).
#include "tu_common.cuh"
#include "tr90_ptx.cuh"
#define LF_GIN90 LF_TR90

namespace {
thread_local cudaStream_t gStream = cudaStreamPerThread;
thread_local bool gPdl = true;
}

#define STREAM gStream

template <class K>
static inline void smemAttrNamed(K fn, size_t bytes, const char* name) {
  bool r = false;
  lf_tu::setSmemOnce(fn, r, bytes, name);
}

template <int BIT, class... KA, class... A>
static inline void trunkPdlLaunch(void (*k)(KA...), dim3 grid, dim3 block, size_t smem, A&&... args) {
  lf_tu::launchPdl(k, grid, block, smem, gStream, gPdl, std::forward<A>(args)...);
}

#define LF_TIN90_TU 1
#include "tin90.cuh"

namespace tin90 {

#if LF_AF2_TIN3WG
// Match the header's inline AF2 path for builds that define LF_AF3_MAIN_TU:
// both plane precisions and both ordinary/4x16-edge Params must be emitted.
bool tu_launchAf2ThreeP(bool p16, const Params& p, int sms, cudaStream_t stream, bool usePdl) {
  gStream = stream; gPdl = usePdl;
  if (p16) return launchAf2Three<true>(p, sms);
  return launchAf2Three<false>(p, sms);
}

bool tu_launchAf2ThreeE(bool p16, const EdgeParams& p, int sms, cudaStream_t stream, bool usePdl) {
  gStream = stream; gPdl = usePdl;
  if (p16) return launchAf2Three<true>(p, sms);
  return launchAf2Three<false>(p, sms);
}
#endif

bool tu_launchThreeP(bool p16, const Params& p, int sms, bool swz, bool fold, bool n64pp, bool hacc64, cudaStream_t stream, bool usePdl) {
  gStream = stream; gPdl = usePdl;
  if (p16) return launchThreeSwzFold<true>(p, sms, swz, fold, n64pp, hacc64);
  return launchThreeSwzFold<false>(p, sms, swz, fold, n64pp, hacc64);
}

bool tu_launchThreeE(bool p16, const EdgeParams& p, int sms, bool swz, bool fold, bool n64pp, bool hacc64, cudaStream_t stream, bool usePdl) {
  gStream = stream; gPdl = usePdl;
  if (p16) return launchThreeSwzFold<true>(p, sms, swz, fold, n64pp, hacc64);
  return launchThreeSwzFold<false>(p, sms, swz, fold, n64pp, hacc64);
}

void tu_launchTin2Wg(int mode, const Params* p, const EdgeParams* ep, int sms, cudaStream_t stream, bool usePdl) {
  gStream = stream; gPdl = usePdl;
  if (mode == 0) {
    static LF_TLS bool a = false;
    constexpr int SM = Lay<false, 2, true>::SMEM;
    lf_tu::setSmemOnce((tin90K<false, 2, Params, true>), a, (size_t)SM, "tin90::tin90K<false,2,P16>");
    trunkPdlLaunch<0>(tin90K<false, 2, Params, true>, dim3((unsigned)std::min((p->tiles + R - 1) / R, sms)), dim3(NTHR), (size_t)SM, *p);
  } else if (mode == 1) {
    static LF_TLS bool a = false;
    constexpr int SM = Lay<true, 2>::SMEM;
    lf_tu::setSmemOnce((tin90K<true, 2>), a, (size_t)SM, "tin90::tin90K");
    tin90K<true, 2><<<(unsigned)std::min((p->tiles + R - 1) / R, sms), NTHR, SM, gStream>>>(*p);
  } else if (mode == 2) {
    static LF_TLS bool a = false;
    constexpr int SM = Lay<false, 3>::SMEM;
    lf_tu::setSmemOnce((tin90K<false, 3>), a, (size_t)SM, "tin90::tin90K<false,3>");
    trunkPdlLaunch<0>(tin90K<false, 3>, dim3((unsigned)std::min((p->tiles + R - 1) / R, sms)), dim3(NTHR), (size_t)SM, *p);
  } else if (mode == 3) {
    static LF_TLS bool a = false;
    constexpr int SM = Lay<false, 3>::SMEM;
    lf_tu::setSmemOnce((tin90K<false, 3, EdgeParams>), a, (size_t)SM, "tin90K<edge>");
    trunkPdlLaunch<0>(tin90K<false, 3, EdgeParams>, dim3((unsigned)sms), dim3(NTHR), (size_t)SM, *ep);
  }
}

}  // namespace tin90

// Compile as host C++ so the per-function SIMD targets and runtime checks
// are available. CUDA callers include grad/rf3loss.h with
// -DLF_GRAD_RF3_PLDDT_HOST=1 (declarations only) and link this object.
#ifdef __CUDACC__
#error "Compile rf3loss_host.cpp as C++"
#endif
#ifndef LF_GRAD_RF3_PLDDT_HOST
#define LF_GRAD_RF3_PLDDT_HOST 1
#endif
#if LF_GRAD_RF3_PLDDT_HOST
#define LF_GRAD_RF3_PLDDT_HOST_IMPL 1
#include "rf3loss.h"

namespace rf3 {
namespace detail {

int hwSimdExpModeHost() noexcept {
  return hwSimdExpModeImpl();
}

template <class R>
static inline double crossEntropyFastHostT(const R* lg, int K, int bin, double scale, double* g) {
  switch (K) {
    case 65: return crossEntropyFastImpl<R, 65>(lg, 65, bin, scale, g);
    case 64: return crossEntropyFastImpl<R, 64>(lg, 64, bin, scale, g);
    case 50: return crossEntropyFastImpl<R, 50>(lg, 50, bin, scale, g);
    case 2:  return crossEntropyFastImpl<R, 2>(lg, 2, bin, scale, g);
    default: return crossEntropyFastImpl<R, 0>(lg, K, bin, scale, g);
  }
}

double crossEntropyFastHost(const float* lg, int K, int bin, double scale, double* g) {
  return crossEntropyFastHostT(lg, K, bin, scale, g);
}
double crossEntropyFastHost(const double* lg, int K, int bin, double scale, double* g) {
  return crossEntropyFastHostT(lg, K, bin, scale, g);
}

double distogramLossHost(const of3::Layout& L, const std::vector<double>& xt, const std::vector<double>& gm,
                         const float* logits, int K, double scale, double* g) {
  return distogramLossImpl(L, xt, gm, logits, K, scale, g);
}
double distogramLossHost(const of3::Layout& L, const std::vector<double>& xt, const std::vector<double>& gm,
                         const double* logits, int K, double scale, double* g) {
  return distogramLossImpl(L, xt, gm, logits, K, scale, g);
}

double resolvedLossHost(const of3::Layout& L, const std::vector<double>& gm, const float* logits, double scale, double* g) {
  return resolvedLossImpl(L, gm, logits, scale, g);
}
double resolvedLossHost(const of3::Layout& L, const std::vector<double>& gm, const double* logits, double scale, double* g) {
  return resolvedLossImpl(L, gm, logits, scale, g);
}

double pdeLossHost(const of3::Layout& L, const std::vector<double>& x, const std::vector<double>& xt,
                   const std::vector<double>& gm, const float* logits, int K, double scale, double* g) {
  return pdeLossImpl(L, x, xt, gm, logits, K, scale, g);
}
double pdeLossHost(const of3::Layout& L, const std::vector<double>& x, const std::vector<double>& xt,
                   const std::vector<double>& gm, const double* logits, int K, double scale, double* g) {
  return pdeLossImpl(L, x, xt, gm, logits, K, scale, g);
}

double paeLossHost(const Frames& F, int n, const std::vector<double>& x, const std::vector<double>& xt,
                   const std::vector<double>& gm, const float* logits, int K, double scale, double* g) {
  return paeLossImpl(F, n, x, xt, gm, logits, K, scale, g);
}
double paeLossHost(const Frames& F, int n, const std::vector<double>& x, const std::vector<double>& xt,
                   const std::vector<double>& gm, const double* logits, int K, double scale, double* g) {
  return paeLossImpl(F, n, x, xt, gm, logits, K, scale, g);
}

}  // namespace detail

template double plddtLoss<float>(const of3::Layout&, const std::vector<double>&, const std::vector<double>&,
                                 const std::vector<double>&, const float*, int, double, double*);
template double plddtLoss<double>(const of3::Layout&, const std::vector<double>&, const std::vector<double>&,
                                  const std::vector<double>&, const double*, int, double, double*);
}  // namespace rf3
#endif

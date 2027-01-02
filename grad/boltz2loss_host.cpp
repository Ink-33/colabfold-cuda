// Compile as host C++ so the per-function SIMD targets and runtime checks
// are available. CUDA callers include the same header with declarations only.
#ifdef __CUDACC__
#error "Compile boltz2loss_host.cpp as C++"
#endif
#ifndef LF_GRAD_B2_DIFF_HOST
#define LF_GRAD_B2_DIFF_HOST 1
#endif
#if LF_GRAD_B2_DIFF_HOST
#define LF_GRAD_B2_DIFF_HOST_IMPL 1
#include "boltz2loss.h"

namespace b2 {
namespace detail {

void exp4FastHost(const double x[4], double y[4], bool zivOk) noexcept {
  exp4FastImpl(x, y, zivOk);
}

double crossEntropyFastHost(const float* lg, int K, int bin, double scale, double* g) {
  return crossEntropyFastImpl(lg, K, bin, scale, g);
}
double crossEntropyFastHost(const double* lg, int K, int bin, double scale, double* g) {
  return crossEntropyFastImpl(lg, K, bin, scale, g);
}

double distogramLossHost(const Layout& B, const std::vector<double>& xt, const std::vector<double>& gm,
                         const float* logits, int K, double scale, double* g) {
  return distogramLossImpl(B, xt, gm, logits, K, scale, g);
}
double distogramLossHost(const Layout& B, const std::vector<double>& xt, const std::vector<double>& gm,
                         const double* logits, int K, double scale, double* g) {
  return distogramLossImpl(B, xt, gm, logits, K, scale, g);
}

double plddtLossHost(const Layout& B, const std::vector<double>& x, const std::vector<double>& xt,
                     const std::vector<double>& gm, const float* logits, int K, size_t stride,
                     double scale, double* g) {
  return plddtLossImpl(B, x, xt, gm, logits, K, stride, scale, g);
}
double plddtLossHost(const Layout& B, const std::vector<double>& x, const std::vector<double>& xt,
                     const std::vector<double>& gm, const double* logits, int K, size_t stride,
                     double scale, double* g) {
  return plddtLossImpl(B, x, xt, gm, logits, K, stride, scale, g);
}

double pdeLossHost(const Layout& B, const std::vector<double>& x, const std::vector<double>& xt,
                   const std::vector<double>& gm, const float* logits, int K, double scale, double* g) {
  return pdeLossImpl(B, x, xt, gm, logits, K, scale, g);
}
double pdeLossHost(const Layout& B, const std::vector<double>& x, const std::vector<double>& xt,
                   const std::vector<double>& gm, const double* logits, int K, double scale, double* g) {
  return pdeLossImpl(B, x, xt, gm, logits, K, scale, g);
}

double paeLossHost(const Layout& B, const std::vector<double>& x, const std::vector<double>& xt,
                   const std::vector<double>& gm, const float* logits, int K, double scale, double* g) {
  return paeLossImpl(B, x, xt, gm, logits, K, scale, g);
}
double paeLossHost(const Layout& B, const std::vector<double>& x, const std::vector<double>& xt,
                   const std::vector<double>& gm, const double* logits, int K, double scale, double* g) {
  return paeLossImpl(B, x, xt, gm, logits, K, scale, g);
}

double resolvedLossHost(const Layout& B, const std::vector<double>& gm, const float* logits, size_t stride,
                        double scale, double* g) {
  return resolvedLossImpl(B, gm, logits, stride, scale, g);
}
double resolvedLossHost(const Layout& B, const std::vector<double>& gm, const double* logits, size_t stride,
                        double scale, double* g) {
  return resolvedLossImpl(B, gm, logits, stride, scale, g);
}

double bfactorLossHost(const Layout& B, const std::vector<double>& bf, const float* logits, int K,
                       double scale, double* g) {
  return bfactorLossImpl(B, bf, logits, K, scale, g);
}
double bfactorLossHost(const Layout& B, const std::vector<double>& bf, const double* logits, int K,
                       double scale, double* g) {
  return bfactorLossImpl(B, bf, logits, K, scale, g);
}

}  // namespace detail
}  // namespace b2
#endif

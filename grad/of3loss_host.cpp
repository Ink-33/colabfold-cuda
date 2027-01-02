// Compile as host C++ so the per-function SIMD targets and runtime checks
// are available. CUDA callers include grad/of3loss.h with
// -DLF_GRAD_OF3_LOSS_HOST=1 (declarations only) and link this object.
#if defined(LF_GRAD_OF3_LOSS_HOST) && LF_GRAD_OF3_LOSS_HOST
#ifdef __CUDACC__
#error "Compile of3loss_host.cpp as C++"
#endif
#define LF_GRAD_OF3_LOSS_HOST_IMPL 1
#include "of3loss.h"

namespace of3 {
template double distogramLoss<float>(const Layout&, const std::vector<double>&, const std::vector<double>&,
                                     const float*, int, double, double*);
template double distogramLoss<double>(const Layout&, const std::vector<double>&, const std::vector<double>&,
                                      const double*, int, double, double*);
template double plddtLoss<float>(const Layout&, const std::vector<double>&, const std::vector<double>&,
                                 const std::vector<double>&, const float*, int, double, double*);
template double plddtLoss<double>(const Layout&, const std::vector<double>&, const std::vector<double>&,
                                  const std::vector<double>&, const double*, int, double, double*);
template double pdeLoss<float>(const Layout&, const std::vector<double>&, const std::vector<double>&,
                               const std::vector<double>&, const float*, int, double, double*);
template double pdeLoss<double>(const Layout&, const std::vector<double>&, const std::vector<double>&,
                                const std::vector<double>&, const double*, int, double, double*);
template double paeLoss<float>(const Layout&, const std::vector<double>&, const std::vector<double>&,
                               const std::vector<double>&, const float*, int, double, double*);
template double paeLoss<double>(const Layout&, const std::vector<double>&, const std::vector<double>&,
                                const std::vector<double>&, const double*, int, double, double*);
template double resolvedLoss<float>(const Layout&, const std::vector<double>&, const float*, double, double*);
template double resolvedLoss<double>(const Layout&, const std::vector<double>&, const double*, double, double*);
}  // namespace of3
#endif

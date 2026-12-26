// LIVE HIDDEN UNITS: a wide transition's hidden units that add nothing are not computed.
//
// A transition is x += W2 (silu(W1a LN(x)) * (W1b LN(x))), each hidden unit a column of W1a and of W1b and a row of W2. Weight decay
// has taken many units of the wide models to weights of 1e-10 to 1e-37, all three together: of the trunk's pair transition about
// 40% in Mol-1 (its first blocks 90%), 35% in OpenDDE, 40% in Protenix-2, and nearly every unit of their confidence heads'; none in
// Boltz-2, OpenBind-0, RosettaFold3, Chai-1 or IntelliFold-2.
//
// When the weights reach the device (before any copy is derived from them) the live units' columns and rows are gathered to the
// front of the tensors' own storage and the tensors' lengths in the index are cut to match. Every form of the transition takes its
// hidden width from that length, so all of them, on every card, run the narrower layer; none needs to know.
//
// The width kept is a multiple of LIVE_GRAN, which every wide kernel takes; the places left over hold the units nearest to live, so
// a layer is never narrower than what it needs. A layer with no live unit has its W2 zeroed and is not run (DEAD MODULES, common.cuh).
//
// A unit is dropped while the units dropped together carry no more than eps() of the energy written to ANY one output channel, for
// rows as the LayerNorm leaves them (each channel standard normal, then the layer's scale and offset). The share is taken per output
// channel and not of the whole: in some blocks one unit is a million times the rest, and every other unit is small beside it while
// being all that some channels get. The --f32 arm drops nothing.
//
// Compile-time: build.sh --define=LF_LIVE_UNITS=0 keeps every unit (the control build).
#pragma once
#include "liveplanes.cuh"
#ifndef LF_LIVE_UNITS
#define LF_LIVE_UNITS 1
#endif
namespace live {
constexpr int GRAN = 128;            // (glu90's 128 hidden columns a tile; glutc's I % 128)
// the share of an output channel's energy that may go: 1e-10 (1e-5 of its size, where a bf16 pair rounds at 2e-3), 1e-5 under
// --approx, none in f32
inline double eps(bool f32) { return f32 ? -1. : lfmath::allowApprox() ? 1e-5 : 1e-10; }

// h[i]: unit i's mean square hidden value (over 64 points of a standard normal). In double throughout: weight decay leaves weights
// of 1e-20 and 1e-37, whose squares are zero in float
__global__ void unitEnergyK(const float* __restrict__ W1, const float* __restrict__ gamma, const float* __restrict__ beta, int C, int I,
                            double* __restrict__ h) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= I) return;
  double va = 0, ma = 0, vb = 0, mb = 0;
  for (int c = 0; c < C; ++c) {
    const double a = W1[(size_t)c * 2 * I + i], b = W1[(size_t)c * 2 * I + I + i], g = gamma[c], o = beta[c];
    va += a * g * a * g; ma += a * o; vb += b * g * b * g; mb += b * o;
  }
  const double sd = sqrt(va); double s = 0;
  for (int q = 0; q < 64; ++q) {
    const double x = ma + sd * normcdfinv((q + 0.5) / 64.), y = x / (1. + exp(-x));
    s += y * y;
  }
  h[i] = s / 64. * (vb + mb * mb);
}
// tot[c]: the energy the I units write to output channel c through W2 [I][C]
__global__ void channelEnergyK(const float* __restrict__ W2, const double* __restrict__ h, int C, int I, double* __restrict__ tot) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  double s = 0;
  for (int i = 0; i < I; ++i) { const double o = W2[(size_t)i * C + c]; s += h[i] * o * o; }
  tot[c] = s;
}
// share[i]: the largest share of an output channel's energy unit i carries
__global__ void unitShareK(const float* __restrict__ W2, const double* __restrict__ h, const double* __restrict__ tot, int C, int I,
                           double* __restrict__ share) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= I) return;
  double s = 0;
  for (int c = 0; c < C; ++c) if (tot[c] > 0) { const double o = W2[(size_t)i * C + c]; s = fmax(s, h[i] * o * o / tot[c]); }
  share[i] = h[i] < 1e300 ? s : 1.;      // (what no weight should give: kept)
}
// the most of `share`'s units, largest first in `order`, whose omission together leaves out more than eps: the live ones
inline int liveCount(const double* share, std::vector<int>& order, double eps) {
  std::iota(order.begin(), order.end(), 0);
  std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return share[a] > share[b]; });
  int live = (int)order.size(); double gone = 0;
  while (live > 0 && (gone += share[order[live - 1]]) <= eps) --live;
  return live;
}
// the units `keep` names, gathered: W1's columns [C][2 I] -> [C][2 K], W2's rows [I][C] -> [K][C]
__global__ void gatherUnitsK(const float* __restrict__ W1, const float* __restrict__ W2, const int* __restrict__ keep, int C, int I, int K,
                             float* __restrict__ o1, float* __restrict__ o2) {
  for (size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x; t < (size_t)3 * C * K; t += (size_t)gridDim.x * blockDim.x) {
    if (t < (size_t)2 * C * K) {
      const int c = (int)(t / (2 * K)), j = (int)(t % (2 * K));
      o1[t] = W1[(size_t)c * 2 * I + (j < K ? keep[j] : I + keep[j - K])];
    } else {
      const size_t u = t - (size_t)2 * C * K;
      o2[u] = W2[(size_t)keep[u / C] * C + u % C];
    }
  }
}

// segment `seg`'s wide transitions cut to their live units. Before scanZeroWeights (a layer left with no unit is a dead module) and
// before any copy is derived from the weights.
inline void compactTransitions(int seg, bool f32) {
#if LF_LIVE_UNITS
  struct Layer { std::string pre; int C, I; size_t at; };
  std::vector<Layer> layers; size_t units = 0;
  const std::string suffix = ".transition2";
  for (const auto& [name, e] : M.index) {
    if (e.seg != seg || e.kind != 't' || e.devOffset == Model::DROPPED || name.size() <= suffix.size() ||
        name.compare(name.size() - suffix.size(), suffix.size(), suffix) != 0) continue;
    const std::string pre = name.substr(0, name.size() - suffix.size());
    if (pre.find("ingleTransition") != std::string::npos) continue;      // (a row a token: nothing to save, and kernels of fixed width)
    auto w1 = M.index.find(pre + ".transition1"), g = M.index.find(pre + ".inputLayerNormScale"), b = M.index.find(pre + ".inputLayerNormOffset");
    bool own = true;
    for (auto it : {w1, g, b}) own = own && it != M.index.end() && it->second.seg == seg && it->second.kind == 't' && it->second.devOffset != Model::DROPPED;
    if (!own) continue;
    const size_t C = g->second.length, l1 = w1->second.length;
    if (C < 192 || b->second.length != C || l1 % (2 * C) || e.length != l1 / 2) continue;
    const int I = (int)(l1 / (2 * C));
    if (I <= GRAN || I % GRAN) continue;
    layers.push_back({pre, (int)C, I, units}); units += I;
  }
  const double tol = eps(f32);
  if (layers.empty() || tol < 0) return;
  double *h = nullptr, *tot = nullptr, *dScore = nullptr;
  CK(keptMalloc(&h, units * 8)); CK(keptMalloc(&dScore, units * 8)); CK(keptMalloc(&tot, 512 * 8));
  std::vector<double> score(units);
  for (const Layer& l : layers) {
    const float *W1 = M.dev(l.pre + ".transition1"), *W2 = M.dev(l.pre + ".transition2");
    unitEnergyK<<<(unsigned)((l.I + 127) / 128), 128, 0, STREAM>>>(W1, M.dev(l.pre + ".inputLayerNormScale"),
                                                                  M.dev(l.pre + ".inputLayerNormOffset"), l.C, l.I, h + l.at);
    channelEnergyK<<<(unsigned)((l.C + 63) / 64), 64, 0, STREAM>>>(W2, h + l.at, l.C, l.I, tot);
    unitShareK<<<(unsigned)((l.I + 127) / 128), 128, 0, STREAM>>>(W2, h + l.at, tot, l.C, l.I, dScore + l.at);
  }
  CK(cudaMemcpyAsync(score.data(), dScore, units * 8, cudaMemcpyDeviceToHost, STREAM)); CK(cudaStreamSynchronize(STREAM));
  static LF_TLS std::vector<std::vector<int>> keeps;      // (host sides of the copies below, alive until the drain)
  std::vector<int*> devKeep; std::vector<float*> tmp; keeps.clear(); keeps.reserve(layers.size());
  for (const Layer& l : layers) {
    std::vector<int> order(l.I);
    const int live = liveCount(score.data() + l.at, order, tol);
#ifdef LF_LIVE_UNITS_LOG
    fprintf(stderr, "live units: %s %d of %d\n", l.pre.c_str(), live, l.I);
#endif
    const std::string n1 = l.pre + ".transition1", n2 = l.pre + suffix;
    float *W1 = const_cast<float*>(M.dev(n1)), *W2 = const_cast<float*>(M.dev(n2));
    if (!live) CK(cudaMemsetAsync(W2, 0, (size_t)l.I * l.C * 4, STREAM));
    int K = std::max(GRAN, (live + GRAN - 1) / GRAN * GRAN);
    // (Hopper's one-kernel transition at 256 channels is built for 1,024 and 512 units, and 1,024 there beats two passes at 640 or more)
    if (l.C == 256 && hopperKernels()) K = K <= 512 ? std::min(512, l.I) : l.I;
    if (K >= l.I) continue;
    order.resize(K); std::sort(order.begin(), order.end());
    keeps.push_back(std::move(order));
    int* dk = nullptr; float* t = nullptr; const size_t n = (size_t)3 * l.C * K;
    CK(keptMalloc(&dk, K * sizeof(int))); CK(keptMalloc(&t, n * 4)); devKeep.push_back(dk); tmp.push_back(t);
    CK(cudaMemcpyAsync(dk, keeps.back().data(), K * sizeof(int), cudaMemcpyHostToDevice, STREAM));
    gatherUnitsK<<<(unsigned)std::min<size_t>((n + 255) / 256, 4096), 256, 0, STREAM>>>(W1, W2, dk, l.C, l.I, K, t, t + (size_t)2 * l.C * K);
    CK(cudaMemcpyAsync(W1, t, (size_t)2 * l.C * K * 4, cudaMemcpyDeviceToDevice, STREAM));
    CK(cudaMemcpyAsync(W2, t + (size_t)2 * l.C * K, (size_t)l.C * K * 4, cudaMemcpyDeviceToDevice, STREAM));
    M.index.at(n1).length = (size_t)2 * l.C * K; M.index.at(n2).length = (size_t)l.C * K;
  }
  CK(cudaStreamSynchronize(STREAM));
  for (int* p : devKeep) CK(cudaFree(p));
  for (float* p : tmp) CK(cudaFree(p));
  CK(cudaFree(h)); CK(cudaFree(dScore)); CK(cudaFree(tot));
#else
  (void)seg;
#endif
}

// LIVE PLANES: the same for a wide triangle multiplication's hidden channels.
//
//   P_k(i, j) = sum_l a_k(i, l) b_k(j, l), pair += (LN(P) Wout) * sigmoid(g)
//
// In Mol-1 four planes in five of its 40 blocks have next to no weight, and 97% in its 12 blocks at 448 channels; in OpenDDE 29%, in
// Protenix-2 42%. Such a plane is zero, and still passes the centre norm, as -mean / sd * scale_k + offset_k, so it adds to the
// output (u_k = Wout's row k):
//   sum over the dead k of (-mean / sd) scale_k u_k + offset_k u_k = (-mean / sd) U + V, with U, V two vectors of the layer's own.
// The planes are put in the order live, then stand-ins, then nothing: a stand-in is a plane of zeros whose scale, offset and output
// row carry U (scale 1, offset 0) or V (scale 0, offset 1), and the rest have zero weights. The layer is the same function of the
// pair, and only its first planes(pre) planes need contracting. The norm's mean and variance are over all C planes, as before.
//
// Planes are dropped as units are, by eps(): of the product's variance and of the energy written to any one output channel.
// (PLANES and planes(pre, C): liveplanes.cuh)
// p[k]: plane k's size (the product of its operands' mean squares; a's column is the projection's 2 k, b's 2 k + 1); e[k] the same
// through the centre scale
__global__ void planeEnergyK(const float* __restrict__ Wp, const float* __restrict__ gamma, const float* __restrict__ beta,
                             const float* __restrict__ center, int C, double* __restrict__ p, double* __restrict__ e) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= C) return;
  double na = 0, nb = 0, ma = 0, mb = 0;
  for (int c = 0; c < C; ++c) {
    const double a = Wp[(size_t)c * 2 * C + 2 * k], b = Wp[(size_t)c * 2 * C + 2 * k + 1], g = gamma[c], o = beta[c];
    na += a * g * a * g; nb += b * g * b * g; ma += a * o; mb += b * o;
  }
  p[k] = (na + ma * ma) * (nb + mb * mb); e[k] = p[k] * center[k] * center[k];
}
// the projection's (or its gate's) columns [C][2 C] in the new order; a stand-in's and an unused plane's zero
__global__ void orderColumnsK(const float* __restrict__ W, const int* __restrict__ from, int C, float* __restrict__ out) {
  for (size_t t = (size_t)blockIdx.x * blockDim.x + threadIdx.x; t < (size_t)2 * C * C; t += (size_t)gridDim.x * blockDim.x) {
    const int j = (int)(t % (2 * C)), s = from[j >> 1];
    out[t] = s < 0 ? 0.f : W[t - j + 2 * s + (j & 1)];
  }
}
// the centre norm's scale and offset and the output projection's rows [C][C] in the new order, the stand-ins made: `live` planes,
// then nU planes sharing U, then nV sharing V
__global__ void orderRowsK(const float* __restrict__ gamma, const float* __restrict__ beta, const float* __restrict__ Wo,
                           const int* __restrict__ from, const int* __restrict__ gone, int nGone, int live, int nU, int nV, int C,
                           float* __restrict__ oGamma, float* __restrict__ oBeta, float* __restrict__ oW) {
  for (int t = blockIdx.x * blockDim.x + threadIdx.x; t < C * C; t += gridDim.x * blockDim.x) {
    const int k = t / C, c = t % C;
    float w = 0.f, g = 0.f, b = 0.f;
    if (k < live) { w = Wo[(size_t)from[k] * C + c]; g = gamma[from[k]]; b = beta[from[k]]; }
    else if (k < live + nU + nV) {
      const bool u = k < live + nU; float s = 0.f;
      for (int q = 0; q < nGone; ++q) s += (u ? gamma[gone[q]] : beta[gone[q]]) * Wo[(size_t)gone[q] * C + c];
      w = s / (float)(u ? nU : nV); g = u ? 1.f : 0.f; b = u ? 0.f : 1.f;
    }
    oW[t] = w;
    if (c == 0) { oGamma[k] = g; oBeta[k] = b; }
  }
}

// size[c]: the RMS of a triangle multiplication's update in output channel c, before its gate (at most 1): the planes' energies
// `e` as the centre norm leaves them (it makes the C planes of a pair share C), and the constant its offset puts in the channel
__global__ void updateSizeK(const float* __restrict__ Wo, const double* __restrict__ e, const double* __restrict__ p, const float* __restrict__ beta,
                            int C, double* __restrict__ size) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C) return;
  double s = 0, m = 0, sum = 0;
  for (int k = 0; k < C; ++k) { const double o = Wo[(size_t)k * C + c]; s += e[k] * o * o; m += (double)beta[k] * o; sum += p[k]; }
  size[c] = sqrt((sum > 0 ? s * C / sum : 0.) + m * m);
}
// SPENT TRIANGLES: weight decay has taken whole updates too. Of 104 triangle multiplications a pass of Mol-1 ten write no channel an
// update over 1e-3, and of Protenix-2's 96 eight, one of OpenDDE's (the others' largest channel 0.1 to 16) - under what a 16-bit
// pair holds of a value of one. Their output projection is zeroed, which makes them dead modules (common.cuh). Small, not
// zero: it moves the last bits of a fold, so under --approx alone.
#ifndef LF_SPENT_RMS
#define LF_SPENT_RMS 1e-3
#endif

inline void orderPlanes(int seg, bool f32) {
#if LF_LIVE_UNITS
  PLANES.clear();
  struct Layer { std::string pre; int C; size_t at; };
  std::vector<Layer> layers; size_t units = 0;
  const std::string suffix = ".centerNormScale";
  auto entry = [&](const std::string& k) -> const Entry* {
    auto it = M.index.find(k);
    return it != M.index.end() && it->second.seg == seg && it->second.kind == 't' && it->second.devOffset != Model::DROPPED ? &it->second : nullptr;
  };
  for (const auto& [name, e0] : M.index) {
    if (name.size() <= suffix.size() || name.compare(name.size() - suffix.size(), suffix.size(), suffix) != 0 || !entry(name)) continue;
    const std::string pre = name.substr(0, name.size() - suffix.size());
    const size_t C = e0.length;
    if (C < 256 || C > 512 || C % 64) continue;
    bool ok = true;
    const std::pair<const char*, size_t> parts[] = {{".centerNormOffset", C}, {".projection", 2 * C * C}, {".gate", 2 * C * C},
                                                    {".leftNormInputScale", C}, {".leftNormInputOffset", C}, {".outputProjection", C * C}};
    for (const auto& [part, len] : parts) { const Entry* e = entry(pre + part); ok = ok && e && e->length == len; }
    if (!ok) continue;
    layers.push_back({pre, (int)C, units}); units += C;
  }
  const double tol = eps(f32);
  if (layers.empty() || tol < 0) return;
  double *p = nullptr, *e = nullptr, *tot = nullptr, *share = nullptr, *size = nullptr;
  CK(keptMalloc(&size, units * 8));
  CK(keptMalloc(&p, units * 8)); CK(keptMalloc(&e, units * 8)); CK(keptMalloc(&share, units * 8)); CK(keptMalloc(&tot, 512 * 8));
  for (const Layer& l : layers) {
    const float* Wo = M.dev(l.pre + ".outputProjection");
    planeEnergyK<<<(unsigned)((l.C + 63) / 64), 64, 0, STREAM>>>(M.dev(l.pre + ".projection"), M.dev(l.pre + ".leftNormInputScale"),
        M.dev(l.pre + ".leftNormInputOffset"), M.dev(l.pre + ".centerNormScale"), l.C, p + l.at, e + l.at);
    channelEnergyK<<<(unsigned)((l.C + 63) / 64), 64, 0, STREAM>>>(Wo, e + l.at, l.C, l.C, tot);
    unitShareK<<<(unsigned)((l.C + 63) / 64), 64, 0, STREAM>>>(Wo, e + l.at, tot, l.C, l.C, share + l.at);
    updateSizeK<<<(unsigned)((l.C + 63) / 64), 64, 0, STREAM>>>(Wo, e + l.at, p + l.at, M.dev(l.pre + ".centerNormOffset"), l.C, size + l.at);
  }
  std::vector<double> hp(units), hs(units), hz(units);
  CK(cudaMemcpyAsync(hz.data(), size, units * 8, cudaMemcpyDeviceToHost, STREAM));
  CK(cudaMemcpyAsync(hp.data(), p, units * 8, cudaMemcpyDeviceToHost, STREAM));
  CK(cudaMemcpyAsync(hs.data(), share, units * 8, cudaMemcpyDeviceToHost, STREAM)); CK(cudaStreamSynchronize(STREAM));
  std::vector<std::vector<int>> held; held.reserve(layers.size());
  std::vector<void*> tmp;
  for (const Layer& l : layers) {
    const int C = l.C;
    const double top = *std::max_element(hz.begin() + l.at, hz.begin() + l.at + C);
#ifdef LF_LIVE_UNITS_LOG
    fprintf(stderr, "update size: %s %.3g\n", l.pre.c_str(), top);
#endif
    if (lfmath::allowApprox() && top < LF_SPENT_RMS) {
      CK(cudaMemsetAsync(const_cast<float*>(M.dev(l.pre + ".outputProjection")), 0, (size_t)C * C * 4, STREAM));
      continue;
    }
    double sum = 0; for (int k = 0; k < C; ++k) sum += hp[l.at + k];
    std::vector<double> s(C); std::vector<int> order(C);
    for (int k = 0; k < C; ++k) s[k] = std::max(hs[l.at + k], sum > 0 ? hp[l.at + k] / sum : 0.);
    const int live = liveCount(s.data(), order, tol);
    const int K = (live + 2 + 63) / 64 * 64;      // (the live planes and two stand-ins)
#ifdef LF_LIVE_UNITS_LOG
    fprintf(stderr, "live planes: %s %d of %d, %d contracted\n", l.pre.c_str(), live, C, std::min(K, C));
#endif
    if (K >= C) continue;
    // the host's tables in one buffer: from [C] (a new plane's old one, or -1), then the planes that are gone
    const int nGone = C - live, spare = K - live, nU = spare / 2, nV = spare - nU;
    std::vector<int> t(order.begin(), order.begin() + live);
    std::sort(t.begin(), t.end()); t.resize(C, -1);
    t.insert(t.end(), order.begin() + live, order.end()); std::sort(t.begin() + C, t.end());
    held.push_back(std::move(t));
    int* dt = nullptr; float* w = nullptr;
    CK(keptMalloc(&dt, (size_t)2 * C * 4)); CK(keptMalloc(&w, (size_t)2 * C * C * 4)); tmp.push_back(dt); tmp.push_back(w);
    CK(cudaMemcpyAsync(dt, held.back().data(), held.back().size() * 4, cudaMemcpyHostToDevice, STREAM));
    for (const char* part : {".projection", ".gate"}) {
      float* W0 = const_cast<float*>(M.dev(l.pre + part));
      orderColumnsK<<<1024, 256, 0, STREAM>>>(W0, dt, C, w);
      CK(cudaMemcpyAsync(W0, w, (size_t)2 * C * C * 4, cudaMemcpyDeviceToDevice, STREAM));
    }
    float *g0 = const_cast<float*>(M.dev(l.pre + ".centerNormScale")), *b0 = const_cast<float*>(M.dev(l.pre + ".centerNormOffset")),
          *o0 = const_cast<float*>(M.dev(l.pre + ".outputProjection"));
    orderRowsK<<<1024, 256, 0, STREAM>>>(g0, b0, o0, dt, dt + C, nGone, live, nU, nV, C, w, w + C, w + 2 * C);
    CK(cudaMemcpyAsync(g0, w, C * 4, cudaMemcpyDeviceToDevice, STREAM)); CK(cudaMemcpyAsync(b0, w + C, C * 4, cudaMemcpyDeviceToDevice, STREAM));
    CK(cudaMemcpyAsync(o0, w + 2 * C, (size_t)C * C * 4, cudaMemcpyDeviceToDevice, STREAM));
    PLANES[l.pre] = K;
  }
  CK(cudaStreamSynchronize(STREAM));
  for (void* q : tmp) CK(cudaFree(q));
  CK(cudaFree(p)); CK(cudaFree(e)); CK(cudaFree(share)); CK(cudaFree(tot)); CK(cudaFree(size));
#else
  (void)seg;
#endif
}
}  // namespace live

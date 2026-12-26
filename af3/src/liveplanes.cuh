// The planes of a triangle multiplication that are contracted (liveunits.cuh orders them), by the triangle's name. All C of them where
// nothing was ordered: every model but AF3's wide ones, and the ports that take these kernels without liveunits.cuh (AF2, RFD4P).
#pragma once
#include <map>
#include <string>
#ifndef LF_TLS
#define LF_TLS
#endif
namespace live {
inline LF_TLS std::map<std::string, int> PLANES;      // a triangle's name -> the planes to contract, a multiple of 64
inline int planes(const std::string& pre, int C) {
  auto it = PLANES.find(pre);
  return it == PLANES.end() ? C : it->second;
}
}  // namespace live

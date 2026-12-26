#pragma once
#include <utility>

template <class F>
struct ScopeGuard {
  F fn;
  ~ScopeGuard() { fn(); }
};

template <class F>
inline ScopeGuard<F> onExit(F&& fn) {
  return {std::forward<F>(fn)};
}

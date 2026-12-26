// g++ -std=c++17 -O2 -fsanitize=address,undefined -Ibioemu2/src tests/bioemu2_scope_guard_test.cpp -o /tmp/bioemu2_scope_guard_test && /tmp/bioemu2_scope_guard_test
// Regression test for bioemu2/src/scope_guard.h RAII cleanup on normal return and exception unwinding.
#include <cassert>
#include <cstdio>
#include <exception>
#include <stdexcept>
#include "scope_guard.h"

int main() {
  // 1. Normal exit runs guard in LIFO order and frees allocations cleanly (checked by ASan/LSan).
  int order = 0;
  int firstClosed = 0, secondClosed = 0;
  {
    int* a = new int[16];
    auto g1 = onExit([&] {
      delete[] a;
      a = nullptr;
      firstClosed = ++order;
    });
    int* b = new int[16];
    auto g2 = onExit([&] {
      delete[] b;
      b = nullptr;
      secondClosed = ++order;
    });
    assert(a != nullptr && b != nullptr);
  }
  assert(secondClosed == 1 && firstClosed == 2);

  // 2. Exception unwinding runs guards and std::uncaught_exceptions() detects unwinding
  // so cleanup can suppress secondary errors without calling std::terminate().
  bool caught = false;
  bool freedOnThrow = false;
  bool sawUnwinding = false;
  int steerTimes = 42;
  try {
    int* buf = new int[32];
    auto freeBuf = onExit([&] {
      sawUnwinding = std::uncaught_exceptions() > 0;
      delete[] buf;
      buf = nullptr;
      freedOnThrow = true;
    });
    auto resetTimer = onExit([&] { steerTimes = 0; });
    (void)freeBuf;
    (void)resetTimer;
    throw std::runtime_error("simulated steered sampler failure");
  } catch (const std::runtime_error&) {
    caught = true;
  }
  assert(caught);
  assert(freedOnThrow);
  assert(sawUnwinding);
  assert(steerTimes == 0);

  std::printf("bioemu2_scope_guard_test: ok\n");
  return 0;
}

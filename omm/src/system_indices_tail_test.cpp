// Offline regression for atom-index bounds and 1-7 byte truncated-tail detection in omm::HostSystem::load.
// g++ -std=c++17 -O1 -fsanitize=address,undefined omm/src/system_indices_tail_test.cpp -o /tmp/system_indices_tail_test && /tmp/system_indices_tail_test
#include "system.h"
#include <cassert>
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

struct Buf {
  std::vector<uint8_t> bytes;
  template <class T> void put(T v) {
    const auto* p = reinterpret_cast<const uint8_t*>(&v);
    bytes.insert(bytes.end(), p, p + sizeof(T));
  }
  void putZeros(size_t n) { bytes.insert(bytes.end(), n, 0); }
  void writeTo(const std::string& path) const {
    FILE* f = fopen(path.c_str(), "wb");
    assert(f != nullptr);
    assert(fwrite(bytes.data(), 1, bytes.size(), f) == bytes.size());
    fclose(f);
  }
};

static Buf baseSystem(int32_t n, int32_t nexc, const std::vector<int32_t>& ei, const std::vector<int32_t>& ej) {
  Buf b;
  b.put<int32_t>(0x4f4d4d31);
  b.put<int32_t>(n);
  b.put<int32_t>(nexc);
  b.putZeros(5 * 8);                          // box[3], cutoff, tol
  b.putZeros((size_t)n * 6 * 8);              // pos(3n), q, sig, eps
  for (int32_t v : ei) b.put<int32_t>(v);
  for (int32_t v : ej) b.put<int32_t>(v);
  b.putZeros((size_t)nexc * 3 * 8);           // eqq, esig, eeps
  b.putZeros((size_t)n * 3 * 8 + 8);          // ref_force, ref_energy
  return b;
}

static bool throwsContaining(const std::string& path, const std::string& sub) {
  try {
    (void)omm::HostSystem::load(path);
  } catch (const std::runtime_error& e) {
    return std::string(e.what()).find(sub) != std::string::npos;
  }
  return false;
}

int main() {
  const std::string p = "/tmp/omm_sys_indices_tail.bin";

  // 1. Out-of-range exception atom indices must be rejected.
  {
    Buf b = baseSystem(2, 1, {-1}, {0});
    b.writeTo(p);
    assert(throwsContaining(p, "atom index out of range"));
  }
  {
    Buf b = baseSystem(2, 1, {0}, {500});
    b.writeTo(p);
    assert(throwsContaining(p, "atom index out of range"));
  }

  // 2. Truncated 4-byte tail on mass section (n == 1) must throw "short read", not silently return full == false.
  {
    Buf b = baseSystem(1, 0, {}, {});
    b.putZeros(4);
    b.writeTo(p);
    assert(throwsContaining(p, "short read"));
  }

  // 3. Out-of-range bond index in full section must be rejected.
  {
    Buf b = baseSystem(2, 0, {}, {});
    b.putZeros(2 * 8);          // mass
    b.put<int32_t>(1);          // 1 bond
    b.put<int32_t>(0); b.put<int32_t>(2); // bj == n (OOB)
    b.putZeros(2 * 8);
    b.writeTo(p);
    assert(throwsContaining(p, "atom index out of range"));
  }

  // 4. Truncated 4-byte tail on optional disp field must throw "short read" instead of silently setting disp = 0.
  {
    Buf b = baseSystem(1, 0, {}, {});
    b.putZeros(1 * 8);          // mass
    b.put<int32_t>(0);          // bonds
    b.put<int32_t>(0);          // angles
    b.put<int32_t>(0);          // torsions
    b.put<int32_t>(0);          // constraints
    b.putZeros(3 * 8 + 8);      // all_force, all_energy
    b.putZeros(4);              // truncated disp
    b.writeTo(p);
    assert(throwsContaining(p, "short read"));
  }

  // 5. Clean older full export (0 trailing bytes after all_energy) must still load cleanly with disp == 0.
  {
    Buf b = baseSystem(1, 0, {}, {});
    b.putZeros(1 * 8);
    b.put<int32_t>(0); b.put<int32_t>(0); b.put<int32_t>(0); b.put<int32_t>(0);
    b.putZeros(3 * 8 + 8);
    b.writeTo(p);
    auto s = omm::HostSystem::load(p);
    assert(s.full && s.disp == 0.0);
  }

  std::remove(p.c_str());
  std::cout << "omm HostSystem load indices and tail tests passed\n";
  return 0;
}

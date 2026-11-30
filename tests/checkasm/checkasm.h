// checkasm: each SIMD kernel against a plain reference written here, on random and edge inputs, bit-exact
// (design docs/superpowers/specs/2026-11-26-checkasm-determinism-design.md section 4). The interface follows
// dav1d's tests/checkasm (--test, --function, --list, --seed, --bench, exit codes); no dav1d code is taken.
#pragma once

#include <cstdint>
#include <cstdio>
#include <functional>
#include <string>
#include <type_traits>
#include <vector>

namespace checkasm {

// splitmix64: the same stream for the same seed on every machine.
struct Rng {
  uint64_t s = 0;
  uint64_t next() {
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
  }
  int range(int lo, int hi) { return lo + static_cast<int>(next() % static_cast<uint64_t>(hi - lo + 1)); }  // [lo, hi]
  double unit() { return static_cast<double>(next() >> 11) * (1.0 / 9007199254740992.0); }      // [0, 1)
};

class Ctx {
 public:
  Ctx(uint64_t seed, const std::string& test, const std::string& func, int iters, bool verbose, bool bench, bool list,
      FILE* csv)
      : seed_(seed), test_(test), func_(func), iters_(iters), verbose_(verbose), bench_(bench), list_(list), csv_(csv) {}

  // Starts the group `test` (the --test filter); false: skip it.
  bool group(const char* test);
  // Starts function `name` of the group (the --function filter, * allowed); reseeds the generator with
  // seed ^ hash(name), so a filtered run sees the same inputs. With --list it prints the name and returns false.
  bool func(const char* name, const char* isa = "avx2");
  // Iterations of the current function: base times --iters.
  int iters(int base) const { return base * iters_; }
  Rng rng;

  // A mismatch: counted, and the function's first one printed as the failure line with how to repeat it.
  void fail(const char* kase, int iter, int x, int y, const std::string& ref, const std::string& got);
  template <class T>
  bool check_eq(const T& ref, const T& got, const char* kase, int iter, int x = -1, int y = -1) {
    if (ref == got) return true;
    fail(kase, iter, x, y, str(ref), str(got));
    return false;
  }
  // Two arrays, the first index that differs as (x, y) on width w.
  template <class T>
  bool check_arr(const T* ref, const T* got, int n, int w, const char* kase, int iter) {
    for (int i = 0; i < n; i++)
      if (!(ref[i] == got[i])) {
        fail(kase, iter, i % w, i / w, str(ref[i]), str(got[i]));
        return false;
      }
    return true;
  }
  // Doubles bit for bit (0 ULP; NaN never matches).
  bool check_bits(double ref, double got, const char* kase, int iter, int x = -1, int y = -1);

  // --bench: cycles a call of ref and of the kernel (informational, never a failure).
  void bench(const std::function<void()>& ref, const std::function<void()>& simd);

  int fails() const { return fails_; }
  int functions() const { return functions_; }
  uint64_t seed() const { return seed_; }

 private:
  template <class T>
  static std::string str(const T& v) {
    if constexpr (std::is_arithmetic_v<T>) return std::to_string(v);
    else return "?";
  }
  uint64_t seed_;
  std::string test_, func_;
  int iters_;
  bool verbose_, bench_, list_;
  FILE* csv_;
  std::string cur_group_, cur_func_, cur_isa_;
  bool cur_failed_ = false;
  int fails_ = 0, functions_ = 0;
};

// The groups (p1.cpp): each runs its functions' cases on a Ctx.
struct Group {
  const char* name;
  void (*run)(Ctx&);
};
extern const std::vector<Group> kGroups;

}  // namespace checkasm

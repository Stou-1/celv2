// checkasm's driver: options, seeds, the crash guard and the bench. Usage:
//   checkasm [--test=<group>] [--function=<pattern, * allowed>] [--list] [--seed=N|date] [--seeds=N,date,...]
//            [--iters=N (times each function's default count)] [--isa=avx2|avx512|all] [--bench [--affinity=N]
//            [--csv=<file>]] [-v]
// Exit 0: every case matched; 1: a mismatch or a crash (the failure lines say where and how to repeat it);
// 2: could not run (an unknown option, no AVX2).
#include "checkasm/checkasm.h"

#include <intrin.h>
#include <windows.h>

#include <algorithm>
#include <chrono>
#include <cstring>
#include <ctime>

namespace checkasm {

namespace {

uint64_t fnv1a(const std::string& s) {
  uint64_t h = 1469598103934665603ull;
  for (const unsigned char c : s) h = (h ^ c) * 1099511628211ull;
  return h;
}

bool matches(const char* pat, const char* s) {  // * any run of characters
  if (!*pat) return !*s;
  if (*pat == '*') return matches(pat + 1, s) || (*s && matches(pat, s + 1));
  return *s == *pat && matches(pat + 1, s + 1);
}

bool has_avx2() {
  int r[4];
  __cpuid(r, 0);
  if (r[0] < 7) return false;
  __cpuid(r, 1);
  if (!(r[2] & (1 << 27)) || (_xgetbv(0) & 6) != 6) return false;  // OSXSAVE, the OS saves ymm
  __cpuidex(r, 7, 0);
  return (r[1] & (1 << 5)) != 0;
}

}  // namespace

bool Ctx::group(const char* test) {
  cur_group_ = test;
  return test_.empty() || test_ == test;
}

bool Ctx::func(const char* name, const char* isa) {
  cur_func_ = name, cur_isa_ = isa, cur_failed_ = false;
  if (!func_.empty() && !matches(func_.c_str(), name)) return false;
  if (list_) {
    std::printf("%s %s_%s\n", cur_group_.c_str(), name, isa);
    return false;
  }
  rng.s = seed_ ^ fnv1a(name);
  functions_++;
  if (verbose_) std::printf("  %s_%s\n", name, isa);
  return true;
}

void Ctx::fail(const char* kase, int iter, int x, int y, const std::string& ref, const std::string& got) {
  fails_++;
  if (cur_failed_ && !verbose_) return;
  cur_failed_ = true;
  std::printf("CHECKASM FAIL func=%s isa=%s seed=%llu case=%s iter=%d at=(x=%d,y=%d) ref=%s new=%s\n", cur_func_.c_str(),
              cur_isa_.c_str(), static_cast<unsigned long long>(seed_), kase, iter, x, y, ref.c_str(), got.c_str());
  std::printf("  repeat: checkasm --function=%s --seed=%llu -v\n", cur_func_.c_str(), static_cast<unsigned long long>(seed_));
  std::fflush(stdout);
}

bool Ctx::check_bits(double ref, double got, const char* kase, int iter, int x, int y) {
  uint64_t a, b;
  std::memcpy(&a, &ref, 8), std::memcpy(&b, &got, 8);
  if (a == b && ref == ref) return true;
  char r[64], g[64];
  std::snprintf(r, sizeof r, "%.17g(0x%016llx)", ref, static_cast<unsigned long long>(a));
  std::snprintf(g, sizeof g, "%.17g(0x%016llx)", got, static_cast<unsigned long long>(b));
  fail(kase, iter, x, y, r, g);
  return false;
}

void Ctx::bench(const std::function<void()>& ref, const std::function<void()>& simd) {
  if (!bench_) return;
  // dav1d's way: 4096 timings of 4 calls, those over 4x the mean dropped, less the empty timing's median.
  auto time4 = [](const std::function<void()>& f) {
    std::vector<uint64_t> t(4096);
    for (auto& v : t) {
      _mm_lfence();
      const uint64_t a = __rdtsc();
      f(), f(), f(), f();
      _mm_lfence();
      v = __rdtsc() - a;
    }
    double mean = 0;
    for (const uint64_t v : t) mean += static_cast<double>(v);
    mean /= static_cast<double>(t.size());
    double sum = 0;
    int n = 0;
    for (const uint64_t v : t)
      if (static_cast<double>(v) <= 4 * mean) sum += static_cast<double>(v), n++;
    return sum / n / 4;
  };
  std::vector<uint64_t> empty(4096);
  for (auto& v : empty) {
    _mm_lfence();
    const uint64_t a = __rdtsc();
    _mm_lfence();
    v = __rdtsc() - a;
  }
  std::nth_element(empty.begin(), empty.begin() + 2048, empty.end());
  const double e = static_cast<double>(empty[2048]) / 4;
  const double r = std::max(1.0, time4(ref) - e), s = std::max(1.0, time4(simd) - e);
  std::printf("  %s_%s: %.1f cycles a call (%.2fx the reference's %.1f)\n", cur_func_.c_str(), cur_isa_.c_str(), s, r / s, r);
  if (csv_) std::fprintf(csv_, "%s,%s,%.1f,%.1f,%.3f\n", cur_func_.c_str(), cur_isa_.c_str(), s, r, r / s);
}

}  // namespace checkasm

namespace {

using checkasm::Ctx;

// A crash in a kernel (access violation, illegal instruction) becomes a failure line; the other groups still run.
// No C++ objects here: __try cannot share a function with unwinding.
int guarded(void (*run)(Ctx&), Ctx& c, unsigned* code) {
  __try {
    run(c);
    return 0;
  } __except (*code = GetExceptionCode(), EXCEPTION_EXECUTE_HANDLER) {
    return 1;
  }
}

uint64_t date_seed() {
  const std::time_t t = std::time(nullptr);
  std::tm tm{};
  localtime_s(&tm, &t);
  return static_cast<uint64_t>((tm.tm_year + 1900) * 10000 + (tm.tm_mon + 1) * 100 + tm.tm_mday);
}

}  // namespace

int main(int argc, char** argv) {
  std::string test, func, isa = "all", csv_path;
  std::vector<uint64_t> seeds;
  int iters = 1, affinity = 2;
  bool list = false, verbose = false, bench = false;
  auto seed_of = [](const std::string& v) {
    if (v == "date") return date_seed();
    char* end = nullptr;
    const uint64_t s = std::strtoull(v.c_str(), &end, 10);
    if (v.empty() || *end) throw 0;
    return s;
  };
  try {
    for (int i = 1; i < argc; i++) {
      const std::string a = argv[i];
      auto val = [&](const char* k) { return a.rfind(k, 0) == 0 ? a.substr(std::strlen(k)) : std::string("\x01"); };
      if (a == "--list") list = true;
      else if (a == "-v") verbose = true;
      else if (a == "--bench") bench = true;
      else if (val("--test=") != "\x01") test = val("--test=");
      else if (val("--function=") != "\x01") func = val("--function=");
      else if (val("--seed=") != "\x01") seeds.push_back(seed_of(val("--seed=")));
      else if (val("--seeds=") != "\x01") {
        std::string s = val("--seeds=") + ",";
        for (size_t p; (p = s.find(',')) != std::string::npos; s.erase(0, p + 1)) seeds.push_back(seed_of(s.substr(0, p)));
      } else if (val("--iters=") != "\x01") {
        iters = std::stoi(val("--iters="));
        if (iters < 1) throw 0;
      } else if (val("--isa=") != "\x01") {
        isa = val("--isa=");
        if (isa != "avx2" && isa != "avx512" && isa != "all") throw 0;
      } else if (val("--affinity=") != "\x01") affinity = std::stoi(val("--affinity="));
      else if (val("--csv=") != "\x01") csv_path = val("--csv=");
      else throw 0;
    }
  } catch (...) {
    std::fprintf(stderr, "checkasm: bad option (see the head of tests/checkasm/checkasm.cpp)\n");
    return 2;
  }
  if (!checkasm::has_avx2()) {
    std::fprintf(stderr, "checkasm: this CPU or OS has no AVX2, which celv2enc needs\n");
    return 2;
  }
  if (seeds.empty())
    seeds.push_back(static_cast<uint64_t>(std::chrono::high_resolution_clock::now().time_since_epoch().count()) & 0xFFFFFFFF);
  if (bench) SetThreadAffinityMask(GetCurrentThread(), DWORD_PTR{1} << affinity);
  FILE* csv = nullptr;
  if (bench && !csv_path.empty() && fopen_s(&csv, csv_path.c_str(), "w") == 0) std::fprintf(csv, "function,isa,cycles,ref_cycles,ratio\n");
  // P1's kernels have AVX2 forms only (appendix A: AVX-512 is chosen at run time for fwd_dct and fs_cells_row alone, P3).
  const bool run_avx2 = isa != "avx512";
  if (!run_avx2) {
    std::printf("checkasm: no AVX-512 kernels among those checked yet (P1 is AVX2 only): SKIP\n");
    return 0;
  }
  int fails = 0, functions = 0;
  for (const uint64_t seed : seeds) {
    if (!list) std::printf("checkasm: seed %llu\n", static_cast<unsigned long long>(seed));
    for (const auto& g : checkasm::kGroups) {
      Ctx c(seed, test, func, iters, verbose, bench, list, csv);
      if (!run_avx2 || !c.group(g.name)) continue;
      unsigned code = 0;
      if (guarded(g.run, c, &code)) {
        std::printf("CHECKASM FAIL group=%s seed=%llu case=crash code=0x%08X\n  repeat: checkasm --test=%s --seed=%llu -v\n", g.name,
                    static_cast<unsigned long long>(seed), code, g.name, static_cast<unsigned long long>(seed));
        fails++;
      }
      fails += c.fails(), functions += c.functions();
    }
    if (list) break;
  }
  if (csv) std::fclose(csv);
  if (list) return 0;
  if (!functions) {
    std::printf("checkasm: no function matched\n");
    return 2;
  }
  std::printf("checkasm: %d function runs, %d mismatches over %zu seed(s): %s\n", functions, fails, seeds.size(), fails ? "FAIL" : "pass");
  return fails ? 1 : 0;
}

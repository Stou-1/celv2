// checkasm P1: the 8 SIMD kernels with no direct check before (design appendix A rows 2, 4, 6, 7, 11, 13, 26, 31).
// Each reference is plain C++ doing the same operations in the same order, so integers and doubles must match bit for bit.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <immintrin.h>
#include <limits>
#include <vector>

#include "checkasm/checkasm.h"
#include "core/ccso_apply.h"
#include "core/ccso_search.h"
#include "core/kernels.h"
#include "core/lee_table.h"
#include "core/quant.h"
#include "core/residual.h"
#include "core/transform.h"

extern "C" {
#include "av2/common/ccso.h"
#include "av2/common/idct.h"
#include "av2/common/quant_common.h"
#include "av2/common/scan.h"
#include "av2/common/txb_common.h"
}

namespace checkasm {
namespace {

// --bench: results kept, so the compiler cannot drop a call whose value is unused.
volatile int64_t g_sink;
template <class T>
void sink(T v) { g_sink = static_cast<int64_t>(v); }

// A buffer with `pad` elements of guard on each side: the kernel's data at an offset of 0..63 bytes from 64-byte
// alignment (misaligned loads), the guard filled with `fill` (over-reads must not change a result, nor writes reach it).
template <class T>
struct Buf {
  std::vector<uint8_t> raw;
  T* p = nullptr;
  size_t n = 0, pad = 0;
  Buf(size_t n_, size_t pad_, int misalign, T fill) : n(n_), pad(pad_) {
    raw.resize((n + 2 * pad) * sizeof(T) + 128);
    const uintptr_t base = (reinterpret_cast<uintptr_t>(raw.data()) + 63) & ~uintptr_t{63};
    p = reinterpret_cast<T*>(base + misalign) + pad;
    std::fill(p - pad, p + n + pad, fill);
  }
  bool guard_is(T fill) const {
    for (size_t i = 0; i < pad; i++)
      if (p[-1 - static_cast<ptrdiff_t>(i)] != fill || p[n + i] != fill) return false;
    return true;
  }
};

// Sample patterns of `bits` bits: uniform, all 0, all max, max and 0 alternating, flat, ramps (equal values abound).
enum Pattern { kRandom, kZero, kMax, kAlternate, kFlat, kRamp, kPatterns };
int sample(Rng& r, int pattern, int bits, int i, int flat) {
  const int mx = (1 << bits) - 1;
  switch (pattern) {
    case kZero: return 0;
    case kMax: return mx;
    case kAlternate: return i & 1 ? mx : 0;
    case kFlat: return flat;
    case kRamp: return (flat + i) & mx;
    default: return static_cast<int>(r.next() & mx);
  }
}
const char* kPatternName[kPatterns] = {"random", "zero", "max", "alternate", "flat", "ramp"};

// ---- tpl.cpp sad16 / sad8 (row 26) ----

int sad_ref(const uint8_t* a, int as, const uint8_t* b, int bs, int n) {
  int s = 0;
  for (int y = 0; y < n; y++)
    for (int x = 0; x < n; x++) s += std::abs(a[y * as + x] - b[y * bs + x]);
  return s;
}

void check_tpl(Ctx& c) {
  for (const int bs : {16, 8}) {
    if (!c.func(bs == 16 ? "tpl_sad16" : "tpl_sad8")) continue;
    auto kern = bs == 16 ? celv2::kern::tpl_sad16 : celv2::kern::tpl_sad8;
    for (int it = 0; it < c.iters(3000); it++) {
      const int pa = it % kPatterns, pb = (it / kPatterns) % kPatterns;
      const int as = bs + c.rng.range(0, 40), bstr = bs + c.rng.range(0, 40), fa = c.rng.range(0, 255), fb = c.rng.range(0, 255);
      const int ma = c.rng.range(0, 63), mb = c.rng.range(0, 63);
      int got[2] = {}, ref = 0;
      for (int g = 0; g < 2; g++) {  // the guards 0x00, then 0xFF: an over-read would change the sum
        Buf<uint8_t> a(static_cast<size_t>(as) * bs, 64, ma, g ? 0xFF : 0), b(static_cast<size_t>(bstr) * bs, 64, mb, g ? 0xFF : 0);
        Rng r = c.rng;  // the same samples in both
        for (int y = 0; y < bs; y++)
          for (int x = 0; x < bs; x++) {
            a.p[y * as + x] = static_cast<uint8_t>(sample(r, pa, 8, x + y, fa));
            b.p[y * bstr + x] = static_cast<uint8_t>(sample(r, pb, 8, x * 3 + y, fb));
          }
        if (!g) ref = sad_ref(a.p, as, b.p, bstr, bs);
        got[g] = kern(a.p, as, b.p, bstr);
        if (g && it == 0) c.bench([&] { sink(sad_ref(a.p, as, b.p, bstr, bs)); }, [&] { sink(kern(a.p, as, b.p, bstr)); });
      }
      c.rng.next();
      if (!c.check_eq(ref, got[0], kPatternName[pa], it)) break;
      if (!c.check_eq(ref, got[1], "overread", it)) break;
    }
  }
}

// ---- cdef_search.cpp min_sum (row 6) ----

int64_t min_sum_ref(const int64_t* a, const int64_t* b, int n, int64_t stop) {
  int64_t sum = 0;
  int g = 0;
  for (; g + 4 <= n; g += 4) {
    for (int k = 0; k < 4; k++) sum += std::min(a[g + k], b[g + k]);
    if ((g & 63) == 60 && sum >= stop) return sum;
  }
  for (; g < n; g++) sum += std::min(a[g], b[g]);
  return sum;
}

void check_cdef(Ctx& c) {
  if (!c.func("cdef_min_sum")) return;
  for (int it = 0; it < c.iters(3000); it++) {
    const int n = it < 8 ? it : c.rng.range(0, 400);
    const int kind = c.rng.range(0, 3);  // spread of the errors: small, large, all equal, a few huge
    Buf<int64_t> a(n, 8, c.rng.range(0, 7) * 8, -1), b(n, 8, c.rng.range(0, 7) * 8, -1);
    int64_t total = 0;
    for (int g = 0; g < n; g++) {
      auto v = [&] {
        switch (kind) {
          case 0: return static_cast<int64_t>(c.rng.next() % 1000);
          case 1: return static_cast<int64_t>(c.rng.next() >> 24);  // up to 2^40
          case 2: return int64_t{777};
          default: return static_cast<int64_t>(c.rng.next() % 16 ? c.rng.next() % 100 : c.rng.next() >> 20);
        }
      };
      a.p[g] = v(), b.p[g] = v(), total += std::min(a.p[g], b.p[g]);
    }
    // stop: never reached, reached early, exactly a partial sum, 0
    const int64_t stops[4] = {std::numeric_limits<int64_t>::max(), total / 3 + 1, min_sum_ref(a.p, b.p, std::min(n, 64), 0), 0};
    for (const int64_t stop : stops) {
      const int64_t ref = min_sum_ref(a.p, b.p, n, stop), got = celv2::kern::cdef_min_sum(a.p, b.p, n, stop);
      if (!c.check_eq(ref, got, "min_sum", it, n)) return;
    }
    if (!a.guard_is(-1) || !b.guard_is(-1)) return c.fail("guard", it, -1, -1, "intact", "written");
    if (it == 0 && n == 0) {
      std::vector<int64_t> x(256), y(256);
      for (int g = 0; g < 256; g++) x[g] = c.rng.next() % 4096, y[g] = c.rng.next() % 4096;
      c.bench([&] { sink(min_sum_ref(x.data(), y.data(), 256, INT64_MAX)); },
              [&] { sink(celv2::kern::cdef_min_sum(x.data(), y.data(), 256, INT64_MAX)); });
    }
  }
}

// ---- encoder.cpp satd_src (row 7) ----

template <class S>
int64_t satd_ref(const S* s, ptrdiff_t ss, const uint16_t* d, ptrdiff_t ds, int w, int h) {
  int64_t total = 0;
  for (int y = 0; y < h; y += 4)
    for (int x = 0; x < w; x += 4) {
      int m[4][4];
      for (int i = 0; i < 4; i++) {
        int r[4];
        for (int j = 0; j < 4; j++) r[j] = static_cast<int>(s[(y + i) * ss + x + j]) - d[(y + i) * ds + x + j];
        const int a0 = r[0] + r[1], a1 = r[0] - r[1], a2 = r[2] + r[3], a3 = r[2] - r[3];
        m[i][0] = a0 + a2, m[i][1] = a1 + a3, m[i][2] = a0 - a2, m[i][3] = a1 - a3;
      }
      for (int j = 0; j < 4; j++) {
        const int a0 = m[0][j] + m[1][j], a1 = m[0][j] - m[1][j], a2 = m[2][j] + m[3][j], a3 = m[2][j] - m[3][j];
        total += std::abs(a0 + a2) + std::abs(a1 + a3) + std::abs(a0 - a2) + std::abs(a1 - a3);
      }
    }
  return total;
}

template <class S>
void check_satd_of(Ctx& c, const char* name, int bits) {
  if (!c.func(name)) return;
  static const int sizes[] = {4, 8, 12, 16, 20, 32, 64, 128};
  for (int it = 0; it < c.iters(1500); it++) {
    const int w = it < 64 ? sizes[it % 8] : sizes[c.rng.range(0, 7)], h = it < 64 ? sizes[it / 8] : sizes[c.rng.range(0, 7)];
    const int ss = w + c.rng.range(0, 3) * 8 + (c.rng.range(0, 1) ? 4 : 0), ds = w + c.rng.range(0, 3) * 8;
    const int ps = it % kPatterns, pd = (it / 3) % kPatterns, fs = c.rng.range(0, (1 << bits) - 1), fd = c.rng.range(0, (1 << bits) - 1);
    const int ms = c.rng.range(0, 31) * static_cast<int>(sizeof(S)), md = c.rng.range(0, 31) * 2;
    int64_t got[2] = {}, ref = 0;
    const Rng start = c.rng;
    for (int g = 0; g < 2; g++) {
      const S fill = g ? static_cast<S>(~S{0}) : S{0};
      Buf<S> s(static_cast<size_t>(ss) * h, 64, ms, fill);
      Buf<uint16_t> d(static_cast<size_t>(ds) * h, 64, md, g ? 0xFFFF : 0);
      Rng r = start;
      for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
          s.p[y * ss + x] = static_cast<S>(sample(r, ps, bits, x + 2 * y, fs));
          d.p[y * ds + x] = static_cast<uint16_t>(sample(r, pd, bits, 3 * x + y, fd));
        }
      if (!g) ref = satd_ref(s.p, ss, d.p, ds, w, h);
      got[g] = celv2::kern::satd_src(s.p, ss, d.p, ds, w, h);
      if (g && it == 3) c.bench([&] { sink(satd_ref(s.p, ss, d.p, ds, w, h)); }, [&] { sink(celv2::kern::satd_src(s.p, ss, d.p, ds, w, h)); });
    }
    c.rng.next();
    if (!c.check_eq(ref, got[0], kPatternName[ps], it, w, h) || !c.check_eq(ref, got[1], "overread", it, w, h)) return;
  }
}

void check_satd(Ctx& c) {
  check_satd_of<uint8_t>(c, "satd_src_8", 8);
  check_satd_of<uint16_t>(c, "satd_src_16", 10);
}

// ---- codec_state.cpp block_sse (row 31) ----

template <class S>
int64_t block_sse_ref(const uint16_t* f, int bs, const S* o, int os) {
  int64_t s = 0;
  for (int r = 0; r < bs; r++)
    for (int x = 0; x < bs; x++) {
      const int64_t d = static_cast<int64_t>(f[r * bs + x]) - o[r * os + x];
      s += d * d;
    }
  return s;
}

template <class S>
void check_block_sse_of(Ctx& c, const char* name, int bits) {
  if (!c.func(name)) return;
  for (int it = 0; it < c.iters(3000); it++) {
    const int bs = it & 1 ? 4 : 8, os = bs + c.rng.range(0, 5) * 4;
    const int pf = it % kPatterns, po = (it / 2) % kPatterns, ff = c.rng.range(0, (1 << bits) - 1), fo = c.rng.range(0, (1 << bits) - 1);
    const int mf = c.rng.range(0, 31) * 2, mo = c.rng.range(0, 63 / static_cast<int>(sizeof(S))) * static_cast<int>(sizeof(S));
    int64_t got[2] = {}, ref = 0;
    const Rng start = c.rng;
    for (int g = 0; g < 2; g++) {
      Buf<uint16_t> f(static_cast<size_t>(bs) * bs, 32, mf, g ? 0xFFFF : 0);
      Buf<S> o(static_cast<size_t>(os) * bs, 64, mo, g ? static_cast<S>(~S{0}) : S{0});
      Rng r = start;
      for (int y = 0; y < bs; y++)
        for (int x = 0; x < bs; x++) {
          f.p[y * bs + x] = static_cast<uint16_t>(sample(r, pf, bits, x + y, ff));
          o.p[y * os + x] = static_cast<S>(sample(r, po, bits, 2 * x + y, fo));
        }
      if (!g) ref = block_sse_ref(f.p, bs, o.p, os);
      got[g] = celv2::kern::block_sse(f.p, bs, o.p, os);
      if (g && it == 0) c.bench([&] { sink(block_sse_ref(f.p, bs, o.p, os)); }, [&] { sink(celv2::kern::block_sse(f.p, bs, o.p, os)); });
    }
    c.rng.next();
    if (!c.check_eq(ref, got[0], kPatternName[pf], it, bs) || !c.check_eq(ref, got[1], "overread", it, bs)) return;
  }
}

void check_block_sse(Ctx& c) {
  check_block_sse_of<uint8_t>(c, "block_sse_8", 8);
  check_block_sse_of<uint16_t>(c, "block_sse_16", 10);
}

// ---- quant.cpp tcq_prep (row 11) and tcq_levels (row 13) ----
// The reference is the trellis as one plain loop over the 8 states, from tcq_cands()'s candidates (quant.cpp), with
// quant.cpp's costs: level bits (coeff_level_bits()), the end of block's bits, a dropped coefficient's cost.

double level_bits(int l) { return coeff_level_bits(l); }
double first_level(double weight, double psy) { return 0.5 + weight * (level_bits(1) - level_bits(0)) / 2 / (1 + psy); }
double dropped(double e, int pos, double psy) { return e * e + (pos ? psy * e : 0); }
double end_bits(int eob) { return 2 + 1.5 * std::log2(static_cast<double>(eob)); }
constexpr double kNoneBits = 1;

int tcq_prep_ref(const tran_low_t* coeff, int n, double step_dc, double step_ac, const SCAN_ORDER* so, double* e_of, double psy,
                 double weight) {
  const double first = first_level(weight, 0), first_ac = first_level(weight, psy);
  int eob = 0;
  for (int pos = 0; pos < n; pos++) {
    e_of[pos] = std::fabs(static_cast<double>(coeff[pos])) / step_ac;
    if (pos && e_of[pos] >= first_ac) eob = std::max(eob, so->iscan[pos] + 1);
  }
  e_of[0] = std::abs(static_cast<double>(coeff[0])) / step_dc;
  if (e_of[0] >= first) eob = std::max(eob, 1);
  return eob;
}

struct Cand {
  int l = 0;
  double d2 = std::numeric_limits<double>::infinity(), wb = 0;  // a missing one: infinity, 0, level 0
  bool has = false;
};
struct Cands {
  Cand even[2][2], odd[2];
};
// quant.cpp tcq_cands(): the nearest levels and zero by parity, a clamped repeat left out.
Cands cands_ref(double e, int max_level, bool last, double psy, double weight) {
  Cands t;
  for (int q1 = 0; q1 < 2; q1++) {
    int ne = 0;
    const int base = q1 ? static_cast<int>(e + 0.5) : static_cast<int>(e);
    const int cands[3] = {base, base + 1, 0};
    int prev = -1;
    for (int k = 0; k < 3; k++) {
      const int l = std::min(cands[k], max_level);
      if ((l == 0 && last) || (k == 2 && base == 0) || l == prev) continue;
      prev = l;
      const double rec = l == 0 ? 0 : q1 ? l - 0.5 : l;
      const Cand c{l, (e - rec) * (e - rec) + psy * std::abs(e - rec), weight * level_bits(l), true};
      if (l & 1) t.odd[q1] = c;
      else t.even[q1][ne++] = c;
    }
  }
  return t;
}

int tcq_levels_ref(const tran_low_t* coeff, tran_low_t* qcoeff, tran_low_t* dqcoeff, TX_SIZE tx, int qindex, const SCAN_ORDER* so,
                   double* cost, int bd, double psy, int force_eob, bool rd_zero) {
  static const uint8_t next[8][2] = {{0, 4}, {4, 0}, {1, 5}, {5, 1}, {6, 2}, {2, 6}, {7, 3}, {3, 7}};
  const int dc_q = av2_dc_quant_QTX(qindex, 0, 0, kQDepth), ac_q = av2_ac_quant_QTX(qindex, 0, 0, kQDepth);
  const int n = get_txb_wide(tx) * get_txb_high(tx);
  const double scale = static_cast<double>(1 << (QUANT_TABLE_BITS + av2_get_tx_scale(tx)));
  const double step_dc = dc_q / scale, step_ac = ac_q / scale;
  const int max_dc = 0xffffff / (2 * dc_q), max_ac = 0xffffff / (2 * ac_q);
  const double weight = kTcqBitWeight;
  std::vector<double> e_of(1024);
  const int prep = tcq_prep_ref(coeff, n, step_dc, step_ac, so, e_of.data(), psy, weight);
  const int eob = force_eob >= 0 ? force_eob : prep;
  const bool pass = force_eob < 0 && rd_zero;
  std::fill(qcoeff, qcoeff + n, 0);
  if (dqcoeff) std::fill(dqcoeff, dqcoeff + n, 0);
  if (!eob) {
    if (cost) {
      double j = 0;
      for (int pos = 0; pos < n; pos++)
        if (coeff[pos]) j += dropped(e_of[pos], pos, psy);
      *cost = pass ? j + weight * kNoneBits : j;
    }
    return 0;
  }
  constexpr double kInf = std::numeric_limits<double>::infinity();
  constexpr int64_t kStart = 8ll << 32;
  std::vector<std::array<int64_t, 8>> step(eob);
  double p[8];
  for (int s = 0; s < 8; s++) p[s] = s == 0 && !pass ? 0 : kInf;
  const double first = first_level(weight, 0), first_ac = first_level(weight, psy);
  double tail = 0;
  for (int c = eob - 1; c >= 0; c--) {
    const int pos = so->scan[c];
    const Cands t = cands_ref(e_of[pos], pos == 0 ? max_dc : max_ac, !pass && c == eob - 1, pos ? psy : 0, weight);
    double even[8], odd[8];
    int64_t even_step[8], odd_step[8];
    for (int s = 0; s < 8; s++) {  // state s's quantizer: Q1 for states 2, 3, 6, 7
      const int q = (s >> 1) & 1;
      const Cand &e0 = t.even[q][0], &e1 = t.even[q][1], &o = t.odd[q];
      const double c0 = p[s] + e0.d2 + e0.wb, c1 = p[s] + e1.d2 + e1.wb;
      const bool lt = c1 < c0;
      even[s] = lt ? c1 : c0, even_step[s] = (lt ? e1.l : e0.l) | (int64_t{s} << 32);
      odd[s] = p[s] + o.d2 + o.wb, odd_step[s] = o.l | (int64_t{s} << 32);
    }
    double np[8];
    for (int s = 0; s < 8; s++) {  // into next[s][0]: s's even level or its pair's odd one, the pair's first keeping the even on a tie
      const int o = s ^ 1;
      const bool take = s & 1 ? odd[o] <= even[s] : odd[o] < even[s];
      np[next[s][0]] = take ? odd[o] : even[s];
      step[c][next[s][0]] = take ? odd_step[o] : even_step[s];
    }
    std::memcpy(p, np, sizeof p);
    if (pass) {
      if (e_of[pos] >= (pos ? first_ac : first)) {  // a path starting here (quant.cpp tcq_fresh())
        const double s0 = tail + weight * end_bits(c + 1);
        if (t.even[0][0].has && t.even[0][0].l) {
          const double j = s0 + t.even[0][0].d2 + t.even[0][0].wb;
          if (j < p[0]) p[0] = j, step[c][0] = t.even[0][0].l | kStart;
        }
        if (t.odd[0].has) {
          const double j = s0 + t.odd[0].d2 + t.odd[0].wb;
          if (j < p[4]) p[4] = j, step[c][4] = t.odd[0].l | kStart;
        }
      }
      tail += dropped(e_of[pos], pos, psy);
    }
  }
  int s = 0;
  for (int k = 1; k < 8; k++)
    if (p[k] < p[s]) s = k;
  const double none = tail + weight * kNoneBits;
  const bool zero = pass && none < p[s];
  if (cost) {
    double j = zero ? none : p[s];
    for (int c = eob; c < n; c++) j += dropped(e_of[so->scan[c]], so->scan[c], psy);
    *cost = j;
  }
  if (zero) return 0;
  int end = eob;
  for (int c = 0; c < eob; c++) {
    const int pos = so->scan[c];
    const int l = static_cast<int32_t>(step[c][s]);
    qcoeff[pos] = coeff[pos] < 0 ? -l : l;
    s = static_cast<int>(step[c][s] >> 32);
    if (s == 8) {
      end = c + 1;
      break;
    }
  }
  if (dqcoeff) {
    const int32_t max_value = (1 << (7 + bd)) - 1, min_value = -(1 << (7 + bd));
    int state = 0;
    for (int c = end - 1; c >= 0; c--) {
      const int pos = so->scan[c];
      const int l = std::abs(static_cast<int>(qcoeff[pos]));
      if (l) {
        const int64_t q_idx = std::max(0, 2 * l - ((state & 2) ? 1 : 0));
        const int64_t dq_hp = q_idx * (pos == 0 ? dc_q : ac_q) & 0xffffff;
        tran_low_t dq = static_cast<tran_low_t>(ROUND_POWER_OF_TWO_64(dq_hp, QUANT_TABLE_BITS));
        dq >>= av2_get_tx_scale(tx) + 1;
        dqcoeff[pos] = std::clamp(qcoeff[pos] < 0 ? -dq : dq, min_value, max_value);
      }
      state = next[state][l & 1];
    }
  }
  return end;
}

// quant.cpp's plain quantize() and quantize_cost() as of feat/intra-rd 4db688d (t73 U3's reference): e = |c| / step
// divided per use, scalar.
template <class E, class L>
bool zero_wins_ref(int n, int eob, const SCAN_ORDER* so, double psy, double m, E e_at, L l_at) {
  double levels = m * end_bits(eob), none = m * kNoneBits;
  for (int pos = 0; pos < n; pos++) {
    const double e = e_at(pos);
    const int l = l_at(pos);
    levels += (e - l) * (e - l) + (pos ? psy * std::abs(e - l) : 0) + (so->iscan[pos] < eob ? m * level_bits(l) : 0);
    none += dropped(e, pos, psy);
  }
  return none < levels;
}

int quantize_ref(const tran_low_t* coeff, tran_low_t* qcoeff, tran_low_t* dqcoeff, TX_SIZE tx, int qindex, int plane, TX_TYPE tx_type,
                 double* cost, int bd, double psy) {
  const int dc_q = av2_dc_quant_QTX(qindex, 0, 0, kQDepth);
  const int ac_q = av2_ac_quant_QTX(qindex, 0, 0, kQDepth);
  const int n = get_txb_wide(tx) * get_txb_high(tx);
  const double scale = static_cast<double>(1 << (QUANT_TABLE_BITS + av2_get_tx_scale(tx)));
  const SCAN_ORDER* const so = get_scan(tx, tx_type);
  const double step_dc = dc_q / scale, step_ac = ac_q / scale;
  const int max_dc = 0xffffff / dc_q, max_ac = 0xffffff / ac_q;
  const double weight = plain_bit_weight(plane);
  for (int pos = 0; pos < n; pos++) {
    const double e = std::abs(static_cast<double>(coeff[pos])) / (pos == 0 ? step_dc : step_ac);
    const int hi = static_cast<int>(std::floor(e + 0.5));
    int level = 0;
    double best = 1e300;
    for (int l : {hi, hi - 1, 0}) {
      if (l < 0) continue;
      const double j = (e - l) * (e - l) + (pos ? psy * std::abs(e - l) : 0) + weight * level_bits(l);
      if (j < best) best = j, level = l;
    }
    const int max_level = pos == 0 ? max_dc : max_ac;
    if (level > max_level) level = max_level;
    qcoeff[pos] = coeff[pos] < 0 ? -level : level;
  }
  int last = n - 1;
  while (last >= 0 && !qcoeff[so->scan[last]]) last--;
  while (last >= 0 && std::abs(qcoeff[so->scan[last]]) == 1) {
    int prev = last - 1;
    while (prev >= 0 && !qcoeff[so->scan[prev]]) prev--;
    const int pos = so->scan[last];
    const double e = std::abs(static_cast<double>(coeff[pos])) / (pos == 0 ? step_dc : step_ac);
    const double dj = (e * e - (e - 1) * (e - 1)) + (pos ? psy * (e - std::abs(e - 1)) : 0) -
                      weight * (level_bits(1) + 0.6 * (last - prev - 1) + 1.0);
    if (dj >= 0) break;
    qcoeff[pos] = 0;
    last = prev;
  }
  if (g_rd_zero && last >= 0 &&
      zero_wins_ref(n, last + 1, so, psy, weight, [&](int pos) { return std::abs(static_cast<double>(coeff[pos])) / (pos == 0 ? step_dc : step_ac); },
                    [&](int pos) { return std::abs(static_cast<int>(qcoeff[pos])); }))
    std::fill(qcoeff, qcoeff + n, 0);
  int eob = 0;
  for (int pos = 0; pos < n; pos++) {
    dqcoeff[pos] = qcoeff[pos] ? dequant_coeff(qcoeff[pos], pos == 0 ? dc_q : ac_q, tx, bd) : 0;
    if (qcoeff[pos] && so->iscan[pos] + 1 > eob) eob = so->iscan[pos] + 1;
  }
  if (cost) {
    double j = 0;
    for (int pos = 0; pos < n; pos++) {
      const double e = std::abs(static_cast<double>(coeff[pos])) / (pos == 0 ? step_dc : step_ac);
      const int l = std::abs(static_cast<int>(qcoeff[pos]));
      j += (e - l) * (e - l) + (pos ? psy * std::abs(e - l) : 0) + (so->iscan[pos] < eob ? weight * level_bits(l) : 0);
    }
    *cost = j;
  }
  return eob;
}

double quantize_cost_ref(const tran_low_t* coeff, TX_SIZE tx, int qindex, TX_TYPE tx_type, int* eob_out, double psy, int plane) {
  const int dc_q = av2_dc_quant_QTX(qindex, 0, 0, kQDepth);
  const int ac_q = av2_ac_quant_QTX(qindex, 0, 0, kQDepth);
  const int n = get_txb_wide(tx) * get_txb_high(tx);
  const double scale = static_cast<double>(1 << (QUANT_TABLE_BITS + av2_get_tx_scale(tx)));
  const SCAN_ORDER* const so = get_scan(tx, tx_type);
  const double step_dc = dc_q / scale, step_ac = ac_q / scale;
  const int max_dc = 0xffffff / dc_q, max_ac = 0xffffff / ac_q;
  const double weight = plain_bit_weight(plane);
  double e_of[1024];
  int level_of[1024];
  for (int pos = 0; pos < n; pos++) {
    const double e = std::abs(static_cast<double>(coeff[pos])) / (pos == 0 ? step_dc : step_ac);
    e_of[pos] = e;
    if (e < 0.5) {
      level_of[pos] = 0;
      continue;
    }
    const int hi = static_cast<int>(std::floor(e + 0.5));
    int level = 0;
    double best = 1e300;
    for (int l : {hi, hi - 1, 0}) {
      if (l < 0) continue;
      const double j = (e - l) * (e - l) + (pos ? psy * std::abs(e - l) : 0) + weight * level_bits(l);
      if (j < best) best = j, level = l;
    }
    const int max_level = pos == 0 ? max_dc : max_ac;
    level_of[pos] = std::min(level, max_level);
  }
  int last = n - 1;
  while (last >= 0 && !level_of[so->scan[last]]) last--;
  while (last >= 0 && level_of[so->scan[last]] == 1) {
    int prev = last - 1;
    while (prev >= 0 && !level_of[so->scan[prev]]) prev--;
    const double e = e_of[so->scan[last]];
    const double dj = (e * e - (e - 1) * (e - 1)) + (so->scan[last] ? psy * (e - std::abs(e - 1)) : 0) -
                      weight * (level_bits(1) + 0.6 * (last - prev - 1) + 1.0);
    if (dj >= 0) break;
    level_of[so->scan[last]] = 0;
    last = prev;
  }
  if (g_rd_zero && last >= 0 && zero_wins_ref(n, last + 1, so, psy, weight, [&](int pos) { return e_of[pos]; }, [&](int pos) { return level_of[pos]; })) {
    std::fill(level_of, level_of + n, 0);
    last = -1;
  }
  const int eob = last + 1;
  if (eob_out) *eob_out = eob;
  double j = 0;
  for (int pos = 0; pos < n; pos++) {
    const double e = e_of[pos];
    const int l = level_of[pos];
    j += (e - l) * (e - l) + (pos ? psy * std::abs(e - l) : 0) + (so->iscan[pos] < eob ? weight * level_bits(l) : 0);
  }
  return j;
}

const TX_SIZE kTx[] = {TX_4X4, TX_8X8, TX_16X16, TX_32X32, TX_64X64, TX_4X8, TX_8X4, TX_8X16, TX_16X8, TX_16X32,
                       TX_32X16, TX_32X64, TX_64X32, TX_4X16, TX_16X4, TX_8X32, TX_32X8, TX_16X64, TX_64X16};

// Coefficients of a block whose magnitudes in steps follow one of 6 shapes: all zero, sparse small, dense, a few beyond
// the level table (clamps and the scalar fallback), near the thresholds, huge (close to the dequantizer's clamp).
void make_coeffs(Rng& r, int kind, int n, double step_dc, double step_ac, tran_low_t* coeff) {
  for (int pos = 0; pos < n; pos++) {
    const double st = pos ? step_ac : step_dc;
    double e = 0;
    switch (kind) {
      case 0: break;
      case 1: e = r.next() % 8 ? 0 : r.unit() * 3; break;
      case 2: e = r.unit() * 20; break;
      case 3: e = r.next() % 16 ? r.unit() * 2 : 200 + r.unit() * 400; break;
      case 4: e = (r.next() % 4) * 0.5 + 0.43 + r.unit() * 0.14; break;
      default: e = r.next() % 32 ? r.unit() : r.unit() * (1 << 22) / st; break;
    }
    const double v = std::min(e * st, double{1 << 23});
    coeff[pos] = static_cast<tran_low_t>(std::llround(v)) * (r.next() & 1 ? -1 : 1);
  }
}

void check_tcq(Ctx& c) {
  const bool saved_rd_zero = g_rd_zero;
  if (c.func("tcq_prep")) {
    for (int it = 0; it < c.iters(2000); it++) {
      const TX_SIZE tx = kTx[c.rng.range(0, 18)];
      const TX_TYPE type = c.rng.range(0, 1) ? DCT_DCT : IDTX;
      const int n = get_txb_wide(tx) * get_txb_high(tx), qindex = c.rng.range(0, 51) * 5;
      const double scale = static_cast<double>(1 << (QUANT_TABLE_BITS + av2_get_tx_scale(tx)));
      const double sdc = av2_dc_quant_QTX(qindex, 0, 0, kQDepth) / scale, sac = av2_ac_quant_QTX(qindex, 0, 0, kQDepth) / scale;
      const double psy = it % 4 == 0 ? 0 : c.rng.unit() * 2;
      const double weight = it % 3 ? kTcqBitWeight : c.rng.unit();
      Buf<tran_low_t> coeff(n, 16, c.rng.range(0, 15) * 4, 0);
      make_coeffs(c.rng, it % 6, n, sdc, sac, coeff.p);
      std::vector<double> er(n, -1), eg(n, -2);
      const SCAN_ORDER* so = get_scan(tx, type);
      const int ref = tcq_prep_ref(coeff.p, n, sdc, sac, so, er.data(), psy, weight);
      const int got = celv2::kern::tcq_prep(coeff.p, n, sdc, sac, so, eg.data(), psy, weight);
      if (!c.check_eq(ref, got, "eob", it, n)) break;
      bool ok = true;
      for (int i = 0; i < n && ok; i++) ok = c.check_bits(er[i], eg[i], "e_of", it, i % get_txb_wide(tx), i / get_txb_wide(tx));
      if (!ok) break;
      if (it == 3) c.bench([&] { sink(tcq_prep_ref(coeff.p, n, sdc, sac, so, er.data(), psy, weight)); },
                           [&] { sink(celv2::kern::tcq_prep(coeff.p, n, sdc, sac, so, eg.data(), psy, weight)); });
    }
  }
  if (c.func("tcq_levels")) {
    for (int it = 0; it < c.iters(800); it++) {
      const TX_SIZE tx = kTx[c.rng.range(0, 18)];
      const TX_TYPE type = c.rng.range(0, 1) ? DCT_DCT : IDTX;
      const int n = get_txb_wide(tx) * get_txb_high(tx), w = get_txb_wide(tx), qindex = c.rng.range(0, 51) * 5;
      const double scale = static_cast<double>(1 << (QUANT_TABLE_BITS + av2_get_tx_scale(tx)));
      const double sdc = av2_dc_quant_QTX(qindex, 0, 0, kQDepth) / scale, sac = av2_ac_quant_QTX(qindex, 0, 0, kQDepth) / scale;
      const double psy = it % 4 == 0 ? 0 : c.rng.unit() * 2;
      const int bd = c.rng.range(0, 1) ? 10 : 8;
      std::vector<tran_low_t> coeff(n);
      make_coeffs(c.rng, it % 6, n, sdc, sac, coeff.data());
      const SCAN_ORDER* so = get_scan(tx, type);
      const int forced = c.rng.range(0, 3) ? -1 : c.rng.range(0, n);
      for (const bool rd_zero : {false, true}) {
        std::vector<tran_low_t> qr(n, 7), qg(n, 9), dr(n, 7), dg(n, 9);
        double cr = -1, cg = -2;
        const int ref = tcq_levels_ref(coeff.data(), qr.data(), dr.data(), tx, qindex, so, &cr, bd, psy, forced, rd_zero);
        g_rd_zero = rd_zero;
        const int got = celv2::kern::tcq_levels(coeff.data(), qg.data(), dg.data(), tx, qindex, so, &cg, bd, psy, forced);
        g_rd_zero = saved_rd_zero;
        const char* kase = rd_zero ? (forced < 0 ? "rd_zero" : "rd_zero_forced") : (forced < 0 ? "plain" : "forced");
        if (!c.check_eq(ref, got, kase, it, n) || !c.check_bits(cr, cg, kase, it) || !c.check_arr(qr.data(), qg.data(), n, w, kase, it) ||
            !c.check_arr(dr.data(), dg.data(), n, w, kase, it))
          return;
        if (it == 2 && rd_zero) {
          g_rd_zero = true;
          c.bench([&] { sink(tcq_levels_ref(coeff.data(), qr.data(), dr.data(), tx, qindex, so, &cr, bd, psy, forced, true)); },
                  [&] { sink(celv2::kern::tcq_levels(coeff.data(), qg.data(), dg.data(), tx, qindex, so, &cg, bd, psy, forced)); });
          g_rd_zero = saved_rd_zero;
        }
      }
    }
  }
  // tcq_cost() (through quantize_cost()) against the reference trellis's cost and end of block: the levels' end under
  // --rd-zero with an end asked for, else tcq_prep()'s.
  if (c.func("tcq_cost")) {
    for (int it = 0; it < c.iters(800); it++) {
      const TX_SIZE tx = kTx[c.rng.range(0, 18)];
      const TX_TYPE type = c.rng.range(0, 1) ? DCT_DCT : IDTX;
      const int n = get_txb_wide(tx) * get_txb_high(tx), qindex = c.rng.range(0, 51) * 5;
      const double scale = static_cast<double>(1 << (QUANT_TABLE_BITS + av2_get_tx_scale(tx)));
      const double sdc = av2_dc_quant_QTX(qindex, 0, 0, kQDepth) / scale, sac = av2_ac_quant_QTX(qindex, 0, 0, kQDepth) / scale;
      const double psy = it % 4 == 0 ? 0 : c.rng.unit() * 2;
      std::vector<tran_low_t> coeff(n);
      make_coeffs(c.rng, it % 6, n, sdc, sac, coeff.data());
      const SCAN_ORDER* so = get_scan(tx, type);
      std::vector<double> e(n);
      const int prep = tcq_prep_ref(coeff.data(), n, sdc, sac, so, e.data(), psy, kTcqBitWeight);
      for (const bool rd_zero : {false, true})
        for (const bool with_eob : {false, true}) {
          std::vector<tran_low_t> q(n), d(n);
          double cr = -1;
          const int end = tcq_levels_ref(coeff.data(), q.data(), d.data(), tx, qindex, so, &cr, 8, psy, -1, rd_zero);
          int eg = -2;
          g_rd_zero = rd_zero;
          const double cg = quantize_cost(coeff.data(), tx, qindex, type, with_eob ? &eg : nullptr, true, psy);
          g_rd_zero = saved_rd_zero;
          const char* kase = rd_zero ? (with_eob ? "rd_zero_eob" : "rd_zero") : (with_eob ? "plain_eob" : "plain");
          if (!c.check_bits(cr, cg, kase, it, n) || (with_eob && !c.check_eq(rd_zero ? end : prep, eg, kase, it, n))) return;
          if (it == 1 && !rd_zero && with_eob)
            c.bench([&] { sink(tcq_levels_ref(coeff.data(), q.data(), d.data(), tx, qindex, so, &cr, 8, psy, -1, false)); },
                    [&] { sink(quantize_cost(coeff.data(), tx, qindex, type, &eg, true, psy)); });
        }
    }
  }
  // tcq_pre() (through tcq_pre_mismatches()) against tcq_cands(): e at fine fractions, on and about the rounding points,
  // small, huge and past the pre-pass's range; every n (odd ends, more than one 1024 chunk), clamped and not.
  if (c.func("tcq_pre")) {
    static const int kMaxAc[] = {3, 100, 253, 254, 255, 2000, 0x7fffff};
    for (int it = 0; it < c.iters(300); it++) {
      const int n = it < 24 ? it : c.rng.range(0, 1500), kind = it % 5;
      std::vector<double> es(n);
      for (double& v : es) {
        const double ds[5] = {-1e-9, -1e-15, 0.0, 1e-15, 1e-9};
        switch (kind) {
          case 0: v = c.rng.range(0, 1 << 20) / 4096.0; break;
          case 1: v = std::max(0.0, c.rng.range(0, 300) + (c.rng.range(0, 1) ? 0.5 : 0) + ds[c.rng.range(0, 4)]); break;
          case 2: v = c.rng.unit() * 2; break;
          case 3: v = c.rng.next() % 8 ? c.rng.unit() * 20 : (c.rng.range(0, 1) ? 1073741824.0 : 1e6 + c.rng.unit() * 2e9); break;
          default: v = c.rng.next() % 4 ? 0.0 : c.rng.unit() * 300; break;
        }
      }
      const int max_ac = kMaxAc[it % 7];
      const double psy = it % 3 == 0 ? 0 : c.rng.unit() * 2;
      if (!c.check_eq(int64_t{0}, tcq_pre_mismatches(es.data(), n, max_ac, psy), "mismatches", it, n)) return;
    }
  }
  // Plain quantize() and quantize_cost() against today's copies: levels, dequantization, end of block, cost, per plane
  // (chroma's weight both ways), --rd-zero on and off.
  const double saved_uv = g_uv_bit_weight;
  for (const bool only : {false, true}) {
    if (!c.func(only ? "quantize_cost" : "quantize")) continue;
    for (int it = 0; it < c.iters(800); it++) {
      const TX_SIZE tx = kTx[c.rng.range(0, 18)];
      const TX_TYPE type = c.rng.range(0, 1) ? DCT_DCT : IDTX;
      const int n = get_txb_wide(tx) * get_txb_high(tx), w = get_txb_wide(tx), qindex = c.rng.range(0, 51) * 5, plane = it % 3;
      const double scale = static_cast<double>(1 << (QUANT_TABLE_BITS + av2_get_tx_scale(tx)));
      const double sdc = av2_dc_quant_QTX(qindex, 0, 0, kQDepth) / scale, sac = av2_ac_quant_QTX(qindex, 0, 0, kQDepth) / scale;
      const double psy = it % 4 == 0 ? 0 : c.rng.unit() * 2;
      const int bd = c.rng.range(0, 1) ? 10 : 8;
      std::vector<tran_low_t> coeff(n);
      make_coeffs(c.rng, it % 6, n, sdc, sac, coeff.data());
      for (const bool rd_zero : {false, true}) {
        std::vector<tran_low_t> qr(n, 7), qg(n, 9), dr(n, 7), dg(n, 9);
        double cr = -1, cg = -2;
        int er = -1, eg = -2;
        g_rd_zero = rd_zero, g_uv_bit_weight = it % 2 ? 0.14 : 0.0125;
        if (only) {
          cr = quantize_cost_ref(coeff.data(), tx, qindex, type, &er, psy, plane);
          cg = quantize_cost(coeff.data(), tx, qindex, type, &eg, false, psy, plane);
        } else {
          er = quantize_ref(coeff.data(), qr.data(), dr.data(), tx, qindex, plane, type, &cr, bd, psy);
          eg = quantize(coeff.data(), qg.data(), dg.data(), tx, qindex, plane, type, &cg, false, bd, psy);
        }
        if (it == 1 && !rd_zero)
          c.bench([&] {
                    sink(only ? quantize_cost_ref(coeff.data(), tx, qindex, type, &er, psy, plane)
                              : quantize_ref(coeff.data(), qr.data(), dr.data(), tx, qindex, plane, type, &cr, bd, psy));
                  },
                  [&] {
                    sink(only ? quantize_cost(coeff.data(), tx, qindex, type, &eg, false, psy, plane)
                              : quantize(coeff.data(), qg.data(), dg.data(), tx, qindex, plane, type, &cg, false, bd, psy));
                  });
        g_rd_zero = saved_rd_zero, g_uv_bit_weight = saved_uv;
        const char* kase = rd_zero ? "rd_zero" : "plain";
        if (!c.check_eq(er, eg, kase, it, n) || !c.check_bits(cr, cg, kase, it) ||
            (!only && (!c.check_arr(qr.data(), qg.data(), n, w, kase, it) || !c.check_arr(dr.data(), dg.data(), n, w, kase, it))))
          return;
      }
    }
  }
}

// ---- ccso_apply.cpp class_row (row 2), through ccso_class_row() ----

struct LumaPlane {  // the deblocked luma with CCSO_PADDING_SIZE samples of real border, then a guard
  int lw, lh, stride, pad;
  std::vector<uint16_t> buf;
  uint16_t* at00;
  LumaPlane(Rng& r, int lw_, int lh_, int bits, int pattern, uint16_t guard) : lw(lw_), lh(lh_) {
    pad = CCSO_PADDING_SIZE + 40;
    stride = lw + 2 * pad + static_cast<int>(r.next() % 3) * 8;
    buf.assign(static_cast<size_t>(stride) * (lh + 2 * pad), guard);
    at00 = buf.data() + static_cast<size_t>(pad) * stride + pad;
    const int flat = static_cast<int>(r.next() & ((1 << bits) - 1));
    for (int y = -CCSO_PADDING_SIZE; y < lh + CCSO_PADDING_SIZE; y++)
      for (int x = -CCSO_PADDING_SIZE; x < lw + CCSO_PADDING_SIZE; x++)
        at00[y * stride + x] = static_cast<uint16_t>(sample(r, pattern, bits, x + y, flat));
  }
};

int class_of_ref(int d, int thr, int edge_clf) {
  if (!edge_clf) return d > thr ? 2 : d < -thr ? 0 : 1;
  return d < -thr ? 0 : 1;
}

void class_row_ref(const celv2::CcsoPlane& p, int y, uint16_t* idx) {
  const int shift = p.bit_depth - p.max_band_log2;
  const uint16_t* lr = p.luma + static_cast<ptrdiff_t>(y << p.sy) * p.luma_stride;
  for (int x = 0; x < p.w; x++) {
    const uint16_t* l = lr + (x << p.sx);
    int v = p.max_band_log2 == 0 ? 0 : (l[0] >> shift) << 4;
    if (!p.bo_only)
      v += (class_of_ref(l[p.loc[0]] - l[0], p.thr, p.edge_clf) << 2) + class_of_ref(l[p.loc[1]] - l[0], p.thr, p.edge_clf);
    idx[x] = static_cast<uint16_t>(v);
  }
}

void check_ccso_class(Ctx& c) {
  if (!c.func("ccso_class_row")) return;
  for (int it = 0; it < c.iters(1500); it++) {
    const int bits = c.rng.range(0, 1) ? 10 : 8, sx = c.rng.range(0, 1), sy = c.rng.range(0, 1);
    const int w = it < 40 ? it + 1 : c.rng.range(1, 300), h = c.rng.range(1, 4), pattern = it % kPatterns;
    celv2::CcsoPlane p;
    p.w = w, p.h = h, p.sx = sx, p.sy = sy, p.bit_depth = bits;
    p.bo_only = c.rng.range(0, 3) == 0;
    p.edge_clf = c.rng.range(0, 1);
    p.thr = quant_sz[c.rng.range(0, 3)][c.rng.range(0, 3)] << (bits - 8);
    p.max_band_log2 = c.rng.range(0, 6);
    std::vector<uint16_t> out[2];
    const Rng start = c.rng;
    std::vector<uint16_t> ref(w);
    for (int g = 0; g < 2; g++) {
      Rng r = start;
      LumaPlane l(r, w << sx, h << sy, bits, pattern, g ? 0xFFFF : 0);
      p.luma = l.at00, p.luma_stride = l.stride;
      celv2::ccso_neighbours(r.range(0, 6), l.stride, p.loc);
      Buf<uint16_t> idx(w, 32, r.range(0, 31) * 2, 0x9999);
      const int y = r.range(0, h - 1);
      if (!g) class_row_ref(p, y, ref.data());
      celv2::ccso_class_row(p, y, idx.p);
      out[g].assign(idx.p, idx.p + w);
      if (!idx.guard_is(0x9999)) return c.fail("guard", it, w, -1, "intact", "written");
      if (g && it == 7) c.bench([&] { class_row_ref(p, y, ref.data()); }, [&] { celv2::ccso_class_row(p, y, idx.p); });
    }
    c.rng.next();
    if (!c.check_arr(ref.data(), out[0].data(), w, w, kPatternName[pattern], it) || !c.check_arr(ref.data(), out[1].data(), w, w, "overread", it))
      return;
  }
}

// ---- ccso_search.cpp search (row 4), through ccso_search(): its counting loop as one plain loop, the choice after it
// copied from ccso_search.cpp (no SIMD there) ----

constexpr int kThr[16] = {0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 256};
constexpr int kBins = 33, kSupports = 7;
constexpr int kOffset[8] = {0, 1, -1, 3, -3, 7, -7, -10};
struct Acc {
  int64_t sum = 0, n = 0;
  Acc& operator+=(const Acc& o) { return sum += o.sum, n += o.n, *this; }
};
int bin_of(int d) {
  int k = 0;
  if (d > 0)
    while (k < 16 && d > kThr[k]) k++;
  else if (d < 0)
    while (k < 16 && -d > kThr[k]) k++;
  return d < 0 ? -k : k;
}
int header_bits(bool bo_only, bool thr) { return bo_only ? 1 + 2 + 3 : 1 + 2 + 2 + 3 + (thr ? 1 : 0) + 2; }
double best_offset(const Acc& a, int scale, double sse_per_bit, int* idx) {
  double best = 1e300;
  for (int i = 0; i < 8; i++) {
    const double o = kOffset[i] * scale;
    const double j = static_cast<double>(a.n) * o * o - 2 * o * static_cast<double>(a.sum) + sse_per_bit * (i < 7 ? i + 1 : 7);
    if (j < best) best = j, *idx = i;
  }
  return best;
}

template <typename S>
CcsoChoice ccso_search_ref(const uint16_t* luma, int luma_stride, const uint16_t* rec, int rec_stride, const S* src, int src_stride,
                           int w, int h, int ss_x, int ss_y, double sse_per_bit, int bit_depth) {
  const int shift = bit_depth - 8;
  int pos[kSupports][2];
  for (int f = 0; f < kSupports; f++) derive_ccso_sample_pos(pos[f], luma_stride, static_cast<uint8_t>(f));
  std::vector<Acc> edge(static_cast<size_t>(kSupports) * 8 * kBins * kBins);
  std::array<Acc, 256> level{};
  for (int y = 0; y < h; y++)
    for (int x = 0; x < w; x++) {
      const uint16_t* c = luma + static_cast<size_t>(y << ss_y) * luma_stride + (x << ss_x);
      const int v = *c, lv = v >> shift;
      const int diff = src[static_cast<size_t>(y) * src_stride + x] - rec[static_cast<size_t>(y) * rec_stride + x];
      level[lv].sum += diff, level[lv].n++;
      for (int f = 0; f < kSupports; f++) {
        Acc& a = edge[((static_cast<size_t>(f) * 8 + (lv >> 5)) * kBins + bin_of(c[pos[f][0]] - v) + 16) * kBins + bin_of(c[pos[f][1]] - v) + 16];
        a.sum += diff, a.n++;
      }
    }
  auto at = [&](int f, int band, int b0, int b1) -> Acc& { return edge[((static_cast<size_t>(f) * 8 + band) * kBins + b0) * kBins + b1]; };
  CcsoChoice best;
  double best_j = 1e300;
  int idx[CCSO_BAND_NUM * 16];
  for (int sc = 0; sc < 4; sc++)
    for (int b = 0; b <= 6; b++) {
      double j = sse_per_bit * header_bits(true, false);
      for (int band = 0; band < 1 << b; band++) {
        Acc a;
        for (int v = band << (8 - b); v < (band + 1) << (8 - b); v++) a += level[v];
        j += best_offset(a, sc + 1, sse_per_bit, &idx[band << 4]);
      }
      if (j < best_j) {
        best_j = j, best = CcsoChoice{};
        best.scale_idx = sc, best.max_band_log2 = b;
        for (int band = 0; band < 1 << b; band++) best.offset[band << 4] = static_cast<int8_t>(kOffset[idx[band << 4]] * (sc + 1));
      }
    }
  const double zero_j = sse_per_bit * (1 + 2 + 3 + 1);
  std::vector<Acc> sat(static_cast<size_t>(kSupports) * 8 * (kBins + 1) * (kBins + 1));
  auto sat_at = [&](int f, int band, int i, int j) -> Acc& { return sat[((static_cast<size_t>(f) * 8 + band) * (kBins + 1) + i) * (kBins + 1) + j]; };
  for (int f = 0; f < kSupports; f++)
    for (int band = 0; band < 8; band++)
      for (int i = 1; i <= kBins; i++)
        for (int j = 1; j <= kBins; j++) {
          Acc a = at(f, band, i - 1, j - 1);
          a += sat_at(f, band, i - 1, j), a += sat_at(f, band, i, j - 1);
          const Acc& d = sat_at(f, band, i - 1, j - 1);
          a.sum -= d.sum, a.n -= d.n;
          sat_at(f, band, i, j) = a;
        }
  Acc cls[8][3][3];
  for (int f = 0; f < kSupports; f++)
    for (int sc = 0; sc < 4; sc++)
      for (int q = 0; q < 4; q++) {
        const int thr = quant_sz[sc][q];
        const int jt = static_cast<int>(std::find(kThr, kThr + 16, thr) - kThr);
        for (int e = 0; e < (thr ? 2 : 1); e++) {
          const int lo[3] = {0, 16 - jt, e ? kBins : 17 + jt}, hi[3] = {16 - jt, e ? kBins : 17 + jt, kBins};
          for (int band = 0; band < 8; band++)
            for (int c0 = 0; c0 < 3; c0++)
              for (int c1 = 0; c1 < 3; c1++) {
                Acc a = sat_at(f, band, hi[c0], hi[c1]);
                a += sat_at(f, band, lo[c0], lo[c1]);
                const Acc &x = sat_at(f, band, lo[c0], hi[c1]), &y = sat_at(f, band, hi[c0], lo[c1]);
                a.sum -= x.sum + y.sum, a.n -= x.n + y.n;
                cls[band][c0][c1] = a;
              }
          const int nd = e ? 2 : 3;
          for (int b = 0; b <= 3; b++) {
            double j = sse_per_bit * header_bits(false, thr > 0);
            for (int band = 0; band < 1 << b; band++)
              for (int d0 = 0; d0 < nd; d0++)
                for (int d1 = 0; d1 < nd; d1++) {
                  Acc a;
                  for (int k = band << (3 - b); k < (band + 1) << (3 - b); k++) a += cls[k][d0][d1];
                  j += best_offset(a, sc + 1, sse_per_bit, &idx[(band << 4) + (d0 << 2) + d1]);
                }
            if (j < best_j) {
              best_j = j, best = CcsoChoice{};
              best.bo_only = false;
              best.scale_idx = sc, best.quant_idx = q, best.ext_filter_support = f, best.edge_clf = e, best.max_band_log2 = b;
              for (int band = 0; band < 1 << b; band++)
                for (int d0 = 0; d0 < nd; d0++)
                  for (int d1 = 0; d1 < nd; d1++) {
                    const int k = (band << 4) + (d0 << 2) + d1;
                    best.offset[k] = static_cast<int8_t>(kOffset[idx[k]] * (sc + 1));
                  }
            }
          }
        }
      }
  best.gain = zero_j - best_j;
  return best;
}

bool same_choice(Ctx& c, const CcsoChoice& r, const CcsoChoice& g, const char* kase, int it) {
  if (!c.check_eq(r.bo_only, g.bo_only, kase, it) || !c.check_eq(r.scale_idx, g.scale_idx, kase, it) ||
      !c.check_eq(r.quant_idx, g.quant_idx, kase, it) || !c.check_eq(r.ext_filter_support, g.ext_filter_support, kase, it) ||
      !c.check_eq(r.edge_clf, g.edge_clf, kase, it) || !c.check_eq(r.max_band_log2, g.max_band_log2, kase, it))
    return false;
  return c.check_arr(r.offset, g.offset, CCSO_BAND_NUM * 16, 16, kase, it) && c.check_bits(r.gain, g.gain, kase, it);
}

template <class S>
void check_ccso_search_of(Ctx& c, const char* name, int bits) {
  if (!c.func(name)) return;
  for (int it = 0; it < c.iters(40); it++) {
    const int ssx = c.rng.range(0, 1), ssy = c.rng.range(0, 1);
    const int w = it < 4 ? 15 + it : c.rng.range(1, 140), h = c.rng.range(1, 48), pattern = it % kPatterns;
    const double spb = 1 + c.rng.unit() * 300;
    const Rng start = c.rng;
    CcsoChoice ref, got[2];
    for (int g = 0; g < 2; g++) {
      Rng r = start;
      LumaPlane l(r, w << ssx, h << ssy, bits, pattern, g ? 0xFFFF : 0);
      const int rs = w + r.range(0, 9), ss = w + r.range(0, 9);
      std::vector<uint16_t> rec(static_cast<size_t>(rs) * h);
      std::vector<S> src(static_cast<size_t>(ss) * h);
      const int mx = (1 << bits) - 1;
      for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
          const int v = l.at00[(y << ssy) * l.stride + (x << ssx)];
          rec[y * rs + x] = static_cast<uint16_t>(std::clamp(v + r.range(-12, 12), 0, mx));
          src[y * ss + x] = static_cast<S>(std::clamp(v + r.range(-12, 12), 0, mx));
        }
      const int threads = g ? 7 : 1;  // the counting tasks and the slices split differently: the sums must not care
      if (!g) ref = ccso_search_ref(l.at00, l.stride, rec.data(), rs, src.data(), ss, w, h, ssx, ssy, spb, bits);
      if constexpr (sizeof(S) == 1) got[g] = ccso_search(l.at00, l.stride, rec.data(), rs, src.data(), ss, w, h, ssx, ssy, spb, threads);
      else got[g] = ccso_search(l.at00, l.stride, rec.data(), rs, src.data(), ss, w, h, ssx, ssy, spb, threads, bits);
    }
    c.rng.next();
    if (!same_choice(c, ref, got[0], kPatternName[pattern], it) || !same_choice(c, ref, got[1], "overread_threads7", it)) return;
  }
}

void check_ccso(Ctx& c) {
  check_ccso_class(c);
  check_ccso_search_of<uint8_t>(c, "ccso_search_8", 8);
  check_ccso_search_of<uint16_t>(c, "ccso_search_16", 10);
}

// ---- transform.cpp fwd_1d (the forward 1D pass of fwd_transform / most_compact), against the scalar reference ----

void check_fwd_1d(Ctx& c) {
  if (!c.func("fwd_1d")) return;
  const char* kind_name[4] = {"dct2", "idt", "dst7", "dct8"};
  for (int kind = 0; kind < 4; kind++)
    for (const int n : {4, 8, 16, 32}) {
      if (n == 32 && kind >= 2) continue;  // ADST and FLIPADST: at most 16
      for (const int line : {4, 8, 16, 32})
        for (int it = 0; it < c.iters(12); it++) {
          // Inputs: int16 residuals, then wider intermediates (2^18 keeps every sum inside int: 32 x 90 x 2^18 < 2^31),
          // and the extremes of each.
          const int mode = it % 6, lim = mode < 3 ? 32767 : 1 << 18;
          const int shift = c.rng.range(1, 14);
          const int sz = n * line;
          Buf<int> src(sz, 8, c.rng.range(0, 15) * 4, 0x55555555);
          for (int i = 0; i < sz; i++) {
            const int r = c.rng.range(-lim, lim);
            src.p[i] = mode % 3 == 0 ? r : mode % 3 == 1 ? (r < 0 ? -lim - (mode < 3) : lim) : (i & 1 ? lim : -lim - (mode < 3));
          }
          Buf<int> ref(sz, 8, 0, 0x7A7A7A7A), got(sz, 8, c.rng.range(0, 15) * 4, 0x7A7A7A7A);
          celv2::kern::fwd_1d_c(src.p, ref.p, shift, line, n, kind);
          celv2::kern::fwd_1d_avx2(src.p, got.p, shift, line, n, kind);
          if (!c.check_arr(ref.p, got.p, sz, n, kind_name[kind], it) || !c.check_eq(true, got.guard_is(0x7A7A7A7A), "guard", it))
            return;
        }
    }
  {  // --bench: a 16-point DST7 pass over 16 vectors
    std::vector<int> src(16 * 16), dst(16 * 16);
    for (int& v : src) v = c.rng.range(-1023, 1023);
    c.bench([&] { celv2::kern::fwd_1d_c(src.data(), dst.data(), 2, 16, 16, 2); sink(dst[5]); },
            [&] { celv2::kern::fwd_1d_avx2(src.data(), dst.data(), 2, 16, 16, 2); sink(dst[5]); });
  }
}

// ---- residual.h residual16 (T4 U2: TileCoder's residual_of / tx partition residuals), against the scalar loop it replaced ----

template <class S>
void residual16_ref(const S* s, ptrdiff_t ss, const uint16_t* d, ptrdiff_t ds, int w, int h, int16_t* res) {
  for (int r = 0; r < h; r++)
    for (int c = 0; c < w; c++) res[r * w + c] = static_cast<int16_t>(s[r * ss + c] - d[r * ds + c]);
}

template <class S>
void check_residual16_of(Ctx& c, const char* name, int bits) {
  if (!c.func(name)) return;
  static const int sizes[] = {4, 8, 16, 32, 64};
  for (int it = 0; it < c.iters(1000); it++) {
    const int w = sizes[it % 5], h = sizes[(it / 5) % 5];
    const int ss = w + c.rng.range(0, 3) * 4, ds = w + c.rng.range(0, 3) * 4;
    const int ps = it % kPatterns, pd = (it / 7) % kPatterns, fs = c.rng.range(0, (1 << bits) - 1), fd = c.rng.range(0, (1 << bits) - 1);
    Buf<S> s(static_cast<size_t>(ss) * h, 64, c.rng.range(0, 31) * static_cast<int>(sizeof(S)), static_cast<S>(~S{0}));
    Buf<uint16_t> d(static_cast<size_t>(ds) * h, 64, c.rng.range(0, 31) * 2, 0xFFFF);
    for (int y = 0; y < h; y++)
      for (int x = 0; x < w; x++) {
        s.p[y * ss + x] = static_cast<S>(sample(c.rng, ps, bits, x + 2 * y, fs));
        d.p[y * ds + x] = static_cast<uint16_t>(sample(c.rng, pd, bits, 3 * x + y, fd));
      }
    Buf<int16_t> ref(static_cast<size_t>(w) * h, 16, 0, 0x5A5A), got(static_cast<size_t>(w) * h, 16, c.rng.range(0, 31) * 2, 0x5A5A);
    residual16_ref(s.p, ss, d.p, ds, w, h, ref.p);
    celv2::residual16(s.p, ss, d.p, ds, w, h, got.p);
    if (!c.check_arr(ref.p, got.p, w * h, w, kPatternName[ps], it) || !c.check_eq(true, got.guard_is(0x5A5A), "guard", it, w, h)) return;
    if (it == 18)  // 32x32
      c.bench([&] { residual16_ref(s.p, ss, d.p, ds, w, h, ref.p); sink(ref.p[7]); },
              [&] { celv2::residual16(s.p, ss, d.p, ds, w, h, got.p); sink(got.p[7]); });
  }
}

void check_residual16(Ctx& c) {
  check_residual16_of<uint8_t>(c, "residual16_8", 8);
  check_residual16_of<uint16_t>(c, "residual16_10", 10);
  check_residual16_of<uint16_t>(c, "residual16_16", 16);  // the full range: the int16 wrap
}

// ---- transform.cpp fwd_dct_avx2 (T4 U5), against a copy of the kernel before U5 (3c6f675): int16 converted into a
// buffer, then transposed; every 64-point pass computing all 64 outputs ----

namespace dct_ref {

constexpr int log2_of(int n) { return n <= 1 ? 0 : 1 + log2_of(n / 2); }

template <int N, int L = 0>
void dct_lanes(float* x, int lanes_rt, float* tmp) {
  const int lanes = L ? L : lanes_rt;
  if constexpr (N == 2) {
    const float f = kLeeTable[1][0];
    for (int l = 0; l < lanes; l++) {
      const float a = x[l], b = x[lanes + l];
      x[l] = a + b;
      x[lanes + l] = (a - b) * f;
    }
  } else {
    constexpr int h = N / 2;
    constexpr int lg = log2_of(N);
    const float* f = kLeeTable[lg].data();
    float* a = tmp;
    float* c = tmp + h * lanes;
    for (int i = 0; i < h; i++) {
      const float* p = x + i * lanes;
      const float* q = x + (N - 1 - i) * lanes;
      float* pa = a + i * lanes;
      float* pc = c + i * lanes;
      const float fi = f[i];
      for (int l = 0; l < lanes; l++) {
        pa[l] = p[l] + q[l];
        pc[l] = (p[l] - q[l]) * fi;
      }
    }
    float* const next = tmp + N * lanes;
    dct_lanes<h, L>(a, lanes, next);
    dct_lanes<h, L>(c, lanes, next);
    for (int m = 0; m < h; m++) {
      const float* pa = a + m * lanes;
      const float* c0 = c + m * lanes;
      float* e = x + 2 * m * lanes;
      float* o = e + lanes;
      for (int l = 0; l < lanes; l++) e[l] = pa[l];
      if (m + 1 < h) {
        const float* c1 = c0 + lanes;
        for (int l = 0; l < lanes; l++) o[l] = c0[l] + c1[l];
      } else {
        for (int l = 0; l < lanes; l++) o[l] = c0[l];
      }
    }
  }
}

template <int L>
void dct_lanes_n(float* x, int n, int lanes, float* tmp) {
  switch (n) {
    case 4: return dct_lanes<4, L>(x, lanes, tmp);
    case 8: return dct_lanes<8, L>(x, lanes, tmp);
    case 16: return dct_lanes<16, L>(x, lanes, tmp);
    case 32: return dct_lanes<32, L>(x, lanes, tmp);
    case 64: return dct_lanes<64, L>(x, lanes, tmp);
  }
}

void dct_lanes(float* x, int n, int lanes, float* tmp) {
  if (lanes == 4) return dct_lanes_n<4>(x, n, lanes, tmp);
  if (lanes == 8) return dct_lanes_n<8>(x, n, lanes, tmp);
  if (lanes == 16) return dct_lanes_n<16>(x, n, lanes, tmp);
  if (lanes == 32) return dct_lanes_n<32>(x, n, lanes, tmp);
  if (lanes == 64) return dct_lanes_n<64>(x, n, lanes, tmp);
  dct_lanes_n<0>(x, n, lanes, tmp);
}

void transpose8(const float* s, int src_stride, float* d, int dst_stride) {
  __m256 r[8], t[8];
  for (int i = 0; i < 8; i++) r[i] = _mm256_loadu_ps(s + i * src_stride);
  for (int i = 0; i < 8; i += 2) t[i] = _mm256_unpacklo_ps(r[i], r[i + 1]), t[i + 1] = _mm256_unpackhi_ps(r[i], r[i + 1]);
  for (int i = 0; i < 8; i += 4) {
    r[i] = _mm256_shuffle_ps(t[i], t[i + 2], 0x44), r[i + 1] = _mm256_shuffle_ps(t[i], t[i + 2], 0xee);
    r[i + 2] = _mm256_shuffle_ps(t[i + 1], t[i + 3], 0x44), r[i + 3] = _mm256_shuffle_ps(t[i + 1], t[i + 3], 0xee);
  }
  for (int i = 0; i < 4; i++) {
    _mm256_storeu_ps(d + i * dst_stride, _mm256_permute2f128_ps(r[i], r[i + 4], 0x20));
    _mm256_storeu_ps(d + (i + 4) * dst_stride, _mm256_permute2f128_ps(r[i], r[i + 4], 0x31));
  }
}

void transpose4(const float* s, int src_stride, float* d, int dst_stride) {
  __m128 r0 = _mm_loadu_ps(s), r1 = _mm_loadu_ps(s + src_stride), r2 = _mm_loadu_ps(s + 2 * src_stride),
         r3 = _mm_loadu_ps(s + 3 * src_stride);
  _MM_TRANSPOSE4_PS(r0, r1, r2, r3);
  _mm_storeu_ps(d, r0), _mm_storeu_ps(d + dst_stride, r1), _mm_storeu_ps(d + 2 * dst_stride, r2),
      _mm_storeu_ps(d + 3 * dst_stride, r3);
}

void transpose(const float* s, int src_stride, float* d, int dst_stride, int h, int w) {
  if (h % 8 == 0 && w % 8 == 0) {
    for (int r = 0; r < h; r += 8)
      for (int c = 0; c < w; c += 8) transpose8(s + r * src_stride + c, src_stride, d + c * dst_stride + r, dst_stride);
    return;
  }
  for (int r = 0; r < h; r += 4)
    for (int c = 0; c < w; c += 4) transpose4(s + r * src_stride + c, src_stride, d + c * dst_stride + r, dst_stride);
}

void fwd_dct(const int16_t* residual, int stride, TX_SIZE tx, double scale, tran_low_t* out) {
  const int w = tx_size_wide[tx], h = tx_size_high[tx];
  const int cw = w > 32 ? 32 : w, ch = h > 32 ? 32 : h;
  alignas(32) float rows[64 * 64];
  alignas(32) float tmp[2 * 64 * 64];
  float* const in = tmp;
  for (int y = 0; y < h; y++) {
    const int16_t* const r = residual + y * stride;
    float* const o = in + y * w;
    int x = 0;
    for (; x + 8 <= w; x += 8)
      _mm256_storeu_ps(o + x, _mm256_cvtepi32_ps(_mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(r + x)))));
    for (; x < w; x += 4)
      _mm_storeu_ps(o + x, _mm_cvtepi32_ps(_mm_cvtepi16_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(r + x)))));
  }
  transpose(in, w, rows, h, h, w);
  dct_lanes(rows, w, h, tmp);
  alignas(32) float cols[64 * 32];
  transpose(rows, h, cols, cw, cw, h);
  dct_lanes(cols, h, cw, tmp);
  alignas(32) float ku[32];
  ku[0] = static_cast<float>(std::sqrt(1.0 / w));
  for (int u = 1; u < cw; u++) ku[u] = static_cast<float>(std::sqrt(2.0 / w));
  const float kv0 = static_cast<float>(scale * std::sqrt(1.0 / h));
  const float kv = static_cast<float>(scale * std::sqrt(2.0 / h));
  for (int v = 0; v < ch; v++) {
    const float k = v ? kv : kv0;
    const float* const row = cols + v * cw;
    tran_low_t* const o = out + v * cw;
    int u = 0;
    for (; u + 8 <= cw; u += 8) {
      const __m256 x = _mm256_mul_ps(_mm256_mul_ps(_mm256_loadu_ps(row + u), _mm256_load_ps(ku + u)), _mm256_set1_ps(k));
      const __m256 half = _mm256_blendv_ps(_mm256_set1_ps(-0.5f), _mm256_set1_ps(0.5f), _mm256_cmp_ps(x, _mm256_setzero_ps(), _CMP_GE_OQ));
      _mm256_storeu_si256(reinterpret_cast<__m256i*>(o + u), _mm256_cvttps_epi32(_mm256_add_ps(x, half)));
    }
    for (; u < cw; u++) {
      const float x = row[u] * ku[u] * k;
      o[u] = static_cast<tran_low_t>(x + (x >= 0 ? 0.5f : -0.5f));
    }
  }
}

}  // namespace dct_ref

void check_fwd_dct(Ctx& c) {
  if (!c.func("fwd_dct")) return;
  for (int t = 0; t < TX_SIZES_ALL; t++) {
    const TX_SIZE tx = static_cast<TX_SIZE>(t);
    const int w = tx_size_wide[tx], h = tx_size_high[tx], n = std::min(w, 32) * std::min(h, 32);
    for (int it = 0; it < c.iters(40); it++) {
      // residuals: uniform of 9 / 11 / 16 bits, the extremes, alternating extremes, flat, sparse
      const int mode = it % 7, lim = mode == 0 ? 255 : mode == 1 ? 1023 : 32767;
      const int stride = w + c.rng.range(0, 3) * 4;
      Buf<int16_t> res(static_cast<size_t>(stride) * h, 16, c.rng.range(0, 31) * 2, 0x7777);
      const int flat = c.rng.range(-lim, lim);
      for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
          const int r = c.rng.range(-lim, lim);
          res.p[y * stride + x] = static_cast<int16_t>(mode < 3 ? r : mode == 3 ? (r < 0 ? -32768 : 32767)
                                                       : mode == 4 ? ((x + y) & 1 ? 32767 : -32768) : mode == 5 ? flat
                                                       : (c.rng.range(0, 15) ? 0 : r));
        }
      const double scale = 0.5 + 8 * c.rng.unit();
      Buf<tran_low_t> ref(n, 8, 0, 0x5A5A5A5A), got(n, 8, c.rng.range(0, 15) * 4, 0x5A5A5A5A);
      dct_ref::fwd_dct(res.p, stride, tx, scale, ref.p);
      fwd_dct_avx2(res.p, stride, tx, scale, got.p);
      if (!c.check_arr(ref.p, got.p, n, std::min(w, 32), "coeff", it) || !c.check_eq(true, got.guard_is(0x5A5A5A5A), "guard", it, w, h))
        return;
    }
  }
}

void check_fwd_dct_bench(Ctx& c) {  // --bench sizes, each also checked once
  const struct {
    const char* name;
    TX_SIZE tx;
  } sizes[] = {{"fwd_dct_8x8", TX_8X8}, {"fwd_dct_32x32", TX_32X32}, {"fwd_dct_64x64", TX_64X64}};
  for (const auto& s : sizes) {
    if (!c.func(s.name)) continue;
    const int w = tx_size_wide[s.tx], h = tx_size_high[s.tx];
    std::vector<int16_t> res(w * h);
    std::vector<tran_low_t> ref(1024), got(1024);
    for (auto& v : res) v = static_cast<int16_t>(c.rng.range(-255, 255));
    dct_ref::fwd_dct(res.data(), w, s.tx, 1.0, ref.data());
    fwd_dct_avx2(res.data(), w, s.tx, 1.0, got.data());
    if (!c.check_arr(ref.data(), got.data(), 1024, 32, "coeff", 0)) continue;
    c.bench([&] { dct_ref::fwd_dct(res.data(), w, s.tx, 1.0, ref.data()); sink(ref[3]); },
            [&] { fwd_dct_avx2(res.data(), w, s.tx, 1.0, got.data()); sink(got[3]); });
  }
}

}  // namespace

const std::vector<Group> kGroups = {
    {"tpl", check_tpl}, {"cdef", check_cdef}, {"satd", check_satd}, {"block_sse", check_block_sse}, {"tcq", check_tcq}, {"ccso", check_ccso}, {"transform", check_fwd_1d},
    {"residual", check_residual16},
    {"dct", [](Ctx& c) { check_fwd_dct(c), check_fwd_dct_bench(c); }},
};

}  // namespace checkasm

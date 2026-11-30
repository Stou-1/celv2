// C17 step 2a (docs/superpowers/specs/2026-11-14-c17-step2-gpu-scoring-design.md): rdi::quant_cost_carried(), the
// TCQ Viterbi without traceback that the GPU will run, against rdi::quant_cost() on every record of the transform
// dumps (CELV2_TX_DUMP: fwd_dct() + dropped_energy() as tx_cost_uncached()), --rd-zero on and off, and on synthetic
// sets of the rare cases (ties, int16 levels, the dq clamp, all zero, past the bounds: the flag). Also
// dropped_energy() against rdi::dropped_fp64(), the GPU's fp64 form. Exit 1 on any difference.
// Step 2b (gpu): c17_tcq.slang on a GPU, c17_lee's transform into a coefficient buffer, the dropped energy in fp64 and
// both forms of the carried Viterbi, (d, bits) of every record against fwd_dct() + dropped_energy() + quant_cost(),
// --rd-zero on and off; the synthetic sets straight into the coefficient buffer, the flag compared too. Then each
// kernel's time per size, projected to ms a frame from <dump>.counts as c17_lee (every call: the GPU has no memo).
// usage: c17_tcq cpu <dump>...
//        c17_tcq gpu <dump> <frames> [device index] [rounds]
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "core/rd_int.h"
#include "core/rd_pass.h"
#include "core/transform.h"
#include "vk/vk_context.h"
#include "vk_shaders/c17_drop.h"
#include "vk_shaders/c17_lee.h"
#include "vk_shaders/c17_tcq_inv.h"
#include "vk_shaders/c17_tcq_lane.h"

extern "C" {
#include "av2/common/common_data.h"
#include "av2/common/idct.h"
#include "av2/common/scan.h"
}

namespace rdi = celv2::rdi;

namespace {

struct Rec {
  int t, tcq, qindex;
  double scale;
  size_t at;
};

bool load(const char* path, std::vector<int16_t>& pool, std::vector<Rec>& recs) {
  FILE* f = std::fopen(path, "rb");
  if (!f) return std::perror(path), false;
  for (;;) {
    uint8_t head[2];
    int16_t q;
    double sc;
    if (std::fread(head, 1, 2, f) != 2 || std::fread(&q, 2, 1, f) != 1 || std::fread(&sc, 8, 1, f) != 1) break;
    const int n = tx_size_wide[head[0]] * tx_size_high[head[0]];
    const size_t at = pool.size();
    pool.resize(at + n);
    if (std::fread(pool.data() + at, 2, n, f) != static_cast<size_t>(n)) break;
    recs.push_back({head[0], head[1], q, sc, at});
  }
  std::fclose(f);
  return true;
}

int coeffs_of(int t) { return std::min(int{tx_size_wide[t]}, 32) * std::min(int{tx_size_high[t]}, 32); }

// tx_cost_uncached()'s coefficients and dropped energy of a record.
int64_t transform(const int16_t* res, int t, double scale, int32_t* coeff) {
  fwd_dct(res, tx_size_wide[t], static_cast<TX_SIZE>(t), scale, coeff);
  return rd_dropped_energy(res, tx_size_wide[t], static_cast<TX_SIZE>(t), scale, coeff);
}

uint64_t g_rng = 0x2545f4914f6cdd1dull;
uint64_t next64() {
  g_rng ^= g_rng << 13, g_rng ^= g_rng >> 7, g_rng ^= g_rng << 17;
  return g_rng;
}
int rnd(int lo, int hi) { return lo + static_cast<int>(next64() % static_cast<uint64_t>(hi - lo + 1)); }  // [lo, hi]

// A synthetic input of the Viterbi: coefficients in AVM's layout (1024 a set, as the GPU's buffer), a dropped energy.
struct Syn {
  int t, qindex;
  int64_t dropped;
  bool past;  // a coefficient past the bounds: the flag must be set
  int32_t c[1024];
};

// Coefficient units of one quantizer step: X = |c| << (4 + txs) is 2 dqv a step.
int step_of(int t, int qindex) {
  return std::max(1, (2 * rdi::tcq_params(qindex).dqv) >> (4 + av2_get_tx_scale(static_cast<TX_SIZE>(t))));
}
int bound_of(int t) { return 1 << (20 - av2_get_tx_scale(static_cast<TX_SIZE>(t))); }  // the least |c| flagged
int sgn() { return (next64() & 1) ? -1 : 1; }

// The sets of section 1's proof (the kinds in order; each kind with every size 4x4 to 64x64 at most 2:1).
std::vector<Syn> synthetic() {
  std::vector<Syn> out;
  auto add = [&](int t, int qindex, bool past) -> Syn& {
    out.emplace_back();
    Syn& s = out.back();
    std::memset(&s, 0, sizeof s);
    s.t = t, s.qindex = qindex, s.past = past;
    s.dropped = (t == TX_64X64 || t == TX_32X64 || t == TX_64X32) && (next64() & 1) ? rnd(0, 1 << 30) : 0;
    return s;
  };
  for (int t = 0; t <= TX_64X32; t++) {
    const int n = coeffs_of(t), lim = bound_of(t) - 1;
    for (int i = 0; i < 400; i++) {  // a few steps, sparse to dense: ties, the second even, level 1 at c == 0
      const int qi = rnd(0, 255), st = step_of(t, qi), dens = rnd(1, 100), mag = rnd(1, 6);
      Syn& s = add(t, qi, false);
      for (int p = 0; p < n; p++)
        if (rnd(1, 100) <= dens) s.c[p] = sgn() * rnd(0, mag * st);
    }
    for (int i = 0; i < 200; i++) {  // one or a few magnitudes repeated: equal path sums (ties)
      const int qi = rnd(0, 255), st = step_of(t, qi);
      const int m[3] = {rnd(0, 3 * st), rnd(0, 3 * st), rnd(0, 3 * st)};
      const int kinds = rnd(1, 3), dens = rnd(5, 100);
      Syn& s = add(t, qi, false);
      for (int p = 0; p < n; p++)
        if (rnd(1, 100) <= dens) s.c[p] = sgn() * m[rnd(0, kinds - 1)];
    }
    for (int i = 0; i < 100; i++) {  // at the first level's threshold
      const int qi = rnd(0, 255), sh = 4 + av2_get_tx_scale(static_cast<TX_SIZE>(t));
      const int at = static_cast<int>((rdi::tcq_params(qi).first + (1 << sh) - 1) >> sh);
      Syn& s = add(t, qi, false);
      for (int p = 0; p < n; p++)
        if (rnd(1, 4) == 1) s.c[p] = sgn() * std::max(0, at + rnd(-1, 1));
    }
    for (int qi = 0; qi <= 3; qi++)  // int16 levels at qindex 0-3: 32767, 32768, 65535, 65536 and the clamps
      for (int i = 0; i < 40; i++) {
        const int sh = 4 + av2_get_tx_scale(static_cast<TX_SIZE>(t)), dqv = rdi::tcq_params(qi).dqv;
        const int ls[] = {32767, 32768, 32769, 65535, 65536, 65537, 98304, rdi::tcq_params(qi).maxl_tcq};
        Syn& s = add(t, qi, false);
        for (int p = 0; p < n; p++) {
          if (rnd(1, 3) != 1) continue;
          const int k = rnd(0, 9);
          const int64_t x = k < 8 ? (2 * static_cast<int64_t>(ls[k]) * dqv + rnd(-2 * dqv, 2 * dqv)) >> sh
                            : k == 8 ? lim : lim - rnd(0, 4096);
          s.c[p] = sgn() * static_cast<int>(std::clamp<int64_t>(x, 0, lim));
        }
      }
    for (int i = 0; i < 100; i++) {  // large coefficients: the dq clamp on both signs, the maxl clamp
      const int qi = rnd(0, 255);
      Syn& s = add(t, qi, false);
      for (int p = 0; p < n; p++)
        if (rnd(1, 3) == 1) s.c[p] = sgn() * rnd(0, lim);
    }
    for (int i = 0; i < 20; i++) {  // eob 0: all below the first level
      const int qi = rnd(0, 255), sh = 4 + av2_get_tx_scale(static_cast<TX_SIZE>(t));
      const int below = static_cast<int>((rdi::tcq_params(qi).first - 1) >> sh);
      Syn& s = add(t, qi, false);
      for (int p = 0; p < n; p++) s.c[p] = sgn() * rnd(0, below);
    }
    for (int i = 0; i < 40; i++) {  // eob 1: the DC alone
      const int qi = rnd(0, 255), st = step_of(t, qi);
      add(t, qi, false).c[0] = sgn() * rnd(0, 4 * st);
    }
    for (int i = 0; i < 40; i++) {  // past the bounds: one coefficient at or beyond 2^(20 - txs)
      const int qi = rnd(0, 255), st = step_of(t, qi);
      Syn& s = add(t, qi, true);
      for (int p = 0; p < n; p++)
        if (rnd(1, 4) == 1) s.c[p] = sgn() * rnd(0, 3 * st);
      const int k = i % 5;
      s.c[rnd(0, n - 1)] = k == 0 ? lim + 1 : k == 1 ? -(lim + 1) : k == 2 ? INT32_MIN : k == 3 ? INT32_MAX : sgn() * rnd(lim + 1, 1 << 28);
    }
  }
  // An exact tie between all zero and the levels (--rd-zero), constructed: one coefficient X at scan position e - 1,
  // zeros below it, its level l (Q0) against all zero: 1024 l dqv (X - l dqv) = lam (eb[e] + lb(l) + (e - 1) lb(0) -
  // 512). Each solution is kept when the carried form confirms the tie (the levels may also not be the optimum).
  for (int t : {TX_4X4, TX_8X8, TX_16X32, TX_32X32, TX_64X64}) {
    const SCAN_ORDER* const so = get_scan(static_cast<TX_SIZE>(t), DCT_DCT);
    const int sh = 4 + av2_get_tx_scale(static_cast<TX_SIZE>(t)), n = coeffs_of(t);
    for (int qi = 0; qi < 256; qi++) {
      const rdi::TcqParams q = rdi::tcq_params(qi);
      for (int e = 1; e <= n; e++)
        for (int l = 1; l <= 4; l++) {
          const int64_t k = rdi::eob_bits512(e) + rdi::level_bits512(l) + (e - 1) * rdi::level_bits512(0) - 512;
          const int64_t m = 1024 * static_cast<int64_t>(l) * q.dqv;
          if ((q.lam_tcq * k) % m) continue;
          const int64_t x = l * static_cast<int64_t>(q.dqv) + q.lam_tcq * k / m;
          if (x % (int64_t{1} << sh) || x < q.first || (x >> sh) >= bound_of(t)) continue;
          alignas(32) int32_t c[1024] = {};
          c[so->scan[e - 1]] = static_cast<int32_t>(x >> sh);
          bool flag;
          rdi::CarriedHits h;
          rdi::quant_cost_carried(c, 0, static_cast<TX_SIZE>(t), qi, true, &flag, &h);
          if (h.zero_tie) std::memcpy(add(t, qi, false).c, c, sizeof c);
        }
    }
  }
  return out;
}

// The rare cases a set reached, from quant_cost()'s levels and dq and the carried form's counters.
struct Cover {
  rdi::CarriedHits h;
  int64_t c0_level1 = 0, dq_max = 0, dq_min = 0, l16_flip = 0, l32768 = 0, end0 = 0, end1 = 0, flags = 0;
  void note(const int32_t* c, const int32_t* lv, const int32_t* dq, int n) {
    int nz = 0;
    for (int p = 0; p < n; p++) {
      nz += lv[p] != 0;
      c0_level1 += c[p] == 0 && lv[p] != 0;
      dq_max += dq[p] == 32767, dq_min += dq[p] == -32768;
      l16_flip += c[p] != 0 && lv[p] != 0 && ((c[p] < 0) != (lv[p] < 0));
      l32768 += std::abs(lv[p]) >= 32767;
    }
    end0 += nz == 0, end1 += nz == 1 && lv[0] != 0;  // scan position 0 is the DC
  }
};

// One input both ways; returns 1 on a difference (printed).
int check(const int32_t* c, int64_t dropped, int t, int qindex, bool rd_zero, bool past, Cover* cov, const char* what) {
  bool flag;
  const rdi::TxCost k = rdi::quant_cost_carried(c, dropped, static_cast<TX_SIZE>(t), qindex, rd_zero, &flag, cov ? &cov->h : nullptr);
  if (past || flag) {
    if (cov) cov->flags += flag;
    if (flag == past) return 0;
    std::printf("%s: t %d qindex %d rd_zero %d: flag %d, expected %d\n", what, t, qindex, rd_zero, flag, past);
    return 1;
  }
  int32_t lv[1024], dq[1024];
  const rdi::TxCost r = rdi::quant_cost(c, dropped, static_cast<TX_SIZE>(t), qindex, true, rd_zero, lv, dq);
  if (cov) cov->note(c, lv, dq, coeffs_of(t));
  if (k.d == r.d && k.bits == r.bits) return 0;
  std::printf("%s: t %d qindex %d rd_zero %d: carried (%lld, %lld), quant_cost (%lld, %lld)\n", what, t, qindex, rd_zero,
              static_cast<long long>(k.d), static_cast<long long>(k.bits), static_cast<long long>(r.d),
              static_cast<long long>(r.bits));
  return 1;
}

int cpu(int argc, char** argv) {
  long long bad = 0;
  for (int a = 2; a < argc; a++) {
    std::vector<int16_t> pool;
    std::vector<Rec> recs;
    if (!load(argv[a], pool, recs)) return 1;
    long long diff[2] = {}, notcq = 0, drop_n = 0, drop_bad = 0;
    for (const Rec& r : recs) {
      if (!r.tcq) {
        notcq++;
        continue;
      }
      alignas(32) int32_t c[1024];
      const int16_t* res = pool.data() + r.at;
      const int64_t dropped = transform(res, r.t, r.scale, c);
      if (tx_size_wide[r.t] == 64 || tx_size_high[r.t] == 64) {
        int64_t all = 0, kept = 0;
        for (int i = 0; i < tx_size_wide[r.t] * tx_size_high[r.t]; i++) all += res[i] * res[i];
        for (int i = 0; i < coeffs_of(r.t); i++) kept += static_cast<int64_t>(c[i]) * c[i];
        drop_n++, drop_bad += rdi::dropped_fp64(all, kept, r.scale) != dropped;
      }
      for (int z = 0; z < 2; z++) diff[z] += check(c, dropped, r.t, r.qindex, z == 0, false, nullptr, argv[a]);
    }
    std::printf("%s: %zu records (%lld without TCQ, skipped): carried against quant_cost(), different rd_zero 1: %lld, "
                "rd_zero 0: %lld (a flag counts as one); dropped energy against dropped_fp64() on %lld 64-point records: %lld "
                "different\n",
                argv[a], recs.size(), notcq, diff[0], diff[1], drop_n, drop_bad);
    bad += diff[0] + diff[1] + drop_bad;
  }

  // dropped_energy() against its fp64 form on random residuals of the three 64-point sizes.
  long long drop_bad = 0, drop_n = 0;
  for (int i = 0; i < 60000; i++) {
    const int t = i % 3 == 0 ? TX_64X64 : i % 3 == 1 ? TX_32X64 : TX_64X32, w = tx_size_wide[t], h = tx_size_high[t];
    const double scale = 0.25 + (next64() % 1000000) / 250000.0;
    const int r = i % 4 == 0 ? 255 : i % 4 == 1 ? 8 : i % 4 == 2 ? 64 : 1;
    static int16_t res[4096];
    for (int k = 0; k < w * h; k++) res[k] = static_cast<int16_t>(rnd(-r, r));
    alignas(32) int32_t c[1024];
    const int64_t d = transform(res, t, scale, c);
    int64_t all = 0, kept = 0;
    for (int k = 0; k < w * h; k++) all += res[k] * res[k];
    for (int k = 0; k < coeffs_of(t); k++) kept += static_cast<int64_t>(c[k]) * c[k];
    drop_n++, drop_bad += rdi::dropped_fp64(all, kept, scale) != d;
  }
  std::printf("dropped energy, random residuals: %lld, different %lld\n", drop_n, drop_bad);
  bad += drop_bad;

  const std::vector<Syn> syn = synthetic();
  Cover cov;
  long long sbad = 0, past = 0;
  for (const Syn& s : syn) {
    past += s.past;
    for (int z = 0; z < 2; z++) sbad += check(s.c, s.dropped, s.t, s.qindex, z == 0, s.past, &cov, "synthetic");
  }
  std::printf("synthetic: %zu sets (%lld past the bounds) x rd_zero 1, 0: %lld different\n", syn.size(), past, sbad);
  std::printf("  reached: ties %lld / %lld (side 0 / 1), second even %lld, restarts %lld, all zero won %lld, tied %lld,\n"
              "  level 1 at c == 0 %lld, dq at 32767 %lld, at -32768 %lld, int16 sign flips %lld, |level| >= 32767 %lld,\n"
              "  no level %lld, the DC alone %lld, flags %lld\n",
              static_cast<long long>(cov.h.tie[0]), static_cast<long long>(cov.h.tie[1]),
              static_cast<long long>(cov.h.second_even), static_cast<long long>(cov.h.restart),
              static_cast<long long>(cov.h.zero_win), static_cast<long long>(cov.h.zero_tie), cov.c0_level1, cov.dq_max,
              cov.dq_min, cov.l16_flip, cov.l32768, cov.end0, cov.end1, cov.flags);
  bad += sbad;
  const int64_t reached[] = {cov.h.tie[0], cov.h.tie[1], cov.h.second_even, cov.h.restart, cov.h.zero_win, cov.h.zero_tie,
                             cov.c0_level1, cov.dq_max, cov.dq_min, cov.l16_flip, cov.l32768, cov.end0, cov.end1, cov.flags};
  if (std::count(std::begin(reached), std::end(reached), 0)) std::printf("a case was not reached\n"), bad++;
  std::printf(bad ? "FAIL\n" : "PASS\n");
  return bad ? 1 : 0;
}

// --- step 2b: the GPU ---

struct Block {  // c17_lee.slang's
  int at;
  float kv0, kv;
  int pad;
};
struct LeePush {
  uint64_t res, blocks, out;
  int n, gx, w, h, cw, ch;
  float ku0, ku1;
};
static_assert(sizeof(LeePush) == 56);
struct DropPush {
  uint64_t res, blocks, coeff, scale, dropped;
  int n_items, gx, wh, n;
};
static_assert(sizeof(DropPush) == 56);
struct TcqPush {
  uint64_t coeff, dropped, qindex, q, lb, eb, scan, out;
  int n_items, gx, n, txs, rd_zero, pad;
};
static_assert(sizeof(TcqPush) == 88);
struct GOut {
  int64_t d;
  int32_t bits, flag;
};
static_assert(sizeof(rdi::TcqParams) == 24);

namespace vk = celv2::vk;

// The tables of section 1, one buffer: per qindex (dqv, maxl, lam, first), the levels' bits, the end of block's, the
// scans of sizes 0-12.
struct Tables {
  vk::Buffer buf;
  uint64_t q = 0, lb = 0, eb = 0, scan[TX_64X32 + 1] = {};
};
Tables tables(vk::Context& ctx) {
  std::vector<uint8_t> blob;
  auto put = [&](const void* p, size_t n) {
    const size_t at = (blob.size() + 15) & ~size_t{15};
    blob.resize(at + n);
    std::memcpy(blob.data() + at, p, n);
    return at;
  };
  std::vector<rdi::TcqParams> q(256);
  int maxl = 32768;
  for (int i = 0; i < 256; i++) q[i] = rdi::tcq_params(i), maxl = std::max(maxl, int{q[i].maxl_tcq});
  std::vector<int32_t> lb(maxl + 1), eb(1025);
  for (int l = 0; l <= maxl; l++) lb[l] = static_cast<int32_t>(rdi::level_bits512(l));
  for (int e = 0; e <= 1024; e++) eb[e] = static_cast<int32_t>(rdi::eob_bits512(e));
  Tables t;
  const size_t oq = put(q.data(), q.size() * sizeof q[0]), olb = put(lb.data(), lb.size() * 4), oeb = put(eb.data(), eb.size() * 4);
  size_t os[TX_64X32 + 1];
  for (int s = 0; s <= TX_64X32; s++) {
    const SCAN_ORDER* const so = get_scan(static_cast<TX_SIZE>(s), DCT_DCT);
    std::vector<int32_t> sc(so->scan, so->scan + coeffs_of(s));
    os[s] = put(sc.data(), sc.size() * 4);
  }
  t.buf = ctx.buffer(blob.size());
  ctx.upload(t.buf, blob.data(), blob.size());
  t.q = t.buf.addr + oq, t.lb = t.buf.addr + olb, t.eb = t.buf.addr + oeb;
  for (int s = 0; s <= TX_64X32; s++) t.scan[s] = t.buf.addr + os[s];
  return t;
}

struct Kernels {
  vk::Kernel lee, drop, inv, lane;
  bool fp64;
};

void groups(int g, int* gx, int* gy) { *gx = std::max(1, std::min(g, 65535)), *gy = (g + *gx - 1) / *gx; }

// The tcq kernels on items already in coeff / dropped / qindex: the results of rd_zero z and form f (0: invocation, 1:
// lane).
std::vector<GOut> run_tcq(vk::Context& ctx, const Kernels& k, const Tables& tb, int t, int n_items, const vk::Buffer& coeff,
                          const vk::Buffer& dropped, const vk::Buffer& qindex, const vk::Buffer& out, int z, int f,
                          TcqPush* used) {
  int gx, gy;
  groups((n_items + (f ? 7 : 63)) / (f ? 8 : 64), &gx, &gy);
  TcqPush p{coeff.addr, dropped.addr, qindex.addr, tb.q, tb.lb, tb.eb, tb.scan[t], out.addr, n_items, gx, coeffs_of(t),
            av2_get_tx_scale(static_cast<TX_SIZE>(t)), z, 0};
  ctx.dispatch(f ? k.lane : k.inv, &p, gx, gy);
  std::vector<GOut> o(n_items);
  ctx.download(o.data(), out, o.size() * sizeof(GOut));
  if (used) *used = p;
  return o;
}

// The best of `rounds` batches of 4 dispatches, in us a dispatch.
double time_of(vk::Context& ctx, const vk::Kernel& k, const void* push, int gx, int gy, int rounds) {
  double best = 1e300;
  for (int r = 0; r < rounds; r++) {
    const auto t0 = std::chrono::steady_clock::now();
    ctx.begin_batch();
    for (int i = 0; i < 4; i++) ctx.dispatch(k, push, gx, gy);
    ctx.wait(ctx.submit());
    best = std::min(best, std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 4);
  }
  return best;
}

int gpu(int argc, char** argv) {
  if (argc < 4) return std::fprintf(stderr, "usage: c17_tcq gpu <dump> <frames> [device index] [rounds]\n"), 2;
  const int frames = std::atoi(argv[3]);
  const int dev = argc > 4 ? std::atoi(argv[4]) : 0;
  const int rounds = argc > 5 ? std::atoi(argv[5]) : 5;
  std::vector<int16_t> pool;
  std::vector<Rec> recs;
  if (!load(argv[2], pool, recs)) return 1;
  unsigned long long calls[TX_SIZES_ALL] = {};
  if (FILE* c = std::fopen((std::string(argv[2]) + ".counts").c_str(), "r")) {
    unsigned every;
    if (std::fscanf(c, "every %u", &every) == 1) {
      int t;
      unsigned long long a, b;
      while (std::fscanf(c, "%d %llu %llu", &t, &a, &b) == 3) calls[t] = a;
    }
    std::fclose(c);
  }
  if (pool.size() >= (1ull << 31)) return std::fprintf(stderr, "dump too large\n"), 1;

  vk::Context ctx(dev);
  Kernels k{ctx.kernel(kSpv_c17_lee, sizeof(LeePush)), {}, ctx.kernel(kSpv_c17_tcq_inv, sizeof(TcqPush)),
            ctx.kernel(kSpv_c17_tcq_lane, sizeof(TcqPush), 32), ctx.has_fp64()};
  if (k.fp64) k.drop = ctx.kernel(kSpv_c17_drop, sizeof(DropPush));
  k.lee.name = "lee", k.drop.name = "drop", k.inv.name = "tcq inv", k.lane.name = "tcq lane";
  std::printf("device %d: %s, shaderFloat64 %s: %zu records, %d frames\n", dev, ctx.name().c_str(), k.fp64 ? "on" : "off (dropped energy from the CPU)",
              recs.size(), frames);
  Tables tb = tables(ctx);
  vk::Buffer res = ctx.buffer(pool.size() * 2);
  ctx.upload(res, pool.data(), pool.size() * 2);

  std::printf("%-8s %8s %10s %9s %9s %9s %9s %10s %10s\n", "size", "blocks", "calls/f", "lee ms/f", "drop ms/f",
              "inv ms/f", "lane ms/f", "diff inv", "diff lane");
  double tot[4] = {};
  long long bad = 0, compared = 0, bad_form[2] = {};
  for (int t = 0; t < TX_SIZES_ALL; t++) {
    std::vector<const Rec*> rs;
    for (const Rec& r : recs)
      if (r.t == t && r.tcq) rs.push_back(&r);
    if (rs.empty()) continue;
    const TX_SIZE tx = static_cast<TX_SIZE>(t);
    const int w = tx_size_wide[tx], h = tx_size_high[tx], cw = std::min(w, 32), ch = std::min(h, 32);
    const int n = static_cast<int>(rs.size());
    const bool big = w == 64 || h == 64;
    std::vector<Block> blocks(n);
    std::vector<int32_t> qi(n);
    std::vector<double> scale(n);
    std::vector<int64_t> cdrop(n);
    std::vector<rdi::TxCost> ref[2] = {std::vector<rdi::TxCost>(n), std::vector<rdi::TxCost>(n)};
    for (int i = 0; i < n; i++) {
      const Rec& r = *rs[i];
      blocks[i] = {static_cast<int>(r.at), static_cast<float>(r.scale * std::sqrt(1.0 / h)), static_cast<float>(r.scale * std::sqrt(2.0 / h)), 0};
      qi[i] = r.qindex, scale[i] = r.scale;
      alignas(32) int32_t c[1024];
      cdrop[i] = transform(pool.data() + r.at, t, r.scale, c);
      for (int z = 0; z < 2; z++) ref[z][i] = rdi::quant_cost(c, cdrop[i], tx, r.qindex, true, z == 0);
    }
    vk::Buffer bb = ctx.buffer(n * sizeof(Block)), coeff = ctx.buffer(size_t(n) * 4096), dropped = ctx.buffer(n * 8);
    vk::Buffer qb = ctx.buffer(n * 4), sb = ctx.buffer(n * 8), out = ctx.buffer(n * sizeof(GOut));
    ctx.upload(bb, blocks.data(), n * sizeof(Block)), ctx.upload(qb, qi.data(), n * 4), ctx.upload(sb, scale.data(), n * 8);
    int gx, gy;
    groups(n, &gx, &gy);
    const LeePush lp{res.addr, bb.addr, coeff.addr, n, gx, w, h, cw, ch, static_cast<float>(std::sqrt(1.0 / w)),
                     static_cast<float>(std::sqrt(2.0 / w))};
    ctx.dispatch(k.lee, &lp, gx, gy);
    const DropPush dp{res.addr, bb.addr, coeff.addr, sb.addr, dropped.addr, n, gx, w * h, cw * ch};
    if (big && k.fp64) ctx.dispatch(k.drop, &dp, gx, gy);
    else ctx.upload(dropped, big ? cdrop.data() : std::vector<int64_t>(n).data(), n * 8);
    long long d[2] = {};
    TcqPush tp[2];
    for (int z = 0; z < 2; z++)
      for (int f = 0; f < 2; f++) {
        const std::vector<GOut> o = run_tcq(ctx, k, tb, t, n, coeff, dropped, qb, out, z == 0, f, &tp[f]);
        for (int i = 0; i < n; i++) {
          const bool diff = o[i].flag || o[i].d != ref[z][i].d || o[i].bits != ref[z][i].bits;
          if (diff && d[f] < 5)
            std::printf("  t %d record %d qindex %d rd_zero %d form %d: gpu (%lld, %d, flag %d), cpu (%lld, %lld)\n", t, i,
                        qi[i], z == 0, f, static_cast<long long>(o[i].d), o[i].bits, o[i].flag,
                        static_cast<long long>(ref[z][i].d), static_cast<long long>(ref[z][i].bits));
          d[f] += diff;
        }
        compared += n;
      }
    bad += d[0] + d[1], bad_form[0] += d[0], bad_form[1] += d[1];
    // Times at --rd-zero 1 (the dumps' --tune animation), tp[] from the last round (rd_zero 0): set it back.
    tp[0].rd_zero = tp[1].rd_zero = 1;
    const double per_frame = frames ? static_cast<double>(calls[t]) / frames : 0;
    double ms[4] = {time_of(ctx, k.lee, &lp, gx, gy, rounds), big && k.fp64 ? time_of(ctx, k.drop, &dp, gx, gy, rounds) : 0, 0, 0};
    for (int f = 0; f < 2; f++) {
      int tx_, ty_;
      groups((n + (f ? 7 : 63)) / (f ? 8 : 64), &tx_, &ty_);
      ms[2 + f] = time_of(ctx, f ? k.lane : k.inv, &tp[f], tx_, ty_, rounds);
    }
    for (int i = 0; i < 4; i++) ms[i] = ms[i] / n * per_frame / 1e3, tot[i] += ms[i];
    std::printf("%2dx%-5d %8d %10.0f %9.2f %9.2f %9.2f %9.2f %10lld %10lld\n", w, h, n, per_frame, ms[0], ms[1], ms[2],
                ms[3], d[0], d[1]);
    ctx.free(bb), ctx.free(coeff), ctx.free(dropped), ctx.free(qb), ctx.free(sb), ctx.free(out);
  }
  std::printf("records x rd_zero x form compared %lld, different %lld (inv %lld, lane %lld)\n", compared, bad,
              bad_form[0], bad_form[1]);
  std::printf("total GPU ms a frame (every call): lee %.1f, drop %.2f, tcq inv %.1f, tcq lane %.1f; RD kernels with inv "
              "%.1f, with lane %.1f\n",
              tot[0], tot[1], tot[2], tot[3], tot[0] + tot[1] + tot[2], tot[0] + tot[1] + tot[3]);

  // The synthetic sets, straight into the coefficient buffer.
  const std::vector<Syn> syn = synthetic();
  long long sbad = 0, scmp = 0, sflags = 0;
  for (int t = 0; t <= TX_64X32; t++) {
    std::vector<const Syn*> ss;
    for (const Syn& s : syn)
      if (s.t == t) ss.push_back(&s);
    if (ss.empty()) continue;
    const int n = static_cast<int>(ss.size());
    std::vector<int32_t> c(size_t(n) * 1024), qi(n);
    std::vector<int64_t> dr(n);
    for (int i = 0; i < n; i++) std::memcpy(&c[size_t(i) * 1024], ss[i]->c, 4096), qi[i] = ss[i]->qindex, dr[i] = ss[i]->dropped;
    vk::Buffer coeff = ctx.buffer(c.size() * 4), dropped = ctx.buffer(n * 8), qb = ctx.buffer(n * 4), out = ctx.buffer(n * sizeof(GOut));
    ctx.upload(coeff, c.data(), c.size() * 4), ctx.upload(dropped, dr.data(), n * 8), ctx.upload(qb, qi.data(), n * 4);
    for (int z = 0; z < 2; z++)
      for (int f = 0; f < 2; f++) {
        const std::vector<GOut> o = run_tcq(ctx, k, tb, t, n, coeff, dropped, qb, out, z == 0, f, nullptr);
        for (int i = 0; i < n; i++) {
          bool flag;
          const rdi::TxCost r = rdi::quant_cost_carried(ss[i]->c, ss[i]->dropped, static_cast<TX_SIZE>(t), ss[i]->qindex, z == 0, &flag);
          const bool diff = o[i].flag != (flag ? 1 : 0) || (!flag && (o[i].d != r.d || o[i].bits != r.bits));
          if (diff && sbad < 10)
            std::printf("  synthetic t %d set %d qindex %d rd_zero %d form %d: gpu (%lld, %d, flag %d), cpu (%lld, %lld, flag %d)\n",
                        t, i, qi[i], z == 0, f, static_cast<long long>(o[i].d), o[i].bits, o[i].flag,
                        static_cast<long long>(r.d), static_cast<long long>(r.bits), flag);
          sbad += diff, sflags += o[i].flag != 0, scmp++;
        }
      }
    ctx.free(coeff), ctx.free(dropped), ctx.free(qb), ctx.free(out);
  }
  std::printf("synthetic: %zu sets x rd_zero x form compared %lld (flags %lld), different %lld\n", syn.size(), scmp, sflags, sbad);
  ctx.free(res), ctx.free(tb.buf);
  bad += sbad;
  std::printf(bad ? "FAIL\n" : "PASS\n");
  return bad ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc >= 2 && std::string(argv[1]) == "cpu") return cpu(argc, argv);
  if (argc >= 2 && std::string(argv[1]) == "gpu") return gpu(argc, argv);
  std::fprintf(stderr, "usage: c17_tcq cpu <dump>...\n       c17_tcq gpu <dump> <frames> [device index] [rounds]\n");
  return 2;
}

#include "core/rd_pass.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>

#include "core/full_search.h"
#include "core/intra_block.h"
#include "core/residual.h"
#include "core/threads.h"
#include "core/profile.h"
#include "core/psy.h"
#include "core/quant.h"
#include "core/rd_int.h"
#include "core/transform.h"
#include "gpu/inter_common.h"
#include "gpu/sb_blocks.h"
#ifdef CELV2_ORACLE
#include "oracle.h"
#endif

extern "C" {
#include "av2/common/filter.h"
#include "av2/common/idct.h"
#include "av2/common/quant_common.h"
#include "av2/common/scan.h"
#include "av2/common/txb_common.h"
}

namespace {

// Costs are integers (C17 step 1, core/rd_int.h): distortion in J (1/(1024 dqv^2) of a squared step), bits in
// 1/512 bit, a trial's J = distortion + lam x bits, lam = llround(2 bit_weight dqv^2) for the superblock's qindex.
namespace rdi = celv2::rdi;
constexpr int64_t kInf = rdi::kInf;
// The pass's charge for a compound block over its reference indices (the engine's is 20), and the
// pairs it tries: a reference's best within kPairRatio of the cheapest one's engine cost. Against no
// pairs, 30 frames live action / anime: 1.5 and 24 bits -1.48 / -1.76% BD-rate but 120-240 frames
// anime C +0.10%, anime D +0.16%, anime A +0.46%; 1.2 and 32 / 36 / 40 bits -1.64 / -1.40%,
// -1.28 / -1.07%, -1.14 / -0.83% (30 frames), anime C -0.03% each, anime D -0.18 / -0.17 / -0.21%,
// anime A -0.02 / -0.08 / -0.13%. anime A q130 7.7 -> 6.9 fps.
constexpr int kCompoundBits = 36;
constexpr double kPairRatio = 1.2;
// The cost of a 64-wide or -high intra block, scaled: its estimate predicts all of it from the
// outer edge, where the coder's 32x32 transforms predict from the parts before them. One frame,
// q100-190, against no 64 intra blocks (anime A / anime D / anime B / Flash f20 / f100): x1 -12.0 / -9.4 /
// +0.1 / +1.9 / -0.9%, x1.1 -12.3 / -9.3 / -1.2 / +1.3 / -1.3%, x1.25 -9.7 / -9.3 / -1.4 / +1.1 / -1.2%;
// +24 bits instead -10.4 / -8.9 / -0.0 / +1.5 / -1.5%. x1.1, as J + J / 10.
int64_t intra64_scaled(int64_t j) { return rdi::add(j, j / 10); }
// A palette block's index map, in bits per sample and bit of colour index (rough: runs code cheaply).
// Flash 30 frames q100-190 against --screen 0: 1 -3.24%, 0.5 -4.00%, 0.25 -4.32%, 0.15 -4.35%, 0.1
// -4.34%, 0.05 -4.27%.
constexpr double kPaletteMapBits = 0.15;
// An IntraBC block's flags and vector, and what its copy of a reconstruction (not of the source)
// costs. The same Flash, map bits 0.5: 12 -4.01%, 24 -4.00%, 48 -4.06%.
constexpr double kIntraBcBits = 24;
// The side prices: a compound block's bias over its priced symbols (kCompoundBits held 36 over the reference
// indices). Those are an approximation, not the writer's: the comp flag and NEW_NEWMV from the CDFs, but each
// reference as a single one (the single_ref table twice, not the compound reference tree), the bias swept. 33
// frames, 8 sources, at bit weight 0.025, BD-rate YUV / Y against the constants: 20 -0.70 / -0.43%, 30 -0.46 / -0.14%.
constexpr int kSideCompBias = 20;
constexpr int kStackTrials = 2 * BlockCandidates::kRefs;  // RdPassParams::stack_trials' (X_MVN's), at most

// Distortion in J and bits in 1/512 bit.
struct Cost {
  int64_t d = 0, bits = 0;
  int64_t j(int64_t lam) const { return rdi::add(d, lam * bits); }
  int64_t j(int64_t lam, int64_t side) const { return rdi::add(d, lam * (bits + side)); }  // with side bits
  Cost& operator+=(const Cost& o) { return d = rdi::add(d, o.d), bits += o.bits, *this; }
  bool operator==(const Cost& o) const { return d == o.d && bits == o.bits; }
};

// R1 (docs/superpowers/specs/2026-11-23-rd-on-gpu-design.md, section 3): a trial's costs that do not read lam, kept per
// superblock so that every tree rebuilds its own J from them (Pass::rebuild()): luma's largest transform and, 64 wide
// or high, its 32x32 parts (all of them: residual_cost()'s stop is lam's); chroma per plane before uv_scaled(), one
// prediction (uv 1: inter, or the luma mode's) or intra_chroma()'s DC, luma direction (dir) and CfL (cfl) with CfL's
// side (uv 2).
struct TrialRec {
  Cost luma, parts;
  bool has_parts = false, dir = false, cfl = false;
  int uv = 0;
  int64_t cfl_side = 0;
  Cost c[3][2];
  bool part = false;  // T36 (CELV2_BOUND): luma alone, its chroma skipped (the trial lost on luma); uv 0
  bool operator==(const TrialRec& o) const {
    if (!(luma == o.luma && parts == o.parts && has_parts == o.has_parts && dir == o.dir && cfl == o.cfl && uv == o.uv &&
          cfl_side == o.cfl_side && part == o.part))
      return false;
    for (int i = 0; i < 3; i++)
      if (!(c[i][0] == o.c[i][0] && c[i][1] == o.c[i][1])) return false;
    return true;
  }
};
// A trial: the block (x, y, w, h), its kind (0 intra mode, 1 inter, 2 split_chroma()'s inter halves, 3 its intra), the
// mode (kind 2: the direction) and the fields inter_cost() reads (block()'s same()).
struct TrialKey {
  uint32_t k[5] = {};
  bool operator==(const TrialKey& o) const { return !std::memcmp(k, o.k, sizeof k); }
};
thread_local uint64_t t_trial_hits = 0;  // rd_trial_hits()
// T3t's gates (t3_skip()): in the main tree's run (on), each block's least trial J in score() and that trial's distortion.
struct T3Leaves {
  bool on = false;
  int64_t j[celv2::kSbBlocks], d[celv2::kSbBlocks];
};
thread_local T3Leaves t_t3;
// The superblock's records, per thread (in TxMemo), cleared with it.
struct TrialTable {
  static constexpr uint32_t kSlots = 1 << 15;  // step 0e: about 7,500 records an inter superblock, the largest 17,000
  static constexpr uint32_t kMax = kSlots * 3 / 4;  // past it a miss is not kept (computed each time, as without)
  struct Slot {
    TrialKey key;
    uint32_t gen = 0, at = 0;
  };
  std::vector<Slot> slots = std::vector<Slot>(kSlots);
  std::vector<TrialRec> recs;
  std::vector<TrialKey> keys;  // recs' (R2's TrialKeep is made from them)
  uint32_t gen = 1;
  void clear() { gen++, recs.clear(), keys.clear(); }
  // key's record, or null with s its free slot
  const TrialRec* find(const TrialKey& key, uint32_t& s) const {
    uint64_t h = 0x9e3779b97f4a7c15ull;
    for (const uint32_t v : key.k) h = (h ^ v) * 0xff51afd7ed558ccdull, h ^= h >> 29;
    for (s = static_cast<uint32_t>(h) & (kSlots - 1); slots[s].gen == gen; s = (s + 1) & (kSlots - 1))
      if (slots[s].key == key) return &recs[slots[s].at];
    return nullptr;
  }
  void add(const TrialKey& key, uint32_t s, const TrialRec& r) {
    if (recs.size() >= kMax) return;
    slots[s] = {key, gen, static_cast<uint32_t>(recs.size())};
    recs.push_back(r), keys.push_back(key);
  }
};
thread_local uint64_t t_keep_hits = 0;  // rd_keep_hits()
std::atomic<int64_t> g_keep_bytes{0};    // the TrialKeeps alive, against CELV2_TRIAL_KEEP_MB

// The block (sb_blocks.h's b) of a trial's key, or -1 where it is not one of the superblock's.
int block_of(const TrialKey& k, int sb_x, int sb_y) {
  const int x = static_cast<int>(k.k[0] & 0xffff) - sb_x, y = static_cast<int>(k.k[0] >> 16) - sb_y;
  const int w = k.k[1] & 0xff, h = k.k[1] >> 8 & 0xff;
  if (x < 0 || y < 0 || x >= 64 || y >= 64 || w < 4 || h < 4) return -1;
  const int b = celv2::sb_block_index(x, y, w, h);
  if (b < 0 || b >= celv2::kSbBlocks) return -1;
  int gx, gy, gw, gh;
  celv2::sb_block_geom(b, &gx, &gy, &gw, &gh);
  return gx == x && gy == y && gw == w && gh == h ? b : -1;
}

}  // namespace

// R2 (docs/superpowers/specs/2026-11-23-rd-on-gpu-design.md, section 3): an inter superblock's main-tree trial records,
// kept for p (rd_pass_alt(), in the coder) in SbDecision::keep, compact: intra trials dense per block, DC's and CfL's
// chroma once (both read only the source), the direction's per mode; inter trials and split_chroma()'s inter halves
// in a hash compared on the whole key. split_chroma()'s intra chroma reads its 8x8's. Read-only once made; its bytes
// count against CELV2_TRIAL_KEEP_MB (process-wide) while it lives.
struct TrialKeep {
  struct Intra {
    uint16_t have = 0;  // the modes held
    uint16_t part = 0;  // ... of them I0's luma-only records (no chroma; trial() completes them where p needs it)
    uint8_t uv = 0xff;  // 0xff: no whole record yet
    bool cfl = false, has_parts = false;
    int16_t parts_at = -1;  // into parts
    int64_t cfl_side = 0;
    Cost luma[kIntraModes], dir[kIntraModes - 1][2], dc[2], cflc[2];  // dir: modes 1-12; uv 1: dc is mode 0's
  };
  struct Inter {
    uint32_t k[4];  // b | kind << 9 | mode << 11, then TrialKey's k[2..4]
    uint8_t uv;
    bool has_parts;
    Cost luma, parts, c[2];
  };
  int sb_x = 0, sb_y = 0, qindex = 0;
  int16_t at[celv2::kSbBlocks];  // the block's Intra, or -1
  std::vector<Intra> intra;
  std::vector<std::array<Cost, kIntraModes>> parts;
  std::vector<Inter> inter;
  std::vector<uint16_t> slots;  // the hash: inter's index + 1, 0 empty
  int64_t bytes = 0;            // counted in g_keep_bytes
  ~TrialKeep() { g_keep_bytes -= bytes; }

  static void short_key(const TrialKey& k, int b, uint32_t* o) {
    o[0] = static_cast<uint32_t>(b) | (k.k[1] >> 16 & 3) << 9 | (k.k[1] >> 24) << 11, o[1] = k.k[2], o[2] = k.k[3], o[3] = k.k[4];
  }
  uint32_t first_slot(const uint32_t* o) const {
    uint64_t h = 0x9e3779b97f4a7c15ull;
    for (int i = 0; i < 4; i++) h = (h ^ o[i]) * 0xff51afd7ed558ccdull, h ^= h >> 29;
    return static_cast<uint32_t>(h) & static_cast<uint32_t>(slots.size() - 1);
  }
  // From the R1 table's first n records (the main tree's).
  void make(const TrialTable& t, size_t n) {
    // Built in the thread's buffers (their capacity kept), then copied once at the size shrink_to_fit gave: the
    // vectors' growth was most of the encoder's malloc time (T35, md q130 9f).
    static thread_local std::vector<Intra> ti;
    static thread_local std::vector<std::array<Cost, kIntraModes>> tp;
    static thread_local std::vector<Inter> te;
    intra.swap(ti), parts.swap(tp), inter.swap(te);
    intra.clear(), parts.clear(), inter.clear();
    std::fill(std::begin(at), std::end(at), int16_t{-1});
    for (size_t i = 0; i < n; i++) {
      const TrialKey& key = t.keys[i];
      const TrialRec& r = t.recs[i];
      const int b = block_of(key, sb_x, sb_y), kind = key.k[1] >> 16 & 0xff, mode = static_cast<int8_t>(key.k[1] >> 24);
      if (b < 0 || (r.part && kind != 0)) continue;  // T36's luma-only records: p computes its own
      if (kind == 1 || kind == 2) {
        Inter e{};
        short_key(key, b, e.k);
        e.uv = static_cast<uint8_t>(r.uv), e.has_parts = r.has_parts, e.luma = r.luma, e.parts = r.parts, e.c[0] = r.c[0][0], e.c[1] = r.c[0][1];
        inter.push_back(e);
        continue;
      }
      if (kind != 0 || mode < 0 || mode >= kIntraModes) continue;  // kind 3 is read from its 8x8's kind 0
      if (at[b] < 0) {
        at[b] = static_cast<int16_t>(intra.size());
        Intra& e = intra.emplace_back();
        e.has_parts = r.has_parts;
        if (r.has_parts) e.parts_at = static_cast<int16_t>(parts.size()), parts.emplace_back();
      }
      Intra& e = intra[at[b]];
      if (!r.part && e.uv == 0xff) {  // the block's first whole record: its chroma's form, DC's and CfL's
        e.uv = static_cast<uint8_t>(r.uv), e.cfl = r.cfl, e.cfl_side = r.cfl_side;
        if (r.uv == 2) e.dc[0] = r.c[0][0], e.dc[1] = r.c[0][1], e.cflc[0] = r.c[2][0], e.cflc[1] = r.c[2][1];
      }
      if ((!r.part && e.uv != r.uv) || e.has_parts != r.has_parts) continue;  // one block, one size: never
      e.have |= static_cast<uint16_t>(1 << mode), e.luma[mode] = r.luma;
      if (r.part) e.part |= static_cast<uint16_t>(1 << mode);
      if (r.has_parts) parts[e.parts_at][mode] = r.parts;
      if (r.part) continue;
      Cost* const c = r.uv == 1 ? (mode ? e.dir[mode - 1] : e.dc) : r.uv == 2 && mode ? e.dir[mode - 1] : nullptr;
      if (c) c[0] = r.c[r.uv == 2][0], c[1] = r.c[r.uv == 2][1];
    }
    ti = std::vector<Intra>(intra.begin(), intra.end()), tp = std::vector<std::array<Cost, kIntraModes>>(parts.begin(), parts.end());
    te = std::vector<Inter>(inter.begin(), inter.end());
    intra.swap(ti), parts.swap(tp), inter.swap(te);
    uint32_t cap = 1;
    while (cap < inter.size() + inter.size() / 3 + 1) cap *= 2;
    slots.assign(cap, 0);
    for (size_t i = 0; i < inter.size(); i++) {
      uint32_t s = first_slot(inter[i].k);
      while (slots[s]) s = (s + 1) & (cap - 1);
      slots[s] = static_cast<uint16_t>(i + 1);
    }
    bytes = static_cast<int64_t>(sizeof(TrialKeep) + intra.capacity() * sizeof(Intra) + parts.capacity() * sizeof(parts[0]) +
                                 inter.capacity() * sizeof(Inter) + slots.capacity() * sizeof(uint16_t));
  }
  // key's record into r, as the miss would make it (make(true)); false where it is not held.
  bool find(const TrialKey& key, TrialRec& r) const {
    const int b = block_of(key, sb_x, sb_y), kind = key.k[1] >> 16 & 0xff, mode = static_cast<int8_t>(key.k[1] >> 24);
    if (b < 0) return false;
    r = TrialRec{};
    if (kind == 0 || kind == 3) {
      if (mode < 0 || mode >= kIntraModes || at[b] < 0) return false;
      const Intra& e = intra[at[b]];
      if (!(e.have >> mode & 1) || (kind == 3 && (e.uv != 2 || (e.part >> mode & 1)))) return false;
      if (kind == 0) {
        r.luma = e.luma[mode], r.has_parts = e.has_parts;
        if (e.has_parts) r.parts = parts[e.parts_at][mode];
        if (e.part >> mode & 1) return r.part = true, true;  // I0's luma-only record: trial() completes it
      }
      r.uv = e.uv;
      if (e.uv == 1) {
        const Cost* const c = mode ? e.dir[mode - 1] : e.dc;
        r.c[0][0] = c[0], r.c[0][1] = c[1];
      }
      if (e.uv == 2) {
        r.c[0][0] = e.dc[0], r.c[0][1] = e.dc[1];
        if ((r.dir = mode != 0)) r.c[1][0] = e.dir[mode - 1][0], r.c[1][1] = e.dir[mode - 1][1];
        if ((r.cfl = e.cfl)) r.c[2][0] = e.cflc[0], r.c[2][1] = e.cflc[1], r.cfl_side = e.cfl_side;
      }
      return true;
    }
    if (kind != 1 && kind != 2) return false;
    uint32_t o[4];
    short_key(key, b, o);
    for (uint32_t s = first_slot(o); slots[s]; s = (s + 1) & static_cast<uint32_t>(slots.size() - 1)) {
      const Inter& e = inter[slots[s] - 1];
      if (!std::equal(o, o + 4, e.k)) continue;
      r.luma = e.luma, r.parts = e.parts, r.has_parts = e.has_parts, r.uv = e.uv, r.c[0][0] = e.c[0], r.c[0][1] = e.c[1];
      return true;
    }
    return false;
  }
};

namespace {

TX_SIZE tx_of(int w, int h) {
  for (int t = 0; t < TX_SIZES_ALL; t++)
    if (tx_size_wide[t] == w && tx_size_high[t] == h) return static_cast<TX_SIZE>(t);
  return TX_INVALID;
}

// One transform of res (stride w of the block) quantized as the coder does: squared error in steps
// (with what a 64-point one drops), and the bits of its levels and end of block - weighed like the
// side bits, unlike quantize_cost()'s RDOQ weight.
// psy (--psy-rd): the source block (stride as res) and its weight times the strength; 0 / null: none.
// trellis (--psy-trellis): quantize()'s psy.
// CELV2_RD_STATS: what this thread's superblock has costed so far (hashes), cleared per superblock.
thread_local std::unordered_set<uint64_t> t_seen_tx, t_seen_inter;
uint64_t mix(uint64_t h, uint64_t v) { return (h ^ v) * 0x100000001b3ull; }

// CELV2_RD_STATS, the RD work design's step 0a / 0e: the tree this thread scores for (core/profile.h's kTrees), the
// superblock's trial keys so far (R's key hashed; each with the tree that first tried it), and the records and bytes
// R's table would hold for them.
struct TrialStats {
  char tree = 'm';
  std::unordered_map<uint64_t, char> keys;
  uint64_t records = 0, bytes = 0;
  void start(char t) { tree = t, keys.clear(), records = bytes = 0, celv2::count_tree(t, celv2::TreeCount::Runs); }
};
thread_local TrialStats t_ts;

// A tx_cost() call for the counts: a repeat when its size and residual match an earlier one's (the same cost
// unless --psy-* weighs it).
void note_tx(const int16_t* res, int stride, TX_SIZE t, bool weighted) {
  const int w = tx_size_wide[t], h = tx_size_high[t];
  celv2::count(celv2::Count::TxCalls);
  celv2::count(celv2::Count::TxSamples, static_cast<uint64_t>(w) * h);
  if (t == TX_32X32) celv2::count(celv2::Count::Tx32Calls);
  if (weighted) return celv2::count(celv2::Count::TxWeighted);
  uint64_t k = mix(0xcbf29ce484222325ull, t);
  for (int i = 0; i < h; i++)
    for (int j = 0; j < w; j++) k = mix(k, static_cast<uint16_t>(res[i * stride + j]));
  if (t_seen_tx.insert(k).second) return;
  celv2::count(celv2::Count::TxRepeats);
  celv2::count(celv2::Count::TxRepeatSamples, static_cast<uint64_t>(w) * h);
  if (t == TX_32X32) celv2::count(celv2::Count::Tx32Repeats);
}

// The rank of mode `pick` among all intra modes by SATD (0: the lowest; ties to the lower mode).
int satd_rank(const celv2::Plane& s, int x, int y, int w, int h, int pick) {
  int64_t satd[kIntraModes];
  for (int m = 0; m < kIntraModes; m++) satd[m] = celv2::block_mode_satd(s, x, y, w, h, m);
  int rank = 0;
  for (int m = 0; m < kIntraModes; m++) rank += satd[m] < satd[pick] || (satd[m] == satd[pick] && m < pick);
  return rank;
}

// C20 (the speed-first spec's step 2): a residual this superblock has costed before takes the first call's cost
// (the same size, residual and frame parameters give the same cost: the same bytes). Per thread, cleared per
// superblock; off under --psy-rd / --psy-trellis (their costs read the source) and with CELV2_TX_MEMO=0.
// Step 0: identical residuals were 38% of S1's transformed samples, 73% of anime D's.
struct TxMemo {
  static constexpr uint32_t kSlots = 8192;               // a superblock costs about 1300 transforms (S1)
  static constexpr size_t kPool = size_t{1} << 20;       // stored samples, at most (2 MB)
  struct Slot {
    uint64_t key = 0;
    uint32_t gen = 0, at = 0;
    TX_SIZE t = TX_4X4;
    int qindex = 0;  // and the parameters tx_cost() reads, so no stale entry can match
    bool tcq = false;
    int plane = 0;
    Cost c;
  };
  std::vector<Slot> slots = std::vector<Slot>(kSlots);
  std::vector<int16_t> pool;
  uint32_t gen = 1, used = 0;
  TrialTable trials;  // R1's, leased with the memo
  void clear() { gen++, used = 0, pool.clear(), trials.clear(); }
};
// The pass starts its threads anew each frame (Pipeline::collect), so memos are kept for the process: a thread
// borrows one and gives it back when it ends. A memo made per thread cost more than it saved (S1 -20% fps: the
// allocations stalled the threads, 32 cores busy fell to 21).
std::mutex g_memo_mu;
std::vector<std::unique_ptr<TxMemo>> g_memo_free;
struct MemoLease {
  TxMemo* m = nullptr;
  TxMemo* get() {
    if (!m) {
      {
        const std::lock_guard<std::mutex> lock(g_memo_mu);
        if (!g_memo_free.empty()) m = g_memo_free.back().release(), g_memo_free.pop_back();
      }
      if (!m) m = new TxMemo;
      m->clear();
    }
    return m;
  }
  ~MemoLease() {
    if (!m) return;
    const std::lock_guard<std::mutex> lock(g_memo_mu);
    g_memo_free.emplace_back(m);
  }
};
thread_local MemoLease t_memo;
// W1 (exact speedups): a task of p's run, on whichever thread runs it, takes a memo of its own (leased, cleared) in
// t_memo, and the thread's goes back when it ends: the thread's own may be in use (the caller's) or stale (another
// frame's parameters).
struct MemoTask {
  TxMemo* saved = t_memo.m;
  MemoTask() { t_memo.m = nullptr; }
  ~MemoTask() {
    if (t_memo.m) {
      const std::lock_guard<std::mutex> lock(g_memo_mu);
      g_memo_free.emplace_back(t_memo.m);
    }
    t_memo.m = saved;
  }
  MemoTask(const MemoTask&) = delete;
  MemoTask& operator=(const MemoTask&) = delete;
};

bool tx_memo_on() {
  static const bool on = [] {
    const char* e = std::getenv("CELV2_TX_MEMO");
    return !(e && *e == '0');
  }();
  return on;
}

// R1: 0 off (CELV2_TRIAL_REUSE=0), 1 on (the default), 2 on and checked (CELV2_TRIAL_VERIFY=1); g_trial_reuse first.
int trial_reuse() {
  static const int env = [] {
    const char* e = std::getenv("CELV2_TRIAL_REUSE");
    const char* v = std::getenv("CELV2_TRIAL_VERIFY");
    return e && *e == '0' ? 0 : v && *v == '1' ? 2 : 1;
  }();
  return g_trial_reuse >= 0 ? g_trial_reuse : env;
}

// C1: 0 off (CELV2_UV_BLOCK=0), 1 on (the default), 2 on and each hit checked (CELV2_UV_BLOCK=2); g_uv_block first.
int uv_block_mode() {
  static const int env = [] {
    const char* e = std::getenv("CELV2_UV_BLOCK");
    return e && *e ? std::clamp(std::atoi(e), 0, 2) : 1;
  }();
  return g_uv_block >= 0 ? g_uv_block : env;
}
thread_local uint64_t t_uv_hits = 0;  // rd_uv_hits()

// CELV2_TX_DUMP=<file>: tx_cost()'s inputs, every CELV2_TX_DUMP_EVERY'th call (default 16), for the benches of
// tools/c17 (C17 step 0b, the TCQ plan's step 0). A record: TX_SIZE, tcq (one byte each), qindex (int16), scale
// (double), the w x h residual (int16, rows packed). <file>.counts gets each size's calls and uncached calls at exit.
struct TxDump {
  FILE* f = nullptr;
  std::string path;
  uint32_t every = 16;
  std::mutex mu;
  std::atomic<uint64_t> n{0};
  std::atomic<uint64_t> calls[TX_SIZES_ALL] = {}, uncached[TX_SIZES_ALL] = {};
  TxDump() {
    const char* e = std::getenv("CELV2_TX_DUMP");
    if (!e || !*e) return;
    path = e;
    f = std::fopen(e, "wb");
    if (const char* k = std::getenv("CELV2_TX_DUMP_EVERY")) every = std::max(1, std::atoi(k));
  }
  ~TxDump() {
    if (!f) return;
    std::fclose(f);
    if (FILE* c = std::fopen((path + ".counts").c_str(), "w")) {
      std::fprintf(c, "every %u\n", every);
      for (int t = 0; t < TX_SIZES_ALL; t++)
        if (calls[t]) std::fprintf(c, "%d %llu %llu\n", t, static_cast<unsigned long long>(calls[t]),
                                   static_cast<unsigned long long>(uncached[t]));
      std::fclose(c);
    }
  }
  void note(const int16_t* res, int stride, TX_SIZE t, const RdPassParams& p) {
    calls[t]++;
    if (n++ % every) return;
    const int w = tx_size_wide[t], h = tx_size_high[t];
    const uint8_t head[2] = {static_cast<uint8_t>(t), static_cast<uint8_t>(p.tcq)};
    const int16_t q = static_cast<int16_t>(p.qindex);
    std::lock_guard<std::mutex> lock(mu);
    std::fwrite(head, 1, 2, f), std::fwrite(&q, 2, 1, f), std::fwrite(&p.scale[t], 8, 1, f);
    for (int i = 0; i < h; i++) std::fwrite(res + i * stride, 2, w, f);
  }
};
TxDump& tx_dump() {
  static TxDump d;
  return d;
}

// C6 (exact speedups): four independent multiply-xorshift chains (8 bytes a step each), folded at the end, where one
// chain was latency bound. The hash only picks the memo's slot (a hit still compares the whole residual), so it
// changes which slot holds what, never a cost.
uint64_t res_hash(const int16_t* res, int stride, int w, int h, TX_SIZE t) {
  uint64_t a = 0x9e3779b97f4a7c15ull ^ static_cast<uint64_t>(t), b = 0xc2b2ae3d27d4eb4full, c = 0x165667b19e3779f9ull,
           d = 0x27d4eb2f165667c5ull;
  auto mixin = [](uint64_t& k, const int16_t* p) {
    uint64_t v;
    std::memcpy(&v, p, 8);
    k = (k ^ v) * 0xff51afd7ed558ccdull;
    k ^= k >> 29;
  };
  if (w >= 16) {  // 16 samples a step
    for (int i = 0; i < h; i++)
      for (int j = 0; j < w; j += 16) {
        const int16_t* const r = res + i * stride + j;
        mixin(a, r), mixin(b, r + 4), mixin(c, r + 8), mixin(d, r + 12);
      }
  } else if (w == 8) {  // two rows a step (every height is even)
    for (int i = 0; i < h; i += 2) {
      const int16_t* const r = res + i * stride;
      mixin(a, r), mixin(b, r + 4), mixin(c, r + stride), mixin(d, r + stride + 4);
    }
  } else {  // 4 wide: four rows a step (every height is a multiple of 4)
    for (int i = 0; i < h; i += 4) {
      const int16_t* const r = res + i * stride;
      mixin(a, r), mixin(b, r + stride), mixin(c, r + 2 * stride), mixin(d, r + 3 * stride);
    }
  }
  uint64_t k = a ^ ((b << 17) | (b >> 47)) ^ ((c << 31) | (c >> 33)) ^ ((d << 47) | (d >> 17));
  k = (k ^ (k >> 33)) * 0xc4ceb9fe1a85ec53ull;
  return k ^ (k >> 33);
}

Cost tx_cost_uncached(const int16_t* res, int stride, TX_SIZE t, const RdPassParams& p, const int16_t* src,
                      double psy, double trellis);

Cost tx_cost(const int16_t* res, int stride, TX_SIZE t, const RdPassParams& p, const int16_t* src = nullptr,
             double psy = 0, double trellis = 0) {
  celv2::RdTimer timer(celv2::RdPart::TxCost);
  if (celv2::rd_stats()) note_tx(res, stride, t, (src && psy > 0) || trellis > 0);
  if (tx_dump().f) tx_dump().note(res, stride, t, p);
  if ((src && psy > 0) || trellis > 0 || !tx_memo_on()) return tx_cost_uncached(res, stride, t, p, src, psy, trellis);
  TxMemo& m = *t_memo.get();
  const int w = tx_size_wide[t], h = tx_size_high[t];
  uint64_t key;
  uint32_t s;
  {
    celv2::RdTimer th(celv2::RdPart::TxHash);
    key = res_hash(res, stride, w, h, t);
    s = static_cast<uint32_t>(key) & (TxMemo::kSlots - 1);
    for (; m.slots[s].gen == m.gen; s = (s + 1) & (TxMemo::kSlots - 1)) {
      const TxMemo::Slot& e = m.slots[s];
      if (e.key != key || e.t != t || e.qindex != p.qindex || e.tcq != p.tcq || e.plane != p.plane) continue;
      bool same = true;
      for (int i = 0; i < h && same; i++) same = !std::memcmp(m.pool.data() + e.at + i * w, res + i * stride, w * 2);
      if (same) return e.c;
    }
  }
  const Cost c = tx_cost_uncached(res, stride, t, p, src, psy, trellis);
  if (m.used * 4 < TxMemo::kSlots * 3 && m.pool.size() + w * h <= TxMemo::kPool) {
    TxMemo::Slot& e = m.slots[s];
    e.key = key, e.gen = m.gen, e.t = t, e.c = c, e.at = static_cast<uint32_t>(m.pool.size());
    e.qindex = p.qindex, e.tcq = p.tcq, e.plane = p.plane;
    for (int i = 0; i < h; i++) m.pool.insert(m.pool.end(), res + i * stride, res + i * stride + w);
    m.used++;
  }
  return c;
}

// What a 64-point transform leaves out, in squared coefficients (0 below 64): fwd_dct() is orthonormal times scale, so
// the residual's energy scaled less the kept coefficients' (dropped_cost() in steps). The transform stays fwd_dct()
// (the coder's), in float: AVM's integer DCT in its place, at the coder's scale per frequency, lost 0.1-0.4% BD-rate
// on anime (AVM's rows are not quite orthogonal; docs/reports/2026-11-09-c17-step1.md). CPU only, as is the transform.
int64_t dropped_energy(const int16_t* res, int stride, TX_SIZE t, double scale, const int32_t* coeff) {
  const int w = tx_size_wide[t], h = tx_size_high[t];
  if (w <= 32 && h <= 32) return 0;
  int64_t all = 0, kept = 0;
  for (int r = 0; r < h; r++)
    for (int c = 0; c < w; c++) all += res[r * stride + c] * res[r * stride + c];
  for (int i = 0; i < std::min(w, 32) * std::min(h, 32); i++) kept += static_cast<int64_t>(coeff[i]) * coeff[i];
  return std::max<int64_t>(0, std::llround(static_cast<double>(all) * scale * scale - static_cast<double>(kept)));
}
Cost tx_cost_uncached(const int16_t* res, int stride, TX_SIZE t, const RdPassParams& p, const int16_t* src,
                      double psy, double trellis) {
  celv2::RdTimer timer(celv2::RdPart::TxUncached);
  if (tx_dump().f) tx_dump().uncached[t]++;
  int32_t coeff[1024], q[1024], dq[1024];
  int64_t dropped;  // a 64-point transform's left-out coefficients, squared
  {
    celv2::RdTimer td(celv2::RdPart::Fdct);
    fwd_dct(res, stride, t, p.scale[t], coeff);
    dropped = dropped_energy(res, stride, t, p.scale[t], coeff);
  }
  rdi::TxCost tc;
  {
    celv2::RdTimer tq(celv2::RdPart::Quant);
    if (trellis > 0 || p.plane) {  // --psy-trellis (CPU only): quantize()'s levels for its term, costed as the rest;
      // 22e's chroma (p.plane 1, tcq off): the coder's plain levels at its chroma weight
      const int eob = quantize(coeff, q, dq, t, p.qindex, p.plane, DCT_DCT, nullptr, p.tcq, 8, trellis);
      tc = rdi::sums(coeff, dropped, q, eob, t, p.qindex, p.tcq, dq);
    } else {
      tc = rdi::quant_cost(coeff, dropped, t, p.qindex, p.tcq, g_rd_zero, q, dq);
    }
  }
  Cost c{tc.d, tc.bits};
  if (src && psy > 0) {  // --psy-rd (CPU only): its term in squared steps, the source by the same transform
    int32_t S[1024];
    fwd_dct(src, stride, t, p.scale[t], S);
    const double dqv = av2_ac_quant_QTX(p.qindex, 0, 0, kQDepth);
    const double step = dqv / (1 << (QUANT_TABLE_BITS + av2_get_tx_scale(t)));
    const double term = psy * celv2::kPsyScale * celv2::psy_term(S, coeff, dq, get_txb_wide(t) * get_txb_high(t), step);
    c.d = rdi::add(c.d, std::llround(term * 1024 * dqv * dqv));
  }
  return c;
}

}  // namespace

// subpel_px() of every sample of the w x h block at (x, y) of r moved by (qx, qy) quarter pels, into
// pred (stride w): the same sums done separably, each tap row's horizontal sum once.
void predict_ref(const celv2::Plane& r, int x, int y, int w, int h, int qx, int qy, uint8_t* pred) {
  const int ix = x + (qx >> 2), iy = y + (qy >> 2), fx = qx & 3, fy = qy & 3;
  int tx[8], ty[8], j0 = 8, j1 = -1, k0 = 8, k1 = -1;
  for (int k = 0; k < 8; k++) {
    tx[k] = celv2::subpel_tap(fx, k), ty[k] = celv2::subpel_tap(fy, k);
    if (tx[k]) j0 = std::min(j0, k), j1 = k;
    if (ty[k]) k0 = std::min(k0, k), k1 = k;
  }
  alignas(32) int hs[(64 + 7) * 64];
  const int rows = h + k1 - k0;
  const bool inside = ix + j0 - 3 >= 0 && ix + w - 1 + j1 - 3 < r.w;
  // 8 samples at a time where the block is 8-wide (integer sums: the same values in any order).
  const bool wide = w % 8 == 0;
  for (int i = 0; i < rows; i++) {
    const int yy = std::clamp(iy + k0 - 3 + i, 0, r.h - 1);
    const uint8_t* const row = r.p + static_cast<size_t>(yy) * r.stride;
    int* const out = hs + i * w;
    if (inside && wide) {
      for (int j = 0; j < w; j += 8) {
        __m256i s = _mm256_setzero_si256();
        for (int k = j0; k <= j1; k++) {
          const __m256i px = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(row + ix + j + k - 3)));
          s = _mm256_add_epi32(s, _mm256_mullo_epi32(px, _mm256_set1_epi32(tx[k])));
        }
        _mm256_store_si256(reinterpret_cast<__m256i*>(out + j), s);
      }
      continue;
    }
    for (int j = 0; j < w; j++) {
      int s = 0;
      if (inside)
        for (int k = j0; k <= j1; k++) s += tx[k] * row[ix + j + k - 3];
      else
        for (int k = j0; k <= j1; k++) s += tx[k] * row[std::clamp(ix + j + k - 3, 0, r.w - 1)];
      out[j] = s;
    }
  }
  for (int i = 0; i < h; i++) {
    if (wide) {
      for (int j = 0; j < w; j += 8) {
        __m256i v = _mm256_set1_epi32(1 << 13);
        for (int k = k0; k <= k1; k++)
          v = _mm256_add_epi32(v, _mm256_mullo_epi32(_mm256_set1_epi32(ty[k]),
                                                     _mm256_load_si256(reinterpret_cast<const __m256i*>(hs + (i + k - k0) * w + j))));
        // >> 14, then saturating packs: the clamp to 0..255
        const __m256i p16 = _mm256_permute4x64_epi64(_mm256_packus_epi32(_mm256_srai_epi32(v, 14), _mm256_setzero_si256()), 0b1000);
        _mm_storel_epi64(reinterpret_cast<__m128i*>(pred + i * w + j), _mm_packus_epi16(_mm256_castsi256_si128(p16), _mm_setzero_si128()));
      }
      continue;
    }
    for (int j = 0; j < w; j++) {
      int v = 0;
      for (int k = k0; k <= k1; k++) v += ty[k] * hs[(i + k - k0) * w + j];
      v = (v + (1 << 13)) >> 14;
      pred[i * w + j] = static_cast<uint8_t>(v < 0 ? 0 : v > 255 ? 255 : v);
    }
  }
}

namespace {
// The 8-tap kernel of predict() and predict_chroma() (C4, exact speedups): the w x h block whose 8-tap window starts at
// (ix, iy), taps tx, ty (entries 0 and 7 zero, each kernel summing to 128, a row's sum less 16384 inside int16:
// check_chroma_kernels() and check_luma_taps()); w 4, 8 or a multiple of 16 up to 64 in AVX2, else scalar.
void predict_8tap(const celv2::Plane& r, int ix, int iy, int w, int h, const int16_t* tx, const int16_t* ty, uint8_t* pred) {
  constexpr int kBias = 16384;
  const bool inside = ix >= 0 && ix + w + 7 <= r.w;
  alignas(32) int16_t hs[(64 + 7) * 64 + 8];
  uint8_t tmp[64 + 8 + 8];
  for (int i = 1; i < h + 6; i++) {  // rows 0 and h + 6 meet the zero taps only
    const uint8_t* const base = r.p + static_cast<size_t>(std::clamp(iy + i, 0, r.h - 1)) * r.stride;
    const uint8_t* row = tmp;
    if (inside)
      row = base + ix;
    else
      for (int m = 0; m < w + 8; m++) tmp[m] = base[std::clamp(ix + m, 0, r.w - 1)];
    int16_t* const out = hs + i * w;
    if (w >= 16) {
      for (int j = 0; j < w; j += 16) {
        __m256i s = _mm256_set1_epi16(-kBias);
        for (int k = 1; k < 7; k++)
          s = _mm256_add_epi16(s, _mm256_mullo_epi16(_mm256_cvtepu8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(row + j + k))),
                                                     _mm256_set1_epi16(tx[k])));
        _mm256_store_si256(reinterpret_cast<__m256i*>(out + j), s);
      }
    } else if (w == 8) {
      __m128i s = _mm_set1_epi16(-kBias);
      for (int k = 1; k < 7; k++)
        s = _mm_add_epi16(s, _mm_mullo_epi16(_mm_cvtepu8_epi16(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(row + k))), _mm_set1_epi16(tx[k])));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(out), s);
    } else if (w == 4) {
      __m128i s = _mm_set1_epi16(-kBias);
      for (int k = 1; k < 7; k++) {
        int p4;
        std::memcpy(&p4, row + k, 4);
        s = _mm_add_epi16(s, _mm_mullo_epi16(_mm_cvtepu8_epi16(_mm_cvtsi32_si128(p4)), _mm_set1_epi16(tx[k])));
      }
      _mm_storel_epi64(reinterpret_cast<__m128i*>(out), s);
    } else {
      for (int j = 0; j < w; j++) {
        int s = -kBias;
        for (int k = 1; k < 7; k++) s += tx[k] * row[j + k];
        out[j] = static_cast<int16_t>(s);
      }
    }
  }
  const int bias_round = kBias * 128 + (1 << 13);
  // Two taps a lane (lo, hi), through unsigned: a negative tap shifted left is undefined (as rd_int.cpp's pairs).
  auto pair = [](int lo, int hi) {
    return static_cast<int>(static_cast<uint32_t>(static_cast<uint16_t>(lo)) | (static_cast<uint32_t>(static_cast<uint16_t>(hi)) << 16));
  };
  const int t12 = pair(ty[1], ty[2]), t34 = pair(ty[3], ty[4]), t56 = pair(ty[5], ty[6]);
  for (int i = 0; i < h; i++) {
    const int16_t* const a = hs + (i + 1) * w;  // tap k reads row i + k
    if (w >= 16) {
      const __m256i c12 = _mm256_set1_epi32(t12), c34 = _mm256_set1_epi32(t34), c56 = _mm256_set1_epi32(t56), rnd = _mm256_set1_epi32(bias_round);
      for (int j = 0; j < w; j += 16) {
        const __m256i r1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(a + j)), r2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(a + w + j));
        const __m256i r3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(a + 2 * w + j)), r4 = _mm256_load_si256(reinterpret_cast<const __m256i*>(a + 3 * w + j));
        const __m256i r5 = _mm256_load_si256(reinterpret_cast<const __m256i*>(a + 4 * w + j)), r6 = _mm256_load_si256(reinterpret_cast<const __m256i*>(a + 5 * w + j));
        const __m256i lo = _mm256_add_epi32(_mm256_add_epi32(_mm256_madd_epi16(_mm256_unpacklo_epi16(r1, r2), c12), _mm256_madd_epi16(_mm256_unpacklo_epi16(r3, r4), c34)),
                                            _mm256_add_epi32(_mm256_madd_epi16(_mm256_unpacklo_epi16(r5, r6), c56), rnd));
        const __m256i hi = _mm256_add_epi32(_mm256_add_epi32(_mm256_madd_epi16(_mm256_unpackhi_epi16(r1, r2), c12), _mm256_madd_epi16(_mm256_unpackhi_epi16(r3, r4), c34)),
                                            _mm256_add_epi32(_mm256_madd_epi16(_mm256_unpackhi_epi16(r5, r6), c56), rnd));
        // >> 14, then saturating packs: the clamp to 0..255 (columns in order within a lane)
        const __m256i p16 = _mm256_packus_epi32(_mm256_srai_epi32(lo, 14), _mm256_srai_epi32(hi, 14));
        const __m256i p8 = _mm256_permute4x64_epi64(_mm256_packus_epi16(p16, p16), 0b1000);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(pred + i * w + j), _mm256_castsi256_si128(p8));
      }
    } else if (w == 8) {
      const __m128i c12 = _mm_set1_epi32(t12), c34 = _mm_set1_epi32(t34), c56 = _mm_set1_epi32(t56), rnd = _mm_set1_epi32(bias_round);
      const __m128i r1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a)), r2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + 8));
      const __m128i r3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + 16)), r4 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + 24));
      const __m128i r5 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + 32)), r6 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(a + 40));
      const __m128i lo = _mm_add_epi32(_mm_add_epi32(_mm_madd_epi16(_mm_unpacklo_epi16(r1, r2), c12), _mm_madd_epi16(_mm_unpacklo_epi16(r3, r4), c34)),
                                       _mm_add_epi32(_mm_madd_epi16(_mm_unpacklo_epi16(r5, r6), c56), rnd));
      const __m128i hi = _mm_add_epi32(_mm_add_epi32(_mm_madd_epi16(_mm_unpackhi_epi16(r1, r2), c12), _mm_madd_epi16(_mm_unpackhi_epi16(r3, r4), c34)),
                                       _mm_add_epi32(_mm_madd_epi16(_mm_unpackhi_epi16(r5, r6), c56), rnd));
      const __m128i p16 = _mm_packus_epi32(_mm_srai_epi32(lo, 14), _mm_srai_epi32(hi, 14));
      _mm_storel_epi64(reinterpret_cast<__m128i*>(pred + i * 8), _mm_packus_epi16(p16, p16));
    } else if (w == 4) {
      const __m128i c12 = _mm_set1_epi32(t12), c34 = _mm_set1_epi32(t34), c56 = _mm_set1_epi32(t56), rnd = _mm_set1_epi32(bias_round);
      auto row4 = [&](int k) { return _mm_loadl_epi64(reinterpret_cast<const __m128i*>(a + k * 4)); };
      const __m128i lo = _mm_add_epi32(_mm_add_epi32(_mm_madd_epi16(_mm_unpacklo_epi16(row4(0), row4(1)), c12), _mm_madd_epi16(_mm_unpacklo_epi16(row4(2), row4(3)), c34)),
                                       _mm_add_epi32(_mm_madd_epi16(_mm_unpacklo_epi16(row4(4), row4(5)), c56), rnd));
      const __m128i p16 = _mm_packus_epi32(_mm_srai_epi32(lo, 14), _mm_setzero_si128());
      const int p4 = _mm_cvtsi128_si32(_mm_packus_epi16(p16, p16));
      std::memcpy(pred + i * 4, &p4, 4);
    } else {
      for (int j = 0; j < w; j++) {
        int v = bias_round;
        for (int k = 1; k < 7; k++) v += ty[k] * a[(k - 1) * w + j];
        pred[i * w + j] = static_cast<uint8_t>(std::clamp(v >> 14, 0, 255));
      }
    }
  }
}

}  // namespace

// C4 (exact speedups): predict_ref()'s integers by predict_chroma()'s kernel (horizontal sums in int16, vertical by madd;
// the same taps and one rounding), whole-pel MVs as a copy (tap 128 at k = 3 gives the sample itself).
void predict(const celv2::Plane& r, int x, int y, int w, int h, int qx, int qy, uint8_t* pred) {
  const int ix = x + (qx >> 2), iy = y + (qy >> 2), fx = qx & 3, fy = qy & 3;
  if (!fx && !fy) {
    const bool inside = ix >= 0 && ix + w <= r.w;
    for (int i = 0; i < h; i++) {
      const uint8_t* const row = r.p + static_cast<size_t>(std::clamp(iy + i, 0, r.h - 1)) * r.stride;
      if (inside)
        std::memcpy(pred + i * w, row + ix, w);
      else
        for (int j = 0; j < w; j++) pred[i * w + j] = row[std::clamp(ix + j, 0, r.w - 1)];
    }
    return;
  }
  int16_t tx[8], ty[8];
  for (int k = 0; k < 8; k++) tx[k] = static_cast<int16_t>(celv2::subpel_tap(fx, k)), ty[k] = static_cast<int16_t>(celv2::subpel_tap(fy, k));
  predict_8tap(r, ix - 3, iy - 3, w, h, tx, ty, pred);
}

// X_UV part 4: a chroma block's prediction as the coder makes it: the MV (luma eighths) in sixteenths of a chroma sample
// and the frame's filter, EIGHTTAP_REGULAR, at its 16 phases (its 4-tap kernel along a side of 4 or less, as
// av2_get_interp_filter_params_with_block_size()); rounded once, as predict().
// In AVX2 (docs/superpowers/specs/2026-11-21-full-search-speed-design.md), the scalar form's integers: taps 1 to 6 only
// (0 and 7 are 0 in both tables); a row read in place unless a tap leaves the plane, else once through the clamp into a
// copy; horizontal sums in int16 less 16384 (they lie in [-7140, 39780]); vertical sums by madd in int32 plus
// 16384 x 128 (every kernel sums to 128). check_chroma_kernels() checks what this rests on.
void predict_chroma(const celv2::Plane& r, int x, int y, int w, int h, int mvx, int mvy, uint8_t* pred) {
  const InterpFilterParams* const px = av2_get_interp_filter_params_with_block_size(EIGHTTAP_REGULAR, w);
  const InterpFilterParams* const py = av2_get_interp_filter_params_with_block_size(EIGHTTAP_REGULAR, h);
  const int16_t* const tx = av2_get_interp_filter_subpel_kernel(px, mvx & SUBPEL_MASK);
  const int16_t* const ty = av2_get_interp_filter_subpel_kernel(py, mvy & SUBPEL_MASK);
  predict_8tap(r, x + (mvx >> SUBPEL_BITS) - 3, y + (mvy >> SUBPEL_BITS) - 3, w, h, tx, ty, pred);  // 8 taps (check_chroma_kernels())
}

namespace {

// predict_chroma()'s self-check, once a process with X_UV: at every quarter phase (16ths 4q) of 8-wide blocks its
// taps are predict()'s (AV2's EIGHTTAP_REGULAR), so the two must agree sample for sample.
void check_predict_chroma(const celv2::Plane& r) {
  uint8_t a[64], b[64];
  for (int q = 0; q < 16; q++) {
    const int qx = q & 3, qy = q >> 2, ix = (q * 7) % 5 - 2, iy = (q * 3) % 5 - 2;
    predict(r, 8, 8, 8, 8, 4 * ix + qx, 4 * iy + qy, a);
    predict_chroma(r, 8, 8, 8, 8, 16 * ix + 4 * qx, 16 * iy + 4 * qy, b);
    if (std::memcmp(a, b, sizeof a)) throw std::logic_error("rd_pass: predict_chroma() differs from predict()");
  }
}

// What predict_chroma()'s AVX2 form rests on, once a process beside check_predict_chroma(): AVM's two tables (a side over
// 4, of 4 or less) have 8 taps, entries 0 and 7 at 0 at every phase, each kernel sums to 128, and a row's horizontal sum
// less 16384 lies inside int16.
void check_chroma_kernels() {
  for (const int side : {4, 8}) {
    const InterpFilterParams* const f = av2_get_interp_filter_params_with_block_size(EIGHTTAP_REGULAR, side);
    bool ok = f->taps == 8 && SUBPEL_MASK == 15;
    for (int ph = 0; ok && ph < 16; ph++) {
      const int16_t* const t = av2_get_interp_filter_subpel_kernel(f, ph);
      int sum = 0, neg = 0, pos = 0;
      for (int k = 0; k < 8; k++) sum += t[k], (t[k] < 0 ? neg : pos) += t[k];
      ok = sum == 128 && !t[0] && !t[7] && neg * 255 - 16384 >= INT16_MIN && pos * 255 - 16384 <= INT16_MAX;
    }
    if (!ok) throw std::logic_error("rd_pass: predict_chroma()'s kernels are not as its AVX2 form assumes");
  }
}

// What predict()'s use of predict_8tap() rests on (C4), once a process: celv2::subpel_tap()'s quarter phases have taps 0
// and 7 at 0, sum to 128, and a row's sum less 16384 lies inside int16.
void check_luma_taps() {
  for (int q = 0; q < 4; q++) {
    int sum = 0, neg = 0, pos = 0;
    for (int k = 0; k < 8; k++) sum += celv2::subpel_tap(q, k), (celv2::subpel_tap(q, k) < 0 ? neg : pos) += celv2::subpel_tap(q, k);
    if (sum != 128 || celv2::subpel_tap(q, 0) || celv2::subpel_tap(q, 7) || neg * 255 - 16384 < INT16_MIN || pos * 255 - 16384 > INT16_MAX)
      throw std::logic_error("rd_pass: predict()'s taps are not as predict_8tap() assumes");
  }
}

// The block's luma cost: its largest transform, or for a 64-wide or -high block also 32x32 parts
// (what TileCoder::choose_tx_partition() picks from).
// Its two sums into r (R1): all the parts where full, else stopped once they cost more at lam (the same choice: a
// cost only grows as parts are added).
void luma_costs(const int16_t* res, int w, int h, const RdPassParams& p, int64_t lam, const int16_t* src, double psy,
                double trellis, bool full, TrialRec& r) {
  r.luma = tx_cost(res, w, tx_of(w, h), p, src, psy, trellis);
#ifdef CELV2_ORACLE
  if (std::min(w, h) < 32) return;  // avmenc's 64x16 and the like: no 32x32 parts
#endif
  if (w != 64 && h != 64) return;
  r.has_parts = true;
  for (int y = 0; y < h && (full || r.parts.j(lam) < r.luma.j(lam)); y += 32)
    for (int x = 0; x < w; x += 32) r.parts += tx_cost(res + y * w + x, w, TX_32X32, p, src ? src + y * w + x : nullptr, psy, trellis);
}
Cost luma_pick(const TrialRec& r, int64_t lam) { return r.has_parts && r.parts.j(lam) < r.luma.j(lam) ? r.parts : r.luma; }
Cost residual_cost(const int16_t* res, int w, int h, const RdPassParams& p, int64_t lam, const int16_t* src = nullptr,
                   double psy = 0, double trellis = 0) {
  TrialRec r;
  luma_costs(res, w, h, p, lam, src, psy, trellis, false, r);
  return luma_pick(r, lam);
}

// C5 (exact speedups): the inter MVs block() has tried, as same() and --alt q read them: no initializers, so its
// 594-entry array is not written whole on every call (BlockDecision's defaults were 9.5 kB a call).
struct Tried {
  uint8_t ref, ref2;
  int16_t mv_col, mv_row, mv2_col, mv2_row;
  Tried& operator=(const BlockDecision& d) {
    ref = d.ref, ref2 = d.ref2, mv_col = d.mv_col, mv_row = d.mv_row, mv2_col = d.mv2_col, mv2_row = d.mv2_row;
    return *this;
  }
};
// C5: a square's MV pool (its own 5 blocks, its parent, its 4 children: at most 10) on the stack, not the heap.
struct Pool {
  int k[10];
  int n = 0;
  void push_back(int v) { k[n++] = v; }
  const int* begin() const { return k; }
  const int* end() const { return k + n; }
};

struct Pass {
  const celv2::Plane& s;
  const std::vector<celv2::Plane>& refs;
  int sb_x, sb_y;
  const RdPassParams& p;
  const std::vector<BlockCandidates>& cands;
  bool inter_frame;
  const Frame420& f;
  const std::vector<int16_t>& wide_mv;  // SbDecision::wide_mv
  const celv2::Plane* chroma_src;      // U, V (W4)
  const std::vector<std::array<celv2::Plane, 2>>& chroma_refs;  // each reference's U, V
  int64_t lam;  // rdi::lam_of(p.qindex, p.bit_weight)
  // SbDecision::rd_counts and the GPU's records (null counts: the CPU scores every trial).
  const uint8_t* counts = nullptr;
  const int32_t* first = nullptr;
  const RdRec* recs = nullptr;
  const RdParts* parts = nullptr;
  const RdUv* buv = nullptr;
  int cap = 0;
  int stride = SbDecision::kRdSlots;
  const int32_t* vt = nullptr;  // SbDecision::rd_trials (CELV2_RD_VERIFY: each GPU record checked in trial())
  mutable const TrialRec* gpu = nullptr;  // score()'s GPU record for the trial() it calls (null: none)
  // T36 (CELV2_BOUND): the J an inter trial must beat (score()'s best so far; kInf: none) and its side bits, for the
  // trial() it calls; inter_rec() reads them on a miss and skips chroma where luma alone already loses. I0: an intra
  // trial's, the same way in intra_rec().
  mutable int64_t cut = kInf, cut_side = 0;
  mutable const TrialRec* redo = nullptr;  // T36: a luma-only record inter_rec() completes (its chroma alone computed)
  int64_t lam_uv = 0;  // --rd-chroma: uv_lam()
  const RdPassParams* pu = &p;  // chroma's costs: p, or 22e's copy (X_UVPLAIN=1)
  TrialTable* tt = nullptr;  // R1: the superblock's trial records (null: each trial computed)
  bool tv = false;           // ... each hit checked (CELV2_TRIAL_VERIFY)
  const TrialKeep* keep = nullptr;  // R2 (p): the main tree's records, read before tt
  // W1: the 64x64's four quarter subtrees, computed already (square(0, ...) takes them instead of recursing).
  struct Quarters {
    std::vector<Part> tree[4];
    std::vector<BlockDecision> blocks[4];
    int64_t j[4] = {};
  };
  const Quarters* top = nullptr;
  // C1 (exact speedups): an intra block's chroma DC and CfL, by block (sb_blocks.h's b): uv_rec()'s first trial of the
  // block fills its entry, the others read it. Both read only the source, the geometry and this pass's parameters.
  struct UvBlock {
    bool have = false;
    int a[2] = {};  // CfL's alphas (both 0: no CfL)
    Cost dc[2], cfl[2];
  };
  mutable std::vector<UvBlock> uv_blk;  // kSbBlocks entries once used (a W1 copy of the pass has its own)

  int64_t of_bits(double bits) const { return lam * rdi::bits512(bits); }

  // A trial's cost from its record, as inter_cost() / intra_cost() / split_chroma() sum it at this pass's lam.
  Cost rebuild(const TrialRec& r, int mode) const {
    Cost c = luma_pick(r, lam);
    if (r.uv == 1)
      for (int pl = 0; pl < 2; pl++) c += uv_scaled(r.c[0][pl]);
    if (r.uv == 2) c += uv_pick(r, mode);
    return c;
  }
  // R1: trial `key`'s cost from p's kept main-tree records (R2), the superblock's table, or from make(full) (its record), then kept. CELV2_TRIAL_VERIFY:
  // a hit's record is made again and compared field by field, and every cost against the record made as without
  // the table (the 64 parts' stop); a difference throws.
  // G1: a GPU record (gpu, from score()) stands for make(true) on a miss; CELV2_RD_VERIFY compares it with make(true).
  template <class F>
  Cost trial(const TrialKey& key, int mode, F make) const {
    const TrialRec* const g = std::exchange(gpu, nullptr);
    const int64_t cj = tv ? kInf : std::exchange(cut, kInf);  // T36's bound (kInf: none); off under CELV2_TRIAL_VERIFY
    cut = kInf;
    auto made = [&](bool full) {  // make, with the bound
      cut = cj;
      TrialRec r = make(full);
      cut = kInf;
      return r;
    };
    if (g && vt && !(make(true) == *g)) {
      char m[200];
      std::snprintf(m, sizeof m, "rd_pass: CELV2_RD_VERIFY: superblock (%d, %d) trial %08x %08x %08x %08x %08x: the GPU's costs differ",
                    sb_x, sb_y, key.k[0], key.k[1], key.k[2], key.k[3], key.k[4]);
      throw std::logic_error(m);
    }
    uint32_t s = 0;
    TrialRec kept;
    const TrialRec* hit = nullptr;
    if (keep && keep->find(key, kept)) hit = &kept, t_keep_hits++;
    else if (tt) hit = tt->find(key, s);
    else return rebuild(g ? *g : made(false), mode);
    if (hit) t_trial_hits++;
    // T36: a luma-only record (another tree's bound) this caller does not lose on luma alone: made whole, in place
    if (hit && hit->part && !(cj < kInf && luma_pick(*hit, lam).j(lam, cut_side) >= cj)) {
      if (celv2::rd_stats()) celv2::count(celv2::Count::BoundRedo);
      redo = hit;
      const TrialRec whole = g ? *g : make(true);  // made(true)'s record: tt's misses are made full
      redo = nullptr;
      const_cast<TrialRec&>(*hit) = whole;  // tt's record, or keep's copy (kept)
    }
    const TrialRec r = hit ? *hit : g ? *g : made(true);
    if (!hit) tt->add(key, s, r);  // tt is set: a miss without it returned above
    const Cost c = rebuild(r, mode);
    if (tv && ((hit && !(make(true) == r)) || !(rebuild(make(false), mode) == c))) {
      char m[200];
      std::snprintf(m, sizeof m, "rd_pass: CELV2_TRIAL_VERIFY: superblock (%d, %d) trial %08x %08x %08x %08x %08x (%s) differs",
                    sb_x, sb_y, key.k[0], key.k[1], key.k[2], key.k[3], key.k[4], hit ? "hit" : "miss");
      throw std::logic_error(m);
    }
    return c;
  }
  TrialKey key_of(int x, int y, int w, int h, int kind, int mode, const BlockDecision* a, const BlockDecision* b) const {
    auto mv = [](int col, int row) { return static_cast<uint32_t>(static_cast<uint16_t>(col)) | static_cast<uint32_t>(static_cast<uint16_t>(row)) << 16; };
    TrialKey k;
    k.k[0] = mv(x, y);
    k.k[1] = static_cast<uint32_t>(w) | static_cast<uint32_t>(h) << 8 | static_cast<uint32_t>(kind) << 16 | static_cast<uint32_t>(static_cast<uint8_t>(mode)) << 24;
    if (a && b) {  // split_chroma()'s inter halves: each half's reference and MV
      k.k[2] = a->ref | b->ref << 8, k.k[3] = mv(a->mv_col, a->mv_row), k.k[4] = mv(b->mv_col, b->mv_row);
    } else if (a) {
      const bool single = a->ref2 == BlockDecision::kSingleRef;
      k.k[2] = a->ref | a->ref2 << 8, k.k[3] = mv(a->mv_col, a->mv_row), k.k[4] = single ? 0 : mv(a->mv2_col, a->mv2_row);
    }
    return k;
  }

  // X_UV part 2: a chroma cost on the coder's scale, its distortion times uv_d and its bits weighed at lam_uv (as bits
  // at lam, so the trial's J stays d + lam x bits).
  Cost uv_scaled(Cost c) const {
    if (!p.uv) return c;
    if (p.uv_d != 1) c.d = std::llround(static_cast<double>(c.d) * p.uv_d);
    if (lam_uv != lam && lam > 0) c.bits = std::llround(static_cast<double>(c.bits) * lam_uv / lam);
    return c;
  }

  // The source sample, the edge repeated past the frame.
  int src(int y, int x) const { return s.at(y, x); }

  // --psy-trellis: the block's weight times the strength (0: off).
  double trellis_of(int x, int y, int w, int h) const {
    if (p.trellis <= 0 || !p.map) return 0;
    return p.trellis * celv2::psy_weight(*p.map, x, y, w, h, p.psy_lines ? celv2::PsyRule::Line : celv2::PsyRule::Texture);
  }

  // --psy-rd: the block's weight times the strength (0: off), and its source samples into out.
  double psy_of(int x, int y, int w, int h, int16_t* out) const {
    if (p.psy <= 0 || !p.map) return 0;
    const double wt = p.psy * celv2::psy_weight(*p.map, x, y, w, h, p.psy_lines ? celv2::PsyRule::Line : celv2::PsyRule::Texture);
    if (wt <= 0) return 0;
    for (int i = 0; i < h; i++)
      for (int j = 0; j < w; j++) out[i * w + j] = static_cast<int16_t>(src(y + i, x + j));
    return wt;
  }

  // The predictor of a reference's MV (shortcut for the coder's MV stack): the enclosing block's engine MV for it.
  void pred_mv(int pred, int r, int& row, int& col) const {
    const BlockCandidates& pc = cands[pred];
    if (r < BlockCandidates::kRefs && pc.ref_cost[r] != UINT32_MAX) {
      row = pc.ref_mv_row[r], col = pc.ref_mv_col[r];
    } else if (pc.inter_cost != INT64_MAX && pc.inter.ref == r) {
      row = pc.inter.mv_row, col = pc.inter.mv_col;
    } else {
      row = col = 0;
    }
  }
  // The side prices: an inter block's side bits (1/512 bit) from the frame's CDFs: NEARMV where its MV is block
  // pred's for its reference, else NEWMV. The MV difference is not priced: from the CDFs' shell classes, against this
  // predictor or the squares left and above too, it lost on anime (docs/design/tried-not-kept.md).
  // Without them (X_SIDE=0): the constants.
  // (x, y): the block's top left in the frame (X_MVS_IN's cell).
  int64_t inter_side(const BlockDecision& d, int x, int y, int w, int h, int pred) const {
    const bool comp = d.ref2 != BlockDecision::kSingleRef && std::min(w, h) >= 8, sub8 = std::min(w, h) < 8;
    if (!p.side) return 512 * (comp ? kCompoundBits + d.ref + d.ref2 : celv2::inter_bits(d.ref));
    const SideCosts& t = *p.side;
    bool at_near = false;
    if (comp) {
      int64_t mvs = 0;
      // Each MV against its own reference's stack as a NEWMV, summed (stage A's form; the pair's joint stack not priced).
      const int64_t a = stack_bits(d.ref, d.mv_row, d.mv_col, x, y, false, at_near);
      const int64_t b = stack_bits(d.ref2, d.mv2_row, d.mv2_col, x, y, false, at_near);
      if (a >= 0 && b >= 0) mvs = a + b;
#ifdef CELV2_MVS_GATE
      // X_MVCB: kSideCompBias swept again (the spec, amended 2026-11-16: it stood in for what is now priced).
      static const int bias = std::getenv("X_MVCB") ? std::atoi(std::getenv("X_MVCB")) : kSideCompBias;
#else
      constexpr int bias = kSideCompBias;
#endif
      return t.inter_block + t.compound + t.ref[std::min<int>(d.ref, 7)] + t.ref[std::min<int>(d.ref2, 7)] + t.new_new +
             bias * 512 + mvs;
    }
    // 8x4 / 4x8: the writer codes no skip_mode, is_inter (forced, offset_started) or comp flag (is_comp_ref_allowed);
    // a compound candidate of that size comes here as single (comp is false), as the writer codes it from d.ref.
    const int flags = sub8 ? t.skip_txfm : t.inter_block + t.single;
    const int64_t s = stack_bits(d.ref, d.mv_row, d.mv_col, x, y, true, at_near);
    if (s >= 0) return flags + t.ref[std::min<int>(d.ref, 7)] + (at_near ? t.nearmv : t.newmv) + s;
    int row, col;
    pred_mv(pred, d.ref, row, col);
    return flags + t.ref[std::min<int>(d.ref, 7)] + (d.mv_row == row && d.mv_col == col ? t.nearmv : t.newmv);
  }
  // The MV price (RdPassParams::mvs): the MV (row, col) of reference r against that reference's stack in the cell at (x, y),
  // as BlockWriter estimates it, in 1/512 bit: where single and an entry equals it, NEARMV (at_near), the entry's index
  // + 1; else NEWMV from the nearest entry by L1 (the first such), its index + 1 and X_MVW x mvd_comp_bits() of the
  // difference. -1: no stack there.
  mutable bool unpriced = false;  // X_MVA1: inter_side() as without the price, for the J handed up
  int64_t stack_bits(int r, int row, int col, int x, int y, bool single, bool& at_near) const {
    const int16_t* const s = p.mvs && !unpriced ? p.mvs->stack(x / 8, y / 8, r) : nullptr;
    if (!s) return -1;
    int k = 0, best = INT_MAX;
    for (int i = 0; i < p.mvs->nmv; i++) {
      if (single && s[2 * i] == row && s[2 * i + 1] == col) return at_near = true, 512 * (i + 1);
      const int dist = std::abs(s[2 * i] - row) + std::abs(s[2 * i + 1] - col);
      if (dist < best) best = dist, k = i;
    }
    at_near = false;
    const int bits = celv2::mvd_comp_bits(row - s[2 * k]) + celv2::mvd_comp_bits(col - s[2 * k + 1]);
    return 512 * (k + 1) + std::llround(512 * celv2::mvs::weight() * bits);
  }
  // An intra block's side bits (1/512 bit).
  int64_t intra_side(int mode) const { return 512 * (celv2::mode_bits(mode) + (inter_frame ? celv2::kIntraInInterBits : 0)); }

  // inter_cost() / intra_cost(): a trial's residual part, what a GPU slot holds (C17 step 2d); the side bits apart.
  Cost inter_cost(const BlockDecision& d, int x, int y, int w, int h) const {
    if (celv2::rd_stats()) {
      note_trial(x, y, w, h, -1, &d);
      celv2::count(celv2::Count::InterCalls);
      uint64_t k = 0xcbf29ce484222325ull;
      for (const int v : {x, y, w, h, int{d.ref}, int{d.mv_col}, int{d.mv_row}, int{d.ref2}, int{d.mv2_col}, int{d.mv2_row}})
        k = mix(k, static_cast<uint32_t>(v));
      if (!t_seen_inter.insert(k).second) celv2::count(celv2::Count::InterRepeats);
    }
    if (g_rd_trials) g_rd_trials->push_back(RdTrial{x, y, w, h, -1, d});
    celv2::RdTimer timer(celv2::RdPart::InterCost);
    return trial(key_of(x, y, w, h, 1, -1, &d, nullptr), -1, [&](bool full) { return inter_rec(d, x, y, w, h, full); });
  }
  TrialRec inter_rec(const BlockDecision& d, int x, int y, int w, int h, bool full) const {
    TrialRec rec;
    int16_t res[64 * 64];
    const celv2::Plane& r0 = refs[d.ref];
    const int mx = d.mv_col / 2, my = d.mv_row / 2;  // quarter pels
    // AV2 has no compound 8x4 / 4x8 blocks (is_comp_ref_allowed): the coder predicts them from d.ref.
    // shortcut: 8x4/4x8 only; thin 4xN (4x16, 16x4; ORACLE leaf() alone) codes skip_mode and comp, priced here as single.
    const bool comp = d.ref2 != BlockDecision::kSingleRef && std::min(w, h) >= 8;
    const int mx2 = d.mv2_col / 2, my2 = d.mv2_row / 2;
    uint8_t p0[64 * 64], p1[64 * 64];
    if (const TrialRec* const from = std::exchange(redo, nullptr)) {  // T36: its luma as made, chroma below
      rec = *from, rec.part = false;
    } else {
      {
        celv2::RdTimer tp(celv2::RdPart::InterPred);
        predict(r0, x, y, w, h, mx, my, p0);
        if (comp) predict(refs[d.ref2], x, y, w, h, mx2, my2, p1);
      }
      {
        celv2::RdTimer tr(celv2::RdPart::InterRes);
        if (comp) celv2::average_into(p0, p1, w * h);
        celv2::block_residual(s, x, y, w, h, p0, res);
      }
      int16_t sblk[64 * 64];
      double psy, trellis;
      {
        celv2::RdTimer tq(celv2::RdPart::PsyOf);
        psy = psy_of(x, y, w, h, sblk), trellis = trellis_of(x, y, w, h);
      }
      luma_costs(res, w, h, p, lam, sblk, psy, trellis, full, rec);
      // T36: chroma's J is >= 0 (squared error and bits >= 0, uv_d >= 0, lam_uv >= 0), so a trial whose luma alone
      // reaches cut cannot win score()'s strict `<`: its chroma is not computed (the record marked part)
      if (cut < kInf && p.chroma && std::min(w, h) >= 8 && p.uv_d >= 0 && lam_uv >= 0 && luma_pick(rec, lam).j(lam, cut_side) >= cut) {
        if (celv2::rd_stats()) celv2::count(celv2::Count::BoundSkip);
        return rec.part = true, rec;
      }
    }
    if (p.chroma && std::min(w, h) >= 8 && celv2::rd_stats()) celv2::count(celv2::Count::BoundUv);
    std::optional<celv2::HotScope> hc;  // the loop below, timed as chroma
    if (p.chroma && std::min(w, h) >= 8) hc.emplace(celv2::Stage::Chroma), rec.uv = 1;
    if (p.chroma && std::min(w, h) >= 8)
      for (int pl = 0; pl < 2; pl++) {
        const int cw = w / 2, ch = h / 2;
        {
          celv2::RdTimer tp(celv2::RdPart::InterPred);
          chroma_pred(d, pl, x / 2, y / 2, cw, ch, comp, p0);
        }
        {
          celv2::RdTimer tr(celv2::RdPart::InterRes);
          celv2::block_residual(chroma_src[pl], x / 2, y / 2, cw, ch, p0, res);
        }
        note_uv();
        rec.c[0][pl] = residual_cost(res, cw, ch, *pu, lam);
      }
    return rec;
  }

  // Chroma plane pl's prediction of the cw x ch chroma block at (cx, cy) from inter decision d (comp: averaged with
  // its second reference), into out (stride cw).
  void chroma_pred(const BlockDecision& d, int pl, int cx, int cy, int cw, int ch, bool comp, uint8_t* out) const {
    uint8_t p1[32 * 32];
    if (p.uv) {  // X_UV part 4: the coder's precision and filter
      predict_chroma(chroma_refs[d.ref][pl], cx, cy, cw, ch, d.mv_col, d.mv_row, out);
      if (!comp) return;
      predict_chroma(chroma_refs[d.ref2][pl], cx, cy, cw, ch, d.mv2_col, d.mv2_row, p1);
      return celv2::average_into(out, p1, cw * ch);
    }
    // shortcut (W4): chroma MVs rounded to quarter pels, where the coder has sixteenths; enough to measure.
    predict(chroma_refs[d.ref][pl], cx, cy, cw, ch, d.mv_col / 2 / 2, d.mv_row / 2 / 2, out);
    if (!comp) return;
    predict(chroma_refs[d.ref2][pl], cx, cy, cw, ch, d.mv2_col / 2 / 2, d.mv2_row / 2 / 2, p1);
    celv2::average_into(out, p1, cw * ch);
  }

  // X_UV part 1: the 4x4 chroma of the 8x8 area at (x, y) split in two (dir 0: 8x4 halves a, b; 1: 4x8), coded once
  // with the second block (AV2's chroma reference). Inter (inter frames force it on these halves): each half's own
  // part from its own MV, as AVM's build_inter_predictors_sub8x8(); intra: chosen with the second block's mode
  // (intra_chroma()).
  Cost split_chroma(int x, int y, int dir, const BlockDecision& a, const BlockDecision& b) const {
    celv2::HotScope hc(celv2::Stage::Chroma);
    celv2::RdTimer timer(celv2::RdPart::SplitChroma);
    if (!(a.inter && b.inter)) {
      const int mode = static_cast<int>(b.intra);
      return trial(key_of(x, y, 8, 8, 3, mode, nullptr, nullptr), mode, [&](bool) {
        TrialRec r;
        uv_rec(mode, x, y, 8, 8, r);
        return r;
      });
    }
    return trial(key_of(x, y, 8, 8, 2, dir, &a, &b), -1, [&](bool) { return split_rec(x, y, dir, a, b); });
  }
  TrialRec split_rec(int x, int y, int dir, const BlockDecision& a, const BlockDecision& b) const {
    const int cx = x / 2, cy = y / 2;
    TrialRec rec;
    rec.uv = 1;
    for (int pl = 0; pl < 2; pl++) {
      uint8_t pred[16], half[8];
      for (int k = 0; k < 2; k++) {
        const int ox = dir ? 2 * k : 0, oy = dir ? 0 : 2 * k, hw = dir ? 2 : 4, hh = dir ? 4 : 2;
        chroma_pred(k ? b : a, pl, cx + ox, cy + oy, hw, hh, false, half);
        for (int i = 0; i < hh; i++)
          for (int j = 0; j < hw; j++) pred[(oy + i) * 4 + ox + j] = half[i * hw + j];
      }
      int16_t res[16];
      celv2::block_residual(chroma_src[pl], cx, cy, 4, 4, pred, res);
      note_uv();
      rec.c[0][pl] = residual_cost(res, 4, 4, *pu, lam);
    }
    return rec;
  }

  // X_UV part 3: the chroma of an intra block (luma at (x, y), w x h, mode `mode`) as the coder would choose it, U
  // and V sharing the mode: the least of the luma mode's direction, DC and CfL (each plane's alpha fitted on the
  // source's luma by least squares, rounded to CfL's alphabet), each with its side bits.
  // intra_chroma() in two: its candidates' costs into r (uv_rec()), then the choice at this pass's lam (uv_pick()).
  void uv_rec(int mode, int x, int y, int w, int h, TrialRec& r) const {
    celv2::HotScope hc(celv2::Stage::Chroma);
    celv2::RdTimer timer(celv2::RdPart::UvRec);
    const int cw = w / 2, ch = h / 2, cx = x / 2, cy = y / 2, n = cw * ch;
    uint8_t dc[2][32 * 32], pred[32 * 32];
    int16_t res[32 * 32];
    r.uv = 2;
    auto planes = [&](const uint8_t* u, const uint8_t* v, Cost* out) {  // the two planes' predictions in u, v
      for (int pl = 0; pl < 2; pl++) {
        celv2::block_residual(chroma_src[pl], cx, cy, cw, ch, pl ? v : u, res);
        note_uv();
        out[pl] = residual_cost(res, cw, ch, *pu, lam);
      }
    };
    // C1: the block's entry (null: off, --psy-* as R, or not one of the superblock's blocks)
    const int um = p.psy <= 0 && p.trellis <= 0 ? uv_block_mode() : 0;
    const int b = um ? block_of(key_of(x, y, w, h, 0, 0, nullptr, nullptr), sb_x, sb_y) : -1;
    if (b >= 0 && uv_blk.empty()) uv_blk.resize(celv2::kSbBlocks);
    UvBlock* const e = b >= 0 ? &uv_blk[b] : nullptr;
    const bool hit = e && e->have;
    if (hit) {
      r.c[0][0] = e->dc[0], r.c[0][1] = e->dc[1];
    } else {
      for (int pl = 0; pl < 2; pl++) celv2::intra_pred_block(chroma_src[pl], cx, cy, cw, ch, 0, dc[pl]);
      planes(dc[0], dc[1], r.c[0]);
    }
    if (mode != 0) {
      uint8_t pv[32 * 32];
      celv2::intra_pred_block(chroma_src[0], cx, cy, cw, ch, mode, pred);
      celv2::intra_pred_block(chroma_src[1], cx, cy, cw, ch, mode, pv);
      planes(pred, pv, r.c[1]), r.dir = true;
    }
    if (hit) {
      t_uv_hits++;
      if (e->a[0] || e->a[1]) r.c[2][0] = e->cfl[0], r.c[2][1] = e->cfl[1], r.cfl = true, r.cfl_side = cfl_side(e->a);
      if (um == 2) {  // computed again (it refills the entry with what it computes)
        TrialRec f;  // r's luma (intra_rec() set it before), uv_rec()'s chroma computed again
        f.luma = r.luma, f.parts = r.parts, f.has_parts = r.has_parts;
        e->have = false;
        uv_rec(mode, x, y, w, h, f);
        if (!(f == r)) {
          char m[160];
          std::snprintf(m, sizeof m, "rd_pass: CELV2_UV_BLOCK=2: superblock (%d, %d) block %d mode %d: the kept chroma differs", sb_x, sb_y, b, mode);
          throw std::logic_error(m);
        }
      }
      return;
    }
    // CfL: the source luma averaged 2x2 less its mean (AVM's 4:2:0 subsampling), alpha in eighths on DC's prediction.
    std::optional<celv2::RdTimer> fit(std::in_place, celv2::RdPart::CflFit);
    double lac[32 * 32], mean = 0, ll = 0;
    for (int i = 0; i < ch; i++)
      for (int j = 0; j < cw; j++) {
        const int sy = y + 2 * i, sx = x + 2 * j;
        mean += lac[i * cw + j] = (src(sy, sx) + src(sy, sx + 1) + src(sy + 1, sx) + src(sy + 1, sx + 1)) / 4.0;
      }
    mean /= n;
    for (int k = 0; k < n; k++) lac[k] -= mean, ll += lac[k] * lac[k];
    int a[2];
    uint8_t cfl[2][32 * 32];
    for (int pl = 0; pl < 2; pl++) {
      double lc = 0;
      for (int i = 0; i < ch; i++)
        for (int j = 0; j < cw; j++) lc += lac[i * cw + j] * (chroma_src[pl].at(cy + i, cx + j) - dc[pl][i * cw + j]);
      a[pl] = ll > 0 ? std::clamp(static_cast<int>(std::lround(8 * lc / ll)), -CFL_ALPHABET_SIZE, CFL_ALPHABET_SIZE) : 0;
      for (int k = 0; k < n; k++)
        cfl[pl][k] = static_cast<uint8_t>(std::clamp(dc[pl][k] + static_cast<int>(std::lround(a[pl] * lac[k] / 8)), 0, 255));
    }
    fit.reset();
    if (a[0] || a[1]) planes(cfl[0], cfl[1], r.c[2]), r.cfl = true, r.cfl_side = cfl_side(a);
    if (e) *e = UvBlock{true, {a[0], a[1]}, {r.c[0][0], r.c[0][1]}, {r.c[2][0], r.c[2][1]}};
  }
  // CfL's side bits for alphas a (not both 0).
  int64_t cfl_side(const int* a) const {
    const SideCosts* const t = p.side;
    const int su = a[0] == 0 ? CFL_SIGN_ZERO : a[0] < 0 ? CFL_SIGN_NEG : CFL_SIGN_POS;
    const int sv = a[1] == 0 ? CFL_SIGN_ZERO : a[1] < 0 ? CFL_SIGN_NEG : CFL_SIGN_POS;
    const int js = su * CFL_SIGNS + sv - 1;
    int64_t side = 512 * 8;  // shortcut: X_SIDE=0's guess
    if (t) {
      side = t->cfl_head + t->cfl_sign[js];
      if (a[0]) side += t->cfl_alpha[CFL_CONTEXT_U(js)][std::abs(a[0]) - 1];
      if (a[1]) side += t->cfl_alpha[CFL_CONTEXT_V(js)][std::abs(a[1]) - 1];
    }
    return side;
  }
  Cost uv_pick(const TrialRec& r, int mode) const {
    const SideCosts* const t = p.side;
    // The chroma mode list (get_uv_intra_mode_set()): a directional luma mode first, then DC, SMOOTH(_V, _H), PAETH.
    const bool dir = mode == 1 || mode == 2 || mode >= 7;  // celv2's V, H, D45-D203
    auto uv_side = [&](int m) -> int64_t {
      const int idx = dir ? (m == mode ? 0 : 1) : m == 0 ? 0 : m - 2;  // celv2's SMOOTH, _V, _H, PAETH are 3-6
      // shortcut: without the side prices (X_SIDE=0) a bit for the first index, 3 for the others; experiments only.
      return t ? t->uv_mode[dir][idx] : 512 * (idx ? 3 : 1);
    };
    Cost best;
    int64_t best_j = kInf;
    auto take = [&](const Cost* pc, int64_t side) {
      Cost c;
      for (int pl = 0; pl < 2; pl++) c += uv_scaled(pc[pl]);
      c.bits += side;
      if (c.j(lam) < best_j) best_j = c.j(lam), best = c;
    };
    take(r.c[0], uv_side(0));
    if (r.dir) take(r.c[1], uv_side(mode));
    if (r.cfl) take(r.c[2], r.cfl_side);
    return best;
  }

  // CELV2_RD_STATS (step 0a): a trial of the w x h block at (x, y), intra mode `mode` or inter d, counted for this
  // thread's tree by R's key (the block, and the mode or the 5 fields block()'s same() compares). A new key adds R's
  // record (spec section 3): key and luma 32 bytes, the 32x32 parts 16, chroma 32 (inter) or 100 (intra, X_UV) bytes.
  void note_trial(int x, int y, int w, int h, int mode, const BlockDecision* d) const {
    using celv2::TreeCount;
    uint64_t k = 0xcbf29ce484222325ull;
    for (const int v : {x, y, w, h, mode}) k = mix(k, static_cast<uint32_t>(v));
    if (d) {
      const bool single = d->ref2 == BlockDecision::kSingleRef;
      for (const int v : {int{d->ref}, int{d->mv_col}, int{d->mv_row}, int{d->ref2}, single ? 0 : int{d->mv2_col}, single ? 0 : int{d->mv2_row}})
        k = mix(k, static_cast<uint32_t>(v));
    }
    const char tree = t_ts.tree;
    celv2::count_tree(tree, d ? TreeCount::Inter : TreeCount::Intra);
    const auto [it, fresh] = t_ts.keys.emplace(k, tree);
    if (!fresh) {
      celv2::count_tree(tree, d ? TreeCount::InterSeen : TreeCount::IntraSeen);
      if (it->second == 'm' || it->second == 'k') celv2::count_tree(tree, d ? TreeCount::InterMain : TreeCount::IntraMain);
      return;
    }
    int bytes = 32 + (w == 64 || h == 64 ? 16 : 0);
    if (std::min(w, h) >= 8) bytes += d ? (p.chroma ? 32 : 0) : p.uv ? 100 : p.chroma ? 32 : 0;
    t_ts.records++, t_ts.bytes += bytes;
    celv2::count_tree(tree, TreeCount::Records), celv2::count_tree(tree, TreeCount::Bytes, bytes);
  }
  void note_uv() const {
    if (celv2::rd_stats()) celv2::count_tree(t_ts.tree, celv2::TreeCount::Chroma);
  }

  Cost intra_cost(int mode, int x, int y, int w, int h) const {
    if (celv2::rd_stats()) note_trial(x, y, w, h, mode, nullptr);
    if (g_rd_trials) g_rd_trials->push_back(RdTrial{x, y, w, h, mode, BlockDecision{}});
    celv2::RdTimer timer(celv2::RdPart::IntraCost);
    return trial(key_of(x, y, w, h, 0, mode, nullptr, nullptr), mode, [&](bool full) { return intra_rec(mode, x, y, w, h, full); });
  }
  TrialRec intra_rec(int mode, int x, int y, int w, int h, bool full) const {
    TrialRec rec;
    int16_t res[64 * 64];
    uint8_t pred[64 * 64];
    const bool uv = (p.uv || p.chroma) && std::min(w, h) >= 8;
    if (const TrialRec* const from = std::exchange(redo, nullptr)) {  // I0: its luma as made, chroma below
      rec = *from, rec.part = false;
    } else {
      {
        celv2::RdTimer tp(celv2::RdPart::IntraPred);
        celv2::intra_pred_block(s, x, y, w, h, mode, pred);  // intra_pred() / dc_value()'s values, the edges read once
        celv2::block_residual(s, x, y, w, h, pred, res);
      }
      int16_t sblk[64 * 64];
      double psy, trellis;
      {
        celv2::RdTimer tq(celv2::RdPart::PsyOf);
        psy = psy_of(x, y, w, h, sblk), trellis = trellis_of(x, y, w, h);
      }
      luma_costs(res, w, h, p, lam, sblk, psy, trellis, full, rec);
      // I0: chroma's J is >= 0 (as T36's; checked below under CELV2_RD_STATS), so a trial whose luma and side bits
      // reach cut cannot win block()'s order: its chroma is not computed (the record marked part)
      if (cut < kInf && uv && p.uv_d >= 0 && lam_uv >= 0 && luma_pick(rec, lam).j(lam, cut_side) >= cut) {
        if (celv2::rd_stats()) celv2::count(celv2::Count::I0Skip);
        return rec.part = true, rec;
      }
    }
    if (p.uv && std::min(w, h) >= 8) {
      uv_rec(mode, x, y, w, h, rec);
    } else if (p.chroma && std::min(w, h) >= 8) {
      rec.uv = 1;
      for (int pl = 0; pl < 2; pl++) {
        // shortcut: the luma mode on chroma, where the coder searches its own and CfL.
        const celv2::Plane& cs = chroma_src[pl];
        const int cw = w / 2, ch = h / 2, cx = x / 2, cy = y / 2;
        celv2::intra_pred_block(cs, cx, cy, cw, ch, mode, pred);
        celv2::block_residual(cs, cx, cy, cw, ch, pred, res);
        note_uv();
        rec.c[0][pl] = residual_cost(res, cw, ch, *pu, lam);
      }
    }
    if (uv && celv2::rd_stats()) {
      if (inter_frame) celv2::count(celv2::Count::I0Uv);
      if (rebuild(rec, mode).j(lam) < luma_pick(rec, lam).j(lam)) throw std::logic_error("rd_pass: I0: an intra trial's chroma J below 0");
    }
    return rec;
  }

  // Bits of the block as a palette, or -1 where it is not one: its colours and index map.
  double palette_bits(int x, int y, int w, int h) const {
    int v[9], n = 0;
    for (int i = 0; i < h; i++)
      for (int j = 0; j < w; j++) {
        const int s0 = src(y + i, x + j);
        if (std::find(v, v + n, s0) != v + n) continue;
        if (n == 8) return -1;
        v[n++] = s0;
      }
    if (n < 2) return -1;
    return celv2::mode_bits(0) + (inter_frame ? celv2::kIntraInInterBits : 0) + 8.0 * n + kPaletteMapBits * w * h * std::log2(n);
  }

  // CELV2_RD_VERIFY: the GPU's trial i (block b's k) against this call (intra mode `mode`, or inter d); a difference
  // throws. trial() checks its record.
  void verify(int b, int k, int i, int mode, const BlockDecision* d) const {
    const int32_t* const g = vt + 4 * static_cast<size_t>(i);
    const bool fields = d ? g[0] == -1 && g[1] == (d->ref | d->ref2 << 8) &&
                                g[2] == static_cast<int32_t>(static_cast<uint16_t>(d->mv_col) | static_cast<uint32_t>(d->mv_row) << 16) &&
                                g[3] == static_cast<int32_t>(static_cast<uint16_t>(d->mv2_col) | static_cast<uint32_t>(d->mv2_row) << 16)
                          : g[0] == mode;
    if (fields) return;
    char m[256];
    std::snprintf(m, sizeof m, "rd_pass: CELV2_RD_VERIFY: superblock (%d, %d) block %d trial %d: gpu %d %d %d %d, cpu %s%d",
                  sb_x, sb_y, b, k, g[0], g[1], g[2], g[3], d ? "inter ref " : "mode ", d ? d->ref : mode);
    throw std::logic_error(m);
  }

  // G1: block b's trial k (intra mode `mode`, or -1: inter) as the GPU scored it, into r as make(true) would make it;
  // false where the GPU left it to the CPU (a flag, past the records, or chroma it does not hold).
  bool gpu_rec(int b, int k, int mode, TrialRec& r) const {
    const int64_t at = static_cast<int64_t>(first[b]) + k;
    if (at < 0 || at >= cap || recs[at].flag) return false;
    const RdRec& g = recs[at];
    int x, y, w, h;
    celv2::sb_block_geom(b, &x, &y, &w, &h);
    r = TrialRec{};
    r.luma = Cost{g.d[0], g.bits[0]};
    if (w == 64 || h == 64) {
      const RdParts& q = parts[b * stride + k];
      if (q.flag) return false;
      r.has_parts = true, r.parts = Cost{q.d, q.bits};
    }
    if (!p.chroma || std::min(w, h) < 8) return true;
    if (!p.uv || !buv) return false;  // the GPU scored no chroma, or W4's (quarter-pel inter, the luma mode's intra)
    if (mode < 0) {
      r.uv = 1, r.c[0][0] = Cost{g.d[1], g.bits[1]}, r.c[0][1] = Cost{g.d[2], g.bits[2]};
      return true;
    }
    const RdUv& u = buv[b];
    if (u.flag) return false;
    r.uv = 2;
    for (int pl = 0; pl < 2; pl++) r.c[0][pl] = Cost{u.d[pl], u.bits[pl]};
    if (mode) {
      r.dir = true;
      for (int pl = 0; pl < 2; pl++) r.c[1][pl] = Cost{g.d[1 + pl], g.bits[1 + pl]};
    }
    if (u.alpha[0] || u.alpha[1]) {
      r.cfl = true, r.cfl_side = cfl_side(u.alpha);
      for (int pl = 0; pl < 2; pl++) r.c[2][pl] = Cost{u.d[2 + pl], u.bits[2 + pl]};
    }
    return true;
  }

  // block()'s scoring hook: trial k of block b (k counts the block's calls), its J. residual() is its residual part,
  // side its side bits; mode the trial's intra mode, or d its inter choice. With the GPU's records (C17 step 2d, G1),
  // residual() takes the trial's record from them where it has one.
  template <class F>
  int64_t score(int b, int& k, int64_t side, int mode, const BlockDecision* d, F residual, int64_t best = kInf) const {
    assert(side >= 0);
    const int i = b * stride + k++;
    if (d ? bound_on() : best < kInf) cut = best, cut_side = side;  // T36, I0: trial() takes them
    if (!counts) return t3_leaf(b, residual(), side);
    if (k > stride) throw std::logic_error("rd_pass: a block's trials past its slots");
    if (k > counts[b]) throw std::logic_error("rd_pass: a trial without a slot");
    if (vt) verify(b, k - 1, i, mode, d);
    TrialRec r;
    if (gpu_rec(b, k - 1, d ? -1 : mode, r)) gpu = &r;
    const Cost c = residual();
    gpu = nullptr;  // residual() took it, or a hit left it
    return t3_leaf(b, c, side);
  }
  int64_t t3_leaf(int b, const Cost& c, int64_t side) const {
    const int64_t j = c.j(lam, side);
    if (t_t3.on && j < t_t3.j[b]) t_t3.j[b] = j, t_t3.d[b] = c.d;
    return j;
  }

  // Block b's best choice and its cost (kInf when it has none); its inter choice also from the
  // inter candidates of the blocks in pool.
  // pred: the block whose engine MVs predict this one's (SideCosts).
  int64_t block(int b, BlockDecision& out, const Pool& pool, int pred) const {
    celv2::RdTimer timer(celv2::RdPart::Block);
    const BlockCandidates& c = cands[b];
    int x, y, w, h;
    celv2::sb_block_geom(b, &x, &y, &w, &h);
    x += sb_x, y += sb_y;
    int64_t best = kInf;
    int trial = 0;  // score()'s index of the block's next trial
#ifdef CELV2_ORACLE
    static const bool g11 = std::getenv("X_G11") != nullptr;  // G1.1's gate: inter frames score these intra blocks too
#else
    constexpr bool g11 = false;
#endif
    const bool own64 = inter_frame && p.intra64_inter;  // --intra64-inter's charge and scale
    // The engine's intra mode, then (--rd-intra) the others. inter_j: I0's best inter J, scored before (kInf: intra
    // first, as without I0); each intra trial's chroma then skipped where its luma and side bits reach the intra
    // best so far (`<` keeps the first) or pass inter_j (inter, scored after today, needs `<`).
    auto intra = [&](int64_t inter_j) {
      auto bound = [&] { return inter_j < kInf ? std::min(best, inter_j + 1) : kInf; };
      best = score(b, trial, intra_side(static_cast<int>(c.intra)), static_cast<int>(c.intra), nullptr,
                   [&] { return intra_cost(static_cast<int>(c.intra), x, y, w, h); }, bound());
      out = BlockDecision{};
      out.w4 = static_cast<uint8_t>(w / 4), out.h4 = static_cast<uint8_t>(h / 4);
      out.intra = c.intra;
      for (int m = 0; m < kIntraModes && p.all_intra_modes; m++) {
        if (m == static_cast<int>(c.intra)) continue;
        const int64_t jm = score(b, trial, intra_side(m), m, nullptr, [&] { return intra_cost(m, x, y, w, h); }, bound());
        if (jm < best) best = jm, out.intra = static_cast<IntraMode>(m);
      }
      if (p.all_intra_modes && celv2::rd_stats()) {
        const int rank = satd_rank(s, x, y, w, h, static_cast<int>(out.intra));
        celv2::count(celv2::Count::RdIntraBlocks);
        if (rank >= 3) celv2::count(celv2::Count::RdIntraMiss3);
        if (rank >= 4) celv2::count(celv2::Count::RdIntraMiss4);
      }
    };
    // I0: inter frames score inter first; the intra trials keep the first slots (the GPU's records follow today's order)
    const bool i0 = inter_frame && std::min(w, h) >= 8 && c.intra_cost != INT64_MAX && c.inter_cost != INT64_MAX && i0_on();
    const int n_intra = p.all_intra_modes ? kIntraModes : 1;
    if (c.intra_cost == INT64_MAX && (!inter_frame || g11 || own64) && p.intra64 && std::max(w, h) == 64) {
      out = BlockDecision{};  // no engine candidate this large: every mode scored here
      out.w4 = static_cast<uint8_t>(w / 4), out.h4 = static_cast<uint8_t>(h / 4);
      for (int m = 0; m < kIntraModes; m++) {
        const int64_t side = own64 ? 512 * (celv2::mode_bits(m) + p.intra64_bits) : intra_side(m);
        const int64_t jm = score(b, trial, side, m, nullptr, [&] { return intra_cost(m, x, y, w, h); });
        if (jm < best) best = jm, out.intra = static_cast<IntraMode>(m);
      }
      if (celv2::rd_stats()) {
        const int rank = satd_rank(s, x, y, w, h, static_cast<int>(out.intra));
        celv2::count(celv2::Count::Intra64Blocks);
        if (rank >= 3) celv2::count(celv2::Count::Intra64Miss3);
        if (rank >= 4) celv2::count(celv2::Count::Intra64Miss4);
      }
      if (!own64 || p.intra64_scale) best = intra64_scaled(best);
    } else if (c.intra_cost != INT64_MAX && !(inter_frame && std::min(w, h) < 8) && !i0) {
      // shortcut: inter frames' 8x4 / 4x8 take no intra: 4:2:0 offset_started forces them inter (the writer's NEARMV); 4:4:4 would.
      intra(kInf);
    }
    if (i0) trial = n_intra;
    if (c.inter_cost != INT64_MAX) {
      const int64_t j = score(b, trial, inter_side(c.inter, x, y, w, h, pred), -1, &c.inter, [&] { return inter_cost(c.inter, x, y, w, h); }, best);
      if (j < best) best = j, out = c.inter;
      // c.inter, the pool's (at most 10), the pairs (at most 6); W1, W2 and W6's; X_MVN's; --alt q's 8 around each single
      Tried tried[(17 + 7 + 7 + 21 + kStackTrials) * 9];
      int n = 0;
      tried[n++] = c.inter;
      auto same = [](const auto& a, const auto& e) {
        return a.ref == e.ref && a.mv_col == e.mv_col && a.mv_row == e.mv_row && a.ref2 == e.ref2 &&
               (a.ref2 == BlockDecision::kSingleRef || (a.mv2_col == e.mv2_col && a.mv2_row == e.mv2_row));
      };
      for (int k : pool) {
        if (k == b || cands[k].inter_cost == INT64_MAX) continue;
        if (std::any_of(tried, tried + n, [&](const Tried& t) { return same(t, cands[k].inter); })) continue;
        tried[n++] = cands[k].inter;
        BlockDecision d = cands[k].inter;
        d.w4 = static_cast<uint8_t>(w / 4), d.h4 = static_cast<uint8_t>(h / 4);
        const int64_t jk = score(b, trial, inter_side(d, x, y, w, h, pred), -1, &d, [&] { return inter_cost(d, x, y, w, h); }, best);
        if (jk < best) best = jk, out = d;
      }
      auto single = [&](int r, int col, int row) {
        BlockDecision d = c.inter;
        d.ref = static_cast<uint8_t>(r), d.mv_col = static_cast<int16_t>(col), d.mv_row = static_cast<int16_t>(row);
        d.ref2 = BlockDecision::kSingleRef, d.mv2_col = d.mv2_row = 0;
        if (std::any_of(tried, tried + n, [&](const Tried& t) { return same(t, d); })) return;
        tried[n++] = d;
        const int64_t jk = score(b, trial, inter_side(d, x, y, w, h, pred), -1, &d, [&] { return inter_cost(d, x, y, w, h); }, best);
        if (jk < best) best = jk, out = d;
      };
      for (int r = 0; r < BlockCandidates::kRefs && p.per_ref; r++)
        if (c.ref_cost[r] != UINT32_MAX) single(r, c.ref_mv_col[r], c.ref_mv_row[r]);
      for (int r = 0; r < static_cast<int>(refs.size()) && !wide_mv.empty(); r++) {
        const int16_t* const m = &wide_mv[(static_cast<size_t>(b) * BlockCandidates::kRefs + r) * 2];
        if (m[0] != SbDecision::kNoMv) single(r, m[0], m[1]);
      }
      // The stack trials (RdPassParams::stack_trials, X_MVN): S_r[0] and S_r[1] of each reference with an engine
      // candidate, where not tried already.
      for (int r = 0; r < static_cast<int>(refs.size()) && r < BlockCandidates::kRefs && p.mvs && p.stack_trials; r++) {
        const int16_t* const s = p.mvs->stack(x / 8, y / 8, r);
        if (!s || c.ref_cost[r] == UINT32_MAX) continue;
        for (int i = 0; i < std::min(2, p.mvs->nmv); i++) single(r, s[2 * i + 1], s[2 * i]);
      }
      // The cheapest reference's best MV averaged with each other reference's best within kPairRatio
      // of its engine cost (as single candidates instead they lost: +0.5 to +1.5% BD-rate).
      int first = -1;
      for (int r = 0; r < BlockCandidates::kRefs; r++)
        if (c.ref_cost[r] != UINT32_MAX && (first < 0 || c.ref_cost[r] < c.ref_cost[first])) first = r;
      for (int r = 0; r < BlockCandidates::kRefs && first >= 0 && std::min(w, h) >= 8; r++) {
        if (r == first || c.ref_cost[r] == UINT32_MAX || c.ref_cost[r] > c.ref_cost[first] * kPairRatio ||
            !celv2::compound_pair_ok(first, r, static_cast<int>(refs.size())))
          continue;
        BlockDecision d = c.inter;
        d.ref = static_cast<uint8_t>(first), d.mv_col = c.ref_mv_col[first], d.mv_row = c.ref_mv_row[first];
        d.ref2 = static_cast<uint8_t>(r), d.mv2_col = c.ref_mv_col[r], d.mv2_row = c.ref_mv_row[r];
        if (std::any_of(tried, tried + n, [&](const Tried& t) { return same(t, d); })) continue;
        tried[n++] = d;
        const int64_t jk = score(b, trial, inter_side(d, x, y, w, h, pred), -1, &d, [&] { return inter_cost(d, x, y, w, h); }, best);
        if (jk < best) best = jk, out = d;
      }
      for (int a = 0; a < BlockCandidates::kRefs && p.all_pairs && std::min(w, h) >= 8; a++)
        for (int e = a + 1; e < BlockCandidates::kRefs; e++) {
          if (c.ref_cost[a] == UINT32_MAX || c.ref_cost[e] == UINT32_MAX || !celv2::compound_pair_ok(a, e, static_cast<int>(refs.size()))) continue;
          BlockDecision d = c.inter;
          d.ref = static_cast<uint8_t>(a), d.mv_col = c.ref_mv_col[a], d.mv_row = c.ref_mv_row[a];
          d.ref2 = static_cast<uint8_t>(e), d.mv2_col = c.ref_mv_col[e], d.mv2_row = c.ref_mv_row[e];
          if (std::any_of(tried, tried + n, [&](const Tried& t) { return same(t, d); })) continue;
          tried[n++] = d;
          const int64_t jk = score(b, trial, inter_side(d, x, y, w, h, pred), -1, &d, [&] { return inter_cost(d, x, y, w, h); }, best);
          if (jk < best) best = jk, out = d;
        }
      // --alt q (diagnosis B's X_SUBPEL): each single trial's MV a quarter pel away on either axis or both (its 8
      // neighbours).
      for (int i = 0, n0 = n; p.subpel && i < n0; i++)
        for (int dr = -2; dr <= 2 && tried[i].ref2 == BlockDecision::kSingleRef; dr += 2)
          for (int dc = -2; dc <= 2; dc += 2)
            if (dr || dc) single(tried[i].ref, tried[i].mv_col + dc, tried[i].mv_row + dr);
    }
    if (i0) {
      const int64_t inter_j = best;
      const BlockDecision inter_out = out;
      const int end = trial;
      // T3's leaf too: the intra trials' least J and d, kept on a tie with inter's, as with intra scored first (I0 0);
      // t3_leaf()'s `<` alone would keep inter's d for a block that takes intra.
      const int64_t t3_j = t_t3.j[b], t3_d = t_t3.d[b];
      if (t_t3.on) t_t3.j[b] = kInf;
      best = kInf, trial = 0;
      intra(inter_j);
      if (trial != n_intra) throw std::logic_error("rd_pass: I0: the intra trials' count differs");
      if (best > inter_j) best = inter_j, out = inter_out;  // a tie is intra's: inter, scored after it today, needs `<`
      if (t_t3.on && t_t3.j[b] > t3_j) t_t3.j[b] = t3_j, t_t3.d[b] = t3_d;
      trial = end;
    }
    if (counts && trial != counts[b]) throw std::logic_error("rd_pass: a block's trial count differs from its slots'");
    if (p.screen && std::min(w, h) >= 8 && std::max(w, h) <= 64 && x + w <= s.w && y + h <= s.h) {
      const double bits = palette_bits(x, y, w, h);
      if (bits >= 0 && of_bits(bits) < best) {
        best = of_bits(bits);
        out = BlockDecision{};
        out.w4 = static_cast<uint8_t>(w / 4), out.h4 = static_cast<uint8_t>(h / 4);
        out.intra = IntraMode::DC;
      }
    }
    if (p.ibc && std::min(w, h) >= 8 && std::max(w, h) <= 64 && w + h < 128) {
      const int sb = p.ibc->band_rows(), left = x / sb * sb, top = y / sb * sb;
      const bool global = !inter_frame;  // key frames reach every superblock row above
      int dist = -1;
      p.ibc->repeats(f, x, y, w, h, global ? 0 : std::max(0, left - 2 * sb), global ? f.width : left + sb, [&](int px, int py) {
        // Not coded yet, or past the wavefront above (TileCoder::intrabc_candidates()).
        if (py >= top ? py + h > y && px + w > x : py + h > top || (px + w - 1) / sb > x / sb + y / sb - (py + h - 1) / sb) return true;
        dist = std::abs(px - x) + std::abs(py - y);
        return false;
      }, global);
      if (dist >= 0) {  // none found: no price (log2(0) is -inf, which no int64_t holds)
        const int64_t j = of_bits(celv2::mode_bits(0) + (inter_frame ? celv2::kIntraInInterBits : 0) + kIntraBcBits + 2 * std::log2(dist + 1.0));
        if (j < best) {
          best = j;
          out = BlockDecision{};
          out.w4 = static_cast<uint8_t>(w / 4), out.h4 = static_cast<uint8_t>(h / 4);
          out.intra = IntraMode::DC;
        }
      }
    }
#ifdef CELV2_MVS_GATE
    // X_MVA1=1 (alt-trees design, kind p's A1): the leaf's trial is chosen by the priced J, and that trial's J with
    // today's side bits goes up to square(), so the partition is chosen as without the price.
    static const bool a1 = std::getenv("X_MVA1") && *std::getenv("X_MVA1") == '1';
    if (a1 && p.mvs && out.inter && best < kInf) {
      const int64_t priced = inter_side(out, x, y, w, h, pred);
      unpriced = true;
      const int64_t plain = inter_side(out, x, y, w, h, pred);
      unpriced = false;
      best += lam * (plain - priced);
    }
#endif
    return rdi::add(best, of_bits(p.block_bits));
  }

  // The square's subtree (appended to tree / blocks) and its cost: NONE, HORZ, VERT, then SPLIT
  // (first strict minimum), as the engines choose.
  int64_t square(int level, int qx, int qy, std::vector<Part>& tree, std::vector<BlockDecision>& blocks) const {
    const int b = celv2::sb_square_id(level, qx, qy) * 5, size = 64 >> level;
    const int64_t part = lam * 512 * celv2::kPartBits;
    // The side prices: the partition symbols' bits; without them NONE 0, any other kPartBits.
    const SideCosts* const t = p.side;
    auto sq_bits = [&](int k) { return t ? lam * t->part_sq[level][k] : k ? part : 0; };
    auto half_bits = [&](int dir, int split) { return t ? lam * t->part_half[level][dir][split] : split ? part : 0; };
    // The side prices' MV predictor: the square's own block takes its parent's (the 64x64 its own), a half the
    // square's.
    const int parent = level > 0 ? celv2::sb_square_id(level - 1, qx / 2, qy / 2) * 5 : b;
    BlockDecision d[5];
    // Inter MVs to try on each block: those the engine found for the square's own blocks, its
    // parent and its children (120 frames 1080p: -0.6 to -2.1% BD-rate, anime A q130 9.9 -> 7.7 fps;
    // the parent alone gave about 80% of it for 16% of the time).
    Pool pool;
    if (inter_frame) {
      for (int k = 0; k < 5; k++) pool.push_back(b + k);
      if (level > 0) pool.push_back(celv2::sb_square_id(level - 1, qx / 2, qy / 2) * 5);
      if (level < 3)
        for (int q = 0; q < 4; q++) pool.push_back(celv2::sb_square_id(level + 1, 2 * qx + (q & 1), 2 * qy + (q >> 1)) * 5);
    }
    // The quarters' subtrees, each searched once: SPLIT takes all four, and (AV2 partitions each half
    // again) a half of HORZ / VERT may be its two quarters instead of one block.
    std::vector<Part> qt[4];
    std::vector<BlockDecision> qb[4];
    int64_t qc[4] = {kInf, kInf, kInf, kInf};
    if (size > 8 && level == 0 && top)
      for (int q = 0; q < 4; q++) qt[q] = top->tree[q], qb[q] = top->blocks[q], qc[q] = top->j[q];
    else if (size > 8)
      for (int q = 0; q < 4; q++) qc[q] = square(level + 1, 2 * qx + (q & 1), 2 * qy + (q >> 1), qt[q], qb[q]);
    int64_t best = kInf;
    int choice = 3;
    bool halves_split[2] = {false, false};  // the chosen HORZ / VERT's halves taken as their quarters
    if (size <= celv2::kMaxBlockSize || ((inter_frame || p.intra64) && size <= celv2::kMaxInterBlockSize)) {
      best = rdi::add(block(b, d[0], pool, parent), sq_bits(0)), choice = 0;
      // HORZ: halves 1 (quarters 0, 1) and 2 (quarters 2, 3); VERT: 3 (0, 2) and 4 (1, 3).
      const int quarters[4][2] = {{0, 1}, {2, 3}, {0, 2}, {1, 3}};
      for (int dir = 0; dir < 2; dir++) {
        int64_t cost = sq_bits(1 + dir);
        bool split[2];
        for (int h = 0; h < 2; h++) {
          const int64_t whole = rdi::add(block(b + 1 + 2 * dir + h, d[1 + 2 * dir + h], pool, b), half_bits(dir, 0));
          const int* qs = quarters[2 * dir + h];
          const int64_t two = rdi::add(rdi::add(half_bits(dir, 1), qc[qs[0]]), qc[qs[1]]);
          split[h] = two < whole;
          cost = rdi::add(cost, split[h] ? two : whole);
        }
        if (p.uv && size == 8 && cost < kInf)  // the halves' one chroma block (X_UV part 1)
          cost = rdi::add(cost, split_chroma(sb_x + qx * 8, sb_y + qy * 8, dir, d[1 + 2 * dir], d[2 + 2 * dir]).j(lam));
        if (cost < best) best = cost, choice = 1 + dir, halves_split[0] = split[0], halves_split[1] = split[1];
      }
    }
    if (size > 8) {
      const int64_t all = rdi::add(rdi::add(rdi::add(rdi::add(sq_bits(3), qc[0]), qc[1]), qc[2]), qc[3]);
      if (all < best) best = all, choice = 3;
    }
    auto quarter = [&](int q) {
      tree.insert(tree.end(), qt[q].begin(), qt[q].end());
      blocks.insert(blocks.end(), qb[q].begin(), qb[q].end());
    };
    switch (choice) {
      case 0: tree.push_back(Part::None), blocks.push_back(d[0]); break;
      case 1:
      case 2: {
        const int dir = choice - 1;
        const int quarters[4][2] = {{0, 1}, {2, 3}, {0, 2}, {1, 3}};
        tree.push_back(dir == 0 ? Part::Horz : Part::Vert);
        for (int h = 0; h < 2; h++)
          if (halves_split[h]) {
            tree.push_back(dir == 0 ? Part::Vert : Part::Horz);  // a 2:1 half into its two squares
            quarter(quarters[2 * dir + h][0]), quarter(quarters[2 * dir + h][1]);
          } else {
            tree.push_back(Part::None), blocks.push_back(d[1 + 2 * dir + h]);
          }
        break;
      }
      default:
        tree.push_back(Part::Split);
        for (int q = 0; q < 4; q++) quarter(q);
    }
    return best;
  }

  // --intra64-alt: the 64x64's best intra choice as a 64x64, two 64x32 or two 32x64 blocks, each in its best mode,
  // priced with the modes' bits alone (no kIntraInInterBits, no scale) and the partition's: its tree, blocks and J.
  int64_t intra64_alt(std::vector<Part>& tree, std::vector<BlockDecision>& blocks) const {
    const int b = celv2::sb_square_id(0, 0, 0) * 5;
    const SideCosts* const t = p.side;
    const int64_t part = lam * 512 * celv2::kPartBits;
    BlockDecision d[5];
    int64_t j[5];
    for (int k = 0; k < 5; k++) {
      int x, y, w, h;
      celv2::sb_block_geom(b + k, &x, &y, &w, &h);
      x += sb_x, y += sb_y;
      d[k].w4 = static_cast<uint8_t>(w / 4), d[k].h4 = static_cast<uint8_t>(h / 4);
      j[k] = kInf;
      for (int m = 0; m < kIntraModes; m++) {
        const int64_t jm = intra_cost(m, x, y, w, h).j(lam, 512 * celv2::mode_bits(m));
        if (jm < j[k]) j[k] = jm, d[k].intra = static_cast<IntraMode>(m);
      }
    }
    auto sq = [&](int k) { return t ? lam * t->part_sq[0][k] : k ? part : 0; };
    auto half = [&](int dir) { return t ? lam * t->part_half[0][dir][0] : 0; };
    const int64_t none = rdi::add(sq(0), j[0]);
    const int64_t horz = rdi::add(rdi::add(sq(1), rdi::add(j[1], half(0))), rdi::add(j[2], half(0)));
    const int64_t vert = rdi::add(rdi::add(sq(2), rdi::add(j[3], half(1))), rdi::add(j[4], half(1)));
    if (none <= horz && none <= vert) {
      tree = {Part::None}, blocks = {d[0]};
      return none;
    }
    const int k = horz <= vert ? 1 : 3;
    tree = {k == 1 ? Part::Horz : Part::Vert, Part::None, Part::None}, blocks = {d[k], d[k + 1]};
    return std::min(horz, vert);
  }

#ifdef CELV2_ORACLE
  // L1: the leaf at (bx, by) in the superblock, w x h, as square() would pick it. A shape the engines have no
  // candidates for (4:1, 8:1, 4x4) takes the inter choices of the square around it, and its intra mode, or on
  // a key frame the best of all, each scored on the leaf.
  BlockDecision leaf(int bx, int by, int w, int h) const {
    BlockDecision out;
    const int x = sb_x + bx, y = sb_y + by;
    if (x >= s.w || y >= s.h) return out;  // past the frame: a stand-in
    const int size = std::max({w, h, 8});
    int level = 0;
    while ((64 >> level) > size) level++;
    const int qx = bx / size, qy = by / size, b = celv2::sb_square_id(level, qx, qy) * 5;
    Pool pool;
    if (inter_frame) {
      for (int k = 0; k < 5; k++) pool.push_back(b + k);
      if (level > 0) pool.push_back(celv2::sb_square_id(level - 1, qx / 2, qy / 2) * 5);
      if (level < 3)
        for (int q = 0; q < 4; q++) pool.push_back(celv2::sb_square_id(level + 1, 2 * qx + (q & 1), 2 * qy + (q >> 1)) * 5);
    }
    const int lo = std::min(w, h);
    if ((w == h && w >= 8) || (lo * 2 == std::max(w, h) && lo >= 4)) {
      block(celv2::sb_block_index(bx, by, w, h), out, pool, b);
      return out;
    }
    out.w4 = static_cast<uint8_t>(w / 4), out.h4 = static_cast<uint8_t>(h / 4);
    const BlockCandidates& c = cands[b];
    int64_t best = kInf;
    if (!inter_frame) {
      for (int m = 0; m < kIntraModes; m++) {
        const int64_t j = intra_cost(m, x, y, w, h).j(lam, intra_side(m));
        if (j < best) best = j, out.intra = static_cast<IntraMode>(m);
      }
    } else if (c.intra_cost != INT64_MAX && (lo >= 8 || w == h)) {  // 4x16 / 16x4 as block()'s 8x4 / 4x8; 4x4 is intra
      best = intra_cost(static_cast<int>(c.intra), x, y, w, h).j(lam, intra_side(static_cast<int>(c.intra))), out.intra = c.intra;
    }
    for (int k : pool) {
      if (cands[k].inter_cost == INT64_MAX) continue;
      BlockDecision d = cands[k].inter;
      d.w4 = out.w4, d.h4 = out.h4;
      const int64_t j = inter_cost(d, x, y, w, h).j(lam, inter_side(d, x, y, w, h, b));
      if (j < best) best = j, out = d;
    }
    return out;
  }

  // The imported tree from pos, for the node at (x, y), w x h: its leaves into out.
  void leaves(const std::vector<Part>& tree, size_t& pos, int x, int y, int w, int h, std::vector<BlockDecision>& out) const {
    const Part part = tree[pos++];
    if (part == Part::None) {
      out.push_back(leaf(x, y, w, h));
    } else if (part == Part::Horz) {
      leaves(tree, pos, x, y, w, h / 2, out), leaves(tree, pos, x, y + h / 2, w, h / 2, out);
    } else if (part == Part::Vert) {
      leaves(tree, pos, x, y, w / 2, h, out), leaves(tree, pos, x + w / 2, y, w / 2, h, out);
    } else {
      for (int i = 0; i < 4; i++) leaves(tree, pos, x + (i & 1) * w / 2, y + (i >> 1) * h / 2, w / 2, h / 2, out);
    }
  }
#endif
};

// G2 (docs/superpowers/specs/2026-11-23-rd-on-gpu-design.md, section 5): the alt kind's new trials as the GPU scored them
// (SbDecision::rd_x), each made into the record make(true) makes (Pass::gpu_rec()'s rule) and added to the superblock's
// table before the kind's tree runs, so its calls hit them. A record the GPU flagged, or one the table holds, is left to
// the tree. CELV2_RD_VERIFY=1: each is checked against make(true); a difference throws.
void seed_gpu(const Pass& q, const SbDecision& sb, char kind) {
  RdXSet x;
  if (!sb.rd_x || !q.tt || !sb.rd_x->take(kind, sb.rd_xi, x)) return;
  static const bool verify = std::getenv("CELV2_RD_VERIFY") && *std::getenv("CELV2_RD_VERIFY") == '1';
  for (int i = 0; i < x.n; i++) {
    const RdXRec& g = x.recs[i];
    const int b = g.key & 511, mode = (g.key >> 9 & 15) - 1;
    if (g.flag || b >= celv2::kSbBlocks || (mode >= 0 && b >= 5)) continue;
    int bx, by, w, h;
    celv2::sb_block_geom(b, &bx, &by, &w, &h);
    bx += q.sb_x, by += q.sb_y;
    TrialRec r;
    r.luma = Cost{g.d[0], g.bits[0]};
    if (w == 64 || h == 64) {
      if (g.pflag) continue;
      r.has_parts = true, r.parts = Cost{g.pd, g.pbits};
    }
    if (q.p.chroma && std::min(w, h) >= 8) {
      if (!q.p.uv) continue;  // W4's chroma (no GPU form)
      if (mode < 0) {
        r.uv = 1, r.c[0][0] = Cost{g.d[1], g.bits[1]}, r.c[0][1] = Cost{g.d[2], g.bits[2]};
      } else {
        if (!x.uv || x.uv[b].flag) continue;
        const RdUv& u = x.uv[b];
        r.uv = 2;
        for (int pl = 0; pl < 2; pl++) r.c[0][pl] = Cost{u.d[pl], u.bits[pl]};
        if (mode) {
          r.dir = true;
          for (int pl = 0; pl < 2; pl++) r.c[1][pl] = Cost{g.d[1 + pl], g.bits[1 + pl]};
        }
        if (u.alpha[0] || u.alpha[1]) {
          r.cfl = true, r.cfl_side = q.cfl_side(u.alpha);
          for (int pl = 0; pl < 2; pl++) r.c[2][pl] = Cost{u.d[2 + pl], u.bits[2 + pl]};
        }
      }
    }
    BlockDecision d;
    d.inter = true, d.ref = static_cast<uint8_t>(g.key >> 13 & 7);
    d.mv_col = static_cast<int16_t>(g.mv & 0xffff), d.mv_row = static_cast<int16_t>(static_cast<uint32_t>(g.mv) >> 16);
    const TrialKey key = q.key_of(bx, by, w, h, mode < 0 ? 1 : 0, mode, mode < 0 ? &d : nullptr, nullptr);
    uint32_t slot = 0;
    if (q.tt->find(key, slot)) continue;
    if (verify && !((mode < 0 ? q.inter_rec(d, bx, by, w, h, true) : q.intra_rec(mode, bx, by, w, h, true)) == r)) {
      char m[320];  // the first mismatch ends the encode
      std::snprintf(m, sizeof m, "rd_pass: CELV2_RD_VERIFY: superblock (%d, %d) kind %c record %d of %d: block %d (%d, %d) %dx%d mode %d "
                    "ref %d mv (%d, %d), trial %08x %08x %08x %08x %08x: the GPU's costs differ", q.sb_x, q.sb_y, kind, i, x.n, b,
                    bx, by, w, h, mode, d.ref, d.mv_col, d.mv_row, key.k[0], key.k[1], key.k[2], key.k[3], key.k[4]);
      throw std::logic_error(m);
    }
    q.tt->add(key, slot, r);
  }
}

}  // namespace

// full_search() as it was at 80b22ce, for the tests (test_full_search): every block's best MV per reference: 8x8 SADs at every whole pel within +-kReach of
// the block's place, summed per block, a pel from the engine's MV charged as the engine's search does,
// then the half and quarter pels around it by SAD.
void full_search_old(const celv2::Plane& s, const std::vector<celv2::Plane>& refs, int sb_x, int sb_y,
                 const std::vector<BlockCandidates>& cands, std::vector<int16_t>& out) {
  constexpr int kReach = 64, kN = 2 * kReach + 1, kWin = 64 + 2 * kReach;
  static thread_local std::vector<uint8_t> win(kWin * kWin);
  static thread_local std::vector<uint16_t> cells(static_cast<size_t>(64) * kN * kN);
  static thread_local std::vector<uint32_t> sum(kN * kN);
  alignas(16) uint8_t cur[64 * 64];
  // The casts below drop nothing: Plane holds uint8_t (above 8 bits, Frame420's y is the source rounded to 8 bits).
  out.assign(static_cast<size_t>(celv2::kSbBlocks) * BlockCandidates::kRefs * 2, SbDecision::kNoMv);
  for (int i = 0; i < 64; i++)
    for (int j = 0; j < 64; j++) cur[i * 64 + j] = static_cast<uint8_t>(s.at(sb_y + i, sb_x + j));
  for (size_t r = 0; r < refs.size() && r < BlockCandidates::kRefs; r++) {
    for (int i = 0; i < kWin; i++)
      for (int j = 0; j < kWin; j++) win[i * kWin + j] = static_cast<uint8_t>(refs[r].at(sb_y + i - kReach, sb_x + j - kReach));
    for (int oy = 0; oy < kN; oy++)
      for (int ox = 0; ox < kN; ox++)
        for (int c = 0; c < 64; c++) {
          const int cx = (c & 7) * 8, cy = (c >> 3) * 8;
          __m128i acc = _mm_setzero_si128();
          for (int i = 0; i < 8; i++)
            acc = _mm_add_epi64(acc, _mm_sad_epu8(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(cur + (cy + i) * 64 + cx)),
                                                  _mm_loadl_epi64(reinterpret_cast<const __m128i*>(&win[(oy + cy + i) * kWin + ox + cx]))));
          cells[static_cast<size_t>(c) * kN * kN + oy * kN + ox] = static_cast<uint16_t>(_mm_cvtsi128_si32(acc));
        }
    for (int b = 0; b < celv2::kSbBlocks; b++) {
      int x, y, w, h;
      celv2::sb_block_geom(b, &x, &y, &w, &h);
      if (std::min(w, h) < 8 || cands[b].inter_cost == INT64_MAX) continue;
      std::fill(sum.begin(), sum.end(), 0u);
      for (int cy = y / 8; cy < (y + h) / 8; cy++)
        for (int cx = x / 8; cx < (x + w) / 8; cx++) {
          const uint16_t* const src = &cells[static_cast<size_t>(cy * 8 + cx) * kN * kN];
          for (int k = 0; k < kN * kN; k++) sum[k] += src[k];
        }
      const BlockCandidates& cand = cands[b];
      const bool own = cand.ref_cost[r] != UINT32_MAX;
      const int ex = own ? cand.ref_mv_col[r] / 8 : 0, ey = own ? cand.ref_mv_row[r] / 8 : 0;
      int64_t least = INT64_MAX;
      int bx = 0, by = 0;
      for (int k = 0; k < kN * kN; k++) {
        const int dx = k % kN - kReach, dy = k / kN - kReach;
        const int64_t j = sum[k] + static_cast<int64_t>(celv2::kMePenalty) * (std::abs(dx - ex) + std::abs(dy - ey));
        if (j < least) least = j, bx = dx, by = dy;
      }
      uint8_t pred[64 * 64];
      auto sad = [&](int qx, int qy) {
        predict(refs[r], sb_x + x, sb_y + y, w, h, qx, qy, pred);
        int64_t t = 0;
        for (int i = 0; i < h; i++)
          for (int j = 0; j < w; j++) t += std::abs(cur[(y + i) * 64 + x + j] - pred[i * w + j]);
        return t;
      };
      int qx = bx * 4, qy = by * 4;
      int64_t now = sad(qx, qy);
      for (int step = 2; step >= 1; step--) {
        const int cx = qx, cy = qy;
        for (int dy = -1; dy <= 1; dy++)
          for (int dx = -1; dx <= 1; dx++) {
            if (!dx && !dy) continue;
            const int64_t t = sad(cx + dx * step, cy + dy * step);
            if (t < now) now = t, qx = cx + dx * step, qy = cy + dy * step;
          }
      }
      int16_t* const m = &out[(static_cast<size_t>(b) * BlockCandidates::kRefs + r) * 2];
      m[0] = static_cast<int16_t>(qx * 2), m[1] = static_cast<int16_t>(qy * 2);
    }
  }
}

// CELV2_WIDE W2: every block's best MV per reference: 8x8 SADs at every whole pel within +-kFsReach of
// the block's place, summed per block, a pel from the engine's MV charged as the engine's search does
// (core/full_search.h's fs_whole_pel()), then the half and quarter pels around it by SAD, summed from 8x8 cells' SADs
// kept per MV (the spec's step 2).
void full_search(const celv2::Plane& s, const std::vector<celv2::Plane>& refs, int sb_x, int sb_y,
                 const std::vector<BlockCandidates>& cands, std::vector<int16_t>& out) {
  using celv2::kFsReach, celv2::kFsWin;
  static thread_local std::vector<uint8_t> win(kFsWin * kFsWin + 32);  // fs_whole_pel() reads past the last row
  alignas(32) uint8_t cur[64 * 64];
  celv2::FsBlock fb[celv2::kSbBlocks];
  celv2::FsBest best[celv2::kSbBlocks];
  // The sub-pel steps' cell SADs a quarter-pel MV (qx, qy), and the cells held; the blocks of 8 or more a side by
  // area, the largest first.
  struct CellSads { uint64_t held = 0; uint16_t sad[64]; };
  static thread_local std::unordered_map<uint32_t, int> memo;
  static thread_local std::vector<CellSads> pool;
  static const std::vector<int> by_size = [] {
    std::vector<int> o;
    for (int area = 4096; area >= 64; area /= 2)
      for (int b = 0; b < celv2::kSbBlocks; b++) {
        int x, y, w, h;
        celv2::sb_block_geom(b, &x, &y, &w, &h);
        if (std::min(w, h) >= 8 && w * h == area) o.push_back(b);
      }
    return o;
  }();
  // The casts below drop nothing: Plane holds uint8_t (above 8 bits, Frame420's y is the source rounded to 8 bits).
  out.assign(static_cast<size_t>(celv2::kSbBlocks) * BlockCandidates::kRefs * 2, SbDecision::kNoMv);
  for (int i = 0; i < 64; i++)
    for (int j = 0; j < 64; j++) cur[i * 64 + j] = static_cast<uint8_t>(s.at(sb_y + i, sb_x + j));
  for (size_t r = 0; r < refs.size() && r < BlockCandidates::kRefs; r++) {
    const celv2::Plane& rp = refs[r];
    const int x0 = sb_x - kFsReach;
    for (int i = 0; i < kFsWin; i++) {  // a row at a time: in place where it lies inside the plane, else at()'s clamps
      uint8_t* const d = &win[static_cast<size_t>(i) * kFsWin];
      const int yy = sb_y + i - kFsReach;
      if (x0 >= 0 && x0 + kFsWin <= rp.w)
        std::memcpy(d, rp.p + static_cast<size_t>(std::clamp(yy, 0, rp.h - 1)) * rp.stride + x0, kFsWin);
      else
        for (int j = 0; j < kFsWin; j++) d[j] = static_cast<uint8_t>(rp.at(yy, x0 + j));
    }
    for (int b = 0; b < celv2::kSbBlocks; b++) {
      int x, y, w, h;
      celv2::sb_block_geom(b, &x, &y, &w, &h);
      const BlockCandidates& cand = cands[b];
      const bool own = cand.ref_cost[r] != UINT32_MAX;
      fb[b] = {own ? cand.ref_mv_col[r] / 8 : 0, own ? cand.ref_mv_row[r] / 8 : 0, std::min(w, h) >= 8 && cand.inter_cost != INT64_MAX};
    }
    celv2::fs_whole_pel(cur, win.data(), fb, best);
    // The sub-pel steps by cells: a trial's SAD is the sum of its 8x8 cells' SADs, and a cell's SAD at a quarter-pel MV
    // does not depend on the block asking, so each is kept for the blocks after it (the largest first); predict() runs
    // only where a trial's cells are not all held. The whole-pel SAD is the search's least less its penalty.
    memo.clear(), pool.clear();
    for (const int b : by_size) {
      if (!fb[b].on) continue;
      int x, y, w, h;
      celv2::sb_block_geom(b, &x, &y, &w, &h);
      uint64_t mask = 0;
      for (int cy = y / 8; cy < (y + h) / 8; cy++)
        for (int cx = x / 8; cx < (x + w) / 8; cx++) mask |= 1ull << (cy * 8 + cx);
      auto sad = [&](int qx, int qy) {
        const uint32_t key = static_cast<uint32_t>(qx + 32768) << 16 | static_cast<uint32_t>(qy + 32768) & 65535;
        auto it = memo.find(key);
        if (it == memo.end()) it = memo.emplace(key, static_cast<int>(pool.size())).first, pool.push_back(CellSads{});
        CellSads& e = pool[it->second];
        if ((e.held & mask) != mask) {
          uint8_t pred[64 * 64];
          predict(rp, sb_x + x, sb_y + y, w, h, qx, qy, pred);
          for (int cy = 0; cy < h / 8; cy++)
            for (int cx = 0; cx < w / 8; cx++) {
              __m128i acc = _mm_setzero_si128();
              for (int i = 0; i < 8; i++)
                acc = _mm_add_epi64(acc, _mm_sad_epu8(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(cur + (y + cy * 8 + i) * 64 + x + cx * 8)),
                                                      _mm_loadl_epi64(reinterpret_cast<const __m128i*>(pred + (cy * 8 + i) * w + cx * 8))));
              e.sad[(y / 8 + cy) * 8 + x / 8 + cx] = static_cast<uint16_t>(_mm_cvtsi128_si32(acc));
            }
          e.held |= mask;
        }
        int64_t t = 0;
        for (int cy = y / 8; cy < (y + h) / 8; cy++)
          for (int cx = x / 8; cx < (x + w) / 8; cx++) t += e.sad[cy * 8 + cx];
        return t;
      };
      const int bx = best[b].bx, by = best[b].by;
      int qx = bx * 4, qy = by * 4;
      int64_t now = static_cast<int64_t>(best[b].least) - celv2::kMePenalty * (std::abs(bx - fb[b].ex) + std::abs(by - fb[b].ey));
      for (int step = 2; step >= 1; step--) {
        const int cx = qx, cy = qy;
        for (int dy = -1; dy <= 1; dy++)
          for (int dx = -1; dx <= 1; dx++) {
            if (!dx && !dy) continue;
            const int64_t t = sad(cx + dx * step, cy + dy * step);
            if (t < now) now = t, qx = cx + dx * step, qy = cy + dy * step;
          }
      }
      int16_t* const m = &out[(static_cast<size_t>(b) * BlockCandidates::kRefs + r) * 2];
      m[0] = static_cast<int16_t>(qx * 2), m[1] = static_cast<int16_t>(qy * 2);
    }
  }
}

namespace {

// T3t's gates (docs/superpowers/specs/2026-11-25-t3-gates-design.md; the rules refit in celv2-bench/t3fit, plan
// 94a152a): CELV2_T3 lists the kinds gated (q, w, p, i, Q, I; unset: Q, the default since R7's Ruling 2; "-" or "0": none). An inter 64x64's kind is not offered where its
// rule holds on the main tree, before the kind's tree starts. Second forms (plan b3bb569): Q gates q at half the fit's J
// lost (celv2-bench/t3fit/half_q.txt), I gates i by the observer's first rule (G-i-wide, celv2-bench/t3fit/iwide.txt:
// its level term was relative to the run's lowest frame q, known only at the end; on the fit data the best fixed
// threshold leaves no level term). The fields are the T3 observer's (t46/t3-observer
// c348773) as t3fit.py reads them, in integers: dl = 16 * (the leaves' squared error) / lambda, jl = 16 * J / lambda,
// comp = the compound blocks' area (pixels of the 4096), mvv = the inter MVs' variance (1/8 pel squared, area-weighted)
// as (A * sum(a * |mv|^2) - |sum(a * mv)|^2) / A^2, A the inter area; a leaf's cost is its block's least-J trial.
int t3_kinds() {
  static const int k = [] {
    int m = 0;
    const char* e = std::getenv("CELV2_T3");
    for (e = e ? e : "Q"; *e; e++) {
      if (*e == ',' || *e == '-' || *e == '0') continue;
      static constexpr char kForms[] = "qwpiQI";  // rule[]'s order
      const char* at = std::strchr(kForms, *e);
      if (!at) throw std::invalid_argument(std::string("CELV2_T3: no gate for kind ") + *e);
      m |= 1 << (at - kForms);
    }
    return m;
  }();
  return k;
}

uint8_t t3_skip(const std::vector<Part>& tree, const std::vector<BlockDecision>& blocks, int64_t j, int64_t lam) {
  int64_t dsum = 0, comp = 0, ia = 0, ir = 0, ic = 0, i2 = 0;
  size_t pos = 0, i = 0;
  auto walk = [&](auto&& self, int x, int y, int w, int h) -> void {
    const Part part = tree[pos++];
    if (part == Part::Horz) return self(self, x, y, w, h / 2), self(self, x, y + h / 2, w, h / 2);
    if (part == Part::Vert) return self(self, x, y, w / 2, h), self(self, x + w / 2, y, w / 2, h);
    if (part == Part::Split) {
      for (int q = 0; q < 4; q++) self(self, x + (q & 1) * w / 2, y + (q >> 1) * h / 2, w / 2, h / 2);
      return;
    }
    const BlockDecision& d = blocks[i++];
    const int b = celv2::sb_block_index(x, y, w, h);
    if (t_t3.j[b] < kInf) dsum += t_t3.d[b];
    if (!d.inter) return;
    const int64_t a = w * h;
    comp += d.ref2 != BlockDecision::kSingleRef ? a : 0;
    ia += a, ir += a * d.mv_row, ic += a * d.mv_col, i2 += a * (int64_t{d.mv_row} * d.mv_row + int64_t{d.mv_col} * d.mv_col);
  };
  if (!tree.empty()) walk(walk, 0, 0, 64, 64);
  lam = std::max<int64_t>(1, lam);
  // J and D are >= 0; past 2^58 the field is over every threshold (and 16 * v would overflow).
  auto per_lam = [&](int64_t v) { return v >= (int64_t{1} << 58) ? INT64_MAX : 16 * v / lam; };
  const int64_t dl = per_lam(dsum), jl = per_lam(j), mvv = ia > 0 ? (ia * i2 - ir * ir - ic * ic) / (ia * ia) : 0;
  const bool rule[6] = {dl <= 12624979 && mvv <= 0, jl <= 369870, comp > 2560 && mvv <= 1181, dl > 20997653 && comp > 0,
                        dl <= 814073, dl > 3782};
  int m = 0;
  for (int k = 0; k < 6; k++) m |= rule[k] ? 1 << k : 0;
  m &= t3_kinds();
  return static_cast<uint8_t>((m | (m >> 4 & 1) | (m >> 2 & SbDecision::kT3I)) & 15);  // Q gates q, I gates i
}

// Whether a's tree and blocks equal sb's first tree or one of its alternatives (as trial_64() compares them).
bool known(const SbDecision::Alt& a, const SbDecision& sb) {
  auto same = [&](const std::vector<Part>& t, const std::vector<BlockDecision>& b) {
    return a.tree == t && a.blocks.size() == b.size() &&
           std::equal(a.blocks.begin(), a.blocks.end(), b.begin(), [](const BlockDecision& x, const BlockDecision& y) {
             return x.inter == y.inter && x.intra == y.intra && x.ref == y.ref && x.ref2 == y.ref2 && x.mv_row == y.mv_row &&
                    x.mv_col == y.mv_col && x.mv2_row == y.mv2_row && x.mv2_col == y.mv2_col;
           });
  };
  return same(sb.tree, sb.blocks) ||
         std::any_of(sb.alts.begin(), sb.alts.end(), [&](const SbDecision::Alt& o) { return same(o.tree, o.blocks); });
}

// CELV2_FS_VERIFY=1 (tests): the GPU's kind w MVs (SbDecision::w_mv) checked against full_search()'s; a difference throws.
bool fs_verify() {
  static const bool v = std::getenv("CELV2_FS_VERIFY") && *std::getenv("CELV2_FS_VERIFY") == '1';
  return v;
}

void check_w_mv(const celv2::Plane& s, const std::vector<celv2::Plane>& rp, int sb_x, int sb_y,
                const std::vector<BlockCandidates>& cands, const std::vector<int16_t>& gpu) {
  std::vector<int16_t> cpu;
  full_search(s, rp, sb_x, sb_y, cands, cpu);
  for (size_t i = 0; i < cpu.size(); i += 2) {
    if (cpu[i] == gpu[i] && cpu[i + 1] == gpu[i + 1]) continue;
    const int b = static_cast<int>(i / 2 / BlockCandidates::kRefs), r = static_cast<int>(i / 2 % BlockCandidates::kRefs);
    char m[200];
    std::snprintf(m, sizeof m, "rd_pass: CELV2_FS_VERIFY: superblock (%d, %d) block %d reference %d: gpu (%d, %d), cpu (%d, %d)",
                  sb_x, sb_y, b, r, gpu[i], gpu[i + 1], cpu[i], cpu[i + 1]);
    throw std::logic_error(m);
  }
}

}  // namespace

int64_t rd_dropped_energy(const int16_t* res, int stride, TX_SIZE t, double scale, const int32_t* coeff) {
  return dropped_energy(res, stride, t, scale, coeff);
}

std::vector<RdTrial>* g_rd_trials = nullptr;
int g_p_split = -1;

int p_split() {
  static const int env = [] {
    const char* e = std::getenv("CELV2_P_SPLIT");
    return e && *e ? std::clamp(std::atoi(e), 0, 2) : 1;
  }();
  return g_p_split >= 0 ? g_p_split : env;
}
int g_trial_reuse = -1;
int g_uv_block = -1;
int g_bound = -1;
bool bound_on() {
  static const bool env = [] { const char* e = std::getenv("CELV2_BOUND"); return !(e && *e == '0'); }();
  return g_bound >= 0 ? g_bound != 0 : env;
}
int g_i0 = -1;
bool i0_on() {
  static const bool env = [] { const char* e = std::getenv("CELV2_I0"); return !(e && *e == '0'); }();
  return g_i0 >= 0 ? g_i0 != 0 : env;
}
uint64_t rd_trial_hits() { return t_trial_hits; }
uint64_t rd_uv_hits() { return t_uv_hits; }
uint64_t rd_keep_hits() { return t_keep_hits; }

void rd_trial_residual(const Frame420& src, const std::vector<const Frame420*>& refs, const RdTrial& t, int16_t* res) {
  const celv2::Plane s{src.y.data(), src.stride_y(), src.pw, src.ph};
  uint8_t p0[64 * 64], p1[64 * 64];
  if (t.mode >= 0) {
    celv2::intra_pred_block(s, t.x, t.y, t.w, t.h, t.mode, p0);
  } else {
    const BlockDecision& d = t.d;
    auto plane = [&](int r) { return celv2::Plane{refs[r]->y.data(), refs[r]->stride_y(), refs[r]->pw, refs[r]->ph}; };
    predict(plane(d.ref), t.x, t.y, t.w, t.h, d.mv_col / 2, d.mv_row / 2, p0);
    if (d.ref2 != BlockDecision::kSingleRef && std::min(t.w, t.h) >= 8) {
      predict(plane(d.ref2), t.x, t.y, t.w, t.h, d.mv2_col / 2, d.mv2_row / 2, p1);
      celv2::average_into(p0, p1, t.w * t.h);
    }
  }
  celv2::block_residual(s, t.x, t.y, t.w, t.h, p0, res);
}

// --rd-chroma's lam for chroma bits: uv_bit_weight's, or (0) the run's own (a Pass left at lam_uv 0 would price
// chroma bits at nothing, so every Pass sets it from this).
static int64_t uv_lam(const RdPassParams& p, int64_t lam) {
  return p.uv && p.uv_bit_weight > 0 ? rdi::lam_of(p.qindex, p.uv_bit_weight) : lam;
}

static bool x_uvplain() {
  static const bool on = [] { const char* e = std::getenv("X_UVPLAIN"); return e && *e == '1'; }();
  return on;
}
// R1's table on: not under --psy-* (their costs read the source, as the memo) nor X_UVPLAIN (the --alt runs' chroma is
// priced with p, the first run's with its copy).
static bool reuse_on(const RdPassParams& p) { return trial_reuse() && p.psy <= 0 && p.trellis <= 0 && !x_uvplain(); }

// R2: the superblock's main-tree records (t's so far) as a TrialKeep, or null where CELV2_TRIAL_KEEP_MB (default 256;
// process-wide) has no room for it (p then computes its trials, as without).
static std::shared_ptr<const TrialKeep> keep_main(const TrialTable& t, int sb_x, int sb_y, int qindex) {
  static const int64_t budget = [] {
    const char* e = std::getenv("CELV2_TRIAL_KEEP_MB");
    return static_cast<int64_t>(e ? std::atoll(e) : 256) << 20;
  }();
  if (budget <= 0 || t.recs.empty()) return nullptr;
  auto k = std::make_shared<TrialKeep>();
  k->sb_x = sb_x, k->sb_y = sb_y, k->qindex = qindex;
  k->make(t, t.recs.size());
  const int64_t alive = g_keep_bytes += k->bytes;
  if (alive > budget) {
    g_keep_bytes -= k->bytes;
    k->bytes = 0;
    if (celv2::rd_stats()) celv2::count(celv2::Count::KeepNone);
    return nullptr;
  }
  if (celv2::rd_stats())
    celv2::count(celv2::Count::KeepSbs), celv2::count(celv2::Count::KeepBytes, static_cast<uint64_t>(k->bytes)),
        celv2::count_max(celv2::Count::KeepMax, static_cast<uint64_t>(k->bytes)), celv2::count_max(celv2::Count::KeepPeak, static_cast<uint64_t>(alive));
  return k;
}

void rd_pass_sb(const Frame420& src, const std::vector<const Frame420*>& refs, int sb_x, int sb_y,
                const RdPassParams& p, SbDecision& sb) {
  if (sb.cands.size() != static_cast<size_t>(celv2::kSbBlocks)) return;
  sb.t3_skip = 0;
  celv2::RdTimer timer(celv2::RdPart::Sb);
  if (celv2::rd_stats()) t_seen_tx.clear(), t_seen_inter.clear(), t_ts.start(refs.empty() ? 'k' : 'm');
  // CELV2_RD_STATS (step 0e): the superblock's table at the end, its keys handed to rd_pass_alt()'s counts.
  struct StatsEnd {
    SbDecision& sb;
    bool inter;
    ~StatsEnd() {
      if (!celv2::rd_stats()) return;
      celv2::count(inter ? celv2::Count::RecInter : celv2::Count::RecIntra, t_ts.records);
      celv2::count(inter ? celv2::Count::BytesInter : celv2::Count::BytesIntra, t_ts.bytes);
      celv2::count_max(celv2::Count::BytesMax, t_ts.bytes);
      if (inter) sb.stats_keys = std::make_shared<const std::unordered_map<uint64_t, char>>(std::move(t_ts.keys));
    }
  } stats_end{sb, !refs.empty()};
  if (t_memo.m) t_memo.m->clear();
  const celv2::Plane s{src.y.data(), src.stride_y(), src.pw, src.ph};
  std::vector<celv2::Plane> rp;
  for (const Frame420* r : refs) rp.push_back(celv2::Plane{r->y.data(), r->stride_y(), r->pw, r->ph});
  if (p.full_search && !refs.empty() && sb.wide_mv.empty()) full_search(s, rp, sb_x, sb_y, sb.cands, sb.wide_mv);
  const celv2::Plane cs[2] = {{src.u.data(), src.stride_uv(), src.pw / 2, src.ph / 2}, {src.v.data(), src.stride_uv(), src.pw / 2, src.ph / 2}};
  std::vector<std::array<celv2::Plane, 2>> crp;
  for (const Frame420* r : refs)
    crp.push_back({celv2::Plane{r->u.data(), r->stride_uv(), r->pw / 2, r->ph / 2}, celv2::Plane{r->v.data(), r->stride_uv(), r->pw / 2, r->ph / 2}});
  Pass pass{s, rp, sb_x, sb_y, p, sb.cands, !refs.empty(), src, sb.wide_mv, cs, crp, rdi::lam_of(p.qindex, p.bit_weight)};
  pass.lam_uv = uv_lam(p, pass.lam);
  // 22e (X_UVPLAIN=1): chroma priced as the coder quantizes it, the plain quantizer (AVM's TCQ is luma's alone).
  const bool uv_plain = x_uvplain();
  RdPassParams uvp;
  if (uv_plain) uvp = p, uvp.plane = 1, uvp.tcq = false, pass.pu = &uvp;
  // R1: the trees here share the superblock's trial records.
  if (reuse_on(p)) pass.tt = &t_memo.get()->trials, pass.tv = trial_reuse() == 2;
  static std::once_flag luma_checked;
  std::call_once(luma_checked, check_luma_taps);
  if (p.uv) {
    static std::once_flag checked;
    std::call_once(checked, [&] { check_chroma_kernels(), check_predict_chroma(s); });
  }
  if (sb.rd_counts) {
    pass.counts = sb.rd_counts, pass.first = sb.rd_first, pass.recs = sb.rd_recs, pass.parts = sb.rd_parts, pass.buv = sb.rd_uv;
    pass.cap = sb.rd_cap, pass.stride = sb.rd_stride, pass.vt = sb.rd_trials;
  }
  std::vector<Part> tree;
  std::vector<BlockDecision> blocks;
  // --intra64-alt: the 64-size intra choice as an alternative where its J is within the margin of the tree's (j).
  auto alt = [&](int64_t j) {
    // shortcut: a 64x64 past the frame's edge takes none (the coder would legalize the alternative into another tree).
    if (p.intra64_alt <= 0 || !pass.inter_frame || sb_x + 64 > src.width || sb_y + 64 > src.height) return;
    if (sb.t3_skip & SbDecision::kT3I) return;
    SbDecision::Alt a;
    celv2::StageScope prof(celv2::Stage::Alt64);
    if (celv2::rd_stats()) t_ts.tree = 'i', celv2::count_tree('i', celv2::TreeCount::Runs);
    seed_gpu(pass, sb, 'i');
    const int64_t ji = pass.intra64_alt(a.tree, a.blocks);
    if (celv2::rd_stats()) celv2::count(celv2::Count::Alt64Sbs);
    if (static_cast<double>(ji) > p.intra64_alt * static_cast<double>(j)) return;
    if (celv2::rd_stats()) celv2::count(celv2::Count::Alt64Added), celv2::count(celv2::Count::AltOffered);
    a.kind = 'i';
    sb.alts.push_back(std::move(a));
  };
#ifdef CELV2_ORACLE
  if (sb.forced) {
    size_t pos = 0;
    pass.leaves(sb.forced->tree, pos, 0, 0, 64, 64, blocks);
    sb.tree = sb.forced->tree;
    sb.blocks = std::move(blocks);
    if (p.intra64_alt > 0) {  // the margin against the pass's own tree's J (the forced tree's is not summed)
      std::vector<Part> t;
      std::vector<BlockDecision> b;
      alt(pass.square(0, 0, 0, t, b));
    }
    return;
  }
#endif
  t_t3.on = t3_kinds() && pass.inter_frame;
  if (t_t3.on) std::fill(std::begin(t_t3.j), std::end(t_t3.j), kInf);
  const int64_t j = pass.square(0, 0, 0, tree, blocks);
  if (t_t3.on) t_t3.on = false, sb.t3_skip = t3_skip(tree, blocks, j, pass.lam);
  sb.tree = std::move(tree);
  sb.blocks = std::move(blocks);
  sb.i64_j.clear();
  if (p.block128 && sb_x + 64 <= src.width && sb_y + 64 <= src.height) {
    sb.j = j, sb.lam = pass.lam;
    for (int m = 0; m < kIntraModes; m++) sb.i64_j.push_back(pass.intra_cost(m, sb_x, sb_y, 64, 64).j(pass.lam, 0));
  }
  alt(j);
  // R2: the main tree's records for p in the coder (rd_pass_alt()), where it runs: an inter 64x64 inside the frame.
  sb.keep.reset();
  if (pass.tt && pass.inter_frame && p.alt_kinds.find('p') != std::string::npos && sb_x + 64 <= src.width && sb_y + 64 <= src.height &&
      !(sb.t3_skip & SbDecision::kT3P))
    sb.keep = keep_main(*pass.tt, sb_x, sb_y, p.qindex);
  if (p.alt_kinds.empty() || !pass.inter_frame) return;
  // --alt: the 64x64 decided again per kind, on the CPU (no GPU slots: the first tree alone is the GPU's), each tree
  // that differs from the first and from the alternatives before it added.
  std::vector<int16_t> wmv;  // kind w's full search
  auto run = [&](const RdPassParams& pa, char kind) {
    if (sb.t3_skip & (kind == 'q' ? SbDecision::kT3Q : kind == 'w' ? SbDecision::kT3W : 0)) return;
    celv2::StageScope prof(kind == 'r' ? celv2::Stage::AltR : kind == 'c' ? celv2::Stage::AltC : kind == 'w' ? celv2::Stage::AltW
                           : kind == 'q' ? celv2::Stage::AltQ : kind == 'l' ? celv2::Stage::AltL : celv2::Stage::AltP);
    if (pa.full_search && !p.full_search && wmv.empty()) {
      if (sb.w_mv) {  // the GPU's search
        wmv.assign(sb.w_mv, sb.w_mv + static_cast<size_t>(celv2::kSbBlocks) * BlockCandidates::kRefs * 2);
        if (fs_verify()) check_w_mv(s, rp, sb_x, sb_y, sb.cands, wmv);
      } else {
        celv2::StageScope fs(celv2::Stage::FullSearch);
        full_search(s, rp, sb_x, sb_y, sb.cands, wmv);
      }
    }
    Pass q{s, rp, sb_x, sb_y, pa, sb.cands, true, src, pa.full_search && !p.full_search ? wmv : sb.wide_mv, cs, crp,
           rdi::lam_of(pa.qindex, pa.bit_weight)};
    q.lam_uv = uv_lam(pa, q.lam);
    q.tt = pass.tt, q.tv = pass.tv;
    seed_gpu(q, sb, kind);
    SbDecision::Alt a;
    a.kind = kind;
    if (celv2::rd_stats()) t_ts.tree = kind, celv2::count_tree(kind, celv2::TreeCount::Runs);
    q.square(0, 0, 0, a.tree, a.blocks);
    if (known(a, sb)) return;
    if (celv2::rd_stats())
      celv2::count(static_cast<celv2::Count>(static_cast<int>(celv2::Count::AltOffered) + (std::strchr(celv2::kAltKinds, kind) - celv2::kAltKinds)));
    sb.alts.push_back(std::move(a));
  };
  for (const char k : p.alt_kinds) {
    RdPassParams pa = p;
    pa.alt_kinds.clear(), pa.intra64_alt = 0, pa.block128 = false;
    switch (k) {
      case 'r': pa.per_ref = true; break;
      case 'c': pa.all_pairs = true; break;
      case 'w': pa.full_search = true; break;
      case 'q': pa.subpel = true; break;
      case 'l':
        for (const auto& wb : p.alt_weights) {
          pa.bit_weight = wb.first, pa.block_bits = wb.second;
          run(pa, k);
        }
        continue;
      case 'p':
#ifdef CELV2_MVS_GATE
        if (p.alt_mvs) {  // the gate's file form; else (and in the product) the coder's (rd_pass_alt())
          pa.mvs = p.alt_mvs, pa.stack_trials = true;
          break;
        }
#endif
        continue;
      default: throw std::invalid_argument(std::string("rd_pass: --alt kind ") + k);
    }
    run(pa, k);
  }
}

bool rd_pass_alt(const RdAltContext& ctx, int sb_x, int sb_y, const SbDecision& sb, const celv2::mvs::Grid& grid,
                 SbDecision::Alt& out, int64_t* j) {
  if (sb.cands.size() != static_cast<size_t>(celv2::kSbBlocks) || ctx.refs.empty()) return false;
  celv2::StageScope prof(celv2::Stage::AltP);
  celv2::RdTimer timer(celv2::RdPart::Sb);
  if (t_memo.m) t_memo.m->clear();
  const Frame420& src = *ctx.src;
  const celv2::Plane s{src.y.data(), src.stride_y(), src.pw, src.ph};
  std::vector<celv2::Plane> rp;
  for (const Frame420* r : ctx.refs) rp.push_back(celv2::Plane{r->y.data(), r->stride_y(), r->pw, r->ph});
  const celv2::Plane cs[2] = {{src.u.data(), src.stride_uv(), src.pw / 2, src.ph / 2}, {src.v.data(), src.stride_uv(), src.pw / 2, src.ph / 2}};
  std::vector<std::array<celv2::Plane, 2>> crp;
  for (const Frame420* r : ctx.refs)
    crp.push_back({celv2::Plane{r->u.data(), r->stride_uv(), r->pw / 2, r->ph / 2}, celv2::Plane{r->v.data(), r->stride_uv(), r->pw / 2, r->ph / 2}});
  RdPassParams pa = ctx.p;
  pa.alt_kinds.clear(), pa.intra64_alt = 0, pa.mvs = &grid, pa.stack_trials = true;
  const size_t i = static_cast<size_t>(sb_y / 64) * ctx.sb_cols + sb_x / 64;  // the superblock's own qindex (FrameSpec::sb_dq)
  if (i < ctx.sb_dq.size()) pa.qindex = std::max(1, std::min(255, ctx.p.qindex + ctx.sb_dq[i]));
  Pass q{s, rp, sb_x, sb_y, pa, sb.cands, true, src, sb.wide_mv, cs, crp, rdi::lam_of(pa.qindex, pa.bit_weight)};
  q.lam_uv = uv_lam(pa, q.lam);
  // R2: the main tree's records kept for this superblock, then p's own (R1's table, on this thread).
  if (reuse_on(pa)) {
    q.tt = &t_memo.get()->trials, q.tv = trial_reuse() == 2;
    const TrialKeep* const k = sb.keep.get();
    if (k && k->sb_x == sb_x && k->sb_y == sb_y && k->qindex == pa.qindex) q.keep = k;
  }
  const uint64_t hits0 = t_keep_hits;
  out = SbDecision::Alt{};
  out.kind = 'p';
  if (celv2::rd_stats()) {  // step 0a: against rd_pass_sb()'s table, as R2's p reads it
    t_ts.start('p');
    if (sb.stats_keys) t_ts.keys = *sb.stats_keys;
  }
  // W1a: the four quarters as tasks, each with its own copy of the pass, memo and table and the caller's thread locals;
  // the 64-size blocks and the choice after, as square() makes them. Serial where the counts or the tests' trial list
  // are kept (per thread, in order).
  Pass::Quarters qs;
  const int split = p_split();
  if (split && !celv2::rd_stats() && !g_rd_trials) {
    const QuantLocals carry;
    const bool table = q.tt != nullptr;
    auto quarter = [&](int k) {
      const QuantLocalsScope locals(carry);
      const MemoTask memo;
      Pass t = q;
      if (table) t.tt = &t_memo.get()->trials;
      qs.j[k] = t.square(1, k & 1, k >> 1, qs.tree[k], qs.blocks[k]);
    };
    if (split == 2) {
      for (int k = 0; k < 4; k++) quarter(k);
    } else {
      celv2::parallel(4, quarter);
    }
    q.top = &qs;
  }
  const int64_t jv = q.square(0, 0, 0, out.tree, out.blocks);
  if (j) *j = jv;
  if (celv2::rd_stats()) {
    celv2::count(celv2::Count::PRec, t_ts.records), celv2::count(celv2::Count::PBytes, t_ts.bytes);
    celv2::count(q.keep ? celv2::Count::PKept : celv2::Count::PNoKeep), celv2::count(celv2::Count::PKeepHits, t_keep_hits - hits0);
  }
  if (known(out, sb)) return false;
  if (celv2::rd_stats())
    celv2::count(static_cast<celv2::Count>(static_cast<int>(celv2::Count::AltOffered) + (std::strchr(celv2::kAltKinds, 'p') - celv2::kAltKinds)));
  return true;
}
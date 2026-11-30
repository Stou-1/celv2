// C17 step 2d (docs/superpowers/specs/2026-11-14-c17-step2-gpu-scoring-design.md, sections 1-4): the RD pass's trials
// scored on the GPU, run per group of superblock rows after the group's last finalize (step 2d-2). A group's superblocks
// are numbered 0 .. nsb - 1 row by row of its row table. One SPIR-V an entry point:
// - rd_list: a workgroup a superblock: each block's trials in block()'s call order (rd_pass.cpp), an item per transform
//   into its size's list (its counter, and a line of the indirect dispatches each 1024 items), every slot past the
//   count -1;
// - rd_tx: a workgroup an item: the prediction (common.slang's rd_*), the residual, fwd_dct()'s Lee DCT (c17_lee) and
//   the 64-point dropped energy in fp64 (c17_tcq's drop);
// - rd_tcq: an invocation an item, 64 a workgroup: rdi::quant_cost_carried() (c17_tcq's tcq_inv);
// - rd_sum: a workgroup a superblock: each trial's raw costs (G1, docs/superpowers/specs/2026-11-23-rd-on-gpu-design.md
//   section 4), packed by the block's counts into the superblock's records, a flag where the CPU must compute it.
// G2 (section 5): with Push::kind 1 (q), 2 (w) or 3 (i), rd_list lists that alt kind's new trials instead (x_list()) and
// rd_sum packs their records with their keys into the row's list (XRec), read by rd_pass.cpp's seed_gpu().
// G1: with Frame::uv (--rd-chroma) a trial of 8 or more a side also has chroma items: inter, U and V by predict_chroma();
// intra, the luma direction's (not DC) U and V, and the block's DC and CfL U and V once.
// vk/vk_engine.cpp mirrors the layouts.
import common;
#include "rd_lee_gen.slang"

static const int64_t kInfV = int64_t(1) << 61;  // the Viterbi's: a missing candidate, an unreachable state
static const int64_t kInf = int64_t(1) << 62;   // rdi::kInf
static const int64_t kNone = 0x7fffffffffffffffLL;  // SbOut: no candidate
static const int kSizes = 13;  // TX_4X4 .. TX_64X32 (the pass's: at most 2:1)
static const int kG = 64;      // rd_tcq's items a workgroup

static const int kSbOutCap = 256;
// gpu/sb_out.h's SbOut, field for field (as finalize.slang's).
struct SbOut {
  int ntree, nblocks;
  uint8_t tree[kSbOutCap];
  uint8_t w4[kSbOutCap], h4[kSbOutCap], mode[kSbOutCap];
  int16_t mvx[kSbOutCap], mvy[kSbOutCap];
  uint8_t ref[kSbOutCap];
  uint8_t ref2[kSbOutCap];
  int16_t mv2x[kSbOutCap], mv2y[kSbOutCap];
  int64_t c_inter_cost[kSbBlocks], c_intra_cost[kSbBlocks];
  int16_t c_mvx[kSbBlocks], c_mvy[kSbBlocks], c_mv2x[kSbBlocks], c_mv2y[kSbBlocks];
  uint8_t c_ref[kSbBlocks], c_ref2[kSbBlocks], c_intra[kSbBlocks];
  uint32_t c_rcost[7][kSbBlocks];
  int16_t c_rmvx[7][kSbBlocks], c_rmvy[7][kSbBlocks];
};

struct Q {  // rdi::TcqParams of a qindex
  int dqv, maxl;
  int64_t lam, first;
};
struct Out {
  int64_t d;
  int bits, flag;  // flag: past the bounds, the CPU scores it
};

// The launch's parameters (vk_engine.cpp's RdFrame).
struct Frame {
  Plane src;
  Plane refs[7];
  SbOut* out;        // the engine's, every superblock of the frame
  uint8_t* sb_q;     // each superblock's qindex
  Q* q;              // 256
  int* lb;           // a level's bits, 0 .. the largest maxl
  int* eb;           // the end of block's, 0 .. 1024
  int* scan[kSizes];
  int64_t lam[256];  // rdi::lam_of(qindex, bit_weight)
  double scale[kSizes];
  float ku0[kSizes], ku1[kSizes], kv0[kSizes], kv[kSizes];  // fwd_dct()'s factors
  int txs[kSizes];
  int sb_cols, nrefs, intra_frame, intra64, rd_intra, rd_zero, S, verify;
  Plane src_uv[2];    // G1: the source's U, V
  Plane refs_uv[14];  // each reference's U, V (reference r's plane pl at 2 r + pl)
  int* ftap;          // predict_chroma()'s kernels, [2][16][8]: 0 for a side of 4 or less, 1 the 8-tap one
  int uv, cap;        // chroma items (--rd-chroma); records a superblock
  int16_t* wmv;       // G2: kind w's full search (vk_fs.h: kSbMvBytes a superblock, raster order); null: none
  int width, height;  // the frame's (kind i: superblocks inside it)
};

// A trial (vk_engine.cpp's RdTrial): an intra mode, or inter (mode -1) with the CPU's 1/8-pel int16 MVs.
struct Trial {
  int mode, ref, ref2, mvx, mvy, mv2x, mv2y;
  int item[5];  // its transforms in their size lists: the whole, then the 32x32 parts; -1: did not fit
  int citem[2];  // its chroma U, V (inter, or an intra direction); -1: none, or did not fit
  int b, pad;    // its block
};
// An item's kinds (Item::part >> 16 & 15), its plane (Item::part >> 20): luma; chroma by inter prediction, by the intra
// direction, the block's DC, the block's CfL.
static const int kLuma = 0, kInterUv = 1, kDirUv = 2, kDcUv = 3, kCflUv = 4;
struct Item {
  int trial;  // in the group: (superblock * kSbBlocks + block) * S + k (a block's DC, CfL: its slot 0)
  int part;   // luma: the part's offset in the block, ox | oy << 8; then kind << 16 | plane << 20
};
// G1's records (gpu/decision_map.h's RdRec, RdParts, RdUv).
struct Rec {
  int64_t d[3];
  int bits[3], flag;
};
struct Parts {
  int64_t d;
  int bits, flag;
};
struct Uv {
  int64_t d[4];
  int bits[4], alpha[2], flag, pad;
};
// G2: an alt kind's trial record (gpu/decision_map.h's RdXRec): Rec, its key (block | (mode + 1) << 9 | ref << 13; mode
// -1: inter, a single reference) and MV (col | row << 16, 1/8 pel), a 64-size block's parts.
struct XRec {
  int64_t d[3];
  int bits[3], flag;
  int key, mv;
  int64_t pd;
  int pbits, pflag;
};
// The group's buffers (vk_engine.cpp's RdBand).
struct Band {
  Trial* trials;  // the group's superblocks x kSbBlocks x S
  uint* args;     // per size 8: rd_tx's dispatch (1024, lines, 1), rd_tcq's (16, lines, 1), the count n, 0
  Item* items[kSizes];
  int* coeff[kSizes];  // min(w, 32) x min(h, 32) an item, AVM's layout
  int64_t* dropped[kSizes];
  Out* outs[kSizes];
  int cap[kSizes];
  int64_t* unused;  // (C17's slots)
  uint8_t* counts;  // the group's: superblocks x kSbBlocks
  int* vt;          // CELV2_RD_VERIFY: the group's trials, 4 ints a slot
  int rows[64];     // the group's superblock rows, in launch order
  Rec* recs;        // superblocks x Frame::cap
  int* first;       // superblocks x kSbBlocks: the block's first record
  Parts* parts;     // superblocks x 5 x S (the 64-size blocks)
  Uv* uv;           // superblocks x kSbBlocks
  int* bitems;      // superblocks x kSbBlocks x 4: the block's DC U, V, CfL U, V items (-1: none)
  int* cfl;         // superblocks x kSbBlocks x 2: CfL's alpha per plane, kCflUnsure where the CPU must fit it
  // G2, the batch's (vk_engine.cpp's rd_xbatch()), in host memory but xctr:
  XRec* xrecs;      // the row's records, packed (Push::xcap at most)
  int* xn;          // superblock i's at 1 + 3 i: its trials listed, its first record, its records
  Uv* xuv;          // kind i: the superblocks' blocks 0-4 chroma, 5 a superblock
  int* gate;        // the item's: 0 open, 1 started (rd_list), 2 the CPU's (the item skipped)
  int* xctr;        // the row's records so far (device memory: atomics)
  int* mgate;       // part d (CELV2_RD_SHARE=head): the main tree's row gates, as gate's (host memory); null: none
};
static const int kCflUnsure = 99;
static const uint kSkipped = 255;  // part d: a skipped superblock's first block's count (vk_engine.cpp's kRdSkipped)
static const int kKindQ = 1, kKindW = 2, kKindI = 3;  // Push::kind
struct Push {
  Frame* f;
  Band* bd;
  int nsb;  // the group's superblocks
  int t;    // rd_tx, rd_tcq: the transform size
  int kind;  // G2: 0 the main tree's trials, 1 q, 2 w, 3 i
  int xcap;  // G2: the row's records at most
};
[vk::push_constant] ConstantBuffer<Push> pc;

int tx_w(int t) { return t == 0 || t == 5 ? 4 : t == 1 || t == 6 || t == 7 ? 8 : t == 2 || t == 8 || t == 9 ? 16 : t == 3 || t == 10 || t == 11 ? 32 : 64; }
int tx_h(int t) { return t == 0 || t == 6 ? 4 : t == 1 || t == 5 || t == 8 ? 8 : t == 2 || t == 7 || t == 10 ? 16 : t == 3 || t == 9 || t == 12 ? 32 : 64; }
int tx_of(int w, int h) {
  if (w == h) return w == 4 ? 0 : w == 8 ? 1 : w == 16 ? 2 : w == 32 ? 3 : 4;
  if (w < h) return w == 4 ? 5 : w == 8 ? 7 : w == 16 ? 9 : 11;
  return h == 4 ? 6 : h == 8 ? 8 : h == 16 ? 10 : 12;
}
// The frame's superblock of the group's superblock i.
int frame_sb(Frame* f, Band* bd, int i) { return bd.rows[i / f.sb_cols] * f.sb_cols + i % f.sb_cols; }
// Size t's items: the count n (rd_list's), bounded by the list's capacity.
int items_of(Band* bd, int t) { return min(int(bd.args[t * 8 + 6]), bd.cap[t]); }
int64_t add(int64_t a, int64_t b) { return a >= kInf - b ? kInf : a + b; }  // rdi::add
int mv8(int q) { return ((q * 2) << 16) >> 16; }  // a quarter-pel field as the CPU's 1/8-pel int16 (decision_map.cpp)

// ---- rd_list

bool same(Trial a, Trial e) {  // block()'s same()
  return a.ref == e.ref && a.mvx == e.mvx && a.mvy == e.mvy && a.ref2 == e.ref2 &&
         (a.ref2 == 255 || (a.mv2x == e.mv2x && a.mv2y == e.mv2y));
}

// An index in size t's list for transform `part` of trial ti, -1 past the list's capacity.
int alloc(Band* bd, int t, int ti, int part) {
  uint i;
  InterlockedAdd(bd.args[t * 8 + 6], 1u, i);
  if (i % 1024u == 0) {  // a new line of 1024 items: rd_tx's y, rd_tcq's y
    InterlockedAdd(bd.args[t * 8 + 1], 1u);
    InterlockedAdd(bd.args[t * 8 + 4], 1u);
  }
  if (int(i) >= bd.cap[t]) return -1;
  Item it;
  it.trial = ti;
  it.part = part;
  bd.items[t][i] = it;
  return int(i);
}

// Appends trial tr as block b's trial n (written only below S: a count past it makes the CPU throw).
void put(Frame* f, Band* bd, Trial tr, int first, int w, int h, inout int n) {
  if (n < f.S) {
    const int ti = first + n;
    tr.b = (first / f.S) % kSbBlocks;
    tr.item[0] = alloc(bd, tx_of(w, h), ti, 0);
    [unroll] for (int p = 1; p < 5; p++) tr.item[p] = -1;
    if (w == 64 || h == 64) {
      int p = 1;
      for (int oy = 0; oy < h; oy += 32)
        for (int ox = 0; ox < w; ox += 32) tr.item[p++] = alloc(bd, 3, ti, ox | (oy << 8));
    }
    tr.citem[0] = -1;
    tr.citem[1] = -1;
    if (f.uv != 0 && min(w, h) >= 8 && tr.mode != 0) {  // DC's chroma is the block's
      const int kind = tr.mode < 0 ? kInterUv : kDirUv;
      [unroll] for (int pl = 0; pl < 2; pl++) tr.citem[pl] = alloc(bd, tx_of(w / 2, h / 2), ti, (kind << 16) | (pl << 20));
    }
    bd.trials[ti] = tr;
    if (f.verify != 0) {
      const int v = ti * 4;
      bd.vt[v] = tr.mode;
      bd.vt[v + 1] = tr.ref | (tr.ref2 << 8);
      bd.vt[v + 2] = (tr.mvx & 0xffff) | (tr.mvy << 16);
      bd.vt[v + 3] = (tr.mv2x & 0xffff) | (tr.mv2y << 16);
    }
  }
  n++;
}

Trial intra_trial(int m) {
  Trial t;
  t.mode = m;
  t.ref = 0;
  t.ref2 = 255;
  t.mvx = 0;
  t.mvy = 0;
  t.mv2x = 0;
  t.mv2y = 0;
  [unroll] for (int p = 0; p < 5; p++) t.item[p] = -1;
  t.citem[0] = -1;
  t.citem[1] = -1;
  t.b = 0;
  t.pad = 0;
  return t;
}
// Block k's inter candidate as sb_out_to_decision() makes it.
Trial inter_trial(SbOut* o, int k) {
  Trial t = intra_trial(-1);
  t.ref = int(o.c_ref[k]);
  t.mvx = mv8(int(o.c_mvx[k]));
  t.mvy = mv8(int(o.c_mvy[k]));
  t.ref2 = int(o.c_ref2[k]);
  if (t.ref2 != 255) {
    t.mv2x = mv8(int(o.c_mv2x[k]));
    t.mv2y = mv8(int(o.c_mv2y[k]));
  }
  return t;
}
// Whether d is `same` as one of the block's inter trials so far (from, n: its trials' range).
bool tried(Band* bd, Trial d, int first, int from, int n, int S) {
  for (int i = from; i < n && i < S; i++)
    if (same(bd.trials[first + i], d)) return true;
  return false;
}

// ---- G2 (docs/superpowers/specs/2026-11-23-rd-on-gpu-design.md, section 5): an alt kind's trials that its tree adds to
// the main tree's (rd_pass.cpp's block() with the kind's parameters), each in its superblock's run of the trial slots (its
// block in Trial::b), not counted in the main tree's counts. Which trials, not their order, is what matters: rd_pass.cpp
// looks each record up by its key.

groupshared int g_xn;    // the superblock's trials so far
groupshared int g_skip;  // the item is the CPU's

// A slot for n trials of the superblock: the first, or -1 past the superblock's slots.
int xslots(Frame* f, int sbi, int n) {
  int j;
  InterlockedAdd(g_xn, n, j);
  return j + n <= kSbBlocks * f.S ? sbi * kSbBlocks * f.S + j : -1;
}
// Trial tr of block b (w x h) into slot ti with its items, as put()'s.
void xput(Frame* f, Band* bd, Trial tr, int ti, int b, int w, int h) {
  tr.b = b;
  tr.item[0] = alloc(bd, tx_of(w, h), ti, 0);
  if (w == 64 || h == 64) {
    int p = 1;
    for (int oy = 0; oy < h; oy += 32)
      for (int ox = 0; ox < w; ox += 32) tr.item[p++] = alloc(bd, 3, ti, ox | (oy << 8));
  }
  if (f.uv != 0 && min(w, h) >= 8 && tr.mode != 0) {
    const int kind = tr.mode < 0 ? kInterUv : kDirUv;
    [unroll] for (int pl = 0; pl < 2; pl++) tr.citem[pl] = alloc(bd, tx_of(w / 2, h / 2), ti, (kind << 16) | (pl << 20));
  }
  bd.trials[ti] = tr;
}
int wrap16(int v) { return (v << 16) >> 16; }  // an MV field as block() stores it (int16_t)
bool same_single(int r, int x, int y, int r2, int x2, int y2) { return r == r2 && x == x2 && y == y2; }

// Block b's single inter trials in the main tree's list (block(): its own, then the pool's, the same() ones once), into
// (sr, sx, sy); their count.
int main_singles(Frame* f, SbOut* o, int b, out int sr[10], out int sx[10], out int sy[10]) {
  int n = 0;
  const Trial c = inter_trial(o, b);
  if (c.ref2 == 255) {
    sr[0] = c.ref;
    sx[0] = c.mvx;
    sy[0] = c.mvy;
    n = 1;
  }
  const int sq = b / 5;
  int level = 0;
  while (level < 3 && sq >= sb_level_offset(level + 1)) level++;
  const int idx = sq - sb_level_offset(level), qn = 1 << level, qx = idx % qn, qy = idx / qn;
  for (int pi = 0; pi < 10; pi++) {
    int k = -1;
    if (pi < 5) k = sq * 5 + pi;
    else if (pi == 5) k = level > 0 ? sb_square_id(level - 1, qx / 2, qy / 2) * 5 : -1;
    else if (level < 3) k = sb_square_id(level + 1, 2 * qx + ((pi - 6) & 1), 2 * qy + ((pi - 6) >> 1)) * 5;
    if (k < 0 || k == b || o.c_inter_cost[k] == kNone) continue;
    const Trial d = inter_trial(o, k);
    if (d.ref2 != 255) continue;  // a compound is never the same as a single
    bool seen = false;
    for (int i = 0; i < n; i++) seen = seen || same_single(sr[i], sx[i], sy[i], d.ref, d.mvx, d.mvy);
    if (seen || n >= 10) continue;
    sr[n] = d.ref;
    sx[n] = d.mvx;
    sy[n] = d.mvy;
    n++;
  }
  return n;
}

// Block b's (w x h) new trials of kind q (each main single's 8 neighbours a quarter pel away) or w (each reference's full
// search MV): the singles neither in the main tree's list nor listed before.
void x_inter(Frame* f, Band* bd, SbOut* o, int sbi, int sb, int b, int w, int h, int kind) {
  if (o.c_inter_cost[b] == kNone) return;
  int sr[10], sx[10], sy[10];
  const int ns = main_singles(f, o, b, sr, sx, sy);
  int er[80], ex[80], ey[80];
  int ne = 0;
  const int nc = kind == kKindQ ? ns * 8 : f.nrefs;
  for (int c = 0; c < nc; c++) {
    int r, x, y;
    if (kind == kKindQ) {
      const int i = c / 8, k = c % 8 + (c % 8 >= 4 ? 1 : 0);  // (dr, dc) row-major over -2, 0, 2, (0, 0) left out
      r = sr[i];
      x = wrap16(sx[i] + 2 * (k % 3) - 2);
      y = wrap16(sy[i] + 2 * (k / 3) - 2);
    } else {
      if (f.wmv == nullptr || c >= 7) continue;
      const int at = ((sb * kSbBlocks + b) * 7 + c) * 2;
      x = int(f.wmv[at]);
      y = int(f.wmv[at + 1]);
      r = c;
      if (x == -32768) continue;  // SbDecision::kNoMv
    }
    bool seen = false;
    for (int i = 0; i < ns; i++) seen = seen || same_single(sr[i], sx[i], sy[i], r, x, y);
    for (int i = 0; i < ne; i++) seen = seen || same_single(er[i], ex[i], ey[i], r, x, y);
    if (seen || ne >= 80) continue;
    er[ne] = r;
    ex[ne] = x;
    ey[ne] = y;
    ne++;
    const int ti = xslots(f, sbi, 1);
    if (ti < 0) continue;
    Trial t = intra_trial(-1);
    t.ref = r;
    t.mvx = x;
    t.mvy = y;
    xput(f, bd, t, ti, b, w, h);
  }
}

// Kind i (intra64_alt()): blocks 0-4 (64x64, 64x32, 32x64) in every mode, with their chroma DC and CfL, where the
// superblock lies inside the frame.
void x_intra(Frame* f, Band* bd, int sbi, int sb, int b, int w, int h) {
  if (b >= 5 || (sb % f.sb_cols) * 64 + 64 > f.width || (sb / f.sb_cols) * 64 + 64 > f.height) return;
  const int ti = xslots(f, sbi, kNumModes);
  if (ti < 0) return;
  for (int m = 0; m < kNumModes; m++) xput(f, bd, intra_trial(m), ti + m, b, w, h);
  [unroll] for (int j = 0; j < 4; j++)
    bd.bitems[(sbi * kSbBlocks + b) * 4 + j] = f.uv != 0 ? alloc(bd, tx_of(w / 2, h / 2), ti, ((j < 2 ? kDcUv : kCflUv) << 16) | ((j & 1) << 20)) : -1;
}

void x_list(Frame* f, Band* bd, int sbi, int sb, uint tid, int kind) {
  if (tid == 0) {
    g_xn = 0;
    int prev;
    InterlockedCompareExchange(bd.gate[0], 0, 1, prev);  // started, unless the CPU took it
    g_skip = prev == 2 ? 1 : 0;
  }
  GroupMemoryBarrierWithGroupSync();
  // Kind i: x_sum() reads blocks 0-4's chroma items whether or not x_intra() lists them (an edge superblock, a skipped
  // item, no slots): none, not an earlier batch's.
  if (kind == kKindI && tid < 5) [unroll] for (int j = 0; j < 4; j++) bd.bitems[(sbi * kSbBlocks + int(tid)) * 4 + j] = -1;
  SbOut* o = f.out + sb;
  for (int b = int(tid); b < kSbBlocks && g_skip == 0; b += 64) {
    int x, y, w, h;
    sb_block_geom(b, x, y, w, h);
    if (kind == kKindI) x_intra(f, bd, sbi, sb, b, w, h);
    else x_inter(f, bd, o, sbi, sb, b, w, h, kind);
  }
  GroupMemoryBarrierWithGroupSync();
  if (tid == 0) bd.xn[1 + 3 * sbi] = g_xn;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void rd_list(uint3 gid: SV_GroupID, uint tid: SV_GroupIndex) {
  const int sbi = int(gid.x);
  if (sbi >= pc.nsb) return;
  Frame* f = pc.f;
  Band* bd = pc.bd;
  const int sb = frame_sb(f, bd, sbi), S = f.S;
  if (pc.kind != 0) {
    x_list(f, bd, sbi, sb, tid, pc.kind);
    return;
  }
  if (bd.mgate != nullptr) {  // part d: the row started, unless the CPU took it (then nothing listed, the mark set)
    if (tid == 0) {
      int prev;
      InterlockedCompareExchange(bd.mgate[sb / f.sb_cols], 0, 1, prev);
      g_skip = prev == 2 ? 1 : 0;
    }
    GroupMemoryBarrierWithGroupSync();
    if (g_skip != 0) {
      for (int b = int(tid); b < kSbBlocks; b += 64) bd.counts[sbi * kSbBlocks + b] = uint8_t(b == 0 ? kSkipped : 0);
      return;
    }
  }
  SbOut* o = f.out + sb;
  const bool inter_frame = f.intra_frame == 0;
  for (int b = int(tid); b < kSbBlocks; b += 64) {
    int x, y, w, h;
    sb_block_geom(b, x, y, w, h);
    const int first = (sbi * kSbBlocks + b) * S;
    int n = 0;
    const int64_t ic = o.c_intra_cost[b];
    // An intra block's chroma DC and CfL, U and V, once (intra_chroma() predicts them from the source alone).
    const bool intra = (ic == kNone && !inter_frame && f.intra64 != 0 && max(w, h) == 64) || (ic != kNone && !(inter_frame && min(w, h) < 8));
    [unroll] for (int j = 0; j < 4; j++) {
      const bool on = f.uv != 0 && intra && min(w, h) >= 8;
      bd.bitems[(sbi * kSbBlocks + b) * 4 + j] = on ? alloc(bd, tx_of(w / 2, h / 2), first, ((j < 2 ? kDcUv : kCflUv) << 16) | ((j & 1) << 20)) : -1;
    }
    if (ic == kNone && !inter_frame && f.intra64 != 0 && max(w, h) == 64) {
      for (int m = 0; m < kNumModes; m++) put(f, bd, intra_trial(m), first, w, h, n);
    } else if (ic != kNone && !(inter_frame && min(w, h) < 8)) {
      const int cm = int(o.c_intra[b]);
      put(f, bd, intra_trial(cm), first, w, h, n);
      for (int m = 0; m < kNumModes && f.rd_intra != 0; m++)
        if (m != cm) put(f, bd, intra_trial(m), first, w, h, n);
    }
    if (o.c_inter_cost[b] != kNone) {
      const int fi = n;  // the block's first inter trial: `tried` runs from here
      const Trial c = inter_trial(o, b);
      put(f, bd, c, first, w, h, n);
      // The pool (square()): the square's five blocks, its parent square, its four child squares.
      const int sq = b / 5;
      int level = 0;
      while (level < 3 && sq >= sb_level_offset(level + 1)) level++;
      const int idx = sq - sb_level_offset(level), qn = 1 << level, qx = idx % qn, qy = idx / qn;
      for (int pi = 0; pi < 10; pi++) {
        int k = -1;
        if (pi < 5) k = sq * 5 + pi;
        else if (pi == 5) k = level > 0 ? sb_square_id(level - 1, qx / 2, qy / 2) * 5 : -1;
        else if (level < 3) k = sb_square_id(level + 1, 2 * qx + ((pi - 6) & 1), 2 * qy + ((pi - 6) >> 1)) * 5;
        if (k < 0 || k == b || o.c_inter_cost[k] == kNone) continue;
        const Trial d = inter_trial(o, k);
        if (!tried(bd, d, first, fi, n, S)) put(f, bd, d, first, w, h, n);
      }
      // The pairs: the cheapest reference's best MV with each other reference's within 6 / 5 of its cost.
      int fr = -1;
      for (int r = 0; r < 7; r++)
        if (o.c_rcost[r][b] != 0xffffffffu && (fr < 0 || o.c_rcost[r][b] < o.c_rcost[fr][b])) fr = r;
      for (int r = 0; r < 7 && fr >= 0 && min(w, h) >= 8; r++) {
        const uint a = o.c_rcost[r][b];
        if (r == fr || a == 0xffffffffu || uint64_t(a) * 5 > uint64_t(o.c_rcost[fr][b]) * 6 ||
            !compound_pair_ok(fr, r, f.nrefs))
          continue;
        Trial d = c;
        d.ref = fr;
        d.mvx = mv8(int(o.c_rmvx[fr][b]));
        d.mvy = mv8(int(o.c_rmvy[fr][b]));
        d.ref2 = r;
        d.mv2x = mv8(int(o.c_rmvx[r][b]));
        d.mv2y = mv8(int(o.c_rmvy[r][b]));
        if (!tried(bd, d, first, fi, n, S)) put(f, bd, d, first, w, h, n);
      }
    }
    bd.counts[sbi * kSbBlocks + b] = uint8_t(min(n, 255));
  }
}

// ---- rd_tx

// predict_chroma()'s sample at (y, x) of chroma plane r moved by (mvx, mvy) sixteenths, in a block bw x bh: AVM's
// EIGHTTAP_REGULAR (its 4-tap kernel along a side of 4 or less), taps 1 to 6 (0 and 7 are 0), every one clamped to the
// plane, rounded once. Its biases cancel (each kernel sums to 128): (sum of ty x the rows' sums + 2^13) >> 14.
int rd_chroma_px(Frame* f, Plane r, int mvx, int mvy, int bw, int bh, int y, int x) {
  int* tx = f.ftap + ((bw <= 4 ? 0 : 16) + (mvx & 15)) * 8;
  int* ty = f.ftap + ((bh <= 4 ? 0 : 16) + (mvy & 15)) * 8;
  const int ix = x + (mvx >> 4) - 3, iy = y + (mvy >> 4) - 3;
  int v = 0;
  for (int a = 1; a < 7; a++) {
    int hs = 0;
    for (int c = 1; c < 7; c++) hs += tx[c] * r.at(iy + a, ix + c);
    v += ty[a] * hs;
  }
  v = (v + 8192) >> 14;
  return v < 0 ? 0 : v > 255 ? 255 : v;
}

groupshared int g_r[64 * 64];      // the item's residual, row by row
groupshared float g_s[64 * 32];    // [y][u]: the kept horizontal frequencies of row y
groupshared int64_t g_a[64], g_k[64];
groupshared int g_dc, g_sum, g_alpha;

// The source luma's 2x2 sum under chroma sample k of the bw-wide chroma block whose luma block's top left is (x, y).
int luma2(Plane s, int x, int y, int bw, int k) {
  const int yy = y + 2 * (k / bw), xx = x + 2 * (k % bw);
  return s.at(yy, xx) + s.at(yy, xx + 1) + s.at(yy + 1, xx) + s.at(yy + 1, xx + 1);
}
// lround(num / den), den > 0: halves away from 0.
int round_away(int num, int den) { return num >= 0 ? (2 * num + den) / (2 * den) : -((2 * -num + den) / (2 * den)); }

[shader("compute")]
[numthreads(64, 1, 1)]
void rd_tx(uint3 gid: SV_GroupID, uint tid: SV_GroupIndex) {
  Frame* f = pc.f;
  Band* bd = pc.bd;
  const int t = pc.t, item = int(gid.y) * 1024 + int(gid.x);
  if (item >= items_of(bd, t)) return;
  const Item it = bd.items[t][item];
  const Trial tr = bd.trials[it.trial];
  const int S = f.S, sbi = it.trial / (kSbBlocks * S), b = tr.b, sb = frame_sb(f, bd, sbi);
  int x, y, w, h;
  sb_block_geom(b, x, y, w, h);
  x += (sb % f.sb_cols) * 64;
  y += (sb / f.sb_cols) * 64;
  const int kind = (it.part >> 16) & 15, pl = (it.part >> 20) & 1;
  const int ox = it.part & 255, oy = (it.part >> 8) & 255;
  const int tw = tx_w(t), th = tx_h(t), cw = min(tw, 32), ch = min(th, 32);
  // The item's block in its plane: luma's, or its chroma (half each way).
  const bool luma = kind == kLuma;
  const int bx = luma ? x : x / 2, by = luma ? y : y / 2, bw = luma ? w : w / 2, bh = luma ? h : h / 2;
  const Plane s = luma ? f.src : f.src_uv[pl];
  const bool inter = tr.mode < 0;
  if (tid == 0) g_dc = (luma && tr.mode == 0) || kind == kDcUv || kind == kCflUv ? dc_value(s, bx, by, bw, bh) : 0;
  GroupMemoryBarrierWithGroupSync();
  // CfL (intra_chroma()): lac_k = L_k / (4n), L_k = n s_k - S (s_k the 2x2 luma sum, S their total), so its double sums
  // are exact and alpha = clamp(lround(8 lc / ll), +-8) = lround(32 n sum(L d) / sum(L^2)), d the source less DC, in
  // int64 (|L| < 2^20, sum(L^2) < 2^50, the numerator < 2^53). The CPU rounds the quotient to a double first: within
  // 2^-48 of a half that may round the other way, so such a fit is kCflUnsure (the CPU fits it).
  const int n = bw * bh;
  if (kind == kCflUv) {
    int ss = 0;
    for (int k = int(tid); k < n; k += 64) ss += luma2(f.src, x, y, bw, k);
    g_a[tid] = ss;
    GroupMemoryBarrierWithGroupSync();
    if (tid == 0) {
      int64_t t = 0;
      for (int i = 0; i < 64; i++) t += g_a[i];
      g_sum = int(t);
    }
    GroupMemoryBarrierWithGroupSync();
    int64_t ll = 0, ld = 0;
    for (int k = int(tid); k < n; k += 64) {
      const int64_t L = int64_t(n * luma2(f.src, x, y, bw, k) - g_sum);
      ll += L * L;
      ld += L * int64_t(s.at(by + k / bw, bx + k % bw) - g_dc);
    }
    g_a[tid] = ll;
    g_k[tid] = ld;
    GroupMemoryBarrierWithGroupSync();
    if (tid == 0) {
      ll = 0;
      ld = 0;
      for (int i = 0; i < 64; i++) {
        ll += g_a[i];
        ld += g_k[i];
      }
      int a = 0;
      bool unsure = false;
      if (ll > 0) {
        const int64_t num = int64_t(32 * n) * ld;
        const int64_t an = num < 0 ? -num : num;
        if (an >= 9 * ll) {
          a = 8;  // |q| >= 9: the double too
        } else {
          const int64_t k = (2 * an + ll) / (2 * ll);  // the nearest integer, halves up
          const int64_t lo = 2 * an - (2 * k - 1) * ll, hi = (2 * k + 1) * ll - 2 * an;  // 2 den x the distance to each half
          const int64_t e = min(lo, hi);
          unsure = e != 0 && e <= (ll >> 46);
          a = int(min(k, int64_t(8)));
        }
        if (num < 0) a = -a;
      }
      g_alpha = a;
      bd.cfl[(sbi * kSbBlocks + b) * 2 + pl] = unsure ? kCflUnsure : a;
    }
    GroupMemoryBarrierWithGroupSync();
  }
  const bool comp = inter && tr.ref2 != 255 && min(w, h) >= 8;
  Plane r0 = s, r1 = s;
  if (inter) r0 = luma ? f.refs[tr.ref] : f.refs_uv[tr.ref * 2 + pl];
  if (comp) r1 = luma ? f.refs[tr.ref2] : f.refs_uv[tr.ref2 * 2 + pl];
  const int qx0 = tr.mvx / 2, qy0 = tr.mvy / 2, qx1 = tr.mv2x / 2, qy1 = tr.mv2y / 2;
  int all = 0;  // < 4096 x 2^16
  for (int k = int(tid); k < tw * th; k += 64) {
    const int i = oy + k / tw, j = ox + k % tw;  // in the block
    const int yy = by + i, xx = bx + j;
    int p = 0;
    if (kind == kInterUv) {
      p = rd_chroma_px(f, r0, tr.mvx, tr.mvy, bw, bh, yy, xx);
      if (comp) p = (p + rd_chroma_px(f, r1, tr.mv2x, tr.mv2y, bw, bh, yy, xx) + 1) >> 1;
    } else if (inter) {
      p = rd_inter_pred(r0, qx0, qy0, r1, qx1, qy1, comp, yy, xx);
    } else if (kind == kDcUv) {
      p = g_dc;
    } else if (kind == kCflUv) {
      p = clamp(g_dc + round_away(g_alpha * (n * luma2(f.src, x, y, bw, k) - g_sum), 32 * n), 0, 255);
    } else {
      p = rd_intra_px(s, bx, by, bw, bh, tr.mode, g_dc, i, j);
    }
    const int r = s.at(yy, xx) - p;
    g_r[k] = r;
    all += r * r;
  }
  GroupMemoryBarrierWithGroupSync();
  // c17_lee: rows (a lane a row), then the kept columns (a lane a column), the scale and fwd_dct()'s rounding.
  float v[64];
  const int row = int(tid);
  if (row < th) {
    [unroll] for (int i = 0; i < 64; i++) v[i] = i < tw ? float(g_r[row * tw + i]) : 0.0;
    lee(tw, v);
    [unroll] for (int u = 0; u < 32; u++) if (u < cw) g_s[row * 32 + u] = v[u];
  }
  GroupMemoryBarrierWithGroupSync();
  int64_t kept = 0;
  if (row < cw) {
    [unroll] for (int i = 0; i < 64; i++) v[i] = i < th ? g_s[i * 32 + row] : 0.0;
    lee(th, v);
    const float ku = row == 0 ? f.ku0[t] : f.ku1[t], kv0 = f.kv0[t], kv = f.kv[t];
    int* out = bd.coeff[t] + item * (cw * ch);
    [unroll] for (int r = 0; r < 32; r++) {
      if (r < ch) {
        precise float x0 = v[r] * ku;
        precise float x1 = x0 * (r == 0 ? kv0 : kv);
        precise float z = x1 + (x1 >= 0.0 ? 0.5 : -0.5);
        const int c = int(z);
        out[r * cw + row] = c;
        kept += int64_t(c) * c;
      }
    }
  }
  if (tw == 64 || th == 64) {  // dropped_energy(): max(0, llround(all * scale * scale - kept)), each operation alone
    g_a[tid] = all;
    g_k[tid] = kept;
    GroupMemoryBarrierWithGroupSync();
    if (tid == 0) {
      int64_t a = 0, k = 0;
      for (int i = 0; i < 64; i++) {
        a += g_a[i];
        k += g_k[i];
      }
      const double sc = f.scale[t];
      precise double p = double(a) * sc;
      precise double q = p * sc;
      precise double xd = q - double(k);
      int64_t d = 0;
      if (xd >= 0.5) {
        const int64_t i = int64_t(xd);
        precise double fr = xd - double(i);
        d = i + (fr >= 0.5 ? 1 : 0);
      }
      bd.dropped[t][item] = d;
    }
  } else if (tid == 0) {
    bd.dropped[t][item] = 0;
  }
}

// ---- rd_tcq (c17_tcq.slang's tcq_inv): written with select(), & and | (no ?:, && or ||, which Slang turns into
// branches).

// A coefficient's candidates under quantizer q1, as cands_of() (rd_int.cpp): base, base + 1, 0 in that order, a clamped
// repeat (and level 0 on the last position) left out; costs kInfV where none.
struct Cand {
  int64_t ec0, ec1, oc;
  int el0, el1, ol;
  bool has_e0, has_o;
};
Cand cands(int X, Q q, bool last, int q1, int* lb) {
  Cand k;
  k.ec0 = kInfV;
  k.ec1 = kInfV;
  k.oc = kInfV;
  k.el0 = 0;
  k.el1 = 0;
  k.ol = 0;
  k.has_o = false;
  int ne = 0;
  const int base = (X + select(q1 != 0, q.dqv, 0)) / (2 * q.dqv);  // exact: the flag keeps X below 2^24
  int prev = -1;
  [unroll] for (int i = 0; i < 3; i++) {
    const int l = min(select(i == 0, base, select(i == 1, base + 1, 0)), q.maxl);
    const bool skip = ((l == 0) & last) | ((i == 2) & (base == 0)) | (l == prev);
    prev = select(skip, prev, l);
    const int64_t e = int64_t(X) - select(l == 0, int64_t(0), int64_t(2 * l - q1) * q.dqv);
    const int64_t j = ((e * e) << 8) + q.lam * int64_t(lb[l]);
    const bool odd = (l & 1) != 0;
    const bool to_o = !skip & odd, to_e0 = !skip & !odd & (ne == 0), to_e1 = !skip & !odd & (ne == 1);
    k.oc = select(to_o, j, k.oc);
    k.ol = select(to_o, l, k.ol);
    k.has_o = k.has_o | to_o;
    k.ec0 = select(to_e0, j, k.ec0);
    k.el0 = select(to_e0, l, k.el0);
    k.ec1 = select(to_e1, j, k.ec1);
    k.el1 = select(to_e1, l, k.el1);
    ne += select(to_e0 | to_e1, 1, 0);
  }
  k.has_e0 = ne > 0;
  return k;
}

// A stored level's terms (sums()): its bits, and (c - dq)^2 - c^2 with the level read back as int32 (tcq_vec()) and
// dequantized by the quantizer of the state it was taken from.
struct Term {
  int64_t e;
  int b;
};
Term term(int l, int q1, int cf, Q q, int txs, int* lb) {
  const int level = select(cf < 0, -l, l), la = abs(level);
  const int v = int((((int64_t(2 * la - q1) * q.dqv) & 0xffffff) + 4) >> 3) >> (txs + 1);
  const int dq = clamp(select(level < 0, -v, v), -32768, 32767);
  const int64_t e = int64_t(cf - dq);
  Term r;
  r.e = select(la == 0, int64_t(0), e * e - int64_t(cf) * cf);
  r.b = lb[la];
  return r;
}
struct Terms {
  Term e0, e1, o;
};
Terms terms_of(Cand k, int q1, int cf, Q q, int txs, int* lb) {
  Terms t;
  t.e0 = term(k.el0, q1, cf, q, txs, lb);
  t.e1 = term(k.el1, q1, cf, q, txs, lb);
  t.o = term(k.ol, q1, cf, q, txs, lb);
  return t;
}

static const int kNext = 0x37265140;  // next[self][0], a nibble a state

[shader("compute")]
[numthreads(64, 1, 1)]
void rd_tcq(uint3 gid: SV_GroupID, uint tid: SV_GroupIndex) {
  Frame* f = pc.f;
  Band* bd = pc.bd;
  const int t = pc.t, item = (int(gid.y) * 16 + int(gid.x)) * kG + int(tid);
  if (item >= items_of(bd, t)) return;
  const int sbi = bd.items[t][item].trial / (kSbBlocks * f.S);
  const Q q = f.q[int(f.sb_q[frame_sb(f, bd, sbi)])];
  const int txs = f.txs[t], sh = 4 + txs, n = min(tx_w(t), 32) * min(tx_h(t), 32), rd_zero = f.rd_zero;
  int* coeff = bd.coeff[t] + item * n;
  int* scan = f.scan[t];
  int* lb = f.lb;
  int* eb = f.eb;
  // The end of block, sum c^2 and the flag.
  int eob = 0;
  int64_t c2 = 0;
  bool flag = false;
  for (int c = 0; c < n; c++) {
    const int cf = coeff[scan[c]];
    const uint a = select(cf < 0, 0u - uint(cf), uint(cf));
    flag = flag | (a >= (1u << (20 - txs)));
    c2 += int64_t(cf) * cf;
    eob = select((int64_t(a) << sh) >= q.first, c + 1, eob);
  }
  Out o;
  if (flag) {
    o.d = 0;
    o.bits = 0;
    o.flag = 1;
    bd.outs[t][item] = o;
    return;
  }
  int64_t J[8], E[8];
  int B[8];
  [unroll] for (int s = 0; s < 8; s++) {
    J[s] = select((s == 0) & (rd_zero == 0), int64_t(0), kInfV);
    E[s] = 0;
    B[s] = eb[eob];
  }
  int64_t tail = 0;
  for (int c = eob - 1; c >= 0; c--) {
    const int cf = coeff[scan[c]];
    const int X = abs(cf) << sh;
    const bool last = (rd_zero == 0) & (c == eob - 1);
    const Cand k0 = cands(X, q, last, 0, lb), k1 = cands(X, q, last, 1, lb);
    const Terms t0 = terms_of(k0, 0, cf, q, txs, lb), t1 = terms_of(k1, 1, cf, q, txs, lb);
    int64_t nJ[8], nE[8];
    int nB[8];
    [unroll] for (int a = 0; a < 8; a += 2) {
      const bool q1 = (a & 2) != 0;
      const Cand k = q1 ? k1 : k0;  // q1 is a constant once unrolled
      const Terms tt = q1 ? t1 : t0;
      [unroll] for (int side = 0; side < 2; side++) {
        const int self = a + side, other = a + 1 - side, ns = (kNext >> (4 * self)) & 15;
        const int64_t c0 = J[self] + k.ec0, c1 = J[self] + k.ec1;
        const bool se = c1 < c0;
        const int64_t even = select(se, c1, c0), odd = J[other] + k.oc;
        const bool take = select(side != 0, odd <= even, odd < even);
        const int64_t v = select(take, odd, even);
        nJ[ns] = select(v < kInfV, v, kInfV);
        nE[ns] = select(take, E[other] + tt.o.e, E[self] + select(se, tt.e1.e, tt.e0.e));
        nB[ns] = select(take, B[other] + tt.o.b, B[self] + select(se, tt.e1.b, tt.e0.b));
      }
    }
    [unroll] for (int s = 0; s < 8; s++) {
      J[s] = nJ[s];
      E[s] = nE[s];
      B[s] = nB[s];
    }
    // --rd-zero: the path may start here (end of block c + 1, from state 0) into states 0 and 4.
    const bool at = (rd_zero != 0) & (X >= q.first);
    const int64_t s = tail + q.lam * eb[c + 1];
    const bool r0 = at & k0.has_e0 & (k0.el0 != 0) & (s + k0.ec0 < J[0]), r4 = at & k0.has_o & (s + k0.oc < J[4]);
    J[0] = select(r0, s + k0.ec0, J[0]);
    E[0] = select(r0, t0.e0.e, E[0]);
    B[0] = select(r0, eb[c + 1] + t0.e0.b, B[0]);
    J[4] = select(r4, s + k0.oc, J[4]);
    E[4] = select(r4, t0.o.e, E[4]);
    B[4] = select(r4, eb[c + 1] + t0.o.b, B[4]);
    const int64_t t2 = tail + ((int64_t(X) * X) << 8);
    tail = select(rd_zero != 0, select(t2 < kInfV, t2, kInfV), tail);
  }
  int64_t Js = J[0], Es = E[0];
  int Bs = B[0];
  [unroll] for (int s = 1; s < 8; s++) {
    const bool lt = J[s] < Js;
    Js = select(lt, J[s], Js);
    Es = select(lt, E[s], Es);
    Bs = select(lt, B[s], Bs);
  }
  // The end: (d, bits, flag) from the winner's (J, E, B), the tail and the squared coefficients.
  const int dsh = 16 + 2 * txs;
  const bool zero = (eob == 0) | ((rd_zero != 0) & (tail + q.lam * 512 < Js));
  const int64_t e2 = c2 + bd.dropped[t][item] + select(zero, int64_t(0), Es);
  o.d = select(e2 >= (kInf >> dsh), kInf, e2 << dsh);
  o.bits = select(zero, eb[0], Bs);
  o.flag = select(!zero & (Js >= kInfV), 1, 0);
  bd.outs[t][item] = o;
}

// ---- rd_sum

groupshared int g_first[kSbBlocks];

// An item's costs into c (d, bits); false where it is missing or past the bounds.
bool item_cost(Band* bd, int t, int i, out int64_t d, out int bits) {
  d = 0;
  bits = 0;
  if (i < 0) return false;
  const Out o = bd.outs[t][i];
  d = o.d;
  bits = o.bits;
  return o.flag == 0;
}

// Trial tr's record (block w x h; luma size t, chroma tc), and a 64-size block's parts into q.
Rec trial_rec(Frame* f, Band* bd, Trial tr, int w, int h, int t, int tc, out Parts q) {
  Rec r;
  bool ok = item_cost(bd, t, tr.item[0], r.d[0], r.bits[0]);
  [unroll] for (int pl = 0; pl < 2; pl++) {
    const bool want = f.uv != 0 && min(w, h) >= 8 && tr.mode != 0;
    const bool got = item_cost(bd, tc, tr.citem[pl], r.d[1 + pl], r.bits[1 + pl]);
    ok = ok && (got || !want);
  }
  q.d = 0;
  q.bits = 0;
  q.flag = 1;
  // residual_cost()'s 32x32 parts of a 64-wide or -high block, all of them (the CPU picks at its lam).
  if (w == 64 || h == 64) {
    bool pok = true;
    for (int p = 1; p <= (w / 32) * (h / 32); p++) {
      int64_t pd;
      int pb;
      pok = item_cost(bd, 3, tr.item[p], pd, pb) && pok;
      q.d = add(q.d, pd);
      q.bits += pb;
    }
    q.flag = pok ? 0 : 1;
  }
  r.flag = ok ? 0 : 1;
  return r;
}
// An intra block's chroma: DC, CfL (flagged where it has none, or the CPU must compute it).
Uv block_uv(Band* bd, int sbi, int b, int tc) {
  Uv u;
  bool uok = true;
  [unroll] for (int j = 0; j < 4; j++) uok = item_cost(bd, tc, bd.bitems[(sbi * kSbBlocks + b) * 4 + j], u.d[j], u.bits[j]) && uok;
  [unroll] for (int pl = 0; pl < 2; pl++) {
    u.alpha[pl] = uok ? bd.cfl[(sbi * kSbBlocks + b) * 2 + pl] : 0;
    uok = uok && u.alpha[pl] != kCflUnsure;
  }
  u.flag = uok ? 0 : 1;
  u.pad = 0;
  return u;
}

// G2: the superblock's alt-kind records into the row's list (Band::xrecs from its first, Push::xcap at most), with
// their keys; kind i's blocks 0-4 chroma.
void x_sum(Frame* f, Band* bd, int sbi, uint tid) {
  const int S = f.S;
  if (tid == 0) {
    const int n = min(bd.xn[1 + 3 * sbi], kSbBlocks * S);
    int base;
    InterlockedAdd(bd.xctr[0], n, base);
    g_first[0] = base;
    g_first[1] = clamp(pc.xcap - base, 0, n);
    bd.xn[2 + 3 * sbi] = base;
    bd.xn[3 + 3 * sbi] = g_first[1];
  }
  GroupMemoryBarrierWithGroupSync();
  const int base = g_first[0], n = g_first[1];
  for (int j = int(tid); j < n; j += 64) {
    const Trial tr = bd.trials[sbi * kSbBlocks * S + j];
    int x, y, w, h;
    sb_block_geom(tr.b, x, y, w, h);
    const int t = tx_of(w, h), tc = min(w, h) >= 8 ? tx_of(w / 2, h / 2) : 0;
    Parts q;
    const Rec r = trial_rec(f, bd, tr, w, h, t, tc, q);
    XRec o;
    [unroll] for (int i = 0; i < 3; i++) {
      o.d[i] = r.d[i];
      o.bits[i] = r.bits[i];
    }
    o.flag = r.flag;
    o.key = tr.b | ((tr.mode + 1) << 9) | (tr.ref << 13);
    o.mv = (tr.mvx & 0xffff) | (tr.mvy << 16);
    o.pd = q.d;
    o.pbits = q.bits;
    o.pflag = q.flag;
    bd.xrecs[base + j] = o;
  }
  if (pc.kind == kKindI && f.uv != 0 && tid < 5) {
    int x, y, w, h;
    sb_block_geom(int(tid), x, y, w, h);
    bd.xuv[sbi * 5 + int(tid)] = block_uv(bd, sbi, int(tid), tx_of(w / 2, h / 2));
  }
}

[shader("compute")]
[numthreads(64, 1, 1)]
void rd_sum(uint3 gid: SV_GroupID, uint tid: SV_GroupIndex) {
  const int sbi = int(gid.x);
  if (sbi >= pc.nsb) return;
  Frame* f = pc.f;
  Band* bd = pc.bd;
  const int S = f.S;
  if (pc.kind != 0) {
    x_sum(f, bd, sbi, tid);
    return;
  }
  if (uint(bd.counts[sbi * kSbBlocks]) == kSkipped) return;  // part d: rd_list skipped it (the CPU's)
  if (tid == 0) {  // each block's first record: the blocks before it, in order
    int run = 0;
    for (int b = 0; b < kSbBlocks; b++) {
      g_first[b] = run;
      run += min(int(bd.counts[sbi * kSbBlocks + b]), S);
    }
  }
  GroupMemoryBarrierWithGroupSync();
  for (int b = int(tid); b < kSbBlocks; b += 64) {
    int x, y, w, h;
    sb_block_geom(b, x, y, w, h);
    const int t = tx_of(w, h), tc = min(w, h) >= 8 ? tx_of(w / 2, h / 2) : 0, first = (sbi * kSbBlocks + b) * S;
    const int n = min(int(bd.counts[sbi * kSbBlocks + b]), S);
    bd.first[sbi * kSbBlocks + b] = g_first[b];
    for (int k = 0; k < n; k++) {
      Parts q;
      const Rec r = trial_rec(f, bd, bd.trials[first + k], w, h, t, tc, q);
      if (w == 64 || h == 64) bd.parts[(sbi * 5 + b) * S + k] = q;
      const int at = g_first[b] + k;
      if (at < f.cap) bd.recs[sbi * f.cap + at] = r;
    }
    if (f.uv == 0) continue;
    bd.uv[sbi * kSbBlocks + b] = block_uv(bd, sbi, b, tc);
  }
}

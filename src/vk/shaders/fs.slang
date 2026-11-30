// Kind w's full search on the GPU (docs/superpowers/specs/2026-11-22-alt-w-full-search-gpu-design.md): rd_pass.cpp's
// full_search(), the same MVs (its speed addendum: 2026-11-22-alt-w-fs-gpu-speed-addendum.md). A unit is one superblock
// of a row and one reference. fs_whole: per row of offsets every 8x8 cell's SAD, on chip, and each block's least
// (j, ox); fs_refine: the least (j, oy) over the rows, then the half and quarter steps. Integers only; the min
// reductions give one answer in any order (every key distinct).
import common;

static const int kReach = 64;
static const int kN = 2 * kReach + 1;  // offsets a side
static const int kOffsets = kN * kN;
static const int64_t kMax = 0x7fffffffffffffffLL;  // SbOut: no candidate
static const int16_t kNoMv = int16_t(-32768);      // SbDecision::kNoMv
static const int kMePenalty = 4;
static const int kSearched = 169;  // the blocks with min(w, h) >= 8, ascending b: 85 squares x 5 less level 3's 64 x 4 halves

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

// The searched-block table (vk_fs.cpp's FsBlk): block b's geometry, sb_block_geom() once on the host.
struct Blk {
  int b, x, y, w, h;
};
// The launch's parameters (vk_fs.cpp's FsFrame).
struct Frame {
  Plane src;
  Plane refs[7];
  SbOut* out;        // the engine's, every superblock of the frame
  uint* rowbest;     // kChunk units x kSearched x kN
  int16_t* mv;       // the frame's: superblock x kSbBlocks x 7 x 2 (full_search()'s array)
  int* dbg;          // fs_refine's whole pel: superblock x 7 x kSbBlocks x 4 (bx, by, least); null: none
  Blk* blk;          // kSearched
  int sb_cols, nrefs;
};
struct Push {
  Frame* f;
  int row, u0, n, pad;  // the units [u0, u0 + n) of superblock row `row` (unit = column * nrefs + reference); pad: emit()'s
};
[vk::push_constant] ConstantBuffer<Push> pc;

struct Unit {
  int u;           // in the chunk
  int sb, r, x, y;  // the superblock (frame index), the reference, the superblock's top left
};
Unit unit(int u) {
  Unit t;
  const int gu = pc.u0 + u;
  t.u = u;
  t.r = gu % pc.f.nrefs;
  const int col = gu / pc.f.nrefs;
  t.sb = pc.row * pc.f.sb_cols + col;
  t.x = col * 64;
  t.y = pc.row * 64;
  return t;
}

// full_search()'s FsBlock: searched (min(w, h) >= 8 and an engine candidate), and the charge's centre: the engine's MV
// for this reference, as sb_out_to_decision() makes it (int16 1/8 pel, its wrap) / 8 toward zero; (0, 0) without one.
// b is a table entry's (min(w, h) >= 8 already).
bool searched(SbOut* o, int b) { return o.c_inter_cost[b] != kMax; }
int centre(SbOut* o, int r, int b, bool col) {
  if (o.c_rcost[r][b] == 0xffffffffu) return 0;
  const int q = col ? int(o.c_rmvx[r][b]) : int(o.c_rmvy[r][b]);
  return (((q * 2) << 16) >> 16) / 8;
}

// fs_whole: a workgroup is (offset row oy, unit). The cells stay on chip (the speed addendum's option 1, variant (a)).
// A: the source's 64x64 and the reference window, win(y, x) = ref.at(sb_y + oy - 64 + y, sb_x - 64 + x), y < 64, packed
//    4 bytes a word in shared memory; the searched blocks' centres.
// B: 576 threads, a thread a cell and 16 neighbouring ox (9 groups cover 129; ox 129-143 are computed and unused): the
//    cell's SAD at each, as full_search()'s cells, into shared memory (2 a word). |a - b| stays: the addendum's
//    a + b - 2 min(a, b) (box sums in A, or sliding sums in B) measured the same on both GPUs (2026-11-22, step 3),
//    so it is not used.
// C: 640 threads, 4 quadrants x 160 ox slots (129-159 idle: key 0xffffffff); a wave stays in one quadrant (waves of 8,
//    16 or 32 laid out by thread index; other sizes take emit()'s per-lane atomics). Each thread sums its quadrant's 16 cells into its 41 blocks by pairs, then
//    after a barrier the 64x32, 32x64 and 64x64 from the quadrants' 32x32; each block's key (j << 8) | ox, the least
//    over the row's ox by WaveActiveMin and a shared InterlockedMin (every key distinct: one answer in any order).
// D: rowbest[unit][table entry][oy].
static const int kWholeThreads = 640;
static const int kWinWords = 52;   // a window row: 208 bytes (192 read by live offsets, 207 by the idle ox)
static const int kCellWords = 73;  // a cell's 144 SADs, 2 a word, plus a word (fewer bank conflicts on the writes)
static const int kSlots = 160;     // phase C's ox slots a quadrant
groupshared uint g_src[64 * 16];
groupshared uint g_win[64 * kWinWords];
groupshared uint g_cell[64 * kCellWords];
groupshared uint g_q32[4 * kSlots];
groupshared uint g_best[kSearched];
groupshared int g_ex[kSearched], g_ey[kSearched];  // the centre; g_ex INT_MIN: not searched

// Block s's key at offset (ox, oy) from its sum, the least over the wave into g_best[s]. s is the same for the wave
// where the wave's size divides kSlots (8, 16 or 32: both our GPUs run fs_whole in 32); else (Wave64: 160 = 2.5 x 64, a
// wave spans two quadrants, two blocks s) or with Push::pad (the tests) each lane's own atomic: the same least.
void emit(int s, uint sum, int ox, int oy, bool live) {
  if (g_ex[s] == int(0x80000000)) return;
  const uint j = sum + uint(kMePenalty * (abs(ox - kReach - g_ex[s]) + abs(oy - kReach - g_ey[s])));
  const uint key = live ? (j << 8) | uint(ox) : 0xffffffffu;
  if (pc.pad != 0 || kSlots % int(WaveGetLaneCount()) != 0) {
    InterlockedMin(g_best[s], key);
    return;
  }
  const uint m = WaveActiveMin(key);
  if (WaveIsFirstLane()) InterlockedMin(g_best[s], m);
}

[shader("compute")]
[numthreads(kWholeThreads, 1, 1)]
void fs_whole(uint3 gid: SV_GroupID, uint tid: SV_GroupIndex) {
  const Unit t = unit(int(gid.y));
  const int oy = int(gid.x);
  SbOut* o = pc.f.out + t.sb;
  Plane sp = pc.f.src, rf = pc.f.refs[t.r];
  // A.
  for (int i = int(tid); i < 64 * 16; i += kWholeThreads) {
    const int y = t.y + (i >> 4), x = t.x + (i & 15) * 4;
    g_src[i] = uint(sp.at(y, x)) | uint(sp.at(y, x + 1)) << 8 | uint(sp.at(y, x + 2)) << 16 | uint(sp.at(y, x + 3)) << 24;
  }
  for (int i = int(tid); i < 64 * kWinWords; i += kWholeThreads) {
    const int y = t.y + oy - kReach + i / kWinWords, x = t.x - kReach + (i % kWinWords) * 4;
    g_win[i] = uint(rf.at(y, x)) | uint(rf.at(y, x + 1)) << 8 | uint(rf.at(y, x + 2)) << 16 | uint(rf.at(y, x + 3)) << 24;
  }
  if (tid < kSearched) {
    const int s = int(tid), b = pc.f.blk[s].b;
    g_best[s] = 0xffffffffu;
    const bool on = searched(o, b);
    g_ex[s] = on ? centre(o, t.r, b, true) : int(0x80000000);
    g_ey[s] = on ? centre(o, t.r, b, false) : 0;
  }
  GroupMemoryBarrierWithGroupSync();
  // B. Threads in a wave: 8 cells across, consecutive groups of 16 ox (the same window words: broadcast reads).
  if (tid < 576) {
    const int cxi = int(tid) & 7, r = int(tid) >> 3, g = r % 9, cyi = r / 9;
    uint sad[16];
    [ForceUnroll] for (int k = 0; k < 16; k++) sad[k] = 0;
    for (int i = 0; i < 8; i++) {
      const int row = cyi * 8 + i;
      const uint c0 = g_src[row * 16 + cxi * 2], c1 = g_src[row * 16 + cxi * 2 + 1];
      int cur[8], w[24];
      [ForceUnroll] for (int j = 0; j < 4; j++) {
        cur[j] = int((c0 >> (8 * j)) & 255u);
        cur[j + 4] = int((c1 >> (8 * j)) & 255u);
      }
      const int wb = row * kWinWords + cxi * 2 + g * 4;
      [ForceUnroll] for (int k = 0; k < 6; k++) {
        const uint v = g_win[wb + k];
        [ForceUnroll] for (int j = 0; j < 4; j++) w[k * 4 + j] = int((v >> (8 * j)) & 255u);
      }
      [ForceUnroll] for (int k = 0; k < 16; k++)
        [ForceUnroll] for (int j = 0; j < 8; j++) sad[k] += uint(abs(cur[j] - w[k + j]));
    }
    const int cb = (cyi * 8 + cxi) * kCellWords + g * 8;
    [ForceUnroll] for (int m = 0; m < 8; m++) g_cell[cb + m] = sad[2 * m] | sad[2 * m + 1] << 16;
  }
  GroupMemoryBarrierWithGroupSync();
  // C. Quadrant q (qx, qy), cells (4 qy + a) * 8 + 4 qx + b.
  const int q = int(tid) / kSlots, ox = int(tid) % kSlots, qx = q & 1, qy = q >> 1;
  const bool live = ox < kN;
  const int oc = live ? ox : 0;
  uint v[4][4];
  [ForceUnroll] for (int a = 0; a < 4; a++)
    [ForceUnroll] for (int b = 0; b < 4; b++)
      v[a][b] = (g_cell[((4 * qy + a) * 8 + 4 * qx + b) * kCellWords + (oc >> 1)] >> ((oc & 1) * 16)) & 0xffffu;
  // 8x8: level 3's squares 21 + y * 8 + x, kind 0: table entries 105 + y * 8 + x.
  [ForceUnroll] for (int a = 0; a < 4; a++)
    [ForceUnroll] for (int b = 0; b < 4; b++) emit(105 + (4 * qy + a) * 8 + 4 * qx + b, v[a][b], ox, oy, live);
  // 16x16: level 2's squares 5 + Y * 4 + X; below entry 105 the table entry is b = square * 5 + kind.
  uint s16[2][2];
  [ForceUnroll] for (int n = 0; n < 2; n++)
    [ForceUnroll] for (int m = 0; m < 2; m++) {
      const uint t0 = v[2 * n][2 * m] + v[2 * n][2 * m + 1], t1 = v[2 * n + 1][2 * m] + v[2 * n + 1][2 * m + 1];
      const uint l0 = v[2 * n][2 * m] + v[2 * n + 1][2 * m], l1 = v[2 * n][2 * m + 1] + v[2 * n + 1][2 * m + 1];
      const int e = (5 + (2 * qy + n) * 4 + 2 * qx + m) * 5;
      emit(e, t0 + t1, ox, oy, live);
      emit(e + 1, t0, ox, oy, live);
      emit(e + 2, t1, ox, oy, live);
      emit(e + 3, l0, ox, oy, live);
      emit(e + 4, l1, ox, oy, live);
      s16[n][m] = t0 + t1;
    }
  // 32x32: level 1's square 1 + qy * 2 + qx.
  {
    const uint top = s16[0][0] + s16[0][1], bottom = s16[1][0] + s16[1][1];
    const uint left = s16[0][0] + s16[1][0], right = s16[0][1] + s16[1][1];
    const int e = (1 + qy * 2 + qx) * 5;
    emit(e, top + bottom, ox, oy, live);
    emit(e + 1, top, ox, oy, live);
    emit(e + 2, bottom, ox, oy, live);
    emit(e + 3, left, ox, oy, live);
    emit(e + 4, right, ox, oy, live);
    g_q32[q * kSlots + ox] = top + bottom;
  }
  GroupMemoryBarrierWithGroupSync();
  // 64x32 and 32x64 (level 0's kinds 1-4: quadrant q takes kind q + 1), and 64x64 on quadrant 0.
  {
    const uint a0 = g_q32[ox], a1 = g_q32[kSlots + ox], a2 = g_q32[2 * kSlots + ox], a3 = g_q32[3 * kSlots + ox];
    const uint half = q == 0 ? a0 + a1 : q == 1 ? a2 + a3 : q == 2 ? a0 + a2 : a1 + a3;
    emit(1 + q, half, ox, oy, live);
    if (q == 0) emit(0, a0 + a1 + a2 + a3, ox, oy, live);
  }
  GroupMemoryBarrierWithGroupSync();
  // D.
  if (tid < kSearched && g_ex[tid] != int(0x80000000))
    pc.f.rowbest[(uint64_t(t.u) * kSearched + tid) * kN + oy] = g_best[tid];
}

// fs_refine: a workgroup is (searched-table entry, unit); the first entry's also writes kNoMv for the 256 blocks under
// 8 (level 3's halves). The whole pel: the least (j << 8) | oy over the rows' bests. Then the two rounds, steps 2 and 1
// quarter pels: the 8 trials around the centre in full_search()'s order, each one's SAD over the block against
// predict()'s samples (rd_inter_px(): a kept phase plane only inside the plane, every tap clamped outside), the first
// least taken if below the round's starting SAD. Reductions by wave and a shared atomic: integer min and sums, the same
// value in any order.
static const int kRefineThreads = 128;
groupshared uint g_key;
groupshared uint g_sum[2][8];  // a round's 8 trial SADs
[shader("compute")]
[numthreads(kRefineThreads, 1, 1)]
void fs_refine(uint3 gid: SV_GroupID, uint tid: SV_GroupIndex) {
  const Unit t = unit(int(gid.y));
  const int si = int(gid.x);
  const Blk k = pc.f.blk[si];
  const int b = k.b;
  SbOut* o = pc.f.out + t.sb;
  int16_t* mv0 = pc.f.mv + uint64_t(t.sb) * kSbBlocks * 14;  // block x 7 references x (col, row)
  int16_t* mv = mv0 + b * 14;
  const bool last = (t.r == pc.f.nrefs - 1);  // the references past the frame's: none (full_search()'s kNoMv)
  if (tid == 0 && last)
    for (int r = t.r + 1; r < 7; r++) mv[r * 2] = kNoMv, mv[r * 2 + 1] = kNoMv;
  if (si == 0)
    for (int i = int(tid); i < 256; i += kRefineThreads) {
      int16_t* m = mv0 + ((21 + i / 4) * 5 + 1 + i % 4) * 14;  // squares 21-84 (8x8), kinds 1-4
      m[t.r * 2] = kNoMv, m[t.r * 2 + 1] = kNoMv;
      if (last)
        for (int r = t.r + 1; r < 7; r++) m[r * 2] = kNoMv, m[r * 2 + 1] = kNoMv;
    }
  if (!searched(o, b)) {
    if (tid == 0) mv[t.r * 2] = kNoMv, mv[t.r * 2 + 1] = kNoMv;
    return;  // the same for the whole workgroup
  }
  if (tid == 0) g_key = 0xffffffffu;
  if (tid < 16) g_sum[tid >> 3][tid & 7] = 0;
  GroupMemoryBarrierWithGroupSync();
  uint* rb = pc.f.rowbest + (uint64_t(t.u) * kSearched + si) * kN;
  // 129 rows, thread 0 has two. (A loop `for (oy = tid; oy < kN; oy += 128)` read row 0 on every thread on the Arc Pro
  // B50, 2026-11-22.)
  const int o0 = int(tid), o1 = o0 + kRefineThreads;
  uint key = ((rb[o0] >> 8) << 8) | uint(o0);
  if (o1 < kN) key = min(key, ((rb[o1] >> 8) << 8) | uint(o1));
  key = WaveActiveMin(key);
  if (WaveIsFirstLane()) InterlockedMin(g_key, key);
  GroupMemoryBarrierWithGroupSync();
  key = g_key;
  const int oy = int(key & 255u);
  const uint least = key >> 8;
  const int bx = int(rb[oy] & 255u) - kReach, by = oy - kReach;
  if (tid == 0 && pc.f.dbg != nullptr) {
    int* d = pc.f.dbg + ((uint64_t(t.sb) * 7 + t.r) * kSbBlocks + b) * 4;
    d[0] = bx, d[1] = by, d[2] = int(least);
  }
  // The centre's SAD: the least less its charge (the cells' sum there, predict()'s at phase 0).
  int now = int(least) - kMePenalty * (abs(bx - centre(o, t.r, b, true)) + abs(by - centre(o, t.r, b, false)));
  int qx = bx * 4, qy = by * 4;
  Plane s = pc.f.src, rf = pc.f.refs[t.r];
  const int lw = firstbitlow(k.w), n = k.w * k.h;  // w a power of 2
  for (int step = 2; step >= 1; step--) {
    const int cx = qx, cy = qy, rd = 2 - step;
    uint acc[8];
    [ForceUnroll] for (int j = 0; j < 8; j++) acc[j] = 0;
    for (int p = 0; p < (n + kRefineThreads - 1) / kRefineThreads; p++) {  // not i = tid; i += 128: the B50 (above)
      const int i = p * kRefineThreads + int(tid);
      if (i >= n) break;
      const int Y = t.y + k.y + (i >> lw), X = t.x + k.x + (i & (k.w - 1));
      const int c = s.at(Y, X);
      [ForceUnroll] for (int j = 0; j < 8; j++) {
        const int m = j < 4 ? j : j + 1;  // (dy + 1) * 3 + (dx + 1), the centre skipped
        acc[j] += uint(abs(c - rd_inter_px(rf, Y, X, cy + (m / 3 - 1) * step, cx + (m % 3 - 1) * step)));
      }
    }
    [ForceUnroll] for (int j = 0; j < 8; j++) {
      const uint v = WaveActiveSum(acc[j]);
      if (WaveIsFirstLane()) InterlockedAdd(g_sum[rd][j], v);
    }
    GroupMemoryBarrierWithGroupSync();
    for (int j = 0; j < 8; j++) {
      const int m = j < 4 ? j : j + 1;
      if (int(g_sum[rd][j]) < now) now = int(g_sum[rd][j]), qx = cx + (m % 3 - 1) * step, qy = cy + (m / 3 - 1) * step;
    }
  }
  if (tid == 0) mv[t.r * 2] = int16_t(qx * 2), mv[t.r * 2 + 1] = int16_t(qy * 2);
}

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <vector>

#include "check.h"
#include "core/encoder.h"
#include "core/quant.h"
#include "core/rd_pass.h"
#include "gpu/sb_blocks.h"
#include "test_frames.h"

// A flat keyframe superblock (its neighbours flat too) whose 32x32 squares have DC as the engine's intra
// mode and whose smaller blocks have V: DC predicts the squares exactly, so each stays one block.
static int flat_dc_squares_stay_whole() {
  Frame420 f = make_frame(128, 128);
  for (auto& p : f.y) p = 100;
  pad_frame(f);
  SbDecision sb;
  sb.cands.resize(celv2::kSbBlocks);
  for (int b = 0; b < celv2::kSbBlocks; b++) {
    sb.cands[b].intra_cost = 1;
    sb.cands[b].intra = IntraMode::V;
  }
  for (int q = 0; q < 4; q++) sb.cands[celv2::sb_square_id(1, q & 1, q >> 1) * 5].intra = IntraMode::DC;
  RdPassParams p;
  p.qindex = 120;
  p.intra64 = false;
  for (double& s : p.scale) s = 1;
  rd_pass_sb(f, {}, 64, 64, p, sb);
  CHECK_EQ(sb.tree.size(), 5u);
  CHECK(sb.tree[0] == Part::Split);
  for (int q = 1; q < 5; q++) CHECK(sb.tree[q] == Part::None);
  for (const BlockDecision& d : sb.blocks) CHECK(d.intra == IntraMode::DC);
  return 0;
}

// Horizontal stripes (each row one value, the left neighbours too) whose blocks all have V as the
// engine's mode: H predicts them exactly, and the pass finds it only when it tries every mode.
static int every_intra_mode_finds_h() {
  for (int all = 0; all < 2; all++) {
    Frame420 f = make_frame(128, 128);
    for (int y = 0; y < 128; y++)
      for (int x = 0; x < 128; x++) f.y[y * f.stride_y() + x] = static_cast<uint8_t>(40 + (y * 37) % 160);
    pad_frame(f);
    SbDecision sb;
    sb.cands.resize(celv2::kSbBlocks);
    for (int b = 0; b < celv2::kSbBlocks; b++) {
      sb.cands[b].intra_cost = 1;
      sb.cands[b].intra = IntraMode::V;
    }
    RdPassParams p;
    p.qindex = 120;
    p.all_intra_modes = all != 0;
    p.intra64 = false;
    for (double& s : p.scale) s = 1;
    rd_pass_sb(f, {}, 64, 64, p, sb);
    for (const BlockDecision& d : sb.blocks) CHECK(d.intra == (all ? IntraMode::H : IntraMode::V));
  }
  return 0;
}

// A flat keyframe superblock but for its first 32x32 square, whose bottom half is two different
// flat 16x16 squares: the cheapest tree halves it, keeps the top half whole and splits the bottom
// half vertically (AV2 partitions each half again), not four quarters nor two whole halves.
static int a_half_splits_again() {
  Frame420 f = make_frame(128, 128);
  for (auto& p : f.y) p = 100;
  for (int y = 80; y < 96; y++)
    for (int x = 64; x < 96; x++) f.y[y * f.stride_y() + x] = static_cast<uint8_t>(x < 80 ? 40 : 200);
  pad_frame(f);
  SbDecision sb;
  sb.cands.resize(celv2::kSbBlocks);
  for (int b = 0; b < celv2::kSbBlocks; b++) {
    sb.cands[b].intra_cost = 1;
    sb.cands[b].intra = IntraMode::DC;
  }
  RdPassParams p;
  p.qindex = 120;
  p.intra64 = false;
  for (double& s : p.scale) s = 1;
  rd_pass_sb(f, {}, 64, 64, p, sb);
  const std::vector<Part> want = {Part::Split, Part::Horz, Part::None, Part::Vert, Part::None, Part::None,
                                  Part::None, Part::None, Part::None};
  CHECK(sb.tree == want);
  CHECK_EQ(sb.blocks.size(), 6u);
  return 0;
}

// A flat keyframe superblock with the engines' candidates (none for the 64x64 level's five blocks):
// with intra64 the pass scores those itself and keeps one 64x64 block, without it splits.
static int flat_superblock_one_intra64_block() {
  for (int on = 0; on < 2; on++) {
    Frame420 f = make_frame(128, 128);
    for (auto& p : f.y) p = 100;
    pad_frame(f);
    SbDecision sb;
    sb.cands.resize(celv2::kSbBlocks);
    for (int b = 5; b < celv2::kSbBlocks; b++) {
      sb.cands[b].intra_cost = 1;
      sb.cands[b].intra = IntraMode::DC;
    }
    RdPassParams p;
    p.qindex = 120;
    p.intra64 = on != 0;
    for (double& s : p.scale) s = 1;
    rd_pass_sb(f, {}, 64, 64, p, sb);
    CHECK(sb.tree[0] == (on ? Part::None : Part::Split));
    CHECK_EQ(sb.blocks.size(), on ? 1u : 4u);
    CHECK_EQ(sb.blocks[0].w4, on ? 16 : 8);
  }
  return 0;
}

// An inter frame's side prices (Encoder::side_costs()): the 8x4 / 4x8 halves of an 8x8 code no partition symbol
// (NONE their only one: 0, where a 16x8's is coded) and an inter block of theirs only skip_txfm 0, less than the
// is_inter and skip_txfm flags of larger ones.
static int side_costs_of_8x4() {
  const int w = 128, h = 128;
  Encoder enc(SeqConfig{w, h, 30, 1, 120});
  enc.encode(scene_frame(w, h), uniform_decision(w, h, 64), true);
  enc.begin(FrameSpec{});
  SideCosts t;
  enc.side_costs(t);
  CHECK_EQ(t.part_half[3][0][0], 0);
  CHECK_EQ(t.part_half[3][1][0], 0);
  CHECK(t.part_half[2][0][0] > 0 && t.part_half[2][1][0] > 0);
  CHECK(t.skip_txfm > 0 && t.skip_txfm < t.inter_block);
  return 0;
}

// The pass prices an inter frame's 8x4 / 4x8 blocks by skip_txfm alone (inter_side()): with an inter block's flags
// at 10000 bits and every other side price 0, a picture its reference predicts exactly takes 8x4s throughout (128
// blocks), not one 64x64 block.
static int inter_8x4_flags_are_skip_txfm() {
  const Frame420 f = scene_frame(128, 128);
  SbDecision sb;
  sb.cands.resize(celv2::kSbBlocks);
  for (int b = 0; b < celv2::kSbBlocks; b++) {
    int x, y, bw, bh;
    celv2::sb_block_geom(b, &x, &y, &bw, &bh);
    sb.cands[b].inter_cost = 1;
    sb.cands[b].inter.inter = true;  // reference 0, MV 0
    sb.cands[b].inter.w4 = static_cast<uint8_t>(bw / 4), sb.cands[b].inter.h4 = static_cast<uint8_t>(bh / 4);
  }
  SideCosts t;
  t.inter_block = 10000 * 512;
  RdPassParams p;
  p.qindex = 120;
  p.block_bits = 0;
  p.side = &t;
  for (double& s : p.scale) s = 1;
  rd_pass_sb(f, {&f}, 64, 64, p, sb);
  CHECK_EQ(sb.blocks.size(), 128u);
  for (const BlockDecision& d : sb.blocks) CHECK(d.inter && d.w4 * d.h4 == 2);
  return 0;
}

// C17 step 2d's hook, G1's records: with SbDecision::rd_counts, block() takes its trial k's raw costs from rd_recs
// [rd_first[b] + k] and its own side bits. Flagged records, or none (past rd_cap), give the pass's own tree; records of
// 0 leave the side bits alone, the fewest DC's (where every_intra_mode_finds_h's stripes otherwise take H); a count one
// off throws.
static int rd_slots_hook() {
  Frame420 f = make_frame(128, 128);
  for (int y = 0; y < 128; y++)
    for (int x = 0; x < 128; x++) f.y[y * f.stride_y() + x] = static_cast<uint8_t>(40 + (y * 37) % 160);
  pad_frame(f);
  SbDecision sb;
  sb.cands.resize(celv2::kSbBlocks);
  for (int b = 0; b < celv2::kSbBlocks; b++) {
    sb.cands[b].intra_cost = 1;
    sb.cands[b].intra = IntraMode::V;
  }
  RdPassParams p;
  p.qindex = 120;
  p.all_intra_modes = true;
  p.intra64 = false;
  for (double& s : p.scale) s = 1;
  std::vector<RdTrial> trials;
  g_rd_trials = &trials;
  rd_pass_sb(f, {}, 64, 64, p, sb);
  g_rd_trials = nullptr;
  const std::vector<Part> tree = sb.tree;
  std::vector<uint8_t> counts(celv2::kSbBlocks, 0);
  for (const RdTrial& t : trials) counts[celv2::sb_block_index(t.x - 64, t.y - 64, t.w, t.h)]++;
  CHECK_EQ(counts[celv2::sb_square_id(1, 0, 0) * 5], 13);
  std::vector<int32_t> first(celv2::kSbBlocks);
  int n = 0;
  for (int b = 0; b < celv2::kSbBlocks; b++) first[b] = n, n += counts[b];
  std::vector<RdRec> recs(n, RdRec{{0, 0, 0}, {0, 0, 0}, 1});
  std::vector<RdParts> parts(5 * SbDecision::kRdSlots, RdParts{0, 0, 1});
  sb.rd_counts = counts.data(), sb.rd_first = first.data(), sb.rd_recs = recs.data(), sb.rd_parts = parts.data(), sb.rd_cap = n;
  rd_pass_sb(f, {}, 64, 64, p, sb);
  CHECK(sb.tree == tree);
  for (const BlockDecision& d : sb.blocks) CHECK(d.intra == IntraMode::H);
  for (RdRec& r : recs) r.flag = 0;
  sb.rd_cap = 0;  // every record past the cap
  rd_pass_sb(f, {}, 64, 64, p, sb);
  CHECK(sb.tree == tree);
  for (const BlockDecision& d : sb.blocks) CHECK(d.intra == IntraMode::H);
  sb.rd_cap = n;
  rd_pass_sb(f, {}, 64, 64, p, sb);
  for (const BlockDecision& d : sb.blocks) CHECK(d.intra == IntraMode::DC);
  auto throws = [&] {
    try {
      rd_pass_sb(f, {}, 64, 64, p, sb);
    } catch (const std::logic_error&) {
      return true;
    }
    return false;
  };
  const int b32 = celv2::sb_square_id(1, 0, 0) * 5;  // a 32x32 block (64x64 ones are not scored: intra64 off)
  CHECK(!throws());
  counts[b32]++;
  CHECK(throws());
  counts[b32] -= 2;
  CHECK(throws());
  return 0;
}

// --alt w's GPU hand-off (SbDecision::w_mv): full_search()'s own array given as w_mv gives the same pass, trial for
// trial; a changed MV in it is tried (it is read), or under CELV2_FS_VERIFY=1 (ctest's test_rd_pass_fs_verify) throws.
static int alt_w_takes_w_mv() {
  const Frame420 src = scene_frame(192, 192, 0, 0);
  const Frame420 ref = scene_frame(192, 192, 5, -3);
  const std::vector<const Frame420*> refs = {&ref};
  SbDecision base;
  base.cands.resize(celv2::kSbBlocks);
  for (int b = 0; b < celv2::kSbBlocks; b++) {
    int x, y, w, h;
    celv2::sb_block_geom(b, &x, &y, &w, &h);
    BlockCandidates& c = base.cands[b];
    c.intra_cost = 1 << 20, c.intra = IntraMode::DC;
    c.inter_cost = 1000;
    c.inter.w4 = static_cast<uint8_t>(w / 4), c.inter.h4 = static_cast<uint8_t>(h / 4), c.inter.inter = true;
    c.inter.mv_col = 8, c.inter.mv_row = -8;
    c.ref_cost[0] = 100, c.ref_mv_col[0] = 8, c.ref_mv_row[0] = -8;
  }
  RdPassParams p;
  p.qindex = 120;
  p.intra64 = false;
  p.alt_kinds = "w";
  for (double& s : p.scale) s = 1;
  auto run = [&](const int16_t* w_mv, std::vector<RdTrial>& trials) {
    SbDecision sb = base;
    sb.w_mv = w_mv;
    g_rd_trials = &trials;
    rd_pass_sb(src, refs, 64, 64, p, sb);
    g_rd_trials = nullptr;
    return sb;
  };
  auto same = [](const std::vector<RdTrial>& a, const std::vector<RdTrial>& b) {
    return a.size() == b.size() && std::equal(a.begin(), a.end(), b.begin(), [](const RdTrial& u, const RdTrial& v) {
             return u.x == v.x && u.y == v.y && u.w == v.w && u.h == v.h && u.mode == v.mode && u.d.ref == v.d.ref &&
                    u.d.mv_col == v.d.mv_col && u.d.mv_row == v.d.mv_row && u.d.ref2 == v.d.ref2;
           });
  };
  std::vector<RdTrial> t0, t1, t2;
  const SbDecision a = run(nullptr, t0);
  const celv2::Plane s{src.y.data(), src.stride_y(), src.pw, src.ph};
  const std::vector<celv2::Plane> rp = {{ref.y.data(), ref.stride_y(), ref.pw, ref.ph}};
  std::vector<int16_t> mv;
  full_search(s, rp, 64, 64, base.cands, mv);
  CHECK_EQ(mv.size(), static_cast<size_t>(celv2::kSbBlocks) * BlockCandidates::kRefs * 2);
  const SbDecision b = run(mv.data(), t1);
  CHECK(same(t0, t1));
  CHECK_EQ(a.alts.size(), b.alts.size());
  // a 16x16 block's reference-0 MV moved to one nothing else tries: that trial appears
  const int b16 = celv2::sb_block_index(16, 16, 16, 16);
  int16_t* const m = &mv[(static_cast<size_t>(b16) * BlockCandidates::kRefs) * 2];
  CHECK(m[0] != SbDecision::kNoMv);
  m[0] = 8 * 21 + 2, m[1] = -8 * 17 + 6;
  if (std::getenv("CELV2_FS_VERIFY")) {
    try {
      run(mv.data(), t2);
    } catch (const std::logic_error&) {
      g_rd_trials = nullptr;
      return 0;
    }
    CHECK(!"CELV2_FS_VERIFY: a changed MV did not throw");
  }
  run(mv.data(), t2);
  CHECK(!same(t0, t2));
  CHECK(std::any_of(t2.begin(), t2.end(), [&](const RdTrial& t) {
    return t.x == 64 + 16 && t.y == 64 + 16 && t.w == 16 && t.h == 16 && t.d.mv_col == m[0] && t.d.mv_row == m[1];
  }));
  CHECK(std::none_of(t0.begin(), t0.end(), [&](const RdTrial& t) { return t.d.mv_col == m[0] && t.d.mv_row == m[1]; }));
  return 0;
}

// R1 (trial reuse across the trees): the same superblock gives the same trees (the first, --alt w, q, l at two
// weights), trials and J (--block128's sb.j, i64_j) with the table off, on, and on with every hit checked (no throw);
// inter and key frames, chroma off, W4's and --rd-chroma's; the table is hit. R2: inter frames also run p
// (rd_pass_alt(), priced against a stack grid) from the kept main-tree table: the same tree, and p takes from it.
static int trial_reuse_same_trees() {
  const Frame420 src = scene_frame(192, 192, 0, 0);
  const Frame420 r0 = scene_frame(192, 192, 5, -3), r1 = scene_frame(192, 192, -2, 4, 7);
  SbDecision base;
  base.cands.resize(celv2::kSbBlocks);
  for (int b = 0; b < celv2::kSbBlocks; b++) {
    int x, y, w, h;
    celv2::sb_block_geom(b, &x, &y, &w, &h);
    BlockCandidates& c = base.cands[b];
    c.intra_cost = 5000, c.intra = static_cast<IntraMode>(b % kIntraModes);
    c.inter_cost = 1000;
    c.inter.w4 = static_cast<uint8_t>(w / 4), c.inter.h4 = static_cast<uint8_t>(h / 4), c.inter.inter = true;
    c.inter.mv_col = 8, c.inter.mv_row = -8;
    c.ref_cost[0] = 100, c.ref_mv_col[0] = 40, c.ref_mv_row[0] = -24;
    c.ref_cost[1] = 110, c.ref_mv_col[1] = -16 + b % 5, c.ref_mv_row[1] = 32;
  }
  for (int chroma = 0; chroma < 3; chroma++)
    for (const bool key : {false, true}) {
      RdPassParams p;
      p.qindex = 120;
      p.all_intra_modes = true;
      p.block128 = true;
      p.chroma = chroma > 0, p.uv = chroma == 2;
      p.alt_kinds = "wqlp";
      p.alt_weights = {{0.008, 4}, {0.1, 30}};
      for (double& s : p.scale) s = 1;
      std::vector<const Frame420*> refs;
      if (!key) refs = {&r0, &r1};
      RdAltContext ctx;  // p as the coder runs it (Pipeline::collect()'s alt->p)
      ctx.src = &src, ctx.refs = refs, ctx.p = p, ctx.p.alt_kinds.clear(), ctx.sb_cols = 3;
      static const int16_t stack[2 * 2 * 2] = {-8, 8, 16, -24, 40, 0, -16, 32};  // 2 references x 2 MVs (row, col)
      celv2::mvs::Grid grid;
      grid.x0 = grid.y0 = 8, grid.cols = grid.rows = 8, grid.nref = 2, grid.nmv = 2, grid.cell.assign(64, stack);
      bool kept[3] = {};
      auto run = [&](int mode, std::vector<RdTrial>& trials) {
        SbDecision sb = base;
        if (key)
          for (BlockCandidates& c : sb.cands) c.inter_cost = INT64_MAX;  // a key frame's: intra alone
        g_trial_reuse = mode, g_rd_trials = &trials;
        try {
          rd_pass_sb(src, refs, 64, 64, p, sb);
          kept[mode] = sb.keep != nullptr;
          if (!key) {  // p's tree, or none, as one more alternative for same()
            SbDecision::Alt a;
            if (!rd_pass_alt(ctx, 64, 64, sb, grid, a)) a = SbDecision::Alt{}, a.kind = '-';
            sb.alts.push_back(std::move(a));
          }
          sb.keep.reset();
        } catch (const std::logic_error&) {
          sb.tree.clear();  // CELV2_TRIAL_VERIFY threw: no tree
        }
        g_trial_reuse = -1, g_rd_trials = nullptr;
        return sb;
      };
      auto same = [](const SbDecision& a, const SbDecision& b) {
        auto eq = [](const std::vector<BlockDecision>& u, const std::vector<BlockDecision>& v) {
          return u.size() == v.size() && std::equal(u.begin(), u.end(), v.begin(), [](const BlockDecision& x, const BlockDecision& y) {
                   return x.inter == y.inter && x.intra == y.intra && x.ref == y.ref && x.ref2 == y.ref2 && x.mv_row == y.mv_row &&
                          x.mv_col == y.mv_col && x.mv2_row == y.mv2_row && x.mv2_col == y.mv2_col;
                 });
        };
        if (a.tree.empty() || a.tree != b.tree || !eq(a.blocks, b.blocks) || a.j != b.j || a.i64_j != b.i64_j ||
            a.alts.size() != b.alts.size())
          return false;
        for (size_t i = 0; i < a.alts.size(); i++)
          if (a.alts[i].kind != b.alts[i].kind || a.alts[i].tree != b.alts[i].tree || !eq(a.alts[i].blocks, b.alts[i].blocks)) return false;
        return true;
      };
      std::vector<RdTrial> t0, t1, t2;
      const uint64_t h = rd_trial_hits();
      const SbDecision off = run(0, t0);
      const uint64_t h0 = rd_trial_hits();
      const SbDecision on = run(1, t1);
      const uint64_t h1 = rd_trial_hits();
      const uint64_t k1 = rd_keep_hits();
      const SbDecision checked = run(2, t2);
      const uint64_t k2 = rd_keep_hits();
      if (!same(off, on) || !same(off, checked) || t0.size() != t1.size() || t0.size() != t2.size() || h0 != h || h1 <= h0 ||
          kept[0] || kept[1] == key || kept[2] == key || (!key && k2 <= k1))
        std::fprintf(stderr, "trial_reuse_same_trees: chroma %d key %d\n", chroma, key);
      CHECK(same(off, on));
      CHECK(same(off, checked));
      CHECK_EQ(t0.size(), t1.size());
      CHECK_EQ(t0.size(), t2.size());
      CHECK_EQ(h0, h);  // off takes nothing from the table, on does
      CHECK(h1 > h0);
      CHECK(key || !off.alts.empty());  // the --alt trees differ somewhere, so their trials are not all the first's
      CHECK(!kept[0]);                  // R2: a table for inter frames' p alone, with reuse on ...
      CHECK(kept[1] != key);
      CHECK(kept[2] != key);
      CHECK(key || k2 > k1);  // ... and p takes from it (checked: no throw, same tree)
    }
  return 0;
}

// W1a (exact speedups): p's run (rd_pass_alt()) gives the same tree, blocks and J with its quarters as pool tasks
// (CELV2_P_SPLIT=1), inline in order (2) or as one recursion (0): at --rd-zero 0 and 1 and both tunes' chroma bit
// weights (the thread locals a pool thread must be handed: --rd-zero changes J here, so a task without them differs),
// TCQ on and off, R's table on and off.
static int p_split_same_tree() {
  const Frame420 src = scene_frame(192, 192, 0, 0);
  const Frame420 r0 = scene_frame(192, 192, 4, -3), r1 = scene_frame(192, 192, -2, 4, 7);
  SbDecision base;
  base.cands.resize(celv2::kSbBlocks);
  for (int b = 0; b < celv2::kSbBlocks; b++) {
    int x, y, w, h;
    celv2::sb_block_geom(b, &x, &y, &w, &h);
    BlockCandidates& c = base.cands[b];
    c.intra_cost = 5000, c.intra = static_cast<IntraMode>(b % kIntraModes);
    c.inter_cost = 1000;
    c.inter.w4 = static_cast<uint8_t>(w / 4), c.inter.h4 = static_cast<uint8_t>(h / 4), c.inter.inter = true;
    c.inter.mv_col = 8, c.inter.mv_row = -8;
    c.ref_cost[0] = 100, c.ref_mv_col[0] = 40, c.ref_mv_row[0] = -24;
    c.ref_cost[1] = 110, c.ref_mv_col[1] = -16 + b % 5, c.ref_mv_row[1] = 32;
  }
  const std::vector<const Frame420*> refs = {&r0, &r1};
  static const int16_t stack[2 * 2 * 2] = {-8, 8, 16, -24, 40, 0, -16, 32};
  celv2::mvs::Grid grid;
  grid.x0 = grid.y0 = 8, grid.cols = grid.rows = 8, grid.nref = 2, grid.nmv = 2, grid.cell.assign(64, stack);
  int64_t j_zero[2][2] = {};  // J of split 0 by --rd-zero, TCQ (the first weight, table on)
  for (const bool tcq : {false, true})
    for (const bool rd_zero : {false, true})
      for (const double uvw : {0.14, 0.0125})
        for (int reuse = 0; reuse < 2; reuse++) {
          RdPassParams p;
          p.qindex = 120, p.tcq = tcq;
          p.all_intra_modes = true;
          p.chroma = p.uv = true;
          p.alt_kinds = "p";
          for (double& s : p.scale) s = 8;
          RdAltContext ctx;
          ctx.src = &src, ctx.refs = refs, ctx.p = p, ctx.p.alt_kinds.clear(), ctx.sb_cols = 3;
          g_rd_zero = rd_zero, g_uv_bit_weight = uvw, g_trial_reuse = reuse;
          SbDecision sb = base;
          rd_pass_sb(src, refs, 64, 64, p, sb);
          SbDecision::Alt a[3];
          bool ok[3];
          int64_t j[3] = {-1, -1, -1};
          for (int split = 0; split < 3; split++) {
            g_p_split = split;
            ok[split] = rd_pass_alt(ctx, 64, 64, sb, grid, a[split], &j[split]);
          }
          g_p_split = -1, g_trial_reuse = -1, g_rd_zero = false, g_uv_bit_weight = 0.0125;
          if (uvw == 0.14 && reuse) j_zero[rd_zero][tcq] = j[0];
          for (int split = 1; split < 3; split++) {
            if (ok[split] != ok[0] || j[split] != j[0] || a[split].tree != a[0].tree || a[split].blocks.size() != a[0].blocks.size())
              std::fprintf(stderr, "p_split_same_tree: tcq %d rd_zero %d uvw %g reuse %d split %d: J %lld vs %lld\n", tcq, rd_zero, uvw,
                           reuse, split, static_cast<long long>(j[split]), static_cast<long long>(j[0]));
            CHECK_EQ(ok[split], ok[0]);
            CHECK_EQ(j[split], j[0]);
            CHECK(a[split].tree == a[0].tree);
            CHECK(std::equal(a[split].blocks.begin(), a[split].blocks.end(), a[0].blocks.begin(), a[0].blocks.end(),
                             [](const BlockDecision& x, const BlockDecision& y) {
                               return x.w4 == y.w4 && x.h4 == y.h4 && x.inter == y.inter && x.intra == y.intra && x.ref == y.ref &&
                                      x.ref2 == y.ref2 && x.mv_row == y.mv_row && x.mv_col == y.mv_col && x.mv2_row == y.mv2_row &&
                                      x.mv2_col == y.mv2_col;
                             }));
          }
          CHECK(j[0] > 0);
        }
  CHECK(j_zero[0][1] != j_zero[1][1]);  // --rd-zero changes J under TCQ: the test sees a task that does not carry it
  return 0;
}

// C1 (exact speedups): an intra block's chroma DC and CfL once per block give the same trees (the first, --alt w, q, l,
// --intra64-alt), blocks and J (sb.j, i64_j) as each trial computing them (CELV2_UV_BLOCK=0), and with every hit
// checked (2, no throw); key and inter frames, both tunes' chroma bit weights, R's table on and off; the blocks are hit.
static int uv_block_same_trees() {
  const Frame420 src = scene_frame(192, 192, 0, 0);
  const Frame420 r0 = scene_frame(192, 192, 5, -3), r1 = scene_frame(192, 192, -2, 4, 7);
  SbDecision base;
  base.cands.resize(celv2::kSbBlocks);
  for (int b = 0; b < celv2::kSbBlocks; b++) {
    int x, y, w, h;
    celv2::sb_block_geom(b, &x, &y, &w, &h);
    BlockCandidates& c = base.cands[b];
    c.intra_cost = 5000, c.intra = static_cast<IntraMode>(b % kIntraModes);
    c.inter_cost = 1000;
    c.inter.w4 = static_cast<uint8_t>(w / 4), c.inter.h4 = static_cast<uint8_t>(h / 4), c.inter.inter = true;
    c.inter.mv_col = 8, c.inter.mv_row = -8;
    c.ref_cost[0] = 100, c.ref_mv_col[0] = 40, c.ref_mv_row[0] = -24;
  }
  for (const bool key : {false, true})
    for (const double uvw : {0.14, 0.0125})
      for (int reuse = 0; reuse < 2; reuse++) {
        RdPassParams p;
        p.qindex = 120;
        p.all_intra_modes = true, p.block128 = true, p.intra64 = true, p.intra64_alt = 100;
        p.chroma = p.uv = true;
        p.alt_kinds = "wql";
        p.alt_weights = {{0.008, 4}, {0.1, 30}};
        for (double& s : p.scale) s = 1;
        std::vector<const Frame420*> refs;
        if (!key) refs = {&r0, &r1};
        SbDecision sb[3];
        uint64_t hits[3];
        for (int mode = 0; mode < 3; mode++) {
          sb[mode] = base;
          if (key)
            for (BlockCandidates& c : sb[mode].cands) c.inter_cost = INT64_MAX;
          g_uv_block = mode, g_trial_reuse = reuse, g_uv_bit_weight = uvw;
          const uint64_t h0 = rd_uv_hits();
          try {
            rd_pass_sb(src, refs, 64, 64, p, sb[mode]);
          } catch (const std::logic_error&) {
            sb[mode].tree.clear();  // CELV2_UV_BLOCK=2 threw
          }
          hits[mode] = rd_uv_hits() - h0;
          g_uv_block = -1, g_trial_reuse = -1, g_uv_bit_weight = 0.0125;
        }
        for (int mode = 1; mode < 3; mode++) {
          const SbDecision &a = sb[0], &b = sb[mode];
          bool same = !a.tree.empty() && a.tree == b.tree && a.j == b.j && a.i64_j == b.i64_j && a.blocks.size() == b.blocks.size() &&
                      a.alts.size() == b.alts.size();
          for (size_t i = 0; same && i < a.blocks.size(); i++)
            same = a.blocks[i].inter == b.blocks[i].inter && a.blocks[i].intra == b.blocks[i].intra && a.blocks[i].ref == b.blocks[i].ref &&
                   a.blocks[i].mv_col == b.blocks[i].mv_col && a.blocks[i].mv_row == b.blocks[i].mv_row;
          for (size_t i = 0; same && i < a.alts.size(); i++) same = a.alts[i].kind == b.alts[i].kind && a.alts[i].tree == b.alts[i].tree;
          if (!same || !hits[mode])
            std::fprintf(stderr, "uv_block_same_trees: key %d uvw %g reuse %d mode %d: hits %llu\n", key, uvw, reuse, mode,
                         static_cast<unsigned long long>(hits[mode]));
          CHECK(same);
          CHECK(hits[mode] > 0);
        }
        CHECK_EQ(hits[0], uint64_t{0});
      }
  return 0;
}

int main() {
  int fails = 0;
  fails += RUN(flat_dc_squares_stay_whole);
  fails += RUN(every_intra_mode_finds_h);
  fails += RUN(a_half_splits_again);
  fails += RUN(flat_superblock_one_intra64_block);
  fails += RUN(side_costs_of_8x4);
  fails += RUN(inter_8x4_flags_are_skip_txfm);
  fails += RUN(rd_slots_hook);
  fails += RUN(alt_w_takes_w_mv);
  fails += RUN(trial_reuse_same_trees);
  fails += RUN(p_split_same_tree);
  fails += RUN(uv_block_same_trees);
  if (fails) std::fprintf(stderr, "%d test(s) failed\n", fails);
  return fails ? 1 : 0;
}

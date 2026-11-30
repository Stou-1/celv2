// The Vulkan kernels against their CPU references, on every discrete GPU (none: nothing to check).
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <cstdio>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.h"
#include "core/full_search.h"
#include "core/quant.h"
#include "core/rd_int.h"
#include "core/rd_pass.h"
#include "gpu/cpu_engine.h"
#include "gpu/inter_common.h"
#include "gpu/sb_blocks.h"
#include "gpu/kernels_ref.h"
#include "gpu/sb_out.h"
#include "vk/vk_engine.h"
#include "vk/vk_fs.h"
#include "vk/vk_kernels.h"
#include "vk_shaders/probe_int64.h"
#include "vk_shaders/probe_plain.h"
#include "vk_shaders/probe_scratch.h"
#include "vk_shaders/probe_shuffle.h"
#include "vk_shaders/probe_slm.h"
#include "vk_shaders/rd_pred.h"

namespace {

std::vector<uint8_t> noise(size_t n, uint32_t seed) {
  std::mt19937 rng(seed);
  std::vector<uint8_t> v(n);
  for (uint8_t& x : v) x = static_cast<uint8_t>(rng());
  return v;
}

// A device buffer holding v.
celv2::vk::Buffer put(celv2::vk::Context& ctx, const void* v, size_t n) {
  celv2::vk::Buffer b = ctx.buffer(n);
  ctx.upload(b, v, n);
  return b;
}
template <class T>
std::vector<T> get(celv2::vk::Context& ctx, const celv2::vk::Buffer& b) {
  std::vector<T> v(b.size / sizeof(T));
  ctx.download(v.data(), b, b.size);
  return v;
}

// Runs fn(ctx, kernels) on every discrete GPU.
template <class F>
int each_gpu(F fn) {
  const std::vector<std::string> gpus = celv2::vk::Context::devices();
  if (gpus.empty()) std::puts("no Vulkan GPU: skipped");
  for (int g = 0; g < static_cast<int>(gpus.size()); g++) {
    celv2::vk::Context ctx(g);
    celv2::vk::Kernels k(ctx);
    if (const int r = fn(ctx, k)) return r;
  }
  return 0;
}

}  // namespace

static int downsample_matches_ref() {
  return each_gpu([](celv2::vk::Context& ctx, celv2::vk::Kernels& k) {
    // 1080p padded, a stride wider than the plane, an odd height, and 16K.
    const int sizes[][3] = {{1920, 1088, 1920}, {1918, 1078, 1920}, {64, 33, 80}, {15360, 8640, 15360}};
    for (const auto& s : sizes) {
      const int w = s[0], h = s[1], stride = s[2];
      const std::vector<uint8_t> px = noise(static_cast<size_t>(stride) * h, 7);
      celv2::vk::Buffer src = put(ctx, px.data(), px.size()), dst = ctx.buffer(static_cast<size_t>(w / 2) * (h / 2));
      k.downsample({&src, stride, w, h}, dst);
      const std::vector<uint8_t> got = get<uint8_t>(ctx, dst);
      const celv2::Plane p{px.data(), stride, w, h};
      long bad = 0;
      for (int y = 0; y < h / 2; y++)
        for (int x = 0; x < w / 2; x++) bad += got[static_cast<size_t>(y) * (w / 2) + x] != celv2::downsample_px(p, y, x);
      std::printf("%s downsample %dx%d: %ld mismatches\n", ctx.name().c_str(), w, h, bad);
      CHECK_EQ(bad, 0L);
      ctx.free(src), ctx.free(dst);
    }
    return 0;
  });
}

static int subpel_matches_ref() {
  return each_gpu([](celv2::vk::Context& ctx, celv2::vk::Kernels& k) {
    const int w = 328, h = 200, stride = 336;
    const uint64_t phase = static_cast<uint64_t>(stride) * h;
    const std::vector<uint8_t> px = noise(phase, 11);
    celv2::vk::Buffer src = put(ctx, px.data(), px.size()), dst = ctx.buffer(phase * celv2::kSubpelPhases);
    k.subpel({&src, stride, w, h}, dst, phase);
    const std::vector<uint8_t> got = get<uint8_t>(ctx, dst);
    const celv2::Plane p{px.data(), stride, w, h};
    long bad = 0;
    for (int q = 1; q < celv2::kSubpelPhases; q++)
      for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++)
          bad += got[q * phase + static_cast<uint64_t>(y) * stride + x] != celv2::subpel_px(p, y, x, q / 4, q % 4);
    std::printf("%s subpel %dx%d: %ld mismatches\n", ctx.name().c_str(), w, h, bad);
    CHECK_EQ(bad, 0L);
    ctx.free(src), ctx.free(dst);
    return 0;
  });
}

// One level's search with and without a coarser field, and level 0's quarter-pel refinement.
static int me_matches_ref() {
  return each_gpu([](celv2::vk::Context& ctx, celv2::vk::Kernels& k) {
    const int w = 512, h = 264, stride = 512, cols = w / 8, rows = h / 8, pcols = (cols + 1) / 2, prows = (rows + 1) / 2;
    const uint64_t phase = static_cast<uint64_t>(stride) * h;
    // cur is ref shifted by (3, -2) plus a little noise; ref carries its 16 phases.
    std::vector<uint8_t> ref = noise(phase * celv2::kSubpelPhases, 3), cur(phase);
    std::mt19937 rng(5);
    for (int y = 0; y < h; y++)
      for (int x = 0; x < w; x++) {
        const int sy = std::min(h - 1, std::max(0, y - 2)), sx = std::min(w - 1, x + 3);
        cur[y * stride + x] = static_cast<uint8_t>(std::min(255, ref[sy * stride + sx] + static_cast<int>(rng() % 5)));
      }
    const celv2::Plane ref0{ref.data(), stride, w, h};
    for (int q = 1; q < celv2::kSubpelPhases; q++)
      for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) ref[q * phase + y * stride + x] = static_cast<uint8_t>(celv2::subpel_px(ref0, y, x, q / 4, q % 4));
    std::vector<int> pmx(pcols * prows), pmy(pcols * prows);
    for (size_t i = 0; i < pmx.size(); i++) pmx[i] = static_cast<int>(rng() % 9) - 4, pmy[i] = static_cast<int>(rng() % 9) - 4;
    celv2::vk::Buffer bcur = put(ctx, cur.data(), cur.size()), bref = put(ctx, ref.data(), ref.size());
    celv2::vk::Buffer bpx = put(ctx, pmx.data(), pmx.size() * 4), bpy = put(ctx, pmy.data(), pmy.size() * 4);
    celv2::vk::Buffer bmx = ctx.buffer(static_cast<size_t>(cols) * rows * 4), bmy = ctx.buffer(static_cast<size_t>(cols) * rows * 4);
    for (int mode = 0; mode < 6; mode++) {  // top level, a lower level, level 0 refined; by me_wide, then by me
      _putenv_s("CELV2_VK_ME_WIDE_MAX", mode < 3 ? "" : "0");
      const bool pred = mode % 3 > 0, refine = mode % 3 == 2;
      k.me_level({&bcur, stride, w, h}, {&bref, stride, w, h, refine ? phase : 0}, pred ? &bpx : nullptr,
                 pred ? &bpy : nullptr, pcols, prows, bmx, bmy, cols, rows, refine);
      const std::vector<int> gx = get<int>(ctx, bmx), gy = get<int>(ctx, bmy);
      const celv2::Plane pc{cur.data(), stride, w, h}, pr{ref.data(), stride, w, h, refine ? phase : 0};
      long bad = 0;
      for (int by = 0; by < rows; by++)
        for (int bx = 0; bx < cols; bx++) {
          int mx, my;
          celv2::me_cell(pc, pr, bx, by, pred ? pmx.data() : nullptr, pred ? pmy.data() : nullptr, pcols, prows, &mx, &my,
                        refine);
          if (refine) celv2::me_refine(pc, pr, bx, by, &mx, &my);
          bad += gx[by * cols + bx] != mx || gy[by * cols + bx] != my;
        }
      std::printf("%s me (mode %d) %dx%d cells: %ld mismatches\n", ctx.name().c_str(), mode, cols, rows, bad);
      CHECK_EQ(bad, 0L);
    }
    _putenv_s("CELV2_VK_ME_WIDE_MAX", "");
    for (celv2::vk::Buffer* b : {&bcur, &bref, &bpx, &bpy, &bmx, &bmy}) ctx.free(*b);
    return 0;
  });
}

static int satd_matches_ref() {
  return each_gpu([](celv2::vk::Context& ctx, celv2::vk::Kernels& k) {
    const int n = 300;
    const std::vector<uint8_t> a = noise(static_cast<size_t>(n) * 4096, 21), b = noise(static_cast<size_t>(n) * 4096, 22);
    celv2::vk::Buffer ba = put(ctx, a.data(), a.size()), bb = put(ctx, b.data(), b.size()), out = ctx.buffer(n * 4);
    const int dims[][2] = {{16, 16}, {2, 4}, {16, 1}};
    for (const auto& d : dims) {
      k.satd_batch(ba, bb, n, d[0], d[1], out);
      const std::vector<int> got = get<int>(ctx, out);
      long bad = 0;
      for (int i = 0; i < n; i++) bad += got[i] != satd_ref(a.data() + i * 4096, 64, b.data() + i * 4096, 64, d[0], d[1]);
      std::printf("%s satd %dx%d: %ld mismatches\n", ctx.name().c_str(), d[0] * 4, d[1] * 4, bad);
      CHECK_EQ(bad, 0L);
    }
    ctx.free(ba), ctx.free(bb), ctx.free(out);
    return 0;
  });
}

// Every intra cost (blocks of 32x32 and below, all modes) equals the CPU rule's: a 320x200 source, 5 x 4
// superblocks, the last row partial. The costs of inter blocks and the decisions are checked whole,
// against the CPU engine, in test_gpu_me and test_gpu_intra.
static int intra_costs_match_ref() {
  const int w = 320, h = 200, sb_cols = 5, sb_rows = 4, k = 2;
  std::vector<uint8_t> src(static_cast<size_t>(w) * h);
  for (int y = 0; y < h; y++)
    for (int x = 0; x < w; x++)  // gradients, edges and noise, so the intra modes vary
      src[y * w + x] = static_cast<uint8_t>(((x / 40 + y / 25) % 2 ? x + y : 255 - 2 * y) / 2 + (x * y % 7));
  constexpr int kIntraCosts = celv2::kSbBlocks * celv2::kNumModes;
  const size_t n = static_cast<size_t>(sb_cols) * sb_rows * kIntraCosts;
  const celv2::Plane s{src.data(), w, w, h};
  const int offset[4] = {0, 1, 5, 21};
  return each_gpu([&](celv2::vk::Context& ctx, celv2::vk::Kernels& kv) {
    celv2::vk::Buffer sb = put(ctx, src.data(), src.size()), costs = ctx.buffer(n * 8);
    kv.intra(celv2::vk::DevPlane{&sb, w, w, h}, sb_cols, 0, sb_rows, k, costs);
    const std::vector<int64_t> g = get<int64_t>(ctx, costs);
    ctx.free(sb), ctx.free(costs);
    int bad = 0;
    for (int i = 0; i < sb_cols * sb_rows; i++)
      for (int b = 5; b < celv2::kSbBlocks; b++) {  // the 64x64 level is never costed
        const int sq = b / 5, kind = b % 5;
        int level = 0;
        while (level < 3 && sq >= offset[level + 1]) level++;
        const int idx = sq - offset[level], m = 1 << level, size = 64 >> level, half = size / 2;
        int x = (idx % m) * size, y = (idx / m) * size, bw = size, bh = size;
        if (kind == 1 || kind == 2) bh = half, y += kind == 2 ? half : 0;
        if (kind == 3 || kind == 4) bw = half, x += kind == 4 ? half : 0;
        x += (i % sb_cols) * 64, y += (i / sb_cols) * 64;
        for (int mode = 0; mode < celv2::kNumModes; mode++) {
          const int64_t want = celv2::block_mode_satd(s, x, y, bw, bh, mode) * 256;  // finalize adds the bits
          if (g[static_cast<size_t>(i) * kIntraCosts + b * celv2::kNumModes + mode] != want) bad++;
        }
      }
    CHECK_EQ(bad, 0);
    return 0;
  });
}

// C17 step 2c: rd_tx's prediction and residual (common.slang's rd_*, by the rd_pred kernel) against the RD pass's
// (rd_trial_residual(): predict(), average_into(), block_residual(); intra_pred_block()), every sample, with the
// references in each phase layout (CELV2_VK_PHASES' A, B and 16, uploaded as VulkanEngine does). A 64-size block as
// its 32x32 parts (the block's geometry, the part's offsets), the others whole.
namespace {

struct RdCase {
  RdTrial t;  // the CPU's call (MVs in 1/8 pel)
  int mv[4];  // the GPU's: the engine's quarter-pel fields (col, row, col2, row2)
};
RdCase rd_case(const RdTrial& t) { return {t, {t.d.mv_col / 2, t.d.mv_row / 2, t.d.mv2_col / 2, t.d.mv2_row / 2}}; }
// An inter trial from the engine's quarter-pel fields, its 1/8-pel MVs made as sb_out_to_decision() does (int16 wrap).
RdCase rd_inter(int x, int y, int w, int h, int ref, int qx, int qy, int ref2 = 255, int qx2 = 0, int qy2 = 0) {
  RdCase c{};
  c.t.x = x, c.t.y = y, c.t.w = w, c.t.h = h, c.t.mode = -1;
  BlockDecision& d = c.t.d;
  d.inter = true, d.ref = static_cast<uint8_t>(ref), d.ref2 = static_cast<uint8_t>(ref2);
  d.mv_col = static_cast<int16_t>(qx * 2), d.mv_row = static_cast<int16_t>(qy * 2);
  d.mv2_col = static_cast<int16_t>(qx2 * 2), d.mv2_row = static_cast<int16_t>(qy2 * 2);
  c.mv[0] = qx, c.mv[1] = qy, c.mv[2] = qx2, c.mv[3] = qy2;
  return c;
}

struct RdItem {  // rd_pred.slang's Trial
  int x, y, w, h, ox, oy, tw, th, mode, ref, ref2, mvx, mvy, mv2x, mv2y, at;
};
struct PlanePush {  // common.slang's Plane (std430)
  uint64_t p;
  int stride, w, h;
  uint64_t phase;
};
static_assert(sizeof(PlanePush) == 32);
struct RdPredPush {
  PlanePush src;
  uint64_t refs, trials, out;
  int n, gx;
};
static_assert(sizeof(RdPredPush) == 64);

// The cases' residuals on the GPU against the CPU's in each phase layout: the mismatches.
long rd_pred_check(celv2::vk::Context& ctx, celv2::vk::Kernels& k, const celv2::vk::Kernel& kern, const Frame420& src,
                   const std::vector<const Frame420*>& refs, const std::vector<RdCase>& cases, const char* what) {
  constexpr int kChunk = 1 << 24;  // samples a dispatch
  const size_t n = src.y.size();
  celv2::vk::Buffer bs = put(ctx, src.y.data(), n);
  const PlanePush ps{bs.addr, src.stride_y(), src.pw, src.ph, 0};
  long bad = 0;
  for (const char layout : {'A', 'B', '1'}) {
    std::vector<celv2::vk::Buffer> rb(refs.size());
    std::vector<PlanePush> rp(std::max<size_t>(refs.size(), 1), PlanePush{});
    for (size_t r = 0; r < refs.size(); r++) {  // as VulkanEngine's upload()
      const Frame420& f = *refs[r];
      rb[r] = ctx.buffer(n * (layout == 'A' ? 1 : layout == 'B' ? 4 : celv2::kSubpelPhases));
      ctx.upload(rb[r], f.y.data(), n);
      uint64_t phase = 1ull << 63;  // kPhasesOnDemand
      if (layout != 'A') {
        k.subpel({&rb[r], f.stride_y(), f.pw, f.ph}, rb[r], n, layout == 'B');
        phase = layout == 'B' ? n | 1ull << 62 : n;  // kPhasesHalf
      }
      rp[r] = {rb[r].addr, f.stride_y(), f.pw, f.ph, phase};
    }
    celv2::vk::Buffer brefs = put(ctx, rp.data(), rp.size() * sizeof(PlanePush));
    long lbad = 0, samples = 0;
    std::vector<int16_t> want(64 * 64);
    for (size_t c0 = 0; c0 < cases.size();) {
      std::vector<RdItem> items;
      std::vector<size_t> owner;
      int at = 0;
      for (; c0 < cases.size() && at < kChunk; c0++) {
        const RdTrial& t = cases[c0].t;
        const int* m = cases[c0].mv;
        const bool parts = t.w == 64 || t.h == 64;
        const int tw = parts ? 32 : t.w, th = parts ? 32 : t.h;
        for (int oy = 0; oy < t.h; oy += th)
          for (int ox = 0; ox < t.w; ox += tw) {
            items.push_back({t.x, t.y, t.w, t.h, ox, oy, tw, th, t.mode, t.d.ref, t.d.ref2, m[0], m[1], m[2], m[3], at});
            owner.push_back(c0);
            at += tw * th;
          }
      }
      const int ni = static_cast<int>(items.size()), gx = std::min(ni, 65535);
      celv2::vk::Buffer bt = put(ctx, items.data(), items.size() * sizeof(RdItem));
      celv2::vk::Buffer bo = ctx.buffer(static_cast<size_t>(at) * sizeof(int16_t));
      const RdPredPush p{ps, brefs.addr, bt.addr, bo.addr, ni, gx};
      ctx.dispatch(kern, &p, static_cast<uint32_t>(gx), static_cast<uint32_t>((ni + gx - 1) / gx));
      const std::vector<int16_t> got = get<int16_t>(ctx, bo);
      ctx.free(bt), ctx.free(bo);
      size_t last = SIZE_MAX;
      for (size_t i = 0; i < items.size(); i++) {
        const RdItem& it = items[i];
        const RdTrial& t = cases[owner[i]].t;
        if (owner[i] != last) rd_trial_residual(src, refs, t, want.data()), last = owner[i];
        for (int y = 0; y < it.th; y++)
          for (int x = 0; x < it.tw; x++) {
            const int g = got[it.at + y * it.tw + x], e = want[(it.oy + y) * t.w + it.ox + x];
            if (g != e && lbad++ < 5)
              std::printf("  %dx%d at (%d, %d) mode %d refs %d %d mv %d %d %d %d (engine fields), sample (%d, %d): %d, "
                          "CPU %d\n", t.w, t.h, t.x, t.y, t.mode, it.ref, it.ref2, it.mvx, it.mvy, it.mv2x, it.mv2y,
                          it.oy + y, it.ox + x, g, e);
          }
        samples += it.tw * it.th;
      }
    }
    std::printf("%s rd_pred %s, layout %c: %zu trials, %ld samples, %ld mismatches\n", ctx.name().c_str(), what, layout,
                cases.size(), samples, lbad);
    bad += lbad;
    ctx.free(brefs);
    for (celv2::vk::Buffer& b : rb) ctx.free(b);
  }
  ctx.free(bs);
  return bad;
}

// Synthetic trials on a 1080p frame (its last superblock row partial: rows 1080-1087 are past the padded plane) with
// three references.
std::vector<RdCase> rd_synthetic_cases() {
  constexpr int kW = 1920, kRows = 1088;  // the superblock grid's rows
  std::vector<RdCase> v;
  // Every block of the superblocks at the corners, the edges' middles and the middle, in each of the 13 modes.
  const int sbs[][2] = {{0, 0}, {14, 0}, {29, 0}, {0, 8}, {14, 8}, {29, 8}, {0, 16}, {14, 16}, {29, 16}};
  for (const auto& s : sbs)
    for (int b = 0; b < celv2::kSbBlocks; b++) {
      int x, y, w, h;
      celv2::sb_block_geom(b, &x, &y, &w, &h);
      for (int m = 0; m < kIntraModes; m++) {
        RdCase c{};
        c.t.x = s[0] * 64 + x, c.t.y = s[1] * 64 + y, c.t.w = w, c.t.h = h, c.t.mode = m;
        v.push_back(c);
      }
    }
  // Every size at the frame's corners (the bottom ones in the partial row) and inside, moved by whole pels inside,
  // across each edge and far outside, each in its 16 phases, the references in turn; then compound pairs.
  const int sizes[][2] = {{64, 64}, {64, 32}, {32, 64}, {32, 32}, {32, 16}, {16, 32},
                          {16, 16}, {16, 8},  {8, 16},  {8, 8},   {8, 4},   {4, 8}};
  const int pels[] = {0, -3, 3, -70, 70, -3000, 3000};
  int r = 0;
  for (const auto& sz : sizes) {
    const int w = sz[0], h = sz[1];
    const int origins[][2] = {{0, 0}, {kW - w, 0}, {0, kRows - h}, {kW - w, kRows - h}, {960, 512}};
    for (const auto& o : origins) {
      for (const int dy : pels)
        for (const int dx : pels)
          for (int f = 0; f < 16; f++) v.push_back(rd_inter(o[0], o[1], w, h, r++ % 3, 4 * dx + (f & 3), 4 * dy + (f >> 2)));
      for (int f = 0; f < 16; f++) {  // 8x4 / 4x8 predict from the first alone
        v.push_back(rd_inter(o[0], o[1], w, h, 0, 12 + (f & 3), -12 + (f >> 2), 2, -280 + 3 - (f & 3), 280 + (f >> 2)));
        v.push_back(rd_inter(o[0], o[1], w, h, 1, -12000 + (f >> 2), 28 + (f & 3), 0, 12 + (f & 3), -12000 + 3 - (f >> 2)));
      }
    }
  }
  // Engine fields past int16 in 1/8 pel: the CPU's wrap.
  for (const int c : {16383, 16384, 16385, -16384, -16385, 20001, -20001, 32767, -32768}) {
    v.push_back(rd_inter(960, 512, 16, 16, 0, c, 5));
    v.push_back(rd_inter(960, 512, 16, 16, 1, 6, c));
    v.push_back(rd_inter(64, 64, 8, 8, 0, 3, -1, 1, c, -c));
  }
  return v;
}

}  // namespace

// Synthetic trials on noise; with CELV2_TEST_Y4M also those the CPU pass scores on that clip (the CPU engine's
// candidates): frame 0 as a key frame, frame 3 as an inter frame with frames 2, 1, 0 as its references.
static int rd_pred_matches_cpu() {
  Frame420 sf[4];
  for (int i = 0; i < 4; i++) sf[i] = make_frame(1920, 1080), sf[i].y = noise(sf[i].y.size(), 31 + i);
  const std::vector<RdCase> synth = rd_synthetic_cases();
  Frame420 cf[4];
  std::vector<RdCase> key, inter;
  const char* clip = std::getenv("CELV2_TEST_Y4M");
  if (clip && *clip) {
    Y4mReader rd(clip);
    for (Frame420& f : cf) CHECK(rd.read(f));
    CpuEngine eng(cf[0].width, cf[0].height, 64, 8);
    RdPassParams p;
    p.qindex = 130;  // fwd_dct()'s scales stay 0: the costs choose, they do not make the trials
    auto record = [&](const Frame420& src, const std::vector<const Frame420*>& refs, std::vector<RdCase>& out) {
      DecisionMap dm = eng.decide_inter(src, refs, p.qindex);
      std::vector<RdTrial> trials;
      g_rd_trials = &trials;
      for (size_t i = 0; i < dm.sbs.size(); i++)
        rd_pass_sb(src, refs, static_cast<int>(i % dm.sb_cols) * 64, static_cast<int>(i / dm.sb_cols) * 64, p, dm.sbs[i]);
      g_rd_trials = nullptr;
      for (const RdTrial& t : trials) out.push_back(rd_case(t));
    };
    record(cf[0], {}, key);
    record(cf[3], {&cf[2], &cf[1], &cf[0]}, inter);
  } else {
    std::puts("CELV2_TEST_Y4M not set: the recorded trials skipped");
  }
  return each_gpu([&](celv2::vk::Context& ctx, celv2::vk::Kernels& k) {
    celv2::vk::Kernel kern = ctx.kernel(kSpv_rd_pred, sizeof(RdPredPush));
    kern.name = "rd_pred";
    long bad = rd_pred_check(ctx, k, kern, sf[0], {&sf[1], &sf[2], &sf[3]}, synth, "synthetic");
    if (!key.empty()) bad += rd_pred_check(ctx, k, kern, cf[0], {}, key, "recorded key frame");
    if (!inter.empty()) bad += rd_pred_check(ctx, k, kern, cf[3], {&cf[2], &cf[1], &cf[0]}, inter, "recorded inter frame");
    CHECK_EQ(bad, 0L);
    return 0;
  });
}

// C17 step 2d, G1: the engine's GPU scoring of the RD pass (rd.slang) against the pass's own, on every GPU: a key frame
// and an inter frame with three references (200 x 136: partial superblocks right and below), --rd-zero on and off,
// --rd-intra on and off, --rd-chroma on and off, a qindex a superblock; groups of one row and of the whole frame (step
// 2d-2: 1536 4x8 blocks, past a line of 1024 items). Each superblock's pass runs on the GPU's records with its trials
// (CELV2_RD_VERIFY's check: every trial's fields against block()'s own call and every record against the CPU's,
// field by field; a difference throws) and gives the CPU's decisions. That check catches a change of block()'s trial
// order against rd_list's only in branches that run, so each must: blocks of every mode (at 64 with no engine
// candidate, and --rd-intra's), the pool's inter trials and the pairs; with chroma, inter chroma, intra chroma with and
// without CfL.
static int rd_scoring_matches_cpu() {
  const int w = 200, h = 136;
  Frame420 f[4];
  for (int k = 0; k < 4; k++) {
    f[k] = make_frame(w, h);
    const std::vector<uint8_t> n = noise(f[k].y.size(), 77 + k);
    for (int y = 0; y < f[k].ph; y++)
      for (int x = 0; x < f[k].pw; x++) {
        const double v = 128 + 70 * std::sin((x + 3 * k) / 7.0) * std::cos((y + 2 * k) / 11.0) + (n[y * f[k].stride_y() + x] % 25) - 12;
        f[k].y[y * f[k].stride_y() + x] = static_cast<uint8_t>(std::clamp(v, 0.0, 255.0));
      }
    // Chroma partly following luma (CfL's alphas of either sign, and 0 where flat), partly its own waves and noise.
    for (int y = 0; y < f[k].ph / 2; y++)
      for (int x = 0; x < f[k].pw / 2; x++) {
        const int l = f[k].y[2 * y * f[k].stride_y() + 2 * x], e = n[y * f[k].stride_y() + x] % 9 - 4;
        const double u = x < 40 ? 128 : 30 + 0.6 * l + 20 * std::sin((y + k) / 5.0) + e;
        const double v = 220 - 0.5 * l + 15 * std::cos((x + 2 * k) / 6.0) + (x > 70 ? 3 * e : 0);
        f[k].u[y * f[k].stride_uv() + x] = static_cast<uint8_t>(std::clamp(u, 0.0, 255.0));
        f[k].v[y * f[k].stride_uv() + x] = static_cast<uint8_t>(std::clamp(v, 0.0, 255.0));
      }
  }
  const std::vector<std::string> gpus = celv2::vk::Context::devices();
  if (gpus.empty()) std::puts("no Vulkan GPU: skipped");
  for (int g = 0; g < static_cast<int>(gpus.size()); g++)
  for (const char* group : {"1", ""}) {
    _putenv_s("CELV2_RD_GROUP", group);
    VulkanEngine eng(w, h, 64, g);
    long checked = 0, slots = 0, cpu = 0;
    long all64 = 0, all_modes = 0, pool = 0, pairs = 0;  // blocks of every mode (64: none from the engine), inter trials
    long uv_inter = 0, uv_intra = 0, uv_cfl = 0;  // GPU records with chroma: inter, intra, intra with CfL
    for (int c = 0; c < 8; c++) {
      const bool rd_zero = c & 1, rd_intra = c & 2, uv = c & 4;
      g_rd_zero = rd_zero;
      for (int inter = 0; inter < 2; inter++) {
        const std::vector<const Frame420*> refs = inter ? std::vector<const Frame420*>{&f[2], &f[1], &f[0]} : std::vector<const Frame420*>{};
        const Frame420& src = inter ? f[3] : f[0];
        RdScoring rd;
        rd.share = 8, rd.rd_zero = rd_zero, rd.rd_intra = rd_intra, rd.verify = true, rd.uv = uv;
        for (int t = 0; t < 13; t++) rd.scale[t] = 0.5 + 0.21 * t;
        for (int i = 0; i < 12; i++) rd.sb_qindex.push_back(static_cast<uint8_t>(60 + 13 * i + 40 * (c & 3)));
        eng.set_rd(&rd);
        DecisionMap dm;
        RowGate gate;
        eng.launch(src, refs, 130, dm);
        eng.set_rd(nullptr);
        eng.collect(dm, gate);
        for (size_t i = 0; i < dm.sbs.size(); i++) {
          RdPassParams p;
          p.qindex = rd.sb_qindex[i], p.tcq = true, p.bit_weight = 0.03, p.all_intra_modes = rd_intra;
          p.uv = uv, p.chroma = uv;
          std::copy(rd.scale, rd.scale + 13, p.scale);
          SbDecision gpu = dm.sbs[i], own = dm.sbs[i];
          CHECK(gpu.rd_counts && gpu.rd_trials && (gpu.rd_uv != nullptr) == uv);
          own.rd_counts = nullptr, own.rd_trials = nullptr;
          const int x = static_cast<int>(i % dm.sb_cols) * 64, y = static_cast<int>(i / dm.sb_cols) * 64;
          try {
            rd_pass_sb(src, refs, x, y, p, gpu);
          } catch (const std::logic_error& e) {
            std::printf("%s: %s\n", gpus[g].c_str(), e.what());
            return 1;
          }
          rd_pass_sb(src, refs, x, y, p, own);
          CHECK(gpu.tree == own.tree);
          CHECK_EQ(gpu.blocks.size(), own.blocks.size());
          for (size_t b = 0; b < gpu.blocks.size(); b++)
            CHECK(std::memcmp(&gpu.blocks[b], &own.blocks[b], sizeof(BlockDecision)) == 0);
          // The trials the GPU left to the CPU (Pass::gpu_rec()'s rule), and its chroma records.
          for (int b = 0; b < celv2::kSbBlocks; b++) {
            int bx, by, bw, bh;
            celv2::sb_block_geom(b, &bx, &by, &bw, &bh);
            for (int k = 0; k < gpu.rd_counts[b]; k++) {
              slots++;
              const int at = gpu.rd_first[b] + k;
              const bool intra = gpu.rd_trials[4 * (static_cast<size_t>(b) * gpu.rd_stride + k)] >= 0;
              bool ok = at < gpu.rd_cap && !gpu.rd_recs[at].flag && (b >= 5 || !gpu.rd_parts[b * gpu.rd_stride + k].flag);
              if (ok && uv && std::min(bw, bh) >= 8) {
                if (intra) ok = !gpu.rd_uv[b].flag, uv_intra += ok, uv_cfl += ok && (gpu.rd_uv[b].alpha[0] || gpu.rd_uv[b].alpha[1]);
                else uv_inter++;
              }
              cpu += !ok;
            }
          }
          // The trial-order check covers only the kinds of trial that occur: each of rd_list's branches must.
          for (int b = 0; b < celv2::kSbBlocks; b++) {
            const BlockCandidates& cb = gpu.cands[b];
            auto mv = [&](int r, int32_t v) {
              return v == static_cast<int32_t>(static_cast<uint16_t>(cb.ref_mv_col[r]) | static_cast<uint32_t>(cb.ref_mv_row[r]) << 16);
            };
            int fr = -1;  // block()'s `first`: the cheapest reference, each pair's first
            for (int r = 0; r < BlockCandidates::kRefs; r++)
              if (cb.ref_cost[r] != UINT32_MAX && (fr < 0 || cb.ref_cost[r] < cb.ref_cost[fr])) fr = r;
            int intra = 0, inter = 0;
            for (int k = 0; k < std::min<int>(gpu.rd_counts[b], gpu.rd_stride); k++) {
              const int32_t* const t = gpu.rd_trials + 4 * (static_cast<size_t>(b) * gpu.rd_stride + k);
              if (t[0] >= 0) {
                intra++;
              } else if (inter++ > 0) {  // past the block's own candidate: the pool's, or a pair
                const int r = t[1] & 255, r2 = t[1] >> 8 & 255;
                const bool pair = r2 != BlockDecision::kSingleRef && r == fr && r2 < BlockCandidates::kRefs &&
                                  cb.ref_cost[r2] != UINT32_MAX && mv(r, t[2]) && mv(r2, t[3]);
                (pair ? pairs : pool)++;
              }
            }
            if (intra == kIntraModes) (cb.intra_cost == INT64_MAX ? all64 : all_modes)++;
          }
          checked++;
        }
      }
    }
    g_rd_zero = false;
    _putenv_s("CELV2_RD_GROUP", "");
    std::printf("%s, groups of %s: %ld superblocks, %ld trials (%ld computed on the CPU) equal to the pass's own\n",
                gpus[g].c_str(), *group ? "a row" : "the frame", checked, slots, cpu);
    std::printf("  in block()'s order: %ld blocks of every mode at 64, %ld with --rd-intra; %ld pool trials, %ld pairs\n",
                all64, all_modes, pool, pairs);
    std::printf("  chroma on the GPU: %ld inter trials, %ld intra (%ld with CfL)\n", uv_inter, uv_intra, uv_cfl);
    CHECK(slots > 10000 && cpu * 100 < slots);
    CHECK(all64 > 0 && all_modes > 0 && pool > 0 && pairs > 0);
    CHECK(uv_inter > 1000 && uv_intra > 1000 && uv_cfl > 100 && uv_cfl < uv_intra);
  }
  return 0;
}

// G2 (docs/superpowers/specs/2026-11-23-rd-on-gpu-design.md, section 5): the alt kinds' new trials on the GPU (q, w, i:
// rd.slang's x_list, x_sum) against the pass's own, on every GPU: an inter frame with three references (200 x 136:
// partial superblocks right and below), --rd-intra and --rd-chroma on, kind w's search on the GPU, a fixed and a
// yielding share. Each superblock's pass with --alt wq and --intra64-alt runs with the GPU's records in its table
// (CELV2_RD_VERIFY: each record against make(true); a difference throws) and gives the trees of the pass without them.
// With the fixed share the records are there: each kind's, few flagged.
static int rd_alt_matches_cpu() {
  const int w = 200, h = 136;
  Frame420 f[4];
  for (int k = 0; k < 4; k++) {
    f[k] = make_frame(w, h);
    const std::vector<uint8_t> n = noise(f[k].y.size(), 91 + k);
    for (int y = 0; y < f[k].ph; y++)
      for (int x = 0; x < f[k].pw; x++) {
        const double v = 128 + 70 * std::sin((x + 3 * k) / 7.0) * std::cos((y + 2 * k) / 11.0) + (n[y * f[k].stride_y() + x] % 25) - 12;
        f[k].y[y * f[k].stride_y() + x] = static_cast<uint8_t>(std::clamp(v, 0.0, 255.0));
      }
    for (int y = 0; y < f[k].ph / 2; y++)
      for (int x = 0; x < f[k].pw / 2; x++) {
        const int l = f[k].y[2 * y * f[k].stride_y() + 2 * x], e = n[y * f[k].stride_y() + x] % 9 - 4;
        f[k].u[y * f[k].stride_uv() + x] = static_cast<uint8_t>(std::clamp(x < 40 ? 128.0 : 30 + 0.6 * l + 20 * std::sin((y + k) / 5.0) + e, 0.0, 255.0));
        f[k].v[y * f[k].stride_uv() + x] = static_cast<uint8_t>(std::clamp(220 - 0.5 * l + 15 * std::cos((x + 2 * k) / 6.0), 0.0, 255.0));
      }
  }
  const std::vector<const Frame420*> refs{&f[2], &f[1], &f[0]};
  const std::vector<std::string> gpus = celv2::vk::Context::devices();
  if (gpus.empty()) std::puts("no Vulkan GPU: skipped");
  _putenv_s("CELV2_RD_VERIFY", "1");
  for (int g = 0; g < static_cast<int>(gpus.size()); g++) {
    VulkanEngine eng(w, h, 64, g);
    for (int yield = 0; yield < 2; yield++) {
      RdScoring rd;
      rd.share = 8, rd.rd_intra = true, rd.uv = true, rd.alt = "qwi", rd.yield = yield != 0;
      for (int t = 0; t < 13; t++) rd.scale[t] = 0.5 + 0.21 * t;
      for (int i = 0; i < 12; i++) rd.sb_qindex.push_back(static_cast<uint8_t>(70 + 11 * i));
      eng.set_rd(&rd), eng.set_fs(true);
      DecisionMap dm;
      RowGate gate;
      eng.launch(f[3], refs, 130, dm);
      eng.set_rd(nullptr), eng.set_fs(false);
      eng.collect(dm, gate);
      long recs[3] = {}, flagged = 0, alts = 0;
      for (size_t i = 0; i < dm.sbs.size(); i++) {
        RdPassParams p;
        p.qindex = rd.sb_qindex[i], p.tcq = true, p.bit_weight = 0.03, p.all_intra_modes = true, p.uv = p.chroma = true;
        p.alt_kinds = "wq", p.intra64_alt = 2;
        std::copy(rd.scale, rd.scale + 13, p.scale);
        SbDecision gpu = dm.sbs[i], own = dm.sbs[i];
        CHECK(gpu.rd_x != nullptr && gpu.w_mv != nullptr);
        for (int k = 0; k < 3 && !yield; k++) {  // a fixed share's take() only reads
          RdXSet x;
          if (!gpu.rd_x->take("qwi"[k], static_cast<int>(i), x)) continue;
          recs[k] += x.n;
          for (int j = 0; j < x.n; j++) flagged += x.recs[j].flag != 0;
        }
        own.rd_counts = nullptr, own.rd_x = nullptr;
        const int x = static_cast<int>(i % dm.sb_cols) * 64, y = static_cast<int>(i / dm.sb_cols) * 64;
        try {
          rd_pass_sb(f[3], refs, x, y, p, gpu);
        } catch (const std::logic_error& e) {
          std::printf("%s: %s\n", gpus[g].c_str(), e.what());
          return 1;
        }
        rd_pass_sb(f[3], refs, x, y, p, own);
        CHECK(gpu.tree == own.tree);
        CHECK_EQ(gpu.blocks.size(), own.blocks.size());
        for (size_t b = 0; b < gpu.blocks.size(); b++) CHECK(std::memcmp(&gpu.blocks[b], &own.blocks[b], sizeof(BlockDecision)) == 0);
        CHECK_EQ(gpu.alts.size(), own.alts.size());
        for (size_t a = 0; a < gpu.alts.size(); a++) {
          CHECK(gpu.alts[a].kind == own.alts[a].kind && gpu.alts[a].tree == own.alts[a].tree);
          CHECK_EQ(gpu.alts[a].blocks.size(), own.alts[a].blocks.size());
          for (size_t b = 0; b < gpu.alts[a].blocks.size(); b++)
            CHECK(std::memcmp(&gpu.alts[a].blocks[b], &own.alts[a].blocks[b], sizeof(BlockDecision)) == 0);
        }
        alts += static_cast<long>(gpu.alts.size());
      }
      std::printf("%s, %s share: %zu superblocks equal to the pass's own (%ld alternatives); records q %ld, w %ld, i %ld (%ld flagged)\n",
                  gpus[g].c_str(), yield ? "a yielding" : "a fixed", dm.sbs.size(), alts, recs[0], recs[1], recs[2], flagged);
      if (!yield) CHECK(recs[0] > 1000 && recs[1] > 10 && recs[2] >= 6 * 65 && flagged * 20 < recs[0] + recs[1] + recs[2]);
    }
  }
  _putenv_s("CELV2_RD_VERIFY", "");
  return 0;
}

// The host slots' grant: half of the RAM free before any grant, within --memory-limit's part; a refusal asks again
// 100 launches after, so a rise of the free RAM is taken then (CELV2_TEST_FREE_RAM_MB on a one-superblock engine).
static int rd_grant_rule() {
  CHECK(rd_grant_fits(0, 50, 100, UINT64_MAX));
  CHECK(!rd_grant_fits(0, 51, 100, UINT64_MAX));
  CHECK(rd_grant_fits(30, 20, 70, UINT64_MAX));  // 30 granted (committed: free 100 -> 70), 20 more: 50 of 100
  CHECK(!rd_grant_fits(30, 21, 70, UINT64_MAX));
  CHECK(!rd_grant_fits(0, 40, 100, 39));
  CHECK(rd_grant_fits(10, 29, 100, 39));
  CHECK(rd_grant_ask(-1, 1));
  CHECK(!rd_grant_ask(5, 104));
  CHECK(rd_grant_ask(5, 105));
  if (celv2::vk::Context::devices().empty()) return std::puts("no Vulkan GPU: the engine's part skipped"), 0;
  Frame420 f = make_frame(64, 64);
  f.y = noise(f.y.size(), 5);
  VulkanEngine eng(64, 64, 64, 0);
  RdScoring rd;
  rd.share = 8, rd.sb_qindex = {120};
  for (int t = 0; t < 13; t++) rd.scale[t] = 1;
  auto granted = [&] {
    DecisionMap dm;
    RowGate gate;
    eng.set_rd(&rd);
    eng.launch(f, {}, 120, dm);
    eng.set_rd(nullptr);
    eng.collect(dm, gate);
    return dm.sbs[0].rd_counts != nullptr;
  };
  _putenv_s("CELV2_TEST_FREE_RAM_MB", "0");
  CHECK(!granted());  // launch 1: refused
  _putenv_s("CELV2_TEST_FREE_RAM_MB", "64");
  for (int i = 2; i <= 100; i++) CHECK(!granted());
  CHECK(granted());  // launch 101: asked again
  _putenv_s("CELV2_TEST_FREE_RAM_MB", "");
  return 0;
}

// V1 of the Vulkan wait spec: a family with compute and no graphics, else the first with compute;
// a forced family is taken when it has compute.
static int compute_family_rule() {
  using celv2::vk::Context;
  const VkQueueFlags g = VK_QUEUE_GRAPHICS_BIT, c = VK_QUEUE_COMPUTE_BIT, t = VK_QUEUE_TRANSFER_BIT;
  CHECK_EQ(Context::compute_family({g | c | t, t, c | t}, -1), 2u);  // the RTX 5090's order
  CHECK_EQ(Context::compute_family({g | c | t, c}, -1), 1u);         // the B50's: no transfer bit
  CHECK_EQ(Context::compute_family({t, g | c}, -1), 1u);             // no compute-only family
  CHECK_EQ(Context::compute_family({g | c | t, c | t}, 0), 0u);      // forced
  CHECK_EQ(Context::compute_family({g | c | t, t}, 1), 2u);          // forced without compute: none
  CHECK_EQ(Context::compute_family({t}, -1), 1u);                    // none
  return 0;
}

static int context_takes_a_compute_queue() {
  return each_gpu([](celv2::vk::Context& ctx, celv2::vk::Kernels&) {
    std::printf("%s: queue family flags 0x%x\n", ctx.name().c_str(), static_cast<unsigned>(ctx.queue_flags()));
    CHECK(ctx.queue_flags() & VK_QUEUE_COMPUTE_BIT);
    CHECK(!(ctx.queue_flags() & VK_QUEUE_GRAPHICS_BIT));  // both GPUs have a compute-only family
    return 0;
  });
}

// V2: the Contexts on one GPU share its VkDevice and its first queue (their own queues with
// CELV2_VK_QUEUES=many, checked on device creation only: the B50 fails running on them).
static int contexts_share_a_device() {
  for (int g = 0; g < static_cast<int>(celv2::vk::Context::devices().size()); g++) {
    VkDevice first = VK_NULL_HANDLE;
    {
      celv2::vk::Context a(g), b(g), c(g);
      CHECK(a.device() == b.device() && b.device() == c.device());
      CHECK(a.queue() == b.queue() && b.queue() == c.queue());
      first = a.device();
    }
    _putenv_s("CELV2_VK_QUEUES", "many");
    {
      celv2::vk::Context a(g), b(g);
      CHECK(a.device() == b.device());
      CHECK(a.queue() != b.queue());  // 4 and 8 queues
    }
    _putenv_s("CELV2_VK_QUEUES", "");
    celv2::vk::Context again(g);  // every Context closed: the device stays open (vk_context.cpp's g_devices)
    CHECK(again.device() == first);
    celv2::vk::Kernels k(again);
    const std::vector<uint8_t> px = noise(64 * 32, 3);
    celv2::vk::Buffer src = put(again, px.data(), px.size()), dst = again.buffer(32 * 16);
    k.downsample({&src, 64, 64, 32}, dst);
    const std::vector<uint8_t> got = get<uint8_t>(again, dst);
    const celv2::Plane p{px.data(), 64, 64, 32};
    for (int y = 0; y < 16; y++)
      for (int x = 0; x < 32; x++) CHECK_EQ(got[y * 32 + x], celv2::downsample_px(p, y, x));
    again.free(src), again.free(dst);
  }
  return 0;
}

// Three Contexts on three threads, in batches (on the one queue they share), give what the reference gives.
static int three_threads_match_one() {
  const int w = 1920, h = 1088;
  const std::vector<uint8_t> px = noise(static_cast<size_t>(w) * h, 5);
  const celv2::Plane p{px.data(), w, w, h};
  std::vector<uint8_t> want(static_cast<size_t>(w / 2) * (h / 2));
  for (int y = 0; y < h / 2; y++)
    for (int x = 0; x < w / 2; x++) want[static_cast<size_t>(y) * (w / 2) + x] = celv2::downsample_px(p, y, x);
  {
    for (int g = 0; g < static_cast<int>(celv2::vk::Context::devices().size()); g++) {
      std::atomic<int> bad{0};
      std::vector<std::thread> ts;
      for (int t = 0; t < 3; t++)
        ts.emplace_back([&] {
          celv2::vk::Context ctx(g);
          celv2::vk::Kernels k(ctx);
          celv2::vk::Buffer src = put(ctx, px.data(), px.size()), dst = ctx.buffer(want.size());
          for (int i = 0; i < 20; i++) {
            ctx.begin_batch();
            k.downsample({&src, w, w, h}, dst);
            ctx.wait(ctx.submit());
            if (get<uint8_t>(ctx, dst) != want) bad++;
          }
          ctx.free(src), ctx.free(dst);
        });
      for (std::thread& t : ts) t.join();
      std::printf("GPU %d: %d bad of 60\n", g, bad.load());
      CHECK_EQ(bad.load(), 0);
    }
  }
  return 0;
}

// One kernel (CELV2_TEST_KERNEL: me, intra, satd or downsample; default intra) on 3 threads, each with
// its own Context, 1080p, 20 rounds each matching the first: which kernel lost the B50 with Contexts on
// separate queues (CELV2_VK_QUEUES=many, 2026-11-08). A lost device counts, not a crash. CELV2_TEST_GPU=n:
// that GPU only; CELV2_TEST_THREADS: other counts.
static int kernels_on_queues() {
  auto env = [](const char* n, int d) {
    const char* v = std::getenv(n);
    return v && *v ? std::atoi(v) : d;
  };
  const char* kv = std::getenv("CELV2_TEST_KERNEL");
  const std::string kernel = kv && *kv ? kv : "intra";
  const int only = env("CELV2_TEST_GPU", -1), threads = env("CELV2_TEST_THREADS", 3);
  const int w = 1920, h = 1088, sb_cols = w / 64, sb_rows = env("CELV2_TEST_ROWS", h / 64), cols = w / 8, rows = h / 8, n_satd = 500;  // 4 KB tiles within a plane
  const std::vector<uint8_t> a = noise(static_cast<size_t>(w) * h, 7), b = noise(static_cast<size_t>(w) * h, 8);
  constexpr int kIntraCosts = celv2::kSbBlocks * celv2::kNumModes;
  for (int g = 0; g < static_cast<int>(celv2::vk::Context::devices().size()); g++) {
    if (only >= 0 && g != only) continue;
    std::atomic<int> bad{0}, errors{0};
    std::atomic<long long> gpu_us{0};
    std::vector<std::thread> ts;
    for (int t = 0; t < threads; t++)
      ts.emplace_back([&, t] {
        try {
          celv2::vk::Context ctx(g);
          celv2::vk::Kernels k(ctx);
          celv2::vk::Buffer ba = put(ctx, a.data(), a.size()), bb = put(ctx, b.data(), b.size());
          const size_t out_size = kernel == "intra"  ? static_cast<size_t>(sb_cols) * sb_rows * kIntraCosts * 8
                                  : kernel == "me"   ? static_cast<size_t>(cols) * rows * 4
                                  : kernel == "satd" ? static_cast<size_t>(n_satd) * 4
                                                     : a.size() / 4;
          celv2::vk::Buffer out = ctx.buffer(out_size), out2 = ctx.buffer(out_size);
          std::vector<uint8_t> first;
          for (int i = 0; i < 20; i++) {
            ctx.begin_batch();
            if (kernel == "intra") k.intra({&ba, w, w, h}, sb_cols, 0, sb_rows, 4, out);
            else if (kernel == "me") k.me_level({&ba, w, w, h}, {&bb, w, w, h}, nullptr, nullptr, 0, 0, out, out2, cols, rows, false);
            else if (kernel == "satd") k.satd_batch(ba, bb, n_satd, 16, 16, out);
            else k.downsample({&ba, w, w, h}, out);
            const auto t0 = std::chrono::steady_clock::now();
            ctx.wait(ctx.submit());
            gpu_us += std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count();
            std::vector<uint8_t> got = get<uint8_t>(ctx, out);
            if (first.empty()) first = std::move(got);
            else bad += got != first;
          }
          for (celv2::vk::Buffer* p : {&ba, &bb, &out, &out2}) ctx.free(*p);
        } catch (const std::exception& e) {
          std::fprintf(stderr, "GPU %d thread %d: %s\n", g, t, e.what());
          errors++;
        }
      });
    for (std::thread& t : ts) t.join();
    std::printf("GPU %d %s: %d bad of %d, %d threads threw, %.2f ms a round\n", g, kernel.c_str(), bad.load(),
                threads * 19, errors.load(), gpu_us.load() / 1000.0 / (threads * 20));
    CHECK_EQ(bad.load() + errors.load(), 0);
  }
  return 0;
}

// kernels_on_queues with a probe shader (CELV2_TEST_PROBE: plain, slm, shuffle, scratch or int64; default slm), to
// tell which feature of the cost kernel loses the B50 on several queues. CELV2_TEST_ITERS: its loop.
static int probes_on_queues() {
  auto env = [](const char* n, int d) {
    const char* v = std::getenv(n);
    return v && *v ? std::atoi(v) : d;
  };
  const char* pv = std::getenv("CELV2_TEST_PROBE");
  const std::string probe = pv && *pv ? pv : "slm";
  const int only = env("CELV2_TEST_GPU", -1), threads = env("CELV2_TEST_THREADS", 3), iters = env("CELV2_TEST_ITERS", 4096);
  const int groups = 2048;
  struct Push {
    uint64_t out;
    int iters;
  };
  for (int g = 0; g < static_cast<int>(celv2::vk::Context::devices().size()); g++) {
    if (only >= 0 && g != only) continue;
    std::atomic<int> bad{0}, errors{0};
    std::atomic<long long> gpu_us{0};
    std::vector<std::thread> ts;
    for (int t = 0; t < threads; t++)
      ts.emplace_back([&, t] {
        try {
          celv2::vk::Context ctx(g);
          const celv2::vk::Kernel k = probe == "plain"     ? ctx.kernel(kSpv_probe_plain, sizeof(Push))
                                      : probe == "shuffle" ? ctx.kernel(kSpv_probe_shuffle, sizeof(Push))
                                      : probe == "scratch" ? ctx.kernel(kSpv_probe_scratch, sizeof(Push))
                                      : probe == "int64"   ? ctx.kernel(kSpv_probe_int64, sizeof(Push))
                                                           : ctx.kernel(kSpv_probe_slm, sizeof(Push));
          celv2::vk::Buffer out = ctx.buffer(static_cast<size_t>(groups) * 256 * 8);  // int64 fills it
          const Push p{out.addr, iters};
          std::vector<int> first;
          for (int i = 0; i < 20; i++) {
            ctx.begin_batch();
            ctx.dispatch(k, &p, groups);
            const auto t0 = std::chrono::steady_clock::now();
            ctx.wait(ctx.submit());
            gpu_us += std::chrono::duration_cast<std::chrono::microseconds>(std::chrono::steady_clock::now() - t0).count();
            std::vector<int> got = get<int>(ctx, out);
            if (first.empty()) first = std::move(got);
            else bad += got != first;
          }
          ctx.free(out);
        } catch (const std::exception& e) {
          std::fprintf(stderr, "GPU %d thread %d: %s\n", g, t, e.what());
          errors++;
        }
      });
    for (std::thread& t : ts) t.join();
    std::printf("GPU %d probe %s: %d bad of %d, %d threads threw, %.2f ms a round\n", g, probe.c_str(), bad.load(),
                threads * 19, errors.load(), gpu_us.load() / 1000.0 / (threads * 20));
    CHECK_EQ(bad.load() + errors.load(), 0);
  }
  return 0;
}

// free() waits for its own Context's work, not for another's batch on the same device.
static int free_does_not_wait_for_others() {
  for (int g = 0; g < static_cast<int>(celv2::vk::Context::devices().size()); g++) {
    celv2::vk::Context a(g), b(g);
    celv2::vk::Kernels k(a);
    const int w = 15360, h = 8640;
    celv2::vk::Buffer src = a.buffer(static_cast<size_t>(w) * h), dst = a.buffer(static_cast<size_t>(w / 2) * (h / 2));
    celv2::vk::Buffer mine = b.buffer(1 << 20);
    const auto t0 = std::chrono::steady_clock::now();
    a.begin_batch();
    for (int i = 0; i < 100; i++) k.downsample({&src, w, w, h}, dst);
    const uint64_t v = a.submit();
    b.free(mine);
    const auto t1 = std::chrono::steady_clock::now();
    a.wait(v);
    const auto t2 = std::chrono::steady_clock::now();
    const double free_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double all_ms = std::chrono::duration<double, std::milli>(t2 - t0).count();
    std::printf("%s: free() after %.1f ms, the other batch done after %.1f ms\n", a.name().c_str(), free_ms, all_ms);
    // A loaded machine stretches either time, so the timing is reported, not asserted (plan 87d1f90).
    std::printf("TIMING (not asserted): free_ms * 2 < all_ms is %s\n", free_ms * 2 < all_ms ? "true" : "FALSE");
    a.free(src), a.free(dst);
  }
  return 0;
}

// With CELV2_VK_MAX_ALLOCS=8 (ctest test_vk_alloc_limit) a GPU's 9th live memory allocation fails with a clear error
// instead of reaching the driver's maxMemoryAllocationCount; freed and failed allocations give their count back.
static int allocation_limit() {
  const char* m = std::getenv("CELV2_VK_MAX_ALLOCS");
  if (!m || std::string(m) != "8") return std::puts("allocation_limit: runs as test_vk_alloc_limit"), 0;
  for (int g = 0; g < static_cast<int>(celv2::vk::Context::devices().size()); g++) {
    celv2::vk::Context ctx(g);
    std::vector<celv2::vk::Buffer> b;
    for (int i = 0; i < 7; i++) b.push_back(ctx.buffer(4096));
    celv2::vk::HostBuffer h = ctx.host_buffer(4096);
    auto error = [&](size_t size) -> std::string {
      try {
        celv2::vk::Buffer x = ctx.buffer(size);
        ctx.free(x);
        return "";
      } catch (const std::runtime_error& e) {
        return e.what();
      }
    };
    const std::string e = error(4096);
    std::printf("%s: %s\n", ctx.name().c_str(), e.c_str());
    CHECK(e.find("maxMemoryAllocationCount (8)") != std::string::npos);
    ctx.free(h);
    CHECK(error(4096).empty());          // the freed one's count back
    ctx.free(b[0]);
    CHECK(!error(size_t(1) << 40).empty());  // 1 TiB: fails, its count back
    b[0] = ctx.buffer(4096);
    h = ctx.host_buffer(4096);
    CHECK(!error(4096).empty());
    for (celv2::vk::Buffer& x : b) ctx.free(x);
    ctx.free(h);
    // M3: a Kernels whose constructor runs out of allocations frees the buffers it made (the staging buffer, made
    // here first, is the context's and stays).
    auto room = [&] {  // live allocations still possible
      std::vector<celv2::vk::Buffer> v;
      try {
        for (;;) v.push_back(ctx.buffer(4096));
      } catch (const std::runtime_error&) {
      }
      for (celv2::vk::Buffer& x : v) ctx.free(x);
      return static_cast<int>(v.size());
    };
    {
      celv2::vk::Buffer s = ctx.buffer(size_t(1) << 20);
      const std::vector<uint8_t> z(size_t(1) << 20);
      ctx.upload(s, z.data(), z.size());
      ctx.free(s);
    }
    int failed = 0;
    for (int held = 0; held < 8; held++) {
      std::vector<celv2::vk::Buffer> v;
      for (int i = 0; i < held; i++) v.push_back(ctx.buffer(4096));
      const int before = room();
      try {
        celv2::vk::Kernels k(ctx);
      } catch (const std::runtime_error&) {
        failed++;
        CHECK(room() == before);
      }
      for (celv2::vk::Buffer& x : v) ctx.free(x);
    }
    std::printf("%s: Kernels failed in %d of 8 fills, nothing kept\n", ctx.name().c_str(), failed);
    CHECK(failed > 0);
  }
  return 0;
}

// CELV2_VK_TIMES=1: a batch's dispatches and copies are timed per GPU and name (the speed-first spec's step 0), and
// the results are the same as untimed.
static int kernel_times_when_asked() {
  const std::vector<std::string> gpus = celv2::vk::Context::devices();
  for (int g = 0; g < static_cast<int>(gpus.size()); g++) {
    _putenv_s("CELV2_VK_TIMES", "1");
    celv2::vk::Context ctx(g);
    _putenv_s("CELV2_VK_TIMES", "");
    celv2::vk::Kernels k(ctx);
    const std::vector<uint8_t> px = noise(64 * 32, 5);
    celv2::vk::Buffer src = ctx.buffer(px.size()), dst = ctx.buffer(32 * 16);
    celv2::vk::HostBuffer up = ctx.host_buffer(px.size()), down = ctx.host_buffer(32 * 16);
    std::memcpy(up.map, px.data(), px.size());
    ctx.begin_batch();
    ctx.copy(src, 0, up, 0, px.size());
    for (int i = 0; i < 3; i++) k.downsample({&src, 64, 64, 32}, dst);
    ctx.copy(down, 0, dst, 0, 32 * 16);
    ctx.finish();
    const celv2::Plane p{px.data(), 64, 64, 32};
    const uint8_t* got = static_cast<const uint8_t*>(down.map);
    for (int y = 0; y < 16; y++)
      for (int x = 0; x < 32; x++) CHECK_EQ(got[y * 32 + x], celv2::downsample_px(p, y, x));
    uint64_t calls = 0, copies = 0;
    double ms = -1;
    for (const celv2::vk::Context::KernelTime& t : celv2::vk::Context::kernel_times())
      if (t.device == gpus[g]) {
        if (t.kernel == "downsample") calls = t.calls, ms = t.ms;
        if (t.kernel == "upload" || t.kernel == "download") copies += t.calls;
      }
    std::printf("%s: downsample %llu calls %.4f ms\n", gpus[g].c_str(), static_cast<unsigned long long>(calls), ms);
    CHECK(calls >= 3);
    CHECK(copies >= 2);
    CHECK(ms >= 0);
    ctx.free(src), ctx.free(dst), ctx.free(up), ctx.free(down);
  }
  return 0;
}

namespace {

// fs_matches_cpu's frames: kind 0 smooth with noise (each frame moved a little), 1 noise of 0 and 3 (ties), 2 noise of 0
// and 255, 3 the source 255 and the references 0 (every offset ties).
Frame420 fs_frame(int w, int h, int kind, int k) {
  Frame420 f = make_frame(w, h);
  std::mt19937 rng(1000 + 17 * kind + k);
  for (int y = 0; y < f.ph; y++)
    for (int x = 0; x < f.pw; x++) {
      uint8_t& v = f.y[static_cast<size_t>(y) * f.stride_y() + x];
      if (kind == 0) {
        const double s = 128 + 70 * std::sin((x + 3 * k) / 7.0) * std::cos((y + 2 * k) / 11.0) + static_cast<int>(rng() % 25) - 12;
        v = static_cast<uint8_t>(std::clamp(s, 0.0, 255.0));
      } else if (kind == 1) {
        v = static_cast<uint8_t>(rng() % 2 * 3);
      } else if (kind == 2) {
        v = static_cast<uint8_t>(rng() % 2 * 255);
      } else {
        v = k == 0 ? 255 : 0;
      }
    }
  return f;
}

// The engine's outputs full_search() reads, made up: a tenth of the blocks without a candidate; per reference a tenth
// without an MV; MVs (quarter pel) within 12 pels, past the reach (90), past int16 in 1/8 pel (the wrap), and negative
// odd quarters (eighths not multiples of 8: the division's rounding).
void fs_sb_out(celv2::SbOut& o, std::mt19937& rng) {
  std::memset(&o, 0, sizeof o);
  const int16_t wrap[] = {16383, 16384, 16385, -16384, -16385, 20001, -20001, 32767, -32768};
  auto q = [&]() -> int16_t {
    switch (rng() % 6) {
      case 0:
      case 1: return static_cast<int16_t>(static_cast<int>(rng() % 97) - 48);
      case 2: return static_cast<int16_t>((rng() % 2 ? 360 : -360) + static_cast<int>(rng() % 9) - 4);
      case 3: return wrap[rng() % 9];
      default: return static_cast<int16_t>(-static_cast<int>(rng() % 200) - 1);
    }
  };
  for (int b = 0; b < celv2::kSbBlocks; b++) {
    o.c_inter_cost[b] = rng() % 10 == 0 ? INT64_MAX : static_cast<int64_t>(rng() % 100000);
    o.c_intra_cost[b] = INT64_MAX;
    for (int r = 0; r < 7; r++) {
      o.c_rcost[r][b] = rng() % 10 == 0 ? UINT32_MAX : rng() % 100000;
      o.c_rmvx[r][b] = q(), o.c_rmvy[r][b] = q();
    }
  }
}

// full_search()'s whole pel (fs_whole_pel() on the same window and blocks): each searched block's (bx, by, least), 4
// ints a reference and block (out: the MV array of it, bx, by in 1/8 pel).
void fs_whole_pel_ref(const celv2::Plane& s, const std::vector<celv2::Plane>& refs, int sb_x, int sb_y,
                      const std::vector<BlockCandidates>& cands, std::vector<int16_t>& out, std::vector<int>& best) {
  using celv2::kFsReach, celv2::kFsWin;
  std::vector<uint8_t> win(kFsWin * kFsWin + 32);
  alignas(32) uint8_t cur[64 * 64];
  celv2::FsBlock fb[celv2::kSbBlocks];
  celv2::FsBest b3[celv2::kSbBlocks];
  out.assign(static_cast<size_t>(celv2::kSbBlocks) * 7 * 2, SbDecision::kNoMv);
  best.assign(static_cast<size_t>(7) * celv2::kSbBlocks * 4, 0);
  for (int i = 0; i < 64; i++)
    for (int j = 0; j < 64; j++) cur[i * 64 + j] = static_cast<uint8_t>(s.at(sb_y + i, sb_x + j));
  for (size_t r = 0; r < refs.size(); r++) {
    for (int i = 0; i < kFsWin; i++)
      for (int j = 0; j < kFsWin; j++)
        win[i * kFsWin + j] = static_cast<uint8_t>(refs[r].at(sb_y + i - kFsReach, sb_x + j - kFsReach));
    for (int b = 0; b < celv2::kSbBlocks; b++) {
      int x, y, w, h;
      celv2::sb_block_geom(b, &x, &y, &w, &h);
      const BlockCandidates& c = cands[b];
      const bool own = c.ref_cost[r] != UINT32_MAX;
      fb[b] = {own ? c.ref_mv_col[r] / 8 : 0, own ? c.ref_mv_row[r] / 8 : 0, std::min(w, h) >= 8 && c.inter_cost != INT64_MAX};
    }
    celv2::fs_whole_pel(cur, win.data(), fb, b3);
    for (int b = 0; b < celv2::kSbBlocks; b++) {
      if (!fb[b].on) continue;
      int* const d = &best[(r * celv2::kSbBlocks + b) * 4];
      d[0] = b3[b].bx, d[1] = b3[b].by, d[2] = static_cast<int>(b3[b].least);
      out[(static_cast<size_t>(b) * 7 + r) * 2] = static_cast<int16_t>(b3[b].bx * 8);
      out[(static_cast<size_t>(b) * 7 + r) * 2 + 1] = static_cast<int16_t>(b3[b].by * 8);
    }
  }
}

}  // namespace

// Kind w's full search on the GPU (vk/vk_fs.h) against the CPU's, on every GPU, in each phase layout ('A', 'B', 16):
// frames of 200 x 136 (partial superblocks right and below; 84 units: two chunks) and 72 x 100, seven references, four
// kinds of planes; every superblock touches an edge. Compared: fs_refine's whole pel (its debug output) with
// fs_whole_pel()'s (bx, by, least), and the whole MV array with full_search()'s. Sub-pel winners whose block reads
// outside the plane (there at_q() would differ) must occur.
static int fs_matches_cpu() {
  const int sizes[][2] = {{200, 136}, {72, 100}};
  const int nrefs = 7;
  struct Case {
    int w = 0, h = 0, kind = 0;
    Frame420 f[8];  // the source, then the references
    std::vector<celv2::SbOut> out;
    std::vector<int16_t> mv;  // full_search()'s, the frame's superblocks in raster order
    std::vector<int> best;    // superblock x 7 x kSbBlocks x 4
  };
  std::vector<Case> cases;
  std::mt19937 rng(4242);
  long subpel = 0, outside = 0;
  for (const auto& sz : sizes)
    for (int kind = 0; kind < 4; kind++) {
      Case c;
      c.w = sz[0], c.h = sz[1], c.kind = kind;
      for (int k = 0; k <= nrefs; k++) c.f[k] = fs_frame(c.w, c.h, kind, k);
      const int cols = (c.w + 63) / 64, rows = (c.h + 63) / 64;
      c.out.resize(static_cast<size_t>(cols) * rows);
      const celv2::Plane s{c.f[0].y.data(), c.f[0].stride_y(), c.f[0].pw, c.f[0].ph};
      std::vector<celv2::Plane> rp;
      for (int k = 1; k <= nrefs; k++) rp.push_back({c.f[k].y.data(), c.f[k].stride_y(), c.f[k].pw, c.f[k].ph});
      for (size_t i = 0; i < c.out.size(); i++) {
        fs_sb_out(c.out[i], rng);
        SbDecision d;
        celv2::sb_out_to_decision(c.out[i], d);
        std::vector<int16_t> mv;
        std::vector<int> best;
        fs_whole_pel_ref(s, rp, static_cast<int>(i % cols) * 64, static_cast<int>(i / cols) * 64, d.cands, mv, best);
        full_search(s, rp, static_cast<int>(i % cols) * 64, static_cast<int>(i / cols) * 64, d.cands, mv);
        c.mv.insert(c.mv.end(), mv.begin(), mv.end());
        c.best.insert(c.best.end(), best.begin(), best.end());
      }
      for (size_t i = 0; i < c.out.size(); i++)
        for (int b = 0; b < celv2::kSbBlocks; b++)
          for (int r = 0; r < nrefs; r++) {
            const int16_t* const m = &c.mv[(i * celv2::kSbBlocks + b) * 14 + r * 2];
            if (m[0] == SbDecision::kNoMv || ((m[0] | m[1]) & 7) == 0) continue;
            int x, y, w, h;
            celv2::sb_block_geom(b, &x, &y, &w, &h);
            const int X = static_cast<int>(i % cols) * 64 + x + (m[0] >> 3), Y = static_cast<int>(i / cols) * 64 + y + (m[1] >> 3);
            subpel++;
            outside += X < 0 || Y < 0 || X + w > s.w || Y + h > s.h;
          }
      cases.push_back(std::move(c));
    }
  std::printf("fs: %ld sub-pel winners, %ld of them reading outside the plane\n", subpel, outside);
  CHECK(outside > 100);
  return each_gpu([&](celv2::vk::Context& ctx, celv2::vk::Kernels& k) {
    celv2::vk::FullSearch fs(ctx);
    long blocks = 0, bad = 0, mvbad = 0;
    // Layout '1' again with fs_whole's per-lane atomics, the path of a wave spanning quadrants (Wave64, which neither of
    // our GPUs runs: both take 32 for fs_whole, CELV2_VK_STATS=1, 2026-11-26).
    for (const char layout : {'A', 'B', '1', 'p'})
      for (const Case& c : cases) {
        fs.per_lane = layout == 'p';
        const size_t n = c.f[0].y.size();
        celv2::vk::Buffer bs = put(ctx, c.f[0].y.data(), n);
        const celv2::vk::DevPlane ps{&bs, c.f[0].stride_y(), c.f[0].pw, c.f[0].ph};
        std::vector<celv2::vk::Buffer> rb(nrefs);
        celv2::vk::DevPlane pr[7];
        for (int r = 0; r < nrefs; r++) {  // as VulkanEngine's upload()
          const Frame420& f = c.f[r + 1];
          rb[r] = ctx.buffer(n * (layout == 'A' ? 1 : layout == 'B' ? 4 : celv2::kSubpelPhases));
          ctx.upload(rb[r], f.y.data(), n);
          pr[r] = {&rb[r], f.stride_y(), f.pw, f.ph, 1ull << 63};  // kPhasesOnDemand
          if (layout != 'A') {
            k.subpel(pr[r], rb[r], n, layout == 'B');
            pr[r].phase = layout == 'B' ? n | 1ull << 62 : n;  // kPhasesHalf
          }
        }
        const int cols = (c.w + 63) / 64, rows = (c.h + 63) / 64;
        celv2::vk::Buffer bo = put(ctx, c.out.data(), c.out.size() * sizeof(celv2::SbOut));
        celv2::vk::Buffer bm = ctx.buffer(c.out.size() * celv2::vk::FullSearch::kSbMvBytes);
        celv2::vk::Buffer bd = ctx.buffer(c.best.size() * sizeof(int));
        ctx.begin_batch();
        fs.frame(ps, pr, nrefs, cols, bo, bm, &bd);
        for (int r = 0; r < rows; r++) fs.row(r);
        ctx.wait(ctx.submit());
        const std::vector<int16_t> mv = get<int16_t>(ctx, bm);
        const std::vector<int> best = get<int>(ctx, bd);
        long cbad = 0;
        for (size_t sb = 0; sb < c.out.size(); sb++)
          for (int r = 0; r < nrefs; r++)
            for (int b = 0; b < celv2::kSbBlocks; b++) {
              const size_t i = ((sb * 7 + r) * celv2::kSbBlocks + b) * 4;
              if (c.mv[(sb * celv2::kSbBlocks + b) * 14 + r * 2] == SbDecision::kNoMv) continue;
              blocks++;
              if (best[i] == c.best[i] && best[i + 1] == c.best[i + 1] && best[i + 2] == c.best[i + 2]) continue;
              if (cbad++ < 5)
                std::printf("  %dx%d kind %d layout %c sb %zu ref %d block %d: gpu (%d, %d) %d, cpu (%d, %d) %d\n", c.w, c.h,
                            c.kind, layout, sb, r, b, best[i], best[i + 1], best[i + 2], c.best[i], c.best[i + 1], c.best[i + 2]);
            }
        long cmv = 0;
        for (size_t i = 0; i < c.mv.size(); i++)
          if (mv[i] != c.mv[i] && cmv++ < 5)
            std::printf("  %dx%d kind %d layout %c mv[%zu] (sb %zu block %zu ref %zu): gpu %d, cpu %d\n", c.w, c.h, c.kind,
                        layout, i, i / (celv2::kSbBlocks * 14), i / 14 % celv2::kSbBlocks, i / 2 % 7, mv[i], c.mv[i]);
        bad += cbad, mvbad += cmv;
        ctx.free(bs), ctx.free(bo), ctx.free(bm), ctx.free(bd);
        for (celv2::vk::Buffer& b : rb) ctx.free(b);
      }
    std::printf("%s fs: %ld blocks searched, %ld whole-pel mismatches, %ld MV mismatches\n", ctx.name().c_str(), blocks,
                bad, mvbad);
    CHECK_EQ(bad, 0L);
    CHECK_EQ(mvbad, 0L);
    CHECK(blocks > 10000);
    return 0;
  });
}

// Step 4: the engine's own search (DecisionEngine::set_fs()) against full_search() on the engine's candidates, superblock
// by superblock, on every GPU in each phase layout: a source uploaded at launch, a prepared one, and a prepared picture
// other than the coded one (--key-filter's case), where the CPU must search (no w_mv).
static int fs_engine_matches_cpu() {
  const int w = 200, h = 136;
  Frame420 f[5];
  for (int k = 0; k < 5; k++) f[k] = fs_frame(w, h, 0, k);
  const std::vector<const Frame420*> refs = {&f[2], &f[1], &f[0]};
  const std::vector<long long> keys = {12, 11, 10};
  std::vector<celv2::Plane> rp;
  for (const Frame420* r : refs) rp.push_back({r->y.data(), r->stride_y(), r->pw, r->ph});
  const std::vector<std::string> gpus = celv2::vk::Context::devices();
  if (gpus.empty()) std::puts("no Vulkan GPU: skipped");
  for (int g = 0; g < static_cast<int>(gpus.size()); g++)
    for (const char* layout : {"A", "B", "16"}) {
      _putenv_s("CELV2_VK_PHASES", layout);
      VulkanEngine eng(w, h, 64, g);
      long sbs = 0, mvs = 0;
      // (source, its src_key, the picture prepared for the next launch and its key, whether the GPU searches)
      struct Step { const Frame420* src; long long key; const Frame420* next; long long next_key; bool gpu; };
      const Step steps[] = {{&f[3], -1, &f[4], 4, true}, {&f[4], 4, &f[4], 6, true}, {&f[3], 6, nullptr, -1, false}};
      for (const Step& st : steps) {
        DecisionMap dm;
        RowGate gate;
        eng.set_fs(true);
        eng.launch(*st.src, refs, 130, dm, keys, st.key);
        eng.set_fs(false);
        if (st.next) eng.prepare(*st.next, st.next_key);
        eng.collect(dm, gate);
        const celv2::Plane s{st.src->y.data(), st.src->stride_y(), st.src->pw, st.src->ph};
        for (size_t i = 0; i < dm.sbs.size(); i++) {
          const SbDecision& d = dm.sbs[i];
          if (!st.gpu) {
            CHECK(d.w_mv == nullptr);
            continue;
          }
          CHECK(d.w_mv != nullptr);
          std::vector<int16_t> cpu;
          full_search(s, rp, static_cast<int>(i % dm.sb_cols) * 64, static_cast<int>(i / dm.sb_cols) * 64, d.cands, cpu);
          for (size_t k = 0; k < cpu.size(); k++) {
            if (d.w_mv[k] == cpu[k]) continue;
            std::printf("%s layout %s sb %zu: w_mv[%zu] %d, full_search() %d\n", gpus[g].c_str(), layout, i, k, d.w_mv[k], cpu[k]);
            return 1;
          }
          sbs++;
          for (size_t k = 0; k < cpu.size(); k += 2) mvs += cpu[k] != SbDecision::kNoMv;
        }
      }
      std::printf("%s layout %s: engine fs on %ld superblocks, %ld MVs equal to full_search()'s\n", gpus[g].c_str(), layout, sbs, mvs);
      CHECK(sbs == 24 && mvs > 1000);
    }
  _putenv_s("CELV2_VK_PHASES", "");
  return 0;
}

// The speed addendum's fs_bench (CELV2_FS_BENCH=1, else skipped): each fs kernel's GPU time in ms a 1080p superblock
// row, on every GPU, under CELV2_VK_TIMES=1. A 1920x1088 kind 0 frame and 7 references (16 phases), every block searched
// with no centre (--refs 7's worst case); a warm-up frame, then 5 timed frames of 17 rows.
static int fs_bench() {
  if (const char* e = std::getenv("CELV2_FS_BENCH"); !e || *e != '1') {
    std::puts("fs_bench: skipped (CELV2_FS_BENCH=1 runs it)");
    return 0;
  }
  const int w = 1920, h = 1088, nrefs = 7, cols = w / 64, rows = h / 64, frames = 5;
  Frame420 f[nrefs + 1];
  for (int k = 0; k <= nrefs; k++) f[k] = fs_frame(w, h, 0, k);
  std::vector<celv2::SbOut> out(static_cast<size_t>(cols) * rows);
  for (celv2::SbOut& o : out) {
    std::memset(&o, 0, sizeof o);
    std::memset(o.c_rcost, 0xff, sizeof o.c_rcost);
  }
  _putenv_s("CELV2_VK_TIMES", "1");  // read by each Context's constructor
  const int r = each_gpu([&](celv2::vk::Context& ctx, celv2::vk::Kernels& k) {
    celv2::vk::FullSearch fs(ctx);
    const size_t n = f[0].y.size();
    celv2::vk::Buffer bs = put(ctx, f[0].y.data(), n);
    const celv2::vk::DevPlane ps{&bs, f[0].stride_y(), f[0].pw, f[0].ph};
    std::vector<celv2::vk::Buffer> rb(nrefs);
    celv2::vk::DevPlane pr[7];
    for (int i = 0; i < nrefs; i++) {
      rb[i] = ctx.buffer(n * celv2::kSubpelPhases);
      ctx.upload(rb[i], f[i + 1].y.data(), n);
      pr[i] = {&rb[i], f[i + 1].stride_y(), f[i + 1].pw, f[i + 1].ph, 1ull << 63};
      k.subpel(pr[i], rb[i], n, false);
      pr[i].phase = n;
    }
    celv2::vk::Buffer bo = put(ctx, out.data(), out.size() * sizeof(celv2::SbOut));
    celv2::vk::Buffer bm = ctx.buffer(out.size() * celv2::vk::FullSearch::kSbMvBytes);
    auto ms = [&]() {
      std::vector<std::pair<std::string, double>> v;
      for (const celv2::vk::Context::KernelTime& t : celv2::vk::Context::kernel_times())
        if (t.device == ctx.name() && t.kernel.rfind("fs ", 0) == 0) v.push_back({t.kernel, t.ms});
      return v;
    };
    std::vector<std::pair<std::string, double>> before;
    for (int i = 0; i <= frames; i++) {
      if (i == 1) before = ms();
      ctx.begin_batch();
      fs.frame(ps, pr, nrefs, cols, bo, bm);
      for (int row = 0; row < rows; row++) fs.row(row);
      ctx.wait(ctx.submit());
    }
    std::string line;
    double all = 0;
    for (const auto& [name, t] : ms()) {
      double d = t;
      for (const auto& [b, bt] : before)
        if (b == name) d -= bt;
      d /= frames * rows;
      all += d;
      char s[96];
      std::snprintf(s, sizeof s, "%s %.3f, ", name.c_str(), d);
      line += s;
    }
    std::printf("%s fs_bench ms a row: %sall %.3f (x17 = %.1f ms a 1080p frame)\n", ctx.name().c_str(), line.c_str(), all, all * rows);
    CHECK(all > 0);
    ctx.free(bs), ctx.free(bo), ctx.free(bm);
    for (celv2::vk::Buffer& b : rb) ctx.free(b);
    return 0;
  });
  _putenv_s("CELV2_VK_TIMES", "");
  return r;
}

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);  // a crash keeps what was printed
  int fails = 0;
  fails += RUN(kernel_times_when_asked);
  fails += RUN(contexts_share_a_device);
  fails += RUN(three_threads_match_one);
  fails += RUN(kernels_on_queues);
  fails += RUN(probes_on_queues);
  fails += RUN(free_does_not_wait_for_others);
  fails += RUN(compute_family_rule);
  fails += RUN(context_takes_a_compute_queue);
  fails += RUN(downsample_matches_ref);
  fails += RUN(subpel_matches_ref);
  fails += RUN(me_matches_ref);
  fails += RUN(satd_matches_ref);
  fails += RUN(intra_costs_match_ref);
  fails += RUN(rd_pred_matches_cpu);
  fails += RUN(rd_scoring_matches_cpu);
  fails += RUN(rd_alt_matches_cpu);
  fails += RUN(fs_matches_cpu);
  fails += RUN(fs_engine_matches_cpu);
  fails += RUN(fs_bench);
  fails += RUN(rd_grant_rule);
  fails += RUN(allocation_limit);
  if (fails) std::fprintf(stderr, "%d test(s) failed\n", fails);
  return fails ? 1 : 0;
}

// The RD pass's full search and chroma prediction in their fast forms against the forms they replace, integer for
// integer (docs/superpowers/specs/2026-11-21-full-search-speed-design.md, its tests). CELV2_TEST_Y4M=<file>: also
// real windows, frames 0 and 1, and 0 and 8, every superblock (else skipped with a line).
#include <immintrin.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "check.h"
#include "core/full_search.h"
#include "core/rd_pass.h"
#include "core/transform.h"
#include "gpu/inter_common.h"
#include "gpu/sb_blocks.h"
#include "io/y4m.h"

extern "C" {
#include "av2/common/filter.h"
}

namespace {

using namespace celv2;

uint32_t rng_state = 12345;
uint32_t rnd() { return rng_state = rng_state * 1664525u + 1013904223u, rng_state >> 8; }

struct Best { int bx, by; int64_t least; };
// rd_pass.cpp's full_search() at 80b22ce, its whole-pel part (the cells, the sums, the least), copied.
void old_whole_pel(const uint8_t* cur, const uint8_t* win, const FsBlock* fb, Best* best) {
  constexpr int kReach = 64, kN = 2 * kReach + 1, kWin = 64 + 2 * kReach;
  static std::vector<uint16_t> cells(static_cast<size_t>(64) * kN * kN);
  static std::vector<uint32_t> sum(kN * kN);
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
  for (int b = 0; b < kSbBlocks; b++) {
    int x, y, w, h;
    sb_block_geom(b, &x, &y, &w, &h);
    best[b] = {0, 0, INT64_MAX};
    if (std::min(w, h) < 8 || !fb[b].on) continue;
    std::fill(sum.begin(), sum.end(), 0u);
    for (int cy = y / 8; cy < (y + h) / 8; cy++)
      for (int cx = x / 8; cx < (x + w) / 8; cx++) {
        const uint16_t* const src = &cells[static_cast<size_t>(cy * 8 + cx) * kN * kN];
        for (int k = 0; k < kN * kN; k++) sum[k] += src[k];
      }
    const int ex = fb[b].ex, ey = fb[b].ey;
    int64_t least = INT64_MAX;
    int bx = 0, by = 0;
    for (int k = 0; k < kN * kN; k++) {
      const int dx = k % kN - kReach, dy = k / kN - kReach;
      const int64_t j = sum[k] + static_cast<int64_t>(kMePenalty) * (std::abs(dx - ex) + std::abs(dy - ey));
      if (j < least) least = j, bx = dx, by = dy;
    }
    best[b] = {bx, by, least};
  }
}

struct Window {
  alignas(32) uint8_t cur[64 * 64];
  std::vector<uint8_t> win = std::vector<uint8_t>(kFsWin * kFsWin + 32);
  void load(const Plane& s, const Plane& r, int sb_x, int sb_y) {  // as full_search() copies them: at()'s clamps
    for (int i = 0; i < 64; i++)
      for (int j = 0; j < 64; j++) cur[i * 64 + j] = static_cast<uint8_t>(s.at(sb_y + i, sb_x + j));
    for (int i = 0; i < kFsWin; i++)
      for (int j = 0; j < kFsWin; j++) win[i * kFsWin + j] = static_cast<uint8_t>(r.at(sb_y + i - kFsReach, sb_x + j - kFsReach));
  }
};

// The engine's MVs (whole pel) near (12), past the reach (90) or at int16's extreme (4096); a tenth of the blocks off.
void random_blocks(FsBlock* fb, int big) {
  for (int b = 0; b < kSbBlocks; b++)
    fb[b] = {static_cast<int>(rnd() % (2 * big + 1)) - big, static_cast<int>(rnd() % (2 * big + 1)) - big, rnd() % 10 != 0};
}

long long g_rows512 = 0;
// Test 8: where simd_avx512() holds, every row of offsets of the window by both cell kernels, the 64 arrays equal.
int compare_cells(const Window& w) {
  if (!simd_avx512()) return 0;
  static uint16_t a[64][kFsW16], b[64][kFsW16];
  for (int oy = 0; oy < kFsN; oy++) {
    fs_cells_row_avx2(w.cur, w.win.data(), oy, a);
    fs_cells_row_avx512(w.cur, w.win.data(), oy, b);
    for (int c = 0; c < 64; c++) CHECK(std::memcmp(a[c], b[c], kFsN * sizeof(uint16_t)) == 0);
    g_rows512++;
  }
  return 0;
}

// fs_whole_pel() against the old loops on one window: (bx, by, least) of every searched block; and the cell kernels.
int compare_whole_pel(const Window& w, const FsBlock* fb, long long* blocks) {
  if (compare_cells(w)) return 1;
  Best a[kSbBlocks];
  FsBest b[kSbBlocks];
  old_whole_pel(w.cur, w.win.data(), fb, a);
  fs_whole_pel(w.cur, w.win.data(), fb, b);
  for (int q = 0; q < kSbBlocks; q++) {
    int x, y, bw, bh;
    sb_block_geom(q, &x, &y, &bw, &bh);
    if (std::min(bw, bh) < 8 || !fb[q].on) continue;
    ++*blocks;
    CHECK_EQ(a[q].bx, b[q].bx);
    CHECK_EQ(a[q].by, b[q].by);
    CHECK_EQ(a[q].least, static_cast<int64_t>(b[q].least));
  }
  return 0;
}

// The probe's planes: 448 x 448, a smooth texture with noise (kind 0), two-valued noise 0/3 (1), 0/255 (2), mostly 0
// against a source of 255 (3); the source the reference moved by a field of small motions.
constexpr int kP = 448;
void make_planes(int kind, std::vector<uint8_t>& ref, std::vector<uint8_t>& src, int pw = kP, int ph = kP) {
  ref.resize(static_cast<size_t>(pw) * ph), src.resize(static_cast<size_t>(pw) * ph);
  for (int y = 0; y < ph; y++)
    for (int x = 0; x < pw; x++) {
      const int smooth = 128 + static_cast<int>(60 * std::sin(x * 0.07) * std::cos(y * 0.05) + 30 * std::sin((x + y) * 0.31));
      ref[y * pw + x] = kind == 0 ? static_cast<uint8_t>(std::clamp(smooth + static_cast<int>(rnd() % 17) - 8, 0, 255))
                        : kind == 1 ? static_cast<uint8_t>((rnd() & 1) * 3) : kind == 2 ? static_cast<uint8_t>(rnd() & 1 ? 255 : 0)
                        : static_cast<uint8_t>(rnd() % 16 ? 0 : 3);
    }
  for (int y = 0; y < ph; y++)
    for (int x = 0; x < pw; x++) {
      const int mx = 5 + (x / 96) * 3 - (y / 128) * 4, my = -3 + (y / 80) * 2;
      const int v = ref[std::clamp(y + my, 0, ph - 1) * pw + std::clamp(x + mx, 0, pw - 1)];
      src[y * pw + x] = kind == 0 ? static_cast<uint8_t>(std::clamp(v + static_cast<int>(rnd() % 5) - 2, 0, 255))
                        : kind == 3 ? static_cast<uint8_t>(255 - (rnd() % 16 ? 0 : 2)) : static_cast<uint8_t>(v);
    }
}

// Test 1: the whole-pel search, the four kinds, the three MV ranges, blocks off, windows past the plane's edges.
int whole_pel() {
  std::vector<uint8_t> ref, src;
  long long blocks = 0;
  const long long fallbacks0 = g_fs_fallbacks;
  Window w;
  FsBlock fb[kSbBlocks];
  for (int kind = 0; kind < 4; kind++) {
    make_planes(kind, ref, src);
    const Plane rp{ref.data(), kP, kP, kP}, sp{src.data(), kP, kP, kP};
    for (int u = 0; u < (kind == 0 ? 12 : 6); u++) {
      const int sb_x = (rnd() % 5) * 64 + (u % 5 == 4 ? 128 : 0), sb_y = (rnd() % 5) * 64 + (u % 3 == 2 ? 128 : 0);
      w.load(sp, rp, sb_x, sb_y);
      random_blocks(fb, u % 3 == 2 ? 4096 : u % 3 == 1 ? 90 : 12);
      if (compare_whole_pel(w, fb, &blocks)) return 1;
    }
  }
  std::printf("whole pel: %lld blocks equal, uint16 fallbacks %lld\n", blocks, g_fs_fallbacks - fallbacks0);
  if (simd_avx512()) {
    std::printf("cells: AVX-512 equal to AVX2 on %lld rows of offsets\n", g_rows512);
  } else {
    const char* simd = std::getenv("CELV2_SIMD");
    std::printf("SKIP: the AVX-512 cells not compared with AVX2 (%s%s)\n", simd ? "CELV2_SIMD=" : "no AVX-512 on this CPU", simd ? simd : "");
  }
  CHECK(g_fs_fallbacks > fallbacks0);  // the 32-bit rows ran
  return 0;
}

// Random candidates: a tenth with no inter cost, a third of the references without an own MV, MVs (1/8 pel) near, past
// the reach or at int16's extreme.
std::vector<BlockCandidates> random_cands(int big) {
  std::vector<BlockCandidates> c(kSbBlocks);
  for (auto& b : c) {
    b.inter_cost = rnd() % 10 ? 1000 : INT64_MAX;
    for (int r = 0; r < BlockCandidates::kRefs; r++) {
      b.ref_cost[r] = rnd() % 3 ? 100 : UINT32_MAX;
      b.ref_mv_col[r] = static_cast<int16_t>(static_cast<int>(rnd() % (2 * big + 1)) - big);
      b.ref_mv_row[r] = static_cast<int16_t>(static_cast<int>(rnd() % (2 * big + 1)) - big);
    }
  }
  return c;
}

// Test 2: full_search() against full_search_old(), out equal: every superblock of a 456 x 328 plane (the right and
// bottom superblocks past its edge), two references, best MVs that point outside the plane.
int full_search_planes() {
  constexpr int kW = 456, kH = 328;
  std::vector<uint8_t> src, ref0, ref1, tmp;
  long long sbs = 0, mvs = 0;
  for (int kind = 0; kind < 2; kind++) {
    make_planes(kind, ref0, src, kW, kH);
    make_planes(kind == 0 ? 2 : 0, ref1, tmp, kW, kH);
    const Plane sp{src.data(), kW, kW, kH};
    const std::vector<Plane> refs{{ref0.data(), kW, kW, kH}, {ref1.data(), kW, kW, kH}};
    for (int sb_y = 0; sb_y < kH; sb_y += 64)
      for (int sb_x = 0; sb_x < kW; sb_x += 64) {
        const int big = (sb_x / 64 + sb_y / 64) % 3 == 2 ? 32767 : (sb_x / 64 + sb_y / 64) % 3 == 1 ? 720 : 96;
        const std::vector<BlockCandidates> cands = random_cands(big);
        std::vector<int16_t> a, b;
        full_search_old(sp, refs, sb_x, sb_y, cands, a);
        full_search(sp, refs, sb_x, sb_y, cands, b);
        CHECK(a == b);
        sbs++;
        for (int16_t v : a) mvs += v != SbDecision::kNoMv;
      }
  }
  std::printf("full_search: %lld superblocks x 2 references equal (%lld MV components)\n", sbs, mvs);
  return 0;
}

// Test 4: real windows (CELV2_TEST_Y4M), frames 0 and 1, and 0 and 8, as source and reference, every superblock:
// tests 1 and 2 on them.
int real_windows() {
  const char* path = std::getenv("CELV2_TEST_Y4M");
  if (!path || !*path) {
    std::printf("SKIP: real windows (CELV2_TEST_Y4M unset)\n");
    return 0;
  }
  Y4mReader rd(path);
  std::vector<Frame420> f;
  for (int i = 0; i <= 8; i++) {
    Frame420 fr;
    if (!rd.read(fr)) break;
    f.push_back(std::move(fr));
  }
  CHECK(f.size() == 9);
  long long blocks = 0, sbs = 0;
  Window w;
  FsBlock fb[kSbBlocks];
  for (const int k : {1, 8}) {
    const Plane sp{f[0].y.data(), f[0].stride_y(), f[0].pw, f[0].ph}, rp{f[k].y.data(), f[k].stride_y(), f[k].pw, f[k].ph};
    for (int sb_y = 0; sb_y < sp.h; sb_y += 64)
      for (int sb_x = 0; sb_x < sp.w; sb_x += 64) {
        w.load(sp, rp, sb_x, sb_y);
        random_blocks(fb, 12);
        if (compare_whole_pel(w, fb, &blocks)) return 1;
        const std::vector<BlockCandidates> cands = random_cands(96);
        std::vector<int16_t> a, b;
        full_search_old(sp, {rp}, sb_x, sb_y, cands, a);
        full_search(sp, {rp}, sb_x, sb_y, cands, b);
        CHECK(a == b);
        sbs++;
      }
  }
  std::printf("real windows (%s): %lld blocks whole pel, %lld superblocks full_search, equal\n", path, blocks, sbs);
  return 0;
}

// rd_pass.cpp's predict_chroma() at 80b22ce (scalar, every tap through the clamp), copied.
void predict_chroma_old(const Plane& r, int x, int y, int w, int h, int mvx, int mvy, uint8_t* pred) {
  const InterpFilterParams* const px = av2_get_interp_filter_params_with_block_size(EIGHTTAP_REGULAR, w);
  const InterpFilterParams* const py = av2_get_interp_filter_params_with_block_size(EIGHTTAP_REGULAR, h);
  const int16_t* const tx = av2_get_interp_filter_subpel_kernel(px, mvx & SUBPEL_MASK);
  const int16_t* const ty = av2_get_interp_filter_subpel_kernel(py, mvy & SUBPEL_MASK);
  const int nx = px->taps, ny = py->taps;
  const int ix = x + (mvx >> SUBPEL_BITS) - (nx / 2 - 1), iy = y + (mvy >> SUBPEL_BITS) - (ny / 2 - 1);
  int hs[(32 + 11) * 32];
  for (int i = 0; i < h + ny - 1; i++) {
    const uint8_t* const row = r.p + static_cast<size_t>(std::clamp(iy + i, 0, r.h - 1)) * r.stride;
    for (int j = 0; j < w; j++) {
      int s = 0;
      for (int k = 0; k < nx; k++) s += tx[k] * row[std::clamp(ix + j + k, 0, r.w - 1)];
      hs[i * w + j] = s;
    }
  }
  for (int i = 0; i < h; i++)
    for (int j = 0; j < w; j++) {
      int v = 0;
      for (int k = 0; k < ny; k++) v += ty[k] * hs[(i + k) * w + j];
      pred[i * w + j] = static_cast<uint8_t>(std::clamp((v + (1 << 13)) >> 14, 0, 255));
    }
}

// predict_chroma() against the scalar form: every size of 2 to 32 by the same, all 256 phases, planes of noise, of
// 0/255 and of 255, blocks inside and at every edge and corner with MVs up to 400 samples past it.
int chroma_pred() {
  constexpr int kC = 256;
  std::vector<uint8_t> plane(kC * kC + 64);
  const int sizes[5] = {2, 4, 8, 16, 32};
  long long blocks = 0, edge = 0;
  for (int kind = 0; kind < 3; kind++) {
    for (auto& v : plane) v = kind == 0 ? static_cast<uint8_t>(rnd()) : kind == 1 ? static_cast<uint8_t>(rnd() & 1 ? 255 : 0) : 255;
    const Plane r{plane.data(), kC, kC, kC};
    uint8_t a[32 * 32], b[32 * 32];
    for (const int w : sizes)
      for (const int h : sizes)
        for (int phase = 0; phase < 256; phase++)
          for (int rep = 0; rep < 6; rep++) {
            const int x = rep == 0 ? 64 + static_cast<int>(rnd() % 96) : (rnd() & 1 ? 0 : kC - w);
            const int y = rep == 0 ? 64 + static_cast<int>(rnd() % 96) : (rnd() & 1 ? 0 : kC - h);
            const int span = rep == 0 ? 20 : rep < 4 ? 12 : 400;
            const int mvx = ((static_cast<int>(rnd() % (2 * span + 1)) - span) * 16) | (phase & 15);
            const int mvy = ((static_cast<int>(rnd() % (2 * span + 1)) - span) * 16) | (phase >> 4);
            predict_chroma_old(r, x, y, w, h, mvx, mvy, a);
            predict_chroma(r, x, y, w, h, mvx, mvy, b);
            CHECK(std::memcmp(a, b, static_cast<size_t>(w) * h) == 0);
            blocks++, edge += rep != 0;
          }
  }
  std::printf("predict_chroma: %lld blocks equal (%lld at the edges)\n", blocks, edge);
  return 0;
}

// Test 3: predict() of a block restricted to an 8x8 cell is the cell's own prediction, at the 16 phases, inside the
// plane and at its edges (the property the sub-pel steps by cells rest on).
int predict_by_cells() {
  constexpr int kW = 200, kH = 136;
  std::vector<uint8_t> plane(kW * kH);
  for (auto& v : plane) v = static_cast<uint8_t>(rnd());
  const Plane r{plane.data(), kW, kW, kH};
  const int shapes[10][2] = {{64, 64}, {64, 32}, {32, 64}, {32, 32}, {32, 16}, {16, 32}, {16, 16}, {16, 8}, {8, 16}, {8, 8}};
  uint8_t big[64 * 64], cell[64];
  long long cells = 0;
  for (const auto& s : shapes)
    for (int phase = 0; phase < 16; phase++)
      for (int rep = 0; rep < 5; rep++) {
        const int w = s[0], h = s[1];
        const int x = rep == 0 ? 64 : rep == 1 ? 0 : rep == 2 ? kW - w : static_cast<int>(rnd() % (kW - w + 1));
        const int y = rep == 0 ? 32 : rep == 3 ? 0 : rep == 4 ? kH - h : static_cast<int>(rnd() % (kH - h + 1));
        const int span = rep == 0 ? 8 : 80;  // whole pels: near, or pointing past the edges
        const int qx = (static_cast<int>(rnd() % (2 * span + 1)) - span) * 4 + (phase & 3);
        const int qy = (static_cast<int>(rnd() % (2 * span + 1)) - span) * 4 + (phase >> 2);
        predict(r, x, y, w, h, qx, qy, big);
        for (int cy = 0; cy < h; cy += 8)
          for (int cx = 0; cx < w; cx += 8) {
            predict(r, x + cx, y + cy, 8, 8, qx, qy, cell);
            for (int i = 0; i < 8; i++) CHECK(std::memcmp(cell + i * 8, big + (cy + i) * w + cx, 8) == 0);
            cells++;
          }
      }
  std::printf("predict by cells: %lld cells equal\n", cells);
  return 0;
}

// C4 (exact speedups): predict() (16-bit kernel, whole pels copied) equals predict_ref() (the int32 form it replaced)
// for every block size 4-64 by 4-64, the 16 quarter phases, inside the plane, at its four edges and pointing past them.
int predict_matches_ref() {
  constexpr int kW = 200, kH = 136;
  std::vector<uint8_t> plane(kW * kH);
  for (auto& v : plane) v = static_cast<uint8_t>(rnd());
  const Plane r{plane.data(), kW, kW, kH};
  uint8_t a[64 * 64], b[64 * 64];
  long long blocks = 0;
  for (int lw = 2; lw <= 6; lw++)
    for (int lh = 2; lh <= 6; lh++)
      for (int phase = 0; phase < 16; phase++)
        for (int rep = 0; rep < 8; rep++) {
          const int w = 1 << lw, h = 1 << lh;
          const int x = rep == 0 ? 64 : rep == 1 ? 0 : rep == 2 ? kW - w : static_cast<int>(rnd() % (kW - w + 1));
          const int y = rep == 0 ? 32 : rep == 3 ? 0 : rep == 4 ? kH - h : static_cast<int>(rnd() % (kH - h + 1));
          const int span = rep == 0 ? 2 : 80;  // whole pels: near, or pointing past the edges
          const int qx = (static_cast<int>(rnd() % (2 * span + 1)) - span) * 4 + (phase & 3);
          const int qy = (static_cast<int>(rnd() % (2 * span + 1)) - span) * 4 + (phase >> 2);
          predict(r, x, y, w, h, qx, qy, a);
          predict_ref(r, x, y, w, h, qx, qy, b);
          CHECK(std::memcmp(a, b, static_cast<size_t>(w) * h) == 0);
          blocks++;
        }
  std::printf("predict = predict_ref: %lld blocks\n", blocks);
  return 0;
}

}  // namespace

int main() {
  int fails = 0;
  fails += RUN(whole_pel);
  fails += RUN(full_search_planes);
  fails += RUN(predict_by_cells);
  fails += RUN(predict_matches_ref);
  fails += RUN(real_windows);
  fails += RUN(chroma_pred);
  if (!fails) std::printf("test_full_search ok\n");
  return fails;
}

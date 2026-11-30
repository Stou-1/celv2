#include "core/full_search.h"

#include <immintrin.h>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "core/transform.h"
#include "gpu/inter_common.h"
#include "gpu/sb_blocks.h"

namespace celv2 {

thread_local long long g_fs_fallbacks = 0;

namespace {

constexpr int kW16 = kFsW16, kW32 = 136;  // 129 offsets padded to 9 vectors of 16 and 17 of 8
// One row of offsets (one oy) of every table; the pads past offset 128 hold 0.
struct Row {
  alignas(32) uint16_t cell[64][kW16], s16x8[32][kW16], s8x16[32][kW16], s16[16][kW16];
  alignas(32) uint32_t s32x16[8][kW32], s16x32[8][kW32], s32[4][kW32], s64x32[2][kW32], s32x64[2][kW32], s64[kW32];
};
struct Blk {
  int b, w, h, ey;
  bool wide;  // a uint32 table (more than 256 samples)
  int tab;    // its index among its shape's tables
  // kMePenalty x the column's distance from ex; the pads 65535 and 2^30 (never the least)
  alignas(32) uint16_t pen16[kW16];
  alignas(32) uint32_t pen32[kW32];
  uint32_t least;
  int bx, by;
};

inline void add16(uint16_t* d, const uint16_t* a, const uint16_t* b) {
  for (int v = 0; v < kW16; v += 16)
    _mm256_store_si256(reinterpret_cast<__m256i*>(d + v), _mm256_add_epi16(_mm256_load_si256(reinterpret_cast<const __m256i*>(a + v)),
                                                                           _mm256_load_si256(reinterpret_cast<const __m256i*>(b + v))));
}
inline void add16to32(uint32_t* d, const uint16_t* a, const uint16_t* b) {
  for (int v = 0; v < kW32; v += 8)
    _mm256_store_si256(reinterpret_cast<__m256i*>(d + v),
                       _mm256_add_epi32(_mm256_cvtepu16_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(a + v))),
                                        _mm256_cvtepu16_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(b + v)))));
}
inline void add32(uint32_t* d, const uint32_t* a, const uint32_t* b) {
  for (int v = 0; v < kW32; v += 8)
    _mm256_store_si256(reinterpret_cast<__m256i*>(d + v), _mm256_add_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(a + v)),
                                                                           _mm256_load_si256(reinterpret_cast<const __m256i*>(b + v))));
}
// Every larger shape from two of the next smaller: 16x16 at most 65280 (uint16), the larger ones uint32.
void sums_row(Row& r) {
  for (int y = 0; y < 8; y++)
    for (int x = 0; x < 4; x++) add16(r.s16x8[y * 4 + x], r.cell[y * 8 + 2 * x], r.cell[y * 8 + 2 * x + 1]);
  for (int y = 0; y < 4; y++)
    for (int x = 0; x < 8; x++) add16(r.s8x16[y * 8 + x], r.cell[2 * y * 8 + x], r.cell[(2 * y + 1) * 8 + x]);
  for (int y = 0; y < 4; y++)
    for (int x = 0; x < 4; x++) add16(r.s16[y * 4 + x], r.s16x8[2 * y * 4 + x], r.s16x8[(2 * y + 1) * 4 + x]);
  for (int y = 0; y < 4; y++)
    for (int x = 0; x < 2; x++) add16to32(r.s32x16[y * 2 + x], r.s16[y * 4 + 2 * x], r.s16[y * 4 + 2 * x + 1]);
  for (int y = 0; y < 2; y++)
    for (int x = 0; x < 4; x++) add16to32(r.s16x32[y * 4 + x], r.s16[2 * y * 4 + x], r.s16[(2 * y + 1) * 4 + x]);
  for (int y = 0; y < 2; y++)
    for (int x = 0; x < 2; x++) add32(r.s32[y * 2 + x], r.s32x16[2 * y * 2 + x], r.s32x16[(2 * y + 1) * 2 + x]);
  for (int y = 0; y < 2; y++) add32(r.s64x32[y], r.s32[y * 2], r.s32[y * 2 + 1]);
  for (int x = 0; x < 2; x++) add32(r.s32x64[x], r.s32[x], r.s32[2 + x]);
  add32(r.s64, r.s64x32[0], r.s64x32[1]);
}

const uint16_t* table16(const Row& r, const Blk& k) {
  return k.w == 8 && k.h == 8 ? r.cell[k.tab] : k.w == 16 && k.h == 8 ? r.s16x8[k.tab] : k.w == 8 ? r.s8x16[k.tab] : r.s16[k.tab];
}
const uint32_t* table32(const Row& r, const Blk& k) {
  return k.w == 64 && k.h == 64 ? r.s64 : k.w == 64 ? r.s64x32[k.tab] : k.h == 64 ? r.s32x64[k.tab]
         : k.w == 32 && k.h == 32 ? r.s32[k.tab] : k.w == 32 ? r.s32x16[k.tab] : r.s16x32[k.tab];
}

// Row oy's least of table + column penalty and its first offset, plus the row's penalty (the same for the row, so it
// does not change which offset is first). A later row replaces only with <: the old order k = oy x 129 + ox.
void argmin_row(const Row& r, Blk& k, int oy) {
  const uint32_t rowpen = static_cast<uint32_t>(kMePenalty * std::abs(oy - kFsReach - k.ey));
  uint32_t m;
  int ox = -1;
  if (!k.wide) {
    const uint16_t* const t = table16(r, k);
    __m256i mn = _mm256_set1_epi16(-1);
    for (int v = 0; v < kW16; v += 16)
      mn = _mm256_min_epu16(mn, _mm256_adds_epu16(_mm256_load_si256(reinterpret_cast<const __m256i*>(t + v)),
                                                  _mm256_load_si256(reinterpret_cast<const __m256i*>(k.pen16 + v))));
    const __m128i m8 = _mm_min_epu16(_mm256_castsi256_si128(mn), _mm256_extracti128_si256(mn, 1));
    m = static_cast<uint32_t>(_mm_extract_epi16(_mm_minpos_epu16(m8), 0));
    if (m == 65535) {  // may have saturated: the row again in 32 bits, an offset at a time (exact)
      g_fs_fallbacks++;
      m = UINT32_MAX;
      for (int o = 0; o < kFsN; o++) {
        const uint32_t j = t[o] + k.pen32[o];
        if (j < m) m = j, ox = o;
      }
    } else if (m + rowpen < k.least) {
      const __m256i want = _mm256_set1_epi16(static_cast<short>(m));
      for (int v = 0; v < kW16 && ox < 0; v += 16) {
        const uint32_t eq = static_cast<uint32_t>(_mm256_movemask_epi8(_mm256_cmpeq_epi16(
            want, _mm256_adds_epu16(_mm256_load_si256(reinterpret_cast<const __m256i*>(t + v)),
                                    _mm256_load_si256(reinterpret_cast<const __m256i*>(k.pen16 + v))))));
        if (eq) ox = v + static_cast<int>(_tzcnt_u32(eq)) / 2;
      }
    }
  } else {
    const uint32_t* const t = table32(r, k);
    __m256i mn = _mm256_set1_epi32(-1);
    for (int v = 0; v < kW32; v += 8)
      mn = _mm256_min_epu32(mn, _mm256_add_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(t + v)),
                                                 _mm256_load_si256(reinterpret_cast<const __m256i*>(k.pen32 + v))));
    __m128i m4 = _mm_min_epu32(_mm256_castsi256_si128(mn), _mm256_extracti128_si256(mn, 1));
    m4 = _mm_min_epu32(m4, _mm_shuffle_epi32(m4, 0b01001110));
    m4 = _mm_min_epu32(m4, _mm_shuffle_epi32(m4, 0b10110001));
    m = static_cast<uint32_t>(_mm_cvtsi128_si32(m4));
    if (m + rowpen < k.least) {
      const __m256i want = _mm256_set1_epi32(static_cast<int>(m));
      for (int v = 0; v < kW32 && ox < 0; v += 8) {
        const uint32_t eq = static_cast<uint32_t>(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(
            want, _mm256_add_epi32(_mm256_load_si256(reinterpret_cast<const __m256i*>(t + v)),
                                   _mm256_load_si256(reinterpret_cast<const __m256i*>(k.pen32 + v)))))));
        if (eq) ox = v + static_cast<int>(_tzcnt_u32(eq));
      }
    }
  }
  if (m + rowpen < k.least) k.least = m + rowpen, k.bx = ox - kFsReach, k.by = oy - kFsReach;
}

}  // namespace

// 8 offsets and 2 cells an instruction: mpsadbw's lane gives 8 neighbouring offsets' SADs of 4 source bytes; the
// immediates pick the source quadruplet and the window's start (cells 0 / 2 from the load at ox, 1 / 3 at ox + 8, 4-7
// from ox + 32 and ox + 40). A cell's 8 rows add in uint16 (at most 16320). The last group (121) overlaps the one before.
void fs_cells_row_avx2(const uint8_t* cur, const uint8_t* win, int oy, uint16_t (*cell)[kFsW16]) {
  for (int cy = 0; cy < 8; cy++)
    for (int g = 0; g < 17; g++) {
      const int ox = g < 16 ? g * 8 : kFsN - 8;
      __m256i a0 = _mm256_setzero_si256(), a1 = a0, a2 = a0, a3 = a0;
      for (int i = 0; i < 8; i++) {
        const uint8_t* const c = cur + (cy * 8 + i) * 64;
        const uint8_t* const r = win + (oy + cy * 8 + i) * kFsWin + ox;
        const __m256i c0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(c));
        const __m256i c1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(c + 32));
        const __m256i r0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r));
        const __m256i r8 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r + 8));
        const __m256i r32 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r + 32));
        const __m256i r40 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(r + 40));
        a0 = _mm256_add_epi16(a0, _mm256_add_epi16(_mm256_mpsadbw_epu8(r0, c0, 0b000000), _mm256_mpsadbw_epu8(r0, c0, 0b101101)));
        a1 = _mm256_add_epi16(a1, _mm256_add_epi16(_mm256_mpsadbw_epu8(r8, c0, 0b010010), _mm256_mpsadbw_epu8(r8, c0, 0b111111)));
        a2 = _mm256_add_epi16(a2, _mm256_add_epi16(_mm256_mpsadbw_epu8(r32, c1, 0b000000), _mm256_mpsadbw_epu8(r32, c1, 0b101101)));
        a3 = _mm256_add_epi16(a3, _mm256_add_epi16(_mm256_mpsadbw_epu8(r40, c1, 0b010010), _mm256_mpsadbw_epu8(r40, c1, 0b111111)));
      }
      uint16_t(*const row)[kW16] = cell + cy * 8;
      _mm_storeu_si128(reinterpret_cast<__m128i*>(row[0] + ox), _mm256_castsi256_si128(a0));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(row[2] + ox), _mm256_extracti128_si256(a0, 1));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(row[1] + ox), _mm256_castsi256_si128(a1));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(row[3] + ox), _mm256_extracti128_si256(a1, 1));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(row[4] + ox), _mm256_castsi256_si128(a2));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(row[6] + ox), _mm256_extracti128_si256(a2, 1));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(row[5] + ox), _mm256_castsi256_si128(a3));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(row[7] + ox), _mm256_extracti128_si256(a3, 1));
    }
}

void fs_whole_pel(const uint8_t* cur, const uint8_t* win, const FsBlock* blocks, FsBest* best) {
  static thread_local std::vector<Row> rows(1);  // on the heap: 200 kB a thread
  static thread_local std::vector<Blk> blks(kSbBlocks);
  Row& row = rows[0];
  int n = 0;
  for (int b = 0; b < kSbBlocks; b++) {
    best[b] = {0, 0, UINT32_MAX};
    Blk& k = blks[n];
    int x, y;
    sb_block_geom(b, &x, &y, &k.w, &k.h);
    if (std::min(k.w, k.h) < 8 || !blocks[b].on) continue;
    k.b = b, k.ey = blocks[b].ey, k.least = UINT32_MAX, k.bx = k.by = 0;
    k.wide = k.w * k.h > 256;
    k.tab = (y / k.h) * (64 / k.w) + x / k.w;
    for (int o = 0; o < kW16; o++) {
      const uint32_t p = static_cast<uint32_t>(kMePenalty * std::abs(o - kFsReach - blocks[b].ex));
      k.pen16[o] = o < kFsN ? static_cast<uint16_t>(std::min<uint32_t>(p, 65535)) : 65535;
      if (o < kW32) k.pen32[o] = o < kFsN ? p : 0x40000000u;
    }
    n++;
  }
  if (!n) return;
  static const auto cells_row = simd_avx512() ? fs_cells_row_avx512 : fs_cells_row_avx2;
  std::memset(&row, 0, sizeof row);
  for (int oy = 0; oy < kFsN; oy++) {
    cells_row(cur, win, oy, row.cell);
    sums_row(row);
    for (int i = 0; i < n; i++) argmin_row(row, blks[i], oy);
  }
  for (int i = 0; i < n; i++) best[blks[i].b] = {blks[i].bx, blks[i].by, blks[i].least};
}

}  // namespace celv2

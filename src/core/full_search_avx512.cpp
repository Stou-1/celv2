// fs_whole_pel()'s cells by AVX-512BW's vdbpsadbw (docs/superpowers/specs/2026-11-21-full-search-speed-design.md, "The
// AVX-512 cells"): the same uint16 into the same arrays as fs_cells_row_avx2(). Intrinsics only, the TU keeps the build's
// /arch:AVX2 (as transform_avx512.cpp): no inline function from a shared header is compiled with AVX-512.
#include <immintrin.h>

#include "core/full_search.h"

namespace celv2 {

// A 128-bit lane holds one cell row's source quadruplet four times (shuffle 0x00 / 0x55: the even cells' bytes 0-3 /
// 4-7, 0xAA / 0xFF: the odd cells') and gives its SADs at 8 neighbouring offsets, the window's dwords picked by the
// immediate (0x94: 0 1 1 2 for bytes 0-3; 0xE9: 1 2 2 3 for bytes 4-7). The load at ox: cells 0, 2, 4, 6 (a lane each);
// at ox + 8: cells 1, 3, 5, 7. A cell's 8 rows add in uint16; the groups of offsets are the AVX2 form's.
void fs_cells_row_avx512(const uint8_t* cur, const uint8_t* win, int oy, uint16_t (*cell)[kFsW16]) {
  for (int cy = 0; cy < 8; cy++)
    for (int g = 0; g < 17; g++) {
      const int ox = g < 16 ? g * 8 : kFsN - 8;
      __m512i a0 = _mm512_setzero_si512(), a1 = a0;
      for (int i = 0; i < 8; i++) {
        const __m512i c = _mm512_loadu_si512(cur + (cy * 8 + i) * 64);
        const uint8_t* const r = win + (oy + cy * 8 + i) * kFsWin + ox;
        const __m512i r0 = _mm512_loadu_si512(r), r8 = _mm512_loadu_si512(r + 8);
        a0 = _mm512_add_epi16(a0, _mm512_add_epi16(_mm512_dbsad_epu8(_mm512_shuffle_epi32(c, static_cast<_MM_PERM_ENUM>(0x00)), r0, 0x94),
                                                   _mm512_dbsad_epu8(_mm512_shuffle_epi32(c, static_cast<_MM_PERM_ENUM>(0x55)), r0, 0xE9)));
        a1 = _mm512_add_epi16(a1, _mm512_add_epi16(_mm512_dbsad_epu8(_mm512_shuffle_epi32(c, static_cast<_MM_PERM_ENUM>(0xAA)), r8, 0x94),
                                                   _mm512_dbsad_epu8(_mm512_shuffle_epi32(c, static_cast<_MM_PERM_ENUM>(0xFF)), r8, 0xE9)));
      }
      uint16_t(*const row)[kFsW16] = cell + cy * 8;
      _mm_storeu_si128(reinterpret_cast<__m128i*>(row[0] + ox), _mm512_extracti32x4_epi32(a0, 0));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(row[1] + ox), _mm512_extracti32x4_epi32(a1, 0));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(row[2] + ox), _mm512_extracti32x4_epi32(a0, 1));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(row[3] + ox), _mm512_extracti32x4_epi32(a1, 1));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(row[4] + ox), _mm512_extracti32x4_epi32(a0, 2));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(row[5] + ox), _mm512_extracti32x4_epi32(a1, 2));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(row[6] + ox), _mm512_extracti32x4_epi32(a0, 3));
      _mm_storeu_si128(reinterpret_cast<__m128i*>(row[7] + ox), _mm512_extracti32x4_epi32(a1, 3));
    }
}

}  // namespace celv2

// The whole-pel part of the RD pass's full search (CELV2_WIDE W2, rd_pass.cpp's full_search()), a row of offsets at a
// time (docs/superpowers/specs/2026-11-21-full-search-speed-design.md, step 1): the 8x8 cells' SADs by mpsadbw, every
// larger shape from two of the next smaller, the least by vector. The same integers as the old tables.
#pragma once
#include <cstdint>

namespace celv2 {

constexpr int kFsReach = 64, kFsN = 2 * kFsReach + 1, kFsWin = 64 + 2 * kFsReach;
constexpr int kFsW16 = 144;  // a row's 129 offsets padded to 9 vectors of 16 uint16

struct FsBlock { int ex, ey; bool on; };        // the engine's whole-pel MV (0, 0 without one); searched or not
struct FsBest { int bx, by; uint32_t least; };  // whole pel; least = SAD + penalty there

// cur: 64 x 64, stride 64, 32-aligned. win: kFsWin rows of kFsWin bytes and 32 readable bytes after the last.
// blocks and best: kSbBlocks each (gpu/sb_blocks.h order); best of a block not searched is {0, 0, UINT32_MAX}.
void fs_whole_pel(const uint8_t* cur, const uint8_t* win, const FsBlock* blocks, FsBest* best);

// The 64 cells' SADs at window row oy, offsets 0..128 into cell[c][ox] (the pads past 128 not written): AVX2's mpsadbw,
// or AVX-512BW's vdbpsadbw (full_search_avx512.cpp; only where simd_avx512()), the same values. fs_whole_pel() takes
// the second where simd_avx512() holds (CELV2_SIMD=avx2 turns it off).
void fs_cells_row_avx2(const uint8_t* cur, const uint8_t* win, int oy, uint16_t (*cell)[kFsW16]);
void fs_cells_row_avx512(const uint8_t* cur, const uint8_t* win, int oy, uint16_t (*cell)[kFsW16]);

// Rows whose uint16 least saturated and were done again in 32 bits, on this thread (the tests assert it ran).
extern thread_local long long g_fs_fallbacks;

}  // namespace celv2

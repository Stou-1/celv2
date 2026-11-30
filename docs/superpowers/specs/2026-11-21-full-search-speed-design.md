# `full_search()` faster, the same bytes: design (2026-11-21)

Status: design, by the design session, for the working session. **Nothing built in the encoder.** A one-file probe
outside the repo holds both forms of the search and was run (one thread, a few seconds): the new forms give the
old one's integers on every block it compared, and the times below marked "probe" are its. Everything else is an
estimate. Not reviewed.
Added 2026-11-21, on the working session's request: `predict_chroma()` (its own section below), with a second
probe (`pc_bench.cpp`, the same folder).

This is S1 of docs/superpowers/specs/2026-11-18-speed-payback-design.md (S1ab, S1c, S1d) in detail. That design's
S0 measured the function's four parts; its estimate (the function down to a third) is replaced by the probe's.
Line numbers are those of wt-newdef, merge/newdef at 80b22ce (the new default).

## Why

`CELV2_PROFILE=1`, 120 frames, `--refs 7` (celv2-bench\1b2\bd120\adapt_*.err), the stage `alt w` without the
transforms, quantizing and chroma under it:

| Run | CPU a frame | `alt w` | Share |
|---|---|---|---|
| ab, q100 | 82.0 s | 37.9 s | 46.2% |
| yo, q130 | 150.0 s | 85.8 s | 57.2% |
| md, q160 | 138.2 s | 82.9 s | 60.0% |

`alt w` is kind `w`'s second run of the RD pass (rd_pass.cpp:1344-1354). `full_search()` (1151-1220) was 2152 of
that run's 2280 CPU-s in S0 (94%); the rest is the pass's own work. The share does not move with q: the search
reads no quantizer.

## The function as it is

For a 64x64 superblock and each reference (5.45 of 7 on average, S0's counts): a 192x192 window is copied, then

| Part | What | S0, 24 CPUs busy | Probe, one thread |
|---|---|---|---|
| A, cells | 64 cells x 16641 whole-pel offsets, a `psadbw` on 8 bytes a row | 45.2% | 11.3 ms |
| B, sums | each of 169 blocks: its cells' arrays added from the 8x8 cells (640 arrays of 16641) | 22.2% | 1.0 ms |
| C, least | each block: the least of sum + `kMePenalty` x L1 distance from the engine's MV, in the order of k | 22.8% | 4.9 ms |
| D, sub-pel | each block: 17 `predict()` and scalar SADs (8 half pels, 8 quarter pels) | 9.5% | 2.0 ms |
| The window's copy | `Plane::at()` a sample | 0.4% | not timed |

169 blocks: the 85 squares (64 to 8) and the 84 halves with both sides at least 8. A unit below is one superblock
and one reference: 19.4 ms in the probe (17.3-19.4 over its runs). B is a larger share under load than alone: it
walks a 2.1 MB table 640 times.

## The probe

`fs_bench.cpp` (side-session notes, folder full-search-speed-2026-11-21; built with the encoder's flags, `/O2
/arch:AVX2`, MSVC 14.51; Xeon 658X, one CPU of the upper 24, the machine in use): parts A to D copied from 80b22ce,
the forms of steps 1 and 2 below, and two other cell kernels. Inputs: a 448x448 reference (a smooth texture with
noise; two-valued noise 0/3; noise 0/255; a source of 255 against a reference near 0), the source the reference
moved by a field of small motions, superblocks at the plane's edges too, engine MVs within 12 pels, past the reach
(90) and at int16's extreme (4096), a tenth of the blocks not eligible.

- **Equal:** 4544 blocks compared, whole-pel `(bx, by, least)` and the final `(qx, qy, SAD)` after the sub-pel
  steps: 0 different. The uint16 fallback (below) ran 1935 times.
- **Times** (the least of 7 runs of each part on one unit, two processes):

| ms a unit | A | B | C | A to C | D | all |
|---|---|---|---|---|---|---|
| as it is | 10.9-11.5 | 1.0 | 3.9-4.9 | 15.8-17.4 | 1.6-2.0 | 17.3-19.4 |
| step 1 | 0.49-0.51 | 0.10 | 0.27-0.29 | 0.86-0.88 | (1.6-2.0) | 2.5-2.9 |
| steps 1 and 2 | | | | 0.86-0.88 | 0.18-0.25 | 1.05-1.11 |

- Other cell kernels, an offset at a time: `_mm256_sad_epu8` (4 cells an instruction) 1.33-1.37 ms;
  `_mm512_sad_epu8` (8 cells) 0.62-0.64. Both slower than step 1's 0.48-0.53.
- The cells by rows with AVX-512BW's `_mm512_dbsad_epu8` (8 offsets of 4 cells an instruction): **0.36-0.38 ms**,
  every cell equal to the AVX2 rows'. 1.35 to 1.4 times the AVX2 form, on this CPU.
- D's unit above has one coherent motion. Over all the probe's units, the noise kinds included, step 2 predicts
  48.8% of the samples the old form does.

## Design

Two steps, each one commit with the same bytes, on the build's own instruction set (`/arch:AVX2` for every file,
CMakeLists.txt:8): AVX2 with SSE4.1's `mpsadbw` and `phminposuw`. That is the baseline and the whole of steps 1
and 2. An AVX-512 kernel for the cells, dispatched, comes after them as its own commit ("The AVX-512 cells").

### Step 1: the whole-pel search a row of offsets at a time (A, B, C)

New file src/core/full_search.{h,cpp}, so the test can call it:

```cpp
namespace celv2 {
constexpr int kFsReach = 64, kFsN = 2 * kFsReach + 1, kFsWin = 64 + 2 * kFsReach;
struct FsBlock { int ex, ey; bool on; };          // the engine's whole-pel MV (0, 0 without one); searched or not
struct FsBest { int bx, by; uint32_t least; };    // whole pel; least = SAD + penalty there
// cur: 64 x 64, stride 64, 32-aligned. win: kFsWin rows of kFsWin bytes and 32 readable bytes after the last.
void fs_whole_pel(const uint8_t* cur, const uint8_t* win, const FsBlock* blocks, FsBest* best);  // kSbBlocks each
}
```

`full_search()` keeps the source's copy, the window's copy, the loop over references, the sub-pel steps and `out`.
The window is copied a row at a time (`memcpy` where the row lies inside the plane, `at()` at the edges).

The offsets are walked by row: for `oy` = 0..128, the row's 129 offsets `ox` of every table, then the next row.
Nothing of 16641 entries is kept; a row's tables are about 55 kB and stay in the cache.

- **A, the cells of a row.** For each cell row `cy` and each group of 8 offsets (`ox` = 0, 8, ..., 120, then 121:
  the last group overlaps and writes the same values again), over the cells' 8 pixel rows:
  - loads: the source row's 64 bytes as two registers (cells 0-3 and 4-7, two cells a 128-bit lane); the window
    row at `ox`, `ox + 8`, `ox + 32` and `ox + 40`;
  - `_mm256_mpsadbw_epu8(window, source, imm)` gives, a lane, 8 neighbouring offsets' SADs of 4 bytes. The load at
    `ox` with the first source register: immediates 0b000000 (source bytes 0-3) and 0b101101 (bytes 4-7, the
    window from byte 4) added are a pixel row's 8 SADs of cell 0 (lane 0) and cell 2 (lane 1). The load at
    `ox + 8` with 0b010010 and 0b111111: cells 1 and 3. The second source register with the loads at `ox + 32`
    and `ox + 40`: cells 4 and 6, 5 and 7;
  - the 8 pixel rows are added in uint16 and stored, 8 uint16 a cell, into `cell[c][ox..ox + 7]`.
  A load reads up to 2 bytes past a window row, hence the 32 bytes after the last.
- **B, the sums of a row.** Each larger shape is two of the next smaller, added over the row: 16x8 and 8x16 from
  two cells, 16x16 from two 16x8 (uint16); 32x16 and 16x32 from two 16x16, 32x32 from two 32x16, 64x32 and 32x64
  from two 32x32, 64x64 from two 64x32 (uint32). 105 row additions in place of 640 table additions.
- **C, the least.** A block keeps `(least, bx, by)`. For a row: the least over `ox` of `table[ox] + colpen[ox]`,
  `colpen[ox]` = `kMePenalty * abs(ox - 64 - ex)`; then `j` = that + `kMePenalty * abs(oy - 64 - ey)`; if
  `j < least`, the first `ox` that has the row's least is found (compare and mask) and the block takes it.
  - uint16 tables: `_mm256_adds_epu16`, `_mm256_min_epu16`, `_mm_minpos_epu16`. A row whose least comes out as
    65535 may have saturated: that row is done again in 32 bits, an offset at a time.
  - uint32 tables: `_mm256_add_epi32`, `_mm256_min_epu32`.
  - Entries past offset 128 (the rows are padded to 144 and 136) carry a penalty of 65535 and 2^30.

### Step 2: the sub-pel steps by cells (D)

A trial's SAD is the sum of its 8x8 cells' SADs, and a cell's SAD at a quarter-pel MV does not depend on the block
asking. So, per superblock and reference:

- a map from `(qx, qy)` to 64 cell SADs (uint16) and a 64-bit mask of the cells it holds;
- the blocks are refined largest first; a trial whose cells are all held costs no prediction; else `predict()`
  runs on the block as today and its cells' SADs (`psadbw`) are stored;
- the whole-pel SAD is not predicted: it is `least - kMePenalty * (abs(bx - ex) + abs(by - ey))` from step 1.

`predict()` is not changed. The steps, their order and their comparisons are each block's own, as today.

### Why the bytes are the same

1. **Cells.** Integer sums of absolute differences. `mpsadbw`'s results are at most 4 x 255; a cell's 16 of them
   at most 16320, in uint16 without wrap. The same numbers as `psadbw`'s.
2. **Sums.** 16x16 is at most 65280 (uint16); everything above is uint32 (64x64: 1,044,480).
3. **The penalty.** `kMePenalty * (abs(dx - ex) + abs(dy - ey))` split into its column and row terms; `ex`, `ey`
   computed as today (`ref_mv / 8`, 0 without an own MV). `abs(dx - ex)` is at most 64 + 4096, the column term at
   most 16,640, `j` at most 1,077,760: under 2^21, so 32 bits hold what the int64 holds.
4. **Saturation.** A uint16 result under 65535 is exact; 65535 sends the row to the 32-bit loop.
5. **The order of ties.** Today: k = oy x 129 + ox ascending, `j < least`: the least `j`, and of equal ones the
   least k. New: rows ascending, a later row replaces only with `<`; inside a row the first `ox` of the row's
   least; the row's own penalty is the same for all its offsets, so it does not change which is first. Pad entries
   cannot be the least unless every real entry saturated, and then the 32-bit loop reads 129 offsets only.
6. **Blocks not searched** (`min(w, h) < 8` or no inter cost) keep `kNoMv`, as today.
7. **Sub-pel.** `predict()` gives `subpel_px()` of each sample (its comment, and its two paths by `inside`), so a
   block's prediction restricted to a cell is the cell's own, and integer SADs add. At phase 0 it returns the
   reference's sample ((128 x 128 x p + 8192) >> 14 = p) under the same clamps as the window's copy, so the first
   SAD equals the table's. The blocks' order changes; no block reads another's result, only cell SADs that are the
   same whoever computed them.

## The options asked for

Shares: `alt w` 46-60% of the encoder's CPU, `full_search()` 94% of it. "Stage" is `full_search()`.

| Option | The stage | The encoder's CPU | Effort | Risk |
|---|---|---|---|---|
| a1. AVX2 cells (`mpsadbw`) | A down 22 times (probe) | with b: below | in step 1 | low: integers, one path |
| a2. AVX-512BW cells, dispatched (`vdbpsadbw`) | A after step 1: 0.48-0.53 to 0.36-0.38 ms (probe); the unit after all steps down 7-12% | about -0.4% of today's, 1% of what is left | one kernel of 25 lines in its own file, the dispatch that exists, a test | low; a second path to keep equal |
| a3. AVX-512 for B, C and `predict_chroma` | twice the width on 0.37 ms and on 0.65 ns a sample | under 0.5% | three more kernels | not taken |
| b1. rows, sums from smaller shapes, vector least | A to C 15.8-17.4 to 0.87 ms (probe); the function -85% | **-37% (ab) to -48% (md)** | step 1: about 250 lines and the test | low |
| b2. sub-pel by cells | D 1.6-2.0 to 0.2-1.0 ms (by how coherent the MVs are); the function -90 to -94% with b1 | a further 2 to 5 points: **-39 to -53%** in all | step 2: about 80 lines | low; the gain depends on the content |
| b3. bounds that skip offsets (successive elimination) | at most half of what step 1 leaves of A to C | under 2% | large, data dependent | not taken |
| c. whole-pel search on the Vulkan engine | removes at most what steps 1 and 2 leave of A to C: 4-5% of the stage | at most 2-3% | a kernel, its buffers and readback, a CPU fallback, both GPUs | **later** (the user, 11-21). Not designed here; 11-18's rule (only if the function stays above 15% of what is left) would not start it: 4-12% |

Encoder numbers: share x 0.94 x the stage's fall, e.g. md step 1: 0.600 x 0.94 x 0.855. Under load the old B is
heavier than in the probe, so the stage's fall is not smaller there.

Reuse across overlapping windows: none exists. Neighbouring superblocks' windows overlap, but a cell's SAD is its
own source cell against the window.

## `predict_chroma()` (the chroma stage)

rd_pass.cpp:383-405, called by `chroma_pred()` (613-616) for both planes of every inter trial with chroma, and for
the halves of `split_chroma()`. The stage `chroma` (a `HotScope`; the transforms and quantizing inside it count
as chroma) is 22.7% (ab), 23.9% (yo) and 19.6% (md) of the encoder's CPU in the runs above.

**As it is.** Scalar: for each of `h + 7` rows and each sample, 8 taps, each read through `std::clamp` on the
column; then 8 taps down, `(v + 8192) >> 14`, clamped. The taps are AVM's `av2_sub_pel_filters_8` (a side over 4)
or `av2_sub_pel_filters_4`, 16 phases, 8 entries each (`taps` is 8 for both).

**The new form** (the same signature; the function is the rd pass's own, no new file):

- *Taps 1 to 6 only.* Entries 0 and 7 are 0 at every phase of both tables, so rows 0 and `h + 6` and the columns
  under those taps are not read.
- *The clamp only where a tap leaves the plane.* `inside` = `ix >= 0 && ix + w + 7 <= r.w` (`ix` = the first tap's
  column, as today): then the row is read in place. Else each row's `w + 8` samples are copied once through the
  clamp into a small buffer and the same code reads that. The row's index is clamped a row, as today. A vector
  load never reads past the last column the scalar form reads (`ix + w + 6`).
- *Horizontal sums in 16 bits.* `t = sum(tx[k] * p) - 16384` by `mullo_epi16` and `add_epi16`. The sum itself lies
  in [-7140, 39780] (from the tables: the tap sums by sign, times 255), so `t` lies in [-23524, 23396], inside
  int16, and wrapping 16-bit arithmetic gives it exactly.
- *Vertical sums by `madd_epi16`* on rows interleaved in pairs (taps 1-2, 3-4, 5-6), in int32:
  `sum(ty[k] * (t[k] + 16384))` = `sum(ty[k] * t[k]) + 16384 * 128`, every kernel summing to 128. Then
  `+ 8192`, `>> 14` (arithmetic) and the two saturating packs, which are the clamp to 0..255.
- *By width:* 16 and 32: 16 columns a 256-bit register; 8: a 128-bit one; 4: a 128-bit one with 4-byte loads;
  2 (`split_chroma()`'s halves): the scalar loops, taps 1 to 6.

**Why the bytes are the same.** Every sample is the same integer: the same products, added in another order,
with no overflow (the bounds above, int32 below); the same rounding; the same clamp. What the form rests on is
checked once a process beside `check_predict_chroma()`: each kernel of the two tables sums to 128, has entries 0
and 7 at 0, and gives sums inside the bounds; else `std::logic_error`, as that check throws.
**`check_predict_chroma()` stays as it is** and still compares the function with `predict()` at the quarter
phases.

**Probe** (`pc_bench.cpp`): the old function copied (with AVM v1.0.0's two tables) against the new, every size
of 2, 4, 8, 16, 32 by the same, all 256 phases, planes of noise, of 0/255 and of 255, blocks inside and at every
edge and corner with MVs up to 400 samples past it: **115,200 blocks (96,000 at the edges), 0 different.** Times,
blocks inside the plane, ns a sample, the least of 7, two runs:

| Chroma block | old | new | ratio |
|---|---|---|---|
| 2 wide | 44-67 | 23-33 | 2 |
| 4x4, 4x8 | 26-37 | 3.0-5.1 | 7 |
| 8x4, 8x8, 8x16 | 21-34 | 1.7-2.6 | 13 |
| 16x8, 16x16, 16x32 | 18-24 | 0.9-1.2 | 19-21 |
| 32x16, 32x32 | 17-20 | 0.6-0.7 | 27 |

Over the ten luma shapes of 8 or more a side, each with the same area: 12 to 14 times.

**Its share of the stage: not measured on the new default.** 11-18 has the sampler's 15.3% of all CPU for
`predict_chroma` beside the stage's 15.5% (S1, a53bd16): nearly all of it. It agrees with the profile above: yo's
835 M chroma calls take 5.2 us each, and two planes of an 8x8 or a 16x8 chroma block at the probe's 20-25 ns a
sample are 3 to 6 us. To measure: the sampler's share again on the new default; or simply the stage before and
after this change. `CELV2_RD_TIMES`' `InterPred` holds luma's `predict()` too (rd_pass.cpp:575 and 597) and is
off under load (11-18), so it only bounds it.

**Expected** (estimates): if `predict_chroma` is nine tenths of the stage and falls 12 times, the stage falls by
82%, the encoder's CPU by **16 (md) to 20 (yo) points** of today's; if it is 60% of the stage, 11 to 13.

**Tests:** the probe's comparison as a unit test (the old function copied into the test, the function declared
in rd_pass.h for it); mutations that must fail it: the bias 16383; `inside` with `+ 8`; the rounding 8191; taps
0 to 5. The bytes and `ctest` as below.

## The AVX-512 cells (a2)

After steps 1 and 2. Only part A gets a second kernel: it is half of what is left of the search, and the one part
where 512 bits bring an instruction the 256-bit set lacks.

- `_mm512_dbsad_epu8(source, window, imm)`: a 128-bit lane gives 8 neighbouring offsets' SADs of one 4-byte
  source quadruplet held four times in the lane (`_mm512_shuffle_epi32` of the source row: 0x00, 0x55 for the even
  cells' two quadruplets, 0xAA, 0xFF for the odd cells'). The window's dwords are picked by `imm`: 0x94 (dwords
  0 1 1 2) for a cell row's bytes 0-3, 0xE9 (1 2 2 3) for bytes 4-7. With the window loaded at `ox` the four lanes
  are cells 0, 2, 4, 6; at `ox + 8`, cells 1, 3, 5, 7. Four instructions a pixel row and group of 8 offsets, where
  the AVX2 form has eight. The sums, the stores (a lane a cell) and the groups are the AVX2 form's.
- In its own file, src/core/full_search_avx512.cpp, as transform_avx512.cpp: intrinsics only, the file built with
  `/arch:AVX2` like the rest, no shared inline code. Chosen by `simd_avx512()` (transform.h: AVX512F, BW, VL and
  the OS's state; `CELV2_SIMD=avx2` turns it off), once.
- The same bytes: the kernel writes the same uint16 into the same arrays; B, C and D do not know which filled
  them. The probe's `cells_row_avx512`: 0 of a unit's 1,065,024 cells different.
- Expected: the unit after steps 1 and 2 (1.05-1.9 ms) less 0.13-0.15: 7-12% of what is left of
  `full_search()`, about 0.4% of today's CPU (md), 1% of the CPU after the other changes. On machines with
  AVX-512 only. It is in because it was asked for and is small; it can be left out at no other cost.
- AVX-512 for the sums, the least and `predict_chroma` (a3): not taken. They are 0.37 ms of the unit and 0.65 ns a
  sample at 32 wide; twice the width cannot bring half a percent.

## Build order

1. **Step 1** (b1 with a1). Expected: `alt w` to about a sixth, the encoder's CPU -37% to -48%.
2. **`predict_chroma()`**. Small and on its own; expected 16 to 20 points of today's CPU.
3. **Step 2** (b2). Expected: `full_search()` to 6-10% of today's.
4. **The AVX-512 cells** (a2). Expected: about 1% of what is left.
5. Stop. In all, by the shares above: about -58% (ab) to -69% (yo), estimates. Then quantizing (5-18% of today's)
   and what is left of chroma are the largest parts; 11-18's S2 (the chroma memo) is judged again after 2.

The whole-pel search on the GPU: later, by the user's decision of 11-21; no part of it is designed here.

`predict()` could take `predict_chroma()`'s new arithmetic (its taps are the 8-tap table's quarter phases, which
is what `check_predict_chroma()` states). Exact; not in this: after step 2 its calls in `full_search()` are few,
and its share elsewhere is not measured.

Before step 1, if S0's part counters are not in the tree: a profile stage for `full_search()` alone, so `alt w`'s
split is read, not assumed.

## The commits

Four, in the build order, each with its unit test and the md and yo byte check before the next. No date: the
speed run may wait for them (the user, 11-21).

| | Commit | From the probe | Size | Expected, of today's CPU |
|---|---|---|---|---|
| 1 | Step 1: `fs_whole_pel()` and the window's copy by rows | `cells_row_avx2`, `sums_row`, `argmin_row`, `new_search` (fs_bench.cpp) | about 250 lines and test 1 | -37 to -48% |
| 2 | `predict_chroma()` | `predict_chroma_new` (pc_bench.cpp) | about 90 lines and its test | -16 to -20 points |
| 3 | Step 2: the sub-pel steps by cells | `refine_memo` (fs_bench.cpp) | about 80 lines and tests 2, 3 | -2 to -5 points |
| 4 | The AVX-512 cells, dispatched | `cells_row_avx512` (fs_bench.cpp) | about 40 lines and test 8 | about -0.4 |

- The probes' functions are the code: they gave the old integers on every block compared, so moving them in is
  the work, not writing them again. Their inputs are the unit tests' inputs.
- 1 and 2 are nearly all of the gain: together about -56% (ab) to -66% (yo). 3 is the only one whose gain depends
  on the content.

## Tests

1. **`test_full_search`, whole pel** (step 1): the old loops (80b22ce's A, B, C, copied into the test) against
   `fs_whole_pel()`: `(bx, by, least)` of every searched block. Inputs as the probe's: the four kinds, the three
   MV ranges, blocks switched off, windows from the plane's corners. The test asserts that the 32-bit fallback
   ran. A few seconds.
2. **`full_search()` whole** (step 2): the old function kept in rd_pass.cpp as `full_search_old()` for the test,
   `out` equal, on planes: superblocks at the right and bottom edges (1080 is not a multiple of 64) and best MVs
   that point outside the plane.
3. **`predict()` by cells**: a block's prediction equals each of its cells' own, the 16 phases, inside and at the
   edges. The property step 2 rests on.
4. **Real windows:** `CELV2_TEST_Y4M=<file>` (md, yo): frames 0 and 1, and 0 and 8, as source and reference,
   every superblock, tests 1 and 2. Unset: skipped with a line.
5. **Mutations**, each must fail a test: `<=` for `<` between rows; the last equal offset for the first; the
   fallback removed; the pads' penalty 0; 32x16 kept in uint16; the map keyed by `qx` alone.
6. **Bytes:** md and yo, q130, 33 frames, the command of the reference runs: the output's md5 against
   <home>\celv2-bench\newdef\celv2enc_newdef.exe's, after each of the three changes. If the machine
   allows, md at `--refs 4` too (fewer references than `kRefs`).
7. `ctest` as it stands.
8. **The AVX-512 cells** (commit 4): where `simd_avx512()` holds, every row of test 1's inputs by both kernels,
   the 64 arrays equal; and the bytes of md with `CELV2_SIMD=avx2` and without, both the reference's md5.

## Speed

- Now, under the CPU limit: S1-style, 33 frames, q130, `CELV2_PROFILE=1`, the old and the new binary
  alternating, 3 rounds, medians: CPU a frame, `alt w`, `chroma`, fps. After each of the three
  changes.
- The real run: alone on all 48 CPUs, when the user starts it, the same pairs.
- Reported beside: `full_search()`'s own stage, and for step 2 the samples predicted against 17 x the blocks'
  samples (the probe's 48.8%).

## Open

1. `full_search()`'s 94% of `alt w` is S0's (11-18, S1); the new default was not split.
2. The probe is one thread on a machine in use. S0's split under 24 busy CPUs differs (B 22% against the probe's
   5%), so the encoder's numbers are estimates until step 1 is measured.
3. Step 2's gain on real content is not measured (12% of the samples with one motion, 49% over the probe's mix).
4. `mpsadbw` and `vdbpsadbw` on other CPUs (AMD, Intel's small cores) were not timed: one machine, a Xeon 658X.
   The bytes do not depend on it; the AVX-512 kernel's 1.35 to 1.4 times may be more or less elsewhere.
5. `predict_chroma`'s share of the chroma stage on the new default, and which chroma sizes the pass asks for
   (the 12 to 14 times assumes equal areas).
6. The column penalties are tables of 832 bytes a block (140 kB a reference) in the probe. Computed in the loop
   (subtract, `abs`, shift) they need no table; the implementer's choice by time.

## Not in this (they change the bytes: a BD gate each, 11-18's S4)

- A smaller reach (48, 32), or a reach by frame size or by the engine's MV.
- A coarse pass (every second pel or a pyramid) and a fine one around it.
- Fewer references searched; the search only where the first pass's cost is high, or only for the sizes kind `w`
  wins with (its tree was coded for 3.9% of the superblocks in S0).
- Ends before the last offset or the last sub-pel step; SADs of every second row; SATD.

Exact, and not in this: `predict()` in 16-bit sums, the whole-pel search on the GPU (later), AVX-512 beyond the
cells, the chroma memo.

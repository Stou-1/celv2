# Kind `w`'s full search on the GPU, the same bytes: design (2026-11-22)

Status: design, by a design session, for a later working session. **Nothing built, nothing run** (no builds, no
encodes: the machine runs BD batches, and 11-24 06:43-12:00 belongs to the speed run). Every time below is an
estimate with its arithmetic shown. Not reviewed.

The CPU form this starts from is t12/fs-speed (worktree wt-fs: 55b9489 `fs_whole_pel()`, 91e8bba
`predict_chroma()` AVX2, dde1b39 sub-pel by cells, 6831fab AVX-512 cells; design
docs/superpowers/specs/2026-11-21-full-search-speed-design.md, which left the GPU "later, no date"). Line numbers
are feat/intra-rd at 06ec70f unless named.

## Summary

- The GPU takes `full_search()` for kind `w` whole: the 8x8-cell SADs over 129 x 129 whole-pel offsets, the block
  sums, the least with the engine's MV charge, and the half and quarter steps. Its output is the 4.7 kB array that
  `full_search()` writes today (`kSbBlocks x kRefs x 2` int16, 1/8 pel, `kNoMv` for none).
- It runs inside the Vulkan engine's per-row batch, right after `finalize`, where the source, the references (with
  their quarter-pel phases) and the engine's per-block MVs are already on the device. Nothing new is uploaded.
- The RD pass's kind `w` run takes that array instead of calling `full_search()`; everything after it is unchanged.
  Any reason the GPU did not fill it (no GPU, a failure, auto's choice) leaves the CPU path as it is today.
- Same bytes by construction: integers only, no atomics, no floats; the CPU's tie order is a lexicographic minimum
  that the GPU computes exactly; the sub-pel samples are `predict()`'s, **not** `Plane::at_q()`'s (they differ
  outside the plane, see "Proof", 6).
- Estimate, 1080p, `--refs 7`: the CPU path after t12 is **about 3 to 6 CPU-s a frame (about 15-30% of today's
  CPU)**; on the RTX 5090 the GPU form is **about 25-45 ms a frame**. On the Arc Pro B50 about 250-400 ms a frame,
  which is likely slower than leaving it on the CPU there: an auto choice decides, as for C17.
- Step 0 measures the CPU share first. 11-18's rule (the GPU only if the function stays above 15% of what is
  left) decides whether steps 1-5 are built.

## 1. Where the search sits, and what the GPU takes

### The frame's flow today

`Pipeline::code()` (pipeline.cpp:164):

1. `launch()`: `VulkanEngine::launch()` (vk_engine.cpp:464) uploads the source (or uses the one `prepare()`
   uploaded) and any reference not already held under its key (`RefSlot`, with its 16 quarter-pel phase planes in
   layout '1', the 4 half-pel ones in 'B', none in 'A'); runs the motion search pyramid; then, **a batch per
   superblock row**: `intra` (if not prepared), `costs`, `finalize` into `m.out` (one `SbOut` a superblock), and the
   copy of the row's `SbOut`s to `host_out`. `row_done[r]` is that batch's value.
2. `collect()` (pipeline.cpp:289): RD workers take superblocks in raster order as rows are published
   (`engine_collect` converts `SbOut` to `SbDecision::cands`, sb_out.h, decision_map.cpp:80-104). Each runs
   `rd_pass_sb()` (rd_pass.cpp:1261): the first tree, `--intra64-alt`, then the `--alt` kinds in order `w p q l`.
   Kind `w` is `run(pa, 'w')` (1337-1352): `full_search(s, rp, sb_x, sb_y, sb.cands, wmv)` (1148-1215), then a
   second `Pass::square()` with `wmv`.
3. The coder codes rows as the collector publishes them.

`full_search()` needs, per superblock: the source's 64x64 (`s.at()`, clamped to `pw x ph`); each reference's
192x192 window (`refs[r].at()`, the same clamp); per block `b` and reference `r` the engine's single-reference MV
(`cands[b].ref_mv_col/row[r]`, 1/8 pel) and whether it has one (`ref_cost[r] != UINT32_MAX`); the block's
eligibility (`min(w, h) >= 8 && inter_cost != INT64_MAX`).

All of these are on the device after `finalize` of the row: the source plane, the reference planes (the same
`f.y` bytes, the same `stride`, `pw`, `ph`: vk_engine.cpp:396 against rd_pass.cpp:1269), and in `m.out` the
`SbOut` fields `c_rmvx/c_rmvy[7][169]` (quarter pel), `c_rcost[7][169]`, `c_inter_cost[169]`, from which the host's
`cands` are made by a copy.

### With the GPU

The row batch becomes: `intra`, `costs`, `finalize`, **`fs_cells`, `fs_rows`, `fs_refine`**, copy `SbOut`s and
**the row's fs outputs** to the host. One batch, one `row_done[r]`: `collect()` waits as today.
`engine_collect` sets `SbDecision::w_mv` (new: `const int16_t*`, null = the CPU searches) to the superblock's
array in the host buffer, as `rd_slots` points into the C17 host slots. In `run()`:

```cpp
if (pa.full_search && !p.full_search && wmv.empty()) {
  if (sb.w_mv) wmv.assign(sb.w_mv, sb.w_mv + kSbBlocks * BlockCandidates::kRefs * 2);  // the GPU's
  else full_search(s, rp, sb_x, sb_y, sb.cands, wmv);
}
```

`CELV2_WIDE` W2's own `full_search()` (1270, into `sb.wide_mv`) is not touched: the GPU path is off under any
`CELV2_WIDE`, as C17's is.

### The kernels (Slang, src/vk/shaders/, beside rd*.slang)

A **unit** is one superblock and one reference (`r < nrefs`, `r < kRefs`). Units are dispatched in chunks of at most
64 (the scratch below; a 1080p row has 30 x up to 7 = 210, so 4 chunks).

| Kernel | Grid | Does | Writes |
|---|---|---|---|
| `fs_cells` | (unit, cell 0-63, oy 0-128); a thread does 8 or 16 neighbouring `ox` | the cell's 64 `\|cur - win\|` at each offset; `win(y, x)` = `ref.at(sb_y + y - 64, sb_x + x - 64)`; source cell in registers | `cells[unit][c][oy][ox]` uint16 (2.13 MB a unit) |
| `fs_rows` | (unit, oy); a workgroup of 160 threads, a thread an `ox` (129 active) | from its 64 cells the 105 larger shapes by pairs (as t12's B: 16x8 and 8x16 from cells, ..., 64x64 from 64x32), uint32; for each of the 169 blocks the key `(j << 8) \| ox`, `j = sum + 4*abs(ox-64-ex) + 4*abs(oy-64-ey)`; min over the row's `ox` per block (subgroup min, then shared memory) | `rowbest[unit][block][oy]` uint32 |
| `fs_refine` | (unit, block), eligible blocks only; a workgroup of 128 | whole pel: the least of `rowbest` over `oy` (below); then the two sub-pel rounds; writes the MV | `out[sb][block][ref][2]` int16 |

`fs_refine` in detail:

1. **Whole pel.** Over `oy` = 0..128 the least of `(j_row << 8) | oy` where `j_row = rowbest >> 8`; with the winning
   `oy`, `ox = rowbest[oy] & 0xFF`. `bx = ox - 64`, `by = oy - 64`, `least = j`.
2. **The centre's SAD** `now = least - 4 * (abs(bx - ex) + abs(by - ey))` (t12 step 2 uses the same identity).
3. **Two rounds**, step 2 then 1: centre `(cx, cy)`; the 8 trials in the CPU's order `i = (dy+1)*3 + (dx+1)`,
   `i != 4`; each trial's SAD = the sum over the block of `abs(cur - P(qx, qy))` (threads over samples, a reduction a
   trial); then the least SAD, the least `i` among equals; taken only if `< now`.
4. `out = (qx * 2, qy * 2)`. Ineligible blocks and references `>= nrefs` keep `kNoMv` (the buffer is filled with
   `kNoMv` at the batch's start, as `out.assign()` does).

`P(qx, qy)`, the prediction sample at block sample `(i, j)`: `Y = sb_y + y + i + (qy >> 2)`, `X = sb_x + x + j +
(qx >> 2)`, `fy = qy & 3`, `fx = qx & 3`:

- `(fy, fx) == (0, 0)`: `ref.at(Y, X)`.
- `0 <= Y < ph`, `0 <= X < pw`, and the layout holds phase `(fy, fx)` ('1': all; 'B': `fy`, `fx` even): the phase
  plane's sample at `(Y, X)`.
- Else: `subpel_px(ref, Y, X, fy, fx)` (common.slang) on the plane itself (taps clamped one by one).

### Buffers (VRAM)

| Buffer | Size | 1080p | 16K |
|---|---|---|---|
| `cells` scratch | 64 units x 64 x 16641 x 2 B | 136 MB | 136 MB |
| `rowbest` | 64 units x 169 x 129 x 4 B | 5.6 MB | 5.6 MB |
| `fs_out` (device + host, the frame) | 4732 B a superblock | 2.4 MB | 153 MB |

Allocated once by `ensure()`, beside the RD buffers, counted in the engine's VRAM budget (`kOtherPerPixel` gets
`fs_out`'s 1.2 B a pixel; the scratch is a fixed 142 MB). A failed allocation: the CPU searches, one line on stderr.

### Readback

The row's `fs_out` part (30 x 4732 B = 142 kB at 1080p) copied in the row's batch, after `fs_refine`, beside the
`SbOut` copy. No other readback.

## 2. Proof of the same bytes, and how a test checks it

1. **The same inputs.** The source and references on the device are the same `f.y` bytes with the same `stride`,
   `pw`, `ph`; `at()` clamps to `pw x ph` in both (intra_common.h:17, common.slang). The engine's MV and costs are
   read from `m.out`, the buffer the host's `cands` are copied from. The source: if `prepare()` uploaded it, the
   GPU path runs only when the prepared bytes equal `src.y` (the check C17 already makes, vk_engine.cpp:505);
   else the CPU searches that frame.
2. **The charge's centre.** The CPU: `ref_mv_col = int16(c_rmvx * 2)` (decision_map.cpp:97), `ex = own ?
   ref_mv_col / 8 : 0`, C++ division toward zero (-9 / 8 = -1). The GPU: the same, the int16 wrap written out
   (`(v << 16) >> 16`) and SPIR-V `OpSDiv`, which also truncates. `own = c_rcost[r][b] != 0xFFFFFFFF`.
3. **Eligibility.** `min(w, h) >= 8` from `sb_block_geom()` (sb_blocks.h; the shaders' copy in common.slang:357, which
   cost.slang already uses) and `c_inter_cost[b] != INT64_MAX`.
4. **Arithmetic.** A cell's SAD <= 64 x 255 = 16320 (uint16, no wrap); every larger sum in uint32 (64x64 <=
   1,044,480); `|ex| <= 4096` (int16 / 8), so each penalty term <= 4 x (64 + 4096) = 16,640 and `j <= 1,077,760 <
   2^21`. The key `(j << 8) | ox` < 2^29 fits uint32. No saturation anywhere: the GPU has no uint16 sums and so no
   fallback path (t12's 65535 rows do not exist here).
5. **The tie order.** The CPU keeps the first `k = oy * 129 + ox` with `j < least` in ascending `k`: the
   lexicographic least of `(j, oy, ox)`. `fs_rows` takes per row the least `(j, ox)` (the key's packing), `fs_refine`
   the least `(j, oy)` over rows: together the least `(j, oy, ox)`. Every key in a row is distinct (different `ox`),
   so the min reductions give one answer in any thread order.
6. **The sub-pel samples.** `predict()` (rd_pass.cpp:319-375) gives, for every sample, `subpel_px()` at the
   unclamped position with each tap's row and column clamped (its `inside` test only chooses a faster path).
   The phase planes hold `subpel_px()` at every in-plane position (subpel.slang), so they equal `predict()` there.
   **Outside the plane they do not**: `Plane::at_q()` clamps the position first and then filters, which mixes
   interior samples (e.g. `X = -1`, `fx = 2`: `predict()` reads columns 0,0,0,0,0,1,2 under the taps, `at_q()` reads
   0,0,0,0,1,2,3). So `P()` uses a phase plane only for in-plane positions and calls `subpel_px()` otherwise, in
   every layout. At phase (0, 0) `predict()`'s value is `(128 x 128 x p + 8192) >> 14 = p = at()`.
7. **The rounds.** The CPU scans the 8 trials in order `i`, replacing on `t < now`: the result is the trial with the
   least `t` (the least `i` among equals) if that `t` is below the round's starting `now`, else the centre. The GPU
   computes exactly that.
8. **The centre's SAD** equals the whole-pel SAD of the cells (the CPU's first `sad()` call), by 6 at phase 0 and
   integer sums adding in any order. t12's test 3 already checks this identity.
9. **Output.** `qx * 2` in int16; `|qx| <= 4 x 64 + 3`, no wrap. `kNoMv` exactly where the CPU leaves it.

### Tests

- **`fs_matches_cpu`** (tests/test_vk_kernels.cpp, beside `rd_scoring_matches_cpu`): planes as t12's probe (smooth
  with noise, 0/3 noise, 0/255 noise, 255 against 0), 200x136 and a size not a multiple of 64; engine MVs within 12
  pels, past the reach (90), at int16's extreme, negative non-multiples of 8 (division), no own MV; a tenth of
  blocks ineligible; superblocks at every edge and corner, sub-pel winners pointing outside the plane. On every
  Vulkan GPU, with `CELV2_VK_PHASES` = 16, B and A. Compared: `fs_whole_pel()`'s `(bx, by, least)` with `fs_refine`'s
  whole-pel step (a debug output), and the whole `out` array with `full_search()`'s. No GPU: skipped with a line.
- **`CELV2_FS_VERIFY=1`** (as `CELV2_RD_VERIFY`): `rd_pass_sb()` also runs `full_search()` and compares the arrays;
  a difference throws `std::logic_error` naming the superblock, block, reference and both MVs.
- **Faults** `CELV2_TEST_FS_FAULT` = `alloc`, `kernel`, `source`: the CPU searches, the same md5.
- **Mutations** that must fail `fs_matches_cpu`: `<=` across rows; `at_q()` in `P()`; floor division for `ex`;
  the key's `ox` dropped; the rounds' `<=`.
- **Bytes**, the reference command (gpushare/run.ps1's): `celv2enc -i g_<md|yo>.y4m --frames 33 --qindex 130
  --refs 7 --workers auto` (md: `--tune animation`); md5 md `a925c5786dc43fcfc0831f36633e79cb`, yo
  `bbfb768a95d68d1c7c19755db1f1fa7e`, the same as `<home>\celv2-bench\fs\celv2enc_fs.exe` gives.

## 3. Overlap, `CELV2_RD_SHARE`, no GPU or a weak one

- **Overlap.** The search moves off the RD workers' threads into the engine's row batches. The GPU's extra time a
  1080p row is about 1.5-2.6 ms on the 5090 (section 4 / 17 rows): the first row is published that much later, the
  rest are far ahead of the workers (a row of the RD pass is tens of ms of 44 threads). The coder is not touched.
- **`CELV2_RD_SHARE`.** Today's default (`--rd-chroma 1`) turns the share off (pipeline.cpp:241, `!cfg_.rd_chroma`):
  the 11-22 check gave md and yo the same md5 and CPU within 1% at shares 0, auto and 8
  (celv2-bench\gpushare\result.txt). So on the default the fs kernels are the only GPU work beside the engine.
  With `--rd-chroma 0` and a share: the fs kernels sit in the row batches, the RD groups after them as today;
  bytes are the same in every combination (tested: shares 0 and 8 with fs on, `--rd-chroma 0`).
- **Its own gate, not the share's.** The design leans on nothing of C17's: only the engine's row batches, which run on
  every Vulkan frame (on the default today only the engine's motion search and costs use the GPU: "decisions on
  Vulkan (RTX 5090)" in the 11-22 logs). So the fs path must not take pipeline.cpp:241's conditions: `--rd-chroma`,
  `--intra64-inter`, psy-rd and psy-trellis do not touch `full_search()` and do not turn the fs path off. Its gate is
  the fallback list below. For the share to help today's default, C17's kernels need chroma (`--rd-chroma`'s terms)
  first: a separate design, not a step of this one.
- **The switch:** `CELV2_FS_GPU` = `0` (the CPU), `1` (the GPU), `auto`. Unset: `auto` (the user's
  choice, 2026-11-23); `0` forces the CPU.
- **Auto.** `RdAuto`'s class again (pipeline.h), a second instance per GPU: its first 48 inter launches in phases
  on, off, on, off; on if both on-phases are > 3% faster, as C17's rule. When both autos are active, `RdAuto`
  starts its phases after the fs auto has picked. Expected picks: 5090 on, B50 off (section 4).
- **Fallback to the CPU, always the same bytes:** the CPU engine (`--device cpu`, no Vulkan, a GPU that failed at
  startup); a kernel that fails to build (one line, once); scratch not allocatable (one line); the prepared source
  differs; any `CELV2_WIDE`; the oracle builds; `--alt` without `w`; intra frames. Per superblock: `w_mv` null.
- **`--workers` > 1** (several engines on one GPU): each engine holds its own 142 MB scratch; the budget counts it.

## 4. Time per frame, with the arithmetic

### Today's CPU path (t12/fs-speed, all four commits)

1080p: 30 x 17 = 510 superblocks; S0's 5.45 references on average at `--refs 7`: **2780 units a frame**.

- From t12's probe (one thread, ms a unit): whole pel 0.36 (AVX-512 cells) + 0.10 (sums) + 0.27-0.29 (least)
  = 0.74-0.88 (0.88 with AVX2 cells); sub-pel by cells 0.18-1.0 (by how coherent the motion is). 0.92-1.88 ms
  a unit x 2780 = **2.6-5.2 CPU-s a frame**.
- From the measured run (spd_c4, md q130 33 frames, under load): 3463.8 CPU-s before t12, 623.2 after. Before,
  `full_search()` was 0.50-0.56 of the CPU (`alt w` 46-60% x 94%, S0) = 1730-1940 CPU-s; t12 cut the unit from
  17.3-19.4 ms to 1.0-1.9 (5-11%): 90-213 CPU-s, **14-34% of the 623**, 2.7-6.5 CPU-s a frame.

Both: about **3-6 CPU-s a frame, about 15-30% of today's CPU**. Not measured on the new default (step 0).

### RTX 5090

170 SMs x 128 lanes x 2.41 GHz = 52.4 T lane-instructions a second; 1.79 TB/s; 96 MB L2.

| Part | Work a 1080p frame | Ideal |
|---|---|---|
| `fs_cells` | 2780 x 4096 samples x 16641 offsets = 189.5 G abs-diffs, about 3 instructions each (byte extract, sub+abs, add) = 568 G | 10.8 ms |
| `fs_cells` writes + `fs_rows` reads | 2780 x 2.13 MB = 5.9 GB each way, 11.8 GB | 6.6 ms (less: the chunk's 136 MB is partly in L2) |
| `fs_rows` | 2780 x 16641 offsets x about 850 (64 loads, 105 adds, 169 x (charge, pack, min)) = 39 G | 0.75 ms |
| `fs_refine` | 2780 x 40,960 samples of the 169 blocks x 16 trials = 1.8 G samples x about 6 = 11 G | 0.2 ms + its latency |
| All | | about 18 ms |

At 40-70% of the ideal: **about 25-45 ms a 1080p frame**, against 3-6 CPU-s. 4K: x4 (100-180 ms). 16K (240 x 135 =
32,400 superblocks, x63.5): 1.6-2.9 s a frame on the GPU against 170-410 CPU-s; layout 'B' adds `subpel_px()` for
the quarter-pel trials (half of the 16, about 36 multiply-adds a sample): about +0.1-0.2 s.

### What it would give

- CPU: minus the search, **about -15 to -30% of today's CPU a frame** (step 0 measures the share; step 5 the result).
- fps: less. C17 share 8 on the 5090 cut the CPU by 59% for +14% fps (S1, the old default): the frame's wall is
  not the CPU's sum. By that ratio, about **+4 to +8% fps**; measured in step 5, alone on the machine.

### Risks

| Risk | Size | Answer |
|---|---|---|
| Arc Pro B50 | 2048 lanes x 2.6 GHz = 5.3 T/s (10x less), 224 GB/s (8x less): **about 250-400 ms a 1080p frame**, beside an engine that already held S1 to 2.25 fps at share 0 | auto; expected off |
| VRAM | 142 MB fixed + 1.2 B a pixel; 16K: +153 MB for `fs_out` | in the budget; refused: the CPU |
| 16K | 1.6-2.9 s of GPU a frame; one dispatch is a chunk of 64 units (about 4 G abs-diffs, a few ms), far from Windows' 2 s TDR | chunks |
| Host RAM | `fs_out` host buffer 153 MB at 16K (the `SbOut`s are 780 MB there) | `ensure()`, as `host_out` |
| Row latency | +1.5-2.6 ms a row on the 5090, about 20 ms on the B50 | inside auto's measure |
| The 15% rule | if step 0 finds the search under 15% of what is left, 11-18's rule says no GPU | step 0 decides |

## 5. Steps

Base: t12/fs-speed merged (it holds `fs_whole_pel()` and `full_search_old()` the tests compare against). Each step one
commit, its test, then the md and yo bytes (section 2's command and md5s) before the next. Builds and encodes only
when the machine allows (never 11-24 06:43-12:00).

| Step | What | Test | Bytes check | Time |
|---|---|---|---|---|
| 0 | Measure, no code: `CELV2_PROFILE=1` md and yo 33f q130 on celv2enc_fs.exe, `alt w` and a `full_search()` stage | - | (the run's md5 = the references) | 2 encodes, ~15 min machine |
| 1 | `SbDecision::w_mv` and `run()`'s use of it; `CELV2_FS_VERIFY` | unit: `w_mv` = `full_search()`'s own array gives the same pass; a changed MV changes it (it is read) | md, yo: unchanged (nothing fills it) | 1-2 h |
| 2 | `fs_cells`, `fs_rows`, `fs_refine`'s whole-pel step, with a debug output | `fs_matches_cpu`, whole pel, both GPUs; its mutations | - (not wired) | 4-6 h |
| 3 | `fs_refine`'s rounds and `P()` | `fs_matches_cpu`, whole array, layouts 16/B/A; mutations (`at_q()`, `<=`) | - | 3-4 h |
| 4 | Wiring: buffers, row batch, readback, `engine_collect`, `CELV2_FS_GPU=0/1`, fallbacks, faults | `ctest`; fault md5s | md, yo with `CELV2_FS_GPU=1 CELV2_FS_VERIFY=1`; `--workers 1`; `--device vulkan2`; `CELV2_VK_PHASES=A`; `--rd-chroma 0` x shares 0, 8 | 3-4 h + ~10 encodes |
| 5 | `CELV2_FS_GPU=auto` (the second `RdAuto`), then speed | `rd_auto_phases`-style unit test | md, yo at auto | 2 h + the speed run (alone, on the user's go) |

Speed in step 5: the S1-style pairs (fs on / off alternating, 3 rounds, medians), CPU a frame, fps, `alt w`, and the
GPU's fs time (`CELV2_VK_TIMES=2` stamps around the fs dispatches); 1080p (md, yo), 4K (S3), on the 5090 and the B50.

## Asked (the user's choice; the stated default holds meanwhile)

- **The default of `CELV2_FS_GPU` once built:** `auto` (stated default; the bytes do not change, the B50 costs its 48
  trial launches as C17's auto did), or `0` with the GPU only on request. **Answered 2026-11-23: `auto`**; unset is
  auto, `0` the CPU.

## Not in this

- Changing what is searched (reach, coarse-to-fine, fewer references): those change the bytes, a BD gate each.
- The GPU for kind `w`'s second `Pass::square()` (the other ~6% of `alt w`): that is C17's scoring, off on the
  default with `--rd-chroma 1`.
- A shared-memory form of `fs_cells` that keeps the cells on chip (t12's rows of offsets on the GPU): only if
  step 5 finds the 11.8 GB of scratch traffic on the critical path.

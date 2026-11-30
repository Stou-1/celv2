# Kind w on the GPU: faster kernels, the same bytes (addendum)

Addendum to `2026-11-22-alt-w-full-search-gpu-design.md`. Base: branch `t14/fs-gpu` at e87f9af (steps 1-4, `CELV2_FS_GPU=1`,
the same bytes on the 5090 and the B50). Design only. The implementation goes in a worktree cut from `t14/fs-gpu`, one
commit per step. Builds, benches and encodes happen only when the machine allows: never on 11-24 between 06:43 and 12:00.

## Summary

- **Measured:** the `fs` span is 8.9-10 ms of GPU per superblock row on the 5090, about 152-170 ms per 1080p frame
  (md 33f q130, `CELV2_VK_TIMES=2`, machine shared). The main spec's target was 1.5-2.6 ms per row.
- **Model of today's kernels:** 3.1-4.8 ms per row at full issue.
  - `fs_rows` is the largest part: every lane redoes `sb_block_geom()`'s divides for each of 425 blocks.
  - Next is `fs_cells`: `at()` per byte, and the stores are 33 KB apart across a warp.
  - The rest of the gap to 8.9 ms is unexplained. It may be other engines' work in the span, or the codegen.
  - Step 0 measures each kernel alone before anything changes.
- **Plan:**
  - Fuse `fs_cells` and `fs_rows` into one kernel, `fs_whole`. The reference window and the 64 cells x 144 offsets
    stay in shared memory. Block sums are built by quadrant pairs.
  - Nothing goes to scratch except `rowbest`, which drops from 136 MB of scratch to about 20 MB.
  - Then the `Σa + Σb - 2Σmin` trick for the SAD, then `fs_refine`'s reductions.
- **Expected:**
  - 5090: about 1.6-2.1 ms per row (27-36 ms per 1080p frame), 4-5x faster.
  - B50: about 13-20 ms per row (220-340 ms per frame), down from an estimated 90-150.
- **What it buys:**
  - On the 5090 at 1080p, fs is already off the critical path (collect() is not starved), so wall time gains about
    0-3%.
  - The payoff is on the B50 and at 4K and up.
  - It also frees VRAM: the reservation drops by about 120 MB per engine, which keeps phase layout '1' on 16 GB cards
    more often.

## 1. Where the time goes (model, per 1080p row: 30 superblocks x 5.45 references = 163.5 units)

5090: 52.4 T lane-instructions a second, 1.79 TB/s, 96 MB L2. Instruction counts are read off `fs.slang` at e87f9af.

| Kernel | What costs | Lane-instructions a row | ms a row (full issue) |
|---|---|---|---|
| `fs_cells` | 163.5 x 1161 WGs x 64 lanes = 12.2 M lanes. Each lane: 8 rows x (31 `at()` at about 8 instructions + 128 abs-diffs at 3) = about 5,060 | 61 G | 1.2 |
| `fs_cells` stores | 16 `uint16` per lane, lanes 33 KB apart (cell-major scratch): every warp store touches 32 sectors, 194 M sector writes a row; 348 MB to DRAM and back | - | 0.2-0.6 |
| `fs_rows` | 163.5 x 129 WGs x 160 lanes = 3.4 M lanes. Each lane: 425 blocks x the searched check; 169 x `sb_block_geom()` (`b / 5`, `idx % n`, `idx / n` by a variable n: about 100); 640 cell loads at about 6 (64-bit address); 169 x (charge, key, `WaveActiveMin`, atomic) at about 25. About 27,000 | 91 G | 1.7 |
| `fs_rows` latency | 64 first-touch cell loads per lane from L2 or DRAM (the chunk's 136 MB is larger than L2), loops not unrolled | - | 0-0.8 |
| `fs_refine` | 163.5 x 425 WGs (256 of them return at once); 27.6 k searched x 128 lanes; two 128-step serial loops in shared memory; 2 rounds x 40,960 samples x 8 trials | about 5 G | 0.1-0.3 |
| Barriers | 3 chunks x 3 dispatches a row, each with a barrier (drain and refill) | - | 0.1-0.2 |
| **Sum** | | | **3.1-4.8** |

The measured 8.9-10 ms is about twice the model. There are two explanations, and step 0 tells them apart:

1. **The span includes other work.** The run had 3 engines (`1 chunks on 3 workers`). A `CELV2_VK_TIMES=2` span is GPU
   wall time between two stamps. Other engines' batches running on the GPU meanwhile count inside it.
2. **The code is slower than the model.** Possible causes: Slang's 64-bit pointer arithmetic, byte loads through buffer
   device addresses, and register spills from `fs_cells`'s 47 live values.

Either way, the ranking of fixes below holds. All three heavy costs come from the same structure: `fs_cells` reads the
reference from global memory one byte at a time, the 2.13 MB of cells per unit round-trips through memory, and
`fs_rows` reads cells 640 times per lane and recomputes each block's geometry.

## 2. Options, ranked

### 1. `fs_whole`: `fs_cells` and `fs_rows` fused, cells kept on chip (the main win)

One workgroup per (offset row oy, unit): the same grid as `fs_rows` today. 640 threads.

| Phase | Threads | What | Shared memory |
|---|---|---|---|
| A, fill | all | The source superblock, 64 x 64, via `s.at()`. The reference window: 64 rows (`sb_y + oy - 64` ..) x 207 columns (`sb_x - 64` .. `sb_x - 64 + 206`), each byte `rf.at(y, x)`. The block centres (`centre()`, `searched()`) of the 169 searched blocks. | 4 KB + 13.2 KB + 1.4 KB |
| B, cells | 576 = 64 cells x 9 groups of 16 ox | `fs_cells`'s loop as it stands, reading `cur` and `w[23]` from shared memory instead of `at()`. Writes `cells[c][ox]` as `uint16` (at most 64 x 255 = 16,320) | 64 x 144 x 2 = 18.4 KB |
| C, sums and keys | 640 = 4 quadrants x 160 ox slots (slots 129-159 hold key 0xFFFFFFFF) | Lane (q, ox) loads its quadrant's 16 cells and builds 8x8 (16), 16x8 (8), 8x16 (8), 16x16 (4), 32x16 (2), 16x32 (2) and 32x32 (1) by pair adds, 41 sums. It puts the 32x32 sum into shared memory, then after a barrier builds one of 64x32 top/bottom, 32x64 left/right, plus 64x64 on q = 0. For each sum: `j`, key `(j << 8) \| ox`, `WaveActiveMin`, then the first lane does `InterlockedMin(g_best[b])` | 2.6 KB + 0.7 KB |
| D, out | 169 | `rowbest[unit][s][oy] = g_best[b]`, s = the searched index (169, not 425) | - |

- **Total shared memory:** about 40 KB. That is under Vulkan's 48 KB on NVIDIA and the B50's 64 KB, so 2 workgroups
  fit per 5090 SM.
- **Thread layout:** 160 slots per quadrant keeps each wave inside one quadrant for both wave sizes, 32 on NVIDIA and
  16 on Intel. That is why it is 160 rather than 144.
- **Variant (b), smaller workgroups:** a workgroup per (oy, unit, half) of 72 ox, 288 threads and about 22 KB.
  `rowbest` is then filled with 0xFFFFFFFF and combined across the halves with a global `InterlockedMin`. Step 2's
  bench picks (a) or (b).
- **What goes away:**
  - the 2.13 MB a unit of `cells` scratch (348 MB a row each way);
  - 640 global cell loads per lane, now 16 from shared memory per lane;
  - 425 geometry calls, now none, since the pair tree is the geometry;
  - the global `at()` byte loads: 9 workgroups x 64 lanes x 248 per (unit, oy), now one 17 KB fill.
- **What stays the same:** the 576 SAD lanes do the same work as today's `fs_cells` lanes, now from shared memory.
- **Bank conflicts:** a warp's lanes read 4 window rows x 8 cells. At a 207-byte row stride, two rows land on the same
  banks. Pad the stride (for example to 212) and let the bench check it.
- **Model:** B is about 40 G lane-instructions a row (0.77 ms), C about 14 G (0.27 ms), A about 3 G (0.06 ms).
  Plus 3 barriers per workgroup, that is about 1.1 ms at full issue and **1.5-1.8 ms at 60-75%**.
- **Chunks:** scratch is `rowbest` alone, 169 x 129 x 4 = 87 KB a unit. A chunk becomes 256 units (22 MB), so a
  1080p row is one dispatch of `fs_whole` and one of `fs_refine` instead of 9.
  - At 16K a row is 1792 units, so 7 chunks.
  - One dispatch is under 3 ms on the 5090 and under about 30 ms on the B50, far below the 2 s TDR.
  - `FullSearch::kScratchBytes` and the engine's `fs_vram` reservation shrink to match: from 142 MB to 22 MB.

### 2. The SAD as `Σa + Σb - 2·Σmin(a, b)`, phase B only

- **The identity:** |a - b| = a + b - 2·min(a, b), exact for integers.
  - Σa is the source cell's sum, one per cell.
  - Σb is the window's 8x8 box sum at the offset. Phase A builds it once per workgroup from 8-row column sums, about
    0.1 of B's work.
- **The saving:** the inner loop goes from sub, abs and add (3 instructions) to min and add (2), so B loses about 30%.
  That is about -0.25 ms a row on the 5090.
- **Range:** at most 64 x 255 x 2 = 32,640 in int32. The result equals the direct sum exactly.
- **Order:** step 3, after the fusion, because its gain depends on B being ALU-bound, which step 2's bench confirms.

### 3. `fs_refine`'s reductions and grid

- The key minimum over 129 rows becomes `WaveActiveMin` plus a 4-entry shared-memory step. It replaces a 128-step loop
  that every thread runs.
- The 8 trial sums become `WaveActiveSum` plus a step across waves. They replace a 128-step loop on 8 threads.
- The grid covers the 169 searched blocks through a table, not 425 with an early return. The 256 non-searched blocks'
  `kNoMv` writes move into one lane per unit.
- **Order matters:** the trials stay sequential in `full_search()`'s order, and the "first least below `now`" choice is
  unchanged. Only the sums change how they are added, and integer sums give the same values.
- **Gain:** about 0.05-0.15 ms a row. It is cheap, so it rides in step 1.

### 4. Wider loads: low value

- Phase B's reads are 31 per 128 abs-diffs and come from shared memory, so they are not the limit.
- Phase A's fill can read 4 bytes at a time where the whole word is inside the plane, and fall back to `at()` at the
  edges. That saves under 0.05 ms a row. Only if step 2's bench shows A above 10%.

### 5. Chunking: part of option 1

See option 1's chunk change. Without the fusion, raising `kChunk` only adds scratch, so it is not a separate step.

### Not in this

- **fp16x2 packed `min`:** bytes are exact in fp16, and a row of 8 mins is at most 2040, under 2048. That would halve B
  again. It is exact but needs `shaderFloat16` and careful conversion. Only if steps 2-3 leave B as the bulk and the
  B50 still needs it.
- **Successive-elimination pruning:** exact, but data-dependent work on the GPU.
- **Sharing windows across oy:** an R-row window per workgroup. It saves phase A's loads, which are already small.

## 3. Same bytes: why, and the tests

Why each change keeps the bytes:

- **The window:** it holds `rf.at(y, x)`, the same clamped values that `at()` returned before. The source is the same.
- **Cell SADs:** each one is the same 64 integer terms, at most 16,320, with no overflow. The order of addition does not
  change an integer sum.
- **Block sums:** each is the sum of its cells, at most 1,044,480 < 2^21, whatever the pairing. The pair tree must pair
  the right cells: a mutation test checks it.
- **Keys:** `j = sum + 4·(|ox - 64 - ex| + |oy - 64 - ey|) < 2^21`, so `(j << 8) | ox < 2^29` fits a uint32 and every
  key is distinct. The minimum over any order (wave, shared atomic, or global atomic in variant (b)) is the one key the
  CPU's ascending scan with strict `<` picks.
- **Refinement:** the `(j << 8) | oy` minimum is unchanged. The `P()` rule and the trial order are untouched.
- **The min trick:** exact integer identity.

Tests, each step:

| Test | What it covers | Where |
|---|---|---|
| `fs_matches_cpu` (exists) | Whole-pel `(bx, by, least)` via `dbg`, and the full MV array against `full_search()`. Sizes 200x136 and 72x100 (partial superblocks, clamped windows). Kinds 0-3 (kind 3: every offset ties). Layouts 16/B/A; both GPUs | `tests/test_vk_kernels.cpp:917` |
| `fs_engine_matches_cpu` (exists) | The engine path end to end, layouts A/B/16 | `:1029` |
| `ctest` | All 39 | - |
| Mutations (each must fail `fs_matches_cpu`, then be reverted) | Step 2: window width 206 for 207; the 64x32 pair as left/right; key `(j << 8) \| (oy)` in place of ox. Step 3: drop the `-2Σmin` factor. Step 1: refine trials summed but chosen with `<=` | - |
| md, yo bytes | `celv2enc -i g_<md\|yo>.y4m --frames 33 --qindex 130 --refs 7 --workers auto` (md adds `--tune animation`), with `CELV2_FS_GPU=1`; once with `CELV2_FS_VERIFY=1`. md `a925c5786dc43fcfc0831f36633e79cb`, yo `bbfb768a95d68d1c7c19755db1f1fa7e` | 5090; B50 (`--device vulkan2`) at the end of steps 2 and 3 |

## 4. Timing each kernel on its own (cheap)

Two pieces. One already exists.

1. **`CELV2_VK_TIMES=1` already times each kernel.**
   - `Context::dispatch()` stamps every dispatch with a barrier first and sums by kernel name. The names are already
     set: `fs cells`, `fs rows` and `fs refine` (`vk_fs.cpp`, `vk_context.cpp:548`).
   - fs's dispatches already sit behind barriers, so the stamps do not change its timing.
   - It works in a real encode with no code. The catch is the one in section 1: other engines' work can land inside the
     stamps.
2. **`fs_bench`: a test-only bench, new in step 0.**
   - It goes in `tests/test_vk_kernels.cpp` and runs only when `CELV2_FS_BENCH=1` is set. Otherwise it prints
     "skipped", so ctest is unchanged.
   - **Inputs:** a 1920x1088 frame of `fs_frame()` kind 0, plus 7 references.
   - **Setup:** an `SbOut` per superblock with every block searched and no centre. That is the worst case, as on
     `--refs 7`.
   - **Run:** `FullSearch::frame()`, then 17 x `row()`, 1 warm-up plus 5 timed frames, under `CELV2_VK_TIMES=1`, alone
     in its process.
   - **Output:** `Context::kernel_times()` per kernel, in ms a row. Run with `--device` for each GPU.
   - **Cost:** about 40 lines and a few seconds a run.
   - **Rule:** each step's commit message carries its bench line, before and after, on the 5090. The B50's goes in at
     steps 2 and 3.

The bench replaces encodes for the speed question. Encodes are needed only for the bytes. A step's speed claim
also comes from one `CELV2_VK_TIMES=2` md run, `fs` span, beside the bytes run.

## 5. Expected ms a row (1080p; per frame = x17)

| | Today (model / measured) | After step 1 | After step 2 (fused) | After step 3 (min trick) |
|---|---|---|---|---|
| 5090 | 3.1-4.8 / 8.9-10 | 2.0-3.5 (geometry table removes most of `fs_rows`'s 1.7) | 1.6-2.1 | 1.4-1.8 |
| B50 (about 10x less ALU, 8x less bandwidth) | about 35-50 by model, 90-150 by the 5090's measured ratio | about 25-40 | 15-20 | 13-17 |

- **4K is 4x these numbers.** On the 5090 that is about 6-7 ms a row (34 rows) after step 3.
- **The B50's own "today" figure is not measured.** Step 0 measures it.

## 6. Steps (one commit each; worktree from `t14/fs-gpu`)

| Step | What | Test | Bytes | Time |
|---|---|---|---|---|
| 0 | `fs_bench` (section 4). Measure today per kernel on the 5090 and the B50. Record in the commit message | the bench runs; ctest 39/39 (bench skipped) | - | 1 h |
| 1 | Low-cost fixes in place: the searched-block table (169 entries: b, x, y, w, h), in `fs_rows` and `fs_refine`; `fs_refine`'s wave reductions and 169-wide grid (option 3) | `fs_matches_cpu`, `fs_engine_matches_cpu`; refine mutation | md, yo at `CELV2_FS_GPU=1` | 2-3 h |
| 2 | `fs_whole` (option 1), variant (a). Bench (b) too and keep the faster. `fs_cells`/`fs_rows` and the cells scratch removed. `rowbest` by searched index. `kChunk` 256. `kScratchBytes` and `fs_vram` updated | as step 1; step 2 mutations | md, yo on the 5090; `CELV2_FS_VERIFY=1` once; B50 md, yo; `CELV2_VK_PHASES=A` md | 5-8 h |
| 3 | The min trick (option 2) in phase B, with the box sums in phase A | as step 1; the `-2Σmin` mutation | md, yo on the 5090 and the B50 | 2-3 h |
| 4 | Stop here unless step 3's bench leaves phase B above 70% of a B50 row and the B50 still matters. Then options 4 and 5 or fp16x2 go to the user | - | - | - |

- After step 3: re-run the `CELV2_FS_GPU=auto` measure, since the B50's numbers change its answer. Then the S1-style
  speed pairs on the user's go, alone on the machine, as the main spec's step 5.
- **Risks:**
  - Shared memory limits: 40 KB is checked against `maxComputeSharedMemorySize` at kernel creation. If it is short,
    fall back to variant (b).
  - Intel wave size 16: the layout in phase C is already aligned to it.
  - The model is unverified until step 0. If step 0 finds the ranking different (for example, `fs_cells` stores
    dominate), step 2 still removes them. Only step 1's value changes.

# CelV2's encoder: frames in parallel, W3 then W4 (design addendum, 2026-11-24)

Addendum to [the exact speedups design](2026-11-24-exact-cpu-speedups-design.md) (5f0072b), after W1 (`p` off the
rows' critical path) and W2 (leaf decisions overlapped). The user asked how other encoders do it, then agreed: first
x264-style frame threading (W3), later an SVT-AV1-style pipeline (W4). Design only: nothing here is built.

The byte rule is the spec's: W3 keeps every byte (md5 against the base). W4 marks each part exact or byte-changing.
Byte-changing parts go through the BD gate (33f then 120f, PSNR-YUV 6:1:1 with SSIMULACRA2 mean no worse than 0%) or
into the speed presets (deferred to the release after the next one).

## Summary

- **r3 (11-23 23:25, machine alone):** a chain frame's wall is the coder's rows: 1875 of 2062 ms (md); the RD pass
  is done at 475 ms. The machine is mostly idle. The `cpus_busy_mean` column reads 12-18 CPUs. **Weighted by time
  (CPU-s over wall), it is 17-21 on 33 frames and about 30 on md 120f** (section 1.4).
- **The x264 scheme does not carry over byte-exactly.** In x264, a frame reads only reference rows, and those rows
  become final one by one. Under CelV2's byte rule, nothing frame N+1 reads from frame N is final before N ends:
  - the in-loop filters' parameters are searched over the whole frame (deblocking offset, CDEF strengths, CCSO,
    LR, the cdef-skip bit);
  - the CDFs come from the primary reference's tile 0 at its end;
  - global motion fits the whole reference;
  - MV candidates reach anywhere in the frame;
  - the GPU engine uploads whole references.

  **The exact lag is one whole frame** (section 2.2).
- **W3 (exact): frames in flight at whole-frame granularity, along the mini-GOP's dependency graph.** A frame starts as
  soon as every frame it reads is final, and not before.
  - The one slack the graph has today: a mini-GOP's leaves are read by no frame except the last one (it keeps the
    shown slot).
  - W3 codes that leaf first. The next mini-GOP's chain (anchor, mids) then starts on a second pipeline, while the
    other leaves finish.
  - **Expected wall: md 33f -6 to -12%, yo 33f -6 to -10%, md 120f (2 chunks) -3 to -9%.** After W1, -4 to -10%
    (section 2.6).
  - 3.5 days in 4 steps, each md5-checked.
- **W4 (mostly byte-changing): decoupled stages.**
  - **Exact:** an analysis stage ahead (already source-only) and an entropy stage.
  - **Byte-changing:**
    - motion estimation on sources ahead of coding;
    - the decision pass against sources;
    - row-lag frame overlap, which needs filter parameters fixed before the frame's last row, a signalled primary
      reference among final frames, and a bounded MV reach;
    - the last leaf keeping no slot.
  - **Row lag if those are done: 3 superblock rows of 128** (2 for the motion search, 1 for the filters) of 9 at
    1080p (section 3.2).
- **Order:** W1 → W2 → W3 → W4.
  - W2 and W3 hide the same time (the leaves'). With W3 in, W2 gains only on each chunk's last mini-GOP.
  - G1 does not change any of this, but with W3 two engines per worker share the GPU.

## 1. Current state

### 1.1 One frame (`Pipeline::code()`, pipeline.cpp:178)

Wall times are the r3 profile's means over md's 15 `code()` frames (`r3\prof_r2on_md_33_1.err`). The profiler
inflates wall by about 15% (48.2 s against 42 s).

| # | Stage | Where | Reads from other frames | md wall |
|---|---|---|---|---|
| 1 | **Begin:** slots and refresh flags, the AV2 reference list, the primary reference (`choose_primary_secondary_ref_frame()`, by nearest qindex among inter references), its CDFs into `cm->fc`, temporal MVs projected (`av2_setup_motion_field()`, `--tmv 1` under `--tune animation`), LR's filter dictionary from the references' frame filters | codec_state.cpp:447-800, 1569 | the references' slots, CDFs, MV fields, LR frame filters | 5.6 ms |
| 2 | **GPU engine launch:** the source's pyramid and intra costs come from the previous frame's `prepare()`. The references' 5-level pyramids are uploaded whole and kept by key across launches (vk_engine.cpp:117). `prepare(next)` then queues the next frame's source part. | pipeline.cpp:198-199, 238 | the references' whole reconstructions | launch 3.0 ms, row 0 at +10 ms |
| 3 | Side prices from the starting CDFs (`Encoder::side_costs()`, encoder.cpp:1381); `--alt p`'s context | pipeline.cpp:205-208 | the primary reference's CDFs | - |
| 4 | **RD pass** (collector thread): 44 workers take superblocks in raster order as engine rows arrive (`inner` gate). A 64-row is published on the frame's `RowGate` once all its superblocks are done (`publish_one`). | pipeline.cpp:309-446 | the references' reconstructions (trials) | done at 475 ms |
| 5 | **Coder, global motion:** `estimate_rotzoom()` from the source to the two nearest references, whole | encoder.cpp:1719, 1877 | the whole reconstructions | 11 ms |
| 6 | **Coder rows:** `celv2::parallel` over the tile rows (1080p: 2 tiles x 9 rows of 128). A row waits on both 64-rows of the decision under it (`RowGate::wait_row()`, encoder.cpp:1642) and on the wavefront (row r-1 done c+2; CDFs from row r-1 after its 2nd superblock, encoder.cpp:208). `trial_64()` runs per 64x64, with kind `p`. | encoder.cpp:1847-1952, 2124 | reconstructions (predictions), CDFs | **1875 ms** |
| 7 | **Filters** (`end_frame()`): deblocking with `pick_deblock()` (a frame-level search), CCSO pad, LR boundaries, CDEF (search + apply), CCSO (search + apply), LR (fit, decide, apply), slots refreshed, recon copied | codec_state.cpp:2640-2696 | LR's dictionary (from step 1) | 95 ms |
| 8 | **Range coding**, per tile in parallel (the rows' symbol logs, after the filters, since LR's flags are deferred); `save_contexts()`: tile 0's final CDFs become the frame's | encoder.cpp:1957-, codec_state.cpp:1462 | - | 5 ms |
| 9 | `keep()`: the reconstruction copied into `recons_` for later frames | pipeline.cpp:503 | - | (in total) |

yo's frame (17 frames): RD pass done at 933 ms, coded at 2866 ms, rows 2466 ms, filters 98 ms.

### 1.2 What already overlaps across frames

| What | Where | Byte rule |
|---|---|---|
| The next frame's source pyramid and intra costs on the GPU while this frame is decided and coded | `prepare()`, pipeline.cpp:199, 543 | exact |
| The leaves (non-reference B frames) of a mini-GOP: the engine decides them in turn. Each leaf's coder runs while the later leaves are decided, and all coders run together on shadow encoders (`sync_from`) | `code_group()`, pipeline.cpp:513-572; chunk_coder.cpp:414 | exact (only the last leaf keeps a slot) |
| Scene chunks (a keyframe to the next, at least 48 frames) on `--workers` pipelines (auto: 48/16 = 3) | main.cpp:833, 1179 | exact |
| `--gop-trial`: the same mini-GOP coded two ways on two pipelines (off by default; on with `--preset max`) | chunk_coder.cpp:563-610 | exact for the given flag |
| Within a frame: the RD pass and the coder by decision rows (`RowGate`); the coder's rows by wavefront | as above | exact |

**What does not overlap:** a chain frame (key, anchor, mids) starts only after `Pipeline::code()` of the frame before
has returned. A mini-GOP starts only after the last leaf of the one before. In md 33f the chain is 15 frames: key 0,
then 16, 8, 4, 2, 6, 12, then 32, 24, 20, 18, 22, 28, 26, 30. The leaves are 18: 10, then 8. yo takes 8-frame
mini-GOPs: a chain of 17 and 4 x 4 leaves.

### 1.3 The critical path

- **Chain frames:** the coder's rows, as in the spec's 1.4. W1 cuts them.
- **Leaf groups:** the profile's means cover only `code()` frames, so the rest of the wall is start-up plus the leaf
  groups:
  - md: 48.2 s total less 15 x 2.06 s = 30.9 s of chain leaves about 15-17 s, so **about 7-8 s a leaf group**;
  - yo: 71.7 s less 17 x 2.87 s = 48.7 s leaves about 21-23 s, so **about 5.3 s a group of 4**.

### 1.4 CPUs busy: the column understates them

`r3\run.ps1` samples once a loop. A loop takes several seconds, not one: 10-16 samples for a 42-90 s run. The column
is the unweighted mean of those unequal intervals. The time-weighted figure is CPU-s over wall:

| Run | Column | CPU-s / wall |
|---|---|---|
| md 33f r2on | 12.0-13.0 | 717 / 42.1 = **17.0** |
| yo 33f r2on | 18.4-18.6 | 1243 / 59.9 = **20.8** |
| md 33f defD | 13.6-14.3 | 1142 / 59.5 = **19.2** |
| md 120f r2on (2 chunks on 3 workers) | 14.0 | 5769 / 195.8 = **29.5** |

- The machine idles for more than half of its 48 CPUs on single-chunk runs.
- With two chunks it already runs about 30 of them.
- md 120f costs 48 CPU-s a frame against 33f's 21.7. Content (frames 33-119) and two chunks' contention are not
  separated by r3; W3's step F0 does that.

## 2. W3: frames in flight, byte-exact

### 2.1 The rule

**A frame starts when every frame it reads is final, and not before.** "Final" means the frame's `end_frame()`,
range coding, `save_contexts()` and `keep()` are done.

This is x264's frame threading at the one granularity CelV2's byte rule allows. Section 2.2 shows the granularity is
the whole frame. The slack is then in the mini-GOP's graph, not in rows (2.4).

### 2.2 The row lag motion search would need, and why the filters and CDFs make it a whole frame

**Motion reach below a 128 coder row r** (rows 128r..128r+127):

| Reader | Reach below the row's last line | Rows of 128 needed after row r |
|---|---|---|
| Engine pyramid: 5 levels (`kMeLevels`), +-8 at each (`kMeRange`, `kMeRange0`), from 6 starts, all of them earlier results of the same recursion (inter_common.h:35-44) | whole pel 8 x (1+2+4+8+16) = 248; quarter-pel refine +1; 8-tap rows -3..+4 → **253 px** | **2** (r+2 ends 256 px below: 3 px to spare) |
| Kind `w` full search, +-64 around the 64x64 (`kFsReach`, rd_pass.cpp:1352) | 64 + sub-pel 1 + taps 4 = 69 px below the lower 64-row | 1 |
| RD pass and coder trials: MV-stack candidates (spatial, the MV bank, temporal), GLOBALMV | any MV inside the frame plus border (`clamp_mv_ref`) | **unbounded**: a dynamic wait per prediction, or a clamp (bytes change) |
| Global motion's fit (`estimate_rotzoom()`) | the whole reference | **whole frame** |
| Warped motion (`--warp 1`, off by default) | the MV plus the model's footprint over the block, plus 4 | dynamic wait |
| OBMC | not enabled (`seq_enabled_motion_modes`: translation, inter-intra and warp by flag; seq_header.cpp:81) | - |
| Inter-intra (off by default) | its inter part, as translation | as translation |

**The filters:**
- Without frame-level searches, row r's final samples need row r+1:
  - deblocking across the 128 boundary;
  - CDEF's +-2 rows;
  - CCSO's deblocked luma;
  - LR's stripes, 8 rows above the boundary, with 3-row taps.

  That is +1 row, so the filters alone would put the row lag at 2 (motion) + 1 = **3 rows**.
- **With today's searches**, which choose each parameter from all of the frame's blocks:
  - `pick_deblock()`'s offset;
  - CDEF's strength set (`cdef()`, codec_state.cpp:960);
  - `ccso_search()`'s parameters;
  - LR's fit and frame types;
  - `--cdef-skip 2`'s frame bit.

  **No filtered row is final until the last row is coded: the lag is 9 of 9 rows at 1080p.**

**The CDFs:**
- The primary reference's CDFs are its tile 0's at that tile's end (`save_contexts()`). At 1080p, tile 0 is the left
  column, all 9 rows.
- They feed frame N+1's side prices (RD pass), its trial encodes and its entropy coding. So when N is N+1's primary
  reference, N+1 cannot start at all before N's tile 0 ends.

Example, by the AVM rule and the qindex md's r3 log printed. Step F0 logs the real choice.

| Frame (qindex) | Primary reference |
|---|---|
| 8 (178) | 16 |
| 4 | 8 |
| 2 | 4 |
| 6 | 2 |
| 12 | 4 (qindex 180, equal to its own) |
| 24 (147) | 16 |
| 20 (178) | 8 |
| 18 (186) | 32 |

About half the chain's primaries are the frame just before it.

### 2.3 Every cross-frame input, and its verdict under W3

| Input | Read by | Verdict |
|---|---|---|
| Reconstructed, filtered reference samples | engine (whole, at launch), RD pass, coder, global motion (whole) | **wait** for the reference's `keep()` |
| CDFs of the primary reference | `side_costs()` (RD pass bit prices), `trial_64()` / `code_block()` bits (live CDFs from `cm->fc`), the range coder | **wait** (the primary is one of the references, so it is covered by the row above) |
| Engine bit estimates | engine | **not read**: constants (`kInterBits`, `kIntraInInterBits`, inter_common.h:45-50) |
| Ref MV stacks: spatial neighbours, the MV bank | RD pass (`p`'s stack trials), coder | **not read** across frames: the bank is reset at each superblock and refilled from the row above in the same tile (`av2_reset_refmv_bank()`, encoder.cpp:1634) |
| Temporal MVs (`--tmv 1`, md's tune) | `av2_setup_motion_field()` at begin (the references' `mvs`), the stacks | **wait** (written while the reference is coded; final at its end) |
| Global motion | coder header and GLOBALMV | **wait** for the fit's reads (whole references); the model is coded against an IDENTITY base, not the primary's model (encoder.cpp:1717): **no parameter is read** across frames |
| Frame-level searches of N+1 (deblocking offset, CDEF, CCSO, LR, cdef-skip, `--interp-filter 2`) | `end_frame()` | read N+1's own source and recon. CCSO reuse is off (codec_state.cpp:741). LR's dictionary reads the references' frame filters: **wait** (final at their `end_frame()`) |
| GPU engine inputs | `launch()` | **wait**: the full search and the pyramid read the whole reconstructed reference. Pyramids are cached by key per engine, so a second engine uploads them again |
| Slots, order hints, refresh flags, `since_key_` | `begin_frame()` | **wait** for the frame before's `begin` and `keep()` (the state is copied by `sync_from`) |
| TPL, AQ maps, still share, GOP length, scene cuts, key filter | chunk_coder.cpp | **not read**: sources only (`last_ref` is a source, chunk_coder.cpp:614) |
| `--target-size`'s qindex offset | between mini-GOPs (`set_qindex_offset`) | **wait** for the previous mini-GOP's bytes: W3 off under `--pass 2` |
| `--gop-trial`'s choice | after both codings of a mini-GOP | **wait** for the whole mini-GOP: W3 off under `--gop-trial` |
| RD share and FS auto (`RdAuto`, one per process and GPU) | `launch()` | timing only; **the same bytes** by the C17 rule |

### 2.4 The slack W3 takes

The non-keeping leaves of a mini-GOP are read by no frame (reference 0, no `keep_shown`; chunk_coder.cpp:404). The
next mini-GOP's anchor reads the last leaf through the shown slot. So the next chain needs only:
- the last mid of this mini-GOP;
- the leaf that keeps the slot.

**W3a, keep-shown leaf first.**
- `code_group()` launches the keeping leaf first and codes it on `enc_`, then its `keep()` runs.
- The other leaves keep their shadow encoders, synced before any leaf as today, so they see the same state.

**W3b, the next mini-GOP on a second pipeline.**
- At "state final" (after the keeping leaf's `keep()`), a second `Pipeline` per worker takes `sync_from(*pipe_)` and
  codes the next mini-GOP: TPL, anchor, mids, its own leaves.
- Meanwhile the first pipeline's shadows finish the other leaves.
- Then the pipelines swap, as `--gop-trial` swaps them (chunk_coder.cpp:603).
- Output stays in display order: mini-GOP k's shown frames go to the writer before k+1's. `end_group(k)` waits for
  k's leaves, because they still read their sources.

**Why the bytes stay the same:**
- Each frame's bytes are a function of its encoder state and its inputs, and W3 starts no frame before all of them
  are final.
- The second pipeline's state is a copy taken at the point the serial order reaches too: after the keeping leaf.
- The leaves never read the keeping leaf's state, in parallel B mode today as well.
- Engine choices are timing-only (C17).

### 2.5 Determinism, memory, switches

**Determinism:**
- `--workers 1`, `2` and `auto`, three runs each: one md5 per source.
- `CELV2_FIF=0` (W3 off), `1` (on, the default after step F3), and `2` (on, but the next mini-GOP waits for all
  leaves: the same code path in the serial order) all give the same md5.
- W3 is inert under:
  - `--parallel-b 0` (every leaf keeps the slot);
  - `--gop-trial 1`;
  - `--pass 2 --target-size`.

**Frames in flight a worker:**
- up to 10 leaves (as now) plus 1 chain frame of the next mini-GOP;
- the sources of two mini-GOPs: read-ahead becomes 2 x bframes + 3 for one worker (main.cpp:904, today bframes + 3).

**Memory:**
- One more `Pipeline` a worker while the leaves run: its encoder, its kept reconstructions (7-8 eight-bit copies,
  about 3 MB each at 1080p) and its engine.
- Bounded above by `--gop-trial`'s estimate (main.cpp:829: with parallel B 2.46 + 2.84 x Mpx GiB against
  1.14 + 0.85 x Mpx; 1080p 8.3 against 2.9 GiB). W3 holds one chain frame, not a second mini-GOP's leaves.
- `cfg.engines` becomes workers x 2 (main.cpp:852).
- `--memory-limit` turns W3 off first (the same bytes), then today's order.
- G1's RD slots are given the remainder (main.cpp:855), which shrinks accordingly.

### 2.6 Expected wall cut

**Method, from r3:**
- The saving on mini-GOP g (not a chunk's last) is r x (L_g - l):
  - L_g, the leaf group's wall (1.3);
  - l, the keeping leaf coded alone first, taken as one chain frame's mean wall (an upper bound: a leaf at qindex
    194 codes faster);
  - r, the share realized under contention. r is 0.6-1 on single chunks: about 17-21 of 48 CPUs busy, plus the
    second chain's 12-17 and a second engine on the GPU. It is 0.3-0.7 with two chunks (about 30 busy).
- Scaled from the profile's wall to the plain run's (x 42/48 md, x 60/72 yo).

| Run | Mini-GOPs that overlap | L - l | Saving | Wall |
|---|---|---|---|---|
| md 33f (42 s) | 1 (of 2) | 7-8 - 2.06 = 5-6 s | 2.6-5.2 s | **-6 to -12%** |
| yo 33f (60 s) | 3 (of 4) | 5.3 - 2.87 = 2.4 s each | 3.6-6.1 s | **-6 to -10%** |
| md 120f (196 s, 2 chunks) | about 4 in the 73-frame chunk | 5-6 s each | 6-17 s | **-3 to -9%** |
| Long encodes, 3 or more chunks on 3 workers | many | - | - | **0 to -5%** (CPUs already shared; not measured) |

**After W1:**
- Rows shrink in chain frames and leaves alike, so L - l shrinks in proportion.
- W1's tasks take idle CPUs, so r drops.
- W3 after W1 comes to about **-4 to -10%** on 33f. Step F4 measures it.

**W2 overlap:** W2 hides part of the same leaf wall (decisions overlapped inside a leaf group). With W3 in, W2 gains
only in each chunk's last mini-GOP. If F0 shows W3's r near 1, W2 can be skipped.

### 2.7 Steps

Each step is one commit. Each passes the spec's section 3 tests:
- md and yo 33f q130 md5 against the base;
- all 8 sources q130 33f md5;
- `--workers 1/2/auto`, 3 runs each;
- full ctest.

| Step | What | Extra test | Time |
|---|---|---|---|
| F0 | Under `CELV2_PROFILE=1`, a line per frame: display, chain or leaf, begin / launched / RD done / coded / final times, primary reference, reference list. Then L_g, l and r estimated from one md and one yo run (and a 2-chunk run, to split md 120f's content from contention) | md5s unchanged with the lines on and off | 0.5 day |
| F1 | `code_group()`: the keeping leaf launched and coded first | `--parallel-b 0/1` same md5 | 0.5 day |
| F2 | `code_group()` reports "state final" (a callback after the keeping leaf's `keep()`) and finishes the other leaves after it | `CELV2_FIF=2` path | 0.5 day |
| F3 | `ChunkCoder`: the second pipeline, sync at "state final", swap, output order, `end_group()` after the leaves, read-ahead, memory terms and `cfg.engines`, `CELV2_FIF=0/1/2`; inert under `--gop-trial`, `--target-size` | `CELV2_FIF=0/1/2` same md5; `--gop-trial 1`; `--threads 1`; `--memory-limit` low enough to turn W3 off (warning, same bytes) | 2 days |
| F4 | Speed pairs, machine alone, on the user's go: md/yo 33f x3 with `CELV2_FIF=0/1`, md 120f, a 3-chunk clip | - | runs |

Under 0.5% saved after F4: revert F3 (the spec's rule).

## 3. W4: an SVT-AV1-style pipeline

### 3.1 Stages and their byte status

| Part | What | Bytes |
|---|---|---|
| W4a | **Analysis stage ahead:** scene cuts, GOP length, still share, key filter, TPL and AQ maps for the next mini-GOPs on their own thread, ahead of coding | **exact** (sources only; today they run inline before each mini-GOP) |
| W4b | **Motion estimation on sources ahead:** the engine's pyramid search on source pictures for frames not yet coded | **byte-changing**: the candidates the RD pass sees change |
| W4c | **Decision pass ahead** against sources, or against unfiltered reconstructions | **byte-changing**. Against final references it is W3 |
| W4d | **Row-lag frame overlap** (x264 proper): a frame's row r starts once its references' rows through r+3 are final (lag 3: 2 for the pyramid's 253 px, 1 for the filters, 2.2). It needs all of: | |
| | 1. filter parameters fixed before a frame's last row (from its first rows, from the frame before at the same level, or per superblock row) | **byte-changing** |
| | 2. a primary reference among final frames: `signal_primary_ref_frame` = 1 with a choice, or `PRIMARY_REF_NONE` | **byte-changing** (header bits; CDFs start elsewhere) |
| | 3. MV reach: either a clamp to the lag (search windows, stack candidates, GLOBALMV) or a dynamic wait per prediction | clamp: **byte-changing**; wait: exact given 1 and 2 |
| | 4. global motion fitted on source to source, or on rows already final | **byte-changing** |
| | 5. temporal MVs by row band: AVM projects within the same 64-row band (`MAX_OFFSET_HEIGHT` 0, mvref_common.h:35) | exact given 1-3 |
| | 6. the engine fed by row bands (uploads and pyramids per band) | exact |
| W4e | **The last leaf keeps no slot:** the next mini-GOP starts after the last mid, not after a leaf | **byte-changing** (the next anchor loses its nearest shown reference) |
| W4f | **Entropy stage:** range coding of frame N while N+1 starts | **exact**; about 5 ms a frame, not worth it alone |

**W4d's ceiling:**
- At 1080p, a lag of 3 rows of 9 lets about 3 chain frames run at once.
- The wavefront's tail (24 superblocks a tile on the critical path) is partly hidden too.
- That is the largest lever here, and the most bytes moved. Each of 1-4 goes through the BD gate on its own:
  1. 33f, 8 sources: PSNR-YUV 6:1:1, with SSIMULACRA2 mean no worse than 0%.
  2. Then 120f.
- What fails goes to the speed presets.

### 3.2 Exact row lag (for W4d)

**Coder row r** (128 px) needs its references' rows through **r + 3**:
- the pyramid's 253 px below the row: 2 rows;
- the filters: 1 row.

| Variant | Lag |
|---|---|
| Engine on the full search alone (69 px) | 2 |
| `--warp 1` or stack candidates | dynamic waits, or a clamp to the same 253 px (byte-changing) |

## 4. Order and dependencies

| Item | Builds on | Reuses | Byte rule |
|---|---|---|---|
| W1 (being built in `wt-xs`) | - | `ThreadPool::spawn()` / `join()`, the thread-local carry guard | exact |
| W2 | W1's pool | `code_group()`'s launch loop | exact |
| W3 | W2's loop | `code_group()` (F1-F2, on top of W2's change); `--gop-trial`'s second pipeline, `sync_from` and swap; `RowGate` unchanged | exact |
| W4a, W4f | W3's scheduler (frames start on "final" events) | the chunk reader's queue | exact |
| W4b-e | W3's events extended to per-row "final" events | the `RowGate` pattern across frames | byte-changing: BD gate or presets |

**W1 and W3:**
- Both take idle CPUs. W1's tasks run inline when the pool is busy, so W3's second pipeline makes W1 gain less, never
  wrong.
- Measure W3 after W1.

**W2 and W3:** they hide the same leaf wall (2.6).

**G1** (the RD pass's chroma on the GPU, in `wt-g1`, t21/rd-gpu):
- It shortens the RD pass, which is off the critical path except at a frame's start (475 ms of 2062 on md). It
  frees CPUs, which raises W3's r.
- With W3, two engines a worker share one GPU:
  - the RD share's and FS auto's trial phases (one `RdAuto` per GPU and process, pipeline.cpp:91-98) are timed under
    that load and may pick the CPU more often: the same bytes either way;
  - G1's RD slots double with two engines: `set_rd_memory_limit` counts both (2.5).
- G2's `p` stack trials need the coder's motion field: they stay on the CPU, and W4d's dynamic waits apply to them as
  to the coder.

## 5. Other encoders (what each does; from memory, nothing fetched)

| Encoder | Scheme | What CelV2 takes |
|---|---|---|
| **x264** | **Frame threads:** each thread codes a frame. A frame waits for the reference rows its MV range reaches; those rows are deblocked and interpolated row by row. Threaded mode limits the vertical MV range to the rows available. The stream depends on the thread count. A lookahead does low-resolution motion search on sources (frame types, MB-tree). | W3's structure (a frame starts when what it reads is final). The row lag needs W4d's byte changes, because AV2's CDFs and CelV2's filter searches are frame-level. H.264 has neither. |
| **x265** | **WPP:** CTU rows in a wavefront, 2 CTUs behind the row above, with CABAC contexts taken from the row above after its 2nd CTU. **Frame threads:** concurrent frames wait on reference CTU rows that are reconstructed and filtered (deblocking, SAO by row). Lookahead on low-resolution sources. | WPP is CelV2's `Wavefront` already (encoder.cpp:208). Frame threads: as x264. |
| **SVT-AV1** | **A pipeline** of processes joined by queues: picture analysis, picture decision, motion estimation on (decimated) sources, TPL, rate control, mode decision and encode/decode in **segments** (a wavefront of superblock bands within a picture), then the loop filters and entropy coding as their own stages. Many pictures are in flight. | W4: the source-side stages ahead (W4a exact, W4b byte-changing), the decision and coding split, the entropy stage. |
| **SVT-AV1, checked in the code (v4.3.0, 2026-11-24)** | Read on GitLab, notes in `celv2-bench\svtsrc\notes.md`. **No row or superblock overlap with references:** the picture manager starts a picture only when every reference is `reference_available` (pic_manager_process.c:572-604), set after the loop filters, restoration and padding are done (rest_process.c), and also after the reference's entropy coding has returned its final CDFs (`frame_end_cdf_update_mode = 1` on every path, enc_mode_config.c:2224/2423/2581). Pictures whose references are done start in any layer and across mini-GOPs (no "same layer" rule); the child picture pool caps them at 1-24 by level of parallelism. primary_ref_frame is a reference of the highest layer not above the picture's; `PRIMARY_REF_NONE` only on I/S frames. Global motion and HME/ME run on sources (global_me.c:137-262, me_process.c); mode decision refines MVs on the reconstructed references. Filters are searched after the whole picture is coded, in segments; at M8 deblocking comes from q (no search) and the top layer reuses its references' CDEF strengths. | Confirms W3 (a frame starts when what it reads is final) and W4b/W4d-4 (motion and global motion on sources). W4d (row lag) is x264's scheme, not SVT's. New for the presets: deblocking from q, CDEF strengths reused on the top layer, MV refinement on reconstructions after a source search. |
| **libaom** | **Row-mt:** superblock rows of a tile in a wavefront; tiles in parallel. A lookahead with first pass and TPL on sources. | Row-mt matches CelV2's tiles and wavefront. Its lookahead is W4a. |

## Asked (the safest reading holds meanwhile)

- **"W3 byte-exact" with an x264 row lag:** under the byte rule the lag is a whole frame (2.2). W3 is therefore
  designed as frames in flight at frame granularity. The row-lag scheme is W4d, byte-changing. If the user meant
  W3 to allow those byte changes, W4d moves up and goes through the BD gate.
- **Primary references** are derived from AVM's rule and the qindex r3 logged, not dumped. F0 logs them.
- **CPUs busy:** the `cpus_busy_mean` column understates (1.4). The estimates use CPU-s over wall.
- **md 120f's CPU a frame (2.2x 33f's)** is content or two-chunk contention; r3 does not separate them. F0's
  2-chunk run does.
- **Multi-chunk wall** (3 or more chunks on 3 workers) is not measured; W3's gain there is a guess (0 to -5%).
- **Memory:** W3's is bounded by `--gop-trial`'s formula, not measured. F3 measures peak private bytes on md 1080p.
- **No runs were made for this design:** r3's data sufficed, and the machine was shared with W1 and G1's builds.

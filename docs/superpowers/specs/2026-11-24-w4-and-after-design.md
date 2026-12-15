# CelV2 after W3: W4 in steps, speed presets, the items after W4, the speed-size graph, the next release (design, 2026-11-24)

Design only: nothing here is built, and no encode was run for it. It follows
[the frame-parallel design](2026-11-24-frame-parallel-design.md) (W3, W4), [the exact speedups](2026-11-24-exact-cpu-speedups-design.md)
(W1, C1-C7) and [the RD-on-GPU design](2026-11-23-rd-on-gpu-design.md) (R, G1, G2). Line numbers are those of
`feat/intra-rd` at 46d4c1e. W3 (branch t25/w3) moves lines in `chunk_coder.cpp` and `pipeline.cpp`; re-read them after
its merge. `CELV2_FRAME_LOG` (a line of times per frame) is W3's (f10ac1d); it is not in 46d4c1e.

Reviewed 2026-11-24 against the code at 46d4c1e, `celv2-bench\r3\rows.csv`, `celv2-bench\speed1122\summary.txt` and the
F0 logs. The review's changes are listed at the end. R4's figures (`celv2-bench\r4\rows.csv`, 11-24 09:01-09:25,
machine alone, every md5 as expected) replaced R3's the same day wherever R4 timed the same thing. Section 6 holds
R4's table.

## Terms

- **CelV2**: this AV2 video encoder. **AV2** is the codec after AV1; AVM is its reference software.
- **BD-rate**: the size change at equal quality between two encoders, from 4 encodes each (here qindex 100, 130, 160,
  190). Negative means smaller. **PSNR-YUV 6:1:1** is PSNR over the three planes weighted 6 (Y), 1 (U), 1 (V); it is
  the pass/fail measure. **SSIMULACRA2** (SS2) is a perceptual score; its BD-rate is also a pass bar.
- **The 8 sources**: 1080p clips `g_aa`, `g_md`, `g_am30`, `g_ck`, `g_ab` (anime, coded with `--tune animation`) and
  `g_yo`, `g_cr`, `g_pa` (live action, untuned). **33f / 120f**: the first 33 or 120 frames.
- **The gain gate** (user ruling 1): the bar for a compression tool. 33f, 8 sources: mean YUV <= -0.1%, SS2 mean <= 0,
  no source's Y over +1%. Then 120f: mean YUV <= -0.2%, SS2 <= 0, no source's YUV over +0.3%. Tool:
  `tools/c17/bd_run.py` (old exe, new exe or the same exe with `NEW_ARGS`).
- **The no-loss bar** (user ruling 2026-11-24): the bar for a speed part, which trades nothing for its speed. Mean
  YUV <= +0.05%, SS2 mean <= 0, no source's YUV over +0.3%; at 33f on the 8 sources, then at 120f. The same tool. A
  part that passes enters the default once a machine-alone run shows its wall gain. A part that fails goes to the
  speed presets (section 3).
- **Exact** (byte-exact): the output file is the same byte for byte. **The md5 rule** (ruling 5): identical md5 on the
  8 sources at q130 33f, with `--workers 1`, `2` and `auto`, and with the GPU RD share on (`CELV2_RD_SHARE=8`) on the
  RTX 5090 and on the Arc B50. **Byte-changing**: anything else. A byte-changing speed part goes through the no-loss
  bar.
- **Mini-GOP**: a group of 8 or 16 frames. Its **chain frames** (key, anchor, mids) are references, coded one after
  another. Its **leaves** are B frames no frame reads, except the **keeping leaf**, the last one, which keeps a slot
  that the next anchor reads.
- **Superblock**: 128x128 pixels. At 1080p a frame has 2 tiles of 9 superblock rows. **Coder rows**: the final
  coding of those rows, in a wavefront (row r runs 2 superblocks behind row r-1).
- **RD pass**: the CPU pass that decides partitions and modes. **The engine**: the GPU motion search (a 5-level
  pyramid) that feeds it. **Kinds w, q, l, p**: the alternative decision trees ("alt trees"); w holds the +-64 full
  motion search.
- **Wall**: elapsed time of an encode. **R-runs**: timed runs with the machine alone (R3 on 11-23, R4 on 11-24).
  Scripts: `celv2-bench\r4\run.ps1` (the runs) and `go.ps1` (suspends other jobs, waits for a quiet machine).

## Summary

1. **After W3, the chain frames are the wall.** W3's F0 log (md 33f) has 19.9 s of chain frames against 13.4 s of
   leaf groups. W3 hides most of the groups. Only overlapping chain frames (W4d) moves the wall much further.
2. **Gate first, build after.** Every byte-changing W4 part is first a switch in today's serial encoder. It is
   BD-gated alone (0.5-1.5 days each). The overlap machinery is built only for what will use it.
3. **Speed parts are gated on no loss (user ruling, 2026-11-24, OPEN 1: 「損しない基準で可」).** A byte-changing W4
   part enters the default when it loses nothing: mean YUV <= +0.05%, SS2 mean <= 0, no source's YUV over +0.3%, at
   33f (8 sources) and then at 120f, and it shows a wall gain in the next machine-alone run. A part that fails goes to
   the speed presets. Under this bar W4d-4 and W4b may pass; W4e, W4d-1 and W4d-2 most likely fail (guesses, table
   in 2.2). **W4d-1, W4d-2 and W4d-4 save no wall alone.** They only make the overlap (V5) possible, so they enter
   the default together with V5 or not at all. If nothing passes, the default gains only W4a (exact): about -0.5 to
   -2% wall.
4. **W4 steps by gain per day:** V0 measure, V1 W4e (last leaf keeps no slot), V2-V5 W4d (row-lag overlap), V6 W4b
   (motion search on sources), V7 W4a (analysis ahead). W4c and W4f are not built.
5. **Presets** (in the release after next): max / default / fast / faster / fastest. Cuts are taken in order of BD
   cost per wall saved: `--rd-intra 0` first (+0.244% YUV, measured), then the failed W4 parts, `--intra64-alt 0`
   (+1.26%), and so on down to B0's tool set (3.6 to 4.5 times faster than 46d4c1e's default in R4, about +8 to +11%).
6. **After W4:** G2 (exact), C1 (exact, never built), the real trellis in SIMD, filter statistics on the GPU, and
   smaller exact items. Byte-changing cuts (tree pruning, fp32) take the no-loss bar first; a fail goes to presets.
7. **The graph:** one chart, fps against BD-rate vs SVT-AV1 preset 0, one point per stage (B0, defD, R, W1+G1, W3, W4,
   plus v0.3.0), with SVT presets matched on speed and libaom cpu-used 0.
8. **The next release** (after the planned work): BD vs v0.3.0 and AV1, decoders, ctest, the R4/R5/R6 speed table,
   packaging from `release\v0.3`. Publishing is the user's.
9. **Schedule:** about 11 days from the W3 merge to a release-ready state (about 17 if V2 and V3 pass and V5 is built
   first); the preset track (about 25-30 days) follows the release.

## 1. Where W4 starts: W3's F0 log

`celv2-bench\w3\runs\F0\f0_*_log*.err`, read by `celv2-bench\w3\f0.py` (exe at 46d4c1e plus `CELV2_FRAME_LOG=1`; md5s
equal to the base). **These runs shared the machine**, so the times are shapes, not speeds.

| Run | Chunk span | Chain frames | Leaf groups | Between units (TPL, analysis, output) | W3's saving (F0 estimate) |
|---|---|---|---|---|---|
| md 33f | 34.6 s | 19.9 s (15 frames) | 13.4 s (3 groups) | 1.27 s | 6.9 s, **20%** |
| yo 33f | 42.8 s | 28.5 s (17 frames) | 13.4 s (4 groups) | 0.86 s | 6.6 s, **15.5%** |
| md 120f, chunk 0 (73 frames) | 156.4 s | 106.6 s | 46.4 s | 3.43 s | 18.9 s, **12%** |
| md 120f, chunk 1 | 142.9 s | 97.9 s | 43.0 s | 1.96 s | 15.4 s, **11%** |

**Mini-GOPs in these runs.** md 33f is three: 16 frames (10 leaves), then 8 and 8 (4 leaves each). yo 33f is four of
8. md 120f is two chunks: 8 and 6 mini-GOPs.

A chain frame (md 33f, inter frames, from its begin): engine launched at 3-48 ms (frame 16: 587 ms), RD pass done at
290-1084 ms, coded at 800-2400 ms. It runs on 6-18 CPUs of 46. The keeping leaf alone (`l`) takes 0.8-1.3 s at 33f.
At 120f, with two chunks sharing the CPUs, it takes 0.8-4.1 s.

**What this means for W4.** After W3, md 33f is about 27.7 s, and 19.9 s of it is chain frames, one at a time. Each
chain frame reads the frame before it whole (the frame-parallel design, 2.2): filter parameters are searched over the
whole frame, and CDFs (the entropy coder's probabilities) come from the primary reference's end. So the next lever is
starting a chain frame before the one it reads is done. That is W4d, and it needs byte changes.

**F0's times against R4's.** F0's md 33f run spans 34.6 s, and 27.7 s is that span less W3's saving. R4 timed 46d4c1e
(no W3, no frame log, machine alone) at 28.1 s for md 33f (section 6). So F0's run was about 23% slower than a
machine-alone run of the code before W3. The cause (other jobs, the log, or its settings) was not checked. The
shares in the table are F0's. R5 gives the wall after W3 with the machine alone.

## 2. W4 in build steps

### 2.1 The approach

- **Each byte-changing part is first a switch in the serial encoder** (no overlap). It is gated alone with
  `bd_run.py`, the same exe with and without `NEW_ARGS`. Its BD cost is then known before any machinery is built.
- **The overlap machinery is exact relative to the serial encoder with the same switches on.** Its check is the md5
  rule, comparing overlap on (`CELV2_ROWLAG=1`) with overlap off (`=0`) at the same switches. So a timing bug shows as
  an md5 split, not as a BD wobble.
- **The gate for a speed part is the no-loss bar** (user ruling 2026-11-24, Summary 3): mean YUV <= +0.05%, SS2 mean
  <= 0, no source's YUV over +0.3%; 33f on 8 sources first, then 120f. A part that passes both enters the default
  once its wall gain shows in a machine-alone run. A part that fails goes to the presets. It still gets a 120f BD row
  later, as part of its preset rung (section 3.4), not alone.
- **A passed switch is merged off.** It is turned on in the default only after the machine-alone run (R6) shows its
  wall gain. So the default's bytes change once, with the figures in hand.
- **W4d-1, W4d-2 and W4d-4 (V2-V4) are enablers.** In the serial encoder they save no wall; the gain is V5's. They
  enter the default only with V5, as a set. Each is gated alone at 33f, so each cost is known. The 120f run is on the
  set (the switches V5 needs, all on), and the set must meet the no-loss bar (OPEN 7).

### 2.2 The steps, ordered by gain per day

Wall gains are for md 33f after W3 unless said otherwise. "Guess" marks figures with no measurement under them.

| Step | Part | What | Code (46d4c1e) | Bytes | Check | Expected wall | Basis | Days | Gain a day |
|---|---|---|---|---|---|---|---|---|---|
| V0 | - | Measure: `CELV2_FRAME_LOG` (W3's, f10ac1d) gains each coder row's done time, the TPL and AQ time of each mini-GOP, and the engine's GPU time a frame (`CELV2_VK_TIMES=2`). `w4sim.py` replays F0-style logs with chain frames started at a row lag of 3 (or 2), and bounds W4d's and W4e's gains with no encode | `src/core/profile.cpp`, `encoder.cpp:1637-1643` (row waits), `chunk_coder.cpp:231-369` | exact | md5 with the log on and off | 0 | - | 0.5 | - |
| V1 | **W4e** | `--leaf-slot 0`: no leaf keeps a slot, so the next mini-GOP starts after the last mid, not after the keeping leaf | `chunk_coder.cpp:404` (the last leaf's `keep_shown`: `!a.parallel_b \|\| k + 1 == leaves.size()`), `codec_state.cpp:497` (the slot refresh under `keep_shown`), `pipeline.cpp:512`, `:525` | **byte-changing**: the next anchor loses its nearest shown reference (F0: display 15 and 23 are in the later frames' reference lists) | no-loss bar, 33f: 8 sources, q100-190 | **md -5 to -8%, yo -5 to -9%, md 120f -4 to -9%** (guess: the bound times the share realized, 0.6-1 on one chunk, 0.3-0.7 on two) | removes `l` from each mini-GOP but a chunk's last. Bound from F0: md 2 of 3 mini-GOPs, 1.30 + 0.84 = 2.1 s of 27.7 s (-7.7%); yo 3 of 4, 3.2 s of 36.2 s (-8.7%); md 120f chunk 0, 7 of 8, 18.8 s of 137.5 s (-13.7%, its `l` stretched by the second chunk) | 0.5 | 10-18% |
| V2 | **W4d-1** | `--filter-early K`: deblocking offset, CDEF strengths, CCSO, LR's fit and frame filters, and the cdef-skip bit searched on the frame's first K rows (K = 2 of 9), then applied to all rows. Second cell `K = 0`: the parameters of the last frame at the same pyramid level | `codec_state.cpp:2633-2696` (`end_frame()`), `:852` (`pick_deblock()`), `:960` (`cdef()`), `:1314-1317` (`ccso_search()`), `:700-718` (LR frame filters) | **byte-changing** | no-loss bar, 33f, both cells | none alone (enabler of V5) | - | 1.5 | (W4d) |
| V3 | **W4d-2** | `--primary-final 1`: the primary reference (the CDFs' source) chosen among frames already final, i.e. not the frame coded just before; signalled. Second cell: `PRIMARY_REF_NONE` (default CDFs) | `codec_state.cpp:511-513` (`signal_primary_ref_frame`), `:610-628` (`choose_primary_secondary_ref_frame()`) | **byte-changing** (header bits; CDFs from an older frame). F0: 7 of md's 14 inter chain frames take the frame coded just before as primary | no-loss bar, 33f, both cells | none alone (enabler of V5) | - | 0.5 | (W4d) |
| V4 | **W4d-4** | `--gm-source 1`: global motion fitted source to the reference's source, not to its reconstruction | `encoder.cpp:1719-1731` (`set_global_motion()`, its `estimate_rotzoom()` call) | **byte-changing** | no-loss bar, 33f | none alone (enabler of V5) | - | 0.5 | (W4d) |
| V5 | **W4d** machinery (W4d-3 by waits, W4d-5, W4d-6) | Chain frames started at a row lag of 3: row r of frame N+1 starts once its references' rows through r+2 are final (filtered), which needs row r+3 coded (2 rows for the pyramid's 253 px, 1 for the filters; the frame-parallel design, 3.2). Needs: (a) filters applied by row band once V2's parameters are fixed; (b) a per-frame "rows final" counter, `RowGate`'s pattern across frames; (c) **W4d-3 as waits, not a clamp**: every prediction in the RD pass, the coder and kind `w` waits on the reference's counter for the rows it reads (exact; MV-stack and GLOBALMV candidates may wait to the frame's end, rarely); (d) **W4d-5**: temporal MVs projected by 64-row band (AVM: `MAX_OFFSET_HEIGHT` 0); (e) **W4d-6**: the engine's pyramids uploaded by band; (f) `ChunkCoder` runs up to 3 chain frames a worker (W3's second pipeline made K pipelines). On only with V2 + V3 (+ V4) on | `gpu/decision_map.h:143` (`RowGate`), `encoder.cpp:1637-1643`, `codec_state.cpp:791` (`av2_setup_motion_field()`), `vk/vk_engine.cpp:117-125`, `:573`; `core/full_search.h:9` (`kFsReach`); `chunk_coder.cpp` (W3's scheduler) | **exact** relative to the serial encoder with V2-V4 on | md5 rule with `CELV2_ROWLAG=0/1`; `--threads 1`; a forced-slow-reference test (`CELV2_TEST_ROWLAG_DELAY`) | **md -10 to -25%, 120f -6 to -14%, 3+ chunks 0 to -5%** (guess until V0's replay) | a tile's wavefront is 24 steps (8 superblocks + 2 x 8 rows), and row 3 is coded at step 14. So at lag 3 a chain frame can start after 14 of its predecessor's 24 steps, or 16 if the filters turn out to need one row more. The chain's wall drops to about 0.6-0.7x; chain is 72% of md's span after W3; CPUs: two or three chain frames at 6-18 each beside W3's leaves, so realized 0.5-0.9 | 6 (5 if V6 is in the same preset: no engine bands, lag 2) | 1.2-2.9% (V2-V5 together, 8.5 days) |
| V6 | **W4b** | `--me-source 1`: the engine's pyramid search reads the references' **sources**, so it runs for frames ahead, queued by `prepare()`. The RD trials and kind `w` still read reconstructions | `gpu/cpu_engine.cpp:22`, `:36`, `:38` (the pyramids built from the source and the references); `vk/vk_engine.cpp:117-125`, `:573`; `pipeline.cpp:198-199`, `:238`; `gpu/inter_common.h:35-44` | **byte-changing**: the candidates the RD pass sees change | no-loss bar, 33f; plus md 33f wall on the B50 | **5090: -1 to -3%. B50: -5 to -15%** (guess) | the engine is 47 ms a frame on the 5090 (G1 spec), 445 ms on the B50; R3 (defD's exe): md 60.0 s on the 5090 against 69.7 s on the B50. With W4d it also cuts the lag from 3 rows to 2 | 2 | 0.5-1.5% (B50 2.5-7.5%) |
| V7 | **W4a** | The analysis stage on its own thread, a mini-GOP or more ahead: TPL, AQ maps, the still share, `--gop-still`'s length, the key filter. Scene cuts already run on the reader | `chunk_coder.cpp:231-253` (`tpl_stats`), `:255-290` (AQ), `:345-369`, `:490-525`; reader `main.cpp:934-956` | **exact** (sources only) | md5 rule; `--gop-trial 1`; `--pass 2 --target-size` | **-0.5 to -2%** | F0's "between units": md 1.27 of 34.6 s, yo 0.86 of 42.8 s, md 120f 3.4 of 156 s. W3's second pipeline already overlaps a later mini-GOP's TPL with the leaves, so only a chunk's first mini-GOP and the key frame are left | 1.5 | 0.3-1.3% |
| - | **W4c** | Decision pass ahead, against sources or unfiltered reconstructions | `pipeline.cpp:238` (`launch()`), `:313-450` (`collect()`) | byte-changing | - | 5-10% (the coder's start lag, 100-200 ms a chain frame) | - | 3 | **not built**: its BD cost is the largest here (guess +1 to +3%: RD costs priced on the wrong pictures), and W4d and W4b take most of its gain. Revisit only if `fastest` needs it after R6 |
| - | **W4f** | Range coding of frame N while N+1 starts | `encoder.cpp:1957-1975`, `codec_state.cpp:1462` (`save_contexts()`), `pipeline.cpp:507` (`keep()`) | exact | - | about -0.3% (5 ms a frame of 1-2 s) | - | 1 | **not built**: under the 0.5% revert line of the exact-speedups spec |
| V8 | - | R6: speed pairs, machine alone, on the user's go (section 6). A passed part is turned on in the default after it | - | - | - | - | - | runs | - |

**Expected results against the no-loss bar** (mean YUV <= +0.05%, SS2 mean <= 0, no source's YUV over +0.3%). All
BD figures are guesses until the cells run.

| Part | Expected BD (YUV) | Expected result | If it passes | If it fails |
|---|---|---|---|---|
| W4e | +0.5 to +2% | fail | default, after R6 shows its wall gain | preset `faster` (or `fast` if under +0.5%) |
| W4d-1 (filters early) | +0.3 to +1.0% | fail | default with V5, if W4d-2 passes too | with V5, preset `fast` or `faster` |
| W4d-2 (primary among final) | +0.1 to +0.4%; `PRIMARY_REF_NONE` +1 to +3% | fail; a pass only at the low end | default with V5, if W4d-1 passes too | as W4d-1 |
| W4d-4 (GM on sources) | -0.1 to +0.1% | about even | default with V5 only (it saves no wall alone) | as W4d-1 |
| W4b (ME on sources) | 0 to +0.5% | fail more likely than a pass (SVT-AV1 and x264 search sources) | default, after R6 shows its wall gain | preset `fast` |

**What follows for V5 (user ruling 2026-11-24):** V5 (the W4d machinery) is on only with V2 and V3 on. If V2 and V3
both pass the no-loss bar, V5 serves the default and is built before the next release (about +6 days, section 8). If
either fails, V5 serves only the presets and stays on the preset track after the release.

**V4 matters to V5 too.** The global-motion fit reads the two nearest references whole, before the coder's first row
(`encoder.cpp:1719`). Without V4, frame N+1's rows wait for all of frame N whenever N is one of those two, which is
most chain frames. So if V2 and V3 pass and V4 fails, V5 has little to give the default until a global-motion variant
passes (the fit on rows already final is the other one in the frame-parallel design, 3.1). Default meanwhile: V5 is
built before the release only if V2, V3 and one global-motion variant pass (OPEN 8).

### 2.3 Memory and switches

- W4d holds up to 3 chain frames a worker. W3 measured one more pipeline at 1080p as +2.0 GiB private (md 5.39 →
  7.41 GiB) and 4K +5.7 GiB (8.92 → 14.64). W4d adds one or two more: +2 to +4 GiB at 1080p, +6 to +12 GiB at 4K
  (guess from W3's step).
- `--memory-limit` turns W4d off first (the same bytes as the serial encoder with the same switches), then W3, then
  today's order.
- W4d is inert under `--gop-trial 1` and `--pass 2 --target-size` (both read a whole mini-GOP's result), as W3 is.

## 3. Speed presets (for the release after the next one)

### 3.1 What already exists

- `--preset max` (`main.cpp:515-517`, `:705-709`): 16-frame mini-GOPs where `--bframes` is not given, `--gop-still 0.5`,
  `--gop-trial 1` (not with `--tune film`). `--preset` accepts only `max` today.
- `--pass 1` already has a "quick look" (`--gop-trial 0 --deblock-search 0 --rd-pass 0`, `main.cpp:720-724`).
  `--rd-pass 0` costs +10 to +18% BD-rate (`main.cpp:145-146`), too much for a rung; it stays pass 1's.

### 3.2 Measured costs of the cuts

BD-rate of turning a default off (the sign flipped from the adopting runs), 120f, 8 sources, q100-190.

| Cut | YUV | SS2 | CPU saved | Wall | Source |
|---|---|---|---|---|---|
| `--rd-intra 0` | **+0.244** | +0.154 | -43% (1/1.75), measured before R | -25 to -30% before R (the 11-22 stack cost 1.43x wall, "rd-intra nearly all of it"); after R and G1 -15 to -25% (guess) | `docs/reports/2026-11-19-try-all-candidates-plan.md:2350-2359`; `speed1122\summary.txt` (md: defB 60.0 s against fs 41.9 s) |
| `--alt wpq` (drop `l`) | +0.499 | +0.402 | small after R (`l` is 100% reuse) | small | kept-list report |
| `--intra64-alt 0` | **+1.26** | +2.31 | -46% (1/1.86), before R | -20 to -35% (guess) | main.cpp help, ledger |
| `--rd-chroma 0` | +1.318 | +2.036 | chroma was 38% of CPU; G1 moved the main tree's to the GPU | guess | main.cpp help |
| `--alt 0` (from `wpql`) | **+3.910** | +4.224 | the trees were about 85% of CPU before R | large | kept-list report |
| B0's tool set (`m1.exe --intra64-alt 0`) | +6.34 against merge steps 1-4 (`total120`), plus the later stack (guess +2 to +4) | +8.27 against steps 1-4 | md 33f 61 against 521 CPU-s, yo 101 against 909 (46d4c1e's default) | md 7.7 against 28.1 s (-72%), yo 7.5 against 34.0 s (-78%) (r4, 46d4c1e's default). Against R's exe c5d2233: 40.2 s and 56.8 s (-81%, -87%) | `r4\rows.csv`; `docs/reports/2026-11-16-effort-held-plan.md:2294-2316` (total120) |
| `--gop-trial 1` (max) | anime PSNR -1.9 to -2.4% on mixed stretches; live +1.1% (so not with film) | - | +46% (md 33f, 762 against 523 CPU-s, W3's run A under load) | about 0 to +20% (guess) | preset-max design |
| W4 parts | section 2.2's guesses until V1-V4 and V6 measure them | | | | |

### 3.3 The ladder

Rule for filling it: a cut joins the highest rung where its measured BD cost per wall saved is no worse than the cuts
already there. The table is the starting assignment; V1-V4's, V6's and the preset runs' figures move cuts between
rungs. Each rung must be at least 25% faster than the one above, and no rung may be both slower and larger than
another. A W4 part that passed the no-loss bar is in the default, so it is in every rung from `default` down and is
not listed.

| Preset | Motion search (kind `w`) | `--rd-intra` | `--intra64-alt` | `--alt` | `--rd-chroma` | W4 parts that failed the no-loss bar | Other | Wall vs default | YUV BD vs default |
|---|---|---|---|---|---|---|---|---|---|
| **max** | AVM-style per block (DRL starts, NSTEP and mesh, 1/8 pel, MV rate); **future, not scheduled**. Until built: the full search | 1 | 2 | wpql | 1 | none | `--gop-trial 1`, `--gop-still 0.5` (today's max) | about 1.0-1.2x slower (guess) | anime -1.9 to -2.4% (measured on mixed stretches), live not tried (film: no trial) |
| **default** | full search +-64 (GPU under `CELV2_FS_GPU=auto`) | 1 | 2 | wpql | 1 | none (the default holds W3 and W4a, exact, and the W4 parts that passed) | - | 1.0 | 0 |
| **fast** (daily) | **UMH-like**: candidate set (pyramid best, median, left, above, above-right, co-located, zero) then a +-24 window full search around the best 1-2, back to +-64 where cost or variance is high (the report's stage 1); UMHexagonS as the A/B rival | **0** | 2 | wpql | 1 | W4b; W4d-1/2/4 with V5 if their sum is <= +1% (each only if it failed) | - | **-30 to -45%** (guess: rd-intra measured before R, W4d guessed) | **+0.6 to +2%** (+0.244 measured; the rest guessed) |
| **faster** | EPZS-style early stop, hexagon to convergence, small diamond; full-search fallback only for screen content and anime flags | 0 | **0** | wpl (drop `q`; guess +0.5 to +1.0) | 1 | all of them, W4e included | - | -50 to -65% (guess) | +3 to +5% (+1.26 measured; the rest guessed) |
| **fastest** | none: the engine's pyramid MV only (`--alt 0` leaves no kind `w` to search for) | 0 | 0 | **0** | **0** | all | W4c only if R6 shows `fastest` needs it | **-72 to -78%** (B0 measured in R4 against 46d4c1e's default: md 7.7 against 28.1 s, yo 7.5 against 34.0 s; R6 measures it again) | **+8 to +11%** (+6.34 measured against steps 1-4; the rest guessed) |

**Notes:**
- **R4 moved the bottom of the ladder.** The exact speedups and G1 made the default 30-40% faster, and B0's tool set
  did not move (7.7 s and 7.5 s). So `fastest` is -72 to -78% against the default, not -80 to -87% as against R's exe.
  `faster`'s guess went from -55 to -70% to -50 to -65%, to keep each rung 25% faster than the one above. W3 and W4
  speed the default again, so P4 and R6 measure every rung again.
- **The search method matters little on the 5090.** The GPU full search is 2.3 ms a call: 340 calls, 0.8 s of md's
  60.0 s run (r3, defD's exe). The method choice pays off on the B50 (14 ms a call, 4.8 s of 69.7 s) and on machines
  with no GPU. There the CPU full search is about 18-22% of the CPU and 5-6% of the wall (speed1122: md 624 against
  485 CPU-s and 41.9 against 39.8 s with the search on the GPU; yo 1,162 against 956 CPU-s, 61.5 against 57.7 s). It
  was 46-60% of the CPU before the 11-21 kernel speedups. The preset fixes the method, so the bytes do not depend on
  the device.
- **The report's stage 3** (pyramid centre and best predictor, then a radius-1 diamond) has no rung here: `fastest`
  drops kind `w` altogether. It is built as `--me dia` (P3). P4 tries `--alt w --me dia` as a second `fastest` cell,
  and the cell with the lower BD cost per wall saved becomes the rung.
- `fastest` is about B0's tool set on today's exact speedups, so it should land faster than B0 itself.
- The tunes stay orthogonal: `--tune animation` with `--preset fast` takes the tune's settings, then the preset's cuts,
  then the command line (the order `--preset max` uses today).

### 3.4 Building and checking the presets

| Step | What | Days |
|---|---|---|
| P1 | `--preset fast\|faster\|fastest` in `main.cpp` (beside `:705-709`, through `unset()` as max does), `--me full\|umh\|hex\|dia` for kind `w` (`rd_pass.cpp:2041`, kind `w`'s `full_search()` call; the GPU path stays full search only, so a rung with another method searches on the CPU) | 1 |
| P2 | UMH-like candidate set + windowed full search + fallback (the report's stage 1), and UMHexagonS as its A/B | 3 |
| P3 | EPZS/hex and the diamond (stages 2-3), sharing P2's candidate set | 2 |
| P4 | Each rung: 120f BD against the default, 8 sources (32 encodes a rung, not gated: the figure is recorded); md5 rule per rung; `fastest`'s two cells (`--alt 0`, and `--alt w --me dia`) | 3 elapsed (BD runs in the background) |
| P5 | Rung speeds in a machine-alone run (R7, the user's go) | runs |

## 4. GPU and CPU items after W4

Ordered by gain per day. All exact items follow the md5 rule. A byte-changing item takes the no-loss bar (33f, then
120f, then its wall gain in a machine-alone run) like a W4 part; if it fails it goes to the presets.

| Item | What | Bytes | Expected | Days | Source |
|---|---|---|---|---|---|
| Real trellis in SIMD | the coder's `real_levels()` trellis in vectors, each element's operations in today's order | exact | wall -2 to -5% (it runs on the coder's rows, the critical path; guess) | 2 | plan, "Speed phase" notes |
| **G2** | kind `w`'s and `q`'s new trials on the GPU (`rd_list` per kind) | exact | CPU -12 to -18% of the default's CPU before R (the RD-on-GPU spec's estimate, `q`'s new neighbours most of it; not re-measured after R and G1); wall 0-5% | 3-4 | RD-on-GPU spec, sections 2 and 5 |
| C1 | an intra block's chroma DC and CfL once per block, not per luma mode | exact | CPU -3 to -4% after R (less where G1 scores the main tree's chroma) | 1 | exact-speedups spec, item C1; **not in 46d4c1e** (the merge lists W1a, W1b, C2a, C2b, C3-C7), and no reason is recorded in the repository |
| Filter statistics on the GPU | Wiener and CCSO statistics (integer sums) | exact | filters are 94 ms of a 1.30 s chain frame (r4's profile, md; r3's: 95 ms of 2.06 s). The LR fit and the CCSO search are 25 ms of them, the CDEF search 32 ms. So wall -1 to -2% without W4d (-4% at most if the CDEF search moves too); hidden under W4d | 3 | plan notes |
| ME shader: shared memory and subgroup reductions | the engine's kernels | exact | 5090 small; B50 (445 ms a frame) -3 to -8% wall (guess) | 2 | plan notes |
| `fwd_dct()` call overhead | yo 7% of CPU (305 M calls) | exact (keep each float operation's order) | CPU yo -1 to -3% | 1 | exact-speedups spec, section 5 |
| AVX-512 variants of C2 and C4 | dispatched, AVX2 stays the baseline | exact | 0-5% (AVX-512 against AVX2 measured 0-5% overall) | 1 each | exact-speedups spec |
| Timeline semaphores | GPU and CPU overlapped by superblock row | exact | small on the 5090 | 2 | plan notes |
| SEA prefilter in the CPU full search | ads-type lower bound, strict inequalities, raster order, no predictor start | exact | CPU path only (B50, no GPU) | 2 | motion search report |
| R2's budget for 4K | `CELV2_TRIAL_KEEP_MB` sized by RAM | exact | 4K and up only | 0.5 | RD-on-GPU spec |
| Hopeless trees cut early (`q` coded in 10% of its offers, `p` 14%, `l` 12.5%, `w` 3.9%) | - | **byte-changing** | large | not sized | the no-loss bar first (a cautious threshold may pass); a fail goes to the presets (`faster` first) |
| fp32 in place of fp64 or integer RD | - | **byte-changing** | not sized | not sized | the no-loss bar first; a fail goes to the presets |

## 5. The speed vs size graph (after W4; ruling 2)

**Points.**

| Point | Exe, kept unchanged in `celv2-bench\stages\` with a sha256 list | Settings |
|---|---|---|
| B0 | `celv2-bench\m1\m1.exe` (sha256 61630D91…) | `--intra64-alt 0` |
| defD | `celv2-bench\defD\celv2enc_defD.exe` (9ca17d5) | default |
| R | `celv2-bench\xs\base\celv2enc_base.exe` (c5d2233, R1+R2) | default |
| W1+G1 | `celv2-bench\sp\celv2enc_sp.exe` (46d4c1e) | default (`CELV2_RD_SHARE` unset, which is 0: the CPU scores; 8 if it becomes the default, section 6) |
| W3 | the W3 merge's exe | default |
| W4 | the W4 merge's exe | default (with the parts that passed the no-loss bar on); plus "W4 + the failed switches" as a preview of the presets |
| v0.3.0 (extra) | `celv2-bench\v030\celv2enc.exe` (sha256 1caabdca…) | default |
| SVT-AV1 preset 0 | ffmpeg 9.0.2's libsvtav1 (SVT-AV1 v4.2.0-52-g0c1c4deca) | `-pix_fmt yuv420p10le -g 240 -c:v libsvtav1 -preset 0 -crf {20,32,44,56}` (the 11-11 `m4.py`) |
| SVT-AV1, presets matched on speed | the same | `-preset P`, P chosen per CelV2 point (below) |
| libaom cpu-used 0 | ffmpeg's libaom-av1 | `-c:v libaom-av1 -cpu-used 0 -crf {20,32,44,56} -b:v 0 -row-mt 1 -threads 48` (the 11-11 `m4.py`) |

**Size at equal quality (y axis).** BD-rate PSNR-YUV 6:1:1 against SVT-AV1 preset 0, mean of the 8 sources, 120f.
CelV2 at q100/130/160/190 (`--refs 7 --workers auto`, anime `--tune animation`); AV1 at CRF 20/32/44/56. Scored by
`bd_run.py`'s global PSNR and SS2 (every 4th frame). SS2's BD is printed beside each point.
- Rows that exist are reused. SVT p0: `celv2-bench\svt120\svt0.csv` (bytes, global PSNR Y/U/V and SS2, the same
  scorer). SVT p2 and libaom c0: the 11-11 `m4.csv` in the side-session notes `beat-av1-2026-11-11` has their bytes
  and the same global PSNR, but no SS2. Their streams are kept beside it (`m4_streams\<src>_svt2_<crf>.ivf`,
  `<src>_aom0_<crf>.ivf`); SS2 is scored from those, with no new encode.
- A CelV2 stage's 32 rows are copied from another stage only if all 32 md5s match; otherwise they are encoded. BD runs
  do not need the machine alone.

**Speed (x axis).** fps = frames / wall, machine alone, 48 CPUs, one encode at a time, stages interleaved:
- CelV2 and SVT: md, am30, yo, cr, 120f, at q130 (CelV2) / CRF 32 (AV1), one round.
- libaom c0: md and yo only. The 11-11 runs took 2,566 s an encode (under load), so 4 would take hours; its point is
  marked as 2 sources.
- CPU-s a frame is recorded beside fps.

**SVT presets matched on speed.**
1. Time SVT presets 1-8 on md and yo (fast ones take under a minute).
2. For each CelV2 point, take the preset with the nearest fps.
3. BD-encode those presets on the 8 sources x 4 CRF, in the background.

**Output.** One chart: fps (log scale) on x, BD-rate vs SVT p0 on y (lower is smaller). The CelV2 stages are joined in
stage order and labelled; AV1 points are separate markers. Files: `celv2-bench\graph\points.csv` (encoder, setting,
fps, CPU-s a frame, BD YUV, Y, SS2, exe sha256), `plot.py` (matplotlib), `speed_size.png`; and a short report in
`docs/reports/`.

**Machine time.** Speed: about 2 h for the CelV2 points, 0.5 h for SVT, 1-1.5 h for libaom: **about 4 h alone**,
right after R6 (OPEN 3). BD: about 1 day in the background (matched SVT presets, plus any stage whose rows are
missing).

## 6. The speed runs: R4's results, R5 and R6 (ruling 3)

### 6.1 R4's results (11-24, 09:01-09:25)

Source: `celv2-bench\r4\rows.csv` (41 rows, every exit code 0, one md5 per configuration and encode). Machine alone,
48 CPUs, RTX 5090, q130. The 33f figures are the mean of 3 rounds; 120f was run once. Each cell is wall seconds /
CPU seconds.

| Configuration | What | md 33f | yo 33f | md 120f |
|---|---|---|---|---|
| v030 | the released v0.3.0 | 8.1 / 63 | 7.5 / 99 | 19.0 / 404 |
| b0 | B0's tool set (`m1.exe --intra64-alt 0`; the same bytes as v030 at 33f) | 7.7 / 61 | 7.5 / 101 | not run |
| base | R's exe (c5d2233: R1 + R2, before G1 and the exact speedups) | 40.2 / 638 | 56.8 / 1,121 | 194.4 / 5,656 |
| s0 | 46d4c1e, `CELV2_RD_SHARE=0` (**the default**: unset is 0, `pipeline.cpp:144-150`) | 28.1 / 521 | 34.0 / 909 | 120.3 / 3,800 |
| s8 | 46d4c1e, `CELV2_RD_SHARE=8` | 27.6 / 388 | 31.8 / 700 | 111.7 / 3,042 |
| sauto | 46d4c1e, `CELV2_RD_SHARE=auto` | 27.7 / 517 | 33.9 / 905 | not run |

- **The exact speedups and G1 against R's exe** (same bytes within each): s0 is -30% wall / -18% CPU on md 33f,
  -40% / -19% on yo 33f, -38% / -33% on md 120f. s8 is -31% / -39%, -44% / -38% and -43% / -46%.
- **CPUs in use** (mean, of 48): md s0 12.6, yo s0 19.4. Most of the machine is idle, which is what W3 and W4 use.
- **Against v0.3.0**: the default (s0) takes 3.5 times the wall on md 33f, 4.5 times on yo 33f and 6.3 times on md
  120f; s8 takes 3.4, 4.2 and 5.9 times. In CPU-s, s8 takes 6 to 7.5 times.
- **The profile run** (`CELV2_PROFILE=1`, s0, md 33f): 33.2 s / 582 CPU-s; the timers cost about 5 s of wall. Its
  per-stage and per-frame lines are in `r4\prof_s0_md_33_1.err`.
- **`CELV2_RD_SHARE`** is G1's setting: the eighths of the superblock rows whose RD trials the GPU scores. Every
  value gives the same bytes. `auto` scored 0 rows on the GPU at 33f (its log line), so it equals s0 there.
  **Proposal: make 8 the default.** s8 is equal on md 33f wall, -6.5% on yo 33f and -7.1% on md 120f, with 20-26%
  less CPU; it holds 150-450 MB more memory. **It waits for the B50:** s8 was not timed on that card. R5 times s0 and
  s8 on the B50, and the working session decides then.

### 6.2 R5 and R6

Both copy `celv2-bench\r4\run.ps1` and `go.ps1`, with all 48 CPUs and everything else suspended. **Folders:**
`celv2-bench\r5` already holds an earlier gate's files (row 5, 141 entries), and `celv2-bench\w4` holds the W4-chroma
gates. So R5 writes to `celv2-bench\speed5\`, R6 to `celv2-bench\speed6\`, and the W4 steps' outputs go to
`celv2-bench\w4par\`.

| Run | When | Configurations | Encodes |
|---|---|---|---|
| R5 | after the W3 merge, on the user's go | v030, sp (W1+G1), w3 with `CELV2_FIF=0` and `=1`, b0; on the B50: sp with `CELV2_RD_SHARE` 0 and 8 (md and yo 33f x3), for 6.1's proposal | md/yo 33f x3 interleaved; md and yo 120f x1; a 3-chunk clip (S1's first 240 frames; check its chunk count first; W3's F4); one `CELV2_FRAME_LOG=1` run for V0 |
| R6 | after the W4 merge, on the user's go | v030, w3, w4 with every new switch off, w4 with each passed part on (one configuration a part; V2-V4 as a set with V5); "w4 + the failed switches" if built | as R5; then the graph's runs (section 5) in the same slot |

**R6 decides the default.** A part that passed the no-loss bar is turned on in the default only if its R6
configuration is faster than "w4 with every new switch off" on md and yo 33f (mean of 3) and on md 120f. A gain
under 0.5% is no gain (the exact-speedups spec's revert line): the part then stays a switch, for the presets.

## 7. The next release (after the planned work)

**Name:** v0.4.0 for the encoder, and the AviUtl2 plugin v1.0.1 bundling it (OPEN 4). **Presets are not in it**
(ruling 4). The code freezes when the plan's work (candidates 25-31, 28a, the 16-frame cells), W4's exact parts and
the W4 parts that passed the no-loss bar (V5 with them, if V2 and V3 passed) are merged, after a `/review-team` pass
with a Fable refutation pass.

Checks, in order. Each reuses a step of v0.3.0's checklist, which is outside the repository:
`<project>\release\v0.3\CUT_CHECKLIST.md`. It is copied to
`release\v0.4\` beside it:

| # | Check | How | Pass |
|---|---|---|---|
| 1 | **BD against v0.3.0 and AV1** | 120f, 8 sources, q100-190, `bd_run.py`'s scorer. v0.3.0: `celv2-bench\v030\celv2enc.exe`, its 32 rows encoded if not stored. AV1: the `m4.csv` and `svt0.csv` rows (section 5). Table as v0.3.0's notes: PSNR-YUV, PSNR-Y, SS2 against v0.3.0, SVT p0, libaom c0, SVT p2 | against v0.3.0: mean YUV < 0 and SS2 mean <= 0 (OPEN 5); against AV1 the figure is recorded, not gated |
| 2 | **Decoders** | Checklist step 4: `rc03\gate2.py` (8 sources x 120f x 4 q), avmdec and **unmodified upstream dav2d** equal to `--recon`; the mini-GOP set (`--bframes 0/7/15`) on S1 600f; the AVX2 path's md5 (`CELV2_SIMD=avx2`); 8 reference slots (16 misdecodes upstream dav2d) | all equal |
| 3 | **ctest** | Checklist step 3, from a normal-priority shell, in an ASCII path: the full suite; again with `CELV2_SIMD=avx2`; `runner_cancel_stops_quickly` 20 times alone (the plan still owes the clean run) | all pass |
| 4 | **Speed table** | R4 (done, section 6.1: v0.3.0; R's exe c5d2233; W1+G1 at 46d4c1e with `CELV2_RD_SHARE` 0, 8 and auto; B0), R5 (W3), R6 (W4): md/yo 33f wall and CPU, md 120f. Plus checklist step 5.3 (`tools\c17\speed_ab.ps1` against v0.3.0: S1, S2 anime A, live A 600f; AVX-512 and `CELV2_SIMD=avx2`) for the notes' table | recorded |
| 5 | **Packaging** | Checklist steps 1, 2, 6-8: `git archive` of the frozen commit; clean build against the TFLite-free AVM (`_build_lib_notfl`; exe about 7.8 MB, no tflite strings); the GUI zip (`gui\package.ps1`, licenses); notes and README numbers; the plugin rebuilt (`build_aviutl2_plugin.ps1 -Tools -Test -Package`, `0 failures`, /MT bytes equal to /MD, the standalone host test with and without Vulkan via `celv2_test.auo2`) | as the checklist |
| 6 | **Publishing: the user's alone** | tag, push to Stou-1/celv2, the GitHub release and its zip, the plugin's release on Stou-1/celv2-aviutl2, the manual AviUtl2 export | the user's OK; not started by any session |

## 8. Schedule

Day 0 is the W3 merge, about 11-25. Days are working days of one session. BD runs and builds overlap under the CPU
mask; machine-alone slots wait for the user's go.

| Days | Work | Machine |
|---|---|---|
| 0 | R5 (about 1.5 h alone) | alone, user's go |
| 0-0.5 | V0: frame-log rows, `w4sim.py` on R5's log | - |
| 0.5-1 | V1: W4e switch; 33f run overnight (no-loss bar) | BD |
| 1-3.5 | V2, V3, V4: three switches; 33f runs (5 cells, no-loss bar) | BD |
| 3.5-5 | V7: W4a (exact); md5 rule | md5 runs |
| 5-7 | V6: W4b switch; 33f run (no-loss bar); B50 wall | BD |
| 1-7, in the background | 120f runs for whatever passed at 33f: about 1 day each (32 new encodes; the base's 32 rows are encoded once and reused). V2-V4 run as one set | BD |
| 7-7.5 | W4 merge: W4a on; every byte-changing switch off, passed or not; `/review-team` + Fable | - |
| 7.5-8.5 | R6 plus the graph's speed runs (about 5 h alone); the graph's BD in the background. Then the passed parts whose wall gain R6 shows are turned on in the default (one commit, md5 rule with the switch on) | alone, user's go |
| 8.5-10.5 | Release checks 1-5 (BD vs v0.3.0 about 1 day in the background; decoders 1 h; ctest 0.5 h; packaging 0.5 day) | BD |
| **about 11** | **Release-ready, handed to the user** (if the plan's candidates are done by then; else when they are) | - |

**If V2 and V3 both pass** (not expected, section 2.2): V5 is built before the release (user ruling). It goes in
after V6, days 7-13; the merge, R6 and the release checks follow, and the release-ready day moves from about 11 to
about 17. R6 then measures V5 with the V2-V4 set on.

**After the release (the preset track, about 25-30 days):**

| Days | Work |
|---|---|
| 6 | V5: W4d machinery (5 if W4b is in the same preset); not here if it was built before the release |
| 1 + 3 + 2 | P1-P3: preset switches, UMH-like search, EPZS/hex and diamond |
| 3 | P4: each rung's 120f BD and md5 |
| 2 + 3-4 + 1 | real trellis in SIMD, G2, C1 |
| 3 + 2 + 1-2 | filter statistics on the GPU, the ME shader, `fwd_dct()` / AVX-512 variants |
| runs | R7: the preset rungs' speeds, machine alone, then the graph again with the rungs as points |

## Open questions (the default in force meanwhile)

Numbers are kept from the first version, so "OPEN 3" means the same everywhere.

1. **RULED 2026-11-24 by the user (「損しない基準で可」): the bar for speed parts.** Ruling 1's bar asks for a gain
   (YUV <= -0.1%), so a part that only trades bytes for speed fails by construction. Byte-changing speed parts enter
   the default under the no-loss bar: mean YUV <= +0.05%, SS2 mean <= 0, no source's YUV over +0.3%, at 33f then
   120f, plus a wall gain in a machine-alone run. A fail goes to the presets (Terms, Summary 3, section 2.1).
2. **RULED 2026-11-24 by the user: V5 (W4d machinery, 6 days) before or after the next release.** Before the release
   if V2 and V3 both pass the no-loss bar (V5 then serves the default); otherwise after it, on the preset track
   (sections 2.2 and 8).
3. **The graph's machine-alone time** (about 4 h, libaom c0 included). **Default: the same slot as R6, on the user's
   go; libaom c0 on 2 sources only.**
4. **Version names.** **Default: encoder v0.4.0; the plugin v1.0.1** (the same plugin code, the new encoder bundled).
5. **The release's BD bar against v0.3.0.** **Default: mean YUV < 0 and SS2 mean <= 0; per-source figures recorded,
   not gated.**
6. **Is W4 inside "the planned work" the release waits for?** **Default: W4's exact parts, its 33f and 120f runs, R6
   and the default switch of what passed (days 0-8.5) are; the preset track is not.**
7. **The no-loss bar for the W4d set (new).** V2, V3 and V4 enter the default only together, with V5. Three passes of
   +0.05% each could add up to +0.15%. **Default: each switch alone must pass at 33f; the 120f run is on the set, and
   the set must meet the bar (mean YUV <= +0.05%).**
8. **V2 and V3 pass, V4 fails (new).** The ruling names V2 and V3. Without a global-motion variant that passes, V5
   overlaps little (section 2.2). **Default: V5 is built before the release only if V2, V3 and one global-motion
   variant (V4, or the fit on rows already final) pass.**
9. **What counts as a wall gain in R6 (new).** **Default: faster than the same exe with the switch off on md and yo
   33f (mean of 3) and on md 120f, by 0.5% or more** (the exact-speedups spec's revert line; section 6).
10. **Byte-changing items after W4 (new).** Tree pruning and fp32 were headed straight for the presets. **Default:
    the ruling covers them too: the no-loss bar first, the presets on a fail** (section 4).

## Changes of the 2026-11-24 review

Checked: every file:line against 46d4c1e, every figure against its source, and the no-loss ruling in every section.

| Where | Was | Now | Why |
|---|---|---|---|
| Terms; 2.2 "Check"; 3.3; 4; 7; 8 | "the BD gate" for speed parts; the expected-gate column written against the gain bar, with a correcting paragraph under it | the gain gate and the no-loss bar are two terms; every speed part is checked against the no-loss bar; one table of expected results | the ruling was applied in the Summary and 2.1 only |
| 2.1, Summary 3, OPEN 7 and 8 | V2-V4 could "pass" and enter the default alone | they are enablers: no wall gain alone, in the default only with V5, as a set | the ruling asks for a wall gain |
| 2.1, 6, 8 | a passed part was merged into the default before R6 | merged off; turned on after R6 shows the gain; 120f runs added to the schedule | the ruling's order: no loss at 33f and 120f, then the wall gain |
| 8 | V2-V4 in 2 days; release-ready on day 10 | 2.5 days (1.5 + 0.5 + 0.5, as 2.2 says); day 11, or 17 with V5 | the table did not add up; the V5 branch was missing |
| 2.2 V1, code | `chunk_coder.cpp:457` (`keep_shown`) | `codec_state.cpp:497`, `pipeline.cpp:512`, `:525` | line 457 is the `X_L0` test path, which sets `keep_shown` false |
| 2.2 V1, basis and gain | md 1 of 2 mini-GOPs; md -3 to -5%, 120f -2 to -5% | md 2 of 3 (F0: 16 + 8 + 8); md -5 to -8%, 120f -4 to -9%, with the bound shown | F0's log; the old count came from the frame-parallel design's estimate |
| 2.2 V4, V6, W4c, code | `encoder.cpp:1718`; `cpu_engine.cpp:39-40`; `pipeline.cpp:309-446` | `:1719`; `:36`, `:38`; `:313-450` (`collect()`) | the cited lines were a comment, the wrong statements, and a range across two functions |
| 2.2 V5 | "rows through r+3 final"; start after 16 of 24 steps | rows through r+2 final, row r+3 coded; 14 of 24 steps (16 if the filters need a row more) | the frame-parallel design's 2 + 1 rows; the filter row was counted twice |
| 3.1 | `--rd-pass 0` costs -10 to -18% | +10 to +18% | sign (`main.cpp:146` gives the gain of turning it on) |
| 3.2 sources | "plan 2350"; "r3, total120" | file and lines | the files were not named |
| 3.3 notes | full search "0.8 s of a 42 s md run"; kind `w` "46-60% of CPU" without a GPU | 0.8 s of the 60.0 s defD run; 18-22% of CPU, 5-6% of wall (speed1122) | the timed run was defD's; 46-60% predates the 11-21 kernel speedups |
| 3.3, 3.4 | the report's stage 3 (diamond) built in P3 but used by no rung | a second `fastest` cell in P4 | the report has four stages, the ladder used three |
| Summary 5 | B0 "about 5x faster" | 5 to 8 times (md 5.3, yo 7.9) | r3 |
| 4, G2 | "estimate before R" | of the default's CPU before R; not re-measured | the RD-on-GPU spec counts it after R, as a share of the CPU before R |
| 5 | SVT p2 and libaom c0 rows reused from `m4.csv` | PSNR reused; SS2 scored from the kept streams | `m4.csv` has no SS2 column |
| 6 | R5 in `celv2-bench\r5\` | `speed5\`, `speed6\`, `w4par\` | `r5` and `w4` exist and hold other runs |
| 7 | `release\v0.3\CUT_CHECKLIST.md` | its full path | it is not in the repository |

Not changed, checked equal to the source: section 1's table (F0), 2.3's memory figures (`w3\mem\mem_log.txt`), 3.2's
BD figures, the R3 walls and CPU-s, section 5's exes and sha256 prefixes, section 7's checklist step numbers.

## Changes of the R4 swap (2026-11-24)

R4's figures replaced R3's wherever R4 timed the same thing.

| Where | Was (R3) | Now (R4) | Why |
|---|---|---|---|
| Summary 5 | B0 5 to 8 times faster | 3.6 to 4.5 times faster than the default at 46d4c1e | R3 compared B0 with R's exe; the default is 30-40% faster since |
| 1 | - | F0's md run (34.6 s) against R4's (28.1 s) | F0's run was about 23% slower; the cause was not checked |
| 3.2, B0's row | md 7.9 against 42.1 s, yo 7.6 against 59.9 s; 67 against 718 CPU-s | md 7.7 against 28.1 s, yo 7.5 against 34.0 s; 61 against 521 CPU-s; R's exe kept beside it | r4 |
| 3.3 | `fastest` -80 to -87%; `faster` -55 to -70% | -72 to -78%; -50 to -65% | r4; the 25% spacing rule |
| 4, filters on the GPU | 95 ms of a 2.06 s chain frame; wall -1 to -4% | 94 ms of 1.30 s; -1 to -2% (-4% at most with the CDEF search) | r4's profile gives each filter's wall |
| 5, the W1+G1 point | default (`CELV2_RD_SHARE` auto) | unset, which is 0 | `pipeline.cpp:144-150`: unset is 0, not auto |
| 6 | - | 6.1: R4's table and the proposal to make `CELV2_RD_SHARE` 8 the default (waits for the B50); R5 gains the B50 runs | the working session's note on R4 |

**Kept from R3**, because R4 did not time them: V6's md 60.0 s on the 5090 against 69.7 s on the B50, and the full
search's 0.8 s and 4.8 s (3.3's notes). Both are defD's exe.

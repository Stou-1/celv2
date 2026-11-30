# Intra blocks in inter frames, parts 1 and 2 (row 5): built and gated

2026-11-16, branch t1/intra-in-inter from a0ab0c1. Spec: docs/superpowers/specs/2026-11-16-intra-in-inter-design.md.
Part 0 (`--rd-intra 1`) was run by the main session (it failed and stays in `--preset max`); everything here is on the
default, without `--rd-intra`. Measured numbers only; the scripts and every bd.csv are in celv2-bench\r5.

## Verdicts

| Part | Gate (33 frames, 8 sources) | Verdict |
|---|---|---|
| 1, `--intra64-inter 1`, charge 0-32 x scale 1.0 / 1.1 | best cell = X_G11's own (32 bits, x1.1): Dragon Maid -0.42%, Angel Beats -1.28% YUV | **miss** (bar -1% and -1.5%). Lower charges lose on every anime source |
| 2, `--intra64-alt M`, against the default (part 1 missed) | M 2: Dragon Maid -1.66%, Angel Beats -1.81%, mean -0.565% YUV; M 100: -1.79%, -1.80%, -0.584% | **miss on Dragon Maid** (bar -2%); Angel Beats and the mean pass |
| 2, mechanism check (diagnosis B's build, Dragon Maid L1) | 29.3% of the leaves coded the alternative at M 2 | **miss** (bar: half) |
| 2, 120-frame final, M 2 | YUV mean **-1.257%** (Dragon Maid -2.31%, Angel Beats -3.47%), PSNR-Y worst +0.07%, SSIMULACRA2 -2.31% (no source worse) | passes the row's final line (-0.5%) and the common bar |

Both settings were committed off by default (the same bytes; b0192e2). Part 2 misses its 33-frame gate by 0.2-0.3 points
on Dragon Maid and its mechanism check, yet passes the 120-frame final by a wide margin. **The plan session then decided
the flip** (it takes effect at the merge into feat/intra-rd): `--intra64-alt` is **2 by default** on this branch since the
follow-up commit (see "Default on"); `--intra64-inter` stays off (the plan gates it again after row 2 and removes it on
another miss).

## Default on: `--intra64-alt 2` (follow-up)

- The check asked first: with `--intra64-alt 2`, are S1, g_air and g_yo (33 frames q130, `--workers 2`) the same bytes at
  CELV2_RD_SHARE=0 and 8? Before the fix: S1 and g_yo the same, **g_air different**.
- Why: not the alternative. a0ab0c1 itself, with no setting, gives other bytes on g_air at share 8 (md5 F18CEE94 at 0,
  9F5CEAF9 at 8; S1 and g_yo the same). CELV2_RD_VERIFY=1 at share 8 stops on g_air at the first intra trial whose GPU slot
  is not the CPU's J (e.g. superblock (64, 0) block 90, mode 1: 313626024 against 313691560), the gap a multiple of 2^16 in
  each case seen; test_vk_kernels' `rd_scoring_matches_cpu` fails the same way on a0ab0c1.
- First done (5fad19c): the GPU's share stayed off while `--intra64-alt` was above 0. **Reverted**: the cause was the
  shader compiler, not the GPU's code. The build folder had found the Vulkan SDK's slangc (1.4.363) instead of
  slang-2026.19 (`%LOCALAPPDATA%\bin\slang-2026.19`, the one wt-mvs's builds use). Rebuilt with slang-2026.19 (build_s):
  `rd_scoring_matches_cpu` passes, and share 0 and 8 give the same bytes on all three sources, with `--intra64-alt 0`
  and with the default. `--intra64-alt` no longer touches the share (pipeline.cpp, main.cpp's text). cmake/vulkan.cmake
  now refuses any slangc whose `slangc -v` is not 2026.19 (the SDK's says 2026.17-25), with a message naming
  CELV2_SLANGC (its own commits; README one line). CELV2_RD_VERIFY=1 at share 8 on g_air with the default: no
  mismatch in 561 superblock rows on the GPU, md5 5AD111E0 (share 0's).
- md5 (S1 / g_air / g_yo, 33 frames q130, `--workers 2`, slang-2026.19; celv2-bench\r5\fin):

  | Build | share 0 | share 8 |
  |---|---|---|
  | `--intra64-alt 0` | FBD9EB0A / F18CEE94 / E980E16C | FBD9EB0A / F18CEE94 / E980E16C |
  | default (`--intra64-alt 2`) | B33A1EF6 / 5AD111E0 / 61F03425 | B33A1EF6 / 5AD111E0 / 61F03425 |

  `--intra64-alt 0` is a0ab0c1's bytes; the default is `--intra64-alt 2`'s bytes before the flip.
- Test `cli_intra64_inter`: the default equals `--intra64-alt 2` and differs from `--intra64-alt 0` on the flat clip, and
  CELV2_RD_SHARE=8 (now with the GPU scoring) gives the default's bytes; `--intra64-inter 1` is tested with
  `--intra64-alt 0`. test_cli (run directly, a private TEMP, the PC at 100% from other gates: about 7 h) exits 0;
  test_vk_kernels passes alone (one run beside four share-8 encodes failed only its timing case
  `free_does_not_wait_for_others`).
- scripts\test.ps1 on the default-on build (the PC saturated by other gates, our encodes at a few % of a core):
  - 33 of 37 pass. test_vk_kernels fails as on a0ab0c1 (`rd_scoring_matches_cpu`, above: the SDK's slangc; it passes
    with slang-2026.19); gui_tests fails the same 2
    process-list cases as before the flip (84 / 97, 11 skipped).
  - test_cli hit its time limit (1200 s); its limit is now 2400 s (CMakeLists.txt; an encode costs +86% CPU by
    default). Run directly instead: the first 22 cases (to `cli_target_size_workers`) passed in one process; the other
    35 ran one process each, each in its own TEMP. 31 passed; `cli_auto_falls_back_without_gpu` and
    `cli_warns_on_clamped_tiles` read files that earlier cases write (`celv2_cli_dev_gpu.ivf`, `celv2_cli_in.y4m`), so
    they failed alone and pass run after those cases; `cli_memory_limit` and `cli_psy_rd` were still running when this was
    written (<home>\celv2-bench\r5\clipar\<case>\err.txt; both passed before the flip).

## What was built (b0192e2)

- `--intra64-inter 0|1` (RdPassParams::intra64_inter): inter frames' pass scores 64x64, 64x32 and 32x64 intra in every
  mode, as `X_G11` did in the oracle build. Their charge (`intra64_bits`, default 32) and the x1.1 scale (`intra64_scale`,
  default on) are separate from the sizes under 64, which keep `kIntraInInterBits`; X_I64C / X_I64S set them for the
  sweep. The GPU's share of the pass's trials is turned off with it (its slots have no such trials).
- `--intra64-alt M` (RdPassParams::intra64_alt): after the pass picks a whole 64x64's tree in an inter frame, its best
  64-size intra choice (one 64x64 or two 64x32 / 32x64 halves, each in its best mode, priced from the source with the
  modes' bits and the partition's, no charge, no scale) becomes a W3 alternative (`SbDecision::alts`) where its J is at most
  M times the tree's. `TileCoder::trial_64()` codes both for real (CDF bits, luma and chroma error, the coder's own mode,
  angle, chroma and CfL searches) and keeps the cheaper. The pass's tree is today's. A 64x64 past the frame's edge gets
  none (shortcut in the code). With CELV2_WIDE=3's X_ALTS the pass's extra runs take no intra alternative.
- CELV2_RD_STATS: `intra64-alt N 64x64s, P% with the alternative, K alternatives coded`.
- Test `cli_intra64_inter`: both settings decode equal to `--recon`, `--workers 1` and 2 give the same bytes, the
  alternative is coded on a glyph clip that turns flat and never on a static noise texture.

## Part 1: the charge and the scale on the three 64 sizes (33 frames)

BD-rate new against a0ab0c1, PSNR-YUV 6:1:1 per source, the means of YUV, Y and SSIMULACRA2 (SS2), Dragon Maid's SS2
beside them (plan ebaf953). Bar: Dragon Maid -1% and Angel Beats -1.5% YUV.

| Charge, scale | YUV mean | Y mean (worst) | SS2 mean | md SS2 | air | md | am | ck | ab | yo | cr | pa |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0, x1.0 | +3.083 | +2.942 (+8.82) | +3.227 | -3.36 | +8.69 | +2.50 | +2.52 | +7.53 | +0.29 | +3.54 | -0.12 | -0.28 |
| 0, x1.1 | +2.258 | +2.090 (+6.65) | +1.924 | -4.39 | +6.48 | +2.52 | +1.37 | +6.69 | -1.21 | +2.24 | -0.03 | +0.00 |
| 8, x1.0 | +1.309 | +1.374 (+3.61) | +0.772 | -4.45 | +3.60 | +1.07 | +1.86 | +3.04 | -0.11 | +1.51 | -0.13 | -0.37 |
| 8, x1.1 | +0.576 | +0.597 (+2.00) | -0.328 | -7.72 | +1.54 | +0.05 | +1.01 | +2.18 | -0.83 | +0.73 | -0.03 | -0.04 |
| 16, x1.0 | +0.472 | +0.538 (+1.45) | -0.216 | -8.50 | +1.15 | -0.14 | +1.57 | +0.77 | -0.20 | +0.97 | -0.05 | -0.29 |
| 16, x1.1 | +0.139 | +0.148 (+0.50) | -0.464 | -6.91 | +0.54 | -0.12 | +0.57 | +0.32 | -0.50 | +0.31 | +0.03 | -0.04 |
| 24, x1.0 | +0.217 | +0.269 (+1.12) | -0.440 | -6.11 | +1.01 | -0.38 | +1.20 | +0.26 | -0.29 | +0.28 | -0.03 | -0.31 |
| 24, x1.1 | -0.012 | -0.015 (+0.35) | -0.579 | -6.35 | +0.30 | -0.41 | +0.53 | +0.17 | -0.82 | +0.22 | +0.03 | -0.12 |
| 32, x1.0 | +0.158 | +0.226 (+0.73) | -0.179 | -4.20 | +0.75 | -0.41 | +0.82 | -0.02 | -0.16 | +0.56 | -0.03 | -0.26 |
| **32, x1.1** (X_G11) | **-0.115** | -0.112 (+0.27) | -0.458 | -4.01 | +0.29 | -0.42 | +0.24 | +0.30 | **-1.28** | +0.04 | +0.00 | -0.09 |

- The 32 / x1.1 cell repeats the oracle gate of X_G11 (celv2-bench\gates16\bd_g11.txt) to the third decimal: the setting
  is X_G11's trials as built.
- Best cell per source (YUV): air, am, ab, yo at 32 x1.1; md at 24-32 (-0.41 / -0.42, within noise of each other); ck at
  32 x1.0; cr and pa at 8 x1.0 (-0.13, -0.37). By the spec's letter the best charges differ by 24 bits (cr, pa against
  the rest), so "the constant failing as predicted" holds; but the two that prefer 8 are live action and gain under 0.3
  points from it, while every anime source loses steadily as the charge falls (air +8.7% at 0). The spec's expectation
  (flat anime wants a small charge) is **not** what was measured: with the trials judged from source edges, a smaller
  charge on 64 intra loses on exactly the flat anime sources. It agrees with the spec's reading that the charge stands in
  for the source-edge error, and that only coding the block (part 2) removes it.
- SSIMULACRA2 gains everywhere from 8 x1.1 up on Dragon Maid (-4 to -8.5%) while PSNR does not follow.

## Part 2: the 64 intra block decided by coding it (33 frames)

Against a0ab0c1 (part 1 missed, so the default is part 2's base). Bar: Dragon Maid -2%, Angel Beats -1.5%, mean -0.5% YUV.
M 3, M 100 (every whole 64x64 gets the alternative) and part 1's best with M 2 were added after the spec's three margins.

| Margin | YUV mean | Y mean (worst) | SS2 mean | md SS2 | air | md | am | ck | ab | yo | cr | pa |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1.25 | -0.527 | -0.291 (+0.11) | -2.145 | -7.20 | -0.07 | -1.33 | -0.05 | +0.05 | -1.80 | -0.10 | -0.21 | -0.70 |
| 1.5 | -0.553 | -0.280 (+0.17) | -2.346 | -8.27 | -0.04 | -1.46 | -0.05 | +0.01 | -1.82 | -0.15 | -0.21 | -0.69 |
| **2** | **-0.565** | -0.283 (+0.25) | -2.396 | -8.44 | -0.04 | **-1.66** | +0.03 | +0.03 | **-1.81** | -0.16 | -0.21 | -0.69 |
| 3 | -0.577 | -0.296 (+0.25) | -2.370 | -8.34 | -0.04 | -1.73 | +0.03 | +0.02 | -1.80 | -0.19 | -0.21 | -0.69 |
| 100 | -0.584 | -0.303 (+0.25) | -2.389 | -8.48 | -0.04 | -1.79 | +0.03 | +0.02 | -1.80 | -0.19 | -0.21 | -0.69 |
| part 1 (32, x1.1) + M 2 | -0.433 | -0.179 (+0.45) | -1.922 | -8.30 | +0.36 | -1.54 | +0.35 | -0.10 | -1.66 | +0.03 | -0.17 | -0.74 |

- No source's SSIMULACRA2 is worse than +0.05% in any margin; no PSNR-Y over +1%.
- Part 2 against part 1's best cell (the spec's anchor had part 1 passed), M 2: YUV mean -0.450%, Dragon Maid -1.25%,
  Angel Beats -0.53%.
- Part 1's trials and part 2 together are worse than part 2 alone: the pass's 64 intra choices from source edges take
  64x64s the coder would not.
- Low half of the rate range (the lower half of the overlapping PSNR interval, the same cubic): M 2 -0.962% YUV mean,
  M 100 -1.002% (no worse: the bar holds; am +0.16% is the only source above 0).

The share of inter frames' whole 64x64s given the alternative, and of those coded with it (q130, 33 frames):

| Source | M 1.25 given | M 1.5 given | M 2 given | coded at M 2 (of all 64x64s) |
|---|---|---|---|---|
| air | 14.0% | 25.3% | 46.7% | 31 (0.2%) |
| md | 87.7% | 88.6% | 90.4% | 2187 (14.2%) |
| am | 19.6% | 31.3% | 53.4% | 271 (1.8%) |
| ck | 24.5% | 30.4% | 40.3% | 67 (0.4%) |
| ab | 47.4% | 51.8% | 57.8% | 1919 of 6820 (28.1%) |
| yo | 22.5% | 33.6% | 44.1% | 168 (1.1%) |
| cr | 28.3% | 44.6% | 70.4% | 84 (0.5%) |
| pa | 50.7% | 67.5% | 84.6% | 1083 (7.1%) |

The alternatives coded barely move with the margin (Dragon Maid 2085 -> 2187): where the coder takes the intra block the
pass's estimate was already close. The margin only decides how many 64x64s are coded twice.

### Mechanism check (diagnosis B's build)

Build: diagnosis B's 50bca78 with this branch's patch applied (a detached worktree, wt-r5-oracle; wt-diagB untouched)
and one oracle-only log line in `trial_64()` (display, position, which tree was kept; both in
celv2-bench\r5\mech_oracle.patch). Dragon Maid, level 1 (avmenc's partitions), the four q, `--intra64-alt 2`; the
margin is measured against the pass's own tree's J (the forced tree's J is not summed). Joined with the `X_G11` dumps
(celv2-bench\l1l2\diagb_g11\diff) on frame and 64x64: the leaves of 64 sizes that are class s with avmenc's choice intra.

| q | Leaves | Alternative offered (area) | Coded with it (area) |
|---|---|---|---|
| 100 | 7412 | 86.6% | 25.5% |
| 130 | 7064 | 86.7% | 26.0% |
| 160 | 4093 | 81.4% | 34.9% |
| 190 | 2370 | 72.3% | 41.2% |
| all | 20939 | 84.0% | **29.3%** |

- **Miss** (bar: half). At q130, 96% of that area lies in 64x64s that avmenc coded wholly intra (27.1% of it coded the
  alternative); the rest, where avmenc mixed intra and inter, 1.5%.
- trial_64()'s lambda is not the cause: x0.5 gives 24.6%, x2 gives 27.3% (q130, X_TL).
- So on 70% of avmenc's intra area, CelV2's coder codes its own tree (inter there) cheaper than the intra block, by its
  own J. avmenc's choice there is not reproduced by coding the block in CelV2; what avmenc gains from it (its rdmult per
  layer, the later frames that reference the block) is not in trial_64()'s one-64x64 comparison (the spec's limits).

## 120-frame finals (part 2)

| Margin | YUV mean | Y mean (worst) | SS2 mean (worst) | air | md | am | ck | ab | yo | cr | pa | Low half YUV |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | **-1.257** | -0.603 (+0.07) | -2.312 (-0.12) | -1.90 | -2.31 | -0.19 | -0.35 | -3.47 | -1.26 | -0.10 | -0.49 | -1.821 |
| 100 | -1.268 | -0.600 (+0.07) | -2.336 (-0.12) | -1.90 | -2.34 | -0.19 | -0.53 | -3.40 | -1.22 | -0.10 | -0.49 | -1.867 |

M 100 adds 0.01 points for 35% more CPU than M 2 (speed below); M 2 is the cell to take.

SSIMULACRA2 per source at M 2: air -1.83, md -5.43, am -0.92, ck -2.03, ab -5.42, yo -1.42, cr -0.12, pa -1.33%. At 120
frames the gain is twice the 33-frame one: air (-0.04 -> -1.90) and yo (-0.16 -> -1.26) gain where the 33 frames showed
nothing. Why (content past frame 33, longer GOPs) was not examined.

## Correctness, off, speed

- Off (no setting): S1 (s1cut, 33 frames q130, --workers 2), g_air and g_yo (33 frames q130) md5 equal to a0ab0c1.
- avmdec and dav2d equal to `--recon` on 8 sources x 4 q (33 frames): `--intra64-alt 2` and `--intra64-inter 1`: all 32
  equal each.
- scripts\test.ps1 (a private TEMP; the PC shared with up to 20 encodes of other gates): 32 of 37 passed in the run.
  test_ippp, test_pipeline_sync and test_cli hit their ctest time limits (300 / 300 / 1200 s) and pass when run directly
  (4 min, 35 s, 82 min). test_vk_kernels' `rd_scoring_matches_cpu` fails the same way on a0ab0c1 itself (the same slot
  values; not this change; the SDK's slangc, see "Default on": it passes with slang-2026.19). gui_tests: 84 of 97, the 2 failures (`runner_cancel_stops_quickly`, `runner_low_priority`)
  read the PC's process list, which other agents' encodes fill; the GUI does not use these options.
- Speed, S1 33 frames q130, CPU a frame (CELV2_PROFILE), 3 rounds interleaved: base 1897 / 1867 / 1924 ms; `--intra64-alt 2`
  3568 / 3550 / 3480 (+86%); `--intra64-alt 100` 4679 / 4873 / 4757 (+152%); `--intra64-inter 1` 3030 / 3005 / 3074 (+60%).
  fps was 0.29-1.47 with the PC shared with other gates and is not comparable. Not a bar; the cost is the second coding
  of each 64x64 with an alternative (and the alternative's 5 x 13 intra estimates).

## Overlaps (merges later)

- src/pipeline.cpp, the GPU-share condition in `launch()`: changed here (`!cfg_.intra64_inter`), in wt-mvs and in
  wt-w4: a three-way textual conflict, one condition each.
- src/core/rd_pass.cpp: here the 64 intra branch of `block()` (lines 610-627), the new `Pass::intra64_alt()` after
  `square()`, and the end of `rd_pass_sb()`; wt-mvs changes `block()`'s inter trials just below (644-755); wt-w4
  changes `rd_pass_sb()` near its end (991) and the intra side: expect conflicts in `rd_pass_sb()` with w4.
- src/core/rd_pass.h `RdPassParams`: all three add fields (here after `intra64`; theirs at the end).
- src/core/encoder.cpp: `trial_64()` here (one count); wt-mvs and wt-w4 change other functions.
- The order the spec asks stage B to keep holds: the pass's choice first, then the intra alternative coded against it in
  `trial_64()`; `alts` is unchanged in form.

## Questions, with the defaults taken

1. Part 2 misses its 33-frame gate on Dragon Maid (-1.66 / -1.79% against -2%) and its mechanism check (29% against half),
   but passes the 120-frame final (YUV -1.26%, every source better, SSIMULACRA2 -2.31%). Make `--intra64-alt 2` the
   default? Answered by the plan session: yes, 2 by default, the flip at the merge into feat/intra-rd ("Default on").
2. Part 1 misses: `--intra64-inter` stays a setting, off, at X_G11's 32 bits x1.1 (its best cell). Remove it instead?
   Answered: kept off; the plan gates it again after row 2 (W4) and removes it if it misses again.
3. The option names `--intra64-inter` and `--intra64-alt` were chosen here (the spec left them to the main session).

## Reproduce

celv2-bench\r5: base.exe (a0ab0c1), p.exe (b0192e2), seed_old.py (the old side once), gate.ps1 / sweep.ps1 with
cells1.txt and cells2.txt (33-frame cells), final120.ps1 (120 frames, per source in parallel), table.py and low.py (the
tables), mech.py (mechanism check, oracle.exe), share.py, decode_check.py, speed.ps1, share_md5.ps1 (the GPU-share md5
check; p2.exe is the default-on build). Every BD number above is b0192e2 with the setting given explicitly; the default-on
build gives the same bytes for `--intra64-alt 2` (S1, g_air, g_yo md5).

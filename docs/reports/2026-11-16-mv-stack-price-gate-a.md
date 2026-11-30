# MV-stack price, stage A: the gate (2026-11-16)

Spec: docs/superpowers/specs/2026-11-15-mv-stack-price-design.md (55e0f9c, amended 9fd4493, 6ecdfb1, 8a798c9).
Under the amendments stage A's BD-rate bars are what this report states, not a stop: only the mechanism check
(not run here, see the end) decides stage B.

## How

- Code: gate/mv-stack-price, 22cbd3b. `mvd_comp_bits()` moved to gpu/inter_common.h (product; no value
  changes). The rest is under the CMake option `CELV2_MVS_GATE` (core/mv_stack.*; nothing in the product build):
  - `X_MVS_OUT=<file>`: the coder writes, for every block of an inter frame (intra and skip-mode blocks too), the
    first `max_drl_bits + 1` (5) MVs of each single reference's stack, `av2_find_mv_refs()` called on the coder's
    state at the block's mode info (mode NEWMV, the reference set, skip mode and IntraBC off, restored after),
    per 8x8 cell the block covers; a 4x4 / 8x4 / 4x8 block its top left cell, the first block of a cell kept.
    The single-reference path checks what was written against the stack it reads itself and throws on a
    difference (it never threw in these runs).
  - Frames are keyed by the display order hint and the references' display order hints (a GOP trial or another
    chunk codes a frame with other references). Every file here had distinct keys (33 frames: 31-32 inter frames
    a file; Dragon Maid 120 frames: 118).
  - `X_MVS_IN=<file>`: `Pass::inter_side()` prices each single trial against the stack of the cell at the
    trial's top left: NEARMV's symbol + (i + 1) where entry i equals the MV, else NEWMV's + (k + 1) + `X_MVW` x
    the two `mvd_comp_bits()` against the nearest entry k (L1, the first such), as BlockWriter estimates them.
    Compound: each MV against its own reference's stack as the NEWMV row, summed, beside today's NEW_NEWMV
    symbol (the amended spec's stage A form). No stack in the cell: today's price.
  - `X_MVN=1`: S_r[0], S_r[1] of each reference with an engine candidate also scored, where not tried already
    (it keeps the GPU from scoring the pass's trials: they have no slot). `X_MVCB=<bits>`: `kSideCompBias`.
  - "{q}" in a file name is the --qindex, so one bd_run.py `NEW_ENV` serves every point.
- Builds: `head.exe`, 55e0f9c's product build; `gate.exe`, the gate build (both with slang 2026.19, see Tests).
- BD: tools/c17/bd_run.py (with SSIMULACRA2, 5a1866f), 33 frames, the 8 sources, q100 / 130 / 160 / 190, `--refs 7
  --workers auto`, anime with `--tune animation`, against `head.exe`; one bd_run.py per source in parallel, the
  rows then merged into one work dir and bd_run.py run there for the table. Run 1's `head.exe` rows are every
  configuration's old rows. Work dirs: celv2-bench\c17\mvs_gate\<configuration>\all (result.txt, bd.csv).
- Run 1: `gate.exe` with `X_MVS_OUT`, against `head.exe`: the same bytes at all 32 points (BD 0.000% on every
  metric), so run 1 is HEAD's encode and its stacks are HEAD's.
- Run 2 (every configuration below): `X_MVS_IN` = run 1's stacks, `X_MVS_OUT` its own. Run 3: `X_MVS_IN` = run
  2's stacks at the same setting.
- Load: other sessions' encodes and tests ran beside these all along (the machine at 100%); speed was not
  measured. One encode (pa q100, X_MVW 0.5, weight 0.035) died with an access violation once; rerun alone 5
  times (with and without `X_MVS_OUT`, 4 at once) it gave the same bytes every time and the cell was resumed.

## Same bytes when off

| Source (33 frames, q130, `--refs 7 --workers 2`) | 55e0f9c product | branch product | gate build | gate build, `X_MVS_OUT` |
|---|---|---|---|---|
| S1 mxam600 (`--tune animation`) | f554ca65... | same | same | same |
| s1cut (16 frames in the file) | fbd9eb0a... | same | same | same |
| g_air (`--tune animation`) | f18cee94... | same | same | same |
| g_yo | e980e16c... | same | same | same |

The branch's product build (the `mvd_comp_bits()` move) and the gate build without the switches give 55e0f9c's
bytes; `X_MVS_OUT` changes no byte either (also run 1, 32 points).

## Tests (the gate build)

- First run: test_vk_kernels `rd_scoring_matches_cpu` failed, and failed the same way on a fresh 55e0f9c build.
  Cause: a new build dir finds the Vulkan SDK's slangc (C:/VulkanSDK/1.4.363.0) before slang 2026.19, which the
  repository's own build uses; three shaders (c17_lee, rd_tx, c17_drop) then differ and the GPU's slots no longer
  equal the CPU's. All builds here were reconfigured with `CELV2_SLANGC` = slang 2026.19: every .spv equals
  the main checkout's build, and the md5s above were taken again with these builds (the same).
- scripts\test.ps1 then: 33 of 37 pass, test_vk_kernels included. The 4 others timed out (test_ippp,
  test_pipeline_sync 300 s; test_cli 1200 s; gui_tests 300 s) with the machine at 100% from other sessions. A ctest
  rerun with a longer limit kept the tests' own limits, and test_cli then also failed checks (the encoder exiting
  1); its files have fixed %TEMP% names, and another worktree's test_cli was running with the same names. Run
  directly with a private TEMP and no limit: test_ippp passes (235 s), test_pipeline_sync passes (108 s), test_cli
  passes (3027 s). gui_tests fails 2 cases, `runner_cancel_stops_quickly` ("child processes still running") and
  `runner_low_priority` (one process at Normal priority among BelowNormal ones); 55e0f9c's gui_tests, run right
  after under the same load, fails the same two the same way. The GUI does not use the changed code.

## The gate: price alone (`X_MVW` x the pass's bit weight)

BD-rate (%) against HEAD, means of the 8 sources (YUV 6:1:1 / Y / SSIMULACRA2):

| `X_MVW` \ `X_RDW` | 0.025 | 0.03 (HEAD's) | 0.035 |
|---|---|---|---|
| 1.0 | +1.155 / +1.228 / +0.544 | +1.369 / +1.714 / +0.139 | +1.774 / +2.247 / -0.153 |
| 0.5 | **+0.601 / +0.569 / +0.374** | +0.664 / +0.894 / -0.258 | +1.031 / +1.400 / -0.660 |

The best cell is `X_MVW` 0.5 at 0.025. Per source (YUV / Y / SSIMULACRA2):

| Source | 0.5, 0.025 | 0.5, 0.03 | 1.0, 0.025 | 1.0, 0.03 |
|---|---|---|---|---|
| AIR | +1.278 / +1.038 / +1.132 | +0.989 / +1.046 / +1.063 | +1.922 / +1.728 / +2.372 | +1.692 / +1.624 / +1.538 |
| Dragon Maid | -1.168 / -1.138 / -3.026 | -0.948 / -0.673 / -4.462 | -1.225 / -1.269 / -4.195 | -0.934 / -0.585 / -6.081 |
| AM | +0.423 / +0.232 / +1.706 | -0.094 / -0.091 / -0.827 | +0.386 / +0.347 / +1.527 | -0.016 / +0.125 / -0.543 |
| chika | +0.500 / +0.529 / +0.006 | +0.905 / +1.250 / +0.507 | +1.378 / +1.643 / +2.249 | +2.134 / +2.640 / +1.784 |
| Angel Beats | +1.057 / +1.033 / +2.353 | +1.722 / +1.961 / +2.828 | +1.363 / +1.438 / +1.162 | +1.862 / +2.269 / +3.570 |
| 蜷画搗 | +0.182 / +0.076 / -0.135 | -0.423 / -0.024 / -1.500 | +0.496 / +0.470 / -0.245 | +0.233 / +0.950 / -0.690 |
| crowd_run | +1.817 / +1.839 / +0.712 | +2.012 / +2.212 / +0.310 | +3.361 / +3.516 / +1.383 | +3.845 / +4.096 / +1.118 |
| park_joy | +0.716 / +0.943 / +0.247 | +1.148 / +1.469 / +0.014 | +1.557 / +1.950 / +0.098 | +2.133 / +2.597 / +0.416 |
| **Mean** | **+0.601 / +0.569 / +0.374** | +0.664 / +0.894 / -0.258 | +1.155 / +1.228 / +0.544 | +1.369 / +1.714 / +0.139 |

(0.035: 1.0 has ck +2.834, ab +3.123, cr +4.275 YUV; 0.5 has ck +2.324, ab +1.984, cr +2.370; both in their
result.txt.) Half the weight on the difference bits is better in every column, as the first try found; a lower
pass weight is better on YUV and Y, a higher one on SSIMULACRA2. Dragon Maid is the only source that gains on
every cell.

## With the stack trials (`X_MVN=1`), at 0.025

| Source | `X_MVW` 0.5: against HEAD | against the price alone (0.5) | `X_MVW` 1.0: against the price alone (1.0) |
|---|---|---|---|
| AIR | +1.434 / +1.059 / +2.178 | +0.155 / +0.024 / +1.041 | +0.476 / +0.333 / +0.310 |
| Dragon Maid | -0.693 / -0.684 / -0.918 | **+0.480** / +0.459 / +2.185 | **+0.906** / +1.067 / +5.861 |
| AM | +0.446 / +0.204 / +0.762 | +0.022 / -0.028 / -0.938 | -0.034 / -0.253 / +0.381 |
| chika | +0.799 / +0.685 / -0.070 | +0.293 / +0.150 / -0.094 | **+0.521** / +0.006 / +0.233 |
| Angel Beats | -1.219 / -1.476 / -1.369 | -2.244 / -2.474 / -3.635 | -2.337 / -2.708 / -2.045 |
| 蜷画搗 | +0.392 / +0.061 / +0.080 | +0.210 / -0.015 / +0.216 | -0.117 / -0.114 / +0.215 |
| crowd_run | +1.771 / +1.747 / +1.017 | -0.046 / -0.091 / +0.303 | +0.108 / +0.001 / +0.364 |
| park_joy | +0.785 / +0.954 / -0.061 | +0.068 / +0.010 / -0.306 | +0.002 / -0.092 / +0.287 |
| **Mean** | **+0.465 / +0.319 / +0.202** | -0.133 / -0.246 / -0.154 | -0.059 / -0.220 / +0.701 |

(`X_MVW` 1.0 with `X_MVN` against HEAD: +1.095 / +1.003 / +1.226.) The trials do what diagnosis B said for
Angel Beats (-2.2 to -2.3% YUV against the price alone) and cost on Dragon Maid.

- **Keep rule for `X_MVN`** (6ecdfb1: no source over +0.3% YUV against the price alone at 33 frames): not met at
  either weight (Dragon Maid +0.480% at 0.5; Dragon Maid, AIR and chika at 1.0). **AM: +0.022% / -0.034% YUV.**
- **AM's bytes at q130 with `X_MVN=1`** (the amended mechanism check's bar, here on the gate's product path):
  371182 against the price alone's 368258, **+0.79%** (0.5); +0.84% at 1.0; against HEAD's 367408, +1.03%. Over
  the 0.5% bar. Under stage A that may be the stale stack (the trials are run 1's S_r[0..1], not the stack the
  block is coded with); stage B is where that is told apart.

## kSideCompBias swept again (the 9fd4493 amendment), price alone at 0.5, 0.025

| `X_MVCB` (bits) | against HEAD | against 20 (today's) |
|---|---|---|
| 0 | +0.698 / +0.561 / +1.541 | +0.101 / -0.004 / +1.177 |
| 10 | **+0.435 / +0.358 / +0.594** | -0.161 / -0.208 / +0.227 |
| 20 | +0.601 / +0.569 / +0.374 | 0 |

Not monotone; 10 is the best mean on YUV and Y, 20 on SSIMULACRA2. In stage A a pair is two single NEWMV prices,
not the pair's own stack, so this is no value for stage B's form (where the spec sweeps it again).

## Run 3 (drift), at 0.5, 0.025

Run 3 (run 2's stacks) against HEAD: +0.657 / +0.625 / +0.500 (YUV / Y / SSIMULACRA2), against run 2's +0.601 /
+0.569 / +0.374. **+0.057 points on the YUV mean**, within the 0.3 bar; per source -0.15 (AM) to +0.21 (AIR)
against run 2 directly. Stacks nearer the encode's own decisions did not help, so the stale stack does not
explain the loss of the price alone; if anything stage A overstates slightly (run 3 is a little worse). Run 3 at
the `X_MVN` setting was not run (its run 2 is not the best setting by the bars, and none passes).

## Verdicts by the spec's bars (information, not a stop)

| Configuration | YUV mean <= -0.5% and md or ab <= -1.5% | Y: no source over +1% | SSIMULACRA2 mean <= 0% (sources over +1%) |
|---|---|---|---|
| 1.0, 0.025 | no (+1.155) | no | no (air, am, ck, ab, cr) |
| 1.0, 0.03 | no (+1.369) | no | no (air, ck, ab, cr) |
| 1.0, 0.035 | no (+1.774) | no | -0.153 at 33 frames, turns on md: no with md at 120 frames (air, ck, ab) |
| 0.5, 0.025 | no (+0.601) | no | no (air, am, ab) |
| 0.5, 0.03 | no (+0.664) | no | -0.258 at 33 frames, turns on md: no with md at 120 frames (air, ab) |
| 0.5, 0.035 | no (+1.031) | no | yes, -0.660 (ab), not on md alone (-0.07 without it) |
| 0.5, 0.025, `X_MVN` | no (+0.465; ab -1.219) | no | no (air, cr) |
| 1.0, 0.025, `X_MVN` | no (+1.095) | no | no (air, md, am, ck, cr) |
| 0.5, 0.025, `X_MVCB` 10 | no (+0.435) | no | no (air, am, ab) |
| Run 3 against run 2 | +0.057 points: within 0.3 | | |

Dragon Maid at 120 frames (the 8a798c9 rule: md's SSIMULACRA2 at 33 frames decides nothing alone), run 1 and the
two cells redone at 120 frames: 0.5, 0.03: YUV -0.465%, Y +1.101%, SSIMULACRA2 **-1.367%** (-4.462% at 33);
1.0, 0.035: YUV +1.268%, Y +3.790%, SSIMULACRA2 **-0.520%** (-5.811% at 33). With those in place of the 33-frame
md the means become +0.129% and +0.508%: both fail.

Stage A's best setting (`X_MVW` 0.5, weight 0.025, `X_MVN` on: YUV +0.465%) is under every bar. The amended spec
builds stage B regardless if the mechanism check passes; this report changes nothing there. What stage A says
for it: the price alone loses on 5 to 7 of 8 sources at every cell (Dragon Maid gains at all six, AM and 蜷画搗 at some), the difference
weight wants to be about half, the stack trials gain where diagnosis B said (Angel Beats) and lose on Dragon
Maid and AM's bytes; the drift test does not blame the stale stack for the price's loss.

## Skip mode (8a798c9)

Stage A does not reach skip mode: the pass has no skip-mode trial (`BlockDecision` carries no skip mode), so
every skip-mode block in these encodes, and in the md q100 `CELV2_WIDE=2` run's frame 24, is the coder's own
choice: `BlockWriter::choose_skip_mode()`, which compares the decision's `pred_rd()` + 8 bits against each
skip-mode candidate's `pred_rd()` + its index bits. `pred_rd()` is luma only and the quantized residual's cost
(the error after quantization plus the level bits, at kRdBitWeight 0.05); chroma is not in it. The pass's
decision on those patches was not skip mode; the coder turned them into skip mode afterwards. The regression case
was not rerun here (stage B checks it first, per the amendment).

## Choices where the spec is silent or unclear

- Stack entries kept: `max_drl_bits + 1` (5 at these settings), not 4: the price table is over the entries the
  coder reads, and 4 would have priced S_r[4] as a NEWMV.
- `X_MVW` weighs only the difference bits; the index bits (i + 1, k + 1) are unweighted.
- Compound in stage A: today's NEW_NEWMV symbol once, plus for each MV (k + 1) + its difference bits against its
  own reference's stack (no second NEWMV symbol); no stack in either cell: today's price.
- A cell with no stack (no block wrote it, or the frame not in the file): today's price, `X_MVN` adds nothing.
- `X_MVN` trials: references with an engine candidate (`ref_cost != UINT32_MAX`), S_r[0] and S_r[1] of the cell
  at the block's top left, through block()'s `single()` (so deduplicated against every earlier trial); none in
  the oracle's `leaf()` for shapes block() does not handle.
- The frame key (display order hint + references) and "{q}" in the file names; per-block records, the first block
  of a cell kept.
- `X_MVCB` added for the amended bias sweep (0 / 10 / 20 at the best cell).
- The 4 configurations the brief names were run at weight 0.025 (the best price cell); the spec's 6-cell sweep
  first.

## Oracle build

`-DCELV2_ORACLE=ON -DCELV2_MVS_GATE=ON` builds (celv2enc and oracle_dump). Smoke test without the replay
(g_air 9 frames q130): `X_MVS_OUT` gives the same bytes as the oracle build without it, `X_MVS_IN` with `X_MVN=1`
reads all 8 inter frames' stacks. With the replay (forced trees, imported blocks) it was not run: the switches
sit before the import paths (`write_stacks()` before `inter_block_mode_info()`, the price in `inter_side()` which
`leaf()` also calls), so they should work there, but that is untested.

## Not checked

- The mechanism check (class s side-bit gap on Dragon Maid, class n on Angel Beats, and AM): left to the main
  session with the diagnosis B tools.
- Run 3 at the `X_MVN` setting; Dragon Maid at 120 frames for the configurations whose verdict does not turn on it.
- gui_tests' two process cases on an idle machine (they fail the same way at 55e0f9c under this load).
- The access violation in one encode (not reproduced in 5 reruns).

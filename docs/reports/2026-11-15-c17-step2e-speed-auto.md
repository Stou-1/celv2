# C17 step 2e: shares 0-8 and auto; the default stays share 0

Step 2e of docs/superpowers/specs/2026-11-14-c17-step2-gpu-scoring-design.md ("Share and auto", "2e. Speed and auto"):
auto built as the spec gives it, fps and CPU a frame at every share, auto against the best forced share, and the
default decided by the spec's rule. The output does not change: every md5 below equals the forced shares'.

## What was built

bd8af33: `RdAuto` (src/pipeline.h, src/pipeline.cpp), one per process and GPU (`--device vulkan` / `vulkan2`; the
engines of a GPU share it). Its first 48 launches run in four phases of 12 at share 8, 0, 8, 0; a phase's time is from
its first launch's start to its last launch's last row published (the end of `Pipeline::collect()`), its rate 12 over
that. Then share 8 if `rate[0] > 1.03 rate[1]` and `rate[2] > 1.03 rate[3]`, else 0. Launches started after the 48th
and before the last trial is done get share 0. Only launches the GPU may score at all (TCQ, no psy, no `CELV2_WIDE`,
...) take part.

- Selected by `CELV2_RD_SHARE=auto`; `CELV2_RD_SHARE=0..8` still forces a share; unset is share 0, as before.
- When it decides, stderr: `celv2: rd auto on <engine>: share 8, 0, 8, 0: <four rates> launches a second: share N`.
- "The share-0 phase next to them" is read as the phase after each share-8 phase (pairs 0-1 and 2-3). Reading phase
  2 against phase 1 as well would change no pick below.
- Unit test `rd_auto_phases` (test_pipeline_sync): the phases' shares and tickets, 0 with no ticket between the 48th
  launch and the last trial's end, picks 8 / 0 / 0 for gains of 4% in both pairs, 4% and 2%, and a loss; `decide()`
  at 3.1% and 2.9%.

## md5

S1 33 frames (g33_am30) and full length (mxam600), `--refs 7 --qindex 130 --tune animation`, shares 0, 8 and auto,
`--workers 1` and `auto`, both GPUs: 24 runs.

| Clip | md5 (all 12 runs: 2 GPUs x 2 workers x 3 shares) | GPU rows: 0 / 8 / auto |
|---|---|---|
| S1 33 frames | FEF2BB794B96DC63B9640B08793071FB | 0 / 561 / 357 |
| S1 600 frames | CF95C1FC1115EB4FED4F741EF032E9BB | 0 / 10,200 / 9,792 (5090 w1), 9,758 (5090 auto), 408 (B50) |

Both equal the 2d-2 references. At 33 frames auto never decides (21 launches at share 8: phases 0 and part of 2). At
600 frames the 5090 picked 8 (both workers), the B50 0.

## Measured

`--workers auto --refs 7 --qindex 130`, `--tune animation` (S1 mxam600, S2 anime A s2_aa600, S3 g_am30_4k, a16k) or
`film` (live A g_yo), `CELV2_PROFILE=1`, the configurations alternating, 2 rounds, medians (of two: the mean), affinity
0xFFFFFF000000 (24 CPUs) unless named, one job at a time. Build bd8af33. RD batch: a separate run with
`CELV2_VK_TIMES=2` (one stamp pair around each group's batch), ms a frame, and its share of the GPU's time
(ms a frame x fps; the engine's own kernels are not stamped in this mode).

### Shares 0-8, RTX 5090

S1:

| Share | fps | vs 0 | CPU ms a frame | vs 0 | row 0 ms | RD batch ms | RD share of GPU |
|---|---|---|---|---|---|---|---|
| 0 | 10.041 | - | 1780 | - | 25.3 | - | - |
| 1 | 10.564 | +5.2% | 1622 | -8.9% | 26.2 | 1.9 | 2.0% |
| 2 | 10.983 | +9.4% | 1476 | -17.1% | 27.3 | 2.8 | 3.1% |
| 3 | 11.345 | +13.0% | 1358 | -23.7% | 27.8 | 3.7 | 4.3% |
| 4 | 11.671 | +16.2% | 1217 | -31.7% | 32.6 | 5.3 | 6.2% |
| 5 | **11.809** | **+17.6%** | 1072 | -39.8% | 36.7 | 6.2 | 7.4% |
| 6 | 11.191 | +11.4% | 960 | -46.1% | 41.3 | 7.2 | 8.1% |
| 7 | 11.351 | +13.0% | 831 | -53.3% | 39.7 | 7.8 | 9.0% |
| 8 | 11.462 | +14.1% | 727 | -59.2% | 58.4 | 9.2 | 10.6% |

S2 anime A:

| Share | fps | vs 0 | CPU ms a frame | vs 0 | row 0 ms | RD batch ms | RD share of GPU |
|---|---|---|---|---|---|---|---|
| 0 | 9.341 | - | 2019 | - | 26.4 | - | - |
| 1 | 10.085 | +8.0% | 1835 | -9.1% | 24.7 | 2.0 | 2.1% |
| 2 | 10.560 | +13.1% | 1683 | -16.7% | 25.4 | 3.1 | 3.2% |
| 3 | 10.835 | +16.0% | 1545 | -23.5% | 30.0 | 4.3 | 4.7% |
| 4 | 11.264 | +20.6% | 1400 | -30.7% | 30.6 | 5.7 | 6.4% |
| 5 | 11.217 | +20.1% | 1244 | -38.4% | 45.5 | 6.9 | 8.1% |
| 6 | 12.035 | +28.8% | 1096 | -45.7% | 38.1 | 8.2 | 9.6% |
| 7 | 11.938 | +27.8% | 966 | -52.2% | 40.9 | 9.5 | 11.4% |
| 8 | **12.067** | **+29.2%** | 810 | -59.9% | 59.8 | 10.8 | 13.2% |

(Share 5's two rounds were 10.544 and 11.890.)

live A (120 frames):

| Share | fps | vs 0 | CPU ms a frame | vs 0 | row 0 ms | RD batch ms | RD share of GPU |
|---|---|---|---|---|---|---|---|
| 0 | 5.158 | - | 2624 | - | 10.4 | - | - |
| 1 | 5.485 | +6.3% | 2318 | -11.7% | 10.2 | 2.6 | 1.4% |
| 2 | 5.620 | +9.0% | 2144 | -18.3% | 10.3 | 3.9 | 2.2% |
| 3 | 5.835 | +13.1% | 1965 | -25.1% | 10.2 | 5.3 | 3.1% |
| 4 | 6.024 | +16.8% | 1770 | -32.5% | 10.1 | 7.1 | 4.2% |
| 5 | 6.177 | +19.8% | 1640 | -37.5% | 10.3 | 8.4 | 5.2% |
| 6 | **6.329** | **+22.7%** | 1480 | -43.6% | 10.2 | 9.8 | 6.2% |
| 7 | 6.298 | +22.1% | 1334 | -49.2% | 10.3 | 11.3 | 7.3% |
| 8 | 5.983 | +16.0% | 1233 | -53.0% | 27.0 | 12.9 | 7.9% |

S3 (4K, 120 frames):

| Share | fps | vs 0 | CPU ms a frame | vs 0 | row 0 ms | RD batch ms | RD share of GPU |
|---|---|---|---|---|---|---|---|
| 0 | 2.031 | - | 8762 | - | 38.9 | - | - |
| 1 | 2.128 | +4.8% | 8075 | -7.8% | 44.2 | 6.4 | 1.4% |
| 2 | 2.240 | +10.3% | 7492 | -14.5% | 47.5 | 12.1 | 2.7% |
| 3 | 2.401 | +18.2% | 6714 | -23.4% | 45.0 | 19.2 | 4.6% |
| 4 | 2.542 | +25.1% | 6030 | -31.2% | 53.7 | 23.6 | 6.0% |
| 5 | 2.736 | +34.7% | 5056 | -42.3% | 48.0 | 33.0 | 8.9% |
| 6 | 2.909 | +43.3% | 4329 | -50.6% | 50.2 | 36.5 | 10.6% |
| 7 | **2.982** | **+46.8%** | 3715 | -57.6% | 57.4 | 41.5 | 12.4% |
| 8 | 2.941 | +44.8% | 3201 | -63.5% | 71.8 | 46.9 | 14.0% |

S1 at 16 CPUs (0xFFFF00000000):

| Share | fps | vs 0 | CPU ms a frame | vs 0 | row 0 ms |
|---|---|---|---|---|---|
| 0 | 7.759 | - | 1748 | - | 25.4 |
| 1 | 8.297 | +6.9% | 1600 | -8.5% | 23.4 |
| 2 | 8.893 | +14.6% | 1464 | -16.3% | 24.0 |
| 3 | 9.413 | +21.3% | 1340 | -23.3% | 23.8 |
| 4 | 10.073 | +29.8% | 1216 | -30.4% | 25.6 |
| 5 | 10.751 | +38.6% | 1075 | -38.5% | 27.8 |
| 6 | 11.039 | +42.3% | 939 | -46.3% | 31.5 |
| 7 | 11.268 | +45.2% | 824 | -52.9% | 35.8 |
| 8 | **11.524** | **+48.5%** | 734 | -58.0% | 55.2 |

a16k (9 frames, 16K, one round): share 0 0.133 fps, 96.9 s CPU a frame; share 8 0.157 fps (+18.0%), 63.8 s (-34.1%),
1215 GPU rows (135 groups of a row a frame).

### Shares 0, 4, 8, Arc Pro B50 (S1)

| Share | fps | vs 0 | CPU ms a frame | vs 0 | row 0 ms | RD batch ms | RD share of GPU |
|---|---|---|---|---|---|---|---|
| 0 | **2.245** | - | 2543 | - | 712.8 | - | - |
| 4 | 1.956 | -12.9% | 2371 | -6.8% | 709.1 | 47.2 | 9.3% |
| 8 | 1.837 | -18.2% | 1433 | -43.6% | 857.5 | 86.4 | 16.0% |

Share 8 is slower, so the B50's other sources were not run by share (spec 2e).

### Auto against the forced shares

The same settings, a second set of runs: share 0, share 8, the source's best forced share from above and auto,
alternating, 2 rounds, medians. Auto's pick is the same in both rounds of each row.

| Source | GPU, CPUs | share 0 | share 8 | best forced | auto | auto's picks | auto vs 0 | auto vs best |
|---|---|---|---|---|---|---|---|---|
| S1 | 5090, 24 | 10.066 | 11.282 | 5: 11.889 | 10.040 | 0, 0 | -0.3% | -15.6% |
| S2 anime A | 5090, 24 | 9.486 | 12.017 | 8 | 9.435 | 0, 0 | -0.5% | -21.5% |
| live A | 5090, 24 | 5.206 | 6.098 | 6: 6.388 | 5.377 | 0, 0 | +3.3% | -15.8% |
| S3 | 5090, 24 | 2.034 | 2.944 | 7: 2.979 | 2.131 | 0, 0 | +4.8% | -28.5% |
| S1 | 5090, 16 | 7.749 | 11.396 | 8 | 11.108 | 8, 8 | +43.3% | -2.5% |
| a16k | 5090, 24 (1 round) | 0.133 | 0.157 | 8 | 0.155 | none (9 launches) | +16.5% | -1.3% |
| S1 | B50, 24 | 2.250 | (1.837) | 0 | 2.237 | 0, 0 | -0.6% | -0.6% |
| S2 anime A | B50, 24 | 2.373 | not run | (0) | 2.358 | 0, 0 | -0.6% | -0.6% |
| live A | B50, 24 | 1.843 | not run | (0) | 1.747 | 0, 0 | -5.2% | -5.2% |
| S3 | B50, 24 | 0.498 | not run | (0) | 0.484 | 0, 0 | -2.9% | -2.9% |

Auto's phases, launches a second (share 8, 0, 8, 0), e.g. S1 on the 5090 at 24 CPUs: 7.44, 6.59, 15.03, 14.66 (and
7.18, 6.30, 14.47, 14.31); the md5 run of the same settings: 7.65, 6.47, 16.42, 13.17, which picked 8. S2 anime A:
7.05, 8.91, 16.43, 11.09. live A: 4.25, 6.88, 4.54, 7.78. S1 at 16 CPUs: 7.75, 5.19, 11.54, 10.01.

- **Auto picks wrongly on the 5090 at 24 CPUs.** Every forced share from 1 to 8 beats share 0 there (+5 to +47%), and
  auto picks 0 on all four sources. Its phases do not measure the share: the same share's rate differs by 2x between
  phases 0 and 2 (the encode's start: the workers' first chunks, the key frames, the read-ahead filling), and the
  rate of one phase against the next moves with the content (S2 anime A's share-0 phase 1 is faster than its share-8
  phase 0; live A's share-0 phases beat both share-8 phases by 50-70%). With three engines and several frames in
  flight, a phase's frames also run beside the previous phase's, so a share-8 phase's spare CPU speeds the share-0
  frames next to it.
- **Its pick is unstable on S1** (5090, 24 CPUs): 8 in the md5 run, 0 in both rounds here.
- At 16 CPUs the gain (+48%) is large enough to show through, and auto picks 8 (-2.5% against forced 8: the 24 trial
  launches at share 0).
- On the B50 auto picks 0, as it should, but its 24 share-8 trial launches cost 5.2% on live A and 2.9% on S3 (120
  frames each, so the trial is 40% of the encode), 0.6% on the 600-frame sources.
- a16k's 9 frames end before the trial does: every launch is in phase 0, share 8.

### Share 0 against 6293aca

S1 600 frames, 24 CPUs, alternating, 3 rounds, `CELV2_RD_SHARE` unset; 6293aca is build\celv2enc.exe as 2d-2 left it
(the kRdGroupSbs 255 build, the same code as 16531d4):

| Build | CPU ms a frame | median | fps | median |
|---|---|---|---|---|
| 6293aca | 1790.2, 1749.3, 1763.2 | 1763.2 | 10.008, 10.051, 9.922 | 10.008 |
| bd8af33 | 1759.0, 1757.0, 1764.7 | 1759.0 | 10.038, 10.133, 10.047 | 10.047 |

CPU -0.2%, fps +0.4%: within the rule (CPU +1%, fps -2%).

## The default: share 0

The spec's rule: auto becomes the default only if it is never more than 1% slower than share 0 and gains somewhere,
and not if its pick is more than 1% slower than the best of shares 0 and 8 on any source, or unstable. It fails all
three:

- more than 1% slower than share 0: the B50's live A (-5.2%) and S3 (-2.9%);
- more than 1% slower than the best of shares 0 and 8: the 5090's S1 (-11.0% against share 8), S2 anime A (-21.5%), live A
  (-11.8%), S3 (-27.6%) and S1 at 16 CPUs (-2.5%);
- unstable: S1 on the 5090 at 24 CPUs picked 8 once and 0 twice.

So share 0 stays the default and the GPU scoring an opt-in (`CELV2_RD_SHARE`). **Where a forced share gains:** on the
5090 at every share 1-8 and every source: share 8 +14% (S1), +29% (S2 anime A), +16% (live A), +45% (S3), +48% (S1, 16 CPUs),
+18% (a16k); the best share +18% (S1, share 5), +29% (S2 anime A, 8), +23% (live A, 6), +47% (S3, 7). CPU a frame falls with
the share, to -53 to -64% at share 8. Nowhere on the B50.

**Middle shares** (spec open question 3): at 24 CPUs a middle share beats both 0 and 8 on S1 (share 5 +17.6% against
8's +14.1%; the auto runs: +18.1% against +12.1%), live A (6: +22.7% against +16.0%; +22.7% against +17.1%) and,
within 2%, S3 (7: +46.8% against +44.8%). S2 anime A and S1 at 16 CPUs are best at 8. Share 8's row 0 comes 17-35 ms
later than share 0's (its GPU rows are a whole group, held until the RD batch); a middle share's CPU rows cover that,
as 2d-2 found at share 4. Not added to auto: that is a design change for the main session.

## Open questions of the spec

2. The B50: no share pays (S1: share 4 -12.9%, share 8 -18.2%). 48 threads were not measured; 24 and 16 were, and the
   5090 gains at both.
3. Middle shares: above.
4. Auto's pick is unstable on S1 (5090, 24 CPUs) and wrong on the other 5090 sources at 24 CPUs: the default is share 0.
   Phases of 12 launches at the encode's start, with three engines overlapping, measure the start and the content more
   than the share. A rule that measures the share (longer phases, alternating more often, per-engine wall time, or a
   fixed choice per GPU from a short calibration) is a design question for the main session.
6. 16K: share 8 pays on the 5090 (+18% fps, -34% CPU a frame on a16k). Auto never decides in a 9-frame encode.

## Outputs

Scratchpad c17_2e (<scratch>\c17_2e):
md5.csv, shares.csv, vkt.csv, auto.csv, share0.csv, the logs, the scripts (md5.ps1, speed.ps1, stageA.ps1, stageB.ps1,
table.py) and the two binaries.

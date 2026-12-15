# The key frame's qindex per superblock, as avmenc's TPL builds it (design)

2026-11-16. Design only; nothing built or run for it. Row 14 of
docs/reports/2026-11-16-effort-held-plan.md. It follows diagnosis C's follow-up 1 (K3) and row 13's gate.

## What is known (measured)

- In the replay, avmenc's delta q on the key frame alone, with CelV2's own levels, closes 32% and 36% of the
  levels' gap on anime E and yo (BD-rate -6.8% and -8.0% against L4h), and -1 to 5% of it on the other four
  (docs/reports/2026-11-16-level-gap.md, q0).
- F0's key-frame qindex map has a standard deviation of 11-16. The product's default moves +-4 (`--paq`);
  `--deltaq 1` 3-6, correlation with F0's map 0.00 on anime E and 0.52 on yo; `--tplq 1` is the default's map.
  The product's own map in the ladder closes anime B 95%, crowd_run 25%, yo 22% (43% at three times the strength),
  anime E 0% of q0 (K3).
- The key frame's qindex as a whole is not it: `--kq` 32 and 64 lower loses +8 to +49% in the mean (row 13;
  anime E and anime A +40 to +136%). The tune already takes the key frame down by 8 and by up to 64 with the still
  share. So what is left is where inside the frame the bits go.
- The trellis's weight x2 on the key frame alone: anime E -3.69%, anime F +3.01%, the mean +0.34% (row 13).
  One sign per source: something per superblock, not per frame.

## What the product has

`--deltaq` is already avmenc's form: `tpl_model()` (src/core/tpl.h) gives each 32x32 its cost coded alone and
how much of later frames depends on it; per superblock beta = r0 / r, and the offset follows from beta,
within +-35 (`tpl_offsets()`, chunk_coder.cpp). So this row is not a new tool. It is the same tool with a
model good enough to resemble avmenc's map, and K3 says today's is not: half the spread, no correlation on
the source that would gain most.

Where today's model is thinner than avmenc's (from reading the code; step 0 reads AVM's side):

| | CelV2's `tpl_model()` | avmenc (to be confirmed in step 0) |
|---|---|---|
| Cost | SADs of the source against source references | the residual's cost after transform and quantization at the frame's step, references reconstructed by the model itself |
| Horizon | the mini-GOP after the key frame | the frames of its GF group and the look-ahead beyond |
| Unit | 32x32 | 16x16 |
| What beta sets | the superblock's qindex | the qindex and the superblock's rdmult |

G3.1 part 3's patch (branch t2/low-sweep, patches/2026-11-16-g31-part3-quantizer-tpl-key16.patch) is the first
row's change already written: costs at the quantizer's step.

## Step 0: the ceiling on the product, before any model work (half a day)

The replay's 32-36% is on avmenc's decisions. The product's own number is cheap to get: a gate switch
`X_KEY_DQ=<file>` makes the key frame take F0's map (from the dumps of celv2-bench\l1l2, by superblock; the
frame's base qindex stays the product's, the map is applied as offsets from F0's own base) in place of its
own. Six sources with F0 dumps, four q, 33 frames, against the default; and once more with the superblock's
trellis weight following the offset (see "The weight" below).

| Result | Next |
|---|---|
| anime E or yo -1.5% YUV or better and the mean of six no worse than 0% | the row goes on: step 1 |
| under that | closed here: avmenc's map does not pay under CelV2's decisions, with the numbers. No model work |

Also step 0, an hour of reading: AVM's TPL as it feeds delta q (the cost, the horizon, the unit, beta to
qindex, beta to rdmult), quoted into this file as the right column above, as E0 did for the rdmult's layers.

## Step 1: models scored against F0's map, no encode (a day)

A map can be judged before it is coded: its correlation with F0's map and its spread, per source and q, on
the six sources. A gate build prints the key frame's `sb_dq` for each variant (K3.1's dump); a script scores.

| Variant | Change to `tpl_model()` |
|---|---|
| a | today's (`--deltaq 1`): the baseline, correlation 0.00 to 0.52 |
| b | costs at the quantizer's step (G3.1 part 3's patch) |
| c | the horizon: every frame to the next key frame or 32, propagated through the mini-GOPs' anchors |
| d | 16x16 units |
| e | b + c + d |
| s | the best of these at 1.5 / 2 / 3 times the strength, the clamp widened to +-50 |

Line to go on: a variant with correlation 0.5 or more on anime E and 0.7 or more on yo, and a spread of at least
two thirds of F0's. If none reaches it, the report gives the best and what F0's map follows that no variant
sees (the map beside the source's variance and the still share, per superblock), and the row stops with that.

## Step 2: the two best maps coded

1. **In the ladder** (`X_ORACLE_DQ_OWN`, as K3.2): the share of q0 each closes. Line: 70% on anime E and yo.
2. **On the product**, 33 frames, 8 sources, against the default: the row's gate.

## The weight

avmenc moves the superblock's rdmult with the same beta, and row 13's key-only cell says the weight wants one
sign on anime E and the other on anime F. So each coded map is run twice: the trellis's weight as today
(from the superblock's qindex alone), and scaled by what step 0 finds AVM does. It is a cell, not a build:
`lam_of()` already takes a factor.

## The setting and the same bytes

If kept: `--deltaq 2` (the new model; 1 stays today's, 0 off), on by default only if the gate says so for
every tune. Off or 1: the bytes of the commit before (md5 on S1's first 33 frames, g_aa, g_yo;
`scripts\test.ps1`). The map is made before coding from the source, so the bytes do not depend on threads or
the GPU's share; checked all the same.

## Gate and bars

| | Line |
|---|---|
| Gate, 33 frames, 8 sources | YUV mean -0.5% or better and anime E or yo -1.5%; no source's PSNR-Y over +1%; SSIMULACRA2 mean no worse than 0% |
| Final, 120 frames | YUV mean -0.5%, the rest of the plan's common bar. 120 frames hold more key frames on some sources and fewer bits in them on others; the per-source table is in the report |
| Low half of the rate range | no worse: a map that moves bits inside the key frame is where low rates can lose |
| Speed | the model's time a group (Analysis in CELV2_PROFILE), reported |

Expected (estimates): anime E and yo -1 to -3%, the mean -0.3 to -1%. One week after step 0; step 0 can end it
in half a day.

## After steps 0 and 1 (amended 2026-11-16)

Measured on t3/trellis-weight (71cbad4, 5e145e1; docs/reports/2026-11-16-row14-step0-1.md there).

- **Step 0 passes**: F0's key-frame map in the product, the trellis's weight following the superblock's
  qindex: anime E -2.88%, yo -2.17%, the mean -1.04% YUV. With the weight held at the frame's: -0.49%. So the
  weight follows the map in every form from here. yo's SSIMULACRA2 is +2.94% with avmenc's own map.
- **Step 1 misses**: no TPL variant reaches the correlation line (0.5 on anime E, 0.7 on yo). Today's 0.02 /
  0.45; the quantizer's step -0.10 / 0.21; the horizon of 32 0.18 / 0.54; 16x16 units 0.06 / 0.49; all three
  0.03 / 0.43.
- **What F0's map does follow**: each 64x64's luma change from the key frame to frame 8 (correlation +0.66 on
  anime E, +0.54 on yo); hardly its variance or gradient. avmenc keeps the still areas fine; CelV2's TPL does
  not see them. A likely reason, from the model's form: beta is a ratio of costs, and a still, flat block has
  next to no cost of either kind, so it carries no weight in its superblock's ratio however many frames copy
  it.

**Step 1b: two models of "what stays", scored the same way before any encode.**

| Model | What it is |
|---|---|
| g | the main session's: the 64x64's mean absolute luma change from the key frame, over a window. Windows 8, 16, 32 and to the group's end, scored by correlation first (it costs nothing); the offset from the change by a line fitted on anime E and yo |
| h | dependence by area: today's `tpl_model()` with the propagation counted in area, not cost. A later block whose inter cost is under its intra cost hands its area back to the blocks it is predicted from, along the MV; the key frame's 32x32 gets the area of later frames that traces to it; the superblock's offset from that share against the frame's mean |

g is the cheap one and is right for a fixed camera. Under a pan everything changes in place and nothing does
along the motion, so g goes flat where h does not; anime E and yo are both fixed-camera dialogue and cannot
tell the two apart. So h is scored beside g, and both are checked on the other four sources' maps as well as
the two they are fitted on. The better one by correlation on all six goes to `X_KEY_DQ` files; if they tie,
g, because it is a day's work.

Lines for the coded map (as step 0's, on the product): anime E or yo -1.5% YUV and the mean of six no worse
than 0%; SSIMULACRA2 mean no worse than 0%, and yo no worse than F0's own map gave (+2.94%). Then the row's
gate on 8 sources, which has the two panning live-action sources the six lack: no source over +0.3% there is
the line that protects against g's weakness.

If neither model reaches -1.5% on anime E or yo, the row closes with step 0's number as what was left on the
table.

## Limits

- One key frame a source at 33 frames; anime E and yo are the evidence, both dialogue scenes with a still
  background. A source where the map gains nothing is the common case (four of six in the replay).
- F0's map is avmenc's answer for avmenc's later frames. Correlation with it is a means; the gate is the
  product's BD-rate.
- Anchors and hidden frames are not in this row: F0 codes delta q on its key frames and hardly elsewhere (q5
  within 0.8 points of q0).

# Diagnosis C, follow-up 2: the end of block, and the trellis's weight by depth (design)

2026-11-16. Design only; nothing built or run for it. The oracle checks are track 3; the build after them is a
product item (track 2: it touches the coder's quantizer only). It follows docs/reports/2026-11-16-level-gap.md.

## What is known (measured, that report)

- On avmenc's own coefficients the product's quantizer costs 3.5 to 15% of the stream more than avmenc's at
  the same error (the static gap; a third of the levels' gap in the mean, 64% on Angel Beats).
- Nearly all of it is luma TCQ, and the leading kind is "CelV2's end of block past avmenc's": 16.6% of the
  coded area, 1.52 times avmenc's nonzero levels at 0.70 of its error, 12 to 45% of G (mean 24%). "The same
  end, other levels" is second (3 to 14%).
- By depth the product keeps more and more against avmenc: nonzero levels own / avmenc 1.016 on the key frame,
  then 1.096, 1.166, 1.235, 1.298 and 1.499 at depth 5; error 0.997 down to 0.857.

## What the code says about the cause

`celv2::real::levels()` (src/core/real_trellis.cpp) already prices the end exactly: every scan position from
the last coefficient worth half a step down is tried as the end, with `eob_bits()` from the live CDFs and the
last level's own symbols. There is no missing "price of ending" to add. What sets where the block ends is the
weight: `lam_of(q, tx, avmenc_weight(inter, plane) * 0.5)`, half avmenc's base weight, **the same factor on
every frame** (swept on the product at 33 frames: x0.5 best, x1 +1.91%).

The depth column is a weight that should rise with depth and does not: level with avmenc on the key frame, 1.5
times its levels on the leaves. Three earlier results fit:

- Q0b: on avmenc's residual x1.41 of the product's weight matches avmenc's levels (79-99.6% of the area). Most
  of that area is deep frames.
- Q0c: x1.41 on every frame at L4 closes less than x1. The key frame and the anchors, where x1 is already
  right, pay for it in every frame after them.
- The uniform sweeps toward fewer coefficients (8339a4e, 8e27cd4) failed on single sources' luma.

avmenc scales its rdmult by the frame's layer and type as well as by qindex (`av2_compute_rd_mult()` and the
tables beside it in AVM's rd.c; the values are read from AVM's source in step E0, not quoted here from
memory). So the first suspect is no longer `rd_boost_factor` alone but the layer's factor, and the build is
small: a factor per depth on `lam_of()`.

A second, smaller suspect is kept apart: the trellis only ends at or before the last coefficient worth half a
step, and tries two levels per quantizer; avmenc's search may drop a tail the product's first step keeps or
the reverse. "The same end, other levels" (3-14%) is where that would show.

## E0: read AVM's factors (an hour, no run)

From AVM's source: the rdmult's factor by layer depth and by frame type, and where the trellis's own rdmult
departs from the block's (the trellis's rd multiplier by plane and the sharpness term). Written into this file
as a table of expected factors per depth against the product's uniform x0.5. If AVM has no factor by depth,
the fit of E1 stands alone and the cause is looked for in E1's classes.

## E1: the weight that closes the static gap, per depth (the shadow; 24 encodes a set)

C1's shadow quantizer (`X_ORACLE_C1`, level 6, the stream's bytes unchanged) with the product's weight times a
factor: `X_ORACLE_C1W=<f>` for all frames, f = 0.71 / 1 / 1.19 / 1.41 / 1.68 / 2 / 2.83. C1's log already has
the depth, so one set of six gives, per depth and per source:

- the static gap at each factor, and the factor where it is least;
- the kinds' table at that factor: what is left of "end past" and of "same end, other levels".

| Result | Reading |
|---|---|
| The best factor rises with depth (about x1 at depth 0 to x1.4 or more at depth 5) and "end past" falls under a third of its size at it | The weight by depth is the cause. E2 |
| One factor is best at every depth | Not the depth. The fit is by size or by inter and intra instead (C1's other axes): the same table by those, then E2 with that axis |
| No factor takes "end past" under two thirds of its size | The weight is not it. The search itself: E3 |

What is left at the best factors under "same end, other levels" is the second suspect's size; over 5% of G in
the mean and E3 runs as well.

## E2: the fitted factors at L4, with CelV2's own references (the check Q0c failed with one factor)

`X_ORACLE_QW` takes a file of "display factor" lines. One file a source from E1's best factor per depth, and two
damped forms (the factors' square roots; depth 4 and 5 only). L4 with each against L4, six sources, four q:
72 x 3 encodes.

Bar to build: the mean of six at -1.5% YUV or better with no source over +0.5%, and Angel Beats -3% or better
(its static gap is 64% of a 19% G). Q0c's uniform x1.41 is the line to beat on every source.

The same files run once at d = 0 (the key frame exact; follow-up 1's weight run) to show the part that needs a
good key frame.

## E3: the search, only if E1 calls it (the shadow; 24 encodes a variant)

In the shadow, on avmenc's coefficients, at E1's best factors:

1. The end may also fall after the last coefficient worth half a step is dropped: start the scan at the last
   coefficient worth a quarter step.
2. Three levels per quantizer in place of two.
3. For each block where the ends differ, the J of avmenc's levels under the product's own costs and weight. If
   avmenc's levels have the lower J, the product's search missed them (a search fault, fix it); if the higher,
   avmenc prices something the product does not (the contexts of the next block, `rd_boost`), and the class is
   written off as not reachable by the trellis.

## The build, if E2 passes (a product item, about 4 days with its gates)

- `lam_of()`'s factor becomes a table by the frame's depth in the pyramid (the key frame, the anchors, depths 2
  to 5), from E2's best file, the mean of the sources' factors rounded to steps of 2^(1/4). One table; a tune
  may carry its own later.
- A setting, `--trellis-depth 0|1` (the name with the main session): off gives today's bytes.
- The RD pass's bit weight (0.03) and `--rd-zero` are swept with it once (two more cells each side), since the
  pass's estimate of the residual moves when the coder keeps fewer levels in deep frames.
- With `--pyramid` off or a GOP of one layer the table has nothing to act on: the bytes are today's.

Gate (33 frames, 8 sources, against the default before it): YUV mean -0.8% or better, no source's PSNR-Y over
+1%, SSIMULACRA2 mean no worse than 0% (Dragon Maid at 120 frames if the verdict turns on it). Final (120
frames): YUV mean -1%, the rest of the plan's common bar. Fewer levels in the frames nobody keeps for long is
where a PSNR gain can cost the eye, so SSIMULACRA2 and the low half of the rate range are read per source
before it is kept.

On a miss: a row in tried-not-kept with E1's fitted factors, which stay true of avmenc whatever the product
does with them.

## After E0 to E2 (amended 2026-11-16)

Measured on diag/level-gap (docs/reports/2026-11-16-level-gap-followups.md): the static gap has no minimum in
the weight; a uniform x2.83 at L4 is -8.17% YUV and beats every table by depth on all six sources. So "The
build" above changes: not one table by depth but cells (uniform x1.41 / x2 / x2.83, the common table), and,
because the product's own sweep found a heavier weight worse while the replay sits on F0's much lower key
frame qindex, each crossed with the key frame's qindex offset (`--kq` 0 / -32 / -64). The grid and its reading
are in the plan, "Diagnosis C's follow-ups done". This design's guess that the slope by depth was the cause is
wrong: the level is.

## Runs and resources

At most 2 heavy jobs, affinity 0xFFFFFF000000.

| Step | Jobs | Estimate |
|---|---|---|
| E0 | 0 | 1 hour |
| E1 | 6 sets of 24 at level 6 with the shadow | 3 hours |
| E2 | 216, and 72 at d = 0 | 3.5 hours |
| E3, if called | 72 | 1.5 hours |
| The report | | half a day |

Code: E1 about 20 lines (a factor into `product_quant()`), E2 none (the files), E3 about 80.

## Limits

- The static gap is first order (C1's limit): one block on fixed CDFs. E2 is there because the first-order
  answer failed once at L4 (Q0c).
- The factors are fitted on six sources at 33 frames with avmenc's pyramid; the product's pyramid has its own
  depths and its own qindex steps per layer. The build maps by depth; if the product's layers carry other
  qindex offsets than avmenc's, part of the factor is already in the qindex, and E2 (on the replay, with F0's
  frame list) will overstate it. The product gate is the judge.
- Chroma and the blocks off the TCQ path are not in it: C1 found nothing to gain there.

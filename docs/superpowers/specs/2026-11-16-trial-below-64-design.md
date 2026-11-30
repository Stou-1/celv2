# Alternatives mixed below 64x64: the trial at 32 (design)

2026-11-16. Design only; nothing built or run for it. Row 17 of
docs/reports/2026-11-16-effort-held-plan.md. It extends specs/2026-11-16-alt-trees-design.md, whose "What is
not in it" named it as the next design if the kinds passed. They did.

## Why this is the next item

- What has paid in this plan is one method: the pass offers whole trees, the coder codes them and keeps the
  cheaper. Measured: row 5 -1.26% and row 16 -1.71% at 120 frames; the list `w+p+q` -2.96% at 33 frames. Every
  item that asked the pass's estimate to judge has missed, and so have the two rows that tried to reach the
  levels' gap (13 and 14).
- That method chooses per 64x64, all or nothing. An alternative is taken on about 6% of the 64x64s it is
  offered on a quarter of (row 16 on S1: offered 25.9%, taken 6.5%). Where it is offered and loses, it loses as
  a whole; a tree that is better in one corner and worse in another is thrown away with its good corner.
- The rows left on the list are small or perceptual: row 9 about 0 in the mean, row 11 about 0 at 1080p, rows
  10 and 12 not PSNR items. This one has no measured ceiling yet, so its first step measures one, in a day.

## Step 0: how much the corners are worth (a day, the build that exists)

In `trial_64()`, for the first tree and each alternative as they are coded, the J is logged by 32x32 quarter
as well as whole (an oracle-style log line under an environment switch, no byte changed):

- the squared error of each quarter (luma and chroma), as the trial sums it;
- the bits of each quarter: the symbol log's count before and after each block, a block belonging to the
  quarter it lies in. A tree whose top block is 64x64, 64x32 or 32x64 has no quarters and is marked whole.

From the log, per source at q130 and q160, 33 frames, with the kept list on:

1. **Realised**: the J saved by today's choice (the least whole J against the first tree's), summed.
2. **Bound**: for the 64x64s where every tree has quarters, the sum over quarters of the least quarter J,
   against the first tree's; elsewhere today's choice. It is an upper bound: a quarter coded after another
   tree's quarter sees other contexts and other neighbours.
3. The share of offered 64x64s where the trees have quarters at all.

The bound is turned into BD-rate by the realised number, which is known in both units (the same streams gave
-2.96% for the list).

| Result | Next |
|---|---|
| The bound is 1.3 times the realised or more on the mean of eight (about -0.9% or better by that ratio) | build the trial at 32 |
| Under 1.3 | not built; the number goes into tried-not-kept as measured, and the unit stays 64 |

## The build, if step 0 calls it (about a week and a half)

`TileCoder::trial_32()`, inside `trial_64()`, only for a 64x64 whose first tree and at least one alternative
both split into four at the top:

1. The whole-tree trial runs as today and its winner and J are kept.
2. Then the mix, in coding order: for each quarter, each tree's quarter is coded for real from the state the
   quarters before it left (the mix so far), the least J kept, and the next quarter starts from there. So
   every quarter is judged with its true neighbours and contexts; nothing is estimated.
3. The mix's J against the whole-tree winner's: the cheaper is what is coded.

What it needs:

- The save and restore at quarter scope (row 9's class, the same data over a 32x32 area).
- `compose_sb()` taking a tree per quarter of a 64x64, where today it takes one per 64x64.
- Kind `p`'s stacks: recorded once from the first tree's trial, as now. A mixed tree's blocks read stacks
  recorded for the first tree; that is the form row 16 already passed with.
- CELV2_RD_STATS: the 64x64s mixed, and quarters taken by kind.

Cost: a 64x64 with k alternatives that split is coded up to k + 1 times more, a quarter at a time. Speed is
reported, not judged.

**The same bytes when off**: a setting (`--alt-mix 0|1`, the name with the main session). Off: `trial_64()`
is today's. On: all of it in coding order, so the same bytes for `--workers` 1 / 2 / auto and the GPU's share
0 / 8; avmdec and dav2d equal to `--recon` on 8 sources x 4 points.

## Gate and bars

Against the merged default (the kept list on), `tools/c17/bd_run.py`, 8 sources, q100-190.

| | Line |
|---|---|
| Mechanism | the mixed share and its J saving on S1 within a half of step 0's bound; far under it means the contexts cost what the bound ignored, and the report says so before any BD run |
| Gate, 33 frames | YUV mean -0.3% or better, no source over +0.3%, SSIMULACRA2 mean no worse than 0% |
| Final, 120 frames | YUV mean -0.5%, the rest of the plan's common bar |
| Speed | S1 CPU a frame and fps, reported |

## What is not in it

- Units under 32, and mixing where a tree's top block is 64 wide: no quarters to take.
- New kinds. If step 0's bound is small because the trees rarely differ in only part of a 64x64, more kinds
  would not change that.

## After step 0 (amended 2026-11-16)

Measured on gate/row17-step0 (28134d7, 3741332). The bound is 1.026 times the realised at q130 and q160
(1.013 over q100 to 190; 1.149 in the mean and 1.225 in total in the build's own form), against the line of
1.3: about -3.035% where the list gives -2.959%. Only 0.1 to 9.5% of the offered 64x64s have every tree split
into quarters. **Not built; the unit stays 64.**

## Limits

- Step 0's bound ignores what a quarter's choice does to the next one; the build's mechanism line is where
  that shows.
- The conversion from J to BD-rate is by one ratio from the same streams; it is a size, not a promise.

# Chroma in the RD pass's decisions, a correct version (design)

2026-11-16. Design only; nothing built or run for it. Row 2 of docs/reports/2026-11-16-effort-held-plan.md. The
user's rules: effort does not hold an item back; speed is set aside; PSNR-YUV 6:1:1 and SSIMULACRA2 are the bars.

## Why

- Chroma is CelV2's worst plane. At the same luma PSNR, U and V are 1.1 to 2.4 dB under SVT-AV1 preset 0 on all
  8 sources (120 frames, measured 2026-11-12), and the gap is +34.0% by YUV against +19.2% by Y (a9d5670).
- The pass chooses partitions, modes, references and MVs on luma alone. The coder then codes chroma with whatever
  those choices give it. Per-unit chroma filters (648b2a7, -1.04%) repair some of it after the fact.
- It was tried once as a switch, W4 (`CELV2_WIDE=4`), and lost: +6.29% in the mean, anime B +23.5% by Y and +27.9% by
  YUV, at q130 24% more bytes with luma level and U and V 0.3 dB down
  (docs/reports/2026-11-04-av1-gap-breakdown.md). The report gives a cause from reading the code, not measured.
  This design starts by measuring it.

## What W4 does, and what is wrong with it

`Pass::inter_cost()` and `Pass::intra_cost()` (src/core/rd_pass.cpp), under `p.chroma`, add each chroma plane's
`residual_cost()` to the trial. Read against what the coder does:

| # | W4 | The coder | Effect on the choice |
|---|---|---|---|
| 1 | Only blocks with both sides 8 or more | Chroma of an 8x8 area split below 8 is coded once, with the chroma-reference block's mode and MV (`xd->is_chroma_ref`) | 8x4, 4x8 and 4x4 carry no chroma cost and look cheap: more splits, more bytes |
| 2 | Intra: the luma mode on chroma | Its own chroma mode search and CfL (`set_uv_search`, `set_uv_rd`) | intra looks dear against inter |
| 3 | Chroma bits and distortion at luma's lambda and luma's quantizer rule | The coder's quantizer weighs chroma bits on its own scale (C12's weight) | the trial's chroma bits are not the bits the coder will spend |
| 4 | Chroma MVs rounded to quarter pels of the chroma plane | Eighths, with the chroma filter | small MVs' chroma error is misread; anime's fine pans most |
| 5 | Chroma's transform: the largest of the chroma block, no parts | The coder's choice of transform partition | minor |
| 6 | No side bits for chroma (the chroma mode, CfL's parameters) | Coded | intra's chroma is free in bits |

anime B's result (more bytes at the same luma and worse chroma) is larger than any one row explains by reading. So:

## Step 0: find the cause on anime B (half a day, no encoder change)

anime B (g_am30), 33 frames, q130, `CELV2_WIDE=4` against off, on HEAD. From `gacct` and the decision maps:

1. The area by block size, and the share under 8 (row 1's suspect: it rises).
2. The share of intra area in inter frames (row 2's: it falls) and of compound.
3. Bytes by plane and by symbol class: where the extra 24% sit (luma coefficients, chroma coefficients, modes).
4. One more run with `p.chroma` counted on distortion only (the bits left out; a two-line change in the gate
   build): if the loss goes, row 3 is the cause; if it stays, rows 1 and 2.

The result orders the fixes below and is written into this file before step 1 starts. If none of the four
moves, the planes themselves are suspect (the pass's chroma source against the coder's, under `--tune
animation`'s key filter and at 10 bits): compare `chroma_src` with the coder's source for one frame.

## The correct version

One switch, `X_UV=1` in the gate build (a named setting when it is kept). Off: `p.chroma` is false and the bytes
are HEAD's. Each part is measured as it is added, so the report says what each is worth.

1. **Every block carries its chroma.** A block with both sides 8 or more: as W4. An 8x8 area split below 8
   (HORZ, VERT, or 4x4 where AV2 allows it): `square()` adds the area's one chroma block to the split's cost,
   predicted with the mode and MV of the block that is its chroma reference in coding order. So NONE and the
   splits of an 8x8 are compared on the same samples. In the trial list this is one more residual part for the
   split, not a part of any one small block.
2. **Chroma on the coder's scale.** The chroma planes' distortion enters J times `X_UVD` (1.0 at first); their
   bits times the weight the coder's quantizer gives chroma bits (C12's value, read from the same constant, not
   copied). Both are swept at the gate: `X_UVD` 0.5 / 1 / 2 with the pass's bit weight 0.025 / 0.03 / 0.035.
   Chroma's quantizer step is the coder's for the frame's qindex (the frame's chroma delta q is 0 today, so
   luma's table; read through the same function so a later delta q follows).
3. **Intra chroma as the coder would choose it.** For an intra trial the chroma cost is the least of: DC, the
   luma mode's direction, and CfL with its scale fitted on the source's luma (least squares, rounded to CfL's
   alphabet), each with its side bits. The pass already predicts intra from the source's edges, so CfL from the
   source's luma is the same kind of estimate. `SideCosts` gains the chroma mode's symbols and CfL's, averaged
   over contexts from the frame's CDFs, as the luma side prices are made.
4. **Chroma prediction as the coder's.** The chroma MV at the coder's precision (eighths of a chroma sample)
   and the coder's chroma filter. `predict()` is quarter-pel for luma; chroma gets its own taps table at 16
   phases, the values taken from the coder's filter.
5. **Chroma's transform parts.** A 64-wide luma block's 32x32 chroma: the largest transform and, where the
   coder may split it, the parts, as `residual_cost()` does for luma.
6. **Compound, 8x4 and 4x8** follow luma's rules already in `inter_cost()` (no compound under 8).

Where it sits with the other items:

- Row 1 (the choice in the coder, stage B) splits a trial into its residual part and its side bits. Chroma's
  residual is part of the first; chroma's mode bits are side bits. The 8x8 split's shared chroma block (part 1
  above) needs one more slot kind; this design names it so stage B's slot layout leaves room.
- C17's GPU slots hold luma only. With `X_UV=1` the GPU does not score (as with any `CELV2_WIDE` switch today);
  chroma in the kernels belongs to the speed phase.
- The tx memo keys on the residual and the transform size, so chroma blocks share it safely.

## Gate and bars (the plan's row 2)

`tools/c17/bd_run.py`, 33 frames, 8 sources, q100-190, against HEAD.

| | Line |
|---|---|
| After step 0 and part 1 alone | anime B no worse than +1% YUV (it was +27.9%): the loss is explained. Else stop and write what step 0 found |
| Gate, all parts, the best cell of the sweep | YUV mean -0.5% or better; U's and V's BD-rate each better than Y's |
| PSNR-Y | no source over +1% |
| SSIMULACRA2 | mean no worse than 0%; a source over +1% named |
| Final, 120 frames | YUV mean -1% or better, the rest of the plan's common bar |
| Speed | S1 CPU a frame and fps reported. W4 was 1.18x; this will be more (every block, three intra chroma trials) |

A miss at the gate: the patch kept in patches/, a row in tried-not-kept, and one retry after row 1 has changed
the side bits (the plan's rule).

## Results (amended 2026-11-16)

Built and measured on t1/w4-chroma (docs/reports/2026-11-16-w4-chroma.md there). Step 0: row 1 of the table
was the cause (a split 8x8 carried no chroma, 8x4 and 4x8 area grew 65 times, 98% of the extra bytes inter side
bits); the bits' scale about a fifth. Parts 1, 3 and 4 built; 5 and 6 needed nothing. The gate passed at
`X_UVD` 0.35 (outside this design's grid; accepted on the final), and the final at 120 frames is YUV -1.28%, U
-5.14%, V -5.57%, SSIMULACRA2 -1.75%, every source better. The pass's own bit weight was not swept (the
chroma bits' weight was); it is owed on the merged tree. How it is merged and judged beside rows 5 and 16 is
in the plan.

## What is not in it

- A frame chroma delta q, or the coder's chroma weight changed: those were swept (C12, the two-dimensional
  sweeps) and fail on single sources' luma. This design changes what the pass chooses, not what the coder
  quantizes.
- CfL with the derived scale in the coder (the plan's row 7) and chroma loop filters: separate items.
- 4:4:4 and 4:2:2: the chroma-reference rule and the half sizes here are 4:2:0's.

## Effort

Step 0 half a day. Parts 1 and 2 two days, part 3 two days, parts 4 and 5 a day, the sweep and the 120-frame
final two days. About a week and a half with the report.

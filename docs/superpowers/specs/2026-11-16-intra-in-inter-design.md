# Intra blocks in inter frames, priced for real (design)

2026-11-16. Design only; nothing built or run for it. Row 5 of docs/reports/2026-11-16-effort-held-plan.md.

## What is known (measured)

- avmenc codes intra where CelV2 does not try it. Taking avmenc's choice on those leaves (diagnosis B, class i)
  is worth 5.94 points of Dragon Maid's 25.6 and 4.14 of Angel Beats' 23.4 (YUV, level 1, avmenc's partitions).
  On Dragon Maid at q100 class i is 43% of the area.
- Adding 64x64, 64x32 and 32x64 intra to inter frames' trials (`X_G11`, the oracle build) moves 92% of that area
  to class s: the mode is now a trial and loses on the pass's price. Product gate, 33 frames, 8 sources
  (celv2-bench\gates16\bd_g11.txt): PSNR-YUV -0.115% (Dragon Maid -0.42%, Angel Beats -1.29%), SSIMULACRA2
  -0.458% (Dragon Maid -4.01%).
- Why it loses, on the leaves that went from i to s (the main session's count from the `X_G11` dumps, the J of
  avmenc's choice less the pass's, a leaf):

  | | Leaves | Distortion | Residual bits | Side bits |
  |---|---|---|---|---|
  | Dragon Maid, 64 | 18,995 | 17% | 24% | **58%** |
  | Angel Beats, 64 | 7,407 | 14% | 5% | **80%** |

  No leaf under 64 moved: `X_G11` adds the 64 sizes only, and under 64 an inter frame scores one intra mode (the
  engine's).

## What the "side bits" of an intra trial are

`Pass::intra_side()`: `mode_bits(mode)` (1, 3 or 9 bits) plus, in an inter frame, `kIntraInInterBits` = 32 bits;
a 64 intra block's whole J is then raised by a tenth (`intra64_scaled()`). An inter trial's side is a few bits.
So the gap above is the 32-bit charge, with the tenth inside it (the dump cannot part them).

That charge is not a price of symbols. tried-not-kept says what it stands for: the pass predicts intra from the
**source's** edges, the coder from reconstructed ones, so the pass's intra error is too good and a fixed charge
pays for the difference. Three results fit that reading:

- the real flags from the CDFs in its place were slightly worse (2026-11-12: -0.61% against -0.70% YUV);
- 16 and 48 are no better than 32 (2026-11-02 and 2026-11-12; 16 costs AM +1.24%);
- a 128 intra block judged from source edges lost +9 to +30% on Dragon Maid (2026-11-04).

A constant cannot be right in both places: where the neighbours reconstruct well (flat anime, where avmenc takes
64 intra) 32 bits is far too much, and where they do not it is what keeps intra out. The fix is to stop
estimating: judge the intra block from reconstructed edges. That is only possible in coding order, and the
encoder already has the tool.

## The design: three parts, the full form last

### Part 0: `--rd-intra` under the new rules (an hour, options only)

Under 64, class i is "the mode was not a trial". `--rd-intra 1` scores all 13 modes on every intra block. It was
left out of the default for speed (120 frames: -0.18%, about 60% slower; it is in `--preset max`). Speed is set
aside now, so it is gated again as it is: `--rd-intra 1` against the default, 33 frames, 8 sources. Bar: the
plan's small-item line, YUV -0.3% with SSIMULACRA2 no worse than 0%. It is also the base the next two parts are
measured on, if it passes.

**Result, 2026-11-16 (the main session, 6d6552b, celv2-bench\gates16\bd_rdintra.txt): failed.** PSNR-YUV
-0.159% (yo +0.54%), PSNR-Y -0.241%, SSIMULACRA2 +0.172% (Dragon Maid +3.02%). `--rd-intra` stays in `--preset
max` only, and parts 1 and 2 are measured on the default without it.

### Part 1: 64 intra in inter frames as a setting, the charge swept (2-3 days)

- `X_G11`'s trials become a product setting (`--intra64-inter`, the name with the main session; off by default
  until it passes): inter frames score 64x64, 64x32 and 32x64 intra in every mode, as intra frames do.
- For those three sizes only, the charge and the scale are swept: `kIntraInInterBits` 0 / 8 / 16 / 24 / 32 and
  the scale x1.0 / x1.1. Blocks under 64 keep 32 (their sweep failed twice and nothing about them changed).
- This is the stand-in, and it is built first because part 2 needs its trials anyway. Expect the best charge to
  differ by source; the report gives the best cell per source as well as the mean. If they differ by 16 bits or
  more, that is the constant failing as predicted, and part 2 is the answer rather than a compromise value.

### Part 2: the 64 intra block decided by coding it (the full form, about 1.5 weeks)

W3's machinery (`CELV2_WIDE=3`): `SbDecision::alts` holds other trees for a 64x64, and `TileCoder::trial_64()`
codes each for real, compares CDF bits and squared error (luma and chroma), puts everything back and keeps the
best. Today the alternatives are the pass's trees at other weights. Here:

1. In an inter frame, for each 64x64 where the pass's best 64-size intra trial is within a margin of its chosen
   tree (its J with the charge at 0 no more than 1.5 times the chosen tree's J; the margin is swept, 1.25 / 1.5 /
   2), the pass adds one alternative: that intra block (or the two 64x32 / 32x64 halves) in its best mode.
2. `trial_64()` codes the chosen tree and the alternative and keeps the cheaper by real J. The intra block is
   predicted from the reconstructed neighbours, its chroma is in the comparison, and the coder's own searches
   (the luma mode with its angle, the chroma mode, CfL) run on it as on any intra block. No charge, no scale.
3. The pass's own comparison keeps `kIntraInInterBits` at 32 for its tree, so the tree it hands over is today's;
   the alternative is the only new thing. Off, there are no alternatives and the bytes are the default's.
4. The same for 32 and under is **not** in this part: there the alternatives multiply (a block's intra changes
   its neighbours' edges), and W3's whole-tree alternatives cover it at 4.76x. It is noted as the next step if
   part 0 shows a gap under 64.

Why this and not a better estimate: any estimate from the source's edges has the fault the three failed sweeps
share. Coding the block is what avmenc does, the encoder can already do it for a 64x64, and the user's rule is
the full form where a stand-in gives up gain.

With the plan's other rows:

- Row 1, stage B (the choice in the coder): `trial_64()` runs in the coder already, so the two meet there. The
  order is the choice first, then the trial of the alternative against the chosen tree; stage B's design keeps
  `alts` as it is.
- Row 2 (chroma in the pass) improves part 1's estimate. Part 2 does not need it: real coding counts chroma.
  So part 2 does not wait for row 2.
- Row 9 (128 intra, decided by coding the 128 block) is the same idea one size up, and reuses part 2's
  alternative with `trial_64()` extended to the superblock. It is designed after part 2 has run.

## The same bytes when off

`--rd-intra`, `--intra64-inter` and the alternative are each a setting; with none set the pass and the coder
take today's paths. Check: md5 on S1's first 33 frames, g_air, g_yo, with the settings unset, against the commit
before; `scripts\test.ps1`; a test that a frame with an alternative decodes equal to `--recon` (avmdec and
dav2d) and that the alternative is taken on a flat clip and not taken on a textured one.

## Gates and bars

`tools/c17/bd_run.py`, 33 frames, 8 sources, q100-190; the 120-frame final as the plan's common bar.

| Part | Gate (33 frames) | Final (120 frames) | On a miss |
|---|---|---|---|
| 0 | YUV -0.3%, SSIMULACRA2 no worse than 0% | the same | stays in `--preset max` only; a row in tried-not-kept |
| 1 | the best cell: Dragon Maid -1% and Angel Beats -1.5%; no source's PSNR-Y over +1%; SSIMULACRA2 no worse than `X_G11`'s -0.46% | YUV mean -0.3% | not committed as a default; its trials stay for part 2 |
| 2 | against part 1's best cell (or the default, if part 1 missed): Dragon Maid -2% and Angel Beats -1.5%, the mean -0.5% | YUV mean -0.5%, the rest of the common bar | closed with its numbers; row 9 is then closed with it |

Mechanism check for part 2, before the BD runs: diagnosis B's build on Dragon Maid, level 1 with the dump: of
the leaves that are class s under `X_G11` with avmenc's choice intra, half or more take the alternative.

Speed is measured and reported, not judged. Part 0 was about 60% slower when last measured; part 2 codes one
more 64x64 where the margin lets it, and the report gives the share of 64x64s that got an alternative.

## Limits

- The two sources behind the design are anime with large flat areas, 33 frames, avmenc's partitions. The gates
  are on the product's own partitions and all 8 sources for that reason.
- Part 2's margin decides how often a trial is coded; too tight and avmenc's cases are missed, too loose and the
  time grows. Its sweep is part of the gate.
- An intra 64x64 changes what its neighbours predict from. `trial_64()` compares one 64x64 at a time, so what
  the choice does to the next superblock is not counted, as in W3.

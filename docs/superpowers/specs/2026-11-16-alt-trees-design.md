# More candidates, judged by coding: alternative trees by kind (design)

2026-11-16. Design only; nothing built or run for it. Rows 4 and 6 of
docs/reports/2026-11-16-effort-held-plan.md, rewritten after row 1 stopped. It replaces the deeper-search
design's row 1 ("more candidates scored in the GPU's slots") as the form these rows are built in.

## Why the old form is not built

The old row 4 gave the pass more trials and let the pass's J choose. Everything measured since says the pass's
J cannot be the judge of them:

| Measured (33 frames, 8 sources unless said) | Result |
|---|---|
| Each reference's best MV as trials (`CELV2_WIDE=1`) | +0.47% YUV |
| Every pair (`CELV2_WIDE=6`) | +0.08% |
| The stack's MVs as trials (`X_MVN`), against the price alone | Angel Beats -2.24%, Dragon Maid +0.48%; keep rule missed |
| The same in diagnosis B's build | class n mostly becomes class s: avmenc's MV is a trial now and still loses by the pass's J |
| Full search (`CELV2_WIDE=2`) | YUV -0.41% (Angel Beats -2.81%), SSIMULACRA2 +0.27%: fails |
| Every intra mode (`--rd-intra`), 64 intra by estimate (`--intra64-inter`) | -0.16% and -0.12%: miss |
| 64 intra **judged by coding** (`--intra64-alt 2`), 120 frames | **-1.257%**, every source better, SSIMULACRA2 -2.31% |

And the ceilings are still there: avmenc's choices where CelV2 had no such trial are 36% of diagnosis B's G in
the mean (other MVs 15.9%, other pairs 10.5%, no MV difference 4.4%, intra 2.6%, other references 2.3%), 14.6
and 15.3 points on Dragon Maid and Angel Beats.

So the candidates are worth having and the judge is what was missing. This design keeps the pass as the
**generator** of whole trees and makes the coder the **judge**, with the machinery row 5 proved.

## The mechanism

One switch family, `--alt <kinds>` (the name with the main session; a list, empty by default). For each kind
in the list the pass decides the 64x64 once more with that kind's switch on, and where the tree or any
block's decision differs from the first tree it is added to `SbDecision::alts`. `TileCoder::trial_64()` codes
the first tree and every alternative for real (CDF bits, luma and chroma squared error, the coder's own
searches) and keeps the least J, as it does for row 5's intra alternative, which stays one of the kinds.

| Kind | The pass's second run | From |
|---|---|---|
| `i` | the 64-size intra block (no second run) | row 5, in the tree: `--intra64-alt` |
| `r` | each reference's best MV on every block | `CELV2_WIDE=1` |
| `c` | every pair of references | `CELV2_WIDE=6` |
| `w` | full search, 64 pel | `CELV2_WIDE=2` (row 6) |
| `q` | 8 quarter-pel points around each single-reference trial | diagnosis B's `X_SUBPEL` |
| `p` | the MV price with the stack's MVs as trials | stage A's `X_MVS_IN`, `X_MVN` (gate build only; see "kind p") |
| `l` | the pass at other bit weights (the values `X_ALTS` has today) | `CELV2_WIDE=3`'s `X_ALTS`, the old W3 |

What the code needs beyond row 5's (about 3 days):

- `rd_pass_sb()` runs `Pass::square()` again per kind with a copy of the parameters (the `alt` lambda's place);
  the kinds' switches become fields of `RdPassParams` set per run, not process-wide environment reads.
- Equal alternatives are dropped (`trial_64()` already skips an alternative equal to the first tree; the same
  test between alternatives).
- `trial_64()`'s `d.alts` loop is already general. Its J's lambda (`trial_lambda_`) is not changed.
- CELV2_RD_STATS: per kind, the 64x64s offered and taken.
- With any kind on, the GPU's share of the pass's trials is off for the second runs (their trials have no
  slot); the first run keeps it, so the first tree is today's on every path, and the bytes with `--alt` set
  are the same at every share and thread count because the second runs are CPU only. That is checked, not
  assumed (`CELV2_RD_SHARE` 0 and 8, `--workers` 1 and 2).

**Off**: no kind, no second run, no alternative beyond row 5's: the bytes of the commit before.

## The gates: a kind at a time, then together

`tools/c17/bd_run.py`, 33 frames, 8 sources, q100-190, against the default with `--intra64-alt 2`.

1. **Each kind alone.** Kept in the list if YUV mean is -0.2% or better, no source over +0.3%, SSIMULACRA2
   mean no worse than 0% (Dragon Maid at 120 frames where the verdict turns on it). A real judge should not
   lose; a kind over +0.3% on a source is reported with that source's bytes and PSNR on the taken 64x64s, since
   it means the trial's J and the measure disagree (the loop filters, the next block's prediction).
2. **The kept kinds together**, largest first, each added only if it adds -0.1% or more to the ones before
   (the kinds overlap: an MV found by `r` is often the one `w` finds).
3. **Final, 120 frames**: the kept list against the default: YUV mean -1% or better, Dragon Maid or Angel
   Beats -2%, the rest of the plan's common bar.

Order of the single-kind gates, by diagnosis B's sizes and what is built: `p` first on the gate build (it is
row 1's follow-up A2 and needs nothing but the mechanism), then `w`, `c`, `r`, `q`, `l`.

Expected (estimates): the list together -0.5 to -1.5% YUV in the mean, Dragon Maid and Angel Beats -2 to -4%;
SSIMULACRA2 better, as row 5's was. Speed: each kind is one more pass over the 64x64 and one more coding where
its tree differs; row 5's one kind cost +86% CPU. Measured and reported per kind (S1 CPU a frame), not judged.

## Kind `w`: row 6's re-gate

Row 6 waited for stage B's price; stage B is stopped. Its re-gate is step 1 above for `w`, with both bars and
its own check: Dragon Maid q100 frame 24, the two flat 64x32 patches that became far-MV skip-mode blocks
(celv2-bench\md_ss2_check). With the judge real those 64x64s must keep the first tree: their luma error was
+296%. If they are still taken, `trial_64()`'s J is missing something there and that is looked at before any
kind is kept. Row 15 (the coder's skip-mode choice with chroma and an honest weight) removes the cause on the
default path too and is gated on its own.

The two-stage wide search on the GPU (the deeper-search design's row 6) is how `w` gets cheap, and belongs to
the speed phase. If `w` is kept, the full search on the CPU is what ships meanwhile.

## Kind `p`: what is left of row 1

The mechanism check missed its bars and stage B stops by its own rule. What the check did show: on avmenc's
partitions the price saves bytes on all three sources (Dragon Maid -1.78%, Angel Beats -1.15%, -1.93% with the
stack trials; AM -0.18%), while on the product's own partitions it loses 0.6%. So the price is right about
which trial to take inside a block and wrong, beside the pass's residual estimate, about how to split. Two
follow-ups on the gate build, the first a day:

1. **A1, the price inside the leaf only**: `block()` picks its trial by the priced J and hands the unpriced J
   (today's side bits) of that trial up to `square()`, so the partition is chosen as today. One cell: `X_MVW`
   1.0 and 0.5, with and without `X_MVN`, 33 frames, 8 sources. Line: YUV mean -0.3% with no source over +0.3%.
2. **A2, kind `p`** as above: the priced tree as a whole, judged by coding.

If either passes, the product form is small because the tree is fixed before the coder reaches the leaf: at
each inter leaf the coder has the real stack already (`av2_find_mv_refs()` for the block it is about to code)
and re-chooses among that block's trials from their residual parts (C17's slots on either path) plus the real
side bits. No recursion, nothing to undo; about a week. It is stage B cut down to what the check supports, and
it replaces the stack file of the gate.

Measured the same day (docs/reports/2026-11-16-alt-trees-a1-p.md on gate/mv-stack-price): A1 misses (-0.02 to
-0.26%), kind `p` passes (-1.256% YUV, every source better). The gain is the whole tree with a real judge, so
the leaf's choice in the coder above is not built; the product form of `p` is
specs/2026-11-16-priced-tree-in-coder-design.md.

## What is not in it

- More kinds of intra (every mode under 64 by coding): the alternatives multiply; noted in row 5's design.
- Alternatives below 64x64 (a 32x32's own trial): `trial_64()`'s unit is the 64x64. Diagnosis B's classes are
  mostly whole-block choices in flat anime; if the kinds pass, a 32 unit is the next design.
- The trained models of the deeper-search design: they pick which kinds to try where, to save time. Speed
  phase.

## Limits

- The generator is still the pass: a tree it never forms under any kind is never tried. Class n on AM (67.7% of
  its area, 4.6% reached by the stack trials) is such a case, and AM's bytes did not move.
- `trial_64()` judges one 64x64 with the frame's CDFs as they are at that point and the error before the loop
  filters; what a choice does to later blocks and frames is not counted.
- Every number in "Expected" is an estimate from ceilings measured at avmenc's partitions; the gates are on
  the product path.

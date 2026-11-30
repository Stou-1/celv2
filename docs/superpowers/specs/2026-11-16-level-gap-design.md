# Diagnosis C: where the levels' gap sits (design)

2026-11-16. Design only; nothing built or run for it. Row D of docs/reports/2026-11-16-effort-held-plan.md:
measurement in the oracle build, no product file. It can run beside the builds.

## The question

The ladder's largest step is the levels: L6 against L5 is -19.59, -25.91, -13.91, -15.63% (Dragon Maid, Angel
Beats, AM, crowd_run; docs/reports/2026-11-04-av1-gap-breakdown.md, measured 2026-11-06/07). What was learned
since, all in that report:

1. Real costs in the trellis (Q0, now the default as `--real-trellis`) closed 43-58% of L4 to L6.
2. On avmenc's own residual (Q0b, at L6, beside the coding), CelV2's trellis at 1.41 times its weight picks
   avmenc's levels on 79-99.6% of the luma TCQ area, with avmenc's count of nonzero levels.
3. And yet that same weight at L4 closes **less** than the default weight (Q0c: Angel Beats 42% against 58%, AM
   46% against 53%, Dragon Maid 44% against 43%). Every later sweep toward fewer coefficients failed on single
   sources' luma (8339a4e, 8e27cd4).

2 and 3 do not fit one story. If the quantizer's choice on a given residual were the gap, matching avmenc's
levels would close it. Two readings are left, and no run so far separates them:

- **Static**: on the same residual the two quantizers still differ where the bytes are. Q0b counted area with
  equal levels; flat anime is mostly blocks that are zero on both sides, so 99.6% of the area can be equal while
  the bytes sit in the other 0.4%. Q0b also left out chroma and the blocks off the TCQ path.
- **Dynamic**: the residuals are not the same. At L4 every frame is predicted from CelV2's own reconstruction;
  small errors in the early frames of a group are carried or paid for by every frame after. Then avmenc's gain is
  in which frames hold the precision, and a quantizer that copies its levels frame by frame on other residuals
  gets none of it. The report already saw one sign: a forced zero cannot correct a neighbour one grey step off.

The two ask for different builds, so this diagnosis measures each in bytes.

## C0: the ladder's three levels again on HEAD

L4, L5, L6 (`l4we`, `l5we`, `l6we` of `celv2-bench\l1l2\l12.py`) on the six sources with F0 streams (md, ab,
am30, cr, ck, yo), 33 frames, q100-190, with the product's quantizer as it is today. G is L6 against L4,
PSNR-YUV 6:1:1 and Y.

**Stop rule**: G under 5% YUV on both Dragon Maid and Angel Beats: the levels are no longer the largest step;
report that and stop.

## C1: the static part, on avmenc's own residual

At L6 every frame's reconstruction is F0's, so each transform block's coefficients are exactly what avmenc
quantized. Beside the coding (the stream's bytes do not change; `X_ORACLE_Q0B` already works this way), the
product's quantizer runs on the same coefficients, and for both sets of levels the run adds up, per block:

- the bits, on the same CDFs (`BlockWriter::oracle_bits()`, which `X_ORACLE_QCHECK` proved against the symbols
  written);
- the squared error in the transform domain, coefficient against dequantized level.

What is new against Q0b: bytes and error instead of "the same or not"; all three planes; the blocks off the TCQ
path; the product's settings as shipped (its weight, its chroma weight, `--rd-zero` as the source's tune has it).

Output per source and q: avmenc's and CelV2's bits and error, by class, and the **static gap**: CelV2's extra
bits at avmenc's error, as a share of the stream, the error difference converted at the slope between the
stream's own q points. Classes, the report's `dt.py` rows with one more column:

| Axis | Values |
|---|---|
| Plane | Y, U, V |
| Frame | key, shown, hidden; and the layer (`oracle::depth()`) |
| Block | intra, inter; the transform's long side 4 to 64; TCQ or not |
| How the levels differ | equal; avmenc all zero and CelV2 not; CelV2's end of block past avmenc's; the same end, other levels; CelV2's end before; CelV2 all zero |

Switch: `X_ORACLE_C1=<file>` at level 6, one line a class a frame. The self-check is Q0b's: the stream is byte for
byte the same with and without it.

## C2: the dynamic part, by the frames' depth

`X_ORACLE_LDEPTH=d` at level 6: frames at depth d or less (0 the key frame, 1 the anchors, up to 5) take
avmenc's levels as L6 does; deeper frames are coded as L4 codes them, with CelV2's own quantizer and its own
zero blocks.

Why by depth and not by block: a block's levels from avmenc are right only on avmenc's residual. In a pyramid
no frame is predicted from a deeper one, so the frames at depth d or less reconstruct bit for bit as F0's
whatever the deeper frames do. Every imported level is then applied to the residual it was made for; nothing
drifts under it. A mix by block inside a frame could not promise that.

Variants: d = -1 (every frame L4's, under L6's headers: **L4h**), 0, 1, 2, 3, 4, and 5 (= L6). Each against
L4h. The curve of gain against d says which layers hold the gap.

Self-checks, on Dragon Maid and Angel Beats at all four q: d = 5 gives L6's bytes; for every d, each frame at
depth d or less equals F0's frame (the replay's existing frame check).

What it needs in the code: the level is asked per frame. `oracle::level()` is read at per-frame and per-block
sites (the writer's `skip_txfm` and FSC at 5 and over, `imp_frame_` at 3 and over, the frame's delta q and
TMVP step); those take `oracle::level_at(display)`: 6 at depth d or less, else 4. The sequence header's sites
stay at the stream's level: they only allow syntax.

## Reading the two together

Shares of G (YUV), the mean of the sources where G is 5% or more:

| Result | Reading | What is designed next |
|---|---|---|
| C1's static gap is 60% of G or more | The quantizer's choice on a given residual, in the classes C1 names | A build per leading class: the end of block (the trellis's price of ending), the all-zero choice with the transform type's bits, the blocks off the TCQ path, chroma's levels. Each has an oracle check first: that class alone taken from avmenc in C1's shadow, the bytes saved |
| C1 under 40%, and C2's d = 1 holds 60% of G or more | The key frame and the anchors: precision put where later frames reuse it | The frame's weight by its depth and by what depends on it, measured with exact references this time (`X_ORACLE_QW` on the frames deeper than d): the rate multiplier avmenc takes from TPL per superblock is the first suspect the report left unmeasured, `rd_boost_factor` the second |
| C1 under 40%, and the gain rises evenly with d | Every layer loses a little to drift | No quantizer build. The lever is elsewhere: the references' quality (filters; L6o's +9 to +83% said how much the levels lean on avmenc's filters) |
| Between | Both | The cheaper of the two first, by the classes' sizes |

Taken as defaults without a question to the user (the plan's rule): the main session reads the table, starts
the design of the branch it gives, and reports the numbers.

## Runs and resources

At most 2 heavy jobs, affinity 0xFFFFFF000000. Estimates, not measured; the ladder's jobs were about a minute
each.

| Step | Jobs | Estimate |
|---|---|---|
| The oracle build from HEAD with the patch; self-checks | 1 build, 16 encodes | 40 min |
| C0 | 72 | 40 min |
| C1 (L6 with the shadow quantizer; slower: every block quantized twice) | 24 | 40 min |
| C2 (seven depths) | 168, less d = 5 from C0 | 1.5 hours |
| The report in docs/reports | | half a day |

Code: C1 about 150 lines beside `X_ORACLE_Q0B`'s; C2 about 100 lines and the per-frame level at perhaps 15
sites, which is where the risk is. Python: `l12c.py` from `l12.py`, the tables from `dt.py`. Four days with the
self-checks.

## Limits

- 33 frames, avmenc as the reference, 8 bits from L4 on (the report's "8 bits cost CelV2": +3.9 and +8.9% on Angel
  Beats and AM sit inside L4's rows and not inside L6's). C2's L4h carries the same cost at every d below 5, so
  the curve's shape is not moved by it, but its top step is; the report says so beside the number.
- C1's static gap is first order: one block at a time on fixed CDFs, no effect of a block's levels on its
  neighbours' contexts or on later frames.
- C2 says which frames, not which blocks; C1's per-layer rows are read beside it for that.
- avmenc's weight is not in the stream. Where a branch needs it, it is fitted, as Q0b fitted 1.41.

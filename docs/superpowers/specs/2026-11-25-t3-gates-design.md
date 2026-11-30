# T3: work the search does for nothing, gated before it starts (design, 2026-11-25)

Status: design, by the plan session. Nothing here is built or measured by it. Read for it: the observer's
tables (celv2-bench\t3o\t3_tables.txt, t3i_tables.txt; t46/t3-observer 8128960 and 771402e), their script's
field list, and the observer's diff of src/core/rd_pass.cpp and profile.h. The counts before it: T0a, T0d,
T0f (plan, 0e3480a to e59fad8).

## Changed the same day, after T0d was run again on T1's default (celv2-bench\t0d2)

With RD share 8 the default (T1), the main tree's RD, with `--rd-intra 1` and its chroma, runs on the GPU.
CPU seconds against v0.3.0 at 33 frames: default md 7.6x, yo 7.4x; alt trees off 0.90x and 0.60x; with
`--rd-intra 0` as well 0.82x and 0.54x. **On the judged machine the alt trees are nearly the whole
excess** (88 to 92% of the default's CPU), and intra in inter frames costs the CPU almost nothing.

- **T3i is no longer release work.** I0 is finished as the cheap exact item it is (it serves share 0: the
  B50 and `--device vulkan2`). I2 and I3 are suspended; they return with the share-0 path or the presets.
- **T3t is the lever, with the alt trees' trials moved to the GPU beside it** (G2 of the RD-on-GPU spec,
  exact; the plan's section of this date orders the two).
- The "Ground" and "Expectation" sections below are as written before this; read their intra figures as
  the share-0 path's.

## Ground

- The default's CPU over v0.3.0 is two things that do not overlap: the alt trees (i, w, q, l, p), about two
  thirds, and intra candidates scored by RD in inter frames (`--rd-intra 1`), a fifth to a quarter.
- Alt trees: the CPU of offers that are not coded, as a share of RD's CPU, all sources: **q 24.6%, p 14.7%,
  w 13.8%, i 8.8%, l 3.2%**; 65% together. A kind is coded in 3 to 4% of the 64x64s it is run on.
- Intra in inter frames: intra wins 0.04 to 1.6% of the blocks it is scored in. Over half its cost is the
  chroma scoring.
- The user's terms: byte-identical, or through the no-loss bar (C-0009: mean YUV <= +0.05, SS2 <= 0, no
  source YUV > +0.3; 33 frames then 120; plus a wall gain).

## The bar is on J lost, not on decisions changed

The tables' rules were fit at "under 1% of 64x64 decisions changed per kind". That is not the bar. What an
encode loses is the trial J given up (the tables' dJ), and to first order a J lost of x% is a rate of x% at
equal quality. On the fit sources the five rules sum to about 0.6% (md: i 0.599, l 0.239, p 0.189, w 0.117,
q 0.041), which fails C-0009 several times over, and md alone breaks the per-source line.

**Budget for the whole of T3 (all gates and T3i's lossy cells together): dJ at most 0.04% on the mean of the
sources and 0.2% on any one.** Rules are refit under it (step 0). The skipped shares below will be smaller
than the tables' 53 to 67%; the first tables at 0.5% of decisions (q 48%, w 51%, l 49%, p 39% on the fit)
are nearer what to expect. The encodes decide; the budget only says which rules are worth an encode.

## Step 0: the tables again, no new encode of the gated kind

The script and, where a field is missing, the observer:

1. **Rules by the budget**: per kind, the rule (two or three fields, one set for all q) that skips the most
   CPU with dJ <= 0.01% on the mean and <= 0.05% on the worst source. Then the five jointly: thresholds
   chosen to skip the most CPU under the total budget (greedy over kinds is enough).
2. **All eight sources** in the logs (ab, am, pa are missing). Fit leave-one-out: a rule is kept only if
   each source, held out, stays inside the per-source line. cr is where the first rules did not carry (4 to
   27% skipped); a rule that is safe and merely idle on cr is fine.
3. **Fields in integers.** A gate decides bytes, so its inputs must not depend on floating rounding or on
   the build: counts (nb, depth), areas in 1/4096ths, the MV spread as an integer variance times the area
   squared, bits in 1/512ths, J and distortion as int64 against lambda by cross-multiplying. The script is
   rerun on those forms.
4. **colK is defined on a reference**: "the same kind coded at this 64x64 in the nearest frame" reads the
   nearest of the frame's own references (final by W3's rule), never the frame coded last by the clock.
5. For T3i: the least chroma J in the logs (I0 needs it >= 0); I2 with one fixed table per (q band, block
   size) from the fit sources, checked on the held-out ones; I3 with the J lost at 4 and at 6 modes.

## T3t: the gate before each alt tree

For an inter 64x64, after the main tree and before a kind's tree: the kind is not offered where its rule
holds. Fields known there (the observer's): the main tree's J and squared error over lambda, residual bits,
block count, deepest level, area shares of skip, intra and compound blocks, the MVs' spread, q, the frame's
level (its q over the lowest), the distance to the nearest reference, colK. Left and upper 64s' coded kinds
are known to `p` only (it runs in the coder).

- Where: the offer of each kind in rd_pass.cpp (`known()`'s site for w, q, l; the `intra64_alt` test for
  i) and `p`'s in `TileCoder::trial_64()`. A gated offer is recorded as not offered (`sb.t0x`'s path), so
  the coder never asks for it.
- A skipped kind changes what later kinds find already tried (the duplicate checks). The tables do not
  count that; the encodes do. For that reason cells are run one kind at a time, then jointly.

| Cell | Kind | Uncoded CPU, % of RD | The tables' first rule (to be refit) |
|---|---|---|---|
| G-q | q | 24.6 | nb <= 4 and MV spread <= 7.03 |
| G-p | p | 14.7 | depth 0, level > 22, left 64 did not code p |
| G-w | w | 13.8 | residual bits <= 3, no compound, colK 0 |
| G-i | i | 8.8 | squared error over lambda > 236, level <= 38 (takes yo, air, cr almost whole; md 11%) |
| G-l | l | 3.2 | no compound, level > 22 |

- Order: G-q first, then by the table. G-l is built only if its refit rule skips over a third of l.
- Each cell: C-0009 at 33 frames against the default; CPU seconds from the same runs. The passing cells
  jointly at 33 then 120. T2's in-tree rules are measured on top of the joint form, since a gate removes
  some of the trees they would cut.
- **G-i is read per source**: on anime `i` earns its place (md codes it most, and the first rule's loss is
  all on md). A rule that only ever fires on live sources is the right outcome.

## T3i: intra in inter frames

| Cell | What | Bytes | The tables |
|---|---|---|---|
| I0 | **Inter first, then the bound.** In a block of an inter frame the inter candidates are scored before the intra ones. An intra mode's chroma is not scored when its luma J plus its side bits already loses | **exact** | removes 99.2 to 100% of intra chroma scorings (today's order: 70 to 77%); SATD order adds nothing and is not built |
| I2 | **No intra trial where inter is already good**: the best inter J per pixel under a fixed threshold for the q band and block size | byte-changing | at the median: 57 to 87% of intra skipped on md, 16 to 48% on yo, no intra win lost. At the 75th percentile wins are lost at low q (md 9.4%). "Skip with no residual" loses 3 to 16% of wins and is not used |
| I3 | The luma modes ranked by SATD, the first N scored | byte-changing | rank <= 3 holds 85 to 97% of wins, so it loses 3 to 15%: only after I0 and I2, and only if intra luma is still over 5% of RD's CPU |

- **I0's tie rule, which is what makes it exact.** Today's winner is the first candidate in today's order
  with the least J. With inter scored first, an intra candidate must win in exactly the cases it wins
  today: the implementer reads today's comparison (strict or not, and which side is first) and keeps its
  outcome on equal J. The bound then skips a mode's chroma only when it cannot win or tie-win under that
  rule: against the best inter J, and against the best intra J so far. It rests on chroma J >= 0 (step 0
  checks the logs; the build asserts it). A record another tree later asks for is computed then.
- I0 acts on the CPU's scoring. Where the GPU scores the main tree's chroma (RD share 8), the PR states
  how much intra chroma scoring is left on the CPU at share 0 and at 8, and bytes stay equal over both.
- I0 is checked by the md5 rule on every source and by the 3-run and share checks; no BD.
- **I1 is closed by the table** (the best luma mode is not the winner in 23 to 40% of md's intra wins at
  K = 1; K = 2 fails at low q) and I0 takes its saving exactly.
- I4 (candidate 34's B12 model) waits for I2's encode.

## Switches, tests, order

- Measuring switches in the environment until adopted (`CELV2_T3=q,p,w,i,l`, `CELV2_T3I=0,2,3`), as the
  project's X_ cells are; unset = the default's bytes. Adopted forms become the default with no option.
- Tests: unset = the default's md5 on three sources; each cell 3 runs equal, thread counts equal, RD share
  0 = 8, AVX2 = AVX-512 builds equal (the integer fields are for this); both decoders = `--recon`.
- Order on one hand, after T1's merge: step 0 (script, beside the build) → I0 → G-q → the other gates by
  the table → the joint form at 33 and 120 → I2 → T2's rules on top → I3 if its condition holds.
- A learned gate (candidate 34's B5 to B7 as models, or a small tree fit on these logs) is designed only
  after the joint form's encode, for the kinds and sources where the rules stay idle. Its spec is separate.

## Expectation

Guesses, to be replaced by step 0's tables and then by encodes.

- I0: most of the chroma half of `--rd-intra 1`'s cost on the CPU path: RD CPU -5 to -12%.
- Gates under the budget: a third to a half of the uncoded 65%: RD CPU -20 to -30%.
- I2: half of what intra luma leaves: -3 to -6%.
- Together with T2 and T1: the default's CPU at roughly 0.5 to 0.6 of today's. Against v0.3.0 that is
  **3.5 to 4.5 times in CPU**, where 0d0248e said 2 to 3: the budget on J is tighter than the 1% of
  decisions the earlier figure assumed. The 1080p gate of 1.0 is not reached by T3.

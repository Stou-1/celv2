# The RD pass prices MVs against the coder's MV stack (design)

2026-11-15. Design only; nothing built or run for it. Item 5 of the after-schedule plan, continued, chosen as the
next main build after diagnosis B. The user's rules for it (2026-11-15, through the main session): speed is set
aside and judged in a later phase; the bars are compression only, PSNR-YUV 6:1:1 and SSIMULACRA2.

## Why this one

- **The pass still does not know what an MV costs.** Since a9d5670 it prices the flags and NEARMV against NEWMV,
  but NEARMV means "equal to the parent square's engine MV", and every NEWMV costs the same whatever its
  difference. The coder then codes each block against the real stack (BlockWriter, the single-reference path:
  `av2_find_mv_refs()`, NEARMV where a candidate equals the MV, else NEWMV from the nearest candidate).
- **Diagnosis B** (celv2-bench\l1l2\diagb\step34_result.txt): on Dragon Maid, where avmenc's choice was a trial
  and lost (class s), its J was higher mostly in side bits (225 M against 48 M in each of distortion and residual
  bits, J units a leaf at q100). On Angel Beats the class with no MV difference to code (n) holds 14.3 points of
  the 23.4.
- **The product gates** (docs/reports/2026-11-15-deeper-search-gates.md): each reference's best MV (W1) is +0.47%
  YUV and every pair (W6) +0.08%: more MVs do not pay while their differences are free or all alike.
- **The first try** (tried-not-kept, 2026-11-12) priced the difference against the engine's MVs of the parent and
  neighbour squares and lost on anime (+0.04 / +0.57% with it against -0.70 / -0.43% without). Its revisit
  condition: the pass sees the coded neighbours' stack, or its candidates include the stack's MVs. This design is
  both halves.

## The price

For a single-reference inter trial with reference r and MV v, given the block's stack S_r (the first
`max_drl_bits + 1` entries, as the coder reads them):

| Case | Side bits (beside the flags and the reference, priced as today) |
|---|---|
| v equals S_r[i] | NEARMV's symbol + (i + 1) |
| else | NEWMV's symbol + (k + 1) + `mvd_comp_bits(v.row - S_r[k].row)` + `mvd_comp_bits(v.col - S_r[k].col)`, k the nearest entry by L1 distance |

- This is the coder's own estimate (block_writer.cpp: `near_idx + 1`, and `comp_bits() + comp_bits() + new_idx +
  1` in its NEWMV search), on purpose: the pass and the coder then rank an MV the same way. `mvd_comp_bits()`
  moves to a header both include; no second formula.
- The NEARMV and NEWMV symbols stay `SideCosts`' (`nearmv`, `newmv`, from the frame's CDFs).
- The MV is priced as the trial has it. The coder may still move a NEWMV a step at a time afterwards; that is its
  search and stays.
- Compound, **stage B, from the start** (amended 2026-11-16, the user's rule that the full version is built): the
  pair's own stack, as the coder reads it (`ref_mv_stack` of the pair's reference type: `this_mv` and
  `comp_mv`). Both MVs equal an entry i: NEAR_NEARMV's symbol + (i + 1). Else NEW_NEWMV's symbol + (k + 1) + the
  four `mvd_comp_bits()` against entry k, k the entry nearest to the pair (the coder's `compound_mvs()` rule).
  Skip mode's pair is priced as the coder codes it: the skip mode flag alone where the pair is the frame's skip
  pair with that stack's MVs. `kSideCompBias` (20 bits) is swept again from 0 with this, since it stood in for
  what is now priced.
- Skip mode's error, amended 2026-11-16 (celv2-bench\md_ss2_check: with `CELV2_WIDE=2`, Dragon Maid q100, frame
  24, two flat 64x32 patches became skip-mode blocks with stack MVs of (-112, +36) and (-18, -27) pel and no
  residual; luma error there +296%, 70% of that run's SSIMULACRA2 loss): a skip-mode trial has no residual
  part, so its J is the flag plus the full prediction error of the inherited pair, luma and (with row 2) chroma,
  never an error taken from another trial of the same pair. Where the coder may turn a block into skip mode by
  itself after the pass, it compares the same J. Which of the two took skip mode on that frame is not known;
  the stage B build checks it first, and the frame is a regression case: those two patches are not skip mode
  with the price on.
- Compound, stage A only: each MV against its own reference's stack by the second row, summed (the gate's file
  holds single-reference stacks).
- One weight on the difference bits, `X_MVW` (1.0; the first try did best at half): swept at the gate with the
  pass's bit weight, since both move together.

## The stack's MVs as trials

With S_r in hand, the block also scores S_r[0] and S_r[1] of each reference that has an engine candidate, where
they are not trials already. Those are the MVs the coder can code with no difference; today the pass only meets
them by chance. Own switch (`X_MVN`), measured apart from the price.

Stage B has the full form (amended 2026-11-16): the stack is the real one at the moment the block is decided, in
coding order, so these trials are diagnosis B's "decisions in coding order" for class n, not a stand-in. There
they are every distinct entry up to `max_drl_bits + 1` of each single reference with an engine candidate, and
the first 2 entries of each pair the block already tries; the skip-mode pair too where the frame allows it.

Amended 2026-11-16 from diagnosis B's complete tables (celv2-bench\l1l2\diagb\fix_g_shares.txt): taking
avmenc's class n choices gains 14.3 points on Angel Beats (10.8 where the pass's J agrees), 0.4 to 0.95 on
Dragon Maid, and loses 1.1 to 2.2 on AM, crowd_run, chika and yo. On three of those four the loss is in the
leaves the pass's J rejects; on AM it stays (-1.71 points) where the pass's J agrees. So:

- `X_MVN` is kept only if, against the price alone, no source is over +0.3% YUV at 33 frames; AM's number is in
  the report either way.
- The mechanism check runs on AM as well as the two anime sources: with `X_MVN=1` AM's bytes at q130 do not
  rise by more than 0.5%. If they do under stage A and not under stage B, that is the stale stack, and the
  report says so.

## Where the stack is read: two stages

The stack of a block depends on the blocks coded before it, and the pass decides before anything is coded. Two
forms; the first is a gate for the second.

### Stage A: the stack of a first encode (gate only, 2-3 days)

- Run 1, today's encoder with `X_MVS_OUT=<file>`: for every block it codes, the coder calls
  `av2_find_mv_refs()` for each single reference of the frame and writes the first 4 MVs of each stack, per 8x8
  cell of the frame (a cell takes the stack of the block that covers it; 4x4 blocks: the first).
- Run 2 with `X_MVS_IN=<file>`: `Pass::inter_side()` reads the stack of the cell at the trial block's top left
  and prices by the table above; `X_MVN=1` adds the stack trials.
- What it is not: run 2's own decisions change the stacks, and run 1's file does not follow them; a trial block
  larger or smaller than run 1's block reads a stack scanned for another size. A third run from run 2's file
  shows how much that moves the result.
- Why it is enough for a gate: it has the real scan (spatial, temporal, the MV bank, the real order), which the
  first try did not, and it needs no change to how the frame is coded.
- All of it under `#ifdef` of a gate build, or as a patch kept in patches/; nothing of stage A goes into the
  product.

### Stage B: the choice inside the coder (the product form, about 2.5 weeks)

Amended 2026-11-16: stage B is built when stage A's **mechanism check** passes, whatever stage A's BD-rate is. A
gate on another encode's stacks is a stand-in, and the user's rule is now that effort does not hold the full
version back. Stage A's BD-rate bars below are kept as what the report states, not as a stop.

- The pass is split where C17 already splits it: a trial's **residual part** has no context (what a GPU slot
  holds, `SbDecision::rd_slots`; on the CPU path the pass's own first run fills the same slots, as
  `CELV2_TEST_RD_SLOTS` does today), and the **side bits and the choice** (`square()`'s sums and compares).
- The first half stays where it is, in rows, on the CPU or the GPU. The second half moves to the coder's thread:
  when a superblock is about to be coded, the coder walks `square()`'s recursion over the slots, with the real
  stack from `av2_find_mv_refs()` for each block it prices.
- Blocks inside the superblock: the recursion writes each decided block's reference and MV into the mi grid
  before pricing the next, and restores the grid and the MV bank when an alternative loses (NONE, HORZ, VERT,
  SPLIT in turn, as avmenc's own search does).
- The stack trials have no slot (they are not known before coding): their residual part is computed in the
  coder, on the CPU.
- The output depends on the setting only: the same bytes for every thread count, share and GPU, because the
  slots' values are equal on every path (C17's proof) and the choice runs in coding order.
- Speed is not judged here. What a later phase has to deal with is known now: the choice becomes part of the
  coder's wavefront, and the stack trials are CPU work.

## After stage A's gate (amended 2026-11-16)

Stage A's BD-rate missed on every cell (the best +0.465% YUV; the plan's "Row 1 after stage A" has the table
and the reading). Three things change here:

- **Stage A2 comes before stage B**: the priced tree (this design's price and trials, from run 1's stacks) is
  handed to `trial_64()` as an alternative and judged by coding. Its gate and what follows are in the plan.
- **Stage B's own estimate for the single-reference price is about 0.** Run 3 equals run 2, and the loss
  grows with the weight on the difference bits; the exact stack is not shown to be what is missing. Stage B
  stays the full form and is built when A2 or the mechanism check gives evidence for it.
- **Skip mode's error is not the pass's to price**: the pass has no skip-mode trial; the choice is
  `BlockWriter::choose_skip_mode()`. The amendment above ("Skip mode's error") applies to that function and is
  the plan's row 15.

## Stopped (2026-11-16)

The mechanism check missed both bars (Dragon Maid's class s side-bit gap -41% a leaf against half; Angel
Beats' class n into e or s 20.8% against half; docs/reports/2026-11-16-mv-stack-mechanism-check.md on
gate/mv-stack-oracle). By this design's rule stage B is not built. What is kept from it: the price inside the
leaf only (A1) and the priced tree as an alternative judged by coding (kind `p`), both in
specs/2026-11-16-alt-trees-design.md; and W1, W2, W6 "again", which are that design's kinds `r`, `w`, `c`.

## The same bytes when off

- Stage A: nothing in the product build. In the gate build, neither variable set gives HEAD's bytes (md5 on S1's
  first 33 frames, g_air, g_yo; `scripts\test.ps1`).
- Stage B: one setting (its name with the main session; off by default until the user decides). Off: the pass
  chooses as today, before the coder, and none of the new code runs. The check is the same md5 set at 600 frames
  of S1 plus the tests, with the setting unset.
- `mvd_comp_bits()` moving to a header changes no value: the coder's bytes are compared before and after.

## The gate (stage A)

`tools/c17/bd_run.py`, 33 frames, the 8 sources, q100 / 130 / 160 / 190, against HEAD's default; SSIMULACRA2 as
bd_run.py now gives it.

1. **Mechanism first** (diagnosis B's build, Dragon Maid and Angel Beats, level 1, the dump on, with the price):
   class s's area and its side-bit gap fall by half or more on Dragon Maid; with `X_MVN=1`, half or more of
   Angel Beats' class n area becomes e or s. If neither moves, stop: the stack is not what the pass was missing.
2. **The price alone** (`X_MVW` 0.5 and 1.0, the pass's bit weight 0.025 / 0.03 / 0.035): the best cell.
3. **With the stack trials** (`X_MVN=1`) at that cell.
4. **A third run** from run 2's stacks at the best setting.

Bars to go on to stage B, at the best setting of 2 or 3:

| | Bar |
|---|---|
| PSNR-YUV 6:1:1 | mean -0.5% or better, and Dragon Maid or Angel Beats -1.5% or better |
| PSNR-Y | no source over +1% |
| SSIMULACRA2 | mean no worse than 0%; any source over +1% named in the report |
| Run 3 against run 2 | within 0.3 points of the mean; a larger move means stage A understates or overstates, and the report says which way |

Under the bar with the mechanism check passed: the stale stack is the suspect, and stage B is built all the same
(the amendment above). Only a failed mechanism check stops this design.

## The bar for stage B (the build that would be kept)

120 frames, 8 sources, against the default before it:

| | Bar |
|---|---|
| PSNR-YUV 6:1:1 | mean -1% or better (item 5's bar, unchanged) |
| PSNR-Y | no source over +1% |
| SSIMULACRA2 | mean no worse than 0%; any source over +1% flagged to the user before it is kept |
| Low half of the rate range (`an1.py`) | no worse on YUV |
| Speed | measured and reported (S1 CPU a frame, fps), not judged |
| Correctness | tests; avmdec and dav2d equal to `--recon` on the 8 sources x 4 points |

## After it: W1, W2 and W6 again

On the stage B build with the price on, each against that build without the switch, 33 frames, 8 sources:

| Switch | What | Opens (deeper-search design) | Bar |
|---|---|---|---|
| `CELV2_WIDE=1` | each reference's best MV on every block | row 1's per-reference trials | YUV mean -0.5% or better, SSIMULACRA2 mean no worse than 0% |
| `CELV2_WIDE=6` | every pair | row 1's pair slots | the same |
| `CELV2_WIDE=2` | full search, 64 pel | row 6 (the wide search in two stages) | Angel Beats or Dragon Maid -1.5% or better and the mean no worse than 0%: it is a ceiling for two sources, not a default. Amended 2026-11-16 after its product gate without the price (YUV -0.41%, Angel Beats -2.81%; SSIMULACRA2 +0.27%, Dragon Maid +2.83%: fails): SSIMULACRA2 mean no worse than 0% and Dragon Maid no worse than +1% as well, with Dragon Maid's share of area beyond 8 pel reported on both sides |

If the stage A gate passes, the same three can be run on the gate build first (run 1's stacks): a day earlier,
with stage A's caveats. A switch still at or above 0% after the price has its row closed in tried-not-kept with
this as the reason; the MV price was the condition it waited for.

## Limits

- Single-reference stacks only in the price's exact rows; compound is the sum of two single prices.
- Stage A's numbers come from another encode's stacks. They are a gate, never a release number.
- Diagnosis B's evidence is two sources at 33 frames, with avmenc's partitions; the product's own partitions may
  behave otherwise, which is why the gate is on the product path.
- What the coder does after the pass (NEWMV's step search, the precision, BAWP, warp) is unchanged and unpriced
  by the pass.

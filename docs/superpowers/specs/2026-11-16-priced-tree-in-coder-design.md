# Kind p in the product: the priced tree made and judged in the coder (design)

2026-11-16. Design only; nothing built or run for it. Row 16 of
docs/reports/2026-11-16-effort-held-plan.md. It follows specs/2026-11-16-alt-trees-design.md and the gate of
its kind `p` (branch gate/mv-stack-price, bfca954, eefbd50: docs/reports/2026-11-16-alt-trees-a1-p.md).

## What is known (measured, that report)

- Kind `p` (the pass's second run with the MV price at `X_MVW` 1.0 and the stack's MVs as trials, the tree
  handed to `trial_64()` as an alternative), 33 frames, 8 sources, against the default with `--intra64-alt 2`:
  YUV -1.256%, every source better (-0.43 to -2.09%); SSIMULACRA2 -1.124%, every source better. On S1 the
  alternative is offered on 29% of inter 64x64s and taken on 5.4%. CPU +57% a frame (under load).
- The same price judged by the pass loses at every weight (+1.16, +0.60, +0.48, +0.39% at `X_MVW` 1, 0.5, 0.25,
  0.125: no minimum below 0), and inside the leaf only it is level (-0.02 to -0.26%, every cell misses). So the
  gain is the tree as a whole with a real judge, and that is the form to ship.
- The gate's stacks come from a file: a whole first encode at HEAD (`X_MVS_OUT`), read back per 8x8 cell
  (`mvs::Grid::stack(cell_x, cell_y, ref)`). That is the one thing the product cannot have.

## The form: the stacks of the first tree's own trial coding

`trial_64()` already codes the first tree for real before it tries an alternative, and then puts everything
back. While that coding runs, the coder is at each block with the real neighbours in the mi grid and can call
`av2_find_mv_refs()` for it. So, per inter 64x64, in coding order:

1. **Code the first tree as a trial with the recorder on.** For every block coded, each single reference's
   first 5 stack MVs are written per 8x8 cell the block covers into a 64-cell grid owned by the coder
   (`X_MVS_OUT`'s code with memory in place of the file; the same rule for blocks under 8x8). Its J is kept:
   it is the first tree's J in the comparison that follows, so this coding is not extra where an alternative
   existed already.
2. **Put everything back; run the pass's second run for this 64x64 on the coder's thread**, with the price and
   the stack trials reading that grid (`RdPassParams::mvs`, `stack_trials`, as the gate's kind `p` sets them).
3. **If its tree differs** from the first and from the other alternatives, it joins them; `trial_64()` goes on
   as today and keeps the least real J.

Against the gate's form the stacks are better in two ways and the same in one: the neighbours outside the
64x64 are what was really coded (the gate's were HEAD's, without the intra alternative: the report's caveat),
and they follow the alternatives taken in earlier superblocks; inside the 64x64 they are still the first
tree's, read by a second tree that may split otherwise (stage A's "another block size's stack", which run 3
showed to matter little).

What it needs in the code (about a week):

- **The recorder in the product**: core/mv_stack.* leaves `CELV2_MVS_GATE` for its in-memory half (the grid
  and the writer's call in the coder's mode-info path); the file reader and writer stay in the gate build.
  The gate's self-check (what is recorded against the stack the single-reference path reads) stays as a debug
  assertion.
- **The pass callable from the coder**: `rd_pass_sb()`'s second run needs this 64x64's candidates
  (`SbDecision::cands`), the source and the references as the pass reads them (`Frame420`), and the
  parameters. The pipeline keeps them alive until the frame is coded and hands the coder a small context;
  `rd_pass_alt(ctx, sb, 'p', grid)` returns the tree. Its residual parts are computed on the CPU (no slots),
  as the gate's second runs are.
- **`trial_64()` with no alternative yet**: today it returns at once when `d.alts` is empty. With `p` on, an
  inter 64x64 always takes step 1. A 64x64 past the frame's edge takes none (row 5's shortcut).
- **A setting**: kind `p` of `--alt` now means this form in the product build; the gate build keeps the file
  form under `X_MVS_IN` for comparison.

**The same bytes**: with `p` off, `trial_64()` and the pass are today's: md5 on S1's first 33 frames, g_air,
g_yo against the commit before; `scripts\test.ps1`. With it on, everything new runs in coding order on values
that do not depend on the path: the same bytes for `--workers` 1, 2 and auto and for `CELV2_RD_SHARE` 0 and 8
(checked on S1 and two sources), and avmdec and dav2d equal to `--recon` on 8 sources x 4 points.

## One cell first, on the gate build (an afternoon)

The report's caveat, measured before the week is spent: kind `p` with stacks written by an encode that had
`--intra64-alt 2` and `p` on (the gate's run 3: `X_MVS_OUT` of the run above as `X_MVS_IN`). Within 0.3 points
of -1.256% and the product form goes ahead as designed. A larger fall means the stacks' origin matters after
all, and the design gets step 2 run twice (below) from the start.

## Gate and bars

`tools/c17/bd_run.py`, 33 frames, 8 sources, q100-190, against the default with `--intra64-alt 2` (and the
other kinds kept by then, on both sides).

| | Line |
|---|---|
| Mechanism | S1: the alternative offered and taken on shares within a third of the gate's (29% and 5.4%); a much smaller taken share says the recorder or the grid is wrong before any BD run |
| Gate | YUV mean -0.95% or better (the file form's -1.256% less 0.3), no source over +0.3%, SSIMULACRA2 mean no worse than 0% |
| Against the file form on the same build | reported per source; the product form is expected level or better |
| Final, 120 frames | YUV mean -1%, the rest of the plan's common bar; Dragon Maid's SSIMULACRA2 at 120 frames by the plan's rule |
| Speed | S1 CPU a frame and fps, 3 rounds, reported. It will be more than the gate's +57%: every inter 64x64 is coded once more, and the second run moves to the coder's thread |

Two cells swept at the gate, both a switch in the gate build:

- `X_MVW` 1.0 against 0.5 for the second run (the gate used 1.0; with a real judge the generator's weight only
  changes which tree is offered).
- Step 2 run twice: the second tree's own trial coding records its stacks and a third tree is made from them
  (only where the second tree was taken). Kept if it adds -0.1%.

On a miss with the file form still passing: the file form's stacks hold something the trial's do not; the
report gives the taken share and the two forms' disagreement per source, and the row stays open for one
retry with the stacks recorded after the whole superblock row is coded once (the frame coded twice), which is
the gate's form exactly.

## Where it goes

By expected BD-rate a week it is the first build of the plan: -1.0 to -1.3% in a week, measured in its file
form and not an estimate from a ceiling. Track 1 builds it now. The other kinds' single gates (w, c, r, q, l)
are runs on the mechanism that exists and go on beside it; the kept list and the 120-frame final wait for this
form, since `p` is in the list.

## What is not in it

- The pair's joint stack and skip mode in the price (the stopped stage B's parts). The second run prices a
  pair as two singles, as the gate did. A sweep for later, once this form is in.
- The price as the pass's own judge, at any weight, and the leaf's choice in the coder: both measured and
  missed; not built.
- A cheaper recorder (the stacks without coding the first tree): speed phase.

## Limits

- 33 frames behind the pass; the 120-frame read of the file form is running and is the better number when it
  lands.
- One 64x64 at a time, the error before the loop filters, as every `trial_64()` decision.
- Inside the 64x64 the stacks are the first tree's. If the third-tree cell gains, that is how much this costs.

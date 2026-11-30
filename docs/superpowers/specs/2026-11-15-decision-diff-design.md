# Diagnosis B: the decision diff between L1 and L2 (design)

2026-11-15. Design only: nothing here was built or run (the PC was in use). Source of the task:
reports/2026-11-12-after-schedule-plan.md, section 3.4, in the user's AV2 project folder.

## The question

Stage 3's ladder (docs/reports/2026-11-04-av1-gap-breakdown.md) says avmenc's modes and MVs on avmenc's own
partitions (L2) code smaller than CelV2's modes and MVs on the same partitions (L1): md -25.9%, ab -15.0%, am30
-3.5%, cr -4.5% (PSNR-Y, 33 frames, measured 2026-11-06 to 11-10). It does not say why CelV2 chose differently:

1. **Score loss**: avmenc's choice was among the RD pass's trials and another trial got the lower J.
2. **Candidate loss**: avmenc's choice was never a trial.
3. **Not expressible**: CelV2 cannot code it (the replay's `Kind` counters; under 3% of the area before).

The answer picks what is built next: better prices in the pass (the after-schedule plan's item 5, part done in
a9d5670) or more candidates scored on C17's GPU slots (item 6). They are 1-3 weeks each and touch different code.

## What exists

- F0 streams (avmenc cpu-used 0, no temporal filter), 33 frames, q100 / 130 / 160 / 190:
  `celv2-bench\f0\{md,ab,am30,cr,ck,yo}_f0_{q}.ivf`. ck and yo are new since the ladder (2026-11-12).
- Their dumps: `celv2-bench\l1l2\d6\{src}_{q}.bin` (oracle_dump's format, tools/oracle/oracle_format.h). Each
  `OracleBlock` holds avmenc's mode, references, MVs, `ref_mv_idx`, `skip_mode`, `motion_mode`, `bawp`,
  `comp_type`, `cwp`, `amvd`, `interp`, `precision`, and the intra fields.
- The ladder's driver: `celv2-bench\l1l2\l12.py` (frame list by `X_L0`, encode, avmdec, equal to `--recon`, PSNR-Y).
- L1 in a `CELV2_ORACLE` build: the engine runs, `SbDecision::forced` holds avmenc's tree, and
  `Pass::leaf()` (src/core/rd_pass.cpp) picks each leaf's mode with `Pass::block()`'s trials. The matching
  avmenc leaf is `forced->blocks[i]`, in the same order `Pass::leaves()` walks; its `imp` points at the
  `OracleBlock`.
- L2: `ImportEngine` hands `forced`'s blocks to the coder; a block with `imp` set is coded as avmenc chose it; the
  coder's own searches are off for the whole frame (`own`, src/core/encoder.cpp, `TileCoder::code_row`); the
  headers take avmenc's `max_drl_bits`, `reference_mode`, skip mode flag and no global motion
  (`oracle::level() >= 2` in seq_header.cpp, codec_state.cpp, encoder.cpp).

So the pass's trial list and J for every leaf, and avmenc's choice for the same leaf, are both in one process
at L1. Nothing new has to be dumped from avmenc.

## Two measurements

A per-block dump says **why** (M1). It cannot say **how many bytes**: a block's choice moves its neighbours'
MV stacks, the CDFs and the frames predicted from it, and the pass's own J is the thing under question. So the
bytes come from encodes that take avmenc's choice on one class of blocks only (M2), the ladder's own method.

### M1: the dump (`X_ORACLE_DIFF=<file>`, level 1)

In `Pass::leaf()`, after CelV2's choice `out` is known, with `A = forced->blocks[i]`:

1. The trial list. `block()` already keeps `tried[]`; under `CELV2_ORACLE` it also reports each trial's
   decision and J (and the intra modes it scored) through an optional out-parameter. The 4:1 / 8:1 / 4x4 path
   of `leaf()` reports its pool's trials the same way.
2. A's **base**: (ref, MV) or (ref, MV, ref2, MV2), or the intra mode. Two bases are equal when every field
   is equal (MVs in 1/8 pel).
3. A's J by the pass's own cost, when its base was not a trial: `inter_cost(A).j(lam, inter_side(A))` or
   `intra_cost()`, the same calls a trial gets. One extra trial a leaf; the dump run is slower, its bytes
   are L1's.
4. One record a leaf (text, one line, a mutex around the write; the pass runs on several threads):
   display, layer (`oracle::depth()`), x, y, w, h, class, sub-kind, the `Kind` bits the replay raised for
   this block, J of the choice and of A split into distortion, residual bits and side bits (`Cost`'s parts),
   the distance from A's MV to the nearest trial of the same reference, avmenc's mode and tool fields.

Classes, tested in this order (the letter is M2's too):

| Letter | Class | Test |
|---|---|---|
| e | equal | `out`'s base equals A's, and A uses no tool below |
| t | tool only | bases equal, but A uses something the pass never chooses: `motion_mode` not simple, BAWP, `comp_type` not the average, `cwp`, `amvd`, a block interpolation filter, a block MV precision; intra: an angle delta, MRL, CfL, a joint mode outside the pass's 13 |
| s | score | A's base was a trial and lost on J |
| n | candidate: NEAR | A is inter, its mode codes no MV difference (NEARMV, GLOBALMV, skip mode, NEAR_NEAR), base not a trial |
| m | candidate: MV | A is single NEWMV, its reference has a trial on this leaf, base not a trial. Sub-kind by distance to the nearest trial of that reference: up to 1/4 pel, up to 1 pel, up to 8 pel, up to 64, beyond |
| r | candidate: reference | A is single, and no trial of this leaf uses its reference |
| c | candidate: compound | A is compound, base not a trial. Sub-kind: the pair has no trial, or it has one with other MVs |
| i | candidate: intra | A is intra with a mode the leaf did not score (inter frames score the engine's one mode; no intra above 32 without `--intra64`) |

Every candidate record also carries **w** (A's J under the pass's cost is below the choice's: it would have won
as a trial) or **l** (it would still have lost: both the list and the price are in the way). A block the replay
could not express keeps its class and its `Kind` bits; the report gives their area apart.

M1's tables, per source and q, by area and by count: the eight classes, the sub-kinds, w against l, and for
class s the mean gap in J split into distortion, residual bits and side bits.

### M2: the mix (`X_ORACLE_MIX=<letters>`, level 1)

`leaf()` returns A instead of `out` for the leaves whose class letter is in the list (two more letters:
**W** every candidate leaf marked w, **L** every one marked l). What has to hold for a mixed frame:

- A block with `imp` set is coded as avmenc chose it; one without it gets the coder's own searches. Today
  `own` is one flag a frame: with the mix on, the searches are set as at L1 and each call is skipped for a
  block whose decision has `imp` (BlockWriter's `set_intra_search`, `set_intra_rd`, `set_uv_search`,
  `set_uv_rd`, `set_inter_search` call sites).
- The headers are L2's whenever the mix is on, also with an empty list: a helper in tools/oracle,
  `level() >= 2 || mix on`, at the sites that take avmenc's `max_drl_bits`, `reference_mode`, skip mode flag
  and no global motion. The engine and the pass keep level 1.

Variants, 12 a source and q: none (called **L1h**: L1 under L2's headers), each of e t s n m r c i alone, W, L,
and all eight letters. The gain of a variant is its BD-rate against L1h.

Self-checks (the diagnosis does not start until both hold, on md q130):

1. All eight letters: the same bytes as `X_ORACLE_LEVEL=2`.
2. No `X_ORACLE_MIX`, no `X_ORACLE_DIFF`: the same bytes as the oracle build before the patch at L1, and the
   product build (no `CELV2_ORACLE`) the same bytes as HEAD on S1's first 33 frames; `scripts\test.ps1` passes.

### Outputs

Per source, and the mean:

1. G = L2 against L1h, and L1h against L1 (what the headers alone cost), BD-rate YUV 6:1:1 (pass/fail) and Y.
2. Each class's share: its variant's gain over the sum of the eight. The sum against G shows how far the
   classes interact; if it is outside 0.7-1.3 of G, the shares are reported with that warning and W and L
   decide.
3. Score group **S** = s + L. Candidate group **C** = W, split by kind in proportion to n, m, r, c, i's own
   variants weighted by their w area from M1. Tools **T** = t. Coder **E** = e.
4. M1's tables beside them.

## The decision

G is measured again first, because the pass has changed since the ladder (side prices from the CDFs,
`--real-trellis` on). **If G is under 3% YUV on both md and ab at HEAD, stop**: modes and MVs are no longer
where the gap is, and the report says so.

| Result (shares of G, mean of the sources where G is 3% or more) | Build next |
|---|---|
| S 60% or more | Item 5, continued; nothing on the GPU. Which price: class s's J gap in M1. Side bits lead: the MV difference priced against the coded MV stack (tried-not-kept's revisit condition for the MV row). Residual bits or distortion lead: the cheap real residual price (C11's revisit condition: tables from the CDFs inside the vector TCQ) |
| C 60% or more | Item 6 on C17's base: more trials a block, scored in the GPU's slots (`SbDecision::kRdSlots`, `CELV2_RD_SHARE`), so the CPU and the frame's chain do not grow. The kinds in order of their share |
| Neither | Item 5 first: it is the cheaper one, and item 6's trials need its prices to win |
| T 40% or more (not in the plan's table) | Neither item as planned. The tools ranked by M1's area; back to the user, since the single-tool gates of week 1 (G1.1, G2.2) both failed |
| E 30% or more (not in the plan's table) | The coder's own re-scoring loses against taking the pass's choice as it is: look there first, it is a few days |

For item 6, each kind gets a ceiling from a switch that exists, before anything is built (level 1, the dump on;
how many of the kind's leaves become class e or s, and L1's bytes):

| Kind | Switch | What it would become |
|---|---|---|
| r | `CELV2_WIDE=1` (each reference's best MV on every block) | per-reference trials in the slots |
| m beyond 8 pel | `CELV2_WIDE=2` (full search, 64 pel) | a wider or second-stage search in the ME kernel |
| m within 1 pel | none | sub-pel refinement of the trials (tried-not-kept's quarter-pel row) |
| c | `CELV2_WIDE=6` (every pair) | more pair slots |
| n | none | the left and above blocks' MVs as trials; needs decisions in coding order or the pass inside the coder's wavefront |

## Code

All under `#ifdef CELV2_ORACLE` or in tools/oracle; the product build's bytes do not change.

| File | Change |
|---|---|
| tools/oracle/oracle.h, oracle.cpp | `mix()`, `mix_has(letter)`, the L2-headers helper, the dump file and its mutex, the classifier (pure: a leaf's trials, `out`, A in; class and sub-kind out) |
| src/core/rd_pass.cpp | `block()`'s optional trial report; `leaf()`: classify, dump, return A where the mix says so |
| src/core/encoder.cpp, src/bitstream/block_writer.cpp | the coder's searches skipped for a block with `imp` when the mix is on |
| src/bitstream/seq_header.cpp, src/state/codec_state.cpp, src/core/encoder.cpp | the `level() >= 2` header sites take the helper |
| tests | the classifier's table test in the oracle build: one hand-made leaf a class |
| celv2-bench\l1l2 (outside the repository) | `l12b.py` from `l12.py`: the 12 variants, PSNR-YUV beside Y; `diffb.py`: M1's tables and the shares |

About 200 lines of C++ and 150 of Python. Two days with the self-checks.

## Runs and resources

At most 2 heavy jobs at a time, each started with affinity 0xFFFFFF000000 (the driver's JOBS argument 2;
`--workers 2` an encode as the ladder has it). The GPU is used by the engine at level 1; `CELV2_RD_SHARE`
stays unset. Times are estimates, not measured; the first two jobs give the real figure.

| Step | Jobs | Estimate |
|---|---|---|
| 0. Oracle build from HEAD with the patch (`build_oracle.ps1`), self-checks | 1 build, 4 encodes | 30 min |
| 1. G again: L1, L1h, L2 on md and ab, 4 q. The stop rule | 24 | 15 min |
| 2. M1 on md and ab, q130 and q160; read the tables, fix the classes if one holds over half the area with no meaning | 4 | 10 min |
| 3. M1 and M2 on the six sources, 4 q, 12 variants | 288 | 2.5 hours at about 1 minute a job, 2 at a time |
| 4. The ceilings (three switches, md and ab, 4 q, dump on) | 24 | 30 min; `CELV2_WIDE=2` is slow, perhaps 2 hours more |
| 5. Report in docs/reports, a row each in tried-not-kept where a branch closes | | half a day |

A row counts only as in `l12.py`: the stream decodes with avmdec, equal to `--recon`, and the frame list holds.

## Limits

- 33 frames, six sources, avmenc as the reference encoder. On ck and yo avmenc itself was behind CelV2 against
  AV1 at 33 frames; if F0 does not beat L1h there, those two sources leave the mean and are reported apart.
- The classes go by the pass's choice, not by what the coder wrote after its own re-scoring; class e's variant
  measures that step.
- A leaf's class is fixed under L1's neighbours. In a mixed frame the neighbours differ, so the shares are of
  single classes, and the sum against G (output 2) is the only check on their interaction.
- Partitions are avmenc's throughout. What CelV2's own partition choice costs is L0 against L1, not this.

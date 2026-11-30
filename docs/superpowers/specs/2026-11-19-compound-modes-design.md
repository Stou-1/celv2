# Spec C: compound from the candidate list, and the tools that ride on it (2026-11-19)

Status: design, by the planning session. Candidates 13, 4, 14, 15, 12 and 17 of
docs/reports/2026-11-19-try-all-candidates-plan.md. Read from src/bitstream/block_writer.cpp at 2be038a and
AVM v1.0.0 (av2/decoder/decodemv.c). Nothing built. The shares below are use, not gain.

## Why

avmenc's own streams against CelV2's (0-C; % of the inter area, anime / live action):

| | avmenc | CelV2 |
|---|---|---|
| Compound with its own mode | 35.8 / 49.5 | about 9 |
| NEAR_NEARMV coded | 9.0 / 6.8 | only through skip mode |
| NEAR_NEWMV, NEW_NEARMV | 3.5 / 5.3 | never |
| NEW_NEWMV, JOINT_NEWMV | 6.0 / 8.5 | 6.8, 2.05 |
| OPFL forms (mostly of NEAR_NEARMV) | 4.2 / 25.1 | off |
| Refinemv | 4.7 / 18.6 | off |
| Difference-weighted | 7.3 / 8.4 | off |
| CWP | 6.3 / 2.7 | off |
| AMVD in compound | 10.0 / 15.6 | off |
| Same-reference compound | Angel Beats 12.2 | throws |

CelV2 can say "two references" in two ways only: skip mode (no residual, no choice of anything) or
NEW_NEWMV / JOINT_NEWMV (one or two MV differences paid). The cheap middle, two MVs taken from the list
with a residual, is missing, and every decoder-side tool for compound stands on it. Neither OPFL nor
refinemv applies to skip-mode blocks in AVM v1.0.0.

It follows `skip_txfm` in the order: with that flag a block needs skip mode less, and the share that
compound modes can win is larger.

## The syntax, as AVM reads it

For a compound block that is not skip mode, in order (decodemv.c):

1. `read_inter_compound_mode()` (:740): with two different references, `inter_compound_mode_is_joint_cdf`;
   if not joint, `inter_compound_mode_non_joint_type_cdf[ctx]` with NUM_OPTIONS_NON_JOINT_TYPE values, the
   offset of the mode from NEAR_NEARMV (the writer sends only NEW_NEWMV's today, block_writer.cpp:1972).
   With the same reference twice, one symbol from `inter_compound_mode_same_refs_cdf`.
2. Where the frame's `opfl_refine_type` is REFINE_SWITCHABLE and the block allows it: `use_optflow_cdf[ctx]`;
   1 turns the mode into its `_OPTFLOW` form.
3. `amvd_mode_cdf` where the mode allows AMVD (written 0 today).
4. The motion mode, `jmvd_scale_mode`, the DRL index (one for the pair, or two where `has_second_drl()`),
   the precision, `assign_mv()`: no difference for NEAR_NEARMV, one for NEAR_NEWMV and NEW_NEARMV.
5. `read_refinemv_flag()` (:2579): the default from `get_default_refinemv_flag()`, a symbol only where
   `switchable_refinemv_flag()`.
6. The compound's type (:2907), only for a mode below the `_OPTFLOW` ones, with no refinemv flag where that
   is switchable, not joint AMVD: `comp_group_idx` where masks are allowed for the size; if 1,
   `compound_type_cdf` (wedge or difference weights) where a wedge is allowed for the size; then the wedge's
   index and sign, or the difference mask's type.
7. `cwp_idx` where `is_cwp_allowed()` (:2957). **A skip-mode block takes the weight of its candidate**
   (:2960), so turning CWP on changes skip-mode blocks too.

The prediction for all of it is the linked library's (`av2_build_inter_predictors`), which the coder
already calls.

## Stages

One commit each, each behind a value of one new setting, `--comp N` (0 = today's bytes), each gated against
the default and against the stage before. All in src/bitstream/block_writer.cpp unless said.

| Stage | What is added | The decision |
|---|---|---|
| C1a | NEAR_NEARMV with a residual, NEAR_NEWMV, NEW_NEARMV **for blocks the pass decided as compound** | beside the existing descent on the pair: for each DRL index, NEAR_NEARMV with that pair (no difference); for the best index, each side kept from the list and the other as refined (NEAR_NEWMV, NEW_NEARMV). Bits: the non-joint type's symbol, the index, the differences. The least J |
| C1b | The same **for blocks the pass decided as single** | the gateway. After the single mode is chosen: NEAR_NEARMV trials for a few pairs of references, each with the first two DRL indices: the block's reference with the nearest reference on the other side in time; the pair skip mode would use. Kept if J with the reference and mode bits is less. At most 4 trials a block; the number is swept (2 / 4 / 8) |
| C1c | **The pass prices a compound candidate as the list would code it** | today the pass charges a pair `20 + a + b` bits. Where both MVs equal a candidate of the pair's stack, the price is NEAR_NEARMV's; where one does, NEAR_NEWMV's. The stack prices exist from gate/mv-stack-price (merged at step 2). Files: src/core/rd_pass.cpp and the side prices in src/core/encoder.cpp |
| C2 | OPFL, switchable (sequence `enable_opfl_refine` to the switchable value; frame `opfl_refine_type`) | one more trial on the chosen compound mode where `use_optflow` is allowed. The 2026-10-27 try turned it on for **all** compound blocks and was worse; this one decides by block |
| C3 | Refinemv (sequence `enable_refinemv`) | where the flag is switchable, one trial; where it is the default and not coded, the trial that chose the mode already ran with it, so the state is set before the mode's trials |
| C4 | Difference-weighted compound (sequence `enable_masked_compound`; `comp_group_idx`; the wedge never chosen at this stage) | two trials (the two mask types) on the chosen mode where step 6's conditions hold |
| C5 | CWP (sequence `enable_cwp`) | the weights other than equal, tried in order of their index, stopping at the first that does not improve. Skip mode's inherited weight is set as the decoder sets it, and skip-mode trials are scored with it |
| C6 | AMVD in compound (the symbol written for real; the joint form has its own scale table) | where the refined difference is on the AMVD grid, or one step from it, the AMVD form's cost |
| C7 | The same reference twice (`num_same_ref_compound` in the sequence; `inter_compound_mode_same_refs_cdf`; the second DRL index) | C1b's trials with the block's own reference as both |
| C8 | The wedge | last: 0.4 / 2.9% of avmenc's area and a search over angle, distance and sign. A pruned search (the angles nearest the edge direction of the two predictions' difference) |
| C9 | GLOBAL_GLOBALMV (the non-joint type's symbol for it) | on compound-decided blocks whose pair equals the two references' global MVs. After candidate 21's cells (a model for pans); with IDENTITY models it only renames the zero pair |

## What must hold

- **The writer mirrors the decoder's order above, symbol for symbol**; each stage narrows the throws that
  guard what is still unsupported (block_writer.cpp:1865, 1974, 1988, 2005, 2453) and removes none
  wholesale. The stream against `--recon` through avmdec is the test, on a clip that takes each new mode
  (the test prints the count and fails on 0).
- **`av2_find_mv_refs()` is called with the mode set as the decoder has it** when the candidates are read:
  the existing check "compound predictors changed with the mode" (block_writer.cpp:2007) stays and covers
  the new modes.
- **Decoder-side refinement changes the MVs later blocks see** (refinemv, OPFL write refined MVs into the
  motion field). The coder's state after the block must be the decoder's, by calling the same functions on
  the final choice, not on the last trial.
- **Chroma**: the trials' cost is luma. `kJointBias` (2 bits) was needed for that reason on JOINT_NEWMV; each
  stage reports U and V beside Y, and a stage that wins Y and loses chroma gets a bias swept before it is
  judged.
- **Decoders**: avmdec and upstream dav2d's main, unpatched, on 8 x 4, at each stage.

## Step 0 and the checks

- avmenc has no switch for the modes of C1, so C1 has no step 0 other than building C1a, which is small
  (the symbol exists, the descent exists). C1a alone is expected to move little: it only re-prices blocks
  that are already compound. **C1b and C1c are where the share can change**, and C1 is judged after C1b.
- For C2 to C8 the plan's 0-B gives avmenc's worth with CelV2's tools (opfl-refine, refinemv, masked-comp
  and its two halves, cwp, onesided-comp, adaptive-mvd). They are built in the order of those numbers; the
  order above is by use and is a guess until then.
- Beside every gate: the share of the inter area by compound mode and tool, by source, from the plan's
  inspector (celv2-bench\tools\mv), against avmenc's table. The line for C1 beside the common gate: the
  share of compound with its own mode at least doubles on the live sources, or the report says where the
  decision loses (the price, the pairs tried, the pass).
- Live action is where this is aimed (NEW_NEWMV 13.9% there against 1.9% on anime in CelV2; OPFL and
  refinemv 19 to 25% in avmenc): the live sources' table stands beside the mean at every stage, and a stage
  that helps them and costs anime is gated once more under `--tune animation` off and on before it is
  placed.

## Cost

C1b adds up to 4 coder trials to every single-reference block, each a compound prediction and a transform:
the largest CPU item of this spec. Measured at its gate as CPU a frame and entered in "Speed debt"; not
judged. The sweep of the trial count (2 / 4 / 8) gives the price of each step.

## Risks

- The pass decides the partition and the reference without these modes; C1c is what tells it, and may be
  where most of the gain or most of the work is.
- avmenc's shares are with exhaustive search at cpu-used 0; a few trials a block will reach a part of them.
- Enabling a sequence flag can change blocks that never choose the tool (CWP through skip mode's inherited
  weight; refinemv's default flag). Each stage's "off" must be the true off: the sequence flag stays 0 at
  `--comp` below the stage, and the bytes are checked there.

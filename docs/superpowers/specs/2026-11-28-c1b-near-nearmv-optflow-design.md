# C1b: NEAR_NEARMV with optical-flow refinement and no residual, chosen in the coder (design, 2026-11-28)

Status: design only. Written by the plan session from the observer's table (t80/c1b-obs 8625034,
celv2-bench\c1b\table.md), the count (celv2-bench\c1count\tables.md) and the OPFL spec (6159f6e). **The
observer's code was not read for this**; where this text names a place in the code it is the place the
main session reported, and the builder corrects the name, not the rule, if it differs. Base: t78/opfl
(R1, R2) with t80's observer. Lane L2: a compound mode the coder has never written.

## 0. Decisions

| Question | Decision |
|---|---|
| What is added | One mode offer: NEAR_NEARMV_OPTFLOW, no residual, for a block the coder has already decided |
| Where | In the coder, once per decided block, beside choose_skip_mode(), where the observer ran. Not in the RD pass, not on the GPU |
| For which blocks | A block decided as skip mode with no residual, or as a single with no residual. Nothing else in cell 1 |
| Which candidates | The observer's set: the skip pair, plus the pairs that hold the decision's reference; one candidate per DRL index |
| How it is chosen | The coder's J of the offer against the coder's J of the decided block, both with the real symbol costs. The offer replaces the block only if its J is lower |
| Sequence flag | `enable_opfl_refine` switchable, as R1 (`--opfl`). C1b is `--opfl` plus `X_C1B=1`; with neither, today's bytes |
| NEW_NEWMV's use_optflow | Cell A: R1's chooser as built. Cell B: the choice made by coding both forms (section 4) |
| `--preset fast` | Off in fast, by construction, until fast's 1080p line is met (section 7) |

## 1. Ground

- avmenc codes NEAR_NEARMV (+OPTFLOW) with no residual on 10.0% (anime) and 23.7% (live) of the inter
  area, and with a residual on 2.3 / 2.8%. CelV2 writes no NEAR_NEARMV at all; its compound blocks are
  NEW_NEWMV or JOINT_NEWMV (2.35 / 14.91%), and 68.2 / 45.7% of its inter area is skip mode with no
  residual.
- The observer scored the offer on the default's streams (8 sources, q130, 33 frames, bytes unchanged):

  | | yo | cr | pa | live | anime |
  |---|---|---|---|---|---|
  | area where the offer wins, % of inter area | 3.15 | 7.68 | 4.69 | 5.17 | 1.52 |

  Of live's 5.17: 3.87 from no-residual skip, 1.31 from singles with no residual. Singles with a
  residual win 0.5% or less. The summed J gain is about 0.2% of the inter J.
- The refinement is what wins: with OPFL off (`X_C1B_PLAIN=1`) yo's winning area falls from 4.08% to
  0.52%. Without `--opfl` there is no unit.
- 85-100% of the winning area has real candidates (not global, not zero) in both lists.
- **J does not predict BD (C-0014).** 0.2% of J is a small number. The observer could stop the unit and
  did not; it has not shown a gain. The cells decide.

### 1.1 Corrections to spec C

- "Skip mode (no residual)" is wrong. In AV2 a skip-mode block can carry a residual (the decoder reads
  skip_txfm for it), and CelV2 codes it so on 8.6 / 9.9% of the inter area.
- C1a (NEAR_NEARMV with a residual) is not a unit: every CelV2 compound block already qualifies, so it
  adds no area and only re-prices blocks R1 reaches. It is not built here either (section 3, last
  line).

## 2. The offer

For a block the coder has decided (mode, references, MVs, skip_txfm):

1. **Eligibility.** The decision is skip mode with skip_txfm set, or a single-reference inter mode with
   skip_txfm set; the block's size and the frame allow a compound mode and the refinement by the
   decoder's own rules (taken from av2/common, never restated in our code); at least one candidate
   pair exists.
2. **Candidates.** As the observer: for each DRL index, the NEAR_NEARMV pair for (a) the skip mode's
   reference pair and (b) each reference pair that contains the decision's reference. No motion
   search, no NEW component.
3. **Prediction.** AVM's own predictor with the refinement on (the path R1 uses), so the coder's
   reconstruction is the decoder's by construction.
4. **Cost.** Distortion of the refined prediction against the source on Y, U and V (the block's usual
   weights), plus the real bits of everything that differs from the decided block: skip-mode flag,
   inter mode, reference pair, DRL index, use_optflow, skip_txfm, and any flag the mode makes present
   that the decided block did not have. Bits from the live CDFs at that point of the stream, as the
   coder prices its other choices.
5. **Choice.** The lowest J among the candidates; it replaces the decided block only if lower than the
   decided block's J. Ties keep the decided block.
6. **After the choice.** The block's stored MVs, references and mode are the offer's, written where the
   decoder stores them (the refined sub-block MVs where the decoder keeps refined ones: the call the
   OPFL spec placed at decodeframe.c:776's counterpart, the winner's prediction last before
   copy_frame_mvs). Every later block's MV stack, contexts and TMVP then see what the decoder sees.

The offer is made after the block's own decision and before its symbols are written, so nothing
upstream of the coder changes: the RD pass, the GPU's lists and the alt trees are as today. They
decide as if the block were what they chose; that is an approximation in the pass and is exact in the
stream.

## 3. What is not in it

- No offer for blocks with a residual (singles with a residual win 0.5% or less; compound blocks are
  R1's).
- No NEAR_NEARMV without the refinement as a separate offer (0.52% on yo).
- No change to the RD pass's mode set, no GPU kernel, no new alt tree.
- No residual on the offered mode. If a later unit offers NEAR_NEARMV with a residual, C1a's pricing
  comes with it; not here.

## 4. Cell B: use_optflow on NEW_NEWMV chosen by coding both forms

R1 chooses the form by luma RD plus symbol bits and lost on anime (+0.185, ab Y +0.404). A tool that
can be declined per block should not lose 0.4 on a source, so the chooser is the suspect.

- Cell B: for a compound block where the refinement is allowed, the coder codes the block in both
  forms (prediction, residual, coefficients, all planes) and keeps the lower J. The area is 2.35 /
  14.91% of the inter area; the cost is one more coding of those blocks.
- Cell A keeps R1's chooser. The pair A against B says whether the chooser was the fault.
- Per-form block counts by source go into the table for both cells (the log R1 did not take).

## 5. Exactness and decoders (L2)

- **Before any BD:** a smoke of 33 frames, yo and cr, q130, with the mode forced wherever eligible
  (`X_C1B=force`, test only): avmdec and dav2d against `--recon`. NEAR_NEARMV_OPTFLOW has never been in
  a CelV2 stream; R0b showed both decoders agree on avmenc's streams that contain it, which is not the
  same as agreeing on ours. A dav2d mismatch is C-0004: the unit stops and comes back.
- G1: `--opfl` without `X_C1B` = R1's bytes; neither = the default's bytes (8 of 8).
- G2: both decoders on 8 x 4 at 33 frames per cell, again at 120 for the cell carried.
- G3: determinism and the thread sweep; `--workers 1` = 2; PAR on = off.
- A test in test_cli: a small clip where the offer is taken at least once (asserted from a count the
  coder prints under its log switch), both bit depths, both decoders = `--recon`.

## 6. Cells and bar

33 frames, 8 sources, q100/130/160/190, anime under `--tune animation`, live untuned, against the
default and against R1 (`--opfl` alone).

| cell | what |
|---|---|
| A | `--opfl` + `X_C1B=1`, R1's chooser |
| B | A + both-forms coding for NEW_NEWMV's use_optflow |

One batch. The better passing cell goes to 120 frames. No third cell.

Bar: the common gate against the default (mean YUV, mean SSIMULACRA2, the per-source limits), Y read
beside YUV, anime and live means reported apart. **The unit is judged on the eight sources.** A
reading by class is reported; a class switch is not offered by this unit (an untuned anime source
would not be protected by a tune switch, as ruled for OPFL in 8bbba2a).

Table per cell and source: YUV / Y / U / V / SS2 against the default and against R1; area taken by the
offer (from skip, from singles); NEW_NEWMV blocks with use_optflow on / off; bytes of the mode's
signalling; CPU and wall at q130.

Outcomes:

- A cell passes the gate: 120 frames, then adoption into the default with `--opfl` (R1 comes with it),
  CPU into the debt ledger.
- Neither passes but one is better than -0.2% on the eight sources with no source over the limit: kept
  behind its switch, off; re-read when masked compound / CWP is measured (same modes).
- Otherwise: OPFL, refinemv and C1b are closed together in tried-not-kept, with the count, the
  observer's table and these cells.

## 7. Cost, and why it stays out of fast

- The observer cost 1.2-5.4% of the encode, +1.9% process CPU over the eight sources, with the scoring
  where the unit will put it. The unit adds the bookkeeping of a taken offer; cell B adds a second
  coding on 2-15% of the inter area. Estimate A +2 to 3%, B +4 to 8% CPU; measured with the cells.
- **The work is in the coder's rows, which are fast's critical path** (par1; fast is at 1.08-1.23 of
  v0.3.0 on 1080p and the release waits for 1.0). So `--preset fast` sets the unit off whatever the
  default does, and the preset's test asserts it. Revisited only after fast's line is met, as a pair
  under the preset's own bars.
- The declaration card states this placement (the top-K lesson): CPU, coder rows, once per decided
  block, no GPU work added or removed.

## 8. Declaration card

```
Unit ID: c1b (t<N>/c1b)
Tool: inter (compound mode, decoder-side refinement)
Lane: L2
Base: t78/opfl + t80/c1b-obs, rebased on feat/intra-rd after R8's merges
Switch: --opfl + X_C1B=1 (cell A), X_C1B=2 (cell B), X_C1B=force (test only); unset = today's bytes
Where the work runs: CPU, coder rows, beside choose_skip_mode(); nothing on the GPU, nothing in the RD pass
Cells: 33f A, B in one batch -> 120f best
Planes: all three in the offer's distortion
Constraints read: C-0004 (dav2d), C-0008 (no class switch from this unit), C-0014 (J is not BD),
  C-0016 (thread sweep), C-0018 (no distance-0 with future refs: not touched, stated)
```

## 9. Risks

1. **The gain is small.** 0.2% of J, and R1 on its own was -0.06. The likeliest outcome is a result
   under the gate's size; the second outcome line of section 6 exists for that.
2. **Signalling cost on blocks that do not use it**: with the refinement switchable, NEW_NEWMV blocks
   carry use_optflow. R1 already pays this; the table shows it as bytes.
3. **dav2d on our streams** (section 5).
4. **The pass decides blind to the mode.** Neighbours' predictions in the pass assume the block it
   chose; the coder's stream is exact, the pass's estimates are slightly off. If cell A's taken area is
   far under the observer's 5.17% on live, this is the first place to look.
5. **The pair set is the observer's agent's choice**, not derived. It is kept so that the cells measure
   what the observer measured; widening it is not a cell of this unit.
6. **CPU on the coder's rows** (section 7).

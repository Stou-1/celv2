# Spec W: warp as avmenc uses it (WARPMV, WARP_CAUSAL, WARP_EXTEND) (2026-11-19)

Status: design, by the planning session. Candidate 1 of docs/reports/2026-11-19-try-all-candidates-plan.md.
Read from src/bitstream/block_writer.cpp at 8cb3948 and from AVM v1.0.0 (<home>\avm,
av2/decoder/decodemv.c). Nothing built; sizes are evidence from avmenc, not promises.

## Why this is first

avmenc with CelV2's tool set, warp on against off (2026-11-05, docs/reports/2026-11-05-warp.md):

| | Dragon Maid | Angel Beats | AIR | crowd_run | Flash | 吉村 |
|---|---|---|---|---|---|---|
| Everything | -3.01% | -2.98% | -4.28% | -1.87% | -9.62% | -3.08% |
| No WARPMV at all | | | -3.42% | | -7.11% | -2.30% |
| Identity models only | | | -0.25% | | -0.33% | -0.45% |

CelV2's `--warp 1` gives -0.12 / -0.15 / +0.03%. The difference is in what is coded, not in the idea:

| | avmenc | CelV2 `--warp 1` |
|---|---|---|
| Where a model comes from | **WARP_CAUSAL**: fitted by the decoder from the neighbours' MVs, one flag, no parameters. WARP_EXTEND: a neighbour's model continued. WARP_DELTA: a base plus coded steps | WARP_DELTA only: every model is paid for in steps, fitted from the engine's 8x8 MVs |
| How a model is reused | **WARPMV**: a model from the warp candidate list, no MV coded | never coded (`is_warpmv_or_warp_newmv` is always written 0) |
| On which modes | NEARMV and NEWMV can carry WARP_CAUSAL; WARP_NEWMV carries extend, causal or delta | WARP_NEWMV with WARP_DELTA alone |

"Identity models only: -0.3%" says the worth is in real models; "no WARPMV: a quarter less" says reuse is a
quarter of it. CelV2 has neither the cheap source nor the reuse.

## The syntax, as AVM reads it

`read_inter_mode()` (decodemv.c:407): where `is_warpmv_mode_allowed()`, one symbol
(`inter_warp_mode_cdf[ctx]`) says warp mode or not; then, where `is_warp_newmv_allowed()`, a second
(`is_warpmv_or_warp_newmv_cdf`) picks WARPMV or WARP_NEWMV; where it is not allowed the mode is WARPMV with
no second symbol.

`read_motion_mode()` (decodemv.c:614):

| Mode | Motion mode | Symbols |
|---|---|---|
| WARPMV | WARP_DELTA, always | none here |
| WARP_NEWMV | WARP_EXTEND if neither causal nor delta is allowed; else `warp_extend_cdf[ctx]` where extend is allowed; then WARP_CAUSAL if delta is not allowed; else `warp_causal_cdf[ctx]` where causal is allowed; else WARP_DELTA | up to two flags |
| Any other single mode | inter-intra's symbols first; then, where WARP_CAUSAL is allowed, `warp_causal_cdf[ctx]` | one flag |

Then: `read_warp_ref_idx()` (the index into the warp candidate list, unary, where the list has more than one
entry); for WARPMV `warpmv_with_mvd_flag` where `allow_warpmv_with_mvd_coding()`, and its MV is
`get_mv_from_wrl()` of the chosen model (decodemv.c:2821), with an MV difference only under that flag;
`read_warp_delta()` for WARP_DELTA (precision, two steps, or four with the six-parameter flag, which is
derived by `get_default_six_param_flag()` and not coded); `warp_inter_intra` where allowed. For WARP_CAUSAL
the decoder runs `av2_findSamples()` and `av2_find_projection()` (decodemv.c:2985); for WARP_EXTEND
`get_extend_base_pos()` and `av2_extend_warp_model()` (decodemv.c:3010), which also has a NEARMV case
(decodemv.c:3022) whose flag is not in the part read here: **to be read by the implementer before W3**.

All of these functions are in the linked AVM library, and the writer already calls `av2_findSamples()`
(block_writer.cpp:2306) and `motion_mode_allowed()`.

## Stages

Each stage is one commit behind `--warp N`; `--warp 0` and `--warp 1` keep their bytes. Each is gated
against the default (33 frames, then 120), and against the stage before.

| Stage | `--warp` | What is added | Decision | Files |
|---|---|---|---|---|
| W1 | 2 | **WARP_CAUSAL** on NEARMV and NEWMV, and on WARP_NEWMV. Sequence: the WARP_CAUSAL bit in `seq_enabled_motion_modes`; the frame's flags as for `--warp 1` | in the coder, after the block's translation is chosen and beside the BAWP trial: where `allowed & WARP_CAUSAL` and `num_proj_ref > 0`, the model from `av2_find_projection()`; kept if its RD cost with the flag's bits is less. One extra trial a block. A model with `invalid` set is not tried | block_writer.cpp, seq_header.cpp, codec_state.cpp |
| W2 | 3 | **WARPMV**: the second symbol written for real; `warp_ref_idx`; no MV; `warpmv_with_mvd_flag` written 0 | in the coder, against the block's best so far: one trial for each entry of the warp candidate list (at most MAX_WARP_REF_CANDIDATES), bits = the two mode symbols against the chosen mode's, plus the index. Steps on index 0 are not searched at this stage (written as none where `allow_warp_parameter_signaling()` asks for them: precision 0, steps 0) | block_writer.cpp |
| W3 | 4 | **WARP_EXTEND** on WARP_NEWMV (and on NEARMV once its condition is read) | one more trial where allowed | block_writer.cpp, seq_header.cpp |
| W4 | 5 | The rest, each a cell of its own: `warpmv_with_mvd_flag` (an MV difference on WARPMV); the six-parameter flag (`enable_six_param_warp_delta`: no symbol, it changes what the steps mean); `warp_inter_intra` | as for the mode it extends | block_writer.cpp, seq_header.cpp |
| W5 | | **The partition**: warp pays on large blocks, and the pass splits where translation fails. A kind of alternative tree for the kept list's mechanism: the first tree with each quartered 32x32 (or 64x64) of inter blocks merged one level, offered to the coder, which codes it with W1 to W3 available and keeps the least J | only if W1 to W3 pass and the taken blocks are small (see the checks) | rd_pass.cpp (the offer), the coder as it is |

Not in this spec: warp on compound blocks (tried: anime -0.03%, live action +0.39%; the writer throws on
it), which is a candidate of its own after W3 with that table beside it.

## What must hold

- **The writer's state is the decoder's.** Every model is produced by the same AVM function the decoder
  calls, from the same inputs, in the same order: `av2_find_projection()` after `av2_findSamples()`,
  `get_mv_from_wrl()`, `av2_extend_warp_model()`, then `av2_reduce_warp_model()`, `av2_get_shear_params()`,
  `av2_set_warp_translation()` and `assign_warpmv()` as `read_warp_delta()` does. The stream against
  `--recon` through avmdec is the test, for each stage, on a clip that takes each mode at least once (the
  test prints how many blocks took it and fails on 0).
- **A warped block changes later blocks**: its model enters the warp candidate list and the bank, and its
  sub-block MVs (`assign_warpmv`) enter the MV candidates. The trial's cost does not see that; `kWarpBias`
  (8 bits today, chosen for WARP_DELTA on `feat/warp`) stands for it. It is swept again at W1 and at W2
  (0 / 4 / 8), since a causal flag and a WARPMV are far cheaper than steps.
- **Chroma**: the coder's trial cost is luma; a warp moves chroma too. With `--rd-chroma 1` the pass has
  chroma, the coder's trial does not. If W1 passes on Y and loses on U and V at the same time, the trial
  takes chroma in before anything else is concluded.
- **The throws in the writer** that guard unsupported cases (block_writer.cpp:2313, 2366, 2451) are
  narrowed one case at a time with each stage, never removed wholesale.
- **Decoders**: avmdec and upstream dav2d's main, unpatched, on 8 x 4. Warp is where two decoders are most
  likely to differ in rounding; a mismatch in dav2d makes the stage an option, off, and is reported with
  the first frame and block.

## Step 0 and the checks beside each gate

- From the plan's 0-B: avmenc with CelV2's tools plus warp-causal alone, plus warp-extend, plus six-param;
  from 0-C: the share of the inter area in avmenc's streams by motion mode (WARPMV, causal, extend, delta)
  and by block size. These order W1 to W3 if they disagree with the order here, and give each stage the
  number to be compared with.
- With each gate: the share of area that took the new mode by source and block size, beside avmenc's from
  0-C. A stage that passes its line with a tenth of avmenc's use says the decision or the partition is
  short (W5), not that the tool is small.
- The line for the family, beside the plan's common gate: W1 to W3 together reach a third of avmenc's
  number on Dragon Maid, Angel Beats and AIR (about -1%), or the report says which of the three reasons
  above holds it back.

## Cost

Each stage adds coder trials: one (W1), up to the list's length (W2), one (W3) for an inter block. Warped
prediction is slower than translation. Measured as CPU a frame at each gate and entered in "Speed debt";
not judged.

## Risks

- avmenc's number is with avmenc's search (its partition, its MVs fitted for warp). CelV2's partition comes
  from a pass that knows only translation; W5 exists for that and may turn out to be most of the work.
- The engine's MVs are 8x8 SAD minima; `av2_findSamples()` uses the coded neighbours' MVs, which RD has
  smoothed toward cheap candidates. Causal models may be poor where the neighbours took NEARMV for its
  price. Seen in the checks as a low take rate with a high one in avmenc.
- `--warp 1`'s fitted WARP_DELTA stays available under WARP_NEWMV; whether it still pays beside causal
  models is read from W1's table, and its search is dropped if it is never taken.

## After 0-C: the stages turned round (2026-11-19)

avmenc's streams (0-C of the plan), % of the inter area: **WARPMV** Dragon Maid 38.6, yo 15.4, chika 10.8,
others 1.2 to 3.2; WARP_NEWMV 1.1 to 3.2; WARP_CAUSAL 0.4 to 2.7; WARP_EXTEND 0.2 to 1.1.

**What I wrote about the source of models was wrong.** WARP_CAUSAL is not where avmenc's models come from:
it covers under 3%. WARPMV carries WARP_DELTA, so a WARPMV block takes a base from the warp candidate list
and, on the entry that allows it (`allow_warp_parameter_signaling()`), **codes steps on it with no MV
difference at all**. That is both the source and the reuse. CelV2's WARP_NEWMV with steps is the same model
plus an MV difference and a mode that costs more.

The stages, in the new order; the rest of the spec stands:

| Stage | `--warp` | What |
|---|---|---|
| W1 | 2 | **WARPMV**: the second mode symbol written for real, `warp_ref_idx`, no MV, `warpmv_with_mvd_flag` 0. Trials: each entry of the list as it is; and on the entry that codes steps, the fit from the engine's MVs that `choose_warp()` already makes for WARP_NEWMV (its rotation and zoom as steps, one step either way), with the MV taken from the model by `get_mv_from_wrl()` instead of searched |
| W2 | 3 | WARP_CAUSAL on NEARMV, NEWMV and WARP_NEWMV |
| W3 | 4 | WARP_EXTEND |
| W4, W5 | | as before |

- The check beside W1's gate is Dragon Maid's share of WARPMV by block size against avmenc's 38.6%. Its 33
  frames are a title card that pans and zooms, and its SSIMULACRA2 there swings by 2 points under any
  change, so the family is judged at 120 frames on it.
- avmenc sends no global models by default, so its list's entries are neighbours' models and the bank.
  CelV2 sends global models in 22.8% of frames; whether they enter the list and help or mislead WARPMV is
  read at W1 with the plan's cell "global models not sent".

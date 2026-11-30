# Spec R: OPFL and refinemv, the decoder-side inter refinements (2026-11-27)

Status: design only; nothing built, nothing encoded. Ordered by 67c4f80 ("Next units" 4). Read from AVM v1.0.0
(<home>\avm 966a7d7cd: av2/common/reconinter.c/.h, av2_common_int.h, mvref_common.c, av2_loopfilter.c;
av2/decoder/decodemv.c, decodeframe.c), dav2d-upstream 6eaca3c3 (src/decode.c, recon_tmpl.c, mc.h, obu.c) and
CelV2 at e4ce9fa. It details stages C2 (OPFL) and C3 (refinemv) of spec C
(docs/superpowers/specs/2026-11-19-compound-modes-design.md), whose "What must hold" applies here unchanged.

## 1. Today

- Sequence: `enable_opfl_refine = AVM_OPFL_REFINE_NONE`, `enable_refinemv = 0` (src/bitstream/seq_header.cpp:97,
  206-207). The frame copies the sequence's type, no frame bits (src/state/codec_state.cpp:581). TIP is off
  (codec_state.cpp:526), so `enable_tip_refinemv` has no bit.
- The writer throws on `REFINE_SWITCHABLE` (block_writer.cpp:1995) and on a switchable refinemv flag (:2475); the
  coder throws on `refinemv_flag` (src/core/encoder.cpp:415).
- Compound blocks the coder can code: skip mode (NEAR_NEARMV), NEW_NEWMV, JOINT_NEWMV. Spec C's C1 (NEAR_NEARMV
  with a residual, NEAR_NEWMV, NEW_NEARMV) is not built. Pairs may be one-sided (`compound_pair_ok()`,
  src/gpu/inter_common.h:210).
- Already in place: per-row-worker OPFL buffers (codec_state.cpp:223-248, 280-284), and `copy_frame_mvs()` takes
  `av2_copy_frame_refined_mvs()` where `enable_refined_mvs_in_tmvp()` (encoder.cpp:2554-2562).

## 2. What the decoder does

Both run inside `av2_build_inter_predictors()` (reconinter.c `build_inter_predictors_8x8_and_bigger_refinemv()`,
:2982), luma first; chroma reuses luma's refined MVs. Neither applies to skip mode.

**OPFL** (optical flow, per 4x4 or 8x8 sub-block). Allowed (`opfl_allowed_cur_refs_bsize()`, av2_common_int.h:5601):
compound, min side >= 8, references on both sides of the current frame (any distances), neither scaled nor
restricted, not an S-frame. The decoder builds both predictions, takes gradients, solves a regularised least
squares per sub-block (`av2_opfl_mv_refinement_nxn`), clamps the deltas to +-1 pel in 1/16 units, and predicts
again per sub-block with the refined MVs (`av2_opfl_rebuild_inter_predictor`). Frame type
(`read_frame_opfl_refine_type()`, decodeframe.c:7288): with the sequence at 1 (SWITCHABLE) or 2 (ALL) the frame has
no bits; at 3 (AUTO) one or two bits a frame.
- SWITCHABLE: after the compound mode, `use_optflow_cdf[get_optflow_context()]` (decodemv.c:768-784) where allowed
  and not 4xN/Nx4; 1 turns the mode into its `_OPTFLOW` form (NEAR_NEARMV_OPTFLOW .. JOINT_NEWMV_OPTFLOW).
- ALL: every compound mode except GLOBAL_GLOBALMV with equal CWP, translation and average weights, no symbol. This
  is what the 2026-10-27 try did (all compound blocks; worse). Not a stage here.

**Refinemv** (DMVR, per 16x16 sub-block, `apply_mv_refinement()`, reconinter.c:2760-2898). Allowed
(`is_refinemv_allowed()`, reconinter.h:738): compound, translation, min side >= 8 and one side >= 16, mode >=
NEAR_NEARMV and not GLOBAL_GLOBALMV, references on both sides **at equal distance**, unscaled. Under SWITCHABLE OPFL,
NEW_NEWMV, JOINT_NEWMV, NEAR_NEWMV and NEW_NEARMV are excluded (`is_refinemv_allowed_mode_precision()`). The decoder
predicts (w+4) x (h+4) from both, searches 25 integer mirrored offsets (+-2 pel) by SAD, keeps the least, and
predicts at the refined pair (then OPFL on top, where the mode is an OPFL one).
- Flag (`read_refinemv_flag()`, decodemv.c:2579): 1 with no symbol for NEAR_NEARMV, NEAR_NEARMV_OPTFLOW and
  JOINT_NEWMV_OPTFLOW (`default_refinemv_modes()`); a symbol `refinemv_flag_cdf[1 + mode - NEAR_NEARMV]` for the
  other allowed modes. A coded 1 skips the compound type (:2907).

What this means for CelV2 without C1:

| sequence | NEW_NEWMV | JOINT_NEWMV |
|---|---|---|
| OPFL 1, refinemv 0 | `use_optflow` coded; plain or `_OPTFLOW` | same |
| OPFL 0, refinemv 1 | refinemv flag coded | refinemv flag coded |
| OPFL 1, refinemv 1 | plain (no refinemv), `_OPTFLOW` (+ refinemv flag coded) | plain, `_OPTFLOW` (refinemv **implied 1**) |

**State the decoder keeps.** Refined MVs reach the temporal MV field only (`copy_frame_mvs_inter_block()`,
decodeframe.c:908; `av2_copy_frame_refined_mvs()`, mvref_common.c:368, reading `opfl_vxy_bufs` and
`refinemv_subinfo`); spatial candidates read the unrefined `mbmi->mv` (no other reader of `refinemv_subinfo`). This
matters with `enable_ref_frame_mvs` (CelV2's anime set); live has it off. Deblocking reads OPFL/refinemv sub-PU
edges only with `allow_lf_sub_pu` (av2_loopfilter.c:435), which CelV2 sets 0. With TIP on, either sequence flag
also brings the `enable_tip_refinemv` bit and refines TIP blocks: spec T must count that.

## 3. dav2d-upstream

Both are implemented: parsing mirrors AVM's rules (src/decode.c:2655-2672 `use_optflow` with SWITCHABLE/ALL,
:2888-2930 refine_mv implied 2 or coded), prediction in src/recon_tmpl.c (`opfl_pred()` :2360, `mc_opfl()`,
`sad_refine_mv`, `opfl_refine_mv` with x86/arm asm in mc.h). Nothing shows it decodes them bit-exactly on any
stream yet. Per **C-0004**, a tool that dav2d misdecodes in R0b or at any stage's G2 stays an option, default off.

## 4. What CelV2 must reproduce, and where it may approximate

**The coder's reconstruction (CPU): exact, and nearly free.** `code_inter_block()` already calls AVM's
`av2_build_inter_predictors()` with the decoder's callback, so OPFL and refinemv are AVM's own code once `mbmi`
is as the decoder has it. Needed: lift encoder.cpp:415 for refinemv only; before the plane loop, the decoder's
`fill_subblock_refine_mv()` under its exact condition (decodeframe.c:776-785); luma before chroma (already). The
SIMD paths are AVM's linked rtcd kernels, not CelV2's (no checkasm entry).

**The decoder's state after the block: exact.** The last `av2_build_inter_predictors()` before `copy_frame_mvs()`
must be the final choice's, since `opfl_vxy_bufs` and `refinemv_subinfo` hold the last call's values. Trials are
coded, restored, and the winner coded again (the `trial_64` / skip-txfm pattern, encoder.cpp:2610-2650).

**The writer: exact.** Symbol for symbol in the decoder's order: `use_optflow` right after the compound mode;
the refinemv flag after inter-intra, set from `get_default_refinemv_flag()` / `switchable_refinemv_flag()`, never
recomputed by hand; the compound type only under :2907's condition. AVM's predicates are called, not copied.
The throws at 1995 and 2475 narrow to what is still unsupported.

**The RD pass and the GPU decision engine: may approximate.** Neither makes a reconstruction: the pass
(src/core/rd_pass.cpp) and the GPU (src/vk, rd.slang / rd_pred.slang) score trials with their own quarter-pel
filter and a plain average (`block_compound_satd()`). Their output is a decision the coder codes exactly, so they
may ignore OPFL and refinemv (R1-R2 do). What they must not do:
- hand the coder a pair, size or mode the writer cannot code;
- differ from each other: any OPFL-aware score later goes into `inter_common.h` (CELV2_HD) and `common.slang` in
  the same integer order, with a test_vk_kernels case; `share 0/8` stays one md5 (G3, C-0016);
- decide eligibility with their own rule where it sets state: AVM's predicates only.
A bias for two-sided compound pairs in the pass (like kJointBias) is allowed and swept, as spec C's C1c.

## 5. Signalling and the coder's decision

Sequence: `enable_opfl_refine = 1` (SWITCHABLE), `enable_refinemv` 0/1; no frame bits, no AUTO. Off is the true
off: the flags stay 0 at the switch's 0 (a 1 adds a `use_optflow` symbol to every eligible block even when unused).

Per block, in the coder, on a block the pass decided as compound (NEW_NEWMV or JOINT_NEWMV) where the refinement
is allowed: code each allowed form in counting mode, J = SSE (all planes) + lambda x bits (the form's symbols, the
same MV differences), keep the least, restore, code the winner. Forms by the table in section 2: at most 3 a
block (plain, `_OPTFLOW`, `_OPTFLOW` + refinemv for NEW_NEWMV). Where refinemv is implied, the form is predicted
with it; there is no trial of it off. No MV search with refinement in the loop (avmenc's); a later item.

The trial is built on the skip-txfm second pass (67c4f80 "Next units" 1): its reuse of the first pass's
prediction is where an extra form costs least, and both orders (refinement form first, then skip-txfm on the
winner) are fixed in one place.

## 6. Stages

| Stage | What | Bytes at default |
|---|---|---|
| R0 | the gain estimate (section 9); no code | - |
| R0b | the existing 0-B avmenc streams with OPFL and refinemv through avmdec and upstream dav2d, md5 of the output (section 9); decides C-0004 before a build | - |
| R1 | `--opfl 0/1`: SWITCHABLE in the sequence, the `use_optflow` symbol, the trial on NEW_NEWMV / JOINT_NEWMV | equal |
| R2 | `--refinemv 0/1`: the flag (implied or coded), `fill_subblock_refine_mv()`, encoder.cpp:415 lifted, the trial | equal |
| R3 | with spec C's C1: NEAR_NEARMV (refinemv implied) and its OPFL form, NEAR_NEWMV / NEW_NEARMV forms | C's |

R1 and R2 each gated against the default and against each other; "both" is the cell that would ship. Their reach
before C1 is the non-skip two-sided compound area (spec C: about 9% of the inter area is compound with its own mode);
avmenc's OPFL is mostly NEAR_NEARMV_OPTFLOW (0-C), so most of the gain is R3's.

## 7. Exactness tests

- test_cli `cli_opfl_refinemv`: `write_glyph_clip` with motion, `--bframes 3` (frame 2 between 0 and 4: two-sided,
  equal distance), anime and live tunes (TMVP on and off), each of `--opfl 1`, `--refinemv 1`, both: the stream
  decodes to `--recon` (`decodes_as()`); stderr prints the count of blocks taking each form and the test fails on
  0; `--workers 1` == `--workers 2`; `--opfl 0 --refinemv 0` == the default's bytes; upstream dav2d's output ==
  `--recon` where build_main/tools/dav2d.exe exists (as `cli_leaf_slot`, test_cli.cpp:1779).
- At each stage's gate: 8 sources x 4 q through avmdec and upstream dav2d, md5 equal to `--recon` (G2); C-0005's
  three runs at `--workers` 1/2/auto and `detsweep.py light` exit 0 (C-0016); share 0/8 one md5.
- Beside the gate: OPFL and refinemv area by source (celv2-bench\tools\mv) against 0-C's avmenc table; U and V
  beside Y.

## 8. Cost

- GPU: none in R1-R2 (the engine is unchanged).
- CPU, coder: one or two extra counted codings of each eligible compound block (prediction, transform,
  quantisation, symbols). Estimate +1 to 3% CPU a frame before C1 (the area is small); more with C1b, whose trials
  multiply compound blocks. The prediction itself: OPFL about 3 to 4 times an averaged compound prediction
  (gradients, per-sub-block solve, rebuild); refinemv one (w+4) x (h+4) prediction a reference and 25 SADs per
  16x16. Measured at the gate, a "Speed debt" row; a later pruning of the trial is a speed part under C-0009.
- Decoder (dav2d, the plugin's playback): more work on those blocks only.

## 9. The estimate before building (written, not run)

**Already in hand** (0-B, celv2-bench\loi0b\0b.csv; avmenc with CelV2's tool set plus the one tool, 33 frames;
BD computed for this spec from the csv, no encode): md OPFL YUV -0.10%, Y +0.03%, SS2 +0.20%; md refinemv YUV
-0.10%, Y +0.13%, SS2 -3.45% (noisy). md is the anime source with the least use (0-C: 0.6 / 0.5% of the area), so
anime is answered: about nothing. cr refinemv has q130 (-0.12% bytes, -0.005 dB YUV) and q160 (-1.58% bytes,
-0.019 dB), no BD yet. cr OPFL was dropped on 11-21 and its return ruled for after the speed run (plan,
"0-B's cr cells come back"); it has not run.

**To run, live (crowd_run, base and half of refinemv already there):** cr's ruled cells, then the "both" cell.
Git Bash; the binary and arguments are 0-B's (celv2-bench\tools\avm_loi.py, sha256 08e9e256...):

```
AVMENC='<project>/bin/avmenc.exe'
OFF='--enable-tip=0 --enable-opfl-refine=0 --enable-refinemv=0 --enable-tip-refinemv=0 --enable-inter-ist=0 --enable-intra-dip=0 --enable-ibp=0 --enable-palette=0 --enable-intrabc=0 --enable-sdp=0 --enable-extended-sdp=0 --enable-ext-partitions=0 --enable-uneven-4way-partitions=0 --enable-warped-motion=0 --enable-warp-causal=0 --enable-warp-delta=0 --enable-warp-extend=0 --enable-six-param-warp-delta=0 --enable-interintra-comp=0 --enable-smooth-interintra=0 --enable-interintra-wedge=0 --enable-masked-comp=0 --enable-interinter-wedge=0 --enable-diff-wtd-comp=0 --enable-onesided-comp=0 --enable-cwp=0 --enable-joint-mvd=0 --enable-fsc=0 --enable-inter-ddt=0 --enable-gdf=0 --enable-lf-sub-pu=0 --enable-mvd-sign-derive=0 --enable-drl-reorder=0 --enable-imp-msk-bld=0 --enable-parity-hiding=0 --enable-bru=0 --enable-mv-traj=0 --enable-lcr=0 --enable-high-motion=0 --enable-qm=0 --enable-chroma-deltaq=0 --sb-size=128'
LIVE='--enable-cfl-intra=0 --enable-mhccp=1 --enable-ref-frame-mvs=0'
ANIME='--enable-cfl-intra=1 --enable-mhccp=0 --enable-ref-frame-mvs=1'
COMMON='--ivf --good --cpu-used=0 --end-usage=q --threads=1 --limit=33 --max-reference-frames=7'
B=<home>/celv2-bench/loi0b
# 1. ruled: cr OPFL at 130 160 190, cr refinemv at 190 (4 encodes)
for q in 130 160 190; do "$AVMENC" $COMMON --qp=$q $OFF $LIVE --enable-opfl-refine=1 -q -o $B/opfl/cr_$q.ivf.part <home>/celv2-bench/gap33/g33_cr.y4m; done
"$AVMENC" $COMMON --qp=190 $OFF $LIVE --enable-refinemv=1 -q -o $B/refinemv/cr_190.ivf.part <home>/celv2-bench/gap33/g33_cr.y4m
# 2. both, what CelV2 would ship: cr at 130 160 190, md at 100 130 160 190 (7 encodes)
for q in 130 160 190; do "$AVMENC" $COMMON --qp=$q $OFF $LIVE --enable-opfl-refine=1 --enable-refinemv=1 -q -o $B/opflrmv/cr_$q.ivf.part <home>/celv2-bench/gap33/g33_cr.y4m; done
for q in 100 130 160 190; do "$AVMENC" $COMMON --qp=$q $OFF $ANIME --enable-opfl-refine=1 --enable-refinemv=1 -q -o $B/opflrmv/md_$q.ivf.part <home>/celv2-bench/gap33/g33_md.y4m; done
```

Each `.part` renamed to `.ivf` on success; run0b.py scores a present `.ivf` without encoding. Step 1 is the same
as the driver: `AFFINITY=FFFFFFFFFFFC JOBS=4 EXCLUDE="opfl:cr:100,refinemv:cr:100" python -I run0b.py run cr
opfl,refinemv` (encodes only the four missing rows); step 2 needs one line in its CELLS,
`'opflrmv': ['--enable-opfl-refine=1', '--enable-refinemv=1']`. cr's BD is over q130-190 (three points, as the
11-21 cut allowed), against base's same three q. The driver's default affinity (FFFFFFFFFFFE) breaks the speed-run
fence; the 18:00-24:00 window needs CPUs 24-47 (FFFFFF000000) or `limit-cpus.ps1 -Mask` at 18:00.

**Expected cost** (from 0b.csv's own times): a cr encode 22 to 28 h single-threaded (refinemv q160 78,886 s,
q130 102,269 s; q190 about 14 h guessed); an md encode 0.8 to 3.5 h. Step 1: about 80 CPU hours, about 28 h wall
at 4 at once. Step 2: about 65 + 8 CPU hours, about 28 h wall. Memory as 0-B's rules (fewer jobs under 20 GB free).

**R0b, the decoders on what exists** (10 streams, minutes):

```
for f in $B/opfl/md_*.ivf $B/refinemv/*.ivf; do
  <home>/avm/_build/Release/avmdec.exe --rawvideo -o /tmp/a.yuv "$f"
  <home>/dav2d-upstream/build_main/tools/dav2d.exe -q -i "$f" -o /tmp/d.yuv --muxer yuv
  cmp -s /tmp/a.yuv /tmp/d.yuv && echo "same $f" || echo "DIFFER $f"
done
```
(The scratchpad instead of /tmp when the main session runs it.)

**Reading** (proposed): the "both" cell on cr is the figure. At or under -0.5% YUV with SS2 <= 0, R moves ahead in
a69f7d2's order and C1 is built with it; between -0.5 and -0.2%, its place stays; above -0.2%, R is parked with C1
as its condition. These are avmenc's search with its full compound mode set (C1's modes included): an upper bound
for R1-R2, near one for R3.

## 10. Constraints that apply

- C-0004: dav2d's support is in code but unproven; R0b and each G2 decide; a misdecode keeps the tool optional, off.
- C-0005, C-0016: determinism by `--workers` and detsweep; OPFL buffers are per row worker already, keep it so.
- C-0007: no frame-level choice (no AUTO); if AUTO is added later, the frame's type reads finished data only.
- C-0008: if only live gains, re-gated under `--tune animation` before closing for anime; a default by tune is
  possible (D's weights).
- C-0009: not for R1-R2 (capacity items: G4/G5); for a later pruning of the trial.
- C-0011, C-0012: unchanged; refinemv needs equal distances, which the pyramid's middle frames give, without
  moving any reference.
- C-0014: the per-block J here is the real coder's, not a fitted gate; the BD cell decides.
- C-0017: only if the pass gets an OPFL score with a SIMD kernel.
- C-0001: unchanged; frame filters re-decide on the new reconstruction by themselves.

## 11. Risks

- Without C1 the reach is small: R1-R2 may pass the exactness tests and gain about nothing (md's 0-B says so for
  anime). That is why R0's live figure and the C1 question come first.
- The pass does not know about the refinement, so it under-chooses compound; the bias of section 4 may be where
  the gain is, as C1c is for C1.
- Implied refinemv on JOINT_NEWMV_OPTFLOW: turning refinemv on changes every such block; trials must predict it.
- dav2d may misdecode (C-0004, C-0012 history).

## Questions for the user

1. C1 first: avmenc's OPFL is mostly NEAR_NEARMV_OPTFLOW, which CelV2 cannot code before spec C's C1. Build C1
   before or with R, or R1-R2 on today's NEW_NEWMV / JOINT_NEWMV first?
2. The estimate: only the ruled four cr encodes (about 80 CPU hours, about 28 h wall), or also the "both" cells
   (7 more, about 73 CPU hours)? And in which slot.
3. The reading thresholds of section 9 (-0.5% / -0.2% on cr's "both"): accepted, or other numbers?

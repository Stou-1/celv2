# Candidate 32: GDF, the guided detail filter (design, 2026-11-25)

Status: design, by the plan session. Nothing here is built or measured by it. Sources read: AVM 966a7d7cd
(av2/encoder/encoder.c:2702 to 3011 and 3038 to 3219; av2/common/gdf.c:23 to 90, 457 to 545), CelV2's
filter stage (src/state/codec_state.cpp:680 to 720 and 2643 to 2696), and the main session's inventory
(celv2-bench\nnw\inventory.md, section 3, A1) for the syntax and for dav2d. The inventory's syntax lines
were not re-read here; stage G0 is what checks them.

## What it is

A luma-only in-loop filter, the last one: deblock, CDEF, CCSO, **copy of the guide frame**, LR, **GDF**.
Per unit it classifies the guide (the picture after CCSO, before LR) by its gradients, looks up trained
tables (fixed by the format; avm gdf_block.c = dav2d-upstream gdf_tables.c), and adds a correction to the
picture after LR. The tables are indexed by a QP class and by the distance to the frame's future
references; neither is sent: both are derived (`gdf_get_qp_idx_base`, `gdf_get_ref_dst_idx`).

What the encoder sends:

| Where | What |
|---|---|
| sequence header | `enable_gdf`, 1 bit (CelV2 writes it today, as 0; seq_header.cpp:245) |
| frame header, after the deblocking parameters, before CDEF's | frame enable, 1 bit; if on and more than one block: block-adaptive, 1 bit; `gdf_pic_qp_idx`, 2 bits; `gdf_pic_scale_idx`, 2 bits |
| tile data, at a superblock's origin, before the CDEF index | in the block-adaptive mode, one flag per GDF block: a symbol on one CDF, no context |

A GDF block is max(superblock, 128): **with CelV2's 128 superblock, one flag per superblock** (135 on a
1080p frame).

## Ground

- avmenc at cpu-used 0 turns it on in 494 of 876 inter frames and on 36% of the luma area of the bench:
  cr and pa 70 to 98%, air and ck 0 to 3% (celv2-bench\c32s0\p1_avm0.txt). On at every AVM speed.
- Old data, one anime clip at cpu-used 6: off costs avmenc 0.2% (10-25); another run within 0.4% either
  way (10-27). The leave-one-out at cpu-used 0 on md, am, cr, yo is running and is written in here when
  it arrives. It sizes the expectation; it decides nothing (the user's ruling of 11-24: tried).
- Both decoders decode it (dav2d-upstream: obu.c:646 and 1727, decode.c:1865, looprestoration_tmpl.c:832).
- The filter itself is in avm.lib (`init_gdf`, `alloc_gdf_buffers`, `gdf_copy_guided_frame`,
  `gdf_filter_frame`, `gdf_set_lap_and_cls_unit`, `gdf_inference_unit`), plain C with AVX2, and does not
  depend on the lib's TFLite flags.

## AVM's choice, as read

`gdf_optimizer` (encoder.c:2702), after LR has been applied:

1. For each GDF block, the squared error of the picture after LR against the source (`rec_pic_error`).
2. For each of **4 QP classes** (`qp_idx_base` + 0..3), one inference over the frame from the guide; for
   each of **4 scales** (the correction times 1..4, rounded and shifted), the squared error of the
   corrected picture per block (`flg_pic_error[scale][qp][block]`). Sixteen error maps from four
   inferences.
3. Off costs one bit. Mode 1 (the whole frame): 1 + 1 + 2 + 2 bits and the sum of the corrected errors.
   Mode 2 (block-adaptive): the same header, and per block the cheaper of flag 0 and flag 1 by
   error + lambda x the flag's cost from the CDF, the CDF adapted along the blocks in coding order.
4. The least cost over off, 16 x mode 1, 16 x mode 2. Then `gdf_filter_frame` with the choice.

Lambda is the frame's (`av2_compute_rd_mult_based_on_qindex`). No trial is filtered twice: the choice is
made on sums, the frame is filtered once.

## Stages

Behind `--gdf N` (0 = off, the default until adopted; unset = the default's bytes, with `enable_gdf` 0 in
the sequence header as today).

| Stage | What | Gate |
|---|---|---|
| G0 | **Syntax alone.** `--gdf 1` with a debug value that forces a choice (off; mode 1 with given qp and scale; mode 2 with a checkerboard of flags). The filter applied by `gdf_filter_frame`. No optimizer | both decoders = `--recon`, every forced choice, key and inter frames, 3 sources. No BD |
| G1 | **The optimizer**, AVM's steps 1 to 4 written for CelV2, with the lambda the other filters take (`sse_per_bit`, as cdef(), ccso() and restore() are handed it) | the common gate: 33 frames, then 120 |
| G2 | Cells on G1, only if G1 is within the gate's reach (below) | each by the gate against G1 |

### G0, what the implementer settles from the code

- **The place.** In the filter stage (codec_state.cpp:2643 to 2687): `gdf_copy_guided_frame` after
  `ccso()` and before `restore()`; the choice and `gdf_filter_frame` after `restore()`; `gdf_mode` no
  longer forced to 0 at :696. Before `ref_frame_map` is updated and before `copy_recon`, so that the
  reference and `--recon` carry it.
- **The saved boundary rows.** AVM saves tile-row boundary lines for GDF when LR is off
  (encoder.c:3088 and 3184), and uses LR's when LR is on. CelV2 skips LR's second save on its
  "optimized" path (codec_state.cpp:2682 to 2684: no CDEF and no CCSO in the frame). Whether GDF's
  reference lines (`gdf_setup_reference_lines`) are right on that path is read from the lib, and the
  forced-choice test includes a frame that takes it.
- **The derived indices.** `gdf_get_ref_dst_idx` reads `cm->ref_frames_info` (the future references 0 and
  1 and their distances). CelV2's `cm` must hold at filter time what a decoder derives; if it is filled
  elsewhere or later, the classes differ silently and only the decoders' check shows it. Named here so
  that a mismatch is looked for in the right place.
- **The flags in the tile data.** They are written at the superblock's origin before the CDEF index. The
  filters' choices are made after the tiles and the CDEF index reaches the stream by the path CelV2
  already has; the flag takes the same path. Its CDF is part of the frame's context: saved, loaded and
  averaged with the rest (a frame's final CDFs feed later frames).
- **Frames without it**: coded-lossless and the frame kinds AVM excludes are not produced by CelV2; a
  shown-existing frame writes nothing. `is_allow_gdf` is read once and its conditions listed in the PR.

### G1, the optimizer

- Written new against the read above; AVM's function takes `AV2_COMP` and is not called. About 300 lines.
- Error sums are exact integers per block, so the choice does not depend on thread count. The four
  inferences run in bands of rows on the filter workers; **the md5 with 1 thread and with all is equal**,
  and that is a test.
- Mode 2's flags are decided in coding order with the adapted CDF, as AVM does; the cost charged is the
  cost the writer will spend.
- The frame is filtered once, with the choice.
- Where it sits in time: the filter stage is on the serial chain of reference frames, which is what the
  wall time is made of (W2's finding). Its CPU and its wall are reported per stage of the filter chain
  (the `WallScope` the others have).

### G2, cells (ruled when G1's rows are in)

- **Lambda x 0.5 and x 2.** CDEF, CCSO and LR were each tuned on their own weight; nothing says the
  frame's lambda is GDF's.
- **Mode 1 only** (no block flags): the flags cost 135 symbols a frame and buy locality. If mode 2 is
  rarely taken, this is the simpler form.
- **LR chosen knowing GDF.** AVM picks LR first and GDF on its result. The other order of knowledge (LR's
  choice scored after GDF) belongs to candidate 31 (the filters chosen jointly) and is added to its list,
  not built here.
- A fixed qp class (no search over the four) is a speed cell: preset material, by the no-loss bar.

## Gate and reading

- The common gate as stated in bcb27af. Both decoders on every stream; 3 runs equal; `--gdf 0` and unset
  = the default's md5; bytes equal over the RD share 0 and 8 (the filter is after both paths, so this is
  a check that nothing else moved).
- **It is a live-action tool on this bench.** avmenc uses it on cr, pa and little on anime. A gain on the
  three live sources of 0.3% is a mean of 0.11 over eight, at the 33-frame line's edge. So the report
  gives anime and live apart, and:
  - passes on the mean: default for all;
  - live gains by 0.3 or more and anime is within 0.05 of the base: this session rules it in for all
    (the anime sources pay a bit a frame and nothing else);
  - anime loses: it is keyed off under `--tune animation`, and that is said to the user.
- SSIMULACRA2 is read with care: a filter chosen on squared error can smooth what SSIMULACRA2 keeps. Its
  line is the gate's, unchanged.
- No balance question: luma only, and it adds no bits beyond its flags.

## Speed

Recorded, not judged (the speed rule is suspended), and entered in the speed debt ledger: four inferences
over the luma and one filtering per frame, on the serial chain. If the gate passes, a wall-time row goes
into the next machine-alone run. An early exit for frames where it never wins (anime) is preset material.

## Tests

- G0's forced choices against both decoders (above), including a frame on LR's "optimized" path, a frame
  with LR off (`--lr 0` or its like), a key frame, and a frame with two future references.
- Unit: the optimizer's sums for one block against a direct computation (filter the block, measure).
- Unit: mode 2's charged bits against the bits the writer spends on the flags of one frame.
- Thread count: md5 equal at 1 and at all.
- `--gdf 0` = unset = the default's md5 on three sources.

## Expectation, a guess

Live 0.3 to 1% in YUV, most on cr and pa; anime near 0; SSIMULACRA2 unknown in sign. Stale when it is
adopted: LR's and CDEF's weights (they were tuned as the last filters, and no longer are), candidate 31's
step 0 (its gap is measured on the chain as it then stands).

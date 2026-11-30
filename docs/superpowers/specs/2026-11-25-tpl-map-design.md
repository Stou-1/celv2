# Candidate 35: the delta q map as avmenc makes it (design, 2026-11-25)

Status: design, by the plan session. Nothing here is built or measured by it. Read for it: CelV2's
src/core/tpl.{h,cpp} (whole), AVM 966a7d7cd av2/encoder/tpl_model.c:560 to 760 and the call sites of its
statistics (encodeframe_utils.c:1006 to 1066, encoder_utils.c:323 to 371, tpl_model.c:1313 to 1361). The
measurements are the main session's (celv2-bench\c26, dq35, dq35b).

## Ground

- On avmenc's own decisions its delta q was worth 1.2 to 2.4% (d950505), and it does not lose
  SSIMULACRA2 there (md -2.22, cr -2.47).
- CelV2's map correlates with avmenc's at 0.2 to 0.4 per superblock, near 0 on md's key frames
  (c26\qmove_table.md). CelV2's own map, on any set of frames, fails the gate on SSIMULACRA2.
- **avmenc's map carried into CelV2** (key frames and the root ARFs where the two encoders' frames
  coincide; md, am, yo, cr; 33 frames; against flat q):

| Form | YUV | Y | SS2 |
|---|---|---|---|
| as it is | -0.874 | -1.037 | +0.665 |
| raises capped at +8 | -0.896 | -1.068 | -0.317 |
| every move x 0.5 | -0.694 | -0.733 | -0.924 |

  yo's SSIMULACRA2 loss is on key frame 0, whose map mostly raises q.

So the item is the map, and how far it may raise.

## The two models, side by side

Both end in the same formula: over a superblock, r = own cost / (own cost + what depends on it); over the
frame, r0; beta = r0 / r; the quantizer step becomes step / sqrt(beta) (`av2_get_deltaq_offset`,
rd.c:697; CelV2's `tpl_sb_offsets`, tpl.cpp:207). They differ in what the two costs are.

| | CelV2 today (tpl.cpp) | avmenc (tpl_model.c) |
|---|---|---|
| picture | luma at half scale, 8 bits | luma at full scale |
| block | 32x32 (16 at half scale) | AVM's TPL block (`set_tpl_stats_block_size`, :63), 16x16 at this size as the inventory's reading of B12 has it; the implementer confirms |
| a block's own cost | the least SAD of three intra predictions | **`recrf_dist`: the error left after its best prediction is transformed and quantized at the frame's q**, predicted from the reference **as the TPL pass reconstructed it** (:542 to 571) |
| second measure | none | **`srcrf_dist`**: the same, predicted from the reference's **source** (:398 to 538); `recrf_dist` is held at or above it (:577). Rates beside both |
| what a block passes back | total x (1 - inter SAD / intra SAD) | distortion: (`recrf_dist` - `srcrf_dist`) + its own inflow x (`recrf_dist` - `srcrf_dist`) / `recrf_dist` (:709 to 713); rate: by `delta_rate_cost` (:646 to 673) |
| the dependent cost | the inflow, as SAD | RDCOST(lambda, inflow rate, inflow distortion) (encodeframe_utils.c:1044 to 1048) |
| references | sources | a reconstruction chain of its own: each TPL frame is rebuilt (prediction + dequantized residual) and serves the frames after it |

The reading: CelV2 asks "how much of later frames is predicted from this block". avmenc asks "how much
of later frames' **error is caused by this block's quantization**". A flat block that everything copies
weighs heavily in the first and lightly in the second if it quantizes to almost nothing. That is a
different map, as the correlation says.

## Stages

Behind `--deltaq 2` (unset and `--deltaq 0` = the default's bytes; `--deltaq 1` unchanged).

| Stage | What | Accepted by |
|---|---|---|
| M1 | **The generator**: avmenc's per-block statistics and propagation, written for CelV2 beside `tpl_model()` | **the map itself, against avmenc's** (below). No BD encode |
| M2 | The map applied on **key frames and the GOP's root anchor only**, with the shaping switches | the common gate, 33 frames then 120, eight sources |
| M3 | Cells on M2 (below), ruled when M2's rows are in | each by the gate against M2 |

### M1, the generator

Per frame of the mini-GOP in coding order, per block, on luma:

1. The best prediction: the intra candidates and, per reference, a motion search. The existing search of
   `tpl_model()` (quarter then half scale) gives the start; it is refined at the scale the statistics are
   taken at.
2. `srcrf`: residual against the prediction from the reference's source; a transform of the block's size
   and quantization at the TPL q; distortion = the squared error of the dequantized block against the
   source; rate = AVM's estimate from the quantized coefficients (`txfm_quant_rdcost`, :174; the
   implementer writes the same definition, it is a few lines).
3. `recrf`: the same from the reference's TPL reconstruction; held at or above `srcrf`. The block's
   reconstruction (prediction + dequantized residual) is written to the frame's TPL reconstruction.
4. Propagation backwards as :709 to 745, the overlap split as CelV2's loop already does it.
5. The superblock's offset as `tpl_sb_offsets` with the two costs replaced: own = `recrf_dist`, dependent
   = own + RDCOST(lambda at the base q, inflow rate, inflow distortion).

- **The TPL q.** avmenc runs the whole pass at one q (`pframe_qindex`, :986 to 1041 and :1285). Which q
  that is for a given clip q is read from there and written into the PR; CelV2 uses its own inter frames'
  q at the same place of the pyramid.
- **Scale.** Full-scale luma with 16x16 blocks is the faithful form: 8160 blocks a 1080p frame, two
  transforms each. Half scale with 8x8 blocks is a quarter of the work. **Half scale is built first and
  kept only if it passes M1's acceptance**; otherwise full scale.
- Frames are sequential in coding order (each needs its references' reconstructions); rows of blocks run
  on threads within a frame. Distortions and rates are integers; the propagation is in one fixed order.
  The map is made before the frame is coded and does not depend on the RD share: **bytes equal over share
  0 and 8, and over thread counts**, as tests.
- The stage is timed (`StageScope`, as `Stage::Tpl` is). It is paid only under `--deltaq 2`.

**Acceptance of M1: the map against avmenc's**, on the frames the oracle used (c26\qmove_sb.csv; the key
frame and the coinciding root ARFs of md, am, yo, cr):

- Spearman correlation of the superblock offsets with avmenc's, per frame: **0.7 or more on the median
  frame** (today 0.2 to 0.4), and on md's key frames not near 0.
- The offsets' spread within 25% of avmenc's (a map of the right shape at twice the strength is the
  failure the oracle already showed).
- Where it is not met, the difference is read by block class (flat, textured, moving) before anything is
  tuned, and reported. A generator that does not reproduce the map is not sent to the gate: the oracle's
  figures would not be its expectation.

### M2, application and shaping

- Frames: key frames and each GOP's root anchor. Not the mid frames (`--deltaq 1`'s loss) and not every
  anchor (root: -0.626 YUV with SS2 +2.258).
- The syntax and the coder's handling are `--deltaq 1`'s, unchanged.
- Shaping, as measuring switches until the form is adopted:

| Switch | Values first run | Why |
|---|---|---|
| strength | 1, 0.5 | the oracle's two passing forms |
| cap on raises | +8, none | the oracle's cap |
| key frames may raise | yes, no | yo's loss sits on its key frame's raises; the oracle cell for this is running |

- The oracle's last cell (capk: cap +8, and on key frames no raise; celv2-bench\dq35b, the dq35 exe,
  both decoders equal on 16 rows), against flat q: **YUV -1.154, Y -1.184, U -0.921, V -0.972,
  SS2 -1.832** (md -3.123, am -1.504, cr -4.070, yo +1.369), worst Y md +0.044. Against the cap form:
  YUV -0.260, SS2 -1.534, all four sources better. yo's loss on frame 0 is gone (q130 +0.74 points); what
  is left is on its anchor at frame 32 (-1.90), and yo's streams are 1 to 4% larger.
- First cell: **strength 1, cap +8, key frames do not raise.** 33 frames, eight sources.
- Second cell, run with it: **no frame raises** (key frames and root anchors only lower). yo's remaining
  loss is a root anchor's raise; this is the same rule one step further, and it costs bits where the
  first saves them, so it is judged on the mean, not on yo.
- Further cells are ruled from those rows; the form adopted is the one that passes 120 frames.
- Read with the gate: Y beside YUV per source (it is a luma gain or it is nothing), and SSIMULACRA2 per
  source with yo named.

### M3, cells that wait

- **Lambda by block from the same statistics** (`av2_tpl_rdmult_setup`, tpl_model.c:1313: a factor
  r / r0 + c per block). avmenc has it beside the q map. The reading of 6f56052 found avmenc's trellis
  weight flat at nominal on the leaves, so little is expected; it is a cell because it is free once M1
  exists.
- **The frame's own q from r0** as avmenc's boost does (`--tplq`'s ground, closed with CelV2's map): one
  cell with the new statistics, since r0 changes with them.
- **Root anchors of the 16-frame group** (the untuned default after R5): the oracle had none of them.
  They are in M2's eight sources through yo; if yo alone fails, the 16-frame root is switched off as a
  cell before the form is judged.

## Tests

- M1: a two-frame toy (a block copied exactly; a block copied with a known error) against the
  propagation computed by hand.
- M1: the generator's `srcrf_dist` for one block against a direct transform, quantize and measure.
- `--deltaq 0` = unset = the default's md5 on three sources; `--deltaq 1` = its bytes before the change.
- `--deltaq 2`: both decoders = `--recon` on every stream; 3 runs equal; thread counts equal; share 0 = 8.

## Expectation

From the oracle, not a guess, but for four sources and with avmenc's map: 0.7 to 0.9% YUV and 0.7 to 1.1%
luma at 33 frames. What can take from it: CelV2's map will not equal avmenc's; ab, ck, air and pa were
not in the oracle; 33-frame SSIMULACRA2 has not predicted 120 frames well; and a key frame is a thirtieth
of the scored frames at 120 where it was a ninth. Stale when adopted: X_TL and the trellis weight on key
frames, `--deblock-search`'s offsets (the filter level follows the frame's q, not the block's).

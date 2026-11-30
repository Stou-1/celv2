# Spec K: chroma transform types (candidate 22f)

2026-11-20, the planning session. Read from AVM v1.0.0 and from the main session's reading of CelV2
(feat/intra-rd 47f3fd1); nothing built or run.

## Why

The survey 22s (docs/reports/2026-11-19-try-all-candidates-plan.md): 37% of avmenc's coded chroma area is
not DCT; CelV2's is 0%, because it sends `enable_chroma_dctonly` = 1 (src/bitstream/seq_header.cpp:112).
Against SVT-AV1 preset 0 chroma trails by 1.7 dB at a matched rate.

## What the syntax does (av2/common/blockd.h:3069 `av2_get_tx_type()`, read)

**Chroma's type is never sent. It is derived**, when the sequence flag is 0 (`reduced_tx_set` for chroma
is the flag: av2/common/av2_common_int.h:5963):

- **Inter block**: the type of the luma transform block at the chroma block's position
  (`tx_type_map[(blk_row << ss_y) * stride + (blk_col << ss_x)]`, blockd.h:3126 to 3131), its secondary
  part removed (:3133).
- **Intra block**: from the chroma prediction mode by a fixed table (`intra_mode_to_tx_type()`,
  blockd.h:2373): DC and D45 give DCT_DCT; V, D113, D67, SMOOTH_V give ADST_DCT; H, D157, D203, SMOOTH_H
  give DCT_ADST; D135, SMOOTH, PAETH give ADST_ADST.
- Then, both cases: if the type is not in the set for the **chroma** transform size and the block's
  kind, it becomes DCT_DCT (:3139 to 3151, with the long-side 32 and 64 sets' own rule); and over 32x32
  the primary type is DCT (:3157).

So setting the flag to 0 is **not a choice by block**. It changes the transform of every chroma block
whose luma type or chroma mode is not a DCT one, whether that is good for the block or not. The gain is
taken only if the decisions that feed it (luma's type on inter blocks, the chroma mode on intra blocks)
know what they do to chroma.

## What CelV2 has (the main session's reading)

- src/core/transform.h:18 to 28: `fwd_transform()` for any type to 32x32, ADST and FLIPADST to 16, on
  AVM's integer kernels; `most_compact()` to 16x16; `fwd_dct*` the fast path.
- Luma calls `fwd_transform` (src/core/encoder.cpp:1075). Chroma (`residual_code_uv`, encoder.cpp:1154 to
  1232) calls `fwd_dct` alone. No kernel is missing.

## Step 0 (kind 0-B, in 0-B's queue)

avm0c's command with `--enable-chroma-dctonly=1` (av2/arg_defs.c:467) against avm0c; Dragon Maid and
crowd_run, 4 q, 33 frames. It bounds the tool in an encoder whose decisions know of it. It does not hold
K1: the build is small and K1's own gate says more about CelV2.

## Stages

Behind `--chroma-tx N`, 0 = today's bytes (the flag stays 1). Each stage is a value of N and is gated
against the stage before it and against the default; the common gate, 33 frames then 120, the planes in
dB beside every table.

| Stage | N | What | Reads |
|---|---|---|---|
| K1 | 1 | The coder alone. The flag 0; `residual_code_uv` derives the type as `av2_get_tx_type()` does and calls `fwd_transform`; the coefficient coder gets the type (scan, the contexts' class, the end-of-block limits) as luma's does. No decision changes | what the derivation does to CelV2's decisions as they are. It may lose: a luma type picked for luma is forced on chroma. Its table has the share of chroma area by derived type, inter and intra apart, and chroma's bits and SSE on the blocks whose type changed against the same blocks under DCT |
| K2 | 2 | The pass prices chroma with the derived type (chroma's `tx_cost` in src/core/rd_pass.cpp, on 22e's model if 22e is kept) | the pass's half; alone it moves little, and it is what K3 and K4 stand on |
| K3 | 3 | Inter: luma's type is chosen with chroma counted. Where the coder picks luma's type (`most_compact`, or the RD over `all_types`), the chroma blocks that derive from it enter the measure with their weight | the inter half of the gain. Beside the BD: how often luma's type changes for chroma's sake |
| K4 | 4 | Intra: the chroma mode's trial cost uses the transform the mode derives | the intra half. The survey's key-frame mix (DC 4% against avmenc's 26%, explicit CfL 19% against 4%) is read again here |

K3 and K4 are independent of each other; both are on K2.

## What the implementer reads first, and states in the K1 report

1. `get_intra_mode(mbmi, PLANE_TYPE_UV)` for CfL and for the other chroma-only modes: which table entry
   they take.
2. `av2_get_ext_tx_set_type()` and `av2_ext_tx_used` for chroma's sizes, inter and intra, with
   `reduced_tx_set` 0; `adjust_ext_tx_used_flag()` for long sides. And that every type they allow at a
   size is one `fwd_transform` has at that size (ADST to 16); a pair it lacks is a stop, not a fallback.
3. Which luma transform block a chroma block reads when luma's block is split into several, and for the
   small blocks whose chroma is carried by another block (`chroma_ref_info`): whose `tx_type_map` is read.
4. Luma types that carry a secondary transform or are the data-driven or identity kinds: what chroma gets
   (the primary part; whether IDTX reaches chroma on an inter block).
5. CCTX with a type that is not DCT: allowed or not, and what the rotation is applied to.
6. CelV2's skip paths: a chroma block with all coefficients zero has no type to matter; a luma block with
   none has which entry in the map (DCT by default in AVM: checked, not assumed).

## What must hold

- Off = the default's md5. On: avmdec and upstream dav2d's main, unpatched, equal `--recon` on every
  stream of the gate; one md5 over three runs each at `--workers` 1, 2 and auto.
- A test in the suite that encodes a clip with inter and intra chroma, prints the count of chroma
  transform blocks by derived type, and fails if all are DCT.
- The pass and the coder agree on the type from K2 on: a debug count of blocks where they differ, 0.
- Speed is recorded (the fast DCT path is left for the general one on chroma), not judged; a row in
  "Speed debt" if a stage is kept.

## Its place

After 22d and 22e (they change what a chroma coefficient costs, which K1's table reads), 22h and 22g.
One implementer; the files are src/core/encoder.cpp's chroma path, src/core/rd_pass.cpp's chroma cost and
src/bitstream/seq_header.cpp, with the coefficient coder's call from chroma: the same worktree as 22d to
22g, after them.

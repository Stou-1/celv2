# Candidate 28a: intra regions in inter frames (extended SDP) (design, 2026-11-23)

Status: design, by the plan session. Nothing here is built or measured by it. The avmenc numbers are the
main session's (celv2-bench\loi0b; analyzer loi0b\sdptree\gsdp.exe). AVM v1.0.0 read at ..\avm.

## What step 0 found

avmenc with CelV2's tool set, md, 4 q, 33 frames, one tool added:

| Cell | YUV | Y | SS2 |
|---|---|---|---|
| `--enable-sdp=1 --enable-extended-sdp=0` (intra frames) | +0.02 | -0.01 | -1.80 |
| `--enable-sdp=1 --enable-extended-sdp=1` | -5.44 | -5.58 | -8.86 |

All of it is the extended half, the one for inter frames. In those streams the chroma tree differs from
luma's on 1.8 to 3.0% of the inter frames' area (10 to 15% of their intra-block area), and the intra-block
area itself is smaller than the base's (28 / 25 / 14 / 12% against 45 / 36 / 21 / 17% at q100 to q190).

## What the syntax is (read; nothing run)

- At a partition node of an inter frame, where the parent's region is mixed, the node is split, the flag is
  allowed down the tree (`is_extended_sdp_allowed()`, blockd.h:1184) and the node's size is allowed
  (`is_bsize_allowed_for_extended_sdp()`, :1176: both sides 8 to INTER_SDP_MAX_BLOCK_SIZE, no 4-way
  split), one symbol is read: **`region_type`**, intra or mixed (decodeframe.c:2003 to 2016).
- In an **intra region**: the luma tree is read alone (`tree_type` LUMA_PART, :2012), every block in it is
  intra; then **chroma is read as one block of the region's size** (:2256 to 2263; one chroma mode, one
  chroma residual). It is not a second tree.
- What an intra region changes for its blocks: no skip mode (pred_common.h:271); the mode syntax of an
  intra frame's block in places (block_writer.cpp:616, :872 already branch on it); a partition that gives
  4x4 is valid there and **not** in a mixed region (`is_valid_partition_in_mixed_region()`,
  av2_common_int.h:4727).
- So the tool is less "two trees" than **a cheaper way to code a cluster of intra blocks in an inter
  frame**: the per-block inter / intra and skip-mode symbols go, chroma's mode and transform are sent
  once, and luma may go to 4x4.

## Where CelV2 is today

- The tree walker carries the flags and stops at the symbol: `throw "extended SDP region type is not
  supported"` (src/core/encoder.cpp:2409 to 2411). The sequence bit is 0.
- The writer already reads `region_type` in its mode branches (src/bitstream/block_writer.cpp:108, :616,
  :872), written against AVM's code but never run with an intra region.

## The doubt to settle first

The sdp streams have **less** intra area than the base, though the tool makes intra cheaper. Either
avmenc's search changes with the flag on (its gain is then partly avmenc's own, not the syntax's), or the
analyzer's count on 4-pel leaves is off. And md's base has 45% intra area in inter frames at q100; if
CelV2's inter frames hold far less, the bound is smaller here. Stage 0 answers the second from CelV2's
own streams; stage 2's cell answers the first.

## Stages

Behind `--inter-sdp N`; 0 = today's bytes. The common gate for each cell (33 frames, then 120), both
decoders, the 3-run check.

| Stage | N | What | Reads |
|---|---|---|---|
| 0 | | No build. (a) **dav2d's main: does it read `region_type`?** If not, 28a is an option that stays off (the rule of `--ref-slots 16`) and is built last. (b) From CelV2's default streams (md and one live source, 4 q, the symbol log): the intra-block area of inter frames; the share of it in clusters that fill a node of 8 to INTER_SDP_MAX a side; the bits of those blocks by class: inter / intra and skip-mode symbols, luma modes, chroma modes, chroma coefficients, the rest | the bound in CelV2: the symbols a region removes, as % of the stream |
| 1 | 1 | The sequence bit on; the symbol written, **always "mixed"**. Nothing else changes | the price of having the tool: the symbol's bits, and what the ban on 4x4 in mixed regions costs (if the default uses such partitions; the implementer reads whether the ban holds with the bit off). Expected a small loss; it is the base stage 2 is read against |
| 2 | 2 | A node whose decided blocks are **all intra** is tried as an intra region: luma's tree and modes as decided, chroma as one block (its mode the best of the children's and DC by the trial's J, CfL where `is_cfl_allowed_for_sdp()` allows). Kept where the trial's J is lower. Uses the trial coding of the alt trees | the syntax's gain on the decisions CelV2 already makes |
| 3 | 3 | The search: a node with mixed blocks tried all-intra as a region; luma to 4x4 inside a region | what avmenc's -5.44 is mostly made of, if stage 2 is small. Its own section of this spec is written after stage 2's number |

## Details for stages 1 and 2

- Files: src/core/encoder.cpp (the walker, :2365 to :2412, :2558; the trial), src/bitstream/
  block_writer.cpp (the symbol at the partition, the chroma block after the luma tree), src/bitstream/
  seq_header.cpp, src/main.cpp. **block_writer.cpp is one writer's file at a time**: 28a takes its turn
  there ahead of spec C's stages not yet begun.
- The order of coding in a region is luma tree, then chroma: the chroma block's prediction may use every
  luma block of the region (CfL) and the reconstruction order follows the decoder's (:2256).
- Entropy contexts: the chroma block's contexts are those of a block of the region's size
  (`update_ext_partition_context()` is called for the chroma part, decodeframe.c:2270 on); the
  implementer follows the decoder line by line there and adds no reasoning of its own.
- Deblocking, CDEF and the later filters read `region_type` / `tree_type` in places (av2_common_int.h:5978);
  the gate's decoder line is what proves them, on a clip chosen so that regions occur (md).
- Skip mode's and the MV stack's readers see intra neighbours as before; an intra region's blocks carry
  `region_type` in their mode info for the neighbours' contexts.
- Not in stages 1 to 2: intra frames' SDP (`--enable-sdp` proper: nothing in YUV, -1.80 SS2 on avmenc; a
  row of its own later if the user wants SS2 bought at no YUV), IntraBC, palettes in regions.

## Tests

- `--inter-sdp 0` = the default's md5 (three sources).
- `--inter-sdp 2` on md, 9 frames: avmdec and dav2d equal `--recon`; the test prints the count of intra
  regions and fails on 0.
- The trial's J for a region equals the bits written for it (the alt trees' existing check, extended to
  the region case).

## Cost and expectation

- CPU: stage 2 adds a trial per all-intra node, inside the alt trees, which hold 85% of today's CPU
  (4248d97). Recorded in Speed debt; the count of trials per frame is reported with the BD.
- Expectation, a guess: stage 1 +0.05 to +0.2%; stage 2 a part of stage 0's bound, likely well under
  avmenc's -5.44 on md and near 0 on live action. Stage 3 is where the rest would be, and is the costly
  one.

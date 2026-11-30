# Candidate 30b: the pass's price of a residual, brought to the bits written (design, 2026-11-24)

Status: design, by the plan session. Nothing here is built or measured by it. The table is the main
session's (celv2-bench\c30\c30_0_table.txt, script c30_0.py: md and cr, q130 and q190, 33 frames; per
transform block, the pass's modelled bits against the bits written).

## What 30-0 shows

| Blocks | model / written | spread of the error, a block |
|---|---|---|
| luma, coded, up to 32 a side | 1.04 to 1.10 | 5 to 28 bits on 25 to 245 |
| **luma, coded, 64 on a side** (64x64, 64x32, 32x64, 64x16, 16x64) | **1.37 to 1.91** | 80 to 206 bits |
| U, coded | 0.69 to 0.98; cr 0.55 to 0.78, md 1.21 to 1.30 | |
| V, coded | 1.11 to 1.72; 16x16 and 16x8 +19 and +18 bits | |
| chroma, all zero | 2 to 14 times (about 1 bit modelled, 0.1 to 0.5 written) | |
| luma, all zero | cr 2.6 to 3.5 times (+3 to +5 bits, spread 20 to 28); md 0.8 to 0.9 | |

Three different things are in it:

1. **A bias by size.** A transform 64 on a side is charged nearly twice what it costs. The cause is not
   established. `luma_costs()` (src/core/rd_pass.cpp:813 to 823) prices the one large transform and also
   its 32x32 parts, and takes the cheaper; so the error is in `tx_cost()` for the large sizes themselves.
   The first thing the implementer reads: whether the model prices coefficients outside the 32x32 corner
   that the stream sends, and whether its table of the end's bits fits 1024 positions. Whatever the
   cause, every decision that weighs one 64 transform against its parts, and one 64 block against its
   halves, is tilted towards splitting.
2. **A bias by plane.** U and V are priced by one model; the stream's V is cheaper than modelled and its U
   dearer (on cr), and an all-zero chroma block is nearly free where the model charges a bit.
3. **A spread** of 20 to 35% of a block's bits, which no factor removes: the model does not see contexts.
   Two finalists whose J differ by less than that are ranked by chance.

30a (the transform type by real J, in the coder) gained 0.33% in YUV and 0.50% in luma at 120 frames
before missing two lines by hundredths. That is what removing a little of the spread at one decision is
worth. The biases have never been touched.

## Stages

Behind `X_RB` (a measuring switch) until a stage is adopted; unset = the default's bytes. The common gate,
the 33-frame line as stated in bcb27af, both decoders, the 3-run check, **and the bytes equal over the RD
share 0 and 8**: the pass's prices exist twice since G1 (CPU and GPU), and every stage changes both or
neither.

| Stage | What | CPU |
|---|---|---|
| B1 | **Factors on the model's bits**, by plane and size class, from 30-0's table. No new machinery | none |
| B2 | **The model's tables filled once a frame from the frame's starting CDFs** (the entropy state the frame inherits), in place of the fixed tables | a table fill per frame |
| B3 | **Finalists priced again by `real::levels()`** on the starting CDFs, where the first two differ by less than the spread | a trellis per finalist; inside the alt trees |

Each stage is gated on the one before. B3 is specified in full only after B2's number: if the biases and
the frame's tables take most of it, B3 is left to trial coding, which is real coding already.

### B1, the cells

The factor multiplies the bits where J is composed (after `rdi::quant_cost()` in `tx_cost()`,
rd_pass.cpp:493 to 560, and at the same point of the GPU path), so the quantizer's own level choice inside
the model is untouched and only the price handed to the decision moves.

| Cell | Factors |
|---|---|
| B1a | luma blocks 64 on a side: x 0.6. Nothing else |
| B1b | B1a, and luma up to 32: x 0.93 |
| B1c | chroma: an all-zero block's bits x 0.25; coded U x 1.15, coded V x 0.75 |
| B1d | B1b and B1c |

- B1a first and alone: it is the largest error and it changes partitions, not the balance of planes. If
  the reading above finds the cause and it can be priced right, that replaces the factor and is the form
  to adopt; the factor is the measuring form.
- B1c moves bits between planes by intent. It is read by the balance rule (8f4a6e7): reported with Y's BD,
  and against the X_UVQW cell of equal YUV. A chroma factor that only slides the balance is not adopted.
  U and V differ in sign between md and cr, so one pair of factors may not exist; if B1c loses on anime
  and gains on live it is closed, not keyed.
- After a cell is built, 30-0's script is run on its streams: the model / written of the corrected classes
  must be within 0.95 to 1.05. A cell whose table is not corrected is not gated.
- The factors are fitted on md and cr and gated on eight sources; that is the check that they are not
  those two sources' own.

### B2, in outline

- `rdi::quant_cost()` reads fixed tables (the end's bits by position, a level's bits, the all-zero bits).
  B2 fills tables of the same shape per frame, per plane and per size class, from the CDFs the frame
  starts with, each entry the context-averaged cost with the weights of AVM's own cost fill
  (av2_fill_coeff_costs and its like in ..\avm av2/encoder/rd.c), so that the vector code is unchanged
  and only its constants move.
- The starting CDFs are known before the frame's first superblock is decided and do not depend on the
  frame's own coding, so the pass may still run ahead of the coder and W3's frame overlap is not touched.
  A reference whose final CDFs are not yet there is already waited for by prediction.
- The GPU path takes the tables as a per-frame buffer.
- B1's factors are dropped where B2's tables remove their cause, and the 30-0 script says which.

### B3, what is fixed now

- Only where the best two finalists of a decision differ by less than k x the spread of their class (the
  table's sd), so that the trellis is spent where the model cannot tell.
- The weight is the trellis's own, 0.5: 30a at 0.7 and 1 put Y over +1 on sources.
- Its trials are counted and reported, and R's reuse of repeated trials (the RD design c256e84) applies to
  them.

## Tests

- X_RB unset = the default's md5 (three sources), at share 0 and 8.
- For each B1 cell: a unit test that the factor reaches both paths (the CPU's and the GPU's J for one
  block, equal).
- B2: the filled tables against a brute-force average over contexts for one CDF set, to the bit unit used.

## Expectation, a guess

B1a 0.2 to 0.6%, more on anime (flat 64 blocks are its picture). B1b near 0 alone. B1c unknown in sign.
B2 0.3 to 1%. Stale when any stage is adopted: every constant that was tuned against the old prices
(kIntraInInterBits, set to 16 on 11-24; kDecisionBits; kTypeBits; the alt trees' thresholds; X_TL).

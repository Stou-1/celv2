# Candidate 29: the price of zeros and of the end of block (design, 2026-11-22)

Status: design, by the plan session. Nothing here is built or measured by it. The numbers are the main
session's (celv2-bench\c29\report.txt, classes.csv, breakdown.csv; tool c29_dump, t15/oracle-ladder dce389a).

## What step 0 found, and how far it can be trusted

L4 and L6 share the decisions; L6 has avmenc's levels. md and cr, q130 / q190, 33 frames. In % of L4's bits,
RD = bits + SSE / lambda with **avmenc's lambda**:

| Class | RD | Whose ground |
|---|---|---|
| delta q per superblock (L6 carries avmenc's, 5.5% of the area) | -7.00 | not the quantizer: candidate 26 |
| a whole block coded in L4, skipped in L6 | -2.29 | the block's skip decision: candidate 25 |
| a transform block zeroed | -1.91 (and -0.81 where both are zero) | here, stage Z |
| zero flags past L6's end of block, and the end's own syntax | -1.34, -0.42 | here, stage E |
| levels inside both ends, TCQ's state choice | about -0.5 in all | not pursued |
| the same level, cheaper bits (sparser contexts) | -1.87 | follows the others |
| 1D transform types (not TCQ): L4 ends **earlier**, dropping coefficients worth 2 to 5 lambda | Y -0.54 | here, stage P |

**The table says where the two differ, not that L6 is right.** avmenc minimises this very RD; CelV2's
trellis minimises another on purpose. So every class reads "L6 better" by construction. The judge is the
BD of each cell below.

**Why L4 keeps what is under one lambda: it is the code, not a missing price.**

- `TileCoder::real_levels()` (src/core/encoder.cpp:1364) gives the trellis **half avmenc's weight**
  (`avmenc_weight() * 0.5`). The comment holds the sweep of its day (33 frames, against off: x1 +1.91%,
  x0.7 -0.83%, x0.5 -1.91%, x0.35 -1.74%). A block worth 0.57 to 0.87 of avmenc's lambda is above CelV2's
  line of half; a zero run is charged half.
- The trellis does price the run and the end: the zero symbol at every position
  (src/core/real_trellis.cpp:317 to 318), `eob_bits()` at every start (:327 to 333), the all-zero flag
  (:351). The reading "does not price the zero run" is not what the code shows; it prices it at half.
- That sweep is older than the bar on SSIMULACRA2, than X_TL 1.4, the chroma weight and st3. It moved one
  number for levels, zeros and ends together. Step 0's finding is that they want different numbers: levels
  are near neutral at avmenc's lambda, zeros and ends are not.
- The trellis runs only on TCQ blocks (`tcq_of(chosen)`, encoder.cpp:1141: luma, 2D types), and only
  where `quantize()` left a level ("a block quantize() left all zero stays so"). Every other block, 1D
  types and all chroma, has `quantize()`'s levels: a table of modelled bits and a trimming of trailing
  +-1 (src/core/quant.cpp:407 to 527). The early end on 1D types is in that path.

## Stages

All behind environment switches on one measuring build; **no switch = the default's bytes**. Each cell: the
common gate against the default (33 frames, then 120), both decoders, the 3-run check on a clip where the
cell's md5 differs.

| Stage | Switch | What | First cells |
|---|---|---|---|
| E | `X_RTE` f | in the trellis, the bits of a **zero symbol** (:318) and of **`eob_bits()`** (:327) weigh f x lam; a nonzero level's bits stay at lam | 2 (= avmenc's weight on them); 1.5 only if 2 gains 0.1 or fails SS2 alone |
| Z | `X_RTZ` f | the all-zero choice (:351): the flag's two prices and the path's bits weigh f x lam against the path's error | 2; 1.5 by the same rule |
| W | `X_RTW` f | the whole weight, today's 0.5 | 0.7 alone: the old sweep is stale but its direction was plain |
| P1 | `X_RTP` 1 | the trellis also on luma blocks that are not TCQ (`b.tcq` false is already a path of `real::levels()`) | 1 |
| P2 | `X_RTP` 2 | P1 and chroma (the rate code holds the chroma CDFs, real_trellis.cpp:87 to 90). lam from `avmenc_weight(inter, 1) * 0.5`, then swept if it gains, since the chroma weight X_UVQW has moved since | 2 |
| P0 | `X_QTRIM` 0 | `quantize()`'s trailing +-1 trimming off for the two 1D classes. Run only if P1 does not gain: it says whether the trimming is the early end | |

First batch: E 2, Z 2, W 0.7 (96 encodes at 33 frames). Second: P1, P2 (64). Then the pair or triple of
what passed, once, before 120 frames.

Before P is built the implementer reads docs/superpowers/specs/2026-11-06-real-cost-trellis-design.md and
its report for a row on plain or chroma blocks. A row found there does not close P (its default is five
adoptions old); it says what to expect.

## Details the implementer needs

- `celv2::real::Block` gets `lam_zero` and `lam_end` beside `lam` (both = lam when the switches are unset).
  `bits_of[]` stays the true bits: only J's weights change, so `*bits512` and the tests' rate check are
  untouched.
- kE's rescaling of lam (:258) applies to all three alike.
- Z compares, with lz = f x lam: zero wins if `lz * flag[1] <= D + lz * (bits_of[s] + flag[0])`, where D is
  the path's error alone. The path's error is needed apart from its bits, so it is carried (`err_of[8]`,
  updated beside `bits_of`).
- P: `real_levels()` passes `tcq_of(chosen)` for `b.tcq` (today a literal true) and the flag CDF by plane
  as BlockWriter::coeffs() reads it. Where the levels no longer allow the type, the fallback already
  there applies. Blocks `quantize()` left all zero stay zero in every stage; raising them is not in 29.
- Files: src/core/real_trellis.{h,cpp}, src/core/encoder.cpp (1141, 1364), src/core/quant.cpp (P0 only).
  Not src/bitstream/block_writer.cpp, not the pass: it builds beside candidate 25.

## Tests

- tests/test_real_trellis.cpp passes unchanged with no switch.
- One new case: on 4x4 blocks with factors 2 / 2, the trellis's choice equals the oracle's double version
  (tools/oracle/real_trellis.inc) given the same three weights. The oracle takes the weights as arguments;
  no second implementation.
- P: a decode test on one clip with `X_RTP=2`: avmdec and dav2d equal `--recon`.

## What it costs and what is expected

- CPU: E, Z, W none. P runs the trellis on more blocks; recorded in Speed debt, not judged.
- Expectation, a guess: E and Z together 0.5 to 2%, most on md at high q, where the stream differed most
  (-39%) with the error up 28%: a trade the gate may refuse (SSIMULACRA2 is the line to watch). P is not
  estimated: nothing has measured real bits on chroma.
- Stale when a stage is adopted: st3's rule and candidate 25's constants (both sit on what a coded block
  costs), `--cdef-skip 2`'s frame choice.

## Not in 29

- Levels and TCQ's state choice: 96 to 98% of the differences are one step, and the class is near neutral.
- Delta q: candidate 26's step 0 gets the table (which superblocks avmenc moves, by frame type and layer,
  from the streams already made; no encode), and the existing `--deltaq 1` and `--tplq` are its first
  cells on today's default. -7 for 5.5% of the area is read with care: the two streams differ in q there,
  and this RD compares across it.
- The whole-block skip decision: candidate 25, whose step 0 takes c29's list of those blocks.
- L5's loss of V on md (about 53 dB against 65 to 69): a fault of the ladder's L5, not of the encoder as
  far as is known; the ladder's owner looks at it before L5 is used again.

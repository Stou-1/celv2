# Paying back the speed debt: design (2026-11-18)

Status: design, by the planning session. Nothing built. It starts from one profile and from reading
`full_search()`; every size below that is not marked "measured" is an estimate.

## What the profile says

Measured by the main session: the merged default at a53bd16, S1, 33 frames, q130, `--refs 7`,
`--tune animation`, 24 CPUs, stage counters (fixed to thread cycles) and a sampler. 3049.5 CPU-s, 92.4 CPU-s
a frame. The bytes are the same with and without profiling.

| Stage | CPU s | Share | Of which chroma |
|---|---|---|---|
| Kind `w`'s second run | 2279.9 | **74.8%** | 85.8 |
| Kind `q`'s second run | 296.9 | 9.7% | 177.3 |
| Kind `p` (`rd_pass_alt` in the coder) | 187.0 | 6.1% | 114.4 |
| Kind `l`'s second runs (2 weights) | 89.1 | 2.9% | 61.7 |
| The first RD pass | 66.1 | 2.2% | 38.9 |
| The `--intra64-alt` run | 52.4 | 1.7% | 26.6 |
| `trial_64()` without `p` | 46.6 | 1.5% | |
| The rest of the coder, the filters with their searches, reading, analysis | 31.5 | 1.0% | |

- Inside `w`: `full_search()` is about **59% of all CPU** (sampler, +-0.4 points); `predict()` 6.6%, mostly
  its half and quarter pel steps; `w`'s own transforms and quantizing 7.6 s.
- Chroma over all runs: 15.5% after the profiler's own cost (`predict_chroma` 15.3% in the sampler).
- Not explained: the transforms under `l` read 0 (the memo, probably; not checked).

**So the debt is one function.** The candidates this plan named before the profile (the GPU's slots for the
alternatives' trees, early ends in `trial_64()`, kind `l` with one weight, `p`'s +57%) are 1.5 to 6% each.
They are not where the time is, and the order below replaces that list.

## `full_search()` as it is (src/core/rd_pass.cpp:1143)

For each 64x64 superblock and each of up to 7 references:

| Part | What it does | Work for one reference |
|---|---|---|
| A, cells | the SAD of each of the 64 8x8 cells at each of 129 x 129 whole-pel offsets, one `psadbw` on 8 bytes a row | 16641 x 64 x 8 SADs of 8 bytes |
| B, sums | for each block of 8 or more a side, the sum of its cells' arrays over all offsets, from the 8x8 cells every time | (cells in the block) x 16641 additions a block; a 64x64 block adds 64 arrays |
| C, least | the offset with the least SAD plus the penalty for the distance from the engine's vector; `k % kN` and `k / kN` for every offset | 16641 divisions and remainders a block |
| D, sub-pel | 17 calls of `predict()` and a scalar SAD a block | |

Everything in A to C is integer arithmetic with a fixed order of comparison, so a faster form that gives
the same integers and keeps "the first least in the order of k" gives **the same bytes**.

## Order of work

Exact items first: they need no BD gate, only the same bytes, and they cannot cost quality.

| | Item | Kind | Expected (estimate) | Gate |
|---|---|---|---|---|
| S0 | The split of `full_search()` into A, B, C, D by the sampler's lines; the number of blocks a superblock; how often 7 references are searched; in what share of superblocks the coder takes `w`'s tree, by frame type | measurement, half a day | decides which of S1's three parts is first | none |
| S1a | B: sums built from the children (16x16 from four 8x8 arrays, 32x32 from four 16x16, the rectangles from two halves), not from the 8x8 cells each time | exact | B's additions down about 8 times | same bytes |
| S1b | C: two nested loops, the penalty's two parts added by row and column, no division; vectorized if the first-least rule is kept | exact | C down several times | same bytes |
| S1c | A: the 8 neighbouring offsets of a row at once (`mpsadbw`, two per 8-wide row), or 16 or 32 bytes of a row with `psadbw` where cells are side by side; following the codebase's own rule for instruction sets | exact | A down 2 to 4 times | same bytes |
| S2 | Chroma prediction kept between the runs: the same block, reference and vector is predicted again by `w`, `q`, `l`, `p` and the first pass; a memo as the transforms have | exact | up to -8% of all CPU | same bytes |
| S3 | A to C on the GPU: a kernel that fills the cells' SADs and returns each block's least. Only if S1 leaves `full_search()` above about 15% of all CPU | exact if it returns the same integers | large on paper; **not estimated here**: step 0 of its own (one kernel, one superblock, its integers compared with the CPU's, its time measured) before any design | same bytes at share 0 and 8, slang 2026.19 |
| S4 | The search made smaller: the reach 64 to 48 or 32; fewer references (those the first pass's best blocks used); a coarse pass on every second pel, then +-1 | **not exact** | 2 to 4 times on what is left of A | BD within 0.1% of the default at 33 frames, then 120; SSIMULACRA2 no worse; Dragon Maid and Angel Beats by source |
| S5 | `q` and `p`: their chroma is 60% of them; after S2, what is left. Kind `l` with one weight | not exact (one weight), exact (the rest) | 1 to 3% each | as S4 or same bytes |

Dropped from the list by the profile: early ends in `trial_64()` (1.5% in all), the GPU's slots for the
first pass's trees (the first pass is 2.2%).

**What S1 and S2 can give together**, if `full_search()` falls by 70% and chroma by half: 92 CPU-s a frame
to about 47, with the same bytes. That is an estimate from shares; the real number is the profile after each
item.

## How each item is judged

- **Same bytes**: the default's md5 on S1, g_air, g_yo (33 frames, q130, `--refs 7`) and Dragon Maid q190,
  at share 0 and 8 and `--workers` 1 / 2 / auto, equal to the head's. No BD run.
- **Its saving**: the stage's CPU seconds from the profile build, before and after, on the same clip with
  the same affinity. This is CPU time of a stage and may be taken beside other jobs. It is reported as
  such and it is not fps.
- **fps and the total against B0**: only in the user's speed slot, alone on the machine. Asked for in
  batches (the base once; then S1 and S2 together; then S4's kept cells), never one item at a time, and
  nothing waits for the answer.
- One commit an item; an exact item whose bytes differ is a bug to find, not a result to gate.
- The profile's counter fix (thread cycles in place of the TSC and a busy-loop calibration) and the stages
  by kind go in as a commit of their own first: profiling only, the bytes unchanged. Every later number
  depends on it.

## Not in this design

- Any change to what is searched for quality's sake. S4 only makes the same search cheaper and is gated on
  losing nothing.
- The speed of `--block128` (off) and of row 10 (not built).
- `--refs 4` (the CLI's default): the profile is at `--refs 7`; `full_search()` scales with the number of
  references, so the share is lower there. One profile at `--refs 4` is taken with S0.

## Risks

- A, B and C's split is not measured; if D (sub-pel) or the run's own RD is larger than read here, S1 gives
  less and S4 comes earlier.
- `mpsadbw` and wide `psadbw` need SSE4.1 or AVX2; the path taken when they are absent must give the same
  integers, and the tests run both.
- The GPU kernel must match the CPU bit for bit, and this project has been caught once by a compiler
  version there (the slangc of the Vulkan SDK). S3 is last among the exact items for that reason.
- The window is read as 8-bit (`static_cast<uint8_t>`); S1 keeps that as it is. **Settled 2026-11-18**
  (186657f, a comment): `celv2::Plane` holds 8-bit samples; above 8 bits the RD pass sees the source rounded
  to 8 bits by design, so the casts drop nothing. S1c may rely on 8-bit samples.

## After the design (2026-11-18)

- The profile's fix is in: a9ee6e2 (thread cycles for the hot stages, stages by kind), the default's bytes
  unchanged with `CELV2_PROFILE` unset and set. `CELV2_RD_TIMES` still uses the old counters and has the
  same flaw under load: it is not used for any number of this phase, and it is fixed or removed with S1.
- S0 is running (`--refs 7` and `--refs 4`).

## S0: the split inside `full_search()`, measured (2026-11-18)

By the main session's agent: S1, 33 frames, q130, 24 CPUs, thread cycles by stage; the bytes are the
expected ones. Process CPU 92.7 s a frame at `--refs 7`, 77.3 at `--refs 4`.

| Part | CPU s (`--refs 7`) | Of `full_search()` | Of all CPU | Of all at `--refs 4` |
|---|---|---|---|---|
| A, cells | 972.2 | 45.2% | **31.8%** | 29.6% |
| B, sums | 477.6 | 22.2% | 15.6% | 14.5% |
| C, least | 491.2 | 22.8% | 16.1% | 14.9% |
| D, sub-pel | 203.7 | 9.5% | 6.7% | 6.2% |
| The window's copy | 7.7 | 0.4% | 0.3% | 0.2% |
| `full_search()` | 2152.4 | 100% | **70.4%** | 65.4% |

- The sampler agrees by line. Inside C the penalty with its two `abs` is 15.1% of the function and the
  division and remainder 6.4%: the penalty costs more than the division, the other way round from what the
  design read from the code.
- `full_search()` is 70.4% of all CPU, more than the first profile's 59% (the sampler there counted its own
  lines only).
- At `--refs 4` the function costs 0.78 of its cost at 7, not 4/7. Not explained; the counts still running
  (references searched a call) should say. Until then nothing is concluded about pruning references (S4).
- Still to come: blocks a superblock, calls with 7 references, how often `w`'s tree is taken.

**S1's order, fixed by this.** One commit each, each with the same bytes:

| | What | Notes for the implementer |
|---|---|---|
| S1ab | B and C together, 31.7% of all CPU | Squares are built bottom-up and kept: the 64 cells, 16 arrays of 16x16, 4 of 32x32, 1 of 64x64, each from its four children. A rectangle is the sum of two squares and is not stored: its sum and its least are taken in one pass. 16x16 and below fit 16 bits (16 x 16 x 255 = 65280); above, 32. The penalty is `kMePenalty * (abs(dx - ex) + abs(dy - ey))`: one table by column and one value a row, added, no `abs`, division or remainder inside. The least: the row's minimum by vector, then the first position that has it, rows in order, a strictly smaller value needed to replace an earlier row's, so "the first least in the order of k" is kept. An assert that sum plus penalty stays below 2^31 |
| S1c | A, 31.8% of all CPU | 8 neighbouring offsets of an 8-wide row at once (two `mpsadbw` on the halves, added), the 16-bit results straight into the cell's array. A path without SSE4.1 that gives the same integers, and a test that runs both and compares the arrays for one superblock |
| S1d | D, 6.7% | after the others: the scalar SAD of the sub-pel steps by `psadbw`; `predict()`'s whole-pel call is a copy and need not filter. Small, exact |

**Estimate after S0** (still an estimate; A down 3 times, B 6, C 4, D as it is): `full_search()` from 70.4%
to about 24% of today's CPU, 92.7 CPU-s a frame to about 50; with S2's chroma memo about 42. The profile
after each commit replaces these numbers. If `full_search()` is then still above 15% of what is left, S3's
step 0.

## S0: the counts (2026-11-18)

By the main session, from the same runs' counters and CELV2_RD_STATS (the bytes are S0's).

| | `--refs 7` | `--refs 4` |
|---|---|---|
| Calls of `full_search()` (one a 64x64 of an inter frame) | 15810 | 15810 |
| References searched | 86190 (5.45 a call; 7 in 51.6% of the calls) | 66810 (4.23 a call) |
| Blocks a call and reference | 169 | 169 |

- **The 0.78 is explained**: 66810 / 86190 = 0.775; the cost for a reference searched is constant. Why
  `--refs 4` searches 4.23 a call is the counter's definition, to be read before the number is used.
- **Where the search pays** (`--refs 7`): `w`'s tree is offered for 2728 of the 15810 superblocks (17.3%) and
  coded for 617 (**3.9%**). The search runs for all of them and is 70% of the CPU.
- By base qindex, superblocks / offered / taken: 165: 510 / 349 / 113; 167: 510 / 204 / 31; 178: 2040 / 509 /
  113; **180: 1020 / 0 / 0; 182: 2040 / 0 / 0**; 186: 1020 / 382 / 101; 194: 8670 / 1284 / 259. Which frames
  these are is not resolved (the values are not the progress lines' frame qindex).
- The other kinds, offered / coded: `q` 4335 / 439, `p` 3363 / 475, `l` 2564 / 321.

**A new exact item, before S1: S0b.** 3060 superblocks (19.4% of the calls) never get an offer of `w`. If
that is a rule (the kind is not offered on those frames, or the offer is cut before the search's result is
used), the search there is computed and thrown away, and not calling it gives the same bytes and about 19%
of the function, 14% of all CPU, for a few lines. If it is chance (the search ran and every tree equalled
the first), nothing follows. One read of where the offer is made (rd_pass.cpp:1264 and 1326 and their
callers) settles it; it is the first thing the S1 agent does.

**For S4 (not exact), noted now**: 96% of the searches end in a tree that is not coded. A cheap test before
the search that predicts those superblocks (the first pass's cost against the frame's, its vectors already
long, the 8x8 SADs at the engine's vector) is where the large non-exact saving is; reach and references are
second. Each cell gated as S4 says. No design before S1's profile.

## S0, the agent's fuller read; two corrections to this design (2026-11-18)

- The coder's base qindex is the progress lines' plus 48, so the frames map exactly. `w` taken, `--refs 7`:
  the anchors (frames 27, 33) 14.1% of 1020 superblocks; the middle levels and P 3.5% of 6120; the leaves
  and a still anchor 3.0% of 8670. All: 3.9%.
- The clip's first GOP is still: frames 2 to 18 are about 25 bytes each, 17 of the 31 inter frames. Qindex
  180 and 182 are frames 3, 5, 7, 11, 13, 15 of it.
- `--refs 4` reaches the search with 5 or 6 references in some superblocks; why is not checked.

**Correction 1, S1a's size. My "8 times" was wrong.** It took the 64x64 block as typical. A superblock and
reference has 169 blocks and 640 cell arrays added today, 3.79 a block: most blocks are small. Built from
the children: 21 squares of four children (84 additions), 84 rectangles of two (168), the 64 8x8 blocks none,
so 252 for 640, about 2.5 times, plus the fill of `sum` that goes away. The estimate becomes A down 3 times,
B 2.5, C 4: `full_search()` 70.4% to about 27% of today's CPU, **92.7 CPU-s a frame to about 53, about 45
with S2** (it was 50 and 42). Still an estimate.

- The order inside S1 does not matter to the result; the agent's proposal (C and A first, they are the two
  that give most) is taken: **S1b with the rectangles' pass, then S1c, then S1a's squares** if the profile
  still shows B.

**Correction 2, S0b is probably not exact.** The frames that never offer `w` are the still frames: the
search runs and its tree equals the first, so no offer is made. That is the "chance" case; there is no rule
to remove without a gate, and a gate is not exact. The read at rd_pass.cpp:1264 stays the S1 agent's first
five minutes, to confirm that the search's result decides the offer; nothing is expected from it.

- What it does give is **S4's first cell**: no search for a superblock whose first tree is all skip with no
  residual (a still superblock). It is not exact by construction, but where the search changes nothing it
  changes no byte; on this clip it would remove about a fifth of the calls. Gated as S4 (BD within 0.1%),
  and reported with how many streams of the gate came out with the same bytes.


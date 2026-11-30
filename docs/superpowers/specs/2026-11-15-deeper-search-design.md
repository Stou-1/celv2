# Deeper search without losing speed: the candidates, ranked (design)

2026-11-15. Design only: nothing here was built or run (the PC was in use). The user's two requests: find ways to
search deeper (more candidates in the mode / MV and coefficient decisions) without giving up speed, starting from
what is measured; and say whether the kinds of candidates can be widened by a model trained beforehand.
Companion of 2026-11-15-decision-diff-design.md (diagnosis B), whose result orders several rows below.

"Measured" numbers are quoted with their source. Every other number is an estimate and is marked so.

## What the measurements already say

1. **More candidates alone gain little; the price decides.** Stage 2 (docs/reports/2026-11-04-av1-gap-breakdown.md,
   33 frames, 8 sources, PSNR-Y, before the side prices of a9d5670): each reference's best MV (W1) +0.45% at
   1.47x; a full search of 64 pel (W2) -0.69% at 21x (Angel Beats -4.58%); every transform type (W5) -0.25% at
   2.5x; every pair (W6) -0.15% at 1.8x. Real cost for the trees (W3) alone -2.93%, and on top of it W2 added
   0.68 points, W5 0.37, W6 0.15. `--preset max` moves +1.8 to -2.3% at 2x.
2. **Part of that price is in since.** Side information from the frame's CDFs (a9d5670): YUV -1.04% at 120
   frames. W1's revisit condition (the pass models the real MV cost) is half met: the flags and NEARMV / NEWMV
   are priced, the MV difference is not (it lost on anime, tried-not-kept).
3. **The residual's real price gains 0.4-0.5% and costs the CPU 38%.** C11 (794d28f, 33 frames): YUV -1.16% at
   its best weight, 0.4-0.5% better than the rough price at each weight, the RD pass 560 -> 1252 ms a frame.
4. **The GPU has room and frees the CPU, on the RTX 5090 only.** C17 step 2e
   (docs/reports/2026-11-15-c17-step2e-speed-auto.md), S1: share 8 takes the CPU a frame from 1780 to 727 ms
   (-59%), fps +14% (share 5: +18%), and the RD batch is 9.2 ms a frame, 10.6% of the GPU's time. On the Arc Pro
   B50 share 8 is -18% fps. The default is share 0; `CELV2_RD_SHARE` is an opt-in. Every share gives the same bytes.
5. **The largest gap is not a matter of depth.** The ladder's L4 -> L6 (avmenc's levels) is -14 to -26%. CelV2
   keeps 58-86% more coefficients than avmenc at the same step, and both sweeps that move the coder toward fewer
   (the trellis weight with the chroma weight, 8339a4e and 8e27cd4) fail on single sources' luma. That is the
   objective, not the number of candidates. It is out of this list; the last section names its diagnosis.

So: depth pays only where the pass can price what it finds, and the cheap room is on the GPU path.

## How "no speed loss" is judged: rule 2 (decided)

Today every share gives the same bytes. A deeper search that runs only where the GPU scores would end that, and
one that runs everywhere charges the CPU-only path. Three ways to judge; the list below is written for the second.

**Decided by the user, 2026-11-15, through the main session: rule 2 (「名前付きの設定で」).**

| | Rule | What follows |
|---|---|---|
| 1 | The same bytes on every path; judged at share 0 on S1 as today (CPU +1%, fps -2%, offsets allowed) | Only rows 2 and 3 below can land without an offset; the GPU's room is not used for depth |
| 2 (decided) | Depth is a named setting, off by default, the same bytes on every path when on. Judged on the RTX 5090: the setting on at its best forced share against the setting off at share 0 (today's default): fps no lower than -2%, CPU a frame no higher than +1%. On a CPU-only path the setting is slower, and the documentation says by how much | The default's bytes and speed do not move. The gain reaches users who turn on both the setting and the GPU scoring |
| 3 | Depth on whenever the GPU scores | The bytes depend on the hardware and on `CELV2_RD_SHARE`; not proposed |

Under rule 2 the budget on S1 is the 5090's own surplus: 1053 ms of CPU a frame and 14-18% fps (measured), against
an RD batch of 9.2 ms.

## The list

Ranked by expected gain over effort, the cheapest gate first. "B" is diagnosis B's result (S score, C candidates,
by kind). BD-rate is YUV 6:1:1 unless said.

### Gates to run first (no encoder change; about half a day of machine time together)

| Gate | What | Decides |
|---|---|---|
| G-a | `CELV2_WIDE=1`, `6`, `16` on HEAD, 33 frames, 8 sources, against off. W1 was last measured before the side prices | row 1's ceiling. Under -0.5% for all three: row 1 waits for B |
| G-b | `X_RDREAL` (patches/2026-12-c11.patch) on HEAD at its best weight | rows 3 and 4. Under -0.4%: both stop |
| G-c | From diagnosis B's trial report (the same patch): each block's winning trial, its rank by the engine's cost, the margin in J; with G-a's switches on, which kind of trial won | rows 2 and 5: how many trials could be dropped at no loss, and what an oracle subset needs |

### 1. More inter trials in the GPU's batch

- **What**: the slots a block grow (16 inter today: the block's own, 9 of the pool, 6 pairs): each reference's
  best MV, every allowed pair, the 8 quarter-pel neighbours of the two best, the left and above superblocks'
  engine MVs. The same list on the CPU path (`Pass::block()`), so the bytes stay equal.
- **Gain**: -0.5 to -1.5% (estimate). Measured parts: W6 -0.15%, W1 +0.45% before the side prices, quarter-pel
  re-search luma -0.2 to -1.3% with one source losing (2026-10-30).
- **Cost**: GPU: the RD batch roughly with the slot count (estimate): 16 -> 32 inter slots, 9 -> about 16 ms a
  frame on S1. CPU at a GPU share: the list only. CPU at share 0: about +40% of the pass (W1 and W6 were 1.47x and
  1.81x of the whole encode, measured), so off by default under rule 2.
- **Depends on**: B's C at 40% or more, and its kinds pick which trials (r: per reference; c: pairs; m within 1
  pel: the neighbours; n: the adjacent superblocks' MVs).
- **Gate**: G-a. **Effort**: 1 week on C17's kernels (`rd_list`'s enumeration, `kRdSlots`, the buffers' bound).

### 2. Pruning by integer bounds, so depth is paid for

- **What**: trials not scored when a bound already rules them out: an inter trial whose engine cost is over k
  times the block's best (the pair rule's 1.2 is one such bound already); intra modes past the first few by SATD
  rank where an inter trial leads by a margin; a square's children not scored when its own J is under a threshold
  of the frame's lambda. All integers, decided before scoring, so the same on CPU and GPU.
- **Gain**: none in BD (bar: +0.05% at most). CPU of the pass -10 to -25% at share 0 (estimate), which is the
  offset rows 1 and 4 need there; fewer items in the GPU's batch too.
- **Cost**: a comparison a trial. **Depends on**: nothing; it uses B's dump.
- **Gate**: G-c: the share of trials a bound removes against the share of winners it removes. A bound is kept
  only if it removes 15% of the trials or more and under 0.2% of the winners.
- **Effort**: 3-5 days.

### 3. A fitted rate table for the residual (the cheap form of C11), learned from the coder itself

- **What**: the rough residual price replaced by tables fitted to the coder's real bits: per transform size and
  qindex band, bits as a function of a few integers the TCQ already has (the count of nonzero levels, the end of
  block, the sum of levels capped). Fitted offline on the coder's own output; fixed integer tables in the source.
- **Gain**: up to C11's 0.4-0.5% (measured for the exact price); a fit gets part of it (estimate: half).
- **Cost**: table lookups in place of the present formula: about 0 on both paths.
- **Training data**: `CELV2_TX_DUMP` already writes `tx_cost()`'s inputs; the label is the bits the real trellis
  (`real::levels()`) charges for the same block. Exact labels, any amount, from any source.
- **Determinism**: integer tables, the same on every path. **Licensing**: none; the tables are statistics of the
  encoder's own bit counts.
- **Depends on**: B's class s gap led by residual bits raises it; it stands without B.
- **Gate**: G-b for the ceiling; then offline, the fit's error against the real bits on held-out blocks: if the
  table explains under half of the gap between the rough price and the real one, stop and go to row 4.
- **Effort**: 1 week (the dump's label, the fit, the tables in `rd_int` and `rd_tcq`).

### 4. The exact residual price in the GPU's TCQ

- **What**: `rd_tcq` prices levels from tables made of the frame's starting CDFs (uploaded once a frame), as
  C11 did on the CPU. The CPU path takes the same tables.
- **Gain**: -0.4 to -0.5% at the same weight, -1.16% with the weight moved (measured on the CPU form, 33
  frames, before a9d5670).
- **Cost**: GPU: the TCQ kernel is the batch's largest; context-dependent rates add reads a position: +30 to
  +60% of the batch (estimate). CPU at share 0: +38% of the encode (measured), so off by default under rule 2.
- **Depends on**: row 3 failing its fit gate. **Gate**: G-b. **Effort**: 2 weeks.

### 5. A trained mask of trial kinds (the user's question)

- **What**: per block, a small model picks which kinds of trials are scored (per-reference MVs, pairs,
  sub-pel neighbours, all intra modes, the adjacent superblocks' MVs), so more kinds are tried where they win and
  fewer elsewhere. It only selects; the winner is still the lowest J among what is scored.
- **Inputs**: integers the engine already gives a block: each reference's cost (`ref_cost[7]`), the inter and
  intra costs, the block's size, the frame's qindex and layer, the spread of the pool's MVs.
- **Model**: a few depth-6 decision trees with integer thresholds, a table of about 1-4 kB. A tree is a chain
  of integer compares, so the CPU and every GPU give the same mask; it fits in `rd_list`'s walk of a block, well
  under 1% of the batch (estimate). A small fixed-point network would also do; trees need no arithmetic to prove.
- **Training data**, in order of use:
  1. CelV2's own pass with every kind on (row 1's list): the label is the kind that won and its margin. Any amount.
  2. Diagnosis B's dump: the kind that was missing where avmenc's choice was not a trial. Six sources of 33 frames.
  3. SVT-AV1's decisions: no block-level dump exists here; not planned.
- **Sources, determinism, licensing**: see "Trained models: the decisions" below.
- **Gain**: none of its own: it lets row 1 run at a fraction of its trials. With an oracle mask the bytes are
  row 1's by construction.
- **Gate**: G-c's oracle: the trials an all-kinds run would need if only the winning kind had been scored on
  each block. Over 60% of the trials: stop, pruning cannot pay. Under 25%: go on. Then, before any inference code:
  the trained mask read from a file (`X_MASK`, oracle build), so BD and trial counts are measured with the model
  evaluated in Python. Bar: 90% of row 1's gain at half its trials or fewer, on sources not trained on.
- **Depends on**: row 1 passing; B's kinds as labels. **Effort**: 1.5-2 weeks, most of it data and the gate.

### 6. A wide motion search on the GPU, scored in two stages

- **What**: the engine's search reaches further (64 pel at the coarse level instead of 8 a level), keeps
  several MVs a reference, ranks them by SATD plus side bits, and only the best few go to the TCQ slots.
- **Gain**: W2's ceiling: -0.69% mean, Angel Beats -4.58%; 0.68 points on W3 (measured, the CPU way).
- **Cost**: GPU: the ME kernel, not measured for this reach. CPU: none.
- **Depends on**: B's kind m beyond 8 pel, and B's ceiling run with `CELV2_WIDE=2`.
- **Gate**: that run on md and ab; under -1% on both: stop. **Effort**: 1-2 weeks.

### 7. Reuse across frames

- **What**: the decision of the block a reference frame coded at the same place, moved by its MV, as one more
  trial; and a square's children skipped where that block and the neighbours all chose the square. Only frames
  that are already references are read, so the engines' frames in flight do not change the result.
- **Gain**: -0.1 to -0.5% for the trial; -10 to -20% of the pass's CPU for the skip at up to +0.3% (estimates;
  temporal MVs in the coder were mixed by source, tried-not-kept).
- **Gate**: from two normal encodes' decision maps, how often the winner equals the reference's decision.
  Under 30%: stop. **Effort**: 1 week. **Depends on**: nothing.

### 8. A trained partition depth

- **What**: trees as in row 5 that say which square sizes a 64x64 scores; what AVM's `ML_PART_SPLIT` does, with
  our own integer trees.
- **Gain**: speed only: -20 to -40% of the pass's CPU at +0.3 to +1% BD (estimate from other encoders' reports,
  not ours). The ladder says partitions are not where the gap is (L0 about 0).
- **Gate**: G-c's log: the sizes the winner never comes from, by the engine's costs. **Effort**: 2 weeks.
  Last, because row 2 buys CPU more cheaply.

### Trained models: the decisions (rows 3, 5 and 8)

The user, 2026-11-15, through the main session:

1. **Our own inference, no TFLite** (「自前でお願いします」). Training is offline in Python (LightGBM or PyTorch),
   nothing of it in the encoder. The encoder gets a small integer inference of its own, in C++ and in Slang, with
   the weights exported to a header. Why this and not TFLite: the same bits on every CPU, thread count and GPU; it
   runs inside C17's Vulkan batch; a call a block costs next to nothing; no dependency and no licence to carry
   (v0.3 builds AVM with `CONFIG_TENSORFLOW_LITE=0`, `ML_PART_SPLIT=0`, `DIP_EXT_PRUNING=0`). TFLite at most as an
   offline tool.
2. **Training data: the open video already on disk.** The eight bench sources stay out of training and are the
   test set.
   - **Main: Sol Levante, the SDR master** (Netflix Open Content, Production I.G, 2D hand-drawn anime, CC BY
     4.0; added by the user later the same day). `<sources>\SolLevante_SDR_UHD_24fps.mov`: ProRes 422 HQ,
     3840x2160, yuv422p10le, BT.709, 24 fps, 6314 frames (263 s), 15.4 GB; the licence text is beside it. An HDR10
     PQ version is there too and is not used.
   - **Second: Big Buck Bunny** 1080p 30 fps (CC BY 3.0, Blender Foundation, 3D animation),
     `test\bbb_dl\bbb_sunflower_1080p_30fps_normal.mp4` in the user's AV2 project folder, 263 MB, an H.264 file.

What this design adds to those two:

- **The gate is measured on the integer model.** A float model's mask can differ from its integer export on a
  threshold, and the mask changes the bytes. So the Python side evaluates the exported integers (the same
  compares, or the same fixed-point sums), and that mask goes into `X_MASK`. Trees over integer inputs need no
  conversion at all, which is why trees are tried first and a network only if trees miss the bar.
- **Frozen with the version.** The header is part of the encoder: a change of weights is a change of bytes,
  covered by the md5 tests like any other.
- **crowd_run and park_joy are both on the freely licensed list and in the bench's eight** (g_cr, g_pa). They
  cannot be trained on and stay held out. Kept for testing; if more live action is wanted for training, frames of
  those clips outside the bench's 120, with the bench's own frames still excluded, and the SVT readme's terms
  checked first.
- **Why Sol Levante leads.** It answers both cautions Big Buck Bunny carried: it is cel anime, and a
  near-lossless master with no codec's blocking in it. One caution of its own: it is a showcase short, heavy with
  glow, particles and gradients, so it is closer to the bench's anime than anything else here but not the same as
  broadcast cels. The bench's six anime sources are the test of that.
- **Preparing Sol Levante** (one ffmpeg pass when the PC is free; nothing run yet): the SDR master needs no
  tone mapping. Scale to 1920x1080 with one fixed filter, 4:2:2 to 4:2:0, and write both 10 bits and 8 bits
  (8 with dither), since the bench has both depths. Keep the command in the training script so the data can be
  made again bit for bit.
- **Frame selection, by rule, not by hand-picked times** (no cut list of the film is in hand, so none is
  written here):
  1. Cut into scenes with the encoder's own scene-cut detector; scenes under 33 frames are joined to a
     neighbour or dropped. A sample is a scene coded as the bench codes one (`--tune animation`, q100-190).
  2. Drop scenes that are black or a flat colour (luma variance under a threshold over the whole scene), and the
     title and credit cards: text on a flat ground. Those are listed from a contact sheet of one frame a scene
     and removed by scene number, the list kept in the script.
  3. Keep held frames. Repeated cels are how anime moves and the bench's anime has them; dropping them would
     bias the labels. Instead cap any one scene's share of the samples (5%), so a long hold or pan cannot
     dominate.
  4. Split training and validation by scene, never by frame: frames of one scene share their labels.
  6314 frames at four qindex values is far more than trees of this size need; a fifth of the scenes, spread
  over the film, is the first set.
- **Big Buck Bunny's place.** Second source, for 3D and camera motion, so the model is not fitted to one film.
  It is an H.264 file at about 3.5 Mb/s: its blocking and missing grain pull labels toward large blocks and
  skip. Used at a smaller weight than Sol Levante; no weights ship that were trained on it alone.
- **Attribution to ship** if trained weights go into a release (CC BY 4.0, section 3(a)(1): the creator, a
  licence notice with its URI, and that changes were made). In a NOTICE file beside LICENSE, and in the release
  notes. Proposed text, the credit's exact wording to be checked against the Open Content page before the
  release:
  > Decision tables in this encoder were trained on encodes of "Sol Levante" (Netflix, Inc. and Production
  > I.G), from Netflix Open Content, https://opencontent.netflix.com/, licensed under CC BY 4.0,
  > https://creativecommons.org/licenses/by/4.0/. The film was scaled and converted for training; no part of it is
  > included.
  The same for Big Buck Bunny if it was in the training set: "(c) copyright 2008, Blender Foundation /
  www.bigbuckbunny.org", CC BY 3.0. Whether trained tables are "adapted material" at all is a legal question
  this design does not settle; shipping the credit costs nothing either way.
- **Other anime-like sources, only if the test asks for more** (docs/design/training-sources.md; not
  downloaded, each needs the user's OK): Sita Sings the Blues (CC0; flat colours), Morevna episodes 3 and 4
  (CC BY-SA; its share-alike terms for derived weights to be checked first).
- **Row 3's tables need little of this**: their labels are the coder's own bit counts and the content matters
  little; a few Sol Levante scenes are enough to fit them, and the bench sources test the fit.

### Not proposed

- **A trained model that proposes MVs.** It needs pixels in and convolutions in exact integers on every GPU; the
  engine's search already costs little, and rows 1, 6 and 7 add the same MVs by rule. Looked at again only if B's
  kind m is large between 1 and 8 pel, where no rule above reaches.
- **Chroma in the pass's decisions (W4)**: +6.29%, measured.
- **Auto share**: on hold by the user; nothing above needs it.

## Order

1. Gates G-a, G-b, G-c with diagnosis B's runs (the same builds and patch).
2. Row 2 (pruning), whatever B says: it is the offset for the rest.
3. B's S 60% or more: row 3, then row 4 if the fit fails. B's C 60% or more: row 1, then row 5 if row 1 passes
   and its trials are too many, then row 6 by kind m. Neither: row 3 first.
4. Rows 7 and 8 only if the CPU is still the limit after row 2.

Everything passing would be about -1.5 to -3% (estimate). It does not close the gap to AV1 (+34.0% against
SVT-AV1 preset 0 at a9d5670, measured).

## The larger gap: the levels (not a depth item)

A diagnosis like B, for coefficients: the replay at L5 and L6 with avmenc's levels taken on one class of transform
blocks only (by size, by plane, by the frame's layer, by whether CelV2's end of block is later), each class's share
of the L4 -> L6 gain in bytes. It would say whether the 58-86% extra coefficients sit in a few classes that a rule
could treat apart, which the two failed weight sweeps could not. A design of its own if the user wants it.

## Limits

- No number here is new. The W rows are from 2026-11-04 to 11-06, before `--real-trellis` became the default and
  before the side prices; G-a and G-b exist to replace them.
- The GPU costs are scaled from one card (RTX 5090) and one batch size. The B50 loses at any share today; nothing
  above changes that.
- The estimates for rows 2, 7 and 8 have no measurement of ours behind them.

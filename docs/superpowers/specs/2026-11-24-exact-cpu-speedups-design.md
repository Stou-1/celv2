# CelV2's encoder: speedups with the same bytes (design, 2026-11-24)

Requested 11-23: 「結果が変わらない範囲での高速化も行う」. Design only: nothing here is built yet.

**The byte rule:** every item keeps the output stream byte for byte the default's. An item is checked by md5
against the default at the same commit. Anything that changes a byte (cutting trees, presets, fast motion search,
fp32 in place of integers or doubles) belongs to the later preset design, not here.

**Base:** `feat/intra-rd` (the default, d944605 or later) **with R1/R2 merged** (t18/trial-reuse, a91d9e1, being merged
now). G1 (chroma in the GPU RD kernels, t21/rd-gpu) and G2 are covered by `2026-11-23-rd-on-gpu-design.md` and left
out. Every item here works with R and with G1 on or off.

## Summary

Ranked by expected saving per day of work. "CPU" is the share of today's default's CPU (md 33f q130, about 1,180
CPU-s without the profiler's own cost; yo about 1,980). "Wall" is the encode's wall on the machine alone, estimated
(section 1.3 says why this design does not measure wall itself).

| Rank | Item | Where | CPU | Wall | Days | Saving per day |
|---|---|---|---|---|---|---|
| 1 | **W1**, kind `p` off the coder's critical path: its run beside the trial encodes, its four quarters in parallel | encoder.cpp `TileCoder::trial_64()`, rd_pass.cpp `rd_pass_alt()` / `Pass::square()` | about 0 (+0.5 to 1%) | **-15 to -35%** | 2.5 | wall 6-14% a day |
| 2 | **C4**, luma `predict()` in 16 bits (as `predict_chroma()`) | rd_pass.cpp `predict()` | md -3%, yo -4 to -5% | 0 to -2% | 0.75 | CPU 4-6% a day |
| 3 | **C2**, the TCQ cost kernel: candidates for all coefficients first, then the Viterbi; `sums()` in vectors | rd_int.cpp `quant_cost()` / `tcq_vec()` / `sums()` | md -4 to -6%, yo -8 to -11% | 0 to -3% | 2.5 | CPU 2-4% a day |
| 4 | **C1**, an intra block's chroma DC and CfL once per block, not once per luma mode | rd_pass.cpp `intra_chroma()` (R1's `uv_rec()`) | -3 to -4% (after R) | -1 to -2% (key frames) | 1 | CPU 3-4% a day |
| 5 | **C6**, the transform memo's hash in 4 lanes | rd_pass.cpp `res_hash()`, `tx_cost()` | -1 to -2% (after R) | 0 | 0.5 | CPU 2-4% a day |
| 6 | **C7**, the profiler's scopes cost nothing when off | profile.h `HotScope`, `RdTimer`, `StageScope` | about -1% | 0 | 0.25 | CPU about 4% a day (uncertain) |
| 7 | **C5**, the trees' own overhead: `tried[]`'s fill and its duplicate scan, the trees' vectors | rd_pass.cpp `Pass::block()`, `Pass::square()` | -2 to -4% (step 0 splits it) | 0 to -1% | 1 | CPU 2-4% a day |
| 8 | **C3**, intra prediction by rows in vectors, Smooth's divisions by exact reciprocals | intra_block.h `intra_pred_block()` | -2 to -3% (after R) | -1% (key frames) | 1.5 | CPU 1.5-2% a day |
| 9 | **W2**, the next leaf frame's decision while this one's RD pass finishes | pipeline.cpp `Pipeline::code_group()` | 0 | 0 to -5% (r3's 0c decides) | 1.5 | only if 0c shows idle CPUs during the leaves |

**Together, on top of R:** CPU about -15 to -22% of today's (md), -20 to -28% (yo); after R that is about a third
of what R leaves. Wall about -20 to -40%, nearly all of it W1's.

**Step 0** (half a day) comes first: finer `CELV2_RD_TIMES` parts and r3's clean wall lines (section 1.4).

## 1. Where the time goes

### 1.1 Runs (11-23, 21:00-21:35)

- Exe: `celv2-bench\defD\celv2enc_defD.exe` (9ca17d5).
- Args: `--frames 33 --qindex 130 --refs 7 --workers auto`, md with `--tune animation`. Pinned to CPUs 2-47.
- **Under load:** 6 avmenc and up to 10 other celv2enc ran beside them, sharing the RTX 5090. CPU shares hold
  under load; wall does not (below).
- Outputs: `celv2-bench\xs\` (`prof_*` with `CELV2_PROFILE=1`, `rdt_*` with `CELV2_RD_TIMES=1`, `*.cpus` = CPUs busy
  each second).
- md5s, equal with the profiler on and off: **md d96fcf38153d8e38059f208b6e30797d, yo
  58fcd4c942db6ec9a0c31bd419597e71.** Re-take them at the base commit before step 1 (R is exact, so they should
  stand).

### 1.2 CPU, by stage (`CELV2_PROFILE=1`)

The profiler's own cost is large: md about 107 s (309 M hot chroma calls), yo about 281 s. It is taken out of the
totals below.

| | md | yo |
|---|---|---|
| Process CPU, less the profiler | about 1,180 s | about 1,980 s |
| `quantization` self (luma TCQ, all trees and the coder) | 172 s, 15% | 393 s, 20% |
| `transforms` self | 17 s | 94 s, 5% |
| `chroma` (incl. its own transforms and quantization) | 454 s, 38% | 637 s, 32% |
| Trees' self: RD 54, i 10, w 62, q 102, l 99, p 86 (md) | 413 s, 35% | 707 s, 36% |
| Coder rows: `p` incl. 227, `trial_64` incl. 81, coder incl. 16 (md); yo 473, 79, 21 | 324 s, 27% | 573 s, 29% |
| CPU `full_search()` (FS auto picked the CPU under the GPU's load; on the GPU when alone) | 50 s | 76 s |
| Filters (deblock, CDEF, CCSO, LR and their searches), entropy, reading, TPL, analysis | 12 s, 1% | about 1% |

### 1.3 Inside the RD trees (`CELV2_RD_TIMES=1`, md)

`rd-times` counts `__rdtsc()` ticks, which run on while a thread is descheduled, so under load its milliseconds come
out about 3 times the CPU. **Only its proportions and call counts are used here**, scaled to the trees' CPU (about
1,000 s md, the profile's incl. figures less its own cost).

| Part | Share of the trees | about CPU-s (md) | Calls | Note |
|---|---|---|---|---|
| `intra_cost()` (luma and chroma) | 64.8% | 650 | 178 M | 11 us each; R removes about 79% of these calls (`w`, `l` all, `q`, `p` intra all) |
|   luma prediction + residual | 14.4% | 144 | 178 M | `intra_pred_block()`, scalar |
| `inter_cost()` | 23.5% | 235 | 121 M | R removes about 22% |
|   `predict()` (luma) | 7.0% | 70 | 242 M | about 300 ns each |
|   residual | 1.2% | 12 | 242 M | |
| `tx_cost()` (luma and chroma, inside the above) | 27.2% | 272 | **1,129 M** | **98.2% are memo hits** |
|   hash and lookup | 10.0% | 100 | 1,129 M | about 90 ns each |
|   uncached: `fwd_dct()` | 1.1% | 11 | 20 M | |
|   uncached: TCQ (`rdi::quant_cost()`) | 12.1% | 120 | 20 M | about 6 us each |
| The trees' own (not in `intra_cost()` / `inter_cost()`) | 11.7% | 117 | | `block()`'s duplicate scans and `tried[]`, side prices, `split_chroma()`, the vectors of `square()` |

yo: section 1.5.

**After R** (the 0a counts: intra trials of `w`, `l`, `q`, `p` are all main-tree repeats, inter mostly not), md's
trees come to about 520 s: TCQ 120 s (R removes almost none of it: the memo already returned the repeats), the
trees' own 117 s, R's own rebuilds about 85 s (the spec's 15% a hit), intra about 137 s (luma prediction 30, chroma
about 85), inter about 184 s (`predict()` 55). **TCQ, the trees' own overhead and chroma intra are what is left to
cut**, which is why C2, C5 and C1 rank as they do.

### 1.4 Wall: why the coder's rows

- **Frame wall** (profile, means of 15 frames md, 17 yo, under load): md RD pass done at 4.0 s, coded at 13.6 s;
  yo 6.7 s and 24.4 s. The coder's rows (mean 14.2 s md, 22.1 s yo) are two thirds or more of each frame.
  speed1122's defB profile showed the same shape (3.7 s and 10.3 s).
- **The rows are latency bound, not CPU bound:**
  - 1080p is 2 tiles (`auto_log2()`, main.cpp:761) of 9 rows x 8 (7) superblocks of 128.
  - The wavefront (encoder.cpp:208) lets row r start superblock c when row r-1 has done c + 2. Its critical path is
    8 + 2 x 8 = 24 superblocks a tile, with at most 4 rows busy a tile and about 3 on average. **The coder uses 6-8
    threads.**
  - Each 128 superblock codes its four 64x64s in turn. Each runs `trial_64()`:
    1. option 0 coded;
    2. **`rd_pass_alt()` (kind `p`): md 227 of the rows' 324 CPU-s, 70%;**
    3. the other options coded (about 3.2 a 64x64), then `p`'s;
    4. the pick coded for real.
- **CPUs busy:** under load my runs averaged 3.8-3.9 CPUs, with long stretches of 0.3-1.5 (`xs\*.cpus`). Machine alone:
  12 (fsgpu) to 36 (newdef) of 48 (speed1122).
- Wall from my runs is not used: the GPU was shared with up to 10 other encodes, and FS auto fell back to the CPU.
  **r3 (11-24 09:00, machine alone) gives the clean 0b/0c figures:** step 0 reads them before W1 and W2 are sized.

### 1.5 yo addendum

`xs\rdt_defD_yo.err`, scaled as md's to the trees' CPU (about 1,720 s yo):

| Part | Share of the trees | about CPU-s (yo) | Calls |
|---|---|---|---|
| `intra_cost()` | 51.1% | 880 | 178 M |
|   luma prediction + residual | 8.6% | 148 | 178 M |
| `inter_cost()` | 39.7% | 680 | 275 M |
|   `predict()` | 11.3% | 194 | 575 M |
| `tx_cost()` | 43.8% | 754 | 1,571 M (19.4% uncached: 305 M) |
|   hash and lookup | 10.3% | 177 | |
|   `fwd_dct()` | 8.3% | 143 | 305 M |
|   TCQ | 20.2% | 348 | 305 M |
| The trees' own | 9.2% | 158 | |

yo is live action: far more uncached transforms (smaller blocks, fewer exact repeats). That makes TCQ (C2) and
`predict()` (C4) larger there than on md: about 18% and 10% of yo's CPU.

## 2. The items

Common to all: the test set of section 3. Each item adds its own unit test.

### W1: kind `p` off the coder's critical path

**Where the time goes:** `TileCoder::trial_64()` (encoder.cpp:2124) calls `rd_pass_alt()` (rd_pass.cpp:1618) inline,
right after option 0, on the tile row's thread. `p` is md 227 CPU-s incl. (17.6% of all, 70% of the rows' work), yo
473 (24%). After R2 about 60% of that stays (R2's 41-48% hits).

**The change:**

1. **W1a, quarters in parallel.** In `rd_pass_alt()`, the 64x64's `square(0, ...)` runs its four `square(1, ...)`
   quarters as `celv2::parallel(4, ...)` tasks; the 64-size blocks and the choice run after the join, as now.
   - A `Pass::square_top()` splits today's `square()` into "quarters" and "the rest". The rest is unchanged code.
   - Each task gets its own copy of the `Pass` (it has `mutable unpriced`), its own leased `TxMemo` and R1
     `TrialTable` (not the thread's `t_memo`: the caller runs some tasks itself and its lease is in use), cleared at
     the start.
   - R2's `keep` is read only, shared by all four.
   - **The thread locals the costs read are carried:** `g_rd_zero` and `g_uv_bit_weight` (quant.cpp:41) are set by
     `code_row()` (encoder.cpp:1570) and `collect()` (pipeline.cpp:387) only. A pool thread has the defaults
     (`rd_zero` false), and `tx_cost_uncached()` reads it (rd_pass.cpp:306). Each task copies the caller's two values
     in and puts its own back on exit (an RAII guard). **Without this the bytes change**, and the step's test is built
     to catch it.
2. **W1b, `p` beside the trial encodes.** After option 0 is coded and restored, `p` starts as a task; the row
   thread codes options 1..K meanwhile; then it joins `p`, and appends and codes `p`'s option as now.
   - Today `p`'s alternative is pushed right after option 0, so it is always coded last: the order of options, and
     with it `j < least`'s first-least rule, stays the same.
   - `ThreadPool` gains `spawn(fn)` / `join()`. `join()` runs the task inline if no thread has started it, so it
     cannot deadlock and never waits idle. The task carries the thread locals as in W1a.
   - What `p` reads (the `SbDecision`'s candidates, `wide_mv`, the alternatives before it for `known()`, its
     `stack_grid` copy, R2's `keep`) is not written by the trial encodes. `d.alts` gains `p`'s entry only after the
     join, on the row thread.
   - The gate builds' `X_MVP3` (third tree, `CELV2_MVS_GATE` only) stays serial.

**Why the bytes stay the same:**
- `square()` is a pure function of the superblock's inputs: the `Pass` is const apart from `unpriced`, which is per
  copy.
- The memos and R1's table return exactly what computing returns (they key on every input the cost reads), so which
  thread computes a trial, and with which table, cannot change a value. Integer `J` sums are order-free, and the
  choice after the join is today's code.
- `trial_64()`'s options are coded in the same order from the same snapshot.

**Expected:**
- CPU: +0.5 to 1% (fewer memo and table hits across quarters; task overhead).
- Wall: a 64x64's serial work goes from option 0 + `p` + options + final, to option 0 + max(options, `p` / about 3)
  + final. After R2 that is about -50% of the rows' latency (md: 16 + 81 + 136 → 16 + 81 + about 15 on the profile's
  scale). Frames whose rows outlast the RD pass (most of them, 1.4) gain most of that. **Encode wall -15 to -35%**,
  sized by r3's 0b at step 0.

**Effort:** 2.5 days (W1a 1.5, W1b 1).

**Risk:**
- The thread locals (above); any other thread local the trees read must be found first. Step 0's grep list:
  quant.cpp:41-42; rd_pass.cpp:98 and 172 (stats and memo, per task by design).
- Oversubscription while leaves are coded (many coders and an RD pass at once): the tasks only use idle pool threads
  or run inline, so the worst case is today's speed.
- Fewer CPUs (BD runs pinned to 24): smaller gain, same bytes.

**Test:**
- The common set, then a unit test: one superblock's `rd_pass_alt()` with the split on and off (`CELV2_P_SPLIT=0`),
  the same tree, blocks and `J`, at `--rd-zero 0` and `1`, both `--tune`s.
- md and yo with `CELV2_P_SPLIT=0/1` and `CELV2_TRIAL_VERIFY=1` once.
- `CELV2_P_SPLIT=2`: the same tasks run inline on the calling thread, in order (the pool's size is
  `hardware_concurrency()`, so this is how a starved pool is tested); and a `--threads 1` run (the coder's rows
  serial).

### C4: luma `predict()` in 16 bits

**Where:** `predict()` (rd_pass.cpp:325), every inter trial of every tree.
- md: 242 M calls, 7% of the trees, about 70 CPU-s (about 55 after R).
- yo: 575 M calls, 11.3%, about 194 CPU-s.
- Its horizontal pass widens bytes to int32 and multiplies with `_mm256_mullo_epi32` (10-cycle latency, half rate),
  8 samples a step.
- Blocks not 8 wide (4xN) run scalar.

**The change:** `predict_chroma()`'s scheme (rd_pass.cpp:391):
- horizontal sums in int16 less 16384, 16 samples a step (`_mm256_mullo_epi16` on taps 1-6, or `maddubs` pairs);
- vertical by `_mm256_madd_epi16` pairs plus 16384 x 128 and the rounding, `>> 14`, saturating packs;
- 4-wide blocks as `predict_chroma()`'s `w == 4` path;
- whole-pel MVs (fx = fy = 0) as a copy.

**Why the bytes stay the same:**
- Integer sums with the same taps and the same single rounding. The ranges are the ones `check_chroma_kernels()`
  checks (taps 0 and 7 zero, each kernel sums to 128, a row's sum less 16384 inside int16), extended to
  `celv2::subpel_tap()`'s quarter-pel table by a once-a-process check of its own.
- `check_predict_chroma()` already pins `predict()` to `predict_chroma()` at quarter phases.
- The new kernel is checked against the old one kept as `predict_ref()`.

**Expected:** `predict()` 2-2.5x faster. CPU md -2.5 to -3%, yo -4 to -5%. Wall small (`p` and `q` trials).

**Effort:** 0.75 day. **Risk:** low (integers, an exhaustive phase test).

**Test:**
- Common set.
- Unit: `predict()` against `predict_ref()` for all 16 quarter phases, every block size 4-64, inside and at all four
  plane edges, random planes.

### C2: the TCQ cost kernel

**Where:** `rdi::quant_cost()` → `tcq_vec()` + `sums()` (rd_int.cpp:535, 612), every uncached `tx_cost()`, luma and
chroma.
- 12.1% of the trees, about 120 CPU-s md, 20 M calls, about 6 us each.
- yo: quantization self 393 CPU-s, 20% of all, its blocks smaller and more numerous.
- R leaves it whole (the memo already served the repeats), so after R it is about 23% of the trees (md).

Per coefficient today:
- `cands_of()` is scalar and branchy: two `div2()`, up to 6 candidates, parity branches the predictor cannot learn,
  `lb512()` through a function-static table (a guard check each call).
- Then 6 `_mm256_setr_epi64x` builds feed the vector Viterbi.
- `rd_zero`'s start test extracts lanes.
- `sums()` walks the path scalar and squares all n coefficients in int64, scalar.

**The change:**

1. **A pre-pass over scan positions eob-1..0, 4 coefficients a step in int64 lanes.** It writes per position the
   per-state vectors the Viterbi reads:
   - `(ec[0][0], ec[0][0], ec[1][0], ec[1][0])` and the same for `ec[*][1]`, `oc`;
   - the levels' vectors.
   - Candidates and the skip rules (`l == 0 && last`, `k == 2 && base == 0`, `l == prev`, the even/odd slots in
     order) become masks.
   - `e * e` by `_mm256_mul_epi32` (`|e| < 2^25`). `lam * lb512(l)` by `_mm256_mul_epu32` (both under 2^32) after a
     gather of the 4,096-entry table, hoisted out of the function-static.
   - A lane with a level of 4,096 or more (`lb512_of()`'s slow path) goes scalar.
2. **The Viterbi loop:** loads instead of `setr`, the same compare-and-blend order.
3. **`rd_zero`'s start test:** the per-position `X >= first` mask and `eb[c + 1]` precomputed.
4. **`sums()`:**
   - the e2 loop in int64 vectors (an integer sum, order-free);
   - `dq` built only along `end`;
   - `std::fill`s limited to n.
5. **The coder's double TCQ** (quant.cpp `tcq_levels()` / its cost twin, and `real_trellis.cpp` where step 0 shows a
   share) takes the same pre-pass in `__m256d`: the same IEEE operations, in the same order per element, no FMA
   (`/fp:precise`, intrinsics written as mul then add). Optional, sized by step 0: md about 31 CPU-s under
   `trial_64` and the coder, all on the rows.

**Why the bytes stay the same:**
- Every value is the integer (or double) the scalar code computes from the same inputs. Only where the values are
  computed moves (before the loop).
- The Viterbi's compares and blends are today's, in today's order, so ties resolve as now.
- `tcq_ref()` (rd_int.cpp:471) is the scalar reference, and `tcq_vec_matches_ref` (test_rd_int.cpp:144) already
  compares them.

**Expected:** the kernel 1.7-2.2x (the pre-pass removes the mispredicts and the scalar candidate work, about two
thirds of the loop today).
- CPU md -4 to -6%, yo -8 to -11% of today's.
- After R that is 12-15% of what is left (md).
- Wall: `p`'s and the coder's TCQ are on the rows: -1 to -3%.

**Effort:** 2.5 days (1.5 integer, 1 the coder's double one).

**Risk:** medium.
- The skip rules' masks (the `prev` dedupe, the even slot order): an exhaustive check over X in [0, 2^24) per
  qindex sample against `cands_of()`.
- Lanes past `eob`.

**Test:**
- Common set.
- Unit:
  - `tcq_vec_matches_ref` extended to every TX size, every qindex step of 5, `rd_zero` 0/1, and coefficients from a
    `CELV2_TX_DUMP` of md and yo;
  - `quant_cost()` against a kept scalar `quant_cost_ref()` field by field (d, bits, levels, dq);
  - the candidate pre-pass against `cands_of()` for all X below 2^24 at 6 qindexes.
- Speed: `tools/c17/c17_tcq.cpp` on the dumps, before and after.

### C1: an intra block's chroma DC and CfL once per block

**Where:** `intra_chroma()` (R1: `uv_rec()`), called once per intra trial.
- With `--rd-intra` the main tree tries 13 modes a block. Each recomputes, for both planes: DC's prediction and
  residual; the memo lookups of DC's and CfL's transforms (hits, about 90 ns each plus the hash); CfL's luma average,
  mean, fit (double loops through the clamped `Plane::at()`), and per-sample `std::lround`; CfL's prediction and
  residual.
- None of that depends on the luma mode. Only the direction candidate does.
- After R the main tree, `i` (64) and key frames still do it 13 times (R hits only across trees).
- Chroma is 38% of md's CPU and intra trials are 65% of the trees.

**The change:**
- `Pass` holds a small per-superblock cache by block index b (`kSbBlocks` entries, a generation counter, no clearing
  cost). It stores DC's two `Cost`s (before `uv_scaled()`), CfL's alphas, side, "absent" flag and two `Cost`s.
- `uv_rec()` fills it on a block's first trial and reads it on the next 12. The direction candidate is computed as
  now.
- `uv_pick()` is unchanged.
- Off under `--psy-*` as R and the memo are.
- W1's per-task `Pass` copies each have their own.

**Why the bytes stay the same:**
- DC's and CfL's costs read only the source planes, the block's geometry and the superblock's parameters, all fixed
  within a tree.
- The cached `Cost`s are the very integers the first computation returned, and `uv_pick()`'s `take()` order (DC,
  direction, CfL) is unchanged.
- R2's compact layout already stores "chroma DC and CfL once per block" for the same reason (the RD spec, section 3).

**Expected:** about 40 CPU-s md after R (DC and CfL about 60% of an intra trial's chroma, 12 of 13 trials): -3 to -4%
of today's. Before R it would be -15%; R takes most of that first. Wall: the key frame's RD pass, which every frame
waits on: -1 to -2%.

**Effort:** 1 day. **Risk:** low.

**Test:**
- Common set.
- Unit: one superblock's main tree with the cache on and off (`CELV2_UV_BLOCK=0`), the same tree and `J`, a key frame
  and an inter frame, both `--tune`s.

### C6: the transform memo's hash in 4 lanes

**Where:** `tx_cost()`'s `res_hash()` and lookup (rd_pass.cpp:226-262).
- 1,129 M calls md, 10% of the trees, about 100 CPU-s today.
- After R about a third of the calls stay (R's hits skip `tx_cost()`).
- `res_hash()` is one serial multiply-xorshift chain, 8 bytes a step: latency bound.

**The change:**
- 4 independent lanes (one `__m256i` of 4 x 64 bits, 32 bytes a step), folded at the end.
- On a key match, the first row is compared before `memcmp` of the rest.

**Why the bytes stay the same:** the hash only picks the slot. A hit still needs the size, qindex, TCQ, plane and the
whole residual equal (`memcmp`), so a different hash function changes which slot holds what, never a returned cost.

**Expected:** hash 3-4x. -1 to -2% after R.

**Effort:** 0.5 day. **Risk:** low.

**Test:** common set; the memo's hit count (`CELV2_RD_STATS`) within 0.1% of before (the slot layout changes; the
table is the same size).

### C7: the profiler's scopes cost nothing when off

**Where:** `HotScope`, `RdTimer`, `StageScope` (profile.cpp:111, 322). Their constructors and destructors are out of
line: a call, a function-static guard and a thread-local test each, several per `tx_cost()` (1.1 G calls md) and per
trial.

**The change:** an `inline` test of a plain global flag set once at start in the header, so the off path is a load and
a branch the compiler hoists. The on path is unchanged.

**Why the bytes stay the same:** no encoder value is read or written.

**Expected:** -0.5 to -1.5% (estimate: about 5 G calls at 2-3 ns). Step 0 measures it with an A/B pair before
committing.

**Effort:** 0.25 day. **Risk:** none for bytes; the profile's output must stay the same (a run with
`CELV2_PROFILE=1`).

### C5: the trees' own overhead

**Where:** the 11.7% of the trees outside `intra_cost()` and `inter_cost()`, about 117 CPU-s md. R does not touch it:
every tree still recurses and dedupes. Known parts:
- `BlockDecision tried[594]` in `block()` (rd_pass.cpp:952): default member initializers, about 9.5 KB written per
  `block()` call with an inter candidate, though at most n entries are read.
- The duplicate scans `std::any_of(tried, tried + n, same)`: `q`'s 8 neighbours of each single scan up to about 90
  entries each, quadratic.
- `square()`'s `std::vector`s (`pool`, `qt[4]`, `qb[4]`, the inserts) allocate on the heap per node.
- `split_chroma()` and the side prices sit here too; step 0's parts split them out first.

**The change:**
- `tried` as an uninitialized buffer (`std::array` of a trivially constructible twin, or the entries written before
  read).
- The scan through a small open-addressed set keyed by the 5 compared fields, beside the array that keeps the order.
- The vectors as fixed arrays: `pool` at most 10; the subtree buffers in a per-thread arena reset per tree.

**Why the bytes stay the same:**
- The set answers exactly "is there an earlier entry with the same fields", `same()`'s test.
- The order of trials (and with it `score()`'s index `k`, which the GPU slots and the verify path read) is unchanged.
- The tree buffers hold the same parts in the same order.

**Expected:** -2 to -4% (step 0 first: if `split_chroma()` is most of the 117 s, it goes into R1's table, which the
RD spec already keys).

**Effort:** 1 day. **Risk:** low; `CELV2_RD_VERIFY`'s slot order is the check that the trial order did not move.

**Test:** common set; `CELV2_TEST_RD_SLOTS=1` and `CELV2_RD_VERIFY=1` runs (they throw if a block's trial count or
order changes).

### C3: intra prediction by rows

**Where:** `intra_pred_block()` (intra_block.h), luma and chroma, all scalar per sample:
- Smooth divides by `den = w + h + 2` per sample;
- SmoothV and SmoothH by h and w;
- the directional modes clamp per sample.

Luma prediction + residual is 14.4% of the trees today (144 CPU-s md), about 30 after R, plus chroma's direction
and DC predictions.

**The change:**
- Rows of 8 or 16 in AVX2.
- Divisions by the exact multiply-shift reciprocal of each divisor; numerators are bounded by 255 x (2w + 2h), so a
  32-bit reciprocal with a proven exact range is enough, as `Q::div2()` does (rd_int.cpp:39).
- For angles below 90 and above 180, `pos` depends on the row (column) only, so a row is a linear blend of a
  contiguous edge slice; mixed angles keep per-sample selection by blend.
- DC, V and H as fills.

**Why the bytes stay the same:** integer arithmetic with the same rounding, the reciprocal exact over the proven range
(a test sweeps every numerator for every divisor that occurs).

**Expected:** predictions 3-5x faster. -2 to -3% of today's after R. The key frame's RD pass (5,525 trials a
superblock, all intra) gains most: wall about -1%.

**Effort:** 1.5 days. **Risk:** low-medium (the directional edge cases).

**Test:**
- Common set.
- Unit: every mode, every size 4-64 (luma) and 4-32 (chroma), at the frame's corners and edges, against today's
  function kept as `intra_pred_block_ref()`; `test_gpu_intra` stays as the GPU's agreement check.

### W2: the next leaf frame's decision while this one's RD pass finishes

**Where:** `Pipeline::code_group()` (pipeline.cpp:520-560).
- It launches leaf i, then `collector.get()` waits for leaf i's whole RD pass before leaf i+1 is launched. Leaves
  depend on none of each other (only the last keeps a slot, and no leaf refers to another).
- At each leaf's tail the RD pass's 44 threads drain; the GPU engine idles until the next launch.

**The change:** launch and `prepare()` leaf i+1 once leaf i's engine rows are all collected (not its CPU RD pass), so
two RD passes overlap for one tail.

**Why the bytes stay the same:**
- A leaf's decisions read only its source, its references (all coded before the group), its own parameters and side
  prices (taken per frame before launch).
- The GPU share and FS auto choose by timing, but by the C17 rule they give the same integers either way.

**Expected:** 0 to -5% wall; only if r3's 0c shows idle CPUs during the leaves. **Effort:** 1.5 days. **Risk:**
medium: the engine's per-frame state (`launch()`, `prepare()`), memory for two RD passes' slots.

**Test:** common set plus `--workers 1` with `--parallel-b 0/1` (the same bytes).

## 3. The byte rule's tests (every step)

1. **md and yo 33f q130** (`--refs 7 --workers auto`, md with `--tune animation`): md5 equal to the default at the
   base commit (11-23: md d96fcf38…, yo 58fcd4c9…; re-taken there).
2. **All 8 sources q130, 33f:** `g_ab`, `g_air`, `g_am30`, `g_ck`, `g_cr`, `g_md`, `g_pa`, `g_yo` (anime ones with
   `--tune animation`, as the BD runs take them); md5 equal to the base's.
3. **Determinism:** `--workers 1`, `2` and `auto`, three runs each, md and yo: one md5 per source across all nine.
4. **Full ctest.**
5. The item's own unit test. For threading items (W1, W2), also a run with the split off, one with its tasks inline
   (`CELV2_P_SPLIT=2`), and one at `--threads 1`.

## 4. Steps (each one commit; its test of section 3, then the md and yo md5s)

| Step | What | Test | Time |
|---|---|---|---|
| 0 | `CELV2_RD_TIMES` parts for `split_chroma()`, the intra chroma candidates, CfL's fit, `block()`'s scans and side prices, `square()`'s own; C7's A/B; read r3's 0b/0c (frame wall, rows vs RD done, CPUs busy during hidden frames and leaves) and size W1/W2 | md5s unchanged with the parts on and off | half a day + 2 short runs |
| 1 | W1a: thread-local carry guard, `p`'s quarters in parallel, `CELV2_P_SPLIT` | W1's | 1.5 days |
| 2 | W1b: `ThreadPool::spawn()` / `join()`, `p` beside the trial encodes | W1's; `CELV2_P_SPLIT=2`; `--threads 1` | 1 day |
| 3 | C4: `predict()` in 16 bits, `predict_ref()` kept for the test | C4's | 0.75 day |
| 4 | C2a: the integer TCQ's pre-pass, Viterbi loads, `sums()` in vectors | C2's; `c17_tcq` before/after | 1.5 days |
| 5 | C1: chroma DC and CfL once per block | C1's | 1 day |
| 6 | C6: the 4-lane hash | C6's | 0.5 day |
| 7 | C7: inline off-path of the scopes (if step 0's A/B showed it) | profile output unchanged | 0.25 day |
| 8 | C5: `tried`, its set, the trees' buffers (after step 0's split) | C5's | 1 day |
| 9 | C3: intra prediction by rows | C3's | 1.5 days |
| 10 | C2b: the coder's double TCQ pre-pass (if step 0 shows its share at 2% or more) | C2's double twin | 1 day |
| 11 | W2 (only if 0c shows idle CPUs during the leaves) | W2's | 1.5 days |
| 12 | Speed pairs against the base, machine alone, md/yo 33f x3 and md 120f, on the user's go | - | runs |

Each step is measured (md 33f CPU and wall, alone or as a pair under the same load) before the next. An item that
saves under 0.5% after its step is reverted, not kept as complexity.

## 5. Looked at and left out

| What | Why |
|---|---|
| In-loop filters and their searches (deblock, CDEF, CCSO, LR) | 1% of CPU (md 12 CPU-s); filter wall 51-124 ms of a 10-14 s frame |
| Entropy (range) coding, the y4m reader, TPL, analysis | under 0.2% together |
| `fwd_dct()` | already AVX2 / AVX-512 Lee. md 11 CPU-s; yo 143 (7%, 305 M calls). A candidate after the above if yo's share holds on the machine alone (it is float: any change must keep each operation's order, so the gain is in call overhead, not arithmetic) |
| The trial encodes of `trial_64()` in parallel | each option writes the frame's reconstruction, the mode grid and the CDFs in the same 64x64; parallel copies of AVM's state are not cheap. W1b hides `p` behind them instead |
| Frames overlapped by rows (x264-style frame threads) | references are filtered whole-frame at the end (`end_frame()`), and CDFs carry across frames: a restructure, not an item |
| The wavefront's lag, more tiles | set by AV2's dependencies; more tiles change bytes |
| `full_search()` on the CPU under FS auto | the GPU's (t14) and G-area; it ran on the CPU here only because the GPU was shared |
| AVX-512 kernels | AVX2 is the baseline (the 11-21 rule); an AVX-512 variant of C2 or C4 can follow as its own commit if wanted |

## 6. Risks

| Risk | Answer |
|---|---|
| A thread local read by the costs but not carried into a task (W1) | the carry guard; `--rd-zero 0/1` in the unit test; a grep list at step 0; the md5s |
| R1/R2 not merged when this starts | W1a's per-task `TrialTable` and C1's per-block cache are written against R1's `uv_rec()`; without R, C1 applies to `intra_chroma()` directly and saves more |
| G1 moves the main tree's chroma to the GPU | C1 then applies where the CPU still scores (`i`, key frames, `w`/`q`/`p` misses); C2, C4, C6 stay CPU-wide |
| Estimates from loaded runs | CPU shares hold under load; wall estimates wait for r3 (step 0) |
| Small gains kept as complexity | step 12's pairs; under 0.5% is reverted |

## Asked (the safest reading holds meanwhile)

- **Base:** designed on `feat/intra-rd` with R1/R2 merged (they were being merged). If the merge waits, steps 1-2
  proceed without the per-task `TrialTable`.
- **Wall from loaded runs:** the 11-23 runs shared the machine and the GPU with up to 16 other processes, so wall is
  estimated from the profile's structure and speed1122. W1's -15 to -35% is sized again from r3 at step 0.
- **CPU limit during BD runs (upper 24):** W1 uses idle pool threads. Pinned to 24 CPUs it gains less, with the same
  bytes.
- **AVX-512:** left out (AVX2 baseline). Say if a dispatched AVX-512 C2/C4 is wanted as a later commit.

# CelV2's RD work: trial reuse across the trees, then the GPU (design, 2026-11-23)

Requested 11-23: 「GPU高速化の設計を依頼」. This is the next speed lever after kind w's full search, which went on the GPU
in t14 and is merged with `CELV2_FS_GPU=auto`. Design only.

## Summary

**The order:**

1. **R, exact, CPU only.** Each trial's raw costs are kept once per superblock, and every tree reads them.
   - Kind `l` re-scores exactly the main pass's trials. Most of `w`, `q` and `p` do too.
   - **About -38 to -45% of today's CPU, with the same bytes** (step 0a's counts with the 11-22 profile, section 7).
     R1, for `w`, `q` and `l`, is about -31 to -36%. R2, for `p`, is about -7 to -9%.
   - `p` runs in the coder's rows, which are the frame's critical path, so R2 is the one item here likely to move the
     wall.
   - R2 keeps a compact table of the main tree alone, under a byte budget: about 150-230 KB a superblock
     (section 3).
2. **G1, chroma kernels on the GPU.** The C17 kernels gain chroma (the peer's item 3). Then the share runs with
   `--rd-chroma` on (item 1), and writes raw parts that R's table reads, not a J.
   - **About -10 to -13% of today's CPU, wall about 0-5%.**
3. **G2, the new trials of `w` and `q` on the GPU** (item 2, the part that can move). `l` needs no GPU after R. `p`'s
   stack trials need the coder's motion field, so they stay on the CPU.
   - **About -12 to -18%.**
4. **Item 4, overlap:** not designed here. Step 0 shows the machine uses 12-20 of 48 CPUs, so the wall is bound by
   dependencies, not by CPU. What to overlap, frames or chunks, is step 0's answer (section 7).

**Why R first:**

- It is the largest item and is exact.
- It runs on every machine (no GPU, the B50).
- It touches `p`, which sits on the coder's critical path.
- It changes what G1 must return: raw costs, not J. G1 is designed to match from the start.

R's figures combine step 0a's trial counts (11-23) with the 11-22 profile. Everything else is still from the profile
alone.

## 1. Where the CPU goes (the default after the t14 merge)

**Source:** `celv2-bench\speed1122\prof_md.err`. defB (9f8b8c0), md 33f q130, `CELV2_PROFILE=1`, under load.
**Corrections:**
- The profile's own cost: about 89 s under chroma and 18 s under transforms and quantization.
- `full_search()` on the CPU: about 150 s. On the default it now runs on the GPU (fs → fsgpu: -140 CPU-s on md).

That leaves **about 1,090 CPU-s for md 33f.** Shares of that:

| Part | Incl. CPU-s | Share | Note |
|---|---|---|---|
| `q` tree | about 250 | 23% | the main pass's trials plus 8 quarter-pel neighbours of each single |
| `l` tree (2 weights) | about 232 | 21% | **the main pass's trials, scored again twice**: its transforms read 0.26 s and its quantization 4.5 s (all from the memo), so the rest is prediction, residuals, hashing, chroma and CfL |
| `p` tree (in the coder) | about 209 | 19% | main trials plus the stack's (at most 2 per reference) |
| RD pass, the main tree | about 147 | 13.5% | the C17 share's target |
| `w` tree, without the search | about 117 | 11% | main trials plus at most 7 per-reference singles |
| `trial_64()` (in the coder) | about 75 | 7% | the coder's trial encodes |
| `i` (64) | about 37 | 3% | |
| Chroma, inside all of the above | about 451 | 41% | 309 M hot calls: `predict_chroma()`, residuals, `residual_cost()` at chroma sizes, `intra_chroma()`'s 3 candidates and CfL fit |

**The wall:**
- CPU over wall is 1202 / 60.0 = 20 CPUs busy (defB) and 485 / 39.8 = 12 (fsgpu) of 48. **Most of the machine idles.**
- The GPU search saved 22% of CPU but 5% of wall. defB → fs (other defaults) cut 48% of CPU and 30% of wall.
- What lies on the critical path matters more than the sum.
- Under load, the RD pass is done at 3.7 s of a 10.3 s frame. The coder's rows, holding `p` and `trial_64()`, take
  the rest. Step 0 measures the idle machine's version.

## 2. The items, with what each can save

| Item | Exact? | CPU (of the 1,090) | Wall (estimate) | Cost to build |
|---|---|---|---|---|
| **R**, trial reuse across trees | yes | `l` -18 to -19%, `q` -6 to -10%, `p` -7 to -9%, `w` -7 to -8%: **-38 to -45%** (section 7's counts) | -10 to -20% (`p` in the coder's rows; 0b unmeasured) | 1-2 days |
| **G1**, chroma in C17's kernels, share with `--rd-chroma` | yes (C17's rule) | the main tree's 13.5%, less what the CPU keeps (choices, sides, verify): **-10 to -13%** | 0-5% (collect is not the long pole) | 4-6 days |
| **G2**, `w`'s and `q`'s new trials on the GPU (after R) | yes | `q`'s new neighbours about 15%, `w`'s singles about 2%: **-12 to -18%** | 0-5% | 3-4 days after G1 |
| Item 4, overlap or more frames in flight | yes | 0 | up to the idle CPUs; step 0 decides | separate design |
| Cut hopeless trees early | **no** (BD cell) | large: `q` is coded in 10% of its offers, `p` 14%, `l` 12.5%, `w` 3.9% (11-18's S0) | large | belongs to the presets |

**After R, G1 and G2:** about 35-45% of today's CPU is left. That is `p`'s stack trials, `trial_64()`, the sides
and the trees' recursion, the coder and the filters.

The 11-18 payback design's S2 (a chroma prediction memo) is a subset of R. R replaces it.

## 3. R: each trial's raw costs, kept per superblock

### What a trial is, and why its costs repeat

A trial is identified by the block, the qindex and what is tried:

- **Block:** b, plus the geometry `sb_block_geom()` gives it. The superblock's position is fixed.
- **qindex:** the superblock's (`sb_dq`), the same for the main tree and `p`.
- **What is tried:** an intra mode, or an inter `BlockDecision` (ref, mv, ref2, mv2). These are the fields `same()`
  compares in `block()`, rd_pass.cpp:955.

Prediction, residual and transforms do not read λ. `tx_cost()` reads only qindex, TCQ and plane, which is why the
memo, rd_pass.cpp:246, keys on nothing else. λ enters at four places:

1. `residual_cost()`'s 64-size choice: whole, or the 32x32 parts (rd_pass.cpp:525).
2. `uv_scaled()`: `lam_uv / lam`.
3. `intra_chroma()`'s choice among DC, the luma direction and CfL (by `c.j(lam)` plus the side).
4. `score()`'s J and the sides.

`l` changes λ (bit weight) and the block bits. `w`, `q` and `p` add trials but use the same λ as the main tree.

### The record

Kept by the main tree's `score()` calls, in a per-superblock table:

| Field | When | Bytes |
|---|---|---|
| key: b, kind (intra mode, or the 5 decision fields) | always | 16 |
| luma `Cost` whole | always | 16 |
| luma `Cost` of the 32x32 parts | 64-wide or 64-high blocks; summed in `residual_cost()`'s order, the early stop removed (the sum's value is order-free; the stop is λ's) | 16 |
| chroma, inter: `Cost` per plane before `uv_scaled()` | `p.chroma` and min(w, h) ≥ 8 | 32 |
| chroma, intra: per plane the DC, the direction and CfL `Cost` before `uv_scaled()`; CfL's side (alphas from the source, λ-free); a flag if CfL is absent (both alphas 0) | `p.uv` and min(w, h) ≥ 8 | 100 |

The 8x4/4x8 `split_chroma()` costs are kept the same way, keyed by the pair of decisions.

### What a tree does with a hit

- It rebuilds the trial's J exactly as the CPU does today: the same functions in the same order, with its own λ,
  `lam_uv`, sides and block bits:
  - the 64-size choice `parts.j(lam) < c.j(lam)`;
  - `uv_scaled()` per plane;
  - `intra_chroma()`'s `take()` order: DC, direction, CfL;
  - then `score()`'s `j(lam, side)`.
- No prediction, residual, hash or CfL fit runs.
- A miss computes the trial as today and adds it, so `w`'s, `q`'s and `p`'s own trials serve later trees.

### Where it lives

- **`w`, `q`, `l`:** the same thread and superblock, right after the main tree (`rd_pass_sb()`), so a thread-local
  table like `TxMemo`, cleared per superblock.
- **`w`, `q`, `l` memory:** step 0e measured 553 KB a superblock (md), 844 KB (yo), 1.2 MB at most, times the
  threads. Fine as it is.
- **`p`:** it runs later, in the coder's `trial_64()` (`rd_pass_alt()`, encoder.cpp:2210), so its table must
  outlive `rd_pass_sb()`. Step 0e showed the R1 table frozen as it stands is 280-430 MB a 1080p frame, about
  0.85-1.3 GB with 3 frames in flight, and 4.5-6.9 GB a frame at 8K. My first estimate was 10-15 times too small.
  R2 therefore keeps a separate, smaller table:

**R2's table (revised 11-23 after 0e):**

1. **The main tree's trials only.** `i`, `w`, `q` and `l` would add few hits for `p`:
   - md: 49.2% seen against 40.7% main, so +8.5 points of `p`'s trials;
   - yo: 50.1% against 47.6%, so +2.5.
   - They would cost 250-500 KB a superblock, so they are left out.
2. **Compact layout. Every `Cost` stays 16 bytes**: `d` saturates through `rdi::add()`, and no field is narrowed.
   - **Intra trials** (2132 a superblock, 164 blocks x 13 modes): a dense array per block, with no keys:
     - the 13 luma `Cost`s, plus the 64-size parts where the block is 64 wide or high;
     - **chroma DC and CfL once per block**, 2 planes each. Both read only the source (`intra_chroma()`:
       `intra_pred_block(chroma_src, …, 0)` and the source luma's means), not the luma mode;
     - CfL's side and its "alphas 0" flag;
     - the luma direction's chroma `Cost` per non-DC mode, 12 x 2 planes.
     - That is 13 x 16 + 4 x 16 + 8 + 24 x 16 = **664 bytes a block, about 109 KB a superblock** (the old record:
       about 1.7 KB a block).
   - **Inter trials** (md 512, yo 1398 a superblock): keyed by the full descriptor (b, ref, ref2, 4 MV fields),
     **compared field by field**, so a 64-bit hash only picks the slot and a collision cannot return a wrong cost.
     Per trial: key 16 + luma 16 + chroma 32 = 64 bytes, at 75% load: **md about 44 KB, yo about 119 KB**.
   - **A superblock: md about 150 KB, yo about 230 KB.** Key frames run no `p`, so they keep none.
3. **Lifetime.** Built at the end of `rd_pass_sb()` from R1's table (its main-tree part). Read-only after that, held in
   `SbDecision` as `std::shared_ptr<const PTable>`. Freed when that superblock's `trial_64()` returns. The peak is the
   superblocks collected but not yet coded.
4. **A byte budget, not a size line.** `CELV2_TRIAL_KEEP_MB`, default 256, is process-wide.
   - A superblock's table is kept only if it fits under the budget, so `p` there finds no table and computes as
     today. Exact either way.
   - It replaces the 8K line: a 1080p frame is about 77-117 MB, so 2-3 frames fit. At 8K the budget covers the
     superblocks the coder is about to reach, and the rest compute.
   - Counters under `CELV2_RD_STATS`: superblocks without a table, the peak bytes, and `p`'s hits. R2 reports them.
5. **Expected R2:** `p` about 40.7% (md) / 47.6% (yo) of its trials hit, about -7 to -9% of today's CPU at full
   coverage, less where the budget runs out.

**Off:** under `--psy-rd` / `--psy-trellis`, as the memo (their costs read the source), and with `CELV2_TRIAL_REUSE=0`.

### Same bytes, and the check

- A hit returns the very values the miss computed: integer costs, and the same double operations on the same inputs in
  the same order.
- The one reordering: the 64 parts summed without the early stop. That is integer addition, the same value.
- `CELV2_TRIAL_VERIFY=1` (tests): every hit is computed again and compared field by field. A difference throws.
- Tests:
  - a unit test: the same superblock, the tree's J with and without the table, every kind, md and yo frames, both
    chroma flags;
  - `ctest`;
  - md and yo 33f q130 md5 equal to the default's: md f65baac6…, yo 27fb5f73… (0a's runs; the a925c578… / bbfb768a…
    pair belongs to the older `fs` exe's defaults).

## 4. G1: chroma in the C17 kernels; the share with `--rd-chroma`

Today the share is off whenever `--rd-chroma` is on (pipeline.cpp:241, `!cfg_.rd_chroma`), so on the default the
GPU scores nothing. G1 lifts that one condition. The other conditions (TCQ, no psy, `CELV2_WIDE`, `--intra64-inter`,
stats) stay.

### Uploads (new)

| Buffer | 1080p | 16K |
|---|---|---|
| Source U, V (padded as the CPU's `Plane`) | 2 x 0.52 MB | 2 x 33 MB |
| Each reference's U, V; key-cached in the `RefSlot`s beside luma; no phase planes (chroma's 1/16-pel taps are computed per sample) | 7 x 1.04 MB | 7 x 66 MB |

### Kernels (rd.slang; the C17 four with chroma items)

- **`rd_list`:** in `block()`'s call order it adds, per trial with min(w, h) ≥ 8:
  - inter: 2 items, U and V of `w/2 x h/2`;
  - intra: up to 6 items: DC, the luma direction if not DC, and CfL, each for U and V.
  - The item's plane picks the transform tables and the TCQ parameters `*pu` gives (plane 1; with `X_UVPLAIN`
    no TCQ).
- **`rd_tx`:** the item's prediction by its plane:
  - inter: `predict_chroma()`'s port, AVM's two 1/16-pel tables, compound averaged, in integers;
  - intra: `intra_pred_block()` on the source's U, V, already ported for luma;
  - CfL: the source luma's 2x2 means, the alphas by `lround(8·lc/ll)`, the prediction by `lround(a·lac/8)`.
    These are double sums in the CPU's order: one invocation per block and plane, sequential, fp64, like the dropped
    energy today.
  - Then the residual, the Lee DCT and the dropped energy as luma's. Chroma sizes are 4x4 to 32x32, already in
    `kSizes`.
- **`rd_tcq`:** unchanged; it reads the item's parameters.
- **`rd_sum`:** today's output is J per slot. **New output:** per trial the record of section 3 (raw `Cost`s,
  CfL's side and flag), into a per-superblock trial table plus counts. That is R's table filled by the GPU.
  `score()` reads it through R's path, so the main tree, `w`, `q`, `l` and `p` all hit the GPU's values.
  - A trial the GPU cannot score exactly (a CfL fit past fp64's exact range, an item past the bounds) writes flag
    -2. The CPU then computes that trial, as C17's -2 slots today.

### Buffer sizes (1080p, a frame)

| Buffer | Size |
|---|---|
| Items | 606 k luma + about 1.0-1.3 M chroma (inter 2 per trial, intra up to 6; quarter the area) |
| Scratch (C17's per-size lists, coefficients) | scales with items: about 2.5x today's |
| Trial records, the readback | about 400 k trials x about 70 B = **about 28 MB a frame** (C17's J slots were 425 x 29 x 8 B = 99 KB a superblock, 50 MB a frame; the record is compacted by counts, not padded to 29) |

### GPU time

- C17's RD batch was 86 ms a 1080p frame on the 5090 at share 8 (luma only).
- Chroma adds about 60-80%, since its items are a quarter of the area but 2-3 times as many: **about 140-160 ms a
  frame**.
- Plus the engine's 47 ms and fs's 27-36 ms: **about 220-250 ms of GPU a frame.** At 3 frames in flight and about
  1.2 s of wall a frame, the 5090 stays under 60% busy.
- **The B50:** the engine alone is 445 ms a frame, so G1 is off there. `RdAuto` decides, as today.

### Same bytes

- Every value is the CPU's: integer predictions and costs, and fp64 in the CPU's order where the CPU uses double
  (`uv_scaled()` is applied on the CPU by R, so it stays out of the GPU).
- `CELV2_RD_VERIFY=1` compares every GPU record with the CPU's and throws on a difference.
- Tests: C17's `rd_*_matches_cpu` with chroma items, both GPUs and the phase layouts; md and yo md5 at shares 0 and 8
  equal to share 0.

## 5. G2: the new trials of `w` and `q` on the GPU (after R and G1)

- **`w`:** its new trials are the per-reference full-search singles. The GPU already holds them (`fs_out`, t14), and
  they are known after the fs dispatch of the row.
- **`q`:** its new trials are the 8 quarter-pel neighbours of each single trial the main tree tried. Their order is
  `block()`'s loop at rd_pass.cpp:1018.
- `rd_list` takes a kind and emits that kind's trials that are not in the main tree's list. `rd_sum` writes their
  records into the same table, so `w`'s and `q`'s `score()` calls hit.
- **Items:** about +1.5-2.5x G1's (q dominates). **GPU:** about +150-250 ms a 1080p frame on the 5090, so the
  5090 runs about 70-80% busy. `RdAuto` measures it; on the B50 it is off.
- **What does not move:**
  - `p`'s stack trials need the coder's `mvs::Grid`, so they stay on the CPU.
  - `l` needs nothing after R.
  - `trial_64()` codes, so it stays on the CPU.

## 6. The byte rule

- Every item here keeps the CPU path's bytes. R by construction; G1 and G2 by exact ports with -2 fallbacks.
- They are checked by `CELV2_TRIAL_VERIFY` / `CELV2_RD_VERIFY` in tests, and by md and yo md5 on the 5090 and the
  B50 at each step.
- An inexact form (fp32 CfL, approximate chroma filters, cutting trees) is not in these steps. If wanted, it is a BD
  cell gated on PSNR-YUV 6:1:1 and SSIMULACRA2 (mean no worse than 0%), and belongs to the presets design.

## 7. Step 0: measured before anything is built

Short runs, with the machine idle as the speed run's rules say. No runs during the user's speed windows.

| # | What | How | Decides |
|---|---|---|---|
| 0a | Trials a superblock per tree, and how many equal a main-tree trial (by R's key), split intra and inter, plus chroma calls a tree | a counting patch under `CELV2_RD_STATS` (test build), md and yo 33f | R's real share; go if ≥ 50% of `l`+`w`+`q`+`p`'s trials repeat (expected: `l` 100%) |
| 0b | The frame's wall on the idle machine: RD pass done vs coded; the coder's row times with and without `p` and `trial_64()` | `CELV2_PROFILE=1` wall lines (its CPU overhead does not touch the wall lines much), md and yo 33f | whether R's cut of `p` moves the wall; whether G1 can |
| 0c | CPUs in use over time | the speed run's CPU / wall, plus a 1 s sampler of the process's CPU | item 4's design: more frames or chunks in flight |
| 0d | GPU time a frame today: engine, fs, idle | `CELV2_VK_TIMES=2` on the 5090 and the B50 | G1's and G2's headroom |
| 0e | Trial records a superblock and their bytes | from 0a | R's memory; R2's table and budget |

The 11-18 15% rule applies to G1: if the main tree is under 15% of the CPU that is left after R, G1 waits.

### 0a and 0e, measured 11-23 (1a02028 on t17/rd-stats, `CELV2_RD_STATS`; md5s with stats on and off equal the default's: md f65baac6…, yo 27fb5f73…)

Trials per inter superblock, 33f q130. "Main" means equal to a main-tree trial by R's key.

| Tree | md trials | md main | yo trials | yo main |
|---|---|---|---|---|
| m (main) | 2644 (2132 intra, 512 inter) | - | 3530 (2132, 1398) | - |
| `w` | 3565 | 74.2% (intra 100, inter 35.7) | 4482 | 78.8% (inter 59.5) |
| `q` | 6562 | 40.3% (inter 11.6) | 12402 | 28.5% (inter 13.6) |
| `l` (both weights) | 5288 | 100% | 7060 | 100% |
| `p` | 6121 | 40.7% (seen 49.2; inter 11.7, seen 24.4) | 6985 | 47.6% (seen 50.1; inter 26.4, seen 30.0) |

- `l`+`w`+`q`+`p` pooled: md 60.7%, yo 56.4%. That is over the 50% line, so **GO**.
- `i`: 61 trials, 0%. A key-frame superblock has 5525 trials. `trial_64()` codes about 3.2 options a superblock.
- **From trials to CPU:** every intra trial matches, while most inter trials do not.
  - Section 2's R row weighs an intra trial at 1.0-1.5 inter trials (`intra_chroma()`'s 3 candidates and CfL fit
    against inter's 2 chroma planes).
  - It assumes a hit keeps about 15% of the trial's cost (sides, the choice, the lookup).
  - It applies md's 11-22 shares to both clips. yo has no profile.
- **0e, the table at the end of `rd_pass_sb()`** (main, `i`, `w`, `q`, `l`, with the first record layout):
  - md 7544 records, 553 KB a superblock; yo 13371, 844 KB; at most 1.2 MB.
  - The main tree alone: 305 / 352 KB.
  - `p`'s own misses add md 129 KB, yo 154 KB.
  - That memory is why section 3's R2 table changed.
- **Not yet measured:** 0b-0d (an idle machine), the hash table's overhead, ctest on the stats branch.

## 8. Steps (each one commit, its test, then the md and yo md5s)

| Step | What | Test | Time |
|---|---|---|---|
| 0 | Section 7 (0a's counting patch is the only code) | - | half a day + about 6 short runs |
| R1 | The table for `w`, `q`, `l` (thread-local, per superblock); `CELV2_TRIAL_REUSE`, `CELV2_TRIAL_VERIFY` | unit test; ctest; md and yo with VERIFY once | 1 day |
| R2 | `p`'s compact main-tree table through `SbDecision`, freed after `trial_64()`; `CELV2_TRIAL_KEEP_MB` (256); its counters | as R1; `CELV2_TRIAL_KEEP_MB=0` and `=1` give the same md5; a `--workers 1` run; peak bytes and tableless superblocks reported | 1 day |
| R3 | Profile and speed pairs against the merged default (alone, on the user's go) | - | runs |
| G1a | Chroma planes on the GPU; `rd_tx` for inter chroma items; `rd_sum` records | `rd_*_matches_cpu` with chroma; both GPUs | 2 days |
| G1b | Intra chroma: DC, direction, CfL (fp64, sequential); the -2 fallbacks | as G1a; ties, flat blocks, alpha 0 | 1-2 days |
| G1c | The gate: `!cfg_.rd_chroma` out of pipeline.cpp:241 once the kernels have chroma; `RdAuto` | md and yo at shares 0 and 8, VERIFY once; B50 | 1 day |
| G2 | `rd_list` per kind for `w` and `q` | as G1 | 3-4 days |

Each step is measured before the next. If R3 leaves the main tree under 15% of the CPU, G1 waits (section 7).

## 9. How this fits the speed presets (a later design)

- **R works the same in every preset**, and its share follows the trees a preset keeps. Faster presets that drop
  `--rd-intra` first lose 12 of the 13 intra trials per block. That cuts both the trees' cost and R's gain on them,
  but `l`'s full repeat stays.
- **G1's kernels already take `rd_intra`** (pipeline.cpp:274), so any preset's main tree can share.
- **G2 matters most for "max":** an AVM-style search adds trials known before coding, the kind G2 lists.
- **Cutting hopeless trees is a preset lever, not exact.** Do it after R, because R already makes `l` and most of
  `w` cheap, so what is left to cut is `q` and `p`'s new trials.

## 10. Risks

| Risk | Answer |
|---|---|
| R's CPU share below the trial share (intra matches, inter mostly not) | R1's profile against the default before R2; `l` alone is about 18-19% |
| R2's table memory (0e: 10-15x the first estimate) | main tree only, compact layout (150-230 KB a superblock), freed after `trial_64()`, the `CELV2_TRIAL_KEEP_MB` budget (miss = compute, exact) |
| CfL's double sums on the GPU: order and exactness | one invocation sequential per block and plane; -2 on anything uncertain; VERIFY |
| fp64 on the B50 (Xe2: emulated or slow) | the B50 is off for G1 by `RdAuto`; CfL items could stay -2 there |
| Wall gains small despite CPU (as fs: -22% CPU, -5% wall) | 0b first; R is chosen first partly because `p` is in the coder's rows |
| C17's share gates beyond chroma (psy, `--intra64-inter`, WIDE) | unchanged; R works under all of them except psy |
| Bytes of the "default" md5s | the default's are md f65baac6…, yo 27fb5f73… (0a, with stats on and off); re-take them if feat/intra-rd moves before R1 |

## Asked (the default holds meanwhile)

- **R before G1?** Answered 11-23: R first (「Rを優先」).
- **R2's budget `CELV2_TRIAL_KEEP_MB`:** default 256 MB, about 2-3 1080p frames of `p` tables. More RAM gives more
  hits at 4K and up.

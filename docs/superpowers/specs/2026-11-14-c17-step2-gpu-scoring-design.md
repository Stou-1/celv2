# C17 step 2: the RD pass's scoring on the GPU, bit for bit (design)

2026-11-14. The rest of step 2 of docs/superpowers/specs/2026-11-09-gpu-rd-pass-design.md (the C17 spec), after its
note "Step 2 resumed". Encoder only, no format change, **no output byte changes**: the final check of every step is
the md5 of the output against v0.3 (repo celv2-v030 at 3ab6380). There is no BD-rate gate.

**Status: design, reviewed (an Opus review and a refutation pass, folded in: "Review" at the end). Not built.**
Line numbers are those of feat/intra-rd at cbf32c2.
Amended 2026-11-14 after the review, by the user's decision: the host slots' limit is from free RAM ("Buffers"), so
16K is in; tests 5 and 6 of step 2d. That part has not been through the review.
Amended again 2026-11-14 after step 2b (646d132), by the user's decision: `rd_tcq` is the invocation form
(section 1, "Which one"); the lane form stays in the spike only.
Amended 2026-11-14 after step 2d (97545aa: the same bytes in every test, but the RD kernels took 216 ms a frame on
the 5090's S1 against the 8-12 expected): the RD work runs per group of rows, about a 1080p frame's superblocks,
not per band of 8 superblocks, and a share's rows are the frame's last ones (section 4, "Groups, batches and rows";
step 2d-2). That part is not reviewed, not built, and nothing is measured for it yet.
Amended 2026-11-15 after step 2e (bd8af33: the first auto failed its rule, the default stays share 0): auto is
redesigned, share 0 or 7 from the wait for the engine's first row ("Share and auto"; step 2f). That part is not
reviewed and not built.
Amended again 2026-11-15 after 2f's check (cc58961: frame by frame, the 5090's S1 fell at share 7 under the first
form's "median of 5 over 0.40"): the fall reads the low quarter of the last 20 samples against one limit, 0.20.
Replayed on the check's 12 lists; not yet run on new ones.

Done before this: `fwd_dct()`'s float Lee DCT on the GPU, 0 of 280 M coefficients different on the RTX 5090 and the
Arc Pro B50 (tools/c17/c17_lee.*, cbf32c2). This design covers what is left: the quantizer and its sums, the
64-point dropped energy, the predictions, and the integration into the engine and the pass.

## Decisions

- **The GPU scores, the CPU chooses.** For each trial `Pass::block()` scores with a transform, the GPU gives one
  int64: the trial's residual cost in J, `residual_cost(...).j(lam)` (rd_pass.cpp:373-386). The CPU adds the side
  bits and runs `block()` and `square()` unchanged.
- **TCQ: a Viterbi that carries its sums, no traceback.** The idea of the brief is confirmed, with two additions
  found here (the stored level is an int16; a flag for inputs past the quantizer's bounds). Two kernel forms give
  it: one state per lane with predecessors by subgroup reads (the brief's), and one invocation per transform with no
  subgroup read. Step 2b built and measured both. **`rd_tcq` is the second, one invocation per transform** (the
  user, 2026-11-14): the same on both GPUs and the faster one on the B50; the lane form stays in the spike.
- **The 64-point dropped energy: fp64 on the GPU**, three `precise` operations and a rounding by truncation. A GPU
  without `shaderFloat64` keeps the CPU.
- **Predictions on the GPU from the planes the engine already holds**: per sample, the quarter-pel phases where the
  sample's position lies inside the padded plane, the 8 x 8 taps with each tap clamped elsewhere; the 13 intra modes
  by the engine's `intra_pred()` / `dc_value()` port. Chroma (W4) stays on the CPU.
- **Trial lists are built on the GPU** from the row's `SbOut`, by a port of `block()`'s enumeration, so the RD work
  is recorded at launch with no round trip. The CPU checks each block's trial count and throws on a difference.
- **Slots:** one int64 per (superblock, block, k), k the trial's index in `block()`'s call order. -1: not scored
  (reading it throws). -2: the CPU scores this trial itself.
- **Where:** `CELV2_RD_SHARE=0..8` (eighths of the rows, the frame's last) forces a share. Without it the
  share is 0 (2e). `CELV2_RD_SHARE=auto` picks 0 or 7 per GPU from the wait for the engine's first row; step 2f
  decides whether that becomes the default. Every share gives the same bytes.
- **The RD kernels run on groups of whole rows, about 512 superblocks** (a 1080p frame is one group), a size's items
  of a group in one dispatch. A dispatch takes at least the Viterbi's serial chain however few its items, and step
  2d's bands of 8 superblocks (816 `rd_tcq` dispatches a 1080p frame) spent 20 times the spike's time on that wait.
- **The frame's slots in host memory are limited by free RAM, not by a fixed size** (the user, 2026-11-14): all
  engines' slots together take at most half of the RAM that was free before them. 16K is scored on the GPU where
  that holds.
- **`--tcq 0`, `--psy-rd`, `--psy-trellis`, any `CELV2_WIDE` switch, `--device cpu`, the oracle's builds:** the CPU,
  as today.

## The work a row, on the GPU

Four kernels, run per group of rows (section 4, "Groups, batches and rows"; step 2d ran them per band of 8
superblocks of a row), after the `finalize` of the group's last row (vk_engine.cpp:261-269):

| Kernel | A workgroup | Reads | Writes |
|---|---|---|---|
| `rd_list` | a superblock | the row's `SbOut` in `out` | the trials of each block, their count, the items by transform size, every slot = -1 |
| `rd_tx` | one item (a transform), 64 threads | source and reference planes, a trial | the coefficients, `sum r^2`, `sum c^2`, the dropped energy |
| `rd_tcq` | 64 items, one invocation each (section 1) | the coefficients, the tables | a transform's cost (d, bits, flag) |
| `rd_sum` | a superblock | the transforms' costs | the slots: whole against 32x32 parts, J |

- An **item** is one transform of one trial: the block's whole transform, or one 32x32 part of a 64-wide or -high
  block. It is self-contained: `rd_tx` predicts the item's own samples (a part's too), so no residual is stored.
- `rd_tx` and `rd_tcq` run once per transform size (12 sizes: 4x8 to 64x64, at most 2:1), every item of a dispatch
  one size, as c17_lee. Their counts come from `rd_list`: `vkCmdDispatchIndirect`, new in `vk::Context` (the
  function is not loaded today, and the argument buffer needs `VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT`, which
  `Context::buffer()` does not set: vk_context.cpp:299-300).
- `rd_list` takes an item's index by an atomic add on its size's counter n and adds one to the size's line counter
  when `index % 1024 == 0`. `rd_tx` is dispatched (1024, ceil(n / 1024), 1), an item a workgroup, item =
  1024 y + x; `rd_tcq` (16, ceil(n / 1024), 1), 64 items a workgroup. Both return at `item >= min(n, capacity)`
  (step 2d's `rd_tx` tests the capacity only: its x was n). `Context::update()` zeroes the counters before each
  group.
- Why two dimensions: a group's longest list is 1.9 M items (4x8 or 8x4: 128 a superblock x 29 x 512), and one
  dimension must take 65,535 only (step 2d's x = n held for a band's 50,328). Two take 67 M.
- The order of items in a list is free (atomic counters): each item writes only its own place.
- Each kernel's result depends only on its inputs, so the mapping of items to workgroups and threads is free. The
  step plan settles it by time stamps.

## 1. TCQ and the sums

The target is `rdi::quant_cost(coeff, dropped, t, qindex, tcq = true, rd_zero, ...)` (rd_int.cpp:654-661):
`tcq_vec()` (535-610; `tcq_ref()` 471-533 is its scalar form), then `sums()` (612-652). `rd_zero` is `g_rd_zero`
(on by default with `--tune animation`); both values are built and tested.

### The carried form

`tcq_ref()` keeps a step per position and state and walks it back; `sums()` then follows the decoder's state over
the levels. On the GPU each state carries three values along its path instead:

| Carried | Meaning | Type |
|---|---|---|
| `J` | the path's search cost, as `path[]` | int64 |
| `E` | `sum over the path's stored levels of (c - dq)^2 - c^2` | int64 |
| `B` | `eb[end] + sum of lb512(stored level)` | int32 |

At position c (reverse scan, `eob - 1` down to 0), next state `ns` takes from `self` (`next[self][0] == ns`, an even
level) or `other` (`next[other][1] == ns`, an odd one), exactly as rd_int.cpp:496-510:

- `c0 = J[self] + ec[q1][0]`, `c1 = J[self] + ec[q1][1]`, `second_even = c1 < c0`, `even = min`;
- `odd = J[other] + oc[q1]`; `take = side ? odd <= even : odd < even` (side 0: the odd level on a strict win; side 1:
  the odd level wins a tie; the second even candidate on a strict win);
- `J[ns] = min(take ? odd : even, kInfV)`, kInfV = 2^61. The comparisons use the sums before the clamp, as the CPU;
- `E` and `B` are the chosen predecessor's plus this position's term (below).

`q1 = (self & 2) ? 1 : 0` is the quantizer of both predecessors. The pairs are fixed:

| ns | 0 | 4 | 1 | 5 | 6 | 2 | 7 | 3 |
|---|---|---|---|---|---|---|---|---|
| self (even) | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| other (odd) | 1 | 0 | 3 | 2 | 5 | 4 | 7 | 6 |
| side | 0 | 1 | 0 | 1 | 0 | 1 | 0 | 1 |

**Why the carried sums are `sums()`'s.** The Viterbi's predecessor state at position c is the decoder's state there:
both start at 0 on the last coded position and move by `next[state][level & 1]`. So the quantizer `sums()` uses for a
level (rd_int.cpp:633) is the `q1` of the state the level was taken from, known when it is taken.

**A position's term**, for the candidate level `l` taken from a state of quantizer `q1` at coefficient `c` (signed):

- `l16 = (int16_t)l`: `tcq_vec()` reads the level back as `static_cast<int16_t>(step[c][s])` (rd_int.cpp:604), so a
  level above 32767 comes back truncated, and may come back negative. The stored level is
  `level = c < 0 ? -l16 : l16` (int32), and `sums()` sees `la = |level|` and the sign of `level`.
- `B += lb512(la)` (also for `la == 0`: 0.6 bits a zero inside the block).
- If `la != 0`: `v = (((2 la - q1) * dqv & 0xffffff) + 4) >> 3 >> (txs + 1)`,
  `dq = clamp(level < 0 ? -v : v, -32768, 32767)`, `E += (c - dq)^2 - c^2`. The clamp is not symmetric; the sign is
  `level`'s, which for `l16 < 0` is the opposite of `c`'s.
- A level 1 at `c == 0` happens (X = 0, quantizer Q1): `level = +1`, the term is `dq^2`. No special case.
- The search itself (`cands_of()`, rd_int.cpp:116-133) uses the true `l`: `min(candidate, maxl_tcq)`, the error
  against `(2 l - q1) dqv`, `lam_tcq * lb512(l)`; a clamped repeat and, on the last position without `rd_zero`, level
  0 are left out; a missing candidate costs kInfV.
- Levels reach 32768 only at very low qindex (dqv 40 at qindex 1: `l` up to 209715). The transition's parity is the
  true `l`'s, which is also `la`'s.

**Start.** Without `rd_zero`: `J = 0` for state 0, kInfV for the others; every state's `E = 0`, `B = eb[eob]`.

**`rd_zero`** (rd_int.cpp:512-519): every state starts at kInfV. After a position's step, when `X >= q.first`:
`s = tail + lam_tcq * eb[c + 1]`; if Q0 has a first even candidate that is not 0 and `s + ec[0][0] < J[0]`, state 0
restarts: `J[0] = s + ec[0][0]`, `E[0]` = that level's term alone, `B[0] = eb[c + 1] + lb512(la)`; the same for the
odd candidate into state 4 (`s + oc[0] < J[4]`). Then `tail = min(tail + (X^2 << 8), kInfV)`. A restart is the
traceback's kStart: the walk from position 0 stops at it, so `end = c + 1` and the sums above it are not counted.

**End.** `s` = the first least `J` (strict `<` from state 0 up). With `rd_zero`, `tail + lam_tcq * 512 < J[s]` gives
all zero. The transform's cost:

- all zero, or `eob == 0` (no `X >= q.first`): `e2 = sum c^2 + dropped`, `bits = eb[0] = 512`;
- else `e2 = sum c^2 + E[s] + dropped`, `bits = B[s]`;
- `d = e2 >= (kInf >> sh) ? kInf : e2 << sh`, `sh = 16 + 2 txs`, kInf = 2^62.

`sum c^2` is over all `min(w, 32) * min(h, 32)` coefficients (`rd_tx` sums it; it is also `dropped_energy()`'s
`kept`).

**Past the bounds: the flag.** The carried form equals the traceback whenever the winning path starts at state 0 or
at a restart, which holds whenever its `J` is below kInfV. `div2()` is exact for `x < 2^26`. So `rd_tcq` flags a
transform when any `|c| >= 2^(20 - txs)` (that is `|c| << (4 + txs) >= 2^24`, written so that 32 bits cannot wrap;
`|c|` unsigned) or when the winner's `J >= kInfV` without the all-zero result, and its trial's slot becomes -2: the
CPU scores that trial itself (`inter_cost()` / `intra_cost()`). At 8 bits neither happens (`X2 < 2^21`,
`J < 2^56`); the flag makes the rule exact instead of argued.

`tcq_vec()` and `tcq_ref()` differ in one place: `prep()` shifts and compares X in int32 (rd_int.cpp:139-141),
`tcq_ref()` in int64 (479-480). They part only at `|c| << (4 + txs) >= 2^31`, far past the flag. The target is
`quant_cost()`, which is `tcq_vec()`: tests compare (d, bits) on unflagged inputs and the flag itself on the rest.

**Probe (2026-11-14, scratch, not in the tree):** `tcq_ref()` + `sums()` and the carried form, both transliterated
to Python (identity scan), 60,000 random coefficient sets x both `rd_zero` values, qindex 0-255, every `txs`,
magnitudes at the thresholds, at the int16 level boundary, at the clamps and far past the bounds: **0 of 120,000
differ** (20,354 of them with the winner at kInfV). It compares against `tcq_ref()`; step 2a repeats it in C++
against `quant_cost()`.

### On the GPU (`rd_tcq`)

Two forms of the same reference, both built in step 2b's spike against the same test (tools/c17/c17_tcq.slang:
`tcq_inv`, `tcq_lane`). **The engine's `rd_tcq` is the invocation form** ("Which one" below).

**The invocation form:** one invocation per item, the 8 states in registers (8 x (J, E, B)), 64 items a workgroup.
`cands_of()` once a position for both quantizers. No subgroup operation, so nothing rests on how a driver maps or
reconverges lanes. Its risk is speed on the B50 (register spills are scratch there).

**The lane form** (the brief's; in the spike only, not in the engine): a workgroup of 64 = 8 items x 8 lanes; `state = lane & 7`,
`item = (tid >> 5) * 4 + (lane >> 3)`, lane = `WaveGetLaneIndex()`; full subgroups of 32 required, as `cost.slang`
(vk_kernels.cpp:129-130). A lane reads its two predecessors at `(lane & ~7) + self` and `+ other`: J and E as two
32-bit halves each, B as one: 10 reads a position. Each lane computes `cands_of()` for its own `q1`.
- **Its hazard:** a subgroup read of a lane that is not active is undefined, and without
  `VK_KHR_shader_maximal_reconvergence` Vulkan does not say which lanes are active after lanes took different
  branches or left a loop at different times. The engine enables neither that nor `SubgroupUniformControlFlow`
  (vk_context.cpp:180-197); `cost.slang`'s read after lane-dependent branches (cost.slang:73-87) rests on the two
  drivers' behaviour and its test. The c17 shaders are built with `-O3` (CMakeLists.txt:104, 118), which may
  restructure control flow.
- **So the lane form has no lane-dependent control flow around its reads:** every lane of a subgroup loops to the
  subgroup's largest `eob` (`WaveActiveMax` before the loop, where all lanes are active); a position at or past an
  item's own `eob` keeps that item's values by a select; the restarts into states 0 and 4 and the candidates' skips
  are selects, not branches.

**Which one: the invocation form** (one invocation, one transform). The user's decision, 2026-11-14, on step 2b's
measurement (646d132): both forms give 0 different results of 13.3 M on both GPUs. ms a frame, every call, no memo,
`rd_zero` 1, transform + dropped energy + Viterbi:

| | 5090 invocation | 5090 lane | B50 invocation | B50 lane |
|---|---|---|---|---|
| S1 | 8.7 | 6.5 | 43.5 | 62.2 |
| anime D | 10.1 | 9.7 | 66.0 | 142.9 |
| crowd_run | 15.4 | 14.1 | 96.1 | 213.2 |

B50 scratch: `tcq_inv` 576 B, `tcq_lane` 3,648 B.

- The lane form is faster on the 5090 (S1 by 2.2 ms a frame, 25%; anime D 4%; crowd_run 8%) and 1.4-2.2 times
  slower on the B50.
- The user takes the invocation form knowing the 2 ms on the 5090's S1: it is steady across both GPUs, the faster
  one on the B50, and rests on no subgroup behaviour of a driver. This is the user's decision, not a reading of the
  10% rule this section had before the measurement (the lane form more than 10% faster on the 5090's S1 and anime D
  ).
- The lane form is not built into the engine in step 2d: one `rd_tcq` kernel, no switch between forms. It stays in
  c17_tcq.slang with its test, and its rule above (no lane-dependent control flow around the reads) stays with it.

Integer division by `2 dqv` (the CPU's multiply is exact below 2^26, where the flag stops). Step 0b's naive
Viterbi took 7.3 / 31.4 ms a frame (S1 / anime D, 5090), the Viterbi alone.

### Tables (made on the CPU, uploaded once per engine)

- `lb512(l)` for `l = 0 .. 209715` (the largest `maxl_tcq`: qindex 1, dqv 40), int32, 0.84 MB:
  `bits512(coeff_level_bits(l))` as rd_int.cpp:42-52, so the shader computes no log2.
- `eb[0..1024]` (rd_int.cpp:55-63).
- Per qindex 0..255: `dqv`, `maxl_tcq`, `lam_tcq`, `first` from `q_of()` (rd_int.cpp:65-85), exported by a new
  function of rd_int.h.
- `get_scan(t, DCT_DCT)->scan` for the 12 sizes. The end of block is `max(c + 1)` over scan indices with
  `X[scan[c]] >= first`, the same number as `prep()`'s by `iscan`.

### Proof

- A scalar C++ form of the carried Viterbi next to `tcq_ref()` (`rdi::quant_cost_carried()`), the shader's
  reference: equal to `quant_cost()` in (d, bits) on every record of the three dumps, `rd_zero` on and off, and on
  synthetic sets (each tie rule on both sides, the second even candidate, levels at 32767 / 32768 / 65536 at qindex
  1-2, `c == 0` with level 1, the dq clamp on both signs, `eob` 0 and 1, an all-zero win and an exact tie with it, a
  winner at kInfV).
- The kernel against it on the dumps and on the same synthetic sets (uploaded as coefficients; 8-bit dumps never
  reach the int16 levels, a winner at kInfV or the flag), the flag bit compared too, both GPUs: step 2b.

## 2. The 64-point dropped energy

`dropped_energy()` (rd_pass.cpp:268-276): `all = sum r^2`, `kept = sum c^2` (int64, exact),
`max(0, llround((double)all * scale * scale - (double)kept))`, for 64x64, 64x32 and 32x64 only.

**On the GPU, in fp64**, in `rd_tx`'s thread 0 after the two sums:

```
precise double a = double(all) * scale;     // all < 2^28, kept < 2^53: the conversions are exact
precise double b = a * scale;
precise double x = b - double(kept);
dropped = x < 0.5 ? 0 : int64(x) + ((x - double(int64(x))) >= 0.5 ? 1 : 0);
```

- `scale` is `p.scale[t]` as its 64 bits, per size, in the frame's parameters.
- `llround` rounds half away from zero; for `x >= 0.5` that is the truncation plus one when the fraction is at
  least 0.5, and the fraction `x - trunc(x)` is exact. Everything below 0.5 gives 0 after the `max`.
- The CPU does not fuse the multiply and the subtraction: MSVC under `/fp:precise` (CMakeLists.txt:7-8). `precise`
  keeps the GPU from it.
- No denormal can arise (the RTX 5090 flushes fp64 denormals): `all` and `kept` are integers, `scale` is a normal
  number, and `x` is used only at 0.5 and above.
- `vk_context.cpp:190` enables `shaderInt64` only. New: query `shaderFloat64` and enable it where present;
  `Context::has_fp64()`. The RD kernels are built only then.

**Why not on the CPU from returned sums:** the slot's whole-against-parts choice needs the whole transform's `d`, so
the CPU would have to finish and choose every 64-point trial itself, with wider slots. Three fp64 operations per
64-point transform cost nothing next to that.

**Proof:** in step 2b the kernel's `d` of every 64-point record of the dumps equals the CPU's on both GPUs (a fused
or misrounded product shows about once per 4000 transforms: the product's last bit decides only near a half). Also a
CPU test that `dropped_energy()` equals the same four lines with `volatile` intermediates on random inputs, so the
reference itself is pinned.

**Rounding mode.** Vulkan calls add, subtract and multiply "correctly rounded" but leaves the direction to the
implementation unless the module declares `RoundingModeRTE`. The Lee spike shows both GPUs round to nearest in fp32.
Where the device reports `shaderRoundingModeRTEFloat32` / `Float64` and Slang can emit the execution mode, declare
it; otherwise the tests of 2b and the md5 runs are the guard. Open question 5.

## 3. Predictions and the residual

`rd_tx` computes, per item, what `inter_cost()` / `intra_cost()` hand to `tx_cost()`: `src - pred` over the item's
w x h samples (`block_residual()`, residual.h: the source through the clamped accessor), then c17_lee's transform.

**Planes.** Source: the launch's `cs.p.plane[0]`. References: `used[ri]->p.plane[0]`, index for index the `refs` the
pass gets. Both hold the bytes of `Frame420::y` with the padded size, as the pass's `Plane`s (rd_pass.cpp:907-909).

**Inter** (`predict()`, rd_pass.cpp:312-369). With `ix = x + (qx >> 2)`, `iy = y + (qy >> 2)`, `fx = qx & 3`,
`fy = qy & 3`, sample (i, j) is

`clamp((sum_k ty[k] * sum_m tx[m] * P(clampY(iy + i + k - 3), clampX(ix + j + m - 3)) + 8192) >> 14, 0, 255)`

- that is `subpel_px()` at (iy + i, ix + j) with every tap clamped: `predict()`'s separable form is the same integer
  sums (no rounding between the passes), and its `inside` and 8-wide paths read the same samples;
- **a sample whose position (iy + i, ix + j) is inside the padded plane** reads `Plane::at_q()` (common.slang:19-36):
  the phase planes hold `subpel_px()` at every in-plane position with each tap clamped (subpel.slang:18-19). One read
  in layout '1' (the default below 8192 x 8192); layouts A and B interpolate the phases they do not keep, the same
  values;
- **a sample whose position is outside** filters from the whole-pel plane, the 8 x 8 taps each clamped (`at_q()`
  clamps the position first, which is another value). With `fx == fy == 0` that is one clamped whole-pel read;
- the choice is per sample, not per block: the padded plane is the frame rounded up to 8 (io/y4m.cpp:19-20; 1080
  rows at 1080p) while the superblock grid covers 1088, and `block()` scores every block of the last row. Per sample
  0.74% of a 1080p frame's samples are outside at a zero MV (6.25% at 720p); per block it would be 2.3% (7.1%), each
  at 64 reads;
- quarter pels come from the 1/8-pel fields as the CPU makes them: `mv8 = (int16_t)(2 * c_mvx)`
  (decision_map.cpp:93-102, the wrap included), `q = mv8 / 2`;
- compound (`ref2 != 255` and `min(w, h) >= 8`): `(p0 + p1 + 1) >> 1` (`average_into()`). An 8x4 / 4x8 trial with a
  second reference is predicted from `ref` alone, as rd_pass.cpp:463.

**Intra** (`intra_pred_block()`, intra_block.h): the values of `intra_pred()` and `dc_value()` (its own comment and
tests), which common.slang already ports. A part of a 64-size block predicts with the block's geometry and the
part's offsets. `dc_value()` once per item.

**Chroma (W4).** Not on the GPU: the engine holds no chroma planes, and W4 is a `CELV2_WIDE` switch, which keeps the
whole frame on the CPU.

**Scratch memory on the B50.** With one queue, scratch is a matter of speed, not of results (the failure in
tried-not-kept needs two queues: `CELV2_VK_QUEUES=many` on the B50 is as invalid for the RD kernels as it is for the
engine's own today). The RD kernels still avoid it:

- no dynamically indexed private arrays: `kAngles` and `kSubpelTaps` (common.slang) are replaced in the RD kernels by
  select chains (as `dr_derivative()`), the other tables are in device memory;
- the Lee DCT's `v[64]` is indexed by constants after unrolling (as the spike);
- `CELV2_VK_STATS` on the B50 reports each RD kernel's scratch bytes in steps 2b-2d. Target 0; a number above 0 goes
  into the report with the kernel's time, and does not block.

**Proof:** step 2c: every residual sample of recorded trials equal to the CPU's, on both GPUs and the three phase
layouts.

## 4. Integration

### Trials and slots

A block's trials are `block()`'s scoring calls in call order (rd_pass.cpp:550-655), k = 0, 1, ...:

1. intra: all 13 modes in mode order when the block has no engine intra candidate, the frame is intra, `intra64` is
   on and `max(w, h) == 64`; else the engine's mode when it has one and not (inter frame and `min(w, h) < 8`), then
   under `--rd-intra` the other 12 in mode order;
2. the block's own inter choice (`c.inter`), when it has one; and only then:
3. the pool's: the square's five blocks, its parent square, its four child squares (`square()`,
   rd_pass.cpp:702-708), skipping the block itself, blocks without an inter choice, and any choice `same` as an
   earlier inter trial of the block;
4. the pairs: `first` = the reference with the least `ref_cost` (first strict minimum); for each other reference
   `r` with a cost, `5 * ref_cost[r] <= 6 * ref_cost[first]` in 64 bits, `compound_pair_ok(first, r, nrefs)` and
   `min(w, h) >= 8`: (first's MV, r's MV), unless `same` as an earlier trial.

- `same` compares the 1/8-pel int16 fields and `ref2`, and the second MV only when `ref2 != 255` (rd_pass.cpp:599-602).
- The pair rule: `ref_cost[r] > ref_cost[first] * 1.2` in double is `5 a > 6 x` for integers. Probe 2026-11-14:
  `floor((double)x * 1.2) == 6 x / 5` for every uint32 x (0 of 2^32 differ).
- At most 16 inter trials (1 + 9 + 6) and 13 intra. Slots per block: 13 on an intra frame; 1 + 16 on an inter frame;
  13 + 16 with `--rd-intra`.
- W1, W2 and W6's trials (rd_pass.cpp:621-626, 644-654) are not listed: those frames are on the CPU.

**`rd_list`** ports this enumeration and `sb_out_to_decision()`'s field conversions. For each block it writes the
trials (kind, mode or references, quarter-pel MVs), the count, an item per transform into the size's list, and -1
into every slot of the block. `block()` stays the only enumeration on the CPU: its scoring calls go through one hook
that takes slot k in call order.

**The guards against a different enumeration:**

- every slot of a GPU row is written each time (-1 where no trial), so nothing is left from another row or frame;
- `rd_list` checks each item's index against its list's capacity; a trial with an item that does not fit gets -2
  (the buffers are sized for the worst case, so this is a guard, not a path);
- the CPU compares its number of scoring calls of a block with the GPU's count and throws on a difference; reading
  a -1 throws;
- `CELV2_RD_VERIFY=1` (tests): the trials are downloaded too; the CPU compares each trial's fields with its own call
  and each slot with its own `inter_cost()` / `intra_cost()`, and throws with the block and trial on a difference.

### A slot's value

`rd_sum`, per trial, with `lam = lam_of(qindex, bit_weight)` of the superblock:

- `whole` = the block's transform's (d, bits);
- for `w == 64 || h == 64`: `parts` = the sum of its 32x32 transforms' (d by `rdi::add`, bits); the slot takes
  `parts` when `parts.j(lam) < whole.j(lam)`. `residual_cost()`'s early stop gives the same: `j` only grows as parts
  are added, so a stop means the full sum does not win either;
- slot = `add(d, lam * bits)`; -2 when any of its transforms is flagged.

The CPU: `j = add(slot, lam * side)`, `side` = `inter_side()` or `512 * (kCompoundBits + ref + ref2)` /
`512 * inter_bits(ref)`, or `512 * (mode_bits(mode) + (inter frame ? kIntraInInterBits : 0))` (rd_pass.cpp:483-484,
520). This is
today's `add(d, lam * (bits + side))`: `add` is a sum saturating at kInf for operands in [0, kInf], so the order of
additions does not matter. An assert holds `side >= 0`.

### Per frame and superblock

- A byte per superblock: its qindex, `max(1, min(255, qindex + sb_dq[i]))` (pipeline.cpp:262; the frame's qindex is
  clamped the same way first, 142 / 153), made on the CPU.
- 256 `lam` values for the frame's `bit_weight` (0.025, 0.03 with the side prices, `X_RDW`), made by `lam_of()`.
- Per size: `p.scale[t]` as a double, and the four float factors of c17_lee (`ku0`, `ku1`, `kv0`, `kv`).
- Flags: `rd_zero`, intra frame, `intra64`, `--rd-intra`, the number of references.
- `DecisionEngine::set_rd(const RdScoring*)` hands them before the launch (a small struct, null: no GPU scoring;
  as built in 2d, src/gpu/decision_engine.h:26, in place of an argument of `launch()`). `Pipeline` builds what the
  struct needs before the launch: of the side prices only `bit_weight` (0.03 when `side_on()`, pipeline.cpp:213).
  `Encoder::side_costs()` stays where it is, after the launch (pipeline.cpp:150, 358): the side bits are the CPU's.

### Buffers

| Buffer | Size | 1080p |
|---|---|---|
| tables (device) | 1 MB | 1 MB |
| trials, items, coefficients, transform costs (device), a group | superblocks x S x 251 kB (54,272 coefficients x 4 B, 437 items x 32 B, 425 trials x 48 B) | one group of 510: 2.2 GB (S = 17), 3.7 GB (S = 29) |
| slots and counts, a group (device) | superblocks x 425 x (S x 8 + 1) B | 30 MB (S = 17) |
| slots and counts, the frame (host, cached) | superblocks x 425 x (S x 8 + 1) B | 30 MB (S = 17) |

- S is the frame's slots a block (13, 17 or 29). One trial of every block of a superblock is 437 items and 54,272
  kept coefficients (a 64-size block's whole transform and its 32x32 parts both counted); the group is sized flat
  from the settings' largest S (17, or 29 with `--rd-intra`, which `--preset max` turns on). The tight bound from
  `block()` is a fifth to a third lower; S1's own items are 16% of the flat count (606 k a frame: S1.dump.counts
  over its 16 frames), but lists under the worst case are not built ("Groups, batches and rows").
- The group's size bounds VRAM at any frame size; its dispatches follow each other in the group's batch.
- The host buffer has the whole frame's slots, so no row's are reused before `collect()` ends. It is read until the
  next launch, which comes after the frame's collector has finished (pipeline.cpp:150-175, 345-362).
- A failed allocation, device or host: the CPU scores.

**The host slots' limit: free RAM** (the user's decision, 2026-11-14; it replaces a fixed 512 MB, which kept 16K on
the CPU). VRAM has its own limit, the group's size ("Groups, batches and rows").

| Frame | Superblocks | Slots, S = 17 | S = 29 (`--rd-intra`) |
|---|---|---|---|
| 1080p | 510 | 30 MB | 51 MB |
| 4K | 2040 | 119 MB | 202 MB |
| 8K | 8160 | 475 MB | 808 MB |
| 16K | 32,400 | 1.89 GB | 3.21 GB |

Per engine (`--workers auto` gives 16K one worker on most machines: main.cpp:750-758).

- **The rule:** an engine gets its slot buffer when `granted + bytes <= (free + granted) / 2`: `free` is the
  available physical RAM at that moment, `granted` the slot bytes this process's engines already hold. So all
  engines' slots together stay within half of the RAM that was free before any of them. One mutex orders the
  grants, and a granted buffer is filled once at once, so it is committed and the next grant's `free` has it.
- **When:** at the engine's first frame with GPU scoring, sized once for the frame size and the largest S the
  settings give (17, or 29 with `--rd-intra`). The buffer is kept for the engine's life.
- **Refused:** that engine scores on the CPU, with one line on stderr, and asks again every 100 launches (free RAM
  changes over a long encode). Engines decide each for themselves: some on the GPU and some on the CPU is the same
  bytes.
- **With `--memory-limit` given:** also `granted + bytes <= limit - need_gib(workers)` (main.cpp:750-753), 0 when
  that is negative. The slots are not added to `worker_gib()`: that estimate picks `--workers` and turns off
  `--gop-trial` from the installed RAM, "decided before coding, so the same input and settings give the same bytes"
  (main.cpp:744), and the slots must not move it.
- **Why free RAM, and why half.** The slots change no byte, so their limit may depend on the machine's state at
  the moment, which the estimate above may not. Free RAM is what the buffer really takes from: host-visible Vulkan
  memory of a discrete GPU is system RAM. Half leaves room for what grows after the grant (the read-ahead queue,
  the coder's reconstructions, other programs); at 16K the encoder itself takes about 67 GiB a worker
  (0.83 + 0.50 x 133 Mpx), so the slots are 3-5% of it and a tighter rule would buy nothing.
- **Why no release under pressure:** a granted buffer is that small next to the encoder's own memory; giving it back
  would need the frame in flight to finish on the CPU. Not built.
- **New code:** `available_memory_bytes()` beside `installed_memory_bytes()` (src/io/memory.h;
  `GlobalMemoryStatusEx`'s `ullAvailPhys`), with `CELV2_TEST_FREE_RAM_MB` for the tests, as
  `CELV2_TEST_TOTAL_RAM_MB`: the free RAM before any grant, the granted bytes taken off it as a committed buffer
  would. (This tree has no `free_ram_bytes`; that name is av2play.py's.)

### Groups, batches and rows

**What step 2d measured.** 97545aa gave each GPU row its own RD batch, run band by band of 8 superblocks, and
spread a share's rows over the frame (row r when `floor((r + 1) s / 8) > floor(r s / 8)`). Every row of its tests
gave 646d132's md5, and share 0 costs nothing (S1: CPU -0.4%, fps -0.8%). The kernels, S1, 33 frames, share 8,
`CELV2_VK_TIMES`, ms a frame (the stamps put a barrier around every dispatch, so these are upper bounds):

| | `rd_list` | `rd_tx` | `rd_tcq` | `rd_sum` | all |
|---|---|---|---|---|---|
| RTX 5090 | 8.9 | 18.1 | 186.7 | 2.5 | 216 |
| Arc B50 | 18.3 | 92.6 | 535.0 | 3.3 | 649 |

- A 1080p frame is 68 bands: 816 `rd_tcq` dispatches at 229 us each (656 on the B50), 68 `rd_list` at 131 us.
- The spike (2b) ran a frame's items of a size in one dispatch: 8.7 ms a frame for transform, dropped energy and
  Viterbi. S1 has 606 k items a frame, so 8.9 k a band and about 750 a size and band.
- **The reading (from these numbers, not measured apart):** a dispatch ends when its longest item ends. An `rd_tcq`
  item is one serial chain of up to 1024 positions, an `rd_list` workgroup one walk of a superblock's blocks: about
  0.2 ms on the 5090 however few the items. The spike's throughput is about 70 items a us, so the wait and the
  throughput meet near 16 k items a dispatch. A band's lists are 20 times too short, a row's (30 superblocks) 5
  times; a 1080p frame's are 50 k a size on average.

**The share's rows are the frame's last:** at share s the GPU scores the last `g = ceil(rows x s / 8)` rows in
raster order. The pass's threads take superblocks in raster order (`Pipeline::collect()`'s `work`): they score the
first rows on the CPU as the engine publishes them, as today, and come to the GPU's rows last, while the GPU has
gone on with the engine's rows and then the RD work. With a raster launch order no CPU row waits behind an RD
batch. Every share still gives the same bytes.

**A group** is the GPU rows that follow each other in the launch order (`order`, vk_engine.cpp:540-546 at 97545aa), at most K:

- `Kmax = clamp(floor(N / cols), 1, 64)`; `G = ceil(g / Kmax)` groups of `K = ceil(g / G)` rows, the last one
  shorter where it must be.
- **N, a group's superblocks:** `min(kRdGroupSbs, W / (251 kB x S))`, S the settings' largest; `kRdGroupSbs` is 512
  until step 2d-2 sets it. At share 8: 1080p (30 x 17) one group; 4K (60 x 34) 5 groups of 7 rows; 8K (120 x 68)
  17 of 4; 16K (240 x 135) 68 of 2.
- **W, the VRAM a group's buffers may take:** half of what this engine's part of the free VRAM leaves after the
  engine's own estimate, `(free_vram() / engines - pixels x (planes x 7 + 38)) / 2`, the terms of
  `vk_phase_layout()` (vk_engine.cpp:378-386 at 97545aa; `engines` is the constructor's, kept). It is asked when the RD buffers
  are made, which is before the engine's own planes exist (they are allocated at the launches after), so they are
  left their room. W changes only the grouping: the same bytes.
- A group is never under one row. A row's buffers that fail to allocate: the CPU scores, as any failed RD
  allocation.
- On the two cards: a 1080p frame is one group on the 5090 up to S = 29 (three engines: W about 5 GB); on the B50
  one group at S = 17 and two at 29 (W about 2.5 GB). Estimates from the heaps' sizes.

**A group's batch**, recorded right after the engine batch of the group's last row, with one timeline value for its
rows (`rd_done[r]`):

- `update()` of the group's parameters (its rows, the counters zeroed), `rd_list` over the group's superblocks,
  `rd_tx` per size, a barrier, `rd_tcq` per size, a barrier, `rd_sum`, then each row's slots and counts copied to
  the row's place in the host buffer. 26 dispatches a group: 26 a 1080p frame where step 2d has 1768.
- The kernels number a group's superblocks 0 .. n - 1, row by row of the group's row table; the frame's superblock
  is `rows[i / cols] * cols + i % cols` (the qindex, the `SbOut`, the sample positions). The device slots and counts
  are the group's, so a trial's slot has the trial's index.
- `collect()` (vk_engine.cpp:568-607 at 97545aa): for each row in launch order it waits `row_done[r]` and converts the row. A
  CPU row is published at once. At a group's last row it waits the group's batch, gives the group's `SbDecision`s
  their slots and counts and publishes the group's rows. (Step 2d waits a GPU row's batch before going on to the
  next row; with groups that would hold the CPU rows launched between a group's rows under two tile rows.)
  `rd_pass_sb()` clears the pointers when it is done.
- `kMaxBatches` is 256 (vk_context.h): with all in flight `begin_batch()` waits for the oldest, a stall of
  `launch()`, not a failure. A frame's batches are now 1 + rows + G: 204 at 16K, so `launch()` no longer waits there
  (step 2d's two batches a row reached it: 135 rows).
- `CELV2_VK_TIMES` stamps at most `kMarks` = 1024 dispatches and copies a batch (step 2d; 256 before): a group's
  batch has 26 and 2 or 3 copies a row.

**What a group costs: its rows are published together**, after the engine's work on all of them and the RD batch.
At 1080p and share 8 that is the whole frame. The engine's kernels are 47 ms a frame there (S1.vkt.txt: 11.3 s over
240 frames, stamped), and today row 0 comes 10 ms after the launch (S1.prof.txt), the pass and the tile threads
following row by row. With one group they start after the 47 ms and the RD batch; the CPU's part is then the choice
only, but the coder starts later. Whether a frame's wall time grows is not known. So `kRdGroupSbs` is set by fps,
not by the kernels' time alone (step 2d-2), and a middle share is the other answer: the CPU scores the first rows
meanwhile (2e's table).

**Not built:**

- Lists under the worst case. S1 uses 16% of the flat count and an overflowing list is already safe (`rd_list`
  gives the trial -2, the CPU scores it), so a group could take a quarter of the VRAM. It needs a rule for
  `--rd-intra` (13 modes a block) and a count of the overflows. Only if W cuts a 1080p frame into groups on a GPU
  where the scoring pays.
- All sizes in one `rd_tcq` dispatch (one wait a group in place of 12). Only if 2d-2 shows the per-size waits in a
  group's time; `rd_tx`'s code is unrolled per size and stays per size.
- The hand-out by publication order: not needed with the GPU's rows last.

**The source the GPU holds.** `launch()` may use the plane `prepare()` uploaded, which can be another picture than
the one coded (`--key-filter` codes `filtered`, chunk_coder.cpp:505-512). The engine's candidates must stay as they
are (v0.3's bytes), and the scoring must read the coded picture. So when the launch uses a prepared source, it
compares `src.y` with the bytes it staged (`Pyramid::stage`); on a difference this frame's share is 0.

### The CPU's side

- `SbDecision` gets `const int64_t* rd_slots` and `const uint8_t* rd_counts` (a byte a block; null: the CPU scores,
  as today).
- `block()`'s scoring calls become `score(k, trial)`: without slots `inter_cost(...).j(lam)` /
  `intra_cost(...).j(lam)` as today; with them the slot plus the side bits; -2: today's call; -1 or a count
  mismatch: `std::logic_error`.
- `inter_cost()` and `intra_cost()` are split into the residual part and the side bits; the CPU path's values do not
  change (md5).
- The pass's threads, the row gate and the memo are as today. On a GPU row the threads do only the choice.

### Share and auto

- `CELV2_RD_SHARE=0..8` forces the share (tests, runs): the frame's last `ceil(rows x s / 8)` rows ("Groups,
  batches and rows"). Every share gives the same output, so no choice below costs a byte.
- Unset: share 0 (step 2e). `CELV2_RD_SHARE=auto`: the rule below; step 2f decides whether unset becomes auto.

**The first auto (2e, bd8af33) and why it failed.** Four phases of 12 launches at shares 8, 0, 8, 0 at the encode's
start, share 8 if both share-8 phases' launches a second beat the share-0 phase after them by 3%. The 5090 gains at
every forced share (+5 to +47% fps) and that auto picked 0 on its four sources at 24 CPUs; its S1 pick changed
between runs; its 24 share-8 launches cost the B50 5.2% on live A. A phase's rate measured the encode's start and the
content (the same share 2x apart between phases 0 and 2), and frames of two shares ran side by side on three engines
(docs/reports/2026-11-15-c17-step2e-speed-auto.md). So the new rule compares no rates between frames.

**What 2e's runs show.** Two things decide, and both are in its logs:

1. *Whether the GPU is the frame's bound.* `w` = the time from the end of `launch()` to the engine's row 0, over the
   frame's time in `Pipeline::code()`. Means from `CELV2_PROFILE` (row 0 over all launches, the frame's time over
   the frames `code()` codes, about half; 24 CPUs unless named):

   | | `w` at share 0 | at share 7 | at share 8 | fps at share 7 against 0 |
   |---|---|---|---|---|
   | 5090, S1 | 9% | 20% | 29% | +13.0% |
   | 5090, S1, 16 CPUs | 7% | 16% | 26% | +45.2% |
   | 5090, S2 anime A | 7% | 16% | 25% | +27.8% |
   | 5090, live A | 5% | 6% | 15% | +22.1% |
   | 5090, S3 (4K) | 6% | 13% | 16% | +46.8% |
   | 5090, a16k | 6% | not run | 1% | not run (share 8: +18.0%) |
   | B50, S1 | 74% | not run (share 4: 65%) | 73% | not run (share 4: -12.9%, 8: -18.2%) |
   | B50, S2 anime A | 79% | | | |
   | B50, live A | 45% | | | |
   | B50, S3 | 56% | | | |

   On the B50 a frame waits for the GPU most of its time (S1: row 0 after 710 of 955 ms), and its fps follows the
   GPU's time a frame: 445 ms at share 0 (2.245 fps); the RD batch's 86 ms at share 8 makes 531 ms, 1.88 fps, and
   1.837 was measured. On the 5090 the first row is there after a tenth of the frame's time and the CPU is the
   bound. Between the two GPUs `w` at share 0 is 5 times apart (9% and 45%); at share 7 the 5090 stays at or under
   20%.
2. *Which share, where the GPU has room.* fps against the source's best forced share (2e's first table, 5090):

   | Share | S1 | S2 anime A | live A | S3 | S1, 16 CPUs | worst |
   |---|---|---|---|---|---|---|
   | 5 | best | -7.0% | -2.4% | -8.2% | -6.7% | -8.2% |
   | 6 | -5.2% | -0.3% | best | -2.4% | -4.2% | -5.2% |
   | 7 | -3.9% | -1.1% | -0.5% | best | -2.2% | -3.9% |
   | 8 | -2.9% | best | -5.5% | -1.4% | best | -5.5% |

   The best share moves with the source and the CPUs, and the differences among 5 to 8 are near the runs' spread
   (S2 anime A at share 6: 12.035 fps in one set of two rounds, 11.512 in the next). Share 8 holds row 0 for the first
   group's batch (S1: 58 ms against 25), so the coder starts later; a middle share's CPU rows at the top cover that
   wait. Share 7 leaves two CPU rows of 1080p's 17 and has the smallest worst case.

**The rule.** `RdAuto`, per process and GPU (the engines of a GPU share one), holds the share: 0 or `kPick` = 7.

- A launch takes the current share. Only launches the GPU may score at all take part ("On the CPU, whole frames").
- A *sample* is one frame coded by `Pipeline::code()` (not `code_group()`'s) that has references: its `w` and the
  share it was launched at. The clock reads: `launch_end_`, the inner gate's `first_ready()` (kept for every launch,
  not only under `CELV2_PROFILE`), `code()`'s start and return. A frame with no row-0 time gives no sample. A
  sample launched at another share than the current one is dropped.
- The share starts at 0. One limit, `kLimit` = 0.20, and two readings of the samples since the last change:
- **Up:** at share 0, once `need` samples are in (`need` = 3 at the start) and the median of the last 3 is under
  `kLimit`, the share becomes 7.
- **Down:** at share 7, once 20 samples are in and the 5th smallest of the last 20 (their low quarter) is over
  `kLimit`, the share becomes 0 and `need` = `hold`; `hold` starts at 40 and doubles at every fall (40, 80, ...).
- On each change one line on stderr: the engine, the old and the new share, the value read and the sample count.
- Key frames and `code_group()`'s frames run at the current share and give no sample: a key frame's engine work is
  another (no search), and a group's frames have no frame time of their own.

Why this shape:

- *It starts at 0 and stays there on a GPU that is the bound*, so the B50 runs no share-7 launch: nothing to lose
  but the clock reads. 2e's cost there was the trial itself.
- *`w` is a ratio inside one frame*, so the content, the encode's start and the neighbours' shares move both of its
  terms; no frame is compared with another.
- *The fall reads the low quarter of 20, not a median* (2f's check, frame by frame). On the 5090 `w` at share 7 is
  skewed: S1 at 24 CPUs has a median of 0.091 and runs of frames at 0.3-0.56 through the source's middle (the
  median of 5 reached 0.478). On the B50 the whole list is high (its 5% value 0.27-0.31), yet lower at share 7 than
  at share 0 (live A: median 0.435, then 0.348), because the frame gets longer. So no limit parts the medians of 5
  (5090 up to 0.478, B50 live A never over 0.356). The low quarter does: a GPU with room has short waits on a quarter
  of its frames at least, a GPU that is the bound on none.
- *The rise stays quick* (3 samples): at share 0 the two GPUs are far apart frame by frame (below), and a slow rise
  is share-0 frames lost on the 5090.
- *The hold* bounds a GPU that rises at 0 and falls at 7: its share-7 samples are 20 in 60, then 20 in 100, ...
- *Sampling goes on* (free at share 0): an opening of black or still frames, whose frames are short and whose `w`
  is high, keeps share 0 only until the picture moves; a GPU another program takes over falls back to 0.
- *The pick is fixed.* Choosing among 5 to 8 would need the comparison between frames that failed in 2e, for
  differences the runs do not resolve.

Not taken: phases or trials of any length (2e); CPU ms a frame (it falls with the share on both GPUs, by 44% on the
B50 at share 8 while its fps falls by 18%, so it cannot tell them apart); a timing at the engine's creation (the
bound depends on the CPUs and on the other engines, not on the GPU alone); a list of GPU names; `w` at share 7
against `w` at share 0 (it needs frames of both shares side by side, 2e's trouble).

**The rule on 2f's lists** (cc58961, docs/reports/2026-11-15-c17-step2f-check.md: a line per frame of `code()`,
forced shares; a list's windows are 3 samples at share 0, 20 at share 7; replayed, no new encode):

| List | samples | the rule | median of 3, smallest .. largest | 5th of 20, smallest .. largest |
|---|---|---|---|---|
| 5090, S1, share 0 | 276 | rises at 3 | 0.013 .. 0.246 | |
| 5090, S1, share 7 | 276 | no fall | | 0.046 .. 0.155 |
| 5090, S1, 16 CPUs, share 0 | 276 | rises at 3 | 0.017 .. 0.270 | |
| 5090, S1, 16 CPUs, share 7 | 276 | no fall | | 0.048 .. 0.090 |
| 5090, live A, share 0 | 51 | rises at 3 | 0.035 .. 0.081 | |
| 5090, live A, share 7 | 51 | no fall | | 0.053 .. 0.071 |
| B50, S1, share 0 | 276 | no rise | 0.324 .. 0.861 | |
| B50, S1, share 7 | 276 | falls at 20 | | 0.263 .. 0.772 |
| B50, S1, `--workers 1`, share 0 | 276 | no rise | 0.278 .. 0.505 | |
| B50, S1, `--workers 1`, share 7 | 276 | falls at 20 | | 0.276 .. 0.388 |
| B50, live A, share 0 | 51 | no rise | 0.333 .. 0.454 | |
| B50, live A, share 7 | 51 | falls at 20 | | 0.284 .. 0.338 |

The first form (down: the median of 5 over 0.40) fell on the 5090's S1 at sample 72 and never on the B50's live A,
where share 7 was 18% slower. With this form every list does what it should. The margins are about 1.3: the B50's
smallest median of 3 is 0.278 and its smallest low quarter 0.263, the 5090's largest low quarter 0.155, against
0.20. The window (20) and the quarter were chosen on these lists (16, 20 and 32 samples give the same 0.155 on the
5090 and 0.234, 0.263 and 0.291 on the B50), so they prove nothing yet: 2f's check is run again on new encodes.

Limits of this rule, known:

- The limit and the windows come from two GPUs and two sources' lists, with margins of 1.3. Step 2f's check is run
  again, with two more sources, before anything is built.
- A frame of 7 superblock rows or fewer has no CPU row at share 7 (`ceil(rows x 7 / 8)` = rows), so its row 0 waits
  for the first group's batch, as at share 8 (means of 15-29% on the 5090; no list by frame). Such a frame may fall
  to share 0 on the 5090: the gain is lost there, nothing more.
- At two or more tile rows (8K, 16K) share 7 was not run; 2f runs a16k at 7 and 8. If 7 is more than 1% under 8
  there, `kPick` is 8 for frames of two or more tile rows.
- An encode of a few frames gets its first samples at share 0: a16k's 9 frames would run 3 at share 0 and 6 at 7.

### On the CPU, whole frames

- `--device cpu` (no Vulkan engine); `--rd-pass 0` (no pass).
- `--tcq 0`: the plain path (`plain_levels()`) is not ported.
- `--psy-rd` or `--psy-trellis` above 0: their terms read the source and are double.
- Any `CELV2_WIDE` switch (W1 per-reference singles, W2 full search, W3 alternatives, W4 chroma, W5, W6 all pairs).
- The oracle's builds (`CELV2_ORACLE`, `X_G11`).
- `CELV2_RD_STATS`, `CELV2_RD_TIMES`, `CELV2_TX_DUMP`: they count or dump the CPU's calls.
- No `shaderFloat64`, no full subgroups of 32, or an RD pipeline that fails to build: once, with one line on stderr.
- A buffer that does not fit: a failed allocation (VRAM or host), or the host slots over the free-RAM rule. Per
  engine; the encode never fails for this.
- A frame whose prepared source is not the coded picture.
- Share 0, forced or picked.

`--screen` frames stay eligible: palette and IntraBC have no transform and stay in `block()`; they compare against
the same J values at every share.

## 5. Steps

Each step ends with its test passing on both GPUs and a local commit. Heavy jobs: at most two at once, affinity
0xFFFFFF000000. The dumps: celv2-bench\c17\{S1,DM,CR}.dump (head[2] = TX_SIZE, tcq; int16 qindex; double scale; the
w x h residual; `.counts` beside).

**2a. The reference (CPU only).** `rdi::quant_cost_carried()`; the table export; the `volatile` form of the dropped
energy.
- Test (`c17_tcq`, CPU part): (d, bits) equal to `quant_cost()` on every record of the three dumps, `rd_zero` 1 and
  0; the synthetic sets of section 1 (unflagged: (d, bits) equal; past the bounds: the flag set). The flag never set
  on the dumps.

**2b. The spike: TCQ, sums and dropped energy on the GPU.** `tools/c17/c17_tcq.slang` and `c17_tcq.cpp`: c17_lee's
transform into a coefficient buffer, then `rd_tcq`'s kernel in both forms. `shaderFloat64` in `vk::Context`.
- Test: (d, bits) of every record equal to `fwd_dct()` + `dropped_energy()` + `quant_cost()`, `rd_zero` 1 and 0, the
  three dumps, both GPUs, both forms. Then 2a's synthetic sets written straight into the coefficient buffer: (d,
  bits) and the flag bit equal to the reference's. Exit code 1 on any difference.
- Reported: ms a frame per size from `.counts` (every call, no memo), both GPUs, both forms; the B50's scratch
  bytes. Done (646d132); the form: section 1, "Which one" (the user's decision on these numbers).

**2c. The predictions.** `rd_tx`'s prediction and residual as a test kernel in test_vk_kernels, against `predict()`
+ `average_into()` + `block_residual()` and `intra_pred_block()`.
- Trials: recorded from the CPU pass (a recorder on the scoring hook) on an S1 inter frame and a key frame, plus
  synthetic ones: every size x 13 modes at the frame's four edges and at 1080p's partial last row; MVs with every
  phase, inside, across each edge of the padded plane and far outside; compound; an MV at the int16 wrap.
- Test: every residual sample equal; both GPUs; `CELV2_VK_PHASES` = A, B and 16.

**2d. Integration at forced shares.** The four kernels in src/vk/shaders, `vkCmdDispatchIndirect`, the RD batches,
slots, the hook in `block()`, `CELV2_RD_SHARE`, `CELV2_RD_VERIFY`, the CPU-only rules.
- Test 0, before any kernel, no GPU needed: `inter_cost()` / `intra_cost()` split and the hook, with a test switch
  that fills each block's slots from the CPU's own residual part. md5 equal to v0.3's on S1 and a key-heavy clip,
  `--device cpu` and Vulkan. It proves the split, `add(slot, lam * side)` and the hook apart from the kernels.
- Test 1, `CELV2_RD_VERIFY=1`, share 8, 33 frames each, no throw: S1, anime D, live A, Flash with `--screen 1`, a
  `--key-filter` run, `--rd-intra`, `--rd-zero 0`, a 10-bit source, a 4K clip, qindex 20 and 250.
- Test 2, md5 equal to v0.3's: shares 0, 2, 4, 6, 8 x `--workers 1`, 2, auto on the 33-frame clips of S1, anime D
  and live A (5090); shares 0, 4, 8 x workers 1, auto on S1 (B50); full length at share 8 against v0.3 on S1 and
  S2 anime A (5090). At shares 4 and 8 on S1 also: `X_SIDE=0` (the constant side bits, bit weight 0.025),
  `--intra64 0`, and two tile rows at 1080p (the engine's rows are then not launched in raster order,
  vk_engine.cpp:254-260; auto gives one tile row below 2560 rows), each against v0.3 run the same way. `sb_dq` is in
  every run (`--paq` is 0.25 by default).
- Test 3, the CPU cases with `CELV2_RD_SHARE=8` set: `--device cpu`, `--psy-rd`, `--psy-trellis`, `CELV2_WIDE=4`,
  `--tcq 0`: md5 equal to v0.3's, and the engine's count of GPU-scored rows is 0.
- Test 4, faults (test switches): one count changed (throws), one slot set to -1 (throws), a slot set to -2 (same
  md5), a failed RD allocation (same md5, CPU), a prepared source that differs (same md5).
- Test 5, large frames (5090), share 8, md5 equal to v0.3's and the engine's count of GPU-scored rows above 0:
  an 8K clip (5 frames) and a16k (3 frames: a key frame and two inter frames). Each once more with
  `CELV2_RD_VERIFY=1`. The 16K run also shows `launch()` passing `kMaxBatches`.
- Test 6, low memory (`CELV2_TEST_FREE_RAM_MB`), `CELV2_RD_SHARE=8`, S1's 33 frames, md5 equal to v0.3's each time:
  40 with `--workers 1` (half of it, 21 MB, is under the 30 MB of slots: GPU-scored rows 0, the stderr line);
  100 with `--workers auto` (half is 52 MB: the first engine is granted, the others refused, rows above 0 on one
  engine only);
  `--memory-limit` set so that its remainder is under 30 MB (rows 0); and a unit test of the grant rule itself
  (the sums, the retry after 100 launches when the value rises).
- Every existing test passes.
- Done (aebc340, d13fba4, dacd33d, 97545aa): every row of its tests equal to 646d132's md5; the default stays share
  0. Its RD kernels took 216 ms a frame (S1, 5090): step 2d-2.

**2d-2. Groups** (section 4, "Groups, batches and rows"). Before 2e.

- **A check first, before building** (one constant: `kRdBand` 8 -> the row's superblocks; S1, 33 frames, share 8,
  `CELV2_VK_TIMES`, both GPUs): `rd_tcq` should fall to about a quarter (204 dispatches a frame). If it does not,
  the reading above is wrong: the step stops there and reports the four kernels' numbers.
- Built: the share's rows last; the groups (`rd_row()` becomes a group's batch: the row table, the indirect
  dispatches in two dimensions, `rd_tx`'s bound by the count); `collect()`'s publication; W.
  `CELV2_RD_GROUP=<superblocks>` in place of `kRdGroupSbs` and `CELV2_TEST_FREE_VRAM_MB` in place of `free_vram()`
  (tests and this step's measurements). With `CELV2_RD_SHARE` set, each engine prints its groups a frame beside its
  GPU-scored rows.
- Tests, md5 against 646d132 (5090 unless named):
  1. `rd_scoring_matches_cpu` with groups of one row and of the whole frame, both GPUs (its 200 x 136 frame has
     1536 4x8 blocks: past a line of 1024).
  2. 2d's tests 1 to 6 again, as they are.
  3. `CELV2_RD_GROUP` = 30 (a row), 120 and 255 at share 8 on S1; shares 4 and 8 with two tile rows at 1080p (a
     group's rows not adjacent in the launch order, CPU rows between them at share 4). Each once more with
     `CELV2_RD_VERIFY=1`.
  4. A 4K clip (5 groups), 8K (5 frames), a16k (3 frames) at share 8: GPU-scored rows above 0, the groups a frame
     as the rule gives them.
  5. `CELV2_TEST_FREE_VRAM_MB` so that W holds 8 rows of 1080p (3 groups), and so that it holds less than one row
     (a row a group).
- Measured, at most two jobs at once, affinity 0xFFFFFF000000:
  1. The kernels against the group's size: S1 and anime D, 33 frames, share 8, `CELV2_RD_GROUP` = 30, 60, 120,
     255, 510: the four kernels' ms a frame (`CELV2_VK_TIMES`), both GPUs.
  2. A group's batch without the stamps' barriers: one stamp pair around a whole RD batch and none inside
     (a second value of `CELV2_VK_TIMES`), the same runs, ms a frame beside 1's sums. It shows what the 5090
     overlaps of the 12 sizes' dispatches, which 1 hides.
  3. fps and CPU a frame against the group's size: S1 at shares 8 and 4, `CELV2_RD_GROUP` = 30, 120, 255, 510,
     against share 0; alternating runs, 2 rounds, medians; again at 16 CPUs (0xFFFF00000000). `CELV2_PROFILE`'s
     "ms to row 0" of each. 5090; the B50 at 510 only.
  4. VRAM: `free_vram()` before and after the RD buffers, W and the groups a frame: 1080p at S = 17 and with
     `--rd-intra`, `--workers auto`, both GPUs; the 4K clip.
  5. If cheap: the items a frame by size from `rd_list`'s counters (mean and largest group) on S1, anime D, live A,
     a key frame and `--rd-intra`. Only for "lists under the worst case"; nothing here waits for it.
- `kRdGroupSbs` becomes the size with the best fps of 3 on S1 at share 8 (24 CPUs); among sizes within 1% of it, the
  one with the least time in 2. The numbers go into the report whichever size wins, with the B50's.
- Done (64a08c3, d7fd2c6, 16531d4): every md5 row equal to 646d132's; `kRdGroupSbs` = 255 (S1's RD batch 13.1 ms a
  frame on the 5090, 142 on the B50); docs/reports/2026-11-15-c17-step2d2-groups.md.

**2e. Speed and auto.** After 2d-2, with its group size and the share's rows last (not on 97545aa: at 216 ms of
RD kernels against 47 ms of engine work a frame, the table would show the bands' waits, not the scoring). fps and
CPU a frame at shares 0-8: S1, S2 anime A, live A and S3 (4K) on the 5090; S1 at 0, 4, 8 on
the B50 (the rest only if 8 is not slower). Alternating runs, 2 rounds, medians; `CELV2_VK_TIMES` (the RD kernels'
ms a frame) and the GPU's busy share beside. Under the jobs' affinity (0xFFFFFF000000, 24 logical CPUs), and S1 again
at 16 (0xFFFF00000000) for step 0b's finding. a16k at shares 0 and 8, one round (as the ledger runs it). Then auto
against the best forced share.
- Kept as the default if auto is never more than 1% slower than share 0 and gains somewhere; else share 0 is the
  default and the report says where a forced share gains.
- The speed rule: no run slower. The numbers go to docs/design/speed-budget.md and a report in docs/reports.
- Done (bd8af33): auto as "Share and auto" gives it (`CELV2_RD_SHARE=auto`), md5 equal to the forced shares' on S1
  (33 and 600 frames, workers 1 and auto, both GPUs). The default stays share 0: auto picked 0 on every 5090 source at
  24 CPUs (11-28% under share 8), its S1 pick was unstable, and its trial cost the B50 5.2% on live A. Forced shares gain
  on the 5090 everywhere (share 8 +14 to +48% fps; best 5 on S1, 6 on live A, 7 on S3); none on the B50.
  docs/reports/2026-11-15-c17-step2e-speed-auto.md.

**2f. Auto from the wait for the engine's first row.** "Share and auto"'s rule in place of bd8af33's phases.
- **On hold** (the user, 2026-11-15, after two failed checks: cc58961, ea0dc9c): nothing below is built. Unset stays
  share 0; the GPU scoring is an opt-in by `CELV2_RD_SHARE=1..8`. On the 5090 the window value at share 7 reached 0.21
  and on the B50 it went down to 0.22, so no limit on `w` separates the two GPUs with margin.

- A check first, before anything is built: 7f542e4's build with one print added, a line per frame of `code()`: its
  `w`, its share, whether it has references. Forced shares 0 and 7; S1 and live A on both GPUs at 24 CPUs, S1 on the
  5090 at 16 CPUs, S1 on the B50 with `--workers 1` (one engine: no queue between engines). Then the rule is run on
  each printed list by a script (a share-0 list: does it rise, at which sample; a share-7 list: does it fall).
  Go on only if every 5090 share-0 list rises within its first 6 samples, no 5090 share-7 list falls, no B50
  share-0 list rises, and every B50 share-7 list of 20 samples or more falls within its first 30. Else stop and
  report the lists' 5%, 50% and 95% values: the limit or `w` itself is wrong.
  - First run (cc58961): the rule's first form failed "no 5090 share-7 list falls" (S1, 24 CPUs, sample 72). The
    rule was changed ("The rule on 2f's lists"); replayed, its 12 lists meet all four conditions.
  - Run again with new encodes, since the new form was fitted to those lists: the same six pairs, and S2 anime A and S3
    (4K) at shares 0 and 7 on both GPUs at 24 CPUs, which had no part in the choice. The report gives each list's
    smallest and largest window value (median of 3 at share 0, 5th of 20 at share 7) beside the rule's result.
- Built: `RdAuto` with `share()` and `sample(share, w)` in place of `start()` / `finish()` and the tickets;
  `Pipeline::code()` gives the sample; the row-0 time kept for every launch. `CELV2_RD_AUTO_LIMITS=<up>,<down>`
  (tests) in place of `kLimit` in the rise and in the fall.
- Unit test `rd_auto_rule` (in place of `rd_auto_phases`): 3 samples under 0.20 rise; 2 do not; of 3 samples one
  over 0.20 still rises (the median) and two do not; at share 7, 20 samples with 16 over 0.20 fall, with 15 over
  they do not (the 5th smallest is under), and 19 samples do not; after a fall 39 low samples do not rise and the
  40th does; after the second fall 80; a sample of the other share is dropped.
- md5: S1 33 and 600 frames, `--workers 1` and auto, both GPUs, auto against shares 0 and 7 (2e's references), with
  each engine's GPU rows. And a run that changes share both ways: the B50 on S1 600 frames with
  `CELV2_RD_AUTO_LIMITS=1,0.2` (it rises at once and falls on its real `w`, again after each hold: rises at
  samples 3, 63 and 163 of its 276 if it falls at each 20th; stderr shows the changes), the same md5.
- Measured, as 2e's second set (alternating, 2 rounds, medians, 24 CPUs): share 0, share 7, the source's best forced
  share of 2e, auto; S1, S2 anime A, live A, S3 on the 5090; S1 at 16 CPUs; a16k at shares 0, 7, 8 and auto (one round).
  The B50: share 0 and auto on the four sources, share 7 on S1. With each auto run its stderr lines (the changes).
  When the PC is free of the user's work: S1 on the 5090 at 48 threads, shares 0, 7 and auto (open question 2).
- Auto becomes the default (`CELV2_RD_SHARE` unset) if all three hold; else unset stays share 0 and the report says
  which failed:
  1. no run more than 1% slower than share 0, on either GPU;
  2. on the 5090 every run within 5% of the source's best forced share measured beside it (2e's rule, 1% of the best
     of shares 0 and 8, cannot be met by one pick: the best share differs by source, and 7 is 1.1% and 2.2% under 8
     on S2 anime A and at 16 CPUs);
  3. the same changes in both rounds: on the 5090 one rise and no fall, on the B50 none.
- The speed rule as in 2e; the numbers go to docs/design/speed-budget.md and a report in docs/reports.
- Expected (estimates): on the 5090 auto is share 7 less its first frames, +13% (S1) to +47% (S3) over share 0 and
  0.5-2% under forced 7 on 120 to 600 frames; a16k about two thirds of share 7's gain; the B50 as share 0.

## How each part is proven equal

| Part | Against | Where |
|---|---|---|
| Carried Viterbi and sums (logic) | `quant_cost()` on 1.66 M dumped transforms and synthetic sets | 2a |
| `rd_tcq` on the GPU | the same, both GPUs | 2b |
| Dropped energy in fp64 | `dropped_energy()` on every 64-point record; the CPU's `volatile` form | 2a, 2b |
| Predictions and residual | `predict()`, `intra_pred_block()`, `block_residual()` sample for sample | 2c |
| Enumeration and slots | the CPU's own calls, trial by trial and J by J (`CELV2_RD_VERIFY`) | 2d |
| The whole | md5 against v0.3 across shares, workers, both GPUs | 2d |

## Expected (estimates, not measured)

Measured since (2b, section 1): transform + dropped energy + Viterbi in the invocation form, 8.7 / 10.1 / 15.4 ms a
frame on the 5090 (S1 / anime D / crowd_run), 43.5 / 66.0 / 96.1 on the B50. The rest below is still estimated.

Measured in 2d, bands of 8 superblocks, all four kernels, stamped: 216 ms a frame on the 5090's S1, 649 on the B50
(section 4, "Groups, batches and rows"). Expected with one group a 1080p frame: 2b's 8.7 ms, the predictions and
the lists, 12-15 ms on the 5090; 2d-2 measures it.

- RD kernels on the 5090: 8-12 ms a frame on S1, 15-25 ms on anime D (the transform 2.2-2.5 measured; the
  Viterbi 5-12; predictions 3-5, most samples one read; list and sums 1). On the B50 about ten times that, so auto
  should pick 0.
- fps: about 0 at 48 threads on this machine (step 0b: fps does not follow the pass's CPU there); the gain is on
  16 threads and fewer. Step 2e measures both.

## Open questions

1. The Viterbi's form: **closed** (the user, 2026-11-14): the invocation form, on 2b's numbers (section 1, "Which
   one"). The lane form is not in 2d, so the question of `VK_KHR_shader_maximal_reconvergence` does not arise.
2. Whether any share above 0 pays on the B50: no (2e: share 4 -12.9%, share 8 -18.2% on S1). At 48 threads on the
   5090: not measured (2e ran 24 and 16 CPUs, the 5090 gains at both); 2f runs it when the PC is free.
3. Middle shares: with the share's rows last, CPU rows no longer wait behind RD batches (section 4, "Groups,
   batches and rows"), so no hand-out by publication order. **Closed** (2e): a middle share beats 0 and 8 on S1,
   live A and S3 at 24 CPUs; auto's pick is 7 ("Share and auto").
4. Auto: 2e's phases failed (unstable on S1, wrong on the 5090's other sources) and the default is share 0. The
   new rule's first form failed 2f's check frame by frame (cc58961); its second form passes on those lists, to
   which it was fitted, with margins of 1.3. Whether it holds on new encodes and on S2 anime A and S3 is 2f's second
   check.
5. Whether Slang can declare `RoundingModeRTE`, and its fp64 forms (`asdouble`, int64 conversions) on both drivers.
6. 16K: whether the GPU scoring pays there. The RD kernels grow with the pixels (64 times 1080p's: 0.5-1.6 s a
   frame on the 5090 by the estimates above, against about 1 s of engine work today). With groups of 2 rows
   `launch()` no longer waits at `kMaxBatches`. 2e: share 8 pays on the 5090 (a16k +18.0% fps, -34% CPU a frame).
   Share 7 at 16K is not measured (2f).
7. The free-RAM rule's constants (half; a retry every 100 launches) are chosen, not measured. A ring of rows that
   the CPU releases would cut the slots to a few rows; not in this step.
8. The group's size: `kRdGroupSbs` 512 and W's half are chosen from 2b's and 2d's numbers, not measured. A whole
   frame's group delays the first published row by the frame's engine and RD work; 2d-2 sets the size by fps.
9. Two or more tile rows (8K, 16K): the rows are launched stream by stream and the share's rows are the last in
   raster order, so a middle share's GPU rows all lie in the last tile row. Not thought further; 2e's shares at
   a16k are 0 and 8 only. At auto's share 7 the CPU rows are the first tile row's top; 2f runs a16k at 7 and 8.
10. A GPU between the two measured: one whose `w` at share 0 is near 0.20, or one that has room at
    share 0 and becomes the bound at share 7. The rule then holds 0, or rises and falls with the doubling hold; what
    share would be best there is not known, and no such GPU is on this machine.
11. Another program on the same GPU during an encode: the rule should fall to 0 by `w`; not measured.

## Not in this

- `--tcq 0`, psy, the W switches and chroma on the GPU; a memo on the GPU (a zero residual ends at `eob == 0`).
- The choice (`block()`, `square()`), palette and IntraBC: the CPU.
- The engine's own kernels (C23), the pass's thread count, a share other than 0 and 7 in auto (the best of 5 to
  8 by source).
- The fixed-point text of the C17 spec (its transform, units and step 1 are history; rd_int.h is what was built).

## Review

2026-11-14: a review against the code (Opus), then a refutation pass on its 12 findings by a second agent. Verdicts
of the second pass, and what was done:

| Finding | Verdict | Folded in |
|---|---|---|
| Subgroup reads inside a loop of a different length per item, and a restart branch on two lanes: the active set is undefined without maximal reconvergence | plausible (no failure shown; `cost.slang` rests on the same driver behaviour) | the lane form has no lane-dependent control flow; the invocation form is preferred |
| Scratch on the B50 breaks results under `CELV2_VK_QUEUES=many` | refuted as new: a number is still one queue, and `many` already breaks the engine's kernels there | one line |
| The band's 31 MB is too small with `--rd-intra` | confirmed, number corrected (flat 52 MB at S = 29, tight 36) | sized from S; `rd_list` checks capacity |
| `vkCmdDispatchIndirect`: usage bit and function missing in `Context` | confirmed | stated; counters by atomics |
| The flag test can wrap in 32 bits; `tcq_vec()` and `tcq_ref()` differ only past it | confirmed | `|c| >= 2^(20 - txs)`; tests compare against `quant_cost()` |
| Blocks past the padded plane are not rare (the plane is 1080 rows, the grid 1088) | confirmed, share corrected (2.3% of samples per block, 0.74% per sample) | the choice is per sample |
| "All RD batches after the engine's rows" stalls the pass's threads | confirmed | not built; open question 3 |
| `kMaxBatches` is a stall, not a failure; `CELV2_VK_TIMES` drops stamps past 256 a batch | confirmed | stated; the open question closed |
| Intra side bits only on inter frames; pipeline.cpp:262; `side_costs()` after the launch; one read only in layout '1' | confirmed | corrected |
| Step 2b never sends the edge cases to the GPU | confirmed | synthetic sets into the coefficient buffer, the flag compared |
| A GPU-free test of the split and the hook is missing | plausible (a recommendation) | test 0 of 2d. A second C++ enumeration is not written: `CELV2_RD_VERIFY` compares the shader's list with `block()`'s own calls |
| Test gaps: `X_SIDE=0`, `--intra64 0`, rows not in raster order | confirmed | in test 2 |

Checked and found right by the review: every TCQ rule of section 1 against `tcq_vec()` and `sums()` (ties, the clamp,
restarts, the int16 read-back, the dq clamp, the start values, the table bounds), that levels past the end are 0,
the rounding formula of section 2 for every double, `predict()`'s formula, the MV conversions, the enumeration call
for call, at most 16 inter trials, `add(slot, lam * side)`, the early stop, the list of CPU-only cases, the host
buffer's lifetime, the prepared-source guard, the slot sizes.

Not checked by anyone: Slang's `precise` on doubles and its fp64 conversions on both drivers (2b), finalize.slang's
layout against sb_out.h for the new reader (2d's `CELV2_RD_VERIFY`), any timing.

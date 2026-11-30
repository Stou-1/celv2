# Candidate 42: bidirectional MCTF of the hidden anchor, shown through a coded overlay (design, 2026-11-27)

Status: design only, no code, no encodes. Base: `feat/intra-rd` 67c4f80. Ruling: a69f7d2, "Ruling 1: bidirectional
MCTF on the hidden anchor". Implementation goes through celv2-kaishu-loop, **lane L2** (a new frame kind in the
mini-GOP: a coded overlay at a hidden frame's instant). Untuned sources only; off and byte-identical under
`--tune animation`.

## 0. Decisions in one table

| Question | Decision |
|---|---|
| Where the filtered anchor goes | Coded hidden exactly where today's anchor is (first in the mini-GOP), into the **same turn slot** today's anchor takes (`CodecState::begin_frame`: the turn, slots 0..6 at `--refs 7`, whose frame is earliest in display order). It stays a reference for this mini-GOP and the next ones until its turn is reused. |
| Slot 7 (above the turns) | Unchanged: the newest kept shown frame (a leaf, kept by today's `--leaf-slot 0` rule and the 31-frame rule C-0012). |
| How the anchor's instant is displayed | **A coded overlay frame**, never `show_existing` (that displays the filtered picture: t53's loss). The overlay takes **no slot** (`refresh_frame_flags = 0`). |
| Overlay's place | Last in display order of the mini-GOP (the anchor's display position), coded with the leaves: a member of the leaves' `code_group()`, so it is coded in parallel with them and W3's sync point does not move. |
| Overlay's qindex | One pyramid level below the frame it shows: anchor -> `--mq` (the top mid's offset, 0); top mid (cell b) -> `--mq` + the group's level step. Fixed, not a cell. |
| Filter | `core/temporal_filter.cpp` as it is (AVM's method, distance decay untouched, deliberate per its comment and tried-not-kept 2026-11-26), 3 frames each side as t53 (AVM's arnr_max_frames 7). |
| Strength | `s = S * sqrt(step(qa) / step(q130))` where the anchor's noise estimate is at or over the floor, else `s = 0` (no filter, no overlay: today's bytes for that mini-GOP). `S` in {1, 2}. |
| Groups filtered | Mini-GOPs of 8 frames or more (8 and 16 both); shorter ones (cuts, chunk ends) as today. |
| Switch | `X_C42` = `a` (anchor) or `b` (anchor + top mid); `X_C42_S` = S (default 1); `X_C42_FLOOR` = the floor. Unset: today's bytes. Ignored (off) unless the run is untuned. |
| Cells | a1, a2, b1, b2 in one 33f batch; the best passing one goes to 120f. Four cells, two strengths, no later round. |

## 1. Why the hidden form avoids the earlier failures, and where it does not

Every earlier try (tried-not-kept rows "Temporal filtering of the anchor (ARNR-like)", "again, AVM's method",
"a third time ... t53 `X_ATF`", the 2026-11-01 "Anchor temporal filter (2 frames each side)" row) displayed the
filtered frame: by `show_existing` (t53, AVM's method) or by a P-frame-like reuse. A displayed filtered frame is scored
against the unfiltered source, so the noise the filter removed is counted as distortion, on chroma too (t53's X_ATF=2
lost chroma). **The overlay removes that failure by construction**: the anchor's instant is displayed from a frame coded
against the source, with the filtered anchor as its reference at distance 0.

What the overlay form does **not** remove, said plainly:

1. **"The overlay recodes the removed noise"** (the ARNR row's first cause). This is the price of the form, not a bug
   it avoids. The overlay can only win if it is cheap, so it is coded one level coarser than the anchor, and the
   strength is cut at low q (where the coder would have kept that noise). The anchor's instant is then displayed at
   about the top mid's quality instead of the anchor's: a measurable BD cost on one frame in 8 or 16.
2. **The noise estimate may not separate anime from live** (AVM-method row: am 0.29 = live action 0.29). Under the tune
   the unit is off, so the anime sources are safe; the ruling's extra line "anime not worse untuned" rests on the floor,
   which step 0 (section 6) checks before any BD.
3. **"Too few frames use one anchor"** (ARNR row, 3 B frames) is now met: 7 or 15 frames lean on each anchor.

The only evidence of the upside is the 8-frame ceiling (celv2-bench\atf\an.out, atf1 with the anchors' own frames left
out, whole stream's bytes kept): live -1.51% YUV (yo -3.03, cr -0.76, pa -0.75), anime -0.47 (ck +0.89). It is before
the overlay's bits and before the anchor frame's display cost. The ruling's bar (live mean <= -0.5%) leaves the overlay
about 1% of the live budget at 8-frame groups; at 16 frames its cost is spread over twice the frames, but nothing has
measured the gain there.

The 2026-11-26 unit-mix entry (distance decay in consistent units): the decay is left as it is; the unit does not
touch `temporal_filter.cpp`.

## 2. Frame structure

Today (code_minigop, m frames, `--refs 7`, 8 slots, 7 turns):

```
coding order:  A(hidden, ref) M1..Mk(hidden, ref) | leaves (code_group, non-ref, last maybe kept) | SEF(A)
display:       leaves and SEF(Mi) in display order ..., SEF(A) last
```

With c42 (cell a):

```
coding order:  A~(hidden, ref, coded from the filtered source) M1..Mk | leaves + O_A (code_group) 
display:       ... leaves, SEF(Mi) ..., O_A last  (no SEF(A); A~ is never output)
```

- `O_A`: an ordinary inter frame. `FrameSpec{key=false, display=anchor.display, shown=true, reference=false,
  qindex_delta=mq-level, keep_shown=false}`, source = the anchor's unfiltered source (`fr[m-1]->f`), the `--paq` map
  from the same source. It refreshes nothing, so frames after it never depend on it, which is what lets it join
  `code_group()` beside the leaves.
- Its references are AV2's implicit ranking (`av2_get_ref_frames`): `A~` is at distance 0 and ranks first; the mids and
  the previous anchors follow. No explicit reference map.
- **The kept leaf stays last in `code_group()`'s vectors** (its contract: only the last may keep a slot). `O_A` is put
  before it in `srcs`/`specs`; the caller maps the outputs back to display order. In the sequential path (no
  `parallel_b`, above 2x 4K) `O_A` is coded after the last leaf with `code()`.
- `O_A` must **never** keep a slot. `Pipeline::references()` finds a reference's reconstruction by display order
  hint, and `A~` and `O_A` share one; a kept `O_A` would give the engine `A~`'s picture for `O_A`'s slot. The unit
  asserts this (throw if a spec with `display == anchor.display` and `keep_shown` reaches `code_group`).
- Shown bookkeeping: the anchor's `Shown` gets `O_A`'s OBUs, `O_A`'s reconstruction (so `--recon` is what the decoder
  outputs and G2 can catch a wrong picture), type `'A'`, `O_A`'s qindex, bytes = `O_A`'s + `A~`'s.
- Cell b adds the same for the top mid (`mids[0]`, level 1): `M1~` coded from its filtered source (neighbours: up to 3
  frames each side inside the group), `O_M1` a non-ref leaf at the mid's display position in place of `SEF(M1)`,
  qindex `mq + level step` (the group's `kLevelStep`).

### 2.1 Slots and the reference constraints

- `A~` takes today's anchor turn, so the slot layout of every frame after it is **the same as today's**, with `A~`'s
  reconstruction where the anchor's was. This is the structure the ceiling was measured on (atf1 displayed the filtered
  anchor but the next mini-GOP referenced the same filtered anchor).
- `O_A` refreshes no slot, so C-0012 (31 frames) and the kept-leaf rule work as today: `keep_leaf` reads
  `last_shown_display()`, which `O_A` never changes.
- C-0011: a key frame followed by a mini-GOP whose leaves keep no slot is the first group of every chunk with c42 on;
  the test case in section 8 covers it.
- 16 slots (`--ref-slots 16`) are not in scope; the unit runs at the default 8.

### 2.2 Decoder support (read in the code, 2026-11-27)

- **AVM**: `av2_get_ref_frames()` (av2/common/pred_common.c) ranks a slot whose display order equals the current frame's
  (`tdist` 0, the best score); `av2_get_past_future_cur_ref_lists()` files it under `cur_refs` (`num_cur_refs`), and
  `get_dir_rank()` / `get_closest_pastcur_ref_or_ref0()` treat it as past. TMVP projection skips overlay references
  (`is_ref_overlay()`, av2/common/mvref_common.c). AVM's own encoder codes exactly this frame when an alt-ref cannot be
  used directly (`allow_direct_use` 0: S-frames, error resilience, `KFFLT_UPDATE`: "the overlay will be fully coded and
  produce its own output", encode_strategy.c). A hidden frame never output is legal with `implicit_output_picture` 0.
- **dav2d-upstream** (6eaca3c3): the implicit ranking (`get_ref_frames`, src/obu.c) scores by `abs(pocdiff)` with no
  exclusion of 0; TIP's reference choice notes refs "of the same POC"; `refmvs.c` computes `is_overlay[]` (a reference
  whose own reference has its POC) for the projection. `pocdiff` 0 gives `ref_sign` 0 (past), as AVM.
- CelV2 already writes no global-motion model for a same-instant reference (`set_global_motion`: `dist == 0`), and its
  distance-dependent derivations come from av2/common, so they match the decoder.
- **Not proven**: CelV2 has never emitted a distance-0 reference, and dav2d's path for it is untested here. That is why
  the lane is L2 (G2 on all 8 x 4 at 33f and at 120f) and why C-0004 applies.

## 3. Filter, lookahead and memory

- Neighbours of the anchor: up to 3 before (`q(start+m-2..start+m-4)`, inside the group) and up to 3 after
  (`q(start+m..start+m+2)`, the next group's first frames, up to the chunk's end or a keyframe), as t53 (dccc0c7). The
  filter runs before the anchor is coded, so before `on_final`; W3's rule (no reads through `q` after `on_final`) holds.
- `filtered.grain = anchor.f.grain`; `with_aq` reads the unfiltered source, as t53. TPL and `--gop-still` keep reading
  the sources (unchanged).
- Lookahead: the read-ahead grows by 3 frames when c42 is on (t53's `+ 3` in main.cpp, gated the same way).
- Memory: +3 frames of read-ahead per worker, +1 filtered frame per pipeline in flight (cell b +2). 1080p 8-bit about
  3 MB a frame (4K 10-bit about 37 MB): 1080p about +15 MB a worker, 4K 10-bit about +190 MB.

## 4. Strength: noise and q

- Noise: `estimate_noise()` (core/temporal_filter.h) on the anchor's 8-bit luma, the estimate `temporal_filter` already
  makes for its `n_decay`. **Floor**: under it, `s = 0` for that group (no filter, no overlay, `SEF(A)` as today).
- q: AVM's `q_decay` is `clip((q/10)^2, 1e-5, 1)`, which is saturated (1) over all of q100-190, so in our range AVM's
  link is constant (t53's strength 1). The unit's link is gentler and not saturated:
  `s = S * sqrt(step(qa) / step(q130))`, `step` = `av2_ac_quant_QTX(coded qindex, 0, 0, depth)`, `qa` the anchor's
  coded qindex, `q130` the coded qindex the anchor would have at sequence qindex 130 with the same delta. AV2's step
  doubles every 24 qindex, so `s/S` is about 0.65 / 1.0 / 1.5 / 2.4 at q100 / 130 / 160 / 190: weaker where the coder
  keeps the noise (the overlay would pay for it), stronger where the coder drops it anyway.
- `S` in {1, 2}: 1 is t53's strength at q130; 2 tests whether hiding the frame buys a stronger filter.
- Cell b's top mid uses its own estimate and its own `qa`.
- Logged per group under `CELV2_GOP_LOG` (log only, no byte change, printed with or without `X_C42`):
  `celv2enc: c42 group <display> len <m> sigma <y> s <s>`.

## 5. Interaction with the live mini-GOPs

- Untuned live takes 16 frames where the still share to the last frame reaches 0.7, else 8 (`--gop-still 0.7`,
  `--bframes 15`). The unit filters both lengths (m >= 8); below 8 frames the overlay has too few frames to pay for.
- At 16 frames, 5 mids (7, 3, 1, 5, 11; `mids_of` stops at turns - 2); the top mid is 7. At 8, mids 3, 1, 5; the top
  mid is 3. Cell b's top-mid filter stays inside the group.
- **Fact conflict to settle in the first table**: celv2-bench\atf\an.out shows anchors at 8, 16, 24, 32 on yo, cr and pa
  at 33f (8-frame groups), while the plan (11-27 midday, item 3) says untuned live sources take 16. The first table
  reports per source the count of 8- and 16-frame groups from `CELV2_GOP_LOG` at 33f and 120f, so the 16-frame result is
  read from 120f if 33f has none.
- `--gop-trial` (`--preset max` only) codes through the same `code_minigop`; nothing extra.

## 6. Cells, steps and the tables

Sources and qindexes as the loop's fixed values (8 sources, q100/130/160/190, `--refs 7`; anime with
`--tune animation`, live untuned).

| Step | What | Encodes |
|---|---|---|
| 0 | `CELV2_GOP_LOG` on the base exe at 33f and 120f, all 8 sources **untuned**, q130: sigma per group. Floor = the 90th percentile of the five anime sources' group sigmas, rounded up to 0.05. If the live sources' median is under it, say so before step 1 (the unit then cannot reach its bar and the plan session decides whether to run it) | 16, log only |
| 1 | 33f: a1, a2, b1, b2 against base, one batch; G1 (X_C42 unset = base md5; X_C42=b, S=2 with `--tune animation` on the anime sources = base md5), G2, G3, G7 | 4 x 32 |
| 2 | 33f: the best passing cell untuned on the five anime sources against the untuned base (the ruling's "not worse untuned") | 2 x 20 |
| 3 | 120f: the best passing cell, G2 on all 32 again (L2) | 32 + base |
| 4 | User's eye: yo, cr, pa at q130 and q190, played beside base (flicker every 8/16 frames, ghosting) | none |

Best passing cell: lowest live mean YUV; a tie goes to cell a (cheaper).

Table the unit produces (33f per cell, 120f for the one carried):

| src | groups 8 / 16 | sigma median | s median | YUV | Y | U | V | SS2 | YUV, anchor instants left out | overlay bytes % | A~ bytes vs A % |
|---|---|---|---|---|---|---|---|---|---|---|---|

with rows yo, cr, pa, live mean (the bar), and the five anime rows (0 by G1 under the tune), plus CPU and wall at q130
against base. "Anchor instants left out" reuses atf's an_noanchor.py: it is the ceiling of this very structure, so the
gap to the YUV column is what the overlay cost. These are the fourth table the ruling sends the reviewer if the unit
fails.

### 6.1 The bar (from a69f7d2)

- 33f and 120f, overlay bits in: **live mean YUV <= -0.5%**, live mean SS2 <= 0%, no source over the gate's limit
  (33f: every source Y <= +1%; 120f: every source YUV <= +0.3% and Y <= +1%).
- Anime: byte-identical under the tune (G1 cell); untuned, mean YUV <= 0% and no source Y over +1% (step 2).
- G6 (balance move): a passing cell whose Y is worse and U/V better goes to the user with the X_UVQW line.
- Flicker is the user's, by eye, before any default.
- **Fail = anchor temporal filtering closed in every form** (tried-not-kept row, and the reviewer gets the four tables).
  No new cell, no third strength, no overlay-q cell.

## 7. CPU estimate (not measured)

- Filter: t53's atf1 cost +2.9% CPU at q130 with one anchor per 8 frames (celv2-bench\atf\report33.txt, shared machine);
  about +1.5% at 16-frame groups. Cell b doubles it.
- Overlay: one more coded frame per group: +1/8 (12.5%) of the coding work at 8 frames, +1/16 (6%) at 16; cell b
  doubles it. Joined to `code_group()`, so wall grows less than CPU on the GPU path.
- Total, cell a: about +8% CPU (16-frame groups) to +15% (8-frame); cell b about +15% to +30%. Goes into the speed debt
  ledger; the speed rule is suspended, it does not gate.

## 8. Declaration card (for the loop)

```
Unit ID: c42 (t<N>/c42-hanchor)
Tool: inter (frame structure)
Lane: L2
Files: src/chunk_coder.cpp (code_minigop), src/chunk_coder.h (LoopConfig: c42 cell, S, floor),
       src/main.cpp (X_C42* read, untuned only, read-ahead +3), tests/test_cli.cpp
       (temporal_filter.cpp, pipeline.cpp, codec_state.cpp not touched)
Switch: X_C42=a|b, X_C42_S, X_C42_FLOOR; unset = today's bytes
Base: feat/intra-rd at the unit's start, exe md5 recorded
Cells: 33f a1 a2 b1 b2 -> 120f best, q100/130/160/190
Planes: both
Constraints read: C-0004 (dav2d), C-0005, C-0006 (G6), C-0007 (sigma and s from the finished source),
  C-0008 (handled by the ruling: off under the tune, untuned anime line in step 2), C-0011 (key frame + group with no
  kept leaf: test case), C-0012 (O_A keeps no slot; 31-frame rule unchanged), C-0013 (s histogram per source in the
  table), C-0015 (this unit is the overlay it asks for), C-0016 (no change to thread split; the filter's rows are
  independent)
```

test_cli `cli_c42`: X_C42=a and b, 8 and 10 bits, 40 frames of a small noisy clip with one 16-frame group and the chunk's
key frame first; both decoders' output = `--recon`; `--workers 1` = 2 bytes; `--tune animation` with X_C42 set = without.

## 9. Risks

1. **The overlay costs more than the ceiling** (ARNR row's "recodes the removed noise"): the likeliest failure. The
   ceiling (live -1.51% at 8 frames) is before the overlay's bits and before the anchor instant's lower display quality.
2. **Periodic flicker**: the anchor instant displays a picture denoised and coded one level coarser, every 8 or 16
   frames; grain may pulse. By eye (step 4), before any default.
3. **The floor may not separate anime from live** (0.29 = 0.29 seen 2026-10-30). Step 0 shows it before any BD.
4. **Distance-0 references are new to CelV2's streams**; dav2d's path is unexercised here. G2 at 33f and 120f; on any
   mismatch C-0004 applies and the unit stops.
5. **Same display order hint for two pictures** (`A~`, `O_A`): safe only while `O_A` keeps no slot; asserted.
6. **Ghosting at the top strength** (S=2 at q190 gives s about 4.8): the error term limits it; checked by eye.
7. **No 16-frame live groups at 33f** (an.out): then 33f judges 8-frame groups only and the 16-frame behaviour is read
   at 120f.
8. CPU +8% to +30% (section 7).

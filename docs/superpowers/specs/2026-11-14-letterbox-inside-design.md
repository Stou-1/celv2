# Letterbox and pillarbox bars: one inside for the cut test and the still share (design)

2026-11-14. The fix put off until after v0.3 (e6812cd reverted 540e9d5): `still_share()` and the cut test's
differences measured inside the bars, with the bars' bounds from one helper. Review items D1, D2, F3, N1
(the v0.3 team review, G5 and its fix review). Encoder only, no format change.

**Status: design. Not built, not reviewed. Nothing was encoded for it** (the PC was in use): the rule was run on the
reviews' 15 synthetic clips by a Python port of the cut test ("Probe" below), no more.
Line numbers are those of feat/intra-rd at ce678b4 (src/core/scene_cut.cpp is as e6812cd left it).

## Decisions

- **One helper, `inside()`**, gives the cells inside the bars for a pair of frames. The cut test's three
  differences, its unchanged share and `still_share()` all measure those cells.
- **D2: a pair of bars is as wide as the narrower side.** The wider side gives one cell more when it has it (a bar
  that ends inside a cell). One side alone gives 0, so 668c4ac's rule (a dark flat edge on one side is picture)
  holds.
- **D1: bars are left out only when the picture inside them is at least half of the rows (of the columns), and
  each bar is at least 2 cells (16 px) wide.** Otherwise that direction is measured whole. 2.39:1 (74% of the
  rows), 4:3 pillars (75%) and their combinations stay out; a title's box on black and a portrait picture in
  pillars (32%) are measured whole.
- **One frame's test uses one set of bounds**, those of (t-1, t), for all four of its measures.
- **The `--gop-still` values (0.7 / 0.85 / 0.5) and the key boost are not measured again.** They were set on
  16:9 sources without bars, that is on the picture's own still share, which is what F3 gives a barred source.
  The check is that a barred clip gets the decisions of its own crop, not a new tuning.
- **Pass / fail on PSNR-YUV 6:1:1 BD**, three sets (barred, dark without bars, the usual 8), and the same bytes
  wherever no measured pair has bars. F3 and N1 land as separate commits so that either can be dropped alone.

## Today (v0.3)

| Measure | Where | Cells |
|---|---|---|
| the cut test's differences: (t-1, t), (t-2, t), (t, t+1) | `mad()`, scene_cut.cpp:166, 176, 179 | the whole picture |
| the cut test's unchanged share, bar 0.25 | `unchanged_inside()`, :53, :178 | inside bars taken in pairs within one cell as wide (668c4ac), no least size |
| `still_share()`: `--gop-still`, the key boost, the anchor boost (default 0), the GOP log | :111; chunk_coder.cpp:345, 356, 490, 525 | the whole picture |

What that costs:
- N1: in 2.39:1 a cut needs an inner difference over 27, not 20 (bars are 26% of the cells and differ by 0).
- F3: bars count as still. The same picture gave still 0.716 in bars and 0.613 without (lb_boxed / lb_plain):
  `--gop-still 0.7` passed by the bars alone, and the key boost 21 against 11 of 48.
- D2: a subtitle or a logo in one bar makes the two sides differ by 2 cells or more, and the bars count again
  (lb_sub: no cut at a hard cut, unchanged 0.341).
- D1 is not in v0.3; it is what 540e9d5 added and e6812cd took out: with every measure inside bounds of no least
  size, a small picture centred on black became its own bounding box, and each new drawing a cut (title.y4m,
  blink.y4m: 0 -> 4 cuts in 50 frames).

## 1. The helper

`Inside inside(a, b, cw)`: rows [r0, r1) and columns [c0, c1) of the 8x8-cell averages `a` (the earlier frame)
and `b`. Public as `bar_bounds(const Frame420&, const Frame420&)` in scene_cut.h for the tests.

A **bar cell** is as today (:55): `a <= 40`, within 2 of `b`'s, within 2 of the first cell of its row (column) in
`a`. A **bar row** is a row of bar cells. `t` = the bar rows from the top edge, `b` = those from the bottom edge
(not past the top's). Then, for the rows:

1. `k = min(t, b)`. `k < 2`: no bars, the rows are whole.
2. `t' = min(t, k + 1)`, `b' = min(b, k + 1)`.
3. `2 * (ch - t' - b') < ch`: no bars, the rows are whole.
4. Otherwise `r0 = t'`, `r1 = ch - b'`.

Then the same for the columns, a bar column tested over rows [r0, r1) only, as today (:65-73).

Why each part:
- **`min` (D2).** A logo or a subtitle in one bar shortens that side's run; the other side still shows how wide the
  bars are, and the narrower run is a safe width for both. One side only: `k = 0`, whole.
- **`k + 1`.** Where the two sides differ by one cell (a bar ending inside a cell: 138 and 139 px), today's code
  takes each side's own width. `k + 1` keeps that, so on a source whose bars v0.3 already takes, the bounds are
  v0.3's and the only change is which measures use them.
- **`k >= 2`.** A one-cell dark edge on both sides (a vignette, a fade's last frames) is common in pictures without
  bars, and a pair of 8 px bars is only 2/ch of the cells (1.5% at 1080p). 1.85:1 in 1080p (21 px) is 2 cells and
  stays.
- **Half of the direction (D1).** Every bar format between landscape shapes leaves more: 2.39:1 in 16:9 74%,
  2.76:1 64%, 4:3 in 16:9 75%, 1:1 in 16:9 56%, 2.39:1 in 4:3 56%, 16:9 in 4:3 75%, 2.39:1 inside 4:3 pillars
  56% x 75%. Under half: a portrait picture in a landscape frame (9:16 in 16:9: 32%, 4:5: 45%) and the reverse.
- **What half bounds.** A cell left out differs by at most 2, so inside mad <= whole mad x cells / inside cells:
  at most 2 times for bars in one direction, 4 times for both. A change must reach a whole-picture mad of 5
  (10 with bars in one direction) to pass the cut test's 20. title.y4m's is 1.33. With a quarter as the limit the
  factor is 16 and a whole-picture mad of 1.25 is enough; that is why half and not the review's quarter. The still
  share's changed part grows by the same factor.
- **No rule on shape or on time.** A picture on black cannot be told from bars by one pair of frames (a standing
  figure on black has the pillars of a portrait video). Bounds that must hold over many frames would tell them
  apart, but `still_share()` has two frames and no history. Not in this (see "Not in this").
- **Whole when nothing is left:** all rows bars gives `b = 0` (the bottom's run stops at the top's), so `k = 0`.
  No division by 0.

## 2. Where the inside is used

- `SceneCutDetector::test()` (:164): `k = inside(prev_, cur_, cw_)` once. `d`, the difference from t-2 (:176),
  the unchanged share (:178) and the difference to t+1 (:179) are all over `k`. One region for one frame's test:
  `mad(cur, next) < d / 2` then compares like with like. (540e9d5 gave each pair its own bounds.) `diffs_` keeps
  each frame's `d` as measured.
- `still_share(a, b)` (:111): `inside()` of its own pair, then the unchanged share over it. Its three callers
  (chunk_coder.cpp:345, 490, 525) and the log (:356) do not change.
- `mad()` and `unchanged()` take the bounds; `unchanged_inside()` goes.
- `SceneCutDetector::log()` (:148): the same `k`; the line gains ` inside r0-r1 c0-c1` when `k` is not the whole
  picture. chunk_coder.cpp:355's group line gains the same for its pair. These lines are the check of section 3.
- A cut between a barred shot and a full-frame shot (mixed aspect): the bars' cells differ between the two frames,
  so they are no bar cells and the pair is measured whole. Nothing special.
- scene_cut.h's comment: both the cut test and `still_share()` leave out bars; the rule in one sentence.

What changes against v0.3, by source:

| Source | Cut test's differences | Cut test's unchanged | Still share |
|---|---|---|---|
| no pair with dark flat still edges on both sides | the same | the same | the same |
| bars, the inside at least half (2.39:1, 4:3 pillars) | inside (N1) | the same | inside (F3) |
| such bars with a logo or subtitle in one (D2) | inside | inside (v0.3: whole) | inside |
| a portrait picture in pillars (inside 32%) | the same | whole (v0.3: inside) | the same |
| a small picture on black, margins within a cell (title) | the same | whole (v0.3: inside) | the same |
| no bars, but dark flat still edges of 16 px or more on both sides in some pair (a vignette, a fade) | inside | inside (v0.3: only if within a cell as wide) | inside |

- The portrait row is a step back for the cut test against v0.3: its unchanged share is then at least 0.68 and no
  cut passes 0.25. In v0.3 a cut there needs an inner difference over 63 (the differences are whole-picture), so
  few pass today. Open question 1.
- The last row is where a source without bars can change. Section 3.

## 3. The same bytes without bars

**The condition:** the output is the same bytes as before when, for every pair the encoder measures, `inside()`
returns the whole picture: no pair has dark (<= 40), flat, still rows at least 2 cells deep on both the top and
the bottom edge, nor such columns on both sides. Then `mad()`, the unchanged share and `still_share()` are the same
sums over the same cells with the same divisor as today, in the same order. The pairs: (t-1, t), (t-2, t),
(t, t+1) of every frame, and the still share's (a group's first frame and its anchor or last frame, a key frame
and the frame up to 8 ahead).

It is a condition on the content, not a guarantee for "no bars": the fix review's log comparison found bar pairs
in sources without bars under the older, narrower pair rule (flash_f100 / f20 / f60 / f60b in 1-3 of 240 frames;
fade, g_ck and or_ck120 in their unchanged share). This rule takes more of them (any two widths of 2 cells or
more), and dim_cut.y4m is one (bounds rows 2-43, still share 0.205 -> 0.128).

**How it is checked:**
1. `CELV2_GOP_LOG=1` on the run: the count of lines with ` inside `. 0: the md5 of the output must equal the build
   before the change, on the same command line.
2. Above 0: the bytes may differ; the lines say at which frames and how wide. The source goes to the dark set of
   section 4 and BD judges it.
3. Before any encode, a survey (step 0): the Python port over the sources, reading only, gives the count per
   source for (t-1, t), (t, t+8) and (t, t+15). It tells which of the usual 8 and of S1 / S2 are expected at 0.

## 4. Pass / fail

The metric is the user's: BD on PSNR-YUV 6:1:1, PSNR-Y beside it, `tools/c17/bd_run.py`, q100-190, the build
before the change against the build after. SSIMULACRA2 beside the 120-frame results. The bar per set:
**YUV mean at most 0%, no source's Y worse than +1%.**

| Set | Sources | Expected |
|---|---|---|
| N, the usual 8 | g_aa, g_md, g_am30, g_ck, g_ab (`--tune animation`), g_yo, g_cr, g_pa (`--tune film`), 120 frames | the same bytes where section 3's count is 0; g_ck may differ |
| B, barred | made from the sources: s2_aa600 and s2_md600 in 2.39:1 bars (136 px, the inside 1920x808), s2_aa600 in 4:3 pillars (240 px), 600 frames, `--tune animation`; g_yo and g_cr in 2.39:1 bars, 120 frames, `--tune film`; the first 120 frames of the barred anime A with `--tune animation --preset max` (gop-still 0.5) | cuts as the crop's; group lengths and key qindex as the crop's; bytes change |
| D, dark without bars | title.y4m, blink.y4m, dim_cut.y4m (the fix review's gen.py), fade, flash_f60, and every source of step 0's survey with a count above 0; default settings and `--tune animation` | title and blink: the same bytes and no cut; the others judged by BD |

- **Set B has a second check, the one the fix is for: parity with the crop.** The bars are multiples of 8 px, so
  the inside is the crop's cells exactly: the cut list and every group's `still` must equal those of the cropped
  clip (1920x808 or 1440x1080) coded alone, line for line in the GOP log, and every group's `len` too where
  `--gop-trial` is off (not the max run: its trial picks the length). The key boost follows from `still`
  (chunk_coder.cpp:490).
  - Allowed differences: frames whose ` inside ` bounds are not the bars' own (rows 17-118, or columns 30-210).
    There the picture itself has dark flat still edges, which the barred clip adds to the bars and the crop may
    leave (`k < 2`).
  - Any other difference is a bug in the helper, whatever BD says.
- **If set B fails BD with parity holding**, the barred clip is coded with the decisions its picture gets without
  bars, and those lose on it: that is the tuned values' own result on that content, not this change's. Then:
  the build with N1 only (the commit before F3) is judged the same way; both results go to the user; no value is
  retuned without the user's word. A new tuning of `--gop-still` and the key boost is its own task, on sources
  without bars too.
- **If set N or D fails**, the cause is section 3's last table row (dark edges taken as bars). The answer is the
  rule's constants (`k >= 2`, half), re-run on the probe and the survey first, not a wider exception.
- Reported beside BD for every clip: the cut list before and after, and the count of groups of 16.

## 5. Speed

The bar: S1 (`mxam600.y4m`, `--tune animation --workers auto --refs 7 --qindex 130`) CPU a frame at most +1%,
fps at most -2%, by the ledger's method (the two builds alternating, 3 rounds, medians; heavy jobs two at once,
affinity 0xFFFFFF000000). The numbers go to docs/design/speed-budget.md.

What is added: `inside()` once a frame in the cut test and once per `still_share()` call (chunk_coder.cpp:345 and
525 a mini-GOP, 490 a key frame; as many calls as today). Without bars each edge's scan stops at its first cell
that is no bar cell; with bars it reads the bars'
cells (a quarter of 32,400 at 1080p). The differences then run over fewer cells. `cells()`, which reads all of
the luma, is called as often as today. Expected: under 0.1 ms a frame against S1's 3.19 s of CPU a frame, so the
measured difference is the load's spread; S1 is also expected at the same bytes (section 3's count 0, to be
confirmed in step 0).

## 6. Steps and tests

Each step ends with ctest passing and a local commit. Unit tests are in tests/test_scene_cut.cpp, on frames built
in the test (as `boxed()` there), not on clip files.

**Step 0. The survey (no encoder change).** The Python port (`inside_probe.py`, in the sessions' shared notes
folder, letterbox-inside-design-2026-11-14) over celv2-bench\sources, one clip at a time, reading only; it needs a
10-bit reader first (it reads 8-bit 4:2:0). Out: per source, the count of pairs with bounds, their widths, the
inside's share. It fixes sets N and D and says whether `k >= 2` and half stand. A report in docs/reports.

**Step 1. The helper, used as v0.3 uses it** (the cut test's unchanged share only): D1 and D2.
- `bar_bounds()` tests: 2.39:1 and 4:3 (the bars' cells exactly); widths 7 and 4 (rows 5 and 4 taken); one side
  only (whole); one cell a side (whole); the inside exactly half (taken) and one cell under (whole); a portrait
  picture in pillars (whole); all dark (whole); a 4x4 frame.
- A hard cut inside bars with a subtitle in the bottom bar on the frames around it (lb_sub's form): a cut. Fails
  on v0.3.
- `cut_inside_bars` and `one_dark_edge_is_not_a_bar` as they are.
- md5 against the build before: s2_aaa30 (8-bit) and yo10 (10-bit), 10 frames default and 30 frames
  `--tune film --refs 7`; title.y4m and blink.y4m, 50 frames, default and `--tune animation`.

**Step 2. N1: the cut test's differences inside.**
- The review's test: two shots of 8x8 blocks of luma 100-171 (mean difference about 24) in 2.39:1 bars: a cut at
  the change; the test first checks that the whole-picture difference is at most 20, so it fails without N1
  (mad_boxed's form; the fix review's hole 1).
- Title cards (a 160x32 box centred on 640x360 black, a new drawing every 10 frames) and the blink (the box on
  and off): no cut. This is D1's test and must hold from here on.
- md5 as step 1; the GOP log's ` inside ` count 0 on them.

**Step 3. F3: `still_share()` inside.**
- `still_share()` of two barred frames equals `still_share()` of their insides alone, exactly (bars of 24 rows,
  of 40 columns). `cut_inside_bars`' value is again between 0.3 and 0.5 (0.424 / 0.432 in 540e9d5).
- Title cards: `still_share(card 0, card 1)` over 0.9 (540e9d5 gave 0.000).
- md5 as step 1.

**Step 4. The measurements.** Sets N, B and D of section 4 with their parity logs; S1's speed. Barred clips are
made by a small script from the sources (centre crop, luma 16 and chroma 128 around it), kept in celv2-bench, not
in the repository. A report in docs/reports with every table; the speed ledger's row.

If F3 fails alone, step 3's commit is reverted and steps 1 and 2 stay; the report says which.

## Probe (2026-11-14)

A Python port of `cells()`, the cut test and `still_share()` under three rules: v0.3, 540e9d5, and this design
(`k >= 2`, half). On the two reviews' clips. Its v0.3 and 540e9d5 columns repeat the reviews' recorded results
(title and blink 0 -> 4 cuts, mad_boxed's cut, lb_boxed 0.716 against 0.613), which is the port's check. Cuts,
and the still share of frames 0 and 15:

| Clip | v0.3 | 540e9d5 | This design | |
|---|---|---|---|---|
| title | none, 0.972 | 10 20 30 40, 0.000 | none, 0.972 | D1: as v0.3 |
| blink | none, 0.972 | 10 20 30 40, 0.000 | none, 0.972 | D1: as v0.3 |
| lb_sub (a subtitle in one bar) | none, 0.325 | none, 0.325 | 10, 0.156 | D2: the cut is found |
| lb_nosub | 10, 0.341 | 10, 0.044 | 10, 0.044 | |
| mad_boxed (inner difference 24) | none, 0.322 | 10, 0.075 | 10, 0.075 | N1; mad_plain: 10, 0.075 |
| lb_boxed | none, 0.716 | none, 0.613 | none, 0.613 | F3; lb_plain: 0.613 |
| f1, f1b, f1c, f1d (one dark edge) | none | none | none | 668c4ac's rule holds |
| dim_cut (no bars, 16 px black top and bottom) | none, 0.205 | none, 0.128 | none, 0.128 | taken as bars |
| lb_inner, lb_plain, mad_plain, tex | | | as v0.3 | no bounds |

With a quarter as the limit, title and blink keep no cut but become pillars (columns 30-50): still share
0.972 -> 0.889. With half they are v0.3's numbers.

## Open questions

1. A portrait picture in pillars (the inside 32%): whole by this rule, which is v0.2's cut test for it (no cut)
   where v0.3 finds the strongest. Taking it needs a limit of a quarter in the barred direction, which also takes
   every figure on black that wide. This design keeps half: on the sources here (anime, 16:9 film) a figure on
   black is common and portrait video is not. If portrait sources matter, the answer is bounds with a history
   (below), not a lower limit.
2. `k >= 2` and half are chosen on formats and on 15 synthetic clips. Step 0's survey of the real sources may move
   them; a real source with titles or credits on black is not in celv2-bench and should be added to set D.
3. Whether set B gains. The `--gop-still` comment's numbers (16 frames everywhere: anime A +10.8%, anime B +6.8%) say a
   barred source takes 16 too often today, so F3 should gain; not measured in bars. dim_cut's kind (no bars,
   dark edges) is where it could lose.
4. Dark, held anime: a figure on flat black that spans at least half of the width, with flat black margins of
   16 px or more on both sides. The margins are taken as pillars, the changed part is a larger share of the inside,
   and the still share drops (a group of 8 where it was 16, less key boost). Set D needs a real clip of this;
   step 0 finds them.

## Not in this

- Bounds with a history (bars are the source's, the same over hundreds of frames and across cuts; a black
  background is a shot's): it would tell bars from a picture on black and take portrait video, but it needs state
  in `still_share()`'s callers and a rule for the first frames. A later item if set D or question 1 asks for it.
- `ChangeMeter` (`--gop-change`, off by default) counts changed 16x16 blocks over the whole picture: with 2.39:1
  bars its share cannot pass 0.74, so a threshold of 0.9 never fires on a barred source. The same kind of fault;
  a follow-up, with the same helper.
- A new tuning of `--gop-still` and the key boost (section 4).
- The darkness limit 40 and the flatness of 2: as today.

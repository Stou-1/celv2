# Diagnosis C, follow-up 1: what the key frame's gain is made of (design)

2026-11-16. Design only; nothing built or run for it. Track 3 (the oracle build, no product file). It follows
docs/reports/2026-11-16-level-gap.md (branch diag/level-gap) and comes before any build for the key frame.

## What is known (measured, that report)

- avmenc's key frame alone (d = 0: the key frame as L6, every other frame CelV2's L4 under L6's headers) closes
  37% of G_h in the mean: anime E 79%, live A 66%, anime B 32%, crowd_run 21%, anime D and anime F 11%.
- avmenc's delta q on the key frame alone, with CelV2's own levels (q0): anime E 32%, live A 36%, the other four
  -1 to 5%.
- So on anime E and live A 47 and 30 points are left between q0 and d0: "the key frame's levels and zero blocks at
  avmenc's allocation".
- And yet C1 says the product's quantizer on the key frame's own coefficients is level with avmenc's: 1.016
  times its nonzero levels at 0.997 of its error, a static gap of 10 and 13% of G on those two sources.

The last two do not fit. If the levels are the same on the same coefficients, 30 to 47 points cannot be the
levels. Until that is settled there is nothing to build but the delta q. Three readings are left:

| | Reading | If true |
|---|---|---|
| A | **The replay's fit.** Every later frame at L4 carries avmenc's modes and MVs, chosen against F0's exact key frame. A key frame that is as good but not the same samples makes those choices worse. | The 30-47 points are the oracle's, not the product's: the product chooses against its own key frame. Nothing to build for them |
| B | **Drift inside the key frame.** Intra blocks predict from reconstructed neighbours; CelV2's levels differ a little, the next block's residual differs, and avmenc's modes and transform types no longer fit. C1 cannot see it (it quantizes avmenc's coefficients block by block) | Also the oracle's for the most part; the product picks its own modes |
| C | **Something that is not a level**: zero blocks (skip_txfm), FSC, the chroma planes, the key frame's filters, or the weight under delta q (avmenc's rdmult at a superblock with its own qindex is set from TPL, not from the qindex alone) | A build, in the part the split names |

## K0: read what already exists (an hour, no encode)

From diagnosis C's streams (celv2-bench\l1l2\diagC: L4h, q0, d0, L6; six sources, four q), per source and q:

1. The key frame's bytes and its PSNR by plane, in each of the four streams.
2. The same for the sum of the other frames.

| What the table shows | Reading |
|---|---|
| q0's key frame is within 2% of d0's in bytes and 0.05 dB in each plane, and the other frames hold the difference | A or B: K1 tells which |
| d0's key frame is better at the same bytes, or smaller at the same PSNR | C: K2 splits it |
| d0's key frame is larger and better (avmenc spends more there than CelV2 at the same qindex map) | an allocation CelV2 can copy with its own weight on the key frame: K3 |

## K1: the fit, measured (one switch, 48 encodes)

`X_ORACLE_KEYSWAP=1` at level 6: the key frame is coded with CelV2's own levels at F0's delta q (as q0), and
**every other frame is L6** (avmenc's levels). The later frames' levels then sit on residuals from another key
frame, as in series a.

- If the stream loses about what d0 gained over q0, in the later frames' PSNR and not in the key frame's bytes:
  reading A. The key frame's share of G_h is then restated as q0's (anime E 32%, live A 36%, the mean recomputed),
  and the verdict's first build is the delta q alone.
- If it loses little: the 30-47 points are in the key frame itself (B or C), and K2 runs.

Self-check: with the key frame taken from avmenc as well, the bytes are L6's.

## K2: the split inside the key frame (only if K0 or K1 points at it; 5 variants x 48 encodes)

L4h with F0's delta q on the key frame (q0), and on the key frame only one more thing from avmenc at a time
(`X_ORACLE_KF=<list>`, per-frame sites as `oracle::level_at()` has them):

| Variant | From avmenc on the key frame |
|---|---|
| z | the zero blocks (skip_txfm) and FSC, CelV2's levels elsewhere |
| y | luma's levels; chroma CelV2's |
| c | chroma's levels; luma CelV2's |
| f | the frame's filters (deblocking, CDEF, restoration, CCSO), if the replay takes them below level 6 for a key frame; else noted as not separable |
| w | nothing from avmenc, but CelV2's trellis weight on the key frame x0.5 / x0.71 / x1.41 / x2 (`X_ORACLE_QW`, a file with the key frame's display) |

Each against q0, as a share of d0 - q0. The largest names the build. L5's chroma fault (the report's C0) is on
this path: variants y and c are checked first on anime D q130 to decode to `--recon` with sane chroma PSNR,
and the fault is fixed here if it shows.

## K3: the delta q, against what the product has (runs with K0; 24 + 48 encodes)

The one part already known to be real, on anime E and live A. The product has three tools that set a key frame's
qindex: `--deltaq` (a qindex offset per superblock of reference frames; off by default, on with `--tune
film`), `--tplq` (default 3: anchors only) and `--paq` 0.25. So:

1. **The maps side by side**: for the key frame of each source at q130, F0's qindex per superblock (the dump)
   and the product's own under the default, under `--deltaq 1`, and under `--tplq 1`: the mean offset from the
   base, the spread, and the correlation with F0's map, per source. No encode beyond the product's three runs a
   source.
2. **CelV2's own map in the ladder** (`X_ORACLE_DQ_OWN=1`: L4h, the key frame's delta q from the product's
   `--deltaq 1` map, and from `--tplq 1`): the share of q0's gain each closes.

| Result | Next |
|---|---|
| The product's own map closes 70% or more of q0 on anime E and live A | No new tool: `--deltaq 1` (or `--tplq 1`) as the default is gated on the product, 33 frames, 8 sources, the common bar. It was last measured before `--real-trellis`; that it is off may be the whole gap |
| Under 70%, and the maps correlate under 0.5 | A design for the key frame's map from TPL as avmenc builds it (the propagation of each superblock's error through the frames that use it), with avmenc's map as the oracle target |
| Under 70%, the maps correlate | The strength: a sweep of the map's scale in the ladder |

## X_ORACLE_QW with exact references (the verdict's own next step; 96 encodes)

The spec's table asked for the frame's weight by depth, measured without drift. With d = 0 fixed (the key frame
is F0's, exactly), CelV2's trellis weight on the other frames is x0.71 / x1 / x1.41 / x2, in two forms: one
factor for all of them, and a factor rising with depth (x1 at depth 1, the given factor at depth 5, even steps
in log between). It says how much of what is left after the key frame is the later frames' weight, on a key
frame that cannot drift. It shares its second form with follow-up 2 (the weight by depth), which fits the
factors; this run is that design's first check at L4.

## Results (amended 2026-11-16)

Measured on diag/level-gap (docs/reports/2026-11-16-level-gap-followups.md). K0 gave reading C on anime E, yo
and anime F (the key frame itself holds 76 to 101% of d0 - q0), so reading A is wrong there; on anime D
, anime B and crowd_run the later frames hold 54-73% and A may still apply. K2: the key frame's own luma
levels (82-123%), and the trellis's weight x2 on the key frame alone closes 34 to 96% on five sources. K3: the
product's maps do not resemble F0's (spread +-4 against a standard deviation of 11-16) and close 0-25% of q0
on anime E, yo and crowd_run: the table's second row, a map as avmenc builds it, designed after row 13's gate.
K1 measured drift and is not used.

## Runs and resources

At most 2 heavy jobs, affinity 0xFFFFFF000000. A ladder job is about a minute.

| Step | Jobs | Estimate |
|---|---|---|
| K0 | 0 | 1 hour |
| K3.1, the maps | 18 product runs of 1 frame | 20 min |
| K1 | 48 | 30 min |
| K3.2 | 48 | 30 min |
| X_ORACLE_QW at d = 0 | 96 (six sources x 4 q x 4; the x1 cell is d0) | 1 hour |
| K2, if called | 240 at most | 2.5 hours |
| The report | | half a day |

Code: K1 about 30 lines (a per-frame level for the key frame alone), K3.2 about 40 (the product's map read into
the replay), K2 about 100 at the per-plane and per-kind sites. Two days without K2, four with it.

## Limits

- 33 frames: one key frame a source. anime E and live A are the evidence; the product gate that follows any result
  here is on 8 sources and 120 frames.
- Reading A cannot be proved for the product from the ladder alone: K1 shows the fit's size inside the replay.
  The product's own evidence is K3's gate.
- avmenc's rdmult per superblock is not in the stream. Variant w and the weight runs fit it from outside.

# Deeper search: gates G-a and G-b (2026-11-15)

Spec: docs/superpowers/specs/2026-11-15-deeper-search-design.md, "Gates to run first". G-c needs diagnosis B's
trial report and is not run here.

## How

- Encoder: feat/intra-rd at 6d6552b, Release, `build\celv2enc.exe` (`head.exe`). The default bytes, share 0 (no
  `CELV2_RD_SHARE`): the GPU does not score the pass's trials, and with a `CELV2_WIDE` switch it never does.
- G-b's `X_RDREAL` is not in the tree: patches/2026-12-c11.patch (made on 648b2a7) ported onto 6d6552b in a scratch
  worktree (`c11.exe`). Four files conflicted with the side prices (a9d5670); resolved by keeping HEAD's side prices
  and passing the frame's CDFs beside them, the pass's own `c.bits +=` side constants left out as HEAD has them,
  `X_RDW` read by HEAD's `rd_bit_weight()`. Without `X_RDREAL` it gives HEAD's bytes (g_aa, 9 frames, q130: the same
  md5). The ported diff is in the outputs folder, not in the tree.
- BD: `tools/c17/bd_run.py` against `head.exe`, 33 frames, the 8 sources, q100 / 130 / 160 / 190, `--refs 7
  --workers auto`, anime with `--tune animation`; global PSNR-YUV 6:1:1 (pass / fail) with PSNR-Y beside it. The same
  frame count and sources as Stage 2 (W1-W6) and C11, which these gates replace.
- Settings the spec leaves open: G-b's "best weight" is C11's, `X_RDW=0.035` (its measurement's best); run also at
  HEAD's own weight (0.03 with the side prices, `X_RDREAL=1` alone), so "at the same weight" is measured too.
- Speed: S1 (mxam600, 600 frames, q130, `--tune animation`, `--refs 7 --workers auto`, as `speed_ab.ps1`),
  `CELV2_PROFILE=1`, all six configurations in turn, 3 rounds, means. RTX 5090, encodes on the upper 24 threads of
  48; another agent's encodes ran beside these (machine limit 2), so absolute times are under load; the rounds
  agree within 1% on CPU and 5.5% on fps (off's 9.30 to 9.81).

## G-a: `CELV2_WIDE=1`, `6`, `16` against off

BD-rate (%), YUV 6:1:1 / Y:

| Source | W1 | W6 | W1 + W6 |
|---|---|---|---|
| anime A | +0.40 / +0.28 | -0.33 / -0.31 | +0.49 / +0.37 |
| anime D | +1.12 / +1.05 | +0.51 / +0.41 | +1.24 / +1.20 |
| anime B | +0.35 / +0.14 | -0.44 / -0.56 | -0.16 / -0.36 |
| anime E | +0.05 / -0.20 | +0.11 / +0.09 | +0.25 / +0.05 |
| anime F | +0.43 / +0.21 | -0.03 / +0.00 | -0.30 / -0.49 |
| live A | +0.54 / +0.35 | +0.39 / +0.37 | +0.69 / +0.50 |
| crowd_run | +0.54 / +0.47 | +0.21 / +0.20 | +0.65 / +0.50 |
| park_joy | +0.33 / +0.25 | +0.20 / +0.18 | +0.60 / +0.51 |
| **Mean** | **+0.47 / +0.32** | **+0.08 / +0.05** | **+0.43 / +0.29** |
| Stage 2 (Y, before the side prices) | +0.45 | -0.15 | not run |

Speed, S1 (CPU a frame, fps; the RD pass with its transforms and quantization, a frame):

| | CPU ms a frame | fps | RD pass ms a frame |
|---|---|---|---|
| off | 1772 | 9.54 | 1109 |
| W1 | 2868 (+61.8%) | 6.78 (-28.9%) | 2572 |
| W6 | 3826 (+115.9%) | 5.29 (-44.6%) | 3094 |
| W1 + W6 | 4893 (+176.1%) | 4.30 (-55.0%) | 4157 |

**Reading (spec: "Under -0.5% for all three: row 1 waits for B").** All three are above -0.5%, all three are
worse than off: row 1 (more inter trials in the GPU's batch) waits for diagnosis B. W1 has not moved since the side
prices (+0.45% Y then, +0.32% Y now; 5 of 8 sources worse on both metrics); W6 lost its -0.15% (now +0.05% Y). The
pass finds better-looking MVs and pairs but cannot price them: what W1 adds is the MV difference, the part the side
prices leave out.

## G-b: `X_RDREAL` (C11) on HEAD

BD-rate (%), YUV 6:1:1 / Y, against HEAD (side prices on, weight 0.03):

| Source | `X_RDREAL`, `X_RDW=0.035` | `X_RDREAL`, 0.03 | Check: both side prices off, real 0.035 against rough 0.025 |
|---|---|---|---|
| anime A | +0.80 / +0.83 | +0.81 / +0.62 | -1.11 / -0.67 |
| anime D | -0.00 / +0.24 | +0.10 / +0.01 | -0.60 / -0.16 |
| anime B | -1.37 / -1.20 | -1.34 / -1.42 | -3.27 / -2.69 |
| anime E | +0.44 / +0.60 | +0.40 / +0.30 | -0.20 / +0.23 |
| anime F | +0.91 / +0.95 | +0.44 / +0.49 | +0.16 / +0.49 |
| live A | -1.09 / -0.57 | -0.89 / -0.72 | -2.57 / -1.12 |
| crowd_run | +0.14 / +0.51 | +0.41 / +0.50 | -0.74 / -0.18 |
| park_joy | +0.32 / +0.66 | +0.21 / +0.45 | -0.27 / +0.23 |
| **Mean** | **+0.02 / +0.25** | **+0.02 / +0.03** | **-1.07 / -0.49** |
| C11, 2026-11-12, against 648b2a7 | -1.16 / -0.56 | (0.025: -0.45 / -0.35) | |

Speed, S1:

| | CPU ms a frame | fps | RD pass ms a frame |
|---|---|---|---|
| off | 1772 | 9.54 | 1109 |
| `X_RDREAL`, 0.035 | 6313 (+256%) | 3.39 (-64.5%) | 5593 |
| `X_RDREAL`, 0.03 | 6310 (+256%) | 3.42 (-64.1%) | 5615 |

**Reading (spec: "Under -0.4%: both stop").** +0.02% YUV at either weight: rows 3 (a fitted rate table) and 4 (the
exact price in the GPU's TCQ) stop. The check column says why, and that the port is sound: with HEAD's side prices
off (`X_SIDE=0` on both builds) the same `c11.exe` gives C11's own result again (-1.07 / -0.49% against -1.16 /
-0.56%). So C11's gain and the side prices' (YUV -1.04% at 120 frames, a9d5670) are the same gain, taken once: with
the side information priced from the CDFs, pricing the residual as coded no longer re-ranks blocks on average. Two
sources still gain on both metrics (anime B -1.3%, live A -0.9 to -1.1% YUV) and five lose; that is a per-source split,
not a ceiling for a table. The CPU cost on S1 is far above C11's +38% (that was g_aa with `--workers 1`): the pass
goes from 1.1 to 5.6 s a frame.

## Against tried-not-kept

- W1 ("RD pass: each reference's best MV per block", revisit when the pass models the real MV cost): the revisit
  condition is half met (flags and NEARMV / NEWMV priced, the MV difference not) and W1 still loses, +0.47% YUV.
  The row stands; the MV-difference row (2026-11-12) is still the missing half.
- W6 (every pair): no row of its own (Stage 2's table only); its -0.15% Y is gone on HEAD (+0.08% YUV, 2.2x CPU).
- W2 (full search) and W3 (real cost per 64x64, and its key-frame-only row of 2026-11-10): not part of G-a; not run.
  W2 belongs to row 6's gate (B's ceiling run with `CELV2_WIDE=2`).
- C11 (the residual priced as coded): its revisit condition (C17's GPU scoring, or a cheap real-cost path) no longer
  applies as written: on HEAD there is nothing to gain at any cost. A new revisit condition: the side prices change
  (the gain was shared with them), or a source class like anime B / live A gets its own setting.

## What follows (the spec's order)

G-a and G-b both fail: rows 1, 3 and 4 do not start on their own. Row 2 (pruning) goes ahead whatever B says.
Diagnosis B's S / C split decides the rest; with G-b failing, "B's S 60% or more: row 3" no longer has a residual
price to fit, so S would point at the side prices' MV part instead.

## Outputs

<home>\celv2-bench\deeper-gates: `bd_<run>\bd.csv` and `bd.txt` (w1, w6, w16, rdreal035, rdreal030,
side0_rdreal035), `speed_s1.csv`, `speed_log_<cfg>.txt` (first round's profile), `head.exe`, `c11.exe`,
`c11-on-6d6552b.patch` (the port), `run_gates.ps1`, `run_side0.ps1`.

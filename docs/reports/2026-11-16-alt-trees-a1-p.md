# Row 1's follow-ups and row 4's mechanism: the weight cell, A1, `--alt`, kind p (2026-11-16)

Specs: docs/superpowers/specs/2026-11-15-mv-stack-price-design.md (amended e0f9bbd) and
docs/superpowers/specs/2026-11-16-alt-trees-design.md (7939d9f). Branch gate/mv-stack-price; all gates
tools/c17/bd_run.py, 33 frames, the 8 sources, q100-190, BD-rate YUV 6:1:1 / Y / SSIMULACRA2. Other sessions'
encodes ran beside these; work dirs under celv2-bench\c17\mvs_gate.

## The weight cell (price alone, pass weight 0.025, against HEAD)

| `X_MVW` | YUV mean | Y | SSIMULACRA2 | anime A | md | anime B | anime E | ab | live A | crowd_run | park_joy |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1.0 | +1.155 | +1.228 | +0.544 | +1.922 | -1.225 | +0.386 | +1.378 | +1.363 | +0.496 | +3.361 | +1.557 |
| 0.5 | +0.601 | +0.569 | +0.374 | +1.278 | -1.168 | +0.423 | +0.500 | +1.057 | +0.182 | +1.817 | +0.716 |
| 0.25 | +0.475 | +0.315 | +0.298 | +0.973 | -0.303 | +0.261 | +0.417 | +0.840 | +0.195 | +1.085 | +0.336 |
| 0.125 | +0.385 | +0.193 | +0.460 | +0.673 | -0.263 | +0.288 | +0.313 | +0.176 | +0.754 | +0.881 | +0.262 |

The loss falls steadily as the weight on the difference bits falls, with no minimum below 0: the price hurts at
any weight. What is left at 0.125 is about what the pass weight 0.025 alone cost when it was swept (+0.35% YUV
against 0.03, pipeline.cpp's note), and anime D's gain goes with the weight too (-1.23% to -0.26%).

## A1: the price inside the leaf only (`X_MVA1=1`, d563302)

`block()` chooses its trial by the priced J and hands `square()` that trial's J with today's side bits, so the
partition is chosen as without the price. Run 1's stacks, the pass weight HEAD's 0.03, against HEAD:

| Cell | YUV mean | Y | SSIMULACRA2 | anime A | md | anime B | anime E | ab | live A | crowd_run | park_joy |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `X_MVW` 1.0 | -0.097 | -0.023 | -0.629 | +0.049 | -0.614 | -0.196 | +0.124 | **+0.339** | -0.327 | +0.039 | -0.188 |
| `X_MVW` 0.5 | -0.138 | -0.173 | -0.538 | -0.253 | -0.726 | -0.047 | +0.048 | **+0.410** | -0.374 | -0.001 | -0.159 |
| 1.0, `X_MVN` | -0.018 | -0.015 | -0.195 | **+0.357** | -0.599 | -0.234 | **+0.589** | -0.397 | -0.174 | **+0.440** | -0.129 |
| 0.5, `X_MVN` | **-0.259** | -0.315 | -0.252 | -0.333 | -0.484 | -0.270 | **+0.459** | -0.922 | -0.268 | -0.036 | -0.214 |

Line (YUV mean -0.3%, no source over +0.3%, SSIMULACRA2 mean no worse than 0%): **missed in every cell**, the
nearest 0.5 with `X_MVN` (-0.259%, anime E +0.459%). Keeping the partition as today turns stage A's +0.47 to
+1.16% into -0.02 to -0.26%: the split was where the price lost, as the mechanism check suggested.

## `--alt <kinds>` (bfca954)

The design's mechanism: per kind the pass decides the 64x64 again with that kind's `RdPassParams` field set
(r `per_ref`, c `all_pairs`, w `full_search`, q `subpel` (new: diagnosis B's `X_SUBPEL` as a field), l each of
`X_ALTS`'s weight and block bits (default 0.0125:12, 0.05:12, 0.025:24), p `alt_mvs` and `stack_trials` in the
gate build), on the CPU with no GPU slots; a tree that differs from the first and from the alternatives before
it goes into `SbDecision::alts` after row 5's; `trial_64()` keeps the least J. Row 5 (t1/intra-in-inter, at
ca00d87: its default flip was not there) is merged (8db9b1a). CELV2_RD_STATS: per kind, offered and coded.

Checks: off (no `--alt`, no `--intra64-alt`): S1 33 frames, g_aa, g_yo md5 equal to 55e0f9c. g_ab 17 frames with
`--intra64-alt 2` and `--alt rcwql`, and with `--alt p`: the same bytes at `CELV2_RD_SHARE` 0 and 8 and
`--workers` 1 and 2; avmdec's output equal to `--recon`. cli_intra64_inter runs `--alt rcwql` too.
bd_run.py gained `ARGS` (options for both builds) for the gates against the default with `--intra64-alt 2`.

## Kind p (A2): the priced tree as an alternative

`--alt p`, `X_MVS_IN` = run 1's stacks (HEAD's encode, without `--intra64-alt`), `X_MVW` 1.0 with the stack
trials; against the default with `--intra64-alt 2` (both `gate.exe`, ARGS `--intra64-alt 2`):

| Source | YUV | Y | SSIMULACRA2 |
|---|---|---|---|
| anime A | -1.021 | -0.914 | -0.448 |
| anime D | -2.091 | -1.798 | -1.221 |
| anime B | -1.518 | -1.358 | -1.479 |
| anime E | -1.544 | -1.329 | -1.149 |
| anime F | -1.792 | -1.549 | -1.293 |
| live A | -0.944 | -1.004 | -1.583 |
| crowd_run | -0.431 | -0.264 | -0.591 |
| park_joy | -0.705 | -0.547 | -1.225 |
| **Mean** | **-1.256** | **-1.095** | **-1.124** |

**Passes** the single-kind gate (-0.2%, no source over +0.3%, SSIMULACRA2 mean no worse than 0%): every source
gains on all three measures. S1 (33 frames, q130, `--intra64-alt 2`): 14880 inter 64x64s, kind p offered on 4295
(29%) and coded on 801 (5.4% of all); row 5's intra on 223. CPU a frame 3.15 s without it, 4.95 s with it
(+57%; two runs each, other sessions' encodes beside them).

## Not done yet

Kinds w (with anime D q100 frame 24's check), c, r, q, l; the kept kinds together; the 120-frame final.

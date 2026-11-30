# Cell 1b2: CDEF on skip_txfm blocks, chosen per frame

Date 2026-11-20. Built on t10/skip-txfm at 4936c47 (worktree <home>\wt-sk). Plan:
docs/reports/2026-11-19-try-all-candidates-plan.md, "skip_txfm cell 1b at 120 frames".

## Why

1b (`--skip-txfm 1 --cdef-skip 1`) is −0.190% YUV at 120 frames and fails two lines: the mean (−0.2) and
md (+0.362, V +1.004, worst frame's SSIMULACRA2 −4.3). 1b sets the sequence to "always on": every frame
filters its skip_txfm blocks. The base filters none of them. 1b2 lets each frame take the better of the two.

## What the syntax gives (AVM v1.0.0, read)

- The sequence has three states (av2_common_int.h:197 to 211): DISABLED, ALWAYS_ON, **ADAPTIVE**. The
  sequence header's two bits already written by src/bitstream/seq_header.cpp:256 to 258 give ADAPTIVE as
  "not always on, not disabled".
- With ADAPTIVE the frame header carries **one bit**, `cdef_on_skip_txfm_frame_enable`, after
  `nb_cdef_strengths` and only where `cdef_frame_enable` is 1 (decoder/decodeframe.c:3199; avmenc's writer
  encoder/bitstream.c:3845).
- Frame bit 0: an 8x8 whose blocks are skip is not filtered (common/cdef.c:86), and a skip_txfm block
  reads no index (decoder/decodemv.c:99, 127): a 64x64 unit's index is read at its first block that codes
  a residual. That is the base's frame.
- Frame bit 1: every 8x8 is filtered and the unit's first block reads the index. That is 1b's frame.
- avmenc does not choose: with the sequence not DISABLED it sets the frame bit to 1 (pickcdef.c:424 to
  427). There is no reference decision to copy.

So "per frame" decides **the frame bit**, nothing finer. The strength set and each unit's index are chosen
as today, for the frame bit that won.

## The decision

J over the frame, both ways, with what `CodecState::cdef()` (src/state/codec_state.cpp:960) already
computes: squared error against the source over the three planes, plus `sse_per_bit` times the bits of
the unit indices and of the frame's strength set.

- J0: frame bit 0. The units are those with a coded residual; skip 8x8s are left as deblocked.
- J1: frame bit 1. All units; all 8x8s filtered.
- The frame takes the smaller; a tie takes 0. A frame whose search ends with `cdef_frame_enable` 0 has
  no bit to send.

**CPU: one filtering pass, not two.** CDEF filters each 8x8 from the deblocked frame, never from another
8x8's output, so a unit's error at a strength pair splits by 8x8: the skip 8x8s' filtered error, the
others' filtered error, and the skip 8x8s' unfiltered error (no filtering). The search accumulates the
first two apart; table 1 is their sum, table 0 is the second plus the third. `celv2::cdef_choose_set()`
runs twice (once per table and unit list), which is arithmetic on tables. The damping step runs on the
winner only. Allowed: the CdefSearch stage's CPU up to 1.1x 1b's; over that, stop and report. The
implementer reads `is_8x8_block_skip()` first: the split must use its definition, not skip_txfm of one
block.

## What changes

- `--cdef-skip 2`: the sequence ADAPTIVE, the frame bit chosen by J. `--cdef-skip 1` stays 1b
  (ALWAYS_ON), `--cdef-skip 0` the default.
- The frame header writes the bit where avmenc's does. (Find CelV2's writer of `nb_cdef_strengths`; the
  grep for the frame flag in src finds only codec_state.cpp today.)
- **The unit index's place depends on the frame bit, and the block writer runs before the bit is known**
  (src/bitstream/block_writer.cpp:504 to 508 decides on the sequence state; the index itself is filled at
  replay, src/core/encoder.cpp:2010). With ADAPTIVE the log must hold both places for a unit (its first
  block, and its first block with a residual), and replay emits at the one the frame bit selects. This is
  the build's one hazard; the in-process decode on a clip with frames of both kinds is its test.
- `cdef_transmitted` and the "block spanning units" check of codec_state.cpp follow the frame bit, not
  the sequence state.

## What must hold

- `--cdef-skip 0` = the default's bytes; `--cdef-skip 1` = 1b's bytes (gate_sk3.exe, md5 of the stream).
- test_cli case: `--cdef-skip 2` decodes in-process, prints the count of frames with the bit 1 and with
  the bit 0, and fails unless both are over 0 on its clip.
- avmdec and upstream dav2d main equal `--recon`. dav2d's ADAPTIVE path has not been exercised by any
  CelV2 stream; if it fails, the cell stops there and is reported (the rule of `--ref-slots 16`).
- One md5 over 3 runs each at `--workers` 1 / 2 / auto.

## The gate

`--skip-txfm 1 --cdef-skip 2`, 8 sources x 4 q, 33 frames then 120.

- **Reused**: the base rows and 1b's rows of gate_sk3.exe in celv2-bench\sk (33 and 120 frames), on the
  condition that the new exe gives the base's and 1b's bytes with the switch at 0 and 1 at q130 on all 8
  sources. Only the 32 rows of the new cell are encoded at each length.
- **Pass or fail is against the base** (the common gate: 33 frames mean YUV −0.1 or md/ab −0.5; 120
  frames mean −0.2, no source's YUV over +0.3, no Y over +1, SS2 ≤ 0).
- **Beside it, against 1b**: the same table as differences, and md's row, md's V and each source's worst
  frame's SSIMULACRA2 fall.
- Printed by source and q: the share of frames with the bit 1 (all, and by frame level), and the CPU.

What the numbers decide:

- Passes at 120: the default is `--skip-txfm 1 --cdef-skip 2`; one "Speed debt" row.
- md's V still over +0.5% at 33 frames: 1f is built next (the flag only where the chroma residual is zero
  or under a floor), and 1b2 goes to 120 only if its mean is better than 1b's.
- The bit is 1 on over 95% of frames on every source: the cell is 1b by another name; closed, 1f next.

A guess: each frame's own error cannot be worse than both of its choices, so what is left of md's loss
after 1b2 is what later frames inherit from a reference, and that is 1f's or 1d's to fix.

# Real-time mode (`--preset rt`): design toward 16K60 on one RTX 5090

Date: 2026-11-25 (written 11-24 evening). Branch: feat/intra-rd. Status: design, nothing built or measured for it yet.
Deadline (user): design, prototype, bug fixing and tests by Thursday 2026-11-26.

Target: 15360x8640, 60 fps, 4:2:0 8 bit: 16.7 ms a frame, 199 MB a frame, 11.9 GB/s of raw input.

Every number marked "est." is an estimate made from the code and the figures in section 1; none of them is measured.
Step T0 and the reports of T3-T5 replace them.

## 1. What is reachable by Thursday

**16.7 ms a frame end to end at 16K will not be reached by Thursday.** Two days buy a path that is valid, exact and
measured, and whose GPU part is near the budget; the CPU part (the block writer on AVM's decoder state) stays far above it.

Measured starting point (docs/reports/2026-11-08-speed-step0.md:60-85 and the task's figures):

| | 16K | 1080p |
|---|---|---|
| v0.3.0-era default | 0.151-0.162 fps | 6.3 fps |
| today's default | 0.02-0.05 fps (est.) | ~1.1 fps |
| the 5090's decision kernels alone | 970 ms a frame (me 262, cost inter 264, cost intra 145, finalize 267, other 32) | 37 ms (refs 2) |
| coder rows' share of the frame wall | | 91% |

### The Thursday deliverable

1. `celv2enc --preset rt` (alias `--realtime`): low-delay P, one reference, fixed qindex, a hard-cut tool set (section 3).
   P frames get their motion search, block decision, transform, quantization and **reconstruction** on the GPU; the CPU
   only writes symbols, by tiles.
2. Valid AV2: avmdec and upstream dav2d both equal `--recon` on every gate row (section 7), at 1080p and at 16K.
3. Measured on the 5090: fps at 16K, 8K, 4K and 1080p (whole encode, and P frames alone), the GPU's ms per kernel, the
   CPU's ms per stage. The B50 at 1080p and 4K if it costs under an hour.
4. BD-rate against today's default at 1080p, 8 sources, 33 frames (PSNR-YUV 6:1:1, Y beside it, SSIMULACRA2).
5. A ranked gap list to 16.7 ms, each gap with its measured cost and the change that removes it.

### Expected on Thursday (est.)

| | 1080p | 16K |
|---|---|---|
| GPU work a P frame (upload, pyramid, search, block kernel, download) | 1-3 ms | 30-80 ms after T4a; the kernels alone 15-40 ms |
| CPU block writer a P frame | 10-30 ms | 0.3-2 s (the limit) |
| fps, P frames | 30-100 | 0.5-3 |
| bits against today's default at equal PSNR-YUV | +150% to +400% with whole-2-pel MVs (T3); +80% to +200% with exact sub-pel (T6) | not measured (no 16K BD set) |

So Thursday's 16K figure is expected 5x to 30x short of 60 fps, against 400-3000x for today's default. The remaining gap
is the CPU writer (section 9, gaps 1-2), which needs its own lean symbol writer: more than two days.

### In

Low-delay P with 1 reference; 16x16 inter blocks with DCT 16x16 luma and 8x8 chroma; skip blocks merged to 32x32 and
64x64 (T4a); whole-2-pel MVs first, exact AV2 sub-pel prediction as T6 if T3 is green in time; in-loop filters off; tiles
by the rt rule; fixed qindex; the keyframe by today's CPU path with the rt tool set; an exactness check mode
(`--rt-check`); tests and gates of section 7.

### Out (each is in the gap list or section 8)

Intra blocks in P frames; a real-time keyframe; deblocking, CDEF, CCSO, loop restoration on the GPU; rate control;
B frames, 2+ references, compound; 10 bit; partitions below 16x16 and rectangles; transform types other than DCT_DCT,
TCQ, IST, CCTX; TPL, AQ, psy, scene cuts, film grain; `--workers` above 1; `--target-size`, `--target-vmaf`; the GUI and
the AviUtl2 plugin; a 16K60 input device (frames are preloaded in RAM); 2 GPUs at once.

## 2. Why this cut: where the 16.7 ms goes

- **The serial dependence that keeps today's coder on the CPU is intra prediction and the coder's RD trials.** An inter
  block's prediction reads the reference frame only; with no intra blocks, no OBMC/warp/inter-intra and no loop filter, a
  P frame's reconstruction has no dependence between blocks, so one GPU dispatch reconstructs the frame, and the CPU needs
  no pixels at all: only MVs, flags and quantized levels.
- **The GPU budget fits in principle.** ~13k FP32 ops and ~225 bytes of DRAM traffic a pixel at 16K60 (the 5090). The
  rt kernels need, per pixel (est.): pyramid 2 ops, search on levels 1-3 ~150 SAD ops, block kernel ~300 integer ops
  (prediction copy, 2 forward and 2 inverse DCT passes, quantization), under 20 bytes of traffic.
- **The CPU budget does not fit with today's writer.** 46 threads x 16.7 ms = 767 core-ms a frame; 16K has 518,400
  16x16 cells and 32,400 64x64 superblocks: 1.48 us a cell, 23.7 us a 64x64. BlockWriter on MACROBLOCKD / the mode-info
  grid (MV stack, contexts) costs several us a block (est.). Real time needs most of the picture in 64x64 skip blocks
  and/or a lean writer.
- **Input.** 199 MB a frame: one thread's memcpy into the staging buffer is ~20 ms (est. 10 GB/s), so the reader writes
  straight into the mapped staging buffer on 4+ threads (T4c). No disk here reads 11.9 GB/s: the runs preload frames
  (a16k33.y4m is 6.6 GB) and loop them. Upload: 199 MB at PCIe 5 x16 (63 GB/s nominal) is 3.2 ms; real ~8 ms (est.,
  T0 measures it; the slot's link width is unchecked).

## 3. Architecture

### 3.1 Frame structure and tool set

| Item | rt | Where it is set today |
|---|---|---|
| GOP | frame 0 KEY, then P frames, each referencing the frame before | `--bframes 0`: lone frames, src/chunk_coder.cpp:548 |
| References | `refs = 1`, 8 slots | SeqConfig::refs, src/bitstream/seq_header.h:20 |
| Superblock | 128 coded over 64x64 decisions, as today | seq_header.cpp:76; compose_sb(), encoder.cpp:1544 |
| Blocks (P) | 16x16 inter; 32x32 / 64x64 where merged (T4a: skip only) | DecisionMap, src/gpu/decision_map.h |
| MVs | whole pels in multiples of 2 (T3); eighth-pel-coded quarter pels (T6) | fr_mv_precision stays QTR_PEL, codec_state.cpp:572 |
| Interpolation | EIGHTTAP_REGULAR | codec_state.cpp:575 |
| Transform | DCT_DCT, TX_16X16 luma, TX_8X8 chroma, TX_PARTITION_NONE | encoder.cpp:424-431 |
| Quantizer | plain dead zone, no TCQ, flat (no qmatrix), fixed qindex | SeqConfig::tcq; dequant_coeff(), src/core/quant.cpp:22 |
| Off | rd_pass, tcq, ist, cctx, mrls, amvd, flex_mv, tmv, cfl, mhccp, interintra, warp, compound, intra_tx_part, skip_txfm trial, screen, film grain, deblock, cdef, ccso, lr, lr_uv, global motion search | SeqConfig, seq_header.h:29-111; set_global_motion(), encoder.cpp:1877 |
| Frame loop | no scene cut, no key filter, no gop trial, no TPL/AQ/PAQ/psy, `--keyint 0` | LoopConfig, src/chunk_coder.h:82 |
| CDF update | on (disable_cdf_update 0), as today | codec_state.cpp:597 |
| Workers | 1 (one stream, one GPU); `--workers N` accepted and without effect | main.cpp:833 |

BAWP, the MV bank and 5 DRL candidates stay as the sequence header has them (seq_header.cpp:85-92): BlockWriter codes
the per-block flags as it does today with the tools' choices off.

The keyframe: today's path (VulkanEngine's intra decisions, TileCoder on the CPU) with the rt tool set. Its
reconstruction (`Encoder::last_recon()`) is uploaded as the GPU's first reference. At 16K it takes seconds (est. 3-10 s):
the fps report gives P frames alone and the whole run.

### 3.2 Stages

```
reader (RAM) -> staging -> [GPU] upload -> pyramid -> me levels 3,2,1 -> rt_block -> (rt_merge, rt_pack) -> download
                                                         |                 |
                                                         ref pyramid <- recon planes (stay on the GPU)
[CPU] DecisionMap from cells -> Encoder::code(): tiles x rows -> BlockWriter -> range coder -> frame header + tiles
```

GPU, per P frame:

1. **Upload** of the source's Y, U, V (8 bit) to device planes.
2. **Pyramid**: luma levels 1-3 by `Kernels::downsample` (vk_kernels.h:33). The reference's pyramid is the one built for
   the previous frame's reconstruction (step 6).
3. **Motion search**: `Kernels::me_level` (vk_kernels.h:40, shaders/me.slang, me_cell() in common.slang:134) on levels
   3, 2, 1 only, `refine` false. Level 1's 8x8 field is the 16x16 cells' field: MV = 2 x the level-1 vector, so whole pels
   in multiples of 2, and chroma's MV is a whole pel too. No new search code.
4. **rt_block** (new, one invocation group a cell): candidates = the search's MV and (0, 0) (bias kRtZeroBias toward
   zero); each MV clamped so the 16x16 block lies inside the visible picture; prediction = the reference's samples
   (a copy); residual; forward DCT (16x16 Y, 8x8 U, V); quantize; end of block by AV2's scan; dequantize; inverse DCT;
   reconstruction = clip(prediction + residual) written to the new reference planes; levels and the cell record out.
   A cell whose levels are all zero is a skip cell (skip_txfm 1). All integer arithmetic: the same bytes on any GPU.
5. **rt_merge** (T4a): four skip cells with one MV become a 32x32, four such 32x32 a 64x64; **rt_pack** (T4a): the coded
   cells' levels packed, so the download is the levels in use, not 398 MB.
6. **Reference pyramid** of the new reconstruction (downsample), for the next frame.
7. **Download** of the cell records and the levels to host buffers.

CPU, per P frame:

1. A `DecisionMap` built from the cell records: per 64x64, the tree Split / Split / None (or the merged nodes) and the
   leaves in coding order, each `BlockDecision{w4, h4, inter, mv, ref 0}`.
2. `Encoder::code()` (encoder.cpp:1847) as today: tiles, rows, SymbolLog, range coding, frame header, OBUs. TileCoder in
   rt mode takes each transform block's levels and end of block from the frame's rt data and neither predicts nor
   transforms nor reconstructs.

Edge rule (T3): a 64x64 superblock not wholly inside the visible picture is **skip only** (every cell skip_txfm, levels
ignored, the GPU's reconstruction there is its prediction). The legalized tree gives leaves that are not 16x16 there
(encoder.cpp:1487 parse_tree()), which have no transform in this cut. 16K has no such superblock (15360 = 240 x 64,
8640 = 135 x 64). 1080p has its bottom 56 rows (5.2% of the picture) skip only: it costs quality there and is named in
the BD report; T5's optional item E lifts it.

### 3.3 Data between GPU and CPU

```
struct RtCell {            // one per 16x16 cell, raster over ceil(W/16) x ceil(H/16); 12 bytes
  int16_t mv_col, mv_row;  // 1/8 pel, as BlockDecision's
  uint8_t flags;           // bit 0 Y coded, 1 U, 2 V, 3 skip-only superblock, 4-5 merge level (0: 16, 1: 32, 2: 64; set on every cell of the block)
  uint8_t pad;
  uint16_t eob[3];         // Y, U, V
};
levels: int16, per cell 256 (Y, raster) + 64 (U) + 64 (V) = 768 bytes;
        T3: dense, at cell * 768;  T4a: packed, RtCell gains uint32_t at (the cell's first level; coded cells only)
```

16K: 518,400 cells: records 6.2 MB (8.3 MB with `at`), dense levels 398 MB. 1080p: 8,160 cells, 6.3 MB of levels.

### 3.4 Tiles

AV2's limits (AVM, read only): MAX_TILE_COLS / ROWS 64 (av2/common/enums.h:196-197); MAX_TILE_WIDTH 4096, MAX_TILE_AREA
4096 x 2304 (tile_common.h:60-61), scaled by level and tier (tile_common.h:65-81). 16K60 is level 7.1
(choose_seq_level(), seq_header.cpp:38; level.c:232-244: picture 142,606,336, display rate 8,556,380,160, **256 tiles,
32 columns**, 200 / 960 Mbps main / high). At level index 15, tier 0: width factor 4 (4096), area factor 8 (18.9 M
pixels): at least 4 columns and 8 tiles.

rt rule: tiles of about 960 x 1080: `tile_cols_log2 = ceil(log2(W / 960))`, `tile_rows_log2 = ceil(log2(H / 1080))`,
each clamped to 0..6 and by setup_tiles() (codec_state.cpp:803).

| | columns x rows | tiles |
|---|---|---|
| 16K | 16 x 8 | 128 |
| 8K | 8 x 4 | 32 |
| 4K | 4 x 2 | 8 |
| 1080p | 2 x 1 | 2 (rows within a tile run in today's wavefront) |

`--tile-columns` / `--tile-rows` override it (T4b sweeps 64 / 128 / 256 at 16K). Cost in bytes: today's default lost
+15% at 64 tiles at 16K (main.cpp:766); rt's loss is measured in T5. The tile layout depends on the picture size only,
never on `--threads`, so the bytes do not depend on the machine.

### 3.5 Pipelining (T4c)

Frame N's GPU work needs frame N-1's reconstruction, which is on the GPU when N-1's rt_block ends; it does not wait for
N-1's symbols. The CPU writer needs frame N-1's final CDFs, which it has, as it writes frames one after the other.

```
thread R: read / copy frame N+1 into staging slot (N+1) % 2
thread G: frame N:   upload, kernels, download into output slot N % 2
thread W: frame N-1: DecisionMap, Encoder::code(), write the temporal unit
```

Throughput = the slowest of the three, latency 3 frames, two staging slots and two output slots. T3 runs the three in
sequence (one frame at a time); T4c overlaps them. Bytes are the same either way (gate G2).

### 3.6 VRAM at 16K (8 bit)

| Buffer | Size |
|---|---|
| source Y + U + V, 2 slots | 398 MB |
| source luma pyramid levels 1-3, 2 slots | 87 MB |
| reference (reconstruction) Y + U + V + pyramid, 2 (read, write) | 485 MB |
| MV fields (levels 1-3), cell records | 25 MB |
| levels, dense, 2 slots (T3) / packed (T4a, est. 1/8) | 796 MB / 100 MB |
| staging (host visible): 2 source slots, 2 output slots | 398 MB + outputs |
| **rt total** | **~1.8 GB** (T3), plus the VulkanEngine's own for the keyframe (it runs 16K today, layout by vk_phase_layout()) |

The 5090's 32 GB is not a limit. The B50 (16 GB) fits too.

## 4. Reuse and new

### Reused as it is

| Piece | Where |
|---|---|
| Vulkan context: buffers by device address, batches, host buffers, copies, time stamps (CELV2_VK_TIMES) | src/vk/vk_context.h:38-116 |
| Downsample and the pyramid search kernels | vk_kernels.h:33, :40; shaders/downsample.slang, me.slang, common.slang:85-172 (sad8, me_search, me_cell) |
| Source upload pattern (planes, staging) | vk_engine.cpp:481-523 (upload_uv, upload) |
| Kernel-class pattern (own SPIR-V, own scratch, optional) and its CMake block | src/vk/vk_fs.h; CMakeLists.txt:124-134 |
| AV2 scan tables on the GPU | rd.slang's `Frame::scan` and its upload in vk_engine.cpp (rd setup, :252-420) |
| Dequantization formula | dequant_coeff(), src/core/quant.cpp:22 |
| Keyframe: VulkanEngine intra decisions + TileCoder | pipeline.cpp:178-226; vk_engine.cpp:573 |
| Frame setup, reference slots, tiles, header, OBUs | Encoder::begin() encoder.cpp:1684; CodecState::begin_frame(); setup_tiles() codec_state.cpp:803; write_frame_header() |
| Tile and row threading, SymbolLog, range coding | Encoder::code(), encoder.cpp:1894-2016 |
| Tree legalization, 128 over 64 | compose_sb() encoder.cpp:1544; parse_tree() :1487; code_row() :1568 |
| Block syntax: partition, inter mode and MV against the DRL, skip_txfm, coefficients | BlockWriter (src/bitstream/block_writer.h:86, :89, :134; `coeffs()` called at encoder.cpp:1165; `set_skip_txfm` at :2572) |
| Low-delay P loop | ChunkCoder, lone frames, chunk_coder.cpp:548 |
| In-process AVM decode for tests | src/verify/avm_decode.h:12, :24 |
| Kernel = CPU reference bit for bit, as a test | tests/test_vk_kernels.cpp, src/gpu/kernels_ref.cpp (the convention) |

Not reused: cost.slang, finalize.slang, rd.slang, fs.slang (`CELV2_FS_GPU`), the G1 RD share, SbOut (24 KB a superblock):
they serve the candidate-and-RD design whose cost is the 970 ms. The Lee DCT (rd_lee_gen.slang) is fp64 and has no exact
inverse on the GPU: rt uses AVM's integer butterflies both ways.

### New

| Piece | File | Notes |
|---|---|---|
| rt kernels | src/vk/shaders/rt.slang (entries rt_block; T4a: rt_merge, rt_pack), src/vk/shaders/rt_pred.slang (the prediction functions; T6 edits only this) | integer only |
| Their host class | src/vk/vk_rt.h, vk_rt.cpp: `celv2::vk::RtKernels` | as vk_fs.h |
| CPU reference | src/core/rt_ref.h, rt_ref.cpp | forward DCT ported from avm/av2/encoder/hybrid_fwd_txfm.c:65 (size 8), :112 (size 16) and its 2-D shifts, keeping AVM's licence notice; the inverse **is** AVM's (av2_inverse_transform_block -> inv_txfm_c, av2/common/idct.c:643, :57, :95), already linked. Do not include av2/encoder headers (ctest no_encoder_includes) |
| rt engine | src/vk/vk_rt_engine.h, vk_rt_engine.cpp: `RtEngine` | owns planes, pyramids, RtKernels, slots; `set_reference(const Frame420&)`, `code(const Frame420&, int qindex) -> RtFrame`, `download_recon(Frame420&)`; one Context kept for the process |
| Coder hook | src/core/encoder.cpp, encoder.h | `Encoder::set_rt(const RtFrame*)`; TileCoder: code_block (:2512) takes the cell's skip flag, no skip trial; code_inter_block (:392-415) no av2_build_inter_predictors; residual_code (:1056-1177) levels given, no residual_of / fwd_dct / quantize / inverse |
| Pipeline hook | src/pipeline.cpp:178-226, pipeline.h | P frame with `cfg_.rt`: RtEngine in place of launch / collect; after a keyframe `set_reference(enc_.last_recon())`; `last_recon()` downloads on demand |
| Preset | src/main.cpp:515 (`--preset rt`), :753-775 (tiles), SeqConfig::rt | sets section 3.1's table; rejects the options listed "Out" |
| End of frame without pixels | src/state/codec_state.cpp:2633-2694 | T4b: in rt, no filters, no copy_recon (a 400 MB copy at 16K) |
| Bench | tools/rt_bench.cpp | T0 |
| Tests | tests/test_rt_kernels.cpp, tests/test_rt_pipeline.cpp | section 6 |

### `--rt-check` (the debugging tool; T3)

With `--rt-check` (and in test_rt_pipeline) TileCoder does today's pixel work too, from the **given** levels: AVM's
prediction (encoder.cpp:412), dequant_coeff() and av2_inverse_transform_block (:1171), so the CPU frame buffer holds what
a decoder will hold. After each frame the GPU's reconstruction is downloaded and compared; the first differing cell is
reported as `frame, plane, x, y, skip?` (a skip cell differing: the prediction; a coded cell: transform or
dequantization), and the run fails. It also asserts, per leaf, that a cell flagged coded is a 16x16 leaf aligned to the
cell grid (the edge rule holding). This is the decoder's result without running a decoder, per block.

## 5. Steps

Each step is one commit (or a short series) on its own branch / worktree, with its test, merged by the main session.
Builds are suspended 2026-11-25 09:00-~10:30 (R5): code may be written then, not built. Hours are agent hours (est.).

| Step | What | Files | Group | Hours | Needs |
|---|---|---|---|---|---|
| T0 | GPU throughput bench at 16K, existing kernels only: upload, pyramid, me levels 3-1 with 1 reference, a download of 6 MB and of 398 MB; ms per stage, 5090 and B50, a16k / a8k / a4k / a1080 | tools/rt_bench.cpp, CMakeLists.txt (one add_executable), docs/reports/2026-11-25-rt-step0.md | A | 2 | - |
| T1 | `--preset rt` tool set on today's CPU path (no GPU change): the flags of 3.1, tiles rule, global motion search off, deblock off | src/main.cpp, src/bitstream/seq_header.h (SeqConfig::rt), src/core/encoder.cpp:1877, tests/test_cli.cpp | B | 3 | - |
| T2 | rt kernels and reference, alone: rt_block, RtKernels, rt_ref, unit tests | shaders/rt.slang, rt_pred.slang, vk_rt.*, core/rt_ref.*, tests/test_rt_kernels.cpp, CMakeLists.txt (rt.slang block, test) | C | 5 | - |
| T0b | rt_block added to rt_bench: the whole GPU frame's ms at 16K | tools/rt_bench.cpp | A | 1 | T0, T2 |
| T3 | Minimal end to end: RtEngine, Pipeline and coder hooks, `--rt-check`, dense levels, stages in sequence | vk_rt_engine.*, pipeline.*, encoder.*, tests/test_rt_pipeline.cpp | one agent | 6 | T1, T2 |
| T4a | GPU: rt_merge (32 / 64 skip blocks), rt_pack (packed levels), the DecisionMap builder's merged nodes | rt.slang (not rt_pred.slang), vk_rt.*, rt_ref.*, vk_rt_engine.cpp | D | 4 | T3 |
| T4b | CPU: no pixel work at the frame's end in rt, tile count sweep at 16K, a sampler profile of the writer (tools/sampler), the cheap wins it shows | codec_state.cpp, encoder.cpp, docs/reports | E | 4 | T3 |
| T4c | Pipelining of 3.5 and the preloading reader | src/rt_loop.h, rt_loop.cpp (new), main.cpp (the call), pipeline.cpp (code() split into its GPU and CPU halves) | F | 5 | T3; only if T3 is merged by Wed 23:00 |
| T6 | Exact AV2 sub-pel prediction: chroma half pel (odd whole-pel luma MVs), then luma half and quarter pel with a level-0 refinement of the search's MV; block borders by clamped reads as AVM's extension | rt_pred.slang, rt_ref.* (prediction part), tests | G | 6 | T3; only if T3 is merged by Wed 23:00 |
| T5 | Measurements and tests: fps table, kernel and stage times, BD at 1080p, all gates, ctest, /review-team on the rt diff, the report with the ranked gap list; optional E: residuals in edge superblocks | docs/reports/2026-11-26-realtime-16k.md | main session | 4 | T3 (+ what of T4 / T6 is merged) |

Parallel: T0, T1, T2 at once (A, B, C: disjoint files but CMakeLists.txt, where each adds its own block: merge T0, then
T2). After T3: D, E, F, G at once (D and G share no shader file by the rt.slang / rt_pred.slang split; E and F share
encoder.cpp / pipeline.cpp only through T3's hooks: F edits pipeline.cpp, E does not).

Priority if time runs out: T3 > T5 > T4a merge > T4b > T6 > T4a pack > T4c.

### Schedule

| When (JST) | Work |
|---|---|
| Wed 11-25 until 09:00 | this spec committed; T0, T1, T2 agents start writing (no builds during R5) |
| Wed 09:00-10:30 | R5 alone on the machine |
| Wed 10:30-13:00 | T0 measured and reported; T1 gate (both decoders accept the tool set); T2 kernels against rt_ref |
| Wed 13:00-16:00 | T2 done; T0b; T3 starts on T1's merge (the coder hook first, RtEngine when T2 lands) |
| Wed 16:00-23:00 | T3: `--rt-check` green at 1080p, then both decoders, then 16K 3 frames |
| Wed 23:00-Thu 09:00 | T4a, T4b, T4c, T6 in parallel (each with `--rt-check` and gate G1 before its merge) |
| Thu 09:00-14:00 | merges, bug fixing; /review-team on the rt diff |
| Thu 14:00-19:00 | T5: fps on a quiet machine, BD, gates, ctest |
| Thu 19:00-21:00 | report, gap list |

### Step notes

**T0.** No new shader. Source frames stand in for references. Times by `ctx.finish()` around each stage and by
CELV2_VK_TIMES. Report per stage and GPU. Decision rules read from it: search (levels 3-1) above 6 ms at 16K: T4b's list
gains "search diet" (kMeRange 8 -> 4 on level 1, src/gpu/inter_common.h:35; one centre instead of two); upload above
8 ms: the gap list's input item moves up; the 398 MB download's time sets T4a pack's priority.

**T1.** Proves both decoders accept the cut tool set before any GPU work, and gives the BD of "rt tools with today's
decisions" (quarter-pel search, partitions, intra in P), the ceiling for T3-T6. `deblock = false` has no CLI switch
today (codec_state.cpp:691; frame_header.cpp:152-156): an untested header path, so its gate row comes first.

**T2.** rt_block's exact rules, to be mirrored in rt_ref (the reference decides; the kernel matches it):
- candidate order: search MV, then zero; cost = SAD of luma 16x16; zero wins when `sad0 <= sad + kRtZeroBias` (16);
- MV clamp: `x + mv_x` in [0, W - 16], `y + mv_y` in [0, H - 16] (visible size), after which the choice is made;
- forward 2-D DCT and its shifts as AVM's fwd_txfm for TX_16X16 / TX_8X8 at bit depth 8;
- quantize: `level = (|c| * 2^(QUANT_TABLE_BITS + tx_scale) + round * dqv) / dqv` with round 1/3 (inter dead zone), dqv
  = av2_dc_quant_QTX / av2_ac_quant_QTX of the frame's qindex, level clamped to int16; exact form fixed in rt_ref;
- dequantize: dequant_coeff() (quant.cpp:22) with bd 8; inverse: AVM's;
- end of block: 1 + the last nonzero position in the default scan (the table rd.slang already uploads).
Tests: (a) random levels: the kernel's inverse = av2_inverse_transform_block, 10,000 blocks a size; (b) random and real
blocks: the kernel = rt_ref, every output byte; (c) a 256x256 frame pair: the frame function = rt_ref's; (d) forward then
AVM's inverse returns the residual within 1 at qindex 1's step. On every Vulkan GPU present.

**T3.** Order inside the step: (1) the coder hook fed by rt_ref on the CPU (no GPU): `--rt-check` and the in-process
decode agree on test frames; (2) RtEngine in place of rt_ref: same bytes as (1) (a test compares them); (3) the gates.
So a decoder mismatch is pinned to the coder hook or to the engine at once. test_rt_pipeline: 64x64-multiple and
non-multiple sizes (e.g. 256x256, 200x120), 5 frames, qindex 60 / 130 / 200: decode_frames() = the rt reconstruction.

**T4a.** Merging changes the bitstream (fewer partition and MV symbols), not the pixels: `--rt-check` and G1 again. A
merged block is skip only in this cut (no TX_32X32 / 64 here). rt_pack: a deterministic layout (prefix sum over cells in
raster order), so the bytes downloaded do not depend on the GPU's scheduling; the bitstream must equal T3's with
merging alone.

**T6.** The kernel's prediction must equal av2_build_inter_predictors for single-reference translation at bit depth 8:
EIGHTTAP_REGULAR's kernels by block size (av2_get_interp_filter_params_with_block_size, as encoder.cpp:1778-1779 reads
them), AVM's two-stage rounding (av2/common/convolve.c: not BlockPredictor's single rounding, encoder.cpp:1771-1798,
which is an approximation), chroma at sixteenths, reads outside the picture clamped. `--rt-check` is the oracle. Bytes
change (better MVs): new BD rows.

## 6. Tests added (all in ctest)

| Test | Checks |
|---|---|
| test_rt_kernels | T2's (a)-(d); skipped with a message where no Vulkan GPU |
| test_rt_pipeline | T3's decode equality; rt_ref path = RtEngine path; `--rt-check` passes; the same bytes with `threads` 1 and 0 |
| test_cli (extended) | `--preset rt` parses; the "Out" options are rejected with it; without it the configuration is unchanged |
| rt_bench smoke | 256x256, 3 frames, exits 0 |

## 7. Gates

| Gate | Rule |
|---|---|
| G1 validity | avmdec (<home>\avm\_build\Release\avmdec.exe) and dav2d (<home>\dav2d-upstream\build_main\tools\dav2d.exe; never <home>\dav2d) both equal `--recon`, md5 of every frame, on every row: 8 bench sources g_*.y4m x qindex {60, 130, 200} x 33 frames at 1080p; a4k.y4m and a8k.y4m 9 frames q130; a16k.y4m 9 frames q130 (and a16k33.y4m 33 frames once, in T5) |
| G2 determinism | the same stream md5: run twice; `--workers 1 / 4 / auto`; `--threads 1 / 0`; pipelined (T4c) against in sequence; `--rt-check` on / off. md at q130 33 frames and a4k 9 frames |
| G3 default unchanged | without `--preset rt`: md q130 33f = d96fcf38153d8e38059f208b6e30797d, yo = 58fcd4c942db6ec9a0c31bd419597e71, after every merge |
| G4 ctest | all tests pass (the default build and the gate builds the project keeps) |
| G5 speed, measured | 5090: fps of the whole run and of P frames alone at a16k33 (33 f), a8k, a4k, a1080 (preloaded, q130), the GPU's ms per kernel (CELV2_VK_TIMES=1 run, apart), the CPU's ms per stage (CELV2_PROFILE). B50: 1080p and 4K if under an hour. Other jobs paused, CPUs 2-47 (the mask in force); not a machine-alone speed run |
| G6 compression, measured | BD-rate rt against today's default, 8 sources, 33 frames, 4 qindex points each: PSNR-YUV 6:1:1, Y, SSIMULACRA2. Reported, no pass bar (a loss of this size is the mode's price). T1's "rt tools, today's decisions" row beside it |
| G7 cross-GPU | the 5090's and the B50's streams have the same md5 (md q130 33f): the kernels are integer only |

G1-G4 are pass / fail for each merge. G5-G7 are T5's report.

## 8. Risks and open questions

1. **The CPU writer is the wall.** 1.48 us a cell at 16K60 against several us a block today (est.). Thursday shows the
   measured figure; the fix (a lean writer: own contexts and MV stack over a flat cell array, no MACROBLOCKD, one pass
   without SymbolLog) is a rewrite of block_writer.cpp's inter path (2830 lines today) for this tool set.
2. **Level and bitrate.** 16K60 is level 7.1: 256 tiles, 32 columns, 200 Mbps main tier, 960 high. At 16K60, 200 Mbps is
   0.025 bit a pixel: a fixed-qindex stream can pass it, and CelV2 writes tier 0. No rate control this week.
3. **No decoder plays 16K60 AV2.** avmdec takes about a minute a 16K frame (est.), dav2d seconds: G1 at 16K is 9 frames,
   33 once. The mode's output is an archive / research stream until decoders catch up.
4. **Compression near or below hardware encoders.** No RD, no intra in P, no loop filter, 128 tiles, fixed 16x16:
   expected +150% to +400% bits against today's default with 2-pel MVs, +80% to +200% with T6 (est.). Blocking is visible
   without deblocking.
5. **Content with new areas or scene cuts.** With no intra block in P frames such areas are coded as inter residuals
   (valid, costly); a cut costs about an intra frame's bits at worse quality. A CPU keyframe on a cut would stop real
   time for seconds at 16K.
6. **Exactness assumptions to be proven by `--rt-check` in T3, not read to the bottom here:** AVM's prediction at a
   whole-pel MV inside the picture is a plain copy (luma and chroma); BlockWriter codes a 16x16 inter block with these
   tools off without calling a pixel-reading helper; the legalized tree keeps every 16x16 leaf of a superblock inside
   the picture. If the first fails, T6's filter port moves into T3.
7. **Streams with deblocking, CDEF, CCSO and LR all off** have not been produced by CelV2 before (T1's gate).
8. **Driver.** The VkDevice churn crash (driver 621.14) is worked around on t29/vkfix f9ed9c9, which is not in
   feat/intra-rd yet. RtEngine keeps one Context for the process; with the VulkanEngine (keyframe) alive beside it the
   run holds two Contexts on one device. Merge f9ed9c9 before T3's long runs, or keep both for the process.
9. **Upload path.** PCIe link width and the staging copy are unmeasured; T0 reports MB/s.
10. **Two days.** T3 is the single critical step; T4c and T6 start only if T3 is merged by Wed 23:00.
11. **1080p's bottom 56 rows are skip only** (edge rule): the 1080p BD carries it; the report says how much by a second
    BD on the top 1024 rows' PSNR if item E is not done.

## 9. Gap list to 16.7 ms (starting order; T5 re-ranks it by measurement)

| # | Gap | Est. at 16K | Removes it |
|---|---|---|---|
| 1 | CPU block writer on AVM state | 0.3-2 s a frame | the lean rt writer (risk 1); most cells in 64x64 skips (T4a) |
| 2 | Two-pass coding (SymbolLog then replay), per-frame AVM setup, frame buffers | 50-200 ms | one pass per tile; no mode-info grid reset; T4b |
| 3 | Dense level download and the CPU reading it | 20-40 ms | T4a rt_pack |
| 4 | Stages in sequence | sum instead of max | T4c |
| 5 | Search on levels 3-1 with today's exhaustive +-8 window, two centres | 15-40 ms | search diet (T0's rule); a 16x16 SAD kernel with shared window reads |
| 6 | rt_block as one invocation group a cell | 5-20 ms | 64 cells a group, shared reads; fp16 / packed math where exact |
| 7 | Input copy and upload | 8-25 ms | reader threads into the staging slot; direct-to-GPU file reads later |
| 8 | Keyframe on the CPU | 3-10 s, once | GPU intra reconstruction by tile wavefronts (tiles are independent: ~46 waves of 64x64 at 960x1080) |
| 9 | (compression) sub-pel MVs, intra blocks in P, deblocking on the GPU, 32x32 / 8x8 transforms, rate control | - | T6; later work |

## 10. Asked (the safest reading taken; the user may overrule)

1. "By Thursday" = results reported by Thursday 2026-11-26 evening (JST).
2. "Real time" = encode throughput of 60 fps with input preloaded in RAM and a latency of a few frames; no 16K60 capture
   or disk is assumed.
3. 8 bit 4:2:0 only this week.
4. Fixed qindex, no bitrate cap, level 7.1's 200 Mbps not enforced.
5. The switch is `--preset rt` (alias `--realtime`), experimental: not in the GUI, the AviUtl2 plugin or the next
   release's notes unless the user says so.
6. A keyframe that is not real time (first frame only) is acceptable for Thursday.
7. One GPU: the 5090 encodes; the B50 is only measured.
8. fps runs: other jobs paused, CPUs 2-47; no machine-alone slot is asked of the user for them.
9. BD at 1080p is over the whole picture, the edge rule's loss included and stated.
10. t29/vkfix (f9ed9c9) may be merged into the rt work's base by the main session.

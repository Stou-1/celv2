# CelV2 — open-source AV2 video encoder with Vulkan GPU acceleration

**CelV2** is a free, open-source, experimental encoder for **AV2** (AOM Video 2), the video codec that the
Alliance for Open Media develops as the successor to AV1. It runs on Windows. A Vulkan GPU searches motion and
scores candidate partitions and modes (a CPU can do it too, with the same output); the CPU then picks among them by
rate and distortion and writes the AV2 stream with the AVM reference code.

日本語の説明は [README_ja.md](README_ja.md) にあります。 Project page: <https://stou-1.github.io/celv2/>

| | |
|---|---|
| Codec | AV2, as decoded by AVM v1.0.0. The tests compare per-frame MD5s with the AVM decoder, bit for bit |
| Platform | Windows 10 / 11, 64-bit, a CPU with AVX2 |
| Acceleration | Vulkan GPU (tested on an RTX 5090 and an Intel Arc Pro B50). Without one, the CPU gives the same bytes, much more slowly |
| Input / output | `celv2enc`: y4m 4:2:0 at 8 or 10 bits to IVF. The GUI: any video ffmpeg reads, to MP4 |
| Front ends | Command line and Windows GUI (Japanese UI) in one zip; the [AviUtl2 output plugin](https://github.com/Stou-1/celv2-aviutl2) is a separate download |
| License | BSD 3-Clause Clear |
| Status | Experimental. It still needs more bits than the best AV1 encoders ([how many](#status)) |

CelV2 is an independent project. It is not affiliated with or endorsed by the Alliance for
Open Media.

**100% AI-written code.** All of CelV2's own code (the encoder, the GPU shaders, the GUI, the tests and the
tools) and its documents were written by AI: Anthropic's Claude, through Claude Code. No line was written by
hand; the author set the goals and made the decisions. Third-party code it builds on (the AVM library and the
files under `third_party/`) keeps its own authors and licenses.

## Download

[Releases](https://github.com/Stou-1/celv2/releases) has a Windows zip with the GUI (Japanese UI),
`celv2enc.exe`, `av2_mux.exe` and the licenses: unpack it and run `CelV2Gui.exe`. It needs:

- Windows 10 or 11, 64-bit, and a CPU with AVX2
- For speed, a discrete GPU with Vulkan (tested on an RTX 5090 and an Intel Arc Pro B50). Without
  one it codes on the CPU, much more slowly.
- ffmpeg (`ffmpeg.exe` and `ffprobe.exe`), not included; MP4Box (GPAC) for an MP4 with audio,
  optional

The zip needs no Visual Studio; [Requirements](#requirements-windows) below is for
building from source. [gui/README_ja.txt](gui/README_ja.txt) (Japanese) says how to use it.

## Status

- 4:2:0 at 8 or 10 bits (y4m `C420` / `C420p10`); 10-bit coding by default, 8-bit inputs too
  (`--bit-depth 8` codes 8 bits). Fixed qindex per frame type.
- Keyframes at scene cuts; 8- or 16-frame mini-GOPs with a hidden anchor, hidden pyramid mid frames and
  B frames from both sides (the leaf B frames coded in parallel); up to 7 reference frames.
- Intra: directional, smooth and DC modes, intra prediction from further reference lines (MRLS),
  chroma modes searched apart from luma, chroma from luma (CfL, with `--tune animation`; else
  multi-hypothesis cross-component prediction, MHCCP).
- Inter: NEARMV / NEWMV with MV refinement, adaptive and joint MVDs, compound prediction, global
  motion, BAWP for fades, local warp (`--warp`, off by default), inter-intra (`--interintra`, off by default), skip mode,
  NEAR_NEARMV with optical-flow refinement (`--near-opfl`, on except under `--tune animation` and `--preset fast`).
- Residual: DCT / ADST / identity transforms with transform partitions, the intra secondary
  transform (IST) on luma, the cross-chroma transform (CCTX, U and V rotated together),
  trellis coded quantization (TCQ).
- In-loop filters: deblocking, CDEF (up to 8 strength pairs a frame, one picked per 64x64 unit),
  CCSO (on or off per unit and plane), loop restoration (luma: each 128x128 unit off,
  pixel-classified Wiener, or a Wiener filter fitted per pixel class, 1 to 16 classes; chroma: units
  of 64, 128 or 256, each off, the frame's filter, or its own taps coded against the unit bank).
- Decision engines: Vulkan (tested on an RTX 5090 and an Arc Pro B50) and a CPU fallback, both
  giving the same bytes.

It still needs more bits than the best AV1 encoders. On the project's eight 1080p test clips (120 frames, qindex 100
to 190), the default of v0.4.0 needs on average 17.2% more bits than SVT-AV1 preset 0 for the same PSNR-YUV (6:1:1,
both at 10 bits). v0.4.1 compresses the same. These figures were measured with `--refs 7`, which the GUI and the
AviUtl2 plugin use; the command line defaults to `--refs 4`. The default takes 3.4 to 4.7 times as long as v0.3.0; `--preset fast`
takes 0.85 to 0.92 times v0.3.0's time at 1080p, with files about 8% larger than the default's. See docs/design for the
measurements behind each choice. The clips named there, "anime A" to "anime F" and "live A" ("live action" in the older
documents), are private and not distributed; tables and scripts also use the short codes aa, am, md, ck and ab for
anime A, B, D, E and F, and yo for live A. The Xiph clips crowd_run, park_joy and ducks_take_off are public.

### Under AOM CTC v9.0 conditions (provisional)

v0.4.1 with `--refs 7` on 4 of the 19 clips of class A2 (1080p), Random Access, 130 frames, 10 bits, qindex 110 to 235.
The figures are BD-rates for the CTC's PSNR-YUV (14:1:1); plus means CelV2 needs more bits.

| Clip | against AVM v13.0.0 | against libaom 3.12.0, CTC settings | against libaom 3.12.0, "unconstrained" |
|---|---|---|---|
| Skater227 | +75.9% | +8.4% | +20.8% |
| RitualDance | +69.5% | +17.4% | +25.3% |
| PedestrianArea | +76.7% | +28.5% | +44.8% |
| MeridianTalk | +92.0% | +23.4% | +41.8% |
| **Mean of the 4** | **+78.5%** | **+19.4%** | **+33.2%** |

The AVM and libaom rows are the published ones in the AVM repository (`tools/convexhull_framework/ctc_result`); they were
not encoded here. CelV2 keeps its own bit allocation (a temporal dependency model and per-block qindex), which the CTC
settings turn off for the other two; "unconstrained" is libaom with its own turned on. All 24 streams decode bit-exactly
with AVM v1.0.0's avmdec. Four clips are not the whole test set, so the means will move.

## Requirements (Windows)

- Visual Studio 2026 with the C++ x64 tools (MSVC), LLVM (clang-cl, for AVM), NASM, CMake, Ninja
  (`scripts\env.ps1` finds Visual Studio with vswhere; `CELV2_VS` and `CELV2_NASM` override it)
- Optional, for the Vulkan engine: the Vulkan headers and `slangc`, from the LunarG SDK
  (`VULKAN_SDK`), the PATH, or unpacked under `%LOCALAPPDATA%\bin` (`Vulkan-Headers-<version>`,
  `slang-<version>`). Without them the Vulkan engine is left out. `slangc` must be slang-2026.19 (the portable one
  under `%LOCALAPPDATA%\bin` is preferred; pass `-DCELV2_SLANGC=<path>` otherwise): the SDK's own slangc compiles the
  RD-scoring shaders so that they no longer match the CPU, and CMake refuses any `slangc -v` but 2026.19.
- A CPU with AVX2 (the build uses `/arch:AVX2`)
- The AVM source tree at tag `v1.0.0` (commit `966a7d7cd6fcf60360caf5dc413b2aeeb65e144d`), from
  <https://github.com/AOMediaCodec/avm>
- Paths without non-ASCII characters (some tests pass exe paths through `std::system`)

## Build and test

```powershell
$env:AVM_ROOT = 'C:\path\to\avm'   # optional; defaults to ~\avm
powershell -File scripts\build_avm_lib.ps1   # once: builds AVM as a static library
powershell -File scripts\build.ps1
powershell -File scripts\test.ps1
```

## Usage

```powershell
build\celv2enc.exe -i in.y4m -o out.ivf [--qindex 120] [--frames N] [--keyint 0] [--recon recon.yuv]
                    [--device auto|gpu|cpu|vulkan|vulkan2] [--tile-columns L] [--tile-rows L] [--threads N]
                    [--refs N] [--scenecut 0|1] [--bframes N] [--bq D] [--aq D] [--pyramid 0|1] [--psnr]
```

`-i -` reads the y4m from standard input (`ffmpeg ... -f yuv4mpegpipe - | celv2enc -i - ...`). The
full option list, with what each one does and its default, is at the top of
[src/main.cpp](src/main.cpp).

`--psnr` prints `psnr: P` at the end: the mean luma PSNR of the shown frames against the source,
at the coded depth.

`--bit-depth 8|10` (default 10) sets the coded depth. 8-bit sources code better at 10 bits (on the
1080p test clips 4% to 20% fewer bits for the same luma PSNR, at the same speed); `--qindex` keeps
the 8-bit scale at either depth.

`--colour 709|pq|hlg` (with `--range limited|full`) sends the colour description with every
keyframe, and `--mdcv "G(x,y)B(x,y)R(x,y)WP(x,y)L(max,min)"` (x265's `--master-display` units) and
`--cll MaxCLL,MaxFALL` send HDR10 static metadata. For an HDR source, convert it to 10-bit 4:2:0 y4m
(`ffmpeg -i in -pix_fmt yuv420p10le -strict -1 out.y4m`) and pass these from its metadata.

`--keyint N` puts at most N frames between keyframes (0: no limit). `--scenecut 1` (the default) also
makes the first frame of each new shot a keyframe; one-frame flashes and black frames between shots
are not cuts. `--refs N` (1..7) sets how many past frames an inter frame may predict from.

`--bframes N` (0..15) codes up to N frames after the frame that follows them: that one is coded
hidden, the N frames predict from both sides, and the hidden one is then shown (default 15 with
`--refs 5` or more and `--qindex 100` or more, else 3). Every temporal unit still outputs one
frame, in display order. `--gop-still T` keeps a mini-GOP over 8 frames at 16 only where the
picture holds still through it (its still share reaches T), else cuts it to 8 (default 0.7; anime
is meant for `--tune animation`, which takes 0.85). `--bq D` and `--aq D` offset the qindex of those
B frames and of the hidden frames. With `--pyramid 1` (the default) the middle of 3 or more B frames is coded next,
hidden, and the others predict from it too.

Tiles are coded on separate CPU threads. Without `--tile-columns` / `--tile-rows` (log2 counts),
celv2enc halves the width until it is under 1280 and the height until it is under 2560, up to 16
tiles: 2 at 1080p, 4 at 4K, 16 at 8K and 16K. Each tile costs a few bits (4K: 2, 4 and 8 tiles ran
at 2.4, 2.7 and 3.1 fps for +0.6% and +1.6% bytes).

`--device auto` (the default) decides on the first discrete Vulkan GPU, else on the CPU, which is
much slower. All give the same output. `--device gpu|cpu|vulkan|vulkan2` picks one (`vulkan2`: the second
discrete Vulkan GPU). On the CPU path `--threads` limits only the tile threads; the decision threads take
the other cores.

### Settings by content, effort and size

`--tune animation|film|still` sets several options for the kind of video (as x264's `--tune`):
16-frame mini-GOPs only where the picture holds stiller (`--gop-still 0.85`), keyframe boosts, temporal MVs and a temporally
filtered keyframe (`--key-filter`) for anime; delta-q
for live action; 16-frame mini-GOPs throughout for slides. Options given on the command line win.
Chroma's bit weight in the quantizer follows it too: 0.14 with `--tune animation`, 0.0125 otherwise (120 frames against
0.2: YUV 6:1:1 anime -0.67%, live action -5.91% at 0.17 / 0.025; then against those, anime -0.81%, live action -0.23%,
luma within +1% on every source).

`--screen auto`, the default, opens palettes and IntraBC frame by frame where a picture is screen content or halftone
(anime F -8.20%, Flash -4.79%), and leaves regular video as it is. Sources that open it encode 1.12-1.18x slower;
`--screen 0` turns it off.

`--real-trellis 1` (the default) picks the trellis's levels by the bits the coder really writes for them, which also
decides where a luma TCQ block's coefficients end: 120 frames, PSNR-Y -1.61% on average, every source better, live action
included, up to +1.9% CPU a frame ([the report](docs/reports/2026-11-10-real-trellis-q1.md)). `--real-trellis 0` turns it off.
It picks those levels without `--psy-trellis`'s term, so `--psy-trellis` above 0 turns it off unless `--real-trellis 1` is given.

`--rd-zero 1` lets the quantizer drop a block's last coefficients, or all of them, where that costs less by rate and distortion.
On with `--tune animation`, off otherwise: measured with `--real-trellis 0`, it helped anime and cost live action detail
([the spec](docs/superpowers/specs/2026-11-06-rd-zeroing-design.md)). With `--real-trellis 1` the end of a luma TCQ block is
already chosen by real bits, so there `--rd-zero` adds only the choice to drop the whole block, and it still applies to the
other blocks.

`--skip-txfm 3 --cdef-skip 2` is the default. `--skip-txfm 1` codes an inter block with no residual where that costs less;
`3` does the same except where the block coded with its residual has a chroma coefficient. `--cdef-skip 1` lets CDEF also
filter such blocks, and `--cdef-skip 2` chooses that frame by frame (one stderr line a frame). 120 frames, 8 sources:
PSNR-YUV -0.44%, SSIMULACRA2 -0.59%, no source worse than +0.07% ([the plan](docs/reports/2026-11-19-try-all-candidates-plan.md)).
`--skip-txfm 0 --cdef-skip 0` gives the earlier default's bytes.
`--near-opfl 1` turns on optical-flow refinement (`--opfl`) and offers every decided inter block NEAR_NEARMV with it,
kept where the coder's rate and distortion say so. It is on by default, except under `--tune animation` and
`--preset fast` (the user's ruling of 2026-11-28); `--near-opfl 0|1` on the command line wins. 120 frames 1080p q100-190,
PSNR-YUV: live A -0.98%, crowd_run -2.83%, park_joy -1.74%. One anime source measured worse with it (anime A +0.39% under
`--tune animation`), so encode anime with `--tune animation`. `--tune film` and `--tune still` take it too (not measured).
With `--skip-txfm 0` no block gets the offer (a stderr line counts them).
`--interp-filter 1|2` are experiments, off by default (0, the default's bytes): `1` codes inter frames with the sharp
filter, `2` picks the filter frame by frame; both lost.

The per-frame deblocking search (`--deblock-search 1`) and a 1.4x lambda for the coded 64x64 trial (`X_TL`) are the
default since 2026-11-22. 120 frames, 8 sources, PSNR-YUV / SSIMULACRA2: X_TL 1.4 -0.565 / -0.345%, the search on top
of it -0.326 / -0.253% ([the plan](docs/reports/2026-11-19-try-all-candidates-plan.md)). `X_TL=1` with
`--deblock-search 0` gives the earlier default's bytes.
The RD pass trying every intra mode (`--rd-intra 1`) is the default too: on top of those two, PSNR-YUV -0.244%,
SSIMULACRA2 -0.154%, live action -0.105%, for 1.75x the CPU. `--rd-intra 0` is the faster way back.

`--preset max` ignores speed for quality and size: a 16-frame mini-GOP is coded both as one and as
two of 8 and the better kept (`--gop-trial`). See [docs/design/2026-10-31-preset-max.md](docs/design/2026-10-31-preset-max.md).
`--preset fast` is `--alt 0 --intra64-alt 0 --near-opfl 0` with chroma's bit weight raised to 0.185 (`--tune animation`) or 0.1,
everything else the default's (on the first GPU the RD pass's share is `head`: each row goes to whichever side starts it
first, the same bytes; `--device vulkan2` keeps 0), for a 1080p wall time at most v0.3.0's (its CPU time can be higher,
anime A +18%) and luma no worse than v0.3.0's on any source
([the plan](docs/reports/2026-11-19-try-all-candidates-plan.md)). Options given on the command line win over either preset.

A target size takes two runs over the same input:

```powershell
celv2enc -i in.y4m -o pass1.ivf --pass 1 --stats stats.txt [options]
celv2enc -i in.y4m -o out.ivf --pass 2 --stats stats.txt --target-size 10000000 [the same options]
```

The second run keeps the IVF file at or under the given bytes (one qindex for the whole video,
moved by at most 2 a mini-GOP); if it still ends over, it says so and exits with 3. See
[docs/design/2026-10-31-target-size.md](docs/design/2026-10-31-target-size.md).

`--workers N|auto` codes scenes (a keyframe to the next, 48 frames at least) at once on N pipelines;
without a target size the output is the same bytes as one worker. With a target size `auto` is
one worker: sharing the size control between chunks came out further from the target (see
[docs/design/2026-10-31-chunk-parallel.md](docs/design/2026-10-31-chunk-parallel.md)). `--memory-limit MB` (default 80%
of the installed RAM) caps the memory: celv2enc then takes fewer workers, then turns off parallel B
frames (other bytes: every B frame then keeps a reference slot), then the GOP trial, each with a warning.

To compare against AVM, run `scripts\bench_vs_avm.ps1 -Input clip.y4m -AvmBin <folder with
avmenc.exe and avmdec.exe>`, then `python scripts\bdrate.py docs\reports\bench.csv`. The
bench also needs ffmpeg, and bdrate.py needs numpy.

## GUI (Windows)

`gui\` holds a small WinForms front end (C# / .NET Framework 4.8, Japanese UI) that converts videos to AV2 with `celv2enc`:
drop a video, pick a quality preset, press the button. It uses ffmpeg to read the input and writes an `.mp4` (video with
av2_mux, audio added with MP4Box) or, without MP4Box, an `.ivf` plus a separate audio file.

```powershell
$env:AV2MUX_DIR = 'C:\path\to\folder with the patched av2_mux.exe'
powershell -File gui\build.ps1      # builds gui\bin (needs build\celv2enc.exe; copies av2_mux.exe from AV2MUX_DIR)
powershell -File gui\test.ps1       # unit and integration tests
powershell -File gui\package.ps1    # dist\celv2-gui-<date>.zip
```

The zip holds the app, `celv2enc.exe`, `av2_mux.exe`, the VC++ runtime DLLs and the licenses. It does not include ffmpeg or
MP4Box. The GUI can also code the audio as HE-AACv2 with `fdkaac.exe` (nu774/fdkaac built with
libfdk-aac), which is not included either: libfdk-aac comes under its own license
(Fraunhofer FDK AAC Codec Library license) and grants no patent rights. See [gui/README_ja.txt](gui/README_ja.txt) (Japanese) for how to use it. `av2_mux.exe` is av2-tools commit ffbcb39
with its MP4 writer replaced so it no longer uses MPEG's libisomediafile, and a fix to its
loop-restoration parsing; see
[gui/third_party/av2-tools/](gui/third_party/av2-tools/).

## FAQ

### What is AV2?

AV2 (AOM Video 2) is the video codec that the Alliance for Open Media develops as the successor to AV1. Its reference
software, AVM, reached v1.0.0 in 2026. CelV2 writes streams for that version; a later AV2 decoder may not play them.

### How is CelV2 different from AVM (avmenc)?

AVM is AOMedia's reference software, for research and testing. CelV2 is an independent encoder that uses the AVM library:

| | CelV2 | AVM (avmenc) |
|---|---|---|
| Role | Independent, experimental encoder | AOMedia's reference encoder |
| Motion search and mode decisions | Vulkan GPU, or the CPU with the same output | CPU |
| Download | Windows zip: command line and GUI | Source code |
| GUI | Yes (Japanese UI), and an AviUtl2 output plugin | No |

### Can I play the files?

Few players support AV2 yet. Two decoders read CelV2's streams: AVM's `avmdec` and VideoLAN's dav2d, upstream main from
2026-11-16 (6eaca3c) or later. That dav2d version decodes a few `--preset fast` streams with wrong chroma and does not
decode `--ref-slots 16` (off by default) correctly; `avmdec` decodes both. See [docs/dav2d/README.md](docs/dav2d/README.md).

### Does it need a GPU?

No. Without a Vulkan GPU it codes on the CPU, much more slowly, and gives the same bytes.

### Should I use CelV2 or an AV1 encoder today?

For the smallest files that play everywhere today, use a mature AV1 encoder such as SVT-AV1. CelV2 is for trying AV2 now.

### What is the license?

BSD 3-Clause Clear; see below for the parts that come from AVM.

## License

CelV2 is licensed under the BSD 3-Clause Clear License; see [LICENSE](LICENSE).

Some parts are derived from the AVM decoder. These files say so in their headers, and those
parts remain under AVM's license: Copyright (c) 2021, Alliance for Open Media, BSD 3-Clause
Clear License.

CelV2 also links the AVM library and compiles AVM's `common/md5_utils.c`. AVM's license and
the Alliance for Open Media Patent License 1.0 are in [third_party/avm/](third_party/avm/).
Include both files when you redistribute CelV2 in source or binary form.

The AVM library also carries code from AVM's `third_party` folder (vector, x86inc), and
the Vulkan engine compiles in the Vulkan headers.
[gui/third_party/celv2enc/NOTICE.txt](gui/third_party/celv2enc/NOTICE.txt) lists them with their
licenses, and [gui/third_party/celv2enc/licenses/](gui/third_party/celv2enc/licenses/) holds the
license texts; the GUI zip includes both.

Neither license grants patent rights beyond what those files state.

`tests/data/avm_testsrc2.ivf` is ffmpeg's synthetic `testsrc2` pattern encoded with AVM's
`avmenc`.

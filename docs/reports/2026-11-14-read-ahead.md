# Read-ahead memory (`--chunk-memory`): 1080p does not need more than the default

The question (the user, 2026-11-14): does reading further ahead, a larger `--chunk-memory`, make the chunked
encode faster? The output does not change by design (chunks are cut by content), and the runs confirm it.

## How much the default holds

`read_ahead = max(bframes + 3, min(--chunk-memory, --memory-limit - the workers' need) / frame bytes)` with more than
one worker (src/main.cpp:820-823); one worker reads bframes + 3 frames ahead whatever the option says.
At 1080p 8-bit a frame is 3.1 MB, so the default 4096 MB holds 1,316 frames. Every clip in
celv2-bench/sources holds fewer than that except a16k33 (16K, 199 MB a frame: 20 frames at 4096 MB): S1 and the
other 600-frame clips are 1.9 GB, mix1200 3.7 GB, S3 (4K, 120 frames) 1.5 GB. On those a larger value changes
nothing at all: the whole clip is already ahead.

So the test went the other way: the default against smaller budgets on the longest 1080p clip.

## Runs

celv2enc at 646d132, `--workers auto` (3 workers) `--refs 7 --qindex 130 --tune animation`, `CELV2_PROFILE=1`,
affinity 0xFFFFFF000000, the three budgets alternating, 2 rounds.

| mix1200 (1080p, 1200 frames) | fps round 1 | fps round 2 | CPU ms a frame | against 4096 |
|---|---|---|---|---|
| 512 MB (164 frames) | 7.579 | 7.605 | 2143 / 2148 | -13.1% |
| 1024 MB (329 frames) | 8.718 | 8.713 | 2142 / 2143 | -0.3% |
| 4096 MB (default, the whole clip) | 8.752 | 8.729 | 2143 / 2149 | - |

The md5 of the output is the same in all six runs (7C681C91B0157EFA0FDF645744064A41).

- CPU a frame does not move; only the wall does. At 512 MB the workers wait on the reader's budget: a slow chunk
  holds its frames and the next chunks cannot be read.
- 1024 MB is already within the noise of 4096 MB, so the default has about 4x margin at 1080p.

## 16K (a16k33, the one clip larger than the default)

Same settings, at 95fe6eb's time (the same 646d132 binary), 2 rounds alternating:

| a16k33 (16K, 33 frames) | fps round 1 | fps round 2 | CPU ms a frame |
|---|---|---|---|
| 4096 MB (20 frames) | 0.162 | 0.161 | 75204 / 75744 |
| 16384 MB (82 frames, the whole clip) | 0.163 | 0.162 | 75211 / 75565 |

Same md5 (C95C2D93F1082E5BE265E69240CEF162); +0.6%, within the noise. The clip is one scene: "1 chunks on 3
workers", so only one worker codes and the read-ahead has nothing to run ahead of. It says nothing about a long 16K
or 8K source with many scenes.

## Not measured

- A long 4K / 8K / 16K source with many scenes (past the default's 330 frames at 4K, 82 at 8K, 20 at 16K): none in
  the bench set. That is the only place a larger default could pay.

## Reading

No change to the default. At 1080p raising it buys nothing; the cost is RAM, and from C17 step 2d on, less free RAM
for the GPU scoring's host slots (the design's grant rule takes half of the free RAM).

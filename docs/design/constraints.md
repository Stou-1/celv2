# Constraint log (celv2-kaishu-loop §6)

Each entry is a rule the next unit's declaration must respect. States: 有効 (in force), 失効 (lapsed), 例外 (user exception).

## C-0001  2026-11-24  seed
- 制約: Filter order is deblock -> CDEF -> CCSO -> LR (-> GDF). A change upstream re-decides everything downstream.
- 状態: 有効

## C-0002  2026-11-24  seed
- 制約: CCSO classifies on post-deblock luma (copied before CDEF) and adds its output to the post-CDEF picture.
- 状態: 有効

## C-0003  2026-11-24  seed
- 制約: GDF exists in AVM (guide = pre-LR picture, corrects the post-LR picture). CelV2 has none (enable_gdf=0); AVM ablation -0.2%, judged not needed 2026-10-25. Building it is L2.
- 状態: 有効

## C-0004  2026-11-24  seed
- 制約: A tool upstream dav2d misdecodes stays an option, default off.
- 状態: 有効

## C-0005  2026-11-24  seed
- 制約: Determinism is checked with `--workers` 1/2/auto, three runs each (one run missed 2 of 3, 2026-11-19).
- 状態: 有効

## C-0006  2026-11-24  seed
- 制約: The balance-move rule (8f4a6e7) holds; X_UVQW is the user's to set (anime 0.14, live 0.0125).
- 状態: 有効

## C-0007  2026-11-24  seed
- 制約: A frame-level choice made inside `code()` reads only finished data.
- 状態: 有効

## C-0008  2026-11-24  seed
- 制約: A tool that helps only one kind of source is re-gated on `--tune animation` alone before it is closed.
- 状態: 有効

## C-0009  2026-11-24  user ruling (W4 spec OPEN 1, e9b01aa)
- 事実: The user answered 「損しない基準で可」 for byte-changing parts whose purpose is speed.
- 制約: A speed part replaces G4/G5 with the no-loss bar: mean PSNR-YUV 6:1:1 BD <= +0.05%, SSIMULACRA2 mean <= 0%, no source's YUV over +0.3%; 33f on 8 sources first, then 120f. It enters the default only with a wall gain shown in a machine-alone speed run. A failure goes to the speed presets (recorded in tried-not-kept.md as "preset"). Capacity items keep G4/G5.
- 反映先: ゲート表 G4, G5
- 状態: 有効

## C-0010  2026-11-24  ユニット w4v2  コミット 3eabd45
- 事実: Frame filter choices taken early lose: from the first K rows +2.692% YUV (md +6.053), from the last frame of the same pyramid level +1.883% (ab +6.587) at 33f (celv2-bench\w4v2\report33.txt). Primary reference never the newest +0.259%, none +1.777% (celv2-bench\w4v3\report33.txt).
- 制約: A speed part that decides frame-level filter choices from partial rows or from another frame, or that drops the newest primary reference, does not pass C-0009 in this form; a new unit of that kind must state what keeps title cards, flat tops and cuts (md, am, ab) on the full-frame choice.
- 反映先: 宣言票
- 状態: 有効

## C-0011  2026-11-25  ユニット w4v1  コミット 24747e1
- 事実: A key frame that refreshes several slots must fill only the first one and empty the rest, as AVM's update_frame_buffers() does; CelV2 filled all 8. Harmless while a kept leaf overwrote the shown slot every mini-GOP; with `--leaf-slot 0` md 25f broke in both avmdec and dav2d (celv2-bench\w4v1\smoke). Fixed in codec_state.cpp end_frame; default bytes unchanged.
- 制約: CelV2's reference-slot state follows AVM's update_frame_buffers() exactly; a unit that changes which frames keep slots checks a key frame followed by a mini-GOP with no kept leaf.
- 反映先: 宣言票
- 状態: 有効

## C-0012  2026-11-25  ユニット w4v1  コミット 3662764
- 事実: With the last kept leaf 42 frames back, upstream dav2d misdecoded air 120f q100/q130 frame 97 while avmdec was right; keeping a leaf at least every 31 frames (AVM's MAX_FRAME_DISTANCE) made both match (celv2-bench\w4v1\try1).
- 制約: No reference may sit more than 31 frames (display order) from the frame that uses it, until dav2d's cause is known.
- 反映先: 宣言票、G2
- 状態: 有効

## C-0013  2026-11-25  ユニット c36  コミット 63ad69d
- 事実: 36a at +-4 had 23.7% of frames at the range edge; at +-6 12.2%. 36b6's chroma offsets sat at the +-6 edge in 31-33% of frames (celv2-bench\c36\hist_36a6.txt, hist_36b6.txt).
- 制約: A searched range is checked by a histogram of the chosen values before the gate is read; over a fifth at an edge means widen first.
- 反映先: 宣言票
- 状態: 有効

## C-0014  2026-11-25  ユニット t51 (T3t gates)  コミット 28ee6ed
- 事実: G-q (dl <= 12624979, mvv <= 0), refit at J lost 0.0239% mean / ck 0.0565% (celv2-bench\t3fit\t3fit.txt), gave at 33f against T1's default YUV +0.058% mean, SS2 +0.194%, air +0.320%, am +0.271% (celv2-bench\gates\report33_gq.txt), CPU at q130 -16.4%. The first-order J lost understated the YUV loss about 2.4 times on the mean, and did not rank the sources (the fit's worst, ck, came out -0.099; air, worst here, was not flagged); SS2 moved more than YUV (yo SS2 +0.513 at YUV -0.064).
- 制約: A gate or pruning rule fit on the observer's J lost is not taken as no-loss from its J budget; its BD cell decides. A new fit sizes its budget with the ratio seen here (BD YUV about 2.4 times J lost on the mean; per source no guide) and reads SSIMULACRA2 per source.
- 反映先: 宣言票、計画書 T3
- 状態: 有効

## C-0015  2026-11-25  ユニット t53 (anchor-tf)  コミット dccc0c7
- 事実: The anchor temporally filtered and shown as coded lost at 33f on every group: X_ATF=1 YUV +0.756% (anime +0.881, live +0.547), X_ATF=2 (chroma only) +0.263% with U +3.05 / V +2.46% (celv2-bench\atf\report33.txt). The third loss after 2026-10-30's two.
- 制約: A filter that changes what a shown frame is coded from is declared with how the source is restored at display (an overlay frame, L2); without one it is not gated again.
- 反映先: 宣言票
- 状態: 有効

## C-0016  2026-11-26  ユニット t54 (checkasm / determinism)  コミット 6c90642, d7d8ebb, 1fec6d9
- 事実: `std::thread::hardware_concurrency()` is 48 under a CPU mask too (affinity 0xC; celv2-bench\checkasm\hc\step1.txt), so a mask never changed the encoder's thread layout. `--cpu-threads N` (all 16 reads in src/ go through `celv2::hw_threads()`) gives T1's default md5s on 8 sources q130 33f with no option, auto and 8 (celv2-bench\checkasm\g1\g1.txt). detsweep light (md, yo 720p 17f, T 1/2/4/8/48 x2) is one md5 per clip on the default (det_light) and exits 1 with the place on a build whose CCSO counting depends on the task split (t54/det-broken df876b0: md 3 md5s, yo 4; det_broken).
- 制約: G3 also runs `python -I tools\det\detsweep.py light --exe <exe> --out <bench>\det` and needs its exit code 0 (2 = could not judge = FAIL). A unit that changes how work is split across threads, pools or tasks states it in the declaration; the split must not reach the bytes at any `--cpu-threads`.
- 反映先: ゲート表 G3（SKILL の書き換えは計画セッションの裁定待ち：「G3 決定性 | `--workers` 1/2/auto を各3回、share 0/8 で設定ごとに md5 が1つ、かつ `detsweep.py light` の終了コード 0 | batch.py det、det_sweep.txt」）、宣言票
- 状態: 有効

## C-0017  2026-11-26  ユニット t54 (checkasm)  コミット 1fec6d9
- 事実: ctest `checkasm` holds the 8 P1 SIMD kernels to plain references bit for bit (doubles included, 0 ULP); 20 seeds x10 iterations had 0 mismatches, and each reference changed in one place made it exit 1 (celv2-bench\checkasm\mutate\mutate.txt, 9 of 9).
- 制約: A unit that changes a SIMD kernel changes its tests/checkasm reference in the same commit, in the same operation order; a kernel that reorders floating-point sums is a byte change (G1/G4), never a tolerance in checkasm. G7 includes `checkasm` through ctest.
- 反映先: ゲート表 G7、宣言票
- 状態: 有効

## C-0018  2026-11-28  ユーザー裁定（t87 near-opfl default）  コミット 0a6ca11, fe0f0b9 (merge f36411e)
- 事実: C1b cell C (`--near-opfl 1` = `--opfl` + the C1b offer, residual form) at 120f against 01e2d6d: yo -0.979, cr -2.825, pa -1.738 PSNR-YUV (live mean -1.847, SS2 -1.264); with the tune on anime the mean of 8 is -0.850 but air is +0.385 (Y +0.407, SS2 +1.464), over the +0.3 per-source limit, so the common gate fails (plan 65271e6). Offered 「1. アニメ以外で既定オンにする（v0.4.0 に入れる）／2. --tune film にだけ／3. オプションのまま」, the user chose 「1」.
- 制約: 例外（ユーザー裁定, 2026-11-28）: the plan's rule against per-class switches (8bbba2a, 9176744, d546ecf, 65271e6) is waived for this unit only. Unless `--near-opfl` is given, it is 1 when `--tune` is not animation and `--preset` is not fast, else 0; an explicit `--near-opfl 0|1` wins. `--tune animation` and `--preset fast` keep ddc8623's bytes. `--tune film` / `--tune still` take it unmeasured. Cell D stays off the default. This is no precedent: any other unit, and any later change to this switch, goes through the common gate without a class switch unless the user rules again.
- 反映先: src/main.cpp (default rule), settings line, README, docs/reports/2026-11-29-v0.4.0-notes-draft.md
- 状態: 例外

## C-0019  2026-11-30  ユニット 外部レビュー検証（M4 / M9, v0.4.0 docs）  コミット (この追記のコミット; ノート 02e0b26)
- 事実: Release exe since the user's pick (a) of 2026-11-30: celv2-bench\r13\celv2enc_R13.exe (md5 5a656c1bb88e2a608982e78c8e2b3a12, flags-0 AVM lib); the four encodes below on it (celv2-bench\m4m9_r13\) gave the same four md5s. First run 2026-11-30 on the earlier build celv2-bench\r11\celv2enc_R.exe (md5 e3ab85e9d2be99c1d024bb156eda53f0), am_small.y4m, `--device cpu --cpu-threads 8 --scenecut 0`, BelowNormal on CPUs 2-47; outputs, logs, cmds.txt (exact command lines) and md5.txt in celv2-bench\m4m9\. M4 (`--keyint 60 --target-vmaf 90 --memory-limit 1930`): `--workers 1` 2fc03507810caf697525e0a73d4f3cc0 (m4_w1), `--workers 2` b7f3da4d58a1d3a87a55ac858724e2be (m4_w2; scene 0 probes 14 frames, not 60, and picks qindex 255, not 168). The probe range reads read_ahead, which depends on `--workers` and the memory limit. M9 (`--frames 17`): `--parallel-b 1` dfa67341ef526549f017f967245a15db (pb1), `--parallel-b 0` 2e4280e810567c4328269da0e64926c7 (pb0). Both pairs differ. `--parallel-b 0` sets keep_shown on every leaf, and `--memory-limit` switches parallel_b off by itself, so the bytes follow the machine's RAM. The outside-review verification of 2026-11-28 (celv2-bench\gemini_verify\pipeline\m4b_w1/m4b_w2, pb1/pb0) gave the same four md5s, on the r10\celv2enc_R.exe of that evening, a build before e3ab85e9 (that file was rebuilt 2026-11-29 05:26).
- 制約: The output must not depend on RAM, `--memory-limit` or `--workers` / thread count (with C-0005 / C-0016). Two known violations, both left for after v0.4.0 in this order: M4's unit (read_ahead made independent of `--workers`; not constants, which can stall the reader), then M9's unit (the automatic `--parallel-b` switch-off must not move bytes; A-10.2, `--bframes < 2` turning parallel_b off, waits for it). Each fix unit turns its pair above into one md5 and adds that pair to G3. New code must not add a third: a unit that sizes anything from RAM, the memory limit or the worker count states in its declaration that the bytes do not follow it.
- 反映先: docs/reports/2026-11-29-v0.4.0-notes-draft.md（既知の制限）、ゲート表 G3（決定性）、宣言票
- 状態: 有効

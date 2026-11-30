# 関数単位の照合（checkasm 方式）とスレッド数による決定性の検査（設計、2026-11-26）

状態：設計。**実装はユーザーが承認済み（2026-11-25 23:30 ごろ）**。始めるのは機械単独の速度計測 R6（11-26 11:15 ごろ終了）の後で、メインセッションが進める。§11 の4点も裁定済み（Q1 は推奨と違い CLI オプション、Q2〜Q4 は推奨どおり）。対象は `feat/intra-rd`（a37f6c2 時点）。
依頼：`<project>\pending\checkasm-determinism-design.md`（2026-11-25 受付）。
手順：agent-workflow-design スキル（ゲート設計の手順）に従った。

## 0. 結論（先に読む）

| 決めたこと | 内容 | 理由 |
|---|---|---|
| A. 関数照合 | 自前の小さな C++ ハーネス `checkasm`（CTest に1件）。dav1d の checkasm は**設計だけ借り、コードは取り込まない** | dav1d 版は C、DSP 関数表と CPU フラグのマスク、アセンブリの呼び出し検査が前提。CelV2 は組み込み関数だけで関数表もない。取り込むと使わない部分の方が多い |
| A. 対象 | SIMD を使う関数 31 件（付録 A）。**直接の照合が無い 8 件を最優先** | 既存テストで素朴版と突き合わせ済みのものは、形式を揃えるだけで済む |
| A. 合否 | 整数は完全一致。浮動小数点も**ビット一致**（許容誤差 0） | 浮動小数点の SIMD はすべて「同じ演算を同じ順序で、FMA なし」と書かれており、それが仕様。許容誤差を設けると仕様違反を見逃す |
| A. 速度比 | 素朴版÷SIMD 版のサイクル比を出すが、**合否には使わない** | 速度ルールは凍結中（改修ループ SKILL §3）。表示だけにする |
| B. 決定性 | スレッド数を決める CLI オプション `--cpu-threads N` を1つ足し（既定は今と同じ動き）、1/2/4/8/最大 で md5 が1つかを見る | 今はスレッド数が `hardware_concurrency()` から6か所で決まり、外から変えられない。CPU マスクでも変わらない。CLI にしたのはユーザーの裁定（Q1） |
| B. 位置特定 | 不一致なら IVF でフレームとバイト位置、`--recon` の差でプレーンと画素位置→128×128 SB を出す | 既存のデコーダ照合と同じ道具で済む。エンコーダ内部の記録は、それで足りなかったときだけ足す |
| 実行時期 | 軽い版＝改修のたび（ctest と G3 の拡張）。重い版＝公開前 | 既存ゲート G3・G7 に乗せれば改修ループの変更が最小 |
| 合否の出し方 | 終了コード 0 合格 / 1 不一致 / 2 準備の失敗。機械が読める1行の失敗票 | SKILL §3 の「終了コードが記録されていなければ FAIL」にそのまま乗る |

§11 の4点は裁定済み（2026-11-25）：Q1 は CLI オプション、Q2〜Q4 は推奨どおり。

## 1. 前提（コードで確かめた事実）

| 項目 | 事実 | 根拠 |
|---|---|---|
| 言語 | C++17（AVM は C） | CMakeLists.txt:4-5 |
| ビルド | CMake＋Ninja＋MSVC `cl`、Release。`scripts\build.ps1` が `scripts\env.ps1` を読んで `build\` に作る。テストは `scripts\test.ps1`（ctest） | scripts/build.ps1, test.ps1 |
| SIMD の書き方 | **組み込み関数だけ**（`_mm_`/`_mm256_`/`_mm512_`）。アセンブリのファイルは無い | `*.asm` 0 件 |
| 命令セット | ビルドは1種類だけで、全体を `/arch:AVX2` でコンパイルしている。AVX-512 は**同じ exe の中で実行時に選ぶ**（`simd_avx512()`：CPUID の AVX512F/BW/VL と OS の対応。`CELV2_SIMD=avx2` で切る） | CMakeLists.txt:8, transform.cpp:143-155 |
| AVX-512 を使う関数 | 2つだけ：`fwd_dct_avx512`（16 以上のサイズ）と `fs_cells_row_avx512` | transform.cpp:159, full_search.cpp:191 |
| 素朴版の実行経路 | **無い**。`CELV2_SIMD=scalar` は `avx2` と同じ動き。exe は AVX2 必須 | transform.cpp:145 |
| 浮動小数点 | `/fp:precise`、FMA の縮約なし（MSVC は縮約しない、組み込み関数は融合しない）。LTO/PGO でも各オブジェクトの設定を保つ | CMakeLists.txt:6-7, 13-15 |
| ライセンス | CelV2 は The Clear BSD License | LICENSE |
| テストの枠 | テストごとに1実行ファイル、`tests/check.h` の `CHECK`/`CHECK_EQ`/`RUN`、`CHECK_ONLY=<名前>` で1件だけ。`main` は失敗数を返す | tests/check.h |

訂正：申し送りの「AVX2 版と AVX-512 版のビルドがある」は、正しくは「1つのビルドの中で実行時に切り替える」。このため照合も1つの exe の中で両方を試せる。

### 1.1 既存の検証（重ねずに使う）

| 既存 | 何を見るか | この設計での扱い |
|---|---|---|
| G3（`gates\batch.py det`、C-0005） | md・yo 33f q130、`--workers` 1/2/auto 各3回、`CELV2_RD_SHARE` 0/8 で md5 が1つ | **そのまま残し、スレッド数の軸を足す**（§6） |
| G2（`--recon` を avmdec と dav2d で照合） | ストリームが正しく復号できるか | 位置特定で同じ `--recon` を使う |
| `CELV2_RD_VERIFY` / `CELV2_FS_VERIFY` / `CELV2_TRIAL_VERIFY` / `CELV2_UV_BLOCK=2` | GPU と CPU、キャッシュと再計算の照合（不一致で例外） | 重い版の設定に入れる。CPU の SIMD と素朴版の照合は**どれもしていない** |
| test_rd_int, test_wiener_sums, test_cdef_search, test_ccso など | 一部の SIMD 関数を素朴版と照合 | 付録 A の「既存テスト」列。checkasm に移すのではなく、**素朴版の関数を共用**する |
| test_transform, test_full_search | AVX-512 と AVX2 の一致 | 素朴版との三者比較に広げる |
| test_vk_kernels | GPU カーネルと CPU 参照 | 対象外（GPU は今回の範囲外） |
| test_cli の `--workers 2 == --workers 1` 群 | 一部オプションでの決定性 | そのまま |

## 2. 段階とパターン（スキル §1, §2）

- 段階：**H4（センサー＋出口）まで**。人が回すツールではなく、改修ループと公開前の手順から呼ばれる決定的なチェックなので、状態ファイルと実行記録は既存のもの（batch の `det.txt`、ループの PROGRESS）を使う。新しい H5/H6 は足さない（理由：書き込み範囲は出力フォルダだけで、危険な操作が無い）。
- パターン：**プロンプトチェイン（直列＋チェック）の一番単純な形**。モデルは使わない。全ノードがコードノード（比較・集計・md5）。理由：答えが決まっている処理だけなので、モデルに判断させる場所が無い。

## 3. 契約（スキル §3）

```
契約  checkasm（関数照合）
  目的       SIMD 関数ごとに、素朴版と同じ出力かを乱数＋境界値で確かめ、速度比を出す
  成果物     tests/checkasm/ 一式、CTest 登録 1 件、src の可視性の変更（バイト不変）
  範囲       tests/checkasm/**、CMakeLists.txt の登録行、匿名名前空間の関数の宣言を出すヘッダ 1 本
  禁止       出荷コードの演算を変えない。素朴版を src に置かない（テスト側に置く）
  完了条件   ctest -R checkasm が終了コード 0、付録 A の全行に照合ケースがある（--list で 31 行）

契約  detsweep（決定性の検査）
  目的       同じ入力・設定で、スレッド数などの「バイトを変えないはずの軸」を変えても md5 が1つか
  成果物     CLI --cpu-threads（main.cpp の解析とヘルプ、src 側 1 関数＋呼び出し 6 か所、test_cli 1 件）、
             tools/det/detsweep.py
  範囲       上記と出力フォルダ（celv2-bench\det-*）。GUI は触らない
  禁止       既定のバイト列を変えない（G1 で確認）。R6 などの速度計測と同時に走らせない
  完了条件   既定 exe で軽い版が終了コード 0。わざと壊した exe（§9 の手順 3a）で終了コード 1 と位置が出る
```

## 4. 関数照合 checkasm の設計

### 4.1 対象の洗い出し（要約。全行は付録 A）

| 区分 | 件数 | 中身 | 方針 |
|---|---|---|---|
| P1：直接の照合が無い | 8 | ccso の数え上げ、`min_sum`、`satd_src`、`tcq_prep`、`tcq_levels`（SIMD 同士の比較だけ）、`ccso class_row`（間接だけ）、tpl の `sad16/sad8`、CDEF の `block_sse` | 素朴版を tests/checkasm に新しく書く。**最初に作る** |
| P2：素朴版あり・照合あり | 16 | rd_int の各関数、wiener、cdef_block_errors、ccso apply/bins、予測、`block_residual` など | 既存の素朴版（`*_ref` など）を呼び、乱数シード・境界値・速度比の形に揃える |
| P3：SIMD 同士だけ | 7 | `fwd_dct_avx2/avx512`、`fs_cells_row_avx2/avx512`、`tcq_cost`、`full_search(_old)` | 同じ順序の素朴版を書き、素朴版・AVX2・AVX-512 の三者比較にする |
| 対象外 | — | AVM の SIMD（`fwd_transform_1d_avx2` など）、GPU シェーダ | AVM は自前のテスト群を持つ（上流の管轄）。`rdi::fdct` 経由の結果は `fdct_matches_products` が見ている。GPU は test_vk_kernels と各 VERIFY が見ている |

`vk_engine.cpp` と `profile.cpp` は `<intrin.h>` を読むが SIMD 演算は無い（`_InterlockedCompareExchange`、`__rdtsc` だけ）。

### 4.2 テストから関数を呼べるようにする

- 31 件のうち、18 件が匿名名前空間にあり、テストから直接は呼べない（公開の入口関数を通してしか届かない）（付録 A の「可視」列）。
- 方針：匿名名前空間から `celv2::kern` 名前空間に移し、宣言を `src/core/kernels.h` 1 本にまとめる。演算は1文字も変えない。
- 理由：既存の `tcq_pre_mismatches` 型（src 側に照合関数を置く）だと、速度比を測れず、照合コードが出荷コードに混ざる。宣言を出すだけなら出荷物は同じ。
- 確認：G1（スイッチなしでバイト一致）と、`gates\batch.py pair` の時間比（内部リンケージを外すとインライン化が変わり得るため。表示のみ、速度ルール凍結中）。

### 4.3 ハーネスの形

dav1d 1.4.3 の `tests/checkasm/checkasm.{c,h}` と同じ使い勝手にする（読んだ結果は §5）。

```cpp
// tests/checkasm/sad.cpp の例（形のみ）
void check_tpl_sad(Ctx& c) {
  for (int bs : {8, 16}) {
    if (!c.func(bs == 8 ? "tpl_sad8" : "tpl_sad16", Isa::Avx2)) continue;  // --function の絞り込み
    for (auto& in : c.inputs<SadCase>(bs)) {                                // 乱数＋境界値（4.4）
      const int r = ref::sad(in.a, in.as, in.b, in.bs, bs);                 // 素朴版（tests 側）
      const int n = kern::sad(bs)(in.a, in.as, in.b, in.bs);               // SIMD 版
      c.check_eq(r, n, in);                                                // 不一致なら失敗票（4.6）
    }
    c.bench(/*ref*/[&] {...}, /*new*/[&] {...});                            // --bench のときだけ
  }
}
```

| 機能 | 仕様 | 理由 |
|---|---|---|
| 命令セットの軸 | `--isa avx2|avx512|all`（既定 all）。avx512 は `simd_avx512()` が真のときだけ。AVX-512 版は素朴版と AVX2 版の両方と比べる | 2つの経路を1つの exe で試せる。AVX-512 の無い機械では SKIP と表示（既存テストと同じ） |
| 絞り込み | `--test=<群>`、`--function=<パターン>`（`*` 可）、`--list` | dav1d と同じ。差し戻しで1関数だけ再実行するため |
| 乱数 | `--seed N`（無ければ時刻から作り、**開始時と失敗票の両方に出す**）。関数ごとに `seed ^ hash(関数名)` で作り直す | dav1d は開始時にしか出さない。失敗票だけで再現できるようにする。関数ごとに作り直すと、絞り込んでも入力が同じ |
| 回数 | `--iters N`（既定：関数ごとの固定値、全体で 30 秒以内の目安） | CTest の 60 秒枠（CMakeLists の `celv2_test`）に収める |
| 終了コード | 0 全件一致 / 1 不一致あり / 2 準備の失敗（不明な引数、データファイル無し、AVX2 無し） | ループで「壊れた」と「走らなかった」を分けて差し戻すため。どちらも FAIL 扱い |
| 速度 | `--bench`：`_mm_lfence(); __rdtsc()` で 4096 回×4 呼び出し、平均の 4 倍を超えた回を捨て、空読みの中央値を引く。1 本の CPU に固定（既定 CPU 2。`--affinity N`） | dav1d と同じ方式。`profile.cpp` が既に `__rdtsc` を使っている。CPU 0・1 は空けておく運用（メモリの CPU 制限） |
| 速度の出力 | `関数_isa: <cycles/呼び出し> (<素朴版比>x)` を表示、`--csv` で `checkasm_bench.csv` | 速度比は記録だけ。前回の CSV と比べて 20% 以上遅い行は `WARN`（終了コードは変えない） |
| クラッシュ | Windows の `__try/__except` で SIMD 版の例外（アクセス違反、不正命令）を失敗票に変える | 1関数の落ちで全体が止まると、他の関数の結果が出ない |

dav1d の `checked_call`（呼び出し規約の検査）は**作らない**。理由：手書きアセンブリが無く、レジスタの退避はコンパイラが保証する。

### 4.4 入力の作り方

| 種類 | 内容 | ねらう不具合 |
|---|---|---|
| 乱数 | 値域いっぱいの一様乱数（8 bit 画素 0-255、10 bit 0-1023、残差 ±(2^bitdepth−1)、係数は量子化後の範囲） | 一般の取り違え |
| 最小・最大 | 全部 0、全部最大、最大と最小の交互（SAD は src=0・ref=最大） | 累積のあふれ。`argmin_row` の uint16 飽和時の分岐（full_search.cpp:94-100）など |
| サイズ | 関数が受ける全ブロック／変換サイズ。幅がベクトル幅の倍数でないもの（端数の処理） | 端数ループ（ccso :164-173、cdef :171 など）の取り違え |
| ストライドと番兵 | ストライド＞幅、外周を 0x99 で埋め、呼び出し後に書き換わっていないか見る | 範囲外への書き込み |
| 読み過ぎ | 外周を 0x00 で埋めた回と 0xFF で埋めた回の出力が同じか | 範囲外の読み込みが結果に混ざる（スレッドで結果が揺れる原因にもなる。§6.3 の 10） |
| 位置ずれ | 先頭アドレスを 1〜63 バイトずらす | 整列前提の load |
| 量子化 | qindex 0〜255 を 5 刻み、eob 0／1／最大、全係数 0 | TCQ・量子化の端 |
| 実データ | `tests/data` の y4m から切り出したブロック（相関のある値） | 乱数では出ない分岐（平坦部、同値の多い比較） |

### 4.5 比較のしかた（許容誤差を数値で）

| 結果の型 | 比較 | 許容 | 理由 |
|---|---|---|---|
| 整数（31 件中 25 件） | `memcmp` と、不一致なら最初の位置 | 0 | 整数演算に誤差は無い |
| float/double（DCT、TCQ：6 件） | **ビット列の一致**（NaN は常に不一致） | 0 ULP | コードの注記がビット一致を約束している（transform_avx512.cpp:3-4、quant.cpp:159, 424）。素朴版はその「同じ順序」で書く |
| 数学的な正しさ（素朴版そのものの検査） | 倍精度の DCT-II と比べる | 出力整数で ±1 | 既存 test_transform の基準（素朴版が正しいかは別の問い） |

dav1d の `float_near_ulp` などは使う場面が無いので持ち込まない。将来、順序を変える最適化（例：加算の木）を入れるなら、その時に「既定のバイトが変わる」扱いで改修ループの G1/G4 にかけるのが筋で、ここで許容誤差を設けて通すべきではない。

### 4.6 失敗票（機械が読む1行＋人が読む数行）

```
CHECKASM FAIL func=tpl_sad16 isa=avx2 seed=1234567 case=stride_guard iter=17 at=(x=15,y=3) ref=812 new=796
  再現: build\checkasm.exe --function=tpl_sad16 --seed=1234567 -v
```

dav1d は `-v` のときに全体の格子を出すだけで、最初の位置は出さない。差し戻し票（SKILL §4）に「箇所」が要るので、最初の位置を必ず出す。

## 5. dav1d checkasm の流用とライセンス

| 対象 | ライセンス | 確認 |
|---|---|---|
| dav1d 本体、1.4.3 の `tests/checkasm/checkasm.{c,h}` | BSD 2-Clause（VideoLAN and dav1d authors、Two Orioles, LLC） | GitHub ミラーの COPYING とファイル見出しで確認 |
| dav1d master が使う単体ライブラリ videolan/checkasm v1.2.0 | **未確認** | 配布元 code.videolan.org は自動取得を拒否、GitHub ミラーは 404 |
| x264 の checkasm.c | **未確認**（同じ理由。x264 本体は GPL） | — |

- 判断：**コードは取り込まず、設計（関数名の付け方、`--test`/`--function`、シードの扱い、`--bench` の計り方、終了コード）だけ借りる。**
- 理由：(1) dav1d 版は C で、`dav1d_set_cpu_flags_mask` による ISA の切り替えと関数表が前提。CelV2 の SIMD は直接呼び出しで、切り替えは `simd_avx512()` の2か所だけ。(2) 約 1128 行のうち、OS ごとの処理とアセンブリの呼び出し検査が多く、CelV2 には要らない。(3) 必要な部分は 300 行程度の C++ で書ける。(4) 単体ライブラリはライセンスを確かめられなかった。
- もし将来コードを写すなら：BSD 2-Clause は Clear BSD と同じゆるい系統で両立する。写したファイルに元の著作権表示と条項を残し、配布物の表示（README の第三者表記）にも載せる。GPL の x264 版は写さない。

## 6. 決定性の検査 detsweep の設計

### 6.1 並列の軸（コードで確かめた一覧）

| 軸 | 決め方 | バイトへの約束 | 外から変えられるか |
|---|---|---|---|
| `--workers N` | シーンの塊を N 本の pipeline で同時に（1..16、auto＝論理 CPU÷16 を 1..4） | 同じバイト（main.cpp:138-141） | CLI |
| `--threads N` | タイルのスレッド数（既定 1 タイル 1 本）。タイル数は解像度で決まり、スレッド数では変わらない | 同じバイト | CLI |
| 判定スレッド | `decision_threads(hardware_concurrency, tile_threads)` | 同じバイト | **不可**（pipeline.cpp:83） |
| RD パスのワーカー | `max(1, hw/2, hw − 2×tile_threads)` | 同じバイト | **不可**（pipeline.cpp:474） |
| ThreadPool | `hardware_concurrency − 1` 本、k とスレッドの対応は固定しない | 同じバイト | **不可**（threads.cpp:11） |
| TPL | `tpl_model(fr, hardware_concurrency)` | 同じバイト | **不可**（chunk_coder.cpp:264） |
| CCSO の適用 | `min(hw, 行数, 画素数>>20)` 本、行を `fetch_add` で取り合う | 同じバイト | **不可**（codec_state.cpp:1451-1455） |
| 並列 B フレーム、`CELV2_FIF` | 既定オン（4K×2 以下）、FIF 既定 1 | 同じバイト（main.cpp:842-847） | CLI／環境変数 |
| 判定装置 | `--device auto|gpu|cpu|vulkan|vulkan2` | 同じバイト（main.cpp:27-28） | CLI |
| GPU の分担 | `CELV2_RD_SHARE` 0..8/auto/yield（既定：1枚目 yield＝8、2枚目 0）、`CELV2_RD_ALT`、`CELV2_FS_GPU` | 同じバイト（pipeline.cpp:145-160） | 環境変数 |
| SIMD | `CELV2_SIMD=avx2` で AVX-512 を切る | 同じバイト | 環境変数 |

依頼の「スレッド数 1/2/4/8/最大」に当たるのは、表の「不可」の5行をまとめて動かす軸。今は機械の論理 CPU 数で決まり、変えられない。CPU マスク（`limit-cpus.ps1`）は実行する CPU を絞るだけで、`hardware_concurrency()` の値は変わらない（MSVC の実装は機械の論理プロセッサ数を返す。実装の最初の手順で1行の確認プログラムで確かめる）。

### 6.2 足すもの：CLI オプション `--cpu-threads N`（Q1 の裁定）

ユーザーの裁定（2026-11-25）で、環境変数ではなく利用者向けの CLI オプションにする。

| 項目 | 決めたこと | 理由 |
|---|---|---|
| 名前 | `--cpu-threads N` | `--threads` はタイルのスレッド数として既にある。「エンコーダが自分の CPU スレッドを何本と見積もるか」を別の名前で分ける。`--cpu-` は `--device cpu` とも揃う |
| 値 | `auto`（既定）＝今と同じ（機械の論理プロセッサ数）。`1`〜`1024` | 既定で今と同じ値なので、既定のバイトも速度も変わらない（G1 で確認）。機械の数より大きい値も許す（16 スレッドの利用者の構成を、より小さい機械でも再現できるように） |
| 不正な値 | `0`、負、1024 超、数字以外は、他のオプションと同じく `std::invalid_argument` で終了 | main.cpp の既存の検査（`--workers must be 1..16 or auto` など）と同じ形 |
| 効く範囲 | `celv2::hw_threads()` を1つ作り（threads.h）、上の6か所（threads.cpp:11、pipeline.cpp:83・474、chunk_coder.cpp:264、codec_state.cpp:1451、main.cpp:865。実装時に grep で取りこぼしを確かめる）をこれに置き換える。タイルのスレッド数の上限（「CPU コア数を超えない」）も同じ値に従う | 1つの値で全部のプールが動けば、「論理 CPU が N 個の機械」をそのまま再現できる |
| 設定の時期 | 引数の解析の直後、最初の `ThreadPool::get()` より前に `set_hw_threads(N)` を1回。使われた後に変えようとしたら例外 | ThreadPool は最初に使われたときにスレッドを作る（threads.h）。後から変えると、一部のプールだけ古い値のままになる |
| `--threads` との関係 | `--threads` はタイルのスレッド数、`--cpu-threads` はその上限と他の全プール。`--threads` が N を超えたら N に丸める | 今の「CPU コア数を超えない」の規則を、コア数を N に読み替えるだけ |
| CPU の固定 | しない（スレッドを特定の CPU に貼り付けない） | 目的はスレッドの本数。CPU を絞るのは既存の `limit-cpus.ps1` の役目 |
| GUI | **今は入れない** | バイトは変わらず、主な用途は検査と「他のソフトにコアを残す」ことで、GUI には既に低い優先度で走らせる設定がある（EncodeSettings.cs:57 の `LowPriority`、既定オン）。要望が出たら詳細設定に1つ足すだけで済む。GUI の CommandBuilder は変更なし |
| テスト | test_cli に1件：小さな動画で既定・`--cpu-threads 1`・`--cpu-threads 3` の md5 が同じ。`0`・`abc`・`1025` は失敗の終了コード | 「どの N でも同じバイト」というヘルプの約束を ctest（G7）で毎回見る |

ヘルプの文案（main.cpp の他の行と同じく英語）：

```
//   --cpu-threads N|auto: the CPU threads the encoder sizes itself for, as if the machine had N logical
//   processors (1..1024; default auto = this machine's). Every pool follows it: the decision and RD
//   workers, the tile threads' cap, TPL, the frame filters and --workers auto. Fewer leaves cores to
//   other software; the same bytes at any N. Threads are not pinned to CPUs.
```

- 意味：「この機械の論理 CPU が N 個だったら」の再現。48 スレッドの機械で、8 スレッドの利用者の機械と同じスレッド構成を作れる。
- detsweep は T 軸をこのオプションで作る（`--cpu-threads 1/2/4/8/48`）。

### 6.3 不一致の起きやすい箇所（点検リスト）

実装前に1行ずつコードで確かめ、結果を表に書き足す。「済」はこの設計で確かめた行。

| # | 箇所 | 場所 | 危険 | 確かめ方 |
|---|---|---|---|---|
| 1 | ThreadPool の k の順序が不定 | encoder.cpp:2190・2248（spawn/join）、intrabc_index.cpp:46 | k ごとの結果を共有の変数に足し込むと、浮動小数点の加算順が変わる | 結果が k ごとの区画に書かれ、k の順に集約されているかを読む |
| 2 | 取り合い式のループ | codec_state.cpp:1455（CCSO の行）、tpl.cpp:117・137 | 各タスクの書き込み先が重なると順序依存 | 書き込み先が行ごとに分かれているかを読む。TPL は集計の有無も |
| 3 | スレッド数から決まる分割 | §6.1 の「不可」の5行 | 分割の境界で探索範囲や集計単位が変わる | detsweep の T 軸（1/2/4/8/最大） |
| 4 | 行の公開と待ち（RowGate、C-0007） | decision_map.cpp、`code()` 内のフレーム単位の選択 | まだ完成していない行を読む | T 軸＋各3回。T=1 と T=最大で差が出やすい |
| 5 | GPU の空き具合で CPU に回す（yield） | vk_engine.cpp の XItem、`CELV2_RD_SHARE=yield` | 同じ試行が CPU と GPU のどちらで計算されるかが時間で変わる | 両者のビット一致（`CELV2_RD_VERIFY=1`）と、share 0/8/yield の md5 一致 |
| 6 | 浮動小数点の順序 | transform*.cpp、quant.cpp、rd.slang | SIMD の幅や GPU で加算順が変わる | checkasm のビット一致、test_vk_kernels、SIMD 軸（`CELV2_SIMD=avx2`）、2枚の GPU |
| 7 | スレッドごとの統計の集約 | profile.cpp の原子カウンタ、`g_keep_bytes`（rd_pass.cpp:144） | 計測値が判定に流れ込む。メモリ上限で再利用の追い出しが時間依存になる | 計測値を判定が読んでいないことを grep で確認。再利用は `CELV2_TRIAL_VERIFY=1` |
| 8 | 時計 | encoder.cpp:1856、pipeline.cpp:218・289、vk_engine.cpp:623、decision_map.cpp:34 | 経過時間が判定に入る | 各箇所が計測・表示だけかを読む（今見た範囲では計測のみ） |
| 9 | 一度だけの初期化と共有キャッシュ | `Encoder::coef_scale` の `atomic<double>`（encoder.cpp:687）、`simd_avx512`・`rd_share` の static | 最初に来たスレッドで値が変わる | **済**：coef_scale は変換サイズだけの関数（逆変換の DC 利得を測る）で、誰が先でも同じ値 |
| 10 | 範囲外の読み込み | SIMD の load（full_search の窓、ccso の `luma16` など） | 未初期化の値が結果に混ざると実行ごとに揺れる | checkasm の「読み過ぎ」入力（§4.4）。重い版は ASan ビルドの checkasm（§7） |
| 11 | 機械で変わる縮退 | main.cpp:870-890：メモリ上限で workers 減→並列 B なし→GOP 試行なし | GOP 試行を切ると**バイトが変わる**（明示しなければ）。スレッドではなく RAM で出力が変わる | detsweep では `--memory-limit` を固定する。点検結果として公開前の確認事項に載せる |
| 12 | 設計上の例外 | `--target-size` と `--workers N`（N≥2 では制御を塊で共有、main.cpp:866-868） | workers 1 と 2 でバイトが違うのは仕様 | detsweep では「同じ workers の繰り返し」だけを比べる組に入れる |
| 13 | 順序の無いコンテナ | `unordered_map` の走査、ポインタでの並べ替え | 実行ごとに順序が変わる | 実装時に grep し、判定に使う走査が無いことを確かめる |

### 6.4 テスト動画と設定の組み合わせ

| 版 | 動画 | 設定の組 | 1組の中で揃うべきもの | 実行数の目安 |
|---|---|---|---|---|
| 軽い（改修ごと） | md（アニメ）、yo（実写）を 1280×720・17 フレームに切り出し（c22d の `crop_clip` と同じ方式）。q130、`--refs 7` | `--cpu-threads` T ∈ {1, 2, 4, 8, 48} × 各2回、`--workers 1`、既定の device と share | md5 が1つ | 2 動画×5×2＝20 本 |
| 既存 G3（そのまま） | md、yo 1080p 33f | workers 1/2/auto × 3回 × share 0/8 | 設定ごとに md5 が1つ | 36 本 |
| 重い（公開前） | 全 8 本の 1080p 33f、加えて 4K 1 本・10 bit 1 本・2 チャンク以上になる長さ 1 本 | 下の因子の**ペアワイズ表**（全組み合わせではなく、どの2因子の組も1回は出る表）×各2回、T=48 だけ3回 | （動画、プリセット、tune、q）ごとに md5 が1つ | 約 300 本（実装時に表を作って確定） |

重い版の因子：`--cpu-threads` {1,2,4,8,48}、workers {1,2,auto}、`--threads` {1,既定}、device {cpu, vulkan, vulkan2}、share {0,8,yield}、SIMD {既定, avx2}、FIF {0,1}、並列 B {0,1}、プリセット {既定, fast}、`--memory-limit` 固定。`--target-size` は workers を固定した別の組。

理由：
- 720p にしたのは、既定のタイル分割（幅 1280 未満まで半分）で 2 タイルになり、タイルとスレッドの両方が動くから。T=1 は遅いので、1080p 33f では軽い版の時間に収まらない。
- 各2回：C-0005（1回では3回中2回を見逃した）に合わせ、T 軸は値が5つあるので各2回でも組全体で10回になる。G3 の3回はそのまま。
- ペアワイズ：因子 10 個の全組み合わせは数万本になる。不一致の多くは2因子の組み合わせで出るという経験則に従う（足りなければ3因子に広げる）。

### 6.5 不一致の位置の特定

| 段 | 方法 | 出るもの | 道具 |
|---|---|---|---|
| 1 | 2つの IVF をフレーム単位で比べる（32 バイトの見出し、12 バイトのフレーム見出し） | 最初に違う**符号化順のフレーム番号**、そのフレーム内のバイト位置、そこにある OBU の種類（フレーム見出しかタイル群か） | detsweep.py 内の 30 行程度の解析 |
| 2 | 両方を avmdec で `--recon` に復号し、y4m をフレームごとに比べる | 最初に違う**表示順のフレーム**、プレーン、最初の画素 (x, y)、その 128×128 SB（x>>7, y>>7）と 8×8 ブロック、違う画素の数 | 既存の avmdec（G2 と同じもの） |
| 3 | 段1で違い、段2で同じ | 「再構成は同じでエントロピー符号化・見出しだけ違う」と表示し、段1の位置を出す | — |
| 4（必要になってから） | `CELV2_DET_TRACE=<file>`：SB ごとに判定（分割・モード・MV・係数）のハッシュを書き、2本を比べる | 最初に違う（フレーム、タイル、SB）と、違った項目 | 未実装。段1〜3で原因まで届かなかった最初の事例で作る |

段4を後回しにする理由：エンコーダに記録コードを足すとホットパスに触れる。段2の SB 位置と段1の OBU 種類で、多くは原因の行まで絞れる。

## 7. 実行のタイミング

| 版 | いつ | 中身 | 目安時間 |
|---|---|---|---|
| 軽い | 改修ループの毎ユニット | `checkasm`（ctest に登録＝G7 に自動で入る、固定シード 0 と日付から作るシード 1 つ）、detsweep 軽い版（G3 の拡張） | checkasm 30 秒以内、detsweep 20 本で十数分（実装時に測って確定） |
| 重い | 公開（v0.4 など）の前と、スレッド構成・GPU 分担・SIMD を変えたユニットの後 | checkasm をシード 20 個×`--iters` 10 倍、ASan ビルドの checkasm、detsweep 重い版、各 VERIFY をオンにした encode を数本 | 半日程度（実装時に測る） |

- R6（2026-11-26 09:00〜11:15）などの機械単独の速度計測とは重ねない。重い版は CPU マスク（その日の上限）に従う。
- ctest のシードを固定にする理由：ゲートは同じ exe なら同じ結果を返すべきで、乱数で合否が揺れると差し戻しが再現できない。日付シードを1つ足すのは、毎日少しずつ別の入力を通すため（そのシードは出力に残るので再現できる）。

## 8. 合否の出し方と改修ループへの組み込み

### 8.1 ゲート定義（スキル §4）

| ゲート | 条件 | 判定方法 | 不合格を返し得るか |
|---|---|---|---|
| G7（既存）に checkasm を含める | `ctest` の全件が終了コード 0 | ctest の終了コード | 返し得る（一致しなければ 1） |
| G3（拡張） | 既存の条件＋軽い detsweep の各組で md5 が1つ | `detsweep.py light` の終了コードと `det_sweep.csv` | 返し得る。§9 の手順 3a の「わざと壊した exe」で実際に 1 が返ることを最初に確かめる |
| R-det（公開前） | 重い detsweep の各組で md5 が1つ、checkasm（20 シード、ASan）が 0 | 同上 | 同上 |

速度比は**どのゲートにも入れない**（速度ルール凍結中）。記録だけ。

### 8.2 終了コードと出力

| 道具 | 0 | 1 | 2 |
|---|---|---|---|
| `checkasm.exe` | 全件一致 | 不一致あり（失敗票を出す） | 準備の失敗 |
| `detsweep.py` | 全組一致 | 不一致あり（位置を出す） | encode の失敗・ファイル無し・avmdec 無し |

SKILL §3 の通り、どちらも「行が足りない・終了コードが無い」は FAIL。`detsweep.py` は batch.py と同じく再開可能（終わった組は飛ばす）、子プロセスに CPU マスク、同時 3 本まで。

### 8.3 差し戻し票（スキル §8 の形に合わせる）

```
対象ユニット: <ID>
判定: G3 FAIL
理由: T=1 と T=8 で md5 が違う
証拠: 期待 <md5 T=1>  実際 <md5 T=8>  箇所: 符号化順 frame 5 / 表示順 frame 6, Y (x=640,y=256) SB(5,2), タイル群 OBU の 1823 バイト目
修正範囲: 宣言したファイルのみ
```

出口は SKILL のまま（同じエラー2回で停止、異なるエラー3回で計画へ戻す）。

### 8.4 学習エッジ

- 不一致を直したら、原因を §6.3 の点検リストに1行足し、制約ログ（constraints.md）に「事実→制約」で残す。例：「k の順に集約していない足し込みで T により md5 が変わった→ThreadPool の結果は k ごとの区画に書く」。
- 理由：同じ種類の不一致を次の改修の宣言票の段階で避けるため（宣言票の「読んだ制約」に入る）。

## 9. 構築順（実装の承認後）

ゲートを先に作り、それが不合格を返せることを確かめてから広げる（スキル §12）。

| 順 | 作業 | 完了の判定 | 目安 |
|---|---|---|---|
| 1 | `hardware_concurrency()` が CPU マスクで変わらないことを1行で確認 | 出力の記録 | 5 分 |
| 2 | `--cpu-threads`（解析・ヘルプ・`hw_threads()`＋6 か所の置き換え・test_cli 1 件） | ctest 全件、G1（既定バイト一致） | 2 時間 |
| 3 | detsweep.py（軽い版、段1・2の位置特定） | 既定 exe で 0 | 半日 |
| 3a | わざと壊した exe（例：ThreadPool の結果をスレッド順に足す1行の改変、作業用ブランチで）で 1 と位置が出る | 終了コード 1、位置が改変箇所の SB を指す | 1 時間 |
| 4 | checkasm の枠（§4.3）＋P1 の 8 件 | ctest -R checkasm が 0。素朴版を1か所わざと変えて 1 になる | 1 日 |
| 5 | `kernels.h`（匿名名前空間から出す） | G1、ctest 全件 | 2 時間 |
| 6 | P2、P3 の 23 件 | `--list` で 31 行 | 1 日 |
| 7 | 重い版（ペアワイズ表、ASan ビルド） | 1 回通しで完走 | 半日＋実行 |
| 8 | 改修ループ SKILL の G3 行の書き換え案を計画セッションへ | 計画セッションの裁定 | — |

順序の理由：detsweep は既存の encode を使うだけで作れ、すぐ効く（スレッドの不一致は過去に実際に起きた：C-0005）。checkasm は関数ごとの作業量が多いので、まず未照合の 8 件に絞る。

## 10. 壁とレーン、人の承認点

| 項目 | 内容 |
|---|---|
| 書き込み | checkasm：なし（標準出力と `--csv` の 1 ファイル）。detsweep：自分の出力フォルダだけ |
| 読み取り | ソース動画、exe、avmdec |
| ネットワーク | 使わない |
| 取り返しのつかない操作 | なし（削除も公開もしない） |
| 人の承認点 | (1) この設計の実装の承認（2026-11-25 に承認済み）。(2) 重い版を走らせる時刻（機械を長く使うため、速度計測の予定と重ねない）。結果の採否は終了コードで決まり、人の確認は要らない |

## 11. ユーザーの裁定（2026-11-25 23:30 ごろ）

| # | 問い | 設計時の推奨 | 裁定 | 理由・反映先 |
|---|---|---|---|---|
| Q1 | スレッド数のつまみを環境変数にするか、利用者向けの CLI にするか | 環境変数 | **CLI オプション `--cpu-threads`**（「1 オプションにする」） | 設計は §6.2。GUI には今は入れない。detsweep はこのオプションを使う |
| Q2 | 匿名名前空間の関数を `celv2::kern` に出してよいか（出荷バイトは同じ） | 出す | 推奨どおり | 速度比を測るには直接呼ぶ必要がある（§4.2） |
| Q3 | GOP 試行が RAM 不足で自動で切れ、バイトが変わる件（§6.3 の 11）を、点検結果として公開前の確認事項に載せるだけにするか、別の改修候補にするか | 確認事項に載せるだけ | 推奨どおり | スレッド数の決定性とは別の話で、この設計の範囲外 |
| Q4 | Intel SDE（AVX-512 の有無や別世代 CPU の模擬）を重い版に使うか。使うならダウンロードが要る | 今は使わない | 推奨どおり | この機械で AVX-512 と `CELV2_SIMD=avx2` の両方を試せる。AVX2 だけの機械の再現は `CELV2_SIMD=avx2` で足りる |

実装の承認も同時に出た。始めるのは R6（11-26 11:15 ごろ終了）の後で、メインセッションが進める。

## 12. 工数を減らす既存の道具

| 道具 | 使い道 | 入手 |
|---|---|---|
| dav1d checkasm（1.4.3）の設計 | ハーネスの使い勝手と速度の計り方 | 読むだけ（§5） |
| CTest、`tests/check.h` | checkasm の登録と G7 への自動の組み込み | 既にある |
| `gates\batch.py`、`c22d\batch.py` | detsweep の雛形（再開、CPU マスク、md5、`crop_clip`） | 既にある |
| avmdec `--recon` | 位置特定の段2 | 既にある |
| MSVC の AddressSanitizer（`/fsanitize=address`） | 重い版で checkasm の範囲外アクセスを捕まえる | MSVC に同梱（ダウンロード不要）。Vulkan を含まない checkasm だけに使う |
| 既存の `*_ref` 関数（`rdi::tcq_ref`、`sums_ref`、`fdct_ref`、`wiener_*_ref`、`ccso_bin_of`、`predict_ref` など） | P2 の素朴版 | 既にある |

## 13. 未決事項とリスク

| # | 内容 | 対処 |
|---|---|---|
| 1 | `hardware_concurrency()` が CPU マスクで変わらないことは未実測 | §9 の手順1。変わる場合も `--cpu-threads` は残す（利用者向けのオプションとして裁定済み）。その場合はヘルプに「CPU マスクに従う」と書き足す |
| 2 | 軽い版の所要時間（T=1 の 720p 17f）は未実測 | 手順3で測り、15 分を超えるならフレーム数を減らす |
| 3 | `celv2::kern` に出すとインライン化が変わり速度が動く可能性 | `batch.py pair` で記録（判定はしない） |
| 4 | 単体ライブラリ videolan/checkasm のライセンスは未確認 | コードを取り込まないので影響なし |
| 5 | GPU が1枚の機械では vulkan2 の軸を試せない | この機械は2枚（RTX 5090、B50）。重い版はこの機械で走らせる |

## 付録 A：SIMD 関数の一覧（a37f6c2、`src/` のみ）

「可視」：pub＝ヘッダに宣言があり、テストから呼べる。anon＝匿名名前空間で、呼べない。「型」：int＝整数で完全一致、fp＝浮動小数点（コードがビット一致を約束）。
AVX-512 で実行時に選ぶのは 10 と 28 だけ。他は常に AVX2。

| # | 場所・関数（可視） | 計算 | 型 | 素朴版 | 既存の照合 | 区分 |
|---|---|---|---|---|---|---|
| 1 | ccso_apply.cpp:72 `row_blocks`（anon、入口 `ccso_apply_row` pub） | CCSO の適用 | int | AVM の ccso.c、関数内の端数処理 | test_ccso_apply `matches_avm_filter` | P2 |
| 2 | ccso_apply.cpp:100 `class_row`（anon、入口 `ccso_class_row` pub） | CCSO のクラス番号 | int | 関数内の端数処理 | 間接のみ（test_ccso `unit_stats_match_filter`） | P1 |
| 3 | ccso_search.cpp:91 `bins16`（anon、`ccso_bins16` pub） | CCSO の差の区分 | int | `ccso_bin_of` | test_ccso `bins16_match_bin_of` | P2 |
| 4 | ccso_search.cpp:119 `search`（anon、入口 `ccso_search` pub） | CCSO の統計の数え上げ | int | 関数内の端数ループ（単独では呼べない） | なし | P1 |
| 5 | cdef_search.cpp:43 `cdef_block_errors`（pub） | CDEF 全強度の SSE | int | AVM `av2_cdef_filter_fb` | test_cdef_search `errors_match_avm` | P2 |
| 6 | cdef_search.cpp:156 `min_sum`（anon） | min(a,b) の和、打ち切りつき | int | 関数内の端数処理 | なし | P1 |
| 7 | encoder.cpp:81 `satd_src`（anon） | SATD（4×4 アダマール） | int | `satd_ref`（kernels_ref.cpp:14、8 bit 同士のみ） | なし | P1 |
| 8 | full_search.cpp:82 `argmin_row` ほか（anon、入口 `fs_whole_pel` pub） | 全探索の SAD 和と最小 | int | 飽和時の分岐、テストの `old_whole_pel`（SSE） | test_full_search `whole_pel` | P2 |
| 9 | full_search.cpp:138 `fs_cells_row_avx2`（pub） | 8×8 セルの SAD（mpsadbw） | int | なし | AVX-512 と比較のみ | P3 |
| 10 | full_search_avx512.cpp:14 `fs_cells_row_avx512`（pub） | 同上（vdbpsadbw） | int | AVX2 版のみ | `compare_cells` | P3 |
| 11 | quant.cpp:88 `tcq_prep`（anon） | TCQ の前処理（大きさ、eob） | fp | なし | 間接のみ | P1 |
| 12 | quant.cpp:177 `tcq_pre`＋`tcq_fresh`（anon） | TCQ 候補の前段 | fp（quant.cpp:159） | `tcq_cands` | test_rd_int `tcq_pre_exact` | P2 |
| 13 | quant.cpp:273 `tcq_levels`（anon、入口 `quantize` pub） | TCQ（double の Viterbi） | fp | なし | 自分自身との比較のみ | P1 |
| 14 | quant.cpp:426 `tcq_cost`（anon、入口 `quantize_cost` pub） | TCQ のコストだけ | fp（quant.cpp:424） | `tcq_levels`（SIMD） | test_transform（`quantize` と） | P3 |
| 15 | rd_int.cpp:153 `pre_cands`（anon） | 整数 TCQ の候補 | int | `cands_of` | test_rd_int `cands_pre_pass_exact` | P2 |
| 16 | rd_int.cpp:215 `prep`（anon） | X2 と eob | int | `rdi::tcq_ref` の中 | 17 経由 | P2 |
| 17 | rd_int.cpp:615 `rdi::tcq_vec`（pub） | 整数 TCQ の Viterbi | int | `rdi::tcq_ref` | `tcq_vec_matches_ref` | P2 |
| 18 | rd_int.cpp:700 `rdi::sums`（pub） | 逆量子化と SSE・ビット | int | `rdi::sums_ref` | `tcq_vec_matches_ref` | P2 |
| 19 | rd_int.cpp:433 `fdct_avm` ほか（anon、入口 `rdi::fdct` pub） | 整数 DCT（AVM 互換） | int | `rdi::fdct_ref` | `fdct_matches_products` | P2 |
| 20 | rd_pass.cpp:604 `predict_ref`（pub） | 8 タップ補間（int32） | int | 関数内の素朴ループ | 21 の参照として使われる | P2 |
| 21 | rd_pass.cpp:667 `predict_8tap`（anon、入口 `predict`・`predict_chroma` pub） | 8 タップ補間（int16＋madd） | int | `predict_ref`、テストの `predict_chroma_old` | `predict_matches_ref`、`chroma_pred` | P2 |
| 22 | rd_pass.cpp:1929 `full_search_old`（pub） | 旧・整数画素のセル SAD | int | なし | 23 の参照 | P3 |
| 23 | rd_pass.cpp:2002 `full_search`（pub） | 小数画素のセル SAD・MV | int | `full_search_old` | `full_search_planes`、`CELV2_FS_VERIFY` | P3 |
| 24 | residual.h:15 `block_residual`（pub） | 残差 | int | 関数内の端の処理 | test_gpu_intra `block_residual_matches_per_sample` | P2 |
| 25 | residual.h:41 `average_into`（pub） | 平均 (a+b+1)>>1 | int | テスト内の式 | test_gpu_intra | P2 |
| 26 | tpl.cpp:64・72 `sad16`・`sad8`（anon） | SAD | int | なし | なし | P1 |
| 27 | transform.cpp:163 `fwd_dct_avx2`（pub） | float の Lee DCT と丸め | fp（transform.cpp:190） | 倍精度 DCT（±1、ビット一致ではない） | test_transform（倍精度と、AVX-512 と） | P3 |
| 28 | transform_avx512.cpp:63 `fwd`（anon、入口 `fwd_dct_avx512` pub） | 同上（AVX-512、16 以上） | fp（同ファイル :3-4） | AVX2 版のみ | test_transform:123-140 | P3 |
| 29 | wiener_sums.cpp:54 `wiener_rect_sums`（pub） | Wiener の正規方程式の和 | int | `wiener_sums_ref` | test_wiener_sums `sums_match_ref` | P2 |
| 30 | wiener_sums.cpp:110 `wiener_class_sums`（pub） | クラスごとの和 | int | `wiener_class_sums_ref` | `class_sums_match_ref` | P2 |
| 31 | codec_state.cpp:159 `block_sse`（anon） | CDEF 後のブロック SSE | int | 呼び出し側の端の処理（単独では呼べない） | なし | P1 |

P1 は 8 件（2, 4, 6, 7, 11, 13, 26, 31）、P2 は 16 件、P3 は 7 件。`ccso_search.h:39` は宣言のみ。

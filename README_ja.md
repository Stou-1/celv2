# CelV2 — GPU（Vulkan）で動くオープンソースの AV2 エンコーダ

CelV2 は、AV1 の後継として AOMedia が開発している動画コーデック **AV2**（AOM Video 2）で動画を圧縮する、無料・オープンソースの
実験的なエンコーダです。Windows で動きます。動きの探索と候補の採点を Vulkan に対応した GPU で行い（GPU がなければ CPU で行い、
出力は同じです）、最終の選択は CPU が行います。出力が AVM v1.0.0 の参照デコーダでビット単位まで正しく復号できることを、
テストでフレームごとに確かめています。

日本語の GUI と、[AviUtl2（AviUtl ExEdit2）から AV2 の MP4 を書き出す出力プラグイン](https://github.com/Stou-1/celv2-aviutl2)
もあります。English: [README.md](README.md) ／ 紹介ページ: <https://stou-1.github.io/celv2/>

| | |
|---|---|
| 対応 OS | Windows 10 / 11（64 ビット）、AVX2 に対応した CPU |
| 速く変換するには | Vulkan に対応した単体 GPU（RTX 5090 と Intel Arc Pro B50 で動作を確認）。なくても変換できますが、とても遅くなります |
| 入力と出力 | GUI：ffmpeg が読める動画 → MP4。コマンドライン（celv2enc）：y4m → IVF |
| 別に必要なもの | ffmpeg（ffmpeg.exe と ffprobe.exe）。音声付きの MP4 には MP4Box（任意） |
| ライセンス | BSD 3-Clause Clear |

## 使い方

1. [リリースのページ](https://github.com/Stou-1/celv2/releases)から zip をダウンロードして展開します。
2. `CelV2Gui.exe` を起動します。
3. 動画をドロップし、画質を選んで「変換開始」を押します。

詳しい使い方は [gui/README_ja.txt](gui/README_ja.txt)（zip にも入っています）にあります。AviUtl2 で使うときは、プラグインだけを
入れれば動きます（エンコーダは同梱）。

## 知っておいてほしいこと

- **実験的なソフトです。** AV2 の規格はまだ変わる可能性があり、将来のデコーダで再生できる保証はありません。
- **再生できるソフトはまだ少ないです。** AVM の avmdec と、2026 年 11 月 16 日（6eaca3c）以降の dav2d で復号できます
  （「速い」で書き出した一部の動画は、dav2d の版によって色が正しく出ません）。
- **圧縮率は、最良の AV1 エンコーダにまだ届きません。** 同じ画質で、SVT-AV1 の最も遅い設定（preset 0）より平均 17.2% 大きくなります
  （v0.4.0 の既定。1080p の 8 素材、PSNR-YUV の BD-rate。v0.4.1 も圧縮は同じです）。
- **コードは 100% AI 製です。** CelV2 自身のコードと文書は、すべて AI（Anthropic の Claude。Claude Code を使用）が書きました。
  作者は目標を決め、判断をしました。AVM などの第三者のコードは、それぞれの作者とライセンスのままです。

CelV2 は独立したプロジェクトです。Alliance for Open Media とは関係がなく、承認も受けていません。

# muse-inference-metal v0.1.0

Meta の [muse-inference](https://github.com/meta-models/muse-inference) をベースに、Apple M5 Ultra で **Muse Glimmer 1.5 30B** と **Gemma 4 31B IT** を使えるようにしたフォークです。同じソースツリーで、モデルごとに Python 環境を分けてビルドします。

| モデル | 手順 | 起動設定 | 既定ポート | 性能比較 |
|---|---|---|---:|---|
| Glimmer | [ビルド](#ビルド) | `glimmer.py` の `--variant exact` または `turbo` | 18761 | [資料の共有](#glimmer-の性能と使い方) |
| Gemma | [導入・補正・対話](gemma4-ja.md) | `gemma4.py` の `--profile standard`（既定）または `turbo` | 18762 | [日本語対話](#gemma-の性能と使い方) |

どちらも muse-inference rc7 の HTTP サーバーで `/health`、`/v1/models`、`/v1/chat/completions` を提供します。切り替えるときは先に起動中のサーバーを終了してください。Gemma はテキスト専用で、GPU は一度に1要求を処理します。対応パラメータと制約は [Gemma の使い方](gemma4-ja.md) を参照してください。

## ソースの取得

このフォークの v0.1.0 は Git タグ `metal-v0.1.0` で取得できます。両モデルで使う Meta 公式の Python パッケージ `muse-inference` のバージョンは `0.1.0rc7` です。

```sh
git clone --branch metal-v0.1.0 --single-branch https://github.com/asdf-jp/muse-inference-metal.git
cd muse-inference-metal
```

[Glimmer のビルド](#ビルド)または [Gemma の準備とビルド](gemma4-ja.md#準備とビルド)に進んでください。

## 共通クライアント

どちらか一方のサーバーを起動したら、[共通のクライアント例](../examples/text_chat.py)を使えます。`metal/` で起動中のポートを指定します。`/v1/models` から名前を取得し、`muse_inference.Client.chat` に渡します。

```sh
# Gemma の既定ポート。Glimmer を起動している場合は 18761
python examples/text_chat.py --port 18762 "空が青い理由を二文で教えて。"
```

## Glimmer の性能と使い方

[English](../../README.md) · [動作環境](build.md) · [性能比較](performance.md) · [出力の互換性](rc7.md)

[![既読の512K資料に8件同時に質問したときの全件完了時間。公式rc6は47.09秒、Exactは37.22秒、Turboは9.82秒。](results/overview.svg)](performance.md#registered-document-eight-simultaneous-questions)

同じ資料を使って8件同時に質問する試験では、Turbo は公式 rc6 比で**既読なら4.74倍、資料の初読を含めると2.09倍**の速度でした。質問と seed を変えた5組について、各組の速度比の中央値を示しています。公式版は保存枠が1、Exact と Turbo は8です。[測定条件と全結果](performance.md)

[![キャッシュなしで1件を処理したときの公式rc6・Exact・Turboの速度。8K・64K・512Kで比較。8KのTurboはPrefill 3,429 tok/s、Decode 118.4 tok/s。](results/throughput.svg)](performance.md#one-active-reader)

[Prefill と Decode の測定](protocol.md#counting-time-and-tokens)では、最初の応答が届くまでの新規入力の処理速度と、それ以降の生成速度を分けています。

| 選択肢 | 向いている用途 |
|---|---|
| **Turbo** | 応答速度を優先する場合。特に長い資料を複数の会話で共有する場合に有効です。同じ seed でも公式版と生成結果が変わります。 |
| **Exact** | 公式版との出力一致を検査する場合。比較する公式サーバーの受付上限を1にして、入力・設定・履歴を揃えます。 |

現行版のベースは **rc7** です。[rc7 の検証](rc7.md)では、Exact の生成トークン列が公式版と low の23件すべてで一致しました。速度のグラフは rc6 での測定です。

## Gemma の性能と使い方

[導入と使い方](gemma4-ja.md) · [サーバー比較と測定条件](gemma4-ja.md#サーバー間の速度比較) · [推論処理の測定](gemma4-results.md) · [対話の評価](gemma4-ja.md#実機での測定結果) · [検算手順](gemma4-checks.md)

### 同じ本体重みで比較

[![oQ4e 32K の同じ重みでの日本語会話。初読速度、本文速度、継続の待ち時間。本文は各構成で次の tok/s。MLX-LM 33.54, oMLX auto (VLM) 24.77, oMLX + DFlash-2 24.50, TensorFold 22.65, mlxcel 24.06, Basalt 23.49, MLX-VLM 29.61, Muse Standard 85.85, Muse Turbo 92.19。](gemma4-data/server-same.svg)](gemma4-ja.md#サーバー間の速度比較)

**Heretic ARA oQ4e** の同じ重みで、32K の履歴の初読から日本語の 2 返信を終えるまで、**Muse Standard は平均 13.72 秒、Muse Turbo は 13.41 秒**でした。他の構成では下書きなしの MLX-VLM が平均 **29.89 秒**で最短でした。継続時の待ち時間は、履歴をどこまで再利用できるかで大きく変わります。[初回と継続の待ち時間、入力長別の速度](gemma4-ja.md#サーバー間の速度比較)も確認できます。

### ランタイム別の実測最速構成

[![IT 32K の各ランタイムで最も速かった本文生成速度、単位は tok/s。Muse Turbo 93.90, MLX-LM 35.48, llama.cpp Q4_0 · batch 8K 34.20, MLX-VLM · A8, step 4K 31.07, oMLX Assistant · block 2 29.06, Basalt PV · Q3, row, direct 26.64, mlxcel 24.81, TensorFold · direct 23.41。](gemma4-data/server-fastest.svg)](gemma4-ja.md#ランタイム別の実測最速構成)

**標準 IT の 32K** では、重みの量子化方式が違う構成も含め、ランタイムごとに 60 返信の合算本文速度が最高だったものを選びました。初読と継続待ちも同じ構成の値です。Basalt は PV-MACaQ、llama.cpp は GGUF Q4_0、ほかは元の MLX 4bit を使っています。[使用した重みと出力の確認結果](gemma4-ja.md#ランタイム別の実測最速構成)を併記しています。

両図とも 6 人物 × 2 系列 × 5 往復を 1 会話ずつ HTTP で測定しました。**Input** は初回の本文が届くまでの入力速度、**Reply** は最初に届いた部分を除いた本文速度、**Follow-up** は継続時に本文が届くまでの時間の中央値です。

| 設定 | 向いている用途 |
|---|---|
| **Standard** | 初めて使うときの既定設定です。英語やコードでは `--draft full` を付けると下書きにも全語彙を使えます。 |
| **Turbo** | 日本語の会話を速くしたいときに、[手元で下書きを補正](gemma4-ja.md#turbo-の補正)して使います。指示への追従や設定の記憶も確認してください。 |

どちらも Glimmer の Exact 相当の出力一致は保証しません。oQ4e 32K の Muse 2 設定による 12 組の会話を方式名を伏せて AI が読んだところ、[代筆や記憶違いなどの指摘](gemma4-ja.md#実機での測定結果)があったのは各 60 返信のうち Standard が 3 件、Turbo が 9 件でした。

## ビルド

ここからは Glimmer の手順です。Gemma は[専用の Python 環境でビルド](gemma4-ja.md#準備とビルド)してください。

検証環境は M5 Ultra（GPU 80コア、256 GiB）、macOS 27.0、Xcode 27.3、arm64 版 Python 3.12 です。フル版の Xcode で初回設定を済ませ、設定の「Components」から Metal Toolchain を導入してください。Git、curl、両版とモデル用に30 GiB以上の空きが必要です。

取得したソースを空白のないパスに置き、ルートで次のコマンドを実行します。

```sh
cd metal
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
xcrun --sdk macosx metal --version
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --require-hashes --only-binary=:all: -r requirements.lock
python -m pip check
python glimmer.py fetch
python glimmer.py build --variant turbo
python glimmer.py check --variant turbo
```

Exact を使う場合はビルド・検査・起動時に `--variant exact` を指定します。両版を同じディレクトリに用意できます。[ビルド手順とトラブル対処](build.md)

## モデル取得と起動

[利用条件](distribution.md#model-and-tokenizer)を確認し、公式の Metal INT4 Text + Vision モデル（約18 GB）を取得します。検証対象はテキスト入力です。

```sh
python glimmer.py model --download
python glimmer.py serve --variant turbo --port 18761
```

手元にモデルがある場合は取得を省略し、`serve` に `--models /path/to/parent` を追加します。指定先は `metal-int4-text-vision/` の親ディレクトリです。

別のターミナルから[リクエスト例](../README.md#run-a-local-server)を送信します。サーバーは `127.0.0.1` でのみ接続を受け付けます。認証はありません。停止は Ctrl-C です。

既定では受付1件・保存1件です。8件ずつに増やす場合は停止後に次のコマンドで起動します。

```sh
python glimmer.py serve --variant turbo --port 18761 --concurrency 8 --keep 8
```

1会話の上限は入力と出力を合わせて1,048,576トークンです。同時に扱える量は資料の長さや共有範囲によって変わります。

[測定手順](protocol.md) · [再検査](recheck.md) · [ライセンス](../../LICENSE) · [第三者の表示](../../NOTICE.md)

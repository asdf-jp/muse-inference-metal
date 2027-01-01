# muse-inference-metal

Meta の [muse-inference](https://github.com/meta-models/muse-inference) をベースに、Apple M5 Ultra で **Muse Glimmer 1.5 30B** と **Gemma 4 31B IT** を使えるようにしたフォークです。同じソースツリーで、モデルごとに Python 環境を分けてビルドします。

| モデル | 手順 | 起動設定 | 既定ポート | 性能比較 |
|---|---|---|---:|---|
| Glimmer | [ビルド](#ビルド) | `glimmer.py` の `--variant exact` または `turbo` | 18761 | [資料の共有](#glimmer-の性能と使い方) |
| Gemma | [導入・補正・対話](gemma4-ja.md) | `gemma4.py` の `--profile standard`（既定）または `turbo` | 18762 | [日本語対話](#gemma-の性能と使い方) |

どちらも muse-inference rc7 の HTTP サーバーで `/health`、`/v1/models`、`/v1/chat/completions` を提供します。切り替えるときは先に起動中のサーバーを終了してください。Gemma はテキスト専用で、GPU は一度に1要求を処理します。対応パラメータと制約は [Gemma の使い方](gemma4-ja.md) を参照してください。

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

[導入と使い方](gemma4-ja.md) · [測定条件と全結果](gemma4-results.md) · [対話の評価](gemma4-ja.md#実機での測定結果) · [検算手順](gemma4-checks.md)

[![Gemma の oQ4e で 32K の日本語対話。生成速度は Standard が 89.95、Turbo が 96.06 tok/s。継続時の本文開始は中央値で 95.8 ミリ秒と 87.2 ミリ秒。](gemma4-data/profiles.svg)](gemma4-results.md#six-japanese-roles-on-oq4e)

6 人物で各 2 系列、各 5 往復の計 60 返信を比べると、**Turbo の生成速度は Standard より 6.8% 高く**、初読から 2 返信の完了までは平均で **13.71 秒から 13.41 秒**に短縮しました。自由な発話 36 件は、設定を変更する回とその後の確認を除いた集計です。

[![標準 IT の 32K と oQ4e の 16K・32K で初読と生成を比較。標準 IT の 32K で Turbo は初読 2,893 tok/s、生成 97.40 tok/s。](gemma4-data/throughput.svg)](gemma4-results.md#two-japanese-roles)

2 枚目は先ほどの 6 人物のうち 2 人物に絞り、同じ seed で 2 回ずつ測った結果です。IT は標準の 4bit 版、oQ4e は混合量子化版です。Gemma はウォームアップ後に 1 会話ずつ処理し、[初読と生成の計測区間](gemma4-results.md#what-was-measured)も Glimmer と異なります。

| 設定 | 向いている用途 |
|---|---|
| **Standard** | 初めて使うときの既定設定です。英語やコードでは `--draft full` を付けると下書きにも全語彙を使えます。 |
| **Turbo** | 日本語の会話を速くしたいときに、[手元で下書きを補正](gemma4-ja.md#turbo-の補正)して使います。指示への追従や設定の記憶も確認してください。 |

どちらも Glimmer の Exact 相当の出力一致は保証しません。上の 12 組の会話を方式名を伏せて AI が読んだところ、[代筆や記憶違いなどの指摘](gemma4-ja.md#実機での測定結果)があったのは各 60 返信のうち Standard が 3 件、Turbo が 9 件でした。

## ビルド

ここからは Glimmer の手順です。Gemma は[専用の Python 環境でビルド](gemma4-ja.md#準備とビルド)してください。

検証環境は M5 Ultra（GPU 80コア、256 GiB）、macOS 27.0、Xcode 27.3、arm64 版 Python 3.12 です。フル版の Xcode で初回設定を済ませ、設定の「Components」から Metal Toolchain を導入してください。Git、curl、両版とモデル用に30 GiB以上の空きが必要です。

`main` ブランチまたはソースアーカイブを空白のないパスに展開し、ルートで次のコマンドを実行します。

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

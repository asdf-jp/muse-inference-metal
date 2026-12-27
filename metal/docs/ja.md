# muse-inference-metal

Meta の [muse-inference](https://github.com/meta-models/muse-inference) をベースに、**Muse Glimmer 1.5 30B** のローカル推論を Apple M5 Ultra 向けに最適化しました。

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

## ビルド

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

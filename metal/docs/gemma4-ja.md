# Gemma 4 31B IT の使い方

[English](gemma4.md) · [API 仕様](gemma4-api.md) · [サーバー比較](#サーバー間の速度比較) · [測定結果](gemma4-results.md) · [検算](gemma4-checks.md) · [Glimmer](ja.md)

このフォークで追加した、M5 Ultra 向けのテキスト推論機能です。起動には `gemma4.py` を使います。HTTP は Glimmer と同じ muse-inference rc7 のサーバーを使い、Gemma のチャットテンプレート、トークナイザー、下書き、本体推論、KV 管理を専用のアダプターから呼び出します。

## 用途で選ぶ

| 用途 | 指定 | 下書き |
|---|---|---|
| 日本語の対話、最初の試用 | `--profile standard`（既定） | 日本語向けの32,768候補。中間層4bit、語彙投影8bit |
| 英語、コード、多言語 | `--profile standard --draft full` | 全262,144語彙。中間層・語彙投影とも4bit |
| 日本語の会話で速度を比較 | `--profile turbo` | 日本語向け下書きにローカルで補正を加え、木の配分と演算を変更 |

通常は Standard から始めてください。どの設定でも本体は元の重みで全262,144語彙を評価し、指定された分布から抽選します。下書きにない語も出力できます。保存済みの全域 KV の一部を INT8 で保持し、直近と局所は BF16 で保持します。全履歴とモデルが定めた Attention 範囲を使います。

`check` や `/v1/gemma/settings` の `tree` は長い履歴に使う方式です。Turbo では INT8 の保存済み履歴があるときに `reach_budget` を使います。履歴が BF16 だけの短い入力では両設定とも `frontier_lean` を使い、下書きは選んだものを維持します。残りの生成枠が8未満なら、枠に収まる短い候補列や本体1行に切り替えます。

両設定とも浮動小数点演算や内部の量子化に伴う差があります。Glimmer の Exact 相当の出力保証はありません。同じ seed でも文面、長さ、設定の記憶や代筆の有無が変わります。Turbo の速さも文章によって変わります。[比較結果と注意点](gemma4-results.md)

## 準備とビルド

検証環境は Apple M5 Ultra（GPU 80コア、256 GiB）、macOS 27.0、Xcode 27.3、arm64 版 Python 3.12.14 です。高速カーネルは80コア版 M5 Ultra の Apple10 と NAX を確認して起動します。Xcode の初回セットアップを済ませ、設定の Components から Metal Toolchain を導入してください。標準モデル一式、Python 環境とビルド用に約25 GiB、ほかにダウンロード時の作業領域を確保します。

[取得したソース](ja.md#ソースの取得)または[ソースアーカイブ](distribution.md#source-package)のルートから実行します。Glimmer 用の環境とは分けます。

```sh
cd metal
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
xcrun --sdk macosx metal --version
python3.12 -m venv .venv-gemma4
source .venv-gemma4/bin/activate
python -m pip install --only-binary=:all: --require-hashes -r optimizations/gemma4/requirements.lock
python -m pip check
python gemma4.py build
```

Standard と Turbo でネイティブビルドは1つです。内部ディレクトリ `.local/gemma4/turbo` に両方が入ります。別のターミナルで使うときは `metal/` に移動し、`source .venv-gemma4/bin/activate` を実行します。

## モデルの取得と初回の起動

先に[各モデルの利用条件](distribution.md#gemma-models-and-tools)を確認してください。標準 MLX 4bit IT と BF16 Assistant を合わせて約19.42 GB です。

```sh
python gemma4.py model --download
python gemma4.py prepare
python gemma4.py check
python gemma4.py chat --prompt "今日の海はどんな色？　灯台守になって答えて。" --seed 831
```

`model --download` は[固定したファイル](../optimizations/gemma4/models.lock.json)を `.local/gemma4/models/standard` と `.local/gemma4/models/assistant` に取得します。既存のディレクトリは検証のみです。`prepare` は元の重みを変更せず、`.local/gemma4/drafts/` に日本語向けと全語彙の2種類を作成します。以後の起動はオフラインで可能です。`check` は使用する重み、下書き、ネイティブ成果物のハッシュを照合し、設定を表示します。

`chat` と `serve` は起動時にも本体全体と使用する下書きを検査します。`chat --prompt` を毎回起動すると、読み込みを繰り返し、前回の状態は残りません。対話を続けるなら対話形式の CLI またはローカルサーバーを起動したまま使います。[起動と初回入力の所要時間](gemma4-results.md#loopback-http)は別々に測定しました。

すでに正当な入手経路で取得済みの場合は、次のようにディレクトリを指定できます。下書きの出力先に入力モデルの配下を指定することはできません。

```sh
IT=/path/to/standard-it
ASSISTANT=/path/to/bf16-assistant
OUT=.local/gemma4/it-drafts
python gemma4.py model --model "$IT" --assistant "$ASSISTANT"
python gemma4.py prepare --assistant "$ASSISTANT" --drafts "$OUT"
python gemma4.py chat --model "$IT" --drafts "$OUT" --draft full --prompt "Tell me a story about snow."
```

`chat` は `--prompt` を省くと対話形式になります。`--system` で最初の指示を指定できます。1行ずつ入力し、`/reset` で履歴を初期化、`/quit` で終了します。本文は標準出力、設定、seed、ID 数と終了理由は標準エラー出力に出ます。

## Turbo の補正

公開の標準 IT と Assistant だけで試す場合は、既定の取得先から次のコマンドで準備できます。最初から Turbo を使う場合も、これ1回で Standard の下書きまで作成します。

```sh
python gemma4.py prepare --profile turbo --calibration-model .local/gemma4/models/standard
python gemma4.py check --profile turbo
python gemma4.py chat --profile turbo --prompt "映画館の映写室から見える景色を教えて。"
```

合成した9場面をそれぞれ2系列で7往復し、固定した72件を使って Assistant を補正します。検証した M5 Ultra では教師ごとに初回約 11〜12 分、プロセスの物理メモリは最大で約 60 GiB を使いました。入力はソースに含まれる架空の場面だけです。個人の履歴、過去の研究ブランチや手作業での学習は不要です。検証に成功した補正だけを保存します。中断した場合は同じコマンドを再実行できます。

### oQ4e を手元に持っている場合

Heretic ARA oQ4e は[固定リビジョン](../optimizations/gemma4/models.lock.json)と一致するローカルの重みだけを扱います。自動取得はありません。次の例は既定の場所に元の BF16 Assistant がある場合です。別の場所なら `model` と `prepare` に `--assistant` も付けてください。

```sh
MIXED=/path/to/authorized/oq4e
OUT=.local/gemma4/mixed-drafts
python gemma4.py model --model "$MIXED"
python gemma4.py prepare --profile turbo --calibration-model "$MIXED" --drafts "$OUT"
python gemma4.py check --profile turbo --model "$MIXED" --drafts "$OUT"
python gemma4.py chat --model "$MIXED" --drafts "$OUT"
python gemma4.py serve --profile turbo --model "$MIXED" --drafts "$OUT"
```

元の Turbo 測定で用いた補正は oQ4e を教師にしたものです。`draft.teacher` は `mixed` と表示されます。標準 IT を本体にしてこの条件を再現する場合も同じ `--drafts "$OUT"` を指定します。標準 IT だけで作った補正は `standard` と表示される別の成果物で、標準 IT 本体のみ対応します。補正元ごとに別の `--drafts` を用意してください。Turbo の下書きには専用の候補表が必要なため `--draft full` は併用できません。

## API から使う

`GET /openapi.json` で、起動中の Gemma が受け付けるテキスト用の項目を確認できます。メッセージ順や履歴込みの長さは要求時に検査します。SSE は複数の ID をまとめることがあります。連続するバイト列を途中で切ると表示内容が変わり得るため、文字列が確定してから送ります。

既定の標準 IT で試す場合は、ほかの推論プロセスを停止して次のように起動します。API キーによる認証はありません。信頼できるマシンの IPv4 ループバック専用です。

```sh
python gemma4.py serve --port 18762
```

別のターミナルで同じ Python 環境を有効にすれば、Glimmer と同じ[クライアント例](../examples/text_chat.py)から `python examples/text_chat.py --port 18762 "港の朝を一言で。"` を実行できます。

curl から次のようにも呼び出せます。モデル名は `/v1/models` で確認してください。oQ4e の場合は `gemma-4-31b-it-oq4e` です。

```sh
curl -fsS http://127.0.0.1:18762/health
curl -fsS http://127.0.0.1:18762/v1/models
curl -fsS http://127.0.0.1:18762/v1/gemma/settings
curl -fsS http://127.0.0.1:18762/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"gemma-4-31b-it","messages":[{"role":"user","content":"港の朝を一言で。"}],"temperature":0.8,"top_p":0.95,"top_k":0,"seed":831,"max_tokens":96}'
curl -fsSN http://127.0.0.1:18762/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"gemma-4-31b-it","messages":[{"role":"user","content":"雨上がりの空を俳句にして。"}],"session_id":"haiku1","stream":true,"stream_options":{"include_usage":true},"max_tokens":128,"seed":31}'
```

- `chat` と `serve` の既定値は temperature 0.8、top_p 0.95、top_k 0、thinking 無効、生成上限2,048 ID です。seed は指定しなければ要求ごとに抽選します。`temperature=0` は貪欲選択です。
- 本文はテキストのみです。先頭に任意の `system` を置き、`user` と `assistant` を交互に並べ、最後を `user` にします。画像、ツール呼び出し、構造化出力の強制、任意の停止文字列、thinking の有効化には対応していません。未対応のパラメータはエラーになります。
- 毎回履歴全体を `messages` に送ります。同じ `session_id` の会話に限り、再描画したテンプレートの ID が一致する保存点を再利用します。別会話には別の ID を使ってください。匿名の要求では履歴を保持しません。再利用数は `usage.prompt_tokens_details.cached_tokens` に入ります。
- 入力と生成予約の合計は最大262,144位置、JSON は8 MiBまでです。自動切り捨てはありません。`--context` で上限を下げられます。`--max-tokens` は要求側が省略したときの既定値です。
- HTTP は複数の接続を受け付けます。GPU では1件ずつ処理し、既定で4件まで待機できます（`--queue`）。同じセッションの実行中は409、満杯なら429です。切断すると、その要求を次の確認点で止めます。再試行には同じ全履歴を送ってください。
- 既定の `--keep 2`、`--cache-gib 24` で、最大2会話、各4保存点まで保持します。容量は保存済みの本体 KV の上限です。重みや一時領域なども含むプロセス全体ではこれを超えます。`--keep 0` で再利用を止められます。終了は Ctrl-C です。

OpenAI Python SDK の例は[検算用の別環境](gemma4-checks.md#live-http-and-cache-checks)で実行します。SDK の依存関係は `checks/gemma4/client.lock` で固定しています。サーバー側の環境には追加しないでください。

[SDK の例、セッション削除、エラー一覧](gemma4-api.md) · [ビルドと採点の再現](gemma4-checks.md) · [実装と補正の由来](gemma4-runtime.md)

## サーバー間の速度比較

[英語の詳細と測定条件](gemma4-servers.md) · [実行手順](gemma4-server-setup.md) · [1 返信ごとの CSV](gemma4-data/server-turns.csv)

80 コア GPU、256 GiB の M5 Ultra で、日本語の会話をループバック HTTP から 1 会話ずつ実行しました。初めに **同じ本体重み** で比較し、次に [量子化方式も変えて各ランタイムの実測最速構成](#ランタイム別の実測最速構成)を調べました。各条件は 6 人物 × 2 系列 × 5 往復です。初回は全方式に同じメッセージを送り、2 回目以降はそれぞれの実際の返答を含む全履歴を送りました。

### 同じ本体重みで比較

[![oQ4e 32K の同じ重みでの日本語会話。初読速度、本文速度、継続の待ち時間。本文は各構成で次の tok/s。MLX-LM 33.54, oMLX auto (VLM) 24.77, oMLX + DFlash-2 24.50, TensorFold 22.65, mlxcel 24.06, Basalt 23.49, MLX-VLM 29.61, Muse Standard 85.85, Muse Turbo 92.19。](gemma4-data/server-same.svg)](gemma4-data/servers.csv)

**Heretic ARA oQ4e の 32K** で最初の本文が届くまでの時間と、初読から 2 返信・5 返信が終わるまでの合計は 12 会話の平均です。継続は残り 48 返信での本文開始時間の中央値と 90 パーセンタイルです。再利用率は各サーバーが再利用したと報告したトークン数を、継続時の入力総数で割った値です。

| サーバー | 本文 tok/s | 初回本文 秒 | 継続 中央値 ms | 継続 p90 ms | 2 返信 秒 | 5 返信 秒 | 再利用率 |
|---|---:|---:|---:|---:|---:|---:|---:|
| MLX-LM | 33.54 | 24.73 | 23,841.6 | 24,020.7 | 53.19 | 131.91 | 0.00% |
| oMLX text · 24 GB | 24.75 | 24.11 | 6,923.9 | 8,696.7 | 39.24 | 69.25 | 83.71% |
| oMLX text · 48 GB | 24.76 | 23.82 | 2,258.9 | 4,782.4 | 35.07 | 51.29 | 99.64% |
| oMLX auto (VLM) | 24.77 | 23.83 | 2,247.1 | 4,764.4 | 35.05 | 51.20 | 99.64% |
| oMLX + Assistant | 27.80 | 23.81 | 2,201.5 | 4,718.1 | 34.39 | 49.39 | 99.64% |
| oMLX + DFlash | 25.80 | 23.78 | 2,221.6 | 4,765.1 | 34.95 | 50.52 | 99.64% |
| oMLX + DFlash-2 | 24.50 | 23.81 | 2,263.5 | 5,180.2 | 35.66 | 51.53 | 99.65% |
| TensorFold | 22.65 | 24.13 | 293.4 | 577.2 | 31.46 | 43.13 | 99.37% |
| TensorFold + DFlash | 15.48 | 24.33 | 353.3 | 611.2 | 35.47 | 51.58 | 99.37% |
| mlxcel | 24.06 | 92.58 | 617.7 | 9,530.2 | 107.69 | 119.96 | 99.60% |
| Basalt | 23.49 | 24.87 | 442.3 | 463.0 | 32.32 | 44.29 | 99.63% |
| MLX-VLM | 29.61 | 23.87 | 731.6 | 779.1 | 29.89 | 40.48 | 99.64% |
| MLX-VLM + Assistant | 25.60 | 24.90 | 705.7 | 723.5 | 32.39 | 43.87 | 99.64% |
| MLX-VLM + MTP block | 26.20 | 24.92 | 703.7 | 717.3 | 32.17 | 43.08 | 99.65% |
| Muse Standard | 85.85 | 11.64 | 97.2 | 110.3 | 13.72 | 16.69 | 99.65% |
| Muse Turbo | 92.19 | 11.49 | 92.2 | 109.5 | 13.41 | 16.24 | 99.65% |

[![oQ4e の 32K で最初の 2 返信が終わるまでの時間と、初回・継続時の本文開始時間。](gemma4-data/server-wait.svg)](gemma4-servers.md#waiting-for-replies)

- **Muse** は両プロファイルとも共有 INT8 と BF16 の KV を併用します。日本語向けの下書きと、本体全語彙での通常抽選を使います。起動ログでビルド、下書きのハッシュ、設定を照合しました。HTTP 応答には下書きの採用数は含まれません。
- **oMLX** はテキストエンジンの RAM キャッシュを 24 GB から 48 GB に増やすと、継続時の本文開始が中央値 6.92 秒から 2.26 秒に短縮しました。自動選択はテキストだけの要求でも VLM でした。DFlash と [DFlash-2](https://huggingface.co/seudonym/gemma-4-31B-it-DFlash2-MLX) は異なる下書きです。DFlash-2 は読み込み時に下書きの線形層 47 個を 4bit に変換し、全 180 返信で実際に稼働しました。うち 72 件で投機を途中休止し、休止後の時間も含めて集計しました。
- **MLX-LM 0.32.2** では次の送信時に入力末尾 4 トークンが変わり、局所 Attention のキャッシュが満杯になるとその位置まで戻せません。今回の seed 指定経路での継続 144 件はすべて履歴を再読しました。
- **MLX-VLM** ではシステム文のリスト表現で空白が 1 トークン増えるため、全構成でテキストを文字列として同じテンプレートに渡しました。末尾 4 トークンの手前で保存します。Assistant は標準検証と、当リポジトリの [一括検証用アダプター](../checks/gemma4/serve_mlx_vlm.py)を分けました。後者は既に提案済みの位置をまとめて語彙投影し、位置ごとに本体で抽選します。照合用の試運転では同じ隠れ状態からの判定が 2K で 114 回中 1 回、32K で 86 回中 0 回変わりました。oQ4e の 32K では一括検証で 25.60 から 26.20 tok/s に上がりましたが、MLX-VLM の中では下書きなしの 29.61 tok/s が最速でした。
- **TensorFold** の既定のコピー候補と DFlash は oQ4e 32K で 60 返信すべての本文が一致しました。本文速度はそれぞれ 22.65、15.48 tok/s でした。
- **Basalt** では Assistant を読み込めても、この版の MTP は 8,192 トークンまでです。32K の自動提案と区別しました。[下書きの稼働・採択・休止の記録](gemma4-servers.md#draft-activity)を参照してください。

### 入力長別の速度

標準 IT は MLX の 4bit 版、oQ4e は Heretic ARA の混合量子化版です。同じ列では本体の 4 ファイルを全方式で共用しました。単位は tok/s です。

[![標準 IT 32K、oQ4e 16K・32K で初読から本文開始までの入力速度と本文速度を比較。](gemma4-data/server-rates.svg)](gemma4-data/servers.csv)

| 構成 | IT 32K 入力 | IT 32K 本文 | oQ4e 16K 入力 | oQ4e 16K 本文 | oQ4e 32K 入力 | oQ4e 32K 本文 |
|---|---:|---:|---:|---:|---:|---:|
| MLX-LM | 1,331 | 35.48 | 1,488 | 35.61 | 1,325 | 33.54 |
| oMLX text · 24 GB | 1,363 | 25.87 | 1,508 | 30.23 | 1,359 | 24.75 |
| oMLX text · 48 GB | 1,378 | 25.86 | 1,506 | 30.20 | 1,375 | 24.76 |
| oMLX auto (VLM) | 1,377 | 25.83 | 1,506 | 30.22 | 1,375 | 24.77 |
| oMLX + Assistant | 1,380 | 28.36 | 1,507 | 35.38 | 1,376 | 27.80 |
| oMLX + DFlash | 1,380 | 26.11 | 1,510 | 28.58 | 1,378 | 25.80 |
| oMLX + DFlash-2 | 1,381 | 24.74 | 1,511 | 27.76 | 1,376 | 24.50 |
| TensorFold | 1,358 | 23.34 | 1,472 | 23.73 | 1,358 | 22.65 |
| TensorFold + DFlash | 1,348 | 15.47 | 1,461 | 17.52 | 1,346 | 15.48 |
| mlxcel | 354 | 24.81 | 382 | 26.98 | 354 | 24.06 |
| Basalt | 1,328 | 24.36 | 1,499 | 28.76 | 1,317 | 23.49 |
| MLX-VLM | 1,383 | 31.03 | 1,504 | 33.72 | 1,373 | 29.61 |
| MLX-VLM + Assistant | 1,321 | 24.88 | 1,459 | 31.83 | 1,315 | 25.60 |
| MLX-VLM + MTP block | 1,322 | 25.46 | 1,455 | 32.50 | 1,315 | 26.20 |
| Muse Standard | 2,850 | 90.30 | 3,059 | 89.67 | 2,814 | 85.85 |
| Muse Turbo | 2,885 | 93.90 | 3,111 | 96.43 | 2,852 | 92.19 |

### ランタイム別の実測最速構成

[![IT 32K の各ランタイムで最も速かった本文生成速度、単位は tok/s。Muse Turbo 93.90, MLX-LM 35.48, llama.cpp Q4_0 · batch 8K 34.20, MLX-VLM · A8, step 4K 31.07, oMLX Assistant · block 2 29.06, Basalt PV · Q3, row, direct 26.64, mlxcel 24.81, TensorFold · direct 23.41。](gemma4-data/server-fastest.svg)](gemma4-data/server-fastest.csv)

標準 IT の 32K で、全 60 返信を測れた 44 構成から、ランタイムごとに **合算本文速度が最も高かった設定** を選びました。初読・継続・完了時間もその設定の実測値です。設定間の僅差は、seed や生成長、負荷によって入れ替わります。一部の同じ入力を予備選別にも使い、その試運転の時間は集計から除外しました。[候補別・系列別の本文速度と 2 返信の所要時間](gemma4-servers.md#which-settings-were-compared)と [全候補 CSV](gemma4-data/server-variants.csv)を確認できます。

| 構成 | 本体 | 入力 tok/s | 本文 tok/s | 初回本文 秒 | 継続 中央値 ms | 継続 p90 ms | 2 返信 秒 | 5 返信 秒 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Muse Turbo | MLX 4-bit | 2,885 | 93.90 | 11.36 | 88.7 | 99.1 | 13.15 | 15.81 |
| MLX-LM | MLX 4-bit | 1,331 | 35.48 | 24.61 | 23,735.1 | 23,903.7 | 52.63 | 130.43 |
| llama.cpp Q4_0 · batch 8K | GGUF Q4_0 | 938 | 34.20 | 34.92 | 688.1 | 704.1 | 40.31 | 49.35 |
| MLX-VLM · A8, step 4K | MLX 4-bit | 1,520 | 31.07 | 21.55 | 702.4 | 718.4 | 26.89 | 36.66 |
| oMLX Assistant · block 2 | MLX 4-bit | 1,379 | 29.06 | 23.76 | 2,245.5 | 4,866.5 | 33.90 | 48.38 |
| Basalt PV · Q3, row, direct | PV-MACaQ 3.2 bpw | 568 | 26.64 | 57.64 | 786.4 | 814.4 | 64.03 | 74.83 |
| mlxcel | MLX 4-bit | 354 | 24.81 | 92.43 | 611.5 | 9,439.5 | 106.93 | 118.58 |
| TensorFold · direct | MLX 4-bit | 1,359 | 23.41 | 24.11 | 342.0 | 588.7 | 30.97 | 42.14 |

- 本文速度と 2 返信の完了時間では選ぶ設定が変わります。MLX-LM の INT8 指定・4,096 トークン刻みは、2 返信を平均 52.63 秒から 48.21 秒に短縮しました。本文は 35.48 対 35.46 tok/s と僅差で、図の選定規則では既定設定が残りました。
- **Basalt** は通常の MLX に加え、量子化対応学習版を基に MLP を 3bit、Attention と埋め込みを 4bit にした [PV-MACaQ 3.2 bpw](https://huggingface.co/goodmai/gemma-4-31B-it-PV-MACaQ-3.2bpw-MLX) を試しました。通常の投機なしから、PV で専用 3bit 演算・KV 共有を有効にした投機なしへ替えると、本文は 24.80 から 26.64 tok/s に上がりました。初読は 1,329 から 568 tok/s に落ち、2 返信には 31.43 秒に対し 64.03 秒かかりました。
- **llama.cpp** の本体は [GGUF Q4_0](https://huggingface.co/unsloth/gemma-4-31B-it-GGUF) です。F16 と Q8 は下書きの精度です。MTP は下書きで第 1 候補を取り、prob は下書きでも抽選して本体で棄却サンプリングします。図の構成は下書きなし、バッチ 8,192 で 34.204 tok/s でした。バッチ 4,096 は 34.197 tok/s で、どちらも小数第 2 位では 34.20 です。2 返信は後者がわずかに速く、40.22 秒でした。順位には丸める前の値を使いました。
- **mlxcel** の Assistant 併用は指定した top_p では [2 トークン目から貪欲選択](https://github.com/lablup/mlxcel/blob/v0.10.0-rc.1/docs/speculative-acceptance.md#L69-L89)になるため、両図から除きました。32K の 2 返信だけの試験では下書き 258 件中 71 件を採択し、24.59 tok/s でした。
- **R.E.V.I.S. / Q.E.L.V.A.R.I.** はこの Mac に利用可能な実行環境がなく、[専用 Q4T](https://huggingface.co/mavis-ai/Gemma4-31B-Q4T) 単体では実行できません。[購入](https://mavis-ai.co.jp/ja/buy/revis/)や [ライセンス認証](https://mavis-ai.co.jp/ja/revis/docs/)は行わず、公開速度も図に含めていません。

### 出力と測定条件

次表は標準 IT で選んだ構成の出力を集計したものです。「両方」は最終返信に変更後の指定語と保持すべき設定語が共にあった回数です。[指定語の検索](../checks/gemma4/compare_servers.py)は、否定、引用、言い換えや利用者の代筆を区別しません。品質の同等性や優劣は判断できません。Muse の会話を読んで確認した問題は [実機での測定結果](#実機での測定結果)にも記載しています。

| 構成 | 表示トークン | 総文字数 | 120〜200 字 / 60 | 一人称 / 60 | 変更後の語 / 12 | 両方 / 12 | 自然終了 / 60 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Muse Turbo | 4,669 | 7,684 | 50 | 60 | 12 | 12 | 60 |
| MLX-LM | 4,700 | 7,669 | 46 | 57 | 12 | 12 | 60 |
| llama.cpp Q4_0 · batch 8K | 4,874 | 8,128 | 53 | 54 | 12 | 12 | 60 |
| MLX-VLM · A8, step 4K | 4,649 | 7,626 | 47 | 58 | 11 | 11 | 60 |
| oMLX Assistant · block 2 | 4,661 | 7,604 | 40 | 58 | 12 | 12 | 60 |
| Basalt PV · Q3, row, direct | 4,548 | 7,515 | 38 | 55 | 12 | 12 | 60 |
| mlxcel | 4,628 | 7,566 | 43 | 58 | 12 | 11 | 60 |
| TensorFold · direct | 4,720 | 7,735 | 49 | 58 | 12 | 12 | 60 |

- 標準 IT の比較では、表示文をすべて元の MLX 版のトークナイザーで数えました。PV 版は語彙と 60 件の固定履歴の入力 ID が一致しました。GGUF は語彙と結合規則に加え、本測定 660 件の異なる 330 履歴を llama.cpp で再処理して入力 ID の一致を確かめました。生成結果は実装やバッチ幅でも変わります。
- 温度 0.8、top_p 0.95、top_k 0、thinking 無効、上限 2,048 ID、同じ seed を要求しました。乱数、フィルター順、演算精度や送信単位が異なり、同じ seed でも返答は変わります。全 4,560 返信中 4,560 件が `stop` でした。字数不足や指示違反があっても除いていません。
- **入力速度** は初回の入力トークン総数を、HTTP 要求開始から最初の空白以外の本文が届くまでの合計時間で割りました。**本文速度** は表示文を再トークン化し、最初の本文イベントまでに受け取った分を引いたトークン総数を、その後 `[DONE]` までの合計時間で割りました。サーバー起動、ウォームアップと利用者の入力待ちは含みません。
- [下書きの稼働記録](gemma4-servers.md#draft-activity)で提案数、採用数、途中休止の有無を確認できます。サーバーによって計数の定義は異なります。

### 比較を再現する

`metal/` で次の 2 行を実行すると、Python 3.12 だけで同梱 CSV の集計、構成の選び方、図、クライアントの計時を検算できます。

```sh
python -m results.gemma4_servers
python -m unittest checks.gemma4.test_compare_servers
```

実測する場合は、[使用ファイルと起動コマンド](gemma4-server-setup.md)に従い、構成・入力・seed 系列ごとに新しいサーバーを 1 つ起動します。次は標準 IT、Muse Standard の例です。別の端末で Gemma の環境を有効にし、`TARGET` に本体のディレクトリ、`PORT` に起動時と同じポートを設定します。

```sh
python -m checks.gemma4.compare_servers --engine standard --model "$TARGET" \
  --model-id gemma-4-31b-it --port "$PORT" --target IT --length 32 --offset 0 \
  > standard-IT-32-0.jsonl
```

[実行順と全構成](gemma4-server-setup.md#run-the-same-client)を参照し、同じグループの 2 系列目は順序を逆にして `--offset 12345` を使います。1 ファイルはウォームアップ 1 件と測定 30 返信です。結果を別々のファイルに保存し、予備試験や途中で中断したファイルを集計対象から外します。

1 構成だけを比べる場合は、サーバーを新しく起動し直して同条件の 2 系列目を `standard-IT-32-12345.jsonl` に保存し、次のコマンドを実行します。

```sh
python -m results.gemma4_servers --series standard-IT-32-0.jsonl standard-IT-32-12345.jsonl
```

出力の `input_rate` と `visible_rate` が初読と本文の速度、`next_ms` が継続時の本文開始の中央値、`two_s` が最初の 2 返信の平均所要秒数です。

## 実機での測定結果

以下は推論処理の内部で測った結果です。上の HTTP 比較と同じ oQ4e 32K の 120 返信について、入力トークン列と表示本文のハッシュ、生成 ID 数の一致を確認しました。

[![oQ4e 32K の日本語対話。60 返信の生成速度は Standard が 89.95、Turbo が 96.06 tok/s。初読を含む最初の 2 返信は平均 13.71 秒と 13.41 秒。](gemma4-data/profiles.svg)](gemma4-results.md#six-japanese-roles-on-oq4e)

80 コアの M5 Ultra、256 GiB で、oQ4e 本体と日本語向け下書きを使いました。初回の入力は 32K で、6 人物、各 2 系列、各 5 往復です。各設定が自分の直前の応答を履歴に入れ、指定から外れた文も集計に含めました。最初の 2 人物は他の検算にも使用しています。Turbo の教師は oQ4e です。

| 設定 | 初読 tok/s | 自由3回 tok/s | 全5回 tok/s | 初読と2返信 秒 | 継続の本文開始 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Standard | 2815 | 85.36 | 89.95 | 13.71 | 95.8 |
| Turbo | 2853 | 91.79 | 96.06 | 13.41 | 87.2 |

自由3回は初回、次の発話と余談の合算です。全5回には設定変更とその後の確認も含みます。各返信の先頭 ID を除いた総 ID 数を、それに対応する合計生成秒数で割りました。初読と2返信は会話ごとの平均、継続中の最初の本文は中央値です。テンプレート処理を含み、モデル起動と通信は含みません。

名前と測定値を隠して AI 1 者が読みました。各 60 返信とも自然終了し、120～200 字を満たしたのは Standard が 50 件、Turbo が 52 件、指定一人称を含んだのは各 58 件と 56 件でした。代筆は各 1 件です。Standard は過去の利用者の台詞を作り、Turbo は自分の提案を利用者の発言として扱いました。Turbo では決定保留を一任と受け取った例もあります。読解上の指摘があったのは各 3 件と 9 件です。人物の重複と同じ会話内の影響がある少数の試験で、一般的な優劣の判定には使えません。

各 308 位置の開発用照合では本体ごとに全語彙と抽選が一致しました。配信用の結果を MLX-LM の逐次参照と比較すると、各構成・履歴の全体平均は一次目安の範囲に収まりましたが、KL が 0.15 を超えた行が標準 IT で 5 件あり、最大は 0.542 でした。同じ乱数を適用すると、その 5 件のうち 4 件で抽選結果も変わりました。日本語向け下書きで冒頭だけを見ると、oQ4e の 9 問で平均 TV が 0.0420、標準 IT の固定履歴で平均 ΔNLL が +0.1654 でした。標準 IT の Standard で日本語の長い会話に限ると、自己生成した履歴の 296 位置で 1 位一致率は 96.96% でした。全体平均から冒頭や個別の応答の同等性は判断できません。

[標準 IT と oQ4e の入力長別グラフ](gemma4-results.md#two-japanese-roles) · [英語、実 HTTP、最大長と検算](gemma4-results.md#english) · [実測値 CSV](gemma4-data/timings.csv) · [合成会話の採点集計](gemma4-data/conversation.csv)

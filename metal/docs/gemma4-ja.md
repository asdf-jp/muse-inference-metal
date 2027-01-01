# Gemma 4 31B IT の使い方

[English](gemma4.md) · [API 仕様](gemma4-api.md) · [測定結果](gemma4-results.md) · [検算](gemma4-checks.md) · [Glimmer](ja.md)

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

リポジトリまたは[ソースアーカイブ](distribution.md#source-package)のルートから実行します。Glimmer 用の環境とは分けます。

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

## 実機での測定結果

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

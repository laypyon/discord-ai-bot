# discord-ai-bot

1つのボットで複数のキャラクターを演じ分けて、質問に答える Discord ボットです。

- キャラごとに専用のコマンドがあります(例:`/ask_hisyo` → 同い年の秘書・神崎 玲、`/ask_yoko` → 居候の妖狐・怜月)。
- チャンネルの直近の会話を踏まえて答えます(人どうしの会話や、別のキャラの発言も含む)。
- ボイスチャンネルに呼ぶと、答えたキャラの声で読み上げます。

回答は Google Gemini API(無料枠)、読み上げは VOICEVOX で作ります。

## 目次

1. [必要なもの](#必要なもの)
2. [セットアップ](#セットアップ)
3. [起動と停止](#起動と停止)
4. [使い方](#使い方)
5. [設定(settings.toml)](#設定settingstoml)
6. [キャラの追加・変更](#キャラの追加変更)
7. [ログ](#ログ)
8. [自動テスト](#自動テスト)
9. [困ったとき](#困ったとき)
10. [注意事項](#注意事項)
11. [フォルダ構成](#フォルダ構成)

## 必要なもの

| もの | 用途 | 備考 |
|---|---|---|
| macOS | 動かすパソコン | |
| Python 3.11 以上 | ボット本体 | python.org 版は、最初に証明書の設定が必要([セットアップ](#1-python-の証明書)) |
| Discord のボットトークン | Discord への接続 | [Discord 側の準備](#4-discord-側の準備) |
| Gemini の API キー | 回答を作る | [Google AI Studio](https://aistudio.google.com/apikey) で発行 |
| [VOICEVOX](https://voicevox.hiroshiba.jp/) | 読み上げ(使う場合だけ) | アプリを起動しておく |
| FFmpeg | 読み上げ(使う場合だけ) | `brew install ffmpeg` |

## セットアップ

### 1. Python の証明書

(python.org からインストールした Python だけ、初回に一度だけ必要です)

Finder で「アプリケーション」→「Python 3.x」を開き、「Install Certificates.command」をダブルクリックします。
実行しないと、SSL 証明書のエラーで Discord に接続できません。

### 2. ライブラリを入れる

```bash
cd discord-ai-bot

# 仮想環境を作って有効にする(ターミナルを開くたびに source の行を実行します)
python3 -m venv .venv
source .venv/bin/activate

# ライブラリを入れる(バージョンは requirements.txt で固定しています)
pip install -r requirements.txt
```

### 3. 秘密の値(.env)

```bash
cp .env.example .env
```

`.env` を開き、`=` の後ろに値を書きます。**このファイルは他の人に見せたり、Git に入れたりしないでください。**

| 項目 | 内容 |
|---|---|
| `DISCORD_BOT_TOKEN` | Discord ボットのトークン |
| `GEMINI_API_KEY` | Gemini の API キー |

### 4. Discord 側の準備

[Discord Developer Portal](https://discord.com/developers/applications) で、次の設定をします。

1. **ボットのトークン**:自分のアプリ → 「Bot」→「Reset Token」で発行し、`.env` の `DISCORD_BOT_TOKEN` に書きます。
2. **Message Content Intent**:同じ「Bot」ページの「Privileged Gateway Intents」で、
   「MESSAGE CONTENT INTENT」を ON にして「Save Changes」を押します。
   (チャンネルの過去のメッセージを読んで、会話の流れに沿って答えるために必要です。OFF のままだと起動時にエラーになります)
3. **サーバーへの招待**:次の URL の `アプリケーションID` を、自分のアプリの「General Information」にある
   「APPLICATION ID」に置き換えてブラウザで開き、サーバーを選んで招待します。

   ```
   https://discord.com/oauth2/authorize?client_id=アプリケーションID&scope=bot+applications.commands&permissions=3263488
   ```

   この URL で付く権限:チャンネルを見る、メッセージを送る、埋め込みリンク、ファイルを添付、
   メッセージ履歴を読む、ボイスチャンネルに接続、発言。
   チャンネルごとの権限設定でこれらを外すと、その機能が使えなくなります(特にボイスチャンネルの「発言」)。

### 5. 開発用サーバーの ID(settings.toml)

`settings.toml` の `dev_guild_id` に、ボットを招待したサーバーの ID を書きます。
コマンドがそのサーバーにだけ登録され、すぐに使えるようになります。

ID の調べ方:Discord の設定 → 詳細設定 → 開発者モードを ON → サーバー名を右クリック →「サーバー ID をコピー」

## 起動と停止

```bash
source .venv/bin/activate   # 仮想環境が有効でなければ
python -m app.main
```

1. まず設定(`settings.toml`・`.env`)とキャラ定義をチェックします。問題があれば、全部まとめて日本語で表示して止まります。
2. 問題がなければ Discord に接続し、コマンドを登録します。「ログインしました」と出れば準備完了です。

**止めるときは、ターミナルで Ctrl + C を押します。** ボットが止まっている間にコマンドを使うと、
Discord に「アプリケーションが応答しませんでした」と表示されます。

## 使い方

### コマンド

| コマンド | 内容 |
|---|---|
| `/ask_hisyo` `/ask_yoko` など | キャラに質問します(`question` に質問を書く。500 文字まで) |
| `/characters` | 話せるキャラの一覧と、読み上げ音声のクレジットを表示します |
| `/join` | 自分がいるボイスチャンネルにボットを呼びます。以後、回答をキャラの声で読み上げます |
| `/leave` | ボットをボイスチャンネルから退出させます |

`/characters` `/join` `/leave` の返事と、連続質問のときのセリフは、打った本人にだけ見えます。

### 回答について

- 回答の先頭には、誰が何を質問したかが引用の形で載ります(スラッシュコマンドの質問はチャンネルに残らないため)。
- チャンネルの直近 5 件のメッセージを踏まえて答えます。
- 回答の長さは、文字のときは 300 文字まで、読み上げるときは 120 文字までです(キャラごとに設定)。
- Gemini が混んでいる・上限に達しているときは、予備のモデルで自動でやり直します。
  それでもだめなときは、キャラのセリフでお知らせします。
- 同じ人が 10 秒以内に続けて質問すると、キャラのセリフで少し待ってもらいます(Gemini の無料枠の節約のため)。

### 読み上げ(ボイスチャンネル)

1. FFmpeg を入れておきます(初回だけ):`brew install ffmpeg`
2. VOICEVOX のアプリを起動しておきます(ボットより先でも後でもかまいません)。
3. ボイスチャンネルに入ってから `/join` を使います。ボットを起動し直したときは、もう一度 `/join` が必要です。

- 読み上げるのはキャラの回答だけです(質問の引用は読みません)。URL・コード・絵文字は読み飛ばします。
- 続けて質問しても声は重ならず、順番に読み上げます。
- 読み上げた回答には、下に VOICEVOX のクレジットが表示されます。
- VOICEVOX が起動していないときは、文字の回答だけを送り、キャラのセリフでお知らせします。
- 起動時に、FFmpeg・VOICEVOX・各キャラの話者 ID を確認し、問題があればターミナルに表示します。

## 設定(settings.toml)

秘密でない設定は、すべて `settings.toml` にあります。書き換えたら、ボットを起動し直すと反映されます。
各項目の詳しい説明は、ファイルの中のコメントに書いてあります。

| 表 | 主な項目 | 内容 |
|---|---|---|
| `[bot]` | `dev_guild_id`、`disabled_personas` | コマンドを登録するサーバー、使わないキャラ |
| `[history]` | `max_messages`、`max_chars_per_message` | 参考にする直近のメッセージ数(5)、1 件あたりの最大文字数(300) |
| `[gemini]` | `model`、`fallback_models`、`thinking_level`、`timeout_seconds` | 使うモデル、予備のモデル、考える深さ、待ち時間(モデル 1 つあたり) |
| `[voicevox]` | `url`、`timeout_seconds` | VOICEVOX の場所と待ち時間 |
| `[limits]` | `user_cooldown_seconds`、`max_question_chars` | 連続質問の間隔(10 秒)、質問の最大文字数(500) |
| `[logs]` | `keep_days` | ログを残す日数(14 日) |

## キャラの追加・変更

キャラは `personas/` の中のファイルだけで追加・変更できます(`app/` のプログラムは変えません)。

1. `personas/` の中に、キャラ ID と同じ名前のフォルダを作ります(例:`personas/my_character/`)。
   キャラ ID には小文字の英数字・`_`・`-` を使ってください。
2. `personas/_template/persona.toml` をそのフォルダにコピーし、中身を書き換えます。
   各項目の説明は、ひな形のコメントに書いてあります。`id` はフォルダ名と同じにします。
3. アイコン画像を使う場合は、同じフォルダに画像を置き、`avatar = "avatar.png"` のように書きます。
4. 読み上げの声は、VOICEVOX を起動して http://localhost:50021/speakers を開くと、話者 ID を調べられます。
   クレジット(`credit_name`)は、各キャラの利用規約で指定された書き方にしてください。
5. 次のどちらかで、書いた内容に間違いがないか確かめます。
   - `pytest` … 自動テストで、全キャラの定義をチェックします
   - `python -m app.main` … 起動して、全キャラの定義をチェックします

   間違いがあれば、全部まとめて日本語で表示されます。

一時的に使わないキャラは、`settings.toml` の `disabled_personas` にキャラ ID を書きます(例:`["yoko"]`)。
名前が `_` で始まるフォルダ(`_template` など)は読み込まれません。
表示名(`display_name`)は、会話の履歴でどのキャラの発言かを見分けるのに使うので、後からはなるべく変えないでください。

現在のキャラ:

| キャラ ID | 表示名 | コマンド | 声 |
|---|---|---|---|
| `hisyo` | 神崎 玲(同い年の秘書) | `/ask_hisyo` | もち子さん(ノーマル) |
| `yoko` | 怜月(居候の妖狐) | `/ask_yoko` | 櫻歌ミコ(ノーマル) |

## ログ

動作の記録は、画面と `logs/bot.log` の両方に出ます。

- 日付が変わると新しいファイルに切り替わり、古いものは `bot.log.2026-12-20` のような名前で残ります。
- `settings.toml` の `keep_days`(14 日)より古いものは、自動で消えます。
- トークン・API キー・質問や回答の本文は、ログに出しません。

うまく動かないときは、`WARNING` や `ERROR` の行を見ると原因の手がかりになります。

## 自動テスト

```bash
pytest
```

すべて `passed` になれば成功です。Discord・Gemini・VOICEVOX には接続しないので、いつでも実行できます。
`1 warning`(discord.py 内部の `audioop` の警告)が出ますが、Python 3.12 では影響ありません。

## 困ったとき

| 症状 | 原因と対処 |
|---|---|
| Discord に「アプリケーションが応答しませんでした」 | ボットが止まっています。ターミナルで `python -m app.main` を実行してください |
| 起動時に「SSL 証明書の確認に失敗」 | python.org 版の Python で証明書が入っていません。[セットアップの 1](#1-python-の証明書) を実行してください |
| 起動時に「Message Content Intent が有効になっていません」 | [Discord 側の準備の 2](#4-discord-側の準備) を行ってください |
| 起動時に「ログインできませんでした」 | `.env` の `DISCORD_BOT_TOKEN` が間違っています。トークンを発行し直したときは、新しいものに書き換えてください |
| コマンドが Discord に出てこない | `settings.toml` の `dev_guild_id` を確認してください。0 にすると全サーバー向けになり、反映まで時間がかかります |
| 回答がキャラのエラーのセリフになる | ターミナルの `WARNING` を見てください。「利用制限(コード 429)」なら Gemini の無料枠の上限です(1 日の上限は翌日に戻ります)。「返事が来ませんでした」なら Gemini が混雑しています |
| 会話の流れを踏まえてくれない | ターミナルに「履歴を読む権限がない」と出ていれば、チャンネルの権限で「メッセージ履歴を読む」をボットに許可してください |
| `/join` で「権限がありません」 | ボイスチャンネルの設定 →「権限」で、ボットに「接続」と「発言」を許可してください |
| 読み上げられない(ボットのアイコンが光らない) | `pip show davey` で版を確認してください。0.2 系だと声が流れません(`requirements.txt` で 0.1.7 に固定しています。`pip install -r requirements.txt` で入れ直してください) |
| 読み上げの代わりに「読み上げ」欄にセリフが出る | VOICEVOX のアプリが起動しているか確認してください |
| 起動し直したら読み上げなくなった | 起動し直すとボイスチャンネルから抜けます。もう一度 `/join` を使ってください |

## 注意事項

- **Gemini の無料枠のデータ利用**:無料枠では、送った内容が Google のサービス改善に使われたり、人が読んだりする場合があります。
  このボットは**チャンネルの直近のメッセージ**(ボットに話しかけていない人の発言も含む)を Gemini に送ります。
  サーバーの利用者に知らせ、個人情報を書き込まないよう呼びかけてください。
- **Gemini の無料枠の回数**:モデルごとに 1 分・1 日あたりの回数の上限があります(例:2026-12-20 時点で `gemini-3.8-flash` は 1 日 20 回)。
  残りの回数は [AI Studio の Rate limit のページ](https://aistudio.google.com/rate-limit) で確認できます。
- **読み上げ音声の利用規約**:VOICEVOX と各キャラの利用規約に従い、クレジットを表記してください(`/characters` と読み上げた回答に自動で表示されます)。
  - もち子さん:「音声作品・音声素材・ゲーム作品等」を除いて利用でき、企業が関わる場合は事前確認が必要です。[利用規約](https://vtubermochio.wixsite.com/mochizora/利用規約)
  - 櫻歌ミコ:[利用規約](https://voicevox35miko.studio.site/rule)
- **ライブラリのバージョン**:`requirements.txt` で固定しています。`davey`(音声の暗号化)は、discord.py 2.7.1 との組み合わせの不具合のため 0.1.7 に固定しています。
  discord.py を新しくするときは、リリースノートで音声まわりの変更を確認してください。

## フォルダ構成

```
discord-ai-bot/
├── README.md            … この説明書
├── CLAUDE.md            … 開発方針(開発を手伝う Claude 向け)
├── docs/decisions.md    … これまでに決めたことと、その理由
├── requirements.txt     … ライブラリの一覧(バージョン固定)
├── settings.toml        … 秘密でない設定
├── .env                 … トークンと API キー(Git に入れない)
├── .env.example         … .env の見本
├── personas/            … キャラ定義(_template はひな形)
├── app/                 … ボットのプログラム
│   ├── main.py          … 起動の入口
│   ├── config.py        … 設定の読み込み
│   ├── persona.py       … キャラ定義の読み込みとチェック
│   ├── bot.py           … Discord のコマンド
│   ├── history.py       … チャンネルの履歴の読み取り
│   ├── gemini_client.py … Gemini とのやり取り
│   ├── tts.py           … VOICEVOX による音声合成
│   └── voice_queue.py   … 読み上げの順番待ち
├── tests/               … 自動テスト
└── logs/                … ログ(Git に入れない)
```

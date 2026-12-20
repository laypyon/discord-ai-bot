"""
ボットの起動の入口。プロジェクト直下で次のように実行します。

    python -m app.main

1. 設定(settings.toml、.env)とキャラ定義を読み込んでチェックする
2. 問題がなければ Discord にログインし、コマンドを登録する
止めるときは、ターミナルで Ctrl + C を押します。
"""

from __future__ import annotations

import dataclasses
import logging
import logging.handlers
import sys

import aiohttp  # discord.py と一緒に入る通信ライブラリ(接続エラーの種類を見分けるのに使う)
import discord

from app import config
from app.bot import CharacterBot
from app.gemini_client import GeminiClient
from app.persona import LoadResult, PersonaError, load_personas


def check_all() -> tuple[config.Settings, config.Secrets, LoadResult] | None:
    """
    設定とキャラ定義を読み込んでチェックし、結果を画面に出す。
    問題がなければ (設定, 秘密の値, キャラ) を、問題があれば None を返す。
    """
    config_problems: list[str] = []
    personas: LoadResult | None = None
    persona_error: PersonaError | None = None

    # 1. settings.toml
    settings = None
    try:
        settings = config.load_settings()
    except config.ConfigError as e:
        config_problems += e.problems

    # 2. .env(トークンと API キー)
    secrets = None
    try:
        secrets = config.load_secrets()
    except config.ConfigError as e:
        config_problems += e.problems

    # 開発用サーバーの ID は .env から読むので、ここで設定に入れる
    if settings is not None and secrets is not None:
        settings = dataclasses.replace(
            settings, bot=dataclasses.replace(settings.bot, dev_guild_id=secrets.dev_guild_id)
        )

    # 3. キャラ定義。無効にするキャラの一覧が settings.toml にあるので、
    #    settings.toml を読めたときだけチェックする
    if settings is not None:
        try:
            personas = load_personas(config.PERSONAS_DIR, settings.bot.disabled_personas)
        except PersonaError as e:
            persona_error = e

    # --- 結果の表示 ---
    if settings is not None:
        print(f"設定を読み込みました(モデル:{settings.gemini.model})")

    if personas is not None:
        for warning in personas.warnings:
            print(f"[キャラ定義の警告] {warning}")
        print(f"キャラを {len(personas.personas)} 人読み込みました。")
        for p in personas.personas:
            print(f"  - {p.display_name}(/{p.command_name})")

    if persona_error is not None:
        print(persona_error.report())
    if config_problems:
        print(config.ConfigError(config_problems).report())

    if settings is None or secrets is None or personas is None:
        return None
    return settings, secrets, personas


LOG_FILE_NAME = "bot.log"

# 毎回出るだけで役に立たない、または細かすぎるログを出すライブラリ(WARNING 以上だけ出す)
#   google_genai.models … 問い合わせのたびに「AFC is enabled…」と出る
#   httpx               … 通信のたびに URL などが出る(念のため、細かい通信の記録は残さない)
QUIET_LOGGERS = ("google_genai.models", "httpx")


def setup_logging(keep_days: int) -> None:
    """
    ログ(動作の記録)を、画面と logs/bot.log の両方に出す。
    - 画面:discord.py の仕組みを使う(時刻・重要度・どこからのログかが色付きで表示される)
    - ファイル:日付が変わると新しいファイルに切り替え、keep_days 日より古いものは自動で消す
    トークンや API キーは、もともとどのログにも出さない作りにしている。
    """
    discord.utils.setup_logging(level=logging.INFO)

    config.LOGS_DIR.mkdir(exist_ok=True)
    file_handler = logging.handlers.TimedRotatingFileHandler(
        config.LOGS_DIR / LOG_FILE_NAME, when="midnight", backupCount=keep_days, encoding="utf-8"
    )
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)-8s %(name)s: %(message)s"))
    logging.getLogger().addHandler(file_handler)

    for name in QUIET_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)
    logging.getLogger(__name__).info("ログを %s にも記録します(%d 日分を残します)", config.LOGS_DIR / LOG_FILE_NAME, keep_days)


def main() -> int:
    """正常に終われば 0、問題があれば 1 を返す(終了コードとして使う)。"""
    checked = check_all()
    if checked is None:
        return 1
    settings, secrets, personas = checked

    setup_logging(settings.logs.keep_days)

    gemini = GeminiClient(secrets.gemini_api_key, settings.gemini)
    bot = CharacterBot(settings, personas.personas, gemini)
    print("Discord に接続します…(止めるときは Ctrl + C)")
    try:
        # log_handler=None … 上の setup_logging で設定済みなので、ここでは設定し直さない
        bot.run(secrets.discord_bot_token, log_handler=None)
    except discord.LoginFailure:
        print(
            "[起動エラー] Discord にログインできませんでした。.env の DISCORD_BOT_TOKEN が正しいか確認してください。\n"
            "  Developer Portal でトークンを発行し直した場合は、古いトークンは使えなくなります。新しいものに書き換えてください。"
        )
        return 1
    except discord.PrivilegedIntentsRequired:
        print(
            "[起動エラー] Message Content Intent が有効になっていません。\n"
            "  Developer Portal → 自分のアプリ → Bot → Privileged Gateway Intents の\n"
            "  「MESSAGE CONTENT INTENT」を ON にして、Save Changes を押してください。"
        )
        return 1
    except aiohttp.ClientConnectorCertificateError:
        # python.org の Python を入れた直後の Mac で起こりやすい(証明書の一覧がまだ入っていない)
        print(
            "[起動エラー] SSL 証明書の確認に失敗したため、Discord に接続できませんでした。\n"
            "  python.org からインストールした Python の場合は、Finder で「アプリケーション」→「Python 3.x」を開き、\n"
            "  「Install Certificates.command」をダブルクリックして実行してから、起動し直してください。"
        )
        return 1
    except aiohttp.ClientConnectorError:
        print("[起動エラー] Discord に接続できませんでした。インターネットにつながっているか確認してください。")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""
設定の読み込み。

- .env           … 秘密の値(Discord のトークン、Gemini の API キー)と、
                   公開したくない値(開発用サーバーの ID)
- settings.toml  … 秘密でない設定(履歴の件数、モデル名など)

読み込むときに中身をチェックし、問題があれば 1 件目で止めずに全部まとめて
ConfigError で知らせます(まとめて直せるようにするため)。
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from google.genai import types as genai_types

# プロジェクトのフォルダ(このファイルの 1 つ上の階層)。
# どこから起動しても同じファイルを読めるように、ここを基準にする。
PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_PATH = PROJECT_ROOT / ".env"
SETTINGS_PATH = PROJECT_ROOT / "settings.toml"
PERSONAS_DIR = PROJECT_ROOT / "personas"
LOGS_DIR = PROJECT_ROOT / "logs"

# .env に必ず書いてほしい項目
REQUIRED_SECRETS = ("DISCORD_BOT_TOKEN", "GEMINI_API_KEY")
# .env に書いてもよい項目(省略・空なら 0 = 全サーバー向けに登録)。
# サーバー ID は秘密ではないが、GitHub で公開するリポジトリに載せないよう .env に置く
DEV_GUILD_ID_KEY = "DEV_GUILD_ID"


class ConfigError(Exception):
    """設定に問題があるときのエラー。見つかった問題をすべて problems に持つ。"""

    def __init__(self, problems: list[str]) -> None:
        super().__init__(f"設定に {len(problems)} 件の問題があります")
        self.problems = problems

    def report(self) -> str:
        """画面に出すための、問題の一覧の文章を作る。"""
        lines = [f"[設定エラー] {len(self.problems)} 件の問題があります。修正してから起動し直してください。"]
        lines += [f"  - {problem}" for problem in self.problems]
        return "\n".join(lines)


# ------------------------------------------------------------
# .env(秘密の値)
# ------------------------------------------------------------


@dataclass(frozen=True)
class Secrets:
    # repr=False にすると、print やログにこのオブジェクトを出しても値が表示されない(うっかり漏れるのを防ぐ)
    discord_bot_token: str = field(repr=False)
    gemini_api_key: str = field(repr=False)
    # 開発用サーバーの ID(0 なら全サーバー向け)。公開したくない値なので、これも表示しない
    dev_guild_id: int = field(default=0, repr=False)


def _read_env_file(path: Path) -> dict[str, str]:
    """
    .env を「項目名=値」の辞書にする。
    小さなファイルなので、追加のライブラリを使わずに自分で読む。
    - 空行と # で始まる行は飛ばす
    - 値を "..." や '...' で囲んでいても、囲みを外して読む
    """
    values: dict[str, str] = {}
    # utf-8-sig … Windows のメモ帳などで保存したときに先頭に付く目印(BOM)を無視するため
    for raw_line in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        key, sep, value = line.partition("=")
        if not sep:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        values[key.strip()] = value
    return values


def load_secrets(env_path: Path = ENV_PATH) -> Secrets:
    """
    .env からトークンと API キーを読む。
    足りないものがあれば ConfigError を出す(値そのものはエラー文に入れない)。
    """
    if not env_path.exists():
        raise ConfigError(
            ["`.env` ファイルがありません。プロジェクト直下で `cp .env.example .env` を実行して作り、値を書いてください"]
        )

    values = _read_env_file(env_path)
    problems = [f"`.env` の {key} が設定されていません" for key in REQUIRED_SECRETS if not values.get(key, "").strip()]

    # 開発用サーバーの ID(任意)。数字だけを受け付ける
    dev_guild_id = 0
    raw_guild_id = values.get(DEV_GUILD_ID_KEY, "").strip()
    if raw_guild_id:
        if raw_guild_id.isascii() and raw_guild_id.isdigit():
            dev_guild_id = int(raw_guild_id)
        else:
            # 値そのものはエラー文に入れない(公開したくない値のため)
            problems.append(f"`.env` の {DEV_GUILD_ID_KEY} は数字だけで書いてください(全サーバー向けにするなら空にします)")

    if problems:
        raise ConfigError(problems)

    return Secrets(
        discord_bot_token=values["DISCORD_BOT_TOKEN"].strip(),
        gemini_api_key=values["GEMINI_API_KEY"].strip(),
        dev_guild_id=dev_guild_id,
    )


# ------------------------------------------------------------
# settings.toml(秘密でない設定)
# 各項目の意味は settings.toml 本体のコメントを見てください。
# ------------------------------------------------------------


@dataclass(frozen=True)
class BotSettings:
    disabled_personas: tuple[str, ...]
    # 開発用サーバーの ID。settings.toml ではなく .env の DEV_GUILD_ID から入れる(main.py で差し替える)
    dev_guild_id: int = 0


@dataclass(frozen=True)
class HistorySettings:
    max_messages: int
    max_chars_per_message: int


@dataclass(frozen=True)
class GeminiSettings:
    model: str
    thinking_level: str
    timeout_seconds: float
    # 予備のモデル(model が利用制限・混雑で使えないとき、この順にやり直す)
    fallback_models: tuple[str, ...] = ()
    # 調子の悪かったモデルを、問い合わせずに飛ばす秒数(0 なら飛ばさない)
    busy_skip_seconds: float = 0  # 混雑(503)・返事が来なかったとき
    rate_limited_skip_seconds: float = 0  # 利用制限(429)で、Google が待ち時間を示さなかったとき

    @property
    def models_in_order(self) -> tuple[str, ...]:
        """問い合わせる順番のモデル一覧(本命 → 予備)。同じモデルは 2 回使わない。"""
        return tuple(dict.fromkeys((self.model, *self.fallback_models)))


@dataclass(frozen=True)
class VoicevoxSettings:
    url: str
    timeout_seconds: float


@dataclass(frozen=True)
class LimitsSettings:
    user_cooldown_seconds: float
    max_question_chars: int


# 質問文の最大文字数として設定できる上限(Discord の決まりで、コマンドの文字列の引数は 6000 文字まで)
DISCORD_OPTION_MAX_CHARS = 6000

# thinking_level に書ける値。公式 SDK(google-genai)が知っている値から作るので、SDK の更新に自動で追従する
THINKING_LEVELS = tuple(
    level.value.lower() for level in genai_types.ThinkingLevel if level.value != "THINKING_LEVEL_UNSPECIFIED"
)


@dataclass(frozen=True)
class LogsSettings:
    keep_days: int
    # 読み上げた文と、VOICEVOX が読んだ読み方(カタカナ)をログに出すか。
    # 読み間違いを見つけるためのもの。回答の本文がログに残るので、ふだんはオフ
    log_readings: bool


@dataclass(frozen=True)
class TalkSettings:
    """/talk(キャラ同士の会話)の設定。"""

    default_turns: int  # 回数を指定しなかったときの発言の数
    max_turns: int  # 指定できる発言の数の上限(Gemini への問い合わせが発言の数だけ増えるため)
    max_chars_per_turn: int  # 1 発言の最大文字数


# /talk の発言の数として設定できる上限(大きすぎると、1 回で無料枠を使い切るため)
TALK_TURNS_LIMIT = 20


@dataclass(frozen=True)
class Settings:
    bot: BotSettings
    history: HistorySettings
    gemini: GeminiSettings
    voicevox: VoicevoxSettings
    limits: LimitsSettings
    logs: LogsSettings
    talk: TalkSettings


def _type_name(value: Any) -> str:
    """エラー文用に、値の種類を日本語で表す。"""
    if isinstance(value, bool):
        return "true/false"
    if isinstance(value, int):
        return "整数"
    if isinstance(value, float):
        return "小数"
    if isinstance(value, str):
        return "文字列"
    if isinstance(value, list):
        return "配列"
    if isinstance(value, dict):
        return "表"
    return type(value).__name__


class _SettingsReader:
    """
    settings.toml の値を 1 つずつ取り出してチェックする係。
    問題を見つけても止まらず、problems にためていく。
    問題があった項目は None を返す。
    """

    def __init__(self, data: dict[str, Any]) -> None:
        self.data = data
        self.problems: list[str] = []

    def _add(self, message: str) -> None:
        self.problems.append(f"settings.toml: {message}")

    def section(self, name: str) -> dict[str, Any] | None:
        value = self.data.get(name)
        if value is None:
            self._add(f"[{name}] の表がありません")
            return None
        if not isinstance(value, dict):
            self._add(f"[{name}] は表として書いてください")
            return None
        return value

    def _get(self, table: dict[str, Any], section: str, key: str) -> Any:
        if key not in table:
            self._add(f'[{section}] の "{key}" がありません')
        return table.get(key)

    def integer(
        self, table: dict[str, Any], section: str, key: str, minimum: int, maximum: int | None = None
    ) -> int | None:
        value = self._get(table, section, key)
        if value is None:
            return None
        # True/False も Python では整数扱いになるので、先に除く
        if isinstance(value, bool) or not isinstance(value, int):
            self._add(f'[{section}] の "{key}" は整数で書いてください(今は {_type_name(value)})')
            return None
        if value < minimum:
            self._add(f'[{section}] の "{key}" は {minimum} 以上にしてください(今は {value})')
            return None
        if maximum is not None and value > maximum:
            self._add(f'[{section}] の "{key}" は {maximum} 以下にしてください(今は {value})')
            return None
        return value

    def number(
        self, table: dict[str, Any], section: str, key: str, *, minimum: float, allow_equal: bool
    ) -> float | None:
        """整数・小数どちらでもよい数値。allow_equal=False なら minimum ちょうどは不可。"""
        value = self._get(table, section, key)
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            self._add(f'[{section}] の "{key}" は数値で書いてください(今は {_type_name(value)})')
            return None
        if value < minimum or (not allow_equal and value == minimum):
            condition = "以上" if allow_equal else "より大きく"
            self._add(f'[{section}] の "{key}" は {minimum:g} {condition}してください(今は {value})')
            return None
        return float(value)

    def text(self, table: dict[str, Any], section: str, key: str) -> str | None:
        value = self._get(table, section, key)
        if value is None:
            return None
        if not isinstance(value, str):
            self._add(f'[{section}] の "{key}" は文字列で書いてください(今は {_type_name(value)})')
            return None
        if not value.strip():
            self._add(f'[{section}] の "{key}" が空です')
            return None
        return value.strip()

    def boolean(self, table: dict[str, Any], section: str, key: str) -> bool | None:
        value = self._get(table, section, key)
        if value is None:
            return None
        if not isinstance(value, bool):
            self._add(f'[{section}] の "{key}" は true か false で書いてください(今は {_type_name(value)})')
            return None
        return value

    def text_list(self, table: dict[str, Any], section: str, key: str) -> tuple[str, ...] | None:
        value = self._get(table, section, key)
        if value is None:
            return None
        if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
            self._add(f'[{section}] の "{key}" は文字列の配列で書いてください(例:["値1", "値2"])')
            return None
        return tuple(item.strip() for item in value)


def load_settings(settings_path: Path = SETTINGS_PATH) -> Settings:
    """settings.toml を読み、チェックして Settings を返す。問題があれば ConfigError を出す。"""
    if not settings_path.exists():
        raise ConfigError([f"{settings_path.name} がありません"])
    try:
        with settings_path.open("rb") as f:
            data = tomllib.load(f)
    except tomllib.TOMLDecodeError as e:
        raise ConfigError([f"{settings_path.name} の書き方に誤りがあります({e})"]) from e

    r = _SettingsReader(data)

    # 表が 1 つ欠けていても、残りの表のチェックは続ける(問題をまとめて表示するため)
    bot = r.section("bot")
    history = r.section("history")
    gemini = r.section("gemini")
    voicevox = r.section("voicevox")
    limits = r.section("limits")
    logs = r.section("logs")
    talk = r.section("talk")

    values: dict[str, Any] = {}
    if bot is not None:
        if "dev_guild_id" in bot:
            # 以前は settings.toml に書いていた。公開リポジトリに ID が載らないよう .env に移した
            r.problems.append(
                'settings.toml: [bot] の "dev_guild_id" は `.env` の DEV_GUILD_ID に移しました。'
                "settings.toml からその行を消し、値を `.env` に書いてください"
            )
        values["disabled_personas"] = r.text_list(bot, "bot", "disabled_personas")
    if history is not None:
        # 0 なら「履歴を使わない」という意味になる
        values["max_messages"] = r.integer(history, "history", "max_messages", minimum=0)
        values["max_chars_per_message"] = r.integer(history, "history", "max_chars_per_message", minimum=1)
    if gemini is not None:
        values["model"] = r.text(gemini, "gemini", "model")
        fallback_models = r.text_list(gemini, "gemini", "fallback_models")
        if fallback_models is not None and any(not name for name in fallback_models):
            r.problems.append('settings.toml: [gemini] の "fallback_models" に空のモデル名があります')
            fallback_models = None
        values["fallback_models"] = fallback_models
        thinking_level = r.text(gemini, "gemini", "thinking_level")
        if thinking_level is not None:
            thinking_level = thinking_level.lower()
            if thinking_level not in THINKING_LEVELS:
                r.problems.append(
                    f'settings.toml: [gemini] の "thinking_level" "{thinking_level}" は使えません'
                    f"(使える値:{' / '.join(THINKING_LEVELS)}。モデルによって使えない値もあります)"
                )
                thinking_level = None
        values["thinking_level"] = thinking_level
        values["gemini_timeout"] = r.number(gemini, "gemini", "timeout_seconds", minimum=0, allow_equal=False)
        values["busy_skip"] = r.number(gemini, "gemini", "busy_skip_seconds", minimum=0, allow_equal=True)
        values["rate_limited_skip"] = r.number(gemini, "gemini", "rate_limited_skip_seconds", minimum=0, allow_equal=True)
    if voicevox is not None:
        values["voicevox_url"] = r.text(voicevox, "voicevox", "url")
        values["voicevox_timeout"] = r.number(voicevox, "voicevox", "timeout_seconds", minimum=0, allow_equal=False)
    if limits is not None:
        # 0 なら「クールダウンなし」
        values["cooldown"] = r.number(limits, "limits", "user_cooldown_seconds", minimum=0, allow_equal=True)
        values["max_question_chars"] = r.integer(
            limits, "limits", "max_question_chars", minimum=1, maximum=DISCORD_OPTION_MAX_CHARS
        )

    if logs is not None:
        values["keep_days"] = r.integer(logs, "logs", "keep_days", minimum=1)
        values["log_readings"] = r.boolean(logs, "logs", "log_readings")
    if talk is not None:
        # 会話なので 2 発言以上(1 発言だと、ただの回答と同じになるため)
        values["max_turns"] = r.integer(talk, "talk", "max_turns", minimum=2, maximum=TALK_TURNS_LIMIT)
        values["default_turns"] = r.integer(talk, "talk", "default_turns", minimum=2, maximum=TALK_TURNS_LIMIT)
        values["max_chars_per_turn"] = r.integer(talk, "talk", "max_chars_per_turn", minimum=1)
        if (
            values["max_turns"] is not None
            and values["default_turns"] is not None
            and values["default_turns"] > values["max_turns"]
        ):
            r.problems.append(
                f'settings.toml: [talk] の "default_turns"({values["default_turns"]})は '
                f'"max_turns"({values["max_turns"]})以下にしてください'
            )

    if r.problems:
        raise ConfigError(r.problems)

    return Settings(
        bot=BotSettings(disabled_personas=values["disabled_personas"]),
        history=HistorySettings(
            max_messages=values["max_messages"],
            max_chars_per_message=values["max_chars_per_message"],
        ),
        gemini=GeminiSettings(
            model=values["model"],
            thinking_level=values["thinking_level"],
            timeout_seconds=values["gemini_timeout"],
            fallback_models=values["fallback_models"],
            busy_skip_seconds=values["busy_skip"],
            rate_limited_skip_seconds=values["rate_limited_skip"],
        ),
        voicevox=VoicevoxSettings(
            url=values["voicevox_url"],
            timeout_seconds=values["voicevox_timeout"],
        ),
        limits=LimitsSettings(
            user_cooldown_seconds=values["cooldown"],
            max_question_chars=values["max_question_chars"],
        ),
        logs=LogsSettings(keep_days=values["keep_days"], log_readings=values["log_readings"]),
        talk=TalkSettings(
            default_turns=values["default_turns"],
            max_turns=values["max_turns"],
            max_chars_per_turn=values["max_chars_per_turn"],
        ),
    )

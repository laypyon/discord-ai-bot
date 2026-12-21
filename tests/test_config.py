"""
設定の読み込み(app/config.py)のテスト。

.env のテストでは、一時フォルダに「dummy」などの仮の値を書いたファイルを作って確かめる。
本物の .env は読まない。
"""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest

from app import config
from app.config import ConfigError, load_secrets, load_settings

# ------------------------------------------------------------
# .env
# ------------------------------------------------------------


def test_envから値を読める(tmp_path: Path):
    env = tmp_path / ".env"
    env.write_text(
        "# コメント行\n"
        "DISCORD_BOT_TOKEN=dummy-token\n"
        '\nGEMINI_API_KEY = "dummy-key"\n',
        encoding="utf-8",
    )

    secrets = load_secrets(env)

    assert secrets.discord_bot_token == "dummy-token"
    assert secrets.gemini_api_key == "dummy-key"


def test_値はprintしても表示されない(tmp_path: Path):
    env = tmp_path / ".env"
    env.write_text("DISCORD_BOT_TOKEN=dummy-token\nGEMINI_API_KEY=dummy-key\n", encoding="utf-8")

    text = repr(load_secrets(env))

    assert "dummy-token" not in text
    assert "dummy-key" not in text


def test_envファイルがないとエラー(tmp_path: Path):
    with pytest.raises(ConfigError) as excinfo:
        load_secrets(tmp_path / ".env")

    assert len(excinfo.value.problems) == 1
    assert "`.env` ファイルがありません" in excinfo.value.problems[0]


def test_envの値が空ならすべての項目をエラーにする(tmp_path: Path):
    env = tmp_path / ".env"
    env.write_text("DISCORD_BOT_TOKEN=\nGEMINI_API_KEY=   \n", encoding="utf-8")

    with pytest.raises(ConfigError) as excinfo:
        load_secrets(env)

    assert excinfo.value.problems == [
        "`.env` の DISCORD_BOT_TOKEN が設定されていません",
        "`.env` の GEMINI_API_KEY が設定されていません",
    ]


def _write_env(tmp_path: Path, extra: str = "") -> Path:
    env = tmp_path / ".env"
    env.write_text(f"DISCORD_BOT_TOKEN=dummy-token\nGEMINI_API_KEY=dummy-key\n{extra}", encoding="utf-8")
    return env


def test_開発用サーバーのIDを省略すると0(tmp_path: Path):
    assert load_secrets(_write_env(tmp_path)).dev_guild_id == 0
    assert load_secrets(_write_env(tmp_path, "DEV_GUILD_ID=\n")).dev_guild_id == 0


def test_開発用サーバーのIDを読める(tmp_path: Path):
    secrets = load_secrets(_write_env(tmp_path, 'DEV_GUILD_ID="1234567890"\n'))

    assert secrets.dev_guild_id == 1234567890
    assert "1234567890" not in repr(secrets)  # 公開したくない値なので表示しない


def test_開発用サーバーのIDが数字でなければエラー(tmp_path: Path):
    with pytest.raises(ConfigError) as excinfo:
        load_secrets(_write_env(tmp_path, "DEV_GUILD_ID=abc123\n"))

    assert excinfo.value.problems == [
        "`.env` の DEV_GUILD_ID は数字だけで書いてください(全サーバー向けにするなら空にします)"
    ]
    assert "abc123" not in excinfo.value.problems[0]


# ------------------------------------------------------------
# settings.toml
# ------------------------------------------------------------


def test_本物のsettings_tomlが読み込める():
    settings = load_settings(config.SETTINGS_PATH)

    assert settings.gemini.model  # モデル名が空でない


def _write_settings(tmp_path: Path, old: str, new: str) -> Path:
    """本物の settings.toml をコピーし、一部を書き換えたものを作る。"""
    path = tmp_path / "settings.toml"
    shutil.copy(config.SETTINGS_PATH, path)
    text = path.read_text(encoding="utf-8")
    assert old in text, f"settings.toml に {old!r} が見つかりません(テストの前提が変わった)"
    path.write_text(text.replace(old, new), encoding="utf-8")
    return path


def test_settingsの問題はまとめて出る(tmp_path: Path):
    path = _write_settings(tmp_path, "max_messages = 5", 'max_messages = "5"')
    text = path.read_text(encoding="utf-8").replace('model = "', 'model_typo = "')
    path.write_text(text, encoding="utf-8")

    with pytest.raises(ConfigError) as excinfo:
        load_settings(path)

    assert excinfo.value.problems == [
        'settings.toml: [history] の "max_messages" は整数で書いてください(今は 文字列)',
        'settings.toml: [gemini] の "model" がありません',
    ]


def test_settingsのタイムアウトが0ならエラー(tmp_path: Path):
    path = _write_settings(tmp_path, "timeout_seconds = 15\n# 調子の悪かった", "timeout_seconds = 0\n# 調子の悪かった")

    with pytest.raises(ConfigError) as excinfo:
        load_settings(path)

    assert excinfo.value.problems == ['settings.toml: [gemini] の "timeout_seconds" は 0 より大きくしてください(今は 0)']


def test_質問文の最大文字数はDiscordの上限6000まで(tmp_path: Path):
    path = _write_settings(tmp_path, "max_question_chars = 500", "max_question_chars = 6001")

    with pytest.raises(ConfigError) as excinfo:
        load_settings(path)

    assert excinfo.value.problems == ['settings.toml: [limits] の "max_question_chars" は 6000 以下にしてください(今は 6001)']


def test_settingsの書き方の誤りはエラー(tmp_path: Path):
    path = tmp_path / "settings.toml"
    path.write_text("[bot\n", encoding="utf-8")

    with pytest.raises(ConfigError) as excinfo:
        load_settings(path)

    assert "settings.toml の書き方に誤りがあります" in excinfo.value.problems[0]


def test_thinking_levelの打ち間違いはエラー(tmp_path: Path):
    path = _write_settings(tmp_path, 'thinking_level = "low"', 'thinking_level = "lo"')

    with pytest.raises(ConfigError) as excinfo:
        load_settings(path)

    assert len(excinfo.value.problems) == 1
    assert '"thinking_level" "lo" は使えません' in excinfo.value.problems[0]


def test_予備のモデルを読める():
    settings = load_settings(config.SETTINGS_PATH)

    assert settings.gemini.models_in_order[0] == settings.gemini.model


def test_予備のモデルは空のリストでもよい(tmp_path: Path):
    path = _write_settings(tmp_path, 'fallback_models = ["gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite"]', "fallback_models = []")

    settings = load_settings(path)

    assert settings.gemini.models_in_order == (settings.gemini.model,)


def test_予備のモデルの書き方の誤りはエラー(tmp_path: Path):
    path = _write_settings(tmp_path, 'fallback_models = ["gemini-3.8-flash", "gemini-3.6-flash", "gemini-3.5-flash-lite"]', 'fallback_models = "gemini-3.6-flash"')

    with pytest.raises(ConfigError) as excinfo:
        load_settings(path)

    assert '"fallback_models" は文字列の配列で書いてください' in excinfo.value.problems[0]


def test_ログを残す日数は1日以上(tmp_path: Path):
    path = _write_settings(tmp_path, "keep_days = 14", "keep_days = 0")

    with pytest.raises(ConfigError) as excinfo:
        load_settings(path)

    assert excinfo.value.problems == ['settings.toml: [logs] の "keep_days" は 1 以上にしてください(今は 0)']


# ------------------------------------------------------------
# [talk](/talk の設定)
# ------------------------------------------------------------


def test_talkの設定を読み込める():
    talk = load_settings().talk

    assert talk.default_turns <= talk.max_turns
    assert talk.default_turns >= 2


def test_talkの初期値が上限を超えたらエラー(tmp_path):
    path = _write_settings(tmp_path, "default_turns = 4", "default_turns = 10")

    with pytest.raises(ConfigError) as excinfo:
        load_settings(path)

    assert excinfo.value.problems == [
        'settings.toml: [talk] の "default_turns"(10)は "max_turns"(6)以下にしてください'
    ]


def test_talkの発言の数は2以上(tmp_path):
    path = _write_settings(tmp_path, "max_turns = 6", "max_turns = 1")

    with pytest.raises(ConfigError) as excinfo:
        load_settings(path)

    assert 'settings.toml: [talk] の "max_turns" は 2 以上にしてください(今は 1)' in excinfo.value.problems


def test_settingsにdev_guild_idが残っていたらenvへの移動を案内する(tmp_path: Path):
    path = _write_settings(tmp_path, "[bot]\n", "[bot]\ndev_guild_id = 1234\n")

    with pytest.raises(ConfigError) as excinfo:
        load_settings(path)

    assert len(excinfo.value.problems) == 1
    assert "DEV_GUILD_ID に移しました" in excinfo.value.problems[0]


def test_本物のsettings_tomlにサーバーIDを書かない():
    # 公開リポジトリにサーバー ID が載らないようにするため(.env の DEV_GUILD_ID に書く)
    assert load_settings(config.SETTINGS_PATH).bot.dev_guild_id == 0


def test_読み方をログに出す設定はtrueかfalse(tmp_path: Path):
    path = _write_settings(tmp_path, "log_readings = false", 'log_readings = "yes"')

    with pytest.raises(ConfigError) as excinfo:
        load_settings(path)

    assert excinfo.value.problems == [
        'settings.toml: [logs] の "log_readings" は true か false で書いてください(今は 文字列)'
    ]


def test_読み方をログに出す設定は初期値でオフ():
    # 回答の本文がログに残らないよう、配布する settings.toml ではオフにしておく
    assert load_settings().logs.log_readings is False

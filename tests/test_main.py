"""
起動の入口(app/main.py)のテスト。ログの書き出し先を一時フォルダに変えて確かめる。
"""

from __future__ import annotations

import logging

import pytest

from app import config, main


@pytest.fixture
def clean_root_logger():
    """テストの前後で、ログの設定を元に戻す(ほかのテストに影響しないように)。"""
    root = logging.getLogger()
    handlers, level = list(root.handlers), root.level
    yield
    for handler in root.handlers:
        if handler not in handlers:
            handler.close()
    root.handlers, root.level = handlers, level


def test_ログをlogsフォルダに書き出す(tmp_path, monkeypatch, clean_root_logger):
    monkeypatch.setattr(config, "LOGS_DIR", tmp_path / "logs")

    main.setup_logging(keep_days=3)
    logging.getLogger("app.test").info("テストの記録")
    logging.getLogger("google_genai.models").info("AFC is enabled")  # 出さない
    for handler in logging.getLogger().handlers:
        handler.flush()

    text = (tmp_path / "logs" / "bot.log").read_text(encoding="utf-8")
    assert "テストの記録" in text
    assert "AFC is enabled" not in text


def test_開発用サーバーのIDはenvから設定に入る(monkeypatch, capsys):
    # 本物の .env は読まず、仮の値を返すようにする
    fake = config.Secrets(discord_bot_token="dummy", gemini_api_key="dummy", dev_guild_id=1234)
    monkeypatch.setattr(config, "load_secrets", lambda: fake)

    result = main.check_all()

    assert result is not None
    settings, _secrets, _personas = result
    assert settings.bot.dev_guild_id == 1234

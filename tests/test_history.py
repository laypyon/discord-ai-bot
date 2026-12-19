"""
会話の履歴(app/history.py)のテスト。
Discord には接続せず、メッセージやチャンネルの偽物を使って確かめる。
"""

from __future__ import annotations

import asyncio
import logging
from types import SimpleNamespace
from unittest.mock import MagicMock

import discord
import pytest

from app.config import HistorySettings
from app.gemini_client import build_contents, build_system_instruction
from app.history import (
    UNKNOWN_BOT_LABEL,
    HistoryLine,
    fetch_history,
    format_history,
    format_question_quote,
    message_to_lines,
    parse_answer_body,
)
from app.persona import load_personas

BOT_ID = 999
PERSONA_NAMES = {"テストalice", "テストbob"}


def message(
    *,
    author_id: int = 1,
    name: str = "山田",
    content: str = "",
    embeds: list[discord.Embed] | None = None,
    system: bool = False,
    loading: bool = False,
    attachments: list | None = None,
) -> SimpleNamespace:
    """Discord のメッセージの偽物(履歴の処理で使う部分だけ)。"""
    m = SimpleNamespace(
        author=SimpleNamespace(id=author_id, display_name=name),
        content=content,
        clean_content=content,
        embeds=embeds or [],
        attachments=attachments or [],
        stickers=[],
        poll=None,
        flags=SimpleNamespace(loading=loading),
    )
    m.is_system = lambda: system
    return m


def bot_answer(persona_name: str, asker: str, question: str, answer: str) -> SimpleNamespace:
    """このボットが送った回答の Embed つきメッセージの偽物。"""
    embed = discord.Embed(description=format_question_quote(asker, question) + "\n\n" + answer)
    embed.set_author(name=persona_name)
    embed.set_footer(text="VOICEVOX:テスト")
    return message(author_id=BOT_ID, name="ボット", embeds=[embed])


class FakeChannel:
    """channel.history() の偽物。messages は新しい順に並べる(本物と同じ)。"""

    def __init__(self, messages: list, error: Exception | None = None) -> None:
        self.messages = messages
        self.error = error
        self.name = "テスト"
        self.requested_limit: int | None = None

    def history(self, limit: int):
        self.requested_limit = limit

        async def generate():
            if self.error is not None:
                raise self.error
            for m in self.messages[:limit]:
                yield m

        return generate()


def settings(max_messages: int = 5, max_chars: int = 300) -> HistorySettings:
    return HistorySettings(max_messages=max_messages, max_chars_per_message=max_chars)


def fetch(channel, **kwargs) -> list[HistoryLine]:
    return asyncio.run(fetch_history(channel, BOT_ID, PERSONA_NAMES, settings(**kwargs)))


# ------------------------------------------------------------
# 引用の作成と読み取り
# ------------------------------------------------------------


def test_引用を作って読み取ると元に戻る():
    body = format_question_quote("山田", "1行目\n\n3行目") + "\n\n回答の1行目\n\n回答の3行目"

    assert parse_answer_body(body) == ("山田", "1行目\n\n3行目", "回答の1行目\n\n回答の3行目")


def test_引用がない本文はそのまま回答として扱う():
    assert parse_answer_body("ただの文") == (None, None, "ただの文")


def test_形の違う引用は本文として扱う():
    assert parse_answer_body("> 名言の引用\n\n感想") == (None, None, "> 名言の引用\n\n感想")


# ------------------------------------------------------------
# メッセージ 1 件の変換
# ------------------------------------------------------------


def test_人の発言は表示名と本文になる():
    lines = message_to_lines(message(name="佐藤", content="おはよう"), BOT_ID, PERSONA_NAMES, 300)

    assert lines == [HistoryLine("佐藤", "おはよう")]


def test_キャラの回答は質問と回答の2行になる():
    m = bot_answer("テストalice", "山田", "傘はいる？", "持っていくべきです。")

    lines = message_to_lines(m, BOT_ID, PERSONA_NAMES, 300)

    # クレジット(フッター)は含まない
    assert lines == [HistoryLine("山田", "傘はいる？"), HistoryLine("テストalice", "持っていくべきです。")]


def test_今いないキャラの回答はボットとして扱う():
    m = bot_answer("消えたキャラ", "山田", "質問", "回答")

    lines = message_to_lines(m, BOT_ID, PERSONA_NAMES, 300)

    assert lines == [HistoryLine("山田", "質問"), HistoryLine(UNKNOWN_BOT_LABEL, "回答")]


@pytest.mark.parametrize(
    "m",
    [
        message(content=""),  # 空のメッセージ(画像だけ、など)
        message(content="   "),
        message(content="山田さんが参加しました", system=True),  # システムメッセージ
        message(author_id=BOT_ID, loading=True),  # 「考え中」の表示
        message(author_id=BOT_ID),  # 中身のないボットの発言
    ],
)
def test_使わないメッセージ(m):
    assert message_to_lines(m, BOT_ID, PERSONA_NAMES, 300) == []


def test_長い発言は切り詰める():
    lines = message_to_lines(message(content="あ" * 50), BOT_ID, PERSONA_NAMES, 10)

    assert lines == [HistoryLine("山田", "あ" * 9 + "…")]


# ------------------------------------------------------------
# チャンネルから読む
# ------------------------------------------------------------


def test_古い順に並べて返す():
    channel = FakeChannel(
        [  # 新しい順
            bot_answer("テストalice", "山田", "傘はいる？", "持っていくべきです。"),
            message(name="佐藤", content="明日は雨らしいよ"),
            message(name="山田", content="おはよう"),
        ]
    )

    lines = fetch(channel)

    assert format_history(lines) == (
        "[山田] おはよう\n"
        "[佐藤] 明日は雨らしいよ\n"
        "[山田] 傘はいる？\n"
        "[テストalice] 持っていくべきです。"
    )


def test_直近N件だけ使い使わないメッセージは数えない():
    channel = FakeChannel(
        [
            message(author_id=BOT_ID, loading=True),  # 数えない
            message(name="A", content="4"),
            message(content="", system=True),  # 数えない
            message(name="B", content="3"),
            message(name="C", content="2"),
            message(name="D", content="1"),
        ]
    )

    lines = fetch(channel, max_messages=2)

    assert lines == [HistoryLine("B", "3"), HistoryLine("A", "4")]
    assert channel.requested_limit == 6  # 使わないメッセージの分も考えて、多めに読む


def test_件数が0なら読まない():
    channel = FakeChannel([message(content="やあ")])

    assert fetch(channel, max_messages=0) == []
    assert channel.requested_limit is None


def test_権限がないときは履歴なしでログに残す(caplog):
    channel = FakeChannel([], error=discord.Forbidden(MagicMock(status=403), "Missing Access"))

    with caplog.at_level(logging.WARNING):
        lines = fetch(channel)

    assert lines == []
    assert "履歴を読む権限がない" in caplog.text


def test_本文が読めないメッセージがあれば警告を出す(caplog):
    # Message Content Intent がないと、人の発言の本文が空で届く
    channel = FakeChannel([message(name="佐藤", content=""), message(name="山田", content="")])

    with caplog.at_level(logging.WARNING):
        lines = fetch(channel)

    assert lines == []
    assert "Message Content Intent" in caplog.text


def test_画像だけのメッセージは警告の対象にしない(caplog):
    channel = FakeChannel([message(name="佐藤", content="", attachments=["image.png"])])

    with caplog.at_level(logging.WARNING):
        fetch(channel)

    assert "Message Content Intent" not in caplog.text


def test_履歴を読めないチャンネルでは履歴なし():
    assert fetch(None) == []


# ------------------------------------------------------------
# Gemini に渡す形
# ------------------------------------------------------------


def test_Geminiに渡す本文は履歴と今回の質問():
    history = [HistoryLine("佐藤", "明日は雨らしいよ"), HistoryLine("テストalice", "そうですか。")]

    assert build_contents(history, "山田", "傘はいる？") == (
        "# これまでの会話(古い順)\n"
        "[佐藤] 明日は雨らしいよ\n"
        "[テストalice] そうですか。\n"
        "\n"
        "# 今回の質問\n"
        "[山田] 傘はいる？"
    )


def test_履歴がなければ今回の質問だけ():
    assert build_contents([], "山田", "傘はいる？") == "# 今回の質問\n[山田] 傘はいる？"


def test_共通ルールに自分の表示名が入る(personas_dir, make_persona):
    make_persona("alice")
    alice = load_personas(personas_dir).personas[0]

    assert "[テストalice] の発言は、自分の過去の発言" in build_system_instruction(alice, "山田", 100)

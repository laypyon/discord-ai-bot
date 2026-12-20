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
    CLEAR_MARKER_TITLE,
    UNKNOWN_BOT_LABEL,
    HistoryLine,
    fetch_history,
    format_emotion_line,
    format_history,
    format_question_quote,
    message_to_lines,
    parse_answer_body,
    strip_emotion_labels,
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
    webhook_id: int | None = None,
) -> SimpleNamespace:
    """Discord のメッセージの偽物(履歴の処理で使う部分だけ)。"""
    m = SimpleNamespace(
        webhook_id=webhook_id,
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
        self.read_count = 0  # 実際に読まれた件数

    def history(self, limit: int):
        self.requested_limit = limit

        async def generate():
            if self.error is not None:
                raise self.error
            for m in self.messages[:limit]:
                self.read_count += 1
                yield m

        return generate()


def settings(max_messages: int = 5, max_chars: int = 300) -> HistorySettings:
    return HistorySettings(max_messages=max_messages, max_chars_per_message=max_chars)


def fetch(channel, webhook_ids=frozenset(), **kwargs) -> list[HistoryLine]:
    return asyncio.run(fetch_history(channel, BOT_ID, PERSONA_NAMES, settings(**kwargs), webhook_ids=webhook_ids))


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


# キャラの名前とアイコンで送った回答(このボットの送信口 = Webhook から届いたもの)
OUR_WEBHOOK_ID = 555


def webhook_answer(sender_name: str, asker: str, question: str, answer: str, webhook_id: int = OUR_WEBHOOK_ID):
    """送信口から送った回答の偽物。送り主の名前がキャラの表示名で、Embed には名前欄がない。"""
    embed = discord.Embed(description=format_question_quote(asker, question) + "\n\n" + answer)
    return message(author_id=webhook_id, name=sender_name, embeds=[embed], webhook_id=webhook_id)


def test_送信口から送った回答は送り主の名前でキャラを見分ける():
    m = webhook_answer("テストbob", "山田", "傘はいる？", "いらぬ。")

    lines = message_to_lines(m, BOT_ID, PERSONA_NAMES, 300, webhook_ids={OUR_WEBHOOK_ID})

    assert lines == [HistoryLine("山田", "傘はいる？"), HistoryLine("テストbob", "いらぬ。")]


def test_送信口から送った回答で今いないキャラはボットとして扱う():
    m = webhook_answer("消えたキャラ", "山田", "質問", "回答")

    lines = message_to_lines(m, BOT_ID, PERSONA_NAMES, 300, webhook_ids={OUR_WEBHOOK_ID})

    assert lines == [HistoryLine("山田", "質問"), HistoryLine(UNKNOWN_BOT_LABEL, "回答")]


def test_ほかの送信口のメッセージはキャラの発言として扱わない():
    # 別の連携アプリの送信口が、たまたまキャラと同じ名前で送ってきても、キャラの発言にはしない
    m = webhook_answer("テストbob", "山田", "質問", "回答", webhook_id=777)
    m.content = m.clean_content = "お知らせです"

    lines = message_to_lines(m, BOT_ID, PERSONA_NAMES, 300, webhook_ids={OUR_WEBHOOK_ID})

    assert lines == [HistoryLine("テストbob", "お知らせです")]  # 人の発言と同じ扱い(本文だけ)


def test_履歴を読むとき送信口のIDを使って見分ける():
    channel = FakeChannel(
        [
            webhook_answer("テストalice", "山田", "明日の予定は？", "会議です。"),
            message(name="佐藤", content="明日は雨らしいよ"),
        ]
    )

    lines = asyncio.run(
        fetch_history(channel, BOT_ID, PERSONA_NAMES, settings(), webhook_ids={OUR_WEBHOOK_ID})
    )

    assert lines == [
        HistoryLine("佐藤", "明日は雨らしいよ"),
        HistoryLine("山田", "明日の予定は？"),
        HistoryLine("テストalice", "会議です。"),
    ]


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
    # 1 つの回答が 1 文ずつ何件にも分かれるので、1 回の問い合わせで読める最大の 100 件まで読む
    assert channel.requested_limit == 100
    assert channel.read_count == 4  # 3 件目(B)が見つかった時点で読むのをやめる(古い C・D は読まない)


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


# ------------------------------------------------------------
# 会話の区切り(/history_clear)
# ------------------------------------------------------------


def clear_marker(author_id: int = BOT_ID) -> SimpleNamespace:
    """/history_clear で置いた区切りの偽物。"""
    return message(author_id=author_id, name="ボット", embeds=[discord.Embed(title=CLEAR_MARKER_TITLE, description="案内")])


def test_区切りより前のメッセージは読まない():
    channel = FakeChannel(  # 新しい順
        [
            message(name="山田", content="新しい話題"),
            clear_marker(),
            message(name="佐藤", content="古い話題"),
            bot_answer("テストalice", "山田", "古い質問", "古い回答"),
        ]
    )

    assert fetch(channel) == [HistoryLine("山田", "新しい話題")]


def test_区切りの直後は履歴なし():
    channel = FakeChannel([clear_marker(), message(name="佐藤", content="古い話題")])

    assert fetch(channel) == []


def test_区切りが2つあれば新しいほうで止まる():
    channel = FakeChannel(
        [
            message(name="山田", content="いちばん新しい"),
            clear_marker(),
            message(name="佐藤", content="あいだ"),
            clear_marker(),
            message(name="鈴木", content="いちばん古い"),
        ]
    )

    assert fetch(channel) == [HistoryLine("山田", "いちばん新しい")]


def test_ボット以外が同じタイトルで送っても区切りにしない():
    channel = FakeChannel(
        [
            message(name="山田", content="新しい話題"),
            clear_marker(author_id=1),  # 別のボットや人が、同じタイトルの Embed を送ってきた
            message(name="佐藤", content="古い話題"),
        ]
    )

    assert HistoryLine("佐藤", "古い話題") in fetch(channel)


# ------------------------------------------------------------
# 文の先頭の感情名
# ------------------------------------------------------------


def test_感情名を付けて取り除くと元に戻る():
    text = "\n".join([format_emotion_line("普通", "高さは3776mです。"), format_emotion_line("喜び", "登りたいですね。")])

    assert text == "（普通）高さは3776mです。\n（喜び）登りたいですね。"
    assert strip_emotion_labels(text) == "高さは3776mです。\n登りたいですね。"


def test_取り除くのは行の先頭の感情名だけ():
    assert strip_emotion_labels("（普通）（笑）は残る。本文の（喜び）も残る。") == "（笑）は残る。本文の（喜び）も残る。"


def test_キャラの回答の感情名はGeminiに渡さない():
    answer = format_emotion_line("普通", "持っていくべきです。") + "\n" + format_emotion_line("真剣", "雨が強いので。")
    m = webhook_answer("テストbob", "山田", "傘はいる？", answer)

    lines = message_to_lines(m, BOT_ID, PERSONA_NAMES, 300, webhook_ids={OUR_WEBHOOK_ID})

    assert lines == [HistoryLine("山田", "傘はいる？"), HistoryLine("テストbob", "持っていくべきです。\n雨が強いので。")]


def test_人の発言の括弧はそのまま():
    lines = message_to_lines(message(name="佐藤", content="（笑）おはよう"), BOT_ID, PERSONA_NAMES, 300)

    assert lines == [HistoryLine("佐藤", "（笑）おはよう")]


# ------------------------------------------------------------
# 1 文ずつ届いたキャラの回答をまとめる(段階 13)
# ------------------------------------------------------------


def sentence_message(sender_name: str, text: str, asker: str | None = None, question: str | None = None):
    """キャラの名前とアイコンで送った、1 文だけのメッセージ。最初の文には質問の引用が付く。"""
    body = text if asker is None else format_question_quote(asker, question) + "\n\n" + text
    embed = discord.Embed(description=body)
    return message(author_id=OUR_WEBHOOK_ID, name=sender_name, embeds=[embed], webhook_id=OUR_WEBHOOK_ID)


def test_同じキャラから続けて届いた文は1件にまとめる():
    channel = FakeChannel(
        [  # 新しい順
            sentence_message("テストalice", format_emotion_line("喜び", "登りたいですね。")),
            sentence_message("テストalice", format_emotion_line("普通", "高さは3776mです。"), "山田", "富士山は？"),
            message(name="佐藤", content="こんにちは"),
        ]
    )

    lines = fetch(channel, max_messages=5, webhook_ids={OUR_WEBHOOK_ID})

    assert lines == [
        HistoryLine("佐藤", "こんにちは"),
        HistoryLine("山田", "富士山は？"),
        HistoryLine("テストalice", "高さは3776mです。登りたいですね。"),
    ]


def test_質問の引用があれば同じキャラでも別の発言():
    channel = FakeChannel(
        [
            sentence_message("テストalice", "二つ目の回答。", "山田", "質問2"),
            sentence_message("テストalice", "一つ目の続き。"),
            sentence_message("テストalice", "一つ目の回答。", "山田", "質問1"),
        ]
    )

    lines = fetch(channel, max_messages=5, webhook_ids={OUR_WEBHOOK_ID})

    assert lines == [
        HistoryLine("山田", "質問1"),
        HistoryLine("テストalice", "一つ目の回答。一つ目の続き。"),
        HistoryLine("山田", "質問2"),
        HistoryLine("テストalice", "二つ目の回答。"),
    ]


def test_askallのように別のキャラが続けば別の発言():
    channel = FakeChannel(
        [
            sentence_message("テストbob", "b2。"),
            sentence_message("テストbob", "b1。"),
            sentence_message("テストalice", "a2。"),
            sentence_message("テストalice", "a1。", "山田", "質問"),
        ]
    )

    lines = fetch(channel, max_messages=5, webhook_ids={OUR_WEBHOOK_ID})

    assert lines == [HistoryLine("山田", "質問"), HistoryLine("テストalice", "a1。a2。"), HistoryLine("テストbob", "b1。b2。")]


def test_まとめたあとの件数で直近N件を数える():
    channel = FakeChannel(
        [
            sentence_message("テストbob", "b3。"),
            sentence_message("テストbob", "b2。"),
            sentence_message("テストbob", "b1。", "山田", "質問2"),
            sentence_message("テストalice", "a2。"),
            sentence_message("テストalice", "a1。", "山田", "質問1"),
            message(name="佐藤", content="古い発言"),
        ]
    )

    lines = fetch(channel, max_messages=1, webhook_ids={OUR_WEBHOOK_ID})

    # bob の 3 文が 1 件。それより古い発言は使わない
    assert lines == [HistoryLine("山田", "質問2"), HistoryLine("テストbob", "b1。b2。b3。")]
    assert channel.read_count == 3  # 質問の引用が付いた b1 で、bob の発言の始まりまで読めている


def test_人の発言のあとのキャラの文は前のキャラの発言にまとめない():
    channel = FakeChannel(
        [
            sentence_message("テストalice", "続き。"),
            message(name="佐藤", content="割り込み"),
            sentence_message("テストalice", "最初。", "山田", "質問"),
        ]
    )

    lines = fetch(channel, max_messages=5, webhook_ids={OUR_WEBHOOK_ID})

    assert lines[-2:] == [HistoryLine("佐藤", "割り込み"), HistoryLine("テストalice", "続き。")]


def test_まとめた発言も長さの上限で切り詰める():
    channel = FakeChannel([sentence_message("テストalice", "い" * 8), sentence_message("テストalice", "あ" * 8, "山田", "質問")])

    lines = fetch(channel, max_messages=5, max_chars=10, webhook_ids={OUR_WEBHOOK_ID})

    assert lines[-1] == HistoryLine("テストalice", "あ" * 8 + "い…")

"""
会話の履歴(チャンネルの直近のメッセージ)を読み、Gemini に渡す形に整える。

- 人どうしの会話も含めて、流れに沿った回答をさせるために使う。
- ボット自身の回答は、「どのキャラの発言か」を次の方法で見分ける。
  - キャラの名前とアイコンで送った回答(このボットの送信口 = Webhook から届いたもの):送り主の名前
  - ボット本体の名前で送った回答:Embed の名前欄(author)の表示名
  分からないとき(表示名を変えた、キャラを消したなど)は「(ボット)」とする。
- スラッシュコマンドの質問文はチャンネルに残らないので、回答の Embed の先頭に載せた
  引用(> ○○さん:質問)から取り出す。引用を作る関数もここに置き、作る側と読む側で形をそろえる。
- 回答の各文の先頭には「（喜び）」のような感情名が付いている。Gemini に渡すときは取り除く
  (本文に感情名をまねて書かないようにするため)。付ける関数もここに置き、形をそろえる。
- 読めなかったとき(権限がないなど)は、履歴なしで答える。ボットは落とさない。
- /history_clear で置いた「会話の区切り」より前のメッセージは読まない(メッセージは消さない)。

このファイルには、キャラ固有の言葉(口調やセリフ)を書かないこと。
"""

from __future__ import annotations

import logging
import re
from collections.abc import Collection, Iterable
from dataclasses import dataclass
from typing import Any

import discord

from app.config import HistorySettings

log = logging.getLogger(__name__)

# 引用の 1 行目の、名前と質問の区切り(例:「> 山田さん:質問」)
_ASKER_SUFFIX = "さん:"
_QUOTE_PREFIX = "> "

# キャラの回答かどうか分からないボットの発言に付けるラベル
UNKNOWN_BOT_LABEL = "(ボット)"

# /history_clear で置く「会話の区切り」の Embed のタイトル。
# このボットが送った、このタイトルの Embed を区切りとして見分ける(作る側の bot.py もこの値を使う)
CLEAR_MARKER_TITLE = "会話の区切り"

# 「考え中」の表示や空のメッセージなどを除くと N 件に足りなくなることがあるので、
# 多めに読んでおく倍率(N=5 なら 15 件まで読む)
_FETCH_MULTIPLIER = 3


@dataclass(frozen=True)
class HistoryLine:
    """履歴の 1 行。speaker は表示名(ユーザー名またはキャラの表示名)。"""

    speaker: str
    text: str


# ------------------------------------------------------------
# 質問の引用(回答の Embed の先頭に載せる部分)
# ------------------------------------------------------------


def format_question_quote(asker_name: str, question: str) -> str:
    """
    回答の先頭に載せる、質問の引用を作る。例:
        > 山田さん:今日の天気は？
    質問が複数行でも引用の外に出ないよう、すべての行の先頭に「> 」を付ける。
    """
    lines = question.strip().splitlines() or [""]
    quoted = [f"{_QUOTE_PREFIX}{asker_name}{_ASKER_SUFFIX}{lines[0]}"]
    quoted += [f"{_QUOTE_PREFIX}{line}" for line in lines[1:]]
    return "\n".join(quoted)


def parse_answer_body(body: str) -> tuple[str | None, str | None, str]:
    """
    回答の Embed の本文を、(質問者名, 質問, 回答) に分ける。
    引用がなければ (None, None, 本文全体) を返す。
    """
    lines = body.splitlines()
    quote_lines: list[str] = []
    while lines and lines[0].startswith(">"):
        # 「> 」の後ろを取り出す(空の行は「>」だけのこともある)
        quote_lines.append(lines.pop(0)[1:].removeprefix(" "))
    answer = "\n".join(lines).strip()
    if not quote_lines:
        return None, None, answer

    first = quote_lines[0]
    asker, sep, first_question = first.partition(_ASKER_SUFFIX)
    if not sep:
        # 形が違う引用(手で書いた引用など)は、質問者が分からないので本文として扱う
        return None, None, body.strip()
    question = "\n".join([first_question] + quote_lines[1:]).strip()
    return asker, question, answer


# ------------------------------------------------------------
# 文の先頭の感情名(例:「（喜び）日本一高い山ですね。」)
# ------------------------------------------------------------

# 感情名を囲む括弧(全角)
_EMOTION_OPEN = "（"
_EMOTION_CLOSE = "）"
# 行の先頭の「（感情名）」。感情名は 1〜20 文字で、括弧や改行を含まない
_EMOTION_LABEL = re.compile(rf"^{_EMOTION_OPEN}[^{_EMOTION_OPEN}{_EMOTION_CLOSE}\n]{{1,20}}{_EMOTION_CLOSE}", re.MULTILINE)


def format_emotion_line(label: str, text: str) -> str:
    """1 文の先頭に感情名を付ける。例:「（喜び）日本一高い山ですね。」"""
    return f"{_EMOTION_OPEN}{label}{_EMOTION_CLOSE}{text}"


def strip_emotion_labels(text: str) -> str:
    """各行の先頭の感情名を取り除く(format_emotion_line で付けたもの)。"""
    return _EMOTION_LABEL.sub("", text)


# ------------------------------------------------------------
# メッセージ 1 件を履歴の行にする
# ------------------------------------------------------------


def shorten(text: str, max_chars: int) -> str:
    """1 件あたりの長さの上限で切り詰める(長文の貼り付けで無料枠を使い切らないため)。"""
    text = text.strip()
    if len(text) <= max_chars:
        return text
    return text[: max_chars - 1] + "…"


def from_our_webhook(message: Any, webhook_ids: Collection[int]) -> bool:
    """このボットの送信口(Webhook)から、キャラの名前とアイコンで送ったメッセージか。"""
    return message.webhook_id is not None and message.webhook_id in webhook_ids


def message_to_lines(
    message: Any,
    bot_user_id: int,
    persona_names: set[str],
    max_chars: int,
    webhook_ids: Collection[int] = frozenset(),
) -> list[HistoryLine]:
    """
    Discord のメッセージ 1 件を、履歴の行に変える。使わないメッセージなら空のリストを返す。
    ボットの回答 1 件からは「質問者の質問」と「キャラの回答」の 2 行ができる。
    webhook_ids … このボットの送信口の ID(キャラの名前とアイコンで送った回答を見分けるため)
    """
    # 参加・ピン留めなどのお知らせ(システムメッセージ)と、「考え中」の表示は使わない
    if message.is_system() or message.flags.loading:
        return []

    via_webhook = from_our_webhook(message, webhook_ids)
    if message.author.id != bot_user_id and not via_webhook:
        # 人(や他のボット)の発言。clean_content はメンションを「@名前」の形にした本文
        text = message.clean_content.strip()
        if not text:
            return []
        return [HistoryLine(message.author.display_name, shorten(text, max_chars))]

    # --- このボット自身の発言 ---
    lines: list[HistoryLine] = []
    for embed in message.embeds:
        if not embed.description:
            continue
        # 送信口から送った回答は送り主の名前、ボット本体で送った回答は Embed の名前欄がキャラの表示名
        name = message.author.display_name if via_webhook else embed.author.name
        speaker = name if name in persona_names else UNKNOWN_BOT_LABEL
        asker, question, answer = parse_answer_body(embed.description)
        if asker and question:
            lines.append(HistoryLine(asker, shorten(question, max_chars)))
        # 文の先頭の感情名は、Gemini に渡さない
        answer = strip_emotion_labels(answer).strip()
        if answer:
            lines.append(HistoryLine(speaker, shorten(answer, max_chars)))
    # Embed ではなく普通の文で送った発言(今は使っていないが、念のため)
    if message.content.strip():
        lines.append(HistoryLine(UNKNOWN_BOT_LABEL, shorten(message.clean_content, max_chars)))
    # 読み上げのクレジット(Embed のフッター)は会話ではないので使わない
    return lines


def is_clear_marker(message: Any, bot_user_id: int) -> bool:
    """/history_clear で置いた「会話の区切り」か。このボット本体が送ったものだけを区切りとする。"""
    if message.author.id != bot_user_id:
        return False
    return any(embed.title == CLEAR_MARKER_TITLE for embed in message.embeds)


def looks_unreadable(message: Any, bot_user_id: int, webhook_ids: Collection[int] = frozenset()) -> bool:
    """
    人の発言なのに本文も添付も何もない = Message Content Intent がなく本文を読めていない可能性が高い。
    (Discord では、本文も添付もスタンプもないメッセージは送れないため)
    """
    if message.author.id == bot_user_id or from_our_webhook(message, webhook_ids) or message.is_system():
        return False
    return not (message.content or message.attachments or message.stickers or message.embeds or message.poll)


# ------------------------------------------------------------
# チャンネルから読む
# ------------------------------------------------------------


async def fetch_history(
    channel: Any,
    bot_user_id: int,
    persona_names: Iterable[str],
    settings: HistorySettings,
    webhook_ids: Collection[int] = frozenset(),
) -> list[HistoryLine]:
    """
    チャンネルの直近のメッセージを最大 settings.max_messages 件読み、古い順の履歴の行にして返す。
    読めなかったときは空のリストを返す(ボットは落とさず、ログに記録する)。
    webhook_ids … このボットの送信口の ID(キャラの名前とアイコンで送った回答を見分けるため)
    """
    if settings.max_messages == 0:
        return []
    if channel is None or not hasattr(channel, "history"):
        log.info("このチャンネルでは履歴を読めないので、履歴なしで答えます")
        return []

    names = set(persona_names)
    picked: list[list[HistoryLine]] = []  # 新しい順。メッセージ 1 件ごとに行のリスト
    unreadable = 0
    try:
        async for message in channel.history(limit=settings.max_messages * _FETCH_MULTIPLIER):
            # 新しい順に読んでいるので、区切りに着いたらそれより前(古いほう)は読まない
            if is_clear_marker(message, bot_user_id):
                break
            if looks_unreadable(message, bot_user_id, webhook_ids):
                unreadable += 1
                continue
            lines = message_to_lines(message, bot_user_id, names, settings.max_chars_per_message, webhook_ids)
            if lines:
                picked.append(lines)
            if len(picked) >= settings.max_messages:
                break
    except discord.Forbidden:
        log.warning(
            "チャンネル「%s」の履歴を読む権限がないため、履歴なしで答えます(ボットに「メッセージ履歴を読む」権限を与えてください)",
            getattr(channel, "name", "?"),
        )
        return []
    except discord.HTTPException:
        log.exception("チャンネルの履歴を読めなかったため、履歴なしで答えます")
        return []

    if unreadable:
        log.warning(
            "本文が読めないメッセージが %d 件ありました。Developer Portal で Message Content Intent が ON になっているか確認してください",
            unreadable,
        )

    # 古い順に並べ直して、1 つのリストにする
    return [line for lines in reversed(picked) for line in lines]


def format_history(lines: list[HistoryLine]) -> str:
    """履歴の行を「[表示名] 発言」の形の文章にする。"""
    return "\n".join(f"[{line.speaker}] {line.text}" for line in lines)

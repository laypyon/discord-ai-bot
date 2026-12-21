"""
Discord まわり(app/bot.py)のテスト。
Discord にも Gemini にも接続せず、Embed の中身・コマンドの登録内容・エラー時の返事を確かめる。
"""

from __future__ import annotations

import asyncio
import dataclasses
import logging
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import discord
import pytest

from app import config
from app.bot import (
    EMBED_DESCRIPTION_MAX,
    CharacterBot,
    build_answer_body,
    build_answer_embed,
    build_characters_embed,
    build_clear_marker_embed,
    format_question_quote,
)
from app.gemini_client import GeminiError, GeminiRateLimited
from app.history import HistoryLine
from app.persona import Sentence, load_personas
from app.tts import Synthesis


def as_speech(answer):
    """テスト用:文字列なら「normal」の 1 文にする(文と感情の組の並びならそのまま)。"""
    return (Sentence(answer),) if isinstance(answer, str) else answer


class FakeGemini:
    """
    本物の Gemini の代わり。決めた答えを返すか、決めたエラーを出す。
    答えは文字列で決めてよい(「normal」の 1 文として返す)。
    """

    def __init__(self, answer: str = "テストの回答", error: Exception | None = None) -> None:
        self.answer = answer
        self.error = error
        self.calls: list[dict] = []

    async def ask(self, persona, asker_name, question, max_chars, history=None, voice=False, others=None, call_names=None):
        call = {
            "persona": persona.id,
            "asker": asker_name,
            "question": question,
            "max_chars": max_chars,
            "history": history,
            "voice": voice,
        }
        if others is not None:  # /askall で、先に答えたキャラの回答が渡されたときだけ記録する
            call["others"] = others
        if call_names:  # ほかのキャラの呼び方が決まっているときだけ記録する
            call["call_names"] = call_names
        self.calls.append(call)
        if self.error is not None:
            raise self.error
        return as_speech(self.answer)

    async def talk(self, persona, requester_name, topic, partner_names, max_chars, turn_index, total_turns,
                   history=None, transcript=None, voice=False, call_names=None):
        self.calls.append(
            {
                "persona": persona.id,
                "requester": requester_name,
                "topic": topic,
                "partners": partner_names,
                "max_chars": max_chars,
                "turn": (turn_index, total_turns),
                "transcript": transcript,
                "voice": voice,
                "call_names": call_names,
            }
        )
        if self.error is not None:
            raise self.error
        return as_speech(self.answer)


class ScriptedGemini(FakeGemini):
    """呼ばれるたびに、決めた順に答える(エラーを入れると、その回はエラーを出す)。"""

    def __init__(self, results: list) -> None:
        super().__init__()
        self.results = list(results)

    async def ask(self, persona, *args, **kwargs):
        self.answer = self.results.pop(0)
        self.error = self.answer if isinstance(self.answer, Exception) else None
        return await super().ask(persona, *args, **kwargs)

    async def talk(self, persona, *args, **kwargs):
        self.answer = self.results.pop(0)
        self.error = self.answer if isinstance(self.answer, Exception) else None
        return await super().talk(persona, *args, **kwargs)


class FakeSender:
    """キャラの名前とアイコンで送る係の偽物。ok=True なら送れたことにする。"""

    def __init__(self, ok: bool = True, webhook_ids: set[int] | None = None) -> None:
        self.ok = ok
        self.webhook_ids = webhook_ids or set()
        self.sent: list[tuple[str, discord.Embed]] = []

    async def send(self, channel, guild, persona, embed):
        self.sent.append((persona.id, embed))
        return self.ok

    async def known_webhook_ids(self, channel, guild):
        return self.webhook_ids


def fake_interaction(user_name: str = "山田") -> MagicMock:
    """Discord から届く「コマンドが使われた」という知らせの偽物。"""
    interaction = MagicMock()
    interaction.user.display_name = user_name
    interaction.user.id = 42
    interaction.response.defer = AsyncMock()
    interaction.followup.send = AsyncMock()
    interaction.delete_original_response = AsyncMock()
    interaction.guild.voice_client = None  # ボイスチャンネルには参加していない
    return interaction


@pytest.fixture
def personas(personas_dir, make_persona):
    make_persona("alice")
    make_persona("bob")
    return load_personas(personas_dir).personas


def make_settings(dev_guild_id: int = 0, max_question_chars: int = 500, log_readings: bool = False) -> config.Settings:
    """本物の settings.toml を読み、一部の値だけ差し替えた設定を作る。"""
    settings = config.load_settings()
    return dataclasses.replace(
        settings,
        bot=dataclasses.replace(settings.bot, dev_guild_id=dev_guild_id),
        limits=dataclasses.replace(settings.limits, max_question_chars=max_question_chars),
        logs=dataclasses.replace(settings.logs, log_readings=log_readings),
    )


# ------------------------------------------------------------
# 質問の引用と Embed
# ------------------------------------------------------------


def test_質問の引用の形():
    assert format_question_quote("山田", "今日の天気は？") == "> 山田さん:今日の天気は？"


def test_複数行の質問は全部の行が引用になる():
    assert format_question_quote("山田", "1行目\n2行目\n\n4行目") == ("> 山田さん:1行目\n> 2行目\n> \n> 4行目")


def test_本文は引用と空行と回答():
    assert build_answer_body("山田", "質問", "回答") == "> 山田さん:質問\n\n回答"


def test_本文が長すぎるときは引用のほうを短くする():
    answer = "答" * 300
    body = build_answer_body("山田", "問" * 6000, answer)

    assert len(body) == EMBED_DESCRIPTION_MAX
    assert body.endswith("…\n\n" + answer)  # 回答は削られない


def test_回答のEmbedにキャラの名前と色が入る(personas):
    alice = personas[0]

    embed, file = build_answer_embed(alice, "山田", "質問", "回答")

    assert embed.author.name == "テストalice"
    assert embed.color == discord.Colour(0x123ABC)
    assert embed.description == "> 山田さん:質問\n\n回答"
    assert file is None  # アイコン画像なし


def test_アイコン画像があれば添付して参照する(personas_dir, make_persona):
    folder = make_persona("alice", change={"avatar": "アイコン.PNG"})
    (folder / "アイコン.PNG").write_bytes(b"dummy")
    alice = load_personas(personas_dir).personas[0]

    embed, file = build_answer_embed(alice, "山田", "質問", "回答")

    assert file is not None
    assert file.filename == "avatar.png"  # 英字の名前にそろえる
    assert embed.author.icon_url == "attachment://avatar.png"


def test_キャラ一覧のEmbed(personas):
    embed = build_characters_embed(personas)

    assert [field.name for field in embed.fields] == ["テストalice  /ask_alice", "テストbob  /ask_bob"]
    assert embed.fields[0].value == "テスト用の一言紹介"
    # 同じクレジットは 1 回だけ載せる
    assert embed.footer.text == "読み上げ音声:VOICEVOX:テスト"


# ------------------------------------------------------------
# コマンドの登録
# ------------------------------------------------------------


def test_開発用サーバーにキャラ別コマンドと共通コマンドが登録される(personas):
    bot = CharacterBot(make_settings(dev_guild_id=1234), personas, FakeGemini())

    guild_commands = bot.tree.get_commands(guild=discord.Object(id=1234))

    assert sorted(c.name for c in guild_commands) == ["ask_alice", "ask_bob", "askall", "characters", "history_clear", "join", "leave", "talk"]
    assert bot.tree.get_commands() == []  # 全サーバー向けには登録しない


def test_開発用サーバーIDが0なら全サーバー向けに登録される(personas):
    bot = CharacterBot(make_settings(dev_guild_id=0), personas, FakeGemini())

    assert sorted(c.name for c in bot.tree.get_commands()) == ["ask_alice", "ask_bob", "askall", "characters", "history_clear", "join", "leave", "talk"]


def test_質問コマンドの説明と引数(personas):
    bot = CharacterBot(make_settings(dev_guild_id=0, max_question_chars=123), personas, FakeGemini())

    ask_alice = bot.tree.get_command("ask_alice")

    assert ask_alice.description == "テスト用のキャラです"
    [question] = ask_alice.parameters
    assert question.name == "question"
    assert question.required
    # Discord に送る内容で、文字数の制限を確かめる(settings.toml の max_question_chars が使われる)
    option = ask_alice.to_dict(bot.tree)["options"][0]
    assert option["min_length"] == 1
    assert option["max_length"] == 123


def test_メンションの通知は飛ばさない設定(personas):
    bot = CharacterBot(make_settings(), personas, FakeGemini())

    mentions = bot.allowed_mentions
    assert mentions is not None
    assert not (mentions.everyone or mentions.users or mentions.roles)


# ------------------------------------------------------------
# 質問への返事
# ------------------------------------------------------------


def run_answer(bot: CharacterBot, persona, question: str = "質問") -> MagicMock:
    interaction = fake_interaction()
    asyncio.run(bot.answer(interaction, persona, question))
    return interaction


def sent_description(interaction: MagicMock) -> str:
    return interaction.followup.send.call_args.kwargs["embed"].description


def test_まず考え中を出してからGeminiの回答を送る(personas):
    gemini = FakeGemini(answer="これが回答です")
    bot = CharacterBot(make_settings(), personas, gemini)

    interaction = run_answer(bot, personas[0], question="今日の予定は？")

    interaction.response.defer.assert_awaited_once_with(thinking=True)
    assert sent_description(interaction) == "> 山田さん:今日の予定は？\n\n（普通）これが回答です"  # 文の先頭に感情名
    # メンションの通知を飛ばさない設定で送る(AllowedMentions は == で比べられないので、中身を比べる)
    assert interaction.followup.send.call_args.kwargs["allowed_mentions"].to_dict() == {"parse": []}
    # Gemini にはキャラ・質問者・質問・テキスト用の最大文字数が渡る
    assert gemini.calls == [
        {"persona": "alice", "asker": "山田", "question": "今日の予定は？", "max_chars": 300, "history": [], "voice": False}
    ]


def test_利用制限のときはキャラのrate_limitedセリフ(personas):
    bot = CharacterBot(make_settings(), personas, FakeGemini(error=GeminiRateLimited("429")))

    interaction = run_answer(bot, personas[0])

    assert sent_description(interaction).endswith("\n\n（普通）混雑中")


def test_その他のエラーのときはキャラのerrorセリフ(personas):
    bot = CharacterBot(make_settings(), personas, FakeGemini(error=GeminiError("タイムアウト")))

    interaction = run_answer(bot, personas[0])

    assert sent_description(interaction).endswith("\n\n（普通）エラー")


def test_想定外のエラーでも落ちずにerrorセリフ(personas):
    bot = CharacterBot(make_settings(), personas, FakeGemini(error=ValueError("想定外")))

    interaction = run_answer(bot, personas[0])

    assert sent_description(interaction).endswith("\n\n（普通）エラー")


def test_Discordへの送信に失敗しても落ちない(personas):
    bot = CharacterBot(make_settings(), personas, FakeGemini())
    interaction = fake_interaction()
    interaction.followup.send.side_effect = discord.HTTPException(MagicMock(status=500), "送信失敗")

    asyncio.run(bot.answer(interaction, personas[0], "質問"))  # 例外が外に出なければ成功


def test_読んだ履歴がGeminiに渡る(personas):
    gemini = FakeGemini()
    bot = CharacterBot(make_settings(), personas, gemini)
    history = [HistoryLine("佐藤", "明日は雨らしいよ")]
    bot.read_history = AsyncMock(return_value=history)

    run_answer(bot, personas[0])

    assert gemini.calls[0]["history"] == history



# ------------------------------------------------------------
# 読み上げ(音声モード)
# ------------------------------------------------------------


class FakeTTS:
    """VOICEVOX の偽物。"""

    def __init__(self, available: bool = True) -> None:
        self.available = available
        self.calls: list[tuple[str, int]] = []
        self.adjustments: list = []  # 声の調整(感情ごと)

    async def synthesize(self, text: str, speaker_id: int, adjustment=None) -> Synthesis:
        self.calls.append((text, speaker_id))
        self.adjustments.append(adjustment)
        if not self.available:
            from app.tts import TTSUnavailable

            raise TTSUnavailable("テスト")
        return Synthesis(audio=b"WAV", reading=f"ヨミ({text})")

    async def close(self) -> None:
        pass


class FakeQueue:
    """読み上げの列の偽物。並べられた音声を記録する。"""

    def __init__(self) -> None:
        self.items: list[bytes] = []

    def enqueue(self, guild, audio: bytes) -> None:
        self.items.append(audio)


def voice_interaction() -> MagicMock:
    """ボットがボイスチャンネルに参加しているサーバーでの、コマンドの知らせ。"""
    interaction = fake_interaction()
    interaction.guild.voice_client = MagicMock()
    interaction.guild.voice_client.is_connected.return_value = True
    return interaction


def test_音声モードでは短く答えさせてキャラの声で読み上げる(personas):
    gemini = FakeGemini(answer="**大事**なのは https://example.com を見ることです。")
    tts, queue = FakeTTS(), FakeQueue()
    bot = CharacterBot(make_settings(), personas, gemini, tts=tts, voice_queue=queue)
    interaction = voice_interaction()

    asyncio.run(bot.answer(interaction, personas[0], "質問"))

    # 音声用の文字数(max_chars_voice)と、読み上げ向けの指示で答えさせる
    assert gemini.calls[0]["max_chars"] == 120
    assert gemini.calls[0]["voice"] is True
    # 読み上げるのは回答だけ(質問の引用は読まない)。記号や URL は取り除く
    assert tts.calls == [("大事 なのは を見ることです。", 1)]
    assert queue.items == [b"WAV"]
    embed = interaction.followup.send.call_args.kwargs["embed"]
    assert embed.footer.text == "VOICEVOX:テスト"  # 読み上げたときはクレジットを表示
    assert embed.fields == []


def test_感情を指定するとその感情の声と調整で読み上げる(personas):
    tts, queue = FakeTTS(), FakeQueue()
    bot = CharacterBot(make_settings(), personas, FakeGemini(), tts=tts, voice_queue=queue)
    guild = MagicMock()
    speech = (Sentence("やった！", "joy"), Sentence("ふつう。"), Sentence("なぞ。", "unknown"))

    assert asyncio.run(bot.speak_speech(guild, personas[0], speech)) is True

    # joy は声の種類(話者 ID 2)と速さを変える。指定なし・知らない感情は normal(いつもの声)
    assert [speaker for _, speaker in tts.calls] == [2, 1, 1]
    assert tts.adjustments[0].speed == 1.1
    assert tts.adjustments[1].speed == 1.0


def test_起動時に感情ごとの話者IDも確かめる(personas, caplog):
    class Speakers(FakeTTS):
        async def speaker_ids(self):
            return {1}  # 感情 joy の話者 ID 2 がない

    bot = CharacterBot(make_settings(), personas, FakeGemini(), tts=Speakers(), voice_queue=FakeQueue())

    with caplog.at_level(logging.WARNING):
        asyncio.run(bot.check_voice_tools())

    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING and "話者 ID" in r.getMessage()]
    assert len(warnings) == len(personas)  # 各キャラの joy(話者 ID 2)
    assert all("話者 ID 2 が VOICEVOX にありません" in w for w in warnings)


def test_VOICEVOXが使えないときは文字の回答にセリフを添える(personas):
    tts, queue = FakeTTS(available=False), FakeQueue()
    bot = CharacterBot(make_settings(), personas, FakeGemini(answer="回答です。"), tts=tts, voice_queue=queue)
    interaction = voice_interaction()

    asyncio.run(bot.answer(interaction, personas[0], "質問"))

    embed = interaction.followup.send.call_args.kwargs["embed"]
    assert embed.description.endswith("\n\n（普通）回答です。")  # 回答はそのまま
    assert [(f.name, f.value) for f in embed.fields] == [("読み上げ", "（普通）読み上げ不可")]
    assert embed.footer.text is None  # 読み上げていないのでクレジットなし
    assert queue.items == []


def test_ボイスチャンネルにいなければ読み上げない(personas):
    tts, queue = FakeTTS(), FakeQueue()
    bot = CharacterBot(make_settings(), personas, FakeGemini(), tts=tts, voice_queue=queue)

    interaction = run_answer(bot, personas[0])

    assert tts.calls == []
    assert interaction.followup.send.call_args.kwargs["embed"].footer.text is None


def test_ボイスチャンネルに入っていない人が_joinすると案内する(personas):
    bot = CharacterBot(make_settings(), personas, FakeGemini())
    interaction = fake_interaction()
    interaction.user.voice = None
    interaction.response.send_message = AsyncMock()

    asyncio.run(bot.join_voice(interaction))

    message = interaction.response.send_message.call_args.args[0]
    assert "先にボイスチャンネルに入って" in message
    assert interaction.response.send_message.call_args.kwargs["ephemeral"] is True


def test_参加していないときに_leaveすると案内する(personas):
    bot = CharacterBot(make_settings(), personas, FakeGemini())
    interaction = fake_interaction()
    interaction.response.send_message = AsyncMock()

    asyncio.run(bot.leave_voice(interaction))

    assert "参加していません" in interaction.response.send_message.call_args.args[0]


@pytest.mark.parametrize(
    ("connect", "speak", "expected"),
    [(True, True, []), (True, False, ["発言"]), (False, False, ["接続", "発言"])],
)
def test_読み上げに足りない権限(connect, speak, expected):
    from app.bot import missing_voice_permissions

    channel = MagicMock()
    channel.permissions_for.return_value = discord.Permissions(connect=connect, speak=speak)

    assert missing_voice_permissions(channel, MagicMock()) == expected


def test_発言の権限がなければ参加せずに案内する(personas):
    bot = CharacterBot(make_settings(), personas, FakeGemini())
    interaction = fake_interaction()
    interaction.response.send_message = AsyncMock()
    channel = interaction.user.voice.channel
    channel.permissions_for.return_value = discord.Permissions(connect=True, speak=False)
    channel.connect = AsyncMock()

    import shutil as _shutil
    from unittest.mock import patch

    with patch.object(_shutil, "which", return_value="/usr/local/bin/ffmpeg"):
        asyncio.run(bot.join_voice(interaction))

    assert "「発言」の権限がありません" in interaction.response.send_message.call_args.args[0]
    channel.connect.assert_not_called()


# ------------------------------------------------------------
# クールダウン
# ------------------------------------------------------------


class FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def test_クールダウンの間は受け付けない():
    from app.bot import UserCooldown

    clock = FakeClock()
    cooldown = UserCooldown(10, clock=clock)

    assert cooldown.try_start(1) is True
    clock.now += 9.9
    assert cooldown.try_start(1) is False
    assert cooldown.try_start(2) is True  # 別の人は待たなくてよい
    clock.now += 0.1  # 最初の質問から 10 秒たった
    assert cooldown.try_start(1) is True


def test_待たされた質問では待ち時間を延ばさない():
    from app.bot import UserCooldown

    clock = FakeClock()
    cooldown = UserCooldown(10, clock=clock)
    cooldown.try_start(1)
    clock.now += 5
    cooldown.try_start(1)  # 待ってもらった質問
    clock.now += 5

    assert cooldown.try_start(1) is True  # 最初の質問から 10 秒で受け付ける


def test_クールダウン0秒なら待たない():
    from app.bot import UserCooldown

    cooldown = UserCooldown(0, clock=FakeClock())

    assert all(cooldown.try_start(1) for _ in range(3))


def test_連続で質問するとキャラのcooldownセリフを本人にだけ返す(personas):
    gemini = FakeGemini()
    bot = CharacterBot(make_settings(), personas, gemini)

    run_answer(bot, personas[0])  # 1 回目は答える
    interaction = fake_interaction()
    interaction.response.send_message = AsyncMock()
    asyncio.run(bot.answer(interaction, personas[1], "続けて質問"))  # 別のキャラでも同じ人なら待ってもらう

    interaction.response.send_message.assert_awaited_once_with("（普通）少し待って", ephemeral=True)
    interaction.followup.send.assert_not_called()
    assert len(gemini.calls) == 1  # Gemini には 2 回目を問い合わせない


# ------------------------------------------------------------
# キャラの名前とアイコンで送る(Webhook)
# ------------------------------------------------------------


def test_キャラの名前とアイコンで送れたら考え中の表示を消す(personas):
    sender = FakeSender(ok=True)
    bot = CharacterBot(make_settings(), personas, FakeGemini(answer="回答です"), sender=sender)

    interaction = run_answer(bot, personas[1], question="質問")

    [(persona_id, embed)] = sender.sent
    assert persona_id == "bob"
    assert embed.description == "> 山田さん:質問\n\n（普通）回答です"
    assert embed.author.name is None  # 送り主の欄にキャラの名前が出るので、Embed の名前欄は使わない
    assert embed.color == discord.Colour(0x123ABC)
    interaction.delete_original_response.assert_awaited_once()
    interaction.followup.send.assert_not_awaited()  # ボット本体の名前では送らない


def test_キャラの名前で送れないときはボット本体の名前で送る(personas):
    sender = FakeSender(ok=False)
    bot = CharacterBot(make_settings(), personas, FakeGemini(answer="回答です"), sender=sender)

    interaction = run_answer(bot, personas[0])

    embed = interaction.followup.send.call_args.kwargs["embed"]
    assert embed.author.name == "テストalice"  # どのキャラの回答か分かるよう、Embed の名前欄に出す
    interaction.delete_original_response.assert_not_awaited()


def test_考え中の表示を消せなくても落ちない(personas):
    bot = CharacterBot(make_settings(), personas, FakeGemini(), sender=FakeSender(ok=True))
    interaction = fake_interaction()
    interaction.delete_original_response.side_effect = discord.HTTPException(MagicMock(status=500), "失敗")

    asyncio.run(bot.answer(interaction, personas[0], "質問"))  # 例外が外に出なければ成功

    interaction.followup.send.assert_not_awaited()  # 回答は送れているので、二重には送らない


def test_音声モードでもキャラの名前で送りクレジットを載せる(personas):
    sender = FakeSender(ok=True)
    bot = CharacterBot(
        make_settings(), personas, FakeGemini(), tts=FakeTTS(), voice_queue=FakeQueue(), sender=sender
    )

    asyncio.run(bot.answer(voice_interaction(), personas[0], "質問"))

    [(_, embed)] = sender.sent
    assert embed.footer.text == "VOICEVOX:テスト"


def test_履歴を読むときこのボットの送信口のIDを渡す(personas, monkeypatch):
    captured = {}

    async def fake_fetch(channel, bot_user_id, persona_names, settings, webhook_ids=frozenset()):
        captured["webhook_ids"] = webhook_ids
        return []

    monkeypatch.setattr("app.bot.fetch_history", fake_fetch)
    bot = CharacterBot(make_settings(), personas, FakeGemini(), sender=FakeSender(webhook_ids={555}))
    monkeypatch.setattr(CharacterBot, "user", SimpleNamespace(id=999))

    asyncio.run(bot.read_history(MagicMock(), MagicMock()))

    assert captured["webhook_ids"] == {555}


# ------------------------------------------------------------
# 会話の区切り(/history_clear)
# ------------------------------------------------------------


def test_history_clearはチャンネルの全員に見える区切りを置く(personas):
    bot = CharacterBot(make_settings(), personas, FakeGemini())
    interaction = fake_interaction()
    interaction.response.send_message = AsyncMock()

    asyncio.run(bot.clear_history(interaction))

    kwargs = interaction.response.send_message.call_args.kwargs
    assert kwargs["embed"].title == "会話の区切り"
    assert "ephemeral" not in kwargs  # 履歴の目印なので、本人だけの表示にはしない


def test_区切りを置けなくても落ちない(personas):
    bot = CharacterBot(make_settings(), personas, FakeGemini())
    interaction = fake_interaction()
    interaction.response.send_message = AsyncMock(side_effect=discord.HTTPException(MagicMock(status=500), "失敗"))

    asyncio.run(bot.clear_history(interaction))  # 例外が外に出なければ成功


def test_区切りのEmbedのタイトルは履歴で見分ける値と同じ():
    from app.history import CLEAR_MARKER_TITLE

    assert build_clear_marker_embed().title == CLEAR_MARKER_TITLE


# ------------------------------------------------------------
# 全キャラに質問(/askall)
# ------------------------------------------------------------


class FixedOrder:
    """順番を決め打ちにする乱数の偽物(sample で、名前の逆順に並べて返す)。"""

    def sample(self, population, k):
        return sorted(population, key=lambda p: p.id, reverse=True)[:k]


def askall_bot(personas, gemini, sender=None, **kwargs) -> CharacterBot:
    bot = CharacterBot(make_settings(), personas, gemini, sender=sender or FakeSender(ok=True), **kwargs)
    bot.rng = FixedOrder()  # bob → alice の順
    return bot


def test_askallは全キャラが決めた順番で答える(personas):
    gemini = ScriptedGemini(["bobの回答", "aliceの回答"])
    sender = FakeSender(ok=True)
    bot = askall_bot(personas, gemini, sender)
    interaction = fake_interaction()

    asyncio.run(bot.answer_all(interaction, "おすすめの本は？"))

    assert [c["persona"] for c in gemini.calls] == ["bob", "alice"]
    assert [persona_id for persona_id, _ in sender.sent] == ["bob", "alice"]
    interaction.response.defer.assert_awaited_once_with(thinking=True)
    interaction.delete_original_response.assert_awaited_once()  # 「考え中」は 1 回だけ消す


def test_askallの後のキャラは前のキャラの回答を読む(personas):
    gemini = ScriptedGemini(["bobの回答", "aliceの回答"])
    bot = askall_bot(personas, gemini)

    asyncio.run(bot.answer_all(fake_interaction(), "質問"))

    assert "others" not in gemini.calls[0]  # 1 人目には、ほかの回答はない
    assert gemini.calls[1]["others"] == [HistoryLine("テストbob", "bobの回答")]


def test_askallで質問の引用は1人目の回答にだけ載せる(personas):
    sender = FakeSender(ok=True)
    bot = askall_bot(personas, ScriptedGemini(["bobの回答", "aliceの回答"]), sender)

    asyncio.run(bot.answer_all(fake_interaction(), "質問"))

    assert sender.sent[0][1].description == "> 山田さん:質問\n\n（普通）bobの回答"
    assert sender.sent[1][1].description == "（普通）aliceの回答"


def test_askallで回答を得られなかったセリフは次のキャラに渡さない(personas):
    gemini = ScriptedGemini([GeminiRateLimited("429"), "aliceの回答"])
    sender = FakeSender(ok=True)
    bot = askall_bot(personas, gemini, sender)

    asyncio.run(bot.answer_all(fake_interaction(), "質問"))

    assert sender.sent[0][1].description.endswith("混雑中")  # bob はセリフで返す
    assert "others" not in gemini.calls[1]  # alice にはセリフを渡さない


def test_askallでキャラの名前で送れないときはボット本体の名前で全員分送る(personas):
    bot = askall_bot(personas, ScriptedGemini(["bobの回答", "aliceの回答"]), FakeSender(ok=False))
    interaction = fake_interaction()

    asyncio.run(bot.answer_all(interaction, "質問"))

    embeds = [call.kwargs["embed"] for call in interaction.followup.send.call_args_list]
    assert [e.author.name for e in embeds] == ["テストbob", "テストalice"]
    interaction.delete_original_response.assert_not_awaited()


def test_askallは音声モードなら順番に読み上げる(personas):
    tts, queue = FakeTTS(), FakeQueue()
    gemini = ScriptedGemini(["bobの回答", "aliceの回答"])
    bot = askall_bot(personas, gemini, tts=tts, voice_queue=queue)

    asyncio.run(bot.answer_all(voice_interaction(), "質問"))

    assert [text for text, _ in tts.calls] == ["bobの回答", "aliceの回答"]
    assert [c["max_chars"] for c in gemini.calls] == [120, 120]  # 音声用の文字数


def test_askallはクールダウンを1回の質問として数える(personas):
    bot = askall_bot(personas, ScriptedGemini(["1", "2"]))
    first, second = fake_interaction(), fake_interaction()
    second.response.send_message = AsyncMock()

    asyncio.run(bot.answer_all(first, "質問"))
    asyncio.run(bot.answer_all(second, "質問"))

    # 2 回目は、その回の 1 人目(bob)の cooldown セリフを本人にだけ返す
    second.response.send_message.assert_awaited_once_with("（普通）少し待って", ephemeral=True)
    second.response.defer.assert_not_awaited()


def test_askallの順番は全キャラの並べ替え(personas):
    bot = CharacterBot(make_settings(), personas, FakeGemini())

    for _ in range(20):
        order = bot.rng.sample(bot.personas, len(bot.personas))
        assert sorted(p.id for p in order) == ["alice", "bob"]


# ------------------------------------------------------------
# キャラ同士の会話(/talk)
# ------------------------------------------------------------


def test_talkはキャラが交互に決めた数だけ話す(personas):
    gemini = ScriptedGemini(["b1", "a1", "b2", "a2"])
    sender = FakeSender(ok=True)
    bot = askall_bot(personas, gemini, sender)  # bob → alice の順
    interaction = fake_interaction()

    asyncio.run(bot.answer_talk(interaction, "休日の過ごし方", 4))

    assert [c["persona"] for c in gemini.calls] == ["bob", "alice", "bob", "alice"]
    assert [c["turn"] for c in gemini.calls] == [(0, 4), (1, 4), (2, 4), (3, 4)]
    assert gemini.calls[0]["partners"] == ["テストalice"]  # 自分以外の参加者
    assert [persona_id for persona_id, _ in sender.sent] == ["bob", "alice", "bob", "alice"]
    interaction.delete_original_response.assert_awaited_once()


def test_talkの各キャラはそれまでの発言を読む(personas):
    gemini = ScriptedGemini(["b1", "a1", "b2"])
    bot = askall_bot(personas, gemini)

    asyncio.run(bot.answer_talk(fake_interaction(), "お題", 3))

    assert gemini.calls[0]["transcript"] == []
    assert gemini.calls[2]["transcript"] == [HistoryLine("テストbob", "b1"), HistoryLine("テストalice", "a1")]


def test_talkのお題は1発言目にだけ引用で載せる(personas):
    sender = FakeSender(ok=True)
    bot = askall_bot(personas, ScriptedGemini(["b1", "a1"]), sender)

    asyncio.run(bot.answer_talk(fake_interaction(), "休日の過ごし方", 2))

    assert sender.sent[0][1].description == "> 山田さん:お題:休日の過ごし方\n\n（普通）b1"
    assert sender.sent[1][1].description == "（普通）a1"


def test_talkで1発言の文字数は設定の値(personas):
    gemini = ScriptedGemini(["b1", "a1"])
    bot = askall_bot(personas, gemini)

    asyncio.run(bot.answer_talk(fake_interaction(), "お題", 2))

    assert [c["max_chars"] for c in gemini.calls] == [bot.settings.talk.max_chars_per_turn] * 2


def test_talkの音声モードでは短いほうの文字数にして順番に読み上げる(personas):
    tts, queue = FakeTTS(), FakeQueue()
    gemini = ScriptedGemini(["b1", "a1"])
    bot = askall_bot(personas, gemini, tts=tts, voice_queue=queue)

    asyncio.run(bot.answer_talk(voice_interaction(), "お題", 2))

    # 設定の 150 文字より、キャラの max_chars_voice(120)のほうが短い
    assert [c["max_chars"] for c in gemini.calls] == [120, 120]
    assert [c["voice"] for c in gemini.calls] == [True, True]
    assert [text for text, _ in tts.calls] == ["b1", "a1"]


def test_talkで発言を得られなかったらセリフを送って会話を終える(personas):
    gemini = ScriptedGemini(["b1", GeminiRateLimited("429"), "使われない"])
    sender = FakeSender(ok=True)
    bot = askall_bot(personas, gemini, sender)

    asyncio.run(bot.answer_talk(fake_interaction(), "お題", 4))

    assert len(gemini.calls) == 2  # 3 発言目からは問い合わせない
    assert sender.sent[1][1].description == "（普通）混雑中"  # alice の rate_limited セリフ


def test_talkはクールダウンを1回として数える(personas):
    bot = askall_bot(personas, ScriptedGemini(["b1", "a1"]))
    first, second = fake_interaction(), fake_interaction()
    second.response.send_message = AsyncMock()

    asyncio.run(bot.answer_talk(first, "お題", 2))
    asyncio.run(bot.answer_talk(second, "お題", 2))

    second.response.send_message.assert_awaited_once_with("（普通）少し待って", ephemeral=True)


def test_talkはキャラが1人だけなら案内して何もしない(personas):
    gemini = FakeGemini()
    bot = CharacterBot(make_settings(), personas[:1], gemini, sender=FakeSender())
    interaction = fake_interaction()
    interaction.response.send_message = AsyncMock()

    asyncio.run(bot.answer_talk(interaction, "お題", 4))

    assert interaction.response.send_message.call_args.kwargs == {"ephemeral": True}
    assert gemini.calls == []


def test_talkコマンドの引数(personas):
    bot = CharacterBot(make_settings(dev_guild_id=0), personas, FakeGemini())

    options = bot.tree.get_command("talk").to_dict(bot.tree)["options"]

    topic, turns = options
    assert topic["name"] == "topic" and topic["required"] is True
    assert turns["name"] == "turns" and turns["required"] is False  # 省略できる
    assert turns["min_value"] == 2
    assert turns["max_value"] == bot.settings.talk.max_turns


# ------------------------------------------------------------
# 文ごとの感情(段階 12)
# ------------------------------------------------------------

TWO_SENTENCES = (Sentence("高さは3776mです。"), Sentence("登ってみたいですね。", "joy"))


def sent_descriptions(interaction: MagicMock) -> list[str]:
    """ボット本体の名前で送った(返答・フォローアップ)メッセージの本文を、送った順に返す。"""
    return [c.kwargs["embed"].description for c in interaction.followup.send.call_args_list]


def test_回答は1文ずつ別のメッセージで送り先頭に感情名を付ける(personas):
    sender = FakeSender(ok=True)
    bot = CharacterBot(make_settings(), personas, FakeGemini(answer=TWO_SENTENCES), sender=sender)

    interaction = run_answer(bot, personas[0], question="富士山は？")

    # 質問の引用は最初の文にだけ載せる
    assert [embed.description for _, embed in sender.sent] == [
        "> 山田さん:富士山は？\n\n（普通）高さは3776mです。",
        "（喜び）登ってみたいですね。",
    ]
    interaction.delete_original_response.assert_awaited_once()  # 「考え中」は 1 回だけ消す


def test_クレジットと読み上げできないセリフは最後の文に付ける(personas):
    sender = FakeSender(ok=True)
    bot = CharacterBot(make_settings(), personas, FakeGemini(answer=TWO_SENTENCES), tts=FakeTTS(), voice_queue=FakeQueue(), sender=sender)
    asyncio.run(bot.answer(voice_interaction(), personas[0], "質問"))
    first, last = [embed for _, embed in sender.sent]
    assert first.footer.text is None
    assert last.footer.text == "VOICEVOX:テスト"

    sender = FakeSender(ok=True)
    bot = CharacterBot(make_settings(), personas, FakeGemini(answer=TWO_SENTENCES), tts=FakeTTS(available=False), voice_queue=FakeQueue(), sender=sender)
    asyncio.run(bot.answer(voice_interaction(), personas[0], "質問"))
    first, last = [embed for _, embed in sender.sent]
    assert first.fields == []
    assert [(f.name, f.value) for f in last.fields] == [("読み上げ", "（普通）読み上げ不可")]


def test_キャラの名前で送れないときは1件目を返答_2件目からをフォローアップで送る(personas):
    sender = FakeSender(ok=False)
    bot = CharacterBot(make_settings(), personas, FakeGemini(answer=TWO_SENTENCES), sender=sender)

    interaction = run_answer(bot, personas[0], question="富士山は？")

    # defer のあとの 1 件目の followup.send は「考え中」を置き換える返答、2 件目からは追加のメッセージになる
    assert sent_descriptions(interaction) == ["> 山田さん:富士山は？\n\n（普通）高さは3776mです。", "（喜び）登ってみたいですね。"]
    assert all(c.kwargs["embed"].author.name == "テストalice" for c in interaction.followup.send.call_args_list)
    interaction.delete_original_response.assert_not_awaited()


def test_途中でキャラの名前で送れなくなったら残りはボット本体の名前で送る(personas):
    class FailAfterFirst(FakeSender):
        async def send(self, channel, guild, persona, embed):
            await super().send(channel, guild, persona, embed)
            return len(self.sent) == 1

    sender = FailAfterFirst()
    three = TWO_SENTENCES + (Sentence("以上です。"),)
    bot = CharacterBot(make_settings(), personas, FakeGemini(answer=three), sender=sender)

    interaction = run_answer(bot, personas[0])

    assert len(sender.sent) == 2  # 2 文目で失敗したら、それ以降は Webhook を試さない
    assert sent_descriptions(interaction) == ["（喜び）登ってみたいですね。", "（普通）以上です。"]


def test_1キャラ分の文の途中にほかの回答が割り込まない(personas):
    class SlowSender(FakeSender):
        async def send(self, channel, guild, persona, embed):
            await asyncio.sleep(0)  # 送るたびにほかの処理に順番を譲る
            return await super().send(channel, guild, persona, embed)

    sender = SlowSender(ok=True)
    gemini = FakeGemini(answer=TWO_SENTENCES)
    bot = CharacterBot(make_settings(), personas, gemini, sender=sender)
    bot.cooldown.seconds = 0
    alice, bob = personas

    async def both():
        a, b = fake_interaction(), fake_interaction()
        b.channel = a.channel  # 同じチャンネル
        await asyncio.gather(bot.answer(a, alice, "質問1"), bot.answer(b, bob, "質問2"))

    asyncio.run(both())

    who = [persona_id for persona_id, _ in sender.sent]
    assert who in (["alice", "alice", "bob", "bob"], ["bob", "bob", "alice", "alice"])


def test_読み上げは文ごとにその感情の声で_感情名は読まない(personas):
    tts, queue = FakeTTS(), FakeQueue()
    bot = CharacterBot(make_settings(), personas, FakeGemini(answer=TWO_SENTENCES), tts=tts, voice_queue=queue)

    asyncio.run(bot.answer(voice_interaction(), personas[0], "富士山は？"))

    # joy は話者 ID 2・速さ 1.1(テスト用のキャラの設定)
    assert tts.calls == [("高さは3776mです。", 1), ("登ってみたいですね。", 2)]
    assert tts.adjustments[1].speed == 1.1
    assert queue.items == [b"WAV", b"WAV"]


def test_設定がオンなら読み上げた文と読み方をログに出す(personas, caplog):
    bot = CharacterBot(make_settings(log_readings=True), personas, FakeGemini(), tts=FakeTTS(), voice_queue=FakeQueue())
    # 読み方の置き換え([readings])があっても、ログには元の文を出す(どの言葉を読み違えたか見つけやすいように)
    bot.readings = {"3776m": "さんぜんななひゃくななじゅうろくメートル"}

    with caplog.at_level(logging.INFO):
        assert asyncio.run(bot.speak_speech(MagicMock(), personas[0], TWO_SENTENCES)) is True

    persona = personas[0]
    lines = [r.getMessage() for r in caplog.records if r.getMessage().startswith("読み方 ")]
    assert lines == [
        f"読み方 {persona.display_name}({persona.emotion('normal').label}):"
        "「高さは3776mです。」→ ヨミ(高さはさんぜんななひゃくななじゅうろくメートルです。)",
        f"読み方 {persona.display_name}({persona.emotion('joy').label}):「登ってみたいですね。」→ ヨミ(登ってみたいですね。)",
    ]


def test_設定がオフなら読み方をログに出さない(personas, caplog):
    bot = CharacterBot(make_settings(log_readings=False), personas, FakeGemini(), tts=FakeTTS(), voice_queue=FakeQueue())

    with caplog.at_level(logging.INFO):
        asyncio.run(bot.speak_speech(MagicMock(), personas[0], TWO_SENTENCES))

    # 回答の本文がログに残らないように
    assert "読み方" not in caplog.text
    assert "3776m" not in caplog.text


def test_途中の文で読み上げできなければ1文も並べない(personas):
    class FailSecond(FakeTTS):
        async def synthesize(self, text, speaker_id, adjustment=None):
            if self.calls:
                self.available = False
            return await super().synthesize(text, speaker_id, adjustment)

    queue = FakeQueue()
    bot = CharacterBot(make_settings(), personas, FakeGemini(), tts=FailSecond(), voice_queue=queue)

    assert asyncio.run(bot.speak_speech(MagicMock(), personas[0], TWO_SENTENCES)) is False
    assert queue.items == []  # 中途半端に読み上げない


def test_askallでほかのキャラには感情名を付けずに渡す(personas):
    gemini = ScriptedGemini([TWO_SENTENCES, "aliceの回答"])
    bot = askall_bot(personas, gemini)

    asyncio.run(bot.answer_all(fake_interaction(), "質問"))

    assert gemini.calls[1]["others"] == [HistoryLine("テストbob", "高さは3776mです。登ってみたいですね。")]


def test_固定のセリフも文ごとの感情で表示し読み上げる(personas_dir, make_persona):
    make_persona(
        "alice",
        change={
            "messages": {
                "rate_limited": [{"emotion": "joy", "text": "混んでる。"}, {"emotion": "normal", "text": "待ってね。"}],
                "error": "エラー",
                "tts_unavailable": "読み上げ不可",
                "cooldown": "少し待って",
            }
        },
    )
    alice = load_personas(personas_dir).personas[0]
    tts, queue = FakeTTS(), FakeQueue()
    bot = CharacterBot(make_settings(), [alice], FakeGemini(error=GeminiRateLimited("429")), tts=tts, voice_queue=queue)
    interaction = voice_interaction()

    asyncio.run(bot.answer(interaction, alice, "質問"))

    assert sent_descriptions(interaction) == ["> 山田さん:質問\n\n（喜び）混んでる。", "（普通）待ってね。"]
    assert tts.calls == [("混んでる。", 2), ("待ってね。", 1)]


# ------------------------------------------------------------
# ほかのキャラの呼び方・読み上げの読み方
# ------------------------------------------------------------


@pytest.fixture
def named_personas(personas_dir, make_persona):
    make_persona("alice", change={"call_names": {"bob": "ボブ殿", "carol": "いない人"}})
    make_persona("bob", change={"readings": {"亜利寿": "ありす"}})
    return load_personas(personas_dir).personas


def test_ほかのキャラの呼び方を表示名で渡す(named_personas):
    alice, bob = named_personas
    gemini = FakeGemini()
    bot = CharacterBot(make_settings(), named_personas, gemini)

    assert bot.call_names_for(alice) == {"テストbob": "ボブ殿"}  # いないキャラは渡さない
    assert bot.call_names_for(bob) == {}
    run_answer(bot, alice)
    assert gemini.calls[0]["call_names"] == {"テストbob": "ボブ殿"}


def test_talkでもほかのキャラの呼び方を渡す(named_personas):
    gemini = ScriptedGemini(["b1", "a1"])
    bot = askall_bot(named_personas, gemini)

    asyncio.run(bot.answer_talk(fake_interaction(), "お題", 2))

    assert [c["call_names"] for c in gemini.calls] == [{}, {"テストbob": "ボブ殿"}]  # bob → alice の順


def test_読み上げではどのキャラの読み方も使う(named_personas):
    alice = named_personas[0]
    tts = FakeTTS()
    bot = CharacterBot(make_settings(), named_personas, FakeGemini(), tts=tts, voice_queue=FakeQueue())

    asyncio.run(bot.speak_speech(MagicMock(), alice, (Sentence("亜利寿です。"),)))

    assert tts.calls == [("ありすです。", 1)]  # bob の persona.toml に書いた読み方を、alice が話すときも使う


# ------------------------------------------------------------
# 次のキャラの回答作りを、前のキャラの送信と重ねて進める
# ------------------------------------------------------------


class CountingSender(FakeSender):
    """送るたびに、その時点で Gemini に何回問い合わせていたかを記録する。"""

    def __init__(self, gemini) -> None:
        super().__init__(ok=True)
        self.gemini = gemini
        self.calls_at_send: list[int] = []

    async def send(self, channel, guild, persona, embed):
        await asyncio.sleep(0)  # 送っている間に、ほかの処理(次の回答作り)に順番を譲る
        self.calls_at_send.append(len(self.gemini.calls))
        return await super().send(channel, guild, persona, embed)


def test_askallは前のキャラを送っている間に次のキャラの回答を作り始める(personas):
    gemini = ScriptedGemini(["bobの回答", "aliceの回答"])
    sender = CountingSender(gemini)
    bot = askall_bot(personas, gemini, sender)

    asyncio.run(bot.answer_all(fake_interaction(), "質問"))

    # bob(1 人目)の回答を送っている時点で、alice(2 人目)への問い合わせはもう始まっている
    assert sender.calls_at_send[0] == 2
    assert gemini.calls[1]["others"] == [HistoryLine("テストbob", "bobの回答")]  # 前のキャラの回答は読んでいる


def test_talkは前の発言を送っている間に次の発言を作り始める(personas):
    gemini = ScriptedGemini(["b1", "a1", "b2"])
    sender = CountingSender(gemini)
    bot = askall_bot(personas, gemini, sender)

    asyncio.run(bot.answer_talk(fake_interaction(), "お題", 3))

    assert sender.calls_at_send == [2, 3, 3]  # 1・2 発言目を送る時点で、次の発言の問い合わせが始まっている
    assert gemini.calls[2]["transcript"] == [HistoryLine("テストbob", "b1"), HistoryLine("テストalice", "a1")]


def test_送信中に想定外のエラーが起きたら作りかけの回答を止める(personas):
    class BrokenSender(FakeSender):
        async def send(self, channel, guild, persona, embed):
            await asyncio.sleep(0)  # 次の発言作りが始まるのを待ってから
            raise RuntimeError("想定外")

    class WaitingGemini(ScriptedGemini):
        """2 回目の問い合わせは返事を待ち続ける。止められたら記録する。"""

        stopped = False

        async def talk(self, persona, *args, **kwargs):
            if self.calls:
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    WaitingGemini.stopped = True
                    raise
            return await super().talk(persona, *args, **kwargs)

    bot = askall_bot(personas, WaitingGemini(["b1"]), BrokenSender())

    async def run():
        with pytest.raises(RuntimeError):
            await bot.answer_talk(fake_interaction(), "お題", 2)
        await asyncio.sleep(0)  # 止める知らせが届くのを待つ
        # asyncio.run は終わるときに残ったタスクを止めるので、その前(ここ)で確かめる
        return WaitingGemini.stopped

    assert asyncio.run(run())  # 裏で作りかけだった次の発言は、ボットが止めている

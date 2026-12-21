"""
Discord とのやり取り(ログイン、スラッシュコマンド)。

- キャラごとの質問コマンド(/ask_○○)を、persona.toml の内容から自動で作って登録する。
- /characters で、話せるキャラの一覧を表示する。
- /join でボイスチャンネルに参加し、/leave で退出する。
- /history_clear で「会話の区切り」を置き、それより前のメッセージを履歴として読まないようにする。
- /askall で、1 つの質問に全キャラが答える(順番は毎回ランダム。後のキャラは前のキャラの回答を読む)。
- /talk で、お題についてキャラ同士が交互に話す(話し始めるキャラは毎回ランダム)。

質問には Gemini で作った回答を、キャラの名前・色の Embed で返す。
回答は文ごとに感情が付いている(段階 12)。各文の先頭に「（喜び）」のような感情名を付けて表示し、
読み上げでは感情名は読まず、文ごとにその感情の声で読む。
回答は 1 文ずつ別のメッセージで送る(段階 13)。1 キャラ分の文は、ほかの文が割り込まないよう続けて送る。
送り主はキャラの名前とアイコンにする(Webhook を使う。webhook_sender.py)。使えないときはボット本体の名前で送る。
Gemini が使えないときは、キャラのセリフ(persona.toml の [messages])で返す。
ボイスチャンネルにいるときは「音声モード」:短めに答えさせ、キャラの声で読み上げる。

このファイルには、キャラ固有の言葉(口調やセリフ)を書かないこと。
キャラが話す言葉は、すべて persona.toml から読む。
"""

# 注意:このファイルでは「from __future__ import annotations」を使わない。
# 質問コマンドの引数の型(文字数の上限つき)を、設定の値を使ってその場で作るため。
# (あの書き方をすると型が文字列のまま扱われ、設定の値を見つけられなくなる)

import asyncio
import logging
import random
import shutil
import time
from collections.abc import Awaitable, Callable
from typing import Optional

import discord
from discord import app_commands

from app.config import Settings
from app.gemini_client import GeminiClient, GeminiError, GeminiRateLimited
from app.history import CLEAR_MARKER_TITLE, HistoryLine, fetch_history, format_emotion_line, format_question_quote
from app.persona import Persona, Speech, speech_text
from app.tts import TTSUnavailable, VoicevoxClient, apply_readings, clean_for_speech
from app.voice_queue import VoiceQueue
from app.webhook_sender import WebhookSender

log = logging.getLogger(__name__)

# Discord の決まり:Embed の本文は 4096 文字まで
EMBED_DESCRIPTION_MAX = 4096

# 回答の中に @everyone やユーザーへのメンションがあっても、通知を飛ばさないための設定
NO_MENTIONS = discord.AllowedMentions.none()


# ------------------------------------------------------------
# 回答の Embed を作る部品(Discord に接続しなくても動くので、テストしやすい)
# ------------------------------------------------------------


def build_answer_body(asker_name: str, question: str | None, answer: str) -> str:
    """
    Embed の本文(質問の引用 + 空行 + 回答)を作る。
    スラッシュコマンドの質問文はチャンネルの履歴に残らないので、回答に載せておく
    (履歴を読むときは、history.py がここから質問を取り出す)。
    question が None なら回答だけにする(/askall の 2 人目から。質問は 1 人目の回答に載っているため)。
    Embed の本文は 4096 文字までなので、入りきらないときは質問の引用のほうを短くする
    (回答はキャラの言葉なので、できるだけ削らない)。
    """
    if question is None:
        return answer[:EMBED_DESCRIPTION_MAX]
    separator = "\n\n"
    quote = format_question_quote(asker_name, question)
    room = EMBED_DESCRIPTION_MAX - len(answer) - len(separator)
    if len(quote) > room:
        quote = quote[: max(room - 1, 0)] + "…"
    return (quote + separator + answer)[:EMBED_DESCRIPTION_MAX]


def format_speech(persona: Persona, speech: Speech) -> str:
    """
    キャラの発言(文と感情の組の並び)を、表示用の文章にする。1 文ずつ改行し、先頭に感情名を付ける。例:
        （普通）高さは3776mです。
        （喜び）一度は登ってみたいですね。
    """
    return "\n".join(format_emotion_line(persona.emotion(s.emotion).label, s.text) for s in speech)


def avatar_attachment_name(persona: Persona) -> str | None:
    """
    アイコン画像を添付するときのファイル名。
    「attachment://ファイル名」で参照するとき、日本語などのファイル名だと表示されないことがあるため、
    元の名前にかかわらず「avatar.png」のような英字の名前にそろえる。
    """
    if persona.avatar_path is None:
        return None
    return "avatar" + persona.avatar_path.suffix.lower()


def build_answer_embed(
    persona: Persona,
    asker_name: str,
    question: str | None,
    answer: str,
    credit: str | None = None,
    notice: str | None = None,
    show_author: bool = True,
) -> tuple[discord.Embed, discord.File | None]:
    """
    キャラの回答の Embed を作る。
    credit … 読み上げたときのクレジット(フッターに表示する)
    notice … 読み上げできなかったときのキャラのセリフ(本文とは別の欄に表示する)
    show_author … 名前欄にキャラの表示名とアイコンを出すか。
                  キャラの名前とアイコンで送る(Webhook)ときは、送り主の欄に同じものが出るので出さない
    戻り値:(Embed, アイコン画像の添付ファイル または None)
    """
    embed = discord.Embed(
        description=build_answer_body(asker_name, question, answer),
        color=persona.embed_color,
    )
    file = None
    attachment_name = avatar_attachment_name(persona)
    if show_author:
        if persona.avatar_path is not None and attachment_name is not None:
            # アイコン画像はパソコンの中のファイルなので、メッセージに添付して、その添付ファイルを参照する
            file = discord.File(persona.avatar_path, filename=attachment_name)
            embed.set_author(name=persona.display_name, icon_url=f"attachment://{attachment_name}")
        else:
            embed.set_author(name=persona.display_name)
    if notice:
        # 本文とは別の欄に出す(本文に混ぜると、履歴を読むときに回答の一部として扱われてしまうため)
        embed.add_field(name="読み上げ", value=notice, inline=False)
    if credit:
        embed.set_footer(text=credit)
    return embed, file


def build_clear_marker_embed() -> discord.Embed:
    """
    /history_clear で置く「会話の区切り」の Embed。
    キャラの言葉ではない(ボットの機能の案内)ので、コードに書いてよい文言。
    履歴を読むとき、このタイトルで区切りを見分ける(history.py の CLEAR_MARKER_TITLE)。
    """
    return discord.Embed(
        title=CLEAR_MARKER_TITLE,
        description="ここから新しい会話です。これより前のメッセージは、キャラが会話の流れとして読まなくなります(メッセージは消えていません)。",
    )


def build_characters_embed(personas: list[Persona]) -> discord.Embed:
    """/characters で表示する、キャラ一覧の Embed を作る。"""
    embed = discord.Embed(title="話せるキャラ")
    for persona in personas:
        embed.add_field(
            name=f"{persona.display_name}  /{persona.command_name}",
            value=persona.introduction,
            inline=False,
        )
    # 読み上げ音声のクレジット(VOICEVOX の利用規約で表記が求められているため)
    credits = list(dict.fromkeys(p.voice.credit_name for p in personas))  # 重複を除き、順番は保つ
    embed.set_footer(text="読み上げ音声:" + "、".join(credits))
    return embed


# ------------------------------------------------------------
# クールダウン(同じ人の連続質問を少し待ってもらう)
# ------------------------------------------------------------


class UserCooldown:
    """
    1 人あたりのクールダウン。Gemini の無料枠は回数の制限が厳しいので、連打ですぐ上限にならないようにする。
    キャラを変えても同じ人なら数える(どのキャラに聞いても Gemini の回数は同じように減るため)。
    """

    def __init__(self, seconds: float, clock: Callable[[], float] = time.monotonic) -> None:
        """clock はテストで時間を進めるためのもの。普段は指定しない。"""
        self.seconds = seconds
        self._clock = clock
        self._last: dict[int, float] = {}  # ユーザー ID → 最後に受け付けた時刻

    def try_start(self, user_id: int) -> bool:
        """質問を受け付けてよければ True を返して時刻を記録する。待ってほしいときは False。"""
        if self.seconds <= 0:
            return True  # 0 秒なら「クールダウンなし」
        now = self._clock()
        last = self._last.get(user_id)
        if last is not None and now - last < self.seconds:
            return False
        self._last[user_id] = now
        if len(self._last) > 1000:
            # 記録がたまり続けないよう、クールダウンが終わった人の分を消す
            self._last = {uid: t for uid, t in self._last.items() if now - t < self.seconds}
        return True


# ------------------------------------------------------------
# ボット本体
# ------------------------------------------------------------


class CharacterBot(discord.Client):
    def __init__(
        self,
        settings: Settings,
        personas: list[Persona],
        gemini: GeminiClient,
        tts: VoicevoxClient | None = None,
        voice_queue: VoiceQueue | None = None,
        sender: WebhookSender | None = None,
    ) -> None:
        """tts・voice_queue・sender はテストで偽物を差し込むためのもの。普段は指定しない。"""
        intents = discord.Intents.default()
        # 段階 4 で、チャンネルの過去のメッセージの本文を読むために必要。
        # Developer Portal の「MESSAGE CONTENT INTENT」も ON にしておく(OFF だと起動時にエラーになる)
        intents.message_content = True
        super().__init__(intents=intents, allowed_mentions=NO_MENTIONS)

        self.settings = settings
        self.personas = personas
        self.gemini = gemini
        self.tts = tts if tts is not None else VoicevoxClient(settings.voicevox)
        self.voice_queue = voice_queue if voice_queue is not None else VoiceQueue()
        self.sender = sender if sender is not None else WebhookSender()
        self.cooldown = UserCooldown(settings.limits.user_cooldown_seconds)
        # 読み上げのときの読み方。どのキャラが話すときにも使うので、全キャラ分をまとめておく
        self.readings = {word: reading for p in personas for word, reading in p.readings.items()}
        # チャンネルごとの「送信中の鍵」。1 キャラ分の文を送っている間に、ほかの回答の文が割り込まないようにする
        self._send_locks: dict[int, asyncio.Lock] = {}
        # /askall の順番を決めるための乱数(テストでは順番を決め打ちにするため差し替える)
        self.rng = random.Random()
        # スラッシュコマンドをまとめて管理する入れ物
        self.tree = app_commands.CommandTree(self)
        self._add_commands()

    # --- コマンドの登録先 ---

    def command_guild(self) -> discord.Object | None:
        """
        コマンドを登録するサーバー。
        .env の DEV_GUILD_ID が 0 でなければそのサーバーだけ(すぐ反映される)、
        0 なら None(全サーバー向け。反映まで時間がかかることがある)。
        """
        guild_id = self.settings.bot.dev_guild_id
        return discord.Object(id=guild_id) if guild_id else None

    def _add_commands(self) -> None:
        guild = self.command_guild()
        self.tree.add_command(self._make_characters_command(), guild=guild)
        self.tree.add_command(self._make_join_command(), guild=guild)
        self.tree.add_command(self._make_leave_command(), guild=guild)
        self.tree.add_command(self._make_history_clear_command(), guild=guild)
        self.tree.add_command(self._make_askall_command(), guild=guild)
        self.tree.add_command(self._make_talk_command(), guild=guild)
        for persona in self.personas:
            self.tree.add_command(self._make_ask_command(persona), guild=guild)

    # --- コマンドを作る ---

    def _make_characters_command(self) -> app_commands.Command:
        async def characters(interaction: discord.Interaction) -> None:
            # ephemeral=True … 打った本人にだけ見える表示にする。
            # チャンネルに一覧が残ると、段階 4 で履歴を読むときに会話と関係ない文が混ざるため
            await interaction.response.send_message(embed=build_characters_embed(self.personas), ephemeral=True)

        return app_commands.Command(
            name="characters",
            description="話せるキャラの一覧を表示します",
            callback=characters,
        )

    def _make_join_command(self) -> app_commands.Command:
        async def join(interaction: discord.Interaction) -> None:
            await self.join_voice(interaction)

        return app_commands.Command(
            name="join",
            description="あなたがいるボイスチャンネルに参加して、回答を読み上げます",
            callback=join,
        )

    def _make_leave_command(self) -> app_commands.Command:
        async def leave(interaction: discord.Interaction) -> None:
            await self.leave_voice(interaction)

        return app_commands.Command(
            name="leave",
            description="ボイスチャンネルから退出します",
            callback=leave,
        )

    def _make_history_clear_command(self) -> app_commands.Command:
        async def history_clear(interaction: discord.Interaction) -> None:
            await self.clear_history(interaction)

        return app_commands.Command(
            name="history_clear",
            description="会話の区切りを置き、それより前のメッセージをキャラが読まないようにします",
            callback=history_clear,
        )

    def _make_askall_command(self) -> app_commands.Command:
        max_chars = self.settings.limits.max_question_chars

        @app_commands.describe(question=f"聞きたいこと({max_chars} 文字まで)")
        async def askall(
            interaction: discord.Interaction,
            question: app_commands.Range[str, 1, max_chars],
        ) -> None:
            await self.answer_all(interaction, question)

        return app_commands.Command(
            name="askall",
            description="全キャラが順番に答えます(順番は毎回ランダム。後のキャラは前の回答を踏まえます)",
            callback=askall,
        )

    def _make_talk_command(self) -> app_commands.Command:
        max_chars = self.settings.limits.max_question_chars
        talk_settings = self.settings.talk

        @app_commands.describe(
            topic=f"話してほしいお題({max_chars} 文字まで)",
            turns=f"発言の数(2〜{talk_settings.max_turns})。省略すると {talk_settings.default_turns}",
        )
        async def talk(
            interaction: discord.Interaction,
            topic: app_commands.Range[str, 1, max_chars],
            # Optional … 省略できる引数。省略したときは None になる
            turns: Optional[app_commands.Range[int, 2, talk_settings.max_turns]] = None,
        ) -> None:
            await self.answer_talk(interaction, topic, turns or talk_settings.default_turns)

        return app_commands.Command(
            name="talk",
            description="お題について、キャラ同士が交互に話します(話し始めるキャラは毎回ランダム)",
            callback=talk,
        )

    def _make_ask_command(self, persona: Persona) -> app_commands.Command:
        """1 人のキャラ用の質問コマンドを作る。キャラの数だけ呼ばれる。"""
        max_chars = self.settings.limits.max_question_chars

        @app_commands.describe(question=f"聞きたいこと({max_chars} 文字まで)")
        async def ask(
            interaction: discord.Interaction,
            # Range[str, 1, max_chars] … 1〜max_chars 文字の文字列。長すぎる質問は Discord の入力欄で止まる
            question: app_commands.Range[str, 1, max_chars],
        ) -> None:
            await self.answer(interaction, persona, question)

        return app_commands.Command(
            name=persona.command_name,
            description=persona.command_description,
            callback=ask,
        )

    # --- 質問への返事 ---

    async def answer(self, interaction: discord.Interaction, persona: Persona, question: str) -> None:
        """
        質問に答える。どんなエラーが起きてもボットは落とさず、ログに記録する。
        """
        # 同じ人が続けて質問したら、Gemini には問い合わせず、キャラの cooldown セリフで待ってもらう。
        # 本人にだけ見える表示にする(チャンネルに残ると、履歴に会話と関係ない文が混ざるため)
        if not self.cooldown.try_start(interaction.user.id):
            log.info("/%s:クールダウン中なので、キャラの cooldown セリフで返します(質問者 ID: %s)",
                     persona.command_name, interaction.user.id)
            try:
                await interaction.response.send_message(format_speech(persona, persona.messages.cooldown), ephemeral=True)
            except discord.HTTPException:
                log.exception("/%s のクールダウンのセリフを送れませんでした", persona.command_name)
            return

        # Discord は 3 秒以内に返事をしないと失敗扱いにするので、まず「考え中」の表示を出しておく。
        # (Gemini の回答には数秒〜十数秒かかるため)
        try:
            await interaction.response.defer(thinking=True)
        except discord.HTTPException:
            log.exception("/%s の「考え中」表示を出せませんでした", persona.command_name)
            return

        asker_name = interaction.user.display_name
        guild = interaction.guild
        # ボイスチャンネルにいるときは音声モード:読み上げ用の短い文字数で答えさせる
        voice_mode = is_in_voice(guild)
        max_chars = persona.max_chars_voice if voice_mode else persona.max_chars_text

        history = await self.read_history(interaction.channel, guild)
        speech, _ = await self.make_answer(
            persona, asker_name, question, history, max_chars=max_chars, voice=voice_mode
        )
        credit, notice = await self.speak_if_in_voice(guild, persona, speech, voice_mode)
        if await self.send_speech(interaction, persona, asker_name, question, speech, credit, notice):
            log.info("/%s の返事を送りました(質問者 ID: %s)", persona.command_name, interaction.user.id)

    async def answer_all(self, interaction: discord.Interaction, question: str) -> None:
        """
        /askall:全キャラが 1 人ずつ答える。どんなエラーが起きてもボットは落とさない。
        - 順番は毎回ランダム(決まった順番にしないため)。
        - 2 人目からは、同じ質問に先に答えたキャラの回答を読んで答える。
        - Gemini への問い合わせはキャラの人数分になるが、クールダウンは 1 回の質問として数える。
        - 次のキャラの回答作りは、前のキャラの回答が届いたらすぐ始め、前のキャラの読み上げの準備・送信と同時に進める。
        """
        order = self.rng.sample(self.personas, len(self.personas))
        if not self.cooldown.try_start(interaction.user.id):
            # 待ってもらうセリフも、その回の 1 人目のキャラに言わせる(キャラの言葉はコードに書かないため)
            log.info("/askall:クールダウン中なので、キャラの cooldown セリフで返します(質問者 ID: %s)", interaction.user.id)
            try:
                await interaction.response.send_message(format_speech(order[0], order[0].messages.cooldown), ephemeral=True)
            except discord.HTTPException:
                log.exception("/askall のクールダウンのセリフを送れませんでした")
            return

        try:
            await interaction.response.defer(thinking=True)
        except discord.HTTPException:
            log.exception("/askall の「考え中」表示を出せませんでした")
            return

        asker_name = interaction.user.display_name
        guild = interaction.guild
        voice_mode = is_in_voice(guild)
        history = await self.read_history(interaction.channel, guild)
        log.info("/askall:%s の順で答えます", " → ".join(p.display_name for p in order))

        others: list[HistoryLine] = []  # 先に答えたキャラの回答(先に答えた順)

        def request(persona: Persona) -> "asyncio.Task[tuple[Speech, bool]]":
            """そのキャラの回答作りを始める(終わるのを待たずに、裏で進める)。"""
            max_chars = persona.max_chars_voice if voice_mode else persona.max_chars_text
            return asyncio.create_task(
                self.make_answer(
                    persona, asker_name, question, history,
                    max_chars=max_chars, voice=voice_mode, others=list(others),
                )
            )

        pending = request(order[0])
        try:
            for index, persona in enumerate(order):
                first = index == 0
                speech, ok = await pending
                if ok:
                    # 回答を得られなかったときのセリフは、ほかのキャラには渡さない(質問への回答ではないため)。
                    # 感情名は付けずに渡す
                    others.append(HistoryLine(persona.display_name, speech_text(speech)))
                # 次のキャラの回答作りを、このキャラの読み上げの準備と送信の間に進めておく(間をあけずに続けるため)。
                # 次のキャラは、このキャラの回答を読んで答えるので、回答が届いてから始める
                if index + 1 < len(order):
                    pending = request(order[index + 1])
                credit, notice = await self.speak_if_in_voice(guild, persona, speech, voice_mode)
                # 質問の引用は 1 人目の回答にだけ載せる(履歴を読むとき、同じ質問が何度も出てこないように)
                await self.send_speech(
                    interaction, persona, asker_name, question if first else None, speech,
                    credit, notice, remove_thinking=first,
                )
        finally:
            # 途中で想定外のエラーが起きても、裏で作りかけの回答を残さない(Gemini の回数をむだに使わないため)
            if not pending.done():
                pending.cancel()
        log.info("/askall の返事を送りました(質問者 ID: %s)", interaction.user.id)

    async def answer_talk(self, interaction: discord.Interaction, topic: str, turns: int) -> None:
        """
        /talk:お題について、キャラ同士が交互に話す。どんなエラーが起きてもボットは落とさない。
        - 話す順番は、毎回ランダムに並べたキャラを順にくり返す(2 人なら A → B → A → B)。
        - 各キャラは、このお題でのそれまでの発言を読んで、自分の番の発言を 1 つする。
        - 途中で Gemini の回答を得られなかったら、そのキャラのセリフを送って会話を終える
          (利用制限・混雑のときは、続けても同じように失敗することが多いため)。
        - Gemini への問い合わせは発言の数だけになるが、クールダウンは 1 回として数える。
        - 次の発言作りは、前の発言が届いたらすぐ始め、前の発言の読み上げの準備・送信と同時に進める。
        """
        if len(self.personas) < 2:
            # キャラの言葉ではない(ボットの機能の案内)ので、コードに書いてよい文言
            await interaction.response.send_message("/talk は、キャラが 2 人以上いるときに使えます。", ephemeral=True)
            return

        order = self.rng.sample(self.personas, len(self.personas))
        if not self.cooldown.try_start(interaction.user.id):
            log.info("/talk:クールダウン中なので、キャラの cooldown セリフで返します(使った人の ID: %s)", interaction.user.id)
            try:
                await interaction.response.send_message(format_speech(order[0], order[0].messages.cooldown), ephemeral=True)
            except discord.HTTPException:
                log.exception("/talk のクールダウンのセリフを送れませんでした")
            return

        try:
            await interaction.response.defer(thinking=True)
        except discord.HTTPException:
            log.exception("/talk の「考え中」表示を出せませんでした")
            return

        requester = interaction.user.display_name
        guild = interaction.guild
        voice_mode = is_in_voice(guild)
        history = await self.read_history(interaction.channel, guild)
        log.info("/talk:%s の順で、%d 発言話します", " → ".join(p.display_name for p in order), turns)

        transcript: list[HistoryLine] = []  # このお題でのそれまでの発言(古い順)

        def request(index: int) -> "asyncio.Task[tuple[Speech, bool]]":
            """index 番目の発言作りを始める(終わるのを待たずに、裏で進める)。"""
            persona = order[index % len(order)]
            partners = [p.display_name for p in order if p is not persona]
            max_chars = self.settings.talk.max_chars_per_turn
            if voice_mode:
                max_chars = min(max_chars, persona.max_chars_voice)
            return asyncio.create_task(
                self._ask_or_line(
                    persona,
                    self.gemini.talk(
                        persona, requester, topic, partners,
                        max_chars=max_chars, turn_index=index, total_turns=turns,
                        history=history, transcript=list(transcript), voice=voice_mode,
                        call_names=self.call_names_for(persona),
                    ),
                )
            )

        pending = request(0)
        try:
            for index in range(turns):
                persona = order[index % len(order)]
                speech, ok = await pending
                if ok:
                    transcript.append(HistoryLine(persona.display_name, speech_text(speech)))
                    # 次の発言作りを、この発言の読み上げの準備と送信の間に進めておく(間をあけずに会話を続けるため)。
                    # 次の発言はこの発言を読んで作るので、この発言が届いてから始める
                    if index + 1 < turns:
                        pending = request(index + 1)
                credit, notice = await self.speak_if_in_voice(guild, persona, speech, voice_mode)
                first = index == 0
                # お題は 1 発言目にだけ、質問と同じ形の引用で載せる(履歴を読むとき、お題として読めるように)
                await self.send_speech(
                    interaction, persona, requester, f"お題:{topic}" if first else None, speech,
                    credit, notice, remove_thinking=first,
                )
                if not ok:
                    log.info("/talk:%s の発言を得られなかったので、会話をここで終えます(%d / %d 発言)",
                             persona.display_name, index + 1, turns)
                    break
        finally:
            # 途中で想定外のエラーが起きても、裏で作りかけの発言を残さない(Gemini の回数をむだに使わないため)
            if not pending.done():
                pending.cancel()
        log.info("/talk の会話を送りました(使った人の ID: %s)", interaction.user.id)

    async def speak_if_in_voice(
        self, guild: discord.Guild | None, persona: Persona, speech: Speech, voice_mode: bool
    ) -> tuple[str | None, str | None]:
        """
        音声モードなら読み上げる。戻り値:(クレジット, 読み上げできなかったときのセリフ(表示用の文章))。
        読み上げるのはキャラの回答だけ(Embed の本文ではなく、文の並びをそのまま使う。質問の引用と感情名は読まない)。
        """
        if not voice_mode:
            return None, None
        spoken = await self.speak_speech(guild, persona, speech)
        if spoken is True:
            return persona.voice.credit_name, None
        if spoken is False:
            return None, format_speech(persona, persona.messages.tts_unavailable)
        return None, None

    def _send_lock(self, channel: object) -> asyncio.Lock:
        """チャンネルごとの「送信中の鍵」を返す(なければ作る)。"""
        key = getattr(channel, "id", None) or id(channel)
        return self._send_locks.setdefault(key, asyncio.Lock())

    async def send_speech(
        self,
        interaction: discord.Interaction,
        persona: Persona,
        asker_name: str,
        question: str | None,
        speech: Speech,
        credit: str | None,
        notice: str | None,
        remove_thinking: bool = True,
    ) -> bool:
        """
        キャラの発言を、1 文ずつ別のメッセージで送る。全部送れたら True。
        - 質問の引用(question)は最初の文に、クレジットと読み上げできなかったときのセリフ(notice)は最後の文に付ける。
        - 送っている間はチャンネルの鍵をかけ、ほかの回答の文が途中に割り込まないようにする。
        - まずキャラの名前とアイコン(Webhook)で送り、最初の文を送れたら「考え中」の表示を消す
          (remove_thinking=False なら消さない。/askall や /talk の 2 人目からは、もう消してあるため)。
        - Webhook を使えないときは、ボット本体の名前で送る。1 件目は「考え中」の表示を置き換える返答になり、
          2 件目からは追加のメッセージ(フォローアップ)になる。途中で使えなくなったら、残りをボット本体の名前で送る。
        """
        last = len(speech) - 1
        use_webhook = True
        async with self._send_lock(interaction.channel):
            for index, sentence in enumerate(speech):
                kwargs = {
                    "question": question if index == 0 else None,
                    "answer": format_speech(persona, (sentence,)),
                    "credit": credit if index == last else None,
                    "notice": notice if index == last else None,
                }
                if use_webhook:
                    embed, _ = build_answer_embed(persona, asker_name, show_author=False, **kwargs)
                    if await self.sender.send(interaction.channel, interaction.guild, persona, embed):
                        if index == 0 and remove_thinking:
                            await self._remove_thinking(interaction, persona)
                        continue
                    use_webhook = False
                if not await self._send_followup(interaction, persona, asker_name, kwargs):
                    return False
        return True

    async def _remove_thinking(self, interaction: discord.Interaction, persona: Persona) -> None:
        """「考え中」の表示を消す。消せなくても、回答は送れているのでボットは止めない。"""
        try:
            await interaction.delete_original_response()
        except discord.HTTPException:
            log.warning("/%s の「考え中」の表示を消せませんでした", persona.command_name)

    async def _send_followup(
        self, interaction: discord.Interaction, persona: Persona, asker_name: str, kwargs: dict
    ) -> bool:
        """ボット本体の名前で 1 文送る(Embed の名前欄にキャラの名前とアイコンを出す)。送れたら True。"""
        embed, file = build_answer_embed(persona, asker_name, **kwargs)
        try:
            if file is not None:
                await interaction.followup.send(embed=embed, file=file, allowed_mentions=NO_MENTIONS)
            else:
                await interaction.followup.send(embed=embed, allowed_mentions=NO_MENTIONS)
        except discord.HTTPException:
            log.exception("/%s の回答を Discord に送れませんでした", persona.command_name)
            return False
        return True

    async def read_history(self, channel: object, guild: discord.Guild | None = None) -> list[HistoryLine]:
        """チャンネルの直近のメッセージを読む。どんなエラーでも、履歴なし(空のリスト)にして続ける。"""
        if self.user is None:
            return []
        try:
            # キャラの名前とアイコンで送った回答は、このボットの送信口(Webhook)から届いたもので見分ける
            webhook_ids = await self.sender.known_webhook_ids(channel, guild)
            return await fetch_history(
                channel,
                bot_user_id=self.user.id,
                persona_names=[p.display_name for p in self.personas],
                settings=self.settings.history,
                webhook_ids=webhook_ids,
            )
        except Exception:
            log.exception("履歴を読む途中で想定外のエラーが起きたため、履歴なしで答えます")
            return []

    def call_names_for(self, persona: Persona) -> dict[str, str]:
        """そのキャラから見た、ほかのキャラの呼び方(表示名 → 呼び方)。persona.toml の [call_names] から作る。"""
        by_id = {p.id: p for p in self.personas}
        return {by_id[i].display_name: name for i, name in persona.call_names.items() if i in by_id and i != persona.id}

    async def make_answer(
        self,
        persona: Persona,
        asker_name: str,
        question: str,
        history: list[HistoryLine],
        max_chars: int,
        voice: bool = False,
        others: list[HistoryLine] | None = None,
    ) -> tuple[Speech, bool]:
        """
        Gemini に回答を作らせる。失敗したときは、キャラのセリフを返す。
        (利用制限・混雑なら rate_limited、それ以外は error)
        戻り値:(回答またはセリフ, Gemini の回答を得られたか)
        """
        kwargs = {"max_chars": max_chars, "history": history, "voice": voice, "call_names": self.call_names_for(persona)}
        if others:
            kwargs["others"] = others
        return await self._ask_or_line(persona, self.gemini.ask(persona, asker_name, question, **kwargs))

    async def _ask_or_line(self, persona: Persona, request: Awaitable[Speech]) -> tuple[Speech, bool]:
        """
        Gemini への問い合わせ(request)を待ち、回答を返す。失敗したときは、キャラのセリフを返す。
        (利用制限・混雑なら rate_limited、それ以外は error)
        戻り値:(回答またはセリフ, Gemini の回答を得られたか)
        """
        try:
            answer = await request
        except GeminiRateLimited:
            log.info("%s:回答を得られなかったので、キャラの rate_limited セリフで返します", persona.display_name)
            return persona.messages.rate_limited, False
        except GeminiError:
            log.info("%s:回答を得られなかったので、キャラの error セリフで返します", persona.display_name)
            return persona.messages.error, False
        except Exception:
            # 想定外のエラーでもボットは落とさず、キャラのセリフで返す
            log.exception("%s の回答を作る途中で想定外のエラーが起きました", persona.display_name)
            return persona.messages.error, False
        log.info(
            "%s:Gemini の回答を受け取りました(%d 文、%d 文字。感情:%s)",
            persona.display_name, len(answer), len(speech_text(answer)), ", ".join(s.emotion for s in answer),
        )
        return answer, True

    # --- 会話の区切り ---

    async def clear_history(self, interaction: discord.Interaction) -> None:
        """
        /history_clear:チャンネルに「会話の区切り」を置く。
        メッセージは消さない(人の発言も消えてしまい、元に戻せないため)。
        区切りは履歴を読むときの目印なので、本人だけでなくチャンネルの全員に見える形で置く。
        """
        channel_name = getattr(interaction.channel, "name", "?")
        try:
            await interaction.response.send_message(embed=build_clear_marker_embed())
        except discord.HTTPException:
            log.exception("チャンネル「%s」に会話の区切りを置けませんでした", channel_name)
            return
        log.info("チャンネル「%s」に会話の区切りを置きました(使った人の ID: %s)", channel_name, interaction.user.id)

    # --- 読み上げ ---

    async def speak_speech(self, guild: discord.Guild, persona: Persona, speech: Speech) -> bool | None:
        """
        キャラの発言を、文ごとにその感情の声で読み上げの列に並べる。
        1 つの発言の音声は全部作ってから、まとめて並べる(ほかの回答の音声が途中に割り込まないように)。
        戻り値:True = 並べた / False = VOICEVOX が使えなかった / None = 読み上げる文字がなかった
        """
        audios: list[bytes] = []
        for sentence in speech:
            original = clean_for_speech(sentence.text)
            text = apply_readings(original, self.readings)
            if not text:
                continue
            emotion = persona.emotion(sentence.emotion)
            try:
                result = await self.tts.synthesize(text, persona.speaker_id_for(emotion), adjustment=emotion.adjustment)
            except TTSUnavailable:
                return False
            audios.append(result.audio)
            if self.settings.logs.log_readings:
                # 読み間違いを見つけるため、元の文(読み方を置き換える前)と、VOICEVOX が読んだ読み方を並べて出す。
                # 回答の本文がログに残るので、settings.toml の log_readings を true にしたときだけ
                log.info("読み方 %s(%s):「%s」→ %s", persona.display_name, emotion.label, original, result.reading)
        if not audios:
            log.info("/%s:読み上げる文字がないので、読み上げを飛ばします", persona.command_name)
            return None
        for audio in audios:
            self.voice_queue.enqueue(guild, audio)
        return True

    async def join_voice(self, interaction: discord.Interaction) -> None:
        """/join:コマンドを打った人がいるボイスチャンネルに参加する。"""
        guild = interaction.guild
        voice_state = getattr(interaction.user, "voice", None)
        if guild is None:
            log.info("/join:サーバーの外で使われたので、案内だけ返します")
            await interaction.response.send_message("サーバーのチャンネルで使ってください。", ephemeral=True)
            return
        if voice_state is None or voice_state.channel is None:
            log.info("/join:使った人(ID: %s)がボイスチャンネルにいないので、案内だけ返します", interaction.user.id)
            await interaction.response.send_message(
                "先にボイスチャンネルに入ってから、/join を使ってください。", ephemeral=True
            )
            return
        if shutil.which("ffmpeg") is None:
            log.error("FFmpeg が見つからないため、読み上げできません。ボットを動かすパソコンで brew install ffmpeg を実行してください")
            await interaction.response.send_message(
                "FFmpeg がインストールされていないため、読み上げできません(ボットの管理者に伝えてください)。",
                ephemeral=True,
            )
            return

        channel = voice_state.channel
        # 「発言」の権限がないと、Discord はボットの音声を黙って捨てる(エラーも出ない)ので、参加する前に確かめる
        missing = missing_voice_permissions(channel, guild.me)
        if missing:
            log.warning("ボイスチャンネル「%s」で、ボットに次の権限がありません:%s", channel.name, "・".join(missing))
            await interaction.response.send_message(
                f"{channel.mention} で、ボットに「{'」「'.join(missing)}」の権限がありません。"
                "チャンネルの設定 →「権限」で、ボットに許可してください。",
                ephemeral=True,
            )
            return

        # 接続には数秒かかることがあるので、先に「考え中」にしておく(本人にだけ見える)
        await interaction.response.defer(ephemeral=True, thinking=True)
        try:
            voice_client = guild.voice_client
            if voice_client is not None and voice_client.is_connected():
                await voice_client.move_to(channel)
            else:
                await channel.connect()
        except Exception:
            log.exception("ボイスチャンネル「%s」に参加できませんでした", channel.name)
            await interaction.followup.send(
                "ボイスチャンネルに参加できませんでした。ボットに「接続」と「発言」の権限があるか確認してください。",
                ephemeral=True,
            )
            return
        log.info("ボイスチャンネル「%s」に参加しました", channel.name)
        await interaction.followup.send(
            f"{channel.mention} に参加しました。これからの回答を読み上げます(/leave で退出)。", ephemeral=True
        )

    async def leave_voice(self, interaction: discord.Interaction) -> None:
        """/leave:ボイスチャンネルから退出する。読み上げ待ちの音声も取り消す。"""
        guild = interaction.guild
        if not is_in_voice(guild):
            log.info("/leave:ボイスチャンネルに参加していないので、案内だけ返します")
            await interaction.response.send_message("ボイスチャンネルに参加していません。", ephemeral=True)
            return
        self.voice_queue.clear(guild)
        await guild.voice_client.disconnect()
        log.info("ボイスチャンネルから退出しました")
        await interaction.response.send_message("ボイスチャンネルから退出しました。", ephemeral=True)

    # --- 起動時・終了時の処理 ---

    async def setup_hook(self) -> None:
        """ログインの直後に 1 回だけ呼ばれる。ここでコマンドを Discord に登録(同期)する。"""
        guild = self.command_guild()
        where = f"開発用サーバー(ID: {guild.id})" if guild else "全サーバー"
        try:
            synced = await self.tree.sync(guild=guild)
        except discord.Forbidden:
            log.error(
                "%s にコマンドを登録できませんでした。ボットがそのサーバーに招待されているか、"
                "招待するときに applications.commands にチェックを入れたか、"
                ".env の DEV_GUILD_ID が正しいかを確認してください",
                where,
            )
            return
        except discord.HTTPException:
            log.exception("%s へのコマンドの登録に失敗しました", where)
            return

        names = ", ".join(f"/{command.name}" for command in synced)
        log.info("%s にコマンドを %d 個登録しました:%s", where, len(synced), names)
        if guild is None:
            log.info("全サーバー向けの登録は、Discord に反映されるまで時間がかかることがあります")
        await self.check_voice_tools()

    async def check_voice_tools(self) -> None:
        """
        読み上げに使うもの(FFmpeg、VOICEVOX、各キャラの話者 ID)を確かめ、問題があればログで知らせる。
        読み上げを使わないなら不要なので、ここでは起動を止めない。
        """
        if shutil.which("ffmpeg") is None:
            log.warning("FFmpeg が見つかりません。読み上げを使うときは brew install ffmpeg を実行してください")
        try:
            available = await self.tts.speaker_ids()
        except TTSUnavailable:
            log.info("VOICEVOX に接続できません。読み上げを使うときは、VOICEVOX のアプリを起動してください")
            return
        for persona in self.personas:
            # 感情ごとに声の種類を変えている場合は、その話者 ID も確かめる
            for speaker_id in persona.all_speaker_ids():
                if speaker_id not in available:
                    log.warning(
                        "%s(%s)の話者 ID %s が VOICEVOX にありません。persona.toml の [voice] と [emotions.○○] を確認してください",
                        persona.display_name,
                        persona.id,
                        speaker_id,
                    )
        log.info("VOICEVOX に接続できました(使える話者:%d 種類)", len(available))

    async def close(self) -> None:
        """ボットを止めるときに呼ばれる。読み上げと VOICEVOX との通信を片付けてから止める。"""
        await self.voice_queue.close()
        await self.tts.close()
        await super().close()

    async def on_ready(self) -> None:
        """Discord との接続が整うたびに呼ばれる(再接続のときも呼ばれる)。"""
        log.info("ログインしました:%s(ID: %s)", self.user, self.user.id if self.user else "?")
        guild_id = self.settings.bot.dev_guild_id
        if guild_id and self.get_guild(guild_id) is None:
            log.warning(
                "開発用サーバー(ID: %s)にボットが参加していません。ボットを招待するか、.env の DEV_GUILD_ID を確認してください",
                guild_id,
            )


def is_in_voice(guild: discord.Guild | None) -> bool:
    """ボットがそのサーバーのボイスチャンネルに参加しているか。"""
    return guild is not None and guild.voice_client is not None and guild.voice_client.is_connected()


def missing_voice_permissions(channel: discord.abc.GuildChannel, me: discord.Member) -> list[str]:
    """読み上げに必要な権限のうち、ボットに足りないものの名前(Discord の画面での表記)を返す。"""
    permissions = channel.permissions_for(me)
    missing = []
    if not permissions.connect:
        missing.append("接続")
    if not permissions.speak:
        missing.append("発言")
    return missing

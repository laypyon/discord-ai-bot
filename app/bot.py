"""
Discord とのやり取り(ログイン、スラッシュコマンド)。

- キャラごとの質問コマンド(/ask_○○)を、persona.toml の内容から自動で作って登録する。
- /characters で、話せるキャラの一覧を表示する。
- /join でボイスチャンネルに参加し、/leave で退出する。

質問には Gemini で作った回答を、キャラの名前・色の Embed で返す。
Gemini が使えないときは、キャラのセリフ(persona.toml の [messages])で返す。
ボイスチャンネルにいるときは「音声モード」:短めに答えさせ、キャラの声で読み上げる。

このファイルには、キャラ固有の言葉(口調やセリフ)を書かないこと。
キャラが話す言葉は、すべて persona.toml から読む。
"""

# 注意:このファイルでは「from __future__ import annotations」を使わない。
# 質問コマンドの引数の型(文字数の上限つき)を、設定の値を使ってその場で作るため。
# (あの書き方をすると型が文字列のまま扱われ、設定の値を見つけられなくなる)

import logging
import shutil
import time
from collections.abc import Callable

import discord
from discord import app_commands

from app.config import Settings
from app.gemini_client import GeminiClient, GeminiError, GeminiRateLimited
from app.history import HistoryLine, fetch_history, format_question_quote
from app.persona import Persona
from app.tts import TTSUnavailable, VoicevoxClient, clean_for_speech
from app.voice_queue import VoiceQueue

log = logging.getLogger(__name__)

# Discord の決まり:Embed の本文は 4096 文字まで
EMBED_DESCRIPTION_MAX = 4096

# 回答の中に @everyone やユーザーへのメンションがあっても、通知を飛ばさないための設定
NO_MENTIONS = discord.AllowedMentions.none()


# ------------------------------------------------------------
# 回答の Embed を作る部品(Discord に接続しなくても動くので、テストしやすい)
# ------------------------------------------------------------


def build_answer_body(asker_name: str, question: str, answer: str) -> str:
    """
    Embed の本文(質問の引用 + 空行 + 回答)を作る。
    スラッシュコマンドの質問文はチャンネルの履歴に残らないので、回答に載せておく
    (履歴を読むときは、history.py がここから質問を取り出す)。
    Embed の本文は 4096 文字までなので、入りきらないときは質問の引用のほうを短くする
    (回答はキャラの言葉なので、できるだけ削らない)。
    """
    separator = "\n\n"
    quote = format_question_quote(asker_name, question)
    room = EMBED_DESCRIPTION_MAX - len(answer) - len(separator)
    if len(quote) > room:
        quote = quote[: max(room - 1, 0)] + "…"
    return (quote + separator + answer)[:EMBED_DESCRIPTION_MAX]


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
    question: str,
    answer: str,
    credit: str | None = None,
    notice: str | None = None,
) -> tuple[discord.Embed, discord.File | None]:
    """
    キャラの回答の Embed を作る。
    credit … 読み上げたときのクレジット(フッターに表示する)
    notice … 読み上げできなかったときのキャラのセリフ(本文とは別の欄に表示する)
    戻り値:(Embed, アイコン画像の添付ファイル または None)
    """
    embed = discord.Embed(
        description=build_answer_body(asker_name, question, answer),
        color=persona.embed_color,
    )
    file = None
    attachment_name = avatar_attachment_name(persona)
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
    ) -> None:
        """tts と voice_queue はテストで偽物を差し込むためのもの。普段は指定しない。"""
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
        self.cooldown = UserCooldown(settings.limits.user_cooldown_seconds)
        # スラッシュコマンドをまとめて管理する入れ物
        self.tree = app_commands.CommandTree(self)
        self._add_commands()

    # --- コマンドの登録先 ---

    def command_guild(self) -> discord.Object | None:
        """
        コマンドを登録するサーバー。
        settings.toml の dev_guild_id が 0 でなければそのサーバーだけ(すぐ反映される)、
        0 なら None(全サーバー向け。反映まで時間がかかることがある)。
        """
        guild_id = self.settings.bot.dev_guild_id
        return discord.Object(id=guild_id) if guild_id else None

    def _add_commands(self) -> None:
        guild = self.command_guild()
        self.tree.add_command(self._make_characters_command(), guild=guild)
        self.tree.add_command(self._make_join_command(), guild=guild)
        self.tree.add_command(self._make_leave_command(), guild=guild)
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
                await interaction.response.send_message(persona.messages.cooldown, ephemeral=True)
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

        history = await self.read_history(interaction.channel)
        answer_text = await self.make_answer(
            persona, asker_name, question, history, max_chars=max_chars, voice=voice_mode
        )

        credit = notice = None
        if voice_mode:
            # 読み上げるのはキャラの回答だけ(Embed の本文ではなく、回答の文字列をそのまま使う。質問の引用は読まない)
            spoken = await self.speak(guild, persona, answer_text)
            if spoken is True:
                credit = persona.voice.credit_name
            elif spoken is False:
                notice = persona.messages.tts_unavailable
        embed, file = build_answer_embed(persona, asker_name, question, answer_text, credit=credit, notice=notice)

        try:
            if file is not None:
                await interaction.followup.send(embed=embed, file=file, allowed_mentions=NO_MENTIONS)
            else:
                await interaction.followup.send(embed=embed, allowed_mentions=NO_MENTIONS)
        except discord.HTTPException:
            log.exception("/%s の回答を Discord に送れませんでした", persona.command_name)
            return
        log.info("/%s の返事を送りました(質問者 ID: %s)", persona.command_name, interaction.user.id)

    async def read_history(self, channel: object) -> list[HistoryLine]:
        """チャンネルの直近のメッセージを読む。どんなエラーでも、履歴なし(空のリスト)にして続ける。"""
        if self.user is None:
            return []
        try:
            return await fetch_history(
                channel,
                bot_user_id=self.user.id,
                persona_names=[p.display_name for p in self.personas],
                settings=self.settings.history,
            )
        except Exception:
            log.exception("履歴を読む途中で想定外のエラーが起きたため、履歴なしで答えます")
            return []

    async def make_answer(
        self,
        persona: Persona,
        asker_name: str,
        question: str,
        history: list[HistoryLine],
        max_chars: int,
        voice: bool = False,
    ) -> str:
        """
        Gemini に回答を作らせる。失敗したときは、キャラのセリフを返す。
        (利用制限・混雑なら rate_limited、それ以外は error)
        """
        try:
            answer = await self.gemini.ask(
                persona, asker_name, question, max_chars=max_chars, history=history, voice=voice
            )
        except GeminiRateLimited:
            log.info("/%s:回答を得られなかったので、キャラの rate_limited セリフで返します", persona.command_name)
            return persona.messages.rate_limited
        except GeminiError:
            log.info("/%s:回答を得られなかったので、キャラの error セリフで返します", persona.command_name)
            return persona.messages.error
        except Exception:
            # 想定外のエラーでもボットは落とさず、キャラのセリフで返す
            log.exception("/%s の回答を作る途中で想定外のエラーが起きました", persona.command_name)
            return persona.messages.error
        log.info("/%s:Gemini の回答を受け取りました(%d 文字)", persona.command_name, len(answer))
        return answer

    # --- 読み上げ ---

    async def speak(self, guild: discord.Guild, persona: Persona, text: str) -> bool | None:
        """
        キャラの声で音声を作り、読み上げの列に並べる。
        戻り値:True = 並べた / False = VOICEVOX が使えなかった / None = 読み上げる文字がなかった
        """
        speech = clean_for_speech(text)
        if not speech:
            log.info("/%s:読み上げる文字がないので、読み上げを飛ばします", persona.command_name)
            return None
        try:
            audio = await self.tts.synthesize(speech, persona.voice.speaker_id)
        except TTSUnavailable:
            return False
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
                "settings.toml の dev_guild_id が正しいかを確認してください",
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
            if persona.voice.speaker_id not in available:
                log.warning(
                    "%s(%s)の voicevox_speaker_id %s が VOICEVOX にありません。persona.toml を確認してください",
                    persona.display_name,
                    persona.id,
                    persona.voice.speaker_id,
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
                "開発用サーバー(ID: %s)にボットが参加していません。ボットを招待するか、dev_guild_id を確認してください",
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

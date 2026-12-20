"""
キャラの名前とアイコンで回答を送る係(Discord の Webhook を使う)。

ふつうにボットとして送ると、送り主は必ずボット本体の名前とアイコンになる。
Webhook(チャンネルに作る「送信口」)から送ると、送り主の名前とアイコンを変えられるので、
キャラごとに別人が話しているように見せられる。

- 送信口は「チャンネル × キャラ」ごとに 1 つ、ボットが自動で作る(アイコンは persona.toml の avatar の画像)。
  そのため、キャラを足すときに Discord 側での作業はいらない。
- 起動して最初にそのチャンネルで使うとき、送信口のアイコンを今の画像にそろえる(画像を差し替えたときのため)。
- スレッドには送信口を作れないので、親チャンネルの送信口からスレッドに送る。
- 使えないとき(ボットに「ウェブフックの管理」の権限がない、DM など)は False を返す。
  呼び出し側は、今までどおりボット本体として送る。

このファイルには、キャラ固有の言葉(口調やセリフ)を書かないこと。
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any

import discord

from app.persona import Persona

log = logging.getLogger(__name__)

# 送信口を作れるチャンネルの種類(テキスト、ボイスチャンネルのチャット欄、ステージ、フォーラム)
_WEBHOOK_CHANNEL_TYPES = (discord.TextChannel, discord.VoiceChannel, discord.StageChannel, discord.ForumChannel)

# Discord の決まり:送信口の名前は 80 文字まで
_WEBHOOK_NAME_MAX = 80

# 回答の中に @everyone などがあっても、通知を飛ばさないための設定
_NO_MENTIONS = discord.AllowedMentions.none()


def webhook_name(persona: Persona) -> str:
    """
    キャラ用の送信口の名前。どのキャラの送信口かを、この名前で見分ける。
    表示名ではなくキャラ ID を使う(表示名を変えても、同じ送信口を使い続けられるように)。
    実際に送るときは、送り主の名前を表示名にして送る。
    """
    return f"character-{persona.id}"[:_WEBHOOK_NAME_MAX]


def webhook_target(channel: Any) -> tuple[Any, Any] | None:
    """
    送信口を作るチャンネルと、送り先のスレッドを返す:(送信口を作るチャンネル, スレッド または None)。
    送信口を使えないチャンネル(DM など)なら None。
    """
    if isinstance(channel, discord.Thread):
        parent = channel.parent
        if isinstance(parent, _WEBHOOK_CHANNEL_TYPES):
            return parent, channel
        return None
    if isinstance(channel, _WEBHOOK_CHANNEL_TYPES):
        return channel, None
    return None


class WebhookSender:
    """キャラ用の送信口を作って覚えておき、キャラの名前とアイコンで送る。"""

    def __init__(self) -> None:
        # (チャンネル ID, キャラ ID) → この起動中に使える状態にした送信口
        self._ready: dict[tuple[int, str], discord.Webhook] = {}
        # チャンネル ID → そのチャンネルにある、このボットが作った送信口(名前 → 送信口)
        self._found: dict[int, dict[str, discord.Webhook]] = {}
        # チャンネルごとの鍵(同時に 2 つの回答を送るとき、同じ送信口を 2 つ作らないため)
        self._locks: dict[int, asyncio.Lock] = {}
        # 権限がないことをログで知らせたチャンネル(同じ警告を何度も出さないため)
        self._warned: set[int] = set()

    # --- 使えるかどうか ---

    def _usable_target(self, channel: Any, guild: Any) -> tuple[Any, Any] | None:
        """送信口を使えるなら (送信口を作るチャンネル, スレッド または None)、使えなければ None。"""
        if guild is None or getattr(guild, "me", None) is None:
            return None
        target = webhook_target(channel)
        if target is None:
            return None
        parent, _thread = target
        if not parent.permissions_for(guild.me).manage_webhooks:
            if parent.id not in self._warned:
                self._warned.add(parent.id)
                log.warning(
                    "チャンネル「%s」で、ボットに「ウェブフックの管理」の権限がないため、"
                    "キャラの名前とアイコンでは送れません(ボット本体の名前で送ります)",
                    parent.name,
                )
            return None
        return target

    # --- 送信口を探す・作る ---

    async def _load(self, parent: Any, bot_user_id: int) -> dict[str, discord.Webhook]:
        """そのチャンネルにある、このボットが作った送信口を読み込む(チャンネルごとに 1 回だけ)。"""
        if parent.id not in self._found:
            webhooks = await parent.webhooks()
            self._found[parent.id] = {
                w.name: w
                for w in webhooks
                if w.user is not None and w.user.id == bot_user_id and w.type == discord.WebhookType.incoming
            }
        return self._found[parent.id]

    def _forget(self, parent_id: int, persona: Persona) -> None:
        """送信口が消されていたときに、覚えていた分を忘れる(次に使うとき作り直す)。"""
        self._ready.pop((parent_id, persona.id), None)
        self._found.get(parent_id, {}).pop(webhook_name(persona), None)

    async def _get_webhook(self, parent: Any, persona: Persona, bot_user_id: int) -> discord.Webhook:
        key = (parent.id, persona.id)
        lock = self._locks.setdefault(parent.id, asyncio.Lock())
        async with lock:
            if key in self._ready:
                return self._ready[key]
            found = await self._load(parent, bot_user_id)
            name = webhook_name(persona)
            # アイコン画像(なければ None = Discord の標準のアイコン)
            avatar = persona.avatar_path.read_bytes() if persona.avatar_path is not None else None
            existing = found.get(name)
            if existing is not None:
                # 起動して最初に使うときに、アイコンを今の画像にそろえる(画像を差し替えたときのため)
                webhook = await existing.edit(avatar=avatar, reason="キャラのアイコンを最新の画像にそろえる")
                log.info("チャンネル「%s」の %s 用の送信口を使います", parent.name, persona.display_name)
            else:
                webhook = await parent.create_webhook(
                    name=name, avatar=avatar, reason="キャラの名前とアイコンで回答を送るため"
                )
                log.info("チャンネル「%s」に %s 用の送信口を作りました", parent.name, persona.display_name)
            found[name] = webhook
            self._ready[key] = webhook
            return webhook

    # --- 外から使うもの ---

    async def known_webhook_ids(self, channel: Any, guild: Any) -> set[int]:
        """
        そのチャンネルにある、このボットが作った送信口の ID。
        履歴を読むとき、「どのメッセージがキャラの発言か」を見分けるのに使う。
        分からないとき(権限がないなど)は空の集合を返す。
        """
        target = self._usable_target(channel, guild)
        if target is None:
            return set()
        parent, _thread = target
        try:
            found = await self._load(parent, guild.me.id)
        except discord.HTTPException:
            log.exception("チャンネル「%s」の送信口の一覧を読めませんでした", parent.name)
            return set()
        return {w.id for w in found.values()}

    async def send(self, channel: Any, guild: Any, persona: Persona, embed: discord.Embed) -> bool:
        """
        キャラの名前とアイコンで送る。送れたら True。
        送信口を使えないとき・送れなかったときは False(呼び出し側がボット本体として送る)。
        """
        target = self._usable_target(channel, guild)
        if target is None:
            return False
        parent, thread = target
        kwargs: dict[str, Any] = {
            "embed": embed,
            "username": persona.display_name,
            "allowed_mentions": _NO_MENTIONS,
            "wait": True,  # 送れたかどうかを確かめるため、送り終わるまで待つ
        }
        if thread is not None:
            kwargs["thread"] = thread

        # 送信口がサーバーの設定画面から消されていたら、作り直して 1 回だけやり直す
        for attempt in range(2):
            try:
                webhook = await self._get_webhook(parent, persona, guild.me.id)
                await webhook.send(**kwargs)
                return True
            except discord.NotFound:
                self._forget(parent.id, persona)
                if attempt == 0:
                    log.info("%s 用の送信口が消されていたので、作り直します", persona.display_name)
                    continue
                log.exception("%s 用の送信口を作り直しても送れませんでした", persona.display_name)
            except discord.HTTPException:
                # 送信口の数の上限(1 チャンネル 15 個)、画像の形式の誤りなど
                log.exception("%s の名前とアイコンで送れませんでした(ボット本体の名前で送ります)", persona.display_name)
            except OSError:
                log.exception("%s のアイコン画像を読めませんでした(ボット本体の名前で送ります)", persona.display_name)
            return False
        return False

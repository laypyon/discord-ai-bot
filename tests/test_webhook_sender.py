"""
キャラの名前とアイコンで送る係(app/webhook_sender.py)のテスト。
Discord には接続せず、チャンネルや送信口(Webhook)の偽物を使って確かめる。
"""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import discord
import pytest

from app.persona import load_personas
from app.webhook_sender import WebhookSender, webhook_name

BOT_ID = 999


@pytest.fixture
def personas(personas_dir, make_persona):
    make_persona("alice")
    make_persona("bob")
    return load_personas(personas_dir).personas


def fake_webhook(webhook_id: int = 555, name: str = "character-alice", owner_id: int = BOT_ID) -> MagicMock:
    """送信口の偽物。"""
    webhook = MagicMock()
    webhook.id = webhook_id
    webhook.name = name
    webhook.user = SimpleNamespace(id=owner_id)
    webhook.type = discord.WebhookType.incoming
    webhook.send = AsyncMock()
    # アイコンをそろえたあとの送信口として、自分自身を返す
    webhook.edit = AsyncMock(return_value=webhook)
    return webhook


def fake_channel(existing: list | None = None, can_manage: bool = True, created: MagicMock | None = None) -> MagicMock:
    """テキストチャンネルの偽物。spec を付けると isinstance(…, discord.TextChannel) が True になる。"""
    channel = MagicMock(spec=discord.TextChannel)
    channel.id = 10
    channel.name = "一般"
    channel.permissions_for.return_value = SimpleNamespace(manage_webhooks=can_manage)
    channel.webhooks = AsyncMock(return_value=existing or [])
    channel.create_webhook = AsyncMock(return_value=created if created is not None else fake_webhook())
    return channel


GUILD = SimpleNamespace(me=SimpleNamespace(id=BOT_ID))


def send(sender: WebhookSender, channel, persona) -> bool:
    return asyncio.run(sender.send(channel, GUILD, persona, discord.Embed(description="本文")))


def test_送信口の名前はキャラIDから作る(personas):
    assert webhook_name(personas[0]) == "character-alice"


def test_初めて使うチャンネルでは送信口を作ってキャラの名前で送る(personas):
    channel = fake_channel()

    assert send(WebhookSender(), channel, personas[0]) is True

    channel.create_webhook.assert_awaited_once()
    assert channel.create_webhook.call_args.kwargs["name"] == "character-alice"
    assert channel.create_webhook.call_args.kwargs["avatar"] is None  # アイコン画像なし
    webhook = channel.create_webhook.return_value
    kwargs = webhook.send.call_args.kwargs
    assert kwargs["username"] == "テストalice"  # 送り主の名前はキャラの表示名
    assert kwargs["embed"].description == "本文"
    assert kwargs["allowed_mentions"].to_dict() == {"parse": []}  # メンションの通知は飛ばさない
    assert "thread" not in kwargs


def test_2回目からは作った送信口を使い回す(personas):
    channel = fake_channel()
    sender = WebhookSender()

    send(sender, channel, personas[0])
    send(sender, channel, personas[0])

    channel.create_webhook.assert_awaited_once()
    channel.webhooks.assert_awaited_once()  # 一覧の読み込みもチャンネルごとに 1 回だけ
    assert channel.create_webhook.return_value.send.await_count == 2


def test_前の起動で作った送信口があればアイコンをそろえて使う(personas_dir, make_persona):
    folder = make_persona("alice", change={"avatar": "avatar.png"})
    (folder / "avatar.png").write_bytes(b"PNG-DATA")
    alice = load_personas(personas_dir).personas[0]
    existing = fake_webhook()
    channel = fake_channel(existing=[existing])

    assert send(WebhookSender(), channel, alice) is True

    channel.create_webhook.assert_not_awaited()
    assert existing.edit.call_args.kwargs["avatar"] == b"PNG-DATA"
    existing.send.assert_awaited_once()


def test_ほかの人が作った同じ名前の送信口は使わない(personas):
    others = fake_webhook(webhook_id=777, owner_id=1)
    channel = fake_channel(existing=[others])

    send(WebhookSender(), channel, personas[0])

    others.send.assert_not_awaited()
    channel.create_webhook.assert_awaited_once()


def test_ウェブフックの管理の権限がなければ送らない(personas):
    channel = fake_channel(can_manage=False)

    assert send(WebhookSender(), channel, personas[0]) is False

    channel.webhooks.assert_not_awaited()
    channel.create_webhook.assert_not_awaited()


def test_送信口を使えないチャンネルでは送らない(personas):
    dm = MagicMock()  # DM など(テキストチャンネルでもスレッドでもない)

    assert send(WebhookSender(), dm, personas[0]) is False


def test_スレッドでは親チャンネルの送信口からスレッドに送る(personas):
    parent = fake_channel()
    thread = MagicMock(spec=discord.Thread)
    thread.parent = parent

    assert send(WebhookSender(), thread, personas[0]) is True

    parent.create_webhook.assert_awaited_once()
    assert parent.create_webhook.return_value.send.call_args.kwargs["thread"] is thread


def test_送信口が消されていたら作り直して送る(personas):
    first, second = fake_webhook(webhook_id=1), fake_webhook(webhook_id=2)
    first.send.side_effect = discord.NotFound(MagicMock(status=404), "Unknown Webhook")
    channel = fake_channel()
    channel.create_webhook.side_effect = [first, second]

    assert send(WebhookSender(), channel, personas[0]) is True

    assert channel.create_webhook.await_count == 2
    second.send.assert_awaited_once()


def test_送れなかったらFalseを返して落ちない(personas):
    webhook = fake_webhook()
    webhook.send.side_effect = discord.HTTPException(MagicMock(status=500), "送信失敗")
    channel = fake_channel(created=webhook)

    assert send(WebhookSender(), channel, personas[0]) is False


def test_送信口を作れなかったらFalseを返して落ちない(personas):
    channel = fake_channel()
    # 送信口の数の上限(1 チャンネル 15 個)など
    channel.create_webhook.side_effect = discord.HTTPException(MagicMock(status=400), "Maximum number of webhooks reached")

    assert send(WebhookSender(), channel, personas[0]) is False


def test_同時に送ってもキャラごとに送信口は1つ(personas):
    channel = fake_channel()
    channel.create_webhook.side_effect = lambda name, avatar, reason: fake_webhook(name=name)
    sender = WebhookSender()

    async def both():
        embed = discord.Embed(description="本文")
        return await asyncio.gather(
            sender.send(channel, GUILD, personas[0], embed),
            sender.send(channel, GUILD, personas[0], embed),
            sender.send(channel, GUILD, personas[1], embed),
        )

    assert asyncio.run(both()) == [True, True, True]
    names = sorted(call.kwargs["name"] for call in channel.create_webhook.call_args_list)
    assert names == ["character-alice", "character-bob"]


def test_このボットの送信口のIDだけを返す(personas):
    ours = fake_webhook(webhook_id=555)
    others = fake_webhook(webhook_id=777, owner_id=1)
    channel = fake_channel(existing=[ours, others])

    assert asyncio.run(WebhookSender().known_webhook_ids(channel, GUILD)) == {555}


def test_送信口の一覧を読めなければ空(personas):
    channel = fake_channel()
    channel.webhooks.side_effect = discord.HTTPException(MagicMock(status=500), "失敗")

    assert asyncio.run(WebhookSender().known_webhook_ids(channel, GUILD)) == set()


def test_作った送信口のIDも履歴で見分けられる(personas):
    channel = fake_channel(created=fake_webhook(webhook_id=888))
    sender = WebhookSender()

    send(sender, channel, personas[0])

    assert asyncio.run(sender.known_webhook_ids(channel, GUILD)) == {888}

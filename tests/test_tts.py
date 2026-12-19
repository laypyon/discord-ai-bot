"""
読み上げ(app/tts.py)と、読み上げの順番待ち(app/voice_queue.py)のテスト。
本物の VOICEVOX と Discord は使わず、テストの中で偽物を動かして確かめる。
"""

from __future__ import annotations

import asyncio
import socket
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from aiohttp import web

from app.config import VoicevoxSettings
from app.tts import TTSUnavailable, VoicevoxClient, clean_for_speech
from app.voice_queue import VoiceQueue

# ------------------------------------------------------------
# 読み上げ用に文章を整える
# ------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("こんにちは。", "こんにちは。"),
        ("詳しくは https://example.com/page を見てね。", "詳しくは を見てね。"),
        ("**太字**と~~取り消し~~", "太字 と 取り消し"),
        ("コードは `print()` です", "コードは です"),
        ("前\n```python\nprint(1)\n```\n後", "前 後"),
        ("嬉しい😊！<:custom:123456> やったね👍🏻", "嬉しい！ やったね"),
        ("1行目\n2行目", "1行目 2行目"),
        ("🎉🎉🎉", ""),
    ],
)
def test_読み上げ用に整える(text, expected):
    assert clean_for_speech(text) == expected


# ------------------------------------------------------------
# VOICEVOX とのやり取り(偽の VOICEVOX サーバーを使う)
# ------------------------------------------------------------


def free_port() -> int:
    """使われていないポート番号を探す。"""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


async def with_fake_voicevox(test, *, fail_synthesis: bool = False):
    """偽の VOICEVOX を起動して test(client, 受け取った問い合わせの記録) を実行する。"""
    received: list[tuple[str, dict]] = []

    async def audio_query(request: web.Request) -> web.Response:
        received.append(("audio_query", dict(request.query)))
        return web.json_response({"accent_phrases": [], "speedScale": 1.0})

    async def synthesis(request: web.Request) -> web.Response:
        received.append(("synthesis", dict(request.query)))
        if fail_synthesis:
            return web.Response(status=422)
        assert (await request.json())["speedScale"] == 1.0  # audio_query の結果がそのまま届く
        return web.Response(body=b"RIFF....WAVE", content_type="audio/wav")

    async def speakers(request: web.Request) -> web.Response:
        return web.json_response([{"name": "A", "styles": [{"id": 1}, {"id": 2}]}, {"name": "B", "styles": [{"id": 7}]}])

    app = web.Application()
    app.router.add_post("/audio_query", audio_query)
    app.router.add_post("/synthesis", synthesis)
    app.router.add_get("/speakers", speakers)
    runner = web.AppRunner(app)
    await runner.setup()
    port = free_port()
    await web.TCPSite(runner, "127.0.0.1", port).start()
    client = VoicevoxClient(VoicevoxSettings(url=f"http://127.0.0.1:{port}", timeout_seconds=5))
    try:
        return await test(client, received)
    finally:
        await client.close()
        await runner.cleanup()


def test_文章を音声にできる():
    async def test(client, received):
        audio = await client.synthesize("こんにちは", speaker_id=3)
        assert audio == b"RIFF....WAVE"
        assert received == [
            ("audio_query", {"speaker": "3", "text": "こんにちは"}),
            ("synthesis", {"speaker": "3"}),
        ]

    asyncio.run(with_fake_voicevox(test))


def test_VOICEVOXがエラーを返したら使えないエラー():
    async def test(client, received):
        with pytest.raises(TTSUnavailable):
            await client.synthesize("こんにちは", speaker_id=999)

    asyncio.run(with_fake_voicevox(test, fail_synthesis=True))


def test_VOICEVOXが起動していなければ使えないエラー():
    async def test():
        client = VoicevoxClient(VoicevoxSettings(url=f"http://127.0.0.1:{free_port()}", timeout_seconds=5))
        try:
            with pytest.raises(TTSUnavailable):
                await client.synthesize("こんにちは", speaker_id=1)
        finally:
            await client.close()

    asyncio.run(test())


def test_話者IDの一覧を取得できる():
    async def test(client, received):
        assert await client.speaker_ids() == {1, 2, 7}

    asyncio.run(with_fake_voicevox(test))


# ------------------------------------------------------------
# 読み上げの順番待ち
# ------------------------------------------------------------


def fake_guild(guild_id: int = 1, connected: bool = True) -> SimpleNamespace:
    voice_client = MagicMock()
    voice_client.is_connected.return_value = connected
    voice_client.is_playing.return_value = False
    return SimpleNamespace(id=guild_id, voice_client=voice_client)


def test_続けて並べても1つずつ順番に再生する():
    log: list[str] = []

    async def player(voice_client, audio: bytes) -> None:
        log.append(f"開始 {audio.decode()}")
        await asyncio.sleep(0.01)
        log.append(f"終了 {audio.decode()}")

    async def test():
        queue = VoiceQueue(player)
        guild = fake_guild()
        for name in ("1", "2", "3"):
            queue.enqueue(guild, name.encode())
        await asyncio.sleep(0.1)
        await queue.close()

    asyncio.run(test())

    # 重ならない(前の再生が終わってから次が始まる)
    assert log == ["開始 1", "終了 1", "開始 2", "終了 2", "開始 3", "終了 3"]


def test_サーバーごとに別々に再生する():
    started: list[int] = []

    async def player(voice_client, audio: bytes) -> None:
        started.append(int(audio.decode()))
        await asyncio.sleep(0.05)

    async def test():
        queue = VoiceQueue(player)
        queue.enqueue(fake_guild(guild_id=1), b"1")
        queue.enqueue(fake_guild(guild_id=2), b"2")
        await asyncio.sleep(0.01)
        snapshot = sorted(started)  # 片方の再生が終わる前に、もう片方も始まっている
        await queue.close()
        return snapshot

    assert asyncio.run(test()) == [1, 2]


def test_退出したら待っている音声を取り消す():
    played: list[bytes] = []

    async def player(voice_client, audio: bytes) -> None:
        played.append(audio)
        await asyncio.sleep(0.05)

    async def test():
        queue = VoiceQueue(player)
        guild = fake_guild()
        for name in (b"1", b"2", b"3"):
            queue.enqueue(guild, name)
        await asyncio.sleep(0.01)  # 1 つ目の再生中
        queue.clear(guild)
        assert queue.pending(guild.id) == 0
        await asyncio.sleep(0.1)
        await queue.close()

    asyncio.run(test())

    assert played == [b"1"]


def test_ボイスチャンネルにいなければ再生を飛ばす():
    played: list[bytes] = []

    async def player(voice_client, audio: bytes) -> None:
        played.append(audio)

    async def test():
        queue = VoiceQueue(player)
        queue.enqueue(fake_guild(connected=False), b"1")
        await asyncio.sleep(0.01)
        await queue.close()

    asyncio.run(test())

    assert played == []


def test_再生でエラーが起きても次の音声に進む():
    played: list[bytes] = []

    async def player(voice_client, audio: bytes) -> None:
        if audio == b"1":
            raise RuntimeError("再生失敗")
        played.append(audio)

    async def test():
        queue = VoiceQueue(player)
        guild = fake_guild()
        queue.enqueue(guild, b"1")
        queue.enqueue(guild, b"2")
        await asyncio.sleep(0.05)
        await queue.close()

    asyncio.run(test())

    assert played == [b"2"]

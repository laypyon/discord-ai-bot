"""
読み上げ(app/tts.py)と、読み上げの順番待ち(app/voice_queue.py)のテスト。
本物の VOICEVOX と Discord は使わず、テストの中で偽物を動かして確かめる。
"""

from __future__ import annotations

import asyncio
import random
import socket
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from aiohttp import web

from app.config import VoicevoxSettings
from app.tts import (
    TTSUnavailable,
    VoiceAdjustment,
    VoicevoxClient,
    apply_adjustment,
    apply_readings,
    clean_for_speech,
    reading_of,
)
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


def mora(text: str, pitch: float = 5.0) -> dict:
    """設計図の音(モーラ)1 つ。本物には子音・母音・長さも入るが、テストに要るものだけ。"""
    return {"text": text, "pitch": pitch}


# 「辛いカレーを食べた、本当？」の設計図のアクセント句(本物の VOICEVOX の形をまねたもの)
SAMPLE_ACCENT_PHRASES = [
    {"moras": [mora("ツ"), mora("ラ"), mora("イ")], "accent": 2, "pause_mora": None, "is_interrogative": False},
    {"moras": [mora("カ"), mora("レ"), mora("ー"), mora("ヲ")], "accent": 1, "pause_mora": None, "is_interrogative": False},
    {"moras": [mora("タ"), mora("ベ"), mora("タ")], "accent": 2, "pause_mora": mora("、", 0.0), "is_interrogative": False},
    {"moras": [mora("ホ"), mora("ン"), mora("ト"), mora("ー")], "accent": 1, "pause_mora": None, "is_interrogative": True},
]


async def with_fake_voicevox(
    test, *, fail_synthesis: bool = False, bodies: list | None = None, accent_phrases: list | None = None
):
    """
    偽の VOICEVOX を起動して test(client, 受け取った問い合わせの記録) を実行する。
    bodies を渡すと、/synthesis に届いた設計図(audio_query の結果を調整したもの)をそこにためる。
    accent_phrases を渡すと、設計図のアクセント句(読み方)をそれにする。
    """
    received: list[tuple[str, dict]] = []

    async def audio_query(request: web.Request) -> web.Response:
        received.append(("audio_query", dict(request.query)))
        return web.json_response(
            {
                "accent_phrases": accent_phrases or [],
                "speedScale": 1.0,
                "pitchScale": 0.0,
                "prePhonemeLength": 0.1,
                "postPhonemeLength": 0.1,
            }
        )

    async def synthesis(request: web.Request) -> web.Response:
        received.append(("synthesis", dict(request.query)))
        if fail_synthesis:
            return web.Response(status=422)
        if bodies is not None:
            bodies.append(await request.json())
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
        result = await client.synthesize("こんにちは", speaker_id=3)
        assert result.audio == b"RIFF....WAVE"
        assert received == [
            ("audio_query", {"speaker": "3", "text": "こんにちは"}),
            ("synthesis", {"speaker": "3"}),
        ]

    asyncio.run(with_fake_voicevox(test))


def test_VOICEVOXが読んだ読み方も返す():
    async def test(client, received):
        result = await client.synthesize("辛いカレーを食べた、本当？", speaker_id=3, adjustment=VoiceAdjustment(jitter=0.05))
        # 声の震え(jitter)で高さを揺らしても、読み方は変わらない
        assert result.reading == "ツライ カレーヲ タベタ、 ホントー？"

    asyncio.run(with_fake_voicevox(test, accent_phrases=SAMPLE_ACCENT_PHRASES))


def test_読み方の取り出し():
    assert reading_of({"accent_phrases": SAMPLE_ACCENT_PHRASES}) == "ツライ カレーヲ タベタ、 ホントー？"


def test_読み方が入っていない設計図なら空():
    # 記号だけの文などで、アクセント句がないとき
    assert reading_of({"accent_phrases": []}) == ""
    assert reading_of({}) == ""


def test_調整しなければ設計図はそのまま届く():
    bodies: list = []

    async def test(client, received):
        await client.synthesize("こんにちは", speaker_id=3)

    asyncio.run(with_fake_voicevox(test, bodies=bodies))
    assert bodies[0]["speedScale"] == 1.0
    assert bodies[0]["pitchScale"] == 0.0
    assert bodies[0]["prePhonemeLength"] == 0.1


def test_声の調整が設計図に当てはめられて届く():
    bodies: list = []

    async def test(client, received):
        await client.synthesize("こんにちは", speaker_id=3, adjustment=VoiceAdjustment(speed=1.1, pitch=0.02))

    asyncio.run(with_fake_voicevox(test, bodies=bodies))
    assert bodies[0]["speedScale"] == pytest.approx(1.1)
    assert bodies[0]["pitchScale"] == pytest.approx(0.02)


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


# ------------------------------------------------------------
# 声の調整(apply_adjustment)
# ------------------------------------------------------------


def _query() -> dict:
    """VOICEVOX の設計図(audio_query の結果)の見本。"""
    return {
        "accent_phrases": [
            {"moras": [{"text": "コ", "pitch": 5.7}, {"text": "ン", "pitch": 5.8}], "pause_mora": None},
            {"moras": [{"text": "ッ", "pitch": 0.0}, {"text": "ハ", "pitch": 5.5}], "pause_mora": None},
        ],
        "speedScale": 1.0,
        "pitchScale": 0.0,
        "intonationScale": 1.0,
        "volumeScale": 1.0,
        "prePhonemeLength": 0.1,
        "postPhonemeLength": 0.1,
    }


def test_調整なしなら設計図は変わらない():
    assert apply_adjustment(_query(), VoiceAdjustment()) == _query()


def test_高さは足し_速さ抑揚音量は掛け_間は足す():
    query = apply_adjustment(
        _query(),
        VoiceAdjustment(pitch=-0.03, speed=0.9, intonation=1.2, volume=1.05, pre_phoneme=0.05, post_phoneme=-0.03),
    )

    assert query["pitchScale"] == pytest.approx(-0.03)
    assert query["speedScale"] == pytest.approx(0.9)
    assert query["intonationScale"] == pytest.approx(1.2)
    assert query["volumeScale"] == pytest.approx(1.05)
    assert query["prePhonemeLength"] == pytest.approx(0.15)
    assert query["postPhonemeLength"] == pytest.approx(0.07)


def test_間は0未満にならない():
    query = apply_adjustment(_query(), VoiceAdjustment(pre_phoneme=-0.1, post_phoneme=-0.1))

    assert query["prePhonemeLength"] == 0.0
    assert query["postPhonemeLength"] == 0.0


def test_震えは声になる音の高さだけを範囲内で揺らす():
    query = apply_adjustment(_query(), VoiceAdjustment(jitter=0.02), rng=random.Random(1))
    original = _query()

    for phrase, before in zip(query["accent_phrases"], original["accent_phrases"]):
        for mora, mora_before in zip(phrase["moras"], before["moras"]):
            if mora_before["pitch"] == 0:
                assert mora["pitch"] == 0  # 「ッ」などは揺らさない
            else:
                assert abs(mora["pitch"] - mora_before["pitch"]) <= 0.02
    # 少なくとも 1 つは実際に揺れている
    assert any(
        m["pitch"] != b["pitch"]
        for p, q in zip(query["accent_phrases"], original["accent_phrases"])
        for m, b in zip(p["moras"], q["moras"])
    )


def test_読み方を長い言葉から置き換える():
    readings = {"怜月": "れいげつ", "月": "つき"}

    assert apply_readings("怜月さん、月がきれいです。", readings) == "れいげつさん、つきがきれいです。"

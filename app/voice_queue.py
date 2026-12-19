"""
読み上げの順番待ち(キュー)。

続けて質問されても声が重ならないよう、サーバーごとに 1 列に並べて、1 つずつ再生する。
- サーバーごとに「列」と「再生係(バックグラウンドで動く処理)」を 1 つずつ持つ。
- 再生係は列の先頭から音声を取り出し、再生が終わるのを待ってから次へ進む。
- /leave のときは、そのサーバーの列を空にして、再生中の音声も止める。
"""

from __future__ import annotations

import asyncio
import io
import logging
from collections.abc import Awaitable, Callable
from typing import Any

import discord

log = logging.getLogger(__name__)

# 音声を 1 つ再生し、終わるまで待つ関数の型(テストで偽物に差し替えられるようにする)
Player = Callable[[Any, bytes], Awaitable[None]]


async def play_with_ffmpeg(voice_client: Any, audio: bytes) -> None:
    """
    WAV 形式の音声を、FFmpeg で Discord 用の形式(Opus)に変換しながら再生し、終わるまで待つ。
    FFmpeg に変換まで任せる(FFmpegOpusAudio)と、Mac に libopus を別に入れなくて済む。
    """
    loop = asyncio.get_running_loop()
    finished = asyncio.Event()

    def after(error: Exception | None) -> None:
        # 再生が終わると、discord.py の別の処理(スレッド)から呼ばれる。
        # 非同期処理の Event を安全に動かすため call_soon_threadsafe を使う
        if error is not None:
            log.error("読み上げの再生中にエラーが起きました:%s", error)
        loop.call_soon_threadsafe(finished.set)

    # pipe=True … ファイルに保存せず、メモリ上の音声データを FFmpeg に直接渡す
    source = discord.FFmpegOpusAudio(io.BytesIO(audio), pipe=True)
    voice_client.play(source, after=after)
    await finished.wait()


class VoiceQueue:
    def __init__(self, player: Player = play_with_ffmpeg) -> None:
        self._player = player
        self._queues: dict[int, asyncio.Queue[tuple[Any, bytes]]] = {}
        self._workers: dict[int, asyncio.Task[None]] = {}

    def enqueue(self, guild: Any, audio: bytes) -> None:
        """サーバー(guild)の列の最後に音声を並べる。再生係がいなければ作る。"""
        queue = self._queues.setdefault(guild.id, asyncio.Queue())
        queue.put_nowait((guild, audio))
        worker = self._workers.get(guild.id)
        if worker is None or worker.done():
            self._workers[guild.id] = asyncio.create_task(self._work(guild.id, queue))

    def pending(self, guild_id: int) -> int:
        """まだ再生していない音声の数(テストや確認用)。"""
        queue = self._queues.get(guild_id)
        return queue.qsize() if queue else 0

    def clear(self, guild: Any) -> None:
        """そのサーバーの列を空にし、再生中の音声を止める(/leave のとき)。"""
        queue = self._queues.get(guild.id)
        if queue is not None:
            while not queue.empty():
                queue.get_nowait()
                queue.task_done()
        voice_client = guild.voice_client
        if voice_client is not None and voice_client.is_playing():
            voice_client.stop()  # 止めると after が呼ばれ、再生係は次へ進む(列は空なので待機に戻る)

    async def close(self) -> None:
        """ボットを止めるときに呼ぶ。すべての再生係を止める。"""
        for worker in self._workers.values():
            worker.cancel()
        await asyncio.gather(*self._workers.values(), return_exceptions=True)
        self._workers.clear()

    async def _work(self, guild_id: int, queue: asyncio.Queue[tuple[Any, bytes]]) -> None:
        """再生係。列から 1 つずつ取り出して再生する。"""
        while True:
            guild, audio = await queue.get()
            try:
                voice_client = guild.voice_client
                if voice_client is None or not voice_client.is_connected():
                    log.info("ボイスチャンネルから抜けているので、読み上げを飛ばします")
                    continue
                await self._player(voice_client, audio)
            except discord.ClientException as e:
                # FFmpeg が入っていないときなど
                log.error("読み上げを再生できませんでした:%s(FFmpeg が入っているか確認してください)", e)
            except Exception:
                log.exception("読み上げの再生中に想定外のエラーが起きました")
            finally:
                queue.task_done()

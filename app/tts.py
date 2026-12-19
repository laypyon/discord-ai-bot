"""
VOICEVOX による音声合成。

VOICEVOX(パソコンで動く読み上げソフト)に文章を送り、音声(WAV 形式のデータ)を受け取る。
VOICEVOX のアプリを起動しておくと、settings.toml の url(初期値 http://localhost:50021)で使える。

手順は 2 回の問い合わせ:
  1. /audio_query … 文章から「読み方・高さ・速さ」などの設計図を作ってもらう
  2. /synthesis   … その設計図から音声を作ってもらう

VOICEVOX が起動していない・エラーのときは TTSUnavailable を出す。
キャラのセリフ(tts_unavailable)に置き換えるのは bot.py の役目。
"""

from __future__ import annotations

import logging
import re

import aiohttp

from app.config import VoicevoxSettings

log = logging.getLogger(__name__)


class TTSUnavailable(Exception):
    """VOICEVOX が使えない(起動していない、エラーを返した、時間がかかりすぎた)。"""


# ------------------------------------------------------------
# 読み上げ用に文章を整える
# ------------------------------------------------------------

# ```で囲んだコードブロック
_CODE_BLOCK = re.compile(r"```.*?```", re.DOTALL)
# `で囲んだコード
_INLINE_CODE = re.compile(r"`[^`]*`")
# URL
_URL = re.compile(r"https?://\S+")
# Discord のカスタム絵文字(<:名前:ID> や <a:名前:ID>)
_CUSTOM_EMOJI = re.compile(r"<a?:\w+:\d+>")
# 絵文字(よく使われる範囲)と、絵文字の形を整える見えない文字
_EMOJI = re.compile(
    "["
    "\U0001f000-\U0001faff"  # 顔・動物・食べ物・記号など
    "\U00002600-\U000027bf"  # 天気・記号など
    "\U0001f1e6-\U0001f1ff"  # 国旗
    "\ufe0f\u200d"  # 絵文字の見た目を変える見えない文字
    "]"
)
# 文字の装飾に使う記号(太字の ** や取り消し線の ~~ など)。読み上げると「アスタリスク」などと読まれてしまう
_MARKDOWN_SYMBOLS = re.compile(r"[*_~|#>]+")
_SPACES = re.compile(r"[ \t\u3000]+")


def clean_for_speech(text: str) -> str:
    """
    読み上げが不自然にならないよう、URL・コード・絵文字・装飾の記号を取り除く。
    改行は読点の代わりに空白にする。
    """
    text = _CODE_BLOCK.sub(" ", text)
    text = _INLINE_CODE.sub(" ", text)
    text = _URL.sub(" ", text)
    text = _CUSTOM_EMOJI.sub(" ", text)
    text = _EMOJI.sub("", text)
    text = _MARKDOWN_SYMBOLS.sub(" ", text)
    text = text.replace("\n", " ")
    return _SPACES.sub(" ", text).strip()


# ------------------------------------------------------------
# VOICEVOX とのやり取り
# ------------------------------------------------------------


class VoicevoxClient:
    def __init__(self, settings: VoicevoxSettings) -> None:
        self.settings = settings
        self._session: aiohttp.ClientSession | None = None

    def _get_session(self) -> aiohttp.ClientSession:
        # 通信用のセッションは、ボットが動き始めてから(非同期処理の中で)作る必要があるので、最初に使うときに作る
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                base_url=self.settings.url,
                timeout=aiohttp.ClientTimeout(total=self.settings.timeout_seconds),
            )
        return self._session

    async def close(self) -> None:
        """ボットを止めるときに呼ぶ。通信用のセッションを閉じる。"""
        if self._session is not None and not self._session.closed:
            await self._session.close()

    async def synthesize(self, text: str, speaker_id: int) -> bytes:
        """文章を音声(WAV 形式のデータ)にする。使えないときは TTSUnavailable を出す。"""
        session = self._get_session()
        params = {"speaker": str(speaker_id)}
        try:
            async with session.post("/audio_query", params={**params, "text": text}) as response:
                response.raise_for_status()
                query = await response.json()
            async with session.post("/synthesis", params=params, json=query) as response:
                response.raise_for_status()
                return await response.read()
        except aiohttp.ClientConnectorError as e:
            log.warning("VOICEVOX(%s)に接続できません。VOICEVOX のアプリが起動しているか確認してください", self.settings.url)
            raise TTSUnavailable("接続できない") from e
        except aiohttp.ClientResponseError as e:
            # 話者 ID が存在しない(422)ときなど
            log.warning("VOICEVOX がエラーを返しました(コード %s、話者 ID %s)", e.status, speaker_id)
            raise TTSUnavailable(f"エラー {e.status}") from e
        except TimeoutError as e:
            log.warning("VOICEVOX の返事が %s 秒以内に来ませんでした", self.settings.timeout_seconds)
            raise TTSUnavailable("タイムアウト") from e
        except aiohttp.ClientError as e:
            log.warning("VOICEVOX との通信でエラーが起きました:%s", e)
            raise TTSUnavailable("通信エラー") from e

    async def speaker_ids(self) -> set[int]:
        """VOICEVOX で使える話者 ID の一覧を返す(起動時のチェック用)。使えないときは TTSUnavailable を出す。"""
        session = self._get_session()
        try:
            async with session.get("/speakers") as response:
                response.raise_for_status()
                speakers = await response.json()
        except (aiohttp.ClientError, TimeoutError) as e:
            raise TTSUnavailable("話者の一覧を取得できない") from e
        # 1 人のキャラに「ノーマル」「あまあま」などのスタイルがあり、スタイルごとに ID がある
        return {style["id"] for speaker in speakers for style in speaker.get("styles", [])}

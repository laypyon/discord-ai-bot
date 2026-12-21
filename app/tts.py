"""
VOICEVOX による音声合成。

VOICEVOX(パソコンで動く読み上げソフト)に文章を送り、音声(WAV 形式のデータ)を受け取る。
VOICEVOX のアプリを起動しておくと、settings.toml の url(初期値 http://localhost:50021)で使える。

手順は 2 回の問い合わせ:
  1. /audio_query … 文章から「読み方・高さ・速さ」などの設計図を作ってもらう
  2. /synthesis   … その設計図から音声を作ってもらう

1 と 2 の間で、感情に合わせて設計図の「高さ・速さ・抑揚・音量・前後の間」を調整する
(VoiceAdjustment。値は persona.toml の [emotions.○○] に書く)。
設計図には VOICEVOX がどう読むか(カタカナ)も入っているので、音声と一緒に返す(読み間違いを見つけるため)。

VOICEVOX が起動していない・エラーのときは TTSUnavailable を出す。
キャラのセリフ(tts_unavailable)に置き換えるのは bot.py の役目。
"""

from __future__ import annotations

import logging
import random
import re
from dataclasses import dataclass
from typing import Any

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


def apply_readings(text: str, readings: dict[str, str]) -> str:
    """
    読み方の決まった言葉を、読み(ひらがななど)に置き換える(persona.toml の [readings])。
    例:{"怜月": "れいげつ"} なら「怜月さん」→「れいげつさん」(VOICEVOX が「れえつき」と読み違えるため)。
    長い言葉から置き換える(短い言葉が、長い言葉の一部を先に置き換えてしまわないように)。
    """
    for word in sorted(readings, key=len, reverse=True):
        text = text.replace(word, readings[word])
    return text


# ------------------------------------------------------------
# 感情に合わせた声の調整
# ------------------------------------------------------------


@dataclass(frozen=True)
class VoiceAdjustment:
    """
    声の調整。初期値のままなら、VOICEVOX の標準の読み方になる。
    VOICEVOX の設計図(audio_query)の項目に、次のように当てはめる。
    """

    pitch: float = 0.0  # 声の高さ。pitchScale に足す(0 で変えない、+ で高く)
    speed: float = 1.0  # 話す速さ。speedScale に掛ける(1 で変えない、1.1 で 1 割速く)
    intonation: float = 1.0  # 抑揚の強さ。intonationScale に掛ける
    volume: float = 1.0  # 音量。volumeScale に掛ける
    pre_phoneme: float = 0.0  # 話し始める前の間(秒)。prePhonemeLength に足す(- で短く)
    post_phoneme: float = 0.0  # 話し終えた後の間(秒)。postPhonemeLength に足す
    # 声の震え。VOICEVOX にはない項目なので、音(モーラ)ごとの高さに ±jitter のランダムな揺れを足して作る
    jitter: float = 0.0


NO_ADJUSTMENT = VoiceAdjustment()


def apply_adjustment(query: dict[str, Any], adjustment: VoiceAdjustment, rng: random.Random | None = None) -> dict[str, Any]:
    """
    VOICEVOX の設計図(audio_query の結果)に声の調整を当てはめる(query をそのまま書き換えて返す)。
    rng はテストで揺れを決まった値にするためのもの。ふだんは省略する。
    """
    query["pitchScale"] = query.get("pitchScale", 0.0) + adjustment.pitch
    query["speedScale"] = query.get("speedScale", 1.0) * adjustment.speed
    query["intonationScale"] = query.get("intonationScale", 1.0) * adjustment.intonation
    query["volumeScale"] = query.get("volumeScale", 1.0) * adjustment.volume
    # 間はマイナスにできないので、0 未満にならないようにする
    query["prePhonemeLength"] = max(0.0, query.get("prePhonemeLength", 0.1) + adjustment.pre_phoneme)
    query["postPhonemeLength"] = max(0.0, query.get("postPhonemeLength", 0.1) + adjustment.post_phoneme)

    if adjustment.jitter > 0:
        rng = rng or random.Random()
        for phrase in query.get("accent_phrases", []):
            for mora in phrase.get("moras", []):
                # 高さが 0 の音(無声音、「ッ」など)は声にならないので、揺らさない
                if mora.get("pitch", 0) > 0:
                    mora["pitch"] += rng.uniform(-adjustment.jitter, adjustment.jitter)
    return query


# ------------------------------------------------------------
# VOICEVOX が読んだ読み方
# ------------------------------------------------------------


def reading_of(query: dict[str, Any]) -> str:
    """
    VOICEVOX の設計図(audio_query の結果)から、実際の読み方をカタカナで取り出す。
    読み間違いを見つけるため(ログや試聴ツールに出す)。
    設計図は「アクセント句」(ひと続きに読むまとまり)に分かれていて、句ごとに音(モーラ)のカタカナが入っている。
    句の区切りは空白、句の後の間(息つぎ)は「、」、問いかけの上がり調子は「？」で表す。
    例:「辛いカレーを食べた、本当？」→「ツライ カレーヲ タベタ、 ホントー？」
    """
    parts = []
    for phrase in query.get("accent_phrases", []):
        part = "".join(mora.get("text", "") for mora in phrase.get("moras", []))
        if phrase.get("is_interrogative"):
            part += "？"
        if phrase.get("pause_mora"):
            part += "、"
        parts.append(part)
    return " ".join(parts)


@dataclass(frozen=True)
class Synthesis:
    """音声合成の結果。"""

    audio: bytes  # 音声(WAV 形式のデータ)
    reading: str  # VOICEVOX が読んだ読み方(カタカナ。reading_of を参照)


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

    async def synthesize(self, text: str, speaker_id: int, adjustment: VoiceAdjustment = NO_ADJUSTMENT) -> Synthesis:
        """
        文章を音声(WAV 形式のデータ)にし、VOICEVOX が読んだ読み方と一緒に返す。
        adjustment で声を調整する(感情に合わせるため)。使えないときは TTSUnavailable を出す。
        """
        session = self._get_session()
        params = {"speaker": str(speaker_id)}
        try:
            async with session.post("/audio_query", params={**params, "text": text}) as response:
                response.raise_for_status()
                query = await response.json()
            # 読み方は声の調整の前に取り出す(調整は高さや速さだけで、読み方は変えないが、念のため)
            reading = reading_of(query)
            apply_adjustment(query, adjustment)
            async with session.post("/synthesis", params=params, json=query) as response:
                response.raise_for_status()
                return Synthesis(audio=await response.read(), reading=reading)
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

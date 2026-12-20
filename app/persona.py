"""
キャラ定義(personas/<キャラID>/persona.toml)の読み込みとチェック。

- personas/ の中のフォルダを 1 つずつ読み込む。
  ただし、名前が _ や . で始まるフォルダ(_template など)と、
  settings.toml の disabled_personas に書いたキャラは読み込まない。
- 問題は 1 件目で止めずに全キャラ分を集め、最後にまとめて PersonaError で知らせる
  (キャラ定義をまとめて直せるようにするため)。

このファイルには、キャラ固有の言葉(口調やセリフ)を書かないこと。
キャラが話す言葉は、すべて persona.toml から読む。
"""

from __future__ import annotations

import re
import tomllib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from app.tts import VoiceAdjustment

# ボット共通のコマンド名。キャラのコマンド名と重なると登録できないので、チェックに使う。
RESERVED_COMMAND_NAMES = frozenset({"characters", "join", "leave", "history_clear", "askall", "talk"})

# アイコン画像に使える形式(Discord がアイコンにできる画像の形式)
AVATAR_SUFFIXES = (".png", ".jpg", ".jpeg", ".gif", ".webp")

# コマンド名のルール:小文字の英数字・_・- のみ、1〜32 文字
# (Discord の決まりを、分かりやすさのために少し厳しめにしたもの)
COMMAND_NAME_MAX = 32
_COMMAND_NAME_CHARS = re.compile(r"[a-z0-9_-]+")

# コマンド説明文の最大文字数(Discord の決まり)
COMMAND_DESCRIPTION_MAX = 100

# テーマカラーの形式:"#" + 16 進数 6 桁(例:"#FF6699")
_COLOR_PATTERN = re.compile(r"#[0-9A-Fa-f]{6}")

PERSONA_FILE_NAME = "persona.toml"

# 感情の ID のうち、必ず書いてほしいもの。感情の指定がないときや、知らない感情のときはこれを使う
NORMAL_EMOTION = "normal"
# 感情の ID のルール:小文字の英字で始まり、小文字の英数字と _ だけ(Gemini に一覧として渡すため、分かりやすい形にそろえる)
_EMOTION_ID = re.compile(r"[a-z][a-z0-9_]*")
# 感情ごとの声の調整に書ける項目と、使える範囲(最小, 最大)。
# 範囲は VOICEVOX のアプリで調整できる範囲をもとに決めた(極端な値で聞き取れなくなるのを防ぐため)
EMOTION_ADJUSTMENT_RANGES: dict[str, tuple[float, float]] = {
    "pitch": (-0.15, 0.15),
    "speed": (0.5, 2.0),
    "intonation": (0.0, 2.0),
    "volume": (0.0, 2.0),
    "pre_phoneme": (-0.1, 1.0),
    "post_phoneme": (-0.1, 1.0),
    "jitter": (0.0, 0.05),
}
_EMOTION_KEYS = ("label", "description", "speaker_id", *EMOTION_ADJUSTMENT_RANGES)


# ------------------------------------------------------------
# 読み込んだキャラを表すデータ
# ------------------------------------------------------------


@dataclass(frozen=True)
class Sentence:
    """キャラの発言の 1 文と、その文の感情(感情 ID。persona.toml の [emotions.○○] の ○○)。"""

    text: str
    emotion: str = NORMAL_EMOTION


# キャラの発言(文の並び)。Gemini の回答も、固定のセリフもこの形で扱う
Speech = tuple[Sentence, ...]


def speech_text(speech: Speech | list[Sentence]) -> str:
    """文の並びを、感情を付けないふつうの文章にする(ログの文字数や、ほかのキャラに渡すときに使う)。"""
    return "".join(sentence.text for sentence in speech)


@dataclass(frozen=True)
class PersonaMessages:
    """エラーなどのときにキャラが話すセリフ。文ごとに感情が付いている。"""

    rate_limited: Speech  # Gemini の利用制限(429)・混雑(503)のとき
    error: Speech  # その他のエラーのとき
    tts_unavailable: Speech  # VOICEVOX が使えないとき
    cooldown: Speech  # 連続質問を待ってもらうとき


@dataclass(frozen=True)
class PersonaVoice:
    """読み上げの声。"""

    speaker_id: int  # VOICEVOX の話者 ID
    credit_name: str  # クレジット表記(例:「VOICEVOX:○○」)


@dataclass(frozen=True)
class Emotion:
    """キャラの感情 1 つ分。感情ごとに声の種類(スタイル)や高さ・速さなどを変えられる。"""

    id: str  # 例:"joy"
    label: str  # 例:「喜び」
    description: str  # どんなときに使う感情か(Gemini に選んでもらうときの説明)
    speaker_id: int | None  # 声の種類を変えるときの VOICEVOX の話者 ID。None なら [voice] の voicevox_speaker_id
    adjustment: VoiceAdjustment  # 高さ・速さなどの調整


@dataclass(frozen=True)
class Persona:
    id: str
    display_name: str
    command_name: str
    command_description: str
    introduction: str
    system_prompt: str = field(repr=False)  # 長いので、print したときは省略する
    second_person: str
    max_chars_text: int
    max_chars_voice: int
    messages: PersonaMessages
    voice: PersonaVoice
    embed_color: int  # "#FF6699" を数値 0xFF6699 にしたもの(discord.py はこの形で受け取る)
    avatar_path: Path | None  # アイコン画像の場所。なければ None
    emotions: tuple[Emotion, ...] = ()  # 感情の一覧(persona.toml に書いた順。"normal" を必ず含む)
    # ほかのキャラの呼び方(キャラ ID → 呼び方)。例:{"hisyo": "神崎"}。書いていないキャラは表示名で呼ぶ
    call_names: dict[str, str] = field(default_factory=dict, hash=False)
    # 読み上げのときの読み方(言葉 → 読み)。例:{"怜月": "れいげつ"}。どのキャラが話すときにも使う
    readings: dict[str, str] = field(default_factory=dict, hash=False)

    def emotion(self, emotion_id: str | None) -> Emotion:
        """感情 ID から感情を返す。指定がない・知らない感情なら「normal」を返す。"""
        by_id = {e.id: e for e in self.emotions}
        found = by_id.get(emotion_id or NORMAL_EMOTION) or by_id.get(NORMAL_EMOTION)
        if found is None:
            # persona.py のチェックを通ったキャラでは起きない(テストなどで直接作ったとき用)
            return Emotion(NORMAL_EMOTION, NORMAL_EMOTION, "", None, VoiceAdjustment())
        return found

    def speaker_id_for(self, emotion: Emotion) -> int:
        """その感情で使う VOICEVOX の話者 ID(感情で声の種類を変えないなら、いつもの声)。"""
        return emotion.speaker_id if emotion.speaker_id is not None else self.voice.speaker_id

    def emotion_ids(self) -> list[str]:
        """感情 ID の一覧(persona.toml に書いた順)。Gemini に選んでもらう選択肢になる。"""
        return [e.id for e in self.emotions]

    def all_speaker_ids(self) -> list[int]:
        """このキャラが使う話者 ID の一覧(起動時に VOICEVOX にあるかを確かめるため)。重複は除く。"""
        ids = [self.voice.speaker_id] + [e.speaker_id for e in self.emotions if e.speaker_id is not None]
        return list(dict.fromkeys(ids))


@dataclass(frozen=True)
class LoadResult:
    personas: list[Persona]  # 読み込めたキャラ(フォルダ名の順)
    warnings: list[str]  # 起動は止めないが、知らせておきたいこと


class PersonaError(Exception):
    """キャラ定義に問題があるときのエラー。見つかった問題をすべて problems に持つ。"""

    def __init__(self, problems: list[str]) -> None:
        super().__init__(f"キャラ定義に {len(problems)} 件の問題があります")
        self.problems = problems

    def report(self) -> str:
        """画面に出すための、問題の一覧の文章を作る。"""
        lines = [f"[キャラ定義エラー] {len(self.problems)} 件の問題があります。修正してから起動し直してください。"]
        lines += [f"  - {problem}" for problem in self.problems]
        return "\n".join(lines)


# ------------------------------------------------------------
# 値のチェック係
# ------------------------------------------------------------


def _type_name(value: Any) -> str:
    """エラー文用に、値の種類を日本語で表す。"""
    if isinstance(value, bool):
        return "true/false"
    if isinstance(value, int):
        return "整数"
    if isinstance(value, float):
        return "小数"
    if isinstance(value, str):
        return "文字列"
    if isinstance(value, list):
        return "配列"
    if isinstance(value, dict):
        return "表"
    return type(value).__name__


class _PersonaReader:
    """
    1 つの persona.toml から値を取り出してチェックする係。
    問題を見つけても止まらず problems にためていき、その項目は None を返す。
    """

    def __init__(self, where: str) -> None:
        self.where = where  # エラー文の先頭に付ける場所(例:personas/hisyo/persona.toml)
        self.problems: list[str] = []

    def add(self, message: str) -> None:
        self.problems.append(f"{self.where}: {message}")

    def table(self, data: dict[str, Any], name: str) -> dict[str, Any] | None:
        value = data.get(name)
        if value is None:
            self.add(f"必須の表 [{name}] がありません")
            return None
        if not isinstance(value, dict):
            self.add(f"[{name}] は表として書いてください")
            return None
        return value

    def text(self, data: dict[str, Any], key: str, label: str | None = None) -> str | None:
        """必須の文字列。label はエラー文に出す名前(表の中の項目なら "messages.error" など)。"""
        label = label or key
        if key not in data:
            self.add(f'必須項目 "{label}" がありません')
            return None
        value = data[key]
        if not isinstance(value, str):
            self.add(f'"{label}" は文字列で書いてください(今は {_type_name(value)})')
            return None
        if not value.strip():
            self.add(f'"{label}" が空です')
            return None
        return value.strip()

    def integer(self, data: dict[str, Any], key: str, minimum: int, label: str | None = None) -> int | None:
        label = label or key
        if key not in data:
            self.add(f'必須項目 "{label}" がありません')
            return None
        value = data[key]
        # True/False も Python では整数扱いになるので、先に除く
        if isinstance(value, bool) or not isinstance(value, int):
            self.add(f'"{label}" は整数で書いてください(今は {_type_name(value)})')
            return None
        if value < minimum:
            self.add(f'"{label}" は {minimum} 以上にしてください(今は {value})')
            return None
        return value

    def number(self, data: dict[str, Any], key: str, minimum: float, maximum: float, label: str) -> float | None:
        """範囲の決まった数(整数でも小数でもよい)。"""
        value = data[key]
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            self.add(f'"{label}" は数で書いてください(今は {_type_name(value)})')
            return None
        if not minimum <= value <= maximum:
            self.add(f'"{label}" は {minimum} 〜 {maximum} の範囲にしてください(今は {value})')
            return None
        return float(value)


# ------------------------------------------------------------
# 1 キャラ分のチェック
# ------------------------------------------------------------


def _check_command_name(r: _PersonaReader, name: str) -> bool:
    """コマンド名のルールを確かめる。問題がなければ True。"""
    ok = True
    if re.search(r"[A-Z]", name):
        r.add(f'command_name "{name}" に大文字が含まれています(小文字の英数字・_・- のみ使えます)')
        ok = False
    elif not _COMMAND_NAME_CHARS.fullmatch(name):
        r.add(f'command_name "{name}" に使えない文字が含まれています(小文字の英数字・_・- のみ使えます)')
        ok = False
    if len(name) > COMMAND_NAME_MAX:
        r.add(f'command_name "{name}" が長すぎます({COMMAND_NAME_MAX} 文字以内、今は {len(name)} 文字)')
        ok = False
    return ok


_MESSAGE_KEYS = ("rate_limited", "error", "tts_unavailable", "cooldown")


def _read_speech(r: _PersonaReader, table: dict[str, Any], key: str) -> Speech | None:
    """
    固定のセリフを 1 つ読む。次のどちらの書き方でもよい。
      error = "…"                                      … 全体を「normal」の 1 文として扱う
      error = [{ emotion = "sadness", text = "…" }, …]  … 文ごとに感情を付ける
    感情 ID が [emotions.○○] にあるかは、感情を読んだあとで確かめる(_check_speech_emotions)。
    """
    label = f"messages.{key}"
    if key not in table:
        r.add(f'必須項目 "{label}" がありません')
        return None
    value = table[key]
    if isinstance(value, str):
        text = r.text(table, key, label=label)
        return (Sentence(text),) if text is not None else None
    if not isinstance(value, list) or not value:
        r.add(f'"{label}" は文字列か、{{ emotion = "…", text = "…" }} の並びで書いてください')
        return None

    before = len(r.problems)
    sentences: list[Sentence] = []
    for number, item in enumerate(value, start=1):
        item_label = f"{label} の {number} 文目"
        if not isinstance(item, dict):
            r.add(f'{item_label} は {{ emotion = "…", text = "…" }} の形で書いてください')
            continue
        unknown = [k for k in item if k not in ("emotion", "text")]
        if unknown:
            r.add(f'{item_label} に知らない項目があります:{", ".join(unknown)}(書ける項目:emotion, text)')
        text = r.text(item, "text", label=f"{item_label}の text")
        emotion = r.text(item, "emotion", label=f"{item_label}の emotion")
        if text is not None and emotion is not None:
            sentences.append(Sentence(text, emotion))
    return tuple(sentences) if len(r.problems) == before else None


def _check_speech_emotions(r: _PersonaReader, messages: PersonaMessages, emotion_ids: set[str]) -> None:
    """固定のセリフに書いた感情 ID が、[emotions.○○] にあるかを確かめる。"""
    for key in _MESSAGE_KEYS:
        for number, sentence in enumerate(getattr(messages, key), start=1):
            if sentence.emotion not in emotion_ids:
                r.add(
                    f'messages.{key} の {number} 文目の emotion "{sentence.emotion}" は [emotions.○○] にありません'
                    f'(ある感情:{", ".join(sorted(emotion_ids))})'
                )


def _read_text_table(r: _PersonaReader, data: dict[str, Any], name: str) -> dict[str, str]:
    """「名前 = "文字列"」だけを並べる任意の表([call_names] [readings])を読む。なければ空。"""
    if name not in data:
        return {}
    table = data[name]
    if not isinstance(table, dict):
        r.add(f"[{name}] は表として書いてください")
        return {}
    values: dict[str, str] = {}
    for key, value in table.items():
        if not isinstance(value, str) or not value.strip():
            r.add(f'[{name}] の "{key}" は空でない文字列で書いてください')
            continue
        values[key] = value.strip()
    return values


def _read_emotions(r: _PersonaReader, table: dict[str, Any]) -> tuple[Emotion, ...] | None:
    """[emotions.○○] の表をすべて読む。問題があれば r にためて None を返す。"""
    before = len(r.problems)
    emotions: list[Emotion] = []
    for emotion_id, data in table.items():
        name = f"emotions.{emotion_id}"
        if not _EMOTION_ID.fullmatch(emotion_id):
            r.add(f'感情の ID "{emotion_id}" に使えない文字があります(小文字の英字で始め、小文字の英数字と _ だけにしてください)')
            continue
        if not isinstance(data, dict):
            r.add(f"[{name}] は表として書いてください")
            continue

        unknown = [key for key in data if key not in _EMOTION_KEYS]
        if unknown:
            r.add(f'[{name}] に知らない項目があります:{", ".join(unknown)}(書ける項目:{", ".join(_EMOTION_KEYS)})')

        label = r.text(data, "label", label=f"{name}.label")
        description = r.text(data, "description", label=f"{name}.description")
        speaker_id = None
        if "speaker_id" in data:
            speaker_id = r.integer(data, "speaker_id", minimum=0, label=f"{name}.speaker_id")
        values = {
            key: r.number(data, key, low, high, label=f"{name}.{key}")
            for key, (low, high) in EMOTION_ADJUSTMENT_RANGES.items()
            if key in data
        }
        if label is None or description is None or None in values.values():
            continue
        emotions.append(Emotion(emotion_id, label, description, speaker_id, VoiceAdjustment(**values)))

    if NORMAL_EMOTION not in table:
        r.add(f'必須の表 [emotions.{NORMAL_EMOTION}] がありません(感情の指定がないときに使う、ふだんの声です)')

    # 表示名(label)が重なると、どの感情か見分けられなくなるため
    labels: dict[str, list[str]] = {}
    for emotion in emotions:
        labels.setdefault(emotion.label, []).append(emotion.id)
    for label, ids in labels.items():
        if len(ids) > 1:
            r.add(f'感情の label "{label}" が複数の感情で使われています:{", ".join(ids)}')

    return tuple(emotions) if len(r.problems) == before else None


def _load_one(folder: Path, where: str) -> tuple[Persona | None, list[str]]:
    """
    1 つのキャラのフォルダを読み込む。
    戻り値:(読み込めたキャラ、または None, 見つかった問題の一覧)
    """
    r = _PersonaReader(where)

    try:
        with (folder / PERSONA_FILE_NAME).open("rb") as f:
            data = tomllib.load(f)
    except tomllib.TOMLDecodeError as e:
        r.add(f"TOML の書き方に誤りがあります({e})")
        return None, r.problems

    # --- 基本の項目 ---
    persona_id = r.text(data, "id")
    if persona_id is not None and persona_id != folder.name:
        r.add(f'id "{persona_id}" がフォルダ名 "{folder.name}" と一致しません(id はフォルダ名と同じにしてください)')

    display_name = r.text(data, "display_name")

    command_name = r.text(data, "command_name")
    if command_name is not None and not _check_command_name(r, command_name):
        command_name = None

    command_description = r.text(data, "command_description")
    if command_description is not None and len(command_description) > COMMAND_DESCRIPTION_MAX:
        r.add(
            f"command_description が長すぎます"
            f"({COMMAND_DESCRIPTION_MAX} 文字以内、今は {len(command_description)} 文字)"
        )

    introduction = r.text(data, "introduction")
    system_prompt = r.text(data, "system_prompt")
    second_person = r.text(data, "second_person")

    max_chars_text = r.integer(data, "max_chars_text", minimum=1)
    max_chars_voice = r.integer(data, "max_chars_voice", minimum=1)
    if max_chars_text is not None and max_chars_voice is not None and max_chars_voice > max_chars_text:
        r.add(
            f"max_chars_voice ({max_chars_voice}) は max_chars_text ({max_chars_text}) 以下にしてください"
        )

    # --- テーマカラー ---
    embed_color: int | None = None
    color_text = r.text(data, "embed_color")
    if color_text is not None:
        if _COLOR_PATTERN.fullmatch(color_text):
            embed_color = int(color_text[1:], 16)
        else:
            r.add(f'embed_color "{color_text}" の形式が違います("#FF6699" のように # と 16 進数 6 桁で書いてください)')

    # --- アイコン画像(任意) ---
    avatar_path: Path | None = None
    if "avatar" in data:
        avatar = r.text(data, "avatar")
        if avatar is not None:
            # フォルダの外のファイルを指せないように、ファイル名だけを許す
            if Path(avatar).name != avatar or avatar in (".", ".."):
                r.add(f'avatar "{avatar}" にはフォルダ名を含めず、ファイル名だけを書いてください')
            elif Path(avatar).suffix.lower() not in AVATAR_SUFFIXES:
                # キャラの名前とアイコンで送るとき、Discord がアイコンにできる形式だけを使える
                r.add(f'avatar "{avatar}" は使えない形式です({"・".join(AVATAR_SUFFIXES)} のどれかにしてください)')
            elif not (folder / avatar).is_file():
                r.add(f'avatar に書いたファイル "{avatar}" が {folder.parent.name}/{folder.name}/ にありません')
            else:
                avatar_path = folder / avatar

    # --- [messages] キャラのセリフ ---
    messages: PersonaMessages | None = None
    messages_table = r.table(data, "messages")
    if messages_table is not None:
        speeches = {key: _read_speech(r, messages_table, key) for key in _MESSAGE_KEYS}
        if all(value is not None for value in speeches.values()):
            messages = PersonaMessages(**speeches)

    # --- [voice] 読み上げの声 ---
    voice: PersonaVoice | None = None
    voice_table = r.table(data, "voice")
    if voice_table is not None:
        speaker_id = r.integer(voice_table, "voicevox_speaker_id", minimum=0, label="voice.voicevox_speaker_id")
        credit_name = r.text(voice_table, "credit_name", label="voice.credit_name")
        if speaker_id is not None and credit_name is not None:
            voice = PersonaVoice(speaker_id=speaker_id, credit_name=credit_name)

    # --- [call_names] ほかのキャラの呼び方、[readings] 読み上げの読み方(どちらも任意) ---
    call_names = _read_text_table(r, data, "call_names")
    readings = _read_text_table(r, data, "readings")

    # --- [emotions.○○] 感情ごとの声 ---
    emotions: tuple[Emotion, ...] | None = None
    emotions_table = r.table(data, "emotions")
    if emotions_table is not None:
        emotions = _read_emotions(r, emotions_table)
    if messages is not None and emotions is not None:
        _check_speech_emotions(r, messages, {e.id for e in emotions})

    if r.problems:
        return None, r.problems

    # ここまで来たら、すべての項目が正しく読めている
    persona = Persona(
        id=persona_id,
        display_name=display_name,
        command_name=command_name,
        command_description=command_description,
        introduction=introduction,
        system_prompt=system_prompt,
        second_person=second_person,
        max_chars_text=max_chars_text,
        max_chars_voice=max_chars_voice,
        messages=messages,
        voice=voice,
        embed_color=embed_color,
        avatar_path=avatar_path,
        emotions=emotions,
        call_names=call_names,
        readings=readings,
    )
    return persona, []


# ------------------------------------------------------------
# 全キャラの読み込み
# ------------------------------------------------------------


def load_personas(
    personas_dir: Path,
    disabled_ids: tuple[str, ...] | list[str] = (),
    reserved_command_names: frozenset[str] = RESERVED_COMMAND_NAMES,
) -> LoadResult:
    """
    personas_dir の中の全キャラを読み込んでチェックする。
    問題が 1 件でもあれば、全部の問題を集めて PersonaError を出す。
    """
    dir_label = personas_dir.name  # エラー文では「personas/…」のように短く表示する
    if not personas_dir.is_dir():
        raise PersonaError([f"{dir_label}/ フォルダがありません"])

    problems: list[str] = []
    warnings: list[str] = []
    disabled = set(disabled_ids)

    # 読み込む候補のフォルダ(名前順にして、毎回同じ順番になるようにする)
    all_folders = sorted(p for p in personas_dir.iterdir() if p.is_dir())
    candidates = [p for p in all_folders if not p.name.startswith(("_", "."))]

    # disabled_personas に、存在しないキャラ ID が書かれていたら警告(止めはしない)
    existing_names = {p.name for p in candidates}
    for disabled_id in sorted(disabled - existing_names):
        warnings.append(
            f'settings.toml の disabled_personas に書かれた "{disabled_id}" というキャラは {dir_label}/ にありません(無視します)'
        )

    enabled = [p for p in candidates if p.name not in disabled]
    if not enabled:
        raise PersonaError(
            [f"有効なキャラが 1 人もいません。{dir_label}/ にキャラのフォルダを作るか、settings.toml の disabled_personas を見直してください"]
        )

    personas: list[Persona] = []
    for folder in enabled:
        where = f"{dir_label}/{folder.name}/{PERSONA_FILE_NAME}"
        if not (folder / PERSONA_FILE_NAME).is_file():
            problems.append(f"{where}: ファイルがありません(キャラにしないフォルダは、名前を _ で始めてください)")
            continue
        persona, found = _load_one(folder, where)
        problems += found
        if persona is not None:
            personas.append(persona)

    # --- コマンド名の重複チェック(キャラ同士、共通コマンドとの重複) ---
    reserved_list = ", ".join(sorted(reserved_command_names))
    users: dict[str, list[str]] = {}  # コマンド名 → 使っているキャラ ID の一覧
    for persona in personas:
        if persona.command_name in reserved_command_names:
            problems.append(
                f'{dir_label}/{persona.id}/{PERSONA_FILE_NAME}: command_name "{persona.command_name}" は'
                f"ボット共通のコマンド名なので使えません(使えない名前:{reserved_list})"
            )
        users.setdefault(persona.command_name, []).append(persona.id)
    for command_name, ids in users.items():
        if len(ids) > 1:
            problems.append(f'command_name "{command_name}" が複数のキャラで使われています:{", ".join(ids)}')

    # --- 呼び方:ほかのキャラの ID で書く ---
    ids = {p.id for p in personas}
    for persona in personas:
        where = f"{dir_label}/{persona.id}/{PERSONA_FILE_NAME}"
        if persona.id in persona.call_names:
            problems.append(f'{where}: [call_names] に自分の ID "{persona.id}" は書けません(ほかのキャラの呼び方を書きます)')
        for other_id in sorted(set(persona.call_names) - ids - {persona.id}):
            # 無効にしたキャラや、消したキャラのこともあるので、止めずに知らせる
            warnings.append(f'{where}: [call_names] の "{other_id}" というキャラはいません(無視します)')

    # --- 読み方:同じ言葉に違う読み方を書かない(どのキャラが話すときにも同じ読み方を使うため) ---
    seen_readings: dict[str, tuple[str, str]] = {}  # 言葉 → (読み, 書いたキャラ ID)
    for persona in personas:
        for word, reading in persona.readings.items():
            if word in seen_readings and seen_readings[word][0] != reading:
                problems.append(
                    f'[readings] の "{word}" の読み方が、キャラによって違います:'
                    f'{seen_readings[word][1]} は "{seen_readings[word][0]}"、{persona.id} は "{reading}"'
                )
            seen_readings.setdefault(word, (reading, persona.id))

    # --- 表示名の重複チェック ---
    # 会話の履歴では、ボットの発言がどのキャラのものかを表示名で見分けるため、重なってはいけない
    names: dict[str, list[str]] = {}  # 表示名 → 使っているキャラ ID の一覧
    for persona in personas:
        names.setdefault(persona.display_name, []).append(persona.id)
    for display_name, ids in names.items():
        if len(ids) > 1:
            problems.append(f'display_name "{display_name}" が複数のキャラで使われています:{", ".join(ids)}')

    if problems:
        raise PersonaError(problems)

    return LoadResult(personas=personas, warnings=warnings)

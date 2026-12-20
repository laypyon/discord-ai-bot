"""
テスト共通の道具(pytest が自動で読み込むファイル)。

テストでは本物の personas/ を使わず、一時フォルダにテスト用のキャラを作って確かめる。
こうすると、本物のキャラを変えてもテストが壊れない。
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable

import pytest


def _toml_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, str):
        # JSON の文字列の書き方は、TOML の "..." の書き方とほぼ同じなので流用する
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, list):
        return "[" + ", ".join(_toml_value(v) for v in value) + "]"
    if isinstance(value, dict):
        # 並びの中の表は { emotion = "joy", text = "…" } の形(インラインテーブル)で書く
        return "{ " + ", ".join(f"{_toml_key(k)} = {_toml_value(v)}" for k, v in value.items()) + " }"
    raise TypeError(f"テスト用の TOML に書けない値です: {value!r}")


def _toml_key(key: str) -> str:
    """英数字・_・- だけのキーはそのまま、それ以外(日本語など)は "…" で囲む。"""
    return key if re.fullmatch(r"[A-Za-z0-9_-]+", key) else json.dumps(key, ensure_ascii=False)


def to_toml(data: dict[str, Any], prefix: str = "") -> str:
    """辞書を TOML の文章にする(テスト用の簡単なもの)。表の中の表は [emotions.normal] の形で書く。"""
    lines: list[str] = []
    tables: list[tuple[str, dict[str, Any]]] = []
    for key, value in data.items():
        if isinstance(value, dict):
            tables.append((f"{prefix}{key}", value))
        else:
            lines.append(f"{_toml_key(key)} = {_toml_value(value)}")
    text = "\n".join(lines) + "\n" if lines else ""
    for name, table in tables:
        text += f"\n[{name}]\n" + to_toml(table, prefix=f"{name}.")
    return text


def valid_persona_data(persona_id: str) -> dict[str, Any]:
    """チェックを全部通る、テスト用のキャラ定義。"""
    return {
        "id": persona_id,
        "display_name": f"テスト{persona_id}",
        "command_name": f"ask_{persona_id}",
        "command_description": "テスト用のキャラです",
        "introduction": "テスト用の一言紹介",
        "system_prompt": "あなたはテスト用のキャラです。",
        "second_person": "あなた",
        "max_chars_text": 300,
        "max_chars_voice": 120,
        "embed_color": "#123ABC",
        "messages": {
            "rate_limited": "混雑中",
            "error": "エラー",
            "tts_unavailable": "読み上げ不可",
            "cooldown": "少し待って",
        },
        "voice": {"voicevox_speaker_id": 1, "credit_name": "VOICEVOX:テスト"},
        "emotions": {
            "normal": {"label": "普通", "description": "ふだんの受け答え"},
            "joy": {"label": "喜び", "description": "嬉しいとき", "speaker_id": 2, "speed": 1.1},
        },
    }


@pytest.fixture
def personas_dir(tmp_path: Path) -> Path:
    """一時フォルダの中に作った、空の personas/ フォルダ。"""
    path = tmp_path / "personas"
    path.mkdir()
    return path


@pytest.fixture
def make_persona(personas_dir: Path) -> Callable[..., Path]:
    """
    テスト用のキャラを作る関数を返す。
      make_persona("alice")                                … 正しいキャラを作る
      make_persona("alice", change={"max_chars_text": 0}) … 一部の値を変えて作る
      make_persona("alice", remove=["introduction"])      … 一部の項目を消して作る
    """

    def _make(
        folder: str,
        change: dict[str, Any] | None = None,
        remove: list[str] | tuple[str, ...] = (),
    ) -> Path:
        data = valid_persona_data(folder)
        data.update(change or {})
        for key in remove:
            # "messages.error" のように . で区切ると、表の中の項目を消せる
            if "." in key:
                table, sub = key.split(".", 1)
                del data[table][sub]
            else:
                del data[key]
        folder_path = personas_dir / folder
        folder_path.mkdir(exist_ok=True)
        (folder_path / "persona.toml").write_text(to_toml(data), encoding="utf-8")
        return folder_path

    return _make

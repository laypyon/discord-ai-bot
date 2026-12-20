"""
キャラ定義のチェック(app/persona.py)のテスト。

実行方法(プロジェクト直下で):pytest
"""

from __future__ import annotations

import shutil
import tomllib
from pathlib import Path

import pytest

from app import config
from app.persona import PersonaError, Sentence, load_personas


def problems_of(personas_dir: Path, **kwargs) -> list[str]:
    """読み込みが失敗することを確かめ、見つかった問題の一覧を返す。"""
    with pytest.raises(PersonaError) as excinfo:
        load_personas(personas_dir, **kwargs)
    return excinfo.value.problems


# ------------------------------------------------------------
# 正しく読み込めるとき
# ------------------------------------------------------------


def test_正しいキャラを名前順に読み込める(personas_dir, make_persona):
    make_persona("bob")
    make_persona("alice")

    result = load_personas(personas_dir)

    assert [p.id for p in result.personas] == ["alice", "bob"]
    alice = result.personas[0]
    assert alice.command_name == "ask_alice"
    assert alice.embed_color == 0x123ABC
    assert alice.messages.error == (Sentence("エラー", "normal"),)  # ただの文字列は「normal」の 1 文
    assert alice.voice.speaker_id == 1
    assert alice.avatar_path is None
    assert result.warnings == []


def test_アンダースコアで始まるフォルダは読み込まない(personas_dir, make_persona):
    make_persona("alice")
    (personas_dir / "_template").mkdir()  # persona.toml がなくてもエラーにならない

    result = load_personas(personas_dir)

    assert [p.id for p in result.personas] == ["alice"]


def test_無効にしたキャラは読み込まない(personas_dir, make_persona):
    make_persona("alice")
    make_persona("bob", remove=["introduction"])  # 無効にしたキャラは、中身に問題があっても無視する

    result = load_personas(personas_dir, disabled_ids=["bob"])

    assert [p.id for p in result.personas] == ["alice"]


def test_存在しないキャラを無効にすると警告だけ出る(personas_dir, make_persona):
    make_persona("alice")

    result = load_personas(personas_dir, disabled_ids=["nobody"])

    assert [p.id for p in result.personas] == ["alice"]
    assert len(result.warnings) == 1
    assert '"nobody"' in result.warnings[0]


def test_アイコン画像があれば読み込める(personas_dir, make_persona):
    folder = make_persona("alice", change={"avatar": "avatar.png"})
    (folder / "avatar.png").write_bytes(b"dummy")

    result = load_personas(personas_dir)

    assert result.personas[0].avatar_path == folder / "avatar.png"


# ------------------------------------------------------------
# 問題があるとき
# ------------------------------------------------------------


def test_必須項目がないとエラー(personas_dir, make_persona):
    make_persona("alice", remove=["max_chars_voice"])

    problems = problems_of(personas_dir)

    assert problems == ['personas/alice/persona.toml: 必須項目 "max_chars_voice" がありません']


def test_表の中の必須項目がないとエラー(personas_dir, make_persona):
    make_persona("alice", remove=["messages.cooldown"])

    problems = problems_of(personas_dir)

    assert problems == ['personas/alice/persona.toml: 必須項目 "messages.cooldown" がありません']


def test_表そのものがないとエラー(personas_dir, make_persona):
    make_persona("alice", remove=["voice"])

    problems = problems_of(personas_dir)

    assert problems == ["personas/alice/persona.toml: 必須の表 [voice] がありません"]


def test_問題は1件目で止めずに全キャラ分まとめて出る(personas_dir, make_persona):
    make_persona("alice", remove=["introduction", "second_person"])
    make_persona("bob", remove=["max_chars_voice"])

    problems = problems_of(personas_dir)

    assert len(problems) == 3
    assert any("alice" in p and "introduction" in p for p in problems)
    assert any("alice" in p and "second_person" in p for p in problems)
    assert any("bob" in p and "max_chars_voice" in p for p in problems)


def test_エラー表示の形(personas_dir, make_persona):
    make_persona("alice", remove=["max_chars_voice"])

    with pytest.raises(PersonaError) as excinfo:
        load_personas(personas_dir)

    assert excinfo.value.report() == (
        "[キャラ定義エラー] 1 件の問題があります。修正してから起動し直してください。\n"
        '  - personas/alice/persona.toml: 必須項目 "max_chars_voice" がありません'
    )


@pytest.mark.parametrize(
    ("key", "value", "expected"),
    [
        ("display_name", 123, '"display_name" は文字列で書いてください(今は 整数)'),
        ("max_chars_text", "300", '"max_chars_text" は整数で書いてください(今は 文字列)'),
        ("max_chars_text", True, '"max_chars_text" は整数で書いてください(今は true/false)'),
        ("max_chars_voice", 0, '"max_chars_voice" は 1 以上にしてください(今は 0)'),
        ("system_prompt", "   ", '"system_prompt" が空です'),
    ],
)
def test_型や値の間違いはエラー(personas_dir, make_persona, key, value, expected):
    make_persona("alice", change={key: value})

    problems = problems_of(personas_dir)

    assert problems == [f"personas/alice/persona.toml: {expected}"]


def test_idとフォルダ名が違うとエラー(personas_dir, make_persona):
    make_persona("alice", change={"id": "bob"})

    problems = problems_of(personas_dir)

    assert len(problems) == 1
    assert 'id "bob" がフォルダ名 "alice" と一致しません' in problems[0]


@pytest.mark.parametrize(
    ("command_name", "expected"),
    [
        ("Ask-Onee", "に大文字が含まれています"),
        ("ask alice", "に使えない文字が含まれています"),
        ("ask_ありす", "に使えない文字が含まれています"),
        ("a" * 33, "が長すぎます(32 文字以内、今は 33 文字)"),
    ],
)
def test_コマンド名のルール違反はエラー(personas_dir, make_persona, command_name, expected):
    make_persona("alice", change={"command_name": command_name})

    problems = problems_of(personas_dir)

    assert len(problems) == 1
    assert expected in problems[0]


def test_コマンド名は32文字ちょうどならよい(personas_dir, make_persona):
    make_persona("alice", change={"command_name": "a" * 32})

    assert load_personas(personas_dir).personas[0].command_name == "a" * 32


def test_キャラ同士でコマンド名が重複するとエラー(personas_dir, make_persona):
    make_persona("alice", change={"command_name": "ask_same"})
    make_persona("bob", change={"command_name": "ask_same"})

    problems = problems_of(personas_dir)

    assert problems == ['command_name "ask_same" が複数のキャラで使われています:alice, bob']


def test_キャラ同士で表示名が重複するとエラー(personas_dir, make_persona):
    make_persona("alice", change={"display_name": "同じ名前"})
    make_persona("bob", change={"display_name": "同じ名前"})

    problems = problems_of(personas_dir)

    assert problems == ['display_name "同じ名前" が複数のキャラで使われています:alice, bob']


def test_無効にしたキャラとは表示名が同じでもよい(personas_dir, make_persona):
    make_persona("alice", change={"display_name": "同じ名前"})
    make_persona("bob", change={"display_name": "同じ名前"})

    result = load_personas(personas_dir, disabled_ids=["bob"])

    assert [p.id for p in result.personas] == ["alice"]


@pytest.mark.parametrize("reserved", ["characters", "join", "leave"])
def test_共通コマンドと同じ名前はエラー(personas_dir, make_persona, reserved):
    make_persona("alice", change={"command_name": reserved})

    problems = problems_of(personas_dir)

    assert len(problems) == 1
    assert "ボット共通のコマンド名なので使えません" in problems[0]


def test_説明文が100文字を超えるとエラー(personas_dir, make_persona):
    make_persona("alice", change={"command_description": "あ" * 101})

    problems = problems_of(personas_dir)

    assert len(problems) == 1
    assert "100 文字以内、今は 101 文字" in problems[0]


def test_説明文は100文字ちょうどならよい(personas_dir, make_persona):
    make_persona("alice", change={"command_description": "あ" * 100})

    load_personas(personas_dir)  # エラーにならなければ成功


@pytest.mark.parametrize("color", ["FF6699", "#FF669", "#GG6699", "red"])
def test_テーマカラーの形式が違うとエラー(personas_dir, make_persona, color):
    make_persona("alice", change={"embed_color": color})

    problems = problems_of(personas_dir)

    assert len(problems) == 1
    assert "embed_color" in problems[0]


def test_音声の文字数がテキストより多いとエラー(personas_dir, make_persona):
    make_persona("alice", change={"max_chars_text": 100, "max_chars_voice": 200})

    problems = problems_of(personas_dir)

    assert len(problems) == 1
    assert "max_chars_voice (200) は max_chars_text (100) 以下にしてください" in problems[0]


def test_アイコン画像のファイルがないとエラー(personas_dir, make_persona):
    make_persona("alice", change={"avatar": "avatar.png"})

    problems = problems_of(personas_dir)

    assert len(problems) == 1
    assert '"avatar.png" が personas/alice/ にありません' in problems[0]


def test_アイコン画像にフォルダ名を含めるとエラー(personas_dir, make_persona):
    make_persona("alice", change={"avatar": "../secret.png"})

    problems = problems_of(personas_dir)

    assert len(problems) == 1
    assert "ファイル名だけを書いてください" in problems[0]


def test_TOMLの書き方の誤りはエラー(personas_dir, make_persona):
    make_persona("alice")
    (personas_dir / "bob").mkdir()
    (personas_dir / "bob" / "persona.toml").write_text('id = "bob\n', encoding="utf-8")  # " の閉じ忘れ

    problems = problems_of(personas_dir)

    assert len(problems) == 1
    assert problems[0].startswith("personas/bob/persona.toml: TOML の書き方に誤りがあります")


def test_persona_tomlがないフォルダはエラー(personas_dir, make_persona):
    make_persona("alice")
    (personas_dir / "bob").mkdir()

    problems = problems_of(personas_dir)

    assert len(problems) == 1
    assert "personas/bob/persona.toml: ファイルがありません" in problems[0]


def test_有効なキャラが0人ならエラー(personas_dir, make_persona):
    make_persona("alice")

    problems = problems_of(personas_dir, disabled_ids=["alice"])

    assert len(problems) == 1
    assert "有効なキャラが 1 人もいません" in problems[0]


# ------------------------------------------------------------
# 本物のファイルの確認
# ------------------------------------------------------------


def test_本物のpersonasフォルダのキャラが全員読み込める():
    """personas/ のキャラを書き換えたときに、間違いがないかをこのテストで確かめられる。"""
    result = load_personas(config.PERSONAS_DIR)

    assert len(result.personas) >= 1


def test_ひな形をコピーするとそのまま読み込める(personas_dir):
    """_template/persona.toml が、コピーしただけで正しいキャラ定義になっていることを確かめる。"""
    template = config.PERSONAS_DIR / "_template" / "persona.toml"
    template_id = tomllib.loads(template.read_text(encoding="utf-8"))["id"]
    (personas_dir / template_id).mkdir()
    shutil.copy(template, personas_dir / template_id / "persona.toml")

    result = load_personas(personas_dir)

    assert [p.id for p in result.personas] == [template_id]


def test_アイコンにできない形式の画像はエラー(personas_dir, make_persona):
    folder = make_persona("alice", change={"avatar": "avatar.bmp"})
    (folder / "avatar.bmp").write_bytes(b"dummy")

    problems = problems_of(personas_dir)

    assert len(problems) == 1
    assert 'avatar "avatar.bmp" は使えない形式です' in problems[0]


def test_アイコン画像の拡張子は大文字でもよい(personas_dir, make_persona):
    folder = make_persona("alice", change={"avatar": "avatar.JPG"})
    (folder / "avatar.JPG").write_bytes(b"dummy")

    assert load_personas(personas_dir).personas[0].avatar_path == folder / "avatar.JPG"


def test_共通コマンドと同じコマンド名はエラー_history_clear(personas_dir, make_persona):
    make_persona("alice", change={"command_name": "history_clear"})

    problems = problems_of(personas_dir)

    assert len(problems) == 1
    assert "history_clear" in problems[0]


def test_共通コマンドと同じコマンド名はエラー_askall(personas_dir, make_persona):
    make_persona("alice", change={"command_name": "askall"})

    assert "askall" in problems_of(personas_dir)[0]


def test_共通コマンドと同じコマンド名はエラー_talk(personas_dir, make_persona):
    make_persona("alice", change={"command_name": "talk"})

    assert "talk" in problems_of(personas_dir)[0]


# ------------------------------------------------------------
# 感情ごとの声 [emotions.○○]
# ------------------------------------------------------------


def _emotions(**extra) -> dict:
    """テスト用の感情の表(normal と、指定したもの)。"""
    return {"normal": {"label": "普通", "description": "ふだん"}, **extra}


def test_感情を書いた順に読み込める(personas_dir, make_persona):
    make_persona("alice")

    alice = load_personas(personas_dir).personas[0]

    assert [e.id for e in alice.emotions] == ["normal", "joy"]
    joy = alice.emotion("joy")
    assert joy.label == "喜び"
    assert joy.adjustment.speed == 1.1
    assert joy.adjustment.pitch == 0.0  # 書かなかった項目は変えない


def test_感情ごとの話者IDと_いつもの声(personas_dir, make_persona):
    make_persona("alice")

    alice = load_personas(personas_dir).personas[0]

    assert alice.speaker_id_for(alice.emotion("joy")) == 2  # 感情で声の種類を変えている
    assert alice.speaker_id_for(alice.emotion("normal")) == 1  # [voice] の voicevox_speaker_id
    assert alice.all_speaker_ids() == [1, 2]


def test_知らない感情や指定なしはnormalになる(personas_dir, make_persona):
    make_persona("alice")

    alice = load_personas(personas_dir).personas[0]

    assert alice.emotion(None).id == "normal"
    assert alice.emotion("unknown").id == "normal"


def test_emotionsの表がないとエラー(personas_dir, make_persona):
    make_persona("alice", remove=["emotions"])

    assert problems_of(personas_dir) == ["personas/alice/persona.toml: 必須の表 [emotions] がありません"]


def test_normalがないとエラー(personas_dir, make_persona):
    make_persona("alice", remove=["emotions.normal"])

    problems = problems_of(personas_dir)

    assert len(problems) == 1
    assert "必須の表 [emotions.normal] がありません" in problems[0]


def test_感情の問題はまとめて出る(personas_dir, make_persona):
    make_persona(
        "alice",
        change={
            "emotions": _emotions(
                Bad={"label": "大文字", "description": "x"},
                joy={"label": "喜び", "speed": 3.0, "pich": 0.1},
                fun={"label": "普通", "description": "x", "speaker_id": "79", "jitter": True},
            )
        },
    )

    problems = [p.split(": ", 1)[1] for p in problems_of(personas_dir)]

    assert problems == [
        '感情の ID "Bad" に使えない文字があります(小文字の英字で始め、小文字の英数字と _ だけにしてください)',
        "[emotions.joy] に知らない項目があります:pich"
        "(書ける項目:label, description, speaker_id, pitch, speed, intonation, volume, pre_phoneme, post_phoneme, jitter)",
        '必須項目 "emotions.joy.description" がありません',
        '"emotions.joy.speed" は 0.5 〜 2.0 の範囲にしてください(今は 3.0)',
        '"emotions.fun.speaker_id" は整数で書いてください(今は 文字列)',
        '"emotions.fun.jitter" は数で書いてください(今は true/false)',
    ]


def test_感情のlabelが重なるとエラー(personas_dir, make_persona):
    make_persona("alice", change={"emotions": _emotions(calm={"label": "普通", "description": "落ち着き"})})

    problems = problems_of(personas_dir)

    assert len(problems) == 1
    assert '感情の label "普通" が複数の感情で使われています:normal, calm' in problems[0]


def test_調整の値は整数で書いてもよい(personas_dir, make_persona):
    make_persona("alice", change={"emotions": _emotions(loud={"label": "大声", "description": "x", "volume": 2})})

    alice = load_personas(personas_dir).personas[0]

    assert alice.emotion("loud").adjustment.volume == 2.0


# ------------------------------------------------------------
# 固定のセリフ [messages] の感情
# ------------------------------------------------------------


def _messages(**change) -> dict:
    base = {"rate_limited": "混雑中", "error": "エラー", "tts_unavailable": "読み上げ不可", "cooldown": "少し待って"}
    return {**base, **change}


def test_セリフは文ごとに感情を書ける(personas_dir, make_persona):
    make_persona(
        "alice",
        change={"messages": _messages(error=[{"emotion": "joy", "text": "あら。"}, {"emotion": "normal", "text": "もう一度。"}])},
    )

    alice = load_personas(personas_dir).personas[0]

    assert alice.messages.error == (Sentence("あら。", "joy"), Sentence("もう一度。", "normal"))


def test_セリフの感情や書き方の誤りはまとめて出る(personas_dir, make_persona):
    make_persona(
        "alice",
        change={
            "messages": _messages(
                error=[{"emotion": "anger", "text": "む。"}, {"emotion": "joy", "txt": "x"}],
                cooldown=[],
                rate_limited=["ただの文字列"],
            )
        },
    )

    problems = [p.split(": ", 1)[1] for p in problems_of(personas_dir)]

    assert problems == [
        "messages.rate_limited の 1 文目 は { emotion = \"…\", text = \"…\" } の形で書いてください",
        "messages.error の 2 文目 に知らない項目があります:txt(書ける項目:emotion, text)",
        '必須項目 "messages.error の 2 文目の text" がありません',
        '"messages.cooldown" は文字列か、{ emotion = "…", text = "…" } の並びで書いてください',
    ]


def test_セリフにない感情を書くとエラー(personas_dir, make_persona):
    make_persona("alice", change={"messages": _messages(error=[{"emotion": "anger", "text": "む。"}])})

    problems = problems_of(personas_dir)

    assert len(problems) == 1
    assert 'messages.error の 1 文目の emotion "anger" は [emotions.○○] にありません' in problems[0]


# ------------------------------------------------------------
# ほかのキャラの呼び方 [call_names]、読み上げの読み方 [readings]
# ------------------------------------------------------------


def test_呼び方と読み方を読み込める(personas_dir, make_persona):
    make_persona("alice", change={"call_names": {"bob": "ボブさん"}, "readings": {"亜利寿": "ありす"}})
    make_persona("bob")

    alice, bob = load_personas(personas_dir).personas

    assert alice.call_names == {"bob": "ボブさん"}
    assert alice.readings == {"亜利寿": "ありす"}
    assert bob.call_names == {} and bob.readings == {}  # 書かなければ空


def test_いないキャラの呼び方は警告だけ(personas_dir, make_persona):
    make_persona("alice", change={"call_names": {"carol": "キャロル"}})

    result = load_personas(personas_dir)

    assert result.warnings == ['personas/alice/persona.toml: [call_names] の "carol" というキャラはいません(無視します)']


def test_呼び方と読み方の誤りはエラー(personas_dir, make_persona):
    make_persona("alice", change={"call_names": {"alice": "私"}, "readings": {"亜利寿": "ありす"}})
    make_persona("bob", change={"readings": {"亜利寿": "ありじゅ"}})
    make_persona("carol", change={"call_names": {"bob": ""}})

    problems = problems_of(personas_dir)

    assert problems == [
        'personas/carol/persona.toml: [call_names] の "bob" は空でない文字列で書いてください',
        'personas/alice/persona.toml: [call_names] に自分の ID "alice" は書けません(ほかのキャラの呼び方を書きます)',
        '[readings] の "亜利寿" の読み方が、キャラによって違います:alice は "ありす"、bob は "ありじゅ"',
    ]

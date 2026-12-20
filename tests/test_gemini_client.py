"""
Gemini とのやり取り(app/gemini_client.py)のテスト。
本物の Gemini には接続せず、偽物のクライアントを差し込んで確かめる。
"""

from __future__ import annotations

import asyncio
import dataclasses
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from google.genai import errors, types

from app import config
from app.gemini_client import (
    GeminiClient,
    GeminiError,
    GeminiRateLimited,
    build_system_instruction,
    build_talk_instruction,
    parse_speech,
    truncate_answer,
    truncate_speech,
)
from app.persona import Sentence, load_personas, speech_text


@pytest.fixture
def persona(personas_dir, make_persona):
    make_persona("alice", change={"system_prompt": "あなたはアリスです。", "second_person": "君"})
    return load_personas(personas_dir).personas[0]


def response_with_text(text: str | None, finish_reason: str = "STOP") -> types.GenerateContentResponse:
    """Gemini の返事の形を、本物と同じ型で作る。"""
    parts = [types.Part(text=text)] if text is not None else None
    content = types.Content(role="model", parts=parts) if parts else None
    return types.GenerateContentResponse(candidates=[types.Candidate(content=content, finish_reason=finish_reason)])


def speech_json(*sentences: tuple[str, str] | str) -> str:
    """
    Gemini が返す JSON の文字列を作る。文字列だけなら「normal」の文にする。
    例:speech_json("こんにちは。", ("joy", "嬉しい。"))
    """
    items = [
        {"emotion": "normal", "text": s} if isinstance(s, str) else {"emotion": s[0], "text": s[1]} for s in sentences
    ]
    return json.dumps({"sentences": items}, ensure_ascii=False)


def answer_response(*sentences: tuple[str, str] | str) -> types.GenerateContentResponse:
    """文と感情の組の JSON を返す、Gemini の返事。"""
    return response_with_text(speech_json(*sentences))


def make_client(
    *, returns=None, raises=None, timeout_seconds: float = 30, fallback_models: tuple[str, ...] = ()
) -> tuple[GeminiClient, AsyncMock]:
    """
    偽物の SDK クライアントを差し込んだ GeminiClient を作る。
    raises にリストを渡すと、呼ばれるたびに順番に使う(例外なら出し、それ以外なら返す)。
    予備のモデルは、指定しなければ使わない(テストを分かりやすくするため)。
    """
    generate = AsyncMock(return_value=returns, side_effect=raises)
    fake_sdk = MagicMock()
    fake_sdk.aio.models.generate_content = generate
    settings = dataclasses.replace(
        config.load_settings().gemini,
        model="main-model",
        timeout_seconds=timeout_seconds,
        fallback_models=fallback_models,
    )
    return GeminiClient(api_key="dummy", settings=settings, client=fake_sdk), generate


# ------------------------------------------------------------
# 指示文と切り詰め
# ------------------------------------------------------------


def test_システム指示はキャラの設定の後ろに共通ルールが付く(persona):
    text = build_system_instruction(persona, asker_name="山田", max_chars=120)

    assert text.startswith("あなたはアリスです。\n\n# 共通ルール\n")
    assert "「君」と呼ぶ" in text
    assert "「山田」さん" in text
    assert "120 文字以内" in text


def test_最大文字数以内ならそのまま():
    assert truncate_answer("  短い回答。  ", 10) == "短い回答。"


def test_長すぎるときは文の切れ目で切る():
    text = "一文目です。二文目です。三文目はとても長くて入りきりません"

    assert truncate_answer(text, 15) == "一文目です。二文目です。"


def test_切れ目が前のほうにしかないときは途中で切って三点リーダー():
    text = "短い。" + "あ" * 50

    result = truncate_answer(text, 20)

    assert result == "短い。" + "あ" * 16 + "…"
    assert len(result) == 20


# ------------------------------------------------------------
# Gemini の呼び出し
# ------------------------------------------------------------


def test_回答を受け取れる(persona):
    client, generate = make_client(returns=answer_response("こんにちは。", ("joy", "会えて嬉しい。")))

    answer = asyncio.run(client.ask(persona, "山田", "やあ", max_chars=100))

    assert answer == (Sentence("こんにちは。", "normal"), Sentence("会えて嬉しい。", "joy"))
    kwargs = generate.call_args.kwargs
    assert kwargs["model"] == "main-model"  # 本命のモデルを使う
    assert kwargs["contents"] == "# 今回の質問\n[山田] やあ"  # 履歴なしなら今回の質問だけ
    assert kwargs["config"].system_instruction.startswith("あなたはアリスです。")
    assert kwargs["config"].thinking_config.thinking_level == types.ThinkingLevel.LOW
    assert kwargs["config"].temperature is None  # Gemini 3 系では temperature を使わない
    # JSON の形を指定し、感情はキャラの感情 ID からだけ選ばせる
    assert kwargs["config"].response_mime_type == "application/json"
    item = kwargs["config"].response_json_schema["properties"]["sentences"]["items"]
    assert item["properties"]["emotion"]["enum"] == ["normal", "joy"]


def test_長い回答はコード側でも切り詰める(persona):
    client, _ = make_client(returns=answer_response("あ" * 200))

    answer = asyncio.run(client.ask(persona, "山田", "やあ", max_chars=100))

    assert len(speech_text(answer)) == 100


@pytest.mark.parametrize(
    "error",
    [
        errors.ClientError(429, {"error": {"code": 429, "message": "Resource exhausted"}}),  # 利用制限
        errors.ServerError(503, {"error": {"code": 503, "message": "high demand"}}),  # 混雑
    ],
)
def test_429と503は時間を置けば直るエラーになる(persona, error):
    client, _ = make_client(raises=error)

    with pytest.raises(GeminiRateLimited):
        asyncio.run(client.ask(persona, "山田", "やあ", max_chars=100))


@pytest.mark.parametrize(
    "error",
    [
        errors.ClientError(400, {"error": {"code": 400, "message": "API key not valid"}}),
        errors.ServerError(500, {"error": {"code": 500, "message": "Internal error"}}),
        ConnectionError("ネットワークの不調"),
    ],
)
def test_その他の失敗はふつうのエラーになる(persona, error):
    client, _ = make_client(raises=error)

    with pytest.raises(GeminiError) as excinfo:
        asyncio.run(client.ask(persona, "山田", "やあ", max_chars=100))

    assert not isinstance(excinfo.value, GeminiRateLimited)


def test_空の回答はエラーになる(persona):
    client, _ = make_client(returns=response_with_text(None, finish_reason="SAFETY"))

    with pytest.raises(GeminiError):
        asyncio.run(client.ask(persona, "山田", "やあ", max_chars=100))


def test_時間がかかりすぎるとエラーになる(persona):
    async def slow(**kwargs):
        await asyncio.sleep(1)

    client, _ = make_client(raises=slow, timeout_seconds=0.05)

    with pytest.raises(GeminiError):
        asyncio.run(client.ask(persona, "山田", "やあ", max_chars=100))



# ------------------------------------------------------------
# 予備のモデルでのやり直し
# ------------------------------------------------------------

BUSY = errors.ServerError(503, {"error": {"code": 503, "message": "high demand"}})
LIMITED = errors.ClientError(429, {"error": {"code": 429, "message": "Resource exhausted"}})
SERVER_ERROR = errors.ServerError(500, {"error": {"code": 500, "message": "Internal error"}})
INVALID_KEY = errors.ClientError(400, {"error": {"code": 400, "message": "API key not valid"}})
SLOW = "slow"  # 返事が来ない(タイムアウトになる)ことを表す印


def make_fallback_client(outcomes: list, fallback_models=("backup-1",)) -> tuple[GeminiClient, AsyncMock]:
    """
    呼ばれるたびに outcomes を順番に使う偽物のクライアントを作る。
    例外なら出し、SLOW なら時間切れになるまで待ち、それ以外ならそのまま返す。
    """
    remaining = list(outcomes)

    async def fake_generate(**kwargs):
        outcome = remaining.pop(0)
        if outcome == SLOW:
            await asyncio.sleep(1)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    return make_client(raises=fake_generate, timeout_seconds=0.05, fallback_models=fallback_models)


def called_models(generate: AsyncMock) -> list[str]:
    return [call.kwargs["model"] for call in generate.call_args_list]


def ask(client: GeminiClient, persona) -> str:
    """質問して、回答を(感情を付けない)ふつうの文章で返す。"""
    return speech_text(asyncio.run(client.ask(persona, "山田", "やあ", max_chars=100)))


@pytest.mark.parametrize(
    "first_failure",
    [BUSY, LIMITED, SERVER_ERROR, SLOW, ConnectionError("通信エラー"), response_with_text(None, "SAFETY")],
    ids=["混雑", "利用制限", "サーバーの不調", "返事が来ない", "通信エラー", "空の回答"],
)
def test_本命で回答を得られなければ予備のモデルで答える(persona, first_failure):
    client, generate = make_fallback_client([first_failure, answer_response("予備の回答")])

    assert ask(client, persona) == "予備の回答"
    assert called_models(generate) == ["main-model", "backup-1"]


def test_予備は書いた順に試す(persona):
    client, generate = make_fallback_client(
        [SLOW, BUSY, answer_response("2つ目の予備の回答")], fallback_models=("backup-1", "backup-2")
    )

    assert ask(client, persona) == "2つ目の予備の回答"
    assert called_models(generate) == ["main-model", "backup-1", "backup-2"]


def test_本命が答えれば予備は使わない(persona):
    client, generate = make_fallback_client([answer_response("本命の回答")])

    assert ask(client, persona) == "本命の回答"
    assert called_models(generate) == ["main-model"]


def test_APIキーの誤りではやり直さない(persona):
    client, generate = make_fallback_client([INVALID_KEY])

    with pytest.raises(GeminiError) as excinfo:
        ask(client, persona)

    assert not isinstance(excinfo.value, GeminiRateLimited)
    assert called_models(generate) == ["main-model"]


def test_全部だめで途中に混雑があれば利用制限のエラー(persona):
    client, generate = make_fallback_client([SLOW, BUSY])

    with pytest.raises(GeminiRateLimited):
        ask(client, persona)
    assert called_models(generate) == ["main-model", "backup-1"]


def test_全部だめで混雑がなければふつうのエラー(persona):
    client, _ = make_fallback_client([SLOW, SERVER_ERROR])

    with pytest.raises(GeminiError) as excinfo:
        ask(client, persona)

    assert not isinstance(excinfo.value, GeminiRateLimited)


def test_本命と同じモデルを予備に書いても2回は使わない():
    settings = dataclasses.replace(config.load_settings().gemini, model="a", fallback_models=("a", "b", "b"))

    assert settings.models_in_order == ("a", "b")


# ------------------------------------------------------------
# /askall:ほかのキャラの回答
# ------------------------------------------------------------


def test_ほかのキャラの回答は今回の質問の後ろに渡す():
    from app.gemini_client import build_contents
    from app.history import HistoryLine

    contents = build_contents([], "山田", "質問", others=[HistoryLine("テストbob", "bobの回答")])

    assert contents == (
        "# 今回の質問\n[山田] 質問\n\n"
        "# 同じ質問への、ほかのキャラの回答(先に答えた順)\n[テストbob] bobの回答"
    )


def test_ほかのキャラの回答があるときだけ扱い方のルールを足す(personas_dir, make_persona):
    from app.gemini_client import build_system_instruction
    from app.persona import load_personas

    make_persona("alice")
    alice = load_personas(personas_dir).personas[0]

    assert "同じ質問に先に答えた別の人物" in build_system_instruction(alice, "山田", 100, others=True)
    assert "同じ質問に先に答えた別の人物" not in build_system_instruction(alice, "山田", 100)


# ------------------------------------------------------------
# /talk:キャラ同士の会話
# ------------------------------------------------------------


def _alice(personas_dir, make_persona):
    from app.persona import load_personas

    make_persona("alice")
    return load_personas(personas_dir).personas[0]


def test_会話の本文はお題とそれまでの発言と次の話し手():
    from app.gemini_client import build_talk_contents
    from app.history import HistoryLine

    contents = build_talk_contents(
        [HistoryLine("佐藤", "明日は休み")],
        "山田",
        "休日の過ごし方",
        [HistoryLine("テストbob", "私は読書かな")],
        "テストalice",
    )

    assert contents == (
        "# これまでの会話(古い順)\n[佐藤] 明日は休み\n\n"
        "# お題\n[山田] 休日の過ごし方\n\n"
        "# このお題での会話(古い順)\n[テストbob] 私は読書かな\n\n"
        "# 次は [テストalice] の発言"
    )


def test_最初の発言では話を切り出させ最後の発言では締めくくらせる(personas_dir, make_persona):
    from app.gemini_client import build_talk_instruction

    alice = _alice(personas_dir, make_persona)

    first = build_talk_instruction(alice, "山田", ["テストbob"], 100, turn_index=0, total_turns=4)
    middle = build_talk_instruction(alice, "山田", ["テストbob"], 100, turn_index=1, total_turns=4)
    last = build_talk_instruction(alice, "山田", ["テストbob"], 100, turn_index=3, total_turns=4)

    assert "話を切り出す" in first and "締めくくる" not in first
    assert "話を切り出す" not in middle and "締めくくる" not in middle
    assert "締めくくる" in last
    # 参加者・二人称・文字数・自分の発言の見分け方を伝える
    assert "テストbob と、山田 さんが出したお題について会話している" in middle
    assert "「あなた」と呼ぶこと" in middle
    assert "100 文字以内" in middle
    assert "[テストalice] の発言は、自分の発言" in middle


def test_会話でも読み上げ向けのルールを足せる(personas_dir, make_persona):
    from app.gemini_client import build_talk_instruction

    alice = _alice(personas_dir, make_persona)

    assert "読み上げ" in build_talk_instruction(alice, "山田", ["b"], 100, 1, 4, voice=True)
    assert "読み上げ" not in build_talk_instruction(alice, "山田", ["b"], 100, 1, 4)


def test_talkは最大文字数に収めた発言を返す(persona):
    from app.history import HistoryLine

    client, generate = make_client(returns=answer_response("あ" * 50))

    speech = asyncio.run(
        client.talk(persona, "山田", "お題", ["テストbob"], max_chars=10, turn_index=0, total_turns=2,
                    transcript=[HistoryLine("テストbob", "やあ")])
    )

    assert len(speech_text(speech)) <= 10
    contents = generate.call_args.kwargs["contents"]
    assert "# このお題での会話(古い順)\n[テストbob] やあ" in contents
    assert contents.endswith("の発言")


# ------------------------------------------------------------
# 文ごとの感情(段階 12)
# ------------------------------------------------------------


def test_共通ルールで感情の一覧と選び方を伝える(persona):
    for text in (
        build_system_instruction(persona, asker_name="山田", max_chars=120),
        build_talk_instruction(persona, "山田", ["b"], 100, 0, 2),
    ):
        assert "1 文ずつに分け" in text
        assert "  - normal(普通):ふだんの受け答え" in text
        assert "  - joy(喜び):嬉しいとき" in text


def test_知らない感情はnormalにし空の文は捨てる(persona):
    speech = parse_speech(speech_json(("angry", "む。"), "  ", ("joy", " やった。 ")), persona)

    assert speech == (Sentence("む。", "normal"), Sentence("やった。", "joy"))


@pytest.mark.parametrize(
    "text",
    ["JSON ではない", "[]", '{"sentences": "文"}', '{"sentences": [{"emotion": "joy"}]}', '{"sentences": []}', '{"sentences": [{"emotion": "joy", "text": " "}]}'],
    ids=["JSONでない", "配列", "文が文字列", "textがない", "文が0個", "空の文だけ"],
)
def test_形の違う回答は読み取れない(persona, text):
    from app.gemini_client import InvalidResponse

    with pytest.raises(InvalidResponse):
        parse_speech(text, persona)


def test_形の違う回答なら予備のモデルでやり直す(persona):
    client, generate = make_fallback_client([response_with_text("JSON ではない"), answer_response("予備の回答")])

    assert ask(client, persona) == "予備の回答"
    assert called_models(generate) == ["main-model", "backup-1"]


def test_全部のモデルが形の違う回答ならふつうのエラー(persona):
    client, _ = make_fallback_client([response_with_text("x"), response_with_text("y")])

    with pytest.raises(GeminiError) as excinfo:
        ask(client, persona)
    assert not isinstance(excinfo.value, GeminiRateLimited)


def test_文の並びは入りきる文だけ残す():
    speech = (Sentence("一文目。", "joy"), Sentence("二文目です。"), Sentence("三文目は入らない。"))

    assert truncate_speech(speech, 10) == (Sentence("一文目。", "joy"), Sentence("二文目です。"))


def test_1文目だけで長すぎるときはその文を短くする():
    speech = (Sentence("あ" * 30, "joy"), Sentence("二文目。"))

    result = truncate_speech(speech, 10)

    assert len(result) == 1
    assert result[0].emotion == "joy"
    assert len(result[0].text) == 10


def test_ほかのキャラの呼び方を共通ルールで伝える(persona):
    names = {"テストbob": "ボブ殿"}

    assert "「テストbob」のことを呼ぶときは「ボブ殿」と呼ぶこと。" in build_system_instruction(persona, "山田", 100, call_names=names)
    assert "「テストbob」のことを呼ぶときは「ボブ殿」と呼ぶこと。" in build_talk_instruction(
        persona, "山田", ["テストbob"], 100, 0, 2, call_names=names
    )
    assert "呼ぶときは「" not in build_system_instruction(persona, "山田", 100)  # 決めていなければ足さない


# ------------------------------------------------------------
# 調子の悪いモデルを飛ばす(ModelHealth)
# ------------------------------------------------------------


class FakeClock:
    """時間を手で進められる時計。"""

    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def health_client(outcomes: list, fallback_models=("backup-1",), busy=300, limited=3600):
    """調子の記録に、手で進められる時計を使うクライアント。"""
    from app.gemini_client import ModelHealth

    client, generate = make_fallback_client(outcomes, fallback_models=fallback_models)
    client.settings = dataclasses.replace(client.settings, busy_skip_seconds=busy, rate_limited_skip_seconds=limited)
    clock = FakeClock()
    client.health = ModelHealth(client.settings, clock=clock)
    return client, generate, clock


QUOTA_WITH_DELAY = errors.ClientError(
    429,
    {"error": {"code": 429, "message": "Resource exhausted",
               "details": [{"@type": "type.googleapis.com/google.rpc.RetryInfo", "retryDelay": "37s"}]}},
)


def test_Googleが示した待ち時間を読める():
    from app.gemini_client import retry_delay_seconds

    assert retry_delay_seconds(QUOTA_WITH_DELAY) == 37.0
    assert retry_delay_seconds(LIMITED) is None


@pytest.mark.parametrize("failure", [BUSY, SLOW], ids=["混雑", "返事が来ない"])
def test_混雑したモデルはしばらく問い合わせずに飛ばす(persona, failure):
    client, generate, clock = health_client([failure, answer_response("1"), answer_response("2"), answer_response("3")])

    assert ask(client, persona) == "1"
    assert ask(client, persona) == "2"  # 本命は飛ばして、すぐ予備に聞く
    clock.now += 301  # 飛ばす時間が過ぎたら
    assert ask(client, persona) == "3"  # また本命に聞く

    assert called_models(generate) == ["main-model", "backup-1", "backup-1", "main-model"]


def test_利用制限はGoogleが示した待ち時間だけ飛ばす(persona):
    client, generate, clock = health_client([QUOTA_WITH_DELAY, answer_response("1"), answer_response("2"), answer_response("3")])

    ask(client, persona)
    clock.now += 30
    ask(client, persona)  # 37 秒たつまでは飛ばす
    clock.now += 10
    ask(client, persona)

    assert called_models(generate) == ["main-model", "backup-1", "backup-1", "main-model"]


def test_その他の失敗では飛ばさない(persona):
    client, generate, _ = health_client([SERVER_ERROR, answer_response("1"), answer_response("2")])

    ask(client, persona)
    ask(client, persona)

    assert called_models(generate) == ["main-model", "backup-1", "main-model"]


def test_全部のモデルが利用制限中なら問い合わせずに利用制限のエラー(persona):
    client, generate, _ = health_client([LIMITED, LIMITED])

    with pytest.raises(GeminiRateLimited):
        ask(client, persona)
    with pytest.raises(GeminiRateLimited):
        ask(client, persona)  # 2 回目は問い合わせない

    assert called_models(generate) == ["main-model", "backup-1"]


def test_全部のモデルが混雑で飛ばされていたら順に試す(persona):
    client, generate, _ = health_client([BUSY, BUSY, BUSY, answer_response("回復")])

    with pytest.raises(GeminiRateLimited):
        ask(client, persona)
    assert ask(client, persona) == "回復"  # 飛ばしていても、全部だめなら試す

    assert called_models(generate) == ["main-model", "backup-1", "main-model", "backup-1"]


def test_利用制限で飛ばしたモデルがあれば最後はrate_limitedになる(persona):
    client, generate, _ = health_client([LIMITED, answer_response("1"), SERVER_ERROR])

    ask(client, persona)
    with pytest.raises(GeminiRateLimited):  # 予備が 500 でも、本命が利用制限中なので rate_limited
        ask(client, persona)

    assert called_models(generate) == ["main-model", "backup-1", "backup-1"]

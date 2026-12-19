"""
Gemini とのやり取り(app/gemini_client.py)のテスト。
本物の Gemini には接続せず、偽物のクライアントを差し込んで確かめる。
"""

from __future__ import annotations

import asyncio
import dataclasses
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
    truncate_answer,
)
from app.persona import load_personas


@pytest.fixture
def persona(personas_dir, make_persona):
    make_persona("alice", change={"system_prompt": "あなたはアリスです。", "second_person": "君"})
    return load_personas(personas_dir).personas[0]


def response_with_text(text: str | None, finish_reason: str = "STOP") -> types.GenerateContentResponse:
    """Gemini の返事の形を、本物と同じ型で作る。"""
    parts = [types.Part(text=text)] if text is not None else None
    content = types.Content(role="model", parts=parts) if parts else None
    return types.GenerateContentResponse(candidates=[types.Candidate(content=content, finish_reason=finish_reason)])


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
    client, generate = make_client(returns=response_with_text("こんにちは。"))

    answer = asyncio.run(client.ask(persona, "山田", "やあ", max_chars=100))

    assert answer == "こんにちは。"
    kwargs = generate.call_args.kwargs
    assert kwargs["model"] == "main-model"  # 本命のモデルを使う
    assert kwargs["contents"] == "# 今回の質問\n[山田] やあ"  # 履歴なしなら今回の質問だけ
    assert kwargs["config"].system_instruction.startswith("あなたはアリスです。")
    assert kwargs["config"].thinking_config.thinking_level == types.ThinkingLevel.LOW
    assert kwargs["config"].temperature is None  # Gemini 3 系では temperature を使わない


def test_長い回答はコード側でも切り詰める(persona):
    client, _ = make_client(returns=response_with_text("あ" * 200))

    answer = asyncio.run(client.ask(persona, "山田", "やあ", max_chars=100))

    assert len(answer) == 100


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
    return asyncio.run(client.ask(persona, "山田", "やあ", max_chars=100))


@pytest.mark.parametrize(
    "first_failure",
    [BUSY, LIMITED, SERVER_ERROR, SLOW, ConnectionError("通信エラー"), response_with_text(None, "SAFETY")],
    ids=["混雑", "利用制限", "サーバーの不調", "返事が来ない", "通信エラー", "空の回答"],
)
def test_本命で回答を得られなければ予備のモデルで答える(persona, first_failure):
    client, generate = make_fallback_client([first_failure, response_with_text("予備の回答")])

    assert ask(client, persona) == "予備の回答"
    assert called_models(generate) == ["main-model", "backup-1"]


def test_予備は書いた順に試す(persona):
    client, generate = make_fallback_client(
        [SLOW, BUSY, response_with_text("2つ目の予備の回答")], fallback_models=("backup-1", "backup-2")
    )

    assert ask(client, persona) == "2つ目の予備の回答"
    assert called_models(generate) == ["main-model", "backup-1", "backup-2"]


def test_本命が答えれば予備は使わない(persona):
    client, generate = make_fallback_client([response_with_text("本命の回答")])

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

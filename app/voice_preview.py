"""
感情ごとの声の聞き比べ(試聴用の道具。Discord にはつながない)。

persona.toml の [emotions.○○] に書いた声の調整を、VOICEVOX で音声ファイルにして確かめるためのもの。
VOICEVOX のアプリを起動してから、プロジェクト直下で次のように実行します。

    python -m app.voice_preview hisyo                       … 全部の感情を、見本の文で作る
    python -m app.voice_preview hisyo "読ませたい文"          … 文を指定する
    python -m app.voice_preview hisyo --emotion joy anger    … 感情を選ぶ
    python -m app.voice_preview hisyo --play                 … 作ったあと、順に再生する(Mac の afplay を使う)

音声は logs/voice_preview/<キャラID>/<番号>_<感情ID>.wav に保存します(logs/ は Git に入りません)。
VOICEVOX がどう読んだか(カタカナ)も画面に出すので、好きな文の読み間違いを確かめるのにも使えます。
"""

from __future__ import annotations

import argparse
import asyncio
import shutil
import subprocess
import sys

from app import config
from app.persona import PersonaError, load_personas
from app.tts import TTSUnavailable, VoicevoxClient, apply_readings

# 見本の文。キャラのセリフではなく、声の違いを聞き比べるためだけの文(短すぎると違いが分かりにくい)
SAMPLE_TEXT = "これは声の聞き比べ用の文です。今日の予定を確認しましょう。"

PREVIEW_DIR = config.LOGS_DIR / "voice_preview"


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="感情ごとの声を音声ファイルにして聞き比べます。")
    parser.add_argument("persona_id", help="キャラ ID(personas/ のフォルダ名)")
    parser.add_argument("text", nargs="?", default=SAMPLE_TEXT, help="読ませる文(省略すると見本の文)")
    parser.add_argument("--emotion", nargs="+", metavar="感情ID", help="作る感情(省略すると全部)")
    parser.add_argument("--play", action="store_true", help="作ったあと、順に再生する(Mac のみ)")
    return parser.parse_args(argv)


async def _make_files(args: argparse.Namespace) -> int:
    try:
        settings = config.load_settings()
        personas = load_personas(config.PERSONAS_DIR).personas
    except config.ConfigError as e:
        print(e.report())
        return 1
    except PersonaError as e:
        print(e.report())
        return 1

    persona = next((p for p in personas if p.id == args.persona_id), None)
    if persona is None:
        print(f'キャラ "{args.persona_id}" が見つかりません(使えるキャラ:{", ".join(p.id for p in personas)})')
        return 1

    emotions = list(persona.emotions)
    if args.emotion:
        known = [e.id for e in emotions]  # persona.toml に書いた順
        unknown = [e for e in args.emotion if e not in known]
        if unknown:
            print(f'{persona.display_name} に感情 {", ".join(unknown)} はありません(ある感情:{", ".join(known)})')
            return 1
        emotions = [e for e in emotions if e.id in args.emotion]

    out_dir = PREVIEW_DIR / persona.id
    out_dir.mkdir(parents=True, exist_ok=True)
    # 前回の結果が混ざらないよう、古いファイルは消す
    for old in out_dir.glob("*.wav"):
        old.unlink()

    # 読み方はボットと同じく、全キャラの [readings] を使う
    readings = {word: reading for p in personas for word, reading in p.readings.items()}
    tts = VoicevoxClient(settings.voicevox)
    files = []
    try:
        for number, emotion in enumerate(emotions, start=1):
            speaker_id = persona.speaker_id_for(emotion)
            try:
                result = await tts.synthesize(apply_readings(args.text, readings), speaker_id, adjustment=emotion.adjustment)
            except TTSUnavailable:
                print("VOICEVOX で音声を作れませんでした。VOICEVOX のアプリが起動しているか確認してください。")
                return 1
            path = out_dir / f"{number:02d}_{emotion.id}.wav"
            path.write_bytes(result.audio)
            files.append((emotion, path))
            print(f"  {emotion.label}({emotion.id}、話者 ID {speaker_id}):{path.relative_to(config.PROJECT_ROOT)}")
            # VOICEVOX が実際にどう読んだか(読み間違いを見つけるため。ふつうは声を変えても同じ読み方になる)
            print(f"    読み方:{result.reading}")
    finally:
        await tts.close()

    print(f"{persona.display_name} の声を {len(files)} 個作りました。")
    if args.play:
        if shutil.which("afplay") is None:
            print("afplay が見つからないため再生できません(Mac 以外では、ファイルを開いて再生してください)。")
            return 0
        for emotion, path in files:
            print(f"再生中:{emotion.label}")
            subprocess.run(["afplay", str(path)], check=False)
    return 0


def main(argv: list[str] | None = None) -> int:
    return asyncio.run(_make_files(_parse_args(sys.argv[1:] if argv is None else argv)))


if __name__ == "__main__":
    sys.exit(main())

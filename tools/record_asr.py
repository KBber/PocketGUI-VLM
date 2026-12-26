"""Local, opt-in, one utterance at a time. Never opens the microphone on import."""
from pathlib import Path
import json
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.bench_asr_commands import BASE, evaluate, recorded_cases


def prompts(social=False):
    name = "asr_social.json" if social else "asr_prompts.json"
    return json.loads(Path(__file__).with_name(name).read_text(encoding="utf8"))


def capture():
    import numpy as np
    import sounddevice as sd
    from scipy.signal import resample_poly
    rate = int(sd.query_devices(kind="input")["default_samplerate"])
    print("录音中，请说话（5 秒）", flush=True)
    audio = sd.rec(rate * 5, samplerate=rate, channels=1, dtype="float32", blocking=True)
    print("录音结束")
    audio = audio[:, 0]
    if not np.isfinite(audio).all() or np.max(np.abs(audio)) < 0.005:
        raise ValueError("未检测到足够音量")
    if np.mean(np.abs(audio) >= 0.999) > 0.01:
        raise ValueError("削波过多，请离麦克风远些")
    return resample_poly(audio, 16000, rate)


def collect(folder, items, record=capture, ask=input):
    import soundfile as sf
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "manifest.jsonl"
    lines = path.read_text(encoding="utf8").splitlines() if path.exists() else []
    done = {json.loads(line)["id"] for line in lines}
    for item in items:
        if item["id"] in done:
            continue
        print(f'[{item["id"]}] {item["text"]}')
        if ask("回车录制，Q 保存退出 > ").strip():
            return False
        try:
            audio = record()
        except ValueError as exc:
            print(exc, "，本条未保存，请重启续录。")
            return False
        while True:
            choice = ask("回车保留，R 重录，P 回听，Q 丢弃本条并退出 > ").strip().lower()
            if not choice:
                break
            if choice == "q":
                return False
            if choice == "p":
                import sounddevice as sd
                sd.play(audio, 16000, blocking=True)
            if choice == "r":
                try:
                    audio = record()
                except ValueError as exc:
                    print(exc)
                    return False
        name = item["id"] + ".wav"
        sf.write(folder / name, audio, 16000, subtype="PCM_16")
        lines.append(json.dumps(dict(item, file=name, seconds=len(audio)/16000), ensure_ascii=False))
        tmp = path.with_suffix(".tmp")
        tmp.write_text("\n".join(lines) + "\n", encoding="utf8")
        tmp.replace(path)
    return True


def main():
    print("仅录制本人或已获同意的声音。社媒 5 句请用 social_ 开头的代号，其余为原 30 条。逐条回车才录音。文件仅保存在本机 data/asr/recordings。")
    code = input("匿名场次代号（如 p01_sichuan_quiet，同名续录，勿填姓名）> ").strip()
    if not re.fullmatch("[a-zA-Z0-9_-]{1,48}", code):
        raise SystemExit("代号限英文、数字、下划线、短横线")
    folder = BASE / "recordings" / ("session_" + code)
    items = prompts(social=code.lower().startswith("social_"))
    manifest = folder / "manifest.jsonl"
    if manifest.exists():
        ids = {item["id"] for item in items}
        if any(json.loads(line)["id"] not in ids for line in manifest.read_text(encoding="utf8").splitlines()):
            raise SystemExit("该代号已使用其他录音清单，请换用新代号。")
    if collect(folder, items):
        print("采集完成，正在离线评测。")
        report = evaluate(recorded_cases(folder), BASE)
        result = json.dumps(report, ensure_ascii=False, indent=2)
        (folder / "report.json").write_text(result, encoding="utf8")
        print(result)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("已停止，之前保存的条目可续录。")
    except ImportError as exc:
        raise SystemExit(f"缺少依赖，请参阅 docs/asr_recording.md。{exc}")

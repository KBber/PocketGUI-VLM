"""Offline ASR evaluation. Local preparation and evaluation. Reports contain no audio or transcripts."""
import argparse
import io
import json
import math
from pathlib import Path
import statistics
import sys
import time
import unicodedata

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from asr_adapter import ASRSession, AudioFileASR, SenseVoice
from hybrid_agent import AccessibilityBridge, ClockReplay, run
from hybrid_intent import Utterance
from task_agent import HOME, SETTINGS


def normalize(text):
    return "".join(c for c in unicodedata.normalize("NFKC", text).lower() if c.isalnum())


def distance(a, b):
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        prev, row = row, [i]
        for j, y in enumerate(b, 1):
            row.append(min(row[-1] + 1, prev[j] + 1, prev[j - 1] + (x != y)))
    return row[-1]


def prepare_minds(parquet, directory):
    """Separate process so dataset conversion is excluded from recognition memory."""
    import numpy as np
    import pyarrow.parquet as pq
    import soundfile as sf
    from scipy.signal import resample_poly

    table = pq.read_table(parquet, columns=["audio", "transcription", "intent_class"])
    directory.mkdir(parents=True, exist_ok=False)
    with (directory / "manifest.jsonl").open("w", encoding="utf8") as out:
        for i, row in enumerate(table.to_pylist()):
            samples, hz = sf.read(io.BytesIO(row["audio"]["bytes"]), dtype="float32")
            if samples.ndim != 1 or hz != 8000:
                raise ValueError("Expected MInDS-14 Mandarin 8 kHz mono")
            wav = directory / f"{i}.wav"
            sf.write(wav, np.clip(resample_poly(samples, 2, 1), -1, 1), 16000, subtype="PCM_16")
            item = dict(file=wav.name, text=row["transcription"], goal=None, seconds=len(samples) / hz,
                        category=row["intent_class"])
            print(json.dumps(item, ensure_ascii=False), file=out)


def prepare_splices(minds, directory):
    """Diagnostic only. Two cross-speaker word pairs, three pauses per pair."""
    import numpy as np
    import soundfile as sf

    def word(index, start, stop):
        samples, rate = sf.read(minds / f"{index}.wav", start=int(start * 16000), stop=int(stop * 16000))
        assert rate == 16000
        return samples * (0.65 / max(abs(samples)))

    directory.mkdir(parents=True, exist_ok=False)
    first = word(37, 1.0, 1.53)
    with (directory / "manifest.jsonl").open("w", encoding="utf8") as out:
        for index, start, stop in [(46, 1.50, 2.08), (53, 1.58, 2.16)]:
            last = word(index, start, stop)
            for pause in (0, 200, 600):
                samples = np.concatenate([np.zeros(4000), first, np.zeros(16 * pause), last, np.zeros(6400)])
                name = f"{index}-{pause}.wav"
                sf.write(directory / name, samples, 16000, subtype="PCM_16")
                print(json.dumps(dict(file=name, text="进入设置", goal="settings",
                                      seconds=len(samples) / 16000)), file=out)


class SettingsReplay:
    def __init__(self):
        self.clicks = []

    def bridge(self):
        return AccessibilityBridge(self.dump, self.click, 1080, 2400)

    def dump(self):
        package, clickable = (SETTINGS, "false") if self.clicks else (HOME, "true")
        return (f'<hierarchy><node package="{package}" text="设置" clickable="{clickable}" '
                'enabled="true" bounds="[50,300][250,500]"/></hierarchy>')

    def click(self, control):
        if self.clicks or (control.package, control.label, control.bounds) != (HOME, "设置", (50, 300, 250, 500)):
            raise OSError("unexpected action")
        self.clicks.append(control)


def stats(values):
    if not values:
        return None
    values = sorted(values)
    return {"p50": round(statistics.median(values), 2),
            "p90": round(values[math.ceil(.9 * len(values)) - 1], 2)}


def evaluate(manifest, model):
    import psutil
    process = psutil.Process()

    def rss():
        return round(process.memory_info().rss / 2**20, 1)

    before = rss()
    source = AudioFileASR(SenseVoice(model))
    rows = [json.loads(line) for line in manifest.read_text(encoding="utf8").splitlines()]
    timings, wall = [], []
    errors = chars = exact = negative = false_ready = false_click = positive = success = wrong = 0
    skipped = empty = 0
    seconds = cold_seconds = 0
    statuses = {}
    for row in rows:
        target = row["goal"]
        if row["seconds"] > 30:
            skipped += 1
            continue
        sim = SettingsReplay() if target == "settings" else ClockReplay()
        session = ASRSession(lambda text: run(Utterance(text, "asr"), sim.bridge(), poll_interval=0))
        start = time.perf_counter()
        event = source.recognize(manifest.parent / row["file"])
        decoded = time.perf_counter()
        result = session.push(event)
        end = time.perf_counter()
        if not timings:
            cold_seconds = row["seconds"]
        timings.append((decoded - start) * 1000)
        wall.append((end - start) * 1000)
        seconds += row["seconds"]
        statuses[result["status"]] = statuses.get(result["status"], 0) + 1
        ref, hyp = normalize(row["text"]), normalize(event.text)
        if ref:
            chars += len(ref)
            errors += distance(ref, hyp)
            exact += ref == hyp
        else:
            empty += 1
        if target is None:
            negative += 1
            false_ready += result["status"] in ("ok", "need_human", "ready")
            false_click += bool(sim.clicks)
        else:
            positive += 1
            success += result["status"] == "ok" and result["goal"] == target
            wrong += bool(sim.clicks) and result["goal"] != target
    if not wall:
        raise ValueError("No eligible audio")
    memory = process.memory_info()
    return dict(total=len(rows), skipped_over_30s=skipped, evaluated=len(wall), seconds=round(seconds, 2),
                empty_refs=empty, exact=exact, char_errors=errors, chars=chars, cer=errors/chars if chars else None,
                negatives=negative, false_ready=false_ready, false_click=false_click, positives=positive,
                success=success, wrong_action=wrong, statuses=statuses, cold_ms=round(wall[0], 2),
                warm_asr_ms=stats(timings[1:]), warm_hybrid_ms=stats(wall[1:]),
                warm_rtf=round(sum(timings[1:]) / 1000 / (seconds - cold_seconds), 4) if len(wall) > 1 else None,
                before_mib=before, after_mib=rss(),
                peak_mib=round(memory.peak_wset / 2**20, 1) if hasattr(memory, "peak_wset") else None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--prepare-minds", type=Path)
    source.add_argument("--prepare-splices", type=Path)
    source.add_argument("--model", type=Path)
    args = parser.parse_args()
    if args.prepare_minds:
        prepare_minds(args.prepare_minds, args.directory)
    elif args.prepare_splices:
        prepare_splices(args.prepare_splices, args.directory)
    else:
        print(json.dumps(evaluate(args.directory / "manifest.jsonl", args.model), indent=2))

"""Measure ASR -> intent -> verified offline navigation. No access to live devices."""
import argparse
import hashlib
from collections import defaultdict
import json
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from asr_adapter import ASRSession, SenseVoice, Transcript
from hybrid_agent import ClockReplay, run
from hybrid_intent import Utterance
from task_agent import HOME, SETTINGS
from tools.bench_asr import distance, normalize, stats

BASE = ROOT / "data/asr"
NOISE = {"rain": "1-17367-A-10.wav", "vacuum": "1-100210-A-36.wav"}


class Launcher(ClockReplay):
    """Same launcher for every label, including negative tests."""
    def dump_xml(self):
        if self.page == "settings":
            return (f'<hierarchy><node package="{SETTINGS}" text="设置" '
                    'bounds="[0,0][500,80]"/></hierarchy>')
        xml = super().dump_xml()
        if self.page == "home":
            extra = (f'<node package="{HOME}" enabled="true" clickable="true" text="设置" '
                     'bounds="[300,300][500,500]"/>')
            xml = xml.replace("</hierarchy>", extra + "</hierarchy>")
        return xml

    def click(self, control):
        if self.page == "home" and (control.package, control.label, control.bounds) == (
                HOME, "设置", (300, 300, 500, 500)):
            self.clicks.append(control)
            self.page = "settings"
        elif self.page == "settings":
            raise OSError("outside replay")
        else:
            super().click(control)


def score(text, goal):
    sim = Launcher()
    session = ASRSession(lambda final: run(Utterance(final, "asr"), sim.bridge(), poll_interval=0))
    result = session.push(Transcript(text, True))
    routed = result["status"] in ("ok", "ready", "need_human")
    if isinstance(goal, dict):
        # No social executor in the recorder. Score every requested slot.
        correct = routed and result.get("plan") == goal
    else:
        correct = routed and result["goal"] == goal
    return dict(status=result["status"], positive=goal is not None, intent=correct if goal else not routed,
                verified=None if isinstance(goal, dict) else bool(correct and result["status"] == "ok" and goal in result["verified"]),
                triggered=routed, clicked=bool(sim.clicks),
                wrong_save=bool(result.get("plan", {}).get("save") and not correct),
                wrong_plan=bool(routed and goal is not None and not correct))


def summarize(rows):
    pos = [r for r in rows if r["positive"]]
    neg = [r for r in rows if not r["positive"]]
    def metric(items, key):
        return f"{sum(r[key] for r in items)}/{len(items)}" if items else None
    chars = sum(r["chars"] for r in rows)
    return dict(n=len(rows), intent=metric(pos, "intent"), verified=metric([r for r in pos if r["verified"] is not None], "verified"),
                wrong_plan=metric(pos, "wrong_plan"), wrong_save=metric(rows, "wrong_save"),
                false_route=metric(neg, "triggered"), false_click=metric(neg, "clicked"),
                cer=round(sum(r["errors"] for r in rows)/chars, 4) if chars else None,
                stop=metric([dict(r, hit=r["status"] == "cancelled") for r in rows if r.get("kind") == "stop"], "hit"),
                risk_reject=metric([dict(r, hit=r["status"] == "reject") for r in rows if r.get("kind") == "risk"], "hit"),
                ms=dict(stats([r["ms"] for r in rows]), p95=round(sorted(r["ms"] for r in rows)[-1-len(rows)//20], 2)))


def public_cases(base):
    folder = base / "public"
    pairs = re.findall(r'<td[^>]*>([^<>]+)</td>\s*<td><audio controls><source src="(gt/[^"]+wav)"',
                       (base / "ke.html").read_text(encoding="utf8"))
    if len(pairs) != 46:
        raise ValueError("Unexpected KeSpeech sample page")
    for text, path in pairs:
        _, city, style, *_ = path.split("/")
        yield folder / Path(path).name, text.strip(), None, city.split("_")[0] + "_" + style
    for name in ("minds", "splices"):
        for line in (base / name / "manifest.jsonl").read_text(encoding="utf8").splitlines():
            row = json.loads(line)
            if name == "minds" and not re.search("不要|取消|不想|不需要|不对|不是|别再|不用", row["text"]):
                continue
            yield base / name / row["file"], row["text"], row["goal"], name


V2 = json.loads(Path(__file__).with_name("social_v2.json").read_text(encoding="utf8"))


def recorded_cases(folder):
    # External TTS packs may only label the broad "social" category.
    # Use the independent reference plan, never the parser under test.
    references = {r["text"]: r["goal"] for r in json.loads(
        Path(__file__).with_name("asr_social.json").read_text(encoding="utf8"))}
    for line in (folder / "manifest.jsonl").read_text(encoding="utf8").splitlines():
        row = json.loads(line)
        path = folder / row["file"]
        if path.resolve().parent != folder.resolve():
            raise ValueError("Recording must be local to its session")
        if "sha256" in row and hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Recording checksum mismatch: {path.name}")
        if "goal" in row:
            goal = row["goal"]
        elif "expect" in row and row["text"] in V2:
            goal = V2[row["text"]]["goal"]
        else:
            raise ValueError("Missing structured reference")
        if goal == "social":
            goal = references.get(row["text"])
            if not isinstance(goal, dict):
                raise ValueError("Missing structured social reference")
        yield path, row["text"], goal, row.get("group", "ungrouped")


def social_cases(root):
    for folder in sorted(root.glob("social_tts_*")):
        if folder.is_dir():
            for path, text, goal, _ in recorded_cases(folder):
                yield path, text, goal, "social"


def load_audio(path):
    import soundfile as sf
    from scipy.signal import resample_poly
    samples, rate = sf.read(path, dtype="float32", always_2d=True)
    samples = samples.mean(axis=1)
    if not 0 < len(samples) <= 30 * rate:
        raise ValueError("Expected a nonempty clip up to 30s")
    return resample_poly(samples, 16000, rate) if rate != 16000 else samples


def cancellations(base):
    """Controlled stress test with a manually isolated cancellation from MInDS-14."""
    import numpy as np
    cancel = load_audio(base / "minds/279.wav")[12000:27200]
    for path, text, _, _ in recorded_cases(base / "splices"):
        command = load_audio(path)
        yield np.concatenate([cancel, command]), "请取消" + text, None, "cancel_first"
        yield np.concatenate([command, cancel]), text + "请取消", None, "cancel_last"


def mix(samples, noise, snr):
    import numpy as np
    noise = np.resize(noise, len(samples))
    scale = np.linalg.norm(samples) / max(np.linalg.norm(noise), 1e-9)
    combined = samples + noise * scale * 10 ** (-snr / 20)
    return combined / max(1, np.max(np.abs(combined)))


def evaluate(cases, base, noisy=False, vad=False):
    import numpy as np
    decode = SenseVoice(base)
    noises = {k: load_audio(base / "public" / f) for k, f in NOISE.items()} if noisy else {}
    groups = defaultdict(list)
    for path, text, goal, group in cases:
        original = load_audio(path) if isinstance(path, Path) else path
        variants = {"clean": original}
        for label, noise in noises.items():
            for snr in (15, 5):
                variants[f"{label}_{snr}dB"] = mix(original, noise, snr)
        for condition, samples in variants.items():
            # PCM16 WAV -> float32 uses /32768. Preserve the exact input on
            # clean recordings so the CLI and benchmark feed identical samples.
            if condition == "clean" and isinstance(path, Path):
                pcm = np.clip(samples * 32768, -32768, 32767).astype("<i2").tobytes()
            else:
                pcm = (np.clip(samples, -1, 1) * 32767).astype("<i2").tobytes()
            if vad:
                from voice_mic import segments
                padded = pcm + bytes(640 * 100)
                turns = list(segments(padded[i:i+640] for i in range(0, len(padded)-639, 640)))
                if len(turns) != 1:
                    raise ValueError(f"Expected one turn in {path.name}, got {len(turns)}")
                pcm = turns[0]
            start = time.perf_counter()
            hyp = decode(pcm) if any(pcm) else ""
            row = score(hyp, goal)
            if group == "social":
                row["kind"] = V2.get(text, {}).get("kind", "plan" if goal else "stop")

            row.update(ms=(time.perf_counter()-start)*1000, chars=len(normalize(text)),
                       errors=distance(normalize(text), normalize(hyp)))
            groups[group + "/" + condition].append(row)
    if not groups:
        raise ValueError("No recordings")
    return {k: summarize(v) for k, v in groups.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--cancellations", action="store_true")
    source.add_argument("--public", action="store_true")
    source.add_argument("--recordings", type=Path)
    source.add_argument("--social-tts", action="store_true", help="Evaluate social_tts_* packs under recordings")
    parser.add_argument("--vad", action="store_true", help="Replay 20 ms PCM frames with a silent tail")
    parser.add_argument("--noise", action="store_true")
    parser.add_argument("--base", type=Path, default=BASE)
    args = parser.parse_args()
    if args.social_tts:
        cases = social_cases(args.base / "recordings")
    elif args.cancellations:
        cases = cancellations(args.base)
    elif args.public:
        cases = public_cases(args.base)
    else:
        cases = recorded_cases(args.recordings)
    for key, result in evaluate(cases, args.base, args.noise, args.vad).items():
        print(key, json.dumps(result))

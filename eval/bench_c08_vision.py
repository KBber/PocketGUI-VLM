#!/usr/bin/env python3
"""C08: Fixed-20-image CPU vs OpenCL vision benchmark for PocketGUI-VLM.

Compares local/on-device llama-server vision inference under identical protocol:
  - Fixed manifest (default 20 images with ground-truth [x1, y1, x2, y2] in [0, 1000])
  - Fixed warmup, temperature=0.0, cache_prompt=False, max_tokens=160
  - Reports JSON validity, missing `point`, Point-in-BBox hit rate, garbled-output rate,
    P50/P90 wall/prompt/decode latencies, server memory (RSS/HWM), and model metadata.

Manifest JSONL format (one JSON object per line):
    {"id": "img01", "image": "path/to/img.jpg", "instruction": "click settings", "bbox": [100, 200, 300, 280]}

Usage:
    # Validate manifest offline:
    python -X utf8 eval/bench_c08_vision.py --manifest path/to/c08_20.jsonl

    # Run against live llama-server (CPU or OpenCL):
    python -X utf8 eval/bench_c08_vision.py --manifest path/to/c08_20.jsonl \
        --run --backend opencl --model-tag pocketgui-3b-q4_k_m \
        --base-url http://127.0.0.1:8080 --warmup 1 --out eval_logs/c08_opencl

    # Compare two finished run directories (e.g., CPU vs OpenCL):
    python -X utf8 eval/bench_c08_vision.py --compare eval_logs/c08_cpu eval_logs/c08_opencl \
        --report-out eval_logs/c08_compare.md
"""

import argparse
import hashlib
import json
import math
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm_client import DEFAULT_BASE_URL, health, infer_gui  # noqa: E402
from scoring import is_hit, parse_answer  # noqa: E402

_REPEAT_RE = re.compile(r"(.{2,16})\1{4,}", re.DOTALL)


def is_garbled(raw_text: str) -> Tuple[bool, str]:
    """Detect replacement characters, empty outputs, control-char noise, or degenerate repetition loops."""
    if not raw_text or not raw_text.strip():
        return True, "empty"
    if "\ufffd" in raw_text:
        return True, "replacement_char"
    ctrl = sum(1 for ch in raw_text if ord(ch) < 32 and ch not in ("\n", "\r", "\t"))
    if ctrl >= 3:
        return True, "control_chars"
    if _REPEAT_RE.search(raw_text):
        return True, "repetition_loop"
    return False, "clean"


def load_manifest(path: Path) -> List[Dict]:
    items: List[Dict] = []
    seen = set()
    for idx, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        item_id = row.get("id")
        img = row.get("image")
        inst = row.get("instruction")
        bbox = row.get("bbox")
        if not isinstance(item_id, str) or not item_id or item_id in seen:
            raise ValueError(f"Invalid or duplicate id on line {idx}")
        if not isinstance(img, str) or not img.strip():
            raise ValueError(f"Missing image path on line {idx}")
        if not isinstance(inst, str) or not inst.strip():
            raise ValueError(f"Missing instruction on line {idx}")
        if not (isinstance(bbox, list) and len(bbox) == 4 and all(isinstance(v, (int, float)) for v in bbox)):
            raise ValueError(f"Invalid bbox on line {idx}")
        seen.add(item_id)
        items.append(row)
    if not items:
        raise ValueError("Empty manifest")
    return items


def _pct(values: Sequence[float], p: int) -> Optional[float]:
    if not values:
        return None
    s = sorted(values)
    if p == 50:
        return round(statistics.median(s), 1)
    idx = min(len(s) - 1, max(0, math.ceil(len(s) * p / 100.0) - 1))
    return round(s[idx], 1)


def summarize_predictions(rows: Sequence[Dict]) -> Dict:
    n = len(rows)
    if n == 0:
        return {"n": 0}
    valid_json = sum(1 for r in rows if r.get("json_ok"))
    missing_pt = sum(1 for r in rows if r.get("json_ok") and r.get("point") is None)
    hits = sum(1 for r in rows if r.get("hit"))
    garbled = sum(1 for r in rows if r.get("garbled"))
    errors = sum(1 for r in rows if r.get("error") is not None)
    wall = [float(r["wall_ms"]) for r in rows if r.get("wall_ms") is not None]
    prompt = [float(r["prompt_ms"]) for r in rows if r.get("prompt_ms") is not None]
    decode = [float(r["decode_ms"]) for r in rows if r.get("decode_ms") is not None]
    return {
        "n": n,
        "errors": errors,
        "json_valid_rate": round(valid_json / n, 4),
        "missing_point_n": missing_pt,
        "hit_n": hits,
        "hit_rate": round(hits / n, 4),
        "garbled_n": garbled,
        "garbled_rate": round(garbled / n, 4),
        "wall_p50_ms": _pct(wall, 50),
        "wall_p90_ms": _pct(wall, 90),
        "prompt_p50_ms": _pct(prompt, 50),
        "decode_p50_ms": _pct(decode, 50),
    }


def eval_one(item: Dict, manifest_dir: Path, base_url: str, max_tokens: int, timeout: int) -> Dict:
    img_path = Path(item["image"])
    if not img_path.is_absolute():
        img_path = manifest_dir / img_path
    t0 = time.perf_counter()
    raw = ""
    timings: Dict = {}
    error = None
    try:
        img_bytes = img_path.read_bytes()
        mime = "image/jpeg" if img_path.suffix.lower() in (".jpg", ".jpeg") else "image/png"
        raw, timings, wall_s = infer_gui(
            img_bytes,
            item["instruction"],
            max_tokens=max_tokens,
            cache_prompt=False,
            base_url=base_url,
            mime=mime,
            timeout=timeout,
        )
        wall_ms = round(wall_s * 1000.0, 1)
    except Exception as exc:
        error = f"{type(exc).__name__}: {exc}"
        wall_ms = round((time.perf_counter() - t0) * 1000.0, 1)

    garbled, garbled_reason = is_garbled(raw) if error is None else (True, "request_error")
    parsed = parse_answer(raw) if raw else None
    pt = parsed.get("point") if (parsed and isinstance(parsed.get("point"), list) and len(parsed["point"]) == 2) else None
    gt = {"action": item.get("action", "click"), "bbox": item["bbox"]}
    hit = bool(parsed is not None and is_hit(parsed, gt))
    return {
        "id": item["id"],
        "instruction": item["instruction"],
        "bbox": item["bbox"],
        "json_ok": parsed is not None,
        "action": parsed.get("action") if parsed else None,
        "point": pt,
        "hit": hit,
        "garbled": garbled,
        "garbled_reason": garbled_reason,
        "error": error,
        "wall_ms": wall_ms,
        "prompt_ms": timings.get("prompt_ms"),
        "decode_ms": timings.get("predicted_ms"),
        "raw_preview": raw[:180],
    }


def build_compare_markdown(dir_a: Path, dir_b: Path) -> str:
    meta_a = json.loads((dir_a / "run.json").read_text(encoding="utf-8"))
    meta_b = json.loads((dir_b / "run.json").read_text(encoding="utf-8"))
    sum_a = json.loads((dir_a / "summary.json").read_text(encoding="utf-8"))
    sum_b = json.loads((dir_b / "summary.json").read_text(encoding="utf-8"))
    preds_a = {r["id"]: r for r in map(json.loads, (dir_a / "predictions.jsonl").read_text(encoding="utf-8").splitlines()) if r.get("id")}
    preds_b = {r["id"]: r for r in map(json.loads, (dir_b / "predictions.jsonl").read_text(encoding="utf-8").splitlines()) if r.get("id")}

    shared = sorted(set(preds_a) & set(preds_b))
    both_hit = sum(1 for k in shared if preds_a[k]["hit"] and preds_b[k]["hit"])
    only_a = [k for k in shared if preds_a[k]["hit"] and not preds_b[k]["hit"]]
    only_b = [k for k in shared if not preds_a[k]["hit"] and preds_b[k]["hit"]]
    dists = []
    for k in shared:
        pa, pb = preds_a[k].get("point"), preds_b[k].get("point")
        if pa and pb:
            dists.append(math.hypot(pa[0] - pb[0], pa[1] - pb[1]))

    def _label(meta: Dict) -> str:
        mm = meta.get("mmproj_tag")
        tag = f"{meta.get('model_tag')}+{mm}" if mm else str(meta.get("model_tag"))
        return f"`{meta.get('backend')}` / `{tag}`"

    lines = [
        "# C08 视觉后端对照报告（CPU vs OpenCL）",
        "",
        f"| 指标 | Run A ({_label(meta_a)}) | Run B ({_label(meta_b)}) |",
        "| :--- | ---: | ---: |",
        f"| 样本量 (n) | {sum_a.get('n')} | {sum_b.get('n')} |",
        f"| JSON 合规率 | {sum_a.get('json_valid_rate')} | {sum_b.get('json_valid_rate')} |",
        f"| 命中率 (Point-in-BBox) | {sum_a.get('hit_rate')} ({sum_a.get('hit_n')}/{sum_a.get('n')}) | {sum_b.get('hit_rate')} ({sum_b.get('hit_n')}/{sum_b.get('n')}) |",
        f"| 乱码/异常率 | {sum_a.get('garbled_rate')} ({sum_a.get('garbled_n')}) | {sum_b.get('garbled_rate')} ({sum_b.get('garbled_n')}) |",
        f"| Wall P50 / P90 (ms) | {sum_a.get('wall_p50_ms')} / {sum_a.get('wall_p90_ms')} | {sum_b.get('wall_p50_ms')} / {sum_b.get('wall_p90_ms')} |",
        f"| Prompt P50 (ms) | {sum_a.get('prompt_p50_ms')} | {sum_b.get('prompt_p50_ms')} |",
        f"| Decode P50 (ms) | {sum_a.get('decode_p50_ms')} | {sum_b.get('decode_p50_ms')} |",
        f"| 服务端 RSS (MB) | {meta_a.get('rss_mb')} | {meta_b.get('rss_mb')} |",
        "",
        "## 配对一致性",
        f"- 共同样本: `{len(shared)}` | 均命中: `{both_hit}` | 仅 A 命中: `{len(only_a)}` ({only_a[:5]}) | 仅 B 命中: `{len(only_b)}` ({only_b[:5]})",
        f"- 坐标欧氏距离中位数 (0–1000 归一化空间): `{_pct(dists, 50)}`",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=Path, help="JSONL manifest of fixed evaluation images (default 20)")
    ap.add_argument("--run", action="store_true", help="Execute live inference against llama-server")
    ap.add_argument("--backend", default="cpu", choices=["cpu", "opencl", "vulkan"])
    ap.add_argument("--model-tag", default="", help="Model/quantization identifier")
    ap.add_argument("--mmproj-tag", default="", help="Optional projector identifier (e.g. mmproj-f16 / mmproj-q8_0)")
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL)
    ap.add_argument("--max-tokens", type=int, default=160)
    ap.add_argument("--timeout", type=int, default=180)
    ap.add_argument("--warmup", type=int, default=1, help="Unrecorded warmup calls")
    ap.add_argument("--rss-mb", type=float, default=None, help="Optional measured server RSS in MB")
    ap.add_argument("--out", type=Path, help="Output directory (must not exist)")
    ap.add_argument("--compare", nargs=2, type=Path, metavar=("DIR_A", "DIR_B"), help="Compare two finished runs")
    ap.add_argument("--report-out", type=Path, help="Optional Markdown path for --compare")
    args = ap.parse_args()

    if args.compare:
        md = build_compare_markdown(args.compare[0], args.compare[1])
        print(md)
        if args.report_out:
            args.report_out.parent.mkdir(parents=True, exist_ok=True)
            args.report_out.write_text(md, encoding="utf-8")
        return

    if not args.manifest:
        ap.error("Provide --manifest or --compare")
    items = load_manifest(args.manifest)
    print(f"Manifest valid: {len(items)} images ({args.manifest})")
    if not args.run:
        print("Validation only. Pass --run to execute inference.")
        return

    if not args.model_tag or not args.out:
        ap.error("--run requires --model-tag and --out")
    ok, msg = health(args.base_url)
    if not ok:
        ap.error(f"Server not ready ({args.base_url}): {msg}")

    args.out.mkdir(parents=True, exist_ok=False)
    manifest_dir = args.manifest.resolve().parent
    for idx in range(min(args.warmup, len(items))):
        eval_one(items[idx], manifest_dir, args.base_url, args.max_tokens, args.timeout)

    meta = {
        "backend": args.backend,
        "model_tag": args.model_tag,
        "mmproj_tag": args.mmproj_tag or None,
        "base_url": args.base_url,
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "n_images": len(items),
        "max_tokens": args.max_tokens,
        "temperature": 0.0,
        "cache_prompt": False,
        "warmup": args.warmup,
        "rss_mb": args.rss_mb,
    }
    (args.out / "run.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")

    rows = []
    with (args.out / "predictions.jsonl").open("w", encoding="utf-8") as wf:
        for item in items:
            row = eval_one(item, manifest_dir, args.base_url, args.max_tokens, args.timeout)
            rows.append(row)
            wf.write(json.dumps(row, ensure_ascii=False) + "\n")
            wf.flush()
            print(f"[{item['id']}] hit={row['hit']} garbled={row['garbled']} wall={row['wall_ms']}ms pt={row['point']}")

    summary = summarize_predictions(rows)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()

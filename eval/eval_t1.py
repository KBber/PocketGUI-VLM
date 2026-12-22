#!/usr/bin/env python3
"""
T1 评测、Base 公平基线探针、GGUF 量化评测与 McNemar 配对分析脚本。
不修改 eval_gui.jsonl 及其图片；逐条写出结构化 JSONL 以便审计与复算。

用法示例:
  1) Colab 上先看 Base 20 条原始输出确认坐标格式:
     python eval/eval_t1.py --backend hf --mode base_native --model Qwen/Qwen2.5-VL-3B-Instruct \
       --eval-jsonl /content/data/eval_gui.jsonl --out eval_logs/base_probe20.jsonl --limit 20 --print-probe

  2) Colab 上重评 Base / SFT / GRPO (400 条):
     python eval/eval_t1.py --backend hf --mode base_native --model Qwen/Qwen2.5-VL-3B-Instruct \
       --eval-jsonl /content/data/eval_gui.jsonl --out eval_logs/base_400.jsonl
     python eval/eval_t1.py --backend hf --mode finetuned --model /content/sft_merged \
       --eval-jsonl /content/data/eval_gui.jsonl --out eval_logs/sft_400.jsonl
     python eval/eval_t1.py --backend hf --mode finetuned --model /content/final_merged \
       --eval-jsonl /content/data/eval_gui.jsonl --out eval_logs/grpo_400.jsonl

  3) 评测量化后 GGUF (via llama-mtmd-cli 或 llama-server):
     python eval/eval_t1.py --backend gguf_cli --cli /content/llama.cpp/build/bin/llama-mtmd-cli \
       --model /content/drive/MyDrive/pocketgui_vlm/release/pocketgui-3b-q4_k_m.gguf \
       --mmproj /content/drive/MyDrive/pocketgui_vlm/release/mmproj-f16.gguf \
       --eval-jsonl /content/data/eval_gui.jsonl --out eval_logs/gguf_400.jsonl

  4) 汇总消融表 + SFT vs GRPO McNemar 检验与差异样本:
     python eval/eval_t1.py --analyze \
       --stage "Base=eval_logs/base_400.jsonl" \
       --stage "SFT=eval_logs/sft_400.jsonl" \
       --stage "GRPO=eval_logs/grpo_400.jsonl" \
       --stage "Q4_K_M+mmproj-f16=eval_logs/gguf_400.jsonl" \
       --compare-a eval_logs/sft_400.jsonl --compare-b eval_logs/grpo_400.jsonl \
       --report-out eval_logs/t1_ablation_report.md
"""

import argparse
import base64
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scoring import is_hit, is_missing_point, parse_answer, score  # noqa: E402

PATCH_SIZE = 14

BASE_NATIVE_SYSTEM = "You are a helpful GUI assistant."
BASE_NATIVE_USER_TMPL = (
    "Locate the UI element described as: \"{inst}\". "
    "Return its center point as JSON: {{\"point\": [x, y]}}."
)

# Regex fallbacks for Qwen2.5-VL native coordinate formats
_JSON_POINT_RE = re.compile(r'"point"\s*:\s*\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]')
_BBOX_2D_RE = re.compile(
    r'"bbox_2d"\s*:\s*\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]'
)
_XML_POINT_RE = re.compile(r'x1?\s*=\s*"(-?\d+(?:\.\d+)?)"\s+y1?\s*=\s*"(-?\d+(?:\.\d+)?)"')
_TUPLE_POINT_RE = re.compile(r'\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]|\(\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\)')


def extract_instruction_from_user_msg(user_text: str) -> str:
    """Strip <image> and template prefixes from eval_gui.jsonl user message."""
    clean = user_text.replace("<image>", "").strip()
    for prefix in (
        "请点击目标控件：",
        "在当前手机界面中定位并点击：",
        "Tap the UI element: ",
        "Click on: ",
    ):
        if clean.startswith(prefix):
            return clean[len(prefix):].strip()
    return clean


def parse_base_native_output(
    text: str,
    resized_w: Optional[int],
    resized_h: Optional[int],
    coord_space: str = "resized_px",
) -> Optional[dict]:
    """
    Parse Qwen2.5-VL base model coordinate output and normalize to [0, 1000].

    coord_space:
      - "resized_px": coordinates are in resized image pixel space (grid_w*14, grid_h*14)
      - "norm_1000": coordinates are already in [0, 1000]
    """
    if not isinstance(text, str):
        return None

    px = py = None
    m = _JSON_POINT_RE.search(text)
    if m:
        px, py = float(m.group(1)), float(m.group(2))
    else:
        m_box = _BBOX_2D_RE.search(text)
        if m_box:
            x1, y1, x2, y2 = (float(m_box.group(i)) for i in range(1, 5))
            px, py = (x1 + x2) / 2.0, (y1 + y2) / 2.0
        else:
            m_xml = _XML_POINT_RE.search(text)
            if m_xml:
                px, py = float(m_xml.group(1)), float(m_xml.group(2))
            else:
                m_tup = _TUPLE_POINT_RE.search(text)
                if m_tup:
                    if m_tup.group(1) is not None:
                        px, py = float(m_tup.group(1)), float(m_tup.group(2))
                    else:
                        px, py = float(m_tup.group(3)), float(m_tup.group(4))

    if px is None or py is None:
        return None

    if coord_space == "resized_px" and resized_w and resized_h and resized_w > 0 and resized_h > 0:
        nx = round(px / resized_w * 1000.0, 2)
        ny = round(py / resized_h * 1000.0, 2)
    else:
        nx, ny = round(px, 2), round(py, 2)

    return {"action": "click", "point": [nx, ny], "raw_point": [px, py]}


def resolve_image_path(img_path: str, image_root: Optional[str]) -> str:
    if os.path.exists(img_path):
        return img_path
    if image_root:
        cand = Path(image_root) / Path(img_path).name
        if cand.exists():
            return str(cand)
    return img_path


def run_hf_eval(args: argparse.Namespace) -> None:
    import torch
    from PIL import Image
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    dtype = torch.bfloat16 if args.dtype == "bfloat16" else torch.float16
    processor = AutoProcessor.from_pretrained(args.model, max_pixels=args.max_pixels)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model,
        dtype=dtype,
        device_map="auto",
    )
    model.eval()

    with open(args.eval_jsonl, "r", encoding="utf-8") as f:
        items = [json.loads(line) for line in f if line.strip()]
    if args.limit > 0:
        items = items[:args.limit]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    max_visual_tokens = 0
    over_budget_count = 0

    with open(out_path, "w", encoding="utf-8") as wf:
        for idx, item in enumerate(items):
            img_path = resolve_image_path(item["images"][0], args.image_root)
            img = Image.open(img_path).convert("RGB")
            gt = json.loads(item["solution"]) if isinstance(item["solution"], str) else item["solution"]
            raw_user_text = item["messages"][1]["content"]
            inst = extract_instruction_from_user_msg(raw_user_text)

            if args.mode == "base_native":
                msgs = [
                    {"role": "system", "content": BASE_NATIVE_SYSTEM},
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": img},
                            {"type": "text", "text": BASE_NATIVE_USER_TMPL.format(inst=inst)},
                        ],
                    },
                ]
            else:
                msgs = [
                    {"role": "system", "content": item["messages"][0]["content"]},
                    {
                        "role": "user",
                        "content": [
                            {"type": "image", "image": img},
                            {"type": "text", "text": raw_user_text.replace("<image>", "").strip()},
                        ],
                    },
                ]

            text = processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[text], images=[img], return_tensors="pt").to(model.device)

            grid_thw = None
            visual_tokens = None
            resized_w = resized_h = None
            if "image_grid_thw" in inputs and inputs["image_grid_thw"] is not None:
                thw = [int(v) for v in inputs["image_grid_thw"][0].tolist()]
                grid_thw = thw
                visual_tokens = (thw[0] * thw[1] * thw[2]) // 4
                resized_h = thw[1] * PATCH_SIZE
                resized_w = thw[2] * PATCH_SIZE
                if visual_tokens > max_visual_tokens:
                    max_visual_tokens = visual_tokens
                if visual_tokens > 384:
                    over_budget_count += 1

            if torch.cuda.is_available():
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            with torch.no_grad():
                out_ids = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            gen_ids = out_ids[:, inputs.input_ids.shape[1]:]
            raw_output = processor.batch_decode(gen_ids, skip_special_tokens=True)[0]

            if args.mode == "base_native":
                parsed = parse_base_native_output(raw_output, resized_w, resized_h, args.base_coord_space)
            else:
                parsed = parse_answer(raw_output)

            s = score(parsed, gt)
            hit = is_hit(parsed, gt)
            miss_pt = is_missing_point(parsed, gt)

            record = {
                "index": idx,
                "image": item["images"][0],
                "instruction": inst,
                "gt": gt,
                "raw_output": raw_output,
                "parsed": parsed,
                "score": round(s, 6),
                "hit": hit,
                "missing_point": miss_pt,
                "latency_ms": latency_ms,
                "generated_tokens": int(gen_ids.shape[1]),
                "image_grid_thw": grid_thw,
                "visual_tokens": visual_tokens,
                "resized_size": [resized_w, resized_h] if resized_w else None,
            }
            wf.write(json.dumps(record, ensure_ascii=False) + "\n")

            if args.print_probe and idx < 20:
                print(
                    f"[probe {idx:02d}] thw={grid_thw} vtok={visual_tokens} "
                    f"resized={resized_w}x{resized_h} hit={hit} raw={raw_output!r}"
                )

    print(
        f"Done ({len(items)} samples) -> {out_path} | "
        f"max_visual_tokens={max_visual_tokens} | over_384_count={over_budget_count}"
    )


def _infer_gguf_cli(
    cli: str,
    model: str,
    mmproj: str,
    img_path: str,
    sys_prompt: str,
    user_text: str,
    threads: int,
    image_max_tokens: int,
    max_new_tokens: int,
    extra_args: List[str],
) -> Tuple[str, float]:
    cmd = [
        cli,
        "-m", model,
        "--mmproj", mmproj,
        "--image", img_path,
        "--image-max-tokens", str(image_max_tokens),
        "-c", "2048",
        "-t", str(threads),
        "-n", str(max_new_tokens),
        "--temp", "0.0",
        "-sys", sys_prompt,
        "-p", user_text,
        *extra_args,
    ]
    t0 = time.perf_counter()
    res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=300)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return res.stdout, latency_ms


def _infer_gguf_server(
    server_url: str,
    img_path: str,
    sys_prompt: str,
    user_text: str,
    max_new_tokens: int,
) -> Tuple[str, float]:
    img_bytes = Path(img_path).read_bytes()
    mime = "image/png" if img_path.lower().endswith(".png") else "image/jpeg"
    uri = f"data:{mime};base64," + base64.b64encode(img_bytes).decode("ascii")
    body = {
        "messages": [
            {"role": "system", "content": sys_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": uri}},
                    {"type": "text", "text": user_text},
                ],
            },
        ],
        "temperature": 0.0,
        "max_tokens": max_new_tokens,
        "cache_prompt": True,
    }
    req = urllib.request.Request(
        server_url,
        json.dumps(body).encode("utf-8"),
        {"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.load(resp)
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
    return data["choices"][0]["message"]["content"], latency_ms


def run_gguf_eval(args: argparse.Namespace) -> None:
    with open(args.eval_jsonl, "r", encoding="utf-8") as f:
        items = [json.loads(line) for line in f if line.strip()]
    if args.limit > 0:
        items = items[:args.limit]

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    extra = args.extra_cli_arg or []

    with open(out_path, "w", encoding="utf-8") as wf:
        for idx, item in enumerate(items):
            img_path = resolve_image_path(item["images"][0], args.image_root)
            gt = json.loads(item["solution"]) if isinstance(item["solution"], str) else item["solution"]
            sys_prompt = item["messages"][0]["content"]
            raw_user_text = item["messages"][1]["content"]
            user_text = raw_user_text.replace("<image>", "").strip()
            inst = extract_instruction_from_user_msg(raw_user_text)

            if args.backend == "gguf_server":
                raw_output, latency_ms = _infer_gguf_server(
                    args.server_url, img_path, sys_prompt, user_text, args.max_new_tokens
                )
            else:
                raw_output, latency_ms = _infer_gguf_cli(
                    args.cli,
                    args.model,
                    args.mmproj,
                    img_path,
                    sys_prompt,
                    user_text,
                    args.threads,
                    args.image_max_tokens,
                    args.max_new_tokens,
                    extra,
                )

            parsed = parse_answer(raw_output)
            s = score(parsed, gt)
            hit = is_hit(parsed, gt)
            miss_pt = is_missing_point(parsed, gt)

            record = {
                "index": idx,
                "image": item["images"][0],
                "instruction": inst,
                "gt": gt,
                "raw_output": raw_output,
                "parsed": parsed,
                "score": round(s, 6),
                "hit": hit,
                "missing_point": miss_pt,
                "latency_ms": latency_ms,
                "image_grid_thw": None,
                "visual_tokens": None,
            }
            wf.write(json.dumps(record, ensure_ascii=False) + "\n")

    print(f"Done GGUF eval ({len(items)} samples) -> {out_path}")


def summarize_jsonl(path: str) -> Dict[str, Any]:
    rows = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    n = len(rows)
    if n == 0:
        raise ValueError(f"Empty JSONL: {path}")
    valid_json = sum(1 for r in rows if isinstance(r.get("parsed"), dict))
    action_ok = sum(
        1 for r in rows
        if isinstance(r.get("parsed"), dict) and r["parsed"].get("action") == r["gt"].get("action")
    )
    hits = sum(1 for r in rows if r.get("hit"))
    missing_pt = sum(1 for r in rows if r.get("missing_point"))
    latencies = sorted(float(r["latency_ms"]) for r in rows)
    if not all(math.isfinite(value) and value >= 0 for value in latencies):
        raise ValueError(f"Invalid latency in {path}")
    tokens = [r["generated_tokens"] for r in rows if r.get("generated_tokens") is not None]
    vtoks = [r["visual_tokens"] for r in rows if r.get("visual_tokens") is not None]
    return {
        "n": n,
        "valid_json_pct": round(valid_json / n * 100.0, 2),
        "action_acc_pct": round(action_ok / n * 100.0, 2),
        "hit_pct": round(hits / n * 100.0, 2),
        "hits": hits,
        "missing_point_count": missing_pt,
        "avg_latency_ms": round(statistics.mean(latencies), 1),
        "p50_latency_ms": round(statistics.median(latencies), 1),
        "p90_latency_ms": round(latencies[math.ceil(0.9 * n) - 1], 1),
        "avg_generated_tokens": round(statistics.mean(tokens), 1) if len(tokens) == n else None,
        "max_visual_tokens": max(vtoks) if vtoks else None,
        "rows": rows,
    }


def mcnemar_test(rows_a: List[dict], rows_b: List[dict]) -> Dict[str, Any]:
    """Exact two-sided binomial McNemar test + continuity-corrected chi2."""
    if len(rows_a) != len(rows_b):
        raise ValueError(f"Sample count mismatch: {len(rows_a)} vs {len(rows_b)}")

    n11 = n10 = n01 = n00 = 0
    diff_samples = []
    for a, b in zip(rows_a, rows_b):
        if any(a.get(key) != b.get(key) for key in ("index", "image", "instruction", "gt")):
            raise ValueError(f"Unpaired evaluation samples at index {a.get('index')}")
        ha, hb = bool(a.get("hit")), bool(b.get("hit"))
        if ha and hb:
            n11 += 1
        elif ha and not hb:
            n10 += 1
            diff_samples.append({
                "index": a.get("index"),
                "image": a.get("image"),
                "instruction": a.get("instruction"),
                "a_hit": True,
                "b_hit": False,
                "gt": a.get("gt"),
                "a_parsed": a.get("parsed"),
                "b_parsed": b.get("parsed"),
            })
        elif not ha and hb:
            n01 += 1
            diff_samples.append({
                "index": a.get("index"),
                "image": a.get("image"),
                "instruction": a.get("instruction"),
                "a_hit": False,
                "b_hit": True,
                "gt": a.get("gt"),
                "a_parsed": a.get("parsed"),
                "b_parsed": b.get("parsed"),
            })
        else:
            n00 += 1

    discordant = n10 + n01
    if discordant == 0:
        exact_p = 1.0
        chi2 = 0.0
    else:
        k = min(n10, n01)
        tail = sum(math.comb(discordant, i) for i in range(0, k + 1)) * (0.5 ** discordant)
        exact_p = min(1.0, 2.0 * tail)
        chi2 = ((abs(n10 - n01) - 1.0) ** 2) / discordant if abs(n10 - n01) > 1.0 else 0.0

    return {
        "n": len(rows_a),
        "both_hit": n11,
        "a_only_hit": n10,
        "b_only_hit": n01,
        "both_miss": n00,
        "discordant": discordant,
        "exact_p_value": round(exact_p, 6),
        "chi2_cc": round(chi2, 4),
        "diff_samples": diff_samples,
    }


def run_analysis(args: argparse.Namespace) -> None:
    lines = [
        "# T1 消融评测与 McNemar 配对检验报告",
        "",
        "HF 计时覆盖 generate，GGUF 计时覆盖 CLI 或服务请求。仅在同设备、同后端、同缓存条件下比较速度。P50 取中位数，P90 取最近秩。",
        "",
        "| 阶段 | 样本量 (n) | JSON 合规率 (%) | 缺 `point` 条数 | 动作准确率 (%) | Point-in-BBox 命中率 (%) | 命中条数 | 平均耗时 (ms) | P50 (ms) | P90 (ms) | 平均生成 token | 最大 Visual Tokens |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for spec in args.stage or []:
        name, path = spec.split("=", 1)
        s = summarize_jsonl(path)
        vtok = str(s["max_visual_tokens"]) if s["max_visual_tokens"] is not None else "—"
        generated = s["avg_generated_tokens"] if s["avg_generated_tokens"] is not None else "—"
        lines.append(
            f"| {name} | {s['n']} | {s['valid_json_pct']:.2f} | {s['missing_point_count']} | "
            f"{s['action_acc_pct']:.2f} | {s['hit_pct']:.2f} | {s['hits']}/{s['n']} | "
            f"{s['avg_latency_ms']:.1f} | {s['p50_latency_ms']:.1f} | {s['p90_latency_ms']:.1f} | "
            f"{generated} | {vtok} |"
        )

    if args.compare_a and args.compare_b:
        sa = summarize_jsonl(args.compare_a)
        sb = summarize_jsonl(args.compare_b)
        mc = mcnemar_test(sa["rows"], sb["rows"])
        lines.extend([
            "",
            "## McNemar 配对检验",
            f"- 对比文件 A: `{args.compare_a}` vs B: `{args.compare_b}` (n={mc['n']})",
            f"- 列联表: 均命中={mc['both_hit']}, 仅 A 命中={mc['a_only_hit']}, 仅 B 命中={mc['b_only_hit']}, 均未命中={mc['both_miss']}",
            f"- 精确双侧二项检验 `p = {mc['exact_p_value']}`，连续校正 `chi2 = {mc['chi2_cc']}`",
            "",
            f"### 差异样本列表（共 {len(mc['diff_samples'])} 条）",
        ])
        for d in mc["diff_samples"]:
            tag = "A命中/B未中" if d["a_hit"] else "A未中/B命中"
            lines.append(
                f"- `#{d['index']}` [{tag}] `{d['image']}` | inst={d['instruction']!r} | "
                f"gt={d['gt']} | A={d['a_parsed']} | B={d['b_parsed']}"
            )

    report = "\n".join(lines) + "\n"
    print(report)
    if args.report_out:
        out_p = Path(args.report_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(report, encoding="utf-8")
        print(f"Report written to {out_p}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="PocketGUI-VLM T1 evaluation and McNemar analysis")
    p.add_argument("--analyze", action="store_true", help="Analyze saved JSONL files without running inference")
    p.add_argument("--stage", action="append", help="Label=path.jsonl for ablation table (repeatable)")
    p.add_argument("--compare-a", type=str, help="First JSONL for McNemar test (e.g. SFT)")
    p.add_argument("--compare-b", type=str, help="Second JSONL for McNemar test (e.g. GRPO)")
    p.add_argument("--report-out", type=str, help="Optional Markdown report output path")

    p.add_argument("--backend", choices=["hf", "gguf_cli", "gguf_server"], default="hf")
    p.add_argument("--mode", choices=["finetuned", "base_native"], default="finetuned")
    p.add_argument("--base-coord-space", choices=["resized_px", "norm_1000"], default="resized_px")
    p.add_argument("--model", type=str, help="HF model path/id or GGUF model path")
    p.add_argument("--mmproj", type=str, help="mmproj GGUF path (for gguf_cli)")
    p.add_argument("--cli", type=str, help="llama-mtmd-cli path (for gguf_cli)")
    p.add_argument("--server-url", type=str, default="http://127.0.0.1:8080/v1/chat/completions")
    p.add_argument("--eval-jsonl", type=str, help="Path to eval_gui.jsonl (read-only)")
    p.add_argument("--image-root", type=str, help="Optional local directory to resolve image basenames")
    p.add_argument("--out", type=str, help="Output per-sample JSONL path")
    p.add_argument("--max-pixels", type=int, default=301056)
    p.add_argument("--dtype", choices=["bfloat16", "float16"], default="bfloat16")
    p.add_argument("--max-new-tokens", type=int, default=160)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--image-max-tokens", type=int, default=384)
    p.add_argument("--extra-cli-arg", action="append", help="Extra flag passed to llama-mtmd-cli")
    p.add_argument("--limit", type=int, default=0, help="Evaluate only first N samples (0 = all)")
    p.add_argument("--print-probe", action="store_true", help="Print first 20 raw outputs for format verification")
    return p


def main() -> None:
    args = build_parser().parse_args()
    if args.analyze:
        run_analysis(args)
        return
    if not args.eval_jsonl or not args.out:
        raise SystemExit("--eval-jsonl and --out are required unless --analyze is set.")
    if args.backend == "hf":
        if not args.model:
            raise SystemExit("--model is required for --backend hf.")
        run_hf_eval(args)
    else:
        run_gguf_eval(args)


if __name__ == "__main__":
    main()

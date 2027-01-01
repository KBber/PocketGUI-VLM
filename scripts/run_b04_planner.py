#!/usr/bin/env python3
"""Colab L4 LoRA trainer & Q4_0 GGUF exporter for B04-Planner.

Trains strictly from CLEAN original `Qwen/Qwen2.5-3B-Instruct` (default) or
`Qwen/Qwen2.5-1.5B-Instruct` (`--model-size 1.5b` control group) — NEVER from
vision-skewed `vision-sft-3b` / `Qwen2.5-VL` weights.

Pipeline (Colab L4 / bfloat16 / ms-swift 4.x):
  1. Ensure `data/b04_planner_train.jsonl` & `data/b04_planner_val.jsonl` exist
     (or run `scripts/build_b04_planner_data.py` after pulling AndroidControl shards).
  2. Fine-tune LoRA with `swift sft --tuner_type lora --template qwen2_5`.
  3. Merge LoRA with `swift export --merge_lora true`.
  4. Convert merged HF checkpoint -> FP16 GGUF -> quantize to `Q4_0`:
     - `--model-size 3b`   -> `pocketgui-planner-3b-q4_0.gguf`
     - `--model-size 1.5b` -> `pocketgui-planner-1.5b-q4_0.gguf`
  5. Record `SHA256SUMS.txt` and `b04_planner_meta.json`, then sync artifacts to Drive.

The datasets are checked before any GPU work, see `validate_training_inputs`. `--version-tag v3`
selects the compact prompt, the v3 history and a 400-token budget (350 from v3.1 on); other tags
keep the v2 ones.

Offline, without a GPU: `--dry-run` prints the plan, `--validate-only` checks the datasets.
"""

import argparse
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from datetime import datetime
from importlib import metadata as importlib_metadata
from pathlib import Path
from typing import Any, Collection, Dict, List, Optional, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.eval_b04_planner import is_home_sample, parse_prompt_elements  # noqa: E402
from scripts.exp_a11y_tree_planner import HISTORY_STEPS, HISTORY_VOCABS, PROMPT_MODES, estimate_tokens, parse_action, resolve_prompt_limits, resolve_system_prompt  # noqa: E402

os.environ.setdefault("USE_HF", "1")
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
os.environ.setdefault("PYTHONUNBUFFERED", "1")

DEFAULT_DRIVE_ROOT = "/content/drive/MyDrive/pocketgui_vlm"
DEFAULT_WORK_ROOT = "/content/b04_planner_work"
DEFAULT_LLAMA_DIR = "/content/llama.cpp"

MODEL_SPECS: Dict[str, Dict[str, object]] = {
    "3b": {
        "base_model": "Qwen/Qwen2.5-3B-Instruct",
        "gguf_name": "pocketgui-planner-v2-3b-q4_0.gguf",
        "batch_size": 4,
        "grad_accum": 4,
        "lora_rank": 16,
        "lora_alpha": 32,
        "lr": "1e-4",
        "epochs": 2,
    },
    "1.5b": {
        "base_model": "Qwen/Qwen2.5-1.5B-Instruct",
        "gguf_name": "pocketgui-planner-v2-1.5b-q4_0.gguf",
        "batch_size": 8,
        "grad_accum": 2,
        "lora_rank": 16,
        "lora_alpha": 32,
        "lr": "1e-4",
        "epochs": 2,
    },
}


def assert_clean_base_model(base_model: str) -> None:
    """Guardrail: only the clean text models in MODEL_SPECS, never vision-SFT, VL or fine-tuned weights."""
    if base_model not in {spec["base_model"] for spec in MODEL_SPECS.values()}:
        raise ValueError(
            f"Refusing non-clean base model {base_model!r}; B04-Planner must start from clean "
            "Qwen/Qwen2.5-3B-Instruct or Qwen/Qwen2.5-1.5B-Instruct."
        )


def _q(value: object) -> str:
    return shlex.quote(str(value))


def run_stream(cmd: str, *, env: Optional[Dict[str, str]] = None) -> None:
    print(f"\n$ {cmd}", flush=True)
    merged = os.environ.copy()
    if env:
        merged.update(env)
    proc = subprocess.Popen(
        cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=merged,
    )
    assert proc.stdout is not None
    for ln in proc.stdout:
        print(ln, end="", flush=True)
    proc.wait()
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed (exit={proc.returncode}): {cmd}")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def detect_gpu_profile() -> Tuple[str, float, str]:
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("B04-Planner training requires a CUDA GPU (recommended: Colab L4).")
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = round(torch.cuda.get_device_properties(0).total_memory / (1024 ** 3), 1)
    dtype = "bfloat16" if (torch.cuda.is_bf16_supported() and "T4" not in gpu_name) else "float16"
    return gpu_name, vram_gb, dtype


def build_sft_command(
    *,
    model_size: str,
    train_jsonl: Path,
    val_jsonl: Path,
    output_dir: Path,
    dtype: str = "bfloat16",
    epochs: Optional[int] = None,
    lr: Optional[str] = None,
    max_length: int = 640,
    eval_steps: int = 100,
    save_steps: int = 100,
    save_total_limit: int = 6,
    lora_dropout: float = 0.05,
    weight_decay: float = 0.1,
    lr_scheduler_type: str = "cosine",
    seed: int = 42,
) -> str:
    """The defaults of the last four are what ms-swift 4.x uses when they are not given."""
    spec = MODEL_SPECS[model_size]
    base_model = str(spec["base_model"])
    assert_clean_base_model(base_model)
    return (
        f"USE_HF=1 HF_XET_HIGH_PERFORMANCE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "
        f"swift sft "
        f"--use_hf true "
        f"--model {base_model} "
        f"--template qwen2_5 "
        f"--tuner_type lora "
        f"--torch_dtype {dtype} "
        f"--attn_impl sdpa "
        f"--gradient_checkpointing false "
        f"--dataset {_q(train_jsonl)} "
        f"--val_dataset {_q(val_jsonl)} "
        f"--num_train_epochs {epochs or spec['epochs']} "
        f"--per_device_train_batch_size {spec['batch_size']} "
        f"--per_device_eval_batch_size {int(spec['batch_size']) * 2} "
        f"--gradient_accumulation_steps {spec['grad_accum']} "
        f"--learning_rate {_q(lr or spec['lr'])} "
        f"--lora_rank {spec['lora_rank']} "
        f"--lora_alpha {spec['lora_alpha']} "
        f"--lora_dropout {lora_dropout} "
        f"--target_modules all-linear "
        f"--weight_decay {weight_decay} "
        f"--lr_scheduler_type {_q(lr_scheduler_type)} "
        f"--loss_scale default "  # loss on the answer and its <|im_end|> only
        f"--seed {seed} "
        f"--data_seed {seed} "
        f"--max_length {max_length} "
        f"--warmup_ratio 0.05 "
        f"--dataloader_num_workers 4 "
        f"--logging_steps 20 "
        f"--eval_steps {eval_steps} "
        f"--save_steps {save_steps} "
        f"--save_total_limit {save_total_limit} "
        f"--load_best_model_at_end true "
        f"--metric_for_best_model eval_loss "
        f"--output_dir {_q(output_dir)}"
    )


def build_merge_command(base_model: str, adapter_dir: Path, merged_dir: Path) -> str:
    assert_clean_base_model(base_model)
    return (
        f"USE_HF=1 HF_HUB_ENABLE_HF_TRANSFER=1 "
        f"swift export "
        f"--use_hf true "
        f"--model {base_model} "
        f"--adapters {_q(adapter_dir)} "
        f"--merge_lora true "
        f"--output_dir {_q(merged_dir)}"
    )


def ensure_llama_cpp(llama_dir: Path) -> Tuple[Path, Path]:
    if not (llama_dir / "convert_hf_to_gguf.py").is_file():
        run_stream(f"git clone --depth 1 https://github.com/ggml-org/llama.cpp.git {_q(llama_dir)}")
    quant_bin = llama_dir / "build" / "bin" / "llama-quantize"
    if not quant_bin.is_file():
        run_stream(
            f"cmake -S {_q(llama_dir)} -B {_q(llama_dir / 'build')} -DCMAKE_BUILD_TYPE=Release -DGGML_CUDA=OFF && "
            f"cmake --build {_q(llama_dir / 'build')} --config Release -j $(nproc) --target llama-quantize"
        )
    return llama_dir / "convert_hf_to_gguf.py", quant_bin


def _validate_adapter_dir(ckpt_dir: Path) -> Path:
    """Ensure checkpoint directory exists and contains valid LoRA adapter artifacts."""
    if not ckpt_dir.is_dir():
        raise FileNotFoundError(f"Checkpoint directory does not exist: {ckpt_dir}")
    cfg = ckpt_dir / "adapter_config.json"
    if not cfg.is_file():
        raise FileNotFoundError(f"Missing adapter_config.json in {ckpt_dir}")
    for weight_name in ("adapter_model.safetensors", "adapter_model.bin"):
        wpath = ckpt_dir / weight_name
        if wpath.is_file() and wpath.stat().st_size > 0:
            return wpath
    raise FileNotFoundError(f"Missing non-empty adapter weights (safetensors/bin) in {ckpt_dir}")


def check_adapter_base(ckpt_dir: Path, base_model: str) -> Optional[str]:
    """Refuse an adapter trained on another model. Returns the recorded base, None if there is none."""
    config = json.loads((ckpt_dir / "adapter_config.json").read_text(encoding="utf-8"))
    recorded = config.get("base_model_name_or_path")
    if not recorded:
        return None
    # A hub id or a download cache path, which may write "." as "___".
    name = re.escape(base_model.rpartition("/")[2])
    if not re.search(rf"(?<![A-Za-z0-9.]){name}(?![A-Za-z0-9.-])", str(recorded).replace("___", ".")):
        raise ValueError(f"Adapter {ckpt_dir} was trained on {recorded!r}, not on {base_model!r}")
    return str(recorded)


def _extract_step_num(path: Path) -> int:
    m = re.search(r"checkpoint-(\d+)$", path.name)
    return int(m.group(1)) if m else -1


def _run_order(sft_dir: Path, path: Path) -> Tuple[int, str]:
    """ms-swift puts every run in its own `v<N>-<time>` folder. Later runs sort last."""
    top = path.relative_to(sft_dir).parts[0]
    m = re.match(r"v(\d+)-", top)
    return (int(m.group(1)), top) if m else (-1, "")


def rank_checkpoints(log_history: Sequence[Dict[str, Any]], run_dir: Path) -> List[Dict[str, Any]]:
    """Checkpoints still on disk with their eval_loss, best first."""
    losses = {int(e["step"]): float(e["eval_loss"]) for e in log_history if "eval_loss" in e and "step" in e}
    return [
        {"checkpoint": f"checkpoint-{step}", "step": step, "eval_loss": loss}
        for step, loss in sorted(losses.items(), key=lambda kv: (kv[1], kv[0]))
        if (run_dir / f"checkpoint-{step}").is_dir()
    ]


def resolve_best_checkpoint(
    sft_dir: Path,
    *,
    allow_last_fallback: bool = False,
    ignore_runs: Collection[str] = (),
) -> Dict[str, Any]:
    """Deterministically resolve `best_model_checkpoint` from `trainer_state.json` and validate it.

    Never selects checkpoints by filesystem mtime. Raises an explicit error if
    `trainer_state.json` or its `best_model_checkpoint` is missing/invalid unless
    `allow_last_fallback=True` is explicitly requested.

    Only the latest run counts, however many steps older ones had. `ignore_runs` names entries of
    `sft_dir` that were there before this training started.
    """
    def is_current(path: Path) -> bool:
        return path.relative_to(sft_dir).parts[0] not in ignore_runs

    state_files = sorted(p for p in sft_dir.rglob("trainer_state.json") if is_current(p))
    parsed_states: List[Tuple[Tuple[Tuple[int, str], int], Path, Dict[str, Any]]] = []
    for sf in state_files:
        try:
            data = json.loads(sf.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            # Skipping it could quietly select an older checkpoint's idea of "best".
            if allow_last_fallback:
                continue
            raise RuntimeError(f"Unreadable trainer state {sf}: {exc}") from exc
        if isinstance(data, dict):
            step = int(data.get("global_step") or 0)
            # Prefer root run trainer_state over nested checkpoint trainer_state on equal step
            depth_bias = -len(sf.relative_to(sft_dir).parts)
            parsed_states.append(((_run_order(sft_dir, sf), step * 100 + depth_bias), sf, data))

    if parsed_states:
        parsed_states.sort(key=lambda t: (t[0], str(t[1])))
        _, state_path, state = parsed_states[-1]
        raw_best = state.get("best_model_checkpoint")
        if isinstance(raw_best, str) and raw_best.strip():
            cand = Path(raw_best)
            if not cand.is_dir():
                # The run was moved: look next to the trainer_state, which may be in a checkpoint itself
                for parent in (state_path.parent, state_path.parent.parent):
                    if (parent / cand.name).is_dir():
                        cand = parent / cand.name
                        break
                else:
                    raise FileNotFoundError(
                        f"Best checkpoint {raw_best} no longer exists. It was moved or pruned (see --save-total-limit)."
                    )
            adapter_path = _validate_adapter_dir(cand)
            return {
                "selection_mode": "trainer_state_best_model_checkpoint",
                "checkpoint_dir": cand,
                "checkpoint_name": cand.name,
                "checkpoint_step": _extract_step_num(cand),
                "best_metric_name": "eval_loss",
                "best_metric_value": state.get("best_metric"),
                "best_global_step": state.get("best_global_step"),
                "final_global_step": state.get("global_step"),
                "trainer_state_path": str(state_path),
                "trainer_state_sha256": sha256_file(state_path),
                "log_history": list(state.get("log_history") or []),
                "candidates": rank_checkpoints(state.get("log_history") or [], cand.parent),
                "adapter_weight_file": adapter_path.name,
                "adapter_weight_sha256": sha256_file(adapter_path),
            }

    if not allow_last_fallback:
        raise RuntimeError(
            f"Could not resolve valid `best_model_checkpoint` from trainer_state.json under {sft_dir}. "
            "Ensure `--load_best_model_at_end true --metric_for_best_model eval_loss` completed, "
            "or pass --allow-last-checkpoint-fallback explicitly."
        )

    ckpts = [p for p in sft_dir.rglob("checkpoint-*") if p.is_dir() and _extract_step_num(p) >= 0 and is_current(p)]
    if not ckpts:
        raise FileNotFoundError(f"No LoRA checkpoints produced under {sft_dir}")
    ckpts.sort(key=lambda p: (_run_order(sft_dir, p), _extract_step_num(p), str(p)))
    chosen = ckpts[-1]
    adapter_path = _validate_adapter_dir(chosen)
    return {
        "selection_mode": "fallback_max_step",
        "checkpoint_dir": chosen,
        "checkpoint_name": chosen.name,
        "checkpoint_step": _extract_step_num(chosen),
        "best_metric_name": None,
        "best_metric_value": None,
        "best_global_step": None,
        "final_global_step": _extract_step_num(chosen),
        "trainer_state_path": None,
        "trainer_state_sha256": None,
        "log_history": [],
        "adapter_weight_file": adapter_path.name,
        "adapter_weight_sha256": sha256_file(adapter_path),
    }


def _resolve_gguf_name(args: argparse.Namespace) -> str:
    explicit = getattr(args, "gguf_name", "") or ""
    if explicit.strip():
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*\.gguf", explicit.strip()):
            raise ValueError(f"--gguf-name must be a plain file name ending in .gguf, got {explicit!r}")
        return explicit.strip()
    version_tag = getattr(args, "version_tag", "v2").strip()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", version_tag):
        raise ValueError(f"--version-tag may only use letters, digits, '.', '_' and '-', got {version_tag!r}")
    if version_tag == "v1":
        return f"pocketgui-planner-{args.model_size}-q4_0.gguf"
    return f"pocketgui-planner-{version_tag}-{args.model_size}-q4_0.gguf"


# ---------------------------------------------------------------------------
# Checks before training
# ---------------------------------------------------------------------------

# The builder's own default name, and the short one.
MANIFEST_NAMES = ("b04_planner_manifest.json", "planner_manifest.json")
DEFAULT_SAVE_TOTAL_LIMIT = 6
_CUT_ERROR_CODE = re.compile(r"->error\([^)]*…\)")
_CHAT_TEMPLATE_TOKENS = 32


class TrainingInputError(ValueError):
    """The datasets do not match what is about to be trained. `report` has the details."""

    def __init__(self, report: Dict[str, Any]):
        super().__init__("Training inputs REFUSED:\n- " + "\n- ".join(report["errors"]))
        self.report = report


def resolve_contract(args: argparse.Namespace) -> Dict[str, Any]:
    """Prompt contract to train for. The version tag sets the defaults, explicit flags win."""
    tag = str(getattr(args, "version_tag", "v2")).strip().lower()
    v3 = re.match(r"v3(?!\d)(?:\.(\d+))?(?:[_-](\d{3})$)?", tag)
    if v3:
        # v3 kept 5 history steps, v3.1 and later keep 3. A tag such as v3_350 names its own budget.
        mode, vocab = "compact", "v3"
        budget, steps = resolve_prompt_limits(mode, int(v3.group(2)) if v3.group(2) else None)
        if not int(v3.group(1) or 0):
            steps = HISTORY_STEPS
    else:
        mode, vocab, budget, steps = "v1" if tag == "v1" else "v2", "v2", 500, HISTORY_STEPS
    given = getattr(args, "forbid_home_back", None)
    contract = {
        "prompt_mode": getattr(args, "prompt_mode", None) or mode,
        "history_vocab": getattr(args, "history_vocab", None) or vocab,
        "max_prompt_tokens": getattr(args, "max_prompt_tokens", None) or budget,
        "history_steps": getattr(args, "history_steps", None) or steps,
    }
    contract["forbid_home_back"] = contract["history_vocab"] == "v3" if given is None else bool(given)
    return contract


def find_manifest(train_data: Path) -> Optional[Path]:
    found = [train_data.parent / name for name in MANIFEST_NAMES if (train_data.parent / name).is_file()]
    if len(found) > 1:
        raise ValueError(f"Two manifests next to {train_data.name}: {', '.join(p.name for p in found)}. Pass --manifest.")
    return found[0] if found else None


def _check_split(name: str, path: Path, contract: Dict[str, Any], system_prompt: str) -> Dict[str, Any]:
    """Read one split once, so the hash belongs to exactly the rows that were checked."""
    raw = path.read_bytes()
    problems: Dict[str, List[int]] = {}
    prompts, longest, longest_row, n = set(), 0, 0, 0

    def bad(problem: str) -> None:
        problems.setdefault(problem, []).append(line_no)

    for line_no, line in enumerate(raw.decode("utf-8-sig").split("\n"), 1):
        if not line.strip():
            continue
        n += 1
        try:
            row = json.loads(line)
            messages = row["messages"]
            # Any other key matters: ms-swift lets a message's `loss` override the masking.
            if [set(m) for m in messages] != [{"role", "content"}] * 3 or [m["role"] for m in messages] != [
                    "system", "user", "assistant"] or not all(isinstance(m["content"], str) for m in messages):
                raise ValueError
            system, user, answer = (m["content"] for m in messages)
            meta = row.get("meta") or {}
            source_vocab = meta.get("history_vocab", "v2")
            source_steps = meta.get("history_steps", HISTORY_STEPS)
        except (ValueError, KeyError, TypeError, AttributeError):
            bad("not a system/user/assistant row")
            continue

        if system != system_prompt:
            actual = next((m for m, text in PROMPT_MODES.items() if text == system), "unknown")
            bad(f"system prompt is {actual!r}, not {contract['prompt_mode']!r}")
        if source_vocab != contract["history_vocab"]:
            bad(f"history vocab is {source_vocab!r}, not {contract['history_vocab']!r}")
        elif source_vocab == "v3" and _CUT_ERROR_CODE.search(user.split("\n控件:")[0]):
            bad("history has a shortened v2 error code")
        if source_steps != contract["history_steps"]:
            bad(f"history keeps {source_steps} steps, not {contract['history_steps']}")
        tokens = estimate_tokens(system + "\n" + user)
        longest = max(longest, tokens)
        longest_row = max(longest_row, tokens + estimate_tokens(answer))
        if tokens > contract["max_prompt_tokens"]:
            bad(f"prompt is over {contract['max_prompt_tokens']} estimated tokens")
        parsed = parse_action(answer, parse_prompt_elements(user))
        if not parsed["ok"] or parsed["format_status"] != "strict_json":
            bad("answer is not a valid action for its own prompt")
        elif contract["forbid_home_back"] and parsed["action"]["action"] == "back" and is_home_sample(row):
            bad("`back` is the answer on a home screen")
        prompts.add(user)

    errors = [
        f"{name}: {len(lines)} row(s): {problem} (first at line {lines[0]})" for problem, lines in problems.items()
    ]
    if not n:
        errors.append(f"{name}: no rows")
    return {"n": n, "sha256": hashlib.sha256(raw).hexdigest(), "token_max": longest, "row_token_max": longest_row,
            "prompts": prompts, "errors": errors}


def _check_manifest(path: Path, contract: Dict[str, Any], system_sha: str, splits: Dict[str, Any]) -> Tuple[Dict[str, Any], List[str]]:
    raw = path.read_bytes()
    info: Dict[str, Any] = {"path": str(path), "sha256": hashlib.sha256(raw).hexdigest()}
    try:
        manifest = json.loads(raw.decode("utf-8-sig"))
        files, audit = manifest.get("files") or {}, manifest.get("audit") or {}
        gates = audit.get("gates_passed", manifest.get("gates_passed"))
    except (ValueError, AttributeError):
        return info, [f"manifest {path.name}: not a readable manifest"]
    errors = [
        f"manifest {path.name}: {name}_sha256 does not match the {name} file"
        for name, split in splits.items()
        if files.get(f"{name}_sha256", manifest.get(f"{name}_sha256")) != split["sha256"]
    ]
    # Manifests from before v3 have no mode fields; they are all v2.
    expected = {"prompt_mode": (manifest.get("prompt_mode", "v2"), contract["prompt_mode"]),
                "history_vocab": (manifest.get("history_vocab", "v2"), contract["history_vocab"]),
                "history_steps": (manifest.get("history_steps", HISTORY_STEPS), contract["history_steps"]),
                "max_prompt_tokens": (manifest.get("max_prompt_tokens", contract["max_prompt_tokens"]),
                                      contract["max_prompt_tokens"]),
                "system_prompt_sha256": (manifest.get("system_prompt_sha256", system_sha), system_sha)}
    errors += [f"manifest {path.name}: {key} is {got!r}, training wants {want!r}"
               for key, (got, want) in expected.items() if got != want]
    if gates is not True:
        errors.append(f"manifest {path.name}: gates_passed is not true")
    info["real_train_repeat"] = manifest.get("real_train_repeat", 1)
    return info, errors


def validate_training_inputs(
    train_data: Path,
    val_data: Path,
    *,
    base_model: str = "Qwen/Qwen2.5-3B-Instruct",
    prompt_mode: str = "v2",
    history_vocab: str = "v2",
    max_prompt_tokens: int = 500,
    history_steps: int = HISTORY_STEPS,
    forbid_home_back: Optional[bool] = None,
    manifest: Optional[Path] = None,
    max_length: int = 640,
) -> Dict[str, Any]:
    """Check everything about the datasets that would waste a GPU run. Raises `TrainingInputError`.

    Values are recomputed from the rows, not taken from their metadata. Without `manifest`, one next
    to the train file is used. Reports give line numbers only, never row text.
    """
    assert_clean_base_model(base_model)
    train_data, val_data = Path(train_data), Path(val_data)
    for path in (train_data, val_data, *([Path(manifest)] if manifest else [])):
        if not path.is_file():
            raise FileNotFoundError(f"Missing training input: {path}. Run scripts/build_b04_planner_data.py first.")
    if history_vocab not in HISTORY_VOCABS:
        raise ValueError(f"Invalid history vocab: {history_vocab!r}")
    system_prompt = resolve_system_prompt(prompt_mode)
    contract = {
        "prompt_mode": prompt_mode, "history_vocab": history_vocab, "max_prompt_tokens": max_prompt_tokens,
        "history_steps": history_steps,
        "forbid_home_back": history_vocab == "v3" if forbid_home_back is None else forbid_home_back,
    }
    system_sha = hashlib.sha256(system_prompt.encode("utf-8")).hexdigest()
    splits = {name: _check_split(name, path, contract, system_prompt)
              for name, path in (("train", train_data), ("val", val_data))}
    errors = [e for split in splits.values() for e in split["errors"]]
    warnings: List[str] = []

    shared = len(splits["train"]["prompts"] & splits["val"]["prompts"])
    if shared:
        errors.append(f"{shared} prompt(s) are in both train and val")
    longest = max(split["row_token_max"] for split in splits.values()) + _CHAT_TEMPLATE_TOKENS
    if longest > max_length:
        errors.append(f"--max-length {max_length} is too small for rows of up to {longest} estimated tokens; "
                      "ms-swift silently drops longer rows")

    manifest_path = Path(manifest) if manifest else find_manifest(train_data)
    manifest_info: Dict[str, Any] = {"path": None, "sha256": None}
    if manifest_path is None:
        warnings.append("no manifest found: the builder's leakage and coverage gates are unconfirmed")
    else:
        manifest_info, manifest_errors = _check_manifest(manifest_path, contract, system_sha, splits)
        errors += manifest_errors

    report = {
        "ok": not errors, "errors": errors, "warnings": warnings, "base_model": base_model, **contract,
        "system_prompt_sha256": system_sha, "manifest": manifest_info,
        **{name: {k: split[k] for k in ("n", "sha256", "token_max", "row_token_max")} for name, split in splits.items()},
    }
    if errors:
        raise TrainingInputError(report)
    return report


def _validate_args(args: argparse.Namespace) -> Dict[str, Any]:
    return validate_training_inputs(
        args.train_data, args.val_data, base_model=str(MODEL_SPECS[args.model_size]["base_model"]),
        manifest=getattr(args, "manifest", None), max_length=args.max_length, **resolve_contract(args))


def plan_schedule(args: argparse.Namespace, train_n: Optional[int]) -> Dict[str, Any]:
    """Steps, checkpoints and how many of them to keep. Raises on settings that fail after model loading."""
    spec = MODEL_SPECS[args.model_size]
    eval_steps, save_steps = getattr(args, "eval_steps", 100), getattr(args, "save_steps", 100)
    epochs = args.epochs or int(spec["epochs"])  # type: ignore[call-overload]
    limit = getattr(args, "save_total_limit", None)
    if min(eval_steps, save_steps, epochs) < 1 or (limit is not None and limit < 1):
        raise ValueError("--epochs, --eval-steps, --save-steps and --save-total-limit must be at least 1")
    if save_steps % eval_steps:
        raise ValueError(f"--save-steps {save_steps} must be a multiple of --eval-steps {eval_steps} "
                         "(needed to load the best checkpoint at the end)")
    warnings = []
    if save_steps != eval_steps:
        warnings.append("--save-steps differs from --eval-steps: the lowest eval_loss may fall on a step that was not saved")
    total = checkpoints = None
    if train_n:
        batches = -(-train_n // int(spec["batch_size"]))  # type: ignore[call-overload]
        total = epochs * -(-batches // int(spec["grad_accum"]))  # type: ignore[call-overload]
        checkpoints = -(-total // save_steps)
        if limit is not None and limit < checkpoints:
            warnings.append(f"--save-total-limit {limit} keeps the best and the newest of {checkpoints} checkpoints; "
                            "the runners-up cannot all be compared")
        if total % eval_steps:
            warnings.append(f"the final step {total} is saved but not evaluated, so it has no eval_loss")
    return {
        "epochs": epochs, "eval_steps": eval_steps, "save_steps": save_steps, "total_steps": total,
        "expected_checkpoints": checkpoints,
        "save_total_limit": limit if limit is not None else max(DEFAULT_SAVE_TOTAL_LIMIT, checkpoints or 0),
        "warnings": warnings,
    }


def build_training_config(args: argparse.Namespace, report: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Everything needed to repeat this training, and to serve the model the way it was trained."""
    spec = MODEL_SPECS[args.model_size]
    contract = resolve_contract(args)
    schedule = plan_schedule(args, report["train"]["n"] if report else None)
    manifest = (report or {}).get("manifest") or {}
    return {
        "base_model": spec["base_model"],
        **contract,
        "system_prompt_sha256": hashlib.sha256(
            resolve_system_prompt(contract["prompt_mode"]).encode("utf-8")).hexdigest(),
        "manifest_sha256": manifest.get("sha256"),
        "real_train_repeat": manifest.get("real_train_repeat"),
        "train_sha256": report["train"]["sha256"] if report else None,
        "val_sha256": report["val"]["sha256"] if report else None,
        "train_n": report["train"]["n"] if report else None,
        "val_n": report["val"]["n"] if report else None,
        **{k: schedule[k] for k in ("epochs", "eval_steps", "save_steps", "save_total_limit", "total_steps")},
        "lr": args.lr or spec["lr"],
        "lr_scheduler_type": getattr(args, "lr_scheduler_type", "cosine"),
        "weight_decay": getattr(args, "weight_decay", 0.1),
        "lora_rank": spec["lora_rank"],
        "lora_alpha": spec["lora_alpha"],
        "lora_dropout": getattr(args, "lora_dropout", 0.05),
        "batch_size": spec["batch_size"],
        "grad_accum": spec["grad_accum"],
        "max_length": args.max_length,
        "seed": getattr(args, "seed", 42),
    }


def _sft_command(args: argparse.Namespace, config: Dict[str, Any], output_dir: Path, dtype: str) -> str:
    return build_sft_command(
        model_size=args.model_size, train_jsonl=Path(args.train_data), val_jsonl=Path(args.val_data),
        output_dir=output_dir, dtype=dtype,
        **{k: config[k] for k in ("epochs", "lr", "max_length", "eval_steps", "save_steps", "save_total_limit",
                                  "lora_dropout", "weight_decay", "lr_scheduler_type", "seed")},
    )


# Saved in each run folder, so that a checkpoint exported later keeps its real training settings.
TRAIN_CONFIG_NAME = "planner_train_config.json"
_MUST_MATCH = ("base_model", "prompt_mode", "history_vocab", "max_prompt_tokens", "history_steps",
               "system_prompt_sha256", "train_sha256", "val_sha256")


def recorded_training_config(ckpt_dir: Path, current: Dict[str, Any]) -> Tuple[Dict[str, Any], str]:
    """(settings the checkpoint was trained with, where they come from). Refuses contradicting flags."""
    path = ckpt_dir.resolve().parent / TRAIN_CONFIG_NAME
    if not path.is_file():
        print(f"WARNING: no {TRAIN_CONFIG_NAME} next to {ckpt_dir}; recording the command line settings, "
              "which may not be the ones it was trained with.", file=sys.stderr)
        return current, "command_line_unverified"
    recorded = {"history_steps": HISTORY_STEPS, **json.loads(path.read_text(encoding="utf-8"))}
    differs = [k for k in _MUST_MATCH if recorded.get(k) != current.get(k)]
    if differs:
        raise ValueError(f"{ckpt_dir} was trained with a different {', '.join(differs)} than this export was given")
    return recorded, "recorded_at_training"


def software_versions() -> Dict[str, Optional[str]]:
    out: Dict[str, Optional[str]] = {}
    for name in ("ms-swift", "transformers", "peft", "torch"):
        try:
            out[name] = importlib_metadata.version(name)
        except importlib_metadata.PackageNotFoundError:
            out[name] = None
    return out


def git_commit(repo: Path) -> Optional[str]:
    try:
        done = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=20)
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() or None if done.returncode == 0 else None


def update_sha256sums(path: Path, name: str, digest: str) -> None:
    """Set one file's line and keep the others, so several exports can share a folder."""
    lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
    kept = [ln for ln in lines if ln.strip() and ln.split(maxsplit=1)[-1] != name]
    path.write_text("\n".join([*kept, f"{digest}  {name}"]) + "\n", encoding="utf-8")


def meta_file_names(args: argparse.Namespace) -> List[str]:
    """The standard name, plus one per artifact when --gguf-name is given (e.g. comparing checkpoints)."""
    names = [f"b04_planner_{args.version_tag}_meta.json"]
    if (getattr(args, "gguf_name", "") or "").strip():
        names.append(_resolve_gguf_name(args)[: -len(".gguf")] + "_meta.json")
    return names


def _naming_warning(args: argparse.Namespace, contract: Dict[str, Any]) -> List[str]:
    if contract["history_vocab"] == "v3" or contract["prompt_mode"] == "compact":
        if str(getattr(args, "version_tag", "v2")).lower() in ("v1", "v2"):
            return [f"a v3 planner tagged {args.version_tag!r} would replace the older one's files; pass --version-tag v3"]
    return []


def build_plan(args: argparse.Namespace) -> Dict[str, object]:
    spec = MODEL_SPECS[args.model_size]
    base_model = str(spec["base_model"])
    assert_clean_base_model(base_model)
    gguf_name = _resolve_gguf_name(args)
    version_tag = getattr(args, "version_tag", "v2")
    work_root = Path(args.work_root) / f"b04_{version_tag}_{args.model_size}"
    train_jsonl = Path(args.train_data)
    val_jsonl = Path(args.val_data)
    sft_dir = work_root / "lora_out"
    merged_dir = work_root / "merged_hf"
    artifact_dir = work_root / "artifacts"
    fp16_gguf = work_root / f"planner_{version_tag}_{args.model_size}_f16.gguf"
    q4_0_gguf = artifact_dir / gguf_name

    report: Optional[Dict[str, Any]] = None
    check: Dict[str, Any] = {"ok": None, "errors": [], "warnings": ["datasets not found, nothing was checked"]}
    if train_jsonl.is_file() and val_jsonl.is_file():
        try:
            report = check = _validate_args(args)
        except TrainingInputError as exc:
            report = check = exc.report
        except (OSError, ValueError) as exc:
            check = {"ok": False, "errors": [str(exc)], "warnings": []}
    config = build_training_config(args, report)
    schedule = plan_schedule(args, report["train"]["n"] if report else None)
    sft_cmd = _sft_command(args, config, sft_dir, "bfloat16")
    merge_cmd = build_merge_command(base_model, sft_dir / "<trainer_state:best_model_checkpoint>", merged_dir)
    quant_cmd = f"{_q(Path(args.llama_dir) / 'build' / 'bin' / 'llama-quantize')} {_q(fp16_gguf)} {_q(q4_0_gguf)} Q4_0"

    return {
        "track": f"B04-Planner-{version_tag}",
        "version_tag": version_tag,
        "model_size": args.model_size,
        "base_model": base_model,
        "clean_base_verified": True,
        "checkpoint_selection": "trainer_state.json:best_model_checkpoint",
        "epochs": config["epochs"],
        "save_total_limit": config["save_total_limit"],
        "expected_checkpoints": schedule["expected_checkpoints"],
        **{k: config[k] for k in ("prompt_mode", "history_vocab", "max_prompt_tokens", "history_steps", "system_prompt_sha256",
                                  "manifest_sha256", "seed", "lr_scheduler_type", "lora_dropout", "weight_decay")},
        "training_config": config,
        "input_check": {k: check[k] for k in ("ok", "errors", "warnings")},
        "warnings": [*schedule["warnings"], *_naming_warning(args, config)],
        "use_hf": os.environ.get("USE_HF", "1"),
        "hf_transfer": os.environ.get("HF_HUB_ENABLE_HF_TRANSFER", "1"),
        "train_data": str(train_jsonl.as_posix()),
        "val_data": str(val_jsonl.as_posix()),
        "expected_artifact": gguf_name,
        "sft_cmd": sft_cmd,
        "merge_cmd": merge_cmd,
        "quant_cmd": quant_cmd,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-size", choices=("3b", "1.5b"), default="3b",
                   help="Clean Qwen2.5-Instruct size: 3b (primary) or 1.5b (control)")
    p.add_argument("--version-tag", default="v2", help="Version tag for independent artifact naming (default: v2)")
    p.add_argument("--gguf-name", default="", help="Optional explicit output GGUF filename override")
    p.add_argument("--train-data", type=Path, default=REPO_ROOT / "data" / "b04_planner_train.jsonl")
    p.add_argument("--val-data", type=Path, default=REPO_ROOT / "data" / "b04_planner_val.jsonl")
    p.add_argument("--work-root", type=Path, default=Path(DEFAULT_WORK_ROOT))
    p.add_argument("--drive-root", type=Path, default=Path(DEFAULT_DRIVE_ROOT))
    p.add_argument("--llama-dir", type=Path, default=Path(DEFAULT_LLAMA_DIR))
    p.add_argument("--epochs", type=int, default=2, help="Training epochs (default: 2 for Planner-v2 first control)")
    p.add_argument("--eval-steps", type=int, default=100)
    p.add_argument("--save-steps", type=int, default=100)
    p.add_argument("--save-total-limit", type=int, default=None,
                   help=f"Checkpoints to keep (default: all of this run, at least {DEFAULT_SAVE_TOTAL_LIMIT})")
    p.add_argument("--lr", default="1e-4")
    p.add_argument("--max-length", type=int, default=640)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--lr-scheduler-type", default="cosine")
    p.add_argument("--seed", type=int, default=42, help="Seed for training and data order")
    p.add_argument("--prompt-mode", choices=tuple(PROMPT_MODES), default=None,
                   help="System prompt the data must have (default: from --version-tag, v3 uses compact)")
    p.add_argument("--history-vocab", choices=HISTORY_VOCABS, default=None, help="Default: from --version-tag")
    p.add_argument("--max-prompt-tokens", type=int, default=None, help="Default: 400 for v3, 350 for v3.1 and later, otherwise 500")
    p.add_argument("--history-steps", type=int, default=None,
                   help="History entries per prompt in the data (default: 3 from v3.1 on, else 5)")
    p.add_argument("--manifest", type=Path, default=None,
                   help="Builder manifest to verify (default: the one next to --train-data, if any)")
    p.add_argument("--forbid-home-back", action=argparse.BooleanOptionalAction, default=None,
                   help="Refuse `back` answers on home screens (default: on for v3 history)")
    p.add_argument("--validate-only", action="store_true", help="Check the datasets offline and exit (1 if refused)")
    p.add_argument("--export-checkpoint", type=Path, default=None,
                   help="Optional explicit checkpoint directory to export (skips SFT; verifies adapter files)")
    p.add_argument("--cu-before", type=float, default=None, help="Optional Cloud GPU Colab CU balance before run")
    p.add_argument("--cu-after", type=float, default=None, help="Optional Cloud GPU Colab CU balance after run")
    p.add_argument("--allow-last-checkpoint-fallback", action="store_true",
                   help="Allow falling back to highest-step checkpoint if trainer_state.json lacks best_model_checkpoint")
    p.add_argument("--dry-run", action="store_true", help="Print resolved Cloud GPU plan offline without GPU")
    args = p.parse_args(argv)

    if args.validate_only:
        try:
            report = _validate_args(args)
        except TrainingInputError as exc:
            report = exc.report
        schedule = plan_schedule(args, report["train"]["n"])
        report["warnings"] = [*report["warnings"], *schedule.pop("warnings"), *_naming_warning(args, report)]
        print(json.dumps({**report, "schedule": schedule}, indent=2, ensure_ascii=False))
        return 0 if report["ok"] else 1

    if args.dry_run:
        print(json.dumps(build_plan(args), indent=2, ensure_ascii=False))
        return 0

    if sys.platform == "win32":
        raise RuntimeError(
            ""
            "Run scripts/run_b04_planner.py on Colab L4 Linux GPU only (or pass --dry-run offline)."
        )

    if not args.train_data.is_file() or not args.val_data.is_file():
        raise FileNotFoundError(
            f"Missing training/validation datasets ({args.train_data}, {args.val_data}). "
            "Run scripts/build_b04_planner_data.py first."
        )

    # Raises before the GPU is touched. The hashes recorded later are of the rows checked here.
    report = _validate_args(args)
    config = build_training_config(args, report)
    naming = _naming_warning(args, config)
    if naming:
        raise ValueError(naming[0])
    for warning in (*report["warnings"], *plan_schedule(args, report["train"]["n"])["warnings"]):
        print(f"WARNING: {warning}", file=sys.stderr)

    gpu_name, vram_gb, dtype = detect_gpu_profile()
    print(f"[B04-Planner-{args.version_tag}] GPU={gpu_name} ({vram_gb} GB), dtype={dtype}, model_size={args.model_size}")

    spec = MODEL_SPECS[args.model_size]
    base_model = str(spec["base_model"])
    gguf_name = _resolve_gguf_name(args)
    work_root = args.work_root / f"b04_{args.version_tag}_{args.model_size}"
    sft_dir = work_root / "lora_out"
    merged_dir = work_root / "merged_hf"
    artifact_dir = work_root / "artifacts"
    work_root.mkdir(parents=True, exist_ok=True)
    artifact_dir.mkdir(parents=True, exist_ok=True)

    import time as _time
    t_train0 = _time.perf_counter()
    provenance_source = "this_run"
    if args.export_checkpoint is not None:
        config, provenance_source = recorded_training_config(args.export_checkpoint, config)
        adapter_path = _validate_adapter_dir(args.export_checkpoint)
        ckpt_info = {
            "selection_mode": "explicit_export_checkpoint",
            "checkpoint_dir": args.export_checkpoint,
            "checkpoint_name": args.export_checkpoint.name,
            "checkpoint_step": _extract_step_num(args.export_checkpoint),
            "best_metric_name": "independent_action_eval",
            "best_metric_value": None,
            "best_global_step": _extract_step_num(args.export_checkpoint),
            "final_global_step": _extract_step_num(args.export_checkpoint),
            "trainer_state_path": None,
            "trainer_state_sha256": None,
            "log_history": [],
            "adapter_weight_file": adapter_path.name,
            "adapter_weight_sha256": sha256_file(adapter_path),
        }
        train_wall_sec = 0.0
    else:
        # 1. LoRA SFT
        config["dtype"], config["software"] = dtype, software_versions()
        earlier_runs = {p.name for p in sft_dir.iterdir()} if sft_dir.is_dir() else set()
        try:
            run_stream(_sft_command(args, config, sft_dir, dtype))
        finally:
            # Also after a crash: its checkpoints can still be exported.
            for run_dir in (sft_dir.iterdir() if sft_dir.is_dir() else ()):
                if run_dir.name not in earlier_runs and run_dir.is_dir():
                    (run_dir / TRAIN_CONFIG_NAME).write_text(
                        json.dumps(config, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        train_wall_sec = round(_time.perf_counter() - t_train0, 1)

        # 2. Deterministically resolve & validate best_model_checkpoint from trainer_state.json
        ckpt_info = resolve_best_checkpoint(
            sft_dir,
            allow_last_fallback=bool(args.allow_last_checkpoint_fallback),
            ignore_runs=earlier_runs,
        )
    best_ckpt = Path(ckpt_info["checkpoint_dir"])
    print(
        f"[B04-Planner-{args.version_tag}] Selected checkpoint: {best_ckpt} "
        f"(mode={ckpt_info['selection_mode']}, best_metric={ckpt_info['best_metric_value']})",
        flush=True,
    )
    adapter_base = check_adapter_base(best_ckpt, base_model)
    candidates = ckpt_info.get("candidates", [])
    if len(candidates) > 1:
        print(f"[B04-Planner-{args.version_tag}] Compare the best few with eval/eval_b04_planner.py before release "
              "(--export-checkpoint <dir> --gguf-name <name>.gguf):")
        for cand in candidates[:3]:
            print(f"  {best_ckpt.parent / cand['checkpoint']}  eval_loss={cand['eval_loss']}")
    if merged_dir.exists():
        shutil.rmtree(merged_dir)
    run_stream(build_merge_command(base_model, best_ckpt, merged_dir))

    # 3. Convert to FP16 GGUF and quantize to Q4_0
    convert_py, quant_bin = ensure_llama_cpp(args.llama_dir)
    fp16_gguf = work_root / f"planner_{args.version_tag}_{args.model_size}_f16.gguf"
    q4_0_gguf = artifact_dir / gguf_name
    run_stream(f"python3 {_q(convert_py)} {_q(merged_dir)} --outtype f16 --outfile {_q(fp16_gguf)}")
    run_stream(f"{_q(quant_bin)} {_q(fp16_gguf)} {_q(q4_0_gguf)} Q4_0")
    fp16_gguf.unlink(missing_ok=True)

    digest = sha256_file(q4_0_gguf)
    size_mb = round(q4_0_gguf.stat().st_size / (1024 * 1024), 2)
    update_sha256sums(artifact_dir / "SHA256SUMS.txt", gguf_name, digest)

    meta_names = meta_file_names(args)
    meta = {
        "track": f"B04-Planner-{args.version_tag}",
        "version_tag": args.version_tag,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "gpu": gpu_name,
        "vram_gb": vram_gb,
        "dtype": dtype,
        "model_size": args.model_size,
        "base_model": base_model,
        "epochs": config["epochs"],
        **{k: config.get(k) for k in ("prompt_mode", "history_vocab", "max_prompt_tokens", "history_steps", "system_prompt_sha256",
                                      "manifest_sha256", "seed", "lr_scheduler_type", "lora_dropout", "weight_decay")},
        "training_config": config,
        "training_config_source": provenance_source,
        "llama_cpp_commit": git_commit(args.llama_dir),
        "checkpoint_candidates": candidates,
        "train_wall_sec": train_wall_sec,
        "cu_before": args.cu_before,
        "cu_after": args.cu_after,
        "cu_used": round(args.cu_before - args.cu_after, 3) if (args.cu_before is not None and args.cu_after is not None) else None,
        "checkpoint": best_ckpt.name,
        "training_curve": ckpt_info.get("log_history", []),
        "weight_provenance": {
            "base_model": base_model,
            "checkpoint_selection_mode": ckpt_info["selection_mode"],
            "selected_checkpoint_name": ckpt_info["checkpoint_name"],
            "selected_checkpoint_step": ckpt_info["checkpoint_step"],
            "best_metric_name": ckpt_info["best_metric_name"],
            "best_metric_value": ckpt_info["best_metric_value"],
            "best_global_step": ckpt_info["best_global_step"],
            "final_global_step": ckpt_info["final_global_step"],
            "trainer_state_sha256": ckpt_info["trainer_state_sha256"],
            "adapter_base_model": adapter_base,
            "adapter_weight_file": ckpt_info["adapter_weight_file"],
            "adapter_weight_sha256": ckpt_info["adapter_weight_sha256"],
            "quant_type": "Q4_0",
            "gguf_name": gguf_name,
            "gguf_sha256": digest,
        },
        "train_sha256": report["train"]["sha256"],
        "val_sha256": report["val"]["sha256"],
        "artifact": {"name": gguf_name, "size_mb": size_mb, "sha256": digest},
    }
    for name in meta_names:
        (artifact_dir / name).write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if args.drive_root.exists():
        drive_out = args.drive_root / f"b04_planner_{args.version_tag}_artifacts" / args.model_size
        drive_out.mkdir(parents=True, exist_ok=True)
        update_sha256sums(drive_out / "SHA256SUMS.txt", gguf_name, digest)
        for fname in (gguf_name, *meta_names):
            src = artifact_dir / fname
            if src.is_file():
                shutil.copy2(src, drive_out / fname)
        print(f"[B04-Planner-{args.version_tag}] Synced artifacts to {drive_out}")
    else:
        print(f"WARNING: {args.drive_root} not found, artifacts are only in {artifact_dir}", file=sys.stderr)

    print(json.dumps(meta, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

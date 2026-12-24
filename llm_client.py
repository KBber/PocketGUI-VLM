"""Zero-dependency HTTP client for on-device llama-server (OpenAI-compatible multimodal API)."""

import base64
import json
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

DEFAULT_BASE_URL = "http://127.0.0.1:8080"

# Exact system prompt & user template matching train_gui_sft.jsonl (verified in T0)
SYSTEM_PROMPT = (
    "你是运行在手机端侧的GUI操作助手。请先在<think></think>中简短分析界面元素位置，"
    "再在<answer></answer>中输出严格JSON动作，坐标范围[0,1000]。"
)
USER_TEMPLATE = "请点击目标控件：{inst}"


def health(base_url: str = DEFAULT_BASE_URL, timeout: float = 5.0) -> Tuple[bool, str]:
    """Check llama-server /health endpoint."""
    url = base_url.rstrip("/") + "/health"
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            body = r.read().decode("utf-8", errors="replace")
            return r.status == 200, body
    except urllib.error.HTTPError as e:
        return False, f"HTTP {e.code}: {e.read().decode('utf-8', errors='replace')}"
    except Exception as e:
        return False, str(e)


def image_message(img_bytes: bytes, text: str, mime: str = "image/png") -> Dict[str, Any]:
    """Build an OpenAI-compatible multimodal user message with base64 data URI."""
    uri = f"data:{mime};base64," + base64.b64encode(img_bytes).decode("ascii")
    return {
        "role": "user",
        "content": [
            {"type": "image_url", "image_url": {"url": uri}},
            {"type": "text", "text": text},
        ],
    }


def chat(
    messages: List[Dict[str, Any]],
    grammar: Optional[str] = None,
    max_tokens: int = 160,
    temperature: float = 0.0,
    cache_prompt: bool = True,
    base_url: str = DEFAULT_BASE_URL,
    timeout: float = 180.0,
    logprobs: bool = False,
    top_logprobs: int = 0,
) -> Tuple[str, Dict[str, Any], float]:
    """
    Send a chat completion request to llama-server.

    Returns:
        (content_text, timings_dict, wall_time_seconds)
    """
    url = base_url.rstrip("/") + "/v1/chat/completions"
    body: Dict[str, Any] = {
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "cache_prompt": cache_prompt,
    }
    if grammar:
        body["grammar"] = grammar
    if logprobs:
        body["logprobs"] = True
        if top_logprobs > 0:
            body["top_logprobs"] = top_logprobs

    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.load(r)
    elapsed = time.perf_counter() - t0
    choice = data["choices"][0]
    content = choice["message"]["content"]
    timings = dict(data.get("timings", {}))
    if logprobs and "logprobs" in choice:
        timings["logprobs"] = choice["logprobs"]
    return content, timings, elapsed


def infer_gui(
    img_bytes: bytes,
    instruction: str,
    grammar: Optional[str] = None,
    max_tokens: int = 160,
    cache_prompt: bool = True,
    base_url: str = DEFAULT_BASE_URL,
    mime: str = "image/png",
    timeout: float = 180.0,
) -> Tuple[str, Dict[str, Any], float]:
    """Convenience wrapper using exact PocketGUI-VLM training system prompt & user template."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        image_message(img_bytes, USER_TEMPLATE.format(inst=instruction), mime=mime),
    ]
    return chat(
        messages=messages,
        grammar=grammar,
        max_tokens=max_tokens,
        temperature=0.0,
        cache_prompt=cache_prompt,
        base_url=base_url,
        timeout=timeout,
    )

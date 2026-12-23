"""Shared GUI grounding parser and scoring module for training (GRPO) and evaluation."""

import json
import math
import re
from typing import Any, Optional

ANSWER_RE = re.compile(r"<answer>\s*(\{.*?\})\s*</answer>", re.DOTALL)


def parse_answer(text: Any) -> Optional[dict]:
    """Extract and parse JSON payload inside <answer>...</answer>."""
    if not isinstance(text, str):
        return None
    m = ANSWER_RE.search(text)
    if not m:
        return None
    try:
        parsed = json.loads(m.group(1))
    except json.JSONDecodeError:
        return None
    return parsed if isinstance(parsed, dict) else None


def score(pred: Any, gt: Any) -> float:
    """
    Score a parsed GUI action prediction against ground truth.

    Rules:
    - Non-dict pred/gt or action mismatch -> 0.0
    - No bbox in gt (non-grounding action) -> 1.0
    - Missing or malformed point when bbox is present -> 0.0
    - Point inside/on bbox boundary (distance d == 0) -> 1.0
    - Point outside bbox -> 0.2 * exp(-d / 50), where d is Euclidean distance to bbox edge
    """
    if not isinstance(pred, dict) or not isinstance(gt, dict):
        return 0.0
    try:
        if pred.get("action") != gt.get("action"):
            return 0.0
        if "bbox" not in gt:
            return 1.0
        pt = pred["point"]
        if not isinstance(pt, (list, tuple)) or len(pt) != 2:
            return 0.0
        px, py = float(pt[0]), float(pt[1])
        bbox = gt["bbox"]
        if not isinstance(bbox, (list, tuple)) or len(bbox) != 4:
            return 0.0
        x1, y1, x2, y2 = (float(v) for v in bbox)
        if not all(math.isfinite(v) for v in (px, py, x1, y1, x2, y2)):
            return 0.0
    except (AttributeError, KeyError, TypeError, ValueError):
        return 0.0

    d = math.hypot(max(x1 - px, 0.0, px - x2), max(y1 - py, 0.0, py - y2))
    return 1.0 if d == 0.0 else 0.2 * math.exp(-d / 50.0)


def is_hit(pred: Any, gt: Any) -> bool:
    """Return True iff prediction achieves an exact grounding/action hit (score == 1.0)."""
    return score(pred, gt) == 1.0


def is_missing_point(pred: Any, gt: Any) -> bool:
    """Return True when gt requires a bbox, pred is a valid dict, and point is missing."""
    return isinstance(gt, dict) and "bbox" in gt and isinstance(pred, dict) and "point" not in pred

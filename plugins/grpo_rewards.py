"""ms-swift GRPO reward plugin using shared scoring.py (with inline fallback)."""

import json
import math
import re
import sys
from pathlib import Path
from typing import Any, List, Optional

# Try importing shared scoring.py from repo root; inline fallback if deployed standalone.
_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

try:
    from scoring import parse_answer, score
except ImportError:
    ANSWER_RE = re.compile(r"<answer>\s*(\{.*?\})\s*</answer>", re.DOTALL)

    def parse_answer(text: Any) -> Optional[dict]:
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


from swift.rewards import ORM, orms


class GUIGroundingORM(ORM):
    """GUI grounding reward: hit=1.0, miss=0.2*exp(-edge_dist/50), missing point=0.0."""

    def __call__(self, completions: List[str], solution: List[str], **kwargs) -> List[float]:
        rewards: List[float] = []
        for comp, sol in zip(completions, solution):
            try:
                gt = json.loads(sol) if isinstance(sol, str) else sol
                rewards.append(round(score(parse_answer(comp), gt), 6))
            except Exception:
                rewards.append(0.0)
        return rewards


orms["gui_grounding"] = GUIGroundingORM

"""T7 post-action verification, retry/handoff loop, and SafetyGuard for Android GUI automation."""

import time
from typing import Callable, Iterable, List, Optional, Sequence, Set, Tuple

from router import Decision
from ui_tree import Node, match, norm, signature

# Default allowlist: system apps + common personal social media apps (verified on Xiaomi 13 / MIUI)
DEFAULT_ALLOWED_PKGS: Set[str] = {
    "com.miui.home",
    "com.android.settings",
    "com.android.deskclock",
    "com.miui.calculator",
    "com.miui.notes",
    "com.miui.gallery",
    "com.ss.android.ugc.aweme",   # 抖音
    "com.xingin.xhs",             # 小红书
    "tv.danmaku.bili",            # 哔哩哔哩
    "com.smile.gifmaker",         # 快手
}

ALLOWED_ACTIONS: Set[str] = {"click", "type", "scroll", "swipe", "back", "wait", "done"}

# Risky / irreversible / external-facing keywords requiring explicit human confirmation
RISK_WORDS: Tuple[str, ...] = (
    "支付", "付款", "转账", "下单", "购买", "充值",
    "删除", "卸载", "清除", "恢复出厂", "注销",
    "发送", "发布", "评论", "私信", "转发", "分享",
)


def wait_stable(
    get_nodes: Callable[[], Optional[Sequence[Node]]],
    timeout: float = 15.0,
    interval: float = 0.5,
) -> Optional[Sequence[Node]]:
    """Wait until two consecutive UI tree dumps share the same structural signature."""
    last: Optional[str] = None
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        nodes = get_nodes()
        if nodes:
            sig = signature(nodes)
            if sig == last:
                return nodes
            last = sig
        time.sleep(interval)
    return None


def _has_checked(node: Node) -> bool:
    if node.flag("checked") or node.flag("selected"):
        return True
    return any(_has_checked(c) for c in node.children)


def check(
    expect: dict,
    nodes: Sequence[Node],
    shell: Optional[Callable[[str], str]] = None,
) -> bool:
    """
    Independent post-action condition verifier.
    Every condition in `expect` must hold; empty or unknown conditions always return False.
    """
    if not expect:
        return False
    for key, want in expect.items():
        if key == "package":
            ok = any(n.attr.get("package") == want for n in nodes)
        elif key == "text":
            ok = any(
                norm(want) in norm(n.attr.get(k, ""))
                for n in nodes
                for k in ("text", "content-desc")
            )
        elif key == "checked":
            hits = match(want, [n for n in nodes if n.actionable])
            ok = any(_has_checked(h) for h in hits)
        elif key == "shell":
            if shell is None or not isinstance(want, (list, tuple)) or len(want) != 2:
                ok = False
            else:
                ok = shell(want[0]).strip() == str(want[1])
        else:
            ok = False
        if not ok:
            return False
    return True


def guard(
    step: dict,
    node: Optional[Node],
    foreground_pkg: str,
    allowed_pkgs: Optional[Iterable[str]] = None,
) -> str:
    """
    SafetyGuard verdict:
      - "block": foreground package outside allowlist or action not permitted
      - "confirm": matches RISK_WORDS (in input text or target node labels) or clicking an unlabeled non-reversible icon
      - "allow": safe to execute automatically
    """
    pkg_allow = set(allowed_pkgs) if allowed_pkgs is not None else DEFAULT_ALLOWED_PKGS
    action = step.get("action", "")
    if foreground_pkg not in pkg_allow or action not in ALLOWED_ACTIONS:
        return "block"

    labels: List[str] = node.labels() if node is not None else []
    combined_text = (step.get("text", "") or "") + " " + " ".join(labels)
    if any(w in combined_text for w in RISK_WORDS):
        return "confirm"

    if action == "click" and not labels and not step.get("reversible", False):
        return "confirm"

    return "allow"


def run_step(
    step: dict,
    verify: Callable[[dict], bool],
    propose: Callable[[dict, int], Tuple[Decision, str]],
    confirm: Callable[[dict, Decision], bool],
    act: Callable[[dict, Decision], None],
    max_attempts: int = 2,
    allowed_pkgs: Optional[Iterable[str]] = None,
    dry_run: bool = False,
) -> str:
    """
    Execute a single guarded, verified step with up to `max_attempts` tries.
    Returns "ok", "dry_run", or "need_human".
    """
    for attempt in range(max_attempts):
        if verify(step):
            return "ok"
        decision, foreground = propose(step, attempt)
        if decision.layer == "fail":
            continue
        verdict = guard(step, decision.node, foreground, allowed_pkgs=allowed_pkgs)
        if verdict == "block":
            return "need_human"
        if verdict == "confirm" and not confirm(step, decision):
            return "need_human"
        if dry_run:
            return "dry_run"
        act(step, decision)
    return "ok" if verify(step) else "need_human"

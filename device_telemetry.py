"""Optional per-step phone readings for `run_task_loop(telemetry_fn=...)`. Read-only."""

import re
from typing import Dict, Optional

import a11y_bridge
import ui_tree


def _shell(*args: str) -> str:
    try:
        return ui_tree.adb("shell", *args, timeout=5).decode("utf-8", "replace")
    except Exception:  # adb missing, timeout, or a non-zero exit such as "no such process"
        return ""


def _number(pattern: str, text: str) -> Optional[int]:
    m = re.search(pattern, text, re.MULTILINE)
    return int(m.group(1)) if m else None


def device_telemetry() -> Dict[str, Optional[float]]:
    """Battery, temperature, llama-server peak memory, and process ids. None means unavailable.

    A process id that changes within a run means that process restarted.
    """
    battery = _shell("dumpsys", "battery")
    tenths = _number(r"^\s*temperature:\s*(-?\d+)", battery)
    llama_pid = _number(r"^(\d+)", _shell("pidof", "llama-server"))
    peak_kb = _number(r"^VmHWM:\s*(\d+)", _shell("cat", f"/proc/{llama_pid}/status")) if llama_pid else None
    return {
        "battery_pct": _number(r"^\s*level:\s*(\d+)", battery),
        "temperature_c": None if tenths is None else tenths / 10,
        "peak_memory_mb": None if peak_kb is None else round(peak_kb / 1024, 1),
        "llama_pid": llama_pid,
        "bridge_pid": (a11y_bridge.ping() or {}).get("pid"),
    }

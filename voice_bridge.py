"""Lets a voice-guard task controller act as the runtime's permission guard."""

from threading import RLock
from typing import Any, Hashable, Optional, Tuple

from permission_guard import HARD_BLOCKED_ACTIONS, PermissionSnapshot

_BOOKMARK_ACTIONS = frozenset({"bookmark", "favorite", "unfavorite"})


class VoicePermissionAdapter:
    """`PermissionGuard` interface over a `VoiceTaskControl`-compatible object.

    Uses only `version`, `snapshot()` and `claim()`. Nothing is cached except the claimed ticket,
    so a pause, cancel or revocation takes effect at the next check. Anything unexpected from the
    controller, including an exception, is a denial.

    The controller lets each version be claimed once, so two executors cannot run the same plan.
    If another component has already claimed the current version, pass its ticket in.
    """

    def __init__(self, control: Any, ticket: Any = None):
        self._control = control
        self._ticket = ticket
        self._lock = RLock()

    @property
    def version(self) -> int:
        try:
            version = self._control.version
        except Exception:
            return -1
        return version if type(version) is int else -1

    @property
    def ticket(self) -> Any:
        """The claimed ticket, for the controller's `progress()` and `finish()`."""
        return self._ticket

    @property
    def plan_id(self) -> Optional[Hashable]:
        """Which plan is active, or None. Pausing, resuming or revoking save does not change it."""
        row = self._row()
        return None if row is None else tuple(str(row.get(k)) for k in ("app", "goal", "topic", "count"))

    def _row(self) -> Optional[dict]:
        try:
            row = self._control.snapshot()
        except Exception:
            return None
        return row if isinstance(row, dict) and type(row.get("version")) is int else None

    def snapshot(self) -> PermissionSnapshot:
        row = self._row()
        if row is None:
            return PermissionSnapshot(version=self.version, running=False, bookmark_allowed=False)
        running = row.get("state") == "running" and row.get("cancelled") is False
        save = "save" in (row.get("allowed") or ()) and "save" not in (row.get("forbidden") or ())
        return PermissionSnapshot(
            version=row["version"], running=running, bookmark_allowed=running and save,
        )

    def check_dispatch(self, action: str, expected_version: int) -> Tuple[bool, str]:
        if action in HARD_BLOCKED_ACTIONS:
            return False, "blocked_action"
        denied = (False, "permission_revoked")
        with self._lock:
            now = self.snapshot()
            if not now.running or type(expected_version) is not int or now.version != expected_version:
                return denied
            if action in _BOOKMARK_ACTIONS and not now.bookmark_allowed:
                return denied
            try:
                if self._ticket is None or self._ticket.version != expected_version:
                    self._ticket = self._control.claim(expected_version)
                # Last, because it rechecks version and state under the controller's own lock.
                # Every permission change bumps the version, so the answers above still hold.
                if self._ticket is None or self._ticket() is not False:
                    return denied
            except Exception:
                return denied
            return True, "ok"

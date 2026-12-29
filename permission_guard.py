"""Thread-safe monotonic versioned permission guard (voice-guard contract)."""

from dataclasses import dataclass
from threading import Event, RLock
from typing import FrozenSet, Tuple

HARD_BLOCKED_ACTIONS: FrozenSet[str] = frozenset({
    "comment",
    "post",
    "message",
    "follow",
    "purchase",
    "order",
})


@dataclass(frozen=True)
class PermissionSnapshot:
    version: int
    running: bool
    bookmark_allowed: bool
    blocked_actions: Tuple[str, ...] = tuple(sorted(HARD_BLOCKED_ACTIONS))


class PermissionGuard:
    """Monotonic versioned permission gate checked immediately before bridge dispatch."""

    def __init__(self, *, running: bool = True, bookmark_allowed: bool = False):
        self._lock = RLock()
        self._stopped = Event()
        if not running:
            self._stopped.set()
        self._version = 1
        self._bookmark_allowed = bool(bookmark_allowed)

    @property
    def version(self) -> int:
        with self._lock:
            return self._version

    def snapshot(self) -> PermissionSnapshot:
        with self._lock:
            running = not self._stopped.is_set()
            return PermissionSnapshot(
                version=self._version,
                running=running,
                bookmark_allowed=running and self._bookmark_allowed,
            )

    def revoke_all(self) -> int:
        with self._lock:
            self._stopped.set()
            self._bookmark_allowed = False
            self._version += 1
            return self._version

    def revoke_bookmark(self) -> int:
        with self._lock:
            self._bookmark_allowed = False
            self._version += 1
            return self._version

    def check_dispatch(self, action: str, expected_version: int) -> Tuple[bool, str]:
        """Return (allowed, reason). Fails closed on version mismatch, stop, or blocked action."""
        if action in HARD_BLOCKED_ACTIONS:
            return False, "blocked_action"
        with self._lock:
            if self._stopped.is_set() or expected_version != self._version:
                return False, "permission_revoked"
            if action in ("bookmark", "favorite", "unfavorite") and not self._bookmark_allowed:
                return False, "permission_revoked"
            return True, "ok"

"""Sanitized mirror of the voice-guard versioned task controller interface."""

from dataclasses import asdict, dataclass, replace
from threading import Event, RLock
from typing import Optional, Tuple


@dataclass(frozen=True)
class VoicePlan:
    app: str
    action: str
    topic: str
    limit: int
    detail: bool = True
    save: bool = False


@dataclass(frozen=True)
class PlannerTask:
    app: str
    goal: str
    topic: str
    count: int
    allowed: Tuple[str, ...]
    forbidden: Tuple[str, ...]
    version: int
    cancelled: bool
    state: str


class Ticket:
    def __init__(self, owner: "VoiceTaskControl"):
        self.owner = owner
        self.lock = owner.lock
        self.version = owner.version
        self.offset = owner.completed

    def __call__(self) -> bool:
        with self.lock:
            return (
                self.owner.state != "running"
                or self.owner.stopped.is_set()
                or self.version != self.owner.version
            )

    def progress(self, count: int) -> None:
        with self.lock:
            if not self() and self.owner.plan and self.owner.completed < count <= self.owner.plan.limit:
                self.owner.completed = count


class VoiceTaskControl:
    """Thread-safe monotonic versioned controller matching the voice-guard branch."""

    def __init__(self, verify_existing: bool = False):
        self.lock = RLock()
        self.stopped = Event()
        self.version = self.last = self.completed = 0
        self._claimed: Optional[int] = None
        self.plan: Optional[VoicePlan] = None
        self.state = "idle"
        self.verify = verify_existing

    def start_plan(self, plan: VoicePlan) -> int:
        with self.lock:
            self.stopped = Event()
            self.plan = plan
            self.completed = 0
            self.state = "running"
            self.version += 1
            return self.version

    def snapshot(self) -> Optional[dict]:
        with self.lock:
            p = self.plan
            if not p:
                return None
            running = self.state == "running" and not self.stopped.is_set()
            allowed = [p.action] if running else []
            if running and p.detail:
                allowed.append("detail")
            forbidden = ["comment", "post", "message", "follow", "order"]
            (allowed if running and p.save and not self.verify else forbidden).append("save")
            return asdict(
                PlannerTask(
                    p.app,
                    p.action,
                    p.topic,
                    p.limit,
                    tuple(allowed),
                    tuple(forbidden),
                    self.version,
                    self.state == "cancelled",
                    self.state,
                )
            )

    def revoke_save(self) -> int:
        with self.lock:
            if self.plan is not None:
                self.plan = replace(self.plan, save=False)
            self.version += 1
            return self.version

    def pause_and_revoke_save(self) -> int:
        """Mirror damaged-transcript clarify: revoke save, pause, bump version."""
        with self.lock:
            if self.plan is not None:
                self.plan = replace(self.plan, save=False)
            self.stopped.set()
            self.state = "paused"
            self.version += 1
            return self.version

    def pause(self) -> int:
        with self.lock:
            self.stopped.set()
            self.state = "paused"
            self.version += 1
            return self.version

    def resume(self) -> int:
        with self.lock:
            if self.state == "paused":
                self.state = "running"
                self.stopped.clear()
                self.version += 1
            return self.version

    def cancel(self) -> int:
        with self.lock:
            self.stopped.set()
            self.state = "cancelled"
            self.version += 1
            return self.version

    def claim(self, version: int) -> Optional[Ticket]:
        with self.lock:
            ticket = Ticket(self)
            if version != self.version or ticket() or self._claimed == version:
                return None
            self._claimed = version
            return ticket

    def finish(self, ticket: Ticket) -> bool:
        with self.lock:
            if ticket():
                return False
            self.state = "done"
            return True

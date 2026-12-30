"""Versioned social-only controller. One serial worker, independent ASR producer."""
from dataclasses import asdict, dataclass, replace
import re
from threading import Event, RLock
from time import perf_counter
import unicodedata

from hybrid_intent import route, Utterance


@dataclass(frozen=True)
class PlannerTask:
    app: str
    goal: str
    topic: str
    count: int
    allowed: tuple
    forbidden: tuple
    version: int
    cancelled: bool
    state: str


class Ticket:
    def __init__(self, owner):
        self.owner = owner
        self.lock = owner.lock
        self.version = owner.version
        self.offset = owner.completed

    def __call__(self):
        with self.lock:
            return (self.owner.state != "running" or self.owner.stopped.is_set()
                    or self.version != self.owner.version)

    def progress(self, count):
        with self.lock:
            if not self() and self.owner.completed < count <= self.owner.plan.limit:
                self.owner.completed = count


class SocialControl:
    def __init__(self, verify_existing=False):
        self.lock = RLock()
        self.stopped = Event()
        self.version = self.last = self.completed = 0
        self._claimed = None
        self.plan = None
        self.state = "idle"
        self.verify = verify_existing

    def snapshot(self):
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
            return asdict(PlannerTask(p.app, p.action, p.topic, p.limit, tuple(allowed),
                                      tuple(forbidden), self.version, self.state == "cancelled", self.state))

    def _clarify_without_save(self):
        self.plan = replace(self.plan, save=False)
        self.stopped.set()
        self.version += 1
        self.state = "paused"
        return "clarify"

    def accept(self, utterance, sequence=None):
        start = perf_counter()
        if utterance.final is not True:
            return "pending"
        with self.lock:
            if sequence is not None:
                if sequence <= self.last:
                    return "duplicate"
                self.last = sequence
            intent = route(utterance)
            if not isinstance(utterance.text, str) or intent.reason == "invalid_input":
                return "reject"
            text = re.sub(r"\s+", "", unicodedata.normalize("NFKC", utterance.text)).strip(",。.!?")
            active = self.state in ("running", "paused")
            change = re.fullmatch(r"换成([一-鿿a-zA-Z0-9]{1,24})相关的(?:[,。]?先?别收藏了?)?", text)
            count = re.fullmatch(r"(继续[,。]?)?改成([一二两三四五六七八九十1-9]|10)条", text)
            if active and re.fullmatch(r"(?:先)?(?:别|不要)[,。]?收藏(?:了)?", text):
                self.plan = replace(self.plan, save=False)
            elif (active and utterance.source == "asr" and intent.status == "clarify"
                  and intent.reason in ("ambiguous_save", "unclear_social_topic")):
                # A damaged tail can be a withdrawal. Never carry permission
                # through clarification, even after an explicit resume.
                return self._clarify_without_save()
            elif active and change and not re.search(r"别|取消|停止|暂停|算了|不要", change[1]):
                check = route(Utterance("小红书搜" + change[1], "asr"))
                if not check.social or check.social.save or check.social.topic != change[1].lower():
                    return self._clarify_without_save() if "别收藏" in text else "clarify"
                self.plan = replace(self.plan, topic=check.social.topic, save=False)
                self.completed = 0
            elif intent.status == "cancelled":
                self.stopped.set()
                self.version += 1
                pause = re.search(r"暂停|停下|停一停|停一下|等一下|^停$|先停", text)
                cancel = re.search("算了|取消|撤回|别|不要", text)
                self.state = "paused" if active and pause and not cancel else "cancelled"
                self.stop_ms = (perf_counter() - start) * 1000
                return self.state
            elif text == "继续" and self.state == "paused":
                self.state = "running"
                self.stopped.clear()
            elif active and count:
                n = count[2].replace("两", "二")
                self.plan = replace(self.plan, limit=int(n) if n.isdigit() else "零一二三四五六七八九十".index(n))
                if count[1] and self.state == "paused":
                    self.state = "running"
                    self.stopped.clear()
            elif intent.social and not self.stopped.is_set():
                self.plan = intent.social
                self.completed = 0
                self.state = "running"
            else:
                return "clarify" if text.startswith(("改成", "换成", "继续")) or intent.social else intent.status
            self.version += 1
            return self.state

    def submit(self, utterance, sequence):
        # Only the streaming owner may start a new generation after cancellation.
        with self.lock:
            if (sequence > self.last and self.state == "cancelled"
                    and utterance.final is True and route(utterance).social):
                self.stopped = Event()
                self.state = "idle"
            return self.accept(utterance, sequence)

    def claim(self, version):
        """One execution per revision, including callers outside the mic worker."""
        with self.lock:
            ticket = Ticket(self)
            if version != self.version or ticket() or self._claimed == version:
                return
            self._claimed = version
            return ticket

    def finish(self, ticket):
        with self.lock:
            if ticket():
                return False
            self.state = "done"
            return True

    def execute(self, version, executor):
        with self.lock:
            ticket = self.claim(version)
            if ticket is None:
                return
            left = self.plan.limit - ticket.offset
            plan = replace(self.plan, limit=left)
        try:
            result = executor(plan, cancelled=ticket) if left > 0 else {"status": "done"}
        finally:
            current = self.finish(ticket)
        if current:
            return result

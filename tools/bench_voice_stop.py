"""Offline final-to-gate timing while an executor is between two actions."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from threading import Barrier
from time import perf_counter_ns

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import social_agent as social
from hybrid_intent import Utterance
from voice_control import SocialControl, Ticket


def measure(rounds=1000):
    barrier = Barrier(2, timeout=5)
    times = []

    def forbidden():
        raise AssertionError("post-stop dispatch")

    def worker():
        for _ in range(rounds):
            barrier.wait()
            token = social._SESSION.set((Ticket(control), {"actions": 0}))
            barrier.wait()
            barrier.wait()
            try:
                social._dispatch_action(forbidden)
            except social.SocialStop:
                pass
            finally:
                social._SESSION.reset(token)
            barrier.wait()

    with ThreadPoolExecutor(1) as pool:
        future = pool.submit(worker)
        for i in range(rounds):
            control = SocialControl()
            control.submit(Utterance("抖音刷五条视频", "asr"), 1)
            stop = Utterance(("暂停", "停下", "算了")[i % 3], "asr")
            barrier.wait()
            barrier.wait()
            start = perf_counter_ns()
            control.submit(stop, 2)
            assert control.stopped.is_set()
            times.append((perf_counter_ns() - start) / 1e6)
            barrier.wait()
            barrier.wait()
        future.result()
    print(rounds, "stops, 0 new actions, P50/P95/max ms", np.percentile(times, [50, 95, 100]))


if __name__ == "__main__":
    measure()

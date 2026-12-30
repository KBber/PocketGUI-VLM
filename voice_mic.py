"""Opt-in local PCM16 capture. No audio persistence or network ASR."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
from queue import Queue, Full, Empty
from threading import Event

from asr_adapter import SenseVoice, Transcript
from hybrid_intent import Utterance
from voice_control import SocialControl


def segments(frames, threshold=420):
    """20 ms frames, 160 ms pre-roll, 1.8 s hangover for long MiniMax pauses. Drop overlong turns."""
    import numpy as np
    lead = deque(maxlen=8)
    data = []
    quiet = voiced = 0
    for frame in frames:
        samples = np.frombuffer(frame, dtype="<i2").astype("float32")
        speech = np.mean(samples * samples) >= threshold ** 2
        if not data and not speech:
            lead.append(frame)
            continue
        if not data:
            data.extend(lead)
            lead.clear()
        if len(data) <= 1500:
            data.append(frame)
        voiced += int(speech)
        quiet = 0 if speech else quiet + 1
        if quiet >= 90:
            if 6 <= voiced and len(data) <= 1500:
                yield b"".join(data[:-80])
            data = []
            quiet = voiced = 0


def listen(frames, decode, control, executor, emit=print):
    listen_events((decode(pcm) for pcm in segments(frames)), control, executor, emit)


def listen_events(events, control, executor, emit=print):
    """The same final-only gate and serial worker for local and remote ASR."""
    def work(version):
        try:
            result = control.execute(version, executor)
        except Exception:
            emit(json.dumps({"version": version, "status": "execution_failed"}))
            return
        if result:
            emit(json.dumps({"version": version, "status": result["status"]}))

    with ThreadPoolExecutor(max_workers=1) as pool:
        try:
            for seq, event in enumerate(events, control.last + 1):
                if isinstance(event, Transcript):
                    if event.final is not True:
                        continue
                    event = event.text
                # Bind work to the exact revision accepted, before any I/O or callbacks.
                with control.lock:
                    status = control.submit(Utterance(event, "asr"), seq)
                    task = control.snapshot()
                emit(json.dumps({"status": status, "task": task}, ensure_ascii=False))
                if executor and status == "running":
                    pool.submit(work, task["version"])
        finally:
            control.accept(Utterance("算了", "asr"))


def social_executor(args):
    if args.live_a11y:
        from social_agent import run_social
        return partial(run_social, width=args.width, height=args.height,
                       verify_existing=args.verify_existing,
                       model_url=args.base_url if args.social_llm else None)


def mic_frames(blocksize=320):
    import sounddevice as sd
    frames = Queue(maxsize=16000 // blocksize)
    failed = Event()

    def capture(data, count, timing, status):
        try:
            if status:
                raise Full
            frames.put_nowait(bytes(data))
        except Full:
            failed.set()
            raise sd.CallbackAbort

    with sd.RawInputStream(samplerate=16000, channels=1, dtype="int16", blocksize=blocksize,
                           callback=capture, finished_callback=failed.set):
        while not failed.is_set():
            try:
                yield frames.get(timeout=1)
            except Empty:
                break
        raise RuntimeError("microphone stream interrupted")


def microphone(args):
    control = SocialControl(args.verify_existing)
    decoder = SenseVoice(args.asr_model_dir)
    decoder(bytes(16000))  # Warm up before opening the stream.
    try:
        listen(mic_frames(), decoder, control, social_executor(args))
    except KeyboardInterrupt:
        pass
    return 0

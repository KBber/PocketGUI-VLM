"""Explicit, remote Cartesia speech I/O. Never send screen or task contents to TTS."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, ExitStack
from http.client import HTTPSConnection
import json
import os
from pathlib import Path
import sys
from threading import Event, Lock
import time
import uuid
import wave

from asr_adapter import Transcript
from voice_control import SocialControl
from voice_mic import listen_events, mic_frames, social_executor

VERSION = "2026-08-14"
URL = ("wss://api.cartesia.ai/stt/turns/websocket?model=ink-preview"
       "&encoding=pcm_s16le&sample_rate=16000&language_hint=zh&language_hint=en")
BLOCK = 1280  # 80 ms at 16 kHz
LOG_DIR = Path(__file__).resolve().parent / "data/asr/voice_events"


def _notice(message):
    print(message, file=sys.stderr, flush=True)


class SpeechServiceError(RuntimeError):
    def __init__(self, event):
        super().__init__("unexpected STT event")
        self.status = event.get("status_code")


def _service_event(raw):
    event = json.loads(raw)
    if event["type"] == "error":
        raise SpeechServiceError(event)
    return event


def wav_frames(stream):
    """Replay at microphone speed, without transmitting the WAV header."""
    remaining = stream.getnframes()
    while remaining:
        count = min(BLOCK, remaining)
        chunk = stream.readframes(count)
        if len(chunk) != 2 * count:
            raise ValueError("truncated PCM")
        remaining -= count
        yield chunk
        time.sleep(len(chunk) / 32000)


def receive(ws, frames, closed_ok, *, mic=False):
    """Drain events between 80 ms chunks, including silence, then flush a finite WAV."""
    if _service_event(ws.recv(timeout=8)).get("type") != "connected":
        raise RuntimeError("STT connection failed")
    if mic:
        _notice("Cartesia 已连接，正在打开默认麦克风…")
    for index, frame in enumerate(frames):
        ws.send(frame)
        if mic and index == 0:
            _notice("麦克风已开启，正在发送音频。请说话，按 Ctrl+C 停止。")
        while True:
            try:
                raw = ws.recv(timeout=0)
            except TimeoutError:
                break
            yield raw
    ws.send('{"type":"close"}')
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        try:
            yield ws.recv(timeout=max(.01, deadline - time.monotonic()))
        except closed_ok:
            return
    raise TimeoutError("STT close timed out")


def turns(messages, interrupt, *, mic=False):
    active = False
    for raw in messages:
        event = _service_event(raw)
        kind = event["type"]
        if kind == "turn.start":
            if active:
                raise ValueError("overlapping turns")
            active = True
            interrupt()
            if mic:
                _notice("检测到说话，等待完整指令…")
        elif kind in ("turn.update", "turn.eager_end", "turn.resume"):
            continue
        elif kind == "turn.end":
            if not active:  # Duplicate final without a new turn.
                continue
            active = False
            text = event["transcript"]
            if not isinstance(text, str):
                raise ValueError("invalid transcript")
            if text.strip():
                yield Transcript(text, True)
            elif mic:
                _notice("未识别到有效文字，请再说一次。")
        else:
            raise RuntimeError("unexpected STT event")
    if active:
        raise RuntimeError("incomplete turn")


def synthesize(key, voice, phrase):
    payload = {"model_id": "sonic-3.6", "language": "zh", "voice": voice,
               "transcript": phrase, "output_format": {"container": "raw",
               "encoding": "pcm_s16le", "sample_rate": 16000}}
    headers = {"Authorization": "Bearer " + key, "Cartesia-Version": VERSION,
               "Content-Type": "application/json"}
    with closing(HTTPSConnection("api.cartesia.ai", timeout=6)) as http:
        http.request("POST", "/tts/bytes", json.dumps(payload).encode(), headers)
        response = http.getresponse()
        if response.status != 200 or "json" in response.getheader("Content-Type", ""):
            raise RuntimeError("speech request failed")
        audio = response.read(320001)
        if not audio or len(audio) > 320000 or len(audio) % 2:
            raise ValueError("invalid speech response")
        return audio


class Speaker:
    """Only fixed prompts. Suppress late audio if a new turn has started."""
    def __init__(self, key, voice, output, pool):
        self.key, self.voice = key, voice
        self.output, self.pool = output, pool
        self.cancel = Event()

    def interrupt(self):
        self.cancel.set()

    def say(self, phrase):
        self.interrupt()
        self.cancel = Event()
        self.pool.submit(self._play, phrase, self.cancel)

    def _play(self, phrase, cancel):
        try:
            if cancel.is_set():
                return
            pcm = synthesize(self.key, self.voice, phrase)
            if cancel.is_set():
                return
            with self.output(samplerate=16000, channels=1, dtype="int16", latency="low") as out:
                for i in range(0, len(pcm), 640):
                    if cancel.is_set():
                        out.abort()
                        return
                    out.write(pcm[i:i+640])
        except Exception:
            print("Cartesia playback unavailable", file=sys.stderr)


PROMPTS = {"running": "收到任务。", "paused": "任务已暂停。", "cancelled": "任务已停止。",
           "clarify": "请再说清楚一点。", "reject": "这条指令无法执行。",
           "ok": "任务已结束。", "partial": "结果未完全核实。",
           "need_human": "需要你确认。", "execution_failed": "任务执行中断。"}


def export_reply(key, voice, phrase):
    if not phrase:
        raise ValueError("no reply")
    pcm = synthesize(key, voice, phrase)
    folder = LOG_DIR.parent / "voice_replies"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / (uuid.uuid4().hex + ".wav")
    with path.open("xb") as file, wave.open(file, "wb") as out:
        out.setparams((1, 2, 16000, 0, "NONE", ""))
        out.writeframes(pcm)
    print(f"data/asr/voice_replies/{path.name}", file=sys.stderr)


class Feedback:
    def __init__(self, log=None, speaker=None):
        self.log, self.speaker = log, speaker
        self.lock = Lock()
        self.version = 0
        self.speaking_turn = False
        self.reply = None
        self.allowed_save = False
        self.started = time.monotonic()

    def interrupt(self):
        with self.lock:
            self.speaking_turn = True
            if self.speaker:
                self.speaker.interrupt()

    def __call__(self, line):
        event = json.loads(line)
        with self.lock:
            task = event.get("task") or {}
            status = event["status"]
            phrase = PROMPTS.get(status)
            if "task" in event:
                self.speaking_turn = False
                self.version = task.get("version", 0)
                allowed = "save" in task.get("allowed", ())
                if status == "running" and self.allowed_save and not allowed:
                    phrase = "已关闭收藏权限。"
                if task.get("state") == "running":
                    self.allowed_save = allowed
            elif event["version"] != self.version:
                return
            self.reply = phrase
            # No text, topic, captions, credentials, user identifiers or audio in the dataset.
            record = dict(elapsed_ms=round((time.monotonic() - self.started) * 1000),
                          phase="intent" if "task" in event else "execution",
                          status=status, version=self.version, training_eligible=False)
            if task:
                record.update(app=task["app"], goal=task["goal"], count=task["count"],
                              state=task["state"], allow_save="save" in task["allowed"])
            if self.log:
                print(json.dumps(record, ensure_ascii=False), file=self.log, flush=True)
            print(json.dumps(record, ensure_ascii=False), flush=True)
            if self.speaker and not self.speaking_turn and self.reply:
                self.speaker.say(self.reply)


def credentials():
    voice = os.environ.get("CARTESIA_VOICE_ID", "").strip()
    if sys.platform == "win32" and "CARTESIA_API_KEY" not in os.environ:
        from tools.cartesia_windows import read_credentials
        key, saved_voice = read_credentials()
        return key, voice or saved_voice
    return os.environ.get("CARTESIA_API_KEY", "").strip(), voice


def run_cartesia(args):
    try:
        key, voice = credentials()
    except Exception:
        print("Could not read Windows credentials. Check pywin32 or set CARTESIA_API_KEY.", file=sys.stderr)
        return 2
    if not key or ((args.speak or args.reply_wav) and not voice):
        print("Use tools/cartesia.cmd on Windows or set CARTESIA_API_KEY and, for speech output, "
              "CARTESIA_VOICE_ID.", file=sys.stderr)
        return 2
    control = SocialControl(args.verify_existing)
    try:
        from websockets.sync.client import connect
        from websockets.exceptions import ConnectionClosedOK
        if args.mic or args.speak:
            import sounddevice as sd
        with ExitStack() as stack:
            if args.mic:
                frames = mic_frames(BLOCK)
            else:
                wav = stack.enter_context(wave.open(str(args.audio_file), "rb"))
                if ((wav.getnchannels(), wav.getframerate(), wav.getsampwidth()) != (1, 16000, 2)
                        or not 0 < wav.getnframes() <= 480000 or args.live_a11y):
                    raise ValueError("invalid replay")
                frames = wav_frames(wav)
            speaker = log = None
            if args.speak:
                pool = stack.enter_context(ThreadPoolExecutor(max_workers=1))
                speaker = Speaker(key, voice, sd.RawOutputStream, pool)
            if args.voice_log:
                LOG_DIR.mkdir(parents=True, exist_ok=True)
                log = stack.enter_context((LOG_DIR / (uuid.uuid4().hex + ".jsonl")).open("x", encoding="utf8"))
            feedback = Feedback(log, speaker)
            ws = stack.enter_context(connect(URL, additional_headers={"X-API-Key": key, "Cartesia-Version": VERSION},
                                             proxy=None, open_timeout=8, close_timeout=2, ping_interval=3,
                                             ping_timeout=3, compression=None, max_size=65536))
            stack.enter_context(closing(frames))
            messages = receive(ws, frames, ConnectionClosedOK, mic=args.mic)
            try:
                events = turns(messages, feedback.interrupt, mic=args.mic)
                listen_events(events, control, social_executor(args), feedback)
            finally:
                if speaker and args.mic:
                    speaker.interrupt()
            if not args.mic and not control.last:
                print("No final transcript received.", file=sys.stderr)
                return 2
            if args.reply_wav:
                export_reply(key, voice, feedback.reply)
    except KeyboardInterrupt:
        return 130
    except ImportError as error:
        package = {"_cffi_backend": "cffi", "_sounddevice": "sounddevice",
                   "sounddevice": "sounddevice", "cffi": "cffi"}.get(error.name)
        if package:
            _notice(f"无法加载音频依赖 {package}，请检查项目虚拟环境。")
        else:
            _notice("无法加载组件，请检查 websockets 15.x、sounddevice 和 cffi。")
        return 2
    except Exception as error:
        # Vendor exception text can contain request headers or transcripts.
        status = (error.status if isinstance(error, SpeechServiceError)
                  else getattr(getattr(error, "response", None), "status_code", None))
        if status in (401, 403):
            _notice(f"Cartesia 拒绝访问（{status}），请检查 API Key 和语音识别权限。")
        elif status in (402, 429):
            _notice(f"Cartesia 用量受限（{status}），请检查额度和并发限制。")
        elif type(error).__name__ == "PortAudioError":
            _notice("无法打开麦克风，请检查 Windows 默认输入设备、权限和设备占用情况。")
        elif isinstance(error, TimeoutError):
            _notice("Cartesia 连接或响应超时，请检查网络。")
        else:
            _notice(f"Cartesia 会话已停止（{type(error).__name__}），未自动重试。")
        return 2
    return 0

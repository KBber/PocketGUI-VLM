"""Local ASR sources. One session represents one complete user command."""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Optional, Protocol
import wave


@dataclass(frozen=True)
class Transcript:
    text: str = field(repr=False)
    final: bool


class StreamingASR(Protocol):
    """Future microphone backend. PCM16 mono, 16 kHz. End of command is explicit."""
    def feed(self, pcm: bytes, *, end: bool) -> Iterable[Transcript]: ...


@dataclass
class MockASR:
    events: Iterable[Transcript]

    def __iter__(self):
        return iter(self.events)


class ASRSession:
    """Consume serial updates, sealing the session before dispatch, even on failure."""
    def __init__(self, on_final: Callable[[str], dict]):
        self.on_final = on_final
        self.closed = False

    def push(self, event: Transcript) -> dict:
        if self.closed:
            return no_action("reject", "session_closed")
        if not isinstance(event, Transcript) or type(event.final) is not bool or not isinstance(event.text, str):
            self.closed = True
            return no_action("reject", "invalid_asr_event")
        if not event.final:
            return no_action("pending", "await_final")
        self.closed = True
        if not event.text.strip():
            return no_action("clarify", "empty")
        return self.on_final(event.text)


def no_action(status, reason):
    return dict(source="asr", status=status, reason=reason, goal=None, actions=0, verified=[])


class AudioFileASR:
    """Read one bounded PCM WAV. A pause is never treated as a command boundary."""
    def __init__(self, decode: Callable[[bytes], str]):
        self.decode = decode

    def recognize(self, path: Path) -> Transcript:
        with wave.open(str(path), "rb") as wav:
            count = wav.getnframes()
            if (wav.getnchannels(), wav.getsampwidth(), wav.getframerate()) != (1, 2, 16000):
                raise ValueError("expected PCM16 mono 16 kHz")
            if not 0 < count <= 30 * 16000:
                raise ValueError("expected a nonempty command up to 30 seconds")
            pcm = wav.readframes(count)
            if len(pcm) != count * 2:
                raise ValueError("incomplete WAV")
        return Transcript(self.decode(pcm) if any(pcm) else "", True)


class SenseVoice:
    """Lazy CPU recognizer. Only local artifacts, never auto-download weights."""
    def __init__(self, directory: Path):
        self.directory = directory
        self.recognizer = None

    def __call__(self, pcm: bytes) -> str:
        model = self.directory / "model.int8.onnx"
        tokens = self.directory / "tokens.txt"
        if not model.is_file() or not tokens.is_file():
            raise FileNotFoundError("missing SenseVoice artifacts")
        import numpy as np
        import sherpa_onnx
        if self.recognizer is None:
            self.recognizer = sherpa_onnx.OfflineRecognizer.from_sense_voice(
                model=str(model), tokens=str(tokens), language="zh", num_threads=2, provider="cpu",
            )
        stream = self.recognizer.create_stream()
        stream.accept_waveform(16000, np.frombuffer(pcm, dtype="<i2").astype("float32") / 32768.0)
        self.recognizer.decode_stream(stream)
        return stream.result.text


def recognize_file(path: Path, directory: Path) -> Optional[Transcript]:
    try:
        return AudioFileASR(SenseVoice(directory)).recognize(path)
    except (OSError, EOFError, wave.Error, ImportError, ValueError, RuntimeError, TypeError):
        return None

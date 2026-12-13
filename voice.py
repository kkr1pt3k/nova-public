"""Local voice: faster-whisper for listening, Kokoro (or Piper) for speaking. Nothing leaves
the machine.

The voice only ever speaks Nova's own replies; there is no "say this text" feature, so
guests can't use Nova to generate arbitrary audio.
"""
import io
import logging
import os
import re
import threading
import wave
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Iterator

import numpy as np

import config

_log = logging.getLogger("nova")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")


def _add_gpu_libraries() -> None:
    """Windows finds CUDA's DLLs only in folders it's told about: the nvidia-* packages
    (Kokoro, CUDA 13) and the CUDA 12 set that comes with Ollama (Whisper)."""
    dirs = []
    try:
        import nvidia
        dirs = [str(f.parent) for root in nvidia.__path__ for f in Path(root).rglob("*.dll")]
    except ImportError:
        pass
    ollama = Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Ollama" / "lib" / "ollama" / "cuda_v12"
    for d in dict.fromkeys(dirs + [str(ollama)]):
        if os.path.isdir(d) and d not in os.environ["PATH"].split(os.pathsep):
            os.add_dll_directory(d)
            os.environ["PATH"] = d + os.pathsep + os.environ["PATH"]


class Chunker:
    """Cuts a reply into pieces to voice as it arrives: whole sentences, except that a long first
    sentence may break at a comma so Nova starts talking sooner, and a very long one always
    does (Kokoro needs GPU memory for the whole piece at once)."""

    def __init__(self, whole_sentences: bool = False) -> None:
        """whole_sentences: the text arrives in complete sentences, so each can be voiced at once
        instead of when the next one starts."""
        self.pending, self.first, self.whole = "", True, whole_sentences

    def add(self, text: str) -> list[str]:
        self.pending += text
        *done, self.pending = _SENTENCE_END.split(self.pending)
        if self.whole and self.pending.rstrip().endswith((".", "!", "?", '"')):
            done, self.pending = [*done, self.pending], ""
        return self._cut([s for s in done if s.strip()])

    def rest(self) -> list[str]:
        left, self.pending = self.pending, ""
        return self._cut([left] if left.strip() else [])

    def _cut(self, pieces: list[str]) -> list[str]:
        out = []
        for piece in pieces:
            if self.first:
                self.first = False
                head, piece = self._at_comma(piece, config.VOICE_FIRST_WORDS)
                out += [head] if head else []
            while len(piece.split()) > config.VOICE_MAX_WORDS:
                head, rest = self._at_comma(piece, config.VOICE_MAX_WORDS // 2)
                if not head:
                    break
                out.append(head)
                piece = rest
            out.append(piece)
        return out

    @staticmethod
    def _at_comma(text: str, after: int) -> tuple[str, str]:
        """Splits at the first comma that has `after` words before it and 3 or more after it."""
        for m in re.finditer(r"[,;:]\s+", text):
            head, tail = text[:m.end()].rstrip(), text[m.end():]
            if len(head.split()) >= after and len(tail.split()) >= 3:
                return head, tail
        return "", text


class Ears:
    def __init__(self) -> None:
        self.device = "cpu"
        if config.VOICE_DEVICE != "cpu":
            try:
                _add_gpu_libraries()
                self._load("cuda")
                self._hear(np.random.default_rng(0).normal(0, 0.01, 16000).astype(np.float32), vad=False)
                return  # a missing CUDA library only shows up on first use, so it was used once
            except Exception as e:
                _log.info("Voice: Whisper stays on the CPU (%s)", str(e)[:120])
        self._load("cpu")

    def _load(self, device: str) -> None:
        from faster_whisper import WhisperModel
        self.device = device
        self.model = WhisperModel(
            config.WHISPER_MODEL, device=device, compute_type="float16" if device == "cuda" else "int8",
            download_root=str(config.MODELS_DIR / "whisper"),
        )

    def _hear(self, audio: np.ndarray, vad: bool = True) -> str:
        segments, _ = self.model.transcribe(
            audio, language="en", beam_size=1, vad_filter=vad, initial_prompt=config.WHISPER_HINT,
        )
        return "".join(s.text for s in segments).strip()

    def transcribe(self, wav_bytes: bytes) -> str:
        audio = _wav_to_16k(wav_bytes)
        try:
            return self._hear(audio)
        except RuntimeError as e:  # the GPU filled up (another app, or the 8B): carry on without it
            if self.device == "cpu":
                raise
            _log.warning("Voice: Whisper moved to the CPU (%s)", str(e)[:120])
            self._load("cpu")
            return self._hear(audio)


def kokoro_available() -> bool:
    return (config.TTS_ENGINE == "kokoro" and config.KOKORO_MODEL.exists()
            and config.KOKORO_VOICES.exists())


class Mouth:
    def __init__(self) -> None:
        if kokoro_available():
            self.engine = "Kokoro"
            self.spare = None  # a CPU copy, loaded only if a piece ever doesn't fit on the GPU
            self._load_kokoro("cpu" if config.VOICE_DEVICE == "cpu" else "cuda")
            self.lang = "en-gb" if config.KOKORO_VOICE.startswith("b") else "en-us"
        else:
            from piper import PiperVoice
            self.engine = "Piper"
            self.voice = PiperVoice.load(str(config.PIPER_VOICE))
        self.pool = ThreadPoolExecutor(max_workers=1)  # one at a time keeps CPU free for the LLM

    def _load_kokoro(self, device: str) -> None:
        import onnxruntime as ort
        from kokoro_onnx import Kokoro
        self.device = "cpu"
        if device == "cuda" and "CUDAExecutionProvider" in ort.get_available_providers():
            try:
                _add_gpu_libraries()
                opts = ort.SessionOptions()
                opts.log_severity_level = 3  # its notes about a few small steps staying on the CPU
                session = ort.InferenceSession(str(config.KOKORO_MODEL), opts, providers=[
                    ("CUDAExecutionProvider", {"cudnn_conv_algo_search": "HEURISTIC",
                                               "arena_extend_strategy": "kSameAsRequested",
                                               "gpu_mem_limit": config.KOKORO_GPU_MB * 1024 * 1024}),
                    "CPUExecutionProvider"])
                if "CUDAExecutionProvider" in session.get_providers():  # else it quietly fell back
                    self.device = "cuda"
                    self.kokoro = Kokoro.from_session(session, str(config.KOKORO_VOICES))
                    return
            except Exception as e:
                _log.info("Voice: Kokoro stays on the CPU (%s)", str(e)[:120])
        self.kokoro = Kokoro(str(config.KOKORO_MODEL), str(config.KOKORO_VOICES))

    def _kokoro(self, text: str):
        args = dict(voice=config.KOKORO_VOICE, speed=config.VOICE_SPEED, lang=self.lang)
        try:
            return self.kokoro.create(text, **args)
        except Exception as e:  # too long for the GPU memory that's free: this piece on the CPU
            if self.device == "cpu":
                raise
            from kokoro_onnx import Kokoro
            _log.warning("Voice: Kokoro used the CPU for a piece of %d words (%s)", len(text.split()), type(e).__name__)
            self.spare = self.spare or Kokoro(str(config.KOKORO_MODEL), str(config.KOKORO_VOICES))
            return self.spare.create(text, **args)

    def say(self, text: str) -> bytes:
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            if self.engine == "Piper":
                self.voice.synthesize_wav(text, w)
            else:
                samples, rate = self._kokoro(text)
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(rate)
                w.writeframes((np.clip(samples, -1, 1) * 32767).astype(np.int16).tobytes())
        return buf.getvalue()

    def speak_while_streaming(self, tokens: Iterator[str], clips: list[Future]) -> Iterator[str]:
        """Pass tokens through unchanged, synthesizing each finished sentence in the
        background so the audio is ready almost as soon as the text is."""
        pending = ""
        for token in tokens:
            yield token
            pending += token
            *done, pending = _SENTENCE_END.split(pending)
            for sentence in done:
                if sentence.strip():
                    clips.append(self.pool.submit(self.say, sentence))
        if pending.strip():
            clips.append(self.pool.submit(self.say, pending))


_ears: Ears | None = None
_mouth: Mouth | None = None
_load_lock = {"ears": threading.Lock(), "mouth": threading.Lock()}


def shared_ears() -> Ears:
    """One copy for the whole server. A voice turn that arrives during the warm-up waits for
    that load instead of starting a second one."""
    global _ears
    with _load_lock["ears"]:
        _ears = _ears or Ears()
        return _ears


def shared_mouth() -> Mouth:
    global _mouth
    with _load_lock["mouth"]:
        _mouth = _mouth or Mouth()
        return _mouth


def join_wavs(clips: list[bytes]) -> bytes:
    """Concatenate WAV clips with the same format into one playable WAV."""
    out, params, frames = io.BytesIO(), None, []
    for clip in clips:
        with wave.open(io.BytesIO(clip)) as w:
            params = params or w.getparams()
            frames.append(w.readframes(w.getnframes()))
    with wave.open(out, "wb") as w:
        w.setparams(params)
        for f in frames:
            w.writeframes(f)
    return out.getvalue()


def _wav_to_16k(wav_bytes: bytes) -> np.ndarray:
    # Decode ourselves: faster-whisper 1.2.1's own decoder breaks with PyAV 19.
    with wave.open(io.BytesIO(wav_bytes)) as w:
        rate, channels, n = w.getframerate(), w.getnchannels(), w.getnframes()
        if w.getsampwidth() != 2:
            raise ValueError("Expected 16-bit WAV audio.")
        audio = np.frombuffer(w.readframes(n), dtype=np.int16).astype(np.float32) / 32768
    if channels > 1:
        audio = audio.reshape(-1, channels).mean(axis=1)
    if rate != 16000:
        audio = np.interp(np.arange(0, len(audio), rate / 16000), np.arange(len(audio)), audio)
    return audio.astype(np.float32)


# ---- Hey Nova mode and talking over Nova ------------------------------------------------
# While the mic dozes, everything it hears is transcribed here (locally) and dropped unless it
# starts with Nova's name. Whisper often hears "Nova" as "Noah" or "Nava", so those count.
_WAKE = re.compile(r"^\W*(?:(?:hey|hi|hello|ok(?:ay)?|yo|so)\W+)?(?:k?nova|noba|nava|novah|nover|noah|nolva)\b"
                   r"\W*(.*)$", re.IGNORECASE | re.DOTALL)
WAKE_ACKS = ["I'm here. What's up?", "Yes? I'm listening.", "Mm hmm, go ahead."]


def wake_split(text: str) -> str | None:
    """ "Hey Nova, what's for dinner?" -> "What's for dinner?"; "Hey Nova." -> ""; no name -> None."""
    m = _WAKE.match(text or "")
    if not m:
        return None
    rest = m.group(1).strip()
    return rest[:1].upper() + rest[1:] if rest else ""


def _words(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z']{3,}", text.lower())}


def is_echo(heard: str, reply: str) -> bool:
    """A cut-in that's mostly Nova's own last reply: the speakers, not the owner."""
    h = _words(heard)
    return len(h) >= 2 and len(h & _words(reply)) / len(h) >= 0.6

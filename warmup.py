"""Loads what a voice turn needs when Nova starts, so the first one isn't the slow one.

Runs once per server in background threads: a one-word request to the 3B and the embedding model
(same options as real ones, or Ollama would load them again), and one short phrase spoken by
Kokoro and heard by Whisper, because their first use is slow even after loading.
"""
import logging
import threading
import time

import config
from llm import _chat_local, embed
from nova import load_persona, static_prompt

_log = logging.getLogger("nova")


def prime(stop: threading.Event | None = None) -> None:
    """Has Ollama read the fixed part of the spoken prompt, so the next voice turn doesn't."""
    for _ in _chat_local(static_prompt(load_persona()), [{"role": "user", "content": "Hi"}],
                         config.CHAT_MODEL, stop=stop, max_tokens=1):
        pass


def _models() -> None:
    import pandas  # noqa: F401  Streamlit loads it late, 0.6 s into the first spoken reply
    embed(["hello"], kind="query")
    prime()


def _voice() -> None:
    from voice import shared_ears, shared_mouth
    ears, mouth = shared_ears(), shared_mouth()
    for text in ("Hello there.", "Hello there, how are you doing today, and what are you working on this week?"):
        ears.transcribe(mouth.say(text))
    _log.info("Warm-up: Whisper on %s, %s on %s", ears.device, mouth.engine, getattr(mouth, "device", "cpu"))


def _run(name: str, job) -> None:
    t = time.perf_counter()
    try:
        job()
        _log.info("Warm-up: %s ready (%.1fs)", name, time.perf_counter() - t)
    except Exception as e:  # Ollama not running, no voice files: the first turn will say so
        _log.warning("Warm-up: %s skipped: %s", name, e)


def start() -> None:
    for name, job in (("language models", _models), ("voice", _voice)):
        threading.Thread(target=_run, args=(name, job), daemon=True).start()

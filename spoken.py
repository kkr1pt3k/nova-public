"""A spoken reply, made in the background so Nova starts talking before it has finished thinking.

The page used to wait for the whole reply before it sent the browser any sound. Now a thread
reads the (already filtered) reply, voices each piece as it's complete, and the page hands over
the first one at once; the voice control fetches the rest while it plays.

The thread never touches Streamlit. It fills in the chat message (a plain dict), and calls
on_done(reply, failed) once, when the reply is complete or was cut off.
"""
import logging
import queue
import threading
import time
from typing import Callable, Iterator

import timings
from voice import Chunker

_log = logging.getLogger("nova")
WAIT_S = 180  # the longest the page waits for the next piece


class SpokenReply:
    def __init__(self, stream: Iterator[str], mouth, message: dict, timing: dict, stats: dict,
                 stop: threading.Event, started: float, on_done: Callable[[str, bool], None],
                 whole_sentences: bool = False) -> None:
        self.stream, self.mouth, self.message, self.stats = stream, mouth, message, stats
        self.timing, self.stop, self.started, self.on_done = timing, stop, started, on_done
        self.chunker = Chunker(whole_sentences)
        self.clips: queue.Queue = queue.Queue()  # Futures of WAV bytes, then None
        self.finished = threading.Event()
        self._lock = threading.Lock()
        self._ended = self._saved = False  # ended: every piece has been handed over
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        failed, t0, chunker = False, time.perf_counter(), self.chunker
        try:
            for text in self.stream:
                if self.stop.is_set():
                    break
                self.stats.setdefault("first_text_s", time.perf_counter() - t0)
                self.message["content"] += text
                for piece in chunker.add(text):
                    self.clips.put(self.mouth.pool.submit(self.mouth.say, piece))
            if not self.stop.is_set():
                for piece in chunker.rest():
                    self.clips.put(self.mouth.pool.submit(self.mouth.say, piece))
        except Exception as e:  # shown in the chat instead of crashing, as for typed replies
            failed = True
            _log.warning("Spoken reply failed: %s", e)
            self.message["content"] = (self.message["content"] + f" Sorry, something went wrong: {e}").strip()
        self.message["content"] = self.message["content"].strip()
        self.clips.put(None)
        self.finished.set()
        try:
            self.on_done(self.message["content"], failed)
        except Exception as e:
            _log.warning("After a spoken reply: %s", e)
        self._save_timing()

    def next_clip(self) -> bytes | None:
        """The next piece of audio, waiting for it if needed; None when there is no more."""
        while not self._ended:
            try:
                future = self.clips.get(timeout=WAIT_S)
            except queue.Empty:
                future = None
            if future is None:
                self._ended = True
                break
            try:
                clip = future.result()
            except Exception as e:  # one piece couldn't be voiced (or was cancelled): go on
                _log.warning("Couldn't voice a piece: %s", e)
                continue
            self.timing.setdefault("first_clip_s", time.perf_counter() - self.started)
            return clip
        return None

    @property
    def more(self) -> bool:
        """Whether to ask again. True while the reply is still being written, even if nothing
        turns out to follow: the last request then gets an empty answer and the mic opens."""
        if self._ended:
            return False
        with self.clips.mutex:
            return not (self.clips.queue and self.clips.queue[0] is None)

    def cancel(self) -> None:
        """He cut in or moved on: stop writing and drop what hasn't been said."""
        self.stop.set()
        self._ended = True
        with self.clips.mutex:
            left = [f for f in self.clips.queue if f is not None]
        for f in left:
            f.cancel()
        self.finished.wait(timeout=3)
        self._save_timing(force=True)

    def played(self, seconds: float) -> None:
        self.timing["play_s"] = seconds
        self._save_timing()

    def _save_timing(self, force: bool = False) -> None:
        # The browser's report and the end of the reply come in either order; write once.
        with self._lock:
            if self._saved or not (force or (self.finished.is_set() and "play_s" in self.timing)):
                return
            self._saved = True
        for k in ("first_token_s", "first_text_s", "gen_s"):
            self.timing[k] = self.stats.get(k)
        if self.stats.get("prompt_eval_count"):
            self.timing.update(prompt_tokens=self.stats["prompt_eval_count"], prompt_est=False)
        timings.save(self.timing)

"""Voice turn timings: one line per spoken turn in chat_logs/timings.jsonl and the console.

Numbers only, never what was said, so it's written even when chat saving is off.

  whisper_s       transcribing your speech
  embed_s         embedding the question and picking reasoning examples
  recall_s        finding memories (owner only)
  prompt_tokens   size of the prompt (Ollama's count, or an estimate when prompt_est is true)
  first_token_s   request sent -> first token from Ollama (model load + reading the prompt)
  gen_s           request sent -> last token
  first_text_s    request sent -> first text out of the reply filters
  first_clip_s    your speech arrives -> Kokoro has the first audio ready
  play_s          you stopped (the pause was detected) -> the browser starts playing Nova's voice
"""
import json
import logging
from datetime import datetime

import config

FIELDS = ["whisper_s", "embed_s", "recall_s", "prompt_tokens", "first_token_s", "gen_s",
          "first_text_s", "first_clip_s", "play_s"]
_log = logging.getLogger("nova")


def save(row: dict) -> None:
    out = {"at": datetime.now().isoformat(timespec="seconds"), **row}
    out = {k: round(v, 3) if isinstance(v, float) else v for k, v in out.items()}
    _log.info("Voice timing: %s", ", ".join(f"{k} {out[k]}" for k in FIELDS if out.get(k) is not None))
    try:
        config.CHAT_LOG_DIR.mkdir(parents=True, exist_ok=True)
        with open(config.CHAT_LOG_DIR / "timings.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(out) + "\n")
    except OSError as e:  # timing must never break the chat
        _log.warning("Voice timing not saved: %s", e)

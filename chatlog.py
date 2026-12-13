"""Local chat log for reviewing and improving Nova while it's being built.

Every turn (question, reply, which examples were used) and every correction the owner makes
is appended to chat_logs/YYYY-MM-DD.jsonl on this laptop. Nothing is uploaded, and Nova
itself never reads these files (only data/reasoning/ is ingested). Turn it off with
`set NOVA_SAVE_CHATS=off` before run.bat. Owner-only tools are never logged here.
"""
import json
import time
from datetime import datetime

import config


def _append(record: dict) -> None:
    config.CHAT_LOG_DIR.mkdir(exist_ok=True)
    path = config.CHAT_LOG_DIR / f"{datetime.now():%Y-%m-%d}.jsonl"
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


def save_turn(session: str, turn: int, question: str, reply: str, history: list[dict], **info) -> None:
    """One question and reply, with the conversation before it (so a correction can be
    turned into a training example later) and how the reply was made."""
    if not config.SAVE_CHATS:
        return
    _append({"type": "turn", "time": datetime.now().isoformat(timespec="seconds"),
             "session": session, "turn": turn, "question": question, "reply": reply,
             "history": [{"role": m["role"], "content": m["content"]} for m in history], **info})


def save_feedback(session: str, turn: int, rating: str | None = None, my_version: str | None = None) -> None:
    """the owner's verdict on a reply: thumbs up/down, and optionally what he'd really say."""
    if not config.SAVE_CHATS:
        return
    _append({"type": "feedback", "time": datetime.now().isoformat(timespec="seconds"),
             "session": session, "turn": turn, "rating": rating, "my_version": my_version})


def load_all() -> tuple[dict, dict]:
    """All turns keyed by (session, turn), and the latest feedback for each."""
    turns, feedback = {}, {}
    for path in sorted(config.CHAT_LOG_DIR.glob("????-??-??.jsonl")):  # not timings.jsonl
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            key = (r["session"], r["turn"])
            if r["type"] == "turn":
                turns[key] = r
            else:  # later feedback overrides earlier; empty fields keep the earlier value
                old = feedback.get(key, {})
                feedback[key] = {"rating": r.get("rating") or old.get("rating"),
                                 "my_version": r.get("my_version") or old.get("my_version")}
    return turns, feedback


def new_session_id() -> str:
    return f"{int(time.time())}"

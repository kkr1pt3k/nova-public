"""Nova's memory of the owner: what he tells it about his life, kept between conversations.

Owner only. Memories live inside the encrypted owner vault (owner.py), so they exist only
while the owner is signed in with his PIN, and never in guest chats or hosted mode.

  remember   after each of the owner's messages, the model picks out what's worth keeping
             (plans, people, events, feelings, preferences), one short sentence each, with
             relative dates made exact ("exam tomorrow" -> "exam on December 4, 2026").
             Runs in a background thread while Nova is idle, so no reply ever waits for it.
  recall     before each reply, the memories closest to what he's saying, plus the newest.
  forget     one by one in the sidebar, everything at once, or "forget that" in chat
             (the last message's memories).

Nothing here leaves the laptop: the model and the embeddings are local (Ollama).
"""
import json
import logging
import re
import threading
import time
import uuid
from datetime import date, datetime

import numpy as np
import requests

import config
import owner
from llm import _gpu_option, _think_option, embed

_log = logging.getLogger("nova")

# Held while the vault is changed or saved, by this module and by the app's save_vault(),
# so a background save and an offer-log save never overwrite each other.
LOCK = threading.RLock()

_EXTRACT = f"""You pick out what's worth remembering about {config.OWNER} from his latest message to his AI friend Nova.
Today is {{today}}.

Remember things about {config.OWNER}'s own life: plans, upcoming events, people in his life, how he's
feeling, what he's working on, his likes and dislikes, things that happened to him.
Write each as one short sentence about him in the third person, starting with "{config.OWNER}".
Turn relative dates into exact ones ("tomorrow" -> "on {{tomorrow}}").
Only what he clearly said himself, nothing more. Never guess or add details. Not Nova's words,
not general opinions about the world, not questions, not small talk. Most messages have
nothing worth remembering: then return an empty list.

Reply with JSON only: {{{{"facts": ["...", "..."]}}}}

Earlier in the chat (context only, don't extract from it):
{{context}}

His latest message:
{{message}}"""

# Messages that can't hold anything about his life: skip the model call.
_TRIVIAL = re.compile(r"^\W*(hi|hey|hello|yo|thanks?( you)?|ok(ay)?|cool|nice|lol|haha+|yes|no|yeah|nah|"
                      r"good (morning|night|afternoon|evening)|bye)\W*$", re.IGNORECASE)
# Also chat pleasantries the model turns into "facts" ("wish me luck" became "the owner wishes
# someone luck").
_META = re.compile(r"\b(message|nova|chat(ting)?|conversation|ai friend|asked|mentioned|no other|nothing|"
                   r"luck|thanks?|thanked|thanking|greets?|greeted|says? (hi|hello|bye))\b",
                   re.IGNORECASE)
# A message has to say something about himself to be worth a model call.
_ABOUT_ME = re.compile(r"\b(i|i'm|im|i've|ive|i'll|i'd|my|me|mine|myself|we|our|us)\b", re.IGNORECASE)
# "What do you remember about me?" and "Forget that", answered in code for the owner.
# Keep in step with nova._ASK_MEMORY, which answers the same question for guests.
ASK = re.compile(r"what do you (remember|know) about me|what have i told you|what('s| is) in your memory|"
                 r"do you remember (me|what i)", re.IGNORECASE)
FORGET_LAST = re.compile(r"^\W*(please )?forget (that|it|what i (just )?said|this)\b", re.IGNORECASE)


def facts(data: dict) -> list[dict]:
    return data.setdefault("memories", [])


def enabled(data: dict) -> bool:
    return data.get("settings", {}).get("memory_on", True)


def set_enabled(data: dict, on: bool) -> None:
    data.setdefault("settings", {})["memory_on"] = on


def _vec(text: str, kind: str) -> np.ndarray:
    v = np.asarray(embed([text], kind=kind)[0], dtype=np.float32)
    return v / (np.linalg.norm(v) + 1e-9)


def worth_a_look(message: str) -> bool:
    """Whether a message could hold a fact about him at all. Decided in code, no model call."""
    if len(message.split()) < 3 or _TRIVIAL.match(message):
        return False
    return bool(_ABOUT_ME.search(message))  # "What do you think about electric cars?" says nothing about him


class Interrupted(Exception):
    """Nova is needed for a reply; this message is looked at again later."""


def extract(message: str, history: list[dict], model: str, stop: threading.Event | None = None) -> list[str]:
    """The facts worth keeping from one message (may be empty). `stop` ends it early (Interrupted)."""
    if not worth_a_look(message):
        return []
    today = date.today()
    tomorrow = date.fromordinal(today.toordinal() + 1)
    context = "\n".join(f"{m['role']}: {m['content'][:300]}" for m in history[-4:]) or "(none)"
    prompt = _EXTRACT.format(today=today.strftime("%A, %B %d, %Y"),
                             tomorrow=tomorrow.strftime("%B %d, %Y"), context=context, message=message)
    r = requests.post(f"{config.OLLAMA_URL}/api/chat", json={
        "model": model, "stream": True, "format": "json", "keep_alive": config.KEEP_ALIVE, **_think_option(model),
        "messages": [{"role": "user", "content": prompt}],
        # Same num_ctx and GPU layers as chat: Ollama reloads a model when these change, which
        # cost the next reply 13.5 s in testing.
        "options": {"temperature": 0, "num_ctx": config.NUM_CTX, "num_predict": 300, **_gpu_option(model)},
    }, stream=True, timeout=120)
    r.raise_for_status()
    written = ""
    with r:  # closing it early tells Ollama to stop
        for line in r.iter_lines():
            if stop is not None and stop.is_set():
                raise Interrupted
            if line:
                part = json.loads(line)
                if "error" in part:
                    raise RuntimeError(part["error"])
                written += part.get("message", {}).get("content", "")
    try:
        found = json.loads(written).get("facts", [])
    except (ValueError, AttributeError):
        return []
    out = []
    said = _stems(message + " " + today.strftime("%B") + " " + tomorrow.strftime("%B"))
    for f in found if isinstance(found, list) else []:
        f = str(f).strip()
        # Short statements about him, built from his own words: both models invent whole
        # facts ("I hate spicy food" came back with a meeting and a birthday).
        if not (4 <= len(f.split()) <= 40 and f"{config.OWNER.lower()}" in f.lower() and "?" not in f):
            continue
        if _META.search(f):  # notes about the chat itself, not his life
            continue
        words = _stems(f)
        if not words or len(words & said) / len(words) < config.MEMORY_GROUNDED:
            continue
        # The same fact twice in one message ("is learning guitar", "started learning guitar").
        if any(words <= _stems(o) or _stems(o) <= words for o in out):
            if all(len(words) <= len(_stems(o)) for o in out if words <= _stems(o) or _stems(o) <= words):
                continue
            out = [o for o in out if not _stems(o) <= words]
        out.append(f)
    return out[:config.MEMORY_MAX_PER_MESSAGE]


_STOP = set(f"""{config.OWNER.lower()} a an the is are was were be been being has have had do does did his him he her she
they them their it its this that these those of to in on at for from with by about as and or but not no
so very really just also currently feeling feels felt has been will would can could his own one some
any into over than then there here what when where which who how all more most such only other""".split())


def _stems(text: str) -> set[str]:
    """Content words as 4-letter stems, minus numbers, so dates and wording don't matter."""
    return {w[:4] for w in re.findall(r"[a-z']+", text.lower().replace("'s", "")) if w not in _STOP and len(w) > 2}


def add(data: dict, new: list[str], turn: str = "") -> list[str]:
    """Adds facts, replacing a near-duplicate older one. Returns the ids added or updated."""
    store, ids = facts(data), []
    vecs = np.array([m["vec"] for m in store], dtype=np.float32) if store else None
    for text in new:
        v = _vec(text, "document")
        m = {"id": uuid.uuid4().hex[:12], "text": text, "added": date.today().isoformat(),
             "turn": turn, "vec": [round(float(x), 5) for x in v]}
        if vecs is not None and len(vecs):
            sims = vecs @ v
            best = int(np.argmax(sims))
            if sims[best] >= config.MEMORY_SAME:   # the same fact again, maybe updated
                m["id"] = store[best]["id"]
                store[best] = m
                ids.append(m["id"])
                continue
        store.append(m)
        vecs = np.vstack([vecs, v]) if vecs is not None else v[None, :]
        ids.append(m["id"])
    # Oldest go first when the store is full.
    if len(store) > config.MEMORY_MAX:
        del store[:len(store) - config.MEMORY_MAX]
    return ids


# ---- Remembering, only while Nova is idle ------------------------------------------------
# Picking out facts uses the same model as the replies, on the same GPU. Run right after a
# spoken reply it slowed down Nova's voice, and it pushed Nova's prompt out of Ollama's cache,
# so the next reply had to read all of it again. So messages wait in a queue, in memory only:
#   busy()       a message has arrived: stop what's running (it's looked at again later)
#   idle(after)  the reply is done: carry on after this many quiet seconds
_queue: list[dict] = []
_wake = threading.Condition()
_busy_until = 0.0
_running: dict | None = None
_worker: threading.Thread | None = None


def busy() -> None:
    global _busy_until
    with _wake:
        _busy_until = time.monotonic() + 180  # in case idle() never comes (the page was closed)
        if _running:
            _running["stop"].set()


def idle(after: float = 0.0) -> None:
    global _busy_until
    with _wake:
        _busy_until = time.monotonic() + after
        _wake.notify_all()


def drop(done: dict) -> bool:
    """ "Forget that" for a message still waiting (or being looked at): it's never remembered."""
    with _wake:
        for job in _queue + ([_running] if _running else []):
            if job["done"] is done:
                job["dropped"] = True
                job["stop"].set()
                _queue[:] = [j for j in _queue if j is not job]
                done["texts"] = []
                return True
    return False


def remember_in_background(key: bytes, salt: bytes, data: dict, message: str,
                           history: list[dict], model: str, turn: str, done: dict) -> None:
    """Queue a message to extract and save when Nova is idle. `done` gets "ids", "texts" or "error"."""
    global _worker
    if not worth_a_look(message):
        done["texts"] = []
        return
    with _wake:
        _queue.append({"key": key, "salt": salt, "data": data, "message": message, "history": history,
                       "model": model, "turn": turn, "done": done, "stop": threading.Event()})
        if _worker is None or not _worker.is_alive():
            _worker = threading.Thread(target=_work, daemon=True)
            _worker.start()
        _wake.notify_all()


def _work() -> None:
    global _running
    while True:
        with _wake:
            while not _queue or time.monotonic() < _busy_until:
                _wake.wait(max(0.05, _busy_until - time.monotonic()) if _queue else None)
            job = _running = _queue.pop(0)
            job["stop"].clear()
        try:
            _remember(job)
            if not _queue and job["model"] == config.CHAT_MODEL and not job["stop"].is_set():
                import warmup  # looking for facts replaced Nova's prompt in Ollama's cache: put it back
                warmup.prime(job["stop"])
        except Interrupted:
            with _wake:
                if not job.get("dropped"):
                    _queue.insert(0, job)
        except Exception as e:  # memory must never break the chat
            job["done"]["error"] = str(e)
            _log.warning("Memory: failed: %s", e)
        finally:
            with _wake:
                _running = None


def _remember(job: dict) -> None:
    t, done = time.perf_counter(), job["done"]
    new = extract(job["message"], job["history"], job["model"], job["stop"])
    if not new:
        done["texts"] = []
        _log.info("Memory: nothing to remember (%.1fs)", time.perf_counter() - t)
        return
    with LOCK:
        with _wake:
            if job.get("dropped"):  # "Forget that" came while it was being looked at
                return
        done["ids"] = add(job["data"], new, job["turn"])
        owner.save(job["key"], job["salt"], job["data"])
    done["texts"] = new
    # Counts only: the facts themselves stay in the encrypted vault, not the console.
    _log.info("Memory: saved %d new (%.1fs)", len(new), time.perf_counter() - t)


def recall(data: dict, question: str, limit: int | None = None) -> list[dict]:
    """The memories to show Nova for this message: the closest ones plus the newest. With a
    `limit` (spoken turns), that many at most: the related ones, then the newest."""
    store = facts(data)
    if not store:
        return []
    if limit is not None:
        if len(store) <= limit:
            return list(reversed(store))
        picked = []
        if question.strip():
            sims = np.array([m["vec"] for m in store], dtype=np.float32) @ _vec(question, "query")
            picked = [store[i] for i in np.argsort(-sims)[:limit] if sims[i] >= config.MEMORY_MIN_MATCH]
        return (picked + [m for m in reversed(store) if m not in picked])[:limit]
    if len(store) <= config.MEMORY_SHOW_ALL:  # few enough to show them all
        return list(reversed(store))
    picked = []
    if question.strip():
        q = _vec(question, "query")
        sims = np.array([m["vec"] for m in store], dtype=np.float32) @ q
        for i in np.argsort(-sims)[:config.MEMORY_TOP_K]:
            if sims[i] >= config.MEMORY_MIN_MATCH:
                picked.append(store[i])
    for m in reversed(store[-config.MEMORY_RECENT:]):
        if m not in picked:
            picked.append(m)
    return picked


def _when(text: str) -> str:
    """Adds "(that's tomorrow)" after an exact date, so the model needn't work out the day
    (the 8B called a December 4 exam "Saturday" on December 3)."""
    def label(m: re.Match) -> str:
        try:
            d = datetime.strptime(re.sub(r"\s+", " ", m.group(0)).replace(",", ""), "%B %d %Y").date()
        except ValueError:
            return m.group(0)
        days = (d - date.today()).days
        rel = ("today" if days == 0 else "tomorrow" if days == 1 else "yesterday" if days == -1
               else f"in {days} days" if days > 1 else f"{-days} days ago")
        return f"{m.group(0)} (a {d.strftime('%A')}, {rel})"
    return re.sub(r"\b(January|February|March|April|May|June|July|August|September|October|November|"
                  r"December) \d{1,2},? \d{4}\b", label, text)


def friendly(text: str) -> str:
    """ "on December 04, 2026" -> "on Friday, December 4 (tomorrow)", for reading back to him."""
    def say(m: re.Match) -> str:
        try:
            d = datetime.strptime(re.sub(r"\s+", " ", m.group(0)).replace(",", ""), "%B %d %Y").date()
        except ValueError:
            return m.group(0)
        days = (d - date.today()).days
        rel = {0: " (today)", 1: " (tomorrow)", -1: " (yesterday)"}.get(days, "")
        year = "" if d.year == date.today().year else f", {d.year}"
        return f"{d.strftime('%A, %B')} {d.day}{year}{rel}"
    return re.sub(r"\b(January|February|March|April|May|June|July|August|September|October|November|"
                  r"December) \d{1,2},? \d{4}\b", say, text)


def as_prompt(recalled: list[dict]) -> str:
    """The prompt section. Each memory carries the day it was learned, for "how did it go?"."""
    if not recalled:
        return ""
    lines = "\n".join(f"- {_when(m['text'])} (learned {m['added']})" for m in recalled)
    today = date.today().strftime("%A, %B %d, %Y")
    return (f"WHAT I KNOW ABOUT {config.OWNER.upper()} (he told me these before; today is {today}):\n{lines}\n"
            f"A good friend remembers. If one of these connects to what he just said, use it: "
            f"\"wish me luck\" with an exam coming means ask about the exam; a food question means "
            f"remember what he doesn't eat. Talk to him as \"you\", mention at most one or two, "
            f"never recite the list, and never add details that aren't here. If none of them "
            f"connects, just answer normally.\nNow answer his latest message, in my own words.")


def forget(data: dict, ids: list[str]) -> int:
    store = facts(data)
    before = len(store)
    store[:] = [m for m in store if m["id"] not in set(ids)]
    return before - len(store)


def forget_all(data: dict) -> None:
    facts(data).clear()


_IRREGULAR = {"is": "You're", "was": "You were", "has": "You have", "does": "You do",
              "isn't": "You aren't", "wasn't": "You weren't", "doesn't": "You don't", "hasn't": "You haven't"}


def to_you(text: str) -> str:
    """ "the owner has an exam" -> "You have an exam", for reading memories back to him."""
    m = re.match(rf"{config.OWNER_RX}('s)?\s+(\S+)(.*)", text, re.DOTALL)
    if not m:
        return text
    poss, verb, rest = m.groups()
    rest = re.sub(r"\bhimself\b", "yourself", re.sub(r"\bhis\b", "your", re.sub(r"\bhim\b", "you", rest)))
    rest = re.sub(r"\bhe\b", "you", re.sub(r"\bhe is\b", "you're", rest))
    if poss:
        return f"Your {verb}{rest}"
    if verb.lower() in _IRREGULAR:
        return f"{_IRREGULAR[verb.lower()]}{rest}"
    if re.search(r"ies$", verb):
        verb = verb[:-3] + "y"
    elif re.search(r"(ch|sh|ss|x|o)es$", verb):
        verb = verb[:-2]
    elif verb.endswith("s") and not verb.endswith("ss"):
        verb = verb[:-1]
    return f"You {verb}{rest}"


def summary(data: dict, limit: int = 12) -> str:
    """Nova's answer to "What do you remember about me?"."""
    store = facts(data)
    if not store:
        return ("Nothing yet! Tell me what's going on in your life and I'll keep track. "
                "You can see and delete everything I remember in the sidebar.")
    items = "\n".join(f"- {friendly(to_you(m['text']))}" for m in reversed(store[-limit:]))
    more = f"\n\n...and {len(store) - limit} more in the sidebar." if len(store) > limit else ""
    return f"Here's what I've got, newest first:\n\n{items}{more}\n\nAnything wrong? You can delete it in the sidebar."


# ---- Check-ins ------------------------------------------------------------------------
# When the owner opens a chat, Nova starts it, like a friend who remembers: "How did the exam
# go?" It follows up only on things he told it were coming (or how he was feeling), and only
# once each (plus a "how did it go?" after a "ready for it?"); what it has asked is kept in
# the vault under "checkins".

_DATE = re.compile(r"\b(January|February|March|April|May|June|July|August|September|October|November|"
                   r"December) \d{1,2},? \d{4}\b")
# Undated things worth asking about a day or two later. Likes, dislikes and facts aren't.
_ONGOING = re.compile(r"\b(feel|felt|stress|tired|exhaust|sick|ill|unwell|flu|cold|fever|headache|hurt|"
                      r"injur|pain|worried|worry|anxious|nervous|sad|down|overwhelm|burn(ed|t)? out|"
                      r"excited|started|starting|learning|working on|preparing|studying|moving|"
                      r"interview|exam|test|appointment|deadline|trip|travel)", re.IGNORECASE)


def _dates(text: str) -> list[date]:
    out = []
    for m in _DATE.finditer(text):
        try:
            out.append(datetime.strptime(re.sub(r"\s+", " ", m.group(0)).replace(",", ""), "%B %d %Y").date())
        except ValueError:
            pass
    return out


def checkin_topic(data: dict, today: date | None = None) -> tuple[dict, str] | None:
    """The one memory to follow up on when a chat opens, and how ("past", "today", "tomorrow",
    "ongoing"), or None. Best first: an event in the last week, then one today, then tomorrow,
    then how he was feeling or what he'd started in the last few days."""
    today = today or date.today()
    asked = data.get("checkins", {})
    best = None  # (rank, days away, memory, kind)
    for m in facts(data):
        try:
            learned = date.fromisoformat(m["added"])
        except (KeyError, ValueError):
            continue
        if learned >= today:  # he only just said it; asking now would be odd
            continue
        dates = _dates(m["text"])
        if dates:
            # Only things he told Nova about before they happened: if he mentioned the exam
            # afterwards, he's already said how it went.
            d = min(dates, key=lambda x: abs((x - today).days))
            days = (d - today).days
            if learned > d:
                continue
            if -config.CHECKIN_LOOKBACK_DAYS <= days <= -1:
                pick = (0, -days, m, "past")
            elif days == 0:
                pick = (1, 0, m, "today")
            elif days == 1:
                pick = (2, 1, m, "tomorrow")
            else:
                continue
        elif _ONGOING.search(m["text"]) and (today - learned).days <= config.CHECKIN_FEELING_DAYS:
            pick = (3, (today - learned).days, m, "ongoing")
        else:
            continue
        # Asked once per memory, except that "ready for tomorrow?" can still be followed by
        # "how did it go?" once it's past.
        before = asked.get(m["id"])
        if before and not (pick[3] == "past" and before in ("today", "tomorrow")):
            continue
        if best is None or pick[:2] < best[:2]:
            best = pick
    return (best[2], best[3]) if best else None


def mark_checked_in(data: dict, memory_id: str, kind: str) -> None:
    """Remembers that Nova asked about this one, and how, and drops deleted memories."""
    live = {m["id"] for m in facts(data)}
    asked = {k: v for k, v in data.get("checkins", {}).items() if k in live}
    asked[memory_id] = kind
    data["checkins"] = asked


# The opener has its own short prompt. With the full persona the 3B copied its stock greeting
# line ("How's your day going?") and ignored the follow-up 10 times out of 10.
_OPENER_SYSTEM = (f"I'm Nova, {config.OWNER}'s AI friend: warm, witty, casual, Ghanaian-American (now and then "
                  "I say \"Ei\" or \"Chale\"). I write short chat messages, like a text from a friend.")
_HOW = {"past": "It has already happened. Ask how it went.",
        "today": "It's happening today. Ask if he's ready, or wish him well and ask how he feels.",
        "tomorrow": "It's tomorrow. Ask if he's ready or how he feels about it.",
        "ongoing": ""}  # set in checkin_prompt


_FEELING = re.compile(r"\b(feel|felt|stress|tired|exhaust|sick|ill|unwell|flu|cold|fever|headache|hurt|"
                      r"injur|pain|worried|worry|anxious|nervous|sad|down|overwhelm|burn)", re.IGNORECASE)


def _rel_day(d: date, today: date) -> str:
    days = (d - today).days
    if -1 <= days <= 1:
        return {0: "today", 1: "tomorrow", -1: "yesterday"}[days]
    return d.strftime("%A") if -6 <= days <= 6 else f"{d.strftime('%B')} {d.day}"


def checkin_prompt(m: dict, kind: str, now: datetime | None = None) -> str:
    """The request for Nova's opening line (the user turn; _OPENER_SYSTEM is the system)."""
    import random
    now = now or datetime.now()
    today = now.date()
    part = "morning" if now.hour < 12 else "afternoon" if now.hour < 17 else "evening"
    told = to_you(m["text"]).rstrip(".")
    # "on December 03, 2026" -> "yesterday" / "on Wednesday": the 3B fumbles exact dates.
    told = _DATE.sub(lambda x: _rel_day(_dates(x.group(0))[0], today) if _dates(x.group(0)) else x.group(0), told)
    told = re.sub(r"\bon (today|tomorrow|yesterday)\b", r"\1", told)
    how = _HOW[kind]
    if kind == "ongoing":
        day = _rel_day(date.fromisoformat(m["added"]), today)
        day = day if day in ("yesterday", "today") else f"on {day}"
        how = (f"He told me that {day}. Ask whether he's feeling better now." if _FEELING.search(m["text"])
               else f"He told me that {day}. Ask how it's going now, and say what \"it\" is.")
    hello = random.choice(["Ei", "Hey", f"Good {part}", "Hey you"])
    return (f"Write my first message to {config.OWNER} as he opens the chat this {part}. "
            f"Something he told me earlier: \"{told}.\" {how} "
            f"One or two short sentences: start with \"{hello}\", then that one question. Say \"you\" "
            f"to him; don't use his name or a nickname. Don't add any details that aren't in his words, "
            f"and don't say I remembered. Reply with the message only.")


def _good_opener(line: str, m: dict) -> bool:
    """On topic (shares a word with the memory), one question, short, and nothing invented."""
    from llm import _MADE_UP
    return (line.endswith("?") and line.count("?") == 1 and len(line.split()) <= 35
            and not _MADE_UP.search(line)
            and not re.search(rf"\b(remember|memory|mentioned|{config.OWNER_RX}|em)\b", line, re.IGNORECASE)
            and bool(_stems(line) & _stems(m["text"])))


def checkin_line(m: dict, kind: str, model: str) -> str | None:
    """Nova's opening follow-up, or None if two tries didn't give a good one."""
    from llm import _chat_local, limit_sentences, strip_dashes
    for _ in range(2):
        out = "".join(strip_dashes(limit_sentences(_chat_local(
            _OPENER_SYSTEM, [{"role": "user", "content": checkin_prompt(m, kind)}], model), 2)))
        line = out.strip().strip('"“”').strip()
        if _good_opener(line, m):
            return line
    if kind == "ongoing" and _FEELING.search(m["text"]):
        # The 3B fumbles "you said you were sick" about half the time. This one can't go wrong.
        return "Ei, are you feeling any better today?"
    return None


def greeting(now: datetime | None = None) -> str:
    """Nova's opener when there's nothing to follow up on. In code: instant, and never wrong."""
    now = now or datetime.now()
    if now.hour < 5:
        return "Ei, you're up late! What's keeping you awake?"
    if now.hour < 12:
        return "Good morning! How's the day looking so far?"
    if now.hour < 17:
        return "Ei, look who's here! How's your afternoon going?"
    return "Good evening! How was your day?"

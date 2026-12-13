"""Reminders: Nova's second skill. Owner only, off until he switches it on, and nothing is
saved until he taps Set (laws.Gate, law 2).

  "Remind me to call Mum at 5pm" -> a card: "call Mum", Saturday, December 6, 5:00 PM, with
  the text, date and time editable, and Set reminder / Cancel.

The time is worked out in code, never by the model, so it can't invent one (law 3). If no
time is said, the card asks for one. Reminders live in the encrypted vault (law 1), so they
never leave the laptop, and they can only be read while he's signed in.

They're delivered by Nova itself: while the chat is open and unlocked, a due reminder pops up
in the chat (checked every 30 s); if he wasn't there, Nova opens his next chat with it. There
is no phone push: that would mean sending the reminder text to an outside service.
"""
import re
import uuid
from datetime import date, datetime, time, timedelta

_ASK = re.compile(r"^\W*(?:hey nova\W+|nova\W+)?(?:please\s+)?(?:(?:can|could|would|will) you\s+(?:please\s+)?)?"
                  r"(?:remind me(?! (?:what|who|how|why|when|where|of|again)\b)|set (?:a|me a) reminder|"
                  r"make (?:a|me a) reminder|add a reminder)\b", re.IGNORECASE)
LIST = re.compile(r"\b(what are|show|list|any) (my )?reminders\b|\bwhat (did i ask you to|do i need to) remind\b|"
                  r"\bmy reminders\??$", re.IGNORECASE)

_WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
_MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september",
           "october", "november", "december"]
_NUM = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "ten": 10,
        "fifteen": 15, "twenty": 20, "thirty": 30, "forty": 40, "forty five": 45, "half an": 30}


_IN = re.compile(r"\bin (half an|an|a|one|two|three|four|five|six|ten|fifteen|twenty|thirty|forty five|forty|\d+)"
                 r" (minutes?|mins?|hours?|hrs?|days?|weeks?)\b")


def wants_reminder(text: str) -> bool:
    return bool(_ASK.search(text or ""))


def is_relative(text: str) -> bool:
    """ "in 20 minutes": counted from his tap on Set, not from when he asked."""
    return bool(_IN.search((text or "").lower()))


def parse(text: str, now: datetime | None = None) -> tuple[str, datetime | None]:
    """ "remind me to call Mum tomorrow at 5pm" -> ("call Mum", tomorrow 17:00).
    The time is None when none was said; the card then asks for one."""
    now = now or datetime.now().replace(second=0, microsecond=0)
    t = _ASK.sub("", text.strip()).strip()
    t = re.sub(r"^(?:to|about|that|of)\s+", "", t, flags=re.IGNORECASE)
    low = t.lower()
    day: date | None = None
    at: time | None = None
    spans = []  # parts of the text that were about the time, removed from the reminder text

    def took(m):
        spans.append(m.span())

    # "in 20 minutes", "in an hour", "in 2 days", "in half an hour"
    if m := _IN.search(low):
        n = int(m.group(1)) if m.group(1).isdigit() else _NUM[m.group(1)]
        unit = m.group(2)
        if m.group(1) == "half an":
            n, unit = 30, "minutes"
        delta = (timedelta(minutes=n) if unit.startswith("min") else timedelta(hours=n) if unit.startswith(("hour", "hr"))
                 else timedelta(days=n) if unit.startswith("day") else timedelta(weeks=n))
        took(m)
        return _strip(t, spans), now + delta

    # Day words
    if m := re.search(r"\b(today|tonight|this (?:morning|afternoon|evening))\b", low):
        day = now.date()
        took(m)
        at = {"tonight": time(20), "this morning": time(9), "this afternoon": time(14),
              "this evening": time(18)}.get(m.group(1))
    elif m := re.search(r"\btomorrow(?: (morning|afternoon|evening|night))?\b", low):
        day = now.date() + timedelta(days=1)
        took(m)
        at = {"morning": time(9), "afternoon": time(14), "evening": time(18), "night": time(20)}.get(m.group(1) or "")
    elif m := re.search(r"\b(?:on |next |this )?(" + "|".join(_WEEKDAYS) + r")(?: (morning|afternoon|evening|night))?\b", low):
        ahead = (_WEEKDAYS.index(m.group(1)) - now.weekday()) % 7 or 7
        day = now.date() + timedelta(days=ahead)
        at = {"morning": time(9), "afternoon": time(14), "evening": time(18), "night": time(20)}.get(m.group(2) or "")
        took(m)
    elif m := re.search(r"\b(?:on )?(" + "|".join(_MONTHS) + r") (\d{1,2})(?:st|nd|rd|th)?\b", low):
        try:
            day = date(now.year, _MONTHS.index(m.group(1)) + 1, int(m.group(2)))
            if day < now.date():
                day = date(now.year + 1, day.month, day.day)
            took(m)
        except ValueError:
            day = None

    # Clock time: "at 5pm", "at 5:30 pm", "at 17:30", "at noon", "5pm", "at 5"
    if m := re.search(r"\b(?:at )?(noon|midday|midnight)\b", low):
        at = time(12) if m.group(1) in ("noon", "midday") else time(0)
        took(m)
    elif m := re.search(r"\b(?:at |by |around )?(\d{1,2})(?::(\d{2}))? ?(am|pm|a\.m\.|p\.m\.)", low):
        h, mi = int(m.group(1)) % 12, int(m.group(2) or 0)
        h += 12 if m.group(3).startswith("p") else 0
        if h < 24 and mi < 60:
            at = time(h, mi)
            took(m)
    elif m := re.search(r"\bat (\d{1,2})(?::(\d{2}))?\b", low):
        h, mi = int(m.group(1)), int(m.group(2) or 0)
        if mi < 60 and h <= 12:
            # "at 5" with no am/pm: 1 to 6 means afternoon or evening (nobody means 5 AM by
            # "at 5"), 12 means noon, 7 to 11 the next one still ahead. The card shows the
            # time, so he can fix it if that's wrong.
            base = day or now.date()
            if 1 <= h <= 6:
                at = time(h + 12, mi)
            elif h == 12:
                at = time(12, mi)
            else:
                h = h % 12
                candidates = [time(h, mi), time(h + 12, mi)]
                at = next((c for c in candidates if datetime.combine(base, c) > now), candidates[0])
            took(m)
        elif mi < 60 and h < 24:  # "at 17:30"
            at = time(h, mi)
            took(m)

    if day is None and at is None:
        return _strip(t, spans), None
    if day is None:
        day = now.date() if datetime.combine(now.date(), at) > now else now.date() + timedelta(days=1)
    when = datetime.combine(day, at or time(9))
    if when <= now and day == now.date() and at in (time(20), time(18), time(14)):
        # "tonight" said at 11 PM: an hour from now, on the quarter hour, not 8 PM already gone.
        when = (now + timedelta(minutes=60 + (15 - now.minute % 15) % 15)).replace(second=0)
    return _strip(t, spans), when


def _strip(text: str, spans: list[tuple[int, int]]) -> str:
    for a, b in sorted(spans, reverse=True):
        text = text[:a] + text[b:]
    text = re.sub(r"\s+", " ", text).strip(" ,.!?")
    text = re.sub(r"\s+(?:at|on|by|in)$", "", text, flags=re.IGNORECASE)
    text = re.sub(r"^(?:to|about|that)\s+", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\bmy\b", "your", text, flags=re.IGNORECASE)
    return text[:1].lower() + text[1:] if text[:2] != text[:2].upper() else text


def say_when(when: datetime, now: datetime | None = None) -> str:
    """ "today at 5:00 PM", "tomorrow at 9:00 AM", "Friday, December 11 at 3:30 PM"."""
    now = now or datetime.now()
    clock = when.strftime("%I:%M %p").lstrip("0")
    days = (when.date() - now.date()).days
    if days == 0:
        return f"today at {clock}"
    if days == 1:
        return f"tomorrow at {clock}"
    if days == -1:
        return f"yesterday at {clock}"
    year = "" if when.year == now.year else f", {when.year}"
    return f"{when.strftime('%A, %B')} {when.day}{year} at {clock}"


# ---- Stored in the vault -----------------------------------------------------------------

def items(data: dict) -> list[dict]:
    return data.setdefault("reminders", [])


def add(data: dict, text: str, when: datetime) -> dict:
    r = {"id": uuid.uuid4().hex[:12], "text": text.strip()[:200], "due": when.isoformat(timespec="minutes"),
         "told": False}
    items(data).append(r)
    items(data).sort(key=lambda x: x["due"])
    return r


def remove(data: dict, rid: str) -> None:
    data["reminders"] = [r for r in items(data) if r["id"] != rid]


def due_untold(data: dict, now: datetime | None = None) -> list[dict]:
    now = now or datetime.now()
    return [r for r in items(data) if not r["told"] and datetime.fromisoformat(r["due"]) <= now]


def upcoming(data: dict) -> list[dict]:
    return [r for r in items(data) if not r["told"]]


def alert_text(due: list[dict], now: datetime | None = None) -> str:
    if len(due) == 1:
        r = due[0]
        return f"⏰ Reminder: {r['text']} ({say_when(datetime.fromisoformat(r['due']), now)})."
    lines = "\n".join(f"- {r['text']} ({say_when(datetime.fromisoformat(r['due']), now)})" for r in due)
    return f"⏰ Reminders:\n\n{lines}"


def summary(data: dict) -> str:
    """Nova's answer to "what are my reminders?"."""
    up = upcoming(data)
    if not up:
        return "No reminders set. Say \"remind me to...\" and I'll set one up."
    lines = "\n".join(f"- {r['text']}, {say_when(datetime.fromisoformat(r['due']))}" for r in up[:12])
    return f"Here's what's coming up:\n\n{lines}\n\nYou can remove any of them in the sidebar."


GUEST_REPLY = ("I can't set reminders, sorry. Your phone's reminders app is the way to go for that. "
               "Anything else on your mind?")

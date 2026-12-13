"""Bible study: finds the passage, commentary, cross references and word meanings for a
question, all from the local database (bible/bible.db, built by setup_bible.py).

The model never quotes scripture from memory: verses are looked up here and shown as they
are, and check_quotes() removes any sentence where the model "quotes" words that aren't in
the material it was given.
"""
import re
import sqlite3
from functools import lru_cache
from typing import Iterator, NamedTuple

import config

# Display name, then other ways people write it. Numbered books are written without the
# number here; "1 John", "1st John", "First John", "I John" and "1Jn" all work.
BOOKS = [
    ("Genesis", "gen ge gn"), ("Exodus", "exod exo"), ("Leviticus", "lev le lv"),
    ("Numbers", "num nu nm nb"), ("Deuteronomy", "deut deu dt"), ("Joshua", "josh jos jsh"),
    ("Judges", "judg jdg jg"), ("Ruth", "rth"), ("Samuel", "sam sa sm", 2),
    ("Kings", "kgs ki", 2), ("Chronicles", "chron chr ch", 2), ("Ezra", "ezr"),
    ("Nehemiah", "neh"), ("Esther", "esth est"), ("Job", "jb"),
    ("Psalms", "psalm ps psa pss psm"), ("Proverbs", "prov pro prv pr"),
    ("Ecclesiastes", "eccl eccles ecc ec qoh"),
    ("Song of Solomon", "song of songs|songs|song|sos|sng|canticles"),
    ("Isaiah", "isa"), ("Jeremiah", "jer je jr"), ("Lamentations", "lam"),
    ("Ezekiel", "ezek eze ezk"), ("Daniel", "dan da dn"), ("Hosea", "hos"), ("Joel", "jl"),
    ("Amos", ""), ("Obadiah", "obad ob"), ("Jonah", "jon jnh"), ("Micah", "mic mc"),
    ("Nahum", "nah"), ("Habakkuk", "hab hb"), ("Zephaniah", "zeph zep zp"),
    ("Haggai", "hag hg"), ("Zechariah", "zech zec zc"), ("Malachi", "mal ml"),
    ("Matthew", "matt mat mt"), ("Mark", "mrk mk mr"), ("Luke", "luk lk"), ("John", "jhn jn"),
    ("Acts", "act"), ("Romans", "rom ro rm"), ("Corinthians", "cor", 2),
    ("Galatians", "gal ga"), ("Ephesians", "eph ephes"), ("Philippians", "phil php pp"),
    ("Colossians", "col"), ("Thessalonians", "thess thes th", 2), ("Timothy", "tim ti", 2),
    ("Titus", "tit"), ("Philemon", "philem phm pm"), ("Hebrews", "heb"),
    ("James", "jas jm"), ("Peter", "pet pt", 2), ("John", "jn jhn", 3),
    ("Jude", "jud jde"), ("Revelation", "revelations rev"),
]
_NUM = {"1": 1, "i": 1, "1st": 1, "first": 1, "2": 2, "ii": 2, "2nd": 2, "second": 2,
        "3": 3, "iii": 3, "3rd": 3, "third": 3}


def _book_table() -> tuple[list[str], dict[tuple[int, str], int]]:
    names, lookup, b = [], {}, 0
    for entry in BOOKS:
        name, aliases, count = (*entry, 1)[:3]
        spellings = [name.lower()] + [a for a in re.split(r"[ |]", aliases) if a]
        if "|" in aliases:
            spellings = [name.lower()] + aliases.split("|")
        for n in range(1, count + 1):
            b += 1
            names.append(f"{n} {name}" if count > 1 else name)
            for s in spellings:
                lookup[(n if count > 1 else 0, s)] = b
    return names, lookup


BOOK_NAMES, _LOOKUP = _book_table()
_SPELLINGS = sorted({s for _, s in _LOOKUP}, key=len, reverse=True)
_REF = re.compile(
    r"\b(?:(?P<n>1st|2nd|3rd|first|second|third|(?-i:III|II|I)|1|2|3)\s*)?"
    r"(?P<book>" + "|".join(re.escape(s).replace(r"\ ", r"\s+") for s in _SPELLINGS) + r")\.?"
    r"\s*(?P<c>\d{1,3})(?:\s*[:.]\s*(?P<v>\d{1,3})(?:\s*[-–]\s*(?:(?P<c2>\d{1,3})\s*:\s*)?(?P<v2>\d{1,3}))?)?\b",
    re.IGNORECASE,
)
# "verse 5", "verses 3-7", "v. 12" while a passage is open.
_VERSE_ONLY = re.compile(r"\b(?:verses?|vv?\.)\s*(\d{1,3})(?:\s*(?:-|–|to|and)\s*(\d{1,3}))?", re.IGNORECASE)
_WORD_STUDY = re.compile(r"greek|hebrew|original (word|language|meaning)|what does the word|word study|"
                         r"\bmean(s|ing)? of the word|strong'?s", re.IGNORECASE)


class Ref(NamedTuple):
    b: int
    c: int
    v1: int
    v2: int
    whole: bool = False  # a whole chapter was asked for

    @property
    def label(self) -> str:
        if self.whole:
            return f"{BOOK_NAMES[self.b - 1]} {self.c}"
        return f"{BOOK_NAMES[self.b - 1]} {self.c}:{self.v1}" + (f"-{self.v2}" if self.v2 != self.v1 else "")


def available() -> bool:
    return config.BIBLE_DB.exists()


@lru_cache(maxsize=1)
def _db() -> sqlite3.Connection:
    # Read-only, and shared across Streamlit's threads (nothing ever writes to it).
    return sqlite3.connect(f"file:{config.BIBLE_DB.as_posix()}?mode=ro", uri=True, check_same_thread=False)


@lru_cache(maxsize=1)
def _chapters() -> dict[int, list[int]]:
    return {b: [int(n) for n in lens.split(",")] for b, lens in _db().execute("SELECT b, chapters FROM books")}


def _make_ref(b: int, c: int, v1: int | None, v2: int | None) -> Ref | None:
    lens = _chapters().get(b, [])
    if not 1 <= c <= len(lens):
        return None
    last = lens[c - 1]
    if v1 is None:
        return Ref(b, c, 1, min(last, config.BIBLE_MAX_VERSES), whole=last <= config.BIBLE_MAX_VERSES)
    if not 1 <= v1 <= last:
        return None
    v2 = min(max(v2 or v1, v1), last, v1 + config.BIBLE_MAX_VERSES - 1)
    return Ref(b, c, v1, v2)


def find_refs(text: str) -> list[Ref]:
    """Every Bible reference in the text: "John 3:16", "1 Cor 13:4-7", "Psalm 23", "Jude 3"."""
    refs = []
    for m in _REF.finditer(text):
        n = _NUM.get((m["n"] or "").lower(), 0)
        spelling = re.sub(r"\s+", " ", m["book"].lower())
        b = _LOOKUP.get((n, spelling))
        if b is None and n == 0:  # "John 3" etc. matched a numbered-book spelling without a number
            b = _LOOKUP.get((1, spelling)) if (0, spelling) not in _LOOKUP else None
        if b is None:
            continue
        c, v1 = int(m["c"]), int(m["v"]) if m["v"] else None
        v2 = int(m["v2"]) if m["v2"] else None
        if m["c2"] and int(m["c2"]) != c:
            v2 = None if v1 is None else 999  # crosses into the next chapter: stop at this one's end
        if b in _chapters() and len(_chapters()[b]) == 1 and v1 is None and c > 1:
            c, v1 = 1, c  # one-chapter books: "Jude 3" is verse 3
        ref = _make_ref(b, c, v1, v2)
        if ref and ref not in refs:
            refs.append(ref)
    return refs


def verses(ref: Ref, tr: str) -> list[tuple[int, str]]:
    return _db().execute("SELECT v, text FROM verses WHERE tr=? AND b=? AND c=? AND v BETWEEN ? AND ? ORDER BY v",
                         (tr, ref.b, ref.c, ref.v1, ref.v2)).fetchall()


def labels() -> dict[str, str]:
    return dict(_db().execute("SELECT id, label FROM sources"))


def _excerpt(text: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    cut = text[:limit]
    end = max(cut.rfind(". "), cut.rfind("? "), cut.rfind("! "))
    return (cut[:end + 1] if end > limit // 2 else cut.rsplit(" ", 1)[0]) + " [...]"


def notes(ref: Ref, src: str, limit: int = config.BIBLE_NOTES_CHARS) -> str:
    """The commentary's notes covering the passage: the note the first verse falls under,
    plus any that start inside the passage."""
    rows = _db().execute(
        "SELECT c, v, text FROM notes WHERE src=? AND b=? AND (c < ? OR (c = ? AND v <= ?)) "
        "ORDER BY c DESC, v DESC LIMIT 1", (src, ref.b, ref.c, ref.c, ref.v1)).fetchall()
    rows += _db().execute(
        "SELECT c, v, text FROM notes WHERE src=? AND b=? AND c=? AND v > ? AND v <= ? ORDER BY v",
        (src, ref.b, ref.c, ref.v1, ref.v2)).fetchall()
    if rows and rows[0][0] != ref.c:
        rows = rows[1:]  # the nearest note is about the chapter before
    return _excerpt("\n".join(r[2] for r in rows), limit)


def cross_refs(ref: Ref, n: int = 4, tr: str = "BSB") -> list[tuple[str, str]]:
    rows = _db().execute(
        "SELECT to_b, to_c, to_v, end_c, end_v, MAX(votes) AS score FROM xrefs WHERE b=? AND c=? AND v BETWEEN ? AND ? "
        "GROUP BY to_b, to_c, to_v ORDER BY score DESC LIMIT ?", (ref.b, ref.c, ref.v1, ref.v2, n * 3)).fetchall()
    out = []
    for b, c, v, ec, ev, _ in rows:
        target = _make_ref(b, c, v, ev if ec == c else None)
        if not target or (target.b == ref.b and target.c == ref.c and ref.v1 <= target.v1 <= ref.v2):
            continue
        target = target._replace(v2=min(target.v2, target.v1 + 2))  # keep each one short
        text = " ".join(t for _, t in verses(target, tr))
        if text:
            out.append((target.label, text))
        if len(out) == n:
            break
    return out


def word_study(ref: Ref, question: str, n: int = 4) -> list[tuple[str, str, str]]:
    """(English word in the KJV, Strong's number, dictionary entry) for words in the passage,
    preferring words the question mentions."""
    rows = _db().execute("SELECT words FROM tags WHERE b=? AND c=? AND v BETWEEN ? AND ? ORDER BY v",
                         (ref.b, ref.c, ref.v1, ref.v2)).fetchall()
    pairs, asked = [], set(re.findall(r"[a-z]+", question.lower()))
    for (words,) in rows:
        # "lovest thou=G25 me=G1473": a phrase can be several words, so split on the tags.
        for word, nums in re.findall(r"\s*([^=]+?)=([GH][0-9GH+]+)", words):
            for num in nums.split("+"):
                if num not in ("G3588", "H853"):  # "the", and the Hebrew object marker
                    pairs.append((word, num))
    stems = {w[:4] for w in asked if len(w) > 3 and w not in _STOP}  # "love" also finds "lovest"
    pairs.sort(key=lambda p: (not any(w.lower().startswith(s) for w in p[0].split() for s in stems),
                              len(p[0]) < 4))
    out, seen = [], set()
    for word, num in pairs:
        if num in seen:
            continue
        seen.add(num)
        row = _db().execute("SELECT text FROM lexicon WHERE key=? AND src LIKE 'Strongs%'", (num,)).fetchone()
        if row:
            out.append((word, num, _lexicon_entry(num, row[0])))
        if len(out) == n:
            break
    return out


def _lexicon_entry(num: str, text: str) -> str:
    """Strong's entry as "ἀγαπάω, agapao: to love (in a social or moral sense)..." """
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    if num.startswith("G") and len(lines) > 1:  # "ἀγαπάω" / "agapao {ag-ap-ah'-o}" / definition
        head, body = f"{lines[0]}, {lines[1].split('{')[0].strip()}", lines[2:]
    elif lines:  # "1254 bara' baw-raw'" / definition
        parts = lines[0].split()
        head, body = (parts[1] if len(parts) > 1 else lines[0]), lines[1:]
    else:
        return ""
    body = " ".join(l for l in body if not l.lower().startswith("see "))
    return f"{head}: {_excerpt(body, 380)}"


_STOP = set("""a about after again all also am an and any are as at be because been before being
between both but by can could did do does doing for from further had has have having he her here
him his how i if in into is it its itself just me more most my no nor not of off on once only or other
our out over own same say says she should so some such than that the their them then there these they
this those through to too under until up very was we were what when where which while who whom why will
with would you your bible verse verses scripture scriptures god's tell explain talk mean means study
let us lets today passage chapter book someone something anyone everyone keep keeps kept get gets
got really thing things people person always way ways many much make makes made know need want
lot okay ok like time times day""".split())


def search(question: str, n: int = 5, tr: str = "BSB") -> list[tuple[str, str]]:
    """Verses for a topic question. Keyword matches alone surface odd verses ("keep" found
    "You may keep your gifts" for a question about forgiveness), so candidates are ranked by
    how many of the question's words they share, then by how often other passages point to
    them (well-known verses on a topic have many cross references), then by keyword score."""
    words = list(dict.fromkeys(w for w in re.findall(r"[a-z]+", question.lower())
                               if w not in _STOP and len(w) > 2))[:8]
    if not words:
        return []
    rows = _db().execute(
        "SELECT b, c, v, text, bm25(search) FROM search WHERE search MATCH ? AND tr=? "
        "ORDER BY bm25(search) LIMIT 60", (" OR ".join(f'"{w}"' for w in words), tr)).fetchall()
    stem = lambda w: w[:max(4, len(w) - 3)]  # "forgiving" ~ "forgive", "hurting" ~ "hurt"
    scored = []
    for b, c, v, text, score in rows:
        lower = text.lower()
        shared = sum(stem(w) in lower for w in words)
        votes = _db().execute("SELECT COALESCE(SUM(votes), 0) FROM xrefs WHERE to_b=? AND to_c=? AND to_v=?",
                              (b, c, v)).fetchone()[0]
        scored.append((-shared, -min(votes, 400) // 40, score, b, c, v, text))
    scored.sort()
    return [(Ref(b, c, v, v).label, text) for *_, b, c, v, text in scored[:n]]


def topic(question: str) -> tuple[str, str] | None:
    """An Easton's Bible Dictionary entry for a topic the question names ("grace", "Pharisees")."""
    words = [w for w in re.findall(r"[a-z]+", question.lower()) if w not in _STOP and len(w) > 3]
    for w in sorted(words, key=len, reverse=True):
        for key in (w.upper(), w.upper().rstrip("S"), w.upper() + "S"):
            row = _db().execute("SELECT key, text FROM lexicon WHERE src='Easton' AND key=?", (key,)).fetchone()
            if row:
                return row[0].title(), _excerpt(row[1], 900)
    for w in sorted(words, key=len, reverse=True):  # "forgiving" -> "Forgiveness of sin"
        stem = re.sub(r"(ing|ness|ed|es|s|ful|ly)$", "", w)
        if len(stem) >= 5:
            row = _db().execute("SELECT key, text FROM lexicon WHERE src='Easton' AND key LIKE ? "
                                "ORDER BY length(key) LIMIT 1", (stem.upper() + "%",)).fetchone()
            if row:
                return row[0].title(), _excerpt(row[1], 900)
    return None


def study(question: str, current: Ref | None = None, shown: list[str] = config.BIBLE_SHOWN) -> dict:
    """Everything for one study question. Returns:
    refs      the passages found (the first is the one being studied)
    passages  {label: {translation: [(verse, text)]}} to show on screen
    material  the text the model gets (and the only text it may quote)
    sources   [(title, text)] for the "sources used" box
    """
    refs = find_refs(question)
    if not refs and current is not None:
        m = _VERSE_ONLY.search(question)
        if m:
            refs = [r for r in [_make_ref(current.b, current.c, int(m[1]), int(m[2] or m[1]))] if r]
        else:
            refs = [current]  # a follow-up on the passage already open
    main, parts, sources, passages = config.BIBLE_TRANSLATIONS[0], [], [], {}
    names = labels()
    for ref in refs[:2]:
        passages[ref.label] = {tr: verses(ref, tr) for tr in dict.fromkeys([main, *shown])}
        # The KJV as well for short passages; a long one would crowd out the commentaries.
        for tr in dict.fromkeys([main, "KJV"] if ref.v2 - ref.v1 < 6 else [main]):
            text = " ".join(f"[{v}] {t}" for v, t in passages[ref.label][tr])
            parts.append(f"THE PASSAGE, {ref.label} ({tr}, already on {config.OWNER}'s screen): {text}")
    if refs:
        ref = refs[0]
        nt = ref.b >= 40
        for src in (["MHCC", "JFB"] + (["Barnes"] if nt else [])):
            text = notes(ref, src)
            if text:
                parts.append(f"{names[src]} on {ref.label}: {text}")
                sources.append((names[src], text))
        xr = cross_refs(ref)
        if xr:
            parts.append("Related passages (BSB): " + " ".join(f"{label}: {t}" for label, t in xr))
            sources.append(("Cross references (OpenBible.info)", "\n\n".join(f"**{l}** {t}" for l, t in xr)))
        if _WORD_STUDY.search(question):
            ws = word_study(ref, question)
            if ws:
                parts.append("ORIGINAL WORDS (from Strong's dictionary): "
                             + " ".join(f"The KJV's \"{w}\" translates {d} (Strong's {num})." for w, num, d in ws))
                sources.append(("Strong's dictionary", "\n\n".join(f"**{w}** ({num}) {d}" for w, num, d in ws)))
    else:
        found = search(question)
        if found:
            parts.append("VERSES THAT MAY RELATE (BSB, found by keyword; use only the ones that really fit): "
                         + " ".join(f"{label}: {t}" for label, t in found))
            sources.append(("Verses found by keyword (BSB)", "\n\n".join(f"**{l}** {t}" for l, t in found)))
        entry = topic(question)
        if entry:
            parts.append(f"Easton's Bible Dictionary, {entry[0]}: {entry[1]}")
            sources.append((f"Easton's Bible Dictionary: {entry[0]}", entry[1]))
    return {"refs": refs, "passages": passages, "material": "\n\n".join(parts), "sources": sources}


STUDY_RULES = f"""
BIBLE STUDY MODE (these rules come first now):
1. We're studying the Bible together, as two friends and fellow believers would. Talk like
   me, as above: warm, plain, my own phrasing. Up to 8 sentences. No sermon voice, no lists,
   no bullet points. Every message here is about the Bible: a bare reference like "Psalm 23"
   means start studying that passage now. No greetings or small talk.
2. {config.OWNER} can already see the passage on his screen. Never read it back or recite it.
   Quote at most a short phrase at a time, only to make a point.
3. Quote ONLY from the STUDY MATERIAL, word for word, in quotation marks, with the reference,
   like "remain in Me" (John 15:4). Never quote or paraphrase a verse from memory. If a verse
   I want isn't in the material, just name the reference.
4. Base what I say on the commentaries in the material and say whose it is ("Matthew Henry
   says..."). Never make up what any writer said, and don't name anyone not in the material.
5. Greek or Hebrew words only from ORIGINAL WORDS in the material. Never from memory.
6. Explain what it meant to the people it was first written to, then what it means for us
   now. Where Christians read it differently, say so fairly. Don't contradict the verses.
7. My faith is real, but I'm an AI: never claim spiritual experiences, prayers I've prayed,
   dreams, visions or testimonies of my own. Offering to write out a prayer is fine.
8. If the material doesn't answer the question, say so honestly and suggest a passage.
9. End with one short question back to keep the study going, when it fits.
""".strip()


def study_prompt(persona: str, rules: str, material: str, spoken: bool = False) -> str:
    material = material or "(Nothing found for this question. Ask which passage to open.)"
    prompt = (f"{persona}\n\n{rules}\n\nSTUDY MATERIAL (from the Bible and commentaries saved on this "
              f"laptop; the only text I may quote):\n{material}\n\n{STUDY_RULES}")
    if spoken:
        prompt += "\n\nThis is spoken: answer out loud in 3 or 4 sentences. Read out at most one short verse."
    return prompt


# ---- Quote check -----------------------------------------------------------------------

_QUOTE = re.compile(r"[\"“]([^\"“”]{3,}?)[\"”]")
_END = re.compile(r"(?<!\.)[.!?][\"”)]*(?=\s)")


def _norm(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


# This many words in a row from the material, outside quotation marks, is reading the passage
# out (it's already on screen). One verse worded exactly as the material has it is fine.
_RUN = 25
_ORIGINAL = re.compile(r"[Ͱ-Ͽἀ-῿֐-׿]+")  # Greek and Hebrew letters


def _runs(text: str) -> set[tuple[str, ...]]:
    words = text.split()
    return {tuple(words[i:i + _RUN]) for i in range(len(words) - _RUN + 1)}


_LIST = re.compile(r"(?m)^[ \t]*(?:[*\u2022]|-(?=\s)|\d+[.)](?=\s|$))[ \t]*")


_CITED = re.compile(r'(?P<open>["“])(?P<q>[^"“”]+)(?P<close>["”])'
                    r'(?P<cite>\s*\([^()]*?,\s*)(?P<tr>BSB|KJV|WEB|ASV|YLT|Darby)\)')


def _balanced(text: str) -> bool:
    return text.count('"') % 2 == 0 and text.count("“") <= text.count("”")


def check_quotes(stream: Iterator[str], material: str, max_sentences: int = 10,
                 min_words: int = 4) -> Iterator[str]:
    """Drop any sentence that puts words in quotation marks (4+ words) that aren't in the
    study material: a verse "quoted" from memory is usually slightly wrong. Stops after
    max_sentences kept sentences (a quoted verse counts as part of its sentence)."""
    source = _norm(re.sub(r"\[\d+\]", " ", material))  # verse numbers can sit inside a quote
    runs, recited = _runs(source), [0]
    by_tr: dict[str, str] = {}
    for tr, text in re.findall(rf"THE PASSAGE, [^\n(]*\((\w+), already on {config.OWNER_RX}'s screen\): ([^\n]*)", material):
        by_tr[tr] = by_tr.get(tr, "") + " " + _norm(re.sub(r"\[\d+\]", " ", text))

    def fix_label(m: re.Match) -> str:
        # "Charity suffereth long" (1 Cor 13:4, BSB) is the KJV's wording: correct the label.
        q, tr = _norm(m["q"]), m["tr"]
        if tr in by_tr and q not in by_tr[tr]:
            tr = next((t for t, text in by_tr.items() if q in text), tr)
        return f'{m["open"]}{m["q"]}{m["close"]}{m["cite"]}{tr})'

    def ok(sentence: str) -> bool:
        plain = _norm(_QUOTE.sub(" ", sentence))
        if len(plain.split()) >= 6 and plain in source:
            recited[0] += 1  # a whole sentence copied word for word, without quotation marks
            if recited[0] > 2:
                return False  # the third one in a reply is reading the passage out
        if re.search(r"\[\d+\]", sentence) or not re.search(r"[A-Za-z]", sentence):
            return False  # reading the passage out with its verse numbers, or a bare list number
        if any(w not in material for w in _ORIGINAL.findall(sentence)):
            return False  # a Greek or Hebrew word from memory (it wrote agape for agapao)
        if any(len(q.split()) >= min_words and _norm(q) not in source for q in _QUOTE.findall(sentence)):
            return False  # a "quote" that isn't in the material
        return not (_runs(_norm(_QUOTE.sub(" ", sentence))) & runs)  # reciting without quote marks
    buf, kept = "", 0
    try:
        for token in stream:
            buf += token
            pos = 0
            while m := _END.search(buf, pos):
                if not _balanced(buf[:m.end()]):
                    pos = m.end()  # a quote is still open: wait for it to close
                    continue
                sentence, buf, pos = buf[:m.end()], buf[m.end():], 0
                sentence = _LIST.sub("", sentence)  # "* Stay connected..." -> "Stay connected..."
                if ok(sentence):
                    sentence = _CITED.sub(fix_label, sentence)
                    yield sentence if kept else sentence.lstrip()
                    kept += 1
                    if kept >= max_sentences:
                        return
        started = kept > 0
        buf = _LIST.sub("", buf)
        if buf.strip() and ok(buf):
            buf = _CITED.sub(fix_label, buf)
            yield buf if started else buf.lstrip()
        elif not started:
            yield ("I'd rather not put words in the Bible's mouth on that one. Read it through on "
                   "screen first, and tell me what stands out to you?")
    finally:
        stream.close()

"""Download the Bible library once and build bible/bible.db for Nova's Bible study mode.

Run:  python setup_bible.py          (about 60 MB of downloads, then 2 to 5 minutes to build)

Everything here is public domain or openly licensed, so it can live on this laptop:
  Translations  KJV, BSB (Berean Standard Bible), WEB, ASV, YLT, Darby
  Commentaries  Matthew Henry (Concise and Complete), Jamieson-Fausset-Brown, Barnes (NT)
  Word study    Strong's Greek and Hebrew dictionaries, with the KJV's Strong's numbers
  Topics        Easton's Bible Dictionary
  Cross refs    OpenBible.info cross references (CC BY, openbible.info)
Sources: CrossWire Bible Society (crosswire.org) and eBible.org (WEB).

After this, Bible study mode is fully offline. The downloads stay in raw/bible/ and the
database in bible/, both outside data/, so Nova's reasoning examples never mix with them.
NIV, ESV, NKJV and NLT are copyrighted and can't be included.
"""
import html
import re
import sqlite3
import struct
import sys
import zipfile
import zlib
from pathlib import Path

import requests

import config

RAW = config.RAW_DIR / "bible"
SWORD = RAW / "sword"
DB = config.BIBLE_DB

CROSSWIRE = "https://crosswire.org/ftpmirror/pub/sword/packages/rawzip/{}.zip"
MODULES = {
    # name: (kind, label)
    "KJV": ("bible", "King James Version"),
    "BSB": ("bible", "Berean Standard Bible"),
    "ASV": ("bible", "American Standard Version"),
    "YLT": ("bible", "Young's Literal Translation"),
    "Darby": ("bible", "Darby Translation"),
    "MHCC": ("commentary", "Matthew Henry (Concise)"),
    "MHC": ("commentary", "Matthew Henry (Complete)"),
    "JFB": ("commentary", "Jamieson-Fausset-Brown"),
    "Barnes": ("commentary", "Barnes' Notes"),
    "Easton": ("dictionary", "Easton's Bible Dictionary"),
    "StrongsGreek": ("dictionary", "Strong's Greek"),
    "StrongsHebrew": ("dictionary", "Strong's Hebrew"),
}
WEB_URL = "https://ebible.org/Scriptures/eng-web_vpl.zip"
XREF_URL = "https://a.openbible.info/data/cross-references.zip"
# eBible's book codes for the 66 books, in order (the WEB file also has the Apocrypha; skipped).
WEB_CODES = ("GEN EXO LEV NUM DEU JOS JDG RUT 1SA 2SA 1KI 2KI 1CH 2CH EZR NEH EST JOB PSA PRO ECC "
             "SOL ISA JER LAM EZE DAN HOS JOE AMO OBA JON MIC NAH HAB ZEP HAG ZEC MAL MAT MAR LUK "
             "JOH ACT ROM 1CO 2CO GAL EPH PHI COL 1TH 2TH 1TI 2TI TIT PHM HEB JAM 1PE 2PE 1JO 2JO "
             "3JO JUD REV").split()


def download(url: str, dest: Path) -> Path:
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    print(f"  downloading {dest.name}...")
    r = requests.get(url, timeout=600)
    r.raise_for_status()
    tmp = dest.with_suffix(".part")
    tmp.write_bytes(r.content)
    tmp.replace(dest)
    return dest


def conf(name: str) -> dict:
    path = next((SWORD / name / "mods.d").glob("*.conf"))
    out = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if "=" in line and not line.startswith("#"):
            k, v = line.split("=", 1)
            out.setdefault(k.strip().lower(), v.strip())
    return out


_DROP = re.compile(r"<(note|title)\b[^>]*>.*?</\1>|<(note|title)\b[^>]*/>|<orth type=\"writing\"[^>]*>.*?</orth>", re.S)
_BLOCK = re.compile(r"</?(p|lb|br|div|l|lg|item|list|entryFree|def)\b[^>]*>", re.I)
_TAGS = re.compile(r"<[^>]+>")


def tidy(text: str, headings: bool = False) -> str:
    """Markup to plain text. Footnotes go (they're variant readings, not the text); section
    headings go from Bible verses but stay in commentaries, where they name the section."""
    if headings:
        text = re.sub(r"<title\b[^>]*>(.*?)</title>", r"\n\1.\n", text, flags=re.S)
    text = _DROP.sub("", text)
    text = _BLOCK.sub("\n", text)
    text = html.unescape(_TAGS.sub("", text))  # word tags wrap words, spaces are already there
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    text = re.sub(r" ([,.;:!?)\]])", r"\1", text)
    return re.sub(r"\s*\n\s*", "\n", text).strip()


def open_module(name: str):
    from pysword.bible import SwordBible
    c = conf(name)
    drv = c["moddrv"].lower()  # zText, zText4, zCom, zCom4
    typ = "ztext4" if drv.endswith("4") else "ztext"
    return SwordBible(str(SWORD / name / c["datapath"]), typ, "kjv", "utf-8",
                      c.get("sourcetype", "OSIS"), block_type=c.get("blocktype", "BOOK").upper())


def each_verse(module, book):
    """(chapter, verse, raw text) for every verse of a book, in order."""
    it = module.get_iter(books=[book.name], clean=False)
    for ch, n in enumerate(book.chapter_lengths, 1):
        for v in range(1, n + 1):
            yield ch, v, next(it)


_WORD = re.compile(r'<w lemma="([^"]*)"[^>]*>([^<]*)</w>')
_STRONG = re.compile(r"strong:([GH])0*(\d+)")


def kjv_tags(raw: str) -> str:
    """'loved=G25 world=G2889 ...' : each KJV word with its Strong's number(s)."""
    out = []
    for lemma, word in _WORD.findall(raw):
        nums = [f"{t}{n}" for t, n in _STRONG.findall(lemma)]
        if word.strip() and nums:
            out.append(f"{word.strip()}={'+'.join(nums)}")
    return " ".join(out)


def read_zld(base: Path) -> dict:
    idx, dat = base.with_suffix(".idx").read_bytes(), base.with_suffix(".dat").read_bytes()
    zdx, zdt = base.with_suffix(".zdx").read_bytes(), base.with_suffix(".zdt").read_bytes()
    blocks, out = {}, {}
    for i in range(0, len(idx), 8):
        off, size = struct.unpack("<II", idx[i:i + 8])
        key, _, rest = dat[off:off + size].partition(b"\n")
        if len(rest) < 8:
            continue
        blk, ent = struct.unpack("<II", rest[:8])
        if blk not in blocks:
            bo, bs = struct.unpack("<II", zdx[blk * 8:blk * 8 + 8])
            blocks[blk] = zlib.decompress(zdt[bo:bo + bs])
        d = blocks[blk]
        eo, es = struct.unpack("<II", d[4 + ent * 8:12 + ent * 8])
        out[key.rstrip(b"\r").decode("utf-8", "replace")] = d[eo:eo + es].rstrip(b"\0").decode("utf-8", "replace")
    return out


def read_rawld(base: Path) -> dict:
    idx, dat = base.with_suffix(".idx").read_bytes(), base.with_suffix(".dat").read_bytes()
    out = {}
    for i in range(0, len(idx), 6):
        off, size = struct.unpack("<IH", idx[i:i + 6])
        key, _, text = dat[off:off + size].partition(b"\n")
        out[key.rstrip(b"\r").decode("utf-8", "replace")] = text.decode("utf-8", "replace")
    return out


def dictionary(name: str) -> dict:
    c = conf(name)
    base = SWORD / name / c["datapath"]
    entries = read_zld(base) if c["moddrv"].lower() == "zld" else read_rawld(base)
    out = {}
    for key, text in entries.items():
        key = key.strip().rstrip("\\")
        if name.startswith("Strongs"):
            if not key.isdigit() or int(key) == 0:
                continue
            key = ("G" if name.endswith("Greek") else "H") + str(int(key))
        elif not key or not text.strip():
            continue
        out[key.upper()] = tidy(text)
    return out


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    print("1. Downloads (skipped if already in raw/bible/)")
    for name in MODULES:
        z = download(CROSSWIRE.format(name), RAW / f"{name}.zip")
        if not (SWORD / name / "mods.d").exists():
            zipfile.ZipFile(z).extractall(SWORD / name)
    web = download(WEB_URL, RAW / "eng-web_vpl.zip")
    xref = download(XREF_URL, RAW / "cross-references.zip")

    print("2. Building the database")
    DB.parent.mkdir(exist_ok=True)
    tmp = DB.with_suffix(".building")
    tmp.unlink(missing_ok=True)
    db = sqlite3.connect(tmp)
    db.executescript("""
        CREATE TABLE sources (id TEXT PRIMARY KEY, kind TEXT, label TEXT);
        CREATE TABLE books (b INTEGER PRIMARY KEY, name TEXT, osis TEXT, chapters TEXT);
        CREATE TABLE verses (tr TEXT, b INTEGER, c INTEGER, v INTEGER, text TEXT,
                             PRIMARY KEY (tr, b, c, v)) WITHOUT ROWID;
        CREATE TABLE tags (b INTEGER, c INTEGER, v INTEGER, words TEXT, PRIMARY KEY (b, c, v)) WITHOUT ROWID;
        CREATE TABLE notes (src TEXT, b INTEGER, c INTEGER, v INTEGER, text TEXT,
                            PRIMARY KEY (src, b, c, v)) WITHOUT ROWID;
        CREATE TABLE xrefs (b INTEGER, c INTEGER, v INTEGER, to_b INTEGER, to_c INTEGER, to_v INTEGER,
                            end_c INTEGER, end_v INTEGER, votes INTEGER);
        CREATE INDEX xrefs_from ON xrefs (b, c, v);
        CREATE INDEX xrefs_to ON xrefs (to_b, to_c, to_v);
        CREATE TABLE lexicon (key TEXT, src TEXT, text TEXT, PRIMARY KEY (src, key)) WITHOUT ROWID;
        CREATE VIRTUAL TABLE search USING fts5 (text, tr UNINDEXED, b UNINDEXED, c UNINDEXED, v UNINDEXED,
                                                tokenize = 'porter');
    """)

    kjv = open_module("KJV")
    structure = kjv.get_structure().get_books()
    books = structure["ot"] + structure["nt"]
    assert len(books) == 66, len(books)
    db.executemany("INSERT INTO books VALUES (?,?,?,?)",
                   [(i, bk.name, bk.osis_name, ",".join(map(str, bk.chapter_lengths)))
                    for i, bk in enumerate(books, 1)])
    osis = {bk.osis_name: i for i, bk in enumerate(books, 1)}

    for name, (kind, label) in MODULES.items():
        db.execute("INSERT INTO sources VALUES (?,?,?)", (name, kind, label))
        if kind == "dictionary":
            d = dictionary(name)
            db.executemany("INSERT OR REPLACE INTO lexicon VALUES (?,?,?)", [(k, name, t) for k, t in d.items()])
            print(f"  {label}: {len(d):,} entries")
            continue
        module, rows, tag_rows = (kjv if name == "KJV" else open_module(name)), [], []
        for i, bk in enumerate(books, 1):
            try:
                verses = list(each_verse(module, bk))
            except (KeyError, ValueError, StopIteration):
                continue  # Barnes covers the New Testament only
            last = None
            for c, v, raw in verses:
                # A commentary note covers a whole section and is repeated for every verse in
                # it; keep it once, at the first verse. Lookups take the nearest note before.
                if kind == "commentary" and raw == last:
                    continue
                last = raw
                text = tidy(raw, headings=kind == "commentary")
                if text:
                    rows.append((name, i, c, v, text))
                if name == "KJV":
                    tag_rows.append((i, c, v, kjv_tags(raw)))
        if kind == "bible":
            db.executemany("INSERT INTO verses VALUES (?,?,?,?,?)", rows)
            db.executemany("INSERT INTO tags VALUES (?,?,?,?)", tag_rows)
        else:
            db.executemany("INSERT INTO notes VALUES (?,?,?,?,?)", rows)
        print(f"  {label}: {len(rows):,} {'verses' if kind == 'bible' else 'notes'}")

    db.execute("INSERT INTO sources VALUES ('WEB', 'bible', 'World English Bible')")
    rows = []
    text = zipfile.ZipFile(web).read("eng-web_vpl.txt").decode("utf-8-sig")
    for line in text.splitlines():
        m = re.match(r"(\w+) (\d+):(\d+) (.*)", line)
        if m and m[1] in WEB_CODES and m[4].strip():
            rows.append(("WEB", WEB_CODES.index(m[1]) + 1, int(m[2]), int(m[3]), m[4].strip()))
    db.executemany("INSERT OR REPLACE INTO verses VALUES (?,?,?,?,?)", rows)
    print(f"  World English Bible: {len(rows):,} verses")

    db.execute("INSERT INTO sources VALUES ('OpenBible', 'xref', 'OpenBible.info cross references')")
    point = lambda s: (osis[s.split(".")[0]], int(s.split(".")[1]), int(s.split(".")[2]))
    rows = []
    for line in zipfile.ZipFile(xref).read("cross_references.txt").decode("utf-8").splitlines()[1:]:
        parts = line.split("\t")
        if len(parts) < 3:
            continue
        try:
            start, _, end = parts[1].partition("-")
            fb, fc, fv = point(parts[0])
            tb, tc, tv = point(start)
            ec, ev = point(end)[1:] if end else (tc, tv)
            rows.append((fb, fc, fv, tb, tc, tv, ec, ev, int(parts[2])))
        except (KeyError, IndexError, ValueError):
            continue
    db.executemany("INSERT INTO xrefs VALUES (?,?,?,?,?,?,?,?,?)", rows)
    print(f"  Cross references: {len(rows):,}")

    # Keyword search over two translations: the modern one and the one most people memorized.
    db.execute("INSERT INTO search SELECT text, tr, b, c, v FROM verses WHERE tr IN ('BSB', 'KJV')")
    db.commit()
    db.execute("VACUUM")
    db.close()
    tmp.replace(DB)
    print(f"\nDone: {DB} ({DB.stat().st_size / 1e6:.0f} MB). Turn on Bible study in Nova's sidebar.")


if __name__ == "__main__":
    if sys.stdout.encoding.lower() != "utf-8":
        sys.stdout.reconfigure(encoding="utf-8")
    main()

"""Build Nova's reasoning examples: embed every file in data/reasoning/ locally.

Run:  python ingest.py
Output: store/vectors.npy, store/chunks.json, store/kinds.npy, store/kinds.json (all stay
on this machine).

Each file is one KIND of question (judging an idea, weighing risk...). Its first lines are
"# Title" and "asks: example questions of this kind". Every paragraph after that is one
excerpt of the owner's own words. Nova picks the kind that matches a question, then the
closest excerpts of that kind, so it borrows how he reasons without pulling in his topics.
Files and folders whose names start with "_" are skipped.
"""
import json
import re
import sys

import numpy as np

import config
from llm import embed

REASONING_DIR = config.DATA_DIR / "reasoning"
_COMMENTS = re.compile(r"<!--.*?-->", re.DOTALL)


def read_kind(path) -> tuple[dict, list[str]] | None:
    text = _COMMENTS.sub("", path.read_text(encoding="utf-8", errors="ignore"))
    m = re.search(r"^asks:\s*(.+)$", text, re.MULTILINE)
    if not m:
        print(f"  skipped {path.name}: no 'asks:' line")
        return None
    title = re.search(r"^#\s*(.+)$", text, re.MULTILINE)
    body = text[m.end():]
    excerpts = [" ".join(p.split()) for p in body.split("\n\n") if p.strip()]
    kind = {"kind": path.stem, "title": title.group(1).strip() if title else path.stem,
            "asks": m.group(1).strip()}
    return kind, excerpts


def normalized(vectors: list[list[float]]) -> np.ndarray:
    mat = np.asarray(vectors, dtype=np.float32)
    return mat / (np.linalg.norm(mat, axis=1, keepdims=True) + 1e-9)


def main() -> None:
    files = sorted(p for p in REASONING_DIR.glob("*.md") if not p.name.startswith("_"))
    kinds, records = [], []
    for path in files:
        read = read_kind(path)
        if not read:
            continue
        kind, excerpts = read
        kinds.append(kind)
        records += [{"source": f"reasoning/{path.name}", "kind": kind["kind"], "part": i, "text": e}
                    for i, e in enumerate(excerpts)]
    if not records:
        sys.exit(f"No reasoning examples found in {REASONING_DIR}")
    print(f"{len(kinds)} kinds, {len(records)} excerpts. Embedding with {config.EMBED_MODEL}...")

    # Kinds are matched against the question, so embed their "asks" lines as queries.
    kind_vectors = normalized(embed([f"{k['title']}: {k['asks']}" for k in kinds], kind="query"))
    vectors = []
    for start in range(0, len(records), 16):  # small batches keep memory spikes low
        vectors += embed([r["text"] for r in records[start:start + 16]], kind="document")

    config.STORE_DIR.mkdir(exist_ok=True)
    np.save(config.STORE_DIR / "vectors.npy", normalized(vectors))
    np.save(config.STORE_DIR / "kinds.npy", kind_vectors)
    (config.STORE_DIR / "chunks.json").write_text(json.dumps(records, indent=1), encoding="utf-8")
    (config.STORE_DIR / "kinds.json").write_text(json.dumps(kinds, indent=1), encoding="utf-8")
    print(f"Saved to {config.STORE_DIR}")


if __name__ == "__main__":
    main()

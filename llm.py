"""Model calls. Plain HTTP only: Nova has no tools, no web access and no file writes.

Local mode talks to Ollama on 127.0.0.1. Hosted mode (fallback, not private)
talks to the Anthropic Messages API and is only used when explicitly selected.
"""
import json
import re
import threading
import time
from typing import Iterator

import requests

import config


def _clean_dashes(text: str) -> str:
    # the owner doesn't write with dashes as punctuation; models love them.
    for dash in ("—", "–"):
        text = text.replace(f" {dash} ", ", ").replace(f" {dash}", ",").replace(dash, ", ")
    return text.replace(" - ", ", ")


def strip_dashes(stream: Iterator[str]) -> Iterator[str]:
    # A dash and its spaces can arrive in separate tokens, so hold back the last
    # two characters until the next token shows what follows them.
    carry = ""
    for token in stream:
        text = _clean_dashes(carry + token)
        carry, out = text[-2:], text[:-2]
        if out:
            yield out
    if carry:
        yield _clean_dashes(carry)


def ollama_status() -> tuple[bool, list[str]]:
    try:
        r = requests.get(f"{config.OLLAMA_URL}/api/tags", timeout=3)
        r.raise_for_status()
        return True, [m["name"] for m in r.json().get("models", [])]
    except requests.RequestException:
        return False, []


def _gpu_option(model: str) -> dict:
    # NOVA_NUM_GPU set: force that many layers (0 = CPU). Otherwise put small models fully on
    # the GPU and let Ollama split bigger ones (like the 8B) between GPU and CPU.
    if config.NUM_GPU is not None:
        return {"num_gpu": config.NUM_GPU}
    if model.removesuffix(":latest") in config.CPU_MODELS:
        return {"num_gpu": 0}
    full = {m.removesuffix(":latest") for m in config.FULL_GPU_MODELS}
    return {"num_gpu": 99} if model.removesuffix(":latest") in full else {}


def _think_option(model: str) -> dict:
    return {"think": False} if model in config.NO_THINK_MODELS else {}


def embed(texts: list[str], kind: str) -> list[list[float]]:
    # nomic-embed-text expects task prefixes for best retrieval quality.
    prefix = "search_query: " if kind == "query" else "search_document: "
    r = requests.post(
        f"{config.OLLAMA_URL}/api/embed",
        json={
            "model": config.EMBED_MODEL,
            "input": [prefix + t for t in texts],
            "keep_alive": config.KEEP_ALIVE,
            "options": _gpu_option(config.EMBED_MODEL),
        },
        timeout=120,
    )
    r.raise_for_status()
    return r.json()["embeddings"]


def limit_sentences(stream: Iterator[str], max_sentences: int) -> Iterator[str]:
    # Small models ignore "be brief". Stop cleanly at the end of a sentence instead of
    # cutting mid-thought; closing the stream also stops generation in Ollama.
    count, prev = 0, ""
    try:
        for token in stream:
            for i, ch in enumerate(token):
                last, prev = prev, ch
                if ch in ".!?" and not (ch == "." and last == "."):  # "..." trails off, it doesn't end
                    nxt = token[i + 1:i + 2]
                    if nxt in ("", " ", "\n"):
                        count += 1
                        if count >= max_sentences:
                            yield token[:i + 1]
                            return
            yield token
    finally:
        stream.close()


_MADE_UP = re.compile(
    r"\bI(?:'ve| have) (?:been (?:in|through) (?:that|this|those|a similar|situations?)|seen|watched|"
    r"looked into|read (?:about|up)|heard|found|come across|been there|thought about (?:leaving|quitting|"
    r"starting|doing|moving))\b|\bI(?:'ve| have) had (?:some|a few|to|my (?:fair )?share|a lot|plenty)\b|"
    rf"\b{config.OWNER_RX} (?:always|often|usually|once|used to|told me|says|jokes|was|has been|grew up)\b|"
    r"\bI (?:once|used to)\b|\bI (?:ate|tasted|cooked|grew up)\b|\bwhen I was (?:a kid|young|little|growing up)\b|"
    r"^\s*Right\?\s*$",  # it opens with a bare "Right?" whatever the prompt says
    re.IGNORECASE,
)
# Template blanks the 3B leaves in prayers and letters ("Dear God, be with [Your Name]").
_PLACEHOLDER = re.compile(r"\[(?:your |their |his |her |the person'?s? )?(?:full )?name\]", re.IGNORECASE)
_SENTENCE_END = re.compile(r"(?<!\.)[.!?](?=\s)")
_COPY_WORDS = 7  # this many words in a row from the prompt counts as reading it out
_OWN_WORDS = 10  # a reply with fewer words of its own may keep Nova's stock lines


def _shingles(text: str) -> set[tuple[str, ...]]:
    words = re.findall(r"[a-z0-9']+", text.lower())
    return {tuple(words[i:i + _COPY_WORDS]) for i in range(len(words) - _COPY_WORDS + 1)}


# Sentences about the owner himself. Allowed: the facts of who made Nova and where it runs.
_ABOUT_HIM = re.compile(rf"\b{config.OWNER_RX}\b", re.IGNORECASE)
_ABOUT_HIM_OK = re.compile(rf"\b{config.OWNER_RX} (?:built|made|created|set up)\b|\b{config.OWNER_RX}'?s (?:laptop|phone|devices)\b",
                           re.IGNORECASE)


def _copy_source(prompt: str) -> str:
    """The parts of the prompt Nova must never read out: the owner's own words (HOW THE OWNER
    THINKS) and the example replies in the rules, which answer other questions (asked about
    electric cars, the 3B once gave the smartwatch example word for word)."""
    parts = []
    m = re.search(rf"^HOW {config.OWNER.upper()} THINKS \(.*?(?=\n\n[A-Z]{{4}}|\Z)", prompt, re.DOTALL | re.MULTILINE)
    if m:
        parts.append(m.group(0))
    m = re.search(r"^Examples of the right behavior.*?(?=\n\n[A-Z]{4}|\Z)", prompt, re.DOTALL | re.MULTILINE)
    if m:
        parts.append(m.group(0))
    return "\n".join(parts)


def drop_made_up(stream: Iterator[str], prompt: str = "") -> Iterator[str]:
    # Two things the 3B model does whatever the rules say, so they're removed in code, one
    # whole sentence at a time (text arrives a sentence at a time instead of a token at a time):
    # 1. Claimed experiences: "I've seen videos of them", "I've been in that situation".
    #    Nova has seen nothing.
    # 2. Lines read out word for word from the owner's reasoning examples (his real words).
    #    Only the HOW THE OWNER THINKS section is guarded this hard (see _copy_source).
    # 3. Claims about the owner's life ("I know the owner loves football"). Nova doesn't know
    #    his life and talks TO him, so any sentence about him goes, except who built Nova.
    # Lines copied from the rest of the prompt (Nova's own example lines, which have no life
    # details) are kept only in short replies. The start of the reply is held until it has
    # OWN_WORDS words of Nova's own: then stock lines are dropped from there on. If the reply
    # ends before that, everything is kept in order, so "What's your favorite song?" still
    # gets its highlife line, but an idea review doesn't lean on a stock line.
    seen = _shingles(_copy_source(prompt))
    stock = _shingles(prompt) - seen
    bad = lambda s: (_MADE_UP.search(s) or (_shingles(s) & seen)
                     or (_ABOUT_HIM.search(s) and not _ABOUT_HIM_OK.search(s)))
    buf, flushed, pending, own_words = "", False, [], 0

    def handle(sentence: str):
        """Returns text to send now, or None."""
        nonlocal flushed, own_words
        if bad(sentence):
            return None
        sentence = _PLACEHOLDER.sub("my friend", sentence)
        is_stock = bool(_shingles(sentence) & stock)
        if flushed:
            return None if is_stock else sentence
        pending.append((sentence, is_stock))
        if not is_stock:
            own_words += len(sentence.split())
        if own_words < _OWN_WORDS:
            return None
        flushed = True
        return "".join(s for s, st in pending if not st).lstrip()

    try:
        for token in stream:
            buf += token
            while m := _SENTENCE_END.search(buf):
                sentence, buf = buf[:m.end()], buf[m.end():]
                if out := handle(sentence):
                    yield out
        if buf.strip() and (out := handle(buf)):
            yield out
        if not flushed:
            if pending:  # a short reply: keep it all, stock lines included, in order
                yield "".join(s for s, _ in pending).lstrip()
            else:  # every sentence was dropped
                yield "Honestly, I'm not sure on that one. Tell me a bit more?"
    finally:
        stream.close()


def chat_local(system: str, messages: list[dict], model: str,
               max_sentences: int = config.MAX_SENTENCES, stats: dict | None = None,
               num_ctx: int = config.NUM_CTX, quotes_from: str | None = None,
               stop: threading.Event | None = None, max_tokens: int = config.MAX_REPLY_TOKENS,
               by_sentence: bool = False) -> Iterator[str]:
    """by_sentence: the same text, handed over in whole sentences (for the voice).
    stop: set it from another thread to end the reply early (he cut in).
    quotes_from: Bible study material. Quoting it is the point there, so the copy check is
    off, and instead any quotation that ISN'T in it is removed (bible.check_quotes)."""
    stream = _chat_local(system, messages, model, stats, num_ctx, stop, max_tokens)
    if quotes_from is not None:
        from bible import check_quotes  # counts sentences itself, so a verse isn't cut mid-quote
        return strip_dashes(drop_made_up(check_quotes(stream, quotes_from, max_sentences)))
    stream = limit_sentences(drop_made_up(stream, system), max_sentences)
    return _dashes_by_sentence(stream) if by_sentence else strip_dashes(stream)


def _dashes_by_sentence(stream: Iterator[str]) -> Iterator[str]:
    # strip_dashes holds back two characters until more text comes, so a finished sentence
    # waited for the next one before it could be voiced. drop_made_up already hands over whole
    # sentences, so each can go through it on its own: same result (test_laws.py), no wait.
    for text in stream:
        out = "".join(strip_dashes(iter([text])))
        if out:
            yield out


def chat_hosted(system: str, messages: list[dict],
                max_sentences: int = config.MAX_SENTENCES, quotes_from: str | None = None) -> Iterator[str]:
    stream = _chat_hosted(system, messages)
    if quotes_from is not None:
        from bible import check_quotes
        return strip_dashes(check_quotes(stream, quotes_from, max_sentences))
    return strip_dashes(limit_sentences(stream, max_sentences))


def _chat_local(system: str, messages: list[dict], model: str, stats: dict | None = None,
                num_ctx: int = config.NUM_CTX, stop: threading.Event | None = None,
                max_tokens: int = config.MAX_REPLY_TOKENS) -> Iterator[str]:
    t0 = time.perf_counter()
    r = requests.post(
        f"{config.OLLAMA_URL}/api/chat",
        json={
            "model": model,
            "messages": [{"role": "system", "content": system}] + messages,
            "stream": True,
            **_think_option(model),
            "keep_alive": config.KEEP_ALIVE,
            "options": {
                "num_ctx": num_ctx,
                "temperature": config.TEMPERATURE,
                "num_predict": max_tokens,
                **_gpu_option(model),
            },
        },
        stream=True,
        timeout=300,
    )
    r.raise_for_status()
    try:
        with r:  # closing the response tells Ollama to stop generating
            for line in r.iter_lines():
                if stop is not None and stop.is_set():
                    break
                if not line:
                    continue
                data = json.loads(line)
                if "error" in data:
                    raise RuntimeError(data["error"])
                if stats is not None:
                    stats.setdefault("first_token_s", time.perf_counter() - t0)
                yield data.get("message", {}).get("content", "")
                if data.get("done"):
                    if stats is not None:  # Ollama's own timings (only sent if the reply ran to the end)
                        stats.update({k: data.get(k, 0) for k in (
                            "load_duration", "prompt_eval_count", "prompt_eval_duration",
                            "eval_count", "eval_duration")})
                    break
    finally:
        if stats is not None:
            stats["gen_s"] = time.perf_counter() - t0


def _chat_hosted(system: str, messages: list[dict]) -> Iterator[str]:
    if not config.HOSTED_API_KEY:
        raise RuntimeError("Set ANTHROPIC_API_KEY to use the hosted fallback.")
    r = requests.post(
        "https://api.anthropic.com/v1/messages",
        headers={
            "x-api-key": config.HOSTED_API_KEY,
            "anthropic-version": "2023-06-01",
            "content-type": "application/json",
        },
        json={
            "model": config.HOSTED_MODEL,
            "max_tokens": 1024,
            "system": system,
            "messages": messages,
            "stream": True,
        },
        stream=True,
        timeout=120,
    )
    r.raise_for_status()
    with r:
        for line in r.iter_lines():
            if not line.startswith(b"data: "):
                continue
            event = json.loads(line[6:])
            if event.get("type") == "content_block_delta":
                yield event["delta"].get("text", "")

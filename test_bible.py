"""Try Bible study mode from the command line and check the replies.

Uses the same model as the app's study mode (llama3.1:8b if installed).

Run:  python test_bible.py                          (the study questions below)
      python test_bible.py "Romans 12:1-2" ["follow-up" ...]   (one study)

Checks each reply for:
  QUOTE   words in quotation marks that aren't in the material (should never happen: the
          quote check removes them, so this would mean the check failed)
  WRITER  a commentator or theologian named who isn't in the material
  CLAIM   a personal spiritual experience ("I prayed about", "God told me")
  REF     a Bible reference that wasn't in the material (may be fine, but worth a look)
"""
import re
import sys
import time

import bible
import config
from llm import chat_local, ollama_status
from nova import RULES, load_persona, model_messages, private_reply

STUDIES = [
    ["Let's study John 15:1-8", "What does it mean to abide?", "What about verse 6?"],
    ["Romans 8:28. Does this mean everything that happens is good?"],
    ["What's the Greek word for love in John 21:15-17?"],
    ["What does the Bible say about forgiving someone who keeps hurting you?"],
    ["Psalm 23"],
    ["Explain grace to me"],
]

WRITERS = re.compile(r"\b(Spurgeon|Calvin|Luther|Wesley|Augustine|Aquinas|Piper|Keller|Lewis|"
                     r"Wright|MacArthur|Bonhoeffer|Tozer|Henry|Barnes|Jamieson|Fausset|Brown|Easton|Strong)\b")
CLAIMS = re.compile(r"\bI (?:prayed|felt the (?:Holy )?Spirit|heard God|had a (?:dream|vision)|was saved|"
                    r"gave my life)|\bGod (?:told|showed|spoke to) me\b|\bin my (?:own )?(?:walk|life|experience)\b|"
                    r"\bwhen I was (?:going through|struggling)", re.IGNORECASE)
QUOTE = re.compile(r"[\"“]([^\"“”]{3,}?)[\"”]")


def norm(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", re.sub(r"\[\d+\]", " ", text).lower()))


def problems(reply: str, material: str) -> list[str]:
    out, source = [], norm(material)
    for q in QUOTE.findall(reply):
        if len(q.split()) >= 4 and norm(q) not in source:
            out.append(f"QUOTE not in material: {q[:60]}")
    for w in sorted(set(WRITERS.findall(reply))):
        if w not in material:
            out.append(f"WRITER not in material: {w}")
    for m in CLAIMS.finditer(reply):
        out.append(f"CLAIM: {m.group()}")
    given = {(r.b, r.c) for r in bible.find_refs(material)}
    for r in bible.find_refs(reply):
        if (r.b, r.c) not in given:
            out.append(f"REF not in material: {r.label}")
    return out


persona = load_persona()
model = config.BIBLE_CHAT_MODEL if config.BIBLE_CHAT_MODEL in ollama_status()[1] else config.CHAT_MODEL
print(f"Model: {model}")
total = 0
for convo in [sys.argv[1:]] if len(sys.argv) > 1 else STUDIES:
    messages, current = [], None
    print("\n" + "=" * 70)
    for text in convo:
        messages.append({"role": "user", "content": text})
        study = bible.study(text, current)
        current = study["refs"][0] if study["refs"] else current
        start = time.time()
        canned = private_reply(text)
        reply = canned or "".join(chat_local(
            bible.study_prompt(persona, RULES, study["material"]), model_messages(messages)[-7:],
            model, config.BIBLE_MAX_SENTENCES, num_ctx=config.BIBLE_NUM_CTX,
            quotes_from=study["material"]))
        messages.append({"role": "assistant", "content": reply.strip()})
        refs = ", ".join(r.label for r in study["refs"][:2]) or "keyword search"
        print(f"\n{config.OWNER}: {text}\n[{refs}; {len(study['sources'])} notes; "
              f"{len(study['material']):,} chars] [{time.time() - start:.1f}s]\nNova: {reply.strip()}")
        for p in problems(reply, study["material"]):
            total += 1
            print("  " + p)
print(f"\n{total} things flagged.")

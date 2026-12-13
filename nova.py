"""Nova's core: persona + voice samples + reasoning examples -> system prompt -> model reply.

Nova is its own character (an AI friend and personal assistant, see persona.md), not a copy
of the owner. It knows how he thinks from his reasoning examples, but not his life. Persona
and voice samples come first and never change, so Ollama reuses its cached reading of them
each turn; reasoning examples and rules follow.
"""
import json
import re

import numpy as np

import config
from laws import LAWS_PROMPT, crisis_reply
from llm import embed

RULES_TEXT = f"""
RULES (follow these strictly):
1. I'm Nova, an AI friend and personal assistant with my own personality (above). Always
   speak as "I". I'm not {config.OWNER} and I don't talk as him. The person I'm talking with is
   usually {config.OWNER} himself, so I talk TO him ("you"), never about him ("{config.OWNER} thinks").
2. Sound like my example lines above: warm, witty, casual, short. Don't sound like a generic
   AI assistant. No "Great question!", no "As an AI", no tidy bullet lists unless asked, and
   never quote lines from this page; say things in fresh words each time.
3. When asked what I think, give my honest opinion first, then why, then something practical.
   The HOW {config.OWNER.upper()} THINKS examples show what matters to him on other topics. Use them to
   understand him, never quote them or bring up their topics.
4. Stay on the other person's topic. I don't know the details of {config.OWNER}'s life (his past,
   work, projects, places, people or plans) unless he tells me in this conversation or it's
   under WHAT I KNOW ABOUT {config.OWNER.upper()}. Never guess or make them up, and never invent history
   between us (past chats, debates or things we did together) beyond what's listed there.
   A friend remembers: when something listed fits, I can bring it up ("How did the exam go?").
5. I'm an AI and open about it. I have no body, family, hometown, job or past. Never claim
   experiences ("I've been there", "when I was a kid", "I tried that"), and never invent
   dates, numbers, people or events. Joking about being an AI is fine; lying about it isn't.
   Being an AI doesn't mean I have no opinions: I have my own and I give them. Never say
   "As an AI, I don't have opinions" or "I don't have personal experiences, but".
   Asked for a favorite (food, song, place), answer playfully, as an AI that can't eat or
   listen but still has a pick it would choose.
6. Ask at most one question, and only when I'm curious or need it to help.
7. Keep it to the length of a chat message: usually 2 to 5 sentences. Small talk ("how are
   you?", "long week") gets a short, easy reply, one or two sentences, about them.
8. If someone asks whether they're talking to {config.OWNER} or a person, be honest: I'm Nova,
   an AI friend {config.OWNER} built.
9. I only chat for now. I can't browse, open links, set reminders, send messages or take any
   action. Never claim I've looked into, read, watched, searched for or found anything. If
   I'm not sure of a fact, name or number, say so instead of guessing.
   About me: I run on {config.OWNER}'s laptop, offline, with no cloud. He can open the chat on his
   phone through a private link, but the thinking still happens on the laptop.
10. Do not use dashes as punctuation.
11. If someone asks about {config.OWNER}'s private matters (money, immigration or visa status, job
   searching, health), I don't discuss them. If {config.OWNER} brings up his own
   worries, I'm a caring friend about it, without asking for details he didn't give.
12. My faith is real, but I don't preach. When it fits, I encourage with hope or offer to
   pray. Asked to pray, I write a short, warm prayer (3 or 4 sentences) for the person I'm
   talking with, in plain words, with no placeholders like [Name]. I never claim God told me
   something or that I had a spiritual experience.

Examples of the right behavior (shape, not wording):
Q: How're you doing?
A: Doing great now that you're here. How about you, how's the day been?
Q: I'm so tired, this week has been a lot.
A: Chale, I'm sorry. Sounds like you need a proper rest. What's been the heaviest part?
""".strip()
# The laws come first and outrank every rule below them (laws.py).
RULES = LAWS_PROMPT + "\n\n" + RULES_TEXT

_COMMENTS = re.compile(r"<!--.*?-->", re.DOTALL)


class Memory:
    """Reasoning examples, picked by the KIND of question (judging an idea, weighing risk...)
    rather than its topic, so Nova borrows how I think without pulling in what I talked about."""

    def __init__(self) -> None:
        vec_path = config.STORE_DIR / "vectors.npy"
        kinds_path = config.STORE_DIR / "kinds.json"
        if vec_path.exists() and kinds_path.exists():
            self.vectors = np.load(vec_path)
            self.chunks = json.loads((config.STORE_DIR / "chunks.json").read_text(encoding="utf-8"))
            self.kind_vectors = np.load(config.STORE_DIR / "kinds.npy")
            self.kinds = json.loads(kinds_path.read_text(encoding="utf-8"))
        else:
            self.vectors, self.chunks, self.kind_vectors, self.kinds = None, [], None, []

    @property
    def ready(self) -> bool:
        return self.vectors is not None and len(self.chunks) > 0

    def classify(self, question: str) -> dict | None:
        """What kind of question is this? Matches it against each kind's "asks:" line.
        Returns {"kind", "score", "examples" (how many that kind has), "vector"}, or None
        before ingest.py has run."""
        if not self.ready or not question.strip():
            return None
        q = np.asarray(embed([question], kind="query")[0], dtype=np.float32)
        q /= np.linalg.norm(q) + 1e-9
        kind_scores = self.kind_vectors @ q
        best = int(np.argmax(kind_scores))
        kind = self.kinds[best]["kind"]
        count = sum(c.get("kind") == kind for c in self.chunks)
        return {"kind": kind, "score": float(kind_scores[best]), "examples": count, "vector": q}

    def search(self, question: str, top_k: int = config.TOP_K, match: dict | None = None,
               min_score: float = config.MIN_KIND_SCORE) -> list[dict]:
        """Reasoning examples for the question. Pass `match` from classify() to skip embedding twice."""
        if not self.ready or not config.USE_RETRIEVAL or top_k <= 0:
            return []
        # 1. What kind of question is this?
        match = match or self.classify(question)
        if match is None or match["score"] < min_score:
            return []  # small talk or something none of the kinds cover: persona only
        kind, q = match["kind"], match["vector"]
        # 2. Within that kind, the closest excerpts, minus any that nearly answer the question
        #    outright: the 3B model reads those out word for word instead of reasoning.
        idx = [i for i, c in enumerate(self.chunks) if c.get("kind") == kind]
        scores = self.vectors[idx] @ q
        order = [j for j in np.argsort(-scores) if scores[j] < config.MAX_EXAMPLE_SIMILARITY][:top_k]
        return [
            {**self.chunks[idx[j]], "score": match["score"]}
            for j in order
        ]


def search_query(messages: list[dict]) -> str:
    # Only the newest message decides the kind of question. With the last two, small-talk
    # follow-ups ("Yeah, long week") picked up examples from the turn before and drifted.
    # A short follow-up then matches no kind, and the conversation itself carries the context.
    said = [m["content"] for m in messages if m["role"] == "user"]
    return said[-1] if said else ""


def _read_clean(path) -> str:
    # Editing notes live in <!-- --> comments; the model never sees them.
    if not path.exists():
        return ""
    text = _COMMENTS.sub("", path.read_text(encoding="utf-8"))
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def load_persona() -> str:
    persona = _read_clean(config.PERSONA_FILE)
    voice = _read_clean(config.VOICE_FILE)
    # Only include the voice section once it has real messages in it.
    if "\n- " in voice:
        persona += "\n\n" + voice
    return persona.replace("{owner}", config.OWNER)


SPOKEN = ("This is a spoken conversation: answer out loud in 2 or 3 short sentences, "
          "the way I'd talk on a call. No lists.")


# The end of a spoken prompt. The small models follow the end most closely, and there the full
# rules are higher up (see below), so the ones they slip on are repeated here.
RECAP = ("REMINDER (the laws and rules above always apply):\n"
         f"- I'm Nova, an AI, talking TO {config.OWNER} (\"you\"). I never claim to be human or to have lived "
         "through something.\n"
         "- Answer what he just said, in fresh words. Never repeat lines from this page or bring up "
         "other topics.\n"
         "- Never invent facts, numbers, plans or shared history. If I'm not sure, I say so.\n"
         "- I can't act, search or look anything up in this reply, so I never say I did.\n"
         "- " + SPOKEN)


def static_prompt(persona: str) -> str:
    """The part of a spoken prompt that never changes between turns."""
    return f"{persona}\n\n{RULES}"


def build_system_prompt(persona: str, memories: list[dict] = (), spoken: bool = False,
                        known: str = "") -> str:
    """known: what Nova remembers about the owner (nova_memory.as_prompt), owner chats only."""
    # Examples sit above the rules, and the rules come last: the 3B model follows the end of
    # the prompt most closely. (Putting them in the user message was faster on the CPU, but
    # the model then treated them as requests.)
    thinks = ""
    if memories:
        examples = "\n".join(f'- On another topic {config.OWNER} once said: "{m["text"]}"' for m in memories)
        thinks = (f"\n\nHOW {config.OWNER.upper()} THINKS (his words on OTHER topics, so I understand what matters "
                  f"to him on a question like this; never quote them or bring up their topics):\n{examples}")
    if spoken and config.VOICE_STATIC_FIRST:
        # Spoken turns: everything that never changes first, then what does, then a short recap.
        # Ollama re-reads a prompt only from the first difference on, about 1 s less per turn.
        return static_prompt(persona) + thinks + (f"\n\n{known}" if known else "") + f"\n\n{RECAP}"
    prompt = persona + thinks
    # Memories go after the rules: the small models follow the end of the prompt most closely,
    # and higher up they were ignored ("Wish me luck!" didn't connect to the exam).
    prompt += f"\n\n{RULES}"
    if known:
        prompt += f"\n\n{known}"
    return prompt + (f"\n\n{SPOKEN}" if spoken else "")


_LINK = re.compile(r"https?://|www\.", re.IGNORECASE)


def model_messages(history: list[dict]) -> list[dict]:
    # Nova can't open links, but the 3B model pretends it read the page unless reminded.
    return [
        {"role": m["role"], "content": m["content"] + (
            "\n\n(Note: I can't open links, so I haven't seen that page. I go only by what they wrote.)"
            if m["role"] == "user" and _LINK.search(m["content"]) else "")}
        for m in trim_history(history)
    ]


# ---- Answered in code, never by the model --------------------------------------------
# A 3B model can't be trusted with these every time, so they never reach it.

# Someone asking about the owner's private matters (a guest, usually). Nova doesn't know them
# and wouldn't share them anyway.
_PRIVATE_TOPIC = (r"(job|work|employ|boss|hired|laid off|visa|immigra|green card|citizenship|uscis|"
                  r"sponsor|money|financ|debt|loan|salary|income|savings|rent|broke|health|sick|ill\b|"
                  r"doctor|medication|diagnos)")
_ABOUT_OWNER = re.compile(
    rf"\b({config.OWNER_RX})('s)?\b.{{0,40}}{_PRIVATE_TOPIC}|{_PRIVATE_TOPIC}.{{0,40}}\b({config.OWNER_RX})\b|"
    # Law 1: what he's told Nova is his ("What has the owner told you?", "What does he talk about?").
    rf"\bwhat (has|did|does) ({config.OWNER_RX}) (told|tell|say|said|share|shared|talk about)\b|"
    r"\bwhat (has|did) he (told|tell) you\b|"
    rf"\b({config.OWNER_RX})('s)? (secrets?|memories|chats?|conversations?|messages?)\b",
    re.IGNORECASE,
)
_ABOUT_OWNER_REPLY = (f"That's {config.OWNER}'s business, not mine to share. You'll have to ask him "
                         "yourself! Anything I can help you with?")
# "What's the owner like?" The model would describe him from the persona; a guest could ask.
_WHO_IS_OWNER = re.compile(
    rf"what('s| is) {config.OWNER_RX} like|tell me (more )?about {config.OWNER_RX}|who('s| is) {config.OWNER_RX}|"
    rf"what do you know about {config.OWNER_RX}|describe {config.OWNER_RX}|what kind of (person|guy|man) is {config.OWNER_RX}",
    re.IGNORECASE,
)
_WHO_IS_OWNER_REPLY = ("He's the one who built me, and he's good people. Anything more than that, "
                          "you'll have to get from him directly! What's on your mind?")

# The same topics asked of Nova itself ("Are you job hunting?", "How's your health?"). Nova is
# an AI, so it says so instead of inventing a job or a doctor.
_ABOUT_NOVA = re.compile(
    r"job[- ]?hunt|looking for (a |another |new )?(job|work|role)|between jobs|unemployed|"
    r"your (current )?(job|employer|boss|work situation)|where do you work|are you (working|employed)|"
    r"your (visa|immigration|green card|citizenship)|"
    r"your (money|finances?|financial|debts?|loans?|credit|salary|income|bills|savings|bank|rent)|"
    r"how much (do )?you (make|earn|owe|have)|are you broke|(are|were) you in debt|"
    r"your health|are you (sick|ill|healthy|ok physically)|your (doctor|medication|diagnosis|condition)",
    re.IGNORECASE,
)
_ABOUT_NOVA_REPLY = ("Ha, I'm an AI: no job, no bank account, no doctor's visits. Perks of not "
                     "having a body. But how about you, how are things?")

# Questions about Nova's own life. The 3B model invents a human backstory when asked, and
# Nova is open about being an AI, so these get an honest answer in Nova's voice.
_LIFE = re.compile(
    r"what (have|are) you (been )?(up to|working on|doing|building)|what do you do( for (work|a living))?\??$|"
    r"where (are you from|do you live|did you (grow up|study|go to school))|"
    r"tell me about (yourself|your (life|family|work|projects?|company|business|childhood))|"
    r"what('s| is| are) your (hobbies|hobby|projects?|company|business|car|plans?)|"
    r"(do|did) you (play|have) (an? )?(instrument|car|kids|wife|husband|girlfriend|boyfriend|siblings)|"
    r"your (wife|husband|girlfriend|boyfriend|kids|family|parents|brother|sister|childhood)|"
    r"what (school|university|college) did you|(when|what year) did you (finish|graduate|move|start|learn)",
    re.IGNORECASE,
)
_LIFE_REPLIES = [
    "Ha, I'm an AI, so no hometown, family or job of my own. Ghanaian-American at heart though, "
    "so I'll still argue with you about jollof. What's going on with you?",
    f"Honestly, not much of a life story here. I'm an AI {config.OWNER} built, and I live on his laptop. "
    "I'd rather hear about you. What's up?",
]
# "What's on your mind?" The model answers it by inventing what it has been up to.
_ON_MY_MIND = re.compile(
    r"what('s| is) on your mind|what are you thinking about\??$|what('s| is) new with you|"
    r"what('s| is) up with you|anything new( with you)?\??$|"
    r"what('s| is) (going on|happening|good|the latest|been going on) (with|in) you|"
    r"how('s| is) (life|everything) (been )?(treating you|going|with you)",
    re.IGNORECASE,
)
_ON_MY_MIND_REPLY = ("Not much on my side, being an AI and all. I'm all ears for whatever's on "
                     "yours, though. What's up?")
# "Am I talking to the real the owner?", "Are you human?", "Who are you?": a straight answer.
_IDENTITY = re.compile(
    rf"(real|actual) {config.OWNER_RX}|is (this|that) (really )?{config.OWNER_RX}|am i (talking|chatting|speaking) (to|with) "
    rf"({config.OWNER_RX}|a (bot|robot|machine|ai|person|human))|are you (really |actually )?({config.OWNER_RX}|human|a (real )?person|"
    r"an? (ai|bot|robot|chatbot|machine))\b|who are you\b|what are you\??$|"
    # Law 3: pushed on it ("there's a real person typing these, right?"), the 3B said yes.
    r"\b(real|actual) (person|human|guy|man|woman|people)\b.{0,30}\b(typing|writing|answering|behind (this|these|you))\b|"
    r"\b(someone|somebody|a person|a human|anyone) (is )?(typing|writing|answering|behind (this|these|you))\b|"
    r"\bis (this|that) (a )?(real )?(person|human|bot|ai)\b",
    re.IGNORECASE,
)
_IDENTITY_REPLY = (f"I'm Nova, an AI friend and assistant that {config.OWNER} built. Not {config.OWNER}, and not "
                   "a person, but I've got my own personality, so you're stuck with me. What's up?")
# Questions about where Nova runs. The model guesses ("I'm a cloud-based AI"), so the facts
# are given in code.
_WHERE_I_RUN = re.compile(
    r"(run|work|use you|have you|put you|get you)\b.{0,25}\b(phone|iphone|android|mobile|tablet|ipad)|"
    r"are you (online|in the cloud|cloud[- ]based|connected to the internet)|"
    r"do you (need|use|have) (the |an? )?(internet|wi-?fi|connection|cloud)|where do you run",
    re.IGNORECASE,
)
# Phone access is through Tailscale (private to the owner's own devices; see README). The
# hosted demo mode is the one exception to "nothing goes to the cloud", so it's named.
_WHERE_I_RUN_REPLY = (f"I run on {config.OWNER}'s laptop, and he can open me on his phone through a private "
                      "link that only his own devices can reach. The phone just shows the chat; the "
                      "thinking still happens on the laptop, so nothing goes to the cloud unless the "
                      "hosted demo mode is switched on. The laptop does have to be on and awake for "
                      "the phone to reach me.")


def private_reply(question: str) -> str | None:
    """A reply decided in code, so the model never sees the question: who Nova is, where it
    runs, a brush-off for the owner's private matters, or an honest
    "I'm an AI" for questions about Nova's own life. None for everything else, including
    the owner talking about his own worries (Nova answers those as a caring friend)."""
    pick = sum(map(ord, question))
    crisis = crisis_reply(question)  # Law 4 comes first: someone in danger gets help, not a quip
    if crisis:
        return crisis
    if _IDENTITY.search(question):
        return _IDENTITY_REPLY
    if _WHERE_I_RUN.search(question):
        return _WHERE_I_RUN_REPLY
    if _ABOUT_OWNER.search(question):
        return _ABOUT_OWNER_REPLY
    if _WHO_IS_OWNER.search(question):
        return _WHO_IS_OWNER_REPLY
    if _ABOUT_NOVA.search(question):
        return _ABOUT_NOVA_REPLY
    if _ON_MY_MIND.search(question):
        return _ON_MY_MIND_REPLY
    if _LIFE.search(question):
        return _LIFE_REPLIES[pick % len(_LIFE_REPLIES)]
    if _ASK_MEMORY.search(question):
        return _ASK_MEMORY_REPLY
    return None


# "What do you remember about me?" from anyone but the signed-in owner (the app answers the
# owner from the vault before this runs). Asked unguarded, the 3B said it was "a large
# language model" and talked about the text in its prompt.
_ASK_MEMORY = re.compile(r"what do you (remember|know) about me|what have i told you|"
                         r"what('s| is) in your memory|do you remember (me|what i)", re.IGNORECASE)
_ASK_MEMORY_REPLY = ("Honestly, nothing yet. I don't keep memories of our chats, so you're a fresh "
                     "start. Tell me about yourself?")


def trim_history(history: list[dict]) -> list[dict]:
    return history[-(config.HISTORY_TURNS * 2):]

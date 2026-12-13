"""Picks the model for each message: the 3B for small talk and voice, Gemma for real thinking.

Same idea as "use only as much brain as the question needs". It costs almost nothing: the
kind-of-question score comes from the embedding Nova already makes to pick reasoning examples.

  fast  small talk, thanks, jokes, quick facts, and every spoken turn (voice conversations
        need replies in a few seconds)
  deep  a question that asks for judgment or matches one of the reasoning kinds (judging an
        idea, weighing risk, money, hard times...), a long message, or a short follow-up
        ("why?", "what about the risks?") inside a deep thread

Switching models is slow (both don't fit in the 4 GB GPU together): about 8 s to load Gemma,
about 6 s to load the 3B (measured Dec 11; the 8B used until then took 15 to 20 s). So short follow-ups and small talk stay on the model the
thread is already using instead of bouncing back and forth.
"""
import re

import config

# Clear small talk: never worth the slow model, whatever the kind score says.
SMALL_TALK = re.compile(
    r"^\W*(h(i|ey|ello)|yo|sup|good (morning|afternoon|evening|night)|thanks?( you)?|thank u|ty|"
    r"ok(ay)?|cool|nice|lol|haha+|great|awesome|bye|see you|gn|gm|can'?t complain|not bad|"
    r"i'?m (good|fine|okay)|tell me a joke|make me laugh)\b",
    re.IGNORECASE,
)
# Phrases that ask for judgment even when the kind score is borderline.
THINKING = re.compile(
    r"\b(should i|what do you think|would you|is it worth|worth it|pros and cons|advice|"
    r"help me (decide|think)|how would you|what would you|which (one|option) should|"
    r"is (this|it) a good idea|am i (wrong|right)|do you think)\b",
    re.IGNORECASE,
)


SMALL_TALK_WHY = "small talk"


def keeps_thread(why: str, spoken: bool) -> bool:
    """Whether this reply's tier should carry over to the next message. A voice turn or a
    "thanks" in the middle of a deep thread shouldn't pull the next "why?" down to the 3B."""
    return not spoken and why != SMALL_TALK_WHY


def route(question: str, match: dict | None, spoken: bool = False, last: str | None = None,
          with_examples: bool = False) -> tuple[str, str]:
    """Returns ("fast" | "deep", why). `match` is Memory.classify()'s result; `last` is the
    tier of the previous reply in this conversation; `with_examples` is whether reasoning
    examples go into the prompt."""
    words = len(question.split())
    score = match["score"] if match else 0.0
    if spoken:
        return "fast", "spoken turn, kept quick"
    if SMALL_TALK.match(question) and words <= 8:
        # Mid-thread, the deep model answers a "thanks" at once. Dropping to the 3B would cost
        # a reload now and another for the next real question.
        if last == "deep":
            return "deep", "small talk in a deep thread, no need to switch models"
        return "fast", SMALL_TALK_WHY
    # The 8B leaned hard on a kind's only example: on hard-times questions it copied the one
    # excerpt until the copy filter left "I mean, think about it." The 3B handles them fine.
    if with_examples and match and match["examples"] < config.ROUTER_MIN_EXAMPLES:
        return "fast", f"only {match['examples']} example of {match['kind']}, the 3B handles it better"
    if THINKING.search(question):
        return "deep", "asks for judgment"
    if score >= config.ROUTER_DEEP_SCORE and words >= config.ROUTER_MIN_WORDS:
        return "deep", f"reasoning question ({match['kind']}, {score:.2f})"
    if words >= config.ROUTER_LONG_WORDS:
        return "deep", f"long message ({words} words)"
    if last == "deep":
        return "deep", "follow-up in a deep thread"
    return "fast", f"quick question ({score:.2f})"


def model_for(tier: str, installed: list[str]) -> str:
    """The model for a tier, falling back to the fast one if the deep model isn't installed."""
    if tier == "deep" and config.DEEP_MODEL in installed:
        return config.DEEP_MODEL
    return config.CHAT_MODEL

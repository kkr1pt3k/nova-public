"""Nova chat UI.  Run:  streamlit run app.py

Guests see only the chat. Owner-only tools appear after unlocking with the owner PIN at
http://localhost:8501/?owner. The PIN is checked here on the server and the owner tools
never pass through the language model, so Nova can't mention them.
"""
import base64
import hashlib
import logging
import threading
import time
from concurrent.futures import ThreadPoolExecutor, wait
from datetime import date, datetime

import streamlit as st
import streamlit.components.v1 as components

import bible
import chatlog
import config
import nova_memory as nm
import owner
import router
import reminders
import websearch
from laws import Action, Denied, Gate, crisis_reply
from llm import chat_hosted, chat_local, ollama_status
from nova import RULES, Memory, build_system_prompt, load_persona, model_messages, private_reply, search_query

st.set_page_config(page_title="Nova", page_icon="🕊️", layout="centered")

# Hands-free voice control: listens, detects pauses, sends speech, plays the reply, listens again.
voice_conversation = components.declare_component("nova_voice", path=str(config.ROOT / "voice_ui"))

log = logging.getLogger("nova")
if not log.handlers:  # Streamlit reruns this file; add the console handler only once
    _h = logging.StreamHandler()
    _h.setFormatter(logging.Formatter("%(asctime)s nova | %(message)s", "%H:%M:%S"))
    log.addHandler(_h)
    log.setLevel(logging.INFO)
    log.propagate = False


class Timeline:
    """Live processing log: each step shows in a status box and in the server console."""

    def __init__(self, box) -> None:
        self.box, self.t0, self.lines = box, time.perf_counter(), []

    def note(self, text: str) -> str:
        """Log a step without drawing it (safe from a background thread)."""
        line = f"`{time.perf_counter() - self.t0:5.1f}s` {text}"
        self.lines.append(line)
        log.info("%5.1fs %s", time.perf_counter() - self.t0, text.replace("**", ""))
        return line

    def step(self, text: str) -> None:
        line = self.note(text)
        if self.box is not None:
            with self.box:
                st.markdown(line)

    def total(self) -> float:
        return time.perf_counter() - self.t0

    def watch(self, stream):
        """Pass model tokens through, logging when the first one arrives and the speed."""
        start, first, n = time.perf_counter(), None, 0
        for token in stream:
            if first is None:
                first = time.perf_counter()
                self.step(f"First words after **{first - start:.1f}s** (model reading the prompt)")
            n += 1
            yield token
        if first is not None:
            took = time.perf_counter() - first
            self.step(f"Wrote {n} tokens in **{took:.1f}s** ({n / max(took, 0.01):.1f} tokens/s)")


@st.cache_resource
def get_memory() -> Memory:
    return Memory()


@st.cache_resource(show_spinner="Loading speech recognition...")
def get_ears():
    from voice import shared_ears
    return shared_ears()


@st.cache_resource(show_spinner="Loading Nova's voice...")
def get_mouth():
    from voice import shared_mouth
    return shared_mouth()


@st.cache_resource(show_spinner=False)
def start_warm_up() -> None:
    import warmup
    warmup.start()


if config.WARM_UP:
    start_warm_up()  # once per server, in the background


# ---- Owner session ------------------------------------------------------------------

def lock_owner() -> None:
    nm.idle()  # anything still waiting to be remembered is saved now
    for k in [k for k in st.session_state if k.startswith("owner_")]:
        del st.session_state[k]


def owner_unlocked() -> bool:
    if "owner_key" not in st.session_state:
        return False
    if time.time() - st.session_state.owner_seen > config.OWNER_IDLE_LOCK_MIN * 60:
        lock_owner()
        return False
    st.session_state.owner_seen = time.time()
    return True


def save_vault() -> None:
    # The lock keeps this from overlapping a background memory save (nova_memory.py).
    with nm.LOCK:
        owner.save(st.session_state.owner_key, st.session_state.owner_salt, st.session_state.owner_data)


def owner_sign_in() -> None:
    # Only rendered when the URL has ?owner. Deliberately says nothing about what it unlocks.
    if not owner.vault_exists():
        st.info("Run `python owner_setup.py` first.")
        return
    with st.form("owner_pin", clear_on_submit=True):
        pin = st.text_input("PIN", type="password")
        if st.form_submit_button("Unlock") and pin:
            try:
                key, salt, data = owner.unlock(pin)
            except owner.WrongPin:
                st.error("Wrong PIN.")
            except owner.LockedOut as e:
                st.error(str(e))
            else:
                st.session_state.update(owner_key=key, owner_salt=salt, owner_data=data, owner_seen=time.time())
                st.rerun()


def render_memory_panel() -> None:
    """Owner only: what Nova remembers about the owner, with an off switch and delete buttons."""
    data = st.session_state.owner_data
    done = st.session_state.get("owner_mem_last") or {}
    if done.get("texts") and not done.get("shown"):  # the last message's memories, saved in the background
        done["shown"] = True
        st.toast("Nova will remember: " + "; ".join(nm.to_you(t) for t in done["texts"]))
    with nm.LOCK:
        items = list(nm.facts(data))
    # The key keeps it open when the count in the label changes (without one it snapped shut).
    with st.expander(f"What Nova remembers ({len(items)})", key="owner_mem_panel"):
        on = st.toggle("Remember new things", value=nm.enabled(data), key="owner_mem_toggle",
                       help="Things you tell Nova about your life, kept in the encrypted vault on "
                            "this laptop. Only while you're signed in; never in guest chats or hosted mode.")
        if on != nm.enabled(data):
            nm.set_enabled(data, on)
            save_vault()
        if not items:
            st.caption("Nothing yet. Tell Nova what's going on in your life.")
        for m in reversed(items[-30:]):
            left, right = st.columns([4, 1], vertical_alignment="center")
            left.markdown(f"{nm.friendly(nm.to_you(m['text']))}  \n:gray[learned {m['added']}]")
            # An icon, not a "✕" label: the sidebar column is too narrow and cut the text off.
            if right.button("", icon=":material/delete:", type="tertiary",
                            key=f"owner_mem_del_{m['id']}", help="Forget this"):
                with nm.LOCK:
                    nm.forget(data, [m["id"]])
                    save_vault()
                st.rerun()
        if len(items) > 30:
            st.caption(f"Showing the newest 30 of {len(items)}.")
        if items:
            sure = st.checkbox("Yes, forget everything", key="owner_mem_sure")
            if st.button("Forget everything", disabled=not sure):
                with nm.LOCK:
                    nm.forget_all(data)
                    save_vault()
                st.session_state.pop("owner_mem_sure", None)
                st.rerun()


# ---- Sidebar ------------------------------------------------------------------------

ollama_up, local_models = ollama_status()
AUTO = "Auto (picks per message)"
memory = get_memory()
is_owner = owner_unlocked()

with st.sidebar:
    st.title("Nova")
    st.caption("A local AI friend and assistant")

    if is_owner:
        if st.button("Lock owner tools"):
            lock_owner()
            st.rerun()
        # Filled in at the end of the script, after this turn's chat has run: drawn here, the
        # count lagged a step behind "Forget that" and the background save.
        memory_slot = st.container()
        # Skills: off until the owner switches them on (law 2). Saved in the vault.
        settings = st.session_state.owner_data.setdefault("settings", {})
        skills = set(settings.get("skills", []))
        search_on = st.toggle(
            "Web search skill", value="search" in skills, key="owner_skill_search",
            help="Say \"search for...\" or \"look up...\". Nova shows the exact words it would send and "
                 "searches only when you tap Search. Only those words leave the laptop: no memories, no "
                 "chat. Nova reads the search snippets, never the pages.")
        if search_on != ("search" in skills):
            skills.symmetric_difference_update({"search"})
            settings["skills"] = sorted(skills)
            save_vault()
        remind_on = st.toggle(
            "Reminders skill", value="reminders" in skills, key="owner_skill_reminders",
            help="Say \"remind me to... at 5pm\" (or \"in 20 minutes\", \"tomorrow morning\"). Nova shows "
                 "what and when, and saves it only when you tap Set. Reminders stay in the encrypted vault. "
                 "They pop up while Nova is open and unlocked; if you weren't there, Nova opens your next chat with them.")
        if remind_on != ("reminders" in skills):
            skills.symmetric_difference_update({"reminders"})
            settings["skills"] = sorted(skills)
            save_vault()
        reminders_slot = st.container()  # filled at the end of the script, like the memory panel
        st.divider()

    study_mode = st.toggle(
        "Bible study", value=False, disabled=not bible.available(),
        help=("Study a passage together. Verses, commentaries and word meanings come from the "
              "Bibles saved on this laptop, so it works offline and never quotes from memory."
              if bible.available() else "Run `python setup_bible.py` once to download the Bibles."))
    shown = config.BIBLE_SHOWN
    if study_mode:
        shown = st.multiselect("Translations shown", config.BIBLE_TRANSLATIONS,
                               default=config.BIBLE_SHOWN) or config.BIBLE_SHOWN[:1]

    mode = st.radio(
        "Model",
        ["Local (private)", "Hosted (NOT private)"],
        index=0,
        help="Local runs on this laptop through Ollama. Hosted sends your messages, the "
             "persona and reasoning examples to an external API. Demo fallback only.",
    )
    hosted = mode.startswith("Hosted")

    if hosted:
        st.error("Hosted mode: your messages, the persona and examples leave this machine.")
        model = config.HOSTED_MODEL
    else:
        chat_models = [m for m in local_models if "embed" not in m] or [config.CHAT_MODEL]
        # Bible study defaults to the 8B model if it's installed: it follows the commentaries
        # and gets Greek and Hebrew right far more often, at 10 to 40 s a reply instead of ~5 s.
        want = config.BIBLE_CHAT_MODEL if study_mode and config.BIBLE_CHAT_MODEL in chat_models else config.CHAT_MODEL
        default = chat_models.index(want) if want in chat_models else 0
        # Chat offers "Auto": the 3B for small talk, Gemma for real reasoning (router.py).
        # Study mode always wants the 8B, so it has no Auto.
        auto_ok = not study_mode and config.DEEP_MODEL in chat_models and config.CHAT_MODEL in chat_models
        options = ([AUTO] if auto_ok else []) + chat_models
        model = st.selectbox("Local model", options, index=0 if auto_ok else default,
                             key="model_study" if study_mode else "model_chat",
                             help=(f"Auto uses {config.CHAT_MODEL} for small talk and quick questions "
                                   f"and {config.DEEP_MODEL} for real reasoning questions. Replies take 1 to 3 s, "
                                   "plus 6 to 8 s when it has to switch. Voice turns always use the first one." if auto_ok else None))
        if ollama_up:
            st.success("Ollama running. Everything stays on this machine.")
        else:
            st.error("Ollama is not running. Start the Ollama app, then refresh.")

    from voice import kokoro_available
    voice_ready = kokoro_available() or config.PIPER_VOICE.exists()
    speak = st.toggle("Speak replies", value=voice_ready, disabled=not voice_ready,
                      help=(f"Voice: {'Kokoro, ' + config.KOKORO_VOICE if kokoro_available() else 'Piper'}"
                            if voice_ready else "No voice found in models/kokoro or models/piper."))

    if memory.ready:
        use_examples = st.toggle(
            "Use reasoning examples", value=config.USE_RETRIEVAL,
            help=f"{len(memory.chunks)} of {config.OWNER}'s own excerpts in {len(memory.kinds)} kinds of "
                 "question, so Nova understands how he thinks. Turn off if Nova drifts into his "
                 "personal life; it then runs on its persona and voice lines alone.")
    else:
        use_examples = False
        st.warning("No reasoning examples yet. Run `python ingest.py`.")

    show_sources = st.toggle("Show reasoning examples used", value=False)
    show_log = st.toggle("Show processing log", value=True,
                         help="Live steps and timings for each reply. Also printed in the server console.")
    if st.button("New conversation"):
        if st.session_state.get("voice_job"):
            st.session_state.pop("voice_job").cancel()
        st.session_state.messages = []
        st.session_state.pop("bible_ref", None)
        st.session_state.pop("last_tier", None)
        st.session_state.chat_session = chatlog.new_session_id()
        st.rerun()
    if config.SAVE_CHATS:
        st.caption("Chats are saved on this laptop for review (`chat_logs/`).")

    # Correcting replies (training data) is for the owner: open ?review, or unlock the owner tools.
    review = config.SAVE_CHATS and ("review" in st.query_params or is_owner)

    if "owner" in st.query_params and not is_owner:
        st.divider()
        owner_sign_in()


# ---- Chat view ----------------------------------------------------------------------

def review_box(msg: dict) -> None:
    """Under a reply in review mode: thumbs up/down and "what I'd really say". Saved to the
    chat log, ready to use as training data later."""
    session, turn = st.session_state.chat_session, msg["turn"]
    with st.expander("Rate or correct this reply" + (" · saved" if msg.get("reviewed") else "")):
        rating = st.feedback("thumbs", key=f"rate_{session}_{turn}")
        mine = st.text_area("What I'd actually say (optional)", key=f"mine_{session}_{turn}",
                            placeholder="Write it the way you'd really reply.")
        if st.button("Save", key=f"save_{session}_{turn}"):
            if rating is None and not mine.strip():
                st.warning("Pick a thumb or write your version first.")
            else:
                chatlog.save_feedback(session, turn, {1: "up", 0: "down"}.get(rating), mine.strip() or None)
                msg["reviewed"] = True
                st.rerun()


def render_passages(passages: dict) -> None:
    """The verses, straight from the database (never from the model), one tab per translation."""
    names = bible.labels()
    for label, by_tr in passages.items():
        tabs = st.tabs(list(by_tr))
        for tab, (tr, verses) in zip(tabs, by_tr.items()):
            with tab:
                if verses:
                    st.markdown(f"**{label}** · {names.get(tr, tr)}\n\n"
                                + " ".join(f"<sup>{v}</sup>{t}" for v, t in verses), unsafe_allow_html=True)
                else:
                    st.caption(f"{tr} has no text for {label}.")


def render_sources(sources: list) -> None:
    with st.expander(f"Study notes used ({len(sources)})"):
        for title, text in sources:
            st.markdown(f"**{title}**\n\n{text}")


def check_in() -> str | None:
    """Nova's opening line for the owner: a follow-up on something he told it ("How did the
    exam go?"), else a plain hello the first time after unlocking. Local only: memories never
    go to the hosted model."""
    data = st.session_state.owner_data
    first = not st.session_state.get("owner_greeted")
    st.session_state.owner_greeted = True
    # Reminders he missed come first: they're what he asked for.
    with nm.LOCK:
        missed = reminders.due_untold(data)
        if missed:
            for r in missed:
                r["told"] = True
            save_vault()
    if missed:
        log.info("Reminders: %d told when the chat opened", len(missed))
        return "Ei, before anything: " + reminders.alert_text(missed)
    topic = None
    if not hosted and ollama_up and nm.enabled(data):
        with nm.LOCK:
            topic = nm.checkin_topic(data)
    if topic:
        m, kind = topic
        try:
            t = time.perf_counter()
            with st.spinner("Nova is saying hi..."):
                text = nm.checkin_line(m, kind, config.CHAT_MODEL)
            if text:
                with nm.LOCK:
                    nm.mark_checked_in(data, m["id"], kind)
                    save_vault()
                # The kind only: the memory itself stays in the encrypted vault.
                log.info("Check-in: followed up on one memory (%s, %.1fs)", kind, time.perf_counter() - t)
                return text
        except Exception as e:  # a failed check-in must never block the chat
            log.warning("Check-in: failed: %s", e)
    return nm.greeting() if first else None


# ---- Web search skill (owner only, ask first; see websearch.py and laws.py) ----------

def offer_search(question: str) -> str:
    """Nova's reply to "search for...": an offer with the exact words, never a search."""
    skills = set(st.session_state.owner_data.get("settings", {}).get("skills", []))
    if "search" not in skills:
        return "Web search is switched off. You can turn it on in the sidebar (Web search skill)."
    if not ollama_up:
        return "I can't search right now: Ollama isn't running, so I couldn't read the results."
    query = websearch.query_from(question, st.session_state.messages[:-1])
    if not query:
        return "What should I search for?"
    st.session_state.owner_search_offer = {"id": time.time_ns(), "query": query, "question": question}
    return (f"Want me to search the web for “{query}”? Only those words go to the search "
            f"engine, nothing about you. Change them below if you like.")


def _search_cancel() -> None:
    st.session_state.pop("owner_search_offer", None)
    st.session_state.messages.append({"role": "assistant", "content": "Okay, no search."})


def render_search_offer(offer_id: int) -> None:
    offer = st.session_state.owner_search_offer
    st.text_input("Search words", value=offer["query"], key=f"owner_sq_{offer_id}", max_chars=150,
                  label_visibility="collapsed")
    a, b, _ = st.columns([1, 1, 3])
    a.button("Search", key=f"owner_sgo_{offer_id}", type="primary", icon=":material/search:",
             on_click=lambda: st.session_state.update(owner_search_go=offer_id))
    b.button("Cancel", key=f"owner_sno_{offer_id}", on_click=_search_cancel)


def run_search(offer_id: int) -> None:
    """His tap on Search: one approved search through the Gate, then Nova's answer."""
    offer = st.session_state.pop("owner_search_offer", None)
    if not offer or offer["id"] != offer_id:
        return
    query = (st.session_state.get(f"owner_sq_{offer_id}") or offer["query"]).strip()[:150]
    data = st.session_state.owner_data
    skills = set(data.get("settings", {}).get("skills", []))
    # The exact words he approved, from his own message (or typed by him in the box).
    action = Action("search", query, "owner", outgoing=query)
    gate = st.session_state.setdefault("owner_gate", Gate())
    results = []
    with st.chat_message("assistant", avatar="🕊️"):
        try:
            gate.approve(action, is_owner)  # the tap is his yes, for this one search
            with nm.LOCK:
                private = [m["text"] for m in nm.facts(data)]
            gate.check(action, is_owner=is_owner, enabled_skills=skills, private_texts=private)
            with st.spinner("Searching..."):
                results = websearch.search(query)
            with st.spinner("Reading the results..."):
                # Asked in his words if he kept the suggested search; else in the words he typed.
                ask = offer["question"] if query == offer["query"] else query
                reply = websearch.answer(ask, results, config.CHAT_MODEL)
        except Denied as e:
            reply = f"I can't run that search. {e}"
        except Exception as e:
            log.warning("Search: failed (%s)", type(e).__name__)
            reply = ("The search didn't go through just now. The free search engines sometimes refuse "
                     "for a minute. Want to try again in a bit?")
    st.session_state.messages.append({"role": "assistant", "content": reply, "web": results})
    st.rerun()


def render_web_sources(results: list[dict]) -> None:
    with st.expander(f"Sources ({len(results)}) · search snippets, not checked by Nova"):
        for i, r in enumerate(results, 1):
            # Strangers' text: escaped, so it can't add links, images or formatting of its own.
            title, snippet = websearch.md_escape(r["title"] or r["site"]), websearch.md_escape(r["snippet"])
            st.markdown(f"[{i}] [{title}]({r['url'].replace(')', '%29')}) · {websearch.md_escape(r['site'])}  \n"
                        f":gray[{snippet}]")


# ---- Reminders skill (owner only, ask first; see reminders.py and laws.py) -----------

def offer_reminder(question: str) -> str:
    """Nova's reply to "remind me to...": a card with what and when, never a saved reminder."""
    st.session_state.pop("owner_rem_offer", None)  # a new request replaces any old card
    skills = set(st.session_state.owner_data.get("settings", {}).get("skills", []))
    if "reminders" not in skills:
        return "Reminders are switched off. You can turn them on in the sidebar (Reminders skill)."
    text, when = reminders.parse(question)
    st.session_state.owner_rem_offer = {"id": time.time_ns(), "text": text, "when": when,
                                        "asked": datetime.now().replace(second=0, microsecond=0),
                                        "relative": reminders.is_relative(question)}
    if when is None:
        return (f"Sure, I'll remind you to {text or 'do that'}. When? Pick the day and time below, "
                f"then tap Set." if text else "What should I remind you about, and when?")
    return (f"Want me to remind you to {text} {reminders.say_when(when)}? Fix anything below, then tap Set.")


def _rem_cancel() -> None:
    st.session_state.pop("owner_rem_offer", None)
    st.session_state.messages.append({"role": "assistant", "content": "Okay, no reminder."})


def render_reminder_offer(offer_id: int) -> None:
    offer = st.session_state.owner_rem_offer
    when = offer["when"]
    st.text_input("Remind me to", value=offer["text"], key=f"owner_rt_{offer_id}", max_chars=200)
    d, t = st.columns(2)
    d.date_input("Day", value=when.date() if when else date.today(), key=f"owner_rd_{offer_id}",
                 format="MM/DD/YYYY")
    t.time_input("Time", value=when.time() if when else None, key=f"owner_rh_{offer_id}", step=300)
    a, b, _ = st.columns([1.3, 1, 2.7])
    a.button("Set reminder", key=f"owner_rgo_{offer_id}", type="primary", icon=":material/alarm:",
             on_click=lambda: st.session_state.update(owner_rem_go=offer_id))
    b.button("Cancel", key=f"owner_rno_{offer_id}", on_click=_rem_cancel)


def run_reminder(offer_id: int) -> None:
    """His tap on Set: one approved reminder through the Gate, saved in the vault."""
    offer = st.session_state.get("owner_rem_offer")
    if not offer or offer["id"] != offer_id:
        return
    text = (st.session_state.get(f"owner_rt_{offer_id}") or "").strip()
    day, at = st.session_state.get(f"owner_rd_{offer_id}"), st.session_state.get(f"owner_rh_{offer_id}")
    if not text or day is None or at is None:
        st.toast("Add what to remind you about, a day and a time first.")
        return
    when = datetime.combine(day, at)
    if offer["relative"] and offer["when"] and when == offer["when"].replace(second=0, microsecond=0):
        # "in 10 minutes", time left as proposed: ten minutes from this tap, not from when he asked.
        when += datetime.now().replace(second=0, microsecond=0) - offer["asked"]
    if when <= datetime.now():
        st.toast("That time has already passed. Pick a later one.")
        return
    st.session_state.pop("owner_rem_offer")
    data = st.session_state.owner_data
    skills = set(data.get("settings", {}).get("skills", []))
    action = Action("reminders", text, "owner")  # nothing leaves the laptop: no outgoing text
    gate = st.session_state.setdefault("owner_gate", Gate())
    try:
        gate.approve(action, is_owner)  # the tap is his yes, for this one reminder
        gate.check(action, is_owner=is_owner, enabled_skills=skills)
        with nm.LOCK:
            reminders.add(data, text, when)
            save_vault()
        log.info("Reminders: one set")  # never the text
        reply = (f"Done. I'll remind you to {text} {reminders.say_when(when)}. It pops up here if Nova is "
                 f"open; if not, I'll tell you first thing next time you open the chat.")
    except Denied as e:
        reply = f"I can't set that reminder. {e}"
    st.session_state.messages.append({"role": "assistant", "content": reply})
    st.rerun()


def render_reminders_panel() -> None:
    """Sidebar list, and the watcher: every 30 s, due reminders pop up in the chat. These
    checks don't count as activity, so the 30-minute idle lock still applies."""
    if "owner_key" not in st.session_state:
        return
    if time.time() - st.session_state.owner_seen > config.OWNER_IDLE_LOCK_MIN * 60:
        return  # locks on the next real interaction; missed reminders open the next chat
    data = st.session_state.owner_data
    with nm.LOCK:
        due = reminders.due_untold(data)
        if due:
            for r in due:
                r["told"] = True
            save_vault()
        up = list(reminders.upcoming(data))
    if due:
        msg = reminders.alert_text(due)
        log.info("Reminders: %d told", len(due))
        st.toast(msg, icon="⏰", duration="long")
        st.session_state.setdefault("messages", []).append({"role": "assistant", "content": msg})
        # Redraw the chat to show it, unless Nova may still be talking (a full rerun cuts its voice).
        if time.time() - st.session_state.get("last_reply_at", 0) > 45:
            st.rerun(scope="app")
    if not up:
        return
    with st.expander(f"Reminders ({len(up)})", key="owner_rem_panel"):
        for r in up:
            left, right = st.columns([4, 1], vertical_alignment="center")
            left.markdown(f"{websearch.md_escape(r['text'])}  \n"
                          f":gray[{reminders.say_when(datetime.fromisoformat(r['due']))}]")
            if right.button("", key=f"owner_rdel_{r['id']}", icon=":material/delete:", type="tertiary",
                            help="Remove this reminder"):
                with nm.LOCK:
                    reminders.remove(data, r["id"])
                    save_vault()
                st.rerun(scope="fragment")


def after_reply(turn: int, question: str, used: str, canned, memories: list, study, remembering: bool,
                spoken: bool, tl: Timeline, stop: threading.Event):
    """What happens once a reply is complete: the chat log and the memory. Returns a function
    that needs nothing from Streamlit, because a spoken reply finishes in a background thread."""
    s = st.session_state
    session, history, is_hosted = s.chat_session, list(s.messages[:-1]), hosted
    done, vault = None, None
    if remembering and not canned and not study:
        # Picked out and saved in the background, so the next message never waits for it.
        done, vault = {}, (s.owner_key, s.owner_salt, s.owner_data)
        s.owner_mem_last = done

    def finish(reply: str, failed: bool) -> None:
        chatlog.save_turn(
            session, turn, question, reply, history,
            spoken=spoken, model=used, hosted=is_hosted, answered_in_code=bool(canned),
            examples=[{"kind": m["kind"], "source": f"{m['source']}#{m['part']}", "match": round(m["score"], 2)}
                      for m in memories],
            took=round(tl.total(), 1), log=[line.replace("**", "") for line in tl.lines],
            bible=[r.label for r in study["refs"][:2]] if study else None,
        )
        if failed and done is not None:
            done["texts"] = []
        elif done is not None:
            nm.remember_in_background(*vault, question, history, used if used != AUTO else config.CHAT_MODEL,
                                      session, done)
        if not stop.is_set():  # cut off by a new message: that one is using the model now
            nm.idle(config.MEMORY_IDLE_S if spoken else 0)
    return finish


def speak_reply(stream, tl: Timeline, timing: dict, stats: dict, stop: threading.Event, started: float,
                question: str, used: str, canned, memories: list, study, remembering: bool,
                search_offer, rem_offer) -> None:
    """A spoken turn: the reply is written and voiced in the background (spoken.py), and the
    browser gets the first piece as soon as it's ready, then fetches the rest while it plays."""
    from spoken import SpokenReply
    turn = len(st.session_state.messages) // 2
    msg = {"role": "assistant", "content": "", "passages": study["passages"] if study else None,
           "sources": study["sources"] if study else None, "audio": None, "log": tl.lines, "took": 0.0,
           "turn": turn, "search_offer": search_offer, "rem_offer": rem_offer}
    finish = after_reply(turn, question, used, canned, memories, study, remembering, True, tl, stop)

    def on_done(reply: str, failed: bool) -> None:
        if stats.get("first_token_s"):
            tl.note(f"First token after **{stats['first_token_s']:.1f}s**, "
                    f"whole reply written in **{stats.get('gen_s', 0):.1f}s**")
        finish(reply, failed)

    job = SpokenReply(stream, get_mouth(), msg, timing, stats, stop, started, on_done,
                      whole_sentences=not study and not hosted)
    pool, box = ThreadPoolExecutor(1), st.empty()
    try:
        first = pool.submit(job.next_clip)
        while not first.done():
            box.markdown(msg["content"] or "…")  # the text shows as it's written
            wait([first], timeout=0.1)
        clip = first.result()
    except BaseException:  # the page was closed or rerun while waiting
        job.cancel()
        raise
    finally:
        pool.shutdown(wait=False)
    msg["took"] = tl.total()
    tl.note(f"**Speaking after {msg['took']:.1f}s**; the rest follows while it talks")
    for m in st.session_state.messages:
        m.pop("audio", None)
    st.session_state.messages.append(msg)
    st.session_state.last_reply_at = time.time()
    st.session_state.voice_job = job
    st.session_state.voice_reply = {"id": time.time_ns(), "more": job.more,
                                    "audio": base64.b64encode(clip).decode() if clip else None}
    st.rerun()


def render_chat() -> None:
    st.title("Nova")
    st.caption("Bible study. Name a passage (\"John 15:1-8\", \"Psalm 23\") or ask about a topic."
               if study_mode else "Your friend and assistant. What's on your mind?")

    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "chat_session" not in st.session_state:
        st.session_state.chat_session = chatlog.new_session_id()

    # Keep the voice control first on the page so it isn't recreated between turns.
    utterance = voice_conversation(
        reply=st.session_state.get("voice_reply"), silence_ms=config.VOICE_SILENCE_MS,
        key="voice", default=None,
    )
    job = st.session_state.get("voice_job")  # the spoken reply being written or played (spoken.py)
    if job and utterance and utterance.get("play_ms") is not None and "play_s" not in job.timing:
        # The browser reports when Nova's voice actually started; that completes the turn's timing.
        job.played(utterance["play_ms"] / 1000)
    if utterance and utterance.get("next") and utterance["id"] != st.session_state.get("last_next"):
        # The voice control is playing a spoken reply and wants its next sentence.
        st.session_state.last_next = utterance["id"]
        nm.idle(config.MEMORY_IDLE_S)  # still talking: memories wait for a quiet moment
        clip = job.next_clip() if job else None
        st.session_state.voice_reply = {"id": time.time_ns(), "more": bool(job and job.more),
                                        "audio": base64.b64encode(clip).decode() if clip else None}
        st.rerun()

    # Owner only: Nova opens each new chat itself, once (after the voice control, which stays first).
    if (is_owner and not st.session_state.messages and not study_mode
            and st.session_state.get("owner_opened") != st.session_state.chat_session):
        st.session_state.owner_opened = st.session_state.chat_session
        opener = check_in()
        if opener:
            st.session_state.messages.append({"role": "assistant", "content": opener, "checkin": True})

    for msg in st.session_state.messages:
        with st.chat_message(msg["role"], avatar="🕊️" if msg["role"] == "assistant" else None):
            if msg.get("passages"):
                render_passages(msg["passages"])
            st.markdown(msg["content"])
            if msg.get("sources"):
                render_sources(msg["sources"])
            if msg.get("audio"):
                st.audio(msg["audio"], format="audio/wav")
            if show_log and msg.get("log"):
                with st.expander(f"Processing log · {msg['took']:.1f}s"):
                    st.markdown("  \n".join(msg["log"]))
            if msg.get("web"):
                render_web_sources(msg["web"])
            if (is_owner and msg.get("search_offer")
                    and (st.session_state.get("owner_search_offer") or {}).get("id") == msg["search_offer"]):
                render_search_offer(msg["search_offer"])
            if (is_owner and msg.get("rem_offer")
                    and (st.session_state.get("owner_rem_offer") or {}).get("id") == msg["rem_offer"]):
                render_reminder_offer(msg["rem_offer"])
            if review and msg.get("turn") is not None:
                review_box(msg)

    if is_owner and st.session_state.get("owner_search_go"):
        run_search(st.session_state.pop("owner_search_go"))
    if is_owner and st.session_state.get("owner_rem_go"):
        run_reminder(st.session_state.pop("owner_rem_go"))

    question, spoken, tl = None, False, None
    if utterance and "wav" in utterance and utterance["id"] != st.session_state.get("last_utterance"):
        st.session_state.last_utterance = utterance["id"]
        wav = base64.b64decode(utterance["wav"])
        got_wav = time.perf_counter()
        nm.busy()  # the model is needed: memories wait
        heard, took_ms = None, 0.0
        if utterance.get("wake") or utterance.get("barge"):
            # Transcribed quietly first: speech that isn't for Nova (the room while the mic
            # dozes, or Nova's own voice coming back) is dropped without being shown or logged.
            t = time.perf_counter()
            heard = get_ears().transcribe(wav)
            took_ms = time.perf_counter() - t
            from voice import WAKE_ACKS, is_echo, wake_split
            ignore = False
            if utterance.get("wake"):
                rest = wake_split(heard)
                if rest is None:
                    ignore = True
                elif not rest:
                    # Just "Hey Nova": answer in Nova's voice and listen for the real question.
                    ack = WAKE_ACKS[time.time_ns() % len(WAKE_ACKS)]
                    clip = get_mouth().say(ack) if speak else None
                    log.info("Voice: woke up on its name")
                    nm.idle(config.MEMORY_IDLE_S)
                    st.session_state.voice_reply = {"id": time.time_ns(), "more": False, "note": ack,
                                                    "audio": base64.b64encode(clip).decode() if clip else None}
                    st.rerun()
                else:
                    heard = rest
            elif st.session_state.messages and st.session_state.messages[-1]["role"] == "assistant":
                ignore = is_echo(heard, st.session_state.messages[-1]["content"])
                if ignore:
                    log.info("Voice: a cut-in was Nova's own voice, ignored")
            if ignore or not heard:
                nm.idle(config.MEMORY_IDLE_S)
                st.session_state.voice_reply = {"id": time.time_ns(), "audio": None, "ignore": True}
                st.rerun()
        tl = Timeline(st.status("Working on it…", expanded=True) if show_log else None)
        tl.step(f"Got your voice: {(len(wav) - 44) / 32000:.1f}s of audio"
                + (" (said “Nova” first)" if utterance.get("wake") else
                   " (talked over Nova)" if utterance.get("barge") else ""))
        if heard is None:
            tl.step(f"Transcribing with Whisper ({config.WHISPER_MODEL})…")
            t = time.perf_counter()
            heard = get_ears().transcribe(wav)
            took_ms = time.perf_counter() - t
        question = heard or None
        tl.step(f"Transcribed in **{took_ms:.1f}s**: “{question or '(nothing heard)'}”")
        if question is None:
            nm.idle(config.MEMORY_IDLE_S)
            # Tell the voice control to go back to listening.
            st.session_state.voice_reply = {"id": time.time_ns(), "audio": None,
                                            "note": "I didn't catch that. Say it again?"}
            st.rerun()
        spoken = True

    # Kept by the callback too: if the voice control asks for its next sentence at the same moment,
    # that rerun comes first and the box would be empty by the time the script gets here.
    typed = st.chat_input("Which passage are we studying?" if study_mode else "What are you thinking about?",
                          key="typed_box", on_submit=lambda: st.session_state.update(
                              typed_waiting=st.session_state.typed_box))
    typed = st.session_state.pop("typed_waiting", None) or typed
    question = typed or question
    if not question:
        return
    nm.busy()
    if job:
        job.cancel()  # he cut in or moved on; what was written so far stays in the chat
        st.session_state.pop("voice_job", None)
    spoken = spoken and not typed
    if typed or tl is None:
        tl = Timeline(st.status("Working on it…", expanded=True) if show_log else None)

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant", avatar="🕊️"):
        audio, memories, canned, stats, clips, study, failed = None, [], None, {}, [], None, False
        vt = {}  # this turn's timings (timings.py)
        stop = threading.Event()  # set to end a spoken reply early
        search_offer = rem_offer = None
        # Memory: owner only, local only, and only while it's switched on.
        remembering = (is_owner and not hosted and ollama_up
                       and nm.enabled(st.session_state.owner_data))
        used = model  # the model that actually answers (Auto resolves to one below)
        try:
            # Owner only, answered in code: "What do you remember about me?" and "Forget that".
            if is_owner and nm.ASK.search(question):
                with nm.LOCK:
                    canned = nm.summary(st.session_state.owner_data)
            elif is_owner and nm.FORGET_LAST.match(question):
                last = st.session_state.get("owner_mem_last")
                last = {} if last is None else last  # not "or {}": while it waits, it IS an empty dict
                gone = nm.drop(last)  # not looked at yet: now it never will be
                with nm.LOCK:
                    if nm.forget(st.session_state.owner_data, last.get("ids", [])):
                        gone = True
                        save_vault()
                st.session_state.pop("owner_mem_last", None)
                canned = ("Done, forgotten." if gone else
                          "There was nothing to forget from your last message. You can delete "
                          "anything I remember in the sidebar.")
            elif is_owner and websearch.wants_search(question) and not crisis_reply(question):
                canned = offer_search(question)
                if canned and st.session_state.get("owner_search_offer"):
                    search_offer = st.session_state.owner_search_offer["id"]
            elif websearch.wants_search(question) and not crisis_reply(question):
                # Guests can't search. Asked to, the 3B made up "Easter is on April 9, 2024" (law 3).
                canned = websearch.GUEST_REPLY
            elif is_owner and reminders.wants_reminder(question) and not crisis_reply(question):
                canned = offer_reminder(question)
                if st.session_state.get("owner_rem_offer"):
                    rem_offer = st.session_state.owner_rem_offer["id"]
            elif is_owner and reminders.LIST.search(question):
                with nm.LOCK:
                    canned = reminders.summary(st.session_state.owner_data)
            elif reminders.wants_reminder(question) and not crisis_reply(question):
                canned = reminders.GUEST_REPLY  # guests can't set reminders (law 5)
            else:
                canned = private_reply(question)
            if canned:
                # Who-are-you, private topic or life question: answered here, the model never sees it.
                tl.step("Answered in code (identity, private or life question); the model isn't asked")
                stream = iter([canned])
            elif study_mode:
                t = time.perf_counter()
                study = bible.study(question, st.session_state.get("bible_ref"), shown)
                if study["refs"]:
                    st.session_state.bible_ref = study["refs"][0]
                tl.step(f"Looked up in the local Bible in **{time.perf_counter() - t:.1f}s**: "
                        + (", ".join(r.label for r in study["refs"][:2]) or "no passage named, searched by keyword")
                        + f"; {len(study['sources'])} study notes")
                render_passages(study["passages"])
                system = bible.study_prompt(load_persona(), RULES, study["material"], spoken)
                # Fewer past turns than chat: the study notes need the room.
                history = model_messages(st.session_state.messages)[-7:]
                limit = config.VOICE_MAX_SENTENCES + 1 if spoken else config.BIBLE_MAX_SENTENCES
                where = "hosted API" if hosted else f"{model} on the {'CPU' if config.NUM_GPU == 0 else 'GPU'}"
                tl.step(f"Sending about {(len(system) + sum(len(m['content']) for m in history)) // 4:,} "
                        f"tokens of prompt to {where}…")
                stream = (chat_hosted(system, history, limit, quotes_from=study["material"]) if hosted
                          else chat_local(system, history, model, limit, stats,
                                          num_ctx=config.BIBLE_NUM_CTX, quotes_from=study["material"], stop=stop))
                if not (spoken and speak):
                    stream = tl.watch(stream)
            else:
                t = time.perf_counter()
                top_k = config.VOICE_TOP_K if spoken else config.TOP_K
                query = search_query(st.session_state.messages)
                # One embedding serves both the example search and the Auto model choice.
                match = memory.classify(query) if ollama_up and (use_examples or model == AUTO) else None
                memories = (memory.search(query, top_k, match, config.VOICE_MIN_KIND_SCORE if spoken
                                          else config.MIN_KIND_SCORE) if match and use_examples else [])
                vt["embed_s"] = time.perf_counter() - t
                tl.step(f"Picked reasoning examples in **{time.perf_counter() - t:.1f}s**: {len(memories)}"
                        + (f" of kind “{memories[0]['kind']}” (match {memories[0]['score']:.2f})" if memories
                           else " (turned off)" if not use_examples else " (no kind matched)"))
                known = ""
                if remembering:
                    t = time.perf_counter()
                    with nm.LOCK:
                        recalled = nm.recall(st.session_state.owner_data, question,
                                             config.VOICE_MEMORIES if spoken else None)
                    known = nm.as_prompt(recalled)
                    vt["recall_s"] = time.perf_counter() - t
                    tl.step(f"Recalled {len(recalled)} memories in **{time.perf_counter() - t:.1f}s**")
                system = build_system_prompt(load_persona(), memories, spoken, known)
                history = model_messages(st.session_state.messages)
                prompt_chars = len(system) + sum(len(m["content"]) for m in history)
                vt["prompt_tokens"], vt["prompt_est"] = prompt_chars // 4, True
                limit = config.VOICE_MAX_SENTENCES if spoken else config.MAX_SENTENCES
                where = "hosted API" if hosted else f"{model} on the {'CPU' if config.NUM_GPU == 0 else 'GPU'}"
                if model == AUTO and not hosted:
                    tier, why = router.route(question, match, spoken, st.session_state.get("last_tier"),
                                             with_examples=bool(memories))
                    used = router.model_for(tier, local_models)
                    if router.keeps_thread(why, spoken):
                        st.session_state.last_tier = tier
                    tl.step(f"Auto picked **{used}**: {why}")
                    where = f"{used} on the {'CPU' if config.NUM_GPU == 0 else 'GPU'}"
                tl.step(f"Sending about {prompt_chars // 4:,} tokens of prompt to {where}…")
                stats = {}
                stream = (chat_hosted(system, history, limit) if hosted
                          else chat_local(system, history, used, limit, stats, stop=stop,
                                          max_tokens=config.VOICE_MAX_TOKENS if spoken else config.MAX_REPLY_TOKENS,
                                          by_sentence=spoken and speak))
                if not (spoken and speak):
                    stream = tl.watch(stream)
            if spoken and speak:
                speak_reply(stream, tl, vt | {"model": None if canned else used, "whisper_s": took_ms}, stats,
                            stop, got_wav, question, used, canned, memories, study, remembering,
                            search_offer, rem_offer)  # ends in a rerun
            clips = []
            if speak:
                stream = get_mouth().speak_while_streaming(stream, clips)
            reply = st.write_stream(stream)
            if not canned and stats.get("prompt_eval_duration"):
                tl.step(f"Ollama: read {stats['prompt_eval_count']:,} prompt tokens in "
                        f"{stats['prompt_eval_duration'] / 1e9:.1f}s"
                        + (f", model load {stats['load_duration'] / 1e9:.1f}s"
                           if stats["load_duration"] > 5e8 else ""))
            if clips:
                from voice import join_wavs
                t = time.perf_counter()
                audio = join_wavs([c.result() for c in clips])
                tl.step(f"Voice ready: {len(clips)} sentences, waited **{time.perf_counter() - t:.1f}s** "
                        f"after the text for {get_mouth().engine}")
                st.audio(audio, format="audio/wav", autoplay=True)
        except Exception as e:  # show the error in the chat instead of crashing the demo
            reply = f"Sorry, something went wrong: {e}"
            st.error(reply)
            tl.step(f"Error: {e}")
            memories, failed = [], True

        if study and study["sources"]:
            render_sources(study["sources"])
        if show_sources and memories:
            with st.expander(f"{len(memories)} reasoning examples used"):
                for m in memories:
                    st.markdown(f"**{m['kind']}** (match {m['score']:.2f})\n\n{m['text']}")

    took = tl.total()
    tl.step(f"**Done in {took:.1f}s**")
    if tl.box is not None:
        tl.box.update(label=f"Done in {took:.1f}s", state="complete", expanded=False)

    # Keep audio only on the latest reply to save memory.
    for m in st.session_state.messages:
        m.pop("audio", None)
    turn = len(st.session_state.messages) // 2
    after_reply(turn, question, used, canned, memories, study, remembering, spoken, tl, stop)(reply, failed)
    st.session_state.messages.append({"role": "assistant", "content": reply,
                                      "passages": study["passages"] if study else None,
                                      "sources": study["sources"] if study else None,
                                      "audio": audio,
                                      "log": tl.lines, "took": took, "turn": turn,
                                      "search_offer": search_offer, "rem_offer": rem_offer})
    st.session_state.last_reply_at = time.time()
    if (search_offer or rem_offer) and not spoken:
        st.rerun()  # draw the Search and Cancel buttons under the offer
    if review and not spoken:
        review_box(st.session_state.messages[-1])

    if spoken:
        # "Speak replies" is off, or something failed before the reply: back to listening.
        st.session_state.voice_reply = {"id": time.time_ns(), "more": False, "audio": None}
        st.rerun()


render_chat()

if is_owner and st.session_state.get("owner_data") is not None:
    # While the last message is still being remembered in the background, redraw just the
    # panel every 2 s so its count and toast catch up. A full rerun would cut off Nova's voice.
    last = st.session_state.get("owner_mem_last")
    pending = last is not None and "texts" not in last and "error" not in last
    with memory_slot:
        talking = st.session_state.get("voice_job") is not None  # it waits for a quiet moment then
        st.fragment(run_every=("10s" if talking else "2s") if pending else None)(render_memory_panel)()
    with reminders_slot:
        # Every 30 s while reminders are waiting, so a due one pops up within half a minute.
        waiting = bool(reminders.upcoming(st.session_state.owner_data))
        st.fragment(run_every="30s" if waiting else None)(render_reminders_panel)()

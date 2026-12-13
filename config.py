"""Settings for Nova. Edit here or override with environment variables."""
import os
import re
from pathlib import Path

# Whose Nova this is. Nova talks to this person as "you" and treats them as the owner.
OWNER = os.environ.get("NOVA_OWNER_NAME", "Alex").strip() or "Alex"
OWNER_RX = re.escape(OWNER)  # for the regexes that spot questions about the owner

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
STORE_DIR = ROOT / "store"
PERSONA_FILE = ROOT / "persona.md"
VOICE_FILE = ROOT / "voice_samples.md"
RAW_DIR = ROOT / "raw"      # downloads that setup scripts unpack (never ingested)

# Local models (Ollama). Try "llama3.1:8b" after 3B works.
OLLAMA_URL = os.environ.get("NOVA_OLLAMA_URL", "http://127.0.0.1:11434")
CHAT_MODEL = os.environ.get("NOVA_CHAT_MODEL", "llama3.2:3b")
EMBED_MODEL = os.environ.get("NOVA_EMBED_MODEL", "nomic-embed-text")

# Reasoning examples (data/reasoning/). Picked by the kind of question, not its topic.
# If Nova still drifts into the owner's personal life, `set NOVA_RETRIEVAL=off` before run.bat
# (or untick it in the sidebar): Nova then runs on the persona and voice samples alone.
USE_RETRIEVAL = os.environ.get("NOVA_RETRIEVAL", "on").lower() != "off"
TOP_K = 2              # examples passed to the model per question
MIN_KIND_SCORE = 0.55  # below this the question matches no kind (small talk, jokes): no examples
MAX_EXAMPLE_SIMILARITY = 0.62  # skip examples this close to the question: the model reads them out

# Generation. A small context keeps memory use low on this laptop.
NUM_CTX = 4096
TEMPERATURE = 0.3      # lower = fewer invented details
MAX_REPLY_TOKENS = 700
MAX_SENTENCES = 6      # stop cleanly after this many sentences (keeps spoken replies short)
HISTORY_TURNS = 6      # past user/assistant pairs kept in the prompt

# GPU layers. Unset = Ollama puts as much of the model on the RTX 3050 as fits (all of the
# 3B; part of an 8B). Needs NVIDIA driver 580+ (617.42 installed Oct 27). If the GPU ever
# misbehaves, `set NOVA_NUM_GPU=0` before run.bat to use the CPU only.
NUM_GPU = int(os.environ["NOVA_NUM_GPU"]) if os.environ.get("NOVA_NUM_GPU") else None
# Models small enough to sit entirely in the 4 GB GPU. Ollama's own estimate left 20% of
# the 3B on the CPU (2 to 3 times slower), so these are forced fully onto the GPU.
FULL_GPU_MODELS = {"llama3.2:3b", "gemma4:e2b-it-qat"}
# Models that think silently before they answer unless told not to (about 7 s instead of 1 s).
NO_THINK_MODELS = {"gemma4:e2b-it-qat"}
# Kept off the GPU: 0.03 s a question instead of 0.02, and the 335 MB go to the voice instead.
CPU_MODELS = {"nomic-embed-text"}

# How long Ollama keeps models loaded after the last message. -1 = until Ollama closes or
# needs the room for another model, so a voice turn never waits for a load. It holds about
# 3 GB of the GPU; `set NOVA_KEEP_ALIVE=30m` before run.bat to let go after half an hour
# (or `ollama stop llama3.2:3b` to free it right away).
KEEP_ALIVE = os.environ.get("NOVA_KEEP_ALIVE", "-1")
if KEEP_ALIVE.lstrip("-").isdigit():
    KEEP_ALIVE = int(KEEP_ALIVE)  # Ollama wants a plain number here, or a string with a unit
WARM_UP = os.environ.get("NOVA_WARM_UP", "on").lower() != "off"  # load the voice turn's models at start

# Auto model choice (router.py): the 3B above for small talk and quick questions, this model
# for real reasoning questions. Pick "Auto" in the sidebar's model list (the default when the
# deep model is installed), or a fixed model to turn it off.
DEEP_MODEL = os.environ.get("NOVA_DEEP_MODEL", "gemma4:e2b-it-qat")  # llama3.1:8b until Dec 11
ROUTER_DEEP_SCORE = 0.55   # kind-of-question match that counts as a reasoning question
ROUTER_MIN_WORDS = 5       # shorter messages ("why?") follow the model the thread is on
ROUTER_LONG_WORDS = 40     # a message this long always gets the deep model
ROUTER_MIN_EXAMPLES = 2    # kinds with fewer examples stay on the 3B (the 8B copied a lone one)

# Voice (all local). Models live in models/ and are downloaded once during setup.
MODELS_DIR = ROOT / "models"
# "auto": Whisper and Kokoro run on the NVIDIA GPU when its libraries are there (4 to 5 times and
# about 3 times faster), else on the CPU. `set NOVA_VOICE_DEVICE=cpu` to keep them off the GPU.
VOICE_DEVICE = os.environ.get("NOVA_VOICE_DEVICE", "auto").lower()
WHISPER_MODEL = os.environ.get("NOVA_WHISPER_MODEL", "base")   # "small" is more accurate, slower
# Speaking: Kokoro (natural, female voices), with Piper as the fallback if Kokoro's files are
# missing or NOVA_TTS=piper. Voices to try: af_heart, af_nova, af_bella, af_sarah, af_jessica,
# af_nicole (American), bf_emma, bf_isabella (British). Samples are in voice_previews/.
TTS_ENGINE = os.environ.get("NOVA_TTS", "kokoro").lower()
KOKORO_MODEL = MODELS_DIR / "kokoro" / "kokoro-v1.0.onnx"
KOKORO_VOICES = MODELS_DIR / "kokoro" / "voices-v1.0.bin"
KOKORO_GPU_MB = 700     # the most GPU memory Kokoro may take
KOKORO_VOICE = os.environ.get("NOVA_VOICE", "af_heart")
VOICE_SPEED = float(os.environ.get("NOVA_VOICE_SPEED", "1.0"))
PIPER_VOICE = MODELS_DIR / "piper" / os.environ.get("NOVA_PIPER_VOICE", "en_US-lessac-medium.onnx")
VOICE_SILENCE_MS = int(os.environ.get("NOVA_SILENCE_MS", "650"))   # pause length that ends your turn
# in a voice conversation. Was 900. If Nova jumps in while you're still thinking, raise it.
VOICE_FIRST_WORDS = int(os.environ.get("NOVA_FIRST_WORDS", "8"))  # a long first sentence may be voiced up to a comma after this many words
VOICE_MAX_WORDS = 20     # longer sentences are voiced in parts, split at commas
VOICE_MAX_SENTENCES = 3  # spoken replies stay short, like a real conversation
# Spoken turns get a smaller prompt: one reasoning example, only on a clear match, and the
# closest memories. (Not a smaller NUM_CTX: at 2048 Ollama silently cut off over half of the
# persona, laws and rules, and changing it between typing and talking reloads the model.)
VOICE_TOP_K = 1
VOICE_MIN_KIND_SCORE = 0.60
VOICE_MEMORIES = 3
VOICE_MAX_TOKENS = 200   # a safety net; VOICE_MAX_SENTENCES normally ends the reply first
# Fixed parts of the spoken prompt first, so Ollama reuses its reading of them every turn.
VOICE_STATIC_FIRST = os.environ.get("NOVA_VOICE_STATIC_FIRST", "on").lower() != "off"
# Words Whisper should expect (names, places), so they are not misheard.
WHISPER_HINT = os.environ.get("NOVA_WHISPER_HINT", "Nova.")  # e.g. "Nova, Accra, Kumasi, Twi."

# Chat log for review while Nova is being built: every turn and every correction goes to
# chat_logs/ on this laptop (outside data/, so Nova never reads it). Off: set NOVA_SAVE_CHATS=off.
SAVE_CHATS = os.environ.get("NOVA_SAVE_CHATS", "on").lower() != "off"
CHAT_LOG_DIR = Path(os.environ.get("NOVA_CHAT_LOG_DIR", ROOT / "chat_logs"))

# Bible study mode. `python setup_bible.py` builds the database once; after that it's offline.
# Kept outside data/, so the reasoning examples never mix with it.
BIBLE_DB = ROOT / "bible" / "bible.db"
BIBLE_TRANSLATIONS = ["BSB", "KJV", "WEB", "ASV", "YLT", "Darby"]  # first one is the main text
BIBLE_SHOWN = ["BSB", "KJV"]   # shown side by side unless you pick others in the sidebar
# Study mode's default model, if installed. Slower than the 3B, but it uses the commentaries
# properly and gets Greek and Hebrew words right; pick the 3B in the sidebar for speed.
BIBLE_CHAT_MODEL = os.environ.get("NOVA_BIBLE_MODEL", "llama3.1:8b")
BIBLE_NUM_CTX = 6144           # study notes need a bigger prompt than chat (fits the 4 GB GPU)
BIBLE_MAX_SENTENCES = 10
BIBLE_MAX_VERSES = 30          # longest passage pulled in at once (a long chapter is cut here)
BIBLE_NOTES_CHARS = 1400       # per commentary, to keep the prompt inside BIBLE_NUM_CTX

# Owner-only features. The vault (offer log + settings) is encrypted with a key derived
# from the owner PIN. It lives outside data/, so retrieval can never see it.
OWNER_DIR = Path(os.environ.get("NOVA_OWNER_DIR", ROOT / "owner"))
OWNER_MAX_TRIES = 5          # wrong PINs before a lockout
OWNER_LOCKOUT_MIN = 5        # lockout length
OWNER_IDLE_LOCK_MIN = 30     # auto-lock after this much inactivity

# Memory (nova_memory.py): what the owner tells Nova about his life, kept between chats. Owner
# only: stored inside the encrypted vault, so it works only while he's signed in with his PIN.
MEMORY_IDLE_S = 20            # in a voice conversation, quiet this long before memories are picked out
MEMORY_MAX = 500              # oldest are dropped past this
MEMORY_MAX_PER_MESSAGE = 4    # facts kept from one message at most
MEMORY_GROUNDED = 0.6         # share of a fact's words that must come from his message
MEMORY_SAME = 0.92            # a new fact this close to an old one replaces it
MEMORY_TOP_K = 4              # closest memories shown to Nova per message
MEMORY_MIN_MATCH = 0.55       # below this a memory isn't related enough to show
MEMORY_RECENT = 3             # newest memories always shown too
MEMORY_SHOW_ALL = 15          # with this many or fewer, Nova sees every memory
# Check-ins: when the owner opens a chat, Nova starts it by following up on one thing he told
# it about (an exam that's now past, how he was feeling). Each memory is followed up once.
CHECKIN_LOOKBACK_DAYS = 7     # events up to this many days ago still get a "how did it go?"
CHECKIN_FEELING_DAYS = 3      # undated things (stressed, sick, started a course) for this long

# Hosted fallback. NOT private: questions and retrieved text leave the machine.
HOSTED_MODEL = os.environ.get("NOVA_HOSTED_MODEL", "claude-sonnet-5-5")
HOSTED_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")

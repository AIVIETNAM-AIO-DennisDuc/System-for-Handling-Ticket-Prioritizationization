"""Stage I - Ingestion & Preprocessing.

Customer input (plain text)
  -> create_ticket():      ticket JSON {content, customer_tier, time_at}
  -> preprocess_ticket():  content: remove noise, lowercase, expand abbreviations (English)
                           customer_tier, time_at: standardize into one format
  -> find_duplicate():     same issue as an old ticket -> merge into that ticket
"""

import re
import unicodedata
from datetime import datetime
from difflib import SequenceMatcher


# Ticket creation

def create_ticket(content, customer_tier, time_at=None):
    """Wrap the raw customer input into a ticket (JSON-like dict). Nothing is cleaned yet."""
    return {
        "content": content,
        "customer_tier": customer_tier,
        "time_at": time_at if time_at not in (None, "") else datetime.now().isoformat(timespec="seconds"),
    }


# Content: remove noise

URL_RE = re.compile(r"(https?://\S+|www\.\S+)", re.IGNORECASE)
EMAIL_RE = re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b")
HTML_RE = re.compile(r"<[^>]+>")
REPEATED_CHAR_RE = re.compile(r"([^\W\d_])\1{2,}")     # "sooooo" -> "so"; digits are kept: 5000000
REPEATED_PUNCT_RE = re.compile(r"([!?.,])\1+")          # "!!!!" -> "!"
KEEP_PUNCT = set(".,!?:;-/()%'\"#&+")


def remove_noise(text):
    text = text.replace("’", "'")  # phones type can’t, keep it as can't
    text = HTML_RE.sub(" ", text)
    text = URL_RE.sub(" ", text)
    text = EMAIL_RE.sub(" ", text)
    # drop emojis / symbols, keep letters, digits, accents, spaces and basic punctuation
    text = "".join(
        ch for ch in text
        if unicodedata.category(ch)[0] in "LNMZ" or ch in KEEP_PUNCT
    )
    text = REPEATED_CHAR_RE.sub(r"\1", text)
    text = REPEATED_PUNCT_RE.sub(r"\1", text)
    return re.sub(r"\s+", " ", text).strip()


# Content: expand abbreviations (common English chat shortcuts)

ABBREVIATIONS = {
    "pls": "please", "plz": "please", "thx": "thanks", "ty": "thank you",
    "asap": "as soon as possible", "acc": "account", "pwd": "password", "msg": "message",
    "idk": "i don't know", "btw": "by the way", "w/o": "without",
}
ABBREV_RE = re.compile(
    r"(?<![\w/])(" + "|".join(re.escape(a) for a in sorted(ABBREVIATIONS, key=len, reverse=True)) + r")(?![\w/])",
    re.IGNORECASE,
)


def expand_abbreviations(text):
    return ABBREV_RE.sub(lambda m: ABBREVIATIONS[m.group(0).lower()], text)


def clean_content(text):
    text = unicodedata.normalize("NFC", text or "")
    return expand_abbreviations(remove_noise(text).lower())


# customer_tier, time_at: standardize into one format

TIER_ALIASES = {
    "enterprise": "enterprise", "ent": "enterprise", "business": "enterprise",
    "standard": "standard", "std": "standard", "basic": "standard", "pro": "standard",
    "free": "free", "trial": "free",
}

TIME_FORMATS = [
    "%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M",
    "%d/%m/%Y %H:%M:%S", "%d/%m/%Y %H:%M", "%d-%m-%Y %H:%M:%S", "%d-%m-%Y %H:%M",
    "%H:%M %d/%m/%Y", "%H:%M:%S %d/%m/%Y", "%d/%m/%Y", "%Y-%m-%d",
]
TIME_OUTPUT_FORMAT = "%Y-%m-%d %H:%M:%S"


def standardize_tier(tier):
    key = str(tier or "").strip().lower()
    if key not in TIER_ALIASES:
        raise ValueError(f"Unknown customer tier '{tier}'. Use one of: enterprise, standard, free.")
    return TIER_ALIASES[key]


def parse_time(value):
    """Accept a datetime or a string in any supported format; return a datetime (seconds precision)."""
    if isinstance(value, datetime):
        return value.replace(microsecond=0)
    text = str(value).strip()
    for fmt in TIME_FORMATS:
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            pass
    try:
        return datetime.fromisoformat(text).replace(tzinfo=None, microsecond=0)
    except ValueError:
        raise ValueError(
            f"Cannot read time_at '{value}'. Use e.g. 2026-12-09 14:30 or 09/12/2026 14:30."
        ) from None


def preprocess_ticket(ticket):
    """Return a new ticket with cleaned content and standardized customer_tier / time_at."""
    content = clean_content(ticket["content"])
    if not any(ch.isalpha() for ch in content):  # e.g. only emojis or "???"
        raise ValueError("the message has no readable text.")
    return {
        "content": content,
        "customer_tier": standardize_tier(ticket["customer_tier"]),
        "time_at": parse_time(ticket["time_at"]).strftime(TIME_OUTPUT_FORMAT),
    }


# Duplicate / old issue?

DUPLICATE_SIMILARITY = 0.9
NEGATION_RE = re.compile(
    r"\b(no|not|never|without|cannot|\w+n't|(ca|wo|do|does|did|is|are|was|has|have|could)nt)\b")


def same_issue(a, b):
    """Almost the same text, with the same numbers and the same meaning (can / can't)."""
    if a == b:
        return True
    if set(re.findall(r"\d+", a)) != set(re.findall(r"\d+", b)):
        return False  # e.g. invoice 1234 and invoice 1235
    if bool(NEGATION_RE.search(a)) != bool(NEGATION_RE.search(b)):
        return False
    return SequenceMatcher(None, a, b, autojunk=False).ratio() >= DUPLICATE_SIMILARITY


def find_duplicate(content, tickets):
    """Index of an existing ticket about the same issue, or None."""
    return next((i for i, old in enumerate(tickets) if same_issue(old["content"], content)), None)

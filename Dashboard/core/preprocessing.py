"""Stage I - Ingestion & Preprocessing.

Customer input (plain text)
  -> create_ticket():      ticket JSON {content, customer_tier, time_at}
  -> preprocess_ticket():  content: expand abbreviations, restore diacritics, remove noise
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
REPEATED_CHAR_RE = re.compile(r"(\w)\1{2,}")            # "loiiiii" -> "loi"
REPEATED_PUNCT_RE = re.compile(r"([!?.,])\1+")          # "!!!!" -> "!"
KEEP_PUNCT = set(".,!?:;-/()%'\"#&+")


def remove_noise(text):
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


# Content: expand abbreviations (Vietnamese teencode + common English chat shortcuts)

ABBREVIATIONS = {
    "ko": "không", "k": "không", "kh": "không", "khg": "không", "kg": "không", "hk": "không", "hong": "không",
    "dc": "được", "đc": "được", "dk": "được", "đk": "được",
    "r": "rồi", "j": "gì", "vs": "với", "ng": "người", "mn": "mọi người", "bt": "bình thường",
    "trc": "trước", "lq": "liên quan", "tl": "trả lời", "bn": "bao nhiêu", "cty": "công ty",
    "tk": "tài khoản", "mk": "mật khẩu", "sdt": "số điện thoại", "sđt": "số điện thoại",
    "đt": "điện thoại", "dt": "điện thoại", "nt": "nhắn tin", "ib": "nhắn tin riêng", "ad": "admin",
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


# Content: restore Vietnamese diacritics
# Dictionary-based: covers common support-ticket words and phrases, not all of Vietnamese.
# Only used when the message has no diacritics at all (typed without accents).
# Ambiguous words that are also English (the, do, on, co, ...) are left out on purpose.

DIACRITICS = {
    "dang nhap": "đăng nhập", "dang ky": "đăng ký", "dang xuat": "đăng xuất",
    "mat khau": "mật khẩu", "tai khoan": "tài khoản", "thanh toan": "thanh toán",
    "nap tien": "nạp tiền", "rut tien": "rút tiền", "chuyen khoan": "chuyển khoản",
    "hoan tien": "hoàn tiền", "tru tien": "trừ tiền", "don hang": "đơn hàng",
    "hoa don": "hóa đơn", "ngan hang": "ngân hàng", "the tin dung": "thẻ tín dụng",
    "may chu": "máy chủ", "he thong": "hệ thống", "ung dung": "ứng dụng",
    "khong vao duoc": "không vào được", "khong the": "không thể", "bi loi": "bị lỗi",
    "bi khoa": "bị khóa", "bi treo": "bị treo", "bi sap": "bị sập", "bi hack": "bị hack",
    "tinh nang": "tính năng", "cap nhat": "cập nhật", "ho tro": "hỗ trợ", "khan cap": "khẩn cấp",
    "gap": "gấp", "cam on": "cảm ơn", "xin chao": "xin chào",
    "khach hang": "khách hàng", "dich vu": "dịch vụ", "san pham": "sản phẩm",
    "so dien thoai": "số điện thoại", "mat ket noi": "mất kết nối", "ket noi": "kết nối",
    "khong": "không", "duoc": "được", "loi": "lỗi", "toi": "tôi", "minh": "mình",
    "tien": "tiền", "nguoi": "người", "roi": "rồi", "voi": "với", "nhung": "nhưng",
    "cham": "chậm", "giup": "giúp", "vui long": "vui lòng",
    "kiem tra": "kiểm tra", "xu ly": "xử lý", "hien tai": "hiện tại", "tat ca": "tất cả",
    "moi nguoi": "mọi người", "bao gio": "bao giờ", "tai sao": "tại sao", "van": "vẫn",
}
DIACRITICS_RE = re.compile(
    r"\b(" + "|".join(re.escape(p) for p in sorted(DIACRITICS, key=len, reverse=True)) + r")\b",
    re.IGNORECASE,
)


def has_vietnamese_diacritics(text):
    """True if any character carries an accent or is đ/Đ."""
    return any(
        ch in "đĐ" or unicodedata.normalize("NFD", ch) != ch
        for ch in text
    )


def restore_diacritics(text):
    return DIACRITICS_RE.sub(lambda m: DIACRITICS[m.group(0).lower()], text)


def clean_content(text):
    text = unicodedata.normalize("NFC", text or "")
    needs_restore = not has_vietnamese_diacritics(text)  # decide on the original text
    text = remove_noise(text).lower()
    text = expand_abbreviations(text)
    if needs_restore:
        text = restore_diacritics(text)
    return re.sub(r"\s+", " ", text).strip()


# customer_tier, time_at: standardize into one format

TIER_ALIASES = {
    "enterprise": "enterprise", "ent": "enterprise", "business": "enterprise", "doanh nghiệp": "enterprise",
    "standard": "standard", "std": "standard", "basic": "standard", "pro": "standard",
    "free": "free", "trial": "free", "miễn phí": "free",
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
    return {
        "content": clean_content(ticket["content"]),
        "customer_tier": standardize_tier(ticket["customer_tier"]),
        "time_at": parse_time(ticket["time_at"]).strftime(TIME_OUTPUT_FORMAT),
    }


# Duplicate / old issue?

DUPLICATE_SIMILARITY = 0.9


def find_duplicate(content, tickets):
    """Index of an existing ticket about the same issue (same or almost the same text), or None."""
    for i, old in enumerate(tickets):
        old_content = old.get("content", "")
        if old_content == content or SequenceMatcher(None, old_content, content).ratio() >= DUPLICATE_SIMILARITY:
            return i
    return None

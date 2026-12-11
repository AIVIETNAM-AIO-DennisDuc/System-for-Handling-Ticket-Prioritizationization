"""Lọc spam và phát hiện ticket trùng (luật đơn giản)."""
from difflib import SequenceMatcher

from . import config
from .preprocessing import URL_PATTERN


def is_spam(content):
    text = content.strip()
    if not any(char.isalpha() for char in text):
        return True
    return len(URL_PATTERN.findall(text)) > config.MAX_LINKS


def normalize(content):
    return " ".join(content.lower().split())


def find_duplicate(ticket, open_tickets):
    """Trả về id ticket cũ nếu trùng, ngược lại None.

    Có customer_id: so gần giống, trong cùng khách hàng.
    Không có customer_id: chỉ gộp khi giống hoàn toàn, để tránh gộp nhầm hai khách hàng.
    """
    text = normalize(ticket["content"])
    customer = ticket.get("customer_id")
    min_similarity = config.DUPLICATE_SIMILARITY if customer else 1.0

    for old in open_tickets:
        if old["customer_id"] != customer or old["customer_tier"] != ticket["customer_tier"]:
            continue
        if SequenceMatcher(None, text, normalize(old["content"])).ratio() >= min_similarity:
            return old["id"]
    return None

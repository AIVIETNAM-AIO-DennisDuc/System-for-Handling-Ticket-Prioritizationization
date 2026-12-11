"""Làm sạch văn bản. Dùng CHUNG cho lúc train và lúc dự đoán."""
import re

EMAIL_PATTERN = re.compile(r"\S+@\S+\.\S+")
URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")


def clean_text(text):
    """Giống hệt hàm lam_sach trong notebook. Sửa hàm này thì phải train lại model."""
    if not isinstance(text, str):
        return ""
    text = text.lower().replace("’", "'")
    text = EMAIL_PATTERN.sub(" emailtoken ", text)
    text = URL_PATTERN.sub(" urltoken ", text)
    text = re.sub(r"\d+(?:[.,]\d+)*", " numtoken ", text)
    text = text.replace("'", "")
    text = re.sub(r"[^\w\s]|_", " ", text)
    return re.sub(r"\s+", " ", text).strip()


"""Tiện ích xử lý văn bản tiếng Việt dùng chung cho guard, router, fallback."""
import re
import unicodedata

_LEET_MAP = str.maketrans({
    "0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t",
    "@": "a", "$": "s", "!": "i",
})


def lower_clean(text: str) -> str:
    """Chữ thường, giữ dấu tiếng Việt, gộp khoảng trắng."""
    text = unicodedata.normalize("NFC", text or "").lower()
    return re.sub(r"\s+", " ", text).strip()


def strip_accents(text: str) -> str:
    """Bỏ dấu tiếng Việt: 'Vượt đèn đỏ' -> 'vuot den do'."""
    text = unicodedata.normalize("NFD", text)
    text = "".join(c for c in text if unicodedata.category(c) != "Mn")
    return text.replace("đ", "d").replace("Đ", "D")


def normalize_loose(text: str) -> str:
    """Không dấu + bỏ leetspeak + bỏ ký tự chèn (d.m, v-c-l) -> dùng cho bộ lọc."""
    t = strip_accents(lower_clean(text)).translate(_LEET_MAP)
    # bỏ ký tự chèn giữa các chữ cái đơn lẻ: "d.m", "v_c_l", "v c l"
    t = re.sub(r"(?<=\b\w)[\s.\-_*]+(?=\w\b)", "", t)
    t = re.sub(r"[^a-z0-9\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def compact(text: str) -> str:
    """Bỏ hết khoảng trắng/ký tự đặc biệt: 'i g n o r e' -> 'ignore'."""
    return re.sub(r"[^a-z0-9]", "", normalize_loose(text))


def word_count(text: str) -> int:
    return len((text or "").split())

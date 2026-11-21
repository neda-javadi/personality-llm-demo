"""Persian text normalization and the single definition of the input limits.

Every entry point (web UI, ``core.predict``, ``gapgpt.analyze``, the training
table reader) imports the limits from here. Before this module existed the
numbers 12 and 12000 were repeated in four files, so changing one of them
silently produced a UI that accepted text the analyser rejected.
"""

from __future__ import annotations

import re

MIN_TEXT = 12
MAX_TEXT = 12_000

_ARABIC_TO_PERSIAN = str.maketrans("يكىةۀ", "یکیهه")
_DIACRITICS = re.compile(r"[\u064b-\u065f\u0670\u200e\u200f]")
_WHITESPACE = re.compile(r"[\u200c\s]+")
_PERSIAN_DIGITS = str.maketrans("0123456789", "۰۱۲۳۴۵۶۷۸۹")


def persian_number(value: int) -> str:
    """Format an integer for user-facing Persian text (``12000`` -> ``۱۲٬۰۰۰``)."""
    return f"{value:,}".translate(_PERSIAN_DIGITS).replace(",", "٬")


def normalize(text: str) -> str:
    """Unify Arabic/Persian letters, drop diacritics, and collapse whitespace."""
    text = text.translate(_ARABIC_TO_PERSIAN)
    text = _DIACRITICS.sub("", text)
    return _WHITESPACE.sub(" ", text).strip()


def validate(text: str) -> str:
    """Normalize ``text`` and enforce :data:`MIN_TEXT`/:data:`MAX_TEXT`.

    Returns the normalized text so callers never analyse the raw string while
    measuring the normalized one.
    """
    if not isinstance(text, str):
        raise TypeError("متن ورودی باید رشته باشد.")
    cleaned = normalize(text)
    if len(cleaned) < MIN_TEXT:
        raise ValueError(f"برای تحلیل، دست‌کم {persian_number(MIN_TEXT)} نویسه متن فارسی وارد کنید.")
    if len(cleaned) > MAX_TEXT:
        raise ValueError(f"متن ورودی نباید بیش از {persian_number(MAX_TEXT)} نویسه باشد.")
    return cleaned

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

_SALTILLO_VARIANTS = str.maketrans({"´": "'", "’": "'", "ʼ": "'", "`": "'"})
_REVIEW_MARKS = re.compile(r"[áéúâêûñ]", re.IGNORECASE)


@dataclass(frozen=True)
class NormalizedText:
    original: str
    normalized: str
    key: str
    needs_review: bool
    changes: tuple[str, ...]


def normalize_surface(value: str | None) -> str:
    if not value:
        return ""
    value = unicodedata.normalize("NFC", value).translate(_SALTILLO_VARIANTS)
    return re.sub(r"\s+", " ", value).strip()


def comparison_key(value: str | None, *, singularize: bool = False) -> str:
    value = normalize_surface(value).casefold().rstrip(",.").strip()
    value = "".join(
        char
        for char in unicodedata.normalize("NFD", value)
        if unicodedata.category(char) != "Mn"
    )
    if singularize:
        value = re.sub(r"(?<=\w)es$", "", value)
        value = re.sub(r"(?<=\w)s$", "", value)
    return value


def normalize_with_report(value: str | None) -> NormalizedText:
    original = value or ""
    normalized = normalize_surface(original)
    changes: list[str] = []
    if unicodedata.normalize("NFC", original) != original:
        changes.append("N1")
    if re.sub(r"\s+", " ", original).strip() != original:
        changes.append("N2")
    if original.translate(_SALTILLO_VARIANTS) != original:
        changes.append("N3")
    return NormalizedText(
        original=original,
        normalized=normalized,
        key=comparison_key(normalized),
        needs_review=bool(_REVIEW_MARKS.search(normalized)),
        changes=tuple(changes),
    )

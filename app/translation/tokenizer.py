from __future__ import annotations

import re
from dataclasses import dataclass

_WORD = re.compile(r"[^\W_]+(?:['´’ʼ][^\W_]*)*", re.UNICODE)


@dataclass(frozen=True)
class Token:
    value: str
    start: int
    end: int


def tokenize(text: str) -> list[Token]:
    return [
        Token(match.group(), match.start(), match.end())
        for match in _WORD.finditer(text)
    ]

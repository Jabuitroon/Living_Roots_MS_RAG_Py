from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import yaml

from app.translation.normalizer import comparison_key, normalize_surface
from app.translation.tokenizer import Token, tokenize

_RULES_PATH = Path(__file__).with_name("rules.yml")
_CONTENT_STOPWORDS = {
    "a", "al", "de", "del", "el", "en", "es", "la", "las", "lo", "los",
    "o", "para", "por", "que", "se", "su", "un", "una", "y",
}
_NASA_MARKERS = re.compile(
    r"ç|(?<=\w)'(?=\w)|(?:pxh|txh|çxh|kxh|ph|th|çh|kh|px|tx|çx|kx|nx|"
    r"bx|dx|gx|sx|lx|jx|zx|fx|vx)|(?:waja|tecj|tecx|enxisa)",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class GlossaryEntry:
    es: str
    nsy: str
    source_kind: Literal["glossary_entry", "term"]
    source_id: str
    category: str = ""
    herb_id: str | None = None
    is_nasa_source: bool = False

    @property
    def key_tokens(self) -> tuple[str, ...]:
        return tuple(
            comparison_key(token.value, singularize=True) for token in tokenize(self.es)
        )


@dataclass(frozen=True)
class TranslationSegment:
    es: str
    nsy: str | None
    tier: int
    status: str
    source: dict[str, Any]
    evidence: dict[str, Any] | None = None

    def as_dict(self) -> dict[str, Any]:
        result: dict[str, Any] = {
            "es": self.es,
            "nsy": self.nsy,
            "tier": self.tier,
            "status": self.status,
            "source": self.source,
        }
        if self.evidence is not None:
            result["evidence"] = self.evidence
        return result


def _load_rules() -> tuple[str, dict[str, Any]]:
    with _RULES_PATH.open(encoding="utf-8") as file:
        data = yaml.safe_load(file)
    rules = {item["id"]: item for item in data["rules"]}
    return str(data["version"]), rules


_RULE_VERSION, _RULES = _load_rules()


def _sanitize_unknown_nasa(
    text: str,
    entries: list[GlossaryEntry],
    trusted_nasa_terms: list[str] | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    known_keys = {
        comparison_key(token.value)
        for entry in entries
        for token in tokenize(entry.nsy)
    }
    known_keys.update(
        comparison_key(token.value)
        for phrase in (trusted_nasa_terms or [])
        for token in tokenize(phrase)
    )
    removals: list[tuple[int, int]] = []
    for token in tokenize(text):
        if _NASA_MARKERS.search(token.value) and comparison_key(token.value) not in known_keys:
            removals.append((token.start, token.end))
    for start, end in reversed(removals):
        text = text[:start] + text[end:]
    text = re.sub(r"[ \t]{2,}", " ", text)
    text = re.sub(r" *([,.;:!?])", r"\1", text)
    return text.strip(), [
        {
            "start": start,
            "end": end,
            "status": "eliminado_no_verificado",
            "source": {"kind": "none", "id": None},
        }
        for start, end in removals
    ]


def _matches(
    text: str, text_tokens: list[Token], entries: list[GlossaryEntry]
) -> list[tuple[int, int, GlossaryEntry]]:
    by_key: dict[tuple[str, ...], list[GlossaryEntry]] = {}
    for entry in entries:
        key = entry.key_tokens
        if key:
            by_key.setdefault(key, []).append(entry)

    keys = [comparison_key(token.value, singularize=True) for token in text_tokens]
    matches: list[tuple[int, int, GlossaryEntry]] = []
    index = 0
    ordered_lengths = sorted(
        {len(key) for key in by_key}, reverse=True
    )
    while index < len(text_tokens):
        selected: tuple[int, int, GlossaryEntry] | None = None
        for length in ordered_lengths:
            end_index = index + length
            if end_index > len(text_tokens):
                continue
            candidate_key = tuple(keys[index:end_index])
            candidates = by_key.get(candidate_key)
            if not candidates:
                continue
            phrase_has_marker = any(
                _NASA_MARKERS.search(token.value)
                for token in text_tokens[index:end_index]
            )
            if phrase_has_marker and any(
                candidate.is_nasa_source for candidate in candidates
            ):
                candidates = [
                    candidate
                    for candidate in candidates
                    if candidate.is_nasa_source
                ]
            if len({normalize_surface(candidate.nsy) for candidate in candidates}) > 1:
                continue
            if any(
                text_tokens[position + 1].start > text_tokens[position].end
                and not text[
                    text_tokens[position].end : text_tokens[position + 1].start
                ].isspace()
                for position in range(index, end_index - 1)
            ):
                continue
            entry = sorted(
                candidates,
                key=lambda item: (
                    item.source_kind != "glossary_entry",
                    item.source_id,
                ),
            )[0]
            selected = (index, end_index, entry)
            break
        if selected is None:
            index += 1
        else:
            matches.append(selected)
            index = selected[1]
    return matches


def _content_word_count(text: str) -> int:
    return sum(
        1
        for token in tokenize(text)
        if comparison_key(token.value) not in _CONTENT_STOPWORDS
        and any(char.isalpha() for char in token.value)
    )


def translate(
    text_es: str,
    entries: list[GlossaryEntry],
    *,
    allow_derived: bool,
    trusted_nasa_terms: list[str] | None = None,
    trusted_entries: list[GlossaryEntry] | None = None,
    rule_corrections: list[tuple[str, str, str, str]] | None = None,
    version_entries: list[GlossaryEntry] | None = None,
) -> dict[str, Any]:
    rules_version, rules = _RULE_VERSION, _RULES
    trusted_entries = trusted_entries or entries
    sanitized_text, removed_tokens = _sanitize_unknown_nasa(
        text_es, trusted_entries, trusted_nasa_terms
    )
    text_tokens = tokenize(sanitized_text)
    nasa_entries = [
        GlossaryEntry(
            es=entry.nsy,
            nsy=entry.nsy,
            source_kind=entry.source_kind,
            source_id=entry.source_id,
            category=entry.category,
            herb_id=entry.herb_id,
            is_nasa_source=True,
        )
        for entry in trusted_entries
    ]
    matches = _matches(
        sanitized_text,
        text_tokens,
        entries + nasa_entries,
    )
    spans = [
        (text_tokens[start].start, text_tokens[end - 1].end, entry)
        for start, end, entry in matches
    ]

    pieces: list[TranslationSegment] = []
    cursor = 0
    for position, (start, end, entry) in enumerate(spans):
        if start > cursor:
            pieces.append(
                TranslationSegment(
                    es=sanitized_text[cursor:start],
                    nsy=None,
                    tier=3,
                    status="conservado_en_español",
                    source={"kind": "none", "id": None},
                )
            )
        pieces.append(
            TranslationSegment(
                es=sanitized_text[start:end],
                nsy=normalize_surface(entry.nsy),
                tier=1,
                status="traducido",
                source={"kind": entry.source_kind, "id": entry.source_id},
            )
        )
        cursor = end

        if position + 1 < len(spans):
            next_start = spans[position + 1][0]
            gap = sanitized_text[cursor:next_start]
            rule = rules.get("R-CONJUNCTION")
            pattern = re.compile(r"^(\s*)y(\s*)$", re.IGNORECASE)
            conjunction = pattern.fullmatch(gap)
            left_entry = entry
            right_entry = spans[position + 1][2]
            if (
                allow_derived
                and rule
                and int(rule["min_evidence"]) >= 2
                and conjunction
                and left_entry.nsy
                and right_entry.nsy
                and left_entry.herb_id
                and right_entry.herb_id
                and left_entry.herb_id != right_entry.herb_id
            ):
                suggested_nsy = (
                    f"{conjunction.group(1)}{rule['target']}"
                    f"{conjunction.group(2)}"
                )
                correction = next(
                    (
                        corrected
                        for rule_id, es_value, nasa_value, corrected in (
                            rule_corrections or []
                        )
                        if rule_id == rule["id"]
                        and comparison_key(es_value) == comparison_key(gap)
                        and comparison_key(nasa_value)
                        == comparison_key(suggested_nsy)
                    ),
                    None,
                )
                if correction is not None:
                    leading = re.match(r"^\s*", suggested_nsy)
                    trailing = re.search(r"\s*$", suggested_nsy)
                    corrected = normalize_surface(correction)
                    leading_space = leading.group() if leading else ""
                    trailing_space = trailing.group() if trailing else ""
                    generated_nsy = f"{leading_space}{corrected}{trailing_space}"
                else:
                    generated_nsy = suggested_nsy
                pieces.append(
                    TranslationSegment(
                        es=conjunction.group(),
                        nsy=generated_nsy,
                        tier=2,
                        status="no_verificada",
                        source={"kind": "rule", "id": rule["id"]},
                        evidence={
                            "rule_version": rules_version,
                            "confidence": rule["confidence"],
                            "description": rule["evidence"],
                            "pieces": [left_entry.source_id, right_entry.source_id],
                        },
                    )
                )
                cursor = next_start

    if cursor < len(sanitized_text):
        pieces.append(
            TranslationSegment(
                es=sanitized_text[cursor:],
                nsy=None,
                tier=3,
                status="conservado_en_español",
                source={"kind": "none", "id": None},
            )
        )
    if not pieces and sanitized_text:
        pieces.append(
            TranslationSegment(
                es=sanitized_text,
                nsy=None,
                tier=3,
                status="conservado_en_español",
                source={"kind": "none", "id": None},
            )
        )

    # Adjacent translated spans may leave an empty T3 segment; discard it.
    pieces = [piece for piece in pieces if piece.es or piece.nsy]
    counts = {tier: 0 for tier in (1, 2, 3)}
    for piece in pieces:
        counts[piece.tier] += _content_word_count(piece.es)
    total = sum(counts.values())
    coverage = {
        f"t{tier}": (count / total if total else 0.0)
        for tier, count in counts.items()
    }
    version_material = "\n".join(
        f"{entry.source_kind}:{entry.source_id}:{entry.es}:{entry.nsy}"
        for entry in sorted(
            version_entries or entries,
            key=lambda item: (item.source_kind, item.source_id, item.es),
        )
    )
    version_material += "\n" + "\n".join(
        "\x1f".join(correction)
        for correction in sorted(rule_corrections or [])
    )
    glossary_version = hashlib.sha256(
        (version_material + _RULE_VERSION).encode("utf-8")
    ).hexdigest()[:16]
    return {
        "text_nsy": "".join(piece.nsy if piece.nsy is not None else piece.es for piece in pieces),
        "text_es": sanitized_text,
        "segments": [piece.as_dict() for piece in pieces],
        "coverage": coverage,
        "glossary_version": glossary_version,
        "removed_unknown_tokens": len(removed_tokens),
        "removed_unknown_token_spans": removed_tokens,
    }

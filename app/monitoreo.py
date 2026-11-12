"""
monitoreo.py — groundedness check simple, basado en solapamiento léxico.

Objetivo: una señal de monitoreo BARATA (cero llamadas a Gemini/LLM) para
detectar oraciones de una respuesta que no tienen respaldo obvio en el
contexto recuperado. Es deliberadamente simple:

- No es un chequeo semántico (no usa embeddings ni un LLM juez).
- Es un heurístico de solapamiento de palabras por oración.
- Sirve como primera alarma barata, no como prueba definitiva de
  alucinación — una oración con bajo overlap puede estar bien parafraseada,
  y una con overlap alto puede igual estar mal interpretada.

Para un chequeo más fino a futuro, la opción natural es comparar el
embedding de cada oración contra los embeddings de los chunks (mismo
gemini-embedding-001 que ya se usa), pero eso cuesta una llamada extra
a Gemini por respuesta — se deja fuera de este checkpoint a propósito.
"""

from __future__ import annotations

import re
from typing import Any, TypedDict

_WORD_RE = re.compile(r"[a-záéíóúñü0-9]+", re.IGNORECASE)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


class SentenceCheck(TypedDict):
    sentence: str
    overlap: float
    grounded: bool


class GroundednessReport(TypedDict):
    sentences: list[SentenceCheck]
    grounded_ratio: float


def tokenize(text: str) -> set[str]:
    """Palabras en minúscula, descartando las de 2 letras o menos (artículos, preposiciones)."""
    return {w for w in _WORD_RE.findall(text.lower()) if len(w) > 2}


def split_sentences(text: str) -> list[str]:
    return [s for s in _SENTENCE_SPLIT_RE.split(text.strip()) if s]


def _sentence_overlap(sentence: str, context_tokens: set[str]) -> float:
    sent_tokens = tokenize(sentence)
    if not sent_tokens:
        return 1.0  # oración trivial/vacía: no la penalizamos
    return len(sent_tokens & context_tokens) / len(sent_tokens)


def check_groundedness(
    answer: str, chunks: list[dict[str, Any]], threshold: float = 0.3
) -> GroundednessReport:
    """
    threshold=0.3: menos del 30% de las palabras "de contenido" de la
    oración aparecen en el contexto recuperado. Es un punto de partida
    conservador — bajarlo genera más falsos negativos (deja pasar
    alucinaciones), subirlo genera más falsos positivos (marca como
    "sin respaldo" paráfrasis legítimas).
    """
    context_tokens = tokenize(" ".join(c["content"] for c in chunks))

    sentences: list[SentenceCheck] = []
    for s in split_sentences(answer):
        overlap = _sentence_overlap(s, context_tokens)
        sentences.append({"sentence": s, "overlap": overlap, "grounded": overlap >= threshold})

    grounded_ratio = (
        sum(1 for s in sentences if s["grounded"]) / len(sentences) if sentences else 1.0
    )
    return {"sentences": sentences, "grounded_ratio": grounded_ratio}

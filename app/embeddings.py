"""
embeddings.py — cliente de Gemini para generar embeddings.

Dos detalles no negociables con gemini-embedding-001:

1. task_type: "RETRIEVAL_DOCUMENT" al indexar contenido, "RETRIEVAL_QUERY"
   al vectorizar la pregunta del usuario. Usar el mismo task_type para
   ambos casos es el error más común con este modelo — degrada el
   retrieval sin que sea obvio por qué (los vectores quedan optimizados
   para el caso equivocado).

2. Normalización: al truncar a output_dimensionality=768 (MRL), el vector
   NO queda normalizado a norma 1 automáticamente (a diferencia de modelos
   más nuevos como gemini-embedding-2, que sí normalizan en dimensiones
   no default). Se normaliza a mano antes de guardar, para que el operador
   <=> de pgvector se comporte de forma consistente.

Reintentos: se delegan al propio SDK vía HttpRetryOptions en vez de
reimplementar backoff a mano — es el mecanismo oficial y ya cubre 429/5xx.
"""

from __future__ import annotations

import math
import os
from typing import Literal, TypedDict

from google import genai
from google.genai import types

TaskType = Literal["RETRIEVAL_DOCUMENT", "RETRIEVAL_QUERY"]

MODEL_NAME = "gemini-embedding-001"
OUTPUT_DIMENSIONALITY = 768  # debe coincidir con vector(768) en la migración SQL

_client: genai.Client | None = None


class EmbeddingResult(TypedDict):
    values: list[float]
    truncated: bool | None
    token_count: float | None


def get_client() -> genai.Client:
    global _client
    if _client is None:
        _client = genai.Client(
            api_key=os.environ["GEMINI_API_KEY"],
            http_options=types.HttpOptions(
                retry_options=types.HttpRetryOptions(
                    attempts=5,
                    initial_delay=2.0,
                    max_delay=30.0,
                    exp_base=2.0,
                    http_status_codes=[429, 500, 503],
                )
            ),
        )
    return _client


def _normalize(vector: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in vector))
    return vector if norm == 0 else [v / norm for v in vector]


def embed_texts(texts: list[str], task_type: TaskType) -> list[EmbeddingResult]:
    """
    Embebe una lista de textos en UNA sola llamada — el batch nativo de
    `contents` evita N llamadas separadas (y N golpes de cuota) al indexar
    todo un Herb con sus tratamientos de una vez.

    El orden de salida respeta el orden de entrada. `truncated`/`token_count`
    vienen de Gemini y sirven para detectar si algún chunk se pasó del
    límite de tokens del modelo (2048) antes de que eso rompa el retrieval.
    """
    if not texts:
        return []

    client = get_client()
    config = types.EmbedContentConfig(
        task_type=task_type,
        output_dimensionality=OUTPUT_DIMENSIONALITY,
    )
    response = client.models.embed_content(
        model=MODEL_NAME,
        contents=texts,
        config=config,
    )

    results: list[EmbeddingResult] = []
    for embedding in response.embeddings:
        stats = embedding.statistics
        results.append(
            {
                "values": _normalize(embedding.values),
                "truncated": stats.truncated if stats else None,
                "token_count": stats.token_count if stats else None,
            }
        )
    return results


def embed_document(text: str) -> list[float]:
    """Atajo para un solo texto en modo indexación (usado por el worker)."""
    return embed_texts([text], "RETRIEVAL_DOCUMENT")[0]["values"]


def embed_query(text: str) -> list[float]:
    """Atajo para un solo texto en modo búsqueda (la pregunta del usuario en /search)."""
    return embed_texts([text], "RETRIEVAL_QUERY")[0]["values"]

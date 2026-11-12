"""
CHECKPOINT 2 — Embeddings
===========================
Toma un puñado de chunks (misma fuente que cp1) y los manda a
gemini-embedding-001. Muestra dimensión, preview del vector, si Gemini
truncó el texto, y confirma que el vector quedó normalizado (norma ≈ 1)
tras la normalización manual que hace embeddings.py.

También embebe una pregunta de ejemplo con task_type=RETRIEVAL_QUERY para
que se vea la diferencia de configuración frente al modo de indexación.

Uso:
    python -m app.checkpoints.cp2_embeddings

Nota: esto SÍ gasta cuota real de la API de Gemini. Por eso SAMPLE_SIZE
está limitado a pocos chunks — es una demo, no un backfill completo
(eso lo hace el worker de producción más adelante).
"""

from __future__ import annotations

import asyncio
import math
import time

from dotenv import load_dotenv

from app.carga import close_pool, fetch_herb_symptoms, fetch_herbs, get_pool
from app.chunking import build_all_chunks
from app.embeddings import embed_query, embed_texts

SAMPLE_SIZE = 3


def _norm(vector: list[float]) -> float:
    return math.sqrt(sum(v * v for v in vector))


async def main() -> None:
    load_dotenv()
    pool = await get_pool()

    try:
        herbs = await fetch_herbs(pool)
        herb_symptoms = await fetch_herb_symptoms(pool)
        chunks = build_all_chunks(herbs, herb_symptoms)[:SAMPLE_SIZE]

        print(f"Embebiendo {len(chunks)} chunks de muestra (SAMPLE_SIZE={SAMPLE_SIZE})...\n")

        t0 = time.perf_counter()
        results = embed_texts([c["content"] for c in chunks], "RETRIEVAL_DOCUMENT")
        elapsed = time.perf_counter() - t0

        for chunk, result in zip(chunks, results):
            preview = chunk["content"][:80] + ("..." if len(chunk["content"]) > 80 else "")
            print(f"[{chunk['source_type']}] source_id={chunk['source_id']}")
            print(f"  texto: {preview}")
            print(f"  dimensión del vector: {len(result['values'])}")
            print(f"  primeros 5 valores: {[round(v, 4) for v in result['values'][:5]]}")
            print(f"  norma tras normalizar: {_norm(result['values']):.6f}  (debe ser ≈ 1.0)")
            print(f"  truncated por Gemini: {result['truncated']}")
            print(f"  token_count: {result['token_count']}")
            print()

        print(f"Tiempo total ({len(chunks)} textos, 1 sola llamada batch): {elapsed:.2f}s\n")

        # Pregunta de ejemplo, con task_type distinto a propósito para mostrar el contraste
        pregunta = "¿qué planta sirve para el dolor de cabeza?"
        t0 = time.perf_counter()
        query_vector = embed_query(pregunta)
        elapsed_q = time.perf_counter() - t0

        print("=== Pregunta de ejemplo (task_type=RETRIEVAL_QUERY) ===")
        print(f"  pregunta: {pregunta}")
        print(f"  dimensión: {len(query_vector)}")
        print(f"  norma: {_norm(query_vector):.6f}")
        print(f"  tiempo: {elapsed_q:.2f}s")

    finally:
        await close_pool()


if __name__ == "__main__":
    asyncio.run(main())

"""
CHECKPOINT 3 — Retrieval híbrido
==================================
Dada una pregunta, embebe la query (task_type=RETRIEVAL_QUERY), corre la
búsqueda por coseno y la léxica POR SEPARADO contra tbl_herb_embedding,
y muestra ambas listas + el resultado de la fusión RRF (top-5 final) —
así se ve exactamente qué aporta cada una antes de fusionarlas.

Este checkpoint necesita datos reales en tbl_herb_embedding. Si la tabla
está vacía, corre con --seed para insertar los mismos 3 chunks de muestra
que usa cp2_embeddings.py (gasta cuota real de Gemini, una sola vez).

Uso:
    python -m app.checkpoints.cp3_retrieval "¿qué planta sirve para el dolor de cabeza?"
    python -m app.checkpoints.cp3_retrieval "¿qué planta sirve para el dolor de cabeza?" --seed
"""

from __future__ import annotations

import asyncio
import sys

from dotenv import load_dotenv

from app.carga import close_pool, fetch_herb_symptoms, fetch_herbs, get_pool
from app.chunking import build_all_chunks
from app.embeddings import embed_query, embed_texts
from app.indice import cosine_search, hybrid_search, lexical_search, upsert_embedding

SAMPLE_SIZE = 3
DEFAULT_QUESTION = "¿qué planta sirve para el dolor de cabeza?"


async def _seed(pool) -> None:
    """Inserta chunks de muestra para tener algo contra qué buscar en la demo."""
    herbs = await fetch_herbs(pool)
    herb_symptoms = await fetch_herb_symptoms(pool)
    chunks = build_all_chunks(herbs, herb_symptoms)[:SAMPLE_SIZE]
    results = embed_texts([c["content"] for c in chunks], "RETRIEVAL_DOCUMENT")

    for chunk, result in zip(chunks, results):
        await upsert_embedding(
            pool,
            herb_id=chunk["herb_id"],
            source_type=chunk["source_type"],
            source_id=chunk["source_id"],
            content=chunk["content"],
            embedding=result["values"],
        )
    print(f"Sembrados {len(chunks)} chunks de muestra en tbl_herb_embedding.\n")


def _print_rows(title: str, rows: list[dict], score_key: str) -> None:
    print(f"--- {title} ---")
    if not rows:
        print("  (sin resultados)")
    for i, row in enumerate(rows[:5], start=1):
        preview = row["content"][:70] + ("..." if len(row["content"]) > 70 else "")
        print(f"  {i}. [{row['source_type']}] {row['source_id']}  {score_key}={row[score_key]:.4f}")
        print(f"     {preview}")
    print()


async def main() -> None:
    load_dotenv()
    args = sys.argv[1:]
    seed = "--seed" in args
    args = [a for a in args if a != "--seed"]
    pregunta = args[0] if args else DEFAULT_QUESTION

    pool = await get_pool()
    try:
        if seed:
            await _seed(pool)

        query_vector = embed_query(pregunta)

        cosine_rows = await cosine_search(pool, query_vector, limit=20)
        lexical_rows = await lexical_search(pool, pregunta, limit=20)

        print(f"Pregunta: {pregunta}\n")
        _print_rows("Lista A — coseno (pgvector, distance ↓ = más similar)", cosine_rows, "distance")
        _print_rows("Lista B — léxico (tsvector/ts_rank, rank ↑ = mejor match)", lexical_rows, "rank")

        fused = await hybrid_search(pool, pregunta, query_vector, top_k=5, candidate_limit=20)

        print("--- Fusión RRF (top-5 final, esto es lo que ve generacion.py) ---")
        if not fused:
            print("  (sin resultados — ¿corriste con --seed o ya cargaste el corpus real?)")
        for i, row in enumerate(fused, start=1):
            preview = row["content"][:70] + ("..." if len(row["content"]) > 70 else "")
            print(
                f"  {i}. [{row['source_type']}] {row['source_id']}  "
                f"rrf_score={row['rrf_score']:.4f}  "
                f"(cosine_rank={row['cosine_rank']}, lexical_rank={row['lexical_rank']})"
            )
            print(f"     {preview}")

    finally:
        await close_pool()


if __name__ == "__main__":
    asyncio.run(main())

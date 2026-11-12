"""
indice.py — capa de búsqueda y escritura contra tbl_herb_embedding.

Tres cosas viven acá:
1. cosine_search / lexical_search: las dos listas rankeadas por separado
   (pgvector <=> y tsvector/ts_rank nativo de Postgres, respectivamente).
2. reciprocal_rank_fusion: combina ambas listas usando solo el RANK de
   cada una (no el score crudo) — ver la nota en la función para el porqué.
3. upsert_embedding / delete_embeddings_for_herb: las escrituras que usa
   el worker de BullMQ al reindexar.

Nota sobre asyncpg + pgvector: asyncpg no conoce el tipo `vector` de forma
nativa. En vez de agregar la dependencia `pgvector` solo para el registro
de codec, se manda el vector como string literal Postgres (`[0.1,0.2,...]`)
y se castea con `::vector` en el SQL — es una línea de más pero cero
dependencias nuevas para un corpus de este tamaño.
"""

from __future__ import annotations

from typing import Any

import asyncpg

RRF_K = 60  # constante estándar de la literatura de RRF, no hace falta tunearla


def _to_pgvector_literal(vector: list[float]) -> str:
    return "[" + ",".join(f"{v:.8f}" for v in vector) + "]"


async def upsert_embedding(
    pool: asyncpg.Pool,
    herb_id: str,
    source_type: str,
    source_id: str,
    content: str,
    embedding: list[float],
) -> None:
    """Idempotente: si (herb_id, source_type, source_id) ya existe, actualiza en vez de duplicar."""
    await pool.execute(
        """
        INSERT INTO tbl_herb_embedding
            (embedding_id, herb_id, source_type, source_id, content, embedding, updated_at)
        VALUES
            (gen_random_uuid()::text, $1, $2, $3, $4, $5::vector, now())
        ON CONFLICT (herb_id, source_type, source_id)
        DO UPDATE SET
            content    = EXCLUDED.content,
            embedding  = EXCLUDED.embedding,
            updated_at = now()
        """,
        herb_id,
        source_type,
        source_id,
        content,
        _to_pgvector_literal(embedding),
    )


async def delete_embeddings_for_herb(pool: asyncpg.Pool, herb_id: str) -> None:
    """Usado cuando el job de BullMQ llega con action='delete'."""
    await pool.execute("DELETE FROM tbl_herb_embedding WHERE herb_id = $1", herb_id)


async def cosine_search(
    pool: asyncpg.Pool, query_embedding: list[float], limit: int = 20
) -> list[dict[str, Any]]:
    """Lista A: más cercano primero (distance ascendente = más similar)."""
    rows = await pool.fetch(
        """
        SELECT embedding_id, herb_id, source_type, source_id, content,
               embedding <=> $1::vector AS distance
        FROM tbl_herb_embedding
        ORDER BY embedding <=> $1::vector
        LIMIT $2
        """,
        _to_pgvector_literal(query_embedding),
        limit,
    )
    return [dict(r) for r in rows]


async def lexical_search(
    pool: asyncpg.Pool, query_text: str, limit: int = 20
) -> list[dict[str, Any]]:
    """Lista B: búsqueda léxica nativa de Postgres (to_tsvector/ts_rank), sin librería BM25 aparte."""
    rows = await pool.fetch(
        """
        SELECT embedding_id, herb_id, source_type, source_id, content,
               ts_rank(to_tsvector('spanish', content), plainto_tsquery('spanish', $1)) AS rank
        FROM tbl_herb_embedding
        WHERE to_tsvector('spanish', content) @@ plainto_tsquery('spanish', $1)
        ORDER BY rank DESC
        LIMIT $2
        """,
        query_text,
        limit,
    )
    return [dict(r) for r in rows]


def reciprocal_rank_fusion(
    cosine_rows: list[dict[str, Any]],
    lexical_rows: list[dict[str, Any]],
    k: int = RRF_K,
    top_k: int = 5,
) -> list[dict[str, Any]]:
    """
    RRF en vez de suma ponderada: coseno vive en una escala fija ([0,2] como
    distancia) pero ts_rank no tiene rango acotado y varía mucho según la
    pregunta. Ponderar scores crudos ('alpha*coseno + (1-alpha)*bm25')
    obligaría a normalizar ambos por consulta, algo frágil con un corpus
    chico. RRF solo usa la POSICIÓN de cada chunk en cada lista, así que
    es inmune a esas diferencias de escala.
    """
    scores: dict[str, float] = {}
    meta: dict[str, dict[str, Any]] = {}
    ranks: dict[str, dict[str, int]] = {}

    for rank, row in enumerate(cosine_rows, start=1):
        key = row["embedding_id"]
        scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
        meta[key] = row
        ranks.setdefault(key, {})["cosine_rank"] = rank

    for rank, row in enumerate(lexical_rows, start=1):
        key = row["embedding_id"]
        scores[key] = scores.get(key, 0.0) + 1.0 / (k + rank)
        meta.setdefault(key, row)
        ranks.setdefault(key, {})["lexical_rank"] = rank

    fused = [
        {
            "herb_id": meta[key]["herb_id"],
            "source_type": meta[key]["source_type"],
            "source_id": meta[key]["source_id"],
            "content": meta[key]["content"],
            "cosine_rank": ranks[key].get("cosine_rank"),
            "lexical_rank": ranks[key].get("lexical_rank"),
            "rrf_score": score,
        }
        for key, score in scores.items()
    ]
    fused.sort(key=lambda x: x["rrf_score"], reverse=True)
    return fused[:top_k]


async def hybrid_search(
    pool: asyncpg.Pool,
    query_text: str,
    query_embedding: list[float],
    top_k: int = 5,
    candidate_limit: int = 20,
) -> list[dict[str, Any]]:
    """Punto de entrada que usará POST /search en main.py."""
    cosine_rows = await cosine_search(pool, query_embedding, limit=candidate_limit)
    lexical_rows = await lexical_search(pool, query_text, limit=candidate_limit)
    return reciprocal_rank_fusion(cosine_rows, lexical_rows, top_k=top_k)

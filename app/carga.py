"""
carga.py — capa de acceso a datos.

Trae filas crudas de Herb y HerbSymptom desde Postgres, sin transformar
texto ni generar embeddings. Esa lógica vive en cp1_chunking.py / embeddings.py.

Usa asyncpg directamente (no SQLAlchemy) porque el volumen de queries es
pequeño y no necesitamos un ORM del lado Python — el modelo de datos ya
vive en Prisma, esto solo lee.
"""

from __future__ import annotations

import os
from typing import Any

import asyncpg

_pool: asyncpg.Pool | None = None
_glossary_pool: asyncpg.Pool | None = None


async def get_pool() -> asyncpg.Pool:
    """Crea (una sola vez) y reutiliza el pool de conexiones."""
    global _pool
    if _pool is None:
        dsn = os.environ["DATABASE_URL"]
        _pool = await asyncpg.create_pool(dsn=dsn, min_size=1, max_size=5)
    return _pool


async def get_glossary_pool() -> asyncpg.Pool:
    """Pool dedicado a la lectura del glosario con credenciales de solo lectura."""
    global _glossary_pool
    if _glossary_pool is None:
        dsn = os.environ["GLOSSARY_DATABASE_URL"]
        _glossary_pool = await asyncpg.create_pool(
            dsn=dsn,
            min_size=1,
            max_size=3,
            server_settings={"default_transaction_read_only": "on"},
        )
    return _glossary_pool


async def close_pool() -> None:
    global _pool, _glossary_pool
    if _pool is not None:
        await _pool.close()
        _pool = None
    if _glossary_pool is not None:
        await _glossary_pool.close()
        _glossary_pool = None


async def fetch_herbs(pool: asyncpg.Pool) -> list[dict[str, Any]]:
    """Todas las plantas — insumo para el chunk HERB_PROFILE."""
    rows = await pool.fetch(
        """
        SELECT herb_id, herb_name, herb_description, herb_cultivator, herb_important
        FROM tbl_herb
        ORDER BY herb_name
        """
    )
    return [dict(r) for r in rows]


async def fetch_herb_symptoms(pool: asyncpg.Pool) -> list[dict[str, Any]]:
    """Todos los tratamientos (herb x symptom) — insumo para chunks HERB_SYMPTOM."""
    rows = await pool.fetch(
        """
        SELECT
            t.herb_id,
            t.symptom_id,
            s.sym_name,
            t.tre_parts_plant,
            t.tre_prepare,
            t.tre_apply
        FROM tbl_treatment t
        JOIN tbl_symptom s ON s.symptom_id = t.symptom_id
        ORDER BY t.herb_id
        """
    )
    return [dict(r) for r in rows]


async def fetch_herb_by_id(pool: asyncpg.Pool, herb_id: str) -> dict[str, Any] | None:
    """Usado por el worker de BullMQ cuando reindexa un solo Herb (action='upsert')."""
    row = await pool.fetchrow(
        """
        SELECT herb_id, herb_name, herb_description, herb_cultivator, herb_important
        FROM tbl_herb
        WHERE herb_id = $1
        """,
        herb_id,
    )
    return dict(row) if row else None


async def fetch_herb_symptoms_by_herb_id(pool: asyncpg.Pool, herb_id: str) -> list[dict[str, Any]]:
    """Idem, pero para los tratamientos de ese herb_id puntual."""
    rows = await pool.fetch(
        """
        SELECT
            t.herb_id,
            t.symptom_id,
            s.sym_name,
            t.tre_parts_plant,
            t.tre_prepare,
            t.tre_apply
        FROM tbl_treatment t
        JOIN tbl_symptom s ON s.symptom_id = t.symptom_id
        WHERE t.herb_id = $1
        """,
        herb_id,
    )
    return [dict(r) for r in rows]

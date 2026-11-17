from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

import asyncpg

from app.translation.engine import GlossaryEntry

_CACHE_TTL_SECONDS = 60


@dataclass(frozen=True)
class GlossarySnapshot:
    entries: tuple[GlossaryEntry, ...]
    treatments: tuple[GlossaryEntry, ...]
    rule_corrections: tuple[tuple[str, str, str, str], ...]
    loaded_at: float


_snapshot: GlossarySnapshot | None = None


def invalidate_glossary_cache() -> None:
    global _snapshot
    _snapshot = None


async def load_glossary(pool: asyncpg.Pool) -> GlossarySnapshot:
    global _snapshot
    if _snapshot and time.monotonic() - _snapshot.loaded_at < _CACHE_TTL_SECONDS:
        return _snapshot

    herb_rows = await pool.fetch(
        """
        SELECT
            id, herb_id, spanish_name_normalized AS es,
            nasa_name_normalized AS nsy
        FROM tbl_glossary_herb
        WHERE status = 'VALIDATED'
          AND spanish_name_normalized IS NOT NULL
          AND nasa_name_normalized IS NOT NULL
          AND btrim(spanish_name_normalized) <> ''
          AND btrim(nasa_name_normalized) <> ''
        """
    )
    term_rows = await pool.fetch(
        """
        SELECT
            id, source_herb_id, es_term_normalized AS es,
            nasa_term_normalized AS nsy, category
        FROM tbl_glossary_term
        WHERE status = 'VALIDATED'
          AND es_term_normalized IS NOT NULL
          AND nasa_term_normalized IS NOT NULL
          AND btrim(es_term_normalized) <> ''
          AND btrim(nasa_term_normalized) <> ''
        """
    )
    treatment_rows = await pool.fetch(
        """
        SELECT
            id, herb_id,
            spanish_parts_normalized, nasa_parts_normalized,
            spanish_symptom_normalized, nasa_symptom_normalized,
            spanish_prepare_normalized, nasa_prepare_normalized,
            spanish_apply_normalized, nasa_apply_normalized
        FROM tbl_glossary_treatment
        WHERE status = 'VALIDATED'
        """
    )
    correction_rows = await pool.fetch(
        """
        SELECT rule_id, es_text, nasa_text, corrected_nasa_text
        FROM tbl_translation_review
        WHERE status = 'REVIEWED'
          AND decision = 'INCORRECT'
          AND corrected_nasa_text IS NOT NULL
          AND btrim(corrected_nasa_text) <> ''
        """
    )

    entries = [
        GlossaryEntry(
            str(row["es"]), str(row["nsy"]), "glossary_entry",
            str(row["id"]), "PLANT", str(row["herb_id"])
        )
        for row in herb_rows
    ]
    entries.extend(
        GlossaryEntry(
            str(row["es"]),
            str(row["nsy"]),
            "term",
            str(row["id"]),
            str(row["category"]),
            str(row["source_herb_id"]),
        )
        for row in term_rows
    )
    treatments: list[GlossaryEntry] = []
    treatment_fields = (
        ("spanish_parts_normalized", "nasa_parts_normalized", "PLANT_PART"),
        ("spanish_symptom_normalized", "nasa_symptom_normalized", "SYMPTOM"),
        ("spanish_prepare_normalized", "nasa_prepare_normalized", "FORMULA"),
        ("spanish_apply_normalized", "nasa_apply_normalized", "FORMULA"),
    )
    for row in treatment_rows:
        for es_field, nsy_field, category in treatment_fields:
            es, nsy = row[es_field], row[nsy_field]
            if es and nsy and str(es).strip() and str(nsy).strip():
                treatments.append(
                    GlossaryEntry(
                        str(es),
                        str(nsy),
                        "glossary_entry",
                        str(row["id"]),
                        category,
                        str(row["herb_id"]),
                    )
                )

    _snapshot = GlossarySnapshot(
        entries=tuple(entries),
        treatments=tuple(treatments),
        rule_corrections=tuple(
            (
                str(row["rule_id"]),
                str(row["es_text"]),
                str(row["nasa_text"]),
                str(row["corrected_nasa_text"]),
            )
            for row in correction_rows
        ),
        loaded_at=time.monotonic(),
    )
    return _snapshot


def entries_for_request(
    snapshot: GlossarySnapshot, chunk_refs: list[dict[str, Any]]
) -> list[GlossaryEntry]:
    if not chunk_refs:
        return list(snapshot.entries)
    symptom_herb_ids = {
        str(ref["herb_id"])
        for ref in chunk_refs
        if ref["source_type"] == "HERB_SYMPTOM"
    }
    return list(snapshot.entries) + [
        entry
        for entry in snapshot.treatments
        if entry.herb_id in symptom_herb_ids
    ]

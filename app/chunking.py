"""
chunking.py — reglas de construcción de texto a partir de las filas crudas
de Herb y HerbSymptom.

Es puro (sin I/O de ningún tipo): recibe dicts, devuelve dicts con el texto
final. Lo usan tanto cp1_chunking.py (demo) como el worker de producción,
para no duplicar la regla de concatenación en dos lugares distintos.
"""

from __future__ import annotations

from typing import Any, TypedDict


class Chunk(TypedDict):
    herb_id: str
    source_type: str  # "HERB_PROFILE" | "HERB_SYMPTOM"
    source_id: str
    content: str


def _clean(parts: list[str | None]) -> list[str]:
    """Filtra None y strings vacíos para no meter literales 'None' en el texto."""
    return [p.strip() for p in parts if p and p.strip()]


def build_herb_profile_chunk(herb: dict[str, Any]) -> Chunk:
    """name + description + cultivator + important (los dos últimos opcionales)."""
    parts = _clean(
        [
            herb["herb_name"],
            herb["herb_description"],
            herb.get("herb_cultivator"),
            herb.get("herb_important"),
        ]
    )
    return {
        "herb_id": herb["herb_id"],
        "source_type": "HERB_PROFILE",
        "source_id": herb["herb_id"],
        "content": ". ".join(parts),
    }


def build_herb_symptom_chunk(row: dict[str, Any]) -> Chunk:
    """symptom.name + partes + preparación + aplicación (esta última opcional)."""
    base = _clean([row["sym_name"]])
    labeled = _clean(
        [
            f"Partes: {row['tre_parts_plant']}" if row.get("tre_parts_plant") else None,
            f"Preparación: {row['tre_prepare']}" if row.get("tre_prepare") else None,
            f"Aplicación: {row['tre_apply']}" if row.get("tre_apply") else None,
        ]
    )
    return {
        "herb_id": row["herb_id"],
        "source_type": "HERB_SYMPTOM",
        # convención de la spec: "herbId_symptomId"
        "source_id": f"{row['herb_id']}_{row['symptom_id']}",
        "content": ". ".join(base + labeled),
    }


def build_all_chunks(herbs: list[dict], herb_symptoms: list[dict]) -> list[Chunk]:
    """Corpus completo — usado por un reindex total (backfill inicial)."""
    chunks = [build_herb_profile_chunk(h) for h in herbs]
    chunks += [build_herb_symptom_chunk(hs) for hs in herb_symptoms]
    return chunks


def build_chunks_for_herb(herb: dict, herb_symptoms_for_herb: list[dict]) -> list[Chunk]:
    """Un solo herb_id — usado por el worker cuando llega action='upsert'."""
    chunks = [build_herb_profile_chunk(herb)]
    chunks += [build_herb_symptom_chunk(hs) for hs in herb_symptoms_for_herb]
    return chunks

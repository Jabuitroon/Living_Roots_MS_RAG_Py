"""
CHECKPOINT 0 — Corpus crudo
============================
Objetivo de la demo: mostrar "lo que hay" en la base antes de tocar nada.
Conecta a Postgres, trae las filas de Herb y HerbSymptom(+Symptom) tal cual
están guardadas, y corre un par de chequeos de salud básicos.

No hay chunking, no hay embeddings, no hay llamadas a Gemini acá — eso
empieza en cp1_chunking.py.

Uso:
    cd rag-service
    python -m app.checkpoints.cp0_corpus
"""

from __future__ import annotations

import asyncio
import json

from dotenv import load_dotenv

from app.carga import close_pool, fetch_herb_symptoms, fetch_herbs, get_pool


def _preview(rows: list[dict], n: int = 3) -> None:
    for row in rows[:n]:
        print(json.dumps(row, indent=2, ensure_ascii=False, default=str))
        print("-" * 40)
    if len(rows) > n:
        print(f"... ({len(rows) - n} filas más, no mostradas)")


async def main() -> None:
    load_dotenv()
    pool = await get_pool()

    try:
        herbs = await fetch_herbs(pool)
        herb_symptoms = await fetch_herb_symptoms(pool)

        print(f"\n=== tbl_herb: {len(herbs)} filas ===")
        _preview(herbs)

        print(f"\n=== tbl_treatment (join tbl_symptom): {len(herb_symptoms)} filas ===")
        _preview(herb_symptoms)

        # Chequeos de salud del corpus antes de pasar a cp1_chunking.
        # Si algo de esto falla, hay que arreglar los datos ANTES de embeber,
        # porque un chunk vacío o roto contamina el retrieval más adelante.
        sin_descripcion = [h["herb_id"] for h in herbs if not h["herb_description"]]
        ids_herbs = {h["herb_id"] for h in herbs}
        ids_con_tratamiento = {hs["herb_id"] for hs in herb_symptoms}
        huerfanos = ids_con_tratamiento - ids_herbs
        sin_tratamientos = ids_herbs - ids_con_tratamiento

        print("\n=== Chequeos de salud del corpus ===")
        print(f"Herbs totales:                {len(herbs)}")
        print(f"Tratamientos totales:          {len(herb_symptoms)}")
        print(f"Herbs sin descripción:         {len(sin_descripcion)}  {sin_descripcion[:5]}")
        print(f"Tratamientos con herb_id huérfano (no debería pasar, hay FK): {len(huerfanos)}")
        print(f"Herbs sin ningún tratamiento asociado (solo tendrán chunk HERB_PROFILE): {len(sin_tratamientos)}")

    finally:
        await close_pool()


if __name__ == "__main__":
    asyncio.run(main())

"""
CHECKPOINT 1 — Chunking
========================
Toma el mismo pull crudo de cp0 y aplica las reglas de construcción de
texto definidas en chunking.py. Imprime cada chunk resultante, agrupado
por planta, para mostrar exactamente qué texto es el que se va a
mandar a Gemini en cp2.

No llama a Gemini todavía — eso es cp2_embeddings.py.

Uso:
    python -m app.checkpoints.cp1_chunking
"""

from __future__ import annotations

import asyncio
from collections import defaultdict

from dotenv import load_dotenv

from app.carga import close_pool, fetch_herb_symptoms, fetch_herbs, get_pool
from app.chunking import build_all_chunks


async def main() -> None:
    load_dotenv()
    pool = await get_pool()

    try:
        herbs = await fetch_herbs(pool)
        herb_symptoms = await fetch_herb_symptoms(pool)
        chunks = build_all_chunks(herbs, herb_symptoms)

        by_herb: dict[str, list[dict]] = defaultdict(list)
        for c in chunks:
            by_herb[c["herb_id"]].append(c)

        print(
            f"\nTotal chunks generados: {len(chunks)} "
            f"(de {len(herbs)} herbs + {len(herb_symptoms)} tratamientos)\n"
        )

        # Muestra las primeras 3 plantas completas (perfil + todos sus tratamientos)
        nombres = {h["herb_id"]: h["herb_name"] for h in herbs}
        for herb_id in list(by_herb.keys())[:3]:
            print(f"=== {nombres.get(herb_id, herb_id)} ({herb_id}) ===")
            for c in by_herb[herb_id]:
                print(f"  [{c['source_type']}] source_id={c['source_id']}")
                print(f"    content: {c['content']}")
                print(f"    len: {len(c['content'])} caracteres")
            print()

        if len(by_herb) > 3:
            print(f"... ({len(by_herb) - 3} plantas más, no mostradas)\n")

        # Chequeos de calidad antes de gastar cuota de Gemini en cp2.
        # Un chunk corto o con "None" colado significa un dato faltante
        # que hay que arreglar en la base, no en el código de chunking.
        vacios = [c for c in chunks if len(c["content"]) < 10]
        sospechosos_none = [c for c in chunks if "None" in c["content"]]

        print("=== Chequeos ===")
        print(f"Chunks demasiado cortos (<10 chars): {len(vacios)}")
        for c in vacios:
            print(f"  -> {c['source_type']} {c['source_id']}: {c['content']!r}")
        print(f"Chunks con literal 'None' colado: {len(sospechosos_none)}")

    finally:
        await close_pool()


if __name__ == "__main__":
    asyncio.run(main())

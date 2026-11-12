"""
CHECKPOINT 4 — Generación (prompt aumentado)
===============================================
Toma el top-5 de retrieval (mismo hybrid_search de cp3) y arma el prompt
exacto (system + user) que NestJS mandaría a Groq. Este checkpoint NO
llama a ningún LLM — coherente con la decisión de la spec: Python solo
prepara el prompt, la generación queda del lado de NestJS.

Uso:
    python -m app.checkpoints.cp4_generacion "¿qué planta sirve para el dolor de cabeza?"

Requiere datos reales en tbl_herb_embedding (correr cp3 con --seed antes,
o ya tener el corpus real cargado).
"""

from __future__ import annotations

import asyncio
import sys

from dotenv import load_dotenv

from app.carga import close_pool, get_pool
from app.embeddings import embed_query
from app.generacion import build_augmented_prompt
from app.indice import hybrid_search

DEFAULT_QUESTION = "¿qué planta sirve para el dolor de cabeza?"


async def main() -> None:
    load_dotenv()
    pregunta = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_QUESTION

    pool = await get_pool()
    try:
        query_vector = embed_query(pregunta)
        chunks = await hybrid_search(pool, pregunta, query_vector, top_k=5, candidate_limit=20)

        print(f"Chunks recuperados: {len(chunks)}\n")

        prompt = build_augmented_prompt(pregunta, chunks)

        print("=== SYSTEM (system message a Groq) ===")
        print(prompt["system"])
        print()
        print("=== USER (user message a Groq) ===")
        print(prompt["user"])
        print()

        # Chequeo de forma (no de contenido): ¿el prompt referencia efectivamente
        # los herb_id que trajo el retrieval? El chequeo de groundedness real
        # sobre la RESPUESTA generada es cp5_produccion.py.
        herb_ids_en_contexto = {c["herb_id"] for c in chunks}
        referenciados = [hid for hid in herb_ids_en_contexto if hid in prompt["user"]]
        print(
            f"herb_id recuperados: {len(herb_ids_en_contexto)}, "
            f"referenciados en el prompt: {len(referenciados)}"
        )

    finally:
        await close_pool()


if __name__ == "__main__":
    asyncio.run(main())

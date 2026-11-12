"""
CHECKPOINT 5 — Producción: groundedness + latencias
=====================================================
Cierra el pipeline con un chequeo de monitoreo simple: dado el retrieval
(igual que cp3/cp4) y una respuesta YA GENERADA (por Groq, del lado
NestJS), calcula qué tan respaldada está esa respuesta en el contexto
recuperado (groundedness léxico) y loguea la latencia de cada etapa que
corre en Python.

La respuesta se pasa a mano porque este microservicio NO llama al LLM
(ver generacion.py). En producción, este chequeo lo dispararía NestJS
después de recibir la respuesta de Groq — acá se simula pasándola por
argumento para poder demostrarlo de forma aislada.

Uso:
    python -m app.checkpoints.cp5_produccion \
        "¿qué planta sirve para el dolor de cabeza?" \
        "La caléndula ayuda con problemas de la piel y molestias digestivas. El jengibre cura la migraña crónica en dos días."

Si no se pasan argumentos, corre con una pregunta/respuesta de ejemplo
donde la segunda oración es a propósito una afirmación sin respaldo, para
que se vea el chequeo detectándola.
"""

from __future__ import annotations

import asyncio
import sys
import time

from dotenv import load_dotenv

from app.carga import close_pool, get_pool
from app.embeddings import embed_query
from app.indice import hybrid_search
from app.monitoreo import check_groundedness

DEFAULT_QUESTION = "¿qué planta sirve para el dolor de cabeza?"
DEFAULT_ANSWER = (
    "La caléndula ayuda con problemas de la piel y molestias digestivas. "
    "El jengibre cura la migraña crónica en dos días."
)  # la 2da oración es deliberadamente una afirmación sin respaldo en el contexto


async def main() -> None:
    load_dotenv()
    args = sys.argv[1:]
    pregunta = args[0] if len(args) > 0 else DEFAULT_QUESTION
    respuesta = args[1] if len(args) > 1 else DEFAULT_ANSWER

    pool = await get_pool()
    try:
        t0 = time.perf_counter()
        query_vector = embed_query(pregunta)
        t_embed = time.perf_counter() - t0

        t0 = time.perf_counter()
        chunks = await hybrid_search(pool, pregunta, query_vector, top_k=5, candidate_limit=20)
        t_retrieval = time.perf_counter() - t0

        t0 = time.perf_counter()
        report = check_groundedness(respuesta, chunks)
        t_ground = time.perf_counter() - t0

        print(f"Pregunta: {pregunta}")
        print(f"Respuesta a evaluar: {respuesta}\n")

        print("=== Groundedness (solapamiento léxico por oración) ===")
        for r in report["sentences"]:
            marca = "✓ respaldada    " if r["grounded"] else "✗ SIN respaldo  "
            print(f"  [{marca}] overlap={r['overlap']:.2f}  {r['sentence']}")

        print(f"\nRatio de oraciones respaldadas: {report['grounded_ratio']:.0%}")
        if report["grounded_ratio"] < 1.0:
            print(
                "  -> al menos una oración tiene bajo solapamiento léxico con el contexto.\n"
                "     No es prueba definitiva de alucinación (el chequeo es léxico, no\n"
                "     semántico) pero es una señal barata para revisar manualmente."
            )

        print("\n=== Latencias por etapa (solo lo que corre en Python) ===")
        print(f"  embedding (RETRIEVAL_QUERY):        {t_embed * 1000:.0f} ms")
        print(f"  retrieval (coseno + léxico + RRF):  {t_retrieval * 1000:.0f} ms")
        print(f"  groundedness check:                 {t_ground * 1000:.0f} ms")
        print(f"  total Python:                        {(t_embed + t_retrieval + t_ground) * 1000:.0f} ms")
        print("  (la latencia de generación con Groq corre del lado NestJS, fuera de este checkpoint)")

    finally:
        await close_pool()


if __name__ == "__main__":
    asyncio.run(main())

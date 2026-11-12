"""
worker.py — consumidor de la cola 'reindex-herb' (BullMQ).

Los jobs los produce NestJS (rag-index.queue.ts) al hacer create/update/
delete de un Herb o HerbSymptom. Usa el paquete oficial `bullmq` de PyPI,
que es interoperable con colas creadas desde Node.js (comparten los
mismos scripts Lua — no es una reimplementación aparte).

Contrato del job (spec, sección 8):
    { "herbId": str, "action": "upsert" | "delete" }

action='upsert' recalcula el perfil + TODOS los tratamientos de ese
herb_id de una vez. No intenta diffear qué síntoma cambió puntualmente —
con un corpus chico, recalcular todo es más simple y más barato que
trackear el diff.
"""

from __future__ import annotations

import asyncio
import os
import signal
from typing import Any

from bullmq import Job, Worker
from dotenv import load_dotenv

from app.carga import fetch_herb_by_id, fetch_herb_symptoms_by_herb_id, get_pool
from app.chunking import build_chunks_for_herb
from app.embeddings import embed_texts
from app.indice import delete_embeddings_for_herb, upsert_embedding

QUEUE_NAME = "reindex-herb"


async def process(job: Job, token: str) -> dict[str, Any]:
    herb_id = job.data["herbId"]
    action = job.data["action"]
    pool = await get_pool()

    if action == "delete":
        await delete_embeddings_for_herb(pool, herb_id)
        return {"herb_id": herb_id, "action": "delete"}

    if action != "upsert":
        # Job mal formado — no tiene sentido reintentar, es un bug del productor.
        raise ValueError(f"action desconocida: {action!r} (esperaba 'upsert' o 'delete')")

    herb = await fetch_herb_by_id(pool, herb_id)
    if herb is None:
        # El herb ya no existe (se borró justo antes de que el job corriera).
        # No es un error del worker: limpiamos cualquier embedding huérfano y seguimos.
        await delete_embeddings_for_herb(pool, herb_id)
        return {"herb_id": herb_id, "action": "upsert", "skipped": "herb_not_found"}

    symptoms = await fetch_herb_symptoms_by_herb_id(pool, herb_id)
    chunks = build_chunks_for_herb(herb, symptoms)

    embeddings = embed_texts([c["content"] for c in chunks], "RETRIEVAL_DOCUMENT")

    for chunk, result in zip(chunks, embeddings):
        await upsert_embedding(
            pool,
            herb_id=chunk["herb_id"],
            source_type=chunk["source_type"],
            source_id=chunk["source_id"],
            content=chunk["content"],
            embedding=result["values"],
        )
    print(f"✅ Job {job.id} procesado con éxito: {len(chunks)} chunks indexados para herb {herb_id}")
    return {"herb_id": herb_id, "action": "upsert", "chunks_indexed": len(chunks)}


async def main() -> None:
    load_dotenv()
    redis_url = os.environ["REDIS_URL"]

    shutdown_event = asyncio.Event()

    def _handle_signal(signum: int, frame: Any) -> None:
        print(f"Señal {signum} recibida, cerrando worker...")
        shutdown_event.set()

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    worker = Worker(QUEUE_NAME, process, {"connection": redis_url})
    print(f"Worker escuchando la cola '{QUEUE_NAME}'...")

    await shutdown_event.wait()

    print("Cerrando worker...")
    await worker.close()
    print("Worker cerrado.")


if __name__ == "__main__":
    asyncio.run(main())

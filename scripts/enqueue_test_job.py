"""
scripts/enqueue_test_job.py — herramienta de debug.

Encola un job real en la cola 'reindex-herb' usando el mismo paquete
`bullmq` que usará NestJS (rag-index.queue.ts) más adelante. Sirve para
probar worker.py de punta a punta sin tener todavía el productor de
NestJS cableado al proyecto real.

Uso:
    python scripts/enqueue_test_job.py <herb_id> upsert
    python scripts/enqueue_test_job.py <herb_id> delete

<herb_id> tiene que ser un herb_id real de tbl_herb
"""

from __future__ import annotations

import asyncio
import os
import sys

from bullmq import Queue
from dotenv import load_dotenv

QUEUE_NAME = "reindex-herb"


async def main() -> None:
    load_dotenv()

    if len(sys.argv) != 3 or sys.argv[2] not in ("upsert", "delete"):
        print("Uso: python scripts/enqueue_test_job.py <herb_id> <upsert|delete>")
        sys.exit(1)

    herb_id, action = sys.argv[1], sys.argv[2]
    redis_url = os.environ["REDIS_URL"]

    queue = Queue(QUEUE_NAME, {"connection": redis_url})
    try:
        job = await queue.add(
            "reindex-herb",
            {"herbId": herb_id, "action": action},
            {"attempts": 3, "backoff": {"type": "exponential", "delay": 5000}},
        )
        print(f"Job encolado: id={job.id}  herbId={herb_id}  action={action}")
        print("Revisar la terminal del worker (python -m app.worker) para ver el procesamiento.")
    finally:
        await queue.close()


if __name__ == "__main__":
    asyncio.run(main())

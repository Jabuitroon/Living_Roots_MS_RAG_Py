"""
main.py — instancia FastAPI del microservicio de retrieval.

Un solo endpoint real: POST /search. Dado {query, top_k}, hace lo mismo
que cp3+cp4 encadenados: embebe la pregunta (RETRIEVAL_QUERY), corre
hybrid_search (coseno + léxico + RRF) y arma el prompt aumentado con
generacion.py. NestJS toma la respuesta y la manda a Groq tal cual —
Python no llama a ningún LLM acá (ver decisión de la spec, sección 1).

GET /health es solo para el healthcheck del contenedor/orquestador.
"""

from __future__ import annotations

import time
from contextlib import asynccontextmanager
from typing import AsyncIterator

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from app.carga import close_pool, get_pool
from app.embeddings import embed_query
from app.generacion import build_augmented_prompt
from app.indice import hybrid_search

load_dotenv()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    await get_pool()  # crea el pool al arrancar, no en el primer request
    yield
    await close_pool()


app = FastAPI(title="Living Root — RAG service", lifespan=lifespan)


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    top_k: int = Field(default=5, ge=1, le=20)


class ChunkResponse(BaseModel):
    herb_id: str
    source_type: str
    source_id: str
    content: str
    cosine_rank: int | None
    lexical_rank: int | None
    rrf_score: float


class PromptResponse(BaseModel):
    system: str
    user: str


class SearchResponse(BaseModel):
    chunks: list[ChunkResponse]
    prompt: PromptResponse
    took_ms: int


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/search", response_model=SearchResponse)
async def search(body: SearchRequest) -> SearchResponse:
    t0 = time.perf_counter()
    pool = await get_pool()

    try:
        query_vector = embed_query(body.query)
    except Exception as exc:
        # Errores de Gemini (cuota agotada, API key inválida, timeout) no deberían
        # tumbar el proceso — se devuelven como 502 para que NestJS decida cómo
        # degradar (reintentar, o responder sin contexto recuperado).
        raise HTTPException(status_code=502, detail=f"Fallo al embeber la consulta: {exc}") from exc

    chunks = await hybrid_search(pool, body.query, query_vector, top_k=body.top_k, candidate_limit=20)
    prompt = build_augmented_prompt(body.query, chunks)

    took_ms = int((time.perf_counter() - t0) * 1000)

    return SearchResponse(
        chunks=[ChunkResponse(**c) for c in chunks],
        prompt=PromptResponse(**prompt),
        took_ms=took_ms,
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)

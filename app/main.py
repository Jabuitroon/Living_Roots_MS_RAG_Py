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
import logging
from contextlib import asynccontextmanager
from typing import AsyncIterator, Literal

import asyncpg
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, model_validator
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Histogram, generate_latest
from starlette.middleware.base import RequestResponseEndpoint

from app.carga import close_pool, get_glossary_pool, get_pool
from app.embeddings import embed_query
from app.generacion import build_augmented_prompt
from app.indice import hybrid_search
from app.translation.engine import translate
from app.translation.glossary import entries_for_request, load_glossary
from app.translation.normalizer import normalize_surface

load_dotenv()
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    try:
        await get_pool()
    except (asyncpg.PostgresError, asyncpg.InterfaceError, OSError, KeyError):
        logger.exception("PostgreSQL no está disponible; el servicio inicia degradado")
    try:
        yield
    finally:
        await close_pool()


app = FastAPI(title="Living Root — RAG service", lifespan=lifespan)

RAG_REQUEST_DURATION = Histogram(
    "livingroots_rag_duration_seconds",
    "Latencia total de consulta RAG en segundos",
    labelnames=["endpoint", "cache_hit"],
    buckets=[0.2, 0.5, 1.0, 2.0, 3.0, 5.0, 8.0, 15.0],
)
RAG_REQUESTS_TOTAL = Counter(
    "livingroots_rag_requests_total",
    "Total de consultas RAG atendidas",
    labelnames=["endpoint", "cache_hit", "status"],
)


@app.get("/metrics", include_in_schema=False)
def metrics() -> Response:
    return Response(content=generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.middleware("http")
async def measure_rag_request(
    request: Request, call_next: RequestResponseEndpoint
) -> Response:
    if request.method != "POST" or request.url.path != "/search":
        return await call_next(request)

    started_at = time.perf_counter()
    status = "500"
    try:
        response = await call_next(request)
        status = str(response.status_code)
        return response
    finally:
        elapsed = time.perf_counter() - started_at
        RAG_REQUEST_DURATION.labels(endpoint="/search", cache_hit="false").observe(elapsed)
        RAG_REQUESTS_TOTAL.labels(
            endpoint="/search", cache_hit="false", status=status
        ).inc()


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


class ChunkRef(BaseModel):
    herb_id: str = Field(min_length=1, max_length=128)
    source_type: Literal["HERB_PROFILE", "HERB_SYMPTOM"]
    source_id: str = Field(min_length=1, max_length=256)

    @model_validator(mode="after")
    def validate_profile_source(self) -> "ChunkRef":
        if self.source_type == "HERB_PROFILE" and self.source_id != self.herb_id:
            raise ValueError("HERB_PROFILE source_id must equal herb_id")
        if (
            self.source_type == "HERB_SYMPTOM"
            and not self.source_id.startswith(f"{self.herb_id}_")
        ):
            raise ValueError("HERB_SYMPTOM source_id must contain herb_id")
        return self


class TranslationRequest(BaseModel):
    text_es: str = Field(min_length=1, max_length=10_000)
    chunk_refs: list[ChunkRef] = Field(default_factory=list, max_length=50)
    allow_derived: bool = True


class TranslationSource(BaseModel):
    kind: Literal["glossary_entry", "term", "rule", "none"]
    id: str | None


class TranslationSegment(BaseModel):
    es: str
    nsy: str | None
    tier: Literal[1, 2, 3]
    status: Literal["traducido", "conservado_en_español", "no_verificada"]
    source: TranslationSource
    evidence: dict | None = None


class TranslationCoverage(BaseModel):
    t1: float
    t2: float
    t3: float


class TranslationResponse(BaseModel):
    text_nsy: str
    text_es: str
    segments: list[TranslationSegment]
    coverage: TranslationCoverage
    glossary_version: str
    took_ms: int
    removed_unknown_tokens: int
    removed_unknown_token_spans: list[dict]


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


@app.post("/translate", response_model=TranslationResponse)
async def translate_response(body: TranslationRequest):
    started_at = time.perf_counter()
    try:
        pool = await get_glossary_pool()
        snapshot = await load_glossary(pool)
    except (asyncpg.PostgresError, asyncpg.InterfaceError, OSError, KeyError):
        logger.exception("No se pudo cargar el glosario de traducción")
        return JSONResponse(
            status_code=503,
            content={"code": "TRANSLATION_UNAVAILABLE"},
        )

    chunk_refs = [ref.model_dump() for ref in body.chunk_refs]
    entries = entries_for_request(snapshot, chunk_refs)
    known_nasa = [entry.nsy for entry in snapshot.entries + snapshot.treatments]
    trusted_entries = list(snapshot.entries + snapshot.treatments)
    result = translate(
        normalize_surface(body.text_es),
        entries,
        allow_derived=body.allow_derived,
        trusted_nasa_terms=known_nasa,
        trusted_entries=trusted_entries,
        rule_corrections=list(snapshot.rule_corrections),
        version_entries=list(snapshot.entries + snapshot.treatments),
    )
    result["took_ms"] = int((time.perf_counter() - started_at) * 1000)
    return TranslationResponse(**result)


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.main:app", host="0.0.0.0", port=8000, reload=True)

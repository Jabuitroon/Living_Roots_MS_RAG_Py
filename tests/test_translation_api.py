import asyncio

import pytest
from fastapi.responses import JSONResponse

from app import main
from app.main import TranslationRequest
from app.translation.engine import GlossaryEntry
from app.translation.glossary import GlossarySnapshot


def test_translate_endpoint_returns_contract_with_chunk_traces(monkeypatch):
    snapshot = GlossarySnapshot(
        entries=(GlossaryEntry("Ajo", "a'thus", "glossary_entry", "entry-1"),),
        treatments=(),
        rule_corrections=(),
        loaded_at=0,
    )

    async def get_pool():
        return object()

    async def load_glossary(_pool):
        return snapshot

    monkeypatch.setattr(main, "get_glossary_pool", get_pool)
    monkeypatch.setattr(main, "load_glossary", load_glossary)

    response = asyncio.run(
        main.translate_response(TranslationRequest(text_es="Ajo y fiebre"))
    )

    assert response.text_nsy == "a'thus y fiebre"
    assert response.segments[0].source.kind == "glossary_entry"
    assert response.segments[0].source.id == "entry-1"
    assert response.segments[-1].tier == 3
    assert response.coverage.t1 + response.coverage.t2 + response.coverage.t3 == 1


def test_translate_endpoint_returns_controlled_503_when_glossary_database_is_down(
    monkeypatch,
):
    async def get_pool():
        raise OSError("offline")

    monkeypatch.setattr(main, "get_glossary_pool", get_pool)

    response = asyncio.run(
        main.translate_response(TranslationRequest(text_es="Respuesta"))
    )

    assert isinstance(response, JSONResponse)
    assert response.status_code == 503
    assert response.body == b'{"code":"TRANSLATION_UNAVAILABLE"}'


def test_chunk_reference_validation_rejects_mismatched_profile_id():
    with pytest.raises(ValueError):
        TranslationRequest.model_validate(
            {
                "text_es": "Ajo",
                "chunk_refs": [
                    {
                        "herb_id": "herb-a",
                        "source_type": "HERB_PROFILE",
                        "source_id": "herb-b",
                    }
                ],
            }
        )

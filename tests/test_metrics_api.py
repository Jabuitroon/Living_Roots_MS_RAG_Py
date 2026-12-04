from fastapi.testclient import TestClient

from app import main


def test_metrics_endpoint_exposes_search_latency_and_request_count(monkeypatch):
    async def get_pool():
        return object()

    def embed_query(_query):
        return []

    async def hybrid_search(*_args, **_kwargs):
        return []

    def build_augmented_prompt(_query, _chunks):
        return {"system": "system", "user": "user"}

    monkeypatch.setattr(main, "get_pool", get_pool)
    monkeypatch.setattr(main, "embed_query", embed_query)
    monkeypatch.setattr(main, "hybrid_search", hybrid_search)
    monkeypatch.setattr(main, "build_augmented_prompt", build_augmented_prompt)
    client = TestClient(main.app)

    invalid_response = client.post("/search", json={})
    assert invalid_response.status_code == 422

    response = client.post("/search", json={"query": "ajo"})
    assert response.status_code == 200

    metrics_response = client.get("/metrics")
    assert metrics_response.status_code == 200
    assert "livingroots_rag_duration_seconds_count" in metrics_response.text
    assert (
        'livingroots_rag_requests_total{cache_hit="false",endpoint="/search",status="422"}'
        in metrics_response.text
    )
    assert (
        'livingroots_rag_requests_total{cache_hit="false",endpoint="/search",status="200"}'
        in metrics_response.text
    )

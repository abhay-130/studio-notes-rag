from fastapi.testclient import TestClient

from app.chunker import Chunk, chunk_markdown
from app.main import create_app
from app.retriever import HybridRetriever, reciprocal_rank_fusion


def test_markdown_table_is_preserved_in_one_chunk():
    markdown = """# Area Schedule
| Space | Area |
|---|---:|
| Studio | 120 |
| Library | 80 |
"""
    chunks = chunk_markdown(markdown, "Test Plan", "studio_barch", max_tokens=8)
    assert len(chunks) == 1
    assert "| Studio | 120 |" in chunks[0].content
    assert "| Library | 80 |" in chunks[0].content
    assert chunks[0].content.startswith("[Test Plan > Area Schedule]")


def test_reciprocal_rank_fusion_rewards_consensus():
    fused = reciprocal_rank_fusion([["alpha", "beta"], ["beta", "gamma"]], k=60)
    assert fused[0][0] == "beta"
    assert fused[0][1] == 1 / 62 + 1 / 61


def test_retrieval_is_isolated_by_workspace():
    chunks = [
        Chunk("private-a", "studio_barch", "A", "Notes", "north light studio glazing", 8),
        Chunk("private-b", "urban_lab", "B", "Notes", "north light studio glazing", 8),
    ]
    results = HybridRetriever(chunks).retrieve(
        "north light studio glazing", "studio_barch", top_k=5
    )
    assert [result.chunk.id for result in results] == ["private-a"]
    assert all(result.chunk.workspace_id == "studio_barch" for result in results)


def test_query_returns_grounded_answer_and_citations(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    client = TestClient(create_app())
    response = client.post(
        "/query",
        json={
            "workspace_id": "urban_lab",
            "question": "What is needed for fire appliance access?",
            "top_k": 3,
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["answer"]
    assert body["citations"]
    assert "chunk_" in body["answer"]
    assert all(citation["chunk_id"].startswith("chunk_") for citation in body["citations"])


def test_query_supports_sse(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    client = TestClient(create_app())
    response = client.post(
        "/query",
        headers={"Accept": "text/event-stream"},
        json={"workspace_id": "studio_barch", "question": "How is daylight managed?"},
    )
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert "event: token" in response.text
    assert "event: citations" in response.text
    assert "event: done" in response.text

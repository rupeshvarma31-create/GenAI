import pytest
from unittest.mock import patch

@pytest.mark.asyncio
async def test_rag_query_requires_auth(client):
    resp = await client.post("/rag/query", json={"question": "What is a glioma?"})
    assert resp.status_code == 401

@pytest.mark.asyncio
async def test_rag_query_returns_answer(client):
    await client.post("/auth/register", json={
        "email": "rag@test.com", "password": "pass123", "role": "public"})
    login = await client.post("/auth/login", json={
        "email": "rag@test.com", "password": "pass123"})
    from rag.schemas import RagAnswer, Citation
    fake = RagAnswer(
        answer="Gliomas arise from glial cells [Glioma Imaging Features].",
        citations=[Citation(doc_title="Glioma Imaging Features", source="ref", snippet="...")],
        sufficient=True,
    )
    with patch("api.rag.router.answer_question", return_value=fake):
        resp = await client.post("/rag/query",
                                 json={"question": "What is a glioma?"},
                                 cookies=login.cookies)
    assert resp.status_code == 200
    body = resp.json()
    assert body["sufficient"] is True
    assert len(body["citations"]) == 1
    assert "[Glioma Imaging Features]" in body["answer"]

"""Feedback keeps negative answers in the review pool with matching evidence."""

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app.api import feedback as feedback_api


@pytest.fixture
def client():
    app = FastAPI()
    app.include_router(feedback_api.router)
    return TestClient(app)


@pytest.fixture
def inserted(monkeypatch):
    calls = []

    async def insert(cid, question, source, reason, retrieved_chunks=None):
        calls.append({"cid": cid, "question": question, "source": source,
                      "chunks": retrieved_chunks})
        return 1

    monkeypatch.setattr(feedback_api.repository, "insert_low_confidence", insert)
    return calls


def _snapshot(monkeypatch, question, chunks):
    async def get(cid):
        return {"question": question, "snapshot": chunks}

    monkeypatch.setattr(feedback_api.runtime, "get_turn_snapshot", get)


def test_down_pools_matching_snapshot(client, inserted, monkeypatch):
    chunks = [{"question": "x", "answer": "y", "rerank_score": 0.4, "section_path": "s"}]
    _snapshot(monkeypatch, "猫窝能水洗吗", chunks)
    response = client.post("/api/feedback", json={"conversation_id": 1,
        "rating": "down", "question": "猫窝能水洗吗"})
    assert response.status_code == 200
    assert response.json() == {"ok": True, "pooled": True}
    assert inserted[0]["source"] == "user_feedback"
    assert inserted[0]["chunks"] == chunks


def test_down_omits_mismatched_snapshot(client, inserted, monkeypatch):
    _snapshot(monkeypatch, "另一个问题", [{"question": "x"}])
    response = client.post("/api/feedback", json={"conversation_id": 1,
        "rating": "down", "question": "猫窝能水洗吗"})
    assert response.status_code == 200
    assert inserted[0]["chunks"] is None


def test_down_survives_snapshot_failure(client, inserted, monkeypatch):
    async def fail(cid):
        raise RuntimeError("checkpoint unavailable")

    monkeypatch.setattr(feedback_api.runtime, "get_turn_snapshot", fail)
    response = client.post("/api/feedback", json={"conversation_id": 1,
        "rating": "down", "question": "猫窝能水洗吗"})
    assert response.status_code == 200
    assert inserted[0]["chunks"] is None


def test_up_does_not_pool(client, inserted, monkeypatch):
    _snapshot(monkeypatch, "q", [])
    response = client.post("/api/feedback", json={"conversation_id": 1,
        "rating": "up", "question": "q"})
    assert response.status_code == 200
    assert response.json() == {"ok": True, "pooled": False}
    assert inserted == []


def test_bad_rating_rejected(client, inserted):
    response = client.post("/api/feedback", json={"conversation_id": 1,
        "rating": "meh", "question": "q"})
    assert response.status_code == 422

"""Review decisions write to the KB only after approval succeeds."""

import asyncio
import pytest
from httpx import ASGITransport, AsyncClient
from fastapi import FastAPI

from app.api import review as review_api
from app.db import repository

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest.fixture
def app(db_session_factory, db_clean):
    api = FastAPI()
    api.include_router(review_api.router)
    return api


async def _request(app, method, url, **kwargs):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        return await client.request(method, url, **kwargs)


async def _seed():
    review_id = await repository.insert_review_item("猫窝是否支持水洗", "示例答案")
    low_id = await repository.insert_low_confidence(None, "猫窝可以洗吗",
        "user_feedback", None, retrieved_chunks=[{"question": "q", "answer": "a",
        "rerank_score": 0.3, "section_path": "s"}])
    await repository.set_matched_review(low_id, review_id)
    return review_id


@pytest.fixture
def kb_stub(monkeypatch):
    written = {}

    async def write(chunks):
        written["chunks"] = chunks
        return [101]

    async def vectorize():
        written["vectorized"] = True
        return 1

    monkeypatch.setattr(review_api, "_write_chunks", write)
    monkeypatch.setattr(review_api, "_vectorize", vectorize)
    return written


async def test_queue_lists_pending(app):
    review_id = await _seed()
    response = await _request(app, "GET", "/api/review/queue", params={"status": "待审"})
    assert response.status_code == 200
    item = response.json()["items"][0]
    assert item["id"] == review_id and item["occurrence_count"] == 1


async def test_detail_has_raws_and_snapshot(app):
    review_id = await _seed()
    response = await _request(app, "GET", f"/api/review/{review_id}")
    assert response.status_code == 200
    detail = response.json()
    assert detail["normalized_question"] == "猫窝是否支持水洗"
    assert detail["raws"][0]["source"] == "user_feedback"
    assert detail["raws"][0]["retrieved_chunks"][0]["rerank_score"] == 0.3
    assert (await _request(app, "GET", "/api/review/99999")).status_code == 404


async def test_approve_writes_kb_then_closes_review(app, kb_stub):
    review_id = await _seed()
    response = await _request(app, "POST", f"/api/review/{review_id}/approve",
        json={"approved_answer": "可以水洗，注意阴干"})
    assert response.status_code == 200 and response.json()["chunk_ids"] == [101]
    chunk = kb_stub["chunks"][0]
    assert chunk.questions == "猫窝是否支持水洗"
    assert chunk.answer == "可以水洗，注意阴干"
    assert chunk.content_type == "faq"
    assert kb_stub["vectorized"] is True
    detail = await _request(app, "GET", f"/api/review/{review_id}")
    assert detail.json()["review_status"] == "通过"
    assert (await _request(app, "POST", f"/api/review/{review_id}/reject")).status_code == 409


async def test_approve_failure_keeps_pending(app, monkeypatch):
    review_id = await _seed()

    async def fail(chunks):
        raise RuntimeError("embedding unavailable")

    monkeypatch.setattr(review_api, "_write_chunks", fail)
    response = await _request(app, "POST", f"/api/review/{review_id}/approve",
        json={"approved_answer": "可以水洗"})
    assert response.status_code == 502
    detail = await _request(app, "GET", f"/api/review/{review_id}")
    assert detail.json()["review_status"] == "待审"


async def test_approve_retry_reuses_pending_chunk(app, monkeypatch):
    review_id = await _seed()
    calls = 0
    async def vectorize():
        nonlocal calls
        calls += 1
        if calls == 1:
            raise RuntimeError("embed unavailable")
        return 1
    monkeypatch.setattr(review_api, "_vectorize", vectorize)
    url = f"/api/review/{review_id}/approve"
    payload = {"approved_answer": "可以水洗"}
    assert (await _request(app, "POST", url, json=payload)).status_code == 502
    pending = await repository.list_pending_chunks()
    assert len(pending) == 1
    response = await _request(app, "POST", url, json=payload)
    assert response.status_code == 200
    assert response.json()["chunk_ids"] == [pending[0].id]
    assert len(await repository.list_pending_chunks()) == 1


async def test_reject_waits_for_approval_writeback(app, monkeypatch):
    review_id = await _seed()
    started, release = asyncio.Event(), asyncio.Event()
    async def vectorize():
        started.set()
        await release.wait()
        return 1
    monkeypatch.setattr(review_api, "_vectorize", vectorize)
    url = f"/api/review/{review_id}"
    approve_task = asyncio.create_task(_request(app, "POST", url + "/approve",
        json={"approved_answer": "可以水洗"}))
    await started.wait()
    reject_task = asyncio.create_task(_request(app, "POST", url + "/reject"))
    await asyncio.sleep(0)
    assert not reject_task.done()
    release.set()
    assert (await approve_task).status_code == 200
    assert (await reject_task).status_code == 409


async def test_failed_approval_cannot_retry_with_different_answer(app, monkeypatch):
    review_id = await _seed()
    async def fail(): raise RuntimeError("embed unavailable")
    monkeypatch.setattr(review_api, "_vectorize", fail)
    url = f"/api/review/{review_id}/approve"
    assert (await _request(app, "POST", url,
        json={"approved_answer": "旧答案"})).status_code == 502
    response = await _request(app, "POST", url, json={"approved_answer": "新答案"})
    assert response.status_code == 409
    pending = await repository.list_pending_chunks()
    assert len(pending) == 1 and pending[0].answer == "旧答案"
    reject = await _request(app, "POST", f"/api/review/{review_id}/reject")
    assert reject.status_code == 409


async def test_reject_is_final(app):
    review_id = await _seed()
    assert (await _request(app, "POST", f"/api/review/{review_id}/reject")).status_code == 200
    detail = await _request(app, "GET", f"/api/review/{review_id}")
    assert detail.json()["review_status"] == "驳回"
    response = await _request(app, "POST", f"/api/review/{review_id}/approve",
        json={"approved_answer": "可以水洗"})
    assert response.status_code == 409

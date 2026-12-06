"""建工单按钮端点(Task 14):monkeypatch repository.create_ticket,断言写库路径与 422 校验。"""
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient


@pytest.fixture()
def client():
    from app.api import actions

    app = FastAPI()
    app.include_router(actions.router)
    return TestClient(app)


def test_create_ticket_action_writes(client, monkeypatch):
    async def fake_create(cid, desc, ttype):
        assert cid == 5 and ttype == "投诉"
        return "T20260715001"

    from app.api import actions
    monkeypatch.setattr(actions.repository, "create_ticket", fake_create)
    r = client.post("/api/actions/create-ticket", json={
        "conversation_id": 5, "description": "东西坏了", "ticket_type": "投诉"})
    assert r.status_code == 200
    assert r.json()["ticket_no"] == "T20260715001"


def test_create_ticket_action_rejects_bad_type(client):
    r = client.post("/api/actions/create-ticket", json={
        "conversation_id": 5, "description": "x", "ticket_type": "乱填"})
    assert r.status_code == 422


def test_resume_requires_exactly_one_decision(client):
    assert client.post("/api/actions/resume", json={"conversation_id": 5}).status_code == 400
    assert client.post("/api/actions/resume", json={
        "conversation_id": 5, "order_id": "1001", "confirmed": True}).status_code == 400
    assert client.post("/api/actions/resume", json={
        "conversation_id": 5, "confirmed": True}).status_code == 400


def test_resume_forwards_ticket_confirmation(client, monkeypatch):
    from app.graph import runtime
    seen = []
    async def fake_resume(cid, decision):
        seen.append((cid, decision))
        yield {"type": "done", "conversation_id": cid}
    monkeypatch.setattr(runtime, "stream_resume", fake_resume)
    r = client.post("/api/actions/resume", json={
        "conversation_id": 5, "confirmed": False, "confirm_token": "test-token"})
    assert r.status_code == 200
    assert seen == [(5, {"confirmed": False, "confirm_token": "test-token"})]
    assert '"event": "done"' in r.text

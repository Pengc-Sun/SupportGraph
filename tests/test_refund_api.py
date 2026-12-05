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


def test_create_refund_writes_ticket(client, monkeypatch):
    async def fake_create(cid, desc, ttype):
        assert cid == 7 and ttype == "退款" and "1001" in desc and "质量问题" in desc
        return "T20260716001"
    from app.api import actions
    monkeypatch.setattr(actions.repository, "create_ticket", fake_create)
    class Graph:
        async def aget_state(self, config):
            return type("Snapshot", (), {"values": {"suggested_actions": [
                {"type": "refund_form", "draft": {"order_id": "1001"}}]}})()
        async def aupdate_state(self, config, update): pass
    monkeypatch.setattr(actions.runtime, "get_graph", lambda: Graph())
    r = client.post("/api/actions/create-refund", json={
        "conversation_id": 7, "order_id": "1001", "reason": "质量问题"})
    assert r.status_code == 200
    assert r.json()["ticket_no"] == "T20260716001"
    assert r.json()["status"] == "退款申请已提交"


def test_create_refund_rejects_bad_reason(client):
    r = client.post("/api/actions/create-refund", json={
        "conversation_id": 7, "order_id": "1001", "reason": "乱填"})
    assert r.status_code == 422

def test_resume_endpoint_streams(client, monkeypatch):
    async def fake_stream_resume(cid, resume_value):
        assert cid == 3 and resume_value == "1001"
        yield {"type": "delta", "text": "这一单可以退款"}
        yield {"type": "actions", "items": [{"type": "refund_form", "draft": {"order_id": "1001"}}]}
        yield {"type": "done", "conversation_id": 3}
    from app.api import actions
    monkeypatch.setattr(actions.runtime, "stream_resume", fake_stream_resume)
    r = client.post("/api/actions/resume", json={"conversation_id": 3, "order_id": "1001"})
    assert r.status_code == 200
    body = r.text
    assert "这一单可以退款" in body
    assert "refund_form" in body and "[DONE]" in body

def test_create_refund_requires_confirmed_action(client, monkeypatch):
    from app.api import actions
    class Graph:
        async def aget_state(self, config):
            return type("Snapshot", (), {"values": {"suggested_actions": []}})()
    monkeypatch.setattr(actions.runtime, "get_graph", lambda: Graph())
    r = client.post("/api/actions/create-refund", json={
        "conversation_id": 7, "order_id": "1001", "reason": "质量问题"})
    assert r.status_code == 409

def test_create_refund_cannot_replay(client, monkeypatch):
    from app.api import actions
    state = {"suggested_actions": [{"type": "refund_form", "draft": {"order_id": "1001"}}]}
    class Graph:
        async def aget_state(self, config): return type("S", (), {"values": state})()
        async def aupdate_state(self, config, update): state.update(update)
    monkeypatch.setattr(actions.runtime, "get_graph", lambda: Graph())
    async def create(*args): return "T1"
    monkeypatch.setattr(actions.repository, "create_ticket", create)
    payload={"conversation_id": 7,"order_id":"1001","reason":"质量问题"}
    assert client.post("/api/actions/create-refund",json=payload).status_code == 200
    assert client.post("/api/actions/create-refund",json=payload).status_code == 409

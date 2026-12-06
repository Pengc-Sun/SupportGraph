"""/api/chat 走图 astream(Task 13):monkeypatch runtime.stream_turn,断言 SSE 帧契约。
帧形状与旧编排保持一致:{"delta":...} / {"event":"tool"|"citations"|"done"} + [DONE],
新增 {"event":"actions","items":[...]};错误走 event: error 帧且不吐 [DONE]。"""
import json

import pytest
from httpx import ASGITransport, AsyncClient
from sqlalchemy.exc import SQLAlchemyError

from app.graph import runtime
from app.main import app


@pytest.fixture()
def client():
    return AsyncClient(transport=ASGITransport(app=app), base_url="http://test")


def parse_sse(body: str) -> list[tuple[str | None, str]]:
    """解析为 (event 名或 None, data 载荷) 对;event 行附着到其后的 data 帧。"""
    frames: list[tuple[str | None, str]] = []
    event = None
    for line in body.splitlines():
        if line.startswith("event: "):
            event = line[len("event: "):]
        elif line.startswith("data: "):
            frames.append((event, line[len("data: "):]))
            event = None
    return frames


def _fake_stream(events=None, error=None, record=None):
    """构造 runtime.stream_turn 替身:按序吐事件或抛异常;可捕获入参。"""
    async def gen(user_id, message, conversation_id):
        if record is not None:
            record.append((user_id, message, conversation_id))
        if error is not None:
            raise error
        for ev in events or []:
            yield ev
    return gen


async def test_chat_stream_includes_actions(client, monkeypatch):
    async def fake_stream(user_id, message, conversation_id):
        yield {"type": "delta", "text": "抱歉"}
        yield {"type": "actions", "items": [{"type": "transfer_human"},
                                            {"type": "create_ticket", "draft": {}}]}
        yield {"type": "done", "conversation_id": 5}

    monkeypatch.setattr(runtime, "stream_turn", fake_stream)
    r = await client.post("/api/chat", json={"user_id": "u1", "message": "我要投诉"})
    body = r.text
    assert '"event": "actions"' in body
    assert '"delta": "\\u62b1\\u6b49"' in body or "抱歉" in body
    assert "[DONE]" in body
    payloads = [json.loads(p) for _, p in parse_sse(body) if p != "[DONE]"]
    actions = next(p for p in payloads if p.get("event") == "actions")
    assert actions["items"] == [{"type": "transfer_human"},
                                {"type": "create_ticket", "draft": {}}]
    assert payloads[-1] == {"event": "done", "conversation_id": 5}


async def test_chat_stream_forwards_ticket_preview(client, monkeypatch):
    async def fake_stream(user_id, message, conversation_id):
        yield {"type": "interrupt", "kind": "confirm_ticket", "conversation_id": 5,
               "confirm_token": "test-token", "preview": {"ticket_type": "售后", "description": "漏电"}}
    monkeypatch.setattr(runtime, "stream_turn", fake_stream)
    r = await client.post("/api/chat", json={"user_id": "u1", "message": "帮我建工单"})
    payloads = [json.loads(data) for _, data in parse_sse(r.text) if data != "[DONE]"]
    assert payloads[0] == {"event": "interrupt", "kind": "confirm_ticket", "conversation_id": 5,
                           "confirm_token": "test-token",
                           "preview": {"ticket_type": "售后", "description": "漏电"}}


async def test_chat_tool_path_streams_tool_delta_done(client, monkeypatch):
    record = []
    events = [
        {"type": "tool", "name": "query_logistics"},
        {"type": "delta", "text": "您的订单 "},
        {"type": "delta", "text": "1001 正在运输中。"},
        {"type": "done", "conversation_id": 7},
    ]
    monkeypatch.setattr(runtime, "stream_turn",
                        _fake_stream(events=events, record=record))
    async with client:
        resp = await client.post(
            "/api/chat",
            json={"user_id": "u1", "message": "订单 1001 到哪了", "conversation_id": 7})
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    # 请求字段原样传给 runtime.stream_turn
    assert record == [("u1", "订单 1001 到哪了", 7)]
    frames = parse_sse(resp.text)
    payloads = [json.loads(p) for _, p in frames if p != "[DONE]"]
    assert {"event": "tool", "name": "query_logistics"} in payloads
    assert "".join(p["delta"] for p in payloads if "delta" in p) == "您的订单 1001 正在运输中。"
    done = payloads[-1]
    assert done == {"event": "done", "conversation_id": 7}
    assert frames[-1] == (None, "[DONE]")


async def test_chat_sse_forwards_citations_before_delta(client, monkeypatch):
    """citations 帧在 delta 之前转发为 {"event":"citations","items":...}。
    (自 ch04 tests/core/test_agent_citations.py 迁移:ch05 图侧 SSE 契约,原编排已退役。)"""
    citations = [{"n": 1, "id": 5, "section_path": "运费政策", "question": "运费",
                  "answer": "满99包邮", "content_type": "faq"}]

    async def fake_stream(user_id, message, conversation_id):
        yield {"type": "citations", "items": citations}
        yield {"type": "delta", "text": "满99元包邮[1]。"}
        yield {"type": "done", "conversation_id": 3}

    monkeypatch.setattr(runtime, "stream_turn", fake_stream)
    async with client:
        resp = await client.post("/api/chat", json={"user_id": "u1", "message": "邮费咋算?"})
    assert resp.status_code == 200
    payloads = [json.loads(p) for _, p in parse_sse(resp.text) if p != "[DONE]"]
    assert {"event": "citations", "items": citations} in payloads
    cit_idx = next(i for i, p in enumerate(payloads) if p.get("event") == "citations")
    delta_idx = next(i for i, p in enumerate(payloads) if "delta" in p)
    assert cit_idx < delta_idx


async def test_chat_unknown_conversation_error_frame_no_done(client, monkeypatch):
    monkeypatch.setattr(runtime, "stream_turn",
                        _fake_stream(error=runtime.ConversationNotFound(999999)))
    async with client:
        resp = await client.post(
            "/api/chat",
            json={"user_id": "u1", "message": "hi", "conversation_id": 999999})
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")
    frames = parse_sse(resp.text)
    assert frames[0][0] == "error"
    assert json.loads(frames[0][1]) == {"message": "会话不存在"}
    assert all(p != "[DONE]" for _, p in frames)


async def test_chat_db_error_frame_no_done(client, monkeypatch):
    monkeypatch.setattr(runtime, "stream_turn",
                        _fake_stream(error=SQLAlchemyError("db down")))
    async with client:
        resp = await client.post("/api/chat", json={"user_id": "u1", "message": "hi"})
    assert resp.status_code == 200
    frames = parse_sse(resp.text)
    assert frames[0][0] == "error"
    assert json.loads(frames[0][1]) == {"message": "数据库暂时不可用,请稍后重试"}
    assert all(p != "[DONE]" for _, p in frames)


async def test_chat_upstream_error_frame_no_done(client, monkeypatch):
    monkeypatch.setattr(runtime, "stream_turn",
                        _fake_stream(error=RuntimeError("upstream 502")))
    async with client:
        resp = await client.post("/api/chat", json={"user_id": "u1", "message": "hi"})
    assert resp.status_code == 200
    frames = parse_sse(resp.text)
    assert frames[0][0] == "error"
    assert json.loads(frames[0][1]) == {"message": "上游模型暂时不可用,请稍后重试"}
    assert all(p != "[DONE]" for _, p in frames)


async def test_chat_validates_empty_message(client):
    async with client:
        resp = await client.post("/api/chat", json={"user_id": "u1", "message": ""})
    assert resp.status_code == 422

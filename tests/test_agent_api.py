"""/api/agent 走图 ainvoke(Task 12):经 runtime.run_turn,工具轨迹从终态 messages 重建。
DB 走 mewhelp_test;图用 monkeypatch runtime.get_graph 注入(InMemorySaver 真图或假图)。"""
import pytest
from httpx import ASGITransport, AsyncClient
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langgraph.checkpoint.memory import InMemorySaver
from sqlalchemy.exc import SQLAlchemyError

from app.graph import runtime
from app.graph.build import build_graph
from app.graph.nodes import SCRIPT_REPLY_CHITCHAT, COMPLAINT_REPLY
from app.main import app

pytestmark = pytest.mark.asyncio(loop_scope="session")


@pytest.fixture()
def client():
    return AsyncClient(transport=ASGITransport(app=app), base_url="http://test")


@pytest.fixture()
def real_graph(monkeypatch):
    async def passthrough(q, history=""): return q
    monkeypatch.setattr("app.core.coref.resolve", passthrough)
    graph = build_graph(checkpointer=InMemorySaver())
    monkeypatch.setattr(runtime, "get_graph", lambda: graph)
    return graph


def _fake_tool_state():
    """业务路终态:一轮完整 ReAct 轨迹 + citations + suggested_actions。"""
    ai = AIMessage("", tool_calls=[
        {"name": "query_logistics", "args": {"tracking_no": "SF1234567890"}, "id": "c1"}])
    tm = ToolMessage(content='{"status":"运输中"}', tool_call_id="c1", name="query_logistics")
    return {
        "messages": [HumanMessage("订单 1001 到哪了"), ai, tm, AIMessage("订单 1001 正在运输中。")],
        "citations": [{"n": 1, "id": 5, "section_path": "运费政策", "question": "运费",
                       "answer": "满99包邮", "content_type": "faq"}],
        "suggested_actions": [{"type": "create_ticket",
                               "draft": {"description": "催发货", "ticket_type": "咨询"}}],
    }


async def test_agent_endpoint_returns_tool_trace(client, db_session_factory, db_clean, monkeypatch):
    class FakeGraph:
        async def ainvoke(self, inp, config):
            return _fake_tool_state()
    monkeypatch.setattr(runtime, "get_graph", lambda: FakeGraph())
    r = await client.post("/api/agent", json={"user_id": "u1", "message": "订单 1001 到哪了"})
    assert r.status_code == 200
    body = r.json()
    assert isinstance(body["conversation_id"], int)
    assert body["answer"] == "订单 1001 正在运输中。"
    assert body["tool_calls"][0]["name"] == "query_logistics"
    assert body["tool_results"][0]["ok"] is True
    # Ruling 19-4:/api/agent 显式序列化字段,citations 同步透出(与流式对齐)
    assert body["citations"][0]["id"] == 5
    assert body["suggested_actions"][0]["type"] == "create_ticket"


async def test_agent_chitchat_via_graph_has_no_tools(client, db_session_factory, db_clean,
                                                     real_graph, monkeypatch):
    async def fake_classify(query, history=""): return {"intent": "闲聊", "confidence": 1.0}
    monkeypatch.setattr("app.core.intent.classify", fake_classify)
    r = await client.post("/api/agent", json={"user_id": "u1", "message": "你好呀"})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"] == SCRIPT_REPLY_CHITCHAT
    assert body["tool_calls"] == []
    assert body["tool_results"] == []
    assert body["suggested_actions"] == []
    assert body["citations"] == []


async def test_agent_second_turn_does_not_leak_previous_actions(client, db_session_factory,
                                                                db_clean, real_graph, monkeypatch):
    """checkpointer 跨轮持久:上一轮投诉的 suggested_actions 不得泄漏进本轮闲聊。"""
    intent = "投诉"
    async def fake_classify(query, history=""): return {"intent": intent, "confidence": 1.0}
    monkeypatch.setattr("app.core.intent.classify", fake_classify)
    first = await client.post("/api/agent", json={"user_id": "u1", "message": "快递破损,投诉!"})
    assert first.status_code == 200
    b1 = first.json()
    assert b1["answer"] == COMPLAINT_REPLY
    assert [a["type"] for a in b1["suggested_actions"]] == ["transfer_human", "create_ticket"]

    intent = "闲聊"
    second = await client.post("/api/agent", json={
        "user_id": "u1", "message": "谢谢", "conversation_id": b1["conversation_id"]})
    assert second.status_code == 200
    b2 = second.json()
    assert b2["conversation_id"] == b1["conversation_id"]
    assert b2["answer"] == SCRIPT_REPLY_CHITCHAT
    assert b2["suggested_actions"] == []
    assert b2["tool_calls"] == []


async def test_agent_endpoint_404_on_unknown_conversation(client, db_session_factory, db_clean):
    r = await client.post("/api/agent",
                          json={"user_id": "u1", "message": "hi", "conversation_id": 999})
    assert r.status_code == 404


async def test_agent_endpoint_503_on_db_error(client, monkeypatch):
    async def broken_create(uid): raise SQLAlchemyError("db down")
    monkeypatch.setattr(runtime.repository, "create_conversation", broken_create)
    r = await client.post("/api/agent", json={"user_id": "u1", "message": "hi"})
    assert r.status_code == 503


async def test_agent_endpoint_502_on_upstream_error(client, db_session_factory, db_clean,
                                                    monkeypatch):
    class BrokenGraph:
        async def ainvoke(self, inp, config):
            raise RuntimeError("upstream 502")
    monkeypatch.setattr(runtime, "get_graph", lambda: BrokenGraph())
    r = await client.post("/api/agent", json={"user_id": "u1", "message": "订单 1001 到哪了"})
    assert r.status_code == 502


async def test_agent_endpoint_422_on_missing_fields(client):
    r = await client.post("/api/agent", json={"message": "hi"})
    assert r.status_code == 422

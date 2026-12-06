import pytest
from contextlib import nullcontext

from app.graph import runtime


@pytest.mark.asyncio
async def test_get_turn_snapshot_uses_latest_user_message(monkeypatch):
    from langchain_core.messages import HumanMessage, AIMessage

    class Graph:
        async def aget_state(self, config):
            assert config["configurable"]["thread_id"] == "47"
            return type("Snapshot", (), {"values": {
                "messages": [HumanMessage("旧问题"), AIMessage("旧回答"),
                             HumanMessage("本轮问题"), AIMessage("本轮回答")],
                "retrieved_snapshot": [{"question": "证据"}],
            }})()

    monkeypatch.setattr(runtime, "get_graph", lambda: Graph())
    assert await runtime.get_turn_snapshot(47) == {
        "question": "本轮问题", "snapshot": [{"question": "证据"}]}


@pytest.mark.asyncio
async def test_nonstream_turn_tags_the_trace_after_classifier_context_is_lost(monkeypatch):
    tagged = []
    class Span:
        def update_trace(self, **attrs): tagged.append(attrs)
    class Graph:
        async def ainvoke(self, inp, config):
            return {"intent": "物流", "intent_confidence": 0.93, "messages": []}
    async def created(uid): return 991
    async def appended(*args, **kwargs): return 1
    monkeypatch.setattr(runtime.repository, "create_conversation", created)
    monkeypatch.setattr(runtime.repository, "append_message", appended)
    monkeypatch.setattr(runtime, "get_graph", lambda: Graph())
    monkeypatch.setattr(runtime, "trace_turn", lambda cid: nullcontext(Span()), raising=False)
    await runtime.run_turn("u", "订单1001物流", None)
    assert tagged == [{"session_id": "991", "metadata": {"intent": "物流", "intent_confidence": 0.93},
                       "tags": ["intent:物流"]}]


@pytest.mark.asyncio
async def test_stream_turn_tags_the_trace_after_graph_finishes(monkeypatch):
    tagged = []
    class Span:
        def update_trace(self, **attrs): tagged.append(attrs)
    class Graph:
        async def astream(self, inp, config, stream_mode=None):
            yield ("updates", {"script_reply": {"answer": "已查到"}})
        async def aget_state(self, config):
            return type("Snapshot", (), {"values": {
                "intent": "订单", "intent_confidence": 0.84}})()
    monkeypatch.setattr(runtime, "get_graph", lambda: Graph())
    monkeypatch.setattr(runtime, "trace_turn", lambda cid: nullcontext(Span()), raising=False)
    [event async for event in runtime._stream_events(992, {"messages": []})]
    assert tagged == [{"session_id": "992", "metadata": {"intent": "订单", "intent_confidence": 0.84},
                       "tags": ["intent:订单"]}]


@pytest.mark.asyncio
async def test_run_turn_creates_conversation_when_none(monkeypatch):
    async def fake_create(uid): return 42
    async def fake_append(cid, role, content=None, **k): return 1

    class FakeGraph:
        async def aget_state(self, config):
            intr = type("I", (), {"value": {"orders": [{"order_id":"1001"}]}})()
            return type("S", (), {"next": ("fetch_order",), "interrupts": (intr,)})()
        async def ainvoke(self, inp, config):
            assert config["metadata"]["langfuse_session_id"] == "42"
            return {"answer": "hi", "messages": [], "conversation_id": inp["conversation_id"]}

    monkeypatch.setattr(runtime.repository, "create_conversation", fake_create)
    monkeypatch.setattr(runtime.repository, "append_message", fake_append)
    monkeypatch.setattr(runtime, "get_graph", lambda: FakeGraph())

    out = await runtime.run_turn("u1", "你好", None)
    assert out["conversation_id"] == 42


@pytest.mark.asyncio
async def test_run_turn_raises_when_conversation_missing(monkeypatch):
    async def fake_get(cid): return None
    monkeypatch.setattr(runtime.repository, "get_conversation", fake_get)
    with pytest.raises(runtime.ConversationNotFound):
        await runtime.run_turn("u1", "hi", 999)


@pytest.mark.asyncio
async def test_stream_turn_maps_events(monkeypatch):
    async def fake_create(uid): return 7
    async def fake_append(cid, role, content=None, **k): return 1
    monkeypatch.setattr(runtime.repository, "create_conversation", fake_create)
    monkeypatch.setattr(runtime.repository, "append_message", fake_append)

    from langchain_core.messages import AIMessage, ToolMessage

    class FakeGraph:
        async def astream(self, inp, config, stream_mode=None):
            assert config["metadata"]["langfuse_session_id"] == "7"
            # messages 模式:agent_llm 的 token
            yield ("messages", (AIMessage("已"), {"langgraph_node": "main_agent"}))
            yield ("messages", (AIMessage("发货"), {"langgraph_node": "main_agent"}))
            # messages 模式:非答复节点 token 应被过滤
            yield ("messages", (AIMessage("订单"), {"langgraph_node": "classify_intent"}))
            # updates 模式:工具帧 + citations + actions
            yield ("updates", {"agent_tools": {"messages": [
                ToolMessage(content="{}", tool_call_id="1", name="query_logistics")]}})
            yield ("updates", {"retrieve_knowledge": {"citations": [{"n": 1}]}})
            yield ("updates", {"complaint_reply": {"answer": "抱歉",
                    "suggested_actions": [{"type": "transfer_human"}]}})

    monkeypatch.setattr(runtime, "get_graph", lambda: FakeGraph())
    events = [e async for e in runtime.stream_turn("u1", "订单1001物流", None)]
    kinds = [e["type"] for e in events]
    deltas = [e["text"] for e in events if e["type"] == "delta"]
    tools = [e["name"] for e in events if e["type"] == "tool"]
    assert "已" in deltas and "发货" in deltas
    assert "订单" not in deltas  # 非答复节点被过滤
    assert tools == ["query_logistics"]
    assert any(e["type"] == "citations" for e in events)
    assert any(e["type"] == "actions" for e in events)
    assert kinds[-1] == "done" and events[-1]["conversation_id"] == 7


def test_graph_input_resets_all_per_turn_fields():
    """Ruling 6:checkpointer 会持久化普通字段,每轮输入必须显式重置,避免跨轮泄漏。"""
    inp = runtime._graph_input("u", "hi", 1)
    assert inp["user_id"] == "u"
    assert inp["conversation_id"] == 1
    assert inp["answer"] == ""
    assert inp["evidence"] == ""
    assert inp["citations"] == []
    assert inp["evidence_strong"] is False
    assert inp["suggested_actions"] == []
    assert inp["steps"] == 0
    assert inp["tokens_used"] == 0
    assert inp["trace"] == {"__reset__": True}


def test_ch06_input_resets_order_and_query():
    inp = runtime._graph_input("u", "hello", 1)
    assert inp["resolved_query"] == ""
    assert inp["intent_confidence"] == 0.0
    assert inp["order_id"] == ""
    assert inp["order_data"] == {}

@pytest.mark.asyncio
async def test_stream_turn_emits_interrupt_event(monkeypatch):
    async def fake_create(uid): return 9
    async def fake_append(cid, role, content=None, **k): return 1
    monkeypatch.setattr(runtime.repository, "create_conversation", fake_create)
    monkeypatch.setattr(runtime.repository, "append_message", fake_append)

    class Intr:
        def __init__(self, value): self.value = value

    class FakeGraph:
        async def astream(self, inp, config, stream_mode=None):
            yield ("updates", {"fetch_order": None})
            yield ("updates", {"__interrupt__": (Intr({"type": "select_order",
                     "orders": [{"order_id": "1001"}]}),)})
    monkeypatch.setattr(runtime, "get_graph", lambda: FakeGraph())
    events = [e async for e in runtime.stream_turn("u1", "我要退款", None)]
    intr = [e for e in events if e["type"] == "interrupt"]
    assert intr and intr[0]["kind"] == "select_order"
    assert intr[0]["conversation_id"] == 9
    assert intr[0]["orders"] == [{"order_id": "1001"}]


@pytest.mark.asyncio
async def test_resume_turn_drives_command(monkeypatch):
    from langgraph.types import Command
    seen = {}

    class FakeGraph:
        async def aget_state(self, config):
            intr = type("I", (), {"value": {"orders": [{"order_id":"1001"}]}})()
            return type("S", (), {"next": ("fetch_order",), "interrupts": (intr,)})()
        async def ainvoke(self, inp, config):
            assert config["metadata"]["langfuse_session_id"] == "5"
            seen["is_command"] = isinstance(inp, Command)
            seen["resume"] = getattr(inp, "resume", None)
            return {"answer": "这一单可以退款", "messages": []}
    async def fake_get(cid): return object()
    monkeypatch.setattr(runtime.repository, "get_conversation", fake_get)
    monkeypatch.setattr(runtime, "get_graph", lambda: FakeGraph())
    out = await runtime.resume_turn(5, "1001")
    assert seen["is_command"] and seen["resume"] == "1001"
    assert out["conversation_id"] == 5 and out["state"]["answer"] == "这一单可以退款"

@pytest.mark.asyncio
async def test_resume_rejects_unpaused_graph(monkeypatch):
    class Graph:
        async def aget_state(self, config): return type("S", (), {"next": (), "interrupts": ()})()
    async def found(cid): return object()
    monkeypatch.setattr(runtime.repository, "get_conversation", found)
    monkeypatch.setattr(runtime, "get_graph", lambda: Graph())
    with pytest.raises(runtime.InvalidResume):
        await runtime.resume_turn(5, "1001")


@pytest.mark.asyncio
async def test_ticket_confirmation_resume_requires_matching_interrupt(monkeypatch):
    class Graph:
        async def aget_state(self, config):
            intr = type("I", (), {"value": {"type": "confirm_ticket", "confirm_token": "test-token",
                                            "preview": {"description": "漏电"}}})()
            return type("S", (), {"next": ("agent_tools",), "interrupts": (intr,)})()
    async def found(cid): return object()
    monkeypatch.setattr(runtime.repository, "get_conversation", found)
    monkeypatch.setattr(runtime, "get_graph", lambda: Graph())
    await runtime._check_pending_resume(5, {"confirmed": False, "confirm_token": "test-token"})
    with pytest.raises(runtime.InvalidResume):
        await runtime._check_pending_resume(5, {"confirmed": True})
    with pytest.raises(runtime.InvalidResume):
        await runtime._check_pending_resume(5, {"confirmed": True, "confirm_token": "wrong"})
    with pytest.raises(runtime.InvalidResume):
        await runtime._check_pending_resume(5, "1001")
    with pytest.raises(runtime.InvalidResume):
        await runtime._check_pending_resume(5, {"confirmed": "yes"})


@pytest.mark.asyncio
async def test_concurrent_confirmation_runs_graph_once(monkeypatch):
    import asyncio
    from langgraph.types import Command
    class Graph:
        pending = True
        calls = 0
        async def aget_state(self, config):
            interrupts = (type("I", (), {"value": {"type": "confirm_ticket",
                "confirm_token": "test-token", "preview": {}}})(),) if self.pending else ()
            return type("S", (), {"next": ("agent_tools",) if self.pending else (),
                                  "interrupts": interrupts})()
        async def ainvoke(self, source, config):
            assert isinstance(source, Command)
            self.calls += 1
            await asyncio.sleep(0.05)
            self.pending = False
            return {"messages": []}
    graph = Graph()
    async def found(cid): return object()
    async def noop(*args): return None
    monkeypatch.setattr(runtime.repository, "get_conversation", found)
    monkeypatch.setattr(runtime, "get_graph", lambda: graph)
    monkeypatch.setattr(runtime, "settle_layers", noop)
    monkeypatch.setattr(runtime.summarizer, "maybe_schedule_summary", noop)
    decision = {"confirmed": True, "confirm_token": "test-token"}
    results = await asyncio.gather(runtime.resume_turn(5, decision), runtime.resume_turn(5, decision),
                                   return_exceptions=True)
    assert graph.calls == 1
    assert sum(isinstance(item, runtime.InvalidResume) for item in results) == 1


@pytest.mark.asyncio
async def test_stream_turn_emits_ticket_preview(monkeypatch):
    async def fake_create(uid): return 9
    async def fake_append(cid, role, content=None, **kw): return 1
    monkeypatch.setattr(runtime.repository, "create_conversation", fake_create)
    monkeypatch.setattr(runtime.repository, "append_message", fake_append)
    class Intr:
        value = {"type": "confirm_ticket", "confirm_token": "test-token",
                 "preview": {"ticket_type": "售后", "description": "漏电"}}
    class Graph:
        async def astream(self, inp, config, stream_mode=None):
            yield ("updates", {"__interrupt__": (Intr(),)})
    monkeypatch.setattr(runtime, "get_graph", lambda: Graph())
    events = [event async for event in runtime.stream_turn("u", "建工单", None)]
    assert events == [{"type": "interrupt", "kind": "confirm_ticket", "conversation_id": 9,
                       "preview": {"ticket_type": "售后", "description": "漏电"},
                       "confirm_token": "test-token"}]

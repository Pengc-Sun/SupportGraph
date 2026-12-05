from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.core.memory import SessionStore, trim_history
from app.core.memory import build_window, compress_reply, compress_tool_result, layer_tokens, next_layer1_from, summary_line, to_layer2

def test_store_get_unknown_session_returns_empty():
    assert SessionStore().get("nope") == []

def test_store_append_and_get_isolated_by_session():
    store = SessionStore()
    store.append("a", HumanMessage("hi"), AIMessage("hello"))
    store.append("b", HumanMessage("嗨"))
    assert len(store.get("a")) == 2
    assert len(store.get("b")) == 1

def test_trim_keeps_recent_and_starts_on_human():
    msgs = []
    for i in range(20):
        msgs.append(HumanMessage(f"问题{i}:" + "喵" * 50))
        msgs.append(AIMessage(f"回答{i}:" + "喵" * 50))
    trimmed = trim_history(msgs, max_tokens=200)
    assert 0 < len(trimmed) < len(msgs)
    assert trimmed[0].type == "human"
    assert trimmed[-1] == msgs[-1]

def test_trim_noop_when_under_budget():
    msgs = [HumanMessage("hi"), AIMessage("hello")]
    assert trim_history(msgs, max_tokens=2000) == msgs

def test_three_layers_preserve_user_and_tool_calls():
    msgs = [HumanMessage("最早", id="db-1"), AIMessage("已知", id="a1"),
            HumanMessage("中间原话", id="db-3"), AIMessage("长回答" * 50, tool_calls=[{"name": "lookup", "args": {}, "id": "call1"}]),
            ToolMessage("结果" * 300, tool_call_id="call1", name="lookup"),
            HumanMessage("最近", id="db-6"), AIMessage("最近回答")]
    window = build_window(msgs, 1, 3, max_tokens=10000)
    assert [m.content for m in window if isinstance(m, HumanMessage)] == ["中间原话", "最近"]
    assert window[1].tool_calls == msgs[3].tool_calls
    assert "略" in window[1].content and "结果从略" in window[2].content
    assert window[-1].content == "最近回答"
    l2, l1 = layer_tokens(msgs, 1, 3)
    assert l2 > 0 and l1 > 0
    assert next_layer1_from(msgs, 1, l1) == 3

def test_layer2_helpers_and_missing_anchor():
    assert compress_reply("短文", 3) == "短文"
    assert compress_reply("很长的回复", 3).endswith("…(略)")
    assert compress_tool_result("x", "ok") == "ok"
    assert to_layer2([HumanMessage("原话")])[0].content == "原话"
    assert summary_line(None) == ""
    assert "早前" in summary_line("订单")
    assert build_window([HumanMessage("无锚点")], 10, 10) == [HumanMessage("无锚点")]

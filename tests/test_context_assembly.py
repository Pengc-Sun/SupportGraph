import logging

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from app.core.prompts import AGENT_SYSTEM
from app.graph import nodes


def test_agent_context_single_stable_system_and_layered_window(caplog):
    state = {
        "conversation_id": 9, "summary": "订单1001此前已发货", "summary_upto_msg_id": 1,
        "layer1_from_msg_id": 3, "route": "refund_flow",
        "evidence": "[1] 七天规则", "order_data": {"order_id": "1001"},
        "messages": [HumanMessage("早期消息", id="db-1"), AIMessage("早期答复"),
                     HumanMessage("中间原话", id="db-3"), AIMessage("中间客服长回答" * 30),
                     HumanMessage("本轮想退款", id="db-5")],
    }
    with caplog.at_level(logging.INFO):
        first = nodes._agent_messages(state)
    assert first[0] == SystemMessage(AGENT_SYSTEM)
    assert sum(isinstance(m, SystemMessage) for m in first) == 1
    assert "早期消息" not in str(first)
    assert "中间原话" in str(first)
    assert "订单1001此前已发货" in first[-1].content
    assert "七天规则" in first[-1].content
    assert "1001" in first[-1].content
    assert "model_ctx" in caplog.text
    state["messages"].extend([AIMessage("查一下", tool_calls=[{"name": "lookup", "args": {}, "id": "c1"}]),
                              ToolMessage("数据", tool_call_id="c1")])
    second = nodes._agent_messages(state)
    assert first == second[:len(first)]


def test_history_context_uses_summary_and_window(caplog):
    state = {"conversation_id": 9, "summary": "最早的订单1001", "summary_upto_msg_id": 1,
             "layer1_from_msg_id": 0,
             "messages": [HumanMessage("早期消息", id="db-1"), AIMessage("早期答复"),
                          HumanMessage("后来问题", id="db-3"), AIMessage("后来回答"),
                          HumanMessage("本轮", id="db-5")]}
    with caplog.at_level(logging.INFO):
        result = nodes._history_text(state)
    assert "最早的订单1001" in result and "后来问题" in result
    assert "早期消息" not in result and "本轮" not in result
    assert "history_ctx" in caplog.text

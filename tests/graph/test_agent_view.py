from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from app.api.agent import _views_from_state


def test_views_rebuilt_from_messages():
    ai = AIMessage("", tool_calls=[{"name": "query_order", "args": {"order_id": "1"}, "id": "c1"}])
    tm = ToolMessage(content='{"status":"已发货"}', tool_call_id="c1", name="query_order")
    calls, results = _views_from_state({"messages": [HumanMessage("q"), ai, tm, AIMessage("答")]})
    assert calls[0].name == "query_order"
    assert results[0].tool_call_id == "c1"
    assert results[0].name == "query_order"


def test_views_only_cover_current_turn():
    """Ruling 7:checkpointer 下终态含跨轮全量历史,工具轨迹只取最后一条 HumanMessage 之后。"""
    old_ai = AIMessage("", tool_calls=[{"name": "query_order", "args": {"order_id": "1"}, "id": "old"}])
    old_tm = ToolMessage(content='{"status":"已发货"}', tool_call_id="old", name="query_order")
    state = {"messages": [HumanMessage("旧问题"), old_ai, old_tm, AIMessage("旧答复"),
                          HumanMessage("新问题"), AIMessage("新答复")]}
    calls, results = _views_from_state(state)
    assert calls == []
    assert results == []


def test_views_current_turn_tools_exclude_previous_turn():
    """Ruling 7:新一轮自己有工具时,只透出新一轮的调用/结果,不混入上一轮的。"""
    old_ai = AIMessage("", tool_calls=[{"name": "query_order", "args": {"order_id": "1"}, "id": "old"}])
    old_tm = ToolMessage(content="{}", tool_call_id="old", name="query_order")
    new_ai = AIMessage("", tool_calls=[{"name": "query_logistics", "args": {"tracking_no": "SF1"}, "id": "new"}])
    new_tm = ToolMessage(content='{"status":"运输中"}', tool_call_id="new", name="query_logistics")
    state = {"messages": [HumanMessage("旧问题"), old_ai, old_tm, AIMessage("旧答复"),
                          HumanMessage("新问题"), new_ai, new_tm, AIMessage("新答复")]}
    calls, results = _views_from_state(state)
    assert [c.id for c in calls] == ["new"]
    assert [r.tool_call_id for r in results] == ["new"]
    assert results[0].ok is True


def test_views_error_tool_result_marked_not_ok():
    ai = AIMessage("", tool_calls=[{"name": "query_order", "args": {}, "id": "c1"}])
    tm = ToolMessage(content="上游超时", tool_call_id="c1", name="query_order", status="error")
    calls, results = _views_from_state({"messages": [HumanMessage("q"), ai, tm]})
    assert calls[0].id == "c1"
    assert results[0].ok is False

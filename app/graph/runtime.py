import logging
from langgraph.types import Command
from collections.abc import AsyncIterator

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from app.config import settings
from app.db import repository
from app.graph.build import build_graph

logger = logging.getLogger(__name__)

# 会流式吐答复 token 的节点(其余节点的模型调用 token 不进 delta)
ANSWER_NODES = {"main_agent"}
# 确定性节点把答复写在 state['answer'],整块作为 delta 吐出
DETERMINISTIC_ANSWER_NODES = {"script_reply", "complaint_reply", "fallback_reply"}
CITATION_NODES = {"retrieve_knowledge", "retrieve_policy"}

_graph = None
_cm = None  # AsyncSqliteSaver context manager,持有以免被 GC


class ConversationNotFound(Exception):
    pass

class InvalidResume(Exception):
    pass


async def init_graph() -> None:
    """lifespan 起:开持久 checkpointer + setup + 编译图。"""
    global _graph, _cm
    _cm = AsyncSqliteSaver.from_conn_string(settings.checkpointer_db_path)
    checkpointer = await _cm.__aenter__()
    await checkpointer.setup()
    _graph = build_graph(checkpointer=checkpointer)
    logger.info("ch06 图已编译,checkpointer=%s", settings.checkpointer_db_path)


async def close_graph() -> None:
    global _graph, _cm
    if _cm is not None:
        await _cm.__aexit__(None, None, None)
        _cm = None
    _graph = None


def get_graph():
    if _graph is None:
        raise RuntimeError("图未初始化,应在 FastAPI lifespan 调 init_graph()")
    return _graph


async def _ensure_conversation(user_id: str, conversation_id: int | None) -> int:
    if conversation_id is None:
        return await repository.create_conversation(user_id)
    if await repository.get_conversation(conversation_id) is None:
        raise ConversationNotFound(conversation_id)
    return conversation_id


def _graph_input(user_id: str, message: str, cid: int) -> dict:
    # checkpointer 持久化普通字段,每轮显式重置,避免上一轮的 answer/trace 等泄漏到本轮
    return {"messages": [HumanMessage(message)], "user_id": user_id,
            "conversation_id": cid,
            "resolved_query": "", "intent_confidence": 0.0, "order_id": "", "order_data": {},
            "answer": "", "evidence": "", "citations": [], "evidence_strong": False,
            "suggested_actions": [], "steps": 0, "tokens_used": 0,
            "trace": {"__reset__": True}}


async def run_turn(user_id, message, conversation_id) -> dict:
    """非流式:落 user 消息 → ainvoke → 返回终态(供 /api/agent、eval)。"""
    cid = await _ensure_conversation(user_id, conversation_id)
    await repository.append_message(cid, "user", content=message)
    config = {"configurable": {"thread_id": str(cid)}}
    final = await get_graph().ainvoke(_graph_input(user_id, message, cid), config)
    return {"conversation_id": cid, "state": final, "interrupt": _interrupt_orders(final)}


async def _stream_events(cid: int, stream_source) -> AsyncIterator[dict]:
    config = {"configurable": {"thread_id": str(cid)}}
    actions: list = []
    async for mode, chunk in get_graph().astream(
            stream_source, config, stream_mode=["messages", "updates"]):
        if mode == "messages":
            msg, meta = chunk
            if meta.get("langgraph_node") in ANSWER_NODES:
                text = msg.content if isinstance(msg.content, str) else ""
                if text:
                    yield {"type": "delta", "text": text}
        elif mode == "updates":
            if "__interrupt__" in chunk:
                payload = chunk["__interrupt__"][0].value
                yield {"type": "interrupt", "kind": payload.get("type", ""),
                       "orders": payload.get("orders", []), "conversation_id": cid}
                return
            for node, upd in chunk.items():
                if not isinstance(upd, dict):
                    continue
                if node in DETERMINISTIC_ANSWER_NODES and upd.get("answer"):
                    yield {"type": "delta", "text": upd["answer"]}
                if node in CITATION_NODES and upd.get("citations"):
                    yield {"type": "citations", "items": upd["citations"]}
                if node == "agent_tools":
                    for m in upd.get("messages", []):
                        name = getattr(m, "name", None)
                        if name and name not in ("create_ticket", "submit_refund"):
                            yield {"type": "tool", "name": name}
                if upd.get("suggested_actions"):
                    actions = upd["suggested_actions"]
    if actions:
        yield {"type": "actions", "items": actions}
    yield {"type": "done", "conversation_id": cid}


async def stream_turn(user_id, message, conversation_id) -> AsyncIterator[dict]:
    cid = await _ensure_conversation(user_id, conversation_id)
    await repository.append_message(cid, "user", content=message)
    async for ev in _stream_events(cid, _graph_input(user_id, message, cid)):
        yield ev


async def _check_pending_order(conversation_id: int, resume_value: str) -> None:
    config = {"configurable": {"thread_id": str(conversation_id)}}
    snap = await get_graph().aget_state(config)
    interrupts = getattr(snap, "interrupts", ()) if snap else ()
    orders = interrupts[0].value.get("orders", []) if interrupts else []
    if not snap or "fetch_order" not in snap.next or resume_value not in {o.get("order_id") for o in orders}:
        raise InvalidResume("没有待选择的订单")

async def stream_resume(conversation_id: int, resume_value) -> AsyncIterator[dict]:
    """前端点选订单后续跑同一会话的暂停流。"""
    if await repository.get_conversation(conversation_id) is None:
        raise ConversationNotFound(conversation_id)
    await _check_pending_order(conversation_id, resume_value)
    async for ev in _stream_events(conversation_id, Command(resume=resume_value)):
        yield ev

def _interrupt_orders(state: dict):
    intr = state.get("__interrupt__")
    if not intr:
        return None
    return intr[0].value.get("orders")


async def resume_turn(conversation_id: int, resume_value) -> dict:
    """非流式续跑(供 /api/agent、eval):Command(resume) 回填后跑到下一个中断或结束。"""
    if await repository.get_conversation(conversation_id) is None:
        raise ConversationNotFound(conversation_id)
    config = {"configurable": {"thread_id": str(conversation_id)}}
    await _check_pending_order(conversation_id, resume_value)
    final = await get_graph().ainvoke(Command(resume=resume_value), config)
    return {"conversation_id": conversation_id, "state": final,
            "interrupt": _interrupt_orders(final)}

import asyncio
import logging
import secrets
from weakref import WeakValueDictionary
from langgraph.types import Command
from collections.abc import AsyncIterator

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from app.config import settings
from app.db import repository
from app.core import budget, memory, summarizer
from app.core.observability import attach_observability, record_trace_intent, trace_turn
from app.graph.build import build_graph

logger = logging.getLogger(__name__)

# 会流式吐答复 token 的节点(其余节点的模型调用 token 不进 delta)
ANSWER_NODES = {"main_agent"}
# 确定性节点把答复写在 state['answer'],整块作为 delta 吐出
DETERMINISTIC_ANSWER_NODES = {"script_reply", "complaint_reply", "fallback_reply"}
CITATION_NODES = {"retrieve_knowledge", "retrieve_policy"}

_graph = None
_cm = None  # AsyncSqliteSaver context manager,持有以免被 GC
_resume_locks: WeakValueDictionary[int, asyncio.Lock] = WeakValueDictionary()


def _resume_lock(conversation_id: int) -> asyncio.Lock:
    # A live caller retains the lock; completed conversations do not accumulate entries.
    lock = _resume_locks.get(conversation_id)
    if lock is None:
        lock = asyncio.Lock()
        _resume_locks[conversation_id] = lock
    return lock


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
    _graph = attach_observability(build_graph(checkpointer=checkpointer))
    estimate = budget.compute()
    logger.info("context budget %s", budget.describe(estimate))
    if not estimate.healthy:
        logger.warning("context budget cannot fit one estimated turn")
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


async def get_turn_snapshot(conversation_id: int) -> dict:
    """Read latest turn's question and evidence; caller checks question identity."""
    config = {"configurable": {"thread_id": str(conversation_id)}}
    state = await get_graph().aget_state(config)
    values = getattr(state, "values", None) or {}
    question = ""
    for message in reversed(values.get("messages", [])):
        if getattr(message, "type", "") == "human":
            question = message.content if isinstance(message.content, str) else ""
            break
    return {"question": question, "snapshot": values.get("retrieved_snapshot") or []}


async def _ensure_conversation(user_id: str, conversation_id: int | None) -> tuple[int, str, int, int]:
    if conversation_id is None:
        return await repository.create_conversation(user_id), "", 0, 0
    conv = await repository.get_conversation(conversation_id)
    if conv is None:
        raise ConversationNotFound(conversation_id)
    return conversation_id, conv.summary or "", conv.summary_upto_msg_id or 0, conv.layer1_from_msg_id or 0


def _graph_input(user_id: str, message: str, cid: int, msg_id: int = 0,
                 summary: str = "", upto: int = 0, layer1_from: int = 0) -> dict:
    # checkpointer 持久化普通字段,每轮显式重置,避免上一轮的 answer/trace 等泄漏到本轮
    return {"messages": [HumanMessage(message, id=f"db-{msg_id}" if msg_id else None)], "user_id": user_id,
            "conversation_id": cid,
            "summary": summary, "summary_upto_msg_id": upto,
            "layer1_from_msg_id": layer1_from,
            "resolved_query": "", "intent_confidence": 0.0, "order_id": "", "order_data": {},
            "answer": "", "evidence": "", "citations": [], "evidence_strong": False,
            "evidence_confidence": 0.0, "fallback_source": "", "retrieved_snapshot": [],
            "suggested_actions": [], "steps": 0, "ticket_attempted": False, "tokens_used": 0,
            "trace": {"__reset__": True}}


async def run_turn(user_id, message, conversation_id) -> dict:
    """非流式:落 user 消息 → ainvoke → 返回终态(供 /api/agent、eval)。"""
    cid, summary, upto, layer1 = await _ensure_conversation(user_id, conversation_id)
    msg_id = await repository.append_message(cid, "user", content=message)
    config = {"configurable": {"thread_id": str(cid)},
              "metadata": {"langfuse_session_id": str(cid)}}
    with trace_turn(cid) as span:
        final = await get_graph().ainvoke(_graph_input(user_id, message, cid, msg_id, summary, upto, layer1), config)
        record_trace_intent(span, final, cid)
    if not _interrupt_payload(final):
        await settle_layers(cid, final, upto, layer1)
        await summarizer.maybe_schedule_summary(cid)
    return {"conversation_id": cid, "state": final, "interrupt": _interrupt_payload(final)}


async def _stream_graph_events(cid: int, stream_source) -> AsyncIterator[dict]:
    config = {"configurable": {"thread_id": str(cid)},
              "metadata": {"langfuse_session_id": str(cid)}}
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
                event = {"type": "interrupt", "kind": payload.get("type", ""),
                         "conversation_id": cid}
                for key in ("orders", "preview", "confirm_token"):
                    if payload.get(key) is not None:
                        event[key] = payload[key]
                yield event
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


async def _stream_events(cid: int, stream_source) -> AsyncIterator[dict]:
    with trace_turn(cid) as span:
        async for event in _stream_graph_events(cid, stream_source):
            yield event
        if span is not None:
            try:
                snapshot = await get_graph().aget_state(
                    {"configurable": {"thread_id": str(cid)}})
                record_trace_intent(span, snapshot.values if snapshot else {}, cid)
            except Exception:
                logger.debug("Langfuse streamed intent update failed", exc_info=True)


async def stream_turn(user_id, message, conversation_id) -> AsyncIterator[dict]:
    cid, summary, upto, layer1 = await _ensure_conversation(user_id, conversation_id)
    msg_id = await repository.append_message(cid, "user", content=message)
    completed = False
    async for ev in _stream_events(cid, _graph_input(user_id, message, cid, msg_id, summary, upto, layer1)):
        completed = ev.get("type") == "done"
        yield ev
    if completed:
        await settle_layers(cid, None, upto, layer1)
        await summarizer.maybe_schedule_summary(cid)


async def _check_pending_resume(conversation_id: int, resume_value) -> None:
    config = {"configurable": {"thread_id": str(conversation_id)}}
    snap = await get_graph().aget_state(config)
    interrupts = getattr(snap, "interrupts", ()) if snap else ()
    if not snap or not interrupts:
        raise InvalidResume("没有待确认的操作")
    payload = interrupts[0].value
    if (isinstance(resume_value, str) and "fetch_order" in snap.next
            and payload.get("type", "select_order") == "select_order"
            and resume_value in {o.get("order_id") for o in payload.get("orders", [])}):
        return
    if (isinstance(resume_value, dict) and "agent_tools" in snap.next
            and payload.get("type") == "confirm_ticket"
            and type(resume_value.get("confirmed")) is bool
            and isinstance(resume_value.get("confirm_token"), str)
            and secrets.compare_digest(payload.get("confirm_token", ""),
                                       resume_value["confirm_token"])):
        return
    raise InvalidResume("当前会话没有匹配的待确认操作")

async def stream_resume(conversation_id: int, resume_value) -> AsyncIterator[dict]:
    """Resume a pending order selection or ticket confirmation."""
    async with _resume_lock(conversation_id):
        if await repository.get_conversation(conversation_id) is None:
            raise ConversationNotFound(conversation_id)
        await _check_pending_resume(conversation_id, resume_value)
        completed = False
        async for ev in _stream_events(conversation_id, Command(resume=resume_value)):
            completed = ev.get("type") == "done"
            yield ev
        if completed:
            conv = await repository.get_conversation(conversation_id)
            await settle_layers(conversation_id, None, getattr(conv, "summary_upto_msg_id", None) or 0,
                                getattr(conv, "layer1_from_msg_id", None) or 0)
            await summarizer.maybe_schedule_summary(conversation_id)

def _interrupt_payload(state: dict):
    intr = state.get("__interrupt__")
    if not intr:
        return None
    return intr[0].value


async def resume_turn(conversation_id: int, resume_value) -> dict:
    """非流式续跑(供 /api/agent、eval):Command(resume) 回填后跑到下一个中断或结束。"""
    async with _resume_lock(conversation_id):
        if await repository.get_conversation(conversation_id) is None:
            raise ConversationNotFound(conversation_id)
        config = {"configurable": {"thread_id": str(conversation_id)},
                  "metadata": {"langfuse_session_id": str(conversation_id)}}
        await _check_pending_resume(conversation_id, resume_value)
        with trace_turn(conversation_id) as span:
            final = await get_graph().ainvoke(Command(resume=resume_value), config)
            record_trace_intent(span, final, conversation_id)
        if not _interrupt_payload(final):
            conv = await repository.get_conversation(conversation_id)
            await settle_layers(conversation_id, final, getattr(conv, "summary_upto_msg_id", None) or 0,
                                getattr(conv, "layer1_from_msg_id", None) or 0)
            await summarizer.maybe_schedule_summary(conversation_id)
        return {"conversation_id": conversation_id, "state": final,
                "interrupt": _interrupt_payload(final)}


async def settle_layers(cid: int, state: dict | None, summary_upto: int,
                        layer1_from: int) -> None:
    try:
        if state is None:
            snap = await get_graph().aget_state({"configurable": {"thread_id": str(cid)}})
            state = snap.values
        messages = state.get("messages", [])
        allowance = budget.compute().sliding * settings.layer1_ratio
        _, layer1_used = memory.layer_tokens(messages, summary_upto, layer1_from)
        if layer1_used > allowance:
            boundary = memory.next_layer1_from(messages, summary_upto, int(allowance))
            if boundary > layer1_from:
                await repository.update_layer1_from(cid, boundary)
                logger.info("层1 降级 conv=%s from=%s to=%s tokens=%s", cid, layer1_from, boundary, layer1_used)
    except Exception:
        logger.exception("层1 降级失败 conv=%s", cid)

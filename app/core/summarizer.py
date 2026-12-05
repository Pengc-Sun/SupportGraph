"""Append-only background conversation summarization."""

import asyncio
import logging

from langchain_core.messages import AIMessage, HumanMessage
from pydantic import BaseModel

from app.config import settings
from app.core import budget, memory
from app.core.llm import get_chat_model
from app.core.prompts import SUMMARY_PROMPT
from app.db import repository

logger = logging.getLogger(__name__)
_running: dict[int, asyncio.Task] = {}


class _Summary(BaseModel):
    summary: str


async def summarize_dialog(old_summary: str, dialog: str) -> str:
    model = get_chat_model(extra_body={"thinking": {"type": "disabled"}}, temperature=0,
                           model=settings.summary_model or None,
                           base_url=settings.summary_base_url or None,
                           api_key=settings.summary_api_key or None)
    chain = SUMMARY_PROMPT | model.with_structured_output(_Summary, method="function_calling")
    result = await chain.ainvoke({"old_summary": old_summary or "(无)", "dialog": dialog})
    return result.summary.strip()


def _layer2_rows(rows, upto: int, boundary: int):
    selected = []
    turn_user_id = 0
    for row in rows:
        if row.role == "user":
            turn_user_id = row.id
        if upto < turn_user_id <= boundary:
            selected.append(row)
    return selected


def _bounded_dialog_rows(rows):
    """Summarize complete turns in bounded batches, without advancing past omitted rows."""
    model = settings.summary_model or settings.chat_model
    allowance = min(8000, budget.lookup_window(model)[0] // 4)
    batches = []
    for row in rows:
        if row.role == "user" or not batches:
            batches.append([])
        batches[-1].append(row)
    chosen = []
    for batch in batches:
        candidate = chosen + batch
        dialog = "\n".join(f"{m.role}:{m.content or ''}" for m in candidate)
        if memory.chars_to_tokens(dialog) > allowance:
            if not chosen:
                raise ValueError("single dialog turn exceeds summary input budget")
            break
        chosen = candidate
    return chosen


async def _should_summarize(cid: int, conv=None) -> bool:
    conv = conv or await repository.get_conversation(cid)
    if not conv or not conv.layer1_from_msg_id:
        return False
    l2_tokens = None
    try:
        from app.graph import runtime
        snap = await runtime.get_graph().aget_state({"configurable": {"thread_id": str(cid)}})
        if snap and snap.values.get("messages"):
            l2_tokens, _ = memory.layer_tokens(snap.values["messages"],
                                               conv.summary_upto_msg_id or 0,
                                               conv.layer1_from_msg_id)
    except (RuntimeError, AttributeError):
        pass  # unit callers without an initialized graph use the persisted dialog
    if l2_tokens is None:
        rows = _layer2_rows(await repository.list_dialog_messages(cid),
                            conv.summary_upto_msg_id or 0, conv.layer1_from_msg_id)
        if not rows:
            return False
        msgs = [HumanMessage(m.content or "") if m.role == "user" else AIMessage(m.content or "")
                for m in rows]
        l2_tokens = memory.count_tokens(memory.to_layer2(msgs))
    allowance = budget.compute().sliding * (1 - settings.layer1_ratio)
    return l2_tokens > allowance


async def run_summary(conversation_id: int) -> None:
    conv = await repository.get_conversation(conversation_id)
    if not conv or not conv.layer1_from_msg_id:
        return
    upto, boundary = conv.summary_upto_msg_id or 0, conv.layer1_from_msg_id
    if boundary <= upto:
        return
    rows = _bounded_dialog_rows(_layer2_rows(
        await repository.list_dialog_messages(conversation_id), upto, boundary))
    if not rows:
        return
    dialog = "\n".join(f"{'用户' if m.role == 'user' else '客服'}:{m.content or ''}" for m in rows)
    content = await summarize_dialog(conv.summary or "", dialog)
    if not content:
        raise ValueError("empty summary")
    # The boundary is a user id. Include its assistant reply, then record the
    # actual final DB id so the whole anchored turn is covered exactly once.
    covered_id = rows[-1].id
    await repository.append_summary_segment(conversation_id, rows[0].id, covered_id, content)
    logger.info("summary done conv=%s upto=%s", conversation_id, covered_id)


def _done(cid: int, task: asyncio.Task) -> None:
    _running.pop(cid, None)
    try:
        task.result()
    except Exception:
        logger.exception("summary failed conv=%s", cid)


async def maybe_schedule_summary(cid: int) -> None:
    if cid in _running and not _running[cid].done():
        return
    try:
        if await _should_summarize(cid):
            logger.info("summary trigger conv=%s", cid)
            task = asyncio.create_task(run_summary(cid))
            _running[cid] = task
            task.add_done_callback(lambda t: _done(cid, t))
    except Exception:
        logger.exception("summary trigger failed conv=%s", cid)

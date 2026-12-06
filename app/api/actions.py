import asyncio
import logging

from fastapi import APIRouter, HTTPException
from sqlalchemy.exc import SQLAlchemyError

from app.db import repository
from app.schemas.actions import CreateTicketRequest, CreateTicketResponse

logger = logging.getLogger(__name__)
router = APIRouter()
_refund_locks: dict[int, asyncio.Lock] = {}


@router.post("/api/actions/create-ticket", response_model=CreateTicketResponse)
async def create_ticket_action(req: CreateTicketRequest) -> CreateTicketResponse:
    """建工单按钮:用户点了才写 tickets 表(复用 ch02 工单能力)。转人工是另一件事,纯前端。"""
    try:
        ticket_no = await repository.create_ticket(
            req.conversation_id, req.description, req.ticket_type)
    except SQLAlchemyError:
        logger.exception("建工单失败 conv=%s", req.conversation_id)
        raise HTTPException(status_code=503, detail="工单系统暂时不可用,请稍后重试")
    return CreateTicketResponse(ticket_no=ticket_no)

from app.schemas.actions import (
    CreateRefundRequest, CreateRefundResponse, CreateTicketRequest, CreateTicketResponse,
)


@router.post("/api/actions/create-refund", response_model=CreateRefundResponse)
async def create_refund_action(req: CreateRefundRequest) -> CreateRefundResponse:
    """退款表单提交:写 tickets(ticket_type='退款'),描述带订单号 + 固定类目原因。复用 ch02 工单能力。"""
    async with _refund_locks.setdefault(req.conversation_id, asyncio.Lock()):
        graph = runtime.get_graph()
        config = {"configurable": {"thread_id": str(req.conversation_id)}}
        snapshot = await graph.aget_state(config)
        actions = snapshot.values.get("suggested_actions", []) if snapshot else []
        allowed = any(a.get("type") == "refund_form" and
                      a.get("draft", {}).get("order_id") == req.order_id for a in actions)
        if not allowed:
            raise HTTPException(status_code=409, detail="当前会话没有该订单的退款申请入口")
        desc = f"退款申请 订单号={req.order_id} 原因={req.reason}"
        try:
            ticket_no = await repository.create_ticket(req.conversation_id, desc, "退款")
            await graph.aupdate_state(config, {"suggested_actions": [
                a for a in actions if not (a.get("type") == "refund_form" and
                a.get("draft", {}).get("order_id") == req.order_id)]})
        except SQLAlchemyError:
            logger.exception("退款单创建失败 conv=%s", req.conversation_id)
            raise HTTPException(status_code=503, detail="退款系统暂时不可用,请稍后重试")
    return CreateRefundResponse(ticket_no=ticket_no)

from collections.abc import AsyncIterator
from fastapi.responses import StreamingResponse
from app.graph import runtime
from app.schemas.actions import ResumeRequest
from app.api.chat import _sse
@router.post("/api/actions/resume")
async def resume_action(req: ResumeRequest):
    """Resume a paused order selection or ticket confirmation."""
    if (req.order_id is None) == (req.confirmed is None):
        raise HTTPException(status_code=400, detail="order_id 与 confirmed 必须且只能传一个")
    if req.confirmed is not None and not req.confirm_token:
        raise HTTPException(status_code=400, detail="确认工单需要预览令牌")
    resume_value = req.order_id if req.order_id is not None else {
        "confirmed": req.confirmed, "confirm_token": req.confirm_token}
    async def event_stream() -> AsyncIterator[str]:
        try:
            async for ev in runtime.stream_resume(req.conversation_id, resume_value):
                if ev["type"] == "tool":
                    yield _sse({"event": "tool", "name": ev["name"]})
                elif ev["type"] == "delta":
                    yield _sse({"delta": ev["text"]})
                elif ev["type"] == "citations":
                    yield _sse({"event": "citations", "items": ev["items"]})
                elif ev["type"] == "actions":
                    yield _sse({"event": "actions", "items": ev["items"]})
                elif ev["type"] == "interrupt":
                    yield _sse({"event": "interrupt", **{k: v for k, v in ev.items() if k != "type"}})
                elif ev["type"] == "done":
                    yield _sse({"event": "done", "conversation_id": ev["conversation_id"]})
        except runtime.InvalidResume:
            yield "event: error\n"
            yield _sse({"message": "确认操作已失效，请重新发起请求"})
            return
        except runtime.ConversationNotFound:
            yield "event: error\n"
            yield _sse({"message": "会话不存在"})
            return
        except Exception:
            logger.exception("续跑失败 conv=%s", req.conversation_id)
            yield "event: error\n"
            yield _sse({"message": "上游暂时不可用,请稍后重试"})
            return
        yield "data: [DONE]\n\n"

    return StreamingResponse(event_stream(), media_type="text/event-stream")

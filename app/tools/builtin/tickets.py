import asyncio
from typing import Annotated, Literal
from langchain_core.tools import InjectedToolArg, tool
from pydantic import Field
from app.config import settings
from app.db import repository
from app.tools import registry

@tool
async def create_ticket(
    description: Annotated[str, Field(min_length=1, pattern=r"\S")],
    ticket_type: Literal["售后", "投诉", "咨询"],
    conversation_id: Annotated[int, InjectedToolArg],
) -> dict:
    """仅在用户明确要求人工跟进时创建工单。先问清问题描述，不编造或填写占位文本。
    ticket_type 从售后、投诉、咨询中选；会话号由系统注入。"""
    if settings.demo_ticket_delay_seconds > 0:
        await asyncio.sleep(settings.demo_ticket_delay_seconds)
    ticket_no = await repository.create_ticket(conversation_id, description, ticket_type)
    return {"ticket_no": ticket_no, "status": "已转人工"}


registry.register(registry.spec_from_langchain_tool(create_ticket, source="builtin", inject_conversation=True))

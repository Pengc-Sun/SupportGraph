import pytest
from sqlalchemy import select

from app.db import repository
from app.db.models import ToolAuditLog

pytestmark = pytest.mark.asyncio(loop_scope="session")


async def test_insert_tool_audit_minimal(db_session_factory, db_clean):
    await repository.insert_tool_audit(
        conversation_id=None, tool_call_id=None, tool_name="query_order",
        tool_source="builtin", mcp_server=None, arguments={"order_id": "1001"},
        result_summary="{}", status="成功", error_message=None,
        retry_count=0, duration_ms=12,
    )
    async with db_session_factory() as session:
        row = (await session.execute(select(ToolAuditLog))).scalars().one()
    assert row.tool_name == "query_order" and row.status == "成功"
    assert row.conversation_id is None
    assert row.arguments == {"order_id": "1001"}


async def test_insert_tool_audit_all_statuses(db_session_factory, db_clean):
    for status in ("成功", "失败", "超时", "校验拦下", "权限拒绝"):
        await repository.insert_tool_audit(
            conversation_id=1, tool_call_id="tc-1", tool_name="create_ticket",
            tool_source="mcp", mcp_server="logistics", arguments=None,
            result_summary=None, status=status, error_message="原因",
            retry_count=2, duration_ms=None,
        )
    async with db_session_factory() as session:
        rows = (await session.execute(select(ToolAuditLog))).scalars().all()
    assert {row.status for row in rows} == {"成功", "失败", "超时", "校验拦下", "权限拒绝"}

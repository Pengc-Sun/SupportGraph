"""Run ch08 real-model acceptance samples against the local graph and database."""

import asyncio
import sys
from uuid import uuid4

from sqlalchemy import select

from app.api.agent import _views_from_state
from app.db.base import async_session
from app.db.models import Ticket, ToolAuditLog
from app.graph import runtime
from app.graph.nodes import resolve_answer


async def _tickets(cid: int) -> list[Ticket]:
    async with async_session() as session:
        rows = await session.scalars(select(Ticket).where(Ticket.conversation_id == cid))
        return list(rows)


async def _ticket_audits(cid: int) -> list[ToolAuditLog]:
    async with async_session() as session:
        rows = await session.scalars(select(ToolAuditLog).where(
            ToolAuditLog.conversation_id == cid, ToolAuditLog.tool_name == "create_ticket"))
        return list(rows)


async def main() -> int:
    results = []

    def check(label: str, ok: bool, detail: str = "") -> None:
        results.append((label, ok))
        print(f"{'PASS' if ok else 'FAIL'} {label}" + (f": {detail}" if detail else ""))

    await runtime.init_graph()
    try:
        user = f"eval-ch08-{uuid4().hex[:8]}"
        first = await runtime.run_turn(user, "帮我建个工单", None)
        cid = first["conversation_id"]
        answer = resolve_answer(first["state"])
        check("缺问题描述先追问", first["interrupt"] is None and not await _tickets(cid)
              and any(word in answer for word in ("描述", "问题", "具体")), answer[:60])

        second = await runtime.run_turn(user,
            "请现在提交人工售后工单，问题描述：猫砂盆漏电，工单类型：售后。", cid)
        preview = (second["interrupt"] or {}).get("preview", {})
        check("信息齐后出现预览", (second["interrupt"] or {}).get("type") == "confirm_ticket"
              and preview.get("ticket_type") == "售后" and bool(preview.get("description"))
              and not await _tickets(cid),
              str(preview) if preview else f"route={second['state'].get('route')} answer={resolve_answer(second['state'])[:80]}")
        if preview:
            confirmed = await runtime.resume_turn(cid, {"confirmed": True,
                "confirm_token": second["interrupt"]["confirm_token"]})
            tickets = await _tickets(cid)
            audits = await _ticket_audits(cid)
            ticket_no = tickets[-1].ticket_no if tickets else ""
            check("确认后建单并回复工单号", len(tickets) == 1 and ticket_no in resolve_answer(confirmed["state"])
                  and any(a.status == "成功" for a in audits), ticket_no)

        user_cancel = f"eval-ch08-cancel-{uuid4().hex[:8]}"
        cancel = await runtime.run_turn(user_cancel,
            "请现在提交人工售后工单，问题描述：猫砂盆漏电，工单类型：售后。", None)
        cancel_cid = cancel["conversation_id"]
        if not cancel["interrupt"]:
            cancel = await runtime.run_turn(user_cancel,
                "请现在帮我提交人工售后工单，问题是猫砂盆漏电，描述和类型已经说清楚了。", cancel_cid)
        check("取消场景出现预览", (cancel["interrupt"] or {}).get("type") == "confirm_ticket")
        if cancel["interrupt"]:
            await runtime.resume_turn(cancel_cid, {"confirmed": False,
                "confirm_token": cancel["interrupt"]["confirm_token"]})
            audits = await _ticket_audits(cancel_cid)
            check("取消不建单并审计拒绝", not await _tickets(cancel_cid)
                  and any(a.status == "权限拒绝" for a in audits))

        logistics = await runtime.run_turn(f"eval-ch08-logistics-{uuid4().hex[:8]}",
                                           "订单1001的物流到哪了", None)
        calls, tool_results = _views_from_state(logistics["state"])
        names = [call.name for call in calls]
        translated = any(result.name == "query_logistics" and result.ok
                         and any(word in result.content for word in ("已揽件", "运输中", "派送中", "已签收"))
                         and "status_code" not in result.content for result in tool_results)
        check("物流走 MCP 并翻译状态", "query_logistics" in names and translated,
              f"tools={names}")
    finally:
        await runtime.close_graph()

    passed = sum(ok for _, ok in results)
    print(f"ch08 eval: {passed}/{len(results)} PASS")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))

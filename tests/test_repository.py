import pytest

from app.db import repository as repo
from app.db.models import Conversation, Faq, Ticket

pytestmark = pytest.mark.asyncio(loop_scope="session")

async def test_create_and_get_conversation(db_session_factory, db_clean):
    cid = await repo.create_conversation("u1")
    conv = await repo.get_conversation(cid)
    assert conv is not None and conv.user_id == "u1"
    assert await repo.get_conversation(999999) is None

async def test_append_and_list_messages_in_order(db_session_factory, db_clean):
    cid = await repo.create_conversation("u1")
    await repo.append_message(cid, "user", content="订单 1001 到哪了")
    await repo.append_message(cid, "assistant", tool_calls=[{"name": "query_logistics", "args": {"tracking_no": "SF1234567890"}, "id": "c1"}])
    await repo.append_message(cid, "tool", content='{"status":"运输中"}', tool_call_id="c1")
    msgs = await repo.list_messages(cid)
    assert [m.role for m in msgs] == ["user", "assistant", "tool"]
    assert msgs[2].tool_call_id == "c1"

async def test_search_faq_like_hit_and_miss(db_session_factory, db_clean):
    async with db_session_factory() as s:
        s.add(Faq(question="退货政策", answer="7 天无理由退货", category="售后"))
        await s.commit()
    assert len(await repo.search_faq("退货")) == 1          # 命中
    assert await repo.search_faq("鞋子") == []              # 漏召回(字面不含)

async def test_create_ticket_writes_and_flips_conversation_status(db_session_factory, db_clean):
    cid = await repo.create_conversation("u1")
    no = await repo.create_ticket(cid, "要退货", "售后")
    assert no.startswith("T")
    async with db_session_factory() as s:
        t = await s.get(Ticket, no)
        assert t.ticket_type == "售后" and t.status == "待处理"
        conv = await s.get(Conversation, cid)
        assert conv.status == "已转人工"          # 会话状态流转

async def test_summary_segments_and_boundaries(db_session_factory, db_clean):
    cid = await repo.create_conversation("u-summary")
    a = await repo.append_message(cid, "user", content="订单1001")
    b = await repo.append_message(cid, "assistant", content="已发货")
    await repo.append_message(cid, "tool", content="内部结果")
    assert await repo.count_messages_after(cid, a) == 2
    assert [m.content for m in await repo.list_dialog_messages(cid)] == ["订单1001", "已发货"]
    assert await repo.append_summary_segment(cid, a, b, "订单1001已发货") == 1
    assert await repo.append_summary_segment(cid, b + 1, b + 1, "用户追问物流") == 2
    assert await repo.list_summary_segments(cid, limit=1) == ["用户追问物流"]
    await repo.update_layer1_from(cid, b)
    conv = await repo.get_conversation(cid)
    assert conv.summary_upto_msg_id == b + 1
    assert conv.layer1_from_msg_id == b
    assert conv.summary == "订单1001已发货\n用户追问物流"


async def test_conversation_list_orders_by_latest_message(db_session_factory, db_clean):
    first = await repo.create_conversation("owner")
    second = await repo.create_conversation("owner")
    await repo.append_message(second, "user", content="较早")
    await repo.append_message(first, "user", content="最新")
    assert [item["id"] for item in await repo.list_conversations("owner")] == [first, second]
    assert await repo.list_conversations("other") == []

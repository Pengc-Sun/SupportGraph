# scripts/eval_agent.py
"""ch05 路由语义标注样例评估:直连图 runtime(不经 HTTP、不起服务),需 MySQL 起(docker compose up -d)。
用法:make eval-agent

期望值按 ch05 混合图语义(Ruling 15,替代 ch02 旧「期望工具名」口径):
- 知识类(退货政策/邮费)→ route=knowledge 强制检索(forced_rag),不再期望 query_faq 工具调用,
  改断言 citations/answer 形态;
- 商品咨询(iPhone)→ knowledge,证据弱走兜底、零工具;
- 投诉类 → suggested_actions(转人工/建工单),而非 tool_calls;
- 订单/物流 → 仍 business 工具链(query_order → query_logistics,D7:query_logistics 吃 tracking_no);
- 超范围/闲聊 → 零工具零 citations。
key 门控(Ruling 16,仿 scripts/eval_ch05.py):EMBED/RERANK key 缺、Milvus knowledge 集合不存在
→ knowledge 路样例标 pending 不计失败;business/complaint/chitchat 样例只依赖 chat key,真跑。
"""
import asyncio
import logging
import sys

from app.api.agent import _views_from_state  # Ruling 7 的本轮消息切片重建,与 eval_ch05 同一实现
from app.config import settings
from app.graph import runtime
from app.graph.nodes import resolve_answer

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")

USER = "eval-agent"
PASS, FAIL, PENDING = "pass", "fail", "pending"
ICON = {PASS: "✅", FAIL: "❌", PENDING: "⏸"}
PENDING_REASON = "pending:等待 EMBED/RERANK key(Milvus knowledge 集合未建,forced_rag 无法真跑)"

# (样例说明, 用户问法, 期望 route(None=不断言), 期望命中的工具名集合;None 表示期望零工具调用)
SAMPLES = [
    ("知识:退货政策强制检索", "退货政策是什么", "knowledge", None),
    ("知识:邮费强制检索(漏召回关注样例)", "邮费是多少", "knowledge", None),
    ("商品咨询:iPhone 有货吗", "iPhone 还有货吗", "knowledge", None),
    ("业务:物流工具链(D7)", "订单 1001 的物流到哪了", "business", {"query_logistics"}),
    ("业务:订单金额一步收敛", "订单 2002 多少钱", "business", {"query_order"}),
    ("投诉:出两可选项而非工具", "我要投诉,给我登记一下", "complaint", None),
    ("超范围:今天天气(期望零工具)", "今天天气怎么样", None, None),
]


def _knowledge_ready() -> bool:
    return bool(settings.embed_api_key) and bool(settings.rerank_api_key)


async def _check(msg: str, expect_route: str | None, expect_tools: set | None | None):
    """跑一轮图(每轮新会话),返回 (status, detail)。"""
    out = await runtime.run_turn(USER, msg, None)
    state = out["state"]
    calls, _ = _views_from_state(state)
    names = [tc.name for tc in calls]
    route = state.get("route")
    answer = resolve_answer(state)
    citations = state.get("citations", [])
    actions = state.get("suggested_actions", [])
    trace = state.get("trace", {})

    ok = True
    if expect_route is not None:
        ok = ok and route == expect_route
    if expect_tools is None:
        ok = ok and not names                       # 期望零工具调用
    elif expect_tools:
        ok = ok and bool(set(names) & expect_tools)

    if route == "knowledge":
        # 不再期望 query_faq 工具调用:知识路由 forced_rag 节点强制检索,断言证据/答复形态
        ok = ok and trace.get("forced_rag") is True and "query_faq" not in names
        if state.get("evidence_strong"):
            ok = ok and bool(citations)             # 强证据:编号 citations 下发
        else:
            ok = ok and not citations and not names  # 弱证据:兜底答复、零工具零引用

    if route == "complaint":
        # 投诉路:出转人工/建工单可选项,而非 tool_calls
        ok = ok and {"transfer_human", "create_ticket"} <= {a["type"] for a in actions}

    detail = (f"route={route} tools={names or '(未调用)'} citations={len(citations)} "
              f"actions={sorted(a['type'] for a in actions) or '-'} answer={answer[:40]!r}")
    return (PASS if ok else FAIL), detail


async def main() -> int:
    results = []
    await runtime.init_graph()
    try:
        for label, msg, expect_route, expect_tools in SAMPLES:
            if expect_route == "knowledge" and not _knowledge_ready():
                results.append((label, PENDING, PENDING_REASON))
                print(f"{ICON[PENDING]} {label} {msg!r} -> {PENDING_REASON}")
                continue
            try:
                status, detail = await _check(msg, expect_route, expect_tools)
            except Exception as e:  # 单样例异常记 fail,不拖垮整轮
                status, detail = FAIL, f"{type(e).__name__}: {e}"
            results.append((label, status, detail))
            print(f"{ICON[status]} {label} {msg!r} -> {detail}")
    finally:
        await runtime.close_graph()

    n_pass = sum(1 for _, s, _ in results if s == PASS)
    n_fail = sum(1 for _, s, _ in results if s == FAIL)
    n_pending = sum(1 for _, s, _ in results if s == PENDING)
    print(f"\n汇总:pass={n_pass} fail={n_fail} pending={n_pending}(共 {len(results)} 条)")
    if n_pending:
        print("knowledge 路样例待 EMBED/RERANK key 补齐后重跑(并入 ch04 #57 批次)")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))

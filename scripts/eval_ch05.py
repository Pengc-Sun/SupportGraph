"""ch05 五验收端到端评估。直连图 runtime(不经 HTTP),需 MySQL 起(docker compose up -d)。
用法:make eval-ch05(PYTHONPATH=. uv run python -m scripts.eval_ch05)
key 门控(Ruling 16):EMBED/RERANK key 缺 → 验收1(knowledge 路 forced_rag)标 pending,
不计失败;business/complaint/chitchat 只依赖 chat key,必须真跑并通过。"""
import asyncio
import logging
import sys

from app.api.agent import _views_from_state  # Ruling 7 的本轮消息切片重建,复用同一实现
from app.config import settings
from app.graph import runtime
from app.graph.nodes import SCRIPT_REPLY_CHITCHAT, COMPLAINT_REPLY

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s %(message)s")

USER = "eval-ch05"
PENDING_REASON = "pending:等待 EMBED/RERANK key(Milvus knowledge 集合未建,forced_rag 无法真跑)"

PASS, FAIL, PENDING = "pass", "fail", "pending"
ICON = {PASS: "✅", FAIL: "❌", PENDING: "⏸"}


def _knowledge_ready() -> bool:
    return bool(settings.embed_api_key) and bool(settings.rerank_api_key)


async def _turn(msg: str) -> dict:
    """跑一轮图,返回终态(每轮新会话,避免跨轮历史干扰验收)。"""
    out = await runtime.run_turn(USER, msg, None)
    return out["state"]


# ---------- 五验收场景 ----------

async def case1_forced_rag():
    """验收1:知识类走强制检索节点(trace 见 forced_rag=True,route=knowledge)。"""
    if not _knowledge_ready():
        return PENDING, PENDING_REASON
    state = await _turn("退货政策是什么")
    trace = state.get("trace", {})
    ok = state.get("route") == "knowledge" and trace.get("forced_rag") is True
    return (PASS if ok else FAIL), f"route={state.get('route')} trace={trace}"


async def case2_business_tool():
    """验收2:业务数据类,Agent 自调 query_logistics(D7 后先 query_order 取 tracking_no)。"""
    state = await _turn("订单1001的物流到哪了")
    calls, _ = _views_from_state(state)
    names = [tc.name for tc in calls]
    ok = "query_logistics" in names
    return (PASS if ok else FAIL), f"route={state.get('route')} tools={names}"


async def case3_complaint_actions():
    """验收3:投诉出两可选项(转人工/建工单),固定安抚话术,后端不自动建单。"""
    state = await _turn("我要投诉,你们太差了")
    calls, _ = _views_from_state(state)
    types = {a["type"] for a in state.get("suggested_actions", [])}
    ok = ({"transfer_human", "create_ticket"} <= types
          and state.get("route") == "escalate"
          and state.get("answer") == COMPLAINT_REPLY
          and not calls)  # 不自动建单:投诉路零工具执行
    return (PASS if ok else FAIL), f"route={state.get('route')} actions={sorted(types)} tools={[tc.name for tc in calls]}"


async def case4_chitchat_fixed():
    """验收4:闲聊固定话术,零工具零模型答复。"""
    state = await _turn("你好呀")
    calls, _ = _views_from_state(state)
    ok = (not calls and state.get("route") == "fallback_script"
          and state.get("answer") == SCRIPT_REPLY_CHITCHAT)
    return (PASS if ok else FAIL), f"route={state.get('route')} answer={state.get('answer', '')[:20]!r} tools={[tc.name for tc in calls]}"


async def case5_react_multistep():
    """验收5:复杂问 ReAct 多步(先查订单再查物流,≥2 次工具调用)。"""
    state = await _turn("我手机尾号1001那个订单发货没?到哪了?")
    calls, _ = _views_from_state(state)
    names = [tc.name for tc in calls]
    ok = len(calls) >= 2
    return (PASS if ok else FAIL), f"steps={state.get('steps')} tools={names}"


CASES = [
    ("验收1 知识路强制检索(forced_rag)", case1_forced_rag),
    ("验收2 业务路 Agent 自调 query_logistics", case2_business_tool),
    ("验收3 投诉路出转人工/建工单两可选项", case3_complaint_actions),
    ("验收4 闲聊路固定话术零工具", case4_chitchat_fixed),
    ("验收5 复杂问 ReAct 多步(≥2 工具调用)", case5_react_multistep),
]


async def main() -> int:
    await runtime.init_graph()
    results = []
    try:
        for name, fn in CASES:
            try:
                status, detail = await fn()
            except Exception as e:  # 单场景异常记 fail,不拖垮整轮
                status, detail = FAIL, f"{type(e).__name__}: {e}"
            results.append((name, status, detail))
            print(f"{ICON[status]} {name} -> {detail}")
    finally:
        await runtime.close_graph()

    n_pass = sum(1 for _, s, _ in results if s == PASS)
    n_fail = sum(1 for _, s, _ in results if s == FAIL)
    n_pending = sum(1 for _, s, _ in results if s == PENDING)
    print(f"\n汇总:pass={n_pass} fail={n_fail} pending={n_pending}(共 {len(results)} 条)")
    if n_pending:
        print(f"pending 场景待 EMBED/RERANK key 补齐后重跑(并入 ch04 #57 批次)")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))

import logging
import json
import secrets
from app.core.prompts import REFUND_JUDGE_HINT

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from app.config import settings
from app.core import coref, memory
from app.core import intent as intent_mod
from app.core import query_understanding, retrieval, selfcheck
from app.core.llm import get_chat_model
from app.core.confidence import compute_evidence_confidence, snapshot_from_hits
from app.core.observability import tag_intent
from app.core.prompts import (
    AGENT_SYSTEM, CHITCHAT_REPLY_TEXT, COMPLAINT_REPLY_TEXT, FALLBACK_REPLY_TEXT,
)
from app.db import repository
from app.graph.routing import INTENT_TO_ROUTE
from app.tools import engine, registry

logger = logging.getLogger(__name__)

COMPLAINT_REPLY = COMPLAINT_REPLY_TEXT
FALLBACK_REPLY = FALLBACK_REPLY_TEXT


def _user_text(state) -> str:
    for m in reversed(state.get("messages", [])):
        if isinstance(m, HumanMessage):
            return m.content or ""
    return ""


async def complaint_reply(state) -> dict:
    """投诉:安抚话术 + 转人工/建工单两个可选项(后端不执行,交前端自选)。"""
    actions = [
        {"type": "transfer_human"},
        {"type": "create_ticket",
         "draft": {"description": _user_text(state), "ticket_type": "投诉"}},
    ]
    return {"answer": COMPLAINT_REPLY, "suggested_actions": actions,
            "trace": {"route": "escalate"}}


async def fallback_reply(state) -> dict:
    """Return a safe answer and retain the evidence for review."""
    source = state.get("fallback_source") or "retrieval_low_conf"
    trace = state.get("trace") or {}
    reason = (f"evidence_confidence={state.get('evidence_confidence', 0.0):.3f} "
              f"signals={json.dumps(trace.get('confidence_signals') or {}, ensure_ascii=False)}")
    if source == "self_check":
        reason += f" self_check={trace.get('self_check', '')}"
    await repository.insert_low_confidence(
        state.get("conversation_id"), _user_text(state), source, reason,
        retrieved_chunks=state.get("retrieved_snapshot") or None,
    )
    return {"answer": FALLBACK_REPLY,
            "suggested_actions": [{"type": "transfer_human"}],
            "trace": {"route": "fallback"}}


async def resolve_reference(state) -> dict:
    """指代消解 + Query 改写(合一):吃最近几轮历史把半截话补成完整问句;已完整则透传。
    写 resolved_query,供 classify_intent 与 refund_flow 检索共用(意图识别不再改写)。"""
    query = _user_text(state)
    resolved = await coref.resolve(query, _history_text(state))
    mode = "rewrite" if resolved != query else "passthrough"
    return {"resolved_query": resolved, "trace": {"coref": mode}}


async def classify_intent(state) -> dict:
    """意图四件套:九类 + confidence + 「其他」兜底。吃 resolved_query(空则回落原话)+ 最近历史
    判当前意图(应对物流→退款→物流漂移)。把归属出口 route 落进 State(供 _agent_messages 判注入、
    log 留痕;route_by_intent 条件边按同一 INTENT_TO_ROUTE 分流,单一来源不漂移)。"""
    query = state.get("resolved_query") or _user_text(state)
    r = await intent_mod.classify(query, _history_text(state))
    intent, conf = r["intent"], r["confidence"]
    route = INTENT_TO_ROUTE.get(intent, "business")
    if (intent in ("商品咨询", "其他", "闲聊")
            and any(word in query for word in ("优惠", "促销", "折扣", "活动"))
            and not any(word in query for word in ("规则", "政策", "使用", "有效期"))):
        route = "business"  # Current promotions are live business data, not a policy FAQ.
    tag_intent(intent, conf)
    return {"intent": intent, "intent_confidence": conf, "route": route,
            "trace": {"intent": intent, "intent_confidence": conf, "route": route}}


async def retrieve_knowledge(state) -> dict:
    """Retrieve evidence, score it, then check semantic sufficiency."""
    query_raw = _user_text(state)
    u = await query_understanding.understand(query_raw)
    query = u["standard"]
    bm25_text = query + (" " + " ".join(u["expanded"]) if u["expanded"] else "")
    try:
        hits = await retrieval.search_knowledge(
            query, strategy="hybrid_rerank", bm25_text=bm25_text)
    except Exception:
        logger.warning("知识检索暂不可用，执行证据不足兜底", exc_info=True)
        hits = []
        unavailable = True
    else:
        unavailable = False
    conf = compute_evidence_confidence(hits)
    base = {"evidence_confidence": conf.score,
            "retrieved_snapshot": snapshot_from_hits(hits)}
    trace = {"forced_rag": True, "evidence_confidence": conf.score,
             "confidence_signals": conf.signals}
    if unavailable:
        trace["unavailable"] = True
    if conf.score < settings.evidence_confidence_threshold:
        return {**base, "evidence_strong": False,
                "fallback_source": "retrieval_low_conf", "trace": trace}

    ev_texts = [f"{h['question']} {h['answer']}" for h in hits]
    chk = await selfcheck.check_sufficient(query, ev_texts)
    if not chk["useful"]:
        return {**base, "evidence_strong": False,
                "fallback_source": "self_check",
                "trace": {**trace, "self_check": chk["reason"]}}

    arranged = retrieval.arrange_head_tail(hits)
    citations = [
        {"n": i + 1, "id": h["id"], "section_path": h["section_path"],
         "question": h["question"], "answer": h["answer"], "content_type": h["content_type"]}
        for i, h in enumerate(arranged)
    ]
    evidence = "\n".join(f"[{c['n']}] {c['question']}: {c['answer']}" for c in citations)
    return {**base, "evidence_strong": True, "evidence": evidence,
            "citations": citations, "trace": trace}


async def confidence_check(state) -> dict:
    """置信度兜底(生成前证据闸)的实体节点:留痕门控决策供可观测;
    强/弱的实际分流在其后的条件边 confidence_gate(读 evidence_strong)。"""
    decision = "strong" if state.get("evidence_strong") else "weak"
    return {"trace": {"confidence": decision}}


_KNOWLEDGE_EVIDENCE_HINT = (
    "\n\n## 已检索到的知识证据(请据此作答,每个关键结论后标注来源编号如[1];"
    "证据已给,不要再调用 query_faq;仍可按需调用订单/物流等工具)\n"
)


def _agent_messages(state) -> list:
    """Stable system prefix, layered history, then mutable turn context."""
    window = memory.build_window(state.get("messages", []),
                                 state.get("summary_upto_msg_id"),
                                 state.get("layer1_from_msg_id"))
    turn_ctx = _turn_context(state)
    result = [SystemMessage(AGENT_SYSTEM), *_with_turn_context(window, turn_ctx)]
    _log_model_context(state, result)
    return result


def _turn_context(state) -> str:
    parts = []
    summary = memory.summary_system(state.get("summary"))
    if summary:
        parts.append(summary.content)
    if state.get("evidence"):
        parts.append(_KNOWLEDGE_EVIDENCE_HINT + state["evidence"])
    if state.get("route") == "refund_flow":
        parts.append(REFUND_JUDGE_HINT + json.dumps(state.get("order_data", {}), ensure_ascii=False))
    return "\n\n".join(parts)


def _with_turn_context(window, turn_ctx: str) -> list:
    if not turn_ctx:
        return list(window)
    result = list(window)
    for i in range(len(result) - 1, -1, -1):
        if isinstance(result[i], HumanMessage):
            result.insert(i + 1, HumanMessage(content=turn_ctx))
            return result
    result.append(HumanMessage(content=turn_ctx))
    return result


def _log_model_context(state, msgs) -> None:
    rows = [(m.type, str(m.content)[:40]) for m in msgs[1:]]
    logger.info("model_ctx conv=%s summary=%s window=%s count=%s tokens=%s",
                state.get("conversation_id"), state.get("summary", ""), rows,
                len(msgs), memory.count_tokens(msgs))


async def main_agent(state, config=None) -> dict:
    """ReAct 推理步:调模型(带工具),累加 steps 与 token 消耗。"""
    tools = [spec.tool for spec in await registry.get_all_specs()]
    if state.get("route") != "refund_flow":
        tools = [t for t in tools if t.name != "submit_refund"]
    if state.get("ticket_attempted"):
        tools = [t for t in tools if t.name != "create_ticket"]
    model = get_chat_model(streaming=True).bind_tools(tools)
    ai: AIMessage = await model.ainvoke(_agent_messages(state), config)
    used = (ai.usage_metadata or {}).get("total_tokens", 0) if ai.usage_metadata else 0
    return {"messages": [ai],
            "steps": state.get("steps", 0) + 1,
            "tokens_used": state.get("tokens_used", 0) + used}


async def agent_tools(state) -> dict:
    """Execute tool calls; a ticket write requires a LangGraph confirmation interrupt."""
    last = state["messages"][-1]
    cid = state.get("conversation_id", 0)
    specs = {spec.name: spec for spec in await registry.get_all_specs()}

    ticket_calls = [tc for tc in last.tool_calls if tc["name"] == "create_ticket"]
    decision = None
    ticket_spec = specs.get("create_ticket")
    if ticket_calls and ticket_spec is not None and not state.get("ticket_attempted"):
        first_args = dict(ticket_calls[0].get("args") or {})
        if engine.validate_args(ticket_spec, first_args) is None:
            decision = interrupt({"type": "confirm_ticket",
                                  "confirm_token": secrets.token_urlsafe(24), "preview": {
                "ticket_type": first_args["ticket_type"],
                "description": first_args["description"],
            }})

    tool_msgs = []
    actions = list(state.get("suggested_actions", []))
    for tc in last.tool_calls:
        if tc["name"] == "submit_refund":
            if (state.get("route") != "refund_flow" or not state.get("evidence_strong")
                    or tc["args"].get("order_id") != state.get("order_id")):
                tool_msgs.append(ToolMessage(content="无法为该订单提供退款入口，请联系人工客服。",
                    tool_call_id=tc["id"], name="submit_refund", status="error"))
                continue
            actions.append({"type": "refund_form",
                            "draft": {"order_id": tc["args"].get("order_id", ""),
                                      "reason": tc["args"].get("reason")}})
            tool_msgs.append(ToolMessage(
                content="已把『提交退款工单』选项交给用户确认。请用一句话说明这一单可以退款并停止,不要再调用任何工具。",
                tool_call_id=tc["id"], name="submit_refund"))
        elif tc["name"] == "create_ticket" and state.get("ticket_attempted"):
            run = await engine.execute_tool_call(
                tc, cid, specs, confirmed=False,
                deny_note="本轮已经处理过建工单请求,请先告知用户结果;不要自动再次发起。")
            tool_msgs.append(run.tool_message)
        elif tc["name"] == "create_ticket" and decision is not None:
            if tc is ticket_calls[0]:
                confirmed = isinstance(decision, dict) and decision.get("confirmed") is True
                run = await engine.execute_tool_call(
                    tc, cid, specs, confirmed=confirmed,
                    deny_note=None if confirmed else "用户取消了本次工单预览,请勿再次发起,除非用户重新明确要求。")
                tool_msgs.append(run.tool_message)
            else:
                tool_msgs.append(ToolMessage(
                    content="一次只处理一个建工单请求,本次调用已忽略。",
                    tool_call_id=tc["id"], name="create_ticket", status="error"))
        else:
            run = await engine.execute_tool_call(tc, cid, specs)
            tool_msgs.append(run.tool_message)
    out = {"messages": tool_msgs}
    if decision is not None:
        out["ticket_attempted"] = True
    if actions:
        out["suggested_actions"] = actions
    return out


def resolve_answer(state) -> str:
    """最终答复:确定性节点写在 state['answer'];Agent 答复取最后一条 AIMessage 文本。"""
    if state.get("answer"):
        return state["answer"]
    for m in reversed(state.get("messages", [])):
        if isinstance(m, AIMessage):
            content = m.content
            if isinstance(content, str):
                return content
            return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return ""


async def log_node(state) -> dict:
    """日志记录:留痕 intent/route/trace(可观测地基),并落 MySQL 一条 assistant 消息(审计)。"""
    logger.info(
        "ch05 turn conv=%s intent=%s route=%s trace=%s",
        state.get("conversation_id"), state.get("intent"), state.get("route"),
        state.get("trace", {}),
    )
    answer = resolve_answer(state)
    if state.get("conversation_id"):
        await repository.append_message(state["conversation_id"], "assistant",
                                        content=answer or None)
    return {}

def _history_text(state, max_turns: int = 6) -> str:
    """把最近若干轮 human/ai 消息(不含本轮最后一条 human)压成紧凑文本,供 coref/意图读上下文。"""
    msgs = state.get("messages", [])
    prior = msgs[:-1] if msgs and isinstance(msgs[-1], HumanMessage) else msgs
    prior = memory.build_window(prior, state.get("summary_upto_msg_id"),
                                state.get("layer1_from_msg_id"))
    lines = []
    if state.get("summary"):
        lines.append(memory.summary_line(state["summary"]))
    for m in [m for m in prior if isinstance(m, (HumanMessage, AIMessage))][-max_turns:]:
        role = "用户" if isinstance(m, HumanMessage) else "客服"
        text = m.content[:600] if isinstance(m.content, str) else ""
        if text:
            lines.append(f"{role}:{text}")
    result = "\n".join(lines)
    logger.info("history_ctx conv=%s text=%s", state.get("conversation_id"), result)
    return result


import re
from langgraph.types import interrupt
from app.tools import business

_ORDER_RE = re.compile(r"(?:订单(?:号)?|单号)\s*[:：#]?\s*([0-9]{4,})(?![0-9])")

def _extract_order_id(text: str) -> str | None:
    match = _ORDER_RE.search(text or "")
    return match.group(1) if match else None

async def fetch_order(state) -> dict:
    oid = state.get("order_id") or _extract_order_id(state.get("resolved_query") or _user_text(state))
    if not oid:
        orders = business.list_user_orders(state.get("user_id", ""))
        offered = {o["order_id"] for o in orders}
        oid = interrupt({"type": "select_order", "orders": orders})
        while not isinstance(oid, str) or oid not in offered:
            oid = interrupt({"type": "select_order", "orders": orders})
    data = business.order_snapshot(oid)
    return {"order_id": oid, "order_data": data,
            "trace": {"fetch_order": {"order_id": oid}}}

async def retrieve_policy(state) -> dict:
    """退款子流程强制检索政策:Query 扩写 3 条 → 多 query 各检索一次 → 按 chunk id 去重合并
    (保留每 id 最高分)→ 按分降序拼编号证据。产出注入 main_agent 作「能不能退」的判据(README L194:
    不让模型凭记忆答)。库里知识一份,扩写只在检索侧现查现用。"""
    base = state.get("resolved_query") or _user_text(state)
    od = state.get("order_data") or {}
    seed = f"{base} {od.get('product', '')} {od.get('status', '')}".strip()
    queries = await query_understanding.expand_queries(seed)

    merged: dict = {}                       # chunk id -> 最高分 hit
    for q in queries:
        try:
            hits = await retrieval.search_knowledge(q, strategy="hybrid_rerank")
        except Exception:
            logger.warning("政策检索暂不可用", exc_info=True)
            return {"evidence": "", "citations": [], "evidence_strong": False,
                    "trace": {"retrieve_policy": {"queries": queries, "hits": 0, "unavailable": True}}}
        for h in hits:
            cur = merged.get(h["id"])
            if cur is None or h["rerank_score"] > cur["rerank_score"]:
                merged[h["id"]] = h
    ranked = sorted(merged.values(), key=lambda h: h["rerank_score"], reverse=True)
    top = ranked[0]["rerank_score"] if ranked else 0.0
    strong = bool(ranked) and top >= settings.rerank_min_score
    if strong:
        checked = await selfcheck.check_sufficient(base, [f"{h['question']} {h['answer']}" for h in ranked])
        strong = checked["useful"]
    if not strong:
        return {"evidence": "", "citations": [], "evidence_strong": False,
                "trace": {"evidence_top": top, "retrieve_policy": {"queries": queries, "hits": len(ranked)}}}
    arranged = retrieval.arrange_head_tail(ranked)
    citations = [
        {"n": i + 1, "id": h["id"], "section_path": h["section_path"],
         "question": h["question"], "answer": h["answer"], "content_type": h["content_type"]}
        for i, h in enumerate(arranged)
    ]
    evidence = "\n".join(f"[{c['n']}] {c['question']}: {c['answer']}" for c in citations)
    return {"evidence_strong": True, "evidence": evidence, "citations": citations,
            "trace": {"retrieve_policy": {"queries": queries, "hits": len(ranked)}}}

from app.core.prompts import SCRIPT_REPLY_CHITCHAT, SCRIPT_REPLY_OTHER
async def script_reply(state) -> dict:
    """闲聊/其他 兜底话术(零模型):按 intent 分文案——闲聊把话题引回产品,其他请用户说具体些。
    分流后立即命中、不进 Agent。(与 ch05 知识路证据弱的 fallback_reply 是两码事,勿混。)"""
    text = SCRIPT_REPLY_OTHER if state.get("intent") == "其他" else SCRIPT_REPLY_CHITCHAT
    return {"answer": text, "trace": {"route": "fallback_script"}}

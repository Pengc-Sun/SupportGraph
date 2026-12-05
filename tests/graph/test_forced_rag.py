import pytest
from langchain_core.messages import HumanMessage

from app.graph import nodes


@pytest.mark.asyncio
async def test_forced_rag_strong_builds_evidence(monkeypatch):
    hits = [{"id": 1, "question": "退货政策", "answer": "7天无理由", "rerank_score": 0.9,
             "section_path": "政策/退货", "content_type": "policy"}]
    monkeypatch.setattr(nodes.query_understanding, "understand",
                        _aval({"standard": "退货政策", "expanded": []}))
    monkeypatch.setattr(nodes.retrieval, "search_knowledge", _aval(hits))
    monkeypatch.setattr(nodes.retrieval, "arrange_head_tail", lambda h: h)
    monkeypatch.setattr(nodes.selfcheck, "check_sufficient", _aval({"useful": True, "reason": ""}))

    out = await nodes.retrieve_knowledge({"messages": [HumanMessage("退货政策是什么")]})
    assert out["evidence_strong"] is True
    assert "[1]" in out["evidence"]
    assert out["citations"][0]["n"] == 1
    assert out["trace"]["forced_rag"] is True


@pytest.mark.asyncio
async def test_forced_rag_weak_when_below_threshold(monkeypatch):
    monkeypatch.setattr(nodes.query_understanding, "understand",
                        _aval({"standard": "注销账号", "expanded": []}))
    monkeypatch.setattr(nodes.retrieval, "search_knowledge", _aval([]))
    out = await nodes.retrieve_knowledge({"messages": [HumanMessage("怎么注销账号")]})
    assert out["evidence_strong"] is False
    assert out["trace"]["forced_rag"] is True


@pytest.mark.asyncio
async def test_confidence_check_traces_decision():
    assert (await nodes.confidence_check({"evidence_strong": True}))["trace"]["confidence"] == "strong"
    assert (await nodes.confidence_check({"evidence_strong": False}))["trace"]["confidence"] == "weak"


@pytest.mark.asyncio
async def test_coref_passthrough(monkeypatch):
    monkeypatch.setattr(nodes.coref, "resolve", _aval("它怎么退货"))
    out = await nodes.resolve_reference({"messages": [HumanMessage("它怎么退货")]})
    assert out["trace"]["coref"] == "passthrough"


@pytest.mark.asyncio
async def test_classify_intent_writes_route(monkeypatch):
    """Ruling 5: classify_intent 必须把 route 写进 State,供 Task 8 证据注入读取。"""
    monkeypatch.setattr(nodes.intent_mod, "classify", _aval({"intent": "退款退货", "confidence": 0.8}))
    out = await nodes.classify_intent({"messages": [HumanMessage("我要退货")]})
    assert out["intent"] == "退款退货"
    assert out["route"] == "refund_flow"
    assert out["trace"]["intent"] == "退款退货"


@pytest.mark.asyncio
async def test_classify_intent_unknown_label_defaults_business(monkeypatch):
    monkeypatch.setattr(nodes.intent_mod, "classify", _aval({"intent": "未知", "confidence": 0.0}))
    out = await nodes.classify_intent({"messages": [HumanMessage("随便说点什么")]})
    assert out["route"] == "business"


def _aval(value):
    async def _f(*a, **k):
        return value
    return _f

@pytest.mark.asyncio
async def test_knowledge_retrieval_unavailable_falls_back(monkeypatch):
    monkeypatch.setattr(nodes.query_understanding, "understand", _aval({"standard": "退货政策", "expanded": []}))
    async def unavailable(*a, **kw): raise ConnectionError("Milvus unavailable")
    monkeypatch.setattr(nodes.retrieval, "search_knowledge", unavailable)
    out = await nodes.retrieve_knowledge({"messages": [HumanMessage("退货政策是什么")]})
    assert out["evidence_strong"] is False
    assert out["trace"]["forced_rag"] is True

"""The knowledge gate records its reason and evidence for later review."""

import pytest
from langchain_core.messages import HumanMessage

from app.graph import nodes, runtime


def _hits(*scores):
    return [{"id": i, "question": f"q{i}", "answer": f"a{i}",
             "rerank_score": score, "section_path": "s", "content_type": "faq"}
            for i, score in enumerate(scores)]


@pytest.fixture
def retrieval_stub(monkeypatch):
    async def understand(question):
        return {"standard": question, "expanded": []}

    monkeypatch.setattr(nodes.query_understanding, "understand", understand)

    def set_hits(hits):
        async def search(query, strategy):
            assert strategy == "hybrid_rerank"
            return hits

        monkeypatch.setattr(nodes.retrieval, "search_knowledge", search)

    return set_hits


@pytest.fixture
def selfcheck_stub(monkeypatch):
    def set_result(useful, reason=""):
        async def check(*args):
            return {"useful": useful, "reason": reason}

        monkeypatch.setattr(nodes.selfcheck, "check_sufficient", check)

    return set_result


@pytest.mark.asyncio
async def test_low_confidence_blocks_and_keeps_snapshot(retrieval_stub, selfcheck_stub, monkeypatch):
    monkeypatch.setattr("app.config.settings.evidence_confidence_threshold", 0.5)
    retrieval_stub(_hits(0.15, 0.14))
    selfcheck_stub(True)
    result = await nodes.retrieve_knowledge({"messages": [], "conversation_id": 1})
    assert result["evidence_strong"] is False
    assert result["fallback_source"] == "retrieval_low_conf"
    assert result["evidence_confidence"] < 0.5
    assert len(result["retrieved_snapshot"]) == 2
    assert "confidence_signals" in result["trace"]


@pytest.mark.asyncio
async def test_selfcheck_failure_has_distinct_source(retrieval_stub, selfcheck_stub, monkeypatch):
    monkeypatch.setattr("app.config.settings.evidence_confidence_threshold", 0.3)
    retrieval_stub(_hits(0.9, 0.3, 0.3))
    selfcheck_stub(False, "缺关键信息")
    result = await nodes.retrieve_knowledge({"messages": [], "conversation_id": 1})
    assert result["evidence_strong"] is False
    assert result["fallback_source"] == "self_check"
    assert len(result["retrieved_snapshot"]) == 3


@pytest.mark.asyncio
async def test_strong_evidence_retains_snapshot(retrieval_stub, selfcheck_stub, monkeypatch):
    monkeypatch.setattr("app.config.settings.evidence_confidence_threshold", 0.3)
    retrieval_stub(_hits(0.9, 0.4, 0.3))
    selfcheck_stub(True)
    result = await nodes.retrieve_knowledge({"messages": [], "conversation_id": 1})
    assert result["evidence_strong"] is True
    assert len(result["retrieved_snapshot"]) == 3
    assert result["citations"]


@pytest.mark.asyncio
async def test_selfcheck_and_answer_evidence_include_product_source(retrieval_stub, monkeypatch):
    monkeypatch.setattr("app.config.settings.evidence_confidence_threshold", 0.14)
    hits = _hits(0.8, 0.4)
    hits[0]["section_path"] = "商品规格手册 / 加热垫系列 / MH-HP12"
    retrieval_stub(hits)
    seen = {}
    async def check(query, evidence_texts):
        seen["texts"] = evidence_texts
        return {"useful": True, "reason": ""}
    monkeypatch.setattr(nodes.selfcheck, "check_sufficient", check)
    result = await nodes.retrieve_knowledge({"messages": [HumanMessage("猫窝能机洗吗")],
                                             "conversation_id": 1})
    assert "加热垫系列 / MH-HP12" in seen["texts"][0]
    assert "加热垫系列 / MH-HP12" in result["evidence"]


@pytest.mark.asyncio
async def test_fallback_persists_source_snapshot_and_action(monkeypatch):
    recorded = {}

    async def insert(cid, question, source, reason, retrieved_chunks=None):
        recorded.update(cid=cid, source=source, reason=reason, chunks=retrieved_chunks)
        return 1

    monkeypatch.setattr(nodes.repository, "insert_low_confidence", insert)
    snapshot = [{"question": "x", "answer": "y", "rerank_score": 0.4, "section_path": "s"}]
    result = await nodes.fallback_reply({"messages": [HumanMessage("猫窝能水洗吗")],
        "conversation_id": 7, "fallback_source": "self_check", "evidence_confidence": 0.41,
        "retrieved_snapshot": snapshot, "trace": {"self_check": "缺关键信息"}})
    assert recorded["source"] == "self_check"
    assert recorded["chunks"] == snapshot
    assert "0.410" in recorded["reason"]
    assert result["suggested_actions"] == [{"type": "transfer_human"}]


@pytest.mark.asyncio
async def test_fallback_without_retrieval_stores_null(monkeypatch):
    recorded = {}

    async def insert(cid, question, source, reason, retrieved_chunks=None):
        recorded.update(source=source, chunks=retrieved_chunks)
        return 1

    monkeypatch.setattr(nodes.repository, "insert_low_confidence", insert)
    await nodes.fallback_reply({"messages": [HumanMessage("嗯")], "conversation_id": 1, "trace": {}})
    assert recorded == {"source": "retrieval_low_conf", "chunks": None}


def test_next_turn_clears_confidence_fields():
    state = runtime._graph_input("user", "hello", 1)
    assert state["evidence_confidence"] == 0.0
    assert state["fallback_source"] == ""
    assert state["retrieved_snapshot"] == []

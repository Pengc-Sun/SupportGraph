"""Evidence confidence combines rerank strength, coverage, margin, and key clauses."""

import pytest

from app.core.confidence import compute_evidence_confidence, snapshot_from_hits


def _hit(score, q="退货运费谁出", a="满99包邮,退货运费买家承担"):
    return {"question": q, "answer": a, "rerank_score": score,
            "section_path": "售后 / 退货", "id": 1, "content_type": "faq"}


def test_empty_hits_zero_confidence():
    result = compute_evidence_confidence([])
    assert result.score == 0.0
    assert result.signals == {"top1_score": 0.0, "valid_count": 0,
                              "margin": 0.0, "key_clause_hit": False}


def test_strong_evidence_scores_high():
    result = compute_evidence_confidence([_hit(0.95), _hit(0.40), _hit(0.35)])
    assert result.score > 0.7
    assert result.signals["top1_score"] == 0.95
    assert result.signals["margin"] == pytest.approx(0.55)
    assert result.signals["key_clause_hit"] is True


def test_weak_flat_evidence_scores_low():
    hits = [_hit(0.22, q="猫粮口味", a="三文鱼味与鸡肉味"),
            _hit(0.21, q="猫粮口味", a="三文鱼味与鸡肉味")]
    result = compute_evidence_confidence(hits)
    assert result.score < 0.4
    assert result.signals["valid_count"] == 0
    assert result.signals["key_clause_hit"] is False


def test_single_hit_margin_falls_back_to_top1():
    assert compute_evidence_confidence([_hit(0.8)]).signals["margin"] == pytest.approx(0.8)


def test_score_increases_with_top1():
    low = compute_evidence_confidence([_hit(0.3), _hit(0.2)])
    high = compute_evidence_confidence([_hit(0.9), _hit(0.2)])
    assert high.score > low.score


def test_score_bounded_zero_one():
    assert 0 <= compute_evidence_confidence([_hit(1), _hit(0)]).score <= 1


def test_snapshot_from_hits_top3_shape():
    snap = snapshot_from_hits([_hit(0.9), _hit(0.8), _hit(0.7), _hit(0.6)])
    assert len(snap) == 3
    assert snap[0] == {"question": "退货运费谁出", "answer": "满99包邮,退货运费买家承担",
                       "rerank_score": 0.9, "section_path": "售后 / 退货"}


def test_snapshot_empty_hits():
    assert snapshot_from_hits([]) == []

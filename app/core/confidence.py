"""Deterministic confidence score for reranked knowledge evidence."""

from dataclasses import dataclass

from app.kb.documents import _KEY_TERMS

VALID_SCORE_FLOOR = 0.3
VALID_COUNT_CAP = 3
W_TOP1, W_VALID, W_MARGIN, W_KEY = 0.5, 0.2, 0.2, 0.1


@dataclass
class EvidenceConfidence:
    score: float
    signals: dict


def _clip01(value: float) -> float:
    return max(0.0, min(1.0, value))


def compute_evidence_confidence(hits: list[dict]) -> EvidenceConfidence:
    if not hits:
        return EvidenceConfidence(0.0, {"top1_score": 0.0, "valid_count": 0,
                                        "margin": 0.0, "key_clause_hit": False})
    scores = [float(hit.get("rerank_score") or 0.0) for hit in hits]
    top1 = scores[0]
    margin = top1 - scores[1] if len(scores) > 1 else top1
    valid_count = sum(score >= VALID_SCORE_FLOOR for score in scores)
    key_hit = any(
        term in f"{hit.get('question', '')}{hit.get('answer', '')}"
        for hit in hits[:3] for term in _KEY_TERMS
    )
    score = (W_TOP1 * _clip01(top1)
             + W_VALID * min(valid_count, VALID_COUNT_CAP) / VALID_COUNT_CAP
             + W_MARGIN * _clip01(margin)
             + W_KEY * float(key_hit))
    return EvidenceConfidence(round(_clip01(score), 4), {
        "top1_score": top1, "valid_count": valid_count,
        "margin": round(margin, 4), "key_clause_hit": key_hit,
    })


def snapshot_from_hits(hits: list[dict], top_n: int = 3) -> list[dict]:
    """Keep the small evidence snapshot needed by human review."""
    return [{"question": hit.get("question", ""), "answer": hit.get("answer", ""),
             "rerank_score": float(hit.get("rerank_score") or 0.0),
             "section_path": hit.get("section_path", "")}
            for hit in hits[:top_n]]

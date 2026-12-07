"""Batch low-confidence questions into a human review queue."""

import logging

from pydantic import BaseModel, Field

from app.core.llm import get_chat_model
from app.core.prompts import FLYWHEEL_NORMALIZE_PROMPT
from app.db import repository

logger = logging.getLogger(__name__)


class NormalizeResult(BaseModel):
    normalized_question: str = Field(min_length=1, description="FAQ 式标准问题")
    matched_question_id: int | None = Field(default=None, description="候选问题 id")
    ai_suggested_answer: str = Field(default="", description="供人工审核的示例答案")


def _chain():
    return FLYWHEEL_NORMALIZE_PROMPT | get_chat_model().with_structured_output(NormalizeResult)


async def normalize_and_match(raw_question: str, candidates: list[dict]) -> NormalizeResult:
    """Return standard wording, candidate identity and a draft answer in one call."""
    candidate_text = "\n".join(
        f"- id={candidate['id']}: {candidate['normalized_question']}"
        for candidate in candidates) or "(无候选)"
    return await _chain().ainvoke({"raw_question": raw_question,
                                   "candidates": candidate_text})


async def process_pending(limit: int = 50) -> dict:
    """Process serially so a newly created review item can match the next row."""
    rows = await repository.fetch_unmatched_low_conf(limit)
    stats = {"processed": 0, "merged": 0, "created": 0, "skipped": 0}
    for row in rows:
        candidates = await repository.list_review_candidates()
        try:
            result = await normalize_and_match(row.raw_question, candidates)
        except Exception:
            logger.warning("flywheel normalization failed lcq=%s", row.id, exc_info=True)
            stats["skipped"] += 1
            continue
        matched_id = result.matched_question_id
        if matched_id is not None:
            if not any(candidate["id"] == matched_id for candidate in candidates):
                logger.warning("flywheel unknown candidate id=%s lcq=%s", matched_id, row.id)
                stats["skipped"] += 1
                continue
        try:
            recorded = await repository.record_review_match(
                row.id, matched_id, result.normalized_question,
                result.ai_suggested_answer or None)
        except ValueError:
            logger.warning("flywheel candidate disappeared id=%s lcq=%s", matched_id, row.id)
            stats["skipped"] += 1
            continue
        if recorded is None:
            stats["skipped"] += 1
            continue
        review_id, created = recorded
        stats["created" if created else "merged"] += 1
        stats["processed"] += 1
        logger.info("flywheel lcq=%s review=%s matched=%s", row.id, review_id,
                    matched_id is not None)
    return stats

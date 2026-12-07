"""Pending low-confidence questions become review items exactly once."""

import pytest

from app.core import flywheel
from app.core.flywheel import NormalizeResult
from app.db import repository

pytestmark = pytest.mark.asyncio(loop_scope="session")


def _responses(monkeypatch, results):
    queue = list(results)

    async def normalize(raw_question, candidates):
        result = queue.pop(0)
        if isinstance(result, Exception):
            raise result
        return result

    monkeypatch.setattr(flywheel, "normalize_and_match", normalize)


async def test_new_question_creates_review_item(db_session_factory, db_clean, monkeypatch):
    await repository.insert_low_confidence(None, "猫窝能水洗吗", "retrieval_low_conf", None)
    _responses(monkeypatch, [NormalizeResult(normalized_question="猫窝是否支持水洗",
        matched_question_id=None, ai_suggested_answer="以平台售后规则为准")])
    stats = await flywheel.process_pending()
    assert stats == {"processed": 1, "merged": 0, "created": 1, "skipped": 0}
    rows = await repository.list_review_queue("待审")
    assert rows[0].normalized_question == "猫窝是否支持水洗"
    assert await repository.fetch_unmatched_low_conf(10) == []


async def test_match_merges_without_reviving_rejected_item(db_session_factory, db_clean, monkeypatch):
    review_id = await repository.insert_review_item("猫窝是否支持水洗", None)
    await repository.update_review_status(review_id, "驳回")
    await repository.insert_low_confidence(None, "猫窝可以洗吗", "user_feedback", None)
    _responses(monkeypatch, [NormalizeResult(normalized_question="猫窝是否支持水洗",
        matched_question_id=review_id, ai_suggested_answer="")])
    stats = await flywheel.process_pending()
    assert stats["merged"] == 1 and stats["created"] == 0
    item, raws = await repository.get_review_detail(review_id)
    assert item.occurrence_count == 2
    assert item.review_status == "驳回"
    assert [row.raw_question for row in raws] == ["猫窝可以洗吗"]


async def test_hallucinated_id_skips_without_advancing_cursor(db_session_factory, db_clean, monkeypatch):
    await repository.insert_low_confidence(None, "猫窝可以洗吗", "self_check", None)
    _responses(monkeypatch, [NormalizeResult(normalized_question="猫窝是否支持水洗",
        matched_question_id=99999, ai_suggested_answer="")])
    stats = await flywheel.process_pending()
    assert stats == {"processed": 0, "merged": 0, "created": 0, "skipped": 1}
    assert len(await repository.fetch_unmatched_low_conf(10)) == 1
    assert await repository.list_review_queue(None) == []


async def test_model_failure_skips_row(db_session_factory, db_clean, monkeypatch):
    await repository.insert_low_confidence(None, "问题一", "self_check", None)
    await repository.insert_low_confidence(None, "问题二", "self_check", None)
    _responses(monkeypatch, [RuntimeError("bad json"), NormalizeResult(
        normalized_question="问题二标准版", matched_question_id=None,
        ai_suggested_answer="")])
    stats = await flywheel.process_pending()
    assert stats == {"processed": 1, "merged": 0, "created": 1, "skipped": 1}


async def test_same_batch_duplicate_merges_serially(db_session_factory, db_clean, monkeypatch):
    await repository.insert_low_confidence(None, "猫窝能水洗吗", "retrieval_low_conf", None)
    await repository.insert_low_confidence(None, "猫窝可以洗吗", "user_feedback", None)
    seen = []

    async def normalize(raw_question, candidates):
        seen.append(list(candidates))
        return NormalizeResult(normalized_question="猫窝是否支持水洗",
            matched_question_id=candidates[0]["id"] if candidates else None,
            ai_suggested_answer="")

    monkeypatch.setattr(flywheel, "normalize_and_match", normalize)
    stats = await flywheel.process_pending()
    assert stats == {"processed": 2, "merged": 1, "created": 1, "skipped": 0}
    assert seen[0] == [] and len(seen[1]) == 1
    rows = await repository.list_review_queue(None)
    assert len(rows) == 1 and rows[0].occurrence_count == 2


async def test_record_match_retry_does_not_double_count(db_session_factory, db_clean):
    review_id = await repository.insert_review_item("猫窝是否支持水洗", None)
    lcq_id = await repository.insert_low_confidence(
        None, "猫窝能洗吗", "user_feedback", None)
    assert await repository.record_review_match(lcq_id, review_id, "", None) == (review_id, False)
    assert await repository.record_review_match(lcq_id, review_id, "", None) is None
    item, raws = await repository.get_review_detail(review_id)
    assert item.occurrence_count == 2
    assert len(raws) == 1

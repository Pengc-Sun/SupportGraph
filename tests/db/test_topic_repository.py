import pytest

from app.db import repository
from app.db.models import LowConfidenceQuestion, ReviewQueue

pytestmark = pytest.mark.asyncio(loop_scope="session")


async def _seed_question(session_maker, raw="猫窝买大了想退", norm=None):
    async with session_maker() as session:
        review_id = None
        if norm:
            review = ReviewQueue(normalized_question=norm)
            session.add(review)
            await session.flush()
            review_id = review.id
        question = LowConfidenceQuestion(
            raw_question=raw,
            source="retrieval_low_conf",
            matched_review_id=review_id,
        )
        session.add(question)
        await session.commit()
        return question.id


async def test_insert_and_exclude_classified(db_session_factory, db_clean):
    question_id = await _seed_question(db_session_factory, norm="猫窝买大了能不能退货")
    rows = await repository.list_unclassified_questions()
    assert any(row["question_id"] == question_id for row in rows)

    count = await repository.insert_topic_classifications(
        [{"question_id": question_id, "labels": ["尺码", "退换货"]}]
    )
    assert count == 1
    rows = await repository.list_unclassified_questions()
    assert not any(row["question_id"] == question_id for row in rows)


async def test_unmerged_excluded_from_classify(db_session_factory, db_clean):
    question_id = await _seed_question(db_session_factory, raw="猫抓板回收吗")
    rows = await repository.list_unclassified_questions()
    assert not any(row["question_id"] == question_id for row in rows)


async def test_text_prefers_normalized(db_session_factory, db_clean):
    question_id = await _seed_question(
        db_session_factory, raw="这个还能退吗", norm="智能猫砂盆能否七天无理由退货"
    )
    rows = await repository.list_pool_texts()
    row = next(row for row in rows if row["question_id"] == question_id)
    assert row["text"] == "智能猫砂盆能否七天无理由退货"


async def test_topic_distribution_counts_all_17(db_session_factory, db_clean):
    question_id = await _seed_question(db_session_factory)
    await repository.insert_topic_classifications(
        [{"question_id": question_id, "labels": ["尺码", "退换货"]}]
    )
    distribution = await repository.topic_distribution()
    assert len(distribution["classes"]) == 17
    by_label = {row["label"]: row for row in distribution["classes"]}
    assert by_label["尺码"]["count"] >= 1
    assert by_label["退换货"]["count"] >= 1
    assert by_label["尺码"]["samples"]

"""Store negative user feedback for human review."""

import logging

from fastapi import APIRouter

from app.db import repository
from app.graph import runtime
from app.schemas.feedback import FeedbackRequest, FeedbackResponse

logger = logging.getLogger(__name__)
router = APIRouter()


def _same_question(left: str, right: str) -> bool:
    return "".join(left.split()) == "".join(right.split())


@router.post("/api/feedback", response_model=FeedbackResponse)
async def submit_feedback(req: FeedbackRequest) -> FeedbackResponse:
    if req.rating == "up":
        logger.info("feedback up conv=%s q=%r", req.conversation_id, req.question[:40])
        return FeedbackResponse(pooled=False)

    snapshot = None
    try:
        turn = await runtime.get_turn_snapshot(req.conversation_id)
        if turn["snapshot"] and _same_question(turn["question"], req.question):
            snapshot = turn["snapshot"]
    except Exception:
        logger.warning("feedback snapshot unavailable conv=%s", req.conversation_id,
                       exc_info=True)

    await repository.insert_low_confidence(
        req.conversation_id, req.question, "user_feedback", "用户反馈未解决",
        retrieved_chunks=snapshot,
    )
    logger.info("feedback down conv=%s snapshot=%s", req.conversation_id, bool(snapshot))
    return FeedbackResponse(pooled=True)

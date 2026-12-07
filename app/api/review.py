"""Review low-confidence questions and publish approved answers to the KB."""

import logging

from fastapi import APIRouter, HTTPException

from app.db import repository
from app.kb import dualwrite
from app.kb.documents import Chunk, _is_key
from app.schemas.review import ApproveRequest

logger = logging.getLogger(__name__)
router = APIRouter()


async def _write_chunks(chunks: list[Chunk]) -> list[int]:
    return await dualwrite.write_pending(chunks)


async def _vectorize() -> int:
    return await dualwrite.vectorize_pending()


def _item_out(item) -> dict:
    return {"id": item.id, "normalized_question": item.normalized_question,
            "ai_suggested_answer": item.ai_suggested_answer,
            "occurrence_count": item.occurrence_count,
            "review_status": item.review_status,
            "created_at": item.created_at.isoformat() if item.created_at else None}


@router.get("/api/review/queue")
async def review_queue(status: str | None = None) -> dict:
    rows = await repository.list_review_queue(status)
    return {"items": [_item_out(row) for row in rows]}


@router.get("/api/review/{review_id}")
async def review_detail(review_id: int) -> dict:
    detail = await repository.get_review_detail(review_id)
    if detail is None:
        raise HTTPException(status_code=404, detail="缺口不存在")
    item, raws = detail
    out = _item_out(item)
    out["approved_answer"] = item.approved_answer
    out["raws"] = [{"raw_question": row.raw_question, "source": row.source,
                    "reason": row.reason,
                    "created_at": row.created_at.isoformat() if row.created_at else None,
                    "retrieved_chunks": row.retrieved_chunks} for row in raws]
    return out


@router.post("/api/review/{review_id}/approve")
async def approve(review_id: int, req: ApproveRequest) -> dict:
    async with repository.review_decision_lock(review_id):
        return await _approve_unlocked(review_id, req)


async def _approve_unlocked(review_id: int, req: ApproveRequest) -> dict:
    detail = await repository.get_review_detail(review_id)
    if detail is None:
        raise HTTPException(status_code=404, detail="缺口不存在")
    item, _ = detail
    if item.review_status != "待审":
        raise HTTPException(status_code=409, detail="仅待审状态可审核")

    section_path = f"飞轮沉淀 / 审核#{review_id} / {item.normalized_question}"
    chunk = Chunk(category="飞轮沉淀", questions=item.normalized_question,
                  answer=req.approved_answer,
                  section_path=section_path,
                  content_type="faq",
                  is_key_clause=_is_key(item.normalized_question, req.approved_answer))
    existing = await repository.find_review_chunk(section_path, item.normalized_question)
    if existing is not None and existing.answer != req.approved_answer:
        raise HTTPException(status_code=409, detail="已有待完成写回，请用原答案重试")
    try:
        chunk_ids = [existing.id] if existing else await _write_chunks([chunk])
        await _vectorize()
    except Exception as exc:
        logger.exception("review KB write failed review=%s", review_id)
        raise HTTPException(status_code=502, detail="写回知识库失败，状态未变可重试") from exc

    if not await repository.update_review_status(
            review_id, "通过", approved_answer=req.approved_answer):
        raise HTTPException(status_code=409, detail="审核状态已变化")
    logger.info("review approved review=%s chunks=%s", review_id, chunk_ids)
    return {"ok": True, "chunk_ids": chunk_ids}


@router.post("/api/review/{review_id}/reject")
async def reject(review_id: int) -> dict:
    async with repository.review_decision_lock(review_id):
        return await _reject_unlocked(review_id)


async def _reject_unlocked(review_id: int) -> dict:
    detail = await repository.get_review_detail(review_id)
    if detail is None:
        raise HTTPException(status_code=404, detail="缺口不存在")
    item, _ = detail
    section_path = f"飞轮沉淀 / 审核#{review_id} / {item.normalized_question}"
    if await repository.find_review_chunk(section_path, item.normalized_question):
        raise HTTPException(status_code=409, detail="知识写回已开始，请用原答案重试完成")
    if not await repository.update_review_status(review_id, "驳回"):
        raise HTTPException(status_code=409, detail="仅待审状态可驳回")
    return {"ok": True}

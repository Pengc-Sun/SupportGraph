from fastapi import APIRouter, HTTPException, Query

from app.db import repository

router = APIRouter(prefix="/api/conversations", tags=["conversations"])


@router.get("")
async def conversations(user_id: str = Query(min_length=1)):
    return {"items": await repository.list_conversations(user_id)}


@router.get("/{conversation_id}/messages")
async def conversation_messages(conversation_id: int, user_id: str = Query(min_length=1)):
    conv = await repository.get_conversation(conversation_id)
    if conv is None or conv.user_id != user_id:
        raise HTTPException(status_code=404, detail="会话不存在")
    rows = await repository.list_dialog_messages(conversation_id)
    return {"items": [{"id": m.id, "role": m.role, "content": m.content or ""}
                      for m in rows]}

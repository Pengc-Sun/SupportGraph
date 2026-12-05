from types import SimpleNamespace

import pytest
from httpx import ASGITransport, AsyncClient

from app.main import app
from app.api import conversations


@pytest.mark.asyncio
async def test_conversation_list_and_messages_are_scoped(monkeypatch):
    async def listed(uid):
        assert uid == "owner"
        return [{"id": 7, "preview": "订单", "has_summary": True}]
    async def get(cid):
        return SimpleNamespace(user_id="owner") if cid == 7 else None
    async def msgs(cid):
        return [SimpleNamespace(id=1, role="user", content="订单1001")]
    monkeypatch.setattr(conversations.repository, "list_conversations", listed)
    monkeypatch.setattr(conversations.repository, "get_conversation", get)
    monkeypatch.setattr(conversations.repository, "list_dialog_messages", msgs)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        listing = await client.get("/api/conversations", params={"user_id": "owner"})
        assert listing.json()["items"][0]["has_summary"]
        allowed = await client.get("/api/conversations/7/messages", params={"user_id": "owner"})
        assert allowed.json()["items"][0]["content"] == "订单1001"
        denied = await client.get("/api/conversations/7/messages", params={"user_id": "other"})
        assert denied.status_code == 404

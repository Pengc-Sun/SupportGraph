import asyncio
from types import SimpleNamespace

import pytest

from app.core import summarizer


@pytest.mark.asyncio
async def test_should_summarize_empty_and_large(monkeypatch):
    conv = SimpleNamespace(summary_upto_msg_id=0, layer1_from_msg_id=2)
    monkeypatch.setattr(summarizer.repository, "list_dialog_messages", lambda cid: _rows())
    monkeypatch.setattr(summarizer.budget, "compute", lambda: SimpleNamespace(sliding=1))
    assert await summarizer._should_summarize(1, conv)
    conv.layer1_from_msg_id = None
    assert not await summarizer._should_summarize(1, conv)


async def _rows():
    return [SimpleNamespace(id=1, role="user", content="订单1001"),
            SimpleNamespace(id=2, role="assistant", content="已经发货")]


@pytest.mark.asyncio
async def test_run_summary_appends_segment(monkeypatch):
    conv = SimpleNamespace(summary="旧", summary_upto_msg_id=0, layer1_from_msg_id=2)
    calls = []
    async def get(_): return conv
    async def summarize(old, dialog):
        assert old == "旧" and "订单1001" in dialog
        return "订单1001已发货"
    async def append(*args): calls.append(args)
    monkeypatch.setattr(summarizer.repository, "get_conversation", get)
    monkeypatch.setattr(summarizer.repository, "list_dialog_messages", lambda cid: _rows())
    monkeypatch.setattr(summarizer.repository, "append_summary_segment", append)
    monkeypatch.setattr(summarizer, "summarize_dialog", summarize)
    await summarizer.run_summary(7)
    assert calls == [(7, 1, 2, "订单1001已发货")]
    conv.summary_upto_msg_id = 2
    await summarizer.run_summary(7)
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_summary_covers_reply_after_boundary_user_id(monkeypatch):
    conv = SimpleNamespace(summary="", summary_upto_msg_id=0, layer1_from_msg_id=1)
    calls = []
    async def get(_): return conv
    async def summarize(old, dialog):
        assert "已经发货" in dialog
        return "订单1001已经发货"
    async def append(*args): calls.append(args)
    monkeypatch.setattr(summarizer.repository, "get_conversation", get)
    monkeypatch.setattr(summarizer.repository, "list_dialog_messages", lambda cid: _rows())
    monkeypatch.setattr(summarizer.repository, "append_summary_segment", append)
    monkeypatch.setattr(summarizer, "summarize_dialog", summarize)
    await summarizer.run_summary(7)
    assert calls == [(7, 1, 2, "订单1001已经发货")]


@pytest.mark.asyncio
async def test_schedule_deduplicates_running_task(monkeypatch):
    gate = asyncio.Event()
    calls = []
    async def should(cid, conv=None): return True
    async def run(cid):
        calls.append(cid)
        await gate.wait()
    monkeypatch.setattr(summarizer, "_should_summarize", should)
    monkeypatch.setattr(summarizer, "run_summary", run)
    await summarizer.maybe_schedule_summary(42)
    await asyncio.sleep(0)
    await summarizer.maybe_schedule_summary(42)
    assert calls == [42]
    gate.set()
    await summarizer._running[42]


def test_summary_input_batches_complete_turns(monkeypatch):
    rows = [SimpleNamespace(id=1, role="user", content="A"),
            SimpleNamespace(id=2, role="assistant", content="B"),
            SimpleNamespace(id=3, role="user", content="C"),
            SimpleNamespace(id=4, role="assistant", content="D")]
    monkeypatch.setattr(summarizer.budget, "lookup_window", lambda model: (100, True))
    monkeypatch.setattr(summarizer.memory, "chars_to_tokens", lambda text: len(text))
    assert [r.id for r in summarizer._bounded_dialog_rows(rows)] == [1, 2]

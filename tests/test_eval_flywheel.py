"""The trend report compares consecutive complete evaluation runs."""

from datetime import datetime
from types import SimpleNamespace

import pytest

from scripts import eval_flywheel


def _run(run_id, metrics):
    return SimpleNamespace(id=run_id, created_at=datetime(2026, 12, 6, 12, 0),
                           triggered_by="手动", metrics=metrics)


def test_trend_marks_metric_drop():
    newer = _run(2, {"recall_at_10": 0.8, "mrr": 0.6,
                     "faithfulness": 0.9, "refusal_rate": 1.0})
    older = _run(1, {"recall_at_10": 0.9, "mrr": 0.5,
                     "faithfulness": 0.9, "refusal_rate": 1.0})
    report = eval_flywheel.format_trend([newer, older])
    assert "⚠↓" in report
    assert "recall_at_10" in report
    assert "#  2" in report and "#  1" in report


@pytest.mark.asyncio
async def test_missing_upstream_keys_do_not_create_eval_run(monkeypatch):
    monkeypatch.setattr(eval_flywheel.settings, "embed_api_key", "")
    monkeypatch.setattr(eval_flywheel.settings, "rerank_api_key", "")
    called = []

    async def insert(*args):
        called.append(args)

    monkeypatch.setattr(eval_flywheel.repository, "insert_eval_run", insert)
    with pytest.raises(RuntimeError, match="EMBED_API_KEY"):
        await eval_flywheel.run_once()
    assert called == []


@pytest.mark.asyncio
async def test_run_once_evaluates_only_deployed_hybrid_strategy(monkeypatch):
    monkeypatch.setattr(eval_flywheel.settings, "embed_api_key", "configured")
    monkeypatch.setattr(eval_flywheel.settings, "rerank_api_key", "configured")
    monkeypatch.setattr(eval_flywheel.prior, "_load", lambda: [{"id": "a"}])
    seen = []
    async def deterministic(samples):
        seen.append(list(eval_flywheel.prior.STRATEGIES))
        return {"hybrid_rerank": {"overall": {"recall_at_10": 0.8, "mrr": 0.7}}}, None, {}
    async def generation(samples, hits):
        seen.append(list(eval_flywheel.prior.STRATEGIES))
        return {"faithfulness": {"hybrid_rerank": 0.9}, "refusal_rate": 1.0}
    monkeypatch.setattr(eval_flywheel.prior, "_deterministic", deterministic)
    monkeypatch.setattr(eval_flywheel.prior, "_generation", generation)
    original = list(eval_flywheel.prior.STRATEGIES)
    result = await eval_flywheel.run_once()
    assert seen == [["hybrid_rerank"], ["hybrid_rerank"]]
    assert eval_flywheel.prior.STRATEGIES == original
    assert result["metrics"]["faithfulness"] == 0.9

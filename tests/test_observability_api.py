"""Each observability panel reads one source and fails independently."""

import json
from datetime import datetime
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from app.api import observability as obs_api


@pytest.fixture
def reports(tmp_path, monkeypatch):
    monkeypatch.setattr(obs_api, "REPORTS", tmp_path)
    async def empty(*args, **kwargs): return []
    monkeypatch.setattr(obs_api.repository, "list_eval_runs", empty)
    return tmp_path


async def _overview():
    app = FastAPI()
    app.include_router(obs_api.router)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as client:
        response = await client.get("/api/observability/overview")
    assert response.status_code == 200
    return response.json()


@pytest.mark.asyncio
async def test_missing_sources_are_independent(reports):
    data = await _overview()
    for key, job in (("cost", "cost-report"), ("trend", "eval-flywheel"),
                     ("calibration", "calibrate-confidence")):
        assert data[key]["present"] is False
        assert data[key]["status"] == "missing"
        assert data[key]["job"] == job


@pytest.mark.asyncio
async def test_cost_data_is_exposed_without_recalculation(reports):
    payload = {"days": 7, "top_intent": "物流", "total_tokens": 120,
               "rows": [{"intent": "物流", "count": 2, "tokens": 120,
                         "average_tokens": 60, "share": 0.73}]}
    (reports / "cost_by_intent.json").write_text(json.dumps(payload))
    data = await _overview()
    assert data["cost"]["present"] is True
    assert data["cost"]["data"] == payload


@pytest.mark.asyncio
async def test_cost_report_with_no_traces_is_missing(reports):
    (reports / "cost_by_intent.json").write_text(json.dumps(
        {"days": 7, "top_intent": None, "total_tokens": 0, "rows": []}))
    data = await _overview()
    assert data["cost"]["present"] is False
    assert data["cost"]["status"] == "missing"
    assert "聊" in data["cost"]["message"]


@pytest.mark.asyncio
async def test_trend_reads_newest_first(reports, monkeypatch):
    async def runs(*args, **kwargs):
        return [SimpleNamespace(id=2, triggered_by="定时", dataset_size=100,
                metrics={"mrr": 0.8}, created_at=datetime(2026, 12, 7, 8, 0)),
                SimpleNamespace(id=1, triggered_by="手动", dataset_size=100,
                metrics={"mrr": 0.7}, created_at=datetime(2026, 12, 6, 8, 0))]
    monkeypatch.setattr(obs_api.repository, "list_eval_runs", runs)
    data = await _overview()
    assert [row["id"] for row in data["trend"]["runs"]] == [2, 1]
    assert data["trend"]["present"] is True


@pytest.mark.asyncio
async def test_calibration_flags_threshold_mismatch(reports, monkeypatch):
    distribution = {"n": 1, "min": 0.7, "p25": 0.7, "p50": 0.7,
                    "p75": 0.7, "max": 0.7}
    (reports / "confidence_calibration.json").write_text(json.dumps(
        {"recommended_threshold": 0.43, "youden_j": 0.6, "scan": [],
         "answerable": distribution, "absent": distribution}))
    monkeypatch.setattr(obs_api.settings, "evidence_confidence_threshold", 0.5)
    data = await _overview()
    assert data["calibration"]["present"] is True
    assert data["calibration"]["active_threshold"] == 0.5
    assert data["calibration"]["in_sync"] is False


@pytest.mark.asyncio
async def test_corrupt_json_does_not_break_page(reports):
    (reports / "cost_by_intent.json").write_text('{"rows":')
    data = await _overview()
    assert data["cost"]["status"] == "missing"
    assert data["trend"]["status"] == "missing"


@pytest.mark.asyncio
async def test_incomplete_calibration_is_not_presented_as_ready(reports):
    (reports / "confidence_calibration.json").write_text(json.dumps(
        {"recommended_threshold": 0.42, "answerable": {"p50": 0.8}}))
    data = await _overview()
    assert data["calibration"]["status"] == "missing"
    assert data["cost"]["status"] == "missing"


@pytest.mark.asyncio
async def test_trend_db_error_does_not_hide_other_panels(reports, monkeypatch):
    (reports / "cost_by_intent.json").write_text(json.dumps(
        {"days": 7, "rows": [{"intent": "物流", "count": 1, "tokens": 10,
                              "average_tokens": 10, "share": 1.0}],
         "top_intent": "物流", "total_tokens": 10}))
    async def fail(*args, **kwargs): raise RuntimeError("mysql down")
    monkeypatch.setattr(obs_api.repository, "list_eval_runs", fail)
    data = await _overview()
    assert data["cost"]["present"] is True
    assert data["trend"]["status"] == "error"
    assert data["calibration"]["status"] == "missing"

"""Calibration separates answerable and absent-policy questions."""

import pytest

from scripts import calibrate_confidence as calibration


def test_scan_selects_maximum_youden_j():
    result = calibration.scan_thresholds([0.8, 0.7, 0.6], [0.2, 0.1])
    assert result["recommended_threshold"] > 0.2
    assert result["recommended_threshold"] <= 0.6
    assert result["youden_j"] == 1.0
    assert len(result["scan"]) > 10


@pytest.mark.asyncio
async def test_missing_key_stops_before_retrieval(monkeypatch):
    monkeypatch.setattr(calibration.settings, "embed_api_key", "")
    with pytest.raises(RuntimeError, match="EMBED_API_KEY"):
        await calibration.run_calibration()

"""Read the three ch09 reports without rerunning their computations."""

import json
import logging
from pathlib import Path

from fastapi import APIRouter

from app.config import settings
from app.db import repository

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/observability")
REPORTS = Path(__file__).resolve().parents[2] / "data/ch09/reports"


def _read_json(name: str) -> dict | None:
    try:
        value = json.loads((REPORTS / name).read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else None
    except (OSError, ValueError):
        return None


def _cost() -> dict:
    data = _read_json("cost_by_intent.json")
    if data is None or not isinstance(data.get("rows"), list):
        return {"present": False, "status": "missing", "job": "cost-report",
                "message": "先聊几句积累 trace，再运行意图成本账"}
    if not data["rows"]:
        return {"present": False, "status": "missing", "job": "cost-report",
                "message": "窗口内没有带意图标签的 trace，先聊几句再重跑", "data": data}
    return {"present": True, "status": "ready", "job": "cost-report", "data": data}


async def _trend() -> dict:
    try:
        rows = await repository.list_eval_runs(limit=10)
    except Exception:
        logger.warning("eval trend unavailable", exc_info=True)
        return {"present": False, "status": "error", "job": "eval-flywheel",
                "message": "评估轮次读取失败，请检查 MySQL"}
    if not rows:
        return {"present": False, "status": "missing", "job": "eval-flywheel",
                "message": "还没有评估轮次，先运行一次建立趋势起点", "runs": []}
    runs = [{"id": row.id, "triggered_by": row.triggered_by,
             "dataset_size": row.dataset_size, "metrics": row.metrics,
             "created_at": row.created_at.isoformat() if row.created_at else None}
            for row in rows]
    return {"present": True, "status": "ready", "job": "eval-flywheel", "runs": runs}


def _calibration() -> dict:
    active = settings.evidence_confidence_threshold
    data = _read_json("confidence_calibration.json")
    distribution_fields = ("n", "min", "p25", "p50", "p75", "max")
    valid = (data is not None
             and isinstance(data.get("recommended_threshold"), (int, float))
             and isinstance(data.get("youden_j"), (int, float))
             and isinstance(data.get("scan"), list)
             and all(isinstance(data.get(bucket), dict)
                     and all(isinstance(data[bucket].get(field), (int, float))
                             for field in distribution_fields)
                     for bucket in ("answerable", "absent")))
    if not valid:
        return {"present": False, "status": "missing", "job": "calibrate-confidence",
                "message": "尚未跑置信度校准，请运行校准作业", "active_threshold": active,
                "in_sync": None}
    return {"present": True, "status": "ready", "job": "calibrate-confidence",
            "data": data, "active_threshold": active,
            "in_sync": abs(data["recommended_threshold"] - active) < 1e-9}


async def build_overview() -> dict:
    return {"cost": _cost(), "trend": await _trend(), "calibration": _calibration()}


@router.get("/overview")
async def overview() -> dict:
    return await build_overview()

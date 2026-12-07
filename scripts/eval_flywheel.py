"""Run ch04 retrieval and answer evaluation, persist a comparable trend.

Run with ``make eval-flywheel TRIGGER=手动`` or ``TRIGGER=定时`` after the
embedding and reranking services are configured and the knowledge base is built.
"""

import argparse
import asyncio
from pathlib import Path

from app.config import settings
from app.db import repository
from scripts import eval_ch04 as prior

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "data/ch09/reports/eval_trend.txt"
METRICS = ("recall_at_10", "mrr", "faithfulness", "refusal_rate")


async def run_once() -> dict:
    """Produce metrics only when every upstream measurement completed."""
    if not settings.embed_api_key:
        raise RuntimeError("EMBED_API_KEY 未配置，不能记录评估轮次")
    if not settings.rerank_api_key:
        raise RuntimeError("RERANK_API_KEY 未配置，不能记录评估轮次")
    prior._reset()
    samples = prior._load()
    # The deployed knowledge path uses hybrid_rerank. Keep the shared ch04
    # evaluator focused on that strategy for this trend run, then restore it.
    original_strategies = prior.STRATEGIES
    prior.STRATEGIES = ["hybrid_rerank"]
    try:
        retrieval, _, hits = await prior._deterministic(samples)
        generation = await prior._generation(samples, hits)
    finally:
        prior.STRATEGIES = original_strategies
    if prior._errs:
        raise RuntimeError(f"评估存在 {len(prior._errs)} 个上游错误，不记录本轮")
    hybrid = retrieval["hybrid_rerank"]["overall"]
    raw = {
        "recall_at_10": hybrid["recall_at_10"],
        "mrr": hybrid["mrr"],
        "faithfulness": generation["faithfulness"]["hybrid_rerank"],
        "refusal_rate": generation["refusal_rate"],
    }
    if any(value is None for value in raw.values()):
        raise RuntimeError("评估指标未全部产出，不记录本轮")
    return {"dataset_size": len(samples),
            "metrics": {name: round(value, 3) for name, value in raw.items()}}


def format_trend(runs) -> str:
    """Runs arrive newest first; arrows compare each run with the older one."""
    lines = ["=== 评估趋势（新在上）===",
             "轮次 时间 触发 " + " ".join(METRICS)]
    for index, run in enumerate(runs):
        older = runs[index + 1].metrics if index + 1 < len(runs) else None
        cells = []
        for name in METRICS:
            value = run.metrics[name]
            cell = f"{value:.3f}"
            if older:
                difference = value - older[name]
                cell += " ↑" if difference > 0.005 else (
                    " ⚠↓" if difference < -0.005 else " →")
            cells.append(cell)
        lines.append(f"#{run.id:>3d} {run.created_at:%m-%d %H:%M} "
                     f"{run.triggered_by} " + " ".join(cells))
    if len(runs) > 1:
        drops = [name for name in METRICS
                 if runs[0].metrics[name] < runs[1].metrics[name] - 0.005]
        lines.append("⚠ 下滑指标：" + ", ".join(drops) if drops
                     else "所有指标持平或上涨。")
    return "\n".join(lines) + "\n"


async def main(triggered_by: str) -> None:
    result = await run_once()
    metrics = result["metrics"]
    await repository.insert_eval_run(triggered_by, result["dataset_size"], metrics)
    report = (f"本轮触发：{triggered_by}，样本数：{result['dataset_size']}\n"
              + format_trend(await repository.list_eval_runs(limit=10)))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(report, encoding="utf-8")
    print(report, end="")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--triggered-by", default="手动", choices=("手动", "定时"))
    args = parser.parse_args()
    asyncio.run(main(args.triggered_by))

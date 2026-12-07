"""Calibrate the evidence gate against ch04 answerable and absent questions."""

import asyncio
import json
from pathlib import Path

from app.config import settings
from app.core import retrieval
from app.core.confidence import compute_evidence_confidence

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "tests/data/eval_ch04.jsonl"
OUT = ROOT / "data/ch09/reports"
ANSWERABLE = {"A_policy", "B_model", "C_colloquial"}


def _dist(values: list[float]) -> dict:
    ordered = sorted(values)
    if not ordered:
        raise ValueError("评估桶没有样本")
    pick = lambda fraction: ordered[min(len(ordered) - 1, int(fraction * len(ordered)))]
    return {"n": len(ordered), "min": ordered[0], "p25": pick(.25),
            "p50": pick(.5), "p75": pick(.75), "max": ordered[-1]}


def scan_thresholds(answerable: list[float], absent: list[float]) -> dict:
    if not answerable or not absent:
        raise ValueError("可答与应拒桶均需样本")
    scan = []
    best = None
    for index in range(5, 96):
        threshold = index / 100
        pass_rate = sum(score >= threshold for score in answerable) / len(answerable)
        leak_rate = sum(score >= threshold for score in absent) / len(absent)
        row = {"threshold": threshold, "answerable_pass_rate": round(pass_rate, 4),
               "absent_leak_rate": round(leak_rate, 4),
               "youden_j": round(pass_rate - leak_rate, 4)}
        scan.append(row)
        if best is None or row["youden_j"] > best["youden_j"]:
            best = row
    return {"recommended_threshold": best["threshold"],
            "youden_j": best["youden_j"], "scan": scan,
            "answerable": _dist(answerable), "absent": _dist(absent)}


async def run_calibration() -> dict:
    if not settings.embed_api_key:
        raise RuntimeError("EMBED_API_KEY 未配置，不能真实校准")
    if not settings.rerank_api_key:
        raise RuntimeError("RERANK_API_KEY 未配置，不能真实校准")
    samples = [json.loads(line) for line in SAMPLES.read_text(encoding="utf-8").splitlines()
               if line.strip()]
    selected = [sample for sample in samples
                if sample["bucket"] in ANSWERABLE or sample["bucket"] == "D_absent"]
    semaphore = asyncio.Semaphore(8)

    async def one(sample):
        async with semaphore:
            hits = await retrieval.search_knowledge(sample["query"], strategy="hybrid_rerank")
        return sample["bucket"], compute_evidence_confidence(hits).score

    results = await asyncio.gather(*(one(sample) for sample in selected))
    answerable = [score for bucket, score in results if bucket in ANSWERABLE]
    absent = [score for bucket, score in results if bucket == "D_absent"]
    report = scan_thresholds(answerable, absent)
    report["sample_count"] = len(selected)
    if report["youden_j"] < 0.3:
        raise RuntimeError(f"校准分离度不足 (Youden J={report['youden_j']:.3f})，需检查信号")
    return report


def format_report(report: dict) -> str:
    lines = [f"=== 置信度校准（{report['sample_count']} 题）===",
             "桶             n     min     p25     p50     p75     max"]
    for key, label in (("answerable", "可答 ABC"), ("absent", "应拒 D")):
        row = report[key]
        lines.append(f"{label:10s} {row['n']:>3d} " + " ".join(
            f"{row[name]:>7.3f}" for name in ("min", "p25", "p50", "p75", "max")))
    lines.append("\n阈值    可答通过率    应拒放行率    Youden J")
    for row in report["scan"]:
        if int(row["threshold"] * 100) % 5 == 0 or row["threshold"] == report["recommended_threshold"]:
            lines.append(f"{row['threshold']:.2f}    {row['answerable_pass_rate']:.3f}         "
                         f"{row['absent_leak_rate']:.3f}         {row['youden_j']:.3f}")
    lines.append(f"\n推荐阈值 = {report['recommended_threshold']:.2f} "
                 f"(Youden J={report['youden_j']:.3f})")
    return "\n".join(lines) + "\n"


async def main() -> None:
    report = await run_calibration()
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "confidence_calibration.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    text = format_report(report)
    (OUT / "confidence_calibration.txt").write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    asyncio.run(main())

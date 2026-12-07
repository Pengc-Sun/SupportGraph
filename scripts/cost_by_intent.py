"""Report request volume and token usage by intent from Langfuse v3 Metrics API."""

import argparse
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from app.core.observability import get_langfuse

OUT = Path(__file__).resolve().parent.parent / "data/ch09/reports"
INTENTS = ("物流", "订单", "商品咨询", "退款退货", "售后", "投诉", "人工", "闲聊", "其他")


def _window(days: int) -> tuple[str, str]:
    now = datetime.now(timezone.utc)
    fmt = "%Y-%m-%dT%H:%M:%SZ"
    return (now - timedelta(days=days)).strftime(fmt), now.strftime(fmt)


def _base_query(start: str, end: str) -> dict:
    return {"view": "traces",
            "metrics": [{"measure": "totalTokens", "aggregation": "sum"},
                        {"measure": "count", "aggregation": "count"}],
            "filters": [], "fromTimestamp": start, "toTimestamp": end}


def _response_rows(response) -> list[dict]:
    return [row if isinstance(row, dict) else row.dict()
            for row in (getattr(response, "data", None) or [])]


def query_grouped(client, start: str, end: str) -> list[dict] | None:
    """Group by trace tags; None means the server rejected this query shape."""
    query = _base_query(start, end)
    query["dimensions"] = [{"field": "tags"}]
    try:
        response = client.api.metrics.metrics(query=json.dumps(query))
    except Exception:
        return None
    rows = []
    for row in _response_rows(response):
        tags = row.get("tags") or []
        if isinstance(tags, str):
            tags = [tags]
        for tag in tags:
            if tag.startswith("intent:"):
                rows.append({"intent": tag.removeprefix("intent:"),
                             "tokens": int(float(row.get("sum_totalTokens") or 0)),
                             "count": int(float(row.get("count_count") or 0))})
    return rows


def query_per_intent(client, start: str, end: str) -> list[dict]:
    """Fallback for v3 servers unable to group array tags."""
    rows = []
    for intent in INTENTS:
        query = _base_query(start, end)
        query["filters"] = [{"column": "tags", "operator": "any of",
                             "value": [f"intent:{intent}"], "type": "arrayOptions"}]
        response = client.api.metrics.metrics(query=json.dumps(query))
        data = _response_rows(response)
        count = sum(int(float(row.get("count_count") or 0)) for row in data)
        if count:
            rows.append({"intent": intent, "count": count,
                         "tokens": sum(int(float(row.get("sum_totalTokens") or 0))
                                       for row in data)})
    return rows


def report_data(rows: list[dict], days: int) -> dict:
    ordered = sorted(rows, key=lambda row: row["tokens"], reverse=True)
    total = sum(row["tokens"] for row in ordered) or 1
    enriched = [{**row, "average_tokens": row["tokens"] // max(row["count"], 1),
                 "share": round(row["tokens"] / total, 4)} for row in ordered]
    return {"days": days, "rows": enriched,
            "top_intent": enriched[0]["intent"] if enriched else None,
            "total_tokens": sum(row["tokens"] for row in ordered)}


def format_report(rows: list[dict], days: int) -> str:
    data = report_data(rows, days)
    lines = [f"=== 按意图 token 花销（近 {days} 天，Langfuse）===",
             f"{'意图':8s} {'请求数':>8s} {'总tokens':>12s} {'平均tokens':>12s} {'占比':>7s}"]
    for index, row in enumerate(data["rows"]):
        lines.append(f"{row['intent']:8s} {row['count']:>8d} {row['tokens']:>12,d} "
                     f"{row['average_tokens']:>12,d} "
                     f"{row['share']:>6.0%}"
                     + ("  ← 最烧钱" if index == 0 else ""))
    if not data["rows"]:
        lines.append("窗口内没有带 intent 标签的 trace")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--days", type=int, default=7)
    args = parser.parse_args()
    if args.days <= 0:
        parser.error("--days 必须大于 0")
    client = get_langfuse()
    if client is None:
        print("Langfuse 未配置，无法统计")
        return 1
    start, end = _window(args.days)
    rows = query_grouped(client, start, end)
    if rows is None:
        rows = query_per_intent(client, start, end)
    report = format_report(rows, args.days)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "cost_by_intent.txt").write_text(report, encoding="utf-8")
    (OUT / "cost_by_intent.json").write_text(
        json.dumps(report_data(rows, args.days), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    print(report, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

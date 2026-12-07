"""Langfuse v3 tag metrics turn into a ranked token report."""

from types import SimpleNamespace

from scripts import cost_by_intent


def test_grouped_metrics_accept_array_tags():
    class Metrics:
        def metrics(self, *, query):
            assert '"view": "traces"' in query
            return SimpleNamespace(data=[
                {"tags": ["intent:物流"], "sum_totalTokens": 6406, "count_count": 1},
                {"tags": ["other"], "sum_totalTokens": 10, "count_count": 1},
            ])

    client = SimpleNamespace(api=SimpleNamespace(metrics=Metrics()))
    assert cost_by_intent.query_grouped(client, "from", "to") == [
        {"intent": "物流", "tokens": 6406, "count": 1}]


def test_report_marks_largest_group():
    report = cost_by_intent.format_report([
        {"intent": "物流", "tokens": 100, "count": 2},
        {"intent": "闲聊", "tokens": 20, "count": 1},
    ], 7)
    assert "物流" in report and "50" in report
    assert "最烧钱" in report
    data = cost_by_intent.report_data([
        {"intent": "物流", "tokens": 100, "count": 2},
        {"intent": "闲聊", "tokens": 20, "count": 1},
    ], 7)
    assert data["rows"][0]["average_tokens"] == 50
    assert data["rows"][0]["share"] == 0.8333

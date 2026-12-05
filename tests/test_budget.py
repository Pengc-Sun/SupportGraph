from app.core import budget


def test_budget_lookup_and_compute(monkeypatch):
    assert budget.lookup_window("deepseek-flash") == (1048576, True)
    assert budget.lookup_window("unknown")[1] is False
    monkeypatch.setattr(budget.settings, "model_context_window", 50000)
    assert budget.resolve_window() == 50000
    small = budget.compute(window=1000)
    assert small.sliding == 0 and not small.healthy
    large = budget.compute(window=1000000)
    assert large.limited_by == "turns" and large.healthy
    assert large.sliding == budget.settings.context_budget_turns * budget.history_per_turn()
    assert "peak=" in budget.describe(large)

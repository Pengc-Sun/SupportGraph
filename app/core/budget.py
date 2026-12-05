"""Derive the history allowance from the model context window."""

from dataclasses import dataclass

from app.config import settings

_KNOWN_WINDOWS = {
    # https://api-docs.deepseek.com/api/list-models/ lists 1,048,576 for these aliases.
    "deepseek-flash": 1048576,
    "deepseek-v4-flash": 1048576,
    "deepseek-v4-pro": 1048576,
}
_FALLBACK_WINDOW = 32768


@dataclass(frozen=True)
class ContextBudget:
    window: int
    fixed: int
    sliding: int
    turns: int
    peak: int
    limited_by: str
    healthy: bool

    @property
    def per_turn(self) -> int:
        return history_per_turn()


def lookup_window(model: str) -> tuple[int, bool]:
    model = model.lower().split("/")[-1]
    for prefix, size in _KNOWN_WINDOWS.items():
        if model.startswith(prefix):
            return size, True
    return _FALLBACK_WINDOW, False


def resolve_window() -> int:
    return settings.model_context_window or lookup_window(settings.chat_model)[0]


def summary_tokens() -> int:
    return settings.summary_inject_segments * settings.summary_tokens_per_segment


def evidence_tokens(top_k: int | None = None) -> int:
    return (settings.rerank_top_k if top_k is None else top_k) * settings.evidence_tokens_per_chunk


def turn_peak_tokens() -> int:
    return settings.max_user_input_tokens + settings.max_agent_steps * (
        settings.tool_result_max_tokens + settings.agent_step_ai_tokens
    )


def history_per_turn() -> int:
    return settings.max_user_input_tokens + settings.max_output_tokens + (
        settings.max_agent_steps * settings.layer2_tool_keep_tokens
    )


def compute(window: int | None = None) -> ContextBudget:
    size = window if window is not None else resolve_window()
    fixed = (settings.system_prompt_tokens + evidence_tokens() + summary_tokens()
             + settings.max_output_tokens + settings.budget_safety_margin)
    peak = turn_peak_tokens()
    room = max(0, size - fixed - peak)
    turns_cap = settings.context_budget_turns * history_per_turn()
    sliding = min(turns_cap, room)
    return ContextBudget(size, fixed, sliding, settings.context_budget_turns, peak,
                         "turns" if turns_cap <= room else "window",
                         room >= history_per_turn())


def describe(b: ContextBudget) -> str:
    return (f"window={b.window} fixed={b.fixed} peak={b.peak} "
            f"sliding={b.sliding} turns={b.turns} per_turn={b.per_turn} "
            f"limited_by={b.limited_by} healthy={b.healthy}")

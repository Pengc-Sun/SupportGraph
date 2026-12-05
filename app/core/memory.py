import re

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.messages.utils import count_tokens_approximately, trim_messages

from app.config import settings
from app.core import budget

class SessionStore:
    """内存会话存储,session_id -> 消息列表。本章不做持久化。"""

    def __init__(self) -> None:
        self._sessions: dict[str, list[BaseMessage]] = {}

    def get(self, session_id: str) -> list[BaseMessage]:
        return self._sessions.get(session_id, [])

    def append(self, session_id: str, *messages: BaseMessage) -> None:
        self._sessions.setdefault(session_id, []).extend(messages)

def trim_history(messages: list[BaseMessage], max_tokens: int) -> list[BaseMessage]:
    return trim_messages(
        messages,
        strategy="last",
        token_counter=count_tokens_approximately,
        max_tokens=max_tokens,
        start_on="human",
        allow_partial=False,
    )


def count_tokens(messages: list[BaseMessage]) -> int:
    return int(count_tokens_approximately(messages, chars_per_token=settings.zh_chars_per_token))


def chars_to_tokens(text: str) -> int:
    return count_tokens([HumanMessage(content=text)])


def window_budget() -> int:
    return settings.context_window_max_tokens or budget.compute().sliding


def _anchored(messages: list[BaseMessage]) -> list[tuple[int | None, BaseMessage]]:
    out = []
    anchor = None
    for msg in messages:
        if isinstance(msg, HumanMessage):
            match = re.fullmatch(r"db-(\d+)", msg.id or "")
            anchor = int(match.group(1)) if match else None
        out.append((anchor, msg))
    return out


def compress_reply(text: str, keep_chars: int | None = None) -> str:
    keep = settings.layer2_reply_keep_chars if keep_chars is None else keep_chars
    return text if len(text) <= keep else text[:keep] + "…(略)"


def compress_tool_result(name: str, content: str) -> str:
    if chars_to_tokens(content) <= settings.layer2_tool_keep_tokens:
        return content
    return f"(已调用 {name},结果从略)"


def to_layer2(messages: list[BaseMessage]) -> list[BaseMessage]:
    out = []
    for msg in messages:
        if isinstance(msg, AIMessage):
            out.append(msg.model_copy(update={"content": compress_reply(str(msg.content))}))
        elif isinstance(msg, ToolMessage):
            out.append(msg.model_copy(update={"content": compress_tool_result(msg.name or "工具", str(msg.content))}))
        else:
            out.append(msg)
    return out


def build_window(messages: list[BaseMessage], summary_upto_msg_id: int | None,
                 layer1_from_msg_id: int | None = 0,
                 max_tokens: int | None = None) -> list[BaseMessage]:
    anchored = _anchored(messages)
    if not anchored or any(anchor is None for anchor, _ in anchored):
        window = list(messages)
    else:
        upto, boundary = summary_upto_msg_id or 0, layer1_from_msg_id or 0
        layer2 = [msg for anchor, msg in anchored if upto < anchor <= boundary]
        layer1 = [msg for anchor, msg in anchored if anchor > max(upto, boundary)]
        window = to_layer2(layer2) + layer1
    limit = window_budget() if max_tokens is None else max_tokens
    if limit > 0 and count_tokens(window) > limit:
        trimmed = trim_messages(window, strategy="last", token_counter=count_tokens,
                                max_tokens=limit, start_on="human", allow_partial=False)
        return list(trimmed) or window
    return window


def layer_tokens(messages: list[BaseMessage], summary_upto_msg_id: int | None,
                 layer1_from_msg_id: int | None) -> tuple[int, int]:
    anchored = _anchored(messages)
    if any(anchor is None for anchor, _ in anchored):
        return 0, count_tokens(messages)
    upto, boundary = summary_upto_msg_id or 0, layer1_from_msg_id or 0
    layer2 = [msg for anchor, msg in anchored if upto < anchor <= boundary]
    layer1 = [msg for anchor, msg in anchored if anchor > max(upto, boundary)]
    return count_tokens(to_layer2(layer2)), count_tokens(layer1)


def next_layer1_from(messages: list[BaseMessage], summary_upto_msg_id: int | None,
                     layer1_budget: int) -> int:
    anchored = _anchored(messages)
    valid = [(anchor, msg) for anchor, msg in anchored if anchor is not None and anchor > (summary_upto_msg_id or 0)]
    if not valid:
        return summary_upto_msg_id or 0
    ids = sorted({anchor for anchor, _ in valid}, reverse=True)
    kept = []
    for anchor in ids:
        group = [msg for aid, msg in valid if aid == anchor]
        if kept and count_tokens(group + kept) > layer1_budget:
            return anchor
        kept = group + kept
    return summary_upto_msg_id or 0


def summary_line(summary: str | None) -> str:
    return f"(早前对话摘要:{summary})" if summary else ""


def summary_system(summary: str | None) -> SystemMessage | None:
    return SystemMessage(content=summary_line(summary)) if summary else None

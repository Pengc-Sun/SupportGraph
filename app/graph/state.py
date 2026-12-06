from typing import Annotated
from typing_extensions import TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph.message import add_messages


def merge_dict(a: dict | None, b: dict | None) -> dict:
    """trace 累加 reducer:后写覆盖同键,其余合并。"""
    # __reset__ 哨兵:checkpointer 跨轮残留,每轮输入重置
    if isinstance(b, dict) and b.get("__reset__"):
        return {k: v for k, v in b.items() if k != "__reset__"}
    return {**(a or {}), **(b or {})}


class ConversationState(TypedDict, total=False):
    messages: Annotated[list[AnyMessage], add_messages]  # 跨轮历史,checkpointer 续接
    user_id: str
    conversation_id: int
    summary: str
    summary_upto_msg_id: int
    layer1_from_msg_id: int
    resolved_query: str
    intent_confidence: float
    order_id: str
    order_data: dict
    intent: str            # 七类之一
    route: str             # knowledge | business | complaint | chitchat
    evidence: str          # 知识路编号证据文本
    citations: list        # 引用 chunk(前端可点)
    evidence_strong: bool  # 生成前证据闸信号
    evidence_confidence: float  # 本轮检索证据总分
    fallback_source: str        # retrieval_low_conf | self_check
    retrieved_snapshot: list    # 召回 Top3 快照,供落池和反馈回捞
    answer: str            # 确定性节点产出的答复(agent 答复走流式,不落此字段)
    steps: int             # ReAct 步数(停止条件)
    ticket_attempted: bool # 本轮已处理一次写请求,防止模型重发再次弹确认
    tokens_used: int       # 逐步累加进 trace,供排障与 ch09 统计,不当停止条件
    suggested_actions: list  # [{"type": "transfer_human"} | {"type": "create_ticket", "draft": {...}}]
    trace: Annotated[dict, merge_dict]  # 留痕

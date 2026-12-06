import logging
from typing import Literal

from pydantic import BaseModel, Field

from app.config import settings
from app.core.llm import get_chat_model
from app.core.prompts import INTENT_CLASSIFY_PROMPT

logger = logging.getLogger(__name__)

INTENTS = ("物流", "订单", "商品咨询", "退款退货", "售后", "投诉", "人工", "闲聊", "其他")


class _Intent(BaseModel):
    intent: Literal["物流", "订单", "商品咨询", "退款退货", "售后", "投诉", "人工", "闲聊", "其他"] = Field(
        description="九类意图之一"
    )

    confidence: float = Field(ge=0.0, le=1.0)

def _chain():
    # DeepSeek 官方 deepseek-flash 默认 thinking,不支持强制 tool_choice / json_schema;
    # 结构化输出走 function_calling 需关 thinking(同 app/core/query_understanding.py)。
    # include_raw=True(Ruling 17):模型间歇输出错误工具名,拿 raw 按 args 宽容解析。
    # temperature=0:分类要确定性。
    model = get_chat_model(extra_body={"thinking": {"type": "disabled"}}, temperature=0, model=settings.intent_model or None)
    return INTENT_CLASSIFY_PROMPT | model.with_structured_output(
        _Intent, method="function_calling", include_raw=True
    )


async def classify(query: str, history: str = "") -> dict:
    """单标签九类意图。扁平单字段避开上游嵌套 502;越界/异常回退其他(最保守出口)。

    宽容解析(Ruling 17):parsed=None 时忽略工具名,直接校验 raw.tool_calls[0]["args"];
    彻底失败或上游异常 → 回退 "闲聊"。
    """
    try:
        out = await _chain().ainvoke({"query": query, "history": history or "(无)"})
        r: _Intent | None = out["parsed"]
        if r is None:
            raw = out.get("raw")
            tool_calls = getattr(raw, "tool_calls", None) or []
            if tool_calls:
                try:
                    r = _Intent.model_validate(tool_calls[0]["args"])
                except Exception:
                    logger.warning("意图分类 args 宽容解析失败: %s", query, exc_info=True)
    except Exception:
        logger.warning("意图分类上游异常,回退其他: %s", query, exc_info=True)
        return {"intent": "其他", "confidence": 0.0}
    if r is None:
        logger.warning("意图分类解析失败,回退其他: %s", query)
        return {"intent": "其他", "confidence": 0.0}
    return {"intent": r.intent, "confidence": float(r.confidence)}

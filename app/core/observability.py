"""Optional Langfuse v3 tracing for the whole compiled graph."""

import logging
from contextlib import nullcontext

from app.config import settings

logger = logging.getLogger(__name__)
_client = None


def langfuse_enabled() -> bool:
    return bool(settings.langfuse_public_key and settings.langfuse_secret_key
                and settings.langfuse_base_url)


def _init_client():
    global _client
    if _client is None:
        from langfuse import Langfuse
        _client = Langfuse(public_key=settings.langfuse_public_key,
                           secret_key=settings.langfuse_secret_key,
                           base_url=settings.langfuse_base_url)
    return _client


def _make_handler():
    from langfuse.langchain import CallbackHandler
    return CallbackHandler(public_key=settings.langfuse_public_key)


def get_langfuse():
    if not langfuse_enabled():
        return None
    try:
        return _init_client()
    except Exception:
        logger.warning("Langfuse client unavailable", exc_info=True)
        return None


def attach_observability(graph):
    """Attach one callback to the compiled graph; keep business traffic available on failure."""
    if not langfuse_enabled():
        return graph
    try:
        _init_client()
        return graph.with_config({"callbacks": [_make_handler()]})
    except Exception:
        logger.warning("Langfuse callback unavailable", exc_info=True)
        return graph


def tag_intent(intent: str, confidence: float) -> None:
    if not langfuse_enabled():
        return
    try:
        client = get_langfuse()
        if client is not None:
            client.update_current_trace(
                metadata={"intent": intent, "intent_confidence": confidence},
                tags=[f"intent:{intent}"],
            )
    except Exception:
        logger.debug("Langfuse intent tag failed", exc_info=True)


def trace_turn(conversation_id: int):
    """Keep a stable root observation object while LangGraph changes async context."""
    client = get_langfuse()
    if client is None:
        return nullcontext(None)
    try:
        return client.start_as_current_observation(
            name="supportgraph-turn", as_type="chain",
            metadata={"conversation_id": conversation_id})
    except Exception:
        logger.debug("Langfuse turn span unavailable", exc_info=True)
        return nullcontext(None)


def record_trace_intent(span, state: dict, conversation_id: int) -> None:
    """Write intent to the retained root span after LangGraph completes."""
    if span is None or not state or not state.get("intent"):
        return
    try:
        intent = state["intent"]
        span.update_trace(
            session_id=str(conversation_id),
            metadata={"intent": intent, "intent_confidence": state.get("intent_confidence", 0.0)},
            tags=[f"intent:{intent}"],
        )
    except Exception:
        logger.debug("Langfuse turn intent update failed", exc_info=True)

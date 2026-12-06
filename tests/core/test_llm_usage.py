"""All chat model calls report streaming token usage for cost accounting."""

from app.core.llm import get_chat_model


def test_streaming_model_requests_usage():
    assert get_chat_model(streaming=True).stream_usage is True


def test_non_streaming_model_requests_usage():
    assert get_chat_model().stream_usage is True

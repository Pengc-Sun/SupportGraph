import pytest

from scripts.check_mcp_servers import validate_tool_names


def test_mcp_listener_requires_exact_tool_set_by_default():
    validate_tool_names("logistics", {"query_logistics"})
    with pytest.raises(RuntimeError, match="工具不符"):
        validate_tool_names("logistics", {"query_logistics", "other_service_tool"})


def test_mcp_demo_allows_explicit_extra_tool():
    validate_tool_names("logistics", {"query_logistics", "query_delivery_eta"},
                        allow_extra=True)
    with pytest.raises(RuntimeError, match="工具不符"):
        validate_tool_names("logistics", {"unrelated_tool"}, allow_extra=True)

import logging

from app.tools import registry


def test_builtin_scan_registers_five_tools_without_query_logistics():
    names = {spec.name for spec in registry.builtin_specs()}
    assert names == {"query_order", "query_product", "query_faq", "create_ticket", "submit_refund"}


def test_every_spec_has_name_description_and_schema():
    for spec in registry.builtin_specs():
        assert spec.name and spec.description
        assert isinstance(spec.json_schema, dict)
        assert isinstance(spec.json_schema.get("properties"), dict)


def test_permissions_only_trust_local_rules():
    by_name = {spec.name: spec for spec in registry.builtin_specs()}
    assert by_name["create_ticket"].permission == "write"
    assert all(spec.permission == "read" for name, spec in by_name.items()
               if name != "create_ticket")
    assert registry.permission_for("mcp_random_tool") == "read"


def test_create_ticket_schema_hides_injected_conversation_id():
    spec = registry.get_builtin_spec("create_ticket")
    assert spec.inject_conversation
    assert "conversation_id" not in spec.json_schema["properties"]


def test_create_ticket_schema_rejects_blank_description():
    from app.tools.engine import validate_args
    spec = registry.get_builtin_spec("create_ticket")
    assert validate_args(spec, {"description": "   ", "ticket_type": "售后"}) is not None


def test_duplicate_registration_is_dropped(caplog):
    spec = registry.builtin_specs()[0]
    duplicate = registry.ToolSpec(
        name=spec.name, description="duplicate", json_schema={"type": "object", "properties": {}},
        tool=spec.tool, permission="read", source="builtin",
    )
    with caplog.at_level(logging.WARNING):
        registry.register(duplicate)
    assert registry.get_builtin_spec(spec.name).description != "duplicate"
    assert any("重名" in record.message for record in caplog.records)

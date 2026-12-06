"""Built-in tool registry. MCP tools join at graph binding time."""

import importlib
import logging
import pkgutil
from collections.abc import Callable
from dataclasses import dataclass

from langchain_core.tools import BaseTool

logger = logging.getLogger(__name__)
WRITE_TOOLS = {"create_ticket"}


@dataclass
class ToolSpec:
    name: str
    description: str
    json_schema: dict
    tool: BaseTool
    permission: str
    source: str
    mcp_server: str | None = None
    timeout: float | None = None
    inject_conversation: bool = False
    format_result: Callable | None = None


_BUILTIN: dict[str, ToolSpec] = {}
_scanned = False


def permission_for(name: str) -> str:
    return "write" if name in WRITE_TOOLS else "read"


def spec_from_langchain_tool(tool: BaseTool, *, source: str, mcp_server: str | None = None,
                             timeout: float | None = None, inject_conversation: bool = False,
                             format_result: Callable | None = None) -> ToolSpec:
    raw = tool.args_schema
    schema = raw if isinstance(raw, dict) else tool.tool_call_schema.model_json_schema()
    return ToolSpec(tool.name, tool.description or "", schema, tool, permission_for(tool.name),
                    source, mcp_server, timeout, inject_conversation, format_result)


def register(spec: ToolSpec) -> None:
    if spec.name in _BUILTIN:
        logger.warning("工具重名，丢弃后注册者 name=%s", spec.name)
        return
    _BUILTIN[spec.name] = spec


def scan_builtin() -> None:
    global _scanned
    if _scanned:
        return
    from app.tools import builtin
    for module in pkgutil.iter_modules(builtin.__path__):
        importlib.import_module(f"{builtin.__name__}.{module.name}")
    _scanned = True


def builtin_specs() -> list[ToolSpec]:
    scan_builtin()
    return list(_BUILTIN.values())


def get_builtin_spec(name: str) -> ToolSpec | None:
    scan_builtin()
    return _BUILTIN.get(name)


async def get_all_specs() -> list[ToolSpec]:
    """Return current built-in and MCP tools, keeping the built-in on conflicts."""
    from app.tools import mcp_client

    merged = {spec.name: spec for spec in builtin_specs()}
    for spec in await mcp_client.fetch_mcp_specs():
        if spec.name in merged:
            logger.warning("MCP 工具与已注册工具重名，丢弃 name=%s server=%s",
                           spec.name, spec.mcp_server)
            continue
        merged[spec.name] = spec
    return list(merged.values())

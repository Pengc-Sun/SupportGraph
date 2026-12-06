"""Verify that local MCP listeners expose this project's expected base tools."""

import asyncio
import os

from langchain_mcp_adapters.client import MultiServerMCPClient
from app.config import settings


CONNECTIONS = {
    "logistics": {"transport": "streamable_http", "url": settings.mcp_logistics_url},
    "aftersales": {"transport": "streamable_http", "url": settings.mcp_aftersales_url},
}
EXPECTED = {
    "logistics": {"query_logistics"},
    "aftersales": {"query_warranty", "query_return_status"},
}


def validate_tool_names(server: str, names: set[str], allow_extra: bool = False) -> None:
    required = EXPECTED[server]
    matches = required <= names if allow_extra else required == names
    if matches:
        return
    raise RuntimeError(f"{server} 工具不符: expected={sorted(required)}, actual={sorted(names)}")


async def main() -> None:
    client = MultiServerMCPClient(CONNECTIONS)
    allow_extra = os.environ.get("MCP_ALLOW_EXTRA_TOOLS") == "1"
    for server in EXPECTED:
        last_error = None
        for _ in range(6):
            try:
                tools = await asyncio.wait_for(client.get_tools(server_name=server), timeout=5)
                names = {tool.name for tool in tools}
                validate_tool_names(server, names, allow_extra)
                print(f"MCP {server} ready: {sorted(names)}")
                break
            except Exception as error:
                last_error = error
                await asyncio.sleep(0.5)
        else:
            raise RuntimeError(f"MCP {server} 未就绪或服务不匹配: {last_error}")


if __name__ == "__main__":
    asyncio.run(main())

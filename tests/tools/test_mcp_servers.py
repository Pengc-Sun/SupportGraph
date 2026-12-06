"""ch08 MCP Server 集成测试:真起子进程 → adapters client 列工具 + 真调。
连不上视为环境问题直接 fail(两台 Server 是本章交付物,不 skip)。"""
import os
import json
import subprocess
import sys
import time

import pytest
import pytest_asyncio
from langchain_mcp_adapters.client import MultiServerMCPClient


@pytest.fixture(scope="module")
def mcp_procs():
    env = {**os.environ, "PORT": "18101"}
    p1 = subprocess.Popen([sys.executable, "mcp_servers/logistics_server.py"], env=env)
    env2 = {**os.environ, "PORT": "18102"}
    p2 = subprocess.Popen([sys.executable, "mcp_servers/aftersales_server.py"], env=env2)
    time.sleep(2.0)                     # 等 HTTP 就绪(执行时如竞态,改轮询探活)
    yield
    p1.terminate(); p2.terminate()
    p1.wait(timeout=5); p2.wait(timeout=5)


def _client() -> MultiServerMCPClient:
    return MultiServerMCPClient({
        "logistics": {"transport": "streamable_http", "url": "http://127.0.0.1:18101/mcp"},
        "aftersales": {"transport": "streamable_http", "url": "http://127.0.0.1:18102/mcp"},
    }, handle_tool_errors=False)


async def test_list_tools_three_essentials(mcp_procs):
    tools = await _client().get_tools()
    by = {t.name: t for t in tools}
    assert set(by) == {"query_logistics", "query_warranty", "query_return_status"}
    for t in by.values():
        assert t.description                                   # 用途描述
        schema = t.args_schema if isinstance(t.args_schema, dict) else t.args_schema.model_json_schema()
        assert schema.get("properties")                        # JSON Schema 参数定义


async def test_invoke_logistics_stable_mock(mcp_procs):
    tools = {t.name: t for t in await _client().get_tools(server_name="logistics")}
    r1 = await tools["query_logistics"].ainvoke({"tracking_no": "SF123"})
    r2 = await tools["query_logistics"].ainvoke({"tracking_no": "SF123"})
    # Adapters add a fresh content-block id per call; compare the returned data.
    data1 = json.loads(r1[0]["text"])
    data2 = json.loads(r2[0]["text"])
    assert data1 == data2 and data1["status_code"]

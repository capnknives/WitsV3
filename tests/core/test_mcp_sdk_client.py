"""Tests for the SDK-backed MCP client (core/mcp_sdk_client.py).

The SDK's session and transports are replaced by fakes: no subprocess, no network.
"""

import asyncio
from contextlib import asynccontextmanager
from types import SimpleNamespace

import pytest
from mcp import MCPError
from mcp.types import CallToolResult, TextContent

from core import mcp_sdk_client
from core.mcp_adapter import MCPAdapter, MCPServer
from core.mcp_sdk_client import SdkMCPClient, resolve_headers, server_from_entry
from core.schemas import ToolCall
from tools.mcp_tool_registry import MCPToolRegistry


class FakeSession:
    """Stands in for mcp.ClientSession."""

    def __init__(self, read_stream, write_stream, client_info=None):
        self.streams = (read_stream, write_stream)
        self.client_info = client_info
        self.initialized = False
        self.pages = [
            SimpleNamespace(
                tools=[
                    SimpleNamespace(
                        name="read_file",
                        description="Read a file",
                        input_schema={"type": "object", "properties": {"path": {}}},
                    )
                ],
                next_cursor="page2",
            ),
            SimpleNamespace(
                tools=[SimpleNamespace(name="ping", description=None, input_schema=None)],
                next_cursor=None,
            ),
        ]
        self.call = None

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return None

    async def initialize(self):
        self.initialized = True

    async def list_tools(self, *, params=None):
        return self.pages[0 if params is None else 1]

    async def call_tool(self, name, arguments=None):
        return await self.call(name, arguments)


@pytest.fixture
def sdk(monkeypatch):
    """Fake SDK entry points; records what was opened and what was closed."""
    seen = SimpleNamespace(opened=[], closed=[], stdio=None, url=None, headers=None, session=None)

    def transport(kind):
        @asynccontextmanager
        async def cm():
            seen.opened.append(kind)
            try:
                yield ("read", "write")
            finally:
                seen.closed.append(kind)

        return cm()

    def fake_stdio(params, errlog=None):
        seen.stdio = params
        return transport("stdio")

    def fake_http(url, http_client=None):
        seen.url = url
        return transport("http")

    def fake_http_client(headers=None):
        seen.headers = headers
        return transport("http_client")

    def fake_session(read_stream, write_stream, client_info=None):
        seen.session = FakeSession(read_stream, write_stream, client_info)
        return seen.session

    monkeypatch.setattr(mcp_sdk_client, "stdio_client", fake_stdio)
    monkeypatch.setattr(mcp_sdk_client, "streamable_http_client", fake_http)
    monkeypatch.setattr(mcp_sdk_client, "create_mcp_http_client", fake_http_client)
    monkeypatch.setattr(mcp_sdk_client, "ClientSession", fake_session)
    return seen


STDIO = {"command": "node build/index.js", "args": ["--x"], "env": {"K": "v"}}


async def test_stdio_entry_produces_a_session(sdk):
    client = SdkMCPClient(server_from_entry("fs", STDIO))
    assert await client.connect() is True
    assert sdk.opened == ["stdio"]
    assert sdk.session.initialized and sdk.session.client_info.name == "WitsV3"
    assert sdk.stdio.command == "node"
    assert sdk.stdio.args == ["build/index.js", "--x"]
    assert sdk.stdio.env["K"] == "v" and "PATH" in sdk.stdio.env
    await client.disconnect()


async def test_http_entry_produces_a_session_with_headers_from_env(sdk, monkeypatch):
    monkeypatch.setenv("WITS_TEST_TOKEN", "Bearer abc")
    entry = {"url": "https://example.test/mcp", "headers_env": {"Authorization": "WITS_TEST_TOKEN"}}
    server = server_from_entry("remote", entry)
    assert server.url == "https://example.test/mcp" and server.command == []
    client = SdkMCPClient(server)
    assert await client.connect() is True
    assert sdk.opened == ["http_client", "http"]
    assert sdk.url == "https://example.test/mcp"
    assert sdk.headers == {"Authorization": "Bearer abc"}
    await client.disconnect()
    assert sdk.closed == ["http", "http_client"]


async def test_missing_header_variable_fails_connect_without_opening(sdk, monkeypatch):
    monkeypatch.delenv("WITS_TEST_TOKEN", raising=False)
    with pytest.raises(ValueError, match="WITS_TEST_TOKEN"):
        resolve_headers({"Authorization": "WITS_TEST_TOKEN"})
    client = SdkMCPClient(MCPServer(name="r", url="https://x.test/mcp", headers_env={"A": "NOPE"}))
    assert await client.connect() is False
    assert sdk.opened == [] and client._owner is None


def test_entry_without_command_or_url_is_rejected():
    assert server_from_entry("x", {"type": "github"}) is None
    assert server_from_entry("x", {"command": ["npx", "-y", "p"]}).command == ["npx", "-y", "p"]


async def test_tools_map_to_registry_entries_as_before(sdk):
    adapter = MCPAdapter()
    assert await adapter.add_server(server_from_entry("fs", STDIO)) is True
    tools = await adapter.list_available_tools()
    assert [(t.name, t.description, t.server_name) for t in tools] == [
        ("read_file", "Read a file", "fs"),
        ("ping", "", "fs"),
    ]
    assert tools[0].input_schema["properties"] == {"path": {}} and tools[1].input_schema == {}

    registered = []
    registry = MCPToolRegistry()
    registry.mcp_adapter = adapter
    await registry._register_tools_with_registry(
        SimpleNamespace(register_tool=lambda tool: registered.append(tool))
    )
    assert [t.name for t in registered] == ["mcp_read_file", "mcp_ping"]
    assert registered[0].server_name == "fs"
    await adapter.shutdown()


async def test_call_tool_result_and_error_mapping(sdk):
    adapter = MCPAdapter()
    await adapter.add_server(server_from_entry("fs", STDIO))
    calls = []

    async def ok(name, arguments):
        calls.append((name, arguments))
        return CallToolResult(content=[TextContent(type="text", text="hello")])

    sdk.session.call = ok
    call = ToolCall(call_id="c1", tool_name="read_file", arguments={"path": "a"})
    result = await adapter.call_tool(call)
    assert result.success is True and calls == [("read_file", {"path": "a"})]
    assert result.result["content"] == [{"type": "text", "text": "hello"}]
    assert result.result["isError"] is False

    async def rpc_error(name, arguments):
        raise MCPError(-32602, "Unknown tool: read_file")

    sdk.session.call = rpc_error
    result = await adapter.call_tool(call)
    assert result.success is False
    assert result.error == "Tool call failed: Unknown tool: read_file"

    async def crash(name, arguments):
        raise RuntimeError("pipe closed")

    sdk.session.call = crash
    assert (await adapter.call_tool(call)).error == "pipe closed"
    await adapter.shutdown()


async def test_call_tool_times_out(sdk):
    client = SdkMCPClient(server_from_entry("fs", STDIO))
    await client.connect()
    client._io_timeout = 0.05

    async def never(name, arguments):
        await asyncio.sleep(30)

    sdk.session.call = never
    result = await client.call_tool("read_file", {})
    assert result == {"error": "Tool call failed: No response within 0s"}
    await client.disconnect()
    assert await client.call_tool("read_file", {}) == {"error": "Not connected to MCP server"}


async def test_connect_timeout_closes_what_was_opened(sdk, monkeypatch):
    async def hang(self):
        await asyncio.sleep(30)

    monkeypatch.setattr(FakeSession, "initialize", hang)
    monkeypatch.setattr(mcp_sdk_client, "startup_timeout_for_command", lambda cmd: 0.05)
    client = SdkMCPClient(server_from_entry("fs", STDIO))
    assert await client.connect() is False
    assert sdk.closed == ["stdio"] and client.is_connected is False


async def test_shutdown_closes_the_stack_from_another_task(sdk):
    adapter = MCPAdapter()
    # Connect in one task and shut down in another, as the web app does.
    assert await asyncio.create_task(adapter.add_server(server_from_entry("fs", STDIO)))
    client = adapter.clients["fs"]
    owner = client._owner
    assert client._stack is not None and sdk.closed == []
    await asyncio.create_task(adapter.shutdown())
    assert sdk.closed == ["stdio"]
    assert owner.done() and client._stack is None and client._session is None
    assert adapter.clients == {} and adapter.tools == {}

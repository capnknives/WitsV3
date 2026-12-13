"""
MCP (Model Context Protocol) Adapter for WitsV3
Provides integration with MCP tools and servers
"""

import asyncio
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any

from .schemas import ToolCall, ToolResult

logger = logging.getLogger(__name__)

# npx/uvx cold start can take 60–120s on first run.
DEFAULT_IO_TIMEOUT = 60.0
NPX_STARTUP_TIMEOUT = 120.0
DEFAULT_STARTUP_TIMEOUT = 30.0


def startup_timeout_for_command(command: list[str]) -> float:
    """How long to wait for the MCP server process to answer initialize."""
    if not command:
        return DEFAULT_STARTUP_TIMEOUT
    exe = command[0].lower()
    joined = " ".join(command).lower()
    if "npx" in exe or "uvx" in exe or "npx" in joined or "uvx" in joined:
        return NPX_STARTUP_TIMEOUT
    return DEFAULT_STARTUP_TIMEOUT


@dataclass
class MCPServer:
    """Configuration for an MCP server connection"""

    name: str
    command: list[str] = field(default_factory=list)
    args: list[str] | None = None
    env: dict[str, str] | None = None
    working_directory: str | None = None
    # Streamable HTTP servers: the endpoint, and header name -> environment variable name
    # (the secret stays in the environment, never in the config file).
    url: str | None = None
    headers_env: dict[str, str] | None = None


@dataclass
class MCPTool:
    """Represents an MCP tool"""

    name: str
    description: str
    input_schema: dict[str, Any]
    server_name: str


class MCPClient(ABC):
    """Abstract base class for MCP client implementations"""

    @abstractmethod
    async def connect(self) -> bool:
        """Connect to the MCP server"""
        pass

    @abstractmethod
    async def disconnect(self) -> None:
        """Disconnect from the MCP server"""
        pass

    @abstractmethod
    async def list_tools(self) -> list[MCPTool]:
        """List available tools from the MCP server"""
        pass

    @abstractmethod
    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Call a tool on the MCP server"""
        pass


class MCPAdapter:
    """Main adapter for managing MCP server connections and tool calls"""

    def __init__(self):
        self.clients: dict[str, MCPClient] = {}
        self.tools: dict[str, MCPTool] = {}

    async def add_server(self, server_config: MCPServer) -> bool:
        """Add and connect to an MCP server"""
        # Reason: imported here because mcp_sdk_client imports this module's types.
        from .mcp_sdk_client import SdkMCPClient

        client = SdkMCPClient(server_config)

        if await client.connect():
            self.clients[server_config.name] = client

            tools = await client.list_tools()
            if not tools:
                logger.warning(
                    "MCP server %s connected but reported 0 tools",
                    server_config.name,
                )
            for tool in tools:
                self.tools[tool.name] = tool

            logger.info(f"Added MCP server {server_config.name} with {len(tools)} tools")
            return True
        else:
            logger.error(f"Failed to add MCP server {server_config.name}")
            return False

    async def remove_server(self, server_name: str) -> None:
        """Remove and disconnect from an MCP server"""
        if server_name in self.clients:
            await self.clients[server_name].disconnect()
            del self.clients[server_name]
            # Remove tools from this server
            tools_to_remove = [
                name for name, tool in self.tools.items() if tool.server_name == server_name
            ]
            for tool_name in tools_to_remove:
                del self.tools[tool_name]

            logger.info(f"Removed MCP server {server_name}")

    async def list_available_tools(self) -> list[MCPTool]:
        """List all available tools from all connected servers"""
        return list(self.tools.values())

    async def call_tool(self, tool_call: ToolCall) -> ToolResult:
        """Call an MCP tool and return the result"""
        tool_name = tool_call.tool_name

        if tool_name not in self.tools:
            return ToolResult(
                call_id=tool_call.call_id,
                success=False,
                result=None,
                error=f"Tool '{tool_name}' not found",
            )

        tool = self.tools[tool_name]
        client = self.clients.get(tool.server_name)

        if not client:
            return ToolResult(
                call_id=tool_call.call_id,
                success=False,
                result=None,
                error=f"Server '{tool.server_name}' not connected",
            )

        try:
            result = await client.call_tool(tool_name, tool_call.arguments)

            if "error" in result:
                return ToolResult(
                    call_id=tool_call.call_id, success=False, result=None, error=result["error"]
                )
            else:
                return ToolResult(
                    call_id=tool_call.call_id, success=True, result=result, error=None
                )

        except Exception as e:
            return ToolResult(call_id=tool_call.call_id, success=False, result=None, error=str(e))

    async def shutdown(self) -> None:
        """Shutdown all MCP server connections"""
        for server_name in list(self.clients.keys()):
            await self.remove_server(server_name)
        logger.info("MCP adapter shutdown complete")


# Test function
async def test_mcp_adapter():
    """Test the MCP adapter functionality"""
    adapter = MCPAdapter()

    # Example server configuration (would need actual MCP server)
    server_config = MCPServer(
        name="filesystem",
        command=["npx", "-y", "@modelcontextprotocol/server-filesystem"],
        args=["/tmp"],
    )

    try:
        # Test adding server (will fail without actual MCP server)
        success = await adapter.add_server(server_config)
        print(f"Server connection: {'Success' if success else 'Failed'}")

        if success:
            # Test listing tools
            tools = await adapter.list_available_tools()
            print(f"Available tools: {[tool.name for tool in tools]}")
            # Test tool call
            if tools:
                tool_call = ToolCall(call_id="test_1", tool_name=tools[0].name, arguments={})
                result = await adapter.call_tool(tool_call)
                print(f"Tool call result: {result}")

    finally:
        await adapter.shutdown()


if __name__ == "__main__":
    asyncio.run(test_mcp_adapter())

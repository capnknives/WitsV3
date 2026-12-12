"""MCP client built on the official SDK: stdio servers and Streamable HTTP servers.

``SdkMCPClient`` implements the adapter's ``MCPClient`` interface with the SDK's
``ClientSession`` over ``stdio_client`` (a ``command`` entry) or
``streamable_http_client`` (a ``url`` entry). ``server_from_entry`` turns one entry of
``mcp_tools.json`` into the ``MCPServer`` both transports are configured by.
"""

from __future__ import annotations

import asyncio
import logging
import os
import sys
from contextlib import AsyncExitStack
from typing import Any

from mcp import ClientSession, MCPError, StdioServerParameters, stdio_client
from mcp.client.streamable_http import streamable_http_client

# Reason: the SDK's own factory carries its recommended timeouts (30 s connect, 300 s stream
# read). It lives in a private module, which is safe only because requirements.txt pins the
# SDK to an exact version.
from mcp.shared._httpx_utils import create_mcp_http_client
from mcp.types import Implementation, PaginatedRequestParams

from .mcp_adapter import (
    DEFAULT_IO_TIMEOUT,
    DEFAULT_STARTUP_TIMEOUT,
    MCPClient,
    MCPServer,
    MCPTool,
    startup_timeout_for_command,
)

logger = logging.getLogger(__name__)

# The SDK's stdio shutdown is bounded at about 7 s (stdin close, terminate, kill).
DISCONNECT_TIMEOUT = 15.0
MAX_TOOL_PAGES = 50


def server_from_entry(name: str, entry: dict[str, Any]) -> MCPServer | None:
    """Build an ``MCPServer`` from one ``mcp_tools.json`` server entry.

    Args:
        name: The server's configured name.
        entry: The entry; ``url`` (with optional ``headers_env``) makes an HTTP server,
            ``command`` (string or list) a stdio one.

    Returns:
        The server config, or None when the entry has neither ``url`` nor ``command``.
    """
    if entry.get("url"):
        return MCPServer(
            name=name, url=str(entry["url"]), headers_env=dict(entry.get("headers_env") or {})
        )
    command = entry.get("command")
    if not command:
        return None
    return MCPServer(
        name=name,
        command=command.split() if isinstance(command, str) else list(command),
        args=entry.get("args"),
        env=entry.get("env"),
        working_directory=entry.get("working_directory"),
    )


def resolve_headers(headers_env: dict[str, str] | None) -> dict[str, str]:
    """Read HTTP header values from the environment.

    Args:
        headers_env: Header name -> name of the environment variable holding its value.

    Returns:
        Header name -> value.

    Raises:
        ValueError: When a named variable is unset (the message names it, never a value).
    """
    headers: dict[str, str] = {}
    for header, variable in (headers_env or {}).items():
        value = os.environ.get(variable)
        if not value:
            raise ValueError(f"environment variable {variable} for header {header} is not set")
        headers[header] = value
    return headers


def _stdio_parameters(config: MCPServer) -> StdioServerParameters:
    cmd = list(config.command) + list(config.args or [])
    if not cmd:
        raise ValueError("server has neither a command nor a url")
    cwd = config.working_directory
    if cwd and not os.path.exists(cwd):
        raise ValueError(f"MCP server working directory does not exist: {cwd}")
    # Reason: the hand-written client passed the whole environment to the server; the SDK's
    # default is a short allow-list, which would hide variables existing servers rely on.
    env = {**os.environ, **(config.env or {})}
    return StdioServerParameters(command=cmd[0], args=cmd[1:], env=env, cwd=cwd)


def _errlog(stack: AsyncExitStack) -> Any:
    """A real file for the server's stderr: ours when it has a descriptor, else the null device."""
    try:
        sys.stderr.fileno()
        return sys.stderr
    except (AttributeError, OSError, ValueError):
        return stack.enter_context(open(os.devnull, "w"))  # noqa: SIM115


def _describe(error: BaseException) -> str:
    """The first underlying error's text (the SDK wraps transport errors in exception groups)."""
    while getattr(error, "exceptions", None):
        error = error.exceptions[0]  # type: ignore[attr-defined]
    return str(error) or type(error).__name__


class SdkMCPClient(MCPClient):
    """One MCP server connection held by the official SDK's ``ClientSession``."""

    def __init__(self, server_config: MCPServer):
        self.server_config = server_config
        self.is_connected = False
        self.handshake_complete = False
        self._tools_cache: list[MCPTool] = []
        self._io_timeout = DEFAULT_IO_TIMEOUT
        self._session: ClientSession | None = None
        self._stack: AsyncExitStack | None = None
        self._owner: asyncio.Task | None = None
        self._stop: asyncio.Event | None = None

    def _startup_timeout(self) -> float:
        if self.server_config.url:
            return DEFAULT_STARTUP_TIMEOUT
        return startup_timeout_for_command(
            list(self.server_config.command) + list(self.server_config.args or [])
        )

    async def _open_session(self, stack: AsyncExitStack) -> ClientSession:
        config = self.server_config
        if config.url:
            http_client = await stack.enter_async_context(
                create_mcp_http_client(headers=resolve_headers(config.headers_env))
            )
            transport = streamable_http_client(config.url, http_client=http_client)
        else:
            transport = stdio_client(_stdio_parameters(config), errlog=_errlog(stack))
        read_stream, write_stream = await stack.enter_async_context(transport)
        session = await stack.enter_async_context(
            ClientSession(
                read_stream,
                write_stream,
                client_info=Implementation(name="WitsV3", version="3.0"),
            )
        )
        await session.initialize()
        return session

    async def _own_connection(self, ready: asyncio.Future, stop: asyncio.Event) -> None:
        """Open the SDK contexts, hold them until ``stop`` is set, then close them.

        Reason: the SDK's context managers hold anyio cancel scopes, which must be exited by
        the task that entered them. ``connect`` runs in a request task (inside ``wait_for``,
        a child task on Python 3.10) and shutdown in another, so one task owns the exit
        stack for the connection's whole life.
        """
        stack = AsyncExitStack()
        self._stack = stack
        error: BaseException | None = None
        try:
            self._session = await self._open_session(stack)
            ready.set_result(None)
            await stop.wait()
        except (Exception, asyncio.CancelledError) as e:
            # Reason: a CancelledError here is either our own _stop_owner or an SDK task
            # group cancelling its host after the transport failed; closing the stack below
            # surfaces the real error in the second case.
            error = e
        finally:
            self._session = None
            self._stack = None
            try:
                await stack.aclose()
            except BaseException as e:
                if isinstance(e, (KeyboardInterrupt, SystemExit)):
                    raise
                if not isinstance(e, asyncio.CancelledError):
                    error = e
            if not ready.done():
                ready.set_result(_describe(error) if error else "connection closed")
            elif error is not None and not isinstance(error, asyncio.CancelledError):
                logger.warning(
                    "MCP %s connection lost: %s", self.server_config.name, _describe(error)
                )

    async def _stop_owner(self, cancel: bool = False) -> None:
        owner, stop = self._owner, self._stop
        self._owner = self._stop = None
        self.is_connected = False
        self.handshake_complete = False
        if owner is None:
            return
        if stop is not None:
            stop.set()
        if cancel:
            owner.cancel()
        try:
            # wait_for cancels the owner on timeout; its finally still closes the stack.
            await asyncio.wait_for(owner, timeout=DISCONNECT_TIMEOUT)
        except (asyncio.TimeoutError, asyncio.CancelledError, Exception) as e:
            if not cancel:
                logger.warning("MCP %s did not close cleanly: %r", self.server_config.name, e)

    async def connect(self) -> bool:
        """Connect to the MCP server and complete the initialize handshake."""
        if self.is_connected and self.handshake_complete:
            return True
        name = self.server_config.name
        timeout = self._startup_timeout()
        logger.info(f"Connecting to MCP server: {name} (startup timeout {timeout:.0f}s)")
        ready: asyncio.Future = asyncio.get_running_loop().create_future()
        self._stop = asyncio.Event()
        self._owner = asyncio.create_task(self._own_connection(ready, self._stop))
        try:
            error = await asyncio.wait_for(ready, timeout=timeout)
        except asyncio.TimeoutError:
            error = f"No initialize response within {timeout:.0f}s"
        except BaseException:
            # Reason: a caller's own timeout cancels connect(); the server must not outlive it.
            await self._stop_owner(cancel=True)
            raise
        if error is not None:
            logger.error(f"MCP initialize failed for {name}: {error}")
            await self._stop_owner(cancel=True)
            return False
        self.is_connected = True
        self.handshake_complete = True
        logger.info(f"Successfully connected to MCP server: {name}")
        return True

    async def disconnect(self) -> None:
        """Close the session and transport; a stdio server's process tree is stopped."""
        await self._stop_owner()
        logger.info(f"Disconnected from MCP server: {self.server_config.name}")

    async def list_tools(self) -> list[MCPTool]:
        """List the server's tools (all pages)."""
        if not self.is_connected or not self.handshake_complete or self._session is None:
            return []
        try:
            tools: list[MCPTool] = []
            cursor: str | None = None
            for _ in range(MAX_TOOL_PAGES):
                params = PaginatedRequestParams(cursor=cursor) if cursor else None
                page = await asyncio.wait_for(
                    self._session.list_tools(params=params), timeout=self._io_timeout
                )
                for tool in page.tools:
                    tools.append(
                        MCPTool(
                            name=tool.name,
                            description=tool.description or "",
                            input_schema=dict(tool.input_schema or {}),
                            server_name=self.server_config.name,
                        )
                    )
                cursor = page.next_cursor
                if not cursor:
                    break
            self._tools_cache = tools
            return tools
        except Exception as e:
            logger.error(f"Error listing tools from {self.server_config.name}: {e!r}")
            return []

    async def call_tool(self, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        """Call a tool; returns the result in wire form, or ``{"error": text}``."""
        if not self.is_connected or self._session is None:
            return {"error": "Not connected to MCP server"}
        try:
            result = await asyncio.wait_for(
                self._session.call_tool(name, arguments), timeout=self._io_timeout
            )
        except asyncio.TimeoutError:
            return {"error": f"Tool call failed: No response within {self._io_timeout:.0f}s"}
        except MCPError as e:
            return {"error": f"Tool call failed: {e.message}"}
        except Exception as e:
            logger.error(f"Error calling tool {name} on {self.server_config.name}: {e}")
            return {"error": str(e)}
        # Reason: callers read the wire shape the old client returned (content, isError).
        return result.model_dump(mode="json", by_alias=True, exclude_none=True)

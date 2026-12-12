"""Every built-in tool's schema must be accepted by the C3a tool-call guard."""

import importlib
import inspect
import pkgutil

import pytest

import research.tools
import tools
from core.base_tool import BaseTool
from core.tool_call_guard import normalise_schema


def _built_in_tools() -> list[BaseTool]:
    """Instantiate each concrete BaseTool under tools/ and research/tools/ that needs no arguments."""
    found = []
    # Reason: the neural-web tools moved to research/tools but can still be registered
    # (memory_manager.backend: neural), so their schemas stay under this check.
    modules = [
        info.name
        for package in (tools, research.tools)
        for info in pkgutil.walk_packages(package.__path__, package.__name__ + ".")
    ]
    for name in modules:
        module = importlib.import_module(name)
        for _, cls in inspect.getmembers(module, inspect.isclass):
            if cls.__module__ != module.__name__ or inspect.isabstract(cls):
                continue
            if not issubclass(cls, BaseTool):
                continue
            try:
                found.append(cls())
            except TypeError:
                # Reason: tools that need arguments (MCPTool) carry schemas supplied at
                # runtime by their server, so there is no fixed schema to check here.
                continue
    return found


TOOLS = _built_in_tools()


def test_enough_tools_are_checked():
    assert len(TOOLS) >= 20


@pytest.mark.parametrize("tool", TOOLS, ids=lambda t: type(t).__name__)
def test_tool_schema_is_supported(tool):
    schema = normalise_schema(tool.get_schema())
    assert schema["type"] == "object" and schema["additionalProperties"] is False

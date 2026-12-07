"""Tool discovery keeps going when one tools module fails to import."""

import sys

from core.tool_registry import ToolRegistry


def test_missing_optional_dependency_skips_only_that_module(monkeypatch):
    # Reason: on the owner's PC a Python without matplotlib aborted discovery at
    # neural_web_visualization, so web_search was never registered and runs scored wrongly.
    for name in ("matplotlib", "matplotlib.pyplot", "matplotlib.patches"):
        monkeypatch.setitem(sys.modules, name, None)
    reg = ToolRegistry()
    reg._register_builtin_tools()
    assert "web_search" in reg.tools
    assert "document_search" in reg.tools

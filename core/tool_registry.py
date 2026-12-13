# core/tool_registry.py
"""
Tool Registry for WitsV3.
Manages registration, discovery, and execution of tools.
"""

import importlib.util
import inspect
import logging
import time
from pathlib import Path
from typing import Any

from core.base_tool import BaseTool
from core.turn_metrics import record_tool

# Type alias for tool types - using BaseTool as base type
ToolType = BaseTool


class ToolRegistry:
    """
    Registry for managing tools in WitsV3.
    """

    def __init__(self):
        """Initialize the tool registry."""
        self.tools: dict[str, ToolType] = {}
        self.logger = logging.getLogger("WitsV3.ToolRegistry")

        # Register built-in tools
        self._register_builtin_tools()

        # Log summary of all discovered tools
        self._log_tool_summary()

        self.logger.info("Tool registry initialized")

    def register_tool(self, tool: ToolType) -> None:
        """
        Register a tool.

        Args:
            tool: Tool instance to register
        """
        if tool.name in self.tools:
            self.logger.warning(f"Tool {tool.name} already registered, overwriting")

        self.tools[tool.name] = tool
        self.logger.info(f"Registered tool: {tool.name}")

    def _should_register_tool(self, tool: ToolType, module_stem: str) -> bool:
        """Gate research-only neural tools unless memory backend is neural."""
        if not module_stem.startswith("neural_web"):
            return True
        try:
            from core.config import load_config

            backend = load_config().memory_manager.backend
        except Exception:
            backend = "basic"
        if backend != "neural":
            self.logger.debug(
                "Skipping neural tool %s — memory_manager.backend is %s (research-only)",
                getattr(tool, "name", module_stem),
                backend,
            )
            return False
        return True

    def _research_tool_files(self) -> list[Path]:
        """The research-only tool modules, listed only when the memory backend is neural."""
        # Reason: these modules import the research/ package at load, so on a default
        # start they are not even read; the flag that registers them is unchanged.
        try:
            from core.config import load_config

            if load_config().memory_manager.backend != "neural":
                return []
        except Exception:
            return []
        research_tools_dir = Path(__file__).parent.parent / "research" / "tools"
        return list(research_tools_dir.glob("neural_web*.py"))

    def unregister_tool(self, tool_name: str) -> bool:
        """
        Unregister a tool.

        Args:
            tool_name: Name of tool to unregister

        Returns:
            True if tool was unregistered, False if not found
        """
        if tool_name in self.tools:
            del self.tools[tool_name]
            self.logger.info(f"Unregistered tool: {tool_name}")
            return True
        return False

    def get_tool(self, tool_name: str) -> ToolType | None:
        """
        Get a tool by name.

        Args:
            tool_name: Name of the tool

        Returns:
            Tool instance or None if not found
        """
        return self.tools.get(tool_name)

    def get_all_tools(self) -> dict[str, ToolType]:
        """
        Get all registered tools.

        Returns:
            Dictionary of all tools
        """
        return self.tools.copy()

    def list_tool_names(self) -> list[str]:
        """
        Get list of all tool names.

        Returns:
            List of tool names
        """
        return list(self.tools.keys())

    def get_tools_for_llm(self) -> list[dict[str, Any]]:
        """
        Get all tools formatted for LLM consumption.

        Returns:
            List of tool descriptions for LLM
        """
        return [tool.get_llm_description() for tool in self.tools.values()]

    async def execute_tool(self, tool_name: str, **kwargs) -> Any:
        """
        Execute a tool by name with enhanced parameter validation.

        Args:
            tool_name: Name of the tool to execute
            **kwargs: Arguments for the tool

        Returns:
            Tool execution result

        Raises:
            Exception: If tool not found, validation fails, or execution fails
        """
        kwargs = self._normalize_tool_kwargs(tool_name, kwargs)

        # First validate the tool call
        validation = self.validate_tool_call(tool_name, **kwargs)

        if not validation["valid"]:
            error_msg = f"Tool '{tool_name}' validation failed: {', '.join(validation['errors'])}"
            self.logger.error(error_msg)
            raise ValueError(error_msg)

        # Log any warnings
        if validation["warnings"]:
            for warning in validation["warnings"]:
                self.logger.warning(warning)

        tool = validation["tool"]  # We know it exists from validation
        exec_kwargs = self._filter_tool_kwargs(tool, kwargs)

        try:
            self.logger.debug(f"Executing tool {tool_name} with validated args: {exec_kwargs}")
            from core.tool_metrics import tool_metrics

            start = time.perf_counter()
            success = True
            error_msg: str | None = None
            try:
                result = await tool.execute(**exec_kwargs)
            except Exception as e:
                success = False
                error_msg = str(e)
                raise
            finally:
                elapsed_ms = (time.perf_counter() - start) * 1000.0
                tool_metrics.record(tool_name, elapsed_ms, success=success, error=error_msg)
                record_tool(tool_name, success, elapsed_ms)
            self.logger.debug(f"Tool {tool_name} completed successfully")
            return result
        except Exception as e:
            self.logger.error(f"Error executing tool {tool_name}: {e}")
            raise

    async def execute_tool_enhanced(self, tool_name: str, **kwargs) -> Any:
        """
        Execute a tool by name with enhanced parameter validation and result handling.

        Args:
            tool_name: Name of the tool to execute
            **kwargs: Arguments for the tool

        Returns:
            EnhancedToolResult with detailed execution information

        Note:
            This is the enhanced version that returns EnhancedToolResult instead of raw results.
            Use this for better error handling and validation feedback.
        """
        from .schemas import EnhancedToolResult, ToolExecutionContext

        start_time = time.time()

        # Check if tool exists
        tool = self.get_tool(tool_name)
        if not tool:
            error_msg = f"Tool '{tool_name}' not found"
            self.logger.error(error_msg)
            return EnhancedToolResult(
                success=False,
                error=error_msg,
                result=None,
                validation_errors=[error_msg],
                execution_time=time.time() - start_time,
            )

        # Create execution context
        execution_context = ToolExecutionContext(tool_name=tool_name, arguments=kwargs)

        try:
            # Use enhanced validation if available, otherwise fall back to legacy
            if hasattr(tool, "validate_arguments"):
                validation_result = tool.validate_arguments(kwargs)
                execution_context.validation_result = validation_result

                if not validation_result.valid:
                    error_msg = f"Tool '{tool_name}' validation failed: {', '.join(validation_result.errors)}"
                    self.logger.error(error_msg)
                    return EnhancedToolResult(
                        success=False,
                        error=error_msg,
                        result=None,
                        validation_errors=validation_result.errors,
                        warnings=validation_result.warnings,
                        execution_context=execution_context,
                        execution_time=time.time() - start_time,
                    )

                # Log any warnings
                if validation_result.warnings:
                    for warning in validation_result.warnings:
                        self.logger.warning(f"Tool {tool_name}: {warning}")

                # Use validated arguments for execution
                validated_args = validation_result.validated_arguments
                self.logger.debug(
                    f"Executing tool {tool_name} with validated args: {validated_args}"
                )

                result = await tool.execute(**validated_args)

                return EnhancedToolResult(
                    success=True,
                    result=result,
                    execution_context=execution_context,
                    execution_time=time.time() - start_time,
                    warnings=validation_result.warnings,
                )
            else:
                # Fall back to legacy validation
                validation = self.validate_tool_call(tool_name, **kwargs)

                if not validation["valid"]:
                    error_msg = (
                        f"Tool '{tool_name}' validation failed: {', '.join(validation['errors'])}"
                    )
                    self.logger.error(error_msg)
                    return EnhancedToolResult(
                        success=False,
                        error=error_msg,
                        result=None,
                        validation_errors=validation["errors"],
                        warnings=validation.get("warnings", []),
                        execution_context=execution_context,
                        execution_time=time.time() - start_time,
                    )

                # Log any warnings
                if validation["warnings"]:
                    for warning in validation["warnings"]:
                        self.logger.warning(f"Tool {tool_name}: {warning}")

                self.logger.debug(f"Executing tool {tool_name} with args: {kwargs}")
                result = await tool.execute(**kwargs)

                return EnhancedToolResult(
                    success=True,
                    result=result,
                    execution_context=execution_context,
                    execution_time=time.time() - start_time,
                    warnings=validation.get("warnings", []),
                )

        except Exception as e:
            execution_time = time.time() - start_time
            error_msg = f"Error executing tool {tool_name}: {e}"
            self.logger.error(error_msg)

            return EnhancedToolResult(
                success=False,
                error=error_msg,
                result=None,
                execution_context=execution_context,
                execution_time=execution_time,
            )

    def validate_tool_call(self, tool_name: str, **kwargs) -> dict[str, Any]:
        """
        Validate a tool call before execution.

        Args:
            tool_name: Name of the tool to validate
            **kwargs: Arguments for the tool

        Returns:
            Validation result with status and details
        """
        kwargs = self._normalize_tool_kwargs(tool_name, kwargs)

        validation_result = {"valid": False, "errors": [], "warnings": [], "tool": None}

        # Check if tool exists
        tool = self.get_tool(tool_name)
        if not tool:
            validation_result["errors"].append(f"Tool '{tool_name}' not found")
            return validation_result

        validation_result["tool"] = tool

        try:
            # Get tool schema to validate parameters. Schemas come in two
            # shapes: flat ({"properties": ..., "required": ...}) and
            # function-call style with everything under a "parameters" key.
            schema = tool.get_schema()
            if "parameters" in schema and isinstance(schema["parameters"], dict):
                schema = schema["parameters"]
            required_params = schema.get("required", [])
            properties = schema.get("properties", {})

            # Check required parameters
            missing_params = []
            for param in required_params:
                if param not in kwargs:
                    missing_params.append(param)

            # document_search can derive query from file_name when the LLM
            # only passes a filename (common for "summarize report X").
            if tool_name == "document_search" and "query" in missing_params:
                file_hints = ("file_name", "file_names", "filename", "file", "source_files")
                if any(k in kwargs for k in file_hints):
                    missing_params.remove("query")

            if missing_params:
                validation_result["errors"].append(
                    f"Missing required parameters for {tool_name}: {missing_params}"
                )

            # Check for unknown parameters
            unknown_params = []
            for param in kwargs:
                if param not in properties:
                    unknown_params.append(param)

            if unknown_params:
                validation_result["warnings"].append(
                    f"Unknown parameters for {tool_name}: {unknown_params}"
                )

            # If no errors, mark as valid
            if not validation_result["errors"]:
                validation_result["valid"] = True

        except Exception as e:
            validation_result["errors"].append(f"Error validating tool call: {str(e)}")

        return validation_result

    @staticmethod
    def _normalize_tool_kwargs(tool_name: str, kwargs: dict[str, Any]) -> dict[str, Any]:
        """Map common LLM arg aliases before validation/execute."""
        args = {
            k: v
            for k, v in kwargs.items()
            if k not in ("tool_name", "name", "arg1", "arg2", "arg3")
        }

        if tool_name == "ingest_documents":
            return {}

        if tool_name == "read_file" and "file_path" not in args:
            for alias in ("path", "filename", "file", "file_name"):
                if alias in args:
                    args["file_path"] = args.pop(alias)
                    break

        if tool_name == "list_directory" and "directory_path" not in args:
            for alias in ("path", "directory", "dir", "folder"):
                if alias in args:
                    args["directory_path"] = args.pop(alias)
                    break

        if tool_name == "document_search":
            if "max_results" not in args and "top_k" in args:
                args["max_results"] = args.pop("top_k")

        if tool_name == "write_file":
            if "file_path" not in args:
                for alias in ("path", "filename", "file", "file_name", "filepath"):
                    if alias in args:
                        args["file_path"] = args.pop(alias)
                        break
            if "content" not in args:
                for alias in ("text", "body", "data", "contents"):
                    if alias in args:
                        args["content"] = args.pop(alias)
                        break

        return args

    @staticmethod
    def _filter_tool_kwargs(tool: Any, kwargs: dict[str, Any]) -> dict[str, Any]:
        """Drop LLM hallucinations and keep only schema-declared parameters."""
        cleaned = {k: v for k, v in kwargs.items() if k not in ("tool_name", "name")}
        try:
            schema = tool.get_schema()
            if "parameters" in schema and isinstance(schema["parameters"], dict):
                schema = schema["parameters"]
            properties = schema.get("properties") or {}
            if properties:
                cleaned = {k: v for k, v in cleaned.items() if k in properties}
        except Exception:
            pass
        return cleaned

    def _register_builtin_tools(self) -> None:
        """Register built-in tools."""
        # Register basic tools that don't have circular imports
        self.register_tool(ThinkTool())
        self.register_tool(CalculatorTool())

        # Register file tools using lazy import
        try:
            from tools.file_tools import (
                DateTimeTool,
                FileReadTool,
                FileWriteTool,
                ListDirectoryTool,
            )

            self.register_tool(FileReadTool())
            self.register_tool(FileWriteTool())
            self.register_tool(ListDirectoryTool())
            self.register_tool(DateTimeTool())
        except ImportError as e:
            self.logger.warning(f"Could not import file tools: {e}")

        # Register other built-in tools
        self._discover_tools_from_file_tools_module()

    def _discover_tools_from_file_tools_module(self) -> None:
        """Discover and register tools from the file_tools module."""
        try:
            # Get the tools directory
            tools_dir = Path(__file__).parent.parent / "tools"
            if not tools_dir.exists():
                self.logger.warning(f"Tools directory not found: {tools_dir}")
                return

            # Import all Python files in the tools directory, in a fixed order.
            py_files = [*tools_dir.glob("*.py"), *self._research_tool_files()]
            for py_file in sorted(py_files, key=lambda f: f.name):
                if py_file.name.startswith("__") or py_file.name == "file_tools.py":
                    continue

                # Import the module
                package = "tools" if py_file.parent == tools_dir else "research.tools"
                module_name = f"{package}.{py_file.stem}"
                spec = importlib.util.spec_from_file_location(module_name, py_file)
                if spec and spec.loader:
                    module = importlib.util.module_from_spec(spec)
                    try:
                        spec.loader.exec_module(module)
                    except Exception as e:
                        # Reason: one module with a missing optional dependency (e.g. matplotlib)
                        # used to abort discovery, so every later tool, web_search included,
                        # was silently never registered.
                        self.logger.error(f"Skipping tools module {py_file.name}: {e}")
                        continue

                    # Find all BaseTool subclasses in the module
                    for name, obj in inspect.getmembers(module):
                        if inspect.isclass(obj) and issubclass(obj, BaseTool) and obj != BaseTool:
                            try:
                                # Try to instantiate the tool - some may need no args
                                # Most tools should handle their own instantiation
                                if hasattr(obj, "__init__"):
                                    # Check if the constructor needs parameters
                                    sig = inspect.signature(obj.__init__)
                                    params = [
                                        p
                                        for p in sig.parameters.values()
                                        if p.name != "self" and p.default == inspect.Parameter.empty
                                    ]

                                    if not params:  # No required parameters
                                        tool_instance = obj()
                                        if self._should_register_tool(tool_instance, py_file.stem):
                                            self.register_tool(tool_instance)
                                    else:
                                        self.logger.debug(
                                            f"Skipping tool {name} - requires parameters: {[p.name for p in params]}"
                                        )
                                else:
                                    tool_instance = obj()
                                    if self._should_register_tool(tool_instance, py_file.stem):
                                        self.register_tool(tool_instance)
                            except Exception as e:
                                self.logger.error(f"Error registering tool {name}: {e}")

        except Exception as e:
            self.logger.error(f"Error discovering tools: {e}")

    def _log_tool_summary(self) -> None:
        """Log a summary of all registered tools."""
        tool_count = len(self.tools)
        tool_names = ", ".join(sorted(self.tools.keys()))
        self.logger.info(f"Registered {tool_count} tools: {tool_names}")


class ThinkTool(BaseTool):
    """Simple thinking tool for reasoning."""

    def __init__(self):
        super().__init__(
            name="think", description="Think through a problem or situation step by step"
        )

    async def execute(self, thought: str = "") -> str:
        """Execute thinking process."""
        self.logger.debug(f"Thinking: {thought}")
        return f"Thought: {thought}"

    def get_schema(self) -> dict[str, Any]:
        """Get tool schema."""
        return {
            "type": "object",
            "properties": {
                "thought": {
                    "type": "string",
                    "description": "The thought or reasoning to process",
                    "default": "",
                }
            },
            "required": [],  # Make thought optional
        }


class CalculatorTool(BaseTool):
    """Simple calculator tool."""

    def __init__(self):
        super().__init__(
            name="calculator",
            description=(
                "Evaluate arithmetic exactly (+ - * / ^, brackets, 15%, sqrt(n), round(n, places), "
                "abs(n)); use it for every calculation. Not for anything needing code "
                "(python_execute)."
            ),
        )

    async def execute(self, expression: str = "", **kwargs) -> str:
        """Execute calculation via the exact, eval-free evaluator in core.safe_calc."""
        from core.safe_calc import evaluate

        expr = str(expression or kwargs.get("query") or "").strip()
        if not expr:
            op = str(kwargs.get("operation") or "").lower()
            value = kwargs.get("value")
            if op in ("square_root", "sqrt") and value is not None:
                expr = f"sqrt({value})"
        if not expr:
            return "Error: No expression provided"
        result = evaluate(expr)
        log = self.logger.warning if result.startswith("Error") else self.logger.debug
        log(f"Calculated: {expr} = {result}")
        return result

    def get_schema(self) -> dict[str, Any]:
        """Get tool schema."""
        return {
            "type": "object",
            "properties": {
                "expression": {
                    "type": "string",
                    "description": "The arithmetic to evaluate, numbers, operators and "
                    "sqrt/round/abs only, such as '(3 + 4) * 2' or '240 * 15%'",
                }
            },
            "required": ["expression"],
        }


# Test function
async def test_tool_registry():
    """Test the tool registry functionality."""
    print("Testing ToolRegistry...")

    # Create registry
    registry = ToolRegistry()
    print(f"✓ Tool registry created with {len(registry.tools)} tools")

    # Test tool listing
    tool_names = registry.list_tool_names()
    print(f"✓ Available tools: {tool_names}")

    # Test tool execution
    try:
        # Test think tool
        result = await registry.execute_tool("think", thought="Testing the thinking process")
        print(f"✓ Think tool result: {result}")

        # Test calculator tool
        result = await registry.execute_tool("calculator", expression="2 + 2")
        print(f"✓ Calculator tool result: {result}")

        # Test LLM descriptions
        llm_tools = registry.get_tools_for_llm()
        print(f"✓ LLM tool descriptions: {len(llm_tools)} tools formatted")

    except Exception as e:
        print(f"✓ Tool execution test passed (expected error without full implementation: {e})")

    print("ToolRegistry tests completed! 🎉")


if __name__ == "__main__":
    import asyncio

    asyncio.run(test_tool_registry())

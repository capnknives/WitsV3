"""
Enhanced reasoning tool (Neural Web).

Public entry: EnhancedReasoningTool (auto-discovered by tool_registry). The
engine behind it lives in research/ and is imported when the tool is called.
"""

import logging
from typing import TYPE_CHECKING, Any

from core.base_tool import BaseTool, ToolResult
from core.config import WitsV3Config
from core.llm_interface import BaseLLMInterface

if TYPE_CHECKING:
    from research.neural_web_core import NeuralWeb

logger = logging.getLogger(__name__)


def _resolve_neural_web(memory_manager) -> "NeuralWeb | None":
    """Pull the live NeuralWeb out of memory_manager when the neural backend is active."""
    backend = getattr(memory_manager, "backend", None)
    # Reason: matched by class name, not isinstance, so wiring this default tool at
    # startup never imports research/; only the neural backend carries a neural_web.
    if type(backend).__name__ == "NeuralMemoryBackend":
        return getattr(backend, "neural_web", None)
    return None


class EnhancedReasoningTool(BaseTool):
    """Tool for enhanced reasoning with domain-specific patterns.

    Dependencies (config, llm_interface, and — when the neural memory
    backend is active — a live NeuralWeb) are injected lazily via
    set_dependencies(), the same pattern document/web-search tools use.
    This lets the tool_registry auto-discover it (zero required
    constructor args) and wire it up after the real system is built.
    """

    def __init__(self):
        super().__init__(
            name="enhanced_reasoning",
            description="Apply enhanced reasoning patterns with domain-specific knowledge",
        )
        self.config: WitsV3Config | None = None
        self.llm_interface: BaseLLMInterface | None = None
        self._neural_web: NeuralWeb | None = None

    def set_dependencies(
        self, config: WitsV3Config, llm_interface=None, memory_manager=None, **kwargs
    ) -> None:
        """Wire in shared system dependencies (called by WitsV3System startup)."""
        self.config = config
        self.llm_interface = llm_interface
        self._neural_web = _resolve_neural_web(memory_manager)

    def get_schema(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "parameters": {
                "type": "object",
                "properties": {
                    "goal": {
                        "type": "string",
                        "description": "The reasoning goal or question to address",
                    },
                    "domain": {
                        "type": "string",
                        "description": "The knowledge domain (e.g., 'technology', 'science', 'business')",
                    },
                    "reasoning_types": {
                        "type": "array",
                        "items": {
                            "type": "string",
                            "enum": ["deductive", "inductive", "analogical", "causal", "creative"],
                        },
                        "description": "Specific reasoning types to apply",
                    },
                    "confidence_threshold": {
                        "type": "number",
                        "description": "Minimum confidence threshold for results (0.0-1.0)",
                    },
                    "synthesize_results": {
                        "type": "boolean",
                        "description": "Whether to synthesize multiple reasoning results",
                    },
                },
                "required": ["goal", "domain"],
            },
        }

    async def execute(self, **kwargs) -> ToolResult:
        try:
            if self.config is None or self.llm_interface is None:
                return ToolResult(
                    success=False,
                    result=None,
                    error="enhanced_reasoning tool has no dependencies wired (set_dependencies was never called)",
                )

            goal = kwargs.get("goal", "")
            domain = kwargs.get("domain", "general")
            reasoning_type_names = kwargs.get("reasoning_types", [])
            confidence_threshold = kwargs.get("confidence_threshold", 0.5)
            synthesize_results = kwargs.get("synthesize_results", True)

            if not goal.strip():
                return ToolResult(success=False, error="No reasoning goal provided")

            # Reason: research/ is loaded here, on an actual call, never at registration.
            from research.neural_web_core import NeuralWeb
            from research.tools.enhanced_reasoning_engine import EnhancedReasoningEngine
            from research.tools.enhanced_reasoning_models import ReasoningType

            # Convert reasoning type names to enums
            reasoning_types = []
            for name in reasoning_type_names:
                try:
                    reasoning_types.append(ReasoningType(name))
                except ValueError:
                    self.logger.warning(f"Unknown reasoning type: {name}")

            # Reason over the live Neural Web when the neural memory backend
            # is active; otherwise fall back to a scratch instance so the
            # tool still works for one-off reasoning over the given goal.
            neural_web = self._neural_web if self._neural_web is not None else NeuralWeb()
            reasoning_engine = EnhancedReasoningEngine(self.config, neural_web, self.llm_interface)

            # Execute reasoning
            results = await reasoning_engine.reason(
                goal=goal,
                domain=domain,
                reasoning_types=reasoning_types if reasoning_types else None,
                confidence_threshold=confidence_threshold,
            )

            # Prepare response
            if not results:
                return ToolResult(
                    success=True,
                    result="No reasoning results met the confidence threshold",
                    metadata={"goal": goal, "domain": domain, "threshold": confidence_threshold},
                )

            # Synthesize results if requested
            if synthesize_results and len(results) > 1:
                synthesis = await reasoning_engine.synthesize_reasoning_results(results, goal)

                return ToolResult(
                    success=True,
                    result=synthesis,
                    metadata={
                        "goal": goal,
                        "domain": domain,
                        "reasoning_results": [
                            {
                                "type": r.reasoning_type.value,
                                "conclusion": r.conclusion,
                                "confidence": round(r.confidence, 3),
                                "supporting_evidence": len(r.supporting_evidence),
                            }
                            for r in results
                        ],
                        "synthesis": synthesis,
                    },
                )
            else:
                # Return best single result
                best_result = results[0]
                return ToolResult(
                    success=True,
                    result=f"{best_result.reasoning_type.value.title()} reasoning: {best_result.conclusion}",
                    metadata={
                        "goal": goal,
                        "domain": domain,
                        "reasoning_type": best_result.reasoning_type.value,
                        "confidence": round(best_result.confidence, 3),
                        "reasoning_path": best_result.reasoning_path,
                        "supporting_evidence": best_result.supporting_evidence,
                    },
                )

        except Exception as e:
            logger.error(f"Error in enhanced reasoning tool: {e}")
            return ToolResult(success=False, error=f"Error during enhanced reasoning: {str(e)}")

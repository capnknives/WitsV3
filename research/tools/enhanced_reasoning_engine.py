"""
Enhanced reasoning engine (Neural Web). Research code: the core reaches it only
through the enhanced_reasoning tool, which imports it when the tool is called.
"""

import logging

from core.config import WitsV3Config
from core.llm_interface import BaseLLMInterface, LLMMessage
from research.cross_domain_learning import CrossDomainLearning
from research.neural_web_core import NeuralWeb
from research.tools.enhanced_reasoning_models import (
    ReasoningContext,
    ReasoningResult,
    ReasoningType,
)
from research.tools.enhanced_reasoning_patterns import (
    AnalogicalReasoning,
    DeductiveReasoning,
    InductiveReasoning,
)


class EnhancedReasoningEngine:
    """Main engine for enhanced reasoning patterns."""

    def __init__(
        self,
        config: WitsV3Config,
        neural_web: NeuralWeb,
        llm_interface: BaseLLMInterface,
        cross_domain_learning: CrossDomainLearning | None = None,
    ):
        self.config = config
        self.neural_web = neural_web
        self.llm_interface = llm_interface
        self.cross_domain_learning = cross_domain_learning
        self.logger = logging.getLogger(__name__)

        # Initialize reasoning patterns
        self.reasoning_patterns = {
            ReasoningType.DEDUCTIVE: DeductiveReasoning(config, neural_web, llm_interface),
            ReasoningType.INDUCTIVE: InductiveReasoning(config, neural_web, llm_interface),
            ReasoningType.ANALOGICAL: AnalogicalReasoning(config, neural_web, llm_interface),
        }

    async def reason(
        self,
        goal: str,
        domain: str,
        reasoning_types: list[ReasoningType] | None = None,
        **kwargs,
    ) -> list[ReasoningResult]:
        """
        Execute enhanced reasoning using multiple patterns.

        Args:
            goal: The reasoning goal or question
            domain: The knowledge domain
            reasoning_types: Specific reasoning types to use (default: all available)
            **kwargs: Additional reasoning parameters

        Returns:
            List of reasoning results from different patterns
        """
        try:
            # Create reasoning context
            context = ReasoningContext(
                domain=domain,
                goal=goal,
                constraints=kwargs.get("constraints", []),
                available_concepts=kwargs.get("available_concepts", []),
                confidence_threshold=kwargs.get("confidence_threshold", 0.5),
                reasoning_depth=kwargs.get("reasoning_depth", 3),
            )

            # Determine which reasoning patterns to use
            if reasoning_types is None:
                reasoning_types = list(self.reasoning_patterns.keys())

            # Execute reasoning patterns
            results = []
            for reasoning_type in reasoning_types:
                if reasoning_type in self.reasoning_patterns:
                    try:
                        result = await self.reasoning_patterns[reasoning_type].reason(context)
                        if result.confidence >= context.confidence_threshold:
                            results.append(result)
                    except Exception as e:
                        self.logger.error(f"Error in {reasoning_type} reasoning: {e}")

            # Sort results by confidence
            results.sort(key=lambda x: x.confidence, reverse=True)

            self.logger.info(f"Completed reasoning with {len(results)} valid results")
            return results

        except Exception as e:
            self.logger.error(f"Error in enhanced reasoning: {e}")
            return []

    async def synthesize_reasoning_results(self, results: list[ReasoningResult], goal: str) -> str:
        """Synthesize multiple reasoning results into a unified conclusion."""
        if not results:
            return f"No valid reasoning results found for: {goal}"

        if len(results) == 1:
            return f"{results[0].reasoning_type.value.title()} reasoning: {results[0].conclusion}"

        try:
            prompt = f"""
            Synthesize these reasoning results into a unified conclusion:

            {chr(10).join(f"- {r.reasoning_type.value.title()}: {r.conclusion} (confidence: {r.confidence:.2f})" for r in results)}

            Goal: {goal}

            Provide a coherent synthesis that integrates the different reasoning approaches.
            """

            messages = [LLMMessage(role="user", content=prompt)]
            response = await self.llm_interface.generate_response(messages=messages)
            return response.content.strip()

        except Exception as e:
            self.logger.error(f"Error synthesizing reasoning results: {e}")
            return f"Multiple reasoning approaches suggest: {results[0].conclusion}"

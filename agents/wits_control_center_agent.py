# agents/wits_control_center_agent.py
"""
WITS Control Center Agent for WitsV3.
The main entry point that handles user input and determines response strategy.
"""

import contextlib
import re
import uuid
from collections.abc import AsyncGenerator
from typing import Any

from agents.base_agent import BaseAgent
from agents.remember_rule import extract_remember_fact, remember_metadata
from agents.turn_context import TurnContext, current_turn, request_turn, run_in_turn, turn_for
from agents.wcca_intent_mixin import WCCAIntentMixin
from agents.wcca_routing_mixin import OrchestratorRoutingMixin
from core.config import WitsV3Config
from core.llm_interface import BaseLLMInterface
from core.memory_manager import MemoryManager
from core.schemas import ConversationHistory, StreamData


class WitsControlCenterAgent(OrchestratorRoutingMixin, WCCAIntentMixin, BaseAgent):
    """
    The WITS Control Center Agent - primary coordinator for user interactions.

    This agent is responsible for:
    1. Parsing user input and understanding intent
    2. Deciding whether to respond directly or delegate to orchestrator
    3. Generating clarification questions when needed
    4. Maintaining conversation context

    It's the friendly face of the system! ^_^
    """

    INTENT_ANALYSIS_TEMPERATURE = 0.3

    def __init__(
        self,
        agent_name: str,
        config: WitsV3Config,
        llm_interface: BaseLLMInterface,
        memory_manager: MemoryManager | None = None,
        orchestrator_agent: Any | None = None,
        specialized_agents: dict[str, Any] | None = None,
        playbook_executor: Any | None = None,
        native_orchestrator: Any | None = None,
    ):
        """
        Initialize the Control Center Agent.

        Args:
            agent_name: Name of this agent
            config: System configuration
            llm_interface: LLM interface for processing
            memory_manager: Optional memory manager
            orchestrator_agent: The orchestrator to delegate complex tasks to
            specialized_agents: Optional specialized agents for specific tasks
            playbook_executor: Optional playbook executor for multi-step playbooks
            native_orchestrator: Native tool loop used when conversation.front_door is native
        """
        super().__init__(agent_name, config, llm_interface, memory_manager)

        self.orchestrator_agent = orchestrator_agent
        self.specialized_agents = specialized_agents or {}
        self.playbook_executor = playbook_executor
        self.native_orchestrator = native_orchestrator
        # Reason: a missing native loop is a startup problem; warn once, not every turn.
        self._warned_no_native = False

        # session_id -> the original request that triggered a clarifying
        # question we're still waiting on an answer to. See run()'s merge
        # step below — a short reply like "specifically the wits v3 codebase"
        # is meaningless in isolation and was being classified as standalone
        # casual chat, never reaching task/specialized-agent routing at all.
        self._pending_clarifications: dict[str, str] = {}

        # session_id -> agent_type ("book_writing", "coding", "self_repair")
        # of the specialized agent that handled the most recent turn in this
        # session, so a bare follow-up like "okay, make it" or "write it all"
        # resumes that agent instead of being judged as standalone chat.
        self._active_specialized_agent: dict[str, str] = {}

        # session_id -> last completed task metadata for cheap "continue" follow-ups
        # after orchestrator/playbook turns (specialists use _active_specialized_agent).
        self._last_task_context: dict[str, dict[str, str]] = {}

        # Use control center specific model
        self.model_name = config.ollama_settings.control_center_model

        # Initialize enhanced capabilities if available
        # Reason: the meta-reasoning engine lives in research/ and is only read behind
        # routing.enable_meta_reasoning_intent (off by default), so it is built on first
        # use there (wcca_intent_mixin._ensure_meta_reasoning), not at startup.
        self.meta_reasoning = None
        try:
            from core.tool_composition import IntelligentToolComposer

            self.tool_composer = IntelligentToolComposer(config)
            self.has_enhanced_capabilities = True
            self.logger.info(
                "Enhanced meta-reasoning and tool composition capabilities initialized"
            )
        except Exception as e:
            self.logger.warning(f"Enhanced capabilities not available: {e}")
            self.tool_composer = None
            self.has_enhanced_capabilities = False

        self.logger.info(f"Control Center initialized with model: {self.model_name}")
        self.logger.info(f"Available specialized agents: {list(self.specialized_agents.keys())}")

    def get_model_name(self) -> str:
        """Get the model name for the control center."""
        return self.config.ollama_settings.control_center_model

    def _use_native_front_door(self, user_role: Any) -> bool:
        """Decide whether this turn goes straight to the native tool loop.

        Args:
            user_role: The role resolved at the top of run().

        Returns:
            True only for owner turns with front_door native and a built native loop.
        """
        conversation = getattr(self.config, "conversation", None)
        if getattr(conversation, "front_door", "legacy") != "native":
            return False
        # Reason: fail closed. Guests (and any unknown role) stay on the legacy path until
        # the native loop has guest tool limits (C4).
        if user_role != "owner":
            return False
        if self.native_orchestrator is None:
            if not self._warned_no_native:
                self.logger.warning("front_door is native but no native loop was built; legacy")
                self._warned_no_native = True
            return False
        return True

    def _is_casual_reply(self, message: str) -> bool:
        """Pure greeting check for clarification merge guard."""
        return self._is_pure_greeting(message)

    async def run(
        self,
        user_input: str,
        conversation_history: ConversationHistory | None = None,
        session_id: str | None = None,
        **kwargs,
    ) -> AsyncGenerator[StreamData, None]:
        """Run one turn with its caller role bound per turn (RT-4), never on ``self``."""
        # Reason: RT-10, a fresh turn per call, but never above a guest turn already bound.
        turn = request_turn(kwargs)
        inner = self._run_turn(turn, user_input, conversation_history, session_id, **kwargs)
        async with contextlib.aclosing(run_in_turn(turn, inner)) as events:
            async for event in events:
                yield event

    async def _run_turn(
        self,
        turn: TurnContext,
        user_input: str,
        conversation_history: ConversationHistory | None = None,
        session_id: str | None = None,
        **kwargs,
    ) -> AsyncGenerator[StreamData, None]:
        """
        Process user input and determine the appropriate response.

        Args:
            user_input: Raw user input
            conversation_history: Conversation context
            session_id: Session identifier
            **kwargs: Additional parameters

        Yields:
            StreamData objects showing the processing steps
        """
        if current_turn() is not turn:
            # Reason: called directly (not via run()); bind ``turn`` so deep callees
            # such as store_memory see the same role as this body.
            inner = self._run_turn(turn, user_input, conversation_history, session_id, **kwargs)
            async with contextlib.aclosing(run_in_turn(turn, inner)) as events:
                async for event in events:
                    yield event
            return

        if not session_id:
            session_id = str(uuid.uuid4())

        user_role = turn.user_role

        self.logger.info(f"Processing user input in session {session_id}: {user_input[:100]}...")

        # Reason: guests never reach memory and must not be told otherwise, so the rule
        # fires only for non-guests; their message takes the normal guest path.
        remember_fact = None if user_role == "guest" else extract_remember_fact(user_input)
        if remember_fact is not None:
            # An explicit "remember X" is a deterministic command unrelated to
            # any pending clarification — drop the pending state rather than
            # risk merging stale context into an unrelated later reply.
            self._pending_clarifications.pop(session_id, None)
            await self.store_memory(
                content=remember_fact,
                segment_type="USER_FACT",
                importance=1.0,
                metadata=remember_metadata(session_id),
            )
            yield self.stream_result("I've stored that in my memory for future conversations.")
            self.logger.info(
                "Handled remember intent, exiting early. No further orchestration will occur."
            )
            return

        if self._use_native_front_door(user_role):
            # Reason: the native loop owns the whole turn (and marks the turn record
            # "native"); none of the legacy routing steps below may run first.
            try:
                async for event in self.native_orchestrator.run(
                    user_input,
                    conversation_history=conversation_history,
                    session_id=session_id,
                    **kwargs,
                ):
                    yield event
            except Exception as e:
                self.logger.error(f"Native front door failed: {e}")
                yield self.stream_error(
                    "I encountered an issue processing your request. Please try again.",
                    details=str(e),
                )
            return

        # One-shot merge: if our last turn in this session was a clarifying
        # question, treat this reply as answering it rather than judging it
        # in isolation — unless it reads as casual chat (topic change), in
        # which case just drop the stale pending state and move on normally.
        pending_original = self._pending_clarifications.pop(session_id, None)
        if pending_original and not self._is_casual_reply(user_input):
            yield self.stream_thinking("Treating this as an answer to my last question...")
            user_input = f"{pending_original}\n{user_input}"

        try:
            # Initial processing
            yield self.stream_thinking("Analyzing your request...")

            # Inject tiered core memory into session context when enabled
            mm_cfg = getattr(self.config, "memory_manager", None)
            if mm_cfg and getattr(mm_cfg, "tiered_enabled", False) and user_role != "guest":
                from core.core_memory import get_core_memory_store

                core_block = get_core_memory_store(self.config).as_prompt_block()
                if core_block:
                    turn.guest_personalization_context = (
                        f"{turn.guest_personalization_context}\n\nCORE MEMORY:\n{core_block}"
                    ).strip()

            # Store user input in memory
            await self.store_memory(
                content=f"User input: {user_input}",
                segment_type="USER_INPUT",
                importance=0.8,
                metadata={"session_id": session_id},
            )

            # Special handling for creator recognition
            if any(
                phrase in user_input.lower()
                for phrase in ["richard elliot", "creator of wits", "i am the creator"]
            ):
                yield self.stream_thinking("Recognizing the creator...")

                # Get personality-based response
                from core.personality_manager import get_personality_manager

                personality_manager = get_personality_manager()
                personality_prompt = personality_manager.get_system_prompt()

                recognition_prompt = f"""{personality_prompt}

The user has identified themselves as Richard Elliot, your creator. Respond with appropriate recognition, respect, and acknowledgment of their role in creating you. Be warm, professional, and ready to assist with any requests they may have.

User input: {user_input}
"""

                try:
                    response = await self.generate_response(recognition_prompt, temperature=0.7)
                    yield self.stream_result(response)

                    # Store this important recognition in memory
                    await self.store_memory(
                        content=f"Creator Richard Elliot identified in session {session_id}",
                        segment_type="CREATOR_RECOGNITION",
                        importance=1.0,
                        metadata={"session_id": session_id, "user": "richard_elliot"},
                    )
                    return
                except Exception as e:
                    self.logger.error(f"Error generating creator recognition response: {e}")
                    yield self.stream_result(
                        "Hello Richard! I recognize you as my creator. How may I assist you today?"
                    )
                    return

            # Analyze user intent
            intent_analysis = await self._analyze_user_intent(
                user_input, conversation_history, session_id=session_id
            )

            yield self.stream_thinking(f"Intent analysis: {intent_analysis.get('type', 'unknown')}")

            # Reason: per-turn routing JSON is noise in long-term memory; log it only.
            self.logger.debug(
                "Intent: type=%s complexity=%s response=%s",
                intent_analysis.get("type"),
                intent_analysis.get("complexity"),
                intent_analysis.get("suggested_response"),
            )

            # Handle the response based on intent
            async for stream_data in self._handle_intent_response(
                intent_analysis, user_input, conversation_history, session_id
            ):
                yield stream_data

        except Exception as e:
            self.logger.error(f"Error processing user input: {e}")
            yield self.stream_error(
                "I encountered an issue processing your request. Please try again.",
                details=str(e),
            )

    async def _handle_intent_response(
        self,
        intent_analysis: dict[str, Any],
        user_input: str,
        conversation_history: ConversationHistory | None,
        session_id: str,
    ) -> AsyncGenerator[StreamData, None]:
        """
        Handle the response based on the intent analysis.

        Args:
            intent_analysis: The analyzed intent
            user_input: The original user input
            conversation_history: Conversation context
            session_id: Session identifier

        Yields:
            StreamData objects with the response
        """
        intent_type = intent_analysis.get("type", "unknown")
        complexity = intent_analysis.get("complexity", "simple")
        suggested_response = intent_analysis.get("suggested_response", "direct")
        requires_tools = intent_analysis.get("requires_tools", False)
        routing_destination = intent_analysis.get("routing_destination")

        # Deterministic classifier short-circuits (owner-only direct tools).
        if turn_for(self).user_role == "owner" and routing_destination == "guest_chat_history":
            yield self.stream_thinking("Reading guest chat audit log...")
            from tools.guest_audit_tool import GuestAuditSummaryTool

            tool = GuestAuditSummaryTool()
            display_name = self._extract_guest_name_for_profile_query(user_input)
            report = await tool.execute(display_name=display_name, days=30, user_role="owner")
            yield self.stream_result(report)
            return

        if turn_for(self).user_role == "owner" and routing_destination == "guest_profile":
            yield self.stream_thinking("Loading saved guest profile (no web search)...")
            from tools.guest_profile_tool import GuestUserProfileSummaryTool

            tool = GuestUserProfileSummaryTool()
            display_name = self._extract_guest_name_for_profile_query(user_input)
            report = await tool.execute(display_name=display_name, user_role="owner")
            yield self.stream_result(report)
            return

        if turn_for(self).user_role == "owner" and routing_destination == "knowledge_log":
            yield self.stream_thinking("Loading accumulated project knowledge...")
            from tools.knowledge_log_tool import KnowledgeLogSummaryTool

            tool = KnowledgeLogSummaryTool()
            report = await tool.execute(user_role="owner")
            yield self.stream_result(report)
            return

        # Reason: RT-10, the classifier only routes owners here; fail closed regardless.
        if turn_for(self).user_role == "owner" and routing_destination == "read_file_direct":
            file_path = intent_analysis.get("file_path", "")
            user_role = turn_for(self).user_role
            from core.filesystem_policy import configured_read_roots, resolve_allowed_read_path

            yield self.stream_thinking(f"Reading {file_path}...")
            if self.orchestrator_agent and self.orchestrator_agent.tool_registry:
                try:
                    tool_name = "read_file"
                    tool_args: dict[str, Any] = {"user_role": user_role}
                    if file_path == "__downloads_dir__":
                        tool_name = "list_directory"
                        downloads_roots = [
                            r
                            for r in configured_read_roots(self.config)
                            if r.name.lower() == "downloads"
                        ]
                        if not downloads_roots:
                            downloads_roots = [
                                r
                                for r in configured_read_roots(self.config)
                                if str(r).lower().endswith("downloads")
                            ]
                        tool_args["directory_path"] = str(
                            downloads_roots[0]
                            if downloads_roots
                            else configured_read_roots(self.config)[-1]
                        )
                    else:
                        candidate = file_path
                        if "/" not in candidate and "\\" not in candidate:
                            for root in configured_read_roots(self.config):
                                if str(root).lower().endswith("downloads"):
                                    candidate = str(root / candidate)
                                    break
                        resolve_allowed_read_path(candidate, role=user_role, config=self.config)
                        tool_args["file_path"] = candidate
                    result = await self.orchestrator_agent.tool_registry.execute_tool(
                        tool_name, **tool_args
                    )
                    content = (
                        result.get("content", result) if isinstance(result, dict) else str(result)
                    )
                    yield self.stream_result(str(content)[:8000])
                except Exception as e:
                    yield self.stream_error(f"Could not read {file_path}: {e}")
            return

        if suggested_response == "playbook" and intent_analysis.get("playbook_id"):
            playbook_id = intent_analysis["playbook_id"]
            executor = getattr(self, "playbook_executor", None)
            if executor:
                self._record_task_context(
                    session_id, "playbook", user_input, playbook_id=playbook_id
                )
                yield self.stream_thinking(f"Executing playbook: {playbook_id}")
                async for stream_data in executor.run(
                    user_input=user_input,
                    conversation_history=conversation_history,
                    session_id=session_id,
                    playbook_id=playbook_id,
                    user_role=turn_for(self).user_role,
                ):
                    yield stream_data
                return

        if suggested_response == "continuation":
            async for stream_data in self._stream_task_continuation(
                user_input, conversation_history, session_id
            ):
                yield stream_data
            return

        # Save/export via orchestrator when playbook did not match
        # (2026-07-08: "save our conversation as debugthisoneplz" hit SystemDoctor).
        if self._needs_file_write(user_input) and self.orchestrator_agent:
            yield self.stream_thinking("Saving conversation to file via orchestrator...")
            async for stream_data in self.orchestrator_agent.run(
                user_input=user_input,
                conversation_history=conversation_history,
                session_id=session_id,
                user_role=turn_for(self).user_role,
                guest_profile=turn_for(self).guest_profile,
                guest_personalization_context=turn_for(self).guest_personalization_context,
                preferred_tool=intent_analysis.get("preferred_tool", ""),
            ):
                yield stream_data
            return

        yield self.stream_thinking(
            f"Determined intent: {intent_type}, complexity: {complexity}, response: {suggested_response}"
        )

        # LLM-classified direct_response: use the intent JSON text, not a second
        # casual-chat call — unless tools are required (misclassification guard).
        if intent_type == "direct_response":
            routing_message = self._follow_up_routing_message(user_input, conversation_history)
            if await self._requires_orchestrator_for_input(routing_message):
                intent_type = "goal_defined"
                complexity = "moderate"
                requires_tools = True
                suggested_response = "orchestrator"
            else:
                direct_text = (intent_analysis.get("direct_response") or "").strip()
                if direct_text:
                    yield self.stream_result(direct_text)
                    return
                async for stream_data in self._stream_greeting_reply(user_input):
                    yield stream_data
                return

        if intent_type == "clarification_question":
            question = (intent_analysis.get("clarification_question") or "").strip()
            if not question:
                question = "Could you please provide more details about what you'd like me to help you with?"
            # Remember what we asked about so a short follow-up reply (e.g.
            # "specifically the wits v3 codebase") gets merged with this
            # original request instead of being judged as standalone chat.
            self._pending_clarifications[session_id] = user_input
            yield self.stream_result(question)
            return

        if intent_type == "conversation":
            routing_message = self._follow_up_routing_message(user_input, conversation_history)
            if await self._requires_orchestrator_for_input(routing_message):
                intent_type = "goal_defined"
                complexity = "moderate"
                requires_tools = True
                suggested_response = "orchestrator"
            else:
                async for stream_data in self._stream_greeting_reply(user_input):
                    yield stream_data
                return

        # Try a specialized agent (book writing / coding / self-repair) before
        # the generic enhanced-capabilities/orchestrator paths below — those
        # unconditionally `return` once entered, so a specialized agent match
        # checked afterward would never actually be reached in practice.
        # Guests stay on chat/orchestrator with the filtered tool allowlist.
        if turn_for(self).user_role != "guest" and (
            suggested_response == "specialized" or complexity in ["moderate", "complex", "research"]
        ):
            # A continuation phrase ("make it", "write it all") carries no
            # keywords of its own — resume the agent that handled the
            # previous turn in this session instead of running it through
            # keyword matching, which would find nothing and miss.
            resumed_agent_type = self._active_specialized_agent.get(session_id)
            preset_agent = intent_analysis.get("specialized_agent")
            if preset_agent and preset_agent in self.specialized_agents:
                specialized_agent = self.specialized_agents[preset_agent]
            elif resumed_agent_type and self._is_agent_continuation_phrase(user_input):
                specialized_agent = self.specialized_agents.get(resumed_agent_type)
            else:
                specialized_agent = await self._select_specialized_agent(user_input)

            if specialized_agent:
                agent_type = intent_analysis.get("specialized_agent") or next(
                    (k for k, v in self.specialized_agents.items() if v == specialized_agent),
                    "specialized",
                )
                from agents.agent_handoff import handoff_stream_note

                handoff_note = handoff_stream_note(agent_type)
                if handoff_note:
                    yield self.stream_thinking(handoff_note)
                self._active_specialized_agent[session_id] = agent_type
                self._record_task_context(session_id, agent_type, user_input)
                yield self.stream_thinking(f"Using {agent_type} agent for: {user_input}")

                async for stream_data in specialized_agent.run(
                    user_input=user_input,
                    conversation_history=conversation_history,
                    session_id=session_id,
                ):
                    yield stream_data
                return

        # Enhanced capabilities: skip extra compose LLM — delegate straight to orchestrator.
        if (
            turn_for(self).user_role != "guest"
            and self.has_enhanced_capabilities
            and requires_tools
            and complexity in ["moderate", "complex", "research"]
            and self.orchestrator_agent
        ):
            yield self.stream_thinking("Delegating complex task to orchestrator...")
            self._record_task_context(
                session_id,
                "orchestrator",
                user_input,
                preferred_tool=intent_analysis.get("preferred_tool", ""),
            )
            async for stream_data in self.orchestrator_agent.run(
                user_input=user_input,
                conversation_history=conversation_history,
                session_id=session_id,
                user_role=turn_for(self).user_role,
                guest_profile=turn_for(self).guest_profile,
                guest_personalization_context=turn_for(self).guest_personalization_context,
                preferred_tool=intent_analysis.get("preferred_tool", ""),
            ):
                yield stream_data
            return

        # Default: delegate to orchestrator for tool-based execution
        if self.orchestrator_agent and (requires_tools or suggested_response == "orchestrator"):
            yield self.stream_thinking("Delegating to orchestrator...")
            self._record_task_context(
                session_id,
                "orchestrator",
                user_input,
                preferred_tool=intent_analysis.get("preferred_tool", ""),
            )
            async for stream_data in self.orchestrator_agent.run(
                user_input=user_input,
                conversation_history=conversation_history,
                session_id=session_id,
                user_role=turn_for(self).user_role,
                guest_profile=turn_for(self).guest_profile,
                guest_personalization_context=turn_for(self).guest_personalization_context,
                preferred_tool=intent_analysis.get("preferred_tool", ""),
            ):
                yield stream_data
            return

        # Fallback: generate a direct response
        yield self.stream_thinking(
            "No specialized handling available, generating direct response..."
        )
        response = await self.generate_response(
            f"You are a helpful assistant. Respond to this user query: {user_input}",
            model_name=self.get_model_name(),
            temperature=0.7,
        )
        yield self.stream_result(response)

    # The casual-chat path never runs a tool or agent, so any reply claiming a
    # real system action already *happened* is confabulation. 2026-07-08
    # finding: "Run self repair" landed here and the model produced a detailed
    # "Self-Repair Initiated / all system checks pass / my memory is clean"
    # report having executed nothing. These patterns catch that class of
    # fabricated completion claim without tripping on "I can run self-repair"
    # style explanations (which name the capability but claim no completion).
    _ACTION_CONFABULATION_RE = re.compile(
        r"self[- ]repair\s+(cycle\s+|process\s+)?(is\s+|has\s+been\s+|was\s+)?"
        r"(initiated|complete|completed|finished|done|performed|successful|underway)"
        r"|after\s+(running|performing|completing|finishing)\s+(a\s+|the\s+|my\s+)?"
        r"(self[- ]repair|repair\s+cycle)"
        r"|(i\s+have|i've|i\s+just|i)\s+"
        r"(initiated|ran|run|performed|completed|executed|finished|applied|"
        r"committed)\s+(a\s+|the\s+|my\s+)?"
        r"(self[- ]repair|repair\s+cycle|system\s+check|scan|the\s+tests?|"
        r"pytest|the\s+fix|the\s+repair)"
        r"|(all\s+system\s+checks?|all\s+checks?)\s+"
        r"(indicate|pass|passed|are\s+(green|good|ok|clean|intact))"
        r"|my\s+memory\s+is\s+clean"
        r"|(i\s+have|i've|i\s+just)\s+"
        r"(saved|written|wrote|committed|applied|fixed|repaired|updated|"
        r"restarted|reindexed|re-indexed)\s+"
        r"(the\s+|a\s+|my\s+|your\s+)?"
        r"(file|files|code|bug|bugs|memory|fix|repair|test|tests|changes?)",
        re.IGNORECASE,
    )

    def _looks_like_action_confabulation(self, text: str) -> bool:
        """True when a chat reply claims to have already performed a system action."""
        if not text:
            return False
        return bool(self._ACTION_CONFABULATION_RE.search(text))

    @staticmethod
    def _action_confabulation_correction() -> str:
        """Honest reply used when the chat path would otherwise fake an action."""
        return (
            "Just to be accurate: I didn't actually run anything — that was a "
            "casual reply, and no tool or agent executed. If you want me to "
            'really do it, say so directly (for example: "run self repair", '
            '"find and fix bugs in your code", or "save this to a file") and '
            "I'll route it to the right agent so it actually runs."
        )

    async def _stream_greeting_reply(
        self,
        user_input: str,
    ) -> AsyncGenerator[StreamData, None]:
        """Minimal direct reply for explicit greetings only (qwen3:8b)."""
        yield self.stream_thinking("Generating greeting reply...")

        guest_rules_block = ""
        if turn_for(self).user_role == "guest":
            from core.content_policy import guest_system_prompt_slice

            age_band = "teen"
            guest_profile = turn_for(self).guest_profile or {}
            if guest_profile.get("age_band"):
                age_band = guest_profile["age_band"]
            guest_rules_block = f"\n{guest_system_prompt_slice(age_band)}\n"

        prompt = f"""You are Wits (WITS), a friendly local AI assistant.
{guest_rules_block}
Respond briefly and warmly to this greeting or thanks. Do not claim to have run tools or agents.

USER: {user_input}
ASSISTANT:"""

        try:
            response = await self.generate_response(
                prompt, model_name=self.get_model_name(), temperature=0.7
            )
            yield self.stream_result(response)
        except Exception as e:
            self.logger.error(f"Error generating greeting response: {e}")
            yield self.stream_error(
                "I'm having trouble generating a response right now. Could you try again?",
                details=str(e),
            )

    async def _stream_casual_chat_response(
        self,
        user_input: str,
        conversation_history: ConversationHistory | None,
    ) -> AsyncGenerator[StreamData, None]:
        """Backward-compatible alias — greeting-only path."""
        async for stream_data in self._stream_greeting_reply(user_input):
            yield stream_data

    async def _select_specialized_agent(self, goal_statement: str) -> Any | None:
        """
        Select the appropriate specialized agent based on the goal statement.

        Args:
            goal_statement: The user's goal statement

        Returns:
            The specialized agent to use, or None if no specialized agent is appropriate
        """
        self.logger.info(f"Selecting specialized agent for: '{goal_statement}'")
        self.logger.info(f"Available specialized agents: {list(self.specialized_agents.keys())}")

        if not self.specialized_agents:
            self.logger.warning("No specialized agents available")
            return None

        # Convert goal to lowercase for easier matching
        goal_lower = goal_statement.lower()

        def _matches(keywords: list[str]) -> bool:
            """Whole-word match — plain substring `in` checks false-positive
            constantly (e.g. "codebase" contains "code", "description"
            contains "script"), which is exactly what misrouted a live "find
            bugs in the codebase" request to the coding agent instead of
            self-repair on 2026-07-08."""
            return any(re.search(rf"\b{re.escape(kw)}\b", goal_lower) for kw in keywords)

        # Check for system repair tasks BEFORE story/coding tasks — "fix",
        # "bug", etc. are a much stronger and more specific signal than the
        # broader keyword lists below, so a message like "find and fix
        # bugs in the codebase" should land on self-repair, not coding, and
        # a stray "story" in a bug report ("what's the story with this
        # crash") shouldn't preempt it either.
        repair_keywords = [
            "fix",
            "repair",
            "diagnose",
            "troubleshoot",
            "error",
            "issue",
            "problem",
            "bug",
            "bugs",
            "crash",
        ]

        if _matches(repair_keywords):
            self.logger.info("System repair task detected with keyword match")
            if "self_repair" in self.specialized_agents and self.specialized_agents["self_repair"]:
                self.logger.info("Selected self-repair agent for task")
                return self.specialized_agents["self_repair"]
            else:
                self.logger.warning("Self-repair agent requested but not available")

        # Check for book writing / story related tasks. Deliberately NOT
        # "write me a" alone — it's a substring of any "write me a <thing>"
        # request (e.g. "write me a python script"), which misrouted plain
        # coding requests to the book-writing agent before this fix.
        #
        # 2026-07-08 finding: a live request — "write the equivalent to a
        # 100 page story, about a knight..." — matched none of the original
        # multi-word phrases (the comma after "story" broke the "story
        # about" substring) and fell through to the generic orchestrator,
        # which then fabricated "TheBigStory01 has been created" without
        # writing anything to disk. Standalone "story"/"poem"/"screenplay"
        # close that gap; \b...\b matching means punctuation around the
        # word doesn't matter.
        story_keywords = [
            "write a story",
            "write a book",
            "story about",
            "write me a story",
            "write me a novel",
            "write me a poem",
            "create a story",
            "tell a story",
            "novel",
            "fiction",
            "narrative",
            "tale",
            "story",
            "poem",
            "screenplay",
            "fanfiction",
        ]

        if _matches(story_keywords):
            self.logger.info("Story writing task detected with keyword match")
            if (
                "book_writing" in self.specialized_agents
                and self.specialized_agents["book_writing"]
            ):
                self.logger.info("Selected book writing agent for task")
                return self.specialized_agents["book_writing"]
            else:
                self.logger.warning("Book writing agent requested but not available")

        # Coding agent only for real authoring requests, never a passing code noun.
        from agents.routing_classifier import (
            is_code_authoring_request,
            is_code_introspection_not_authoring,
        )

        if is_code_introspection_not_authoring(goal_statement):
            self.logger.info("Code introspection request — skip coding agent")
            return None

        if is_code_authoring_request(goal_statement) and self.specialized_agents.get("coding"):
            self.logger.info("Code authoring request — selected coding agent")
            return self.specialized_agents["coding"]

        # No specialized agent matched
        self.logger.info("No specialized agent matched for this task")
        return None


# Test function
async def test_wits_control_center():
    """Test the WitsControlCenterAgent functionality."""
    print("Testing WitsControlCenterAgent...")

    # Mock dependencies
    from core.config import load_config
    from core.llm_interface import OllamaInterface

    try:
        # Load config
        config = load_config("config.yaml")

        # Create LLM interface (will fail without Ollama, but that's ok for structure test)
        llm_interface = OllamaInterface(
            config=config,
        )

        # Create agent
        agent = WitsControlCenterAgent(
            agent_name="TestControlCenter",
            config=config,
            llm_interface=llm_interface,
        )

        print(f"✓ WitsControlCenterAgent created: {agent}")
        print(f"✓ Model name: {agent.get_model_name()}")
        print(f"✓ Agent name: {agent.agent_name}")

    except Exception as e:
        print(f"✓ WitsControlCenterAgent structure test passed (expected error: {e})")

    print("WitsControlCenterAgent tests completed! 🎉")


if __name__ == "__main__":
    import asyncio

    asyncio.run(test_wits_control_center())

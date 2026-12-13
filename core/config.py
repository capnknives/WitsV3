"""
Configuration management for WitsV3 system
"""

import os
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

from .data_tiers import DataTierSettings
from .provider_settings import ProviderSettings

try:
    from dotenv import load_dotenv

    load_dotenv()  # Load .env from the working directory, if present
except ImportError:
    pass


class OllamaSettings(BaseModel):
    url: str = Field(default="http://localhost:11434")
    default_model: str = Field(default="qwen3:8b")
    control_center_model: str = Field(default="qwen3:8b")
    orchestrator_model: str = Field(default="qwen3:8b")
    embedding_model: str = Field(default="nomic-embed-text")
    request_timeout: int = Field(default=120)
    retry_attempts: int = Field(
        default=3, description="Number of retry attempts for failed requests"
    )
    retry_delay: float = Field(default=1.0, description="Delay between retry attempts in seconds")
    exponential_backoff: bool = Field(
        default=True, description="Use exponential backoff for retries"
    )

    # Serving settings: keep the model resident and the prompt prefix cacheable.
    keep_alive: str = Field(
        default="30m", description="How long Ollama keeps a model loaded after a request"
    )
    think: bool = Field(
        default=False, description="Ask thinking-capable models to think (others never get it)"
    )
    embedding_on_cpu: bool = Field(
        default=True, description="Run embeddings on CPU so they do not evict the chat model"
    )
    num_ctx: int = Field(
        default=8192,
        gt=0,
        description="Context window sent with every chat call; Ollama's own default is far "
        "smaller and silently truncates long prompts",
    )

    # Model fallback configuration
    fallback_models: list[str] = Field(
        default=["qwen3:8b", "qwen2.5-coder:7b"],
        description="Fallback models in order of preference",
    )
    enable_model_fallback: bool = Field(
        default=True, description="Enable automatic fallback to alternative models"
    )
    model_failure_threshold: int = Field(
        default=3, description="Number of consecutive failures before switching models"
    )
    model_timeout: int = Field(
        default=300, description="Timeout for individual model operations in seconds"
    )

    # Model health monitoring
    health_check_interval: int = Field(
        default=60, description="Interval for model health checks in seconds"
    )
    enable_health_monitoring: bool = Field(
        default=True, description="Enable continuous model health monitoring"
    )
    quarantine_duration: int = Field(
        default=300, description="Time to quarantine failed models in seconds"
    )


class LLMInterfaceSettings(BaseModel):
    default_provider: str = Field(default="ollama")
    timeout_seconds: int = Field(default=120)
    streaming_enabled: bool = Field(default=True)


class BookWritingAgentSettings(BaseModel):
    """Generation bounds for the book-writing agent's chapter-by-chapter
    writing loop. `max_tokens` is what actually keeps a single chapter call
    from being truncated by the model's context window — previously this
    lived only as an unwired `agents.book_writing_agent.*` YAML block that
    Pydantic silently dropped (nested unknown keys under `agents:` vanish)."""

    model: str | None = Field(
        default=None, description="Model override for chapter generation (falls back to default)"
    )
    temperature: float = Field(default=0.8, ge=0.0, le=2.0)
    max_tokens: int = Field(
        default=1600,
        gt=0,
        description="Max tokens per chapter-generation call — must comfortably cover a "
        "real novella-length chapter (~2,000-3,500 words, i.e. ~2,800-4,900 tokens) or "
        "chapters come out short",
    )
    num_ctx: int = Field(
        default=8192,
        gt=0,
        description="Ollama context-window override for chapter generation. Ollama's own "
        "runtime default is much smaller than most models' trained context length "
        "(often 2k-4k tokens) regardless of max_tokens, and silently truncates a large "
        "world-bible + continuity + outline prompt combined with a long completion "
        "unless this is set explicitly.",
    )

    class Config:
        validate_assignment = True


class AgentSettings(BaseModel):
    default_temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    max_iterations: int = Field(default=15, gt=0)
    history_window: int = Field(
        default=20,
        ge=2,
        le=100,
        description="How many recent conversation messages are included in the prompt",
    )
    book_writing_agent: BookWritingAgentSettings = Field(default_factory=BookWritingAgentSettings)

    class Config:
        validate_assignment = True


class OrchestratorSettings(BaseModel):
    """Orchestrator loop configuration (ReAct vs native tool calling)."""

    tool_calling_mode: str = Field(
        default="json_react",
        description="json_react (default) or ollama_native (pilot)",
    )
    prompt_rules_path: str = Field(default="config/orchestrator_prompt.yaml")
    history_turns: int = Field(default=5, ge=1, le=20)
    observation_window: int = Field(default=5, ge=1, le=20)
    document_inventory_limit: int = Field(default=5000, gt=0)

    class Config:
        validate_assignment = True


class NeuralWebSettings(BaseModel):
    activation_threshold: float = Field(default=0.3, ge=0.0, le=1.0)
    decay_rate: float = Field(default=0.1, ge=0.0, le=1.0)
    auto_connect: bool = Field(default=True)
    reasoning_patterns: list[str] = Field(
        default=["modus_ponens", "analogy", "chain", "contradiction"]
    )
    max_concept_connections: int = Field(default=50, gt=0)
    connection_strength_threshold: float = Field(default=0.2, ge=0.0, le=1.0)
    # Cross-domain learning settings
    enable_cross_domain_learning: bool = Field(
        default=True, description="Enable cross-domain learning capabilities"
    )
    cross_domain_similarity_threshold: float = Field(
        default=0.7,
        ge=0.0,
        le=1.0,
        description="Minimum similarity threshold for cross-domain connections",
    )
    max_cross_domain_connections: int = Field(
        default=10, gt=0, description="Maximum number of connections across domains per concept"
    )
    domain_classification_confidence: float = Field(
        default=0.6, ge=0.0, le=1.0, description="Confidence threshold for domain classification"
    )


class RuntimePathsSettings(BaseModel):
    """Mutable runtime data root (memory, logs, RAG drop folder, exports, …)."""

    root: str = Field(
        default="var",
        description="Top-level directory for all runtime/personal data (subdirs: data, user_files, exports, logs, workspace, cache, sessions)",
    )


class MemoryManagerSettings(BaseModel):
    # sqlite (default), faiss_cpu, faiss_gpu, basic, neural. "sqlite" keeps records and
    # vectors in one file; if the sqlite-vec extension cannot load it falls back to faiss.
    backend: str = Field(default="sqlite")
    sqlite_path: str = Field(
        default="var/data/wits_memory.sqlite3",
        description="SQLite file for memory records and their vectors",
    )
    sessions_sqlite_path: str = Field(
        default="var/data/wits_sessions.sqlite3",
        description="SQLite file for chat sessions (used when backend is sqlite)",
    )
    memory_file_path: str = Field(default="var/data/wits_memory.json")
    faiss_index_path: str = Field(default="var/data/wits_faiss_index.bin")
    neural_web_path: str = Field(default="var/data/neural_web.json")
    vector_dim: int = Field(default=768)  # nomic-embed-text embedding dimension
    max_results_per_search: int = Field(default=5)
    pruning_interval_seconds: int = Field(default=3600)
    max_memory_segments: int = Field(default=10000)
    max_embedding_chars: int = Field(
        default=6000,
        gt=0,
        description="Max characters sent to the embedding model (nomic-embed-text limit)",
    )
    tiered_enabled: bool = Field(
        default=True,
        description="Enable core memory block + archival FAISS tiering",
    )
    core_max_tokens: int = Field(
        default=2048,
        gt=0,
        description="Max tokens for always-in-prompt core memory block",
    )

    # Enhanced pruning settings
    enable_auto_pruning: bool = Field(default=True, description="Enable automatic memory pruning")
    max_memory_size_mb: int = Field(
        default=50, gt=0, description="Maximum memory size in MB before pruning"
    )
    pruning_threshold: float = Field(
        default=0.8, ge=0.0, le=1.0, description="Size threshold (as fraction) to trigger pruning"
    )
    pruning_strategy: str = Field(
        default="hybrid", description="Pruning strategy: oldest_first, least_relevant, or hybrid"
    )

    neural_web_settings: NeuralWebSettings = Field(default_factory=NeuralWebSettings)


class PIIRedactionSettings(BaseModel):
    enabled: bool = Field(default=True, description="Enable PII redaction layer")
    redact_before_store: bool = Field(
        default=True, description="Redact PII before persisting memory segments"
    )
    redact_owner: bool = Field(
        default=False, description="Also redact owner-visible content (default: guests only)"
    )
    patterns: list[str] = Field(
        default_factory=list,
        description="Extra regex patterns for PII detection",
    )


class FolderSettings(BaseModel):
    base: str = Field(
        default="var/wits_files",
        description=(
            "The one folder WITS works in. Relative paths resolve under the runtime root; "
            "absolute paths (for example D:\\WITS) are used as given. inbox, documents, "
            "outbox and projects are created inside it at start-up."
        ),
    )


class SecuritySettings(BaseModel):
    offline_mode: bool = Field(
        default=False,
        description="Air-gap mode: block web_search and MCP registry/connect egress",
    )
    untrusted_write_gate: bool = Field(
        default=True,
        description=(
            "After a turn reads web, document, file, memory or MCP content, only read-only "
            "tools may run for the rest of that turn (core/untrusted_content.py). False "
            "turns the gate off."
        ),
    )
    filesystem_read_roots: list[str] = Field(
        default_factory=list,
        description=(
            "Extra read-only directories for owner sessions. The project root and the "
            "folders.base subfolders are always readable; nothing else is by default."
        ),
    )
    document_ingest_roots: list[str] = Field(
        default_factory=list,
        description="Additional folders ingest_documents scans besides inbox and documents",
    )
    sandbox_mode: str = Field(
        default="off",
        description="off | subprocess | docker — optional execution boundary",
    )
    # Reason: off/subprocess run snippets as a host process that can read and write the
    # user's files; python_execute refuses those modes unless the owner opts in here.
    python_execution_allow_unsandboxed: bool = Field(
        default=False,
        description="Let python_execute run code directly on this computer (sandbox_mode off/subprocess)",
    )
    sandbox_image: str = Field(
        default="witsv3-sandbox",
        description="Docker image for sandbox_mode=docker",
    )
    pii_redaction: PIIRedactionSettings = Field(default_factory=PIIRedactionSettings)
    python_execution_network_access: bool = Field(
        default=False, description="Allow network access in Python execution tool"
    )
    python_execution_subprocess_access: bool = Field(
        default=False, description="Allow subprocess execution in Python execution tool"
    )
    authorized_network_override_user: str = Field(
        default="richard_elliot", description="Only this user can override network restrictions"
    )
    ethics_system_enabled: bool = Field(default=True, description="Enable ethics overlay system")
    ethics_override_authorized_user: str = Field(
        default="richard_elliot", description="Only this user can disable ethics during testing"
    )
    auth_token_hash: str = Field(
        default="", description="SHA256 hash of authorization token for secure operations"
    )
    require_auth_for_network_control: bool = Field(
        default=True, description="Require authentication token for network control"
    )
    require_auth_for_ethics_override: bool = Field(
        default=True, description="Require authentication token for ethics override"
    )


class ToolSystemSettings(BaseModel):
    enable_mcp_tools: bool = Field(default=True)
    mcp_connect_on_startup: bool = Field(
        default=False,
        description="Connect to external MCP servers during startup (slows boot when servers are unavailable)",
    )
    mcp_tool_definitions_path: str = Field(default="var/data/mcp_tools.json")
    mcp_registry_url: str = Field(
        default="https://registry.modelcontextprotocol.io",
        description="Official MCP registry used by the discover/search feature",
    )
    # langchain_bridge_enabled: bool = Field(default=False) # Placeholder


class CLISettings(BaseModel):
    show_thoughts: bool = Field(default=True)
    show_tool_calls: bool = Field(default=True)


class GuestAccessSettings(BaseModel):
    """Family-tester / guest access on the LAN (see guest-tester-access roadmap)."""

    enabled: bool = Field(
        default=False,
        description="Allow guests with WITSV3_GUEST_INVITE (requires invite + signing secret)",
    )
    allow_lan_only: bool = Field(
        default=True, description="Reject guest registration from non-RFC1918 / non-loopback IPs"
    )
    token_ttl_hours: int = Field(
        default=720, gt=0, description="Guest session token lifetime in hours"
    )
    max_message_rate_per_minute: int = Field(
        default=20, gt=0, description="Per-device chat rate limit for guests"
    )
    allow_document_search: bool = Field(
        default=False, description="Let guests use document_search on owner-ingested docs"
    )
    audit_chat: bool = Field(
        default=True,
        description="Append guest turns to var/data/guest_audit/<guest_id>/YYYY-MM-DD.jsonl",
    )
    content_policy_enabled: bool = Field(
        default=True, description="Block inappropriate guest input/output (family-friendly)"
    )
    default_guest_age_band: str = Field(
        default="teen",
        description="Age tier assigned to new /join guests (owner can change later). Guests cannot self-promote.",
    )
    adult_allow_document_search: bool = Field(
        default=True,
        description="Owner-assigned adult guests may use document_search on ingested docs",
    )
    profile_llm_extraction: bool = Field(
        default=True,
        description="Use a small local LLM to extract interests/facts into guest user profiles",
    )


class WorkspacePushSettings(BaseModel):
    """Owner push notifications for workspace approvals (the ntfy topic lives in .env)."""

    provider: Literal["none", "ntfy"] = Field(default="none", description="none or ntfy")
    ntfy_url: str = Field(
        default="https://ntfy.sh",
        description="ntfy server URL; the topic is a secret: WITSV3_NTFY_TOPIC in .env",
    )


class WorkspaceSettings(BaseModel):
    """Shared agent workspace (contract: docs/architecture/workspace-contracts.md section 9)."""

    enabled: bool = Field(
        default=False,
        description="Mount the workspace gateway; requires WITSV3_WEB_TOKEN to be set",
    )
    db_path: str = Field(
        default="var/data/workspace.db",
        description="SQLite file; relative paths resolve from the project root",
    )
    lease_minutes: int = Field(default=30, gt=0, description="Task claim lease length")
    approval_ttl_minutes: int = Field(default=1440, gt=0, description="Approval expiry")
    allowed_hosts: list[str] = Field(
        default_factory=lambda: ["localhost", "127.0.0.1"],
        description="Hostnames the /mcp endpoint answers to (add the tailnet name)",
    )
    push: WorkspacePushSettings = Field(default_factory=WorkspacePushSettings)


class TurnMetricsSettings(BaseModel):
    """Per-turn timing log (core/turn_metrics.py)."""

    enabled: bool = Field(default=True, description="Append one JSON line per turn")
    retention_days: int = Field(default=30, gt=0, description="Delete older day files")


class ToolTierSettings(BaseModel):
    """Which tools the native loop sends (``always``) or refuses (``owner_approval``).

    Every other registered tool is in the lookup tier: found with find_tools, run with
    use_tool (agents/tool_tiers.py).
    """

    always: list[str] = Field(
        default_factory=lambda: [
            "read_file",
            "list_directory",
            "write_file",
            "datetime",
            "calculator",
            "web_search",
            "document_search",
            "search_archival_memory",
            "read_conversation_history",
            "knowledge_log_add_fact",
            "apply_code_fix",
            "diagnose_log_errors",
            "run_test_suite",
            "python_execute",
            "write_long_text",
            "load_skill",
            "find_tools",
            "use_tool",
        ],
        description="Tools sent with full schema every round",
    )
    owner_approval: list[str] = Field(
        default_factory=lambda: [
            "restart_app",
            "network_control",
            "guest_set_age_band",
            "ask_claude",
        ],
        description="Tools refused on the native path until approval cards exist; "
        "restart_app, network_control, guest_set_age_band and ask_claude always are",
    )


class LongWritingSettings(BaseModel):
    """Limits for write_long_text (tools/long_writing_tool.py)."""

    max_seconds: int = Field(default=600, gt=0, description="Time limit for one whole piece")
    max_sections: int = Field(default=14, gt=0, le=14, description="Most sections per piece")
    min_words: int = Field(
        default=600,
        gt=0,
        description="Shortest length a message must name for the native loop to offer "
        "write_long_text (core/long_writing_request.py); a long-form piece the owner asks to "
        "save is offered whatever its length",
    )


class ThinkEscalationSettings(BaseModel):
    """When the native loop turns thinking on for a turn (agents/native_escalation.py)."""

    enabled: bool = Field(
        default=True,
        description="Turn thinking on after failed tool rounds, or when a message starts "
        "with /think; false leaves thinking at ollama_settings.think for every call",
    )
    after_failed_rounds: int = Field(
        default=2,
        gt=0,
        description="Tool rounds with no successful call before thinking is turned on "
        "for the rest of the turn",
    )


class ConversationSettings(BaseModel):
    """Front door choice and per-turn limits for the native tool loop (core/tool_call_guard.py)."""

    front_door: Literal["legacy", "native"] = Field(
        default="native",
        description="Owner turns go to the native tool loop ('native', the default since "
        "December 8, 2026) or the intent router ('legacy'). Guests always use the router.",
    )

    model: str | None = Field(
        default=None,
        description="The one model the native loop uses; unset falls back to "
        "ollama_settings.orchestrator_model, then default_model. Routing is never used.",
    )
    max_steps: int = Field(default=8, gt=0, description="Model rounds per turn")
    max_identical_calls: int = Field(
        default=2, gt=0, description="Runs allowed for one identical tool call per turn"
    )
    max_schema_retries: int = Field(
        default=1, ge=0, description="Retries per tool after a schema failure"
    )
    provider: str | None = Field(
        default=None,
        description="Name of an entry under providers: that serves the native loop instead "
        "of Ollama. Unset (the default) keeps every call on Ollama.",
    )
    tools: ToolTierSettings = Field(default_factory=ToolTierSettings)
    long_writing: LongWritingSettings = Field(default_factory=LongWritingSettings)
    think_escalation: ThinkEscalationSettings = Field(default_factory=ThinkEscalationSettings)
    stream_tokens: bool = Field(
        default=True,
        description="Owner turns in the native loop show the reply as it is written "
        "(token events). Guests never see tokens; their reply is checked as a whole first.",
    )
    reply_token_cap: int = Field(
        # Reason: without a cap a reply that never emits a stop token runs until the
        # request times out (PC log, December 9: about 7,400 tokens, past the 8,192
        # context). Ollama counts thinking tokens against num_predict, so the cap has to
        # hold the thinking of an escalated turn plus the longest thing one model call
        # writes: a whole file passed to write_file, or a reply of about 700 words (about
        # 1,000 tokens). Long pieces such as golden owner-story-great-war are written by
        # write_long_text, section by section under its own cap (1,800), so they need no
        # room here. 4096 is half of num_ctx, leaving the other half for the prompt, and
        # at the measured 63 to 69 tokens a second it ends in about 65 seconds, well
        # inside request_timeout (120).
        default=4096,
        ge=0,
        description="Most tokens one model call of the native loop may write, thinking "
        "included (Ollama num_predict). 0 sends no cap.",
    )
    memory_types: list[str] = Field(
        default_factory=lambda: ["USER_FACT"],
        description="Memory segment types the native loop may put in the turn context. "
        "Transcript kinds (REASONING, USER_INPUT, ...) are refused whatever this lists.",
    )
    memory_min_score: float = Field(
        default=0.0,
        ge=0.0,
        description="Drop recalled facts scoring below this; 0.0 turns the check off",
    )


class WebUISettings(BaseModel):
    enabled: bool = Field(default=True, description="Enable the web UI server")
    host: str = Field(
        default="0.0.0.0",
        description="Bind address (0.0.0.0 = reachable on the LAN, e.g. from a phone)",
    )
    port: int = Field(default=8000, gt=0, lt=65536, description="Web UI port")
    require_auth: bool = Field(
        default=True, description="Require the WITSV3_WEB_TOKEN bearer token for API access"
    )
    owner_display_name: str = Field(
        default="Owner",
        description="Name shown in web UI access logs for owner sessions (override with WITSV3_OWNER_NAME)",
    )
    auto_reload: bool = Field(
        default=True,
        description=(
            "Watch project source files and automatically restart the web UI "
            "when they change (agents/, core/, tools/, web/, config.yaml). "
            "Convenient for local development; set false for unattended runs."
        ),
    )
    guest_access: GuestAccessSettings = Field(default_factory=GuestAccessSettings)


class DocumentRAGSettings(BaseModel):
    enabled: bool = Field(default=True, description="Enable the document RAG system")
    documents_path: str = Field(
        default="var/user_files",
        description=(
            "Old upload folder, kept so old config files load. Uploads now always go to "
            "<folders.base>/documents; files left here are not moved or indexed."
        ),
    )
    chunk_size: int = Field(default=1200, gt=0, description="Target chunk size in characters")
    chunk_overlap: int = Field(
        default=150, ge=0, description="Characters of overlap between consecutive chunks"
    )
    auto_ingest_on_startup: bool = Field(
        default=False, description="Scan and ingest documents during system startup"
    )
    file_extensions: list[str] = Field(
        default=[".txt", ".md", ".markdown", ".py", ".json", ".csv", ".html", ".log", ".pdf"],
        description="File extensions considered for ingestion (.pdf requires pypdf)",
    )


class SupabaseSettings(BaseModel):
    url: str = Field(default="")
    key: str = Field(default="")
    enable_realtime: bool = Field(default=True)


class EscalationSettings(BaseModel):
    """Ask-Claude escalation: WITS can queue a question for the Claude API,
    but every request must be approved by the user in the web UI first.
    The API key comes from the ANTHROPIC_API_KEY environment variable (.env)."""

    enabled: bool = Field(
        default=True, description="Allow WITS to queue escalation requests to Claude"
    )
    model: str = Field(
        default="claude-opus-4-8", description="Claude model used for approved escalations"
    )
    max_tokens: int = Field(
        default=2048,
        ge=256,
        le=16000,
        description="Hard cap on Claude's response length (caps cost)",
    )


class RoutingSettings(BaseModel):
    """Control-center routing behavior (deterministic-first + slim intent LLM)."""

    slim_intent_prompt: bool = Field(
        default=True, description="Use compact routing prompt without full personality"
    )
    intent_history_turns: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Recent conversation turns included in intent classification",
    )
    greeting_only_direct: bool = Field(
        default=True,
        description="Only explicit greetings get direct replies; everything else routes to tools/agents",
    )
    enable_meta_reasoning_intent: bool = Field(
        default=False,
        description="Use meta-reasoning engine before intent LLM (off by default)",
    )


class ModelRoutingSettings(BaseModel):
    """Smart model routing: pick the Ollama model per request based on what the
    user actually asked, instead of sending everything to the default model.
    Code work goes to the coder model; complex stays on the default. Trivial
    tier is disabled by default — qwen3:8b handles routing and greetings."""

    enabled: bool = Field(
        default=False, description="Enable per-request model routing (code tier only when on)"
    )
    trivial_model: str = Field(
        default="qwen3:8b", description="Model for short casual chat (unused when routing disabled)"
    )
    code_model: str = Field(
        default="qwen2.5-coder:7b", description="Model for code-related requests"
    )
    complex_model: str = Field(default="qwen3:8b", description="Model for everything else")
    trivial_max_chars: int = Field(
        default=140,
        gt=0,
        description="Messages longer than this are never routed to the trivial model",
    )


class WebSearchSettings(BaseModel):
    """Web search tool configuration.

    The tool tries providers in a fallback chain so it returns *real* web
    results even with no API key configured. Quality improves a lot if you
    add a key (Tavily or Brave) in the gitignored .env:
      - TAVILY_API_KEY        (https://tavily.com — 1000 free searches/mo, LLM-optimized)
      - BRAVE_SEARCH_API_KEY  (https://brave.com/search/api — 2000 free/mo)
    Keys are NEVER stored in config.yaml; they are injected from the
    environment at load time (see _apply_env_overrides)."""

    provider: str = Field(
        default="auto",
        description="Provider to use: auto (try all, best-available first), tavily, brave, or duckduckgo",
    )
    max_results: int = Field(
        default=5, gt=0, le=25, description="Default number of results to return"
    )
    tavily_search_depth: str = Field(
        default="advanced",
        description="Tavily depth: 'advanced' (more accurate answers, 2 credits) or 'basic' (1 credit). "
        "'basic' can return wrong answers for date/fact queries — 'advanced' is worth it.",
    )
    timeout_seconds: float = Field(default=12.0, gt=0, description="Per-request HTTP timeout")
    region: str = Field(default="wt-wt", description="DuckDuckGo region code (wt-wt = no region)")
    safesearch: str = Field(
        default="moderate", description="Safe search level: off, moderate, strict"
    )
    # Secrets — populated from the environment, not config.yaml.
    tavily_api_key: str = Field(default="", description="Set via TAVILY_API_KEY env var")
    brave_api_key: str = Field(default="", description="Set via BRAVE_SEARCH_API_KEY env var")


class PersonalitySettings(BaseModel):
    enabled: bool = Field(default=True, description="Enable personality system")
    profile_path: str = Field(
        default="config/wits_personality.yaml", description="Path to personality profile"
    )
    profile_id: str = Field(
        default="richard_elliot_wits", description="Active personality profile ID"
    )
    allow_runtime_switching: bool = Field(
        default=False, description="Allow personality switching at runtime"
    )


class SelfRepairSettings(BaseModel):
    """Autonomous self-repair: detect real problems (log tracebacks, failing
    tests, or a user-described bug), diagnose with the LLM, and apply a
    *verified* fix — tests must pass before anything is committed, and any
    failed attempt is reverted to the exact original bytes. Nothing broken
    is ever left in place or committed."""

    enabled: bool = Field(
        default=True, description="Enable the self-repair agent's diagnose-and-fix capability"
    )
    daily_schedule_enabled: bool = Field(
        default=True, description="Run an autonomous self-repair scan on a schedule"
    )
    daily_schedule_cron: str = Field(
        default="0 3 * * *",
        description="Cron expression for the scheduled self-repair run (default: 3am daily)",
    )
    max_issues_per_run: int = Field(
        default=3, gt=0, description="Cap on distinct issues attempted per run"
    )
    log_scan_lines: int = Field(
        default=2000, gt=0, description="Trailing lines of var/logs/witsv3.log to scan for errors"
    )
    restart_after_fix: bool = Field(
        default=False,
        description="Automatically restart the app after a verified fix (off by default so a scheduled repair never surprises an active session)",
    )
    test_timeout_seconds: float = Field(
        default=120.0, gt=0, description="Timeout for the verification test run per fix attempt"
    )


class SelfUpdateSettings(BaseModel):
    """Scheduled self-update from origin/main (core/self_update.py, roadmap item 2.11).

    Off by default; the owner turns it on in config.local.yaml. `wits update` works either way.
    """

    enabled: bool = Field(default=False, description="Run the scheduled update check")
    interval_minutes: int = Field(default=60, ge=5, description="Minutes between checks")
    health_timeout_seconds: float = Field(
        default=180.0, gt=0, description="How long the restarted app has to answer /api/status"
    )
    gpu_busy_percent: int = Field(
        default=20,
        ge=0,
        le=100,
        description="GPU use (nvidia-smi) above this counts as busy; unreadable counts as busy; 0 skips the GPU check",
    )


class KnowledgeLogSettings(BaseModel):
    """Cross-session aggregation of recurring errors and durable project facts
    (data/knowledge_log.json) — separate from per-guest profiles and from
    general conversational memory."""

    file_path: str = Field(
        default="var/data/knowledge_log.json", description="Path to the knowledge log JSON file"
    )
    max_error_signatures: int = Field(
        default=200, gt=0, description="Cap on distinct tracked error signatures"
    )
    max_facts: int = Field(default=200, gt=0, description="Cap on stored durable facts")


class WitsV3Config(BaseModel):
    project_name: str = Field(default="WitsV3")
    version: str = Field(default="3.0.0")
    logging_level: str = Field(default="INFO")
    runtime_paths: RuntimePathsSettings = Field(default_factory=RuntimePathsSettings)
    debug_mode: bool = Field(default=False)
    auto_restart_on_file_change: bool = Field(
        default=True, description="Automatically restart the system when Python files are changed"
    )

    llm_interface: LLMInterfaceSettings = LLMInterfaceSettings()
    ollama_settings: OllamaSettings = OllamaSettings()
    agents: AgentSettings = AgentSettings()
    memory_manager: MemoryManagerSettings = Field(default_factory=MemoryManagerSettings)
    tool_system: ToolSystemSettings = ToolSystemSettings()
    cli: CLISettings = CLISettings()
    document_rag: DocumentRAGSettings = Field(default_factory=DocumentRAGSettings)
    web_ui: WebUISettings = Field(default_factory=WebUISettings)
    workspace: WorkspaceSettings = Field(default_factory=WorkspaceSettings)
    turn_metrics: TurnMetricsSettings = Field(default_factory=TurnMetricsSettings)
    conversation: ConversationSettings = Field(default_factory=ConversationSettings)
    supabase: SupabaseSettings = Field(default_factory=SupabaseSettings)
    folders: FolderSettings = Field(default_factory=FolderSettings)
    security: SecuritySettings = Field(default_factory=SecuritySettings)
    personality: PersonalitySettings = Field(default_factory=PersonalitySettings)
    escalation: EscalationSettings = Field(default_factory=EscalationSettings)
    model_routing: ModelRoutingSettings = Field(default_factory=ModelRoutingSettings)
    routing: RoutingSettings = Field(default_factory=RoutingSettings)
    web_search: WebSearchSettings = Field(default_factory=WebSearchSettings)
    self_repair: SelfRepairSettings = Field(default_factory=SelfRepairSettings)
    self_update: SelfUpdateSettings = Field(default_factory=SelfUpdateSettings)
    knowledge_log: KnowledgeLogSettings = Field(default_factory=KnowledgeLogSettings)
    orchestrator: OrchestratorSettings = Field(default_factory=OrchestratorSettings)
    # Named chat providers beside Ollama (plan 2.4); empty means Ollama only.
    providers: dict[str, ProviderSettings] = Field(default_factory=dict)
    # What may go to a provider that is not private-safe (plan 2.9, core/data_tiers.py).
    data_tiers: DataTierSettings = Field(default_factory=DataTierSettings)

    class Config:
        validate_assignment = True

    @classmethod
    def from_yaml(cls, config_path: str = "config.yaml") -> "WitsV3Config":
        """Loads the YAML configuration file and returns a WitsV3Config object."""
        try:
            with open(config_path) as f:
                config_data = yaml.safe_load(f)
            if not config_data:
                print(
                    f"Warning: Configuration file '{config_path}' is empty. Using default values."
                )
                return cls()
            _warn_unknown_top_level_keys(config_data)
            return cls(**config_data)
        except FileNotFoundError:
            print(f"Error: Configuration file '{config_path}' not found. Using default values.")
            return cls()
        except yaml.YAMLError as e:
            print(
                f"Error parsing YAML configuration file '{config_path}': {e}. Using default values."
            )
            return cls()
        except Exception as e:
            print(
                f"An unexpected error occurred while loading config '{config_path}': {e}. Using default values."
            )
            return cls()


def _warn_unknown_top_level_keys(config_data: dict[str, Any]) -> None:
    """Log unknown top-level YAML keys (Wave 4 guard — extra keys are ignored by Pydantic)."""
    known = set(WitsV3Config.model_fields.keys())
    for key in sorted(set(config_data.keys()) - known):
        print(f"Warning: Unknown top-level config key '{key}' — ignored by WitsV3Config")


def _apply_env_overrides(config: "WitsV3Config") -> "WitsV3Config":
    """Apply secret values from environment variables (or .env).

    Secrets are intentionally NOT stored in config.yaml (which is committed
    to git). Set them in a local .env file or the environment instead:
      - WITSV3_SUPABASE_URL:      Supabase project URL
      - WITSV3_SUPABASE_KEY:      Supabase API key
      - WITSV3_AUTH_TOKEN_HASH:   SHA256 hash of the admin auth token
      - TAVILY_API_KEY:           optional web-search provider (better results)
      - BRAVE_SEARCH_API_KEY:     optional web-search provider (better results)
    """
    supabase_url = os.getenv("WITSV3_SUPABASE_URL")
    if supabase_url:
        config.supabase.url = supabase_url

    supabase_key = os.getenv("WITSV3_SUPABASE_KEY")
    if supabase_key:
        config.supabase.key = supabase_key

    auth_token_hash = os.getenv("WITSV3_AUTH_TOKEN_HASH")
    if auth_token_hash:
        config.security.auth_token_hash = auth_token_hash

    # Web search API keys (optional — the tool falls back to keyless DuckDuckGo)
    tavily_key = os.getenv("TAVILY_API_KEY")
    if tavily_key:
        config.web_search.tavily_api_key = tavily_key

    brave_key = os.getenv("BRAVE_SEARCH_API_KEY")
    if brave_key:
        config.web_search.brave_api_key = brave_key

    return config


# Settings changed at runtime (web UI settings page) are stored in a separate
# gitignored overrides file, deep-merged over config.yaml at load. This keeps
# the hand-written, commented config.yaml untouched by programmatic saves.
LOCAL_OVERRIDES_PATH = "config.local.yaml"


def _deep_merge(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _apply_local_overrides(config: "WitsV3Config", config_path: str) -> "WitsV3Config":
    overrides_path = os.path.join(os.path.dirname(config_path) or ".", LOCAL_OVERRIDES_PATH)
    if not os.path.exists(overrides_path):
        return config
    try:
        with open(overrides_path, encoding="utf-8") as f:
            overrides = yaml.safe_load(f) or {}
        if isinstance(overrides, dict) and overrides:
            merged = _deep_merge(
                config.model_dump() if hasattr(config, "model_dump") else config.dict(), overrides
            )
            return WitsV3Config(**merged)
    except Exception as e:
        print(f"Warning: ignoring bad local config overrides ({overrides_path}): {e}")
    return config


def save_local_overrides(new_overrides: dict[str, Any], config_path: str = "config.yaml") -> str:
    """Merge new_overrides into config.local.yaml (creating it if needed)."""
    overrides_path = os.path.join(os.path.dirname(config_path) or ".", LOCAL_OVERRIDES_PATH)
    existing: dict[str, Any] = {}
    if os.path.exists(overrides_path):
        try:
            with open(overrides_path, encoding="utf-8") as f:
                existing = yaml.safe_load(f) or {}
        except Exception:
            existing = {}
    merged = _deep_merge(existing, new_overrides)
    header = (
        "# Runtime settings saved from the WITS web UI (/settings).\n"
        "# Deep-merged over config.yaml at load - delete this file to revert.\n"
    )
    with open(overrides_path, "w", encoding="utf-8") as f:
        f.write(header + yaml.safe_dump(merged, sort_keys=False, allow_unicode=True))
    return overrides_path


# Convenience function for loading config
def _apply_runtime_path_defaults(config: WitsV3Config) -> WitsV3Config:
    """Upgrade legacy top-level runtime paths from config.yaml to var/ layout."""
    from core.runtime_paths import upgrade_runtime_path

    root = config.runtime_paths.root
    config.memory_manager.memory_file_path = upgrade_runtime_path(
        config.memory_manager.memory_file_path, root
    )
    config.memory_manager.sqlite_path = upgrade_runtime_path(
        config.memory_manager.sqlite_path, root
    )
    config.memory_manager.sessions_sqlite_path = upgrade_runtime_path(
        config.memory_manager.sessions_sqlite_path, root
    )
    config.memory_manager.faiss_index_path = upgrade_runtime_path(
        config.memory_manager.faiss_index_path, root
    )
    config.memory_manager.neural_web_path = upgrade_runtime_path(
        config.memory_manager.neural_web_path, root
    )
    config.tool_system.mcp_tool_definitions_path = upgrade_runtime_path(
        config.tool_system.mcp_tool_definitions_path, root
    )
    config.document_rag.documents_path = upgrade_runtime_path(
        config.document_rag.documents_path, root
    )
    config.knowledge_log.file_path = upgrade_runtime_path(config.knowledge_log.file_path, root)
    return config


def load_config(config_path: str = "config.yaml") -> WitsV3Config:
    """Load configuration from YAML file, with local + env-var overrides."""
    config = WitsV3Config.from_yaml(config_path)
    config = _apply_local_overrides(config, config_path)
    config = _apply_runtime_path_defaults(config)
    return _apply_env_overrides(config)


# For backwards compatibility
AppConfig = WitsV3Config
LLMConfig = LLMInterfaceSettings
MemoryConfig = MemoryManagerSettings
AgentConfig = AgentSettings
ToolConfig = ToolSystemSettings


# Test function
def test_config():
    """Test configuration loading and validation"""
    import os

    # Test default config
    default_config = WitsV3Config()
    print(f"Default config: {default_config.project_name}")

    # Test loading from file
    current_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(current_dir)
    config_file_path = os.path.join(project_root, "config.yaml")

    if os.path.exists(config_file_path):
        config = WitsV3Config.from_yaml(config_file_path)
        print(f"Loaded config: {config.project_name}")
        print(f"LLM Provider: {config.llm_interface.default_provider}")
        print(f"Ollama URL: {config.ollama_settings.url}")
        print(f"Default Model: {config.ollama_settings.default_model}")
    else:
        print(f"Config file not found at {config_file_path}")

    # Test validation
    try:
        config.agents.default_temperature = -0.5
    except Exception as e:
        print(f"Validation works: {e}")


if __name__ == "__main__":
    test_config()

"""The research/ package stays out of a default WITS start (roadmap 2.2)."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

# Reason: the names the registry listed on main before research/ was split out
# (commit 3b290c6); the move must not change what the model is offered.
DEFAULT_TOOLS_BEFORE_MOVE = [
    "analyze_conversation",
    "apply_code_fix",
    "ask_claude",
    "calculator",
    "datetime",
    "diagnose_log_errors",
    "document_search",
    "enhanced_reasoning",
    "guest_accounts_list",
    "guest_audit_summary",
    "guest_set_age_band",
    "guest_user_profile_summary",
    "ingest_documents",
    "knowledge_log_add_fact",
    "knowledge_log_summary",
    "list_directory",
    "list_mcp_tools",
    "load_skill",
    "math_operations",
    "network_control",
    "promote_to_core_memory",
    "python_execute",
    "read_conversation_history",
    "read_file",
    "request_folder_access",
    "restart_app",
    "run_test_suite",
    "search_archival_memory",
    "search_mcp_tools",
    "think",
    "web_search",
    "write_file",
    "write_long_text",
]

_LOADED = "sorted(m for m in sys.modules if m == 'research' or m.startswith('research.'))"


def _run(code: str) -> str:
    # Reason: a fresh interpreter, because other tests in this process import research/.
    done = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=120
    )
    assert done.returncode == 0, done.stderr[-2000:]
    return done.stdout.strip().splitlines()[-1]


def test_core_entry_modules_do_not_import_research():
    code = (
        "import sys\n"
        "import run_web, run, agents.native_tool_orchestrator, core.tool_registry\n"
        "import agents.wits_control_center_agent, core.memory_backend_factory\n"
        f"print({_LOADED})\n"
    )
    assert _run(code) == "[]"


def test_default_registry_lists_the_same_tools_and_loads_no_research():
    code = (
        "import sys, logging\n"
        "logging.disable(logging.CRITICAL)\n"
        "from core.config import WitsV3Config\n"
        "from core.tool_registry import ToolRegistry\n"
        "reg = ToolRegistry()\n"
        "reg.get_tool('enhanced_reasoning').set_dependencies(WitsV3Config(), object(), object())\n"
        f"print([sorted(reg.list_tool_names()), {_LOADED}])\n"
    )
    assert _run(code) == repr([DEFAULT_TOOLS_BEFORE_MOVE, []])


def test_config_defaults_keep_research_switched_off():
    from core.config import WitsV3Config

    cfg = WitsV3Config()
    assert cfg.memory_manager.backend != "neural"
    assert cfg.routing.enable_meta_reasoning_intent is False


def test_meta_reasoning_is_built_only_when_asked_for():
    from agents.wcca_intent_mixin import WCCAIntentMixin
    from core.config import WitsV3Config

    class Host(WCCAIntentMixin):
        config = WitsV3Config()
        meta_reasoning = None

    host = Host()
    engine = host._ensure_meta_reasoning()
    assert type(engine).__name__ == "WitsV3MetaReasoningEngine"
    assert host._ensure_meta_reasoning() is engine

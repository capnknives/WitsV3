"""Factory for MemoryManager backends (extracted from memory_manager.py)."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from core.config import WitsV3Config
from core.llm_interface import BaseLLMInterface

if TYPE_CHECKING:
    from core.memory_manager import BaseMemoryBackend

logger = logging.getLogger("WitsV3.MemoryBackend")


def _sqlite_or_fallback(config: WitsV3Config, llm_interface: BaseLLMInterface) -> BaseMemoryBackend:
    """The SQLite backend, or FAISS (then basic) when the vector extension cannot load.

    Both fallbacks read and write the old JSON memory file, which the SQLite import never
    changes, so nothing is lost: records saved in SQLite stay in its file and are back as
    soon as the extension loads again.
    """
    from core.sqlite_store import sqlite_store_path, vec_extension_error

    problem = vec_extension_error()
    if problem is None:
        from core.sqlite_memory_backend import SqliteVecMemoryBackend

        return SqliteVecMemoryBackend(config, llm_interface)
    logger.error(
        "MEMORY BACKEND FALLBACK: memory_manager.backend is 'sqlite' but %s. Using the "
        "FAISS backend and the old JSON memory file for this run. Records already in %s "
        "are kept but not searched until the extension loads.",
        problem,
        sqlite_store_path(config),
    )
    try:
        from core.faiss_memory_backend import FaissCPUMemoryBackend

        return FaissCPUMemoryBackend(config, llm_interface)
    except ImportError as exc:
        logger.error("FAISS is not available either (%s); using the basic JSON backend", exc)
        from core.memory_manager import BasicMemoryBackend

        return BasicMemoryBackend(config, llm_interface)


def create_memory_backend(
    config: WitsV3Config, llm_interface: BaseLLMInterface
) -> BaseMemoryBackend:
    """Instantiate the configured memory backend."""
    backend_name = config.memory_manager.backend

    if backend_name == "sqlite":
        return _sqlite_or_fallback(config, llm_interface)
    if backend_name == "basic":
        from core.memory_manager import BasicMemoryBackend

        return BasicMemoryBackend(config, llm_interface)
    if backend_name == "faiss_cpu":
        from core.faiss_memory_backend import FaissCPUMemoryBackend

        return FaissCPUMemoryBackend(config, llm_interface)
    if backend_name == "faiss_gpu":
        from core.faiss_memory_backend import FaissGPUMemoryBackend

        return FaissGPUMemoryBackend(config, llm_interface)
    if backend_name == "neural":
        from research.neural_memory_backend import NeuralMemoryBackend

        return NeuralMemoryBackend(config, llm_interface)
    if backend_name in ("supabase", "supabase_neural"):
        from core.supabase_backend import SupabaseMemoryBackend

        return SupabaseMemoryBackend(config, llm_interface)

    raise ValueError(f"Unsupported memory backend: {backend_name}")

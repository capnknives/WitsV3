"""Research code kept outside the WITS core.

Neural web, knowledge graph, cross-domain learning, meta-reasoning and the
agents and tools that only serve them. Nothing in ``agents``, ``core``,
``tools`` or ``web`` may import this package at module load: WITS must start
and run with it untouched. The core reaches it only inside a flagged branch
(``memory_manager.backend: neural``, ``routing.enable_meta_reasoning_intent``)
or when the ``enhanced_reasoning`` tool is actually called.
"""

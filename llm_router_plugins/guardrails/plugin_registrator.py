"""
Guardrail plugin registry.

The shape, the caching and the messages belong to
:class:`~llm_router_plugins.plugin_registry.PluginRegistry`.  This module is the
guardrail layer's half of it: the two mappings the base class reads and the word
this layer's messages use.
"""

from llm_router_plugins.guardrails.registry import (
    GUARDRAILS_REGISTRY_SESSION,
    MAIN_GUARDRAILS_REGISTRY,
)
from llm_router_plugins.plugin_registry import PluginRegistry


class GuardrailRegistry(PluginRegistry):
    """
    Central registry for guardrail plugins.

    ``GUARDRAILS_REGISTRY_SESSION`` is the session mapping this class fills, and
    it is the same object :mod:`~llm_router_plugins.guardrails.registry`
    declares.

    Examples
    --------
    ::

        GuardrailRegistry.register(name="name", logger=my_logger)
        plugin = GuardrailRegistry.get("name")
    """

    _noun = "guardrail"
    _log_tag = "guardrail"
    _factories = MAIN_GUARDRAILS_REGISTRY
    _session = GUARDRAILS_REGISTRY_SESSION

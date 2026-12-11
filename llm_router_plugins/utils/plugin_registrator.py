"""
Utility-plugin registry.

The shape, the caching and the messages belong to
:class:`~llm_router_plugins.plugin_registry.PluginRegistry`.  This module is the
utilities layer's half of it: the two mappings the base class reads and the word
this layer's messages use.
"""

from llm_router_plugins.plugin_registry import PluginRegistry
from llm_router_plugins.utils.registry import (
    MAIN_UTILS_REGISTRY,
    UTILS_REGISTRY_SESSION,
)


class UtilsRegistry(PluginRegistry):
    """
    Central registry for utility plugins.

    ``UTILS_REGISTRY_SESSION`` is the session mapping this class fills, and it is
    the same object :mod:`~llm_router_plugins.utils.registry` declares.

    Examples
    --------
    ::

        UtilsRegistry.register(name="agentic_knowledge", logger=logger)
        plugin = UtilsRegistry.get("agentic_knowledge")
    """

    _noun = "utility plugin"
    _log_tag = "utils"
    _factories = MAIN_UTILS_REGISTRY
    _session = UTILS_REGISTRY_SESSION

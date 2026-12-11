"""
Masker plugin registry.

The shape, the caching and the messages belong to
:class:`~llm_router_plugins.plugin_registry.PluginRegistry`.  This module is the
masker layer's half of it: the two mappings the base class reads and the word
this layer's messages use.
"""

from llm_router_plugins.maskers.registry import (
    MAIN_MASKERS_REGISTRY,
    MASKERS_REGISTRY_SESSION,
)
from llm_router_plugins.plugin_registry import PluginRegistry


class MaskerRegistry(PluginRegistry):
    """
    Central registry for masker plugins.

    ``MASKERS_REGISTRY_SESSION`` is the session mapping this class fills, and it
    is the same object :mod:`~llm_router_plugins.maskers.registry` declares, so
    a deployment that reads the mapping reads what was built rather than a copy
    of it taken at import time.

    Examples
    --------
    ::

        MaskerRegistry.register(name="fast_masker", logger=logger)
        plugin = MaskerRegistry.get("fast_masker")
    """

    _noun = "masker"
    _log_tag = "masker"
    _factories = MAIN_MASKERS_REGISTRY
    _session = MASKERS_REGISTRY_SESSION

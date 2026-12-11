"""
Executable pipeline for masker plugins.

The resolution of the names it was given belongs to
:class:`~llm_router_plugins.plugin_registry.PluginPipeline`.  What the masker
layer does with the instances it resolved is ``apply``.
"""

from typing import Any, Dict, Tuple

from llm_router_plugins.maskers.plugin_registrator import MaskerRegistry
from llm_router_plugins.plugin_registry import PluginPipeline


class MaskerPipeline(PluginPipeline):
    """
    Runs the maskers in order and reports what they undid.

    Each masker receives the payload the one before it returned, and answers with
    the redacted payload together with the mappings that would put a token back —
    so a deployment can show the original to whoever is allowed to see it.  The
    mappings of every masker are merged into one dict, which means a later masker
    that redacts an already-redacted token overwrites the earlier mapping for
    that name, and the last masker to touch it is the one that can undo it.
    """

    _registry = MaskerRegistry

    def apply(self, payload: Any) -> Tuple[Any, Dict]:
        """
        Mask *payload* through every masker, in order.

        Parameters
        ----------
        payload : Any
            The initial data passed to the first masker.

        Returns
        -------
        tuple
            The payload the last masker returned, and the merged mappings of all
            of them — an empty dict when the list is empty.
        """
        result = payload
        all_mappings: Dict[Any, Any] = {}
        for masker in self._instances:
            result, mappings = masker.apply(result)
            all_mappings.update(mappings)
        return result, all_mappings

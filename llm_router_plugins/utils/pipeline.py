"""
Executable pipeline for utility plugins.

It works like the original guard‑rail pipeline: an ordered list of plugin
identifiers is supplied, each plugin is registered (if not already), and then
their ``apply`` methods are called sequentially on the payload.

The host's model configuration is a parameter of every ``apply`` call and is
passed through untouched, so the pipeline never names its type at runtime:
``ApiModelConfig`` lives in the application that ships this package, and a
module‑level import of it would make a fresh ``pip install`` of the plugins
fail on the one module that no plugin needs.
"""

import logging
from typing import TYPE_CHECKING, Dict, List, Optional

from llm_router_plugins.utils.plugin_registrator import UtilsRegistry

if TYPE_CHECKING:
    from llm_router_api.core.model_config import ApiModelConfig


class UtilsPipeline:
    """
    Represents an executable pipeline of utility plugins.

    The pipeline is built from an ordered list of plugin identifiers.
    Calling ``apply(payload)`` invokes each plugin's ``apply`` method
    sequentially, passing the result of one as the input to the next.
    """

    def __init__(self, plugin_names: List[str], logger: logging.Logger):
        """
        Initialise the pipeline.

        Args:
            plugin_names: Ordered identifiers of the plugins to load.
            logger:       Logger instance used for diagnostic output.
        """
        self._logger = logger

        # Ensure every requested plugin is instantiated and cached.
        for name in plugin_names:
            UtilsRegistry.register(name=name, logger=logger)

        # Resolve concrete plugin instances.
        self._plugin_instances = [UtilsRegistry.get(name) for name in plugin_names]

    def apply(
        self, payload: Dict, model_config: Optional["ApiModelConfig"] = None
    ) -> Dict:
        """
        Execute the pipeline.

        Each plugin receives the payload the previous one returned and the
        model config it was given, so a plugin that rewrites the request is
        seen by the ones behind it.

        Args:
            payload: Initial data passed to the first utility plugin.
            model_config: Optional model config passed to each utility plugin.

        Returns:
            The payload the last plugin returned — the same object it was
            handed when the list is empty.  A utility plugin rewrites the
            request; none of them approves it, so there is no verdict to
            return beside the payload itself.
        """
        result = payload
        for plugin_instance in self._plugin_instances:
            result = plugin_instance.apply(payload=result, model_config=model_config)
        return result

"""
Executable pipeline for utility plugins.

The resolution of the names it was given belongs to
:class:`~llm_router_plugins.plugin_registry.PluginPipeline`.  What the utilities
layer does with the instances it resolved is ``apply``: a utility rewrites the
request, so each one receives the payload the previous one returned.

The host's model configuration is a parameter of every ``apply`` call and is
passed through untouched, so the pipeline never names its type at runtime:
``ApiModelConfig`` lives in the application that ships this package, and a
module‑level import of it would make a fresh ``pip install`` of the plugins fail
on the one module that no plugin needs.
"""

from typing import TYPE_CHECKING, Dict, Optional

from llm_router_plugins.plugin_registry import PluginPipeline
from llm_router_plugins.utils.plugin_registrator import UtilsRegistry

if TYPE_CHECKING:
    from llm_router_api.core.model_config import ApiModelConfig


class UtilsPipeline(PluginPipeline):
    """
    Runs the utility plugins in order, each on the request the previous one made.

    Routing and knowledge injection are utilities: they do not answer the
    question, they decide which model answers it and what the answering model is
    told.  Both need the request as the last plugin before them left it, which is
    why the payload is threaded through instead of handed to each plugin afresh.
    """

    _registry = UtilsRegistry

    def apply(
        self, payload: Dict, model_config: Optional["ApiModelConfig"] = None
    ) -> Dict:
        """
        Rewrite *payload* through every utility plugin, in order.

        Parameters
        ----------
        payload : Dict
            The initial request passed to the first utility plugin.
        model_config : ApiModelConfig, optional
            The host's model configuration, passed to every plugin untouched.

        Returns
        -------
        Dict
            The payload the last plugin returned — the same object it was handed
            when the list is empty.  A utility plugin rewrites a request; none of
            them approves it, so there is no verdict beside the payload itself.
        """
        result = payload
        for plugin_instance in self._instances:
            result = plugin_instance.apply(payload=result, model_config=model_config)
        return result

"""
Executable pipeline for utility plugins.

The resolution of the names it was given belongs to
:class:`~llm_router_plugins.plugin_registry.PluginPipeline`.  What the utilities
layer does with the instances it resolved is ``apply``: a utility rewrites the
request, so each one receives the payload the previous one returned.

The pipeline also carries the return leg of the one rewrite that runs both
ways: the MCP compatibility layer flattens namespaced tools on the way out and
restores the function-call identities on the way back, so
:meth:`~UtilsPipeline.restore_response` and
:meth:`~UtilsPipeline.rewrite_stream_event` thread the host's response through
every instance that carries a matching hook.  Plugins without the hook are
skipped, which is what keeps the response phase a no-op for the rest of the
layer.

The host's model configuration is a parameter of every ``apply`` call and is
passed through untouched, so the pipeline never names its type at runtime:
``ApiModelConfig`` lives in the application that ships this package, and a
module‑level import of it would make a fresh ``pip install`` of the plugins
fail on the one module that no plugin needs.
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

    def restore_response(self, response: Dict, mapping: Dict) -> Dict:
        """
        Restore one non-streaming response body through the response hooks.

        Every instance that carries a ``restore_response`` hook receives the
        body the previous one returned, in pipeline order.  Instances without
        the hook are skipped, so a pipeline of routing plugins alone is the
        identity.

        Parameters
        ----------
        response : Dict
            The parsed response body of one request.
        mapping : Dict
            The per-request data the hooks restore with — the MCP tool mapping
            the request's flatten step stashed.

        Returns
        -------
        Dict
            The body the last hook returned — the same object it was handed
            when no plugin carries the hook.
        """
        result = response
        for plugin_instance in self._instances:
            restore = getattr(plugin_instance, "restore_response", None)
            if callable(restore):
                result = restore(response=result, mapping=mapping)
        return result

    def rewrite_stream_event(self, event: Dict, mapping: Dict) -> Optional[Dict]:
        """
        Restore one parsed SSE event through the stream-event hooks.

        The host's SSE filter decodes each ``data:`` payload and asks here; the
        first instance whose ``rewrite_stream_event`` hook returns a rewritten
        event wins, and a pipeline where no hook rewrites anything answers
        ``None`` — the filter's signal to re-emit the frame as it came.

        Parameters
        ----------
        event : Dict
            One decoded ``data:`` payload of a Responses API stream.
        mapping : Dict
            The per-request data the hooks restore with.

        Returns
        -------
        Optional[Dict]
            The rewritten event, or ``None`` when nothing was rewritten.
        """
        for plugin_instance in self._instances:
            rewrite = getattr(plugin_instance, "rewrite_stream_event", None)
            if callable(rewrite):
                rewritten = rewrite(event=event, mapping=mapping)
                if rewritten is not None:
                    return rewritten
        return None

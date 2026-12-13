"""
Codex MCP namespace compatibility plugin.

A utility plugin for the router's request pipeline, and the half of the
compatibility layer that runs inside it.  On the way in, ``apply`` flattens
the namespace tool groups the Codex CLI sends for its MCP servers into the
flat function definitions a local backend understands, and stashes the
flat→(namespace, name) mapping under
:data:`~llm_router_plugins.utils.codex_mcp.compat
.MCP_TOOL_MAPPING_PAYLOAD_KEY` for the host to lift into the request scope.
On the way back the host hands the response to ``restore_response`` (a
non-streaming body) or ``rewrite_stream_event`` (one parsed SSE event), and
the plugin restores the MCP identity of every function call the backend
echoed with its flat name.

A request without namespace tools is returned the very same object that was
passed in, so the plugin costs one scan of the tool list on every request and
nothing more.  Everything it does is fail-open: a payload it cannot flatten
is returned untouched, and a restore it cannot perform leaves the names as
they are — the compatibility layer degrades to "the CLI sees flat names",
never to a failed request.

The layer has its own switch: ``LLM_ROUTER_CODEX_MCP_ENABLED`` (default on)
decides whether ``apply`` flattens at all — listing the plugin in the
pipeline turns it on, and ``false`` turns it back off without leaving the
pipeline — and ``LLM_ROUTER_CODEX_MCP_SEPARATOR`` (default ``__``) the join
the flatten uses.  Both are read once, at construction, by
:mod:`~llm_router_plugins.utils.codex_mcp.config`, and the construction
logs the resolved state.

Example
-------
::

    plugin = CodexMcpCompatPlugin(logger)
    payload, = (plugin.apply({"tools": [
        {"type": "namespace", "name": "docs", "tools": [
            {"type": "function", "name": "search", "parameters": {}},
        ]},
    ]}),)
    # payload["tools"][0]["name"] == "docs__search"
    # payload["_mcp_tool_mapping"] == {"docs__search": ["docs", "search"]}
"""

import logging
from typing import Any, Dict, Optional

from llm_router_plugins.plugin_interface import PluginInterface
from llm_router_plugins.utils.codex_mcp.compat import (
    MCP_TOOL_MAPPING_PAYLOAD_KEY,
    MCPToolMapping,
    flatten_mcp_tools,
    has_namespace_tools,
    restore_response,
    restore_stream_event,
)
from llm_router_plugins.utils.codex_mcp.config import (
    ENABLED_ENV,
    enabled_from_env,
    separator_from_env,
)

__all__ = ["CodexMcpCompatPlugin"]


class CodexMcpCompatPlugin(PluginInterface):
    """
    Flatten MCP namespace tools in, restore their identities back out.
    """

    name = "codex_mcp_compat"

    def __init__(self, logger: Optional[logging.Logger] = None) -> None:
        """
        Create the plugin and read its environment configuration.

        The two variables are read once, here: ``LLM_ROUTER_CODEX_MCP_ENABLED``
        (default on — listing the plugin turns the layer on; ``false`` is the
        off switch) decides whether ``apply`` flattens at all, and
        ``LLM_ROUTER_CODEX_MCP_SEPARATOR`` (default ``__``) the join the
        flatten uses.  A running router picks up a change only on restart,
        and the construction logs the resolved state.

        Parameters
        ----------
        logger : logging.Logger, optional
            Logger for the flatten summary and the duplicate warning.
        """
        super().__init__(logger=logger)
        self._enabled = enabled_from_env(logger=logger)
        self._separator = separator_from_env()

        if logger:
            if self._enabled:
                logger.info(
                    "codex_mcp_compat: active — flattening namespace tools "
                    "with separator %r",
                    self._separator,
                )
            else:
                logger.info(
                    "codex_mcp_compat: dormant — %s is off",
                    ENABLED_ENV,
                )

    def apply(
        self,
        payload: Any,
        model_config: Optional[Any] = None,
        **kwargs: Any,
    ) -> Any:
        """
        Flatten the namespace tools of a Responses API request.

        With the switch off — ``LLM_ROUTER_CODEX_MCP_ENABLED=false`` — every
        payload is returned unchanged: the plugin is loaded but dormant, for
        a deployment that turned the layer off without leaving the pipeline.

        Parameters
        ----------
        payload : Any
            The incoming request payload.  Anything that is not a dict, or
            whose tool list carries no ``"namespace"`` entry, is returned
            unchanged — the very same object.
        model_config : Any, optional
            Accepted for interface compatibility; unused by this plugin.
        **kwargs : Any
            Accepted for interface compatibility; unused by this plugin.

        Returns
        -------
        Any
            The payload.  A flattened payload carries the mapping under
            :data:`~llm_router_plugins.utils.codex_mcp.compat
            .MCP_TOOL_MAPPING_PAYLOAD_KEY` for the host to pick up.

        Raises
        ------
        None
        """
        if not self._enabled:
            return payload

        if not isinstance(payload, dict):
            return payload

        if not has_namespace_tools(payload.get("tools")):
            return payload

        try:
            result, mapping = flatten_mcp_tools(payload, separator=self._separator)
        except Exception:
            if self._logger:
                self._logger.exception(
                    "codex_mcp_compat: flattening failed — "
                    "the payload is passed through untouched"
                )
            return payload

        if not mapping.tools:
            return payload

        result[MCP_TOOL_MAPPING_PAYLOAD_KEY] = mapping.to_plain()

        if self._logger:
            namespaces = {namespace for namespace, _ in mapping.tools.values()}
            self._logger.info(
                "codex_mcp_compat: flattened %d namespaced tool(s) "
                "from %d namespace(s)",
                len(mapping.tools),
                len(namespaces),
            )
            for duplicate in mapping.duplicates:
                self._logger.warning(
                    "codex_mcp_compat: duplicate flat tool name %r — "
                    "the first namespace keeps it",
                    duplicate,
                )

        return result

    def restore_response(
        self,
        response: Dict[str, Any],
        mapping: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Restore MCP identities in a non-streaming response body.

        Parameters
        ----------
        response : Dict[str, Any]
            The parsed response body.
        mapping : Dict[str, Any]
            The plain mapping the host read off its request scope.

        Returns
        -------
        Dict[str, Any]
            The restored body.
        """
        return restore_response(response, MCPToolMapping.from_plain(mapping))

    def rewrite_stream_event(
        self,
        event: Dict[str, Any],
        mapping: Dict[str, Any],
    ) -> Optional[Dict[str, Any]]:
        """
        Restore MCP identities in one parsed SSE event.

        Parameters
        ----------
        event : Dict[str, Any]
            One decoded ``data:`` payload of the stream.
        mapping : Dict[str, Any]
            The plain mapping the host read off its request scope.

        Returns
        -------
        Optional[Dict[str, Any]]
            The rewritten event, or ``None`` when nothing needed restoring.
        """
        return restore_stream_event(event, MCPToolMapping.from_plain(mapping))

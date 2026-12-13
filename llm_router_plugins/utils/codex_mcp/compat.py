"""
MCP namespace compatibility for the OpenAI Responses API.

The Codex CLI sends the tools of its connected MCP servers as *namespace*
tool groups — one ``{"type": "namespace", "name": <server>, "tools": [...]}``
entry per server — a Responses API shape the CLI and OpenAI's own endpoint
agree on.  A local backend (llama.cpp, vLLM, Ollama) understands the flat
``{"type": "function", ...}`` definition and nothing else, so the definitions
have to be flattened on the way out and the function-call identities restored
on the way back, or the CLI never dispatches a call to its MCP server.

Flattening renames every nested tool to
``<namespace><separator><name>`` and records the pair behind the flat name.
The mapping has to live for the lifetime of ONE HTTP request — concurrent
Codex sessions may use different tool sets — so it is never stored globally:
the plugin stashes it under :data:`MCP_TOOL_MAPPING_PAYLOAD_KEY` and the host
lifts it into the request scope before the payload is dispatched.

The response side restores what the backend echoed.  A non-streaming body is
rewritten by :func:`restore_response`; a stream event by event by
:func:`restore_stream_event`, whose framing belongs to the host's SSE filter.
Both are fail-open by construction: an item whose function-call name is not
in the mapping comes back the very same object it went in as, so traffic
without MCP servers costs one dict lookup per item and nothing else.

A restored call carries the original MCP identity as ``name`` plus a separate
``namespace`` field — the shape :func:`restore_function_call` writes and the
contract the host's response hooks hand the CLI back.  ``call_id`` is never
touched, so tool results keep correlating either way.
"""

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

#: The payload key the plugin stashes the mapping under.  The host pops it
#: right after the utils pipeline runs and carries it in its request scope,
#: so the key never reaches the provider.  The router spells the same string
#: in ``llm_router_lib.data_models.constants`` — the two literals are one
#: contract and are changed together.
MCP_TOOL_MAPPING_PAYLOAD_KEY = "_mcp_tool_mapping"

#: The join between a namespace name and a tool name.
DEFAULT_TOOL_NAME_SEPARATOR = "__"

NAMESPACE_TOOL_TYPE = "namespace"
FUNCTION_TOOL_TYPE = "function"
FUNCTION_CALL_TYPE = "function_call"


@dataclass
class MCPToolMapping:
    """
    Flattened tool name → the MCP identity behind it.

    ``tools`` maps every flat name to the ``(namespace, original name)`` pair
    it was flattened from.  ``duplicates`` records the flat names two
    namespaces collided on: the first namespace keeps the name, the later one
    is skipped, and the list is what the plugin's warning reads.
    """

    tools: Dict[str, Tuple[str, str]] = field(default_factory=dict)
    duplicates: List[str] = field(default_factory=list)

    def to_plain(self) -> Dict[str, List[str]]:
        """
        Return the mapping as plain JSON-shaped data.

        The host carries the mapping across its layers without importing this
        package, so the wire form is a dict of flat name to
        ``[namespace, original name]`` pair rather than the dataclass.

        Returns
        -------
        Dict[str, List[str]]
            ``{flat_name: [namespace, original_name]}``.
        """
        return {
            flat_name: [namespace, original_name]
            for flat_name, (namespace, original_name) in self.tools.items()
        }

    @classmethod
    def from_plain(cls, plain: Any) -> "MCPToolMapping":
        """
        Rebuild a mapping from :meth:`to_plain` data.

        Anything that is not a dict, and every entry whose pair is not two
        strings, is skipped: the mapping is read off the host's request scope
        and a malformed value must degrade the restore, not raise.

        Parameters
        ----------
        plain : Any
            The value :meth:`to_plain` wrote.

        Returns
        -------
        MCPToolMapping
            The rebuilt mapping — empty when *plain* was unreadable.
        """
        mapping = cls()
        if not isinstance(plain, dict):
            return mapping
        for flat_name, pair in plain.items():
            if (
                isinstance(flat_name, str)
                and isinstance(pair, (list, tuple))
                and len(pair) == 2
                and isinstance(pair[0], str)
                and isinstance(pair[1], str)
            ):
                mapping.tools[flat_name] = (pair[0], pair[1])
        return mapping


def has_namespace_tools(tools: Any) -> bool:
    """
    Report whether a request's tool list carries namespace groups.

    Parameters
    ----------
    tools : Any
        The ``tools`` value of a request payload.

    Returns
    -------
    bool
        ``True`` when at least one entry is a dict of type
        :data:`NAMESPACE_TOOL_TYPE` — the only case the flatten layer has
        work to do.
    """
    if not isinstance(tools, list):
        return False
    return any(
        isinstance(tool, dict) and tool.get("type") == NAMESPACE_TOOL_TYPE
        for tool in tools
    )


def flatten_mcp_tools(
    payload: Dict[str, Any],
    separator: str = DEFAULT_TOOL_NAME_SEPARATOR,
) -> Tuple[Dict[str, Any], MCPToolMapping]:
    """
    Flatten namespace tools in a Responses API request.

    Non-namespace tools are preserved unchanged, and a namespace group whose
    name or nested list is unreadable is preserved as it is — a malformed
    group is the backend's problem with or without this layer.

    Parameters
    ----------
    payload : Dict[str, Any]
        The request payload; it is copied, never mutated.
    separator : str
        The join between namespace and tool name.

    Returns
    -------
    Tuple[Dict[str, Any], MCPToolMapping]
        The transformed payload and the mapping the response side restores
        with.  A payload without namespace tools comes back copied and the
        mapping empty.
    """
    result = deepcopy(payload)
    mapping = MCPToolMapping()

    tools = result.get("tools")

    if not isinstance(tools, list):
        return result, mapping

    flattened = []

    for tool in tools:

        if not isinstance(tool, dict):
            flattened.append(tool)
            continue

        if tool.get("type") != NAMESPACE_TOOL_TYPE:
            flattened.append(tool)
            continue

        namespace = tool.get("name")
        nested_tools = tool.get("tools")

        if not isinstance(namespace, str):
            flattened.append(tool)
            continue

        if not isinstance(nested_tools, list):
            flattened.append(tool)
            continue

        for nested in nested_tools:

            if not isinstance(nested, dict):
                continue

            original_name = nested.get("name")

            if not isinstance(original_name, str):
                continue

            flat_name = f"{namespace}{separator}{original_name}"

            if flat_name in mapping.tools:
                # Two namespaces flattening to one name are a collision the
                # backend cannot tell apart either, so the first wins and the
                # duplicate is recorded for the log rather than raised: the
                # layer fails open like everything else in it.
                mapping.duplicates.append(flat_name)
                continue

            flat_tool = deepcopy(nested)
            flat_tool["type"] = FUNCTION_TOOL_TYPE
            flat_tool["name"] = flat_name

            # Remove the namespace-only nested structure.
            flat_tool.pop("tools", None)

            flattened.append(flat_tool)

            mapping.tools[flat_name] = (
                namespace,
                original_name,
            )

    result["tools"] = flattened

    return result, mapping


def restore_function_call(
    item: Dict[str, Any],
    mapping: MCPToolMapping,
) -> Dict[str, Any]:
    """
    Restore the original MCP function identity of one output item.

    Parameters
    ----------
    item : Dict[str, Any]
        An output item of a response body or a stream event.
    mapping : MCPToolMapping
        The mapping the request's flatten step produced.

    Returns
    -------
    Dict[str, Any]
        A copy carrying the original ``name`` and the ``namespace`` it was
        flattened from — or, when the item is not a function call or its name
        is not in the mapping, the very same object it came in as.
    """
    if item.get("type") != FUNCTION_CALL_TYPE:
        return item

    name = item.get("name")

    if not isinstance(name, str):
        return item

    original = mapping.tools.get(name)

    if original is None:
        return item

    namespace, original_name = original

    restored = dict(item)
    restored["name"] = original_name
    restored["namespace"] = namespace

    return restored


def _restore_items(
    items: List[Any],
    mapping: MCPToolMapping,
) -> Tuple[List[Any], bool]:
    """
    Restore every function-call item of one list.

    Returns
    -------
    Tuple[List[Any], bool]
        The restored list and whether anything changed — the identity of every
        untouched item is what "changed" is measured by.
    """
    restored = [
        restore_function_call(item, mapping) if isinstance(item, dict) else item
        for item in items
    ]
    changed = any(
        new_item is not old_item
        for new_item, old_item in zip(restored, items, strict=False)
    )
    return restored, changed


def restore_response(
    response: Dict[str, Any],
    mapping: MCPToolMapping,
) -> Dict[str, Any]:
    """
    Restore function calls in a non-streaming Responses API result.

    Parameters
    ----------
    response : Dict[str, Any]
        The parsed response body.
    mapping : MCPToolMapping
        The mapping the request's flatten step produced.

    Returns
    -------
    Dict[str, Any]
        A copy whose ``output`` items carry their original MCP identity — or
        the same object when no item needed restoring.
    """
    if not isinstance(response, dict) or not mapping.tools:
        return response

    output = response.get("output")

    if not isinstance(output, list):
        return response

    restored, changed = _restore_items(output, mapping)

    if not changed:
        return response

    result = dict(response)
    result["output"] = restored

    return result


def restore_stream_event(
    event: Dict[str, Any],
    mapping: MCPToolMapping,
) -> Optional[Dict[str, Any]]:
    """
    Restore function calls in one parsed SSE event of a Responses stream.

    The events that carry a function call are ``response.output_item.added``
    and ``response.output_item.done`` (the call itself, in ``item``) and
    ``response.completed`` / ``response.in_progress`` (the whole snapshot, in
    ``response.output``).  ``response.function_call_arguments.delta`` and
    ``.done`` carry no name and are left alone.

    Parameters
    ----------
    event : Dict[str, Any]
        One decoded ``data:`` payload of the stream.
    mapping : MCPToolMapping
        The mapping the request's flatten step produced.

    Returns
    -------
    Optional[Dict[str, Any]]
        The rewritten event, or ``None`` when no item needed restoring —
        the host's SSE filter reads ``None`` as "re-emit the frame as it
        came".
    """
    if not isinstance(event, dict) or not mapping.tools:
        return None

    result: Optional[Dict[str, Any]] = None

    item = event.get("item")

    if isinstance(item, dict):
        restored_item = restore_function_call(item, mapping)
        if restored_item is not item:
            result = dict(event)
            result["item"] = restored_item

    response = event.get("response")

    if isinstance(response, dict):
        output = response.get("output")
        if isinstance(output, list):
            restored_output, changed = _restore_items(output, mapping)
            if changed:
                if result is None:
                    result = dict(event)
                restored_response = dict(response)
                restored_response["output"] = restored_output
                result["response"] = restored_response

    return result

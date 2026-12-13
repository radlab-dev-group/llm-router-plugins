"""
Tests for the Codex MCP namespace compatibility layer
(``llm_router_plugins.utils.codex_mcp``).

Covers the flatten/restore library, the ``codex_mcp_compat`` plugin and the
response phase of ``UtilsPipeline``.  The assertions are exact: the layer has
no scoring and no network access, so a tool name either resolves through the
mapping or comes back the very same object it went in as.

Run with:
    pytest tests/test_codex_mcp_compat.py -v
"""

import logging

import pytest

from llm_router_plugins.utils.codex_mcp.compat import (
    MCP_TOOL_MAPPING_PAYLOAD_KEY,
    MCPToolMapping,
    flatten_mcp_tools,
    has_namespace_tools,
    restore_function_call,
    restore_response,
    restore_stream_event,
)
from llm_router_plugins.utils.codex_mcp.config import (
    CODEX_MCP_PREFIX,
    ENABLED_ENV,
    SEPARATOR_ENV,
    enabled_from_env,
    separator_from_env,
)
from llm_router_plugins.utils.codex_mcp.plugin import CodexMcpCompatPlugin
from llm_router_plugins.utils.pipeline import UtilsPipeline
from llm_router_plugins.utils.registry import MAIN_UTILS_REGISTRY


def _namespace(name: str, *tool_names: str) -> dict:
    """One MCP namespace group as the Codex CLI emits it."""
    return {
        "type": "namespace",
        "name": name,
        "description": f"tools of {name}",
        "tools": [
            {
                "type": "function",
                "name": tool_name,
                "description": f"the {tool_name} tool",
                "parameters": {"type": "object", "properties": {}},
            }
            for tool_name in tool_names
        ],
    }


def _function(name: str) -> dict:
    """A flat function tool, as a local backend understands it."""
    return {
        "type": "function",
        "name": name,
        "description": f"the {name} tool",
        "parameters": {"type": "object", "properties": {}},
    }


def _function_call(name: str, call_id: str = "call_1") -> dict:
    """A function-call output item, as a backend echoes it."""
    return {
        "type": "function_call",
        "call_id": call_id,
        "name": name,
        "arguments": "{}",
    }


@pytest.fixture(autouse=True)
def _layer_switch_on(monkeypatch):
    """The switch the plugin reads: on, so every test runs the layer.

    The plugin defaults to on, but the variable is the operator's: a shell
    that exports ``false`` would otherwise decide whether these tests flatten
    or pass through.  The dormant test turns it off again.
    """
    monkeypatch.setenv(ENABLED_ENV, "true")
    monkeypatch.delenv(SEPARATOR_ENV, raising=False)


# ---------------------------------------------------------------- flatten --


def test_flatten_renames_nested_tools():
    payload = {
        "model": "auto_codex",
        "tools": [_namespace("docs", "search", "open")],
    }

    result, mapping = flatten_mcp_tools(payload)

    assert [tool["name"] for tool in result["tools"]] == [
        "docs__search",
        "docs__open",
    ]
    assert all(tool["type"] == "function" for tool in result["tools"])
    assert all("tools" not in tool for tool in result["tools"])
    assert result["tools"][0]["description"] == "the search tool"
    assert result["model"] == "auto_codex"
    assert mapping.tools == {
        "docs__search": ("docs", "search"),
        "docs__open": ("docs", "open"),
    }
    assert mapping.duplicates == []


def test_flatten_preserves_non_namespace_tools():
    payload = {
        "tools": [
            _function("shell"),
            _namespace("docs", "search"),
            {"type": "custom"},
        ]
    }

    result, mapping = flatten_mcp_tools(payload)

    assert result["tools"][0] == _function("shell")
    assert result["tools"][1]["name"] == "docs__search"
    assert result["tools"][2] == {"type": "custom"}
    assert list(mapping.tools) == ["docs__search"]


def test_flatten_without_namespace_tools_returns_empty_mapping():
    payload = {"tools": [_function("shell")]}

    result, mapping = flatten_mcp_tools(payload)

    assert result["tools"] == payload["tools"]
    assert mapping.tools == {}


def test_flatten_keeps_malformed_namespace_groups():
    payload = {
        "tools": [
            {"type": "namespace", "tools": [{"name": "x"}]},
            {"type": "namespace", "name": "docs"},
            {"type": "namespace", "name": "docs", "tools": "not a list"},
        ]
    }

    result, mapping = flatten_mcp_tools(payload)

    assert len(result["tools"]) == 3
    assert mapping.tools == {}


def test_flatten_skips_unnamed_nested_tools():
    payload = {
        "tools": [
            {
                "type": "namespace",
                "name": "docs",
                "tools": [{"type": "function"}, "not a dict", {"name": "ok"}],
            }
        ]
    }

    result, mapping = flatten_mcp_tools(payload)

    assert [tool["name"] for tool in result["tools"]] == ["docs__ok"]
    assert list(mapping.tools) == ["docs__ok"]


def test_flatten_duplicate_flat_name_fails_open():
    payload = {
        "tools": [
            _namespace("docs", "search"),
            _namespace("docs", "search"),
        ]
    }

    result, mapping = flatten_mcp_tools(payload)

    assert len(result["tools"]) == 1
    assert mapping.tools == {"docs__search": ("docs", "search")}
    assert mapping.duplicates == ["docs__search"]


def test_flatten_does_not_mutate_the_original():
    import copy

    payload = {"tools": [_namespace("docs", "search")]}
    original = copy.deepcopy(payload)

    flatten_mcp_tools(payload)

    assert payload == original


def test_has_namespace_tools():
    assert has_namespace_tools([_function("shell")]) is False
    assert has_namespace_tools([_namespace("docs", "search")]) is True
    assert has_namespace_tools("not a list") is False
    assert has_namespace_tools(None) is False


# --------------------------------------------------------------- restore --


def test_restore_response_renames_function_calls():
    mapping = MCPToolMapping(tools={"docs__search": ("docs", "search")})
    response = {
        "id": "resp_1",
        "output": [
            _function_call("docs__search"),
            {"type": "message", "role": "assistant"},
            _function_call("shell", call_id="call_2"),
        ],
    }

    result = restore_response(response, mapping)

    first, second, third = result["output"]
    assert first["name"] == "search"
    assert first["namespace"] == "docs"
    assert first["call_id"] == "call_1"
    assert second is response["output"][1]
    assert third is response["output"][2]
    assert result["id"] == "resp_1"


def test_restore_response_without_changes_returns_same_object():
    mapping = MCPToolMapping(tools={"docs__search": ("docs", "search")})
    response = {"output": [_function_call("shell")]}

    assert restore_response(response, mapping) is response


def test_restore_response_garbage_returns_same_object():
    mapping = MCPToolMapping(tools={"docs__search": ("docs", "search")})

    assert restore_response("not a dict", mapping) == "not a dict"
    assert restore_response({"status": "completed"}, mapping) == {
        "status": "completed"
    }
    assert restore_response({"output": "not a list"}, mapping) == {
        "output": "not a list"
    }


def test_restore_function_call_keeps_unknown_names():
    mapping = MCPToolMapping(tools={"docs__search": ("docs", "search")})
    item = _function_call("shell")

    assert restore_function_call(item, mapping) is item
    assert restore_function_call({"type": "message"}, mapping) is not None


def test_restore_stream_event_renames_the_item():
    mapping = MCPToolMapping(tools={"docs__search": ("docs", "search")})
    event = {
        "type": "response.output_item.added",
        "output_index": 0,
        "item": _function_call("docs__search"),
    }

    result = restore_stream_event(event, mapping)

    assert result["item"]["name"] == "search"
    assert result["item"]["namespace"] == "docs"
    assert result["type"] == "response.output_item.added"
    assert result["output_index"] == 0


def test_restore_stream_event_renames_the_completed_snapshot():
    mapping = MCPToolMapping(tools={"docs__search": ("docs", "search")})
    event = {
        "type": "response.completed",
        "response": {
            "id": "resp_1",
            "output": [_function_call("docs__search")],
        },
    }

    result = restore_stream_event(event, mapping)

    assert result["response"]["output"][0]["name"] == "search"
    assert result["response"]["output"][0]["namespace"] == "docs"
    assert result["response"]["id"] == "resp_1"


def test_restore_stream_event_unchanged_returns_none():
    mapping = MCPToolMapping(tools={"docs__search": ("docs", "search")})

    delta = {
        "type": "response.function_call_arguments.delta",
        "item_id": "fc_1",
        "delta": "{}",
    }
    unknown = {
        "type": "response.output_item.added",
        "item": _function_call("shell"),
    }

    assert restore_stream_event(delta, mapping) is None
    assert restore_stream_event(unknown, mapping) is None
    assert restore_stream_event("not a dict", mapping) is None


# --------------------------------------------------------------- mapping --


def test_mapping_plain_round_trip():
    mapping = MCPToolMapping(
        tools={"docs__search": ("docs", "search")},
        duplicates=["docs__search"],
    )

    plain = mapping.to_plain()

    assert plain == {"docs__search": ["docs", "search"]}
    assert MCPToolMapping.from_plain(plain).tools == mapping.tools


def test_mapping_from_plain_skips_garbage():
    mapping = MCPToolMapping.from_plain(
        {
            "docs__search": ["docs", "search"],
            "docs__open": ["docs"],
            42: ["docs", "open"],
            "docs__bad": ["docs", 7],
        }
    )

    assert mapping.tools == {"docs__search": ("docs", "search")}
    assert MCPToolMapping.from_plain("not a dict").tools == {}
    assert MCPToolMapping.from_plain(None).tools == {}


# --------------------------------------------------------------- config --


def test_config_env_names_are_the_exported_contract():
    """The names the router's run scripts export."""
    assert CODEX_MCP_PREFIX == "LLM_ROUTER_CODEX_MCP_"
    assert ENABLED_ENV == "LLM_ROUTER_CODEX_MCP_ENABLED"
    assert SEPARATOR_ENV == "LLM_ROUTER_CODEX_MCP_SEPARATOR"


def test_enabled_defaults_to_on(monkeypatch):
    monkeypatch.delenv(ENABLED_ENV, raising=False)

    assert enabled_from_env() is True


def test_enabled_reads_the_word_tables(monkeypatch):
    for value in ("1", "true", "yes", "on", "TRUE", " On "):
        monkeypatch.setenv(ENABLED_ENV, value)
        assert enabled_from_env() is True

    for value in ("0", "false", "no", "off"):
        monkeypatch.setenv(ENABLED_ENV, value)
        assert enabled_from_env() is False


def test_enabled_unrecognized_is_read_as_on(monkeypatch, caplog):
    monkeypatch.setenv(ENABLED_ENV, "maybe")

    with caplog.at_level(logging.WARNING):
        assert enabled_from_env(logger=logging.getLogger("codex_mcp")) is True

    assert ENABLED_ENV in caplog.text
    assert "maybe" in caplog.text


def test_separator_defaults_to_the_double_underscore(monkeypatch):
    monkeypatch.delenv(SEPARATOR_ENV, raising=False)
    assert separator_from_env() == "__"

    monkeypatch.setenv(SEPARATOR_ENV, "   ")
    assert separator_from_env() == "__"


def test_separator_reads_what_the_operator_set(monkeypatch):
    monkeypatch.setenv(SEPARATOR_ENV, ".")
    assert separator_from_env() == "."


# --------------------------------------------------------------- plugin --


def test_plugin_is_registered():
    assert MAIN_UTILS_REGISTRY["codex_mcp_compat"] is CodexMcpCompatPlugin


def test_plugin_apply_flattens_and_stashes():
    plugin = CodexMcpCompatPlugin()
    payload = {"model": "auto_codex", "tools": [_namespace("docs", "search")]}

    result = plugin.apply(payload)

    assert result["tools"][0]["name"] == "docs__search"
    assert result[MCP_TOOL_MAPPING_PAYLOAD_KEY] == {
        "docs__search": ["docs", "search"]
    }
    assert "_mcp_tool_mapping" not in payload


def test_plugin_apply_without_namespaces_returns_same_object():
    plugin = CodexMcpCompatPlugin()
    payload = {"tools": [_function("shell")]}

    assert plugin.apply(payload) is payload


def test_plugin_apply_without_tools_returns_same_object():
    plugin = CodexMcpCompatPlugin()
    payload = {"model": "auto_codex", "input": []}

    assert plugin.apply(payload) is payload
    assert plugin.apply("not a dict") == "not a dict"


def test_plugin_is_dormant_when_the_switch_is_off(monkeypatch):
    monkeypatch.setenv(ENABLED_ENV, "false")
    plugin = CodexMcpCompatPlugin()
    payload = {"model": "auto_codex", "tools": [_namespace("docs", "search")]}

    assert plugin.apply(payload) is payload
    assert MCP_TOOL_MAPPING_PAYLOAD_KEY not in payload


def test_plugin_construction_logs_the_active_state(caplog):
    with caplog.at_level(logging.INFO):
        CodexMcpCompatPlugin(logger=logging.getLogger("codex_mcp"))

    assert "codex_mcp_compat: active" in caplog.text
    assert "separator '__'" in caplog.text


def test_plugin_construction_logs_the_dormant_state(monkeypatch, caplog):
    monkeypatch.setenv(ENABLED_ENV, "false")

    with caplog.at_level(logging.INFO):
        CodexMcpCompatPlugin(logger=logging.getLogger("codex_mcp"))

    assert "codex_mcp_compat: dormant" in caplog.text
    assert ENABLED_ENV in caplog.text


def test_plugin_apply_uses_the_separator_from_the_environment(monkeypatch):
    monkeypatch.setenv(SEPARATOR_ENV, "_")
    plugin = CodexMcpCompatPlugin()

    result = plugin.apply({"tools": [_namespace("docs", "search")]})

    assert result["tools"][0]["name"] == "docs_search"
    assert result[MCP_TOOL_MAPPING_PAYLOAD_KEY] == {
        "docs_search": ["docs", "search"]
    }


def test_plugin_apply_logs_the_summary(caplog):
    plugin = CodexMcpCompatPlugin(logger=logging.getLogger("codex_mcp"))
    payload = {
        "tools": [
            _namespace("docs", "search"),
            _namespace("docs", "search"),
        ]
    }

    with caplog.at_level(logging.INFO):
        plugin.apply(payload)

    assert "flattened 1 namespaced tool(s)" in caplog.text
    assert "duplicate flat tool name" in caplog.text


def test_plugin_restore_methods_take_plain_mapping():
    plugin = CodexMcpCompatPlugin()
    mapping = {"docs__search": ["docs", "search"]}

    response = plugin.restore_response(
        {"output": [_function_call("docs__search")]}, mapping
    )
    assert response["output"][0]["name"] == "search"
    assert response["output"][0]["namespace"] == "docs"

    event = plugin.rewrite_stream_event(
        {
            "type": "response.output_item.done",
            "item": _function_call("docs__search"),
        },
        mapping,
    )
    assert event["item"]["name"] == "search"

    assert (
        plugin.rewrite_stream_event(
            {"type": "response.completed", "response": {"output": []}},
            mapping,
        )
        is None
    )


# ------------------------------------------------------------- pipeline --


def _stub_plugin():
    """A utility plugin without any response hook."""

    class _Stub:
        name = "stub"

        def apply(self, payload, model_config=None, **kwargs):
            return payload

    return _Stub()


def test_pipeline_apply_flattens_and_response_phase_restores():
    pipeline = UtilsPipeline(plugin_names=[], logger=logging.getLogger("p"))
    pipeline._instances = [CodexMcpCompatPlugin(), _stub_plugin()]

    payload = pipeline.apply(
        {"model": "auto_codex", "tools": [_namespace("docs", "search")]}
    )
    mapping = payload.pop(MCP_TOOL_MAPPING_PAYLOAD_KEY)

    restored = pipeline.restore_response(
        {"output": [_function_call("docs__search")]}, mapping
    )
    assert restored["output"][0]["name"] == "search"

    event = pipeline.rewrite_stream_event(
        {
            "type": "response.output_item.added",
            "item": _function_call("docs__search"),
        },
        mapping,
    )
    assert event["item"]["namespace"] == "docs"
    assert event["item"]["name"] == "search"


def test_pipeline_response_phase_without_hooks_is_the_identity():
    pipeline = UtilsPipeline(plugin_names=[], logger=logging.getLogger("p"))
    pipeline._instances = [_stub_plugin()]

    body = {"output": [_function_call("docs__search")]}

    assert pipeline.restore_response(body, {}) is body
    assert pipeline.rewrite_stream_event({"type": "x"}, {}) is None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

# Codex MCP tool compatibility (`codex_mcp_compat`)

The Codex CLI sends the tools of its connected MCP servers as **namespace tool
groups** in the OpenAI Responses API request — one
`{"type": "namespace", "name": "<server>", "tools": [...]}` entry per server.
OpenAI's own endpoint and the CLI agree on that shape; a local backend
(llama.cpp, vLLM, Ollama) understands the flat `{"type": "function", ...}`
definition and nothing else, and when the call comes back the CLI needs the
function-call identity it declared, not the name the backend saw.

This package is the translation between the two:

```text
Codex CLI ──POST /v1/responses──▶ llm-router ──▶ llama.cpp
  tools: [{type: "namespace",          flatten            function_call
          name: "docs",                                     name: "docs__search"}
          tools: [{name: "search"}]}]  ◀── restore ──      name+namespace
```

## What the layer does

**On the way in**, [`compat.py`](compat.py) flattens every namespace group:
each nested tool becomes a flat function tool named
`<namespace>__<name>`, and the flat → `(namespace, name)` pair is recorded in
an `MCPToolMapping`. The mapping has to live for the lifetime of **one HTTP
request** — concurrent Codex sessions may use different tool sets — so it is
never stored globally.

**On the way back**, the same module restores what the backend echoed:

- `restore_response()` — a non-streaming body: every `function_call` item of
  `output[]` whose name is in the mapping gets its original `name` back plus a
  separate `namespace` field. `call_id` is never touched, so tool results keep
  correlating.
- `restore_stream_event()` — one parsed SSE event of a stream: the `item` of
  `response.output_item.added` / `response.output_item.done` and the
  `response.output` snapshot of `response.completed` / `response.in_progress`.
  `response.function_call_arguments.delta` / `.done` carry no name and are
  left alone. The SSE framing around the event belongs to the host's filter.

Both directions are fail-open: an item whose name is not in the mapping comes
back the very same object it went in as, a request without namespace tools is
returned untouched, and a mapping that cannot be read degrades the restore
rather than raising.

## The pieces

| Piece            | Role                                                                            |
| ---------------- | ------------------------------------------------------------------------------- |
| `compat.py`      | the library: flatten, restore, the mapping and its plain-dict wire form          |
| `config.py`      | the two environment variables — the switch and the separator — read at construction |
| `plugin.py`      | `CodexMcpCompatPlugin` — the `apply()` hook plus the two response hooks          |
| `registry.py`    | the plugin under the name `codex_mcp_compat` in `MAIN_UTILS_REGISTRY`            |
| `pipeline.py`    | `UtilsPipeline.restore_response()` / `.rewrite_stream_event()` — the response phase |

The plugin's `apply()` flattens and stashes the mapping under the internal
payload key `_mcp_tool_mapping` (`MCP_TOOL_MAPPING_PAYLOAD_KEY`). The router
pops that key right after the utils pipeline runs, carries it in its
per-request context, lifts it out again on the response side and calls the
pipeline's response hooks with it — so the key never reaches the provider and
the plugin never imports the host. The router spells the same key string in
`llm_router_lib.data_models.constants`; the two literals are one contract.

## Wiring it into the router

1. The package is installed next to the router (`pip install -e .` from this
   repository).
2. The plugin joins the request pipeline — after the routing plugins, so the
   classifier keeps reading the tool shape the CLI sent:

   ```bash
   export LLM_ROUTER_UTILS_PLUGINS_PIPELINE="agentic_routing_codex,codex_mcp_compat"
   ```

3. The layer is active from here — listing the plugin was the switch.  The
   off switch, `LLM_ROUTER_CODEX_MCP_ENABLED="false"`, turns it back off
   without leaving the pipeline.

4. The router side is the response leg: the endpoint restores a
   non-streaming body after its response conversion, and a stream — which is
   what the Codex CLI sends by default — passes through an SSE filter built
   from the same per-request mapping. Both hooks exist in `llm-router`
   (`EndpointWithHttpRequestI._restore_mcp_tool_identities`,
   `core/sse_rewriter.py`, `core/stream_handler.py`).
5. The backend serves the Responses API (`POST /v1/responses`) and the models
   config declares `tool_calling: true` for it.

A failover replay is safe because the flatten only touches `"namespace"`
entries — re-flattening an already flat payload is a no-op.

## The two environment variables

| Variable                         | Default | Meaning                                                                                                   |
| -------------------------------- | ------- | ----------------------------------------------------------------------------------------------------------- |
| `LLM_ROUTER_CODEX_MCP_ENABLED`   | `true`    | Off switch — listing the plugin turns the layer on; `false` turns it back off without leaving the pipeline. `1/0`, `true/false`, `yes/no`, `on/off`; an unrecognized value is logged and read as on. |
| `LLM_ROUTER_CODEX_MCP_SEPARATOR` | `__`    | The join between a namespace and a tool name when flattening; blank falls back to `__`.                     |

Listing the plugin is the switch: it is active from the moment the pipeline
lists it, and the construction logs the resolved state.  `false` is the off
switch — a deployment that wants the plugin loaded but dormant, or is rolling
the layer back without touching the pipeline list.  With the layer active, a
request that carries no `"namespace"` tool is still returned by `apply()`
untouched, so the cost is one scan of the tool list.

## Verifying against real traffic

The restored identity — `name` plus a separate `namespace` field — is the
shape `restore_function_call` writes and what the CLI's dispatch reads. It is
the one contract worth checking against a capture before a deployment: dump a
real request with an MCP server connected
(`scripts/plugins/auto_codex/payload_parser/export_payloads.py`), confirm the
namespace tool shape the CLI emits, and confirm the `function_call` items the
CLI accepts after a round trip. Everything else in the layer is mechanical.

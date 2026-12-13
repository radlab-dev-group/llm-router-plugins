"""
Codex MCP namespace compatibility for the OpenAI Responses API.

The package holds the two halves of one translation: :mod:`compat` is the
library that flattens namespaced MCP tool definitions and restores the
function-call identities a backend echoes back, and :mod:`plugin` is the
utility plugin the router's ``UtilsPipeline`` runs on every request.
"""

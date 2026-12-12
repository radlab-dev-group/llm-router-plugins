"""
Central registry for util plugins.
"""

from typing import Any, Dict, Optional

from llm_router_plugins.utils.codex_mcp.plugin import (
    CodexMcpCompatPlugin,
)
from llm_router_plugins.utils.knowledge.agentic_knowledge import (
    AgenticKnowledgePlugin,
)
from llm_router_plugins.utils.rag.langchain_plugin import LangchainRAGPlugin
from llm_router_plugins.utils.routing.agentic_routing.claude_code.plugin import (
    ClaudeCodeRoutingPlugin,
)
from llm_router_plugins.utils.routing.agentic_routing.codex.plugin import (
    CodexRoutingPlugin,
)
from llm_router_plugins.utils.routing.semantic_biencoder.semantic_biencoder_routing import (
    SemanticBiEncoderRoutingPlugin,
)
from llm_router_plugins.utils.routing.simple_semantic.simple_semantic_routing import (
    SimpleSemanticRoutingPlugin,
)

MAIN_UTILS_REGISTRY = {
    LangchainRAGPlugin.name: LangchainRAGPlugin,
    AgenticKnowledgePlugin.name: AgenticKnowledgePlugin,
    ClaudeCodeRoutingPlugin.name: ClaudeCodeRoutingPlugin,
    CodexRoutingPlugin.name: CodexRoutingPlugin,
    CodexMcpCompatPlugin.name: CodexMcpCompatPlugin,
    SimpleSemanticRoutingPlugin.name: SimpleSemanticRoutingPlugin,
    SemanticBiEncoderRoutingPlugin.name: SemanticBiEncoderRoutingPlugin,
}

UTILS_HOSTS_DEFINITION: Dict[str, Optional[str]] = {}

# Runtime session cache – filled by the registrator.
UTILS_REGISTRY_SESSION: Dict[str, Any] = {}

"""
Constants shared across routing plugins.
"""

from llm_router_plugins.constants import MAIN_ENV_PREFIX

# Prefix used for all semantic-routing environment variable names.  Composed
# from the root prefix rather than spelled out, so the four below move with it
# if the host's prefix ever moves; spelled out here, they would go on reading
# variables nothing exports, with no error, because every read has a default.
# Individual env vars are constructed via f-string at the call site:
#   f"{SEMANTIC_ROUTING_PREFIX}COMPLEXITY_THRESHOLDS"
SEMANTIC_ROUTING_PREFIX = f"{MAIN_ENV_PREFIX}ROUTING_SEMANTIC_"

# Prefix for BiEncoder-specific semantic routing environment variables.
SEMANTIC_BIENCODER_ROUTING_PREFIX = f"{SEMANTIC_ROUTING_PREFIX}BIENCODER_"

# Base prefix for agentic-routing environment variable names. It is kept as the
# base of the Codex prefix below, which is part of the deployed env-var contract.
AGENTIC_ROUTING_PREFIX = f"{SEMANTIC_ROUTING_PREFIX}AGENTIC_"

# Prefix for Codex-agentic routing environment variable names.
AGENTIC_CODEX_ROUTING_PREFIX = f"{AGENTIC_ROUTING_PREFIX}CODEX_"

# Prefix for Claude Code model-swap environment variable names.
AGENTIC_CLAUDE_CODE_ROUTING_PREFIX = f"{AGENTIC_ROUTING_PREFIX}CLAUDE_CODE_"

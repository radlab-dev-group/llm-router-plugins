"""
The environment configuration of the Codex MCP compatibility plugin.

Two variables under the plugin's own prefix decide whether the flatten/restore
layer runs and how it names the tools it flattens:

* ``LLM_ROUTER_CODEX_MCP_ENABLED`` — the off switch, **on by default**.
  Listing ``codex_mcp_compat`` in ``LLM_ROUTER_UTILS_PLUGINS_PIPELINE``
  turns the layer on — the pipeline list is the opt-in — and ``false``
  here turns it back off without leaving the pipeline: the rollback that
  does not touch the plugin list, for a deployment that wants the plugin
  loaded but dormant.  With the switch off, ``apply`` returns every payload
  the very same object it was handed.  Booleans accept ``1/0``,
  ``true/false``, ``yes/no``, ``on/off`` in any case — the vocabulary of
  :mod:`llm_router_plugins.utils.config_primitives` — and an unrecognized
  value is logged and read as on rather than raised, because a typo in a
  run script must not take the router's pipeline down at construction.
* ``LLM_ROUTER_CODEX_MCP_SEPARATOR`` — the join between a namespace name and a
  tool name, default ``__``.  A deployment whose backend allow-list already
  knows ``docs_search``-style flat names can set ``_`` here and the mapping
  follows.

Both are read once, at plugin construction — the way every other plugin
setting is read — so a running router picks up a change only on restart.

The prefix is composed from :data:`~llm_router_plugins.constants.MAIN_ENV_PREFIX`
rather than spelled out, the same composition every other layer uses.
"""

import logging
import os
from typing import Optional

from llm_router_plugins.constants import MAIN_ENV_PREFIX
from llm_router_plugins.utils.codex_mcp.compat import DEFAULT_TOOL_NAME_SEPARATOR
from llm_router_plugins.utils.config_primitives import parse_boolean

#: Prefix of every environment variable this plugin reads, composed from the
#: root prefix the host's run scripts export (see
#: :mod:`llm_router_plugins.constants`).
CODEX_MCP_PREFIX = f"{MAIN_ENV_PREFIX}CODEX_MCP_"

#: The off switch: the layer runs whenever the pipeline lists the plugin,
#: and ``false`` here turns it back off.
ENABLED_ENV = f"{CODEX_MCP_PREFIX}ENABLED"

#: The join between a namespace name and a tool name.
SEPARATOR_ENV = f"{CODEX_MCP_PREFIX}SEPARATOR"


def enabled_from_env(logger: Optional[logging.Logger] = None) -> bool:
    """
    Read the off switch ``LLM_ROUTER_CODEX_MCP_ENABLED``.

    Parameters
    ----------
    logger : logging.Logger, optional
        Logger for the unrecognized-value warning.

    Returns
    -------
    bool
        ``True`` when the flatten/restore layer runs.  On when the variable
        is unset, empty or blank — listing the plugin in the pipeline is the
        opt-in —; an unrecognized value is logged and read as on.
    """
    raw = (os.environ.get(ENABLED_ENV) or "").strip()
    if not raw:
        return True
    parsed = parse_boolean(raw)
    if parsed is None:
        if logger:
            logger.warning(
                "%s: unrecognized value %r — read as on",
                ENABLED_ENV,
                raw,
            )
        return True
    return parsed


def separator_from_env() -> str:
    """
    Read the tool-name join ``LLM_ROUTER_CODEX_MCP_SEPARATOR``.

    Returns
    -------
    str
        The join between namespace and tool name, or
        :data:`~llm_router_plugins.utils.codex_mcp.compat
        .DEFAULT_TOOL_NAME_SEPARATOR` when the variable is unset, empty or
        blank — a blank separator would join the two names into one.
    """
    return (os.environ.get(SEPARATOR_ENV) or "").strip() or (
        DEFAULT_TOOL_NAME_SEPARATOR
    )

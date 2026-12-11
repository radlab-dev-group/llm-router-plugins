"""
Central registry for guardrail plugins.

It mirrors the structure used for maskers:
* ``MAIN_GUARDRAILS_REGISTRY`` – static mapping from plugin names to their
  factory classes (imported from the concrete plugin modules).
* ``GUARDRAILS_REGISTRY_SESSION`` – mutable mapping that holds instantiated
  plugin objects for the current runtime session.
"""

from typing import Any, Dict, Optional

from llm_router_plugins.guardrails.nask.nask_guard_plugin import (
    GUARDRAIL_NASK_GUARD_HOST,
    NASKGuardPlugin,
)
from llm_router_plugins.guardrails.speakleash.sojka_guard_plugin import (
    GUARDRAIL_SOJKA_GUARD_HOST,
    SojkaGuardPlugin,
)

MAIN_GUARDRAILS_REGISTRY = {
    # Model is licensed under CC BY-NC-SA 4.0.
    NASKGuardPlugin.name: NASKGuardPlugin,
    SojkaGuardPlugin.name: SojkaGuardPlugin,
}

GUARDRAILS_HOSTS_DEFINITION: Dict[str, Optional[str]] = {
    NASKGuardPlugin.name: GUARDRAIL_NASK_GUARD_HOST,
    SojkaGuardPlugin.name: GUARDRAIL_SOJKA_GUARD_HOST,
}

# Runtime session cache – filled by the registrator.
GUARDRAILS_REGISTRY_SESSION: Dict[str, Any] = {}

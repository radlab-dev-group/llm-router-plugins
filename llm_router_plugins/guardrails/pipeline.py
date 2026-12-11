"""
Executable pipeline for guardrail plugins.

The resolution of the names it was given belongs to
:class:`~llm_router_plugins.plugin_registry.PluginPipeline`.  What the guardrail
layer does with the instances it resolved is ``apply``.
"""

from typing import Dict, Tuple

from llm_router_plugins.guardrails.plugin_registrator import GuardrailRegistry
from llm_router_plugins.plugin_registry import PluginPipeline


class GuardrailPipeline(PluginPipeline):
    """
    Asks the guardrails in order and stops at the first refusal.

    A guardrail does not transform the payload, it reads it: every guardrail is
    asked about the payload the caller handed in rather than about the answer of
    the one before it, so the order decides which refusal is reported and nothing
    else.
    """

    _registry = GuardrailRegistry

    def apply(self, payload: Dict) -> Tuple[bool, Dict]:
        """
        Ask every guardrail in order.

        Parameters
        ----------
        payload : Dict
            The data every guardrail evaluates.

        Returns
        -------
        tuple
            ``(True, {})`` when every guardrail approved the payload, or
            ``(False, response)`` from the first that did not.  The second element
            is that guardrail's own response, which is where its reason is read.
        """
        for guardrail in self._instances:
            is_safe, message = guardrail.apply(payload)
            if not is_safe:
                return False, message
        return True, {}

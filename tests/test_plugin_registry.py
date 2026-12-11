"""
Tests for the registry the three plugin layers share and the pipeline that
resolves through it (``llm_router_plugins.plugin_registry``).

The behaviour is exercised through a registry built here, because registering a
real plugin means building the fast masker's rules; the three real layers are
exercised for their wiring — which mapping, which word, which log tag — and for
the one regression the merge fixes.

Run with:
    pytest tests/test_plugin_registry.py -v
"""

import importlib
import logging
from typing import Any, Dict, List, Optional

import pytest

from llm_router_plugins.guardrails.pipeline import GuardrailPipeline
from llm_router_plugins.guardrails.plugin_registrator import GuardrailRegistry
from llm_router_plugins.maskers.pipeline import MaskerPipeline
from llm_router_plugins.maskers.plugin_registrator import MaskerRegistry
from llm_router_plugins.plugin_registry import PluginPipeline, PluginRegistry
from llm_router_plugins.utils.pipeline import UtilsPipeline
from llm_router_plugins.utils.plugin_registrator import UtilsRegistry

LOGGER = logging.getLogger("test.plugin_registry")


# --------------- stand-ins for the plugins and the layers


class _Recorder:
    """A plugin that remembers every logger it was built with."""

    built: List[Optional[logging.Logger]] = []

    def __init__(self, logger: Optional[logging.Logger] = None):
        _Recorder.built.append(logger)


@pytest.fixture(autouse=True)
def fresh_recorder():
    """Empty the recorded loggers, so each test reads only its own."""
    _Recorder.built.clear()
    yield
    _Recorder.built.clear()


class _Masker:
    """A masker: it stamps the payload and reports what it undid."""

    def __init__(self, tag: str, mappings: Dict[str, str]):
        self._tag = tag
        self._mappings = mappings

    def apply(self, payload: Any, **kwargs: Any):
        return f"{payload}{self._tag}", dict(self._mappings)


class _Guardrail:
    """A guardrail: it reads the payload and answers safe or not."""

    def __init__(self, safe: bool, reason: str):
        self._safe = safe
        self._reason = reason

    def apply(self, payload: Any, **kwargs: Any):
        return self._safe, {"reason": self._reason}


class _Utility:
    """A utility: it rewrites the payload, and sees what the ones behind it got."""

    def __init__(self, tag: str):
        self._tag = tag
        self.seen: List[Any] = []

    def apply(self, payload: Any, **kwargs: Any):
        self.seen.append(payload)
        return {**payload, self._tag: True}


def _registry_of(noun: str, factories: Dict[str, Any]) -> type:
    """Build a registry over *factories* that names its plugins *noun*."""
    return type(
        "TestRegistry",
        (PluginRegistry,),
        {
            "_noun": noun,
            "_log_tag": noun,
            "_factories": factories,
            "_session": {},
        },
    )


def _pipeline_of(base: type, registry: type) -> type:
    """Build a pipeline of *base* that resolves through *registry*."""
    return type("TestPipeline", (base,), {"_registry": registry})


def _built(**instances: Any) -> Dict[str, Any]:
    """A factory mapping that hands out the given instances."""
    return {
        name: (lambda plugin: lambda logger=None: plugin)(instance)
        for name, instance in instances.items()
    }


# --------------- PluginRegistry


class TestPluginRegistry:
    def test_register_builds_one_instance_and_keeps_it(self):
        registry = _registry_of("masker", {"fast_masker": _Recorder})
        registry.register("fast_masker")

        assert registry.list_plugins() == ["fast_masker"]
        assert isinstance(registry.get("fast_masker"), _Recorder)

    def test_register_is_idempotent(self):
        """
        A second call must not build a second instance.

        Two maskers in one pipeline would each hold their own rule cache and
        their own mappings, and the pipeline would report the mappings of
        whichever ran last.
        """
        registry = _registry_of("masker", {"fast_masker": _Recorder})
        registry.register("fast_masker")
        first = registry.get("fast_masker")
        built = len(_Recorder.built)

        registry.register("fast_masker")

        assert registry.get("fast_masker") is first
        assert registry.list_plugins() == ["fast_masker"]
        assert len(_Recorder.built) == built

    def test_register_needs_no_logger(self):
        """
        The logger is optional in name and in fact.

        The one line the registry writes is behind a guard, and the plugin's own
        constructor takes the logger as optional too.
        """
        registry = _registry_of("masker", {"fast_masker": _Recorder})
        registry.register("fast_masker")

        assert _Recorder.built[-1] is None
        assert registry.list_plugins() == ["fast_masker"]

    def test_the_logger_reaches_the_constructor_and_the_one_line(self, caplog):
        registry = _registry_of("masker", {"fast_masker": _Recorder})

        with caplog.at_level(logging.INFO):
            registry.register("fast_masker", logger=LOGGER)

        assert _Recorder.built[-1] is LOGGER
        assert (
            "[masker] Registered masker 'fast_masker' as instance '_Recorder'"
            in caplog.text
        )

    def test_an_unknown_name_names_the_names_the_layer_knows(self):
        registry = _registry_of("guardrail", {"nask_guard": _Recorder})

        with pytest.raises(KeyError) as raised:
            registry.register("nope")

        message = str(raised.value)
        assert "guardrail 'nope' not found in registry" in message
        assert "nask_guard" in message

    def test_an_unregistered_name_names_what_the_session_holds(self):
        registry = _registry_of("utility plugin", {"agentic_knowledge": _Recorder})
        registry.register("agentic_knowledge")

        with pytest.raises(KeyError) as raised:
            registry.get("langchain_rag")

        message = str(raised.value)
        assert "Utility plugin 'langchain_rag' not found in registry" in message
        assert "agentic_knowledge" in message

    def test_list_plugins_keeps_the_order_the_names_arrived_in(self):
        registry = _registry_of(
            "utility plugin", _built(first=_Utility("1"), second=_Utility("2"))
        )

        registry.register("second")
        registry.register("first")

        assert registry.list_plugins() == ["second", "first"]


# --------------- the three layers


LAYERS = [
    pytest.param(
        MaskerRegistry,
        "llm_router_plugins.maskers.registry",
        "MAIN_MASKERS_REGISTRY",
        "MASKERS_REGISTRY_SESSION",
        "masker",
        id="maskers",
    ),
    pytest.param(
        GuardrailRegistry,
        "llm_router_plugins.guardrails.registry",
        "MAIN_GUARDRAILS_REGISTRY",
        "GUARDRAILS_REGISTRY_SESSION",
        "guardrail",
        id="guardrails",
    ),
    pytest.param(
        UtilsRegistry,
        "llm_router_plugins.utils.registry",
        "MAIN_UTILS_REGISTRY",
        "UTILS_REGISTRY_SESSION",
        "utils",
        id="utilities",
    ),
]


@pytest.mark.parametrize("registry, module, factories, session, tag", LAYERS)
def test_each_layer_points_at_the_mappings_its_module_declares(
    registry, module, factories, session, tag
):
    """
    The class fills the mapping the module declares, not a copy of it.

    A deployment reads ``MASKERS_REGISTRY_SESSION`` by import to see what was
    built; a subclass holding a dict of its own would leave that mapping empty.
    """
    declared = importlib.import_module(module)

    assert registry._factories is getattr(declared, factories)
    assert registry._session is getattr(declared, session)
    assert registry._log_tag == tag
    assert registry._noun in ("masker", "guardrail", "utility plugin")


@pytest.mark.parametrize("registry, module, factories, session, tag", LAYERS)
def test_a_plugin_registers_without_a_logger(
    registry, module, factories, session, tag, monkeypatch
):
    """
    The regression the merge fixes.

    ``MaskerRegistry.register`` typed its ``logger`` parameter
    ``Optional[logging.Logger]`` and gave it no default, then called
    ``logger.info`` two lines later unguarded: ``register("fast_masker")``
    raised ``TypeError`` for the missing argument, and
    ``register("fast_masker", logger=None)`` — the value its own annotation
    promised was allowed — raised ``AttributeError: 'NoneType' object has no
    attribute 'info'``.  Its two siblings defaulted the parameter and guarded the
    call.  The factory is faked so no masker's rules are compiled.
    """
    built: List[Optional[logging.Logger]] = []

    class StandIn:
        def __init__(self, logger: Optional[logging.Logger] = None):
            built.append(logger)

    monkeypatch.setattr(registry, "_factories", {"stand_in": StandIn})
    monkeypatch.setattr(registry, "_session", {})

    registry.register(name="stand_in")

    assert built == [None]
    assert registry.list_plugins() == ["stand_in"]


@pytest.mark.parametrize(
    "pipeline, registry",
    [
        pytest.param(MaskerPipeline, MaskerRegistry, id="maskers"),
        pytest.param(GuardrailPipeline, GuardrailRegistry, id="guardrails"),
        pytest.param(UtilsPipeline, UtilsRegistry, id="utilities"),
    ],
)
def test_each_pipeline_resolves_through_its_own_layer(pipeline, registry):
    """A masker pipeline that resolved guardrails would mask nothing."""
    assert pipeline._registry is registry


# --------------- what each layer's apply does with the instances


class TestMaskerPipeline:
    def test_the_mappings_of_every_masker_are_merged(self):
        pipeline = _pipeline_of(
            MaskerPipeline,
            _registry_of(
                "masker",
                _built(
                    first=_Masker("A", {"ssn": "1"}),
                    second=_Masker("B", {"iban": "2"}),
                ),
            ),
        )(["first", "second"], LOGGER)

        assert pipeline.apply("payload") == ("payloadAB", {"ssn": "1", "iban": "2"})

    def test_an_empty_list_returns_the_payload_untouched(self):
        pipeline = _pipeline_of(MaskerPipeline, _registry_of("masker", {}))(
            [], LOGGER
        )

        assert pipeline.apply("payload") == ("payload", {})


class TestGuardrailPipeline:
    def test_the_pipeline_approves_when_every_guardrail_does(self):
        pipeline = _pipeline_of(
            GuardrailPipeline,
            _registry_of(
                "guardrail",
                _built(first=_Guardrail(True, ""), second=_Guardrail(True, "")),
            ),
        )(["first", "second"], LOGGER)

        assert pipeline.apply({"text": "hi"}) == (True, {})

    def test_the_pipeline_stops_at_the_first_refusal(self):
        pipeline = _pipeline_of(
            GuardrailPipeline,
            _registry_of(
                "guardrail",
                _built(
                    first=_Guardrail(False, "too much pii"),
                    second=_Guardrail(True, ""),
                ),
            ),
        )(["first", "second"], LOGGER)

        assert pipeline.apply({"text": "hi"}) == (False, {"reason": "too much pii"})

    def test_an_empty_list_approves(self):
        pipeline = _pipeline_of(GuardrailPipeline, _registry_of("guardrail", {}))(
            [], LOGGER
        )

        assert pipeline.apply({"text": "hi"}) == (True, {})


class TestUtilityPipeline:
    def test_each_plugin_sees_the_payload_the_one_before_it_returned(self):
        first, second = _Utility("routed"), _Utility("injected")
        pipeline = _pipeline_of(
            UtilsPipeline,
            _registry_of("utility plugin", _built(first=first, second=second)),
        )(["first", "second"], LOGGER)

        assert pipeline.apply({"model": "old"}, model_config=None) == {
            "model": "old",
            "routed": True,
            "injected": True,
        }
        assert first.seen == [{"model": "old"}]
        assert second.seen == [{"model": "old", "routed": True}]

    def test_an_empty_list_returns_the_payload_untouched(self):
        pipeline = _pipeline_of(UtilsPipeline, _registry_of("utility plugin", {}))(
            [], LOGGER
        )

        assert pipeline.apply({"model": "old"}) == {"model": "old"}


# --------------- PluginPipeline


class TestPipelineResolution:
    def test_construction_registers_every_name(self):
        """
        A pipeline resolves its names, so a caller never registers anything.

        This is also the only place the resolution is allowed to be expensive: a
        plugin is built once here rather than on every request.
        """
        registry = _registry_of("utility plugin", _built(first=_Utility("first")))
        _pipeline_of(PluginPipeline, registry)(["first"], LOGGER)

        assert registry.list_plugins() == ["first"]

    def test_a_second_pipeline_over_the_same_names_does_not_rebuild(self):
        registry = _registry_of(
            "utility plugin",
            _built(first=_Utility("first"), second=_Utility("second")),
        )
        _pipeline_of(PluginPipeline, registry)(["first"], LOGGER)
        before = registry.get("first")

        _pipeline_of(PluginPipeline, registry)(["first"], LOGGER)

        assert registry.get("first") is before
        assert registry.list_plugins() == ["first"]

    def test_the_names_run_in_the_order_they_were_given(self):
        """A pipeline is an order, and the payload is threaded through it."""
        registry = _registry_of(
            "utility plugin",
            _built(first=_Utility("first"), second=_Utility("second")),
        )
        pipeline = _pipeline_of(UtilsPipeline, registry)(["second", "first"], LOGGER)

        assert list(pipeline.apply({})) == ["second", "first"]

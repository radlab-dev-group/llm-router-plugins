"""
Tests for the environment-variable prefix the plugin layers read through
(``llm_router_plugins.constants``).

The value is a contract with the host rather than a name the package chose: the
router's run script exports the variables, so a deployment that already sets
``LLM_ROUTER_*`` would stop being read if the prefix moved, with no error,
because every read carries a default.  Nothing else in the suite pinned it - no
test set any of the eleven variables the four modules read - so the value is
pinned here on its own, and the composition is pinned by importing each module
under a variable of its own.

Run with:
    pytest tests/test_constants.py -v
"""

import ast
import contextlib
import importlib
import os
import pathlib
from typing import Any, Dict, Iterator, List, Optional, Tuple

import pytest

from llm_router_plugins.constants import MAIN_ENV_PREFIX

ROOT = pathlib.Path(__file__).resolve().parents[1]

#: The trees whose source the last test reads.  The package and the scripts
#: that drive it: both compose the prefix now, and a script that spelled it
#: out would keep working while the package moved.
SCAN_ROOTS = (ROOT / "llm_router_plugins", ROOT / "scripts")


def _env(name: str) -> str:
    """The variable a suffix names.

    Built from the constant rather than spelled out, because spelling it out
    here would make the composition test pass whatever the constant held; the
    literal is pinned by the test below instead.
    """
    return f"{MAIN_ENV_PREFIX}{name}"


@contextlib.contextmanager
def _environment(variables: Dict[str, Optional[str]]) -> Iterator[None]:
    """Apply the values to the prefixed environment, then put it back.

    A ``None`` value means the variable must be unset, which is not the same as
    leaving it alone: a developer's shell exports these, and the README's
    LangChain section is a list of them.
    """
    prefixed = {_env(name): value for name, value in variables.items()}
    previous = {name: os.environ.get(name) for name in prefixed}
    for name, value in prefixed.items():
        if value is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = value
    try:
        yield
    finally:
        for name, value in previous.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def _read(module_name: str, variables: Dict[str, Optional[str]]) -> Dict[str, Any]:
    """Reload a plugin module under the given environment, as a dict.

    The four modules read their settings at import time, so seeing what a
    variable does means importing it under that variable.  The dict is copied
    out rather than the module returned because ``importlib.reload``
    re-executes into the same object, and the module is reloaded once more
    afterwards so the rest of the suite - which imports these same modules -
    does not inherit what this test set.
    """
    with _environment(variables):
        module = importlib.reload(importlib.import_module(module_name))
        snapshot = dict(vars(module))
    importlib.reload(importlib.import_module(module_name))
    return snapshot


def test_the_prefix_is_the_one_the_host_exports():
    """The value, on its own, because everything below reads it from here."""
    assert MAIN_ENV_PREFIX == "LLM_ROUTER_"


@pytest.mark.parametrize(
    ("module_name", "variables", "expected"),
    [
        (
            "llm_router_plugins.maskers.pii.pii_masker_plugin",
            {"MASKER_PII_HOST": "http://pii.local"},
            {"PII_MASKER_HOST": "http://pii.local"},
        ),
        (
            "llm_router_plugins.guardrails.nask.nask_guard_plugin",
            {"GUARDRAIL_NASK_GUARD_HOST": "http://nask.local"},
            {"GUARDRAIL_NASK_GUARD_HOST": "http://nask.local"},
        ),
        (
            "llm_router_plugins.guardrails.speakleash.sojka_guard_plugin",
            {"GUARDRAIL_SOJKA_GUARD_HOST": "http://sojka.local"},
            {"GUARDRAIL_SOJKA_GUARD_HOST": "http://sojka.local"},
        ),
        (
            # Only the collection and the persistence directory are set.  The
            # other four are cleared so the module's `all()` stays false and
            # USE_LANGCHAIN_RAG does not pull in faiss, torch and langchain to
            # read six strings.
            "llm_router_plugins.utils.rag.engine.langchain",
            {
                "LANGCHAIN_RAG_COLLECTION": "sample_collection",
                "LANGCHAIN_RAG_EMBEDDER": None,
                "LANGCHAIN_RAG_DEVICE": None,
                "LANGCHAIN_RAG_CHUNK_SIZE": None,
                "LANGCHAIN_RAG_CHUNK_OVERLAP": None,
                "LANGCHAIN_RAG_PERSIST_DIR": "/tmp/index",
            },
            {
                "LANGCHAIN_RAG_COLLECTION": "sample_collection",
                # `""` and not `None`: the embedder has no default, and the
                # empty string is what makes the setting a `str` at every
                # reader rather than a `str` past one guard in another module.
                "LANGCHAIN_RAG_EMBEDDER": "",
                "LANGCHAIN_RAG_DEVICE": "cpu",
                "LANGCHAIN_RAG_CHUNK_SIZE": 400,
                "LANGCHAIN_RAG_CHUNK_OVERLAP": 100,
                "LANGCHAIN_RAG_PERSIST_DIR": "/tmp/index",
                "USE_LANGCHAIN_RAG": False,
            },
        ),
    ],
)
def test_a_layer_reads_its_settings_through_the_prefix(
    module_name, variables, expected
):
    """The prefix and the suffix meet in the module, and the defaults hold."""
    snapshot = _read(module_name, variables)
    for attribute, value in expected.items():
        assert snapshot[attribute] == value


def _spelled_out_prefixes() -> List[Tuple[str, str]]:
    """Every assignment of a literal ``LLM_ROUTER_…`` string, as path and name.

    Read from the source rather than from the imported values: asking a module
    what its prefix *is* cannot tell a composed value from a spelled-out one,
    and the composition is the point.  Only plain string constants count — an
    f-string is already a composition, however it is written.
    """
    found = []
    for root in SCAN_ROOTS:
        for path in sorted(root.rglob("*.py")):
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if not isinstance(node, (ast.Assign, ast.AnnAssign)):
                    continue
                value = node.value
                if not isinstance(value, ast.Constant):
                    continue
                if not isinstance(value.value, str):
                    continue
                if not value.value.startswith(MAIN_ENV_PREFIX):
                    continue
                targets = (
                    node.targets if isinstance(node, ast.Assign) else [node.target]
                )
                for target in targets:
                    if isinstance(target, ast.Name):
                        found.append((path.relative_to(ROOT).as_posix(), target.id))
    return sorted(found)


def test_the_prefix_is_spelled_out_in_one_place():
    """The root prefix is written once, and every layer above it composes it.

    The value is a contract with the host, so a layer that restated it would go
    on reading variables nothing exports the day the host renamed it — with no
    error, because every read carries a default.  Composing it is what makes
    the prefix move once instead of eleven times, and this is the only test
    that says so: the ones above pin the value and the composition, neither of
    which notices a layer that went back to spelling it.

    Measured before the change this test was written against: eight modules
    assigned the literal, of which seven were a prefix or a variable name the
    root already implied.  ``llm_router_plugins/constants.py`` is the one left.
    """
    assert _spelled_out_prefixes() == [
        ("llm_router_plugins/constants.py", "MAIN_ENV_PREFIX")
    ]

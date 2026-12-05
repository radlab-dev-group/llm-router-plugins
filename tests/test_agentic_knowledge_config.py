"""
Configuration: policy loading, validation and readiness.

Connections come from the environment only; the JSON holds policy (modes,
weights, budgets, escalation models).  A config is not "available" until the
engine (read) or the stream (write) is actually configured, and an invalid
policy raises rather than silently falling back.
"""

import dataclasses
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

import pytest
from agentic_knowledge_support import knowledge_config

from llm_router_plugins.utils.knowledge.agentic_knowledge.config import (
    AGENTIC_KNOWLEDGE_ENV_PREFIX,
    WILDCARD_MODE,
    AgenticKnowledgeConfig,
    ModePolicy,
    SourcePolicy,
    WorkerSettings,
)


def test_bundled_policy_serves_every_mode_and_one_for_the_unknown():
    config = AgenticKnowledgeConfig.from_file()
    assert set(config.modes) == {
        "debug",
        "test",
        "implement",
        "plan",
        "git_review",
        "review",
        "*",
    }
    # The loop-breaker ships on: repeating a failure with no known fix is
    # the one thing an agent's model choice should react to.
    assert config.escalation_enabled is True


def test_the_read_budget_holds_the_collections_a_mode_asks():
    """A mode reads three collections; a budget for one would read one.

    The number is checked against the shipped policy rather than asserted
    twice, because the failure it guards against is silent: the later searches
    of a request are simply not started, and the knowledge base looks empty.
    """
    config = AgenticKnowledgeConfig.from_file()
    calls = max(
        len({config.collection("x", s.category) for s in policy.sources})
        for policy in config.modes.values()
    )
    assert config.read_timeout_seconds >= calls * config.sse_timeout_seconds


def test_policy_for_returns_the_mode_or_the_fallback():
    config = knowledge_config()
    assert config.policy_for("debug") is not None
    assert config.policy_for("debug").name == "debug"
    # A mode this policy does not name is served by the fallback, not skipped.
    assert config.policy_for("does-not-exist").name == "*"


def test_a_policy_without_a_fallback_serves_no_unknown_mode():
    config = knowledge_config()
    config.modes = {
        name: policy
        for name, policy in config.modes.items()
        if name != WILDCARD_MODE
    }
    assert config.policy_for("does-not-exist") is None


def test_a_budget_equal_to_one_call_is_raised_to_hold_it():
    """A budget that equals one call must be lifted to cover it.

    The store will not start a search whose whole call does not fit before
    the deadline, and the deadline is read off the clock a moment before the
    call is made.  So a configuration with
    ``read_timeout_seconds == sse_timeout_seconds`` would never start any
    search of any request.  Validation closes that hole.
    """
    config = knowledge_config()
    config.sse_timeout_seconds = 2.0
    config.read_timeout_seconds = 2.0
    config.validate()
    assert config.read_timeout_seconds > config.sse_timeout_seconds


def test_a_budget_bigger_than_one_call_is_kept():
    config = knowledge_config()
    config.sse_timeout_seconds = 2.0
    config.read_timeout_seconds = 6.0
    config.validate()
    assert config.read_timeout_seconds == 6.0


def test_the_split_layout_gives_each_kind_its_own_collection():
    """The layout a deployment was indexed with, kept readable and reversible."""
    config = knowledge_config(collection_layout="split")
    assert config.collection("webapp", "recipe") == "agentic_kb_webapp"
    assert (
        config.collection("webapp", "session_archive")
        == "agentic_kb_webapp_sessions"
    )
    assert config.collection("webapp", "doc") == "agentic_kb_webapp_docs"


def test_the_single_layout_gives_a_repository_one_collection():
    """One collection per project, its kinds separated by engine category.

    A category is a boundary of the same hardness: the engine turns it into a
    set of document names before it scores anything, so a search that asked for
    recipes never sees the READMEs of the same repository.  What the layout
    gives up is only the collections themselves — the embedder, the chunking
    and the similarity floor were always one setting shared by all three.
    """
    config = knowledge_config()
    assert config.uses_single_collection is True
    assert config.collection("webapp", "recipe") == "agentic_kb_webapp"
    assert config.collection("webapp", "session_archive") == "agentic_kb_webapp"
    assert config.collection("webapp", "doc") == "agentic_kb_webapp"


def test_the_layout_reduces_to_the_engine_spelling_of_a_scope():
    config = knowledge_config()
    assert config.collection("", "doc") == "agentic_kb"
    assert config.collection("web-app", "doc") == "agentic_kb_web_app"


def test_an_unknown_layout_is_a_typo_not_a_default():
    """Guessing here would read a repository out of a collection nobody writes."""
    for raw in ('{"collection_layout": "merged"}', '{"collection_layout": ""}'):
        try:
            AgenticKnowledgeConfig.from_json(raw)
        except ValueError as exc:
            assert "collection_layout" in str(exc)
        else:
            raise AssertionError(f"{raw} was accepted")


def test_is_collection_of_recognises_both_layouts_and_both_separators():
    from llm_router_plugins.utils.knowledge.agentic_knowledge.config import (
        is_collection_of,
    )

    assert is_collection_of("agentic_kb_webapp", "agentic_kb") == "repository"
    assert is_collection_of("agentic_kb_webapp_sessions", "agentic_kb") == "sessions"
    assert is_collection_of("agentic_kb_webapp_docs", "agentic_kb") == "docs"
    # Written before the engine's character set was enforced.
    assert is_collection_of("agentic_kb_web-sessions", "agentic_kb") == "sessions"
    assert is_collection_of("someone_elses_index", "agentic_kb") is None


def test_the_layout_arrives_from_the_environment():
    import os

    os.environ["LLM_ROUTER_KNOWLEDGE_AGENTIC_COLLECTION_LAYOUT"] = "split"
    try:
        config = knowledge_config()
        config.override_from_env()
        assert config.collection_layout == "split"
    finally:
        del os.environ["LLM_ROUTER_KNOWLEDGE_AGENTIC_COLLECTION_LAYOUT"]


def test_a_doc_source_can_list_the_kinds_it_reads():
    config = AgenticKnowledgeConfig.from_json(
        '{"modes": {"implement": {"sources": '
        '[{"category": "doc", "doc_types": ["guide", "readme"]}]}}}'
    )
    source = config.modes["implement"].sources[0]
    assert source.doc_types == ("guide", "readme")


def test_a_source_without_doc_types_reads_every_kind():
    config = AgenticKnowledgeConfig.from_json(
        '{"modes": {"implement": {"sources": [{"category": "doc"}]}}}'
    )
    assert config.modes["implement"].sources[0].doc_types == ()


def test_only_the_doc_source_may_list_doc_types():
    """A mined episode carries no doc_type; the filter would read as empty."""
    with pytest.raises(ValueError, match="doc_types"):
        AgenticKnowledgeConfig.from_json(
            '{"modes": {"debug": {"sources": '
            '[{"category": "recipe", "doc_types": ["guide"]}]}}}'
        )


def test_the_doc_source_cannot_restrict_phases_or_modes():
    """Documentation is searched by kind, in its own request."""
    with pytest.raises(ValueError, match="doc"):
        AgenticKnowledgeConfig.from_json(
            '{"modes": {"plan": {"sources": '
            '[{"category": "doc", "phases": ["test"]}]}}}'
        )
    with pytest.raises(ValueError, match="doc"):
        AgenticKnowledgeConfig.from_json(
            '{"modes": {"plan": {"sources": '
            '[{"category": "doc", "modes": ["debug"]}]}}}'
        )


def test_documentation_does_not_share_the_phase_dimension():
    """The doc source is its own request, so it cannot collide with phases."""
    config = AgenticKnowledgeConfig.from_json(
        '{"modes": {"debug": {"sources": '
        '[{"category": "recipe", "phases": ["test"]}, '
        '{"category": "doc", "doc_types": ["guide"]}]}}}'
    )
    assert len(config.modes["debug"].sources) == 2


def test_the_bundled_modes_restrict_documentation_per_work():
    """What each work reads of the documentation is a decision, not a default."""
    config = AgenticKnowledgeConfig.from_file()
    types = {
        mode: tuple(source.doc_types)
        for mode, policy in config.modes.items()
        for source in policy.sources
        if source.category == "doc"
    }
    assert types["implement"] == ("readme", "guide", "contributing")
    assert "changelog" not in types["implement"]
    assert "changelog" in types["plan"]
    assert types["review"] == ("guide", "contributing", "security")
    assert all("license" not in value for value in types.values())


def test_read_is_available_only_with_an_engine():
    config = knowledge_config()
    assert config.read_available
    no_engine = AgenticKnowledgeConfig.from_file()
    assert not no_engine.read_available


def test_write_is_available_only_with_a_stream():
    config = knowledge_config()
    assert config.write_available
    from llm_router_plugins.utils.routing.agentic_routing.codex.state import (
        RedisConnectionSettings,
    )

    no_redis = knowledge_config()
    no_redis.redis = RedisConnectionSettings()
    assert not no_redis.write_available
    assert not no_redis.archive_available


def test_unknown_top_level_key_is_rejected():
    with pytest.raises(ValueError):
        AgenticKnowledgeConfig.from_json('{"bogus": 1}')


def test_unknown_adapter_is_rejected():
    with pytest.raises(ValueError):
        AgenticKnowledgeConfig.from_json('{"adapters": ["codex", "nope"]}')


def test_out_of_range_similarity_is_rejected():
    with pytest.raises(ValueError):
        AgenticKnowledgeConfig.from_json('{"read": {"min_similarity": 2.0}}')


def test_a_source_must_allow_at_least_one_item():
    with pytest.raises(ValueError):
        AgenticKnowledgeConfig.from_json(
            '{"modes": {"debug": {"sources": '
            '[{"category": "recipe", "max_items": 0}]}}}'
        )


def test_mode_with_too_small_budget_is_rejected():
    with pytest.raises(ValueError):
        AgenticKnowledgeConfig.from_json(
            '{"modes": {"debug": {"max_chars": 100, "sources": '
            '[{"category": "recipe"}]}}}'
        )


def test_escalation_thresholds_are_validated():
    with pytest.raises(ValueError):
        AgenticKnowledgeConfig.from_json(
            '{"escalation": {"strong_recipe_score": 0.0}}'
        )


def test_env_prefix_is_stable():
    assert AGENTIC_KNOWLEDGE_ENV_PREFIX == "LLM_ROUTER_KNOWLEDGE_AGENTIC_"


def test_an_empty_env_variable_is_validated_not_ignored(monkeypatch):
    """
    `VAR=` is an override attempt, not a variable that was never set.

    Silently ignoring it is how a deployment ends up with the default budget
    after an operator meant to change it and typed the value into the wrong
    line of the unit file.
    """
    monkeypatch.setenv(f"{AGENTIC_KNOWLEDGE_ENV_PREFIX}MIN_SIMILARITY", "")
    config = AgenticKnowledgeConfig.from_file()
    with pytest.raises(ValueError):
        config.override_from_env()


def test_a_malformed_env_number_names_the_variable(monkeypatch):
    monkeypatch.setenv(f"{AGENTIC_KNOWLEDGE_ENV_PREFIX}LOOP_THRESHOLD", "three")
    config = AgenticKnowledgeConfig.from_file()
    with pytest.raises(ValueError, match="LOOP_THRESHOLD"):
        config.override_from_env()


def test_an_env_collection_prefix_is_cut_like_the_json_one(monkeypatch):
    """The environment must not be a way to reach the collection names raw."""
    monkeypatch.setenv(f"{AGENTIC_KNOWLEDGE_ENV_PREFIX}COLLECTION_PREFIX", "--foo")
    config = AgenticKnowledgeConfig.from_file()
    config.override_from_env()
    assert config.collection_prefix == "foo"


def test_a_collection_prefix_with_hyphen_becomes_engine_safe(monkeypatch):
    """A hyphen in the prefix is a 500 at collection creation on the engine."""
    monkeypatch.setenv(
        f"{AGENTIC_KNOWLEDGE_ENV_PREFIX}COLLECTION_PREFIX", "agentic-kb"
    )
    config = AgenticKnowledgeConfig.from_file()
    config.override_from_env()
    assert config.collection_prefix == "agentic_kb"


def test_a_hyphenated_repo_scope_gets_an_engine_safe_collection(monkeypatch):
    """
    The scope is a directory name; the engine rejects a hyphen in a collection
    name.  Without this, every hyphenated repository (`llm-router`) could never
    have a collection created, so nothing would ever be indexed.
    """
    config = AgenticKnowledgeConfig.from_file()
    assert (
        config.collection("llm-router-plugins", "recipe")
        == "agentic_kb_llm_router_plugins"
    )
    # The shipped layout gives a repository one collection; the split spelling
    # is still readable, for a deployment indexed with it.
    split = AgenticKnowledgeConfig.from_file()
    split.collection_layout = "split"
    assert (
        split.collection("kb-probe", "session_archive")
        == "agentic_kb_kb_probe_sessions"
    )
    for scope in ("kb-probe", "llm-router", "a--b"):
        name = config.collection(scope, "recipe")
        assert "-" not in name, f"the engine would 500 on {name!r}"
        assert not name[0].isdigit()


def test_two_scopes_differing_only_by_punctuation_share_a_collection():
    """A hyphen and an underscore name the same repository, for a name."""
    config = AgenticKnowledgeConfig.from_file()
    assert config.collection("my-repo", "recipe") == config.collection(
        "my_repo", "recipe"
    )


def test_the_default_collection_prefix_is_engine_safe():
    config = AgenticKnowledgeConfig.from_file()
    for character in config.collection_prefix:
        assert (
            character.isalnum() or character in "._"
        ), f"the engine would refuse the default prefix {character!r}"
    assert not config.collection_prefix[0].isdigit()


def test_engine_credentials_come_from_the_environment(monkeypatch):
    """A login is an alternative to a token, not a third secret scheme."""
    monkeypatch.setenv(
        f"{AGENTIC_KNOWLEDGE_ENV_PREFIX}SSE_API_USERNAME", "default_user"
    )
    monkeypatch.setenv(
        f"{AGENTIC_KNOWLEDGE_ENV_PREFIX}SSE_API_PASSWORD", "top-secret"
    )
    config = AgenticKnowledgeConfig.from_file()
    config.override_from_env()
    assert config.sse_username == "default_user"
    assert config.sse_password == "top-secret"
    assert config.sse_token == ""


def test_engine_credentials_default_to_empty(monkeypatch):
    monkeypatch.delenv(
        f"{AGENTIC_KNOWLEDGE_ENV_PREFIX}SSE_API_USERNAME", raising=False
    )
    monkeypatch.delenv(
        f"{AGENTIC_KNOWLEDGE_ENV_PREFIX}SSE_API_PASSWORD", raising=False
    )
    config = AgenticKnowledgeConfig.from_file()
    config.override_from_env()
    assert config.sse_username == ""
    assert config.sse_password == ""


def test_a_malformed_redis_connection_is_reported(monkeypatch):
    """Redis off is survivable, but the operator has to be able to see why."""
    monkeypatch.setenv(f"{AGENTIC_KNOWLEDGE_ENV_PREFIX}REDIS_PORT", "not-a-port")
    config = AgenticKnowledgeConfig.from_file()
    config.override_from_env()
    assert config.redis.configured is False
    assert config.redis_error


def test_a_working_redis_connection_leaves_no_error(monkeypatch):
    monkeypatch.setenv(f"{AGENTIC_KNOWLEDGE_ENV_PREFIX}REDIS_HOST", "redis.internal")
    config = AgenticKnowledgeConfig.from_file()
    config.override_from_env()
    assert config.redis.configured is True
    assert config.redis_error == ""


def test_mode_and_source_policies_are_frozen():
    policy = ModePolicy(name="debug", sources=(SourcePolicy("recipe", 1.0, 3),))
    with pytest.raises(dataclasses.FrozenInstanceError):
        policy.max_chars = 1  # type: ignore[misc]


def test_a_source_can_restrict_its_phases():
    config = AgenticKnowledgeConfig.from_json(
        '{"modes": {"debug": {"sources": '
        '[{"category": "recipe", "phases": ["test", "debug"]}]}}}'
    )
    source = config.modes["debug"].sources[0]
    assert source.phases == ("test", "debug")


def test_a_source_without_phases_reads_every_phase():
    config = AgenticKnowledgeConfig.from_json(
        '{"modes": {"debug": {"sources": [{"category": "recipe"}]}}}'
    )
    assert config.modes["debug"].sources[0].phases == ()


def test_a_source_can_restrict_its_modes():
    config = AgenticKnowledgeConfig.from_json(
        '{"modes": {"implement": {"sources": '
        '[{"category": "recipe", "modes": ["debug"]}]}}}'
    )
    source = config.modes["implement"].sources[0]
    assert source.modes == ("debug",)


def test_an_archive_source_cannot_restrict_phases_or_modes():
    """The thread filter owns the metadata slot; a second would widen it."""
    with pytest.raises(ValueError, match="session_archive"):
        AgenticKnowledgeConfig.from_json(
            '{"modes": {"debug": {"sources": '
            '[{"category": "session_archive", "phases": ["test"]}]}}}'
        )
    with pytest.raises(ValueError, match="session_archive"):
        AgenticKnowledgeConfig.from_json(
            '{"modes": {"debug": {"sources": '
            '[{"category": "session_archive", "modes": ["debug"]}]}}}'
        )


def test_phases_and_modes_cannot_share_a_request():
    """One metadata dimension per request; the engine unions, not intersects."""
    with pytest.raises(ValueError, match="phases and modes"):
        AgenticKnowledgeConfig.from_json(
            '{"modes": {"debug": {"sources": '
            '[{"category": "recipe", "phases": ["test"]}, '
            '{"category": "deadend", "modes": ["debug"]}]}}}'
        )


def test_phases_must_be_a_list_of_names():
    with pytest.raises(ValueError):
        AgenticKnowledgeConfig.from_json(
            '{"modes": {"debug": {"sources": '
            '[{"category": "recipe", "phases": "test"}]}}}'
        )
    with pytest.raises(ValueError):
        AgenticKnowledgeConfig.from_json(
            '{"modes": {"debug": {"sources": '
            '[{"category": "recipe", "phases": [""]}]}}}'
        )


def test_the_retrieval_legs_are_hybrid_and_reranked():
    """The engine fuses both legs and re-scores them with the cross-encoder.

    The reranker is a model call paid once per search, and it is what keeps
    a code-shaped query from surfacing everything that merely rhymes with
    the stack trace; an engine without one switches it back off in the
    policy.
    """
    config = AgenticKnowledgeConfig.from_file()
    assert config.hybrid_search is True
    assert config.rerank_results is True


def test_both_retrieval_legs_are_written_in_the_bundled_policy():
    """A switch an operator cannot see in the policy is a switch they lack."""
    import json
    import pathlib

    path = (
        pathlib.Path(__file__).resolve().parents[1]
        / "llm_router_plugins/resources/knowledge/agentic_knowledge.json"
    )
    read = json.loads(path.read_text(encoding="utf-8"))["read"]
    assert read["hybrid_search"] is True
    assert read["rerank_results"] is True


@pytest.mark.parametrize(
    ("hybrid", "rerank"),
    [("false", "true"), ("true", "true"), ("false", "false")],
)
def test_the_retrieval_legs_are_switchable_from_the_environment(
    monkeypatch, hybrid, rerank
):
    monkeypatch.setenv(f"{AGENTIC_KNOWLEDGE_ENV_PREFIX}HYBRID_SEARCH", hybrid)
    monkeypatch.setenv(f"{AGENTIC_KNOWLEDGE_ENV_PREFIX}RERANK_RESULTS", rerank)
    config = AgenticKnowledgeConfig.from_file()
    config.override_from_env()
    assert config.hybrid_search is (hybrid == "true")
    assert config.rerank_results is (rerank == "true")


def test_the_bundled_policy_can_ask_for_a_reranker():
    raw = '{"read": {"rerank_results": true, "hybrid_search": false}}'
    import os

    os.environ[f"{AGENTIC_KNOWLEDGE_ENV_PREFIX}CONFIG"] = raw
    try:
        config = AgenticKnowledgeConfig.from_file()
        assert config.hybrid_search is False
        assert config.rerank_results is True
    finally:
        del os.environ[f"{AGENTIC_KNOWLEDGE_ENV_PREFIX}CONFIG"]


def test_a_malformed_retrieval_switch_is_an_error(monkeypatch):
    monkeypatch.setenv(f"{AGENTIC_KNOWLEDGE_ENV_PREFIX}RERANK_RESULTS", "sometimes")
    config = AgenticKnowledgeConfig.from_file()
    with pytest.raises(ValueError, match="RERANK_RESULTS"):
        config.override_from_env()


def test_the_worker_declares_a_chunking_by_default():
    """400 tokens with a 60 overlap, under the 508 the embedder cuts at."""
    worker = AgenticKnowledgeConfig.from_file().worker
    assert worker.chunk_tokens == 400
    assert worker.chunk_overlap == 60


def test_the_chunking_is_switchable_from_the_environment(monkeypatch):
    monkeypatch.setenv(f"{AGENTIC_KNOWLEDGE_ENV_PREFIX}SSE_CHUNK_TOKENS", "900")
    monkeypatch.setenv(f"{AGENTIC_KNOWLEDGE_ENV_PREFIX}SSE_CHUNK_OVERLAP", "120")
    config = AgenticKnowledgeConfig.from_file()
    config.override_from_env()
    assert (config.worker.chunk_tokens, config.worker.chunk_overlap) == (900, 120)


def test_zero_chunk_leaves_the_split_to_the_engine(monkeypatch):
    monkeypatch.setenv(f"{AGENTIC_KNOWLEDGE_ENV_PREFIX}SSE_CHUNK_TOKENS", "0")
    config = AgenticKnowledgeConfig.from_file()
    config.override_from_env()
    assert config.worker.chunk_tokens == 0


def test_an_overlap_that_eats_the_chunk_is_an_error(monkeypatch):
    monkeypatch.setenv(f"{AGENTIC_KNOWLEDGE_ENV_PREFIX}SSE_CHUNK_TOKENS", "300")
    monkeypatch.setenv(f"{AGENTIC_KNOWLEDGE_ENV_PREFIX}SSE_CHUNK_OVERLAP", "300")
    config = AgenticKnowledgeConfig.from_file()
    with pytest.raises(ValueError, match="SSE_CHUNK_OVERLAP"):
        config.override_from_env()


# ------------------------------------------------------------- documentation -
def test_documentation_is_on_by_default_with_bounded_scans():
    config = AgenticKnowledgeConfig.from_file()
    assert config.docs_enabled is True
    assert config.docs_auto_index is True
    assert config.docs_patterns == ("*.md", "*.markdown", "*.mdx")
    assert "node_modules" in config.docs_excluded_dirs
    assert config.docs_max_files > 0
    assert config.docs_max_file_bytes >= 1024
    assert config.docs_max_total_bytes >= config.docs_max_file_bytes
    assert config.docs_rescan_interval_seconds > 0
    assert config.docs_state_ttl_seconds > 0


def test_the_docs_section_of_the_policy_is_loaded():
    config = AgenticKnowledgeConfig.from_json(
        '{"docs": {"enabled": false, "auto_index": false, "max_files": 5}}'
    )
    assert config.docs_enabled is False
    assert config.docs_auto_index is False
    assert config.docs_max_files == 5


def test_documentation_settings_come_from_the_environment(monkeypatch):
    monkeypatch.setenv(f"{AGENTIC_KNOWLEDGE_ENV_PREFIX}DOCS_ENABLED", "false")
    monkeypatch.setenv(f"{AGENTIC_KNOWLEDGE_ENV_PREFIX}DOCS_AUTO_INDEX", "false")
    monkeypatch.setenv(f"{AGENTIC_KNOWLEDGE_ENV_PREFIX}DOCS_MAX_FILES", "7")
    monkeypatch.setenv(
        f"{AGENTIC_KNOWLEDGE_ENV_PREFIX}DOCS_RESCAN_INTERVAL_SECONDS", "0"
    )
    config = AgenticKnowledgeConfig.from_file()
    config.override_from_env()
    assert config.docs_enabled is False
    assert config.docs_auto_index is False
    assert config.docs_max_files == 7
    assert config.docs_rescan_interval_seconds == 0


def test_documentation_needs_the_write_path_to_be_available():
    config = knowledge_config()
    assert config.docs_available is True
    config.write_enabled = False
    assert config.docs_available is False
    config.write_enabled = True
    config.docs_enabled = False
    assert config.docs_available is False


def test_a_ceiling_below_its_floor_is_a_configuration_error():
    with pytest.raises(ValueError, match="docs.max_file_bytes"):
        AgenticKnowledgeConfig.from_json('{"docs": {"max_file_bytes": 8}}')
    with pytest.raises(ValueError, match="docs.max_total_bytes"):
        AgenticKnowledgeConfig.from_json(
            '{"docs": {"max_file_bytes": 4096, "max_total_bytes": 1024}}'
        )
    # A file is one document and the engine splits it, so there is no section
    # ceiling left to get wrong: the key is ignored, not validated.
    assert (
        AgenticKnowledgeConfig.from_json('{"docs": {"max_section_chars": 10}}')
        is not None
    )
    with pytest.raises(ValueError, match="Unknown knowledge config keys"):
        AgenticKnowledgeConfig.from_json(
            '{"worker": {"chunk_tokens": 400, "chunk_overlap": 400}}'
        )
    config = AgenticKnowledgeConfig(
        worker=WorkerSettings(chunk_tokens=400, chunk_overlap=400)
    )
    with pytest.raises(ValueError, match="worker.chunk_overlap"):
        config.validate()


# ------------------------------------------------------------- modes ---
def test_every_mode_the_router_can_emit_has_a_policy_that_reads_something():
    """A policy is dead configuration when the router never emits its mode.

    The mode list is computed from the routing configuration, not retyped
    here, so it cannot drift from what the router actually decides.  Every
    emitted mode must resolve to a policy with at least one source, and a
    review policy must not read an empty documentation source: the whole
    point of the review block is the repository's own rules.
    """
    import json
    import pathlib

    from llm_router_plugins.utils.knowledge.agentic_knowledge.config import (
        AgenticKnowledgeConfig,
    )

    routing = json.loads(
        (
            pathlib.Path(__file__).resolve().parents[1]
            / "llm_router_plugins"
            / "resources"
            / "routing"
            / "agentic_routing_codex.json"
        ).read_text(encoding="utf-8")
    )
    emitted = {
        str(mode["name"])
        for mode in routing.get("codex_modes", ())
        if isinstance(mode, dict) and mode.get("name")
    }
    emitted.add(routing.get("settings", {}).get("fallback_mode", ""))
    emitted.discard("")

    config = AgenticKnowledgeConfig.from_file()
    for mode in sorted(emitted):
        policy = config.policy_for(mode)
        assert policy is not None, f"router emits mode {mode!r}, no policy"
        assert policy.sources, f"mode {mode!r} reads no source"


def test_git_review_reads_the_documentation():
    """The review policy was written for code review but had no doc source.

    A review whose only sources are mined episodes cannot surface the
    repository's own contributing and security rules, which is what a
    review is for.
    """
    from llm_router_plugins.utils.knowledge.agentic_knowledge.config import (
        AgenticKnowledgeConfig,
    )

    config = AgenticKnowledgeConfig.from_file()
    policy = config.policy_for("git_review")
    categories = [source.category for source in policy.sources]
    assert "doc" in categories
    # and the alias reads the same block
    alias = config.policy_for("review")
    assert [source.category for source in alias.sources] == categories


def test_a_reranker_scale_threshold_warns_at_start(caplog):
    # The threshold is a number on a scale; with the reranker leg on the read
    # no longer produces that scale, and the mismatch must say so at start.
    import logging

    with caplog.at_level(logging.WARNING, logger="agentic_knowledge"):
        knowledge_config(rerank_results=True, strong_recipe_score=0.95)
    assert any(
        "strong_recipe_score" in r.message for r in caplog.records
    ), caplog.text


def test_the_hybrid_scale_threshold_does_not_warn_for_a_reachable_band(caplog):
    import logging

    with caplog.at_level(logging.WARNING, logger="agentic_knowledge"):
        knowledge_config(rerank_results=False)
    assert not any(
        "strong_recipe_score" in r.message for r in caplog.records
    ), caplog.text


def test_mining_of_new_knowledge_kinds_is_a_write_switch():
    """task_solution and tool_recipe are opt-in on the write path."""
    config = AgenticKnowledgeConfig.from_json(
        '{"write": {"task_solutions_enabled": true, "tool_recipes_enabled": true}}'
    )
    assert config.task_solutions_enabled is True
    assert config.tool_recipes_enabled is True
    # Off by default, so a policy that does not name them mines neither.
    default = AgenticKnowledgeConfig.from_json("{}")
    assert default.task_solutions_enabled is False
    assert default.tool_recipes_enabled is False


def test_mining_switches_are_overridable_from_the_environment(monkeypatch):
    monkeypatch.setenv(
        f"{AGENTIC_KNOWLEDGE_ENV_PREFIX}TASK_SOLUTIONS_ENABLED", "false"
    )
    monkeypatch.setenv(f"{AGENTIC_KNOWLEDGE_ENV_PREFIX}TOOL_RECIPES_ENABLED", "true")
    config = AgenticKnowledgeConfig.from_json(
        '{"write": {"task_solutions_enabled": true, "tool_recipes_enabled": true}}'
    )
    config.override_from_env()
    assert config.task_solutions_enabled is False
    assert config.tool_recipes_enabled is True


# ------------------------------------------------per-scale escalation bounds-


def test_the_threshold_is_stated_per_retrieval_scale():
    # One number read on three scales is three different rules; the table lets
    # an operator name a bound per scale instead.
    config = AgenticKnowledgeConfig.from_json(
        '{"escalation": {"strong_recipe_score": 0.4, "strong_recipe_scores": '
        '{"cosine": 0.8, "rrf": 0.9, "reranker": null}}}'
    )
    assert config.threshold_for_scale("cosine") == 0.8
    assert config.threshold_for_scale("rrf") == 0.9
    assert config.threshold_for_scale("reranker") is None
    # A scale the table does not name keeps the single threshold.
    assert config.threshold_for_scale("") == 0.4


def test_a_partial_table_overrides_only_the_rows_it_names():
    config = AgenticKnowledgeConfig.from_json(
        '{"escalation": {"strong_recipe_scores": {"rrf": 0.95}}}'
    )
    assert config.threshold_for_scale("rrf") == 0.95
    # The shipped row survives: the reranker scale is still decided by identity.
    assert config.threshold_for_scale("reranker") is None
    assert config.threshold_for_scale("cosine") == config.strong_recipe_score


def test_the_shipped_policy_hands_the_reranker_scale_to_identity():
    config = AgenticKnowledgeConfig.from_file()
    assert config.threshold_for_scale("reranker") is None
    assert config.threshold_for_scale("rrf") == config.strong_recipe_score
    assert config.threshold_for_scale("cosine") == config.strong_recipe_score


def test_an_unknown_scale_is_a_typo_not_an_override():
    with pytest.raises(ValueError, match="unknown scale"):
        AgenticKnowledgeConfig.from_json(
            '{"escalation": {"strong_recipe_scores": {"bm25": 0.5}}}'
        )


@pytest.mark.parametrize("bound", [0, 1.5, -0.1])
def test_a_bound_the_scale_cannot_express_is_rejected(bound):
    with pytest.raises(ValueError):
        AgenticKnowledgeConfig.from_json(
            f'{{"escalation": {{"strong_recipe_scores": {{"cosine": {bound}}}}}}}'
        )


def test_the_table_arrives_from_the_environment(monkeypatch):
    monkeypatch.setenv(
        f"{AGENTIC_KNOWLEDGE_ENV_PREFIX}STRONG_RECIPE_SCORES",
        '{"cosine": 0.9}',
    )
    config = AgenticKnowledgeConfig.from_file()
    config.override_from_env()
    assert config.threshold_for_scale("cosine") == 0.9
    # Merged over the shipped table, not replacing it.
    assert config.threshold_for_scale("reranker") is None


def test_a_malformed_env_table_names_the_variable(monkeypatch):
    monkeypatch.setenv(
        f"{AGENTIC_KNOWLEDGE_ENV_PREFIX}STRONG_RECIPE_SCORES", "cosine=0.9"
    )
    config = AgenticKnowledgeConfig.from_file()
    with pytest.raises(ValueError, match="STRONG_RECIPE_SCORES"):
        config.override_from_env()


def test_the_reranker_default_does_not_warn_at_start(caplog):
    # The shipped table answers the mismatch by construction: the reranker
    # scale decides by identity, so there is nothing left to warn about.
    import logging

    with caplog.at_level(logging.WARNING, logger="agentic_knowledge"):
        knowledge_config(rerank_results=True)
    assert not any(
        "strong_recipe_score" in r.message for r in caplog.records
    ), caplog.text


def test_a_reranker_row_above_the_relevant_band_warns_at_start(caplog):
    import logging

    with caplog.at_level(logging.WARNING, logger="agentic_knowledge"):
        knowledge_config(
            rerank_results=True,
            strong_recipe_scores={"reranker": 0.95, "": 0.9},
        )
    warnings = [
        r.message for r in caplog.records if "strong_recipe_score" in r.message
    ]
    assert warnings, caplog.text
    assert "reranker" in warnings[0]


def test_a_timeout_the_operator_set_is_kept():
    """
    A ceiling that silently overwrites a deliberate setting is a setting that
    does not work, and an operator debugging it has no way to know otherwise.
    A real engine that embeds and reranks answers past the old 10 s, so a
    request that says 40 is a request that waits 40.
    """
    config = knowledge_config()
    config.sse_timeout_seconds = 40.0
    config.read_timeout_seconds = 45.0
    config.validate()
    assert config.sse_timeout_seconds == 40.0
    assert config.read_timeout_seconds == 45.0


def test_a_timeout_past_the_ceiling_is_clamped_and_said(caplog):
    """The clamp stays — a mistyped timeout must not stall a request — but it does not go quiet."""
    import logging

    config = knowledge_config()
    config.sse_timeout_seconds = 5000.0
    config.read_timeout_seconds = 9000.0
    with caplog.at_level(logging.WARNING, logger="agentic_knowledge"):
        config.validate()
    assert config.sse_timeout_seconds == 60.0
    # The budget is then raised over one whole call, the invariant
    # ``validate()`` keeps whatever the two numbers were set to.
    assert config.read_timeout_seconds > 60.0
    assert any("clamped" in line for line in caplog.messages)


def test_a_timeout_of_zero_is_raised_rather_than_honoured():
    """A call allowed no time is a search never made; the floor makes it one."""
    config = knowledge_config()
    config.sse_timeout_seconds = 0.0
    config.read_timeout_seconds = 0.0
    config.validate()
    assert config.sse_timeout_seconds > 0.0
    assert config.read_timeout_seconds > config.sse_timeout_seconds


def test_the_environment_reads_a_timeout_above_the_old_ceiling(monkeypatch):
    """
    The variables the start script sets are the settings, not a suggestion the
    configuration rounds down: 40 set through the environment arrives as 40.
    """
    monkeypatch.setenv(f"{AGENTIC_KNOWLEDGE_ENV_PREFIX}SSE_API_TIMEOUT", "40")
    monkeypatch.setenv(f"{AGENTIC_KNOWLEDGE_ENV_PREFIX}READ_TIMEOUT_SECONDS", "50")
    config = knowledge_config().override_from_env()
    assert config.sse_timeout_seconds == 40.0
    assert config.read_timeout_seconds == 50.0


def test_index_masking_ships_off():
    """
    The write path's masker is an opt-in, not a default.

    It is a PII scrubber rather than a text normaliser, and on prose it is not
    neutral: an IBAN anchor reads a two-letter word as a country code, consumes
    the words behind it up to that country's account length, and skips the
    checksum that would have refused it whenever an ``x`` falls inside the run.
    The mappings are thrown away once the document is masked, so the sentence
    comes back with a hole in it — and the hole is what the next agent reads.
    """
    assert AgenticKnowledgeConfig.from_file().index_masking_enabled is False


def test_index_masking_is_a_switch_of_the_policy():
    """A policy file can carry the switch, like every other write setting."""
    config = AgenticKnowledgeConfig.from_json(
        '{"write": {"index_masking_enabled": true}}'
    )
    assert config.index_masking_enabled is True


def test_index_masking_comes_from_the_environment(monkeypatch):
    """The scrubbing is turned on per deployment, without editing a policy."""
    monkeypatch.setenv(
        f"{AGENTIC_KNOWLEDGE_ENV_PREFIX}INDEX_MASKING_ENABLED", "true"
    )
    config = AgenticKnowledgeConfig.from_file()
    config.override_from_env()
    assert config.index_masking_enabled is True

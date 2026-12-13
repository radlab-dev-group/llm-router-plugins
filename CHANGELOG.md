# Changelog

All notable changes to the `llm-router-plugins` package are documented here.
Versions follow the `MAJOR.MINOR.PATCH` scheme; a new entry is added for every
release tagged as `v<version>`.

## Summary

| Version | Changelog |
| ------- | --------- |
| 0.1.10 | **Changed:** the tools' configuration lives in one file — `pyproject.toml` owns `[build-system]`, `[tool.black]`, `[tool.ruff]`, `[tool.bandit]`, `[tool.mypy]` and `[tool.pytest.ini_options]`, `setup.cfg`, `tox.ini`, `.bandit` and `mypy.ini` are deleted, and `pip install ".[dev]"` installs the runner and the tools CI gates on. Ruff takes flake8's place with the rules that name a defect rather than a preference, black writes at 85 columns while the linters read a 100-column ceiling, and the 265 findings the new selection reports are cleared. A setting's vocabulary is written down once in `utils/config_primitives.py` instead of being re-implemented in every config file that reads one, and maskers, guardrails and utils share a single `PluginRegistry` and a single `PluginPipeline`, so adding a layer is a name and a list of factories instead of a copy of the same twenty lines. Three files named `test_*` held no test at all and move to `scripts/maskers/`, where running the first one turns up a pattern with one parenthesis too many; the suite stops installing the checkout onto `sys.path` — 39 bootstraps and the 26 `# noqa: E402` behind them. CI runs the tools it configures: four jobs, lint, build, tests on 3.10/3.12/3.14 and a Redis service for the eighteen integration tests that skipped in every cell, with pylint gated on a score floor of 9.5 (`--fail-under` replaces pylint's exit code rather than adding to it) and bandit gated at its default with the 23 LOW findings annotated at their own line, and mypy gated on a clean tree — 403 errors across 77 of the 139 modules taken to zero, less the four rules `[tool.mypy]` switches off with their counts written beside them. `python -m build` and `twine check --strict` run for the first time, `scripts/packaging/check_archive.py` reads the file list back out of both archives, and the build stops warning about the `.version` newline and the two resource directories `find_packages` never saw. pylint's 639-line `.pylintrc` dump is replaced by `[tool.pylint]`, the license is declared once instead of twice, the version classifiers stop claiming 3.11 while omitting 3.14 and the `dev` extra becomes ranges; the environment prefix stops being a class named `_DontChangeMe` and gains the test that pins it, the 335-line knowledge-layer fix plan moves under `docs/` where the engine classifies it as a `guide` rather than a `note`, ruff and black run as pre-commit hooks, and the README gains a Development section. The prefix eight modules spelled out by hand is composed off `MAIN_ENV_PREFIX`, a test asserts that exactly one literal assignment of it is left, and the four simple-semantic overrides are named the way the plugin reads them. `release.yml` turns a `v*` tag into an upload through a trusted publisher, checking first that the tag, `.version` and the changelog's table name one release. The twelve documents under `docs/` are linked from the README and indexed by a new section 7. **Fixed:** `utils/pipeline.py` no longer imports `ApiModelConfig` from `llm_router_api` at module level, so a fresh install of the plugins does not need the application that ships them; the import moves under `if TYPE_CHECKING:`, which is what it had always been for a type checker, and 140 modules are checked against the declared dependencies instead of 139. **Added:** the `codex_mcp_compat` utility plugin — the Codex CLI sends the tools of its MCP servers as `type: "namespace"` groups a local backend does not understand: the plugin flattens them into `<namespace>__<tool>` function tools, stashes the flat→(namespace, name) mapping under the internal `_mcp_tool_mapping` key for the router to carry per request, and restores the `function_call` identities on the way back (non-streaming bodies and SSE events — `response.output_item.*` and the `response` snapshot of `response.completed`). `UtilsPipeline` gains the response phase (`restore_response` / `rewrite_stream_event`) the router's endpoint and SSE filter call, and a request without namespace tools comes back the very same object it went in as. The layer has its own switch — `LLM_ROUTER_CODEX_MCP_ENABLED`, **on by default**: listing the plugin turns it on, and `false` is the off switch for a deployment that wants it loaded but dormant — and `LLM_ROUTER_CODEX_MCP_SEPARATOR` for the flatten join (default `__`), both read once at plugin construction, the construction logging the resolved state, and the join exported by the router's run scripts. Full write-up in the [package README](llm_router_plugins/utils/codex_mcp/README.md). |
| 0.1.9 | **Added:** the knowledge layer accepts a green compiler, linter, type-checker or shell run as a verified fix (`verification_type`), mines two new kinds (`task_solution`, `tool_recipe`), scores injected knowledge so a debunked recipe sinks and a proven one rises, warns before a known dead end, and retries a path-scoped search that came back empty. The read path asks a better question and answers it with less — keywords mined from the user's sentence, `path_scope_for` scoped by shared module instead of common prefix, `max_results` derived from the mode's source limits, and the debug query built from the line that names the failure; a contested top-5 is re-asked through the cross-encoder before the block is built (`rerank_when_contested`, off by default); the signature bonus is continuous (Jaccard of the failure tokens) and a superseded same-file recipe is damped; lockfile-only patches stop quoting themselves into recipes and a reverted change is mined as `reverted_paths`; `--bootstrap-git` seeds a scope from the fix commits of its own history; the attribution window spans 3 requests with a 0.85-per-turn discount and a verdict is checked against the change itself — `adopted` at ≥40% diff overlap, unattributed below 5%, `reverted` at −1.0; the ranker gains a `pairwise` (RankNet) objective beside `pointwise`, a cross-repository meta-prior for cold scopes (`meta_prior_enabled`, off by default), and a 22-feature candidate (interactions, loop level, `is_human_doc`, `patch_sim_prior`, `query_intent_align`, `error_class_match`) under `SNAPSHOT_SCHEMA` 2; the tune gains `--search bayesian` (seeded TPE on the multi-criteria objective) and `--write-policy`, which writes the chosen point as a reviewable `agentic_knowledge.tuned.json` proposal the layer never loads. **Changed:** injected diffs keep their line structure in fenced ```diff blocks (quote ceiling 1800, truncation never opens a fence), the pre-compaction archive reads as a `Previous Conversation Milestones` timeline, the cross-encoder reranker (`rerank_results`) and adaptive model escalation ship enabled by default (`strong_recipe_score` `0.6`), `.plans` is excluded from the documentation scan. Snapshots of schema 1 are refused, not read under the wrong names. **Fixed:** stores archived compaction windows as complete documents to preserve full knowledge state during compaction. The attribution window no longer drops an entry a no-verdict turn was not meant to judge; `_commit_patch` shows the patch in the repository it mines from; `LabelStore` logs a failed write instead of raising; the tune's `--search`/`--evaluations`/`--write-policy` flags exist. |
| 0.1.8 | **Fixed:** NIP number detection in `NipRule` to support spaces and 3-2-2-3 grouping format (`118 193 42 72`, `118-19-34-272`); restricted `KrsRule` regex to plain 10-digit strings (`\d{10}`), preventing space-separated or malformed NIP numbers from being erroneously classified as KRS in the masking pipeline. **Added:** dedicated test suite in `tests/test_nip_rule.py` for NIP formatting, boundary conditions, markdown markers, and pipeline precedence over KRS. |
| 0.1.7 | **Added:** exported all built-in rule classes (`KrsRule`, `RegonRule`, `PostalCodeRule`, `NrbRule`, `UrlRule`, `EuVatRule`, etc.) in `fast_masker.rules.__init__`. **Changed:** unified pseudonym formatting across all `FastMasker` rules via `_format_pseudo` helper in `BaseRule`, preventing duplicate outer brackets when custom bracketed formats (e.g. `[TAG_1]`, `{TAG}`) are passed from `anonymizer_fn`. **Fixed:** phone number boundary matching in `PhoneRule` (`(?<!\d)` / `(?!\d)`) allowing detection adjacent to punctuation, quotes, and brackets; expanded Polish phone prefix support (infolines `80x`, mobile `88`, landline area codes `12`-`95`) and support for parenthesized area/country codes in domestic and international rules; corrected EU VAT validation (`is_valid_eu_vat`) to enforce valid EU member state prefixes and structure (including Polish NIP checksum validation for `PL`), eliminating false-positive VAT/NIP matches on concatenated text (e.g. `waluty2026`). |
| 0.1.6 | **Changed:** a hybrid search is read on the scale its scores were produced on — a fused (RRF) rank is remapped onto 0-1 inside the result set that produced it before a bonus or a threshold is applied to it, and a hit carries the name of the scale its score lives on (`score_scale`), so `strong_recipe_score` and `min_similarity` are no longer read against a number of another kind. The sources a mode reads are read in parallel under one shared budget instead of one after another, and the shipped `read.timeout_seconds` falls to 3.0. The injected annotation gains a `metrics` block: how many searches the read made and how many the budget could not start. **Fixed:** a scope that arrives padded or with non-ASCII letters is normalized, transliteration included, before it becomes a collection name; an edit made by the shell itself — a redirect, `tee`, `sed -i` — is evidence of changed code again in a CLI without a patch tool; the read cache is keyed by the policy the mode reads with, so switching to a mode that asks a different question no longer serves the previous mode's answer; a document is named for the day its event was created, so a re-index does not collide with the documents of another day; a documentation scan that was truncated holds its prune instead of retiring files it never saw; the escalation threshold is compared on the scale its score was produced on, so a cosine-tuned `strong_recipe_score` does not silently stop firing under `rerank_results` — where a squashed cross-encoder logit tops out below the threshold — and a recipe that matches the failure's own signature and carries its verification command now counts on identity (reason `strong_recipe_identity`) instead of being reported as no known fix, with the mismatch named by a warning at start. **Fixed:** the package declares the dependencies its modules import at module level — `pandas`, `requests` and `numpy` — a fresh install of a masker no longer fails on `import pandas`; a test now reads the setup.py metadata and fails the suite if a module reaches for a package no requirement or extra declares, so the gap is caught at the first commit instead of at the first clean install. **Added:** `git_review` reads the repository's documentation the way `review` does, and `review` is its alias; a repository without mined documents skips the mined search and is still answered from the archive and the documentation; the indexing worker reports `pending` and `oldest_age` in its heartbeat; the miner names, in its diagnostics, the turn it read as no failure and the failure nothing changed for; a shell command an operator edits is visible in the mined document that quotes it. |
| 0.1.5 | **Changed:** `agentic_knowledge` stores one repository in one collection. Every document kind — mined knowledge, the pre-compaction archive, the repository's own documentation — is now written into `<prefix>_<scope>` and told apart by its engine `category`, which the engine resolves to a document set before scoring, so a search that did not ask for a category never sees it. `collection_layout` (`single`, the shipped default, or `split`, the older three-collections spelling for a deployment indexed with it) decides the collection a reader asks and a worker writes; the split layout keeps working for legacy data, and retention still sweeps the `..._sessions` collections it left behind. A mode still asks one question per source group — mined knowledge, the archive restricted to its `thread_id`, the documentation restricted by `doc_type` — whatever collection the layout gives them. **Fixed:** a search of one repository now returns a document of only that repository under either layout, and the retention pass deletes only the document kinds it names, so a shared collection can no longer age a README on the archive's clock. |
| 0.1.4 | **Added:** `agentic_knowledge` — a knowledge layer that runs behind the Codex router: per-work-mode retrieval of verified fixes, dead ends and the pre-compaction archive from the Semantic Search Engine, a masked learn-from-traffic write path through a Redis Stream and an indexing worker, and optional knowledge-or-escalate model selection. Adapters for Codex (full) and Claude Code (read-only), plus offline counterfactual evaluation. **Fix:** the `agentic_knowledge` collection names are reduced to the engine's character set at configuration time, so a repository scope that would produce a hyphen can no longer make every indexing attempt fail with a 500 at collection creation; the retention pass still sweeps the legacy `prefix-<scope>-sessions` archives; the repository of a request is read from the leading messages, so a compaction (which re-sends the whole window) is filed under its own project instead of into a scope-less prefix, and a request with no known repository publishes nothing; a search of a repository that has not been indexed yet is an empty answer, not a failed search **Added:** engine login for a Semantic Search Engine that authenticates by username and password rather than by a pre-issued token (`SSE_API_USERNAME`/`SSE_API_PASSWORD`); every mined episode now carries the work **phase** its evidence names (`test`, `implement`, …) in its header and in `metadata_json.phase`, and a retrieval source can be restricted in its policy to phases (`"phases": ["test"]`) or to routing modes (`"modes": ["debug"]`) — the filter is engine-side, unions across names, intersects the source's categories, never touches the archived window whose `thread_id` owns the single metadata slot, and a policy cannot mix the two dimensions in one request. **Added:** `agentic_knowledge` indexes the repository's own documentation — a heading-aware scan of its `*.md` files published as `doc` documents, republished on content change, superseded documents retired through a `docs_prune` control message (never on a truncated scan), plus the `llm-router-agentic-kb-docs` command and the `docs` policy section. Documentation now lives in `<prefix>_<scope>_docs`, is read per work mode through `doc_types`, is searched on the turn's subject rather than its failure signature, and a guide about a file the turn edits outranks one that is not. On top of retrieval a session carries a **standing documentation map** — structural, stable per repository, budgeted first — and every mined fix or dead end points at the page that documents the module it touched. **Fix:** the Codex routing record follows the phase that was actually routed with instead of the last signal it could rebuild, so an interleaved command no longer freezes the record and repeats a conflict on every request of the turn (captured-session replay: 11 conflicts -> 0). **Added:** `RememberResult` carries why a memory write was skipped; the log names the real cause instead of an undifferentiated `version conflict`. **Added:** `agentic_knowledge` mines `playbook` — a change a test run accepted with no failure in between — so the correct steps of a task are knowledge too, not only the ones that went wrong; a mode routing did not resolve is served by a `*` fallback policy instead of reading nothing; every mode now reads the kinds it ignored (`doc` in `debug`/`test`, `deadend` in `implement`, `playbook`/`recipe` where a plan or a review could use them). **Fix:** a read budget equal to one engine call started no search of any request — the deadline left no room for the call it budgeted — which looked like an empty knowledge base; the budget is now raised above one call at validation, defaults to three calls, and the "searches not started" warning names both numbers and repeats at most once per repository per interval. |
| 0.1.3 | **Added:** an accepted semantic decision can be carried across one command generation (`MEMORY_CARRY_DECISIONS`). **Changed:** semantic rankings are read against their own scale; the phase layer separates work states from shell noise; CLI-injected context is kept out of the intent text. |
| 0.1.2 | **Added:** optional Redis-backed shared session memory with `MEMORY_MAX_RETRIES`; offline routing evaluation with calibration replay; a configurable `phase` layer reading assistant actions and tool activity; heuristic `negation_pattern` / `min_margin` / `weights`; `per_target_top_k` aggregation. **Changed:** mode definitions refined; semantic context built from the latest assistant utterance only. |
| 0.1.1 | **Added:** `ClaudeCodeRoutingPlugin` (tier-to-model mapping); `lint_signals` start-up validation; `classify_max_chars` budget. **Changed:** `agentic_routing` consolidated into `CodexRoutingPlugin`; word-boundary heuristic matching; similarity threshold lowered to `0.51`; sliding-window encoding for over-length queries. |
| 0.1.0 | **Deps:** moved to `radlab-pii-classification`; additional files shipped in the distribution. |
| 0.0.6 | **Added:** `SemanticBiEncoder` routing with a persisted FAISS store (`vector_store_path`) and persistence tests. **Changed:** `simple_semantic_routing` removed in favour of the BiEncoder; embedding model referenced by package identifier. |
| 0.0.5 | **Added:** `TimeRule`, an IBAN masking test suite, spaced car-plate formats. **Changed:** multi-format IBAN anchors, `_iban_mod97` moved to `validators`, PEP 8 import cleanup and no `__init__.py` re-exports. |
| 0.0.2 | **Added:** PII masking plugin, dynamic pseudonym generation with de-anonymization in `FastMasker`, LangChain RAG plugin with CLI, `SojkaGuardPlugin`, lint/format/type/security configuration. **Changed:** `mask()` returns `(masked_text, mappings)`; `numpy` loaded only when LangChain RAG is enabled. |
| 0.0.1 | **Added:** `fast_masker` plugin (IP, KRS, JWT, NRB, NIP, URL, SSN and other rules), packaging (`setup.py`) with the initial `.version`, License section in the README. |

## 0.1.10

### Added

- **The Codex MCP tool compatibility layer.** `utils/codex_mcp/` adds
  `codex_mcp_compat`, the utility that lets a Codex CLI session with MCP servers
  talk to a local backend. The CLI sends those tools as `type: "namespace"`
  groups in the Responses API request — a shape OpenAI's endpoint and the CLI
  share — while llama.cpp, vLLM and Ollama understand only the flat
  `type: "function"` definition, and the call that comes back has to carry the
  identity the CLI declared or it never reaches the MCP server. `compat.py`
  flattens every namespace into `<namespace>__<tool>` function tools and records
  the flat → `(namespace, name)` mapping; the plugin stashes the mapping under
  the internal `_mcp_tool_mapping` payload key, which the router pops right
  after the utils pipeline and carries in its request scope, so the key never
  reaches the provider. On the way back `restore_response` rewrites a
  non-streaming body and `restore_stream_event` one SSE event at a time — the
  `item` of `response.output_item.added` / `.done` and the `response.output`
  snapshot of `response.completed` / `in_progress` — giving each restored call
  its original `name` plus a separate `namespace` field; `call_id` is never
  touched. `UtilsPipeline` gains the response phase that hosts these hooks
  (`restore_response`, `rewrite_stream_event`), which the router's endpoint and
  its SSE filter call, and everything fails open: a request without namespace
  tools is returned the very same object it went in as, and a restore that
  cannot be performed leaves the names the backend echoed. The switch and
  the join are environment variables under their own prefix —
  `LLM_ROUTER_CODEX_MCP_ENABLED` (`1/0`, `true/false`, `yes/no`, `on/off`;
  **on by default**: listing the plugin turns the layer on, and `false` is
  the off switch for a deployment that wants it loaded but dormant) and
  `LLM_ROUTER_CODEX_MCP_SEPARATOR` (the flatten join, default `__`) — read
  once at plugin construction by the new `config.py`, the construction
  logging the resolved state.


### Changed

- **The tools' configuration lives in one file, and one owner per job on the line
  length.** The repository carried configuration for five tools and enforced none
  of them: a 639-line `.pylintrc`, a `mypy.ini` that asked for strict, `setup.cfg`
  and `tox.ini` holding the same `[flake8]` section twice, and `.bandit` beside a
  `[tool.bandit]` that said the same thing again — so a rule could be written down
  and never run, and nothing said which of the four line-length figures in the tree
  a change had to satisfy. `pyproject.toml` owns all of it now: `[build-system]`
  declares the backend instead of leaning on setuptools' fallback, `[tool.ruff]`
  and `[tool.mypy]` replace the two standalone files, and `setup.cfg`, `tox.ini`,
  `.bandit` and `mypy.ini` are deleted — `tox.ini` never had a `[tox]` section, it
  was a second copy of the flake8 config. Ruff takes flake8's place with the
  selection that names a defect rather than a preference: pyflakes, pycodestyle,
  isort, bugbear, comprehensions and simplify. `UP` is left out on purpose, since
  pyupgrade would ask for roughly 1700 `Dict`/`Optional` rewrites, and `RUF` stays
  out because its rules overlap the selection above. Black writes at 85 columns —
  24 of the 196 files had drifted to it, 89 sat at 88 and 119 at 100 — while the
  linters read a 100-column ceiling, because black cannot split a long docstring,
  comment or URL and a rule that reports those turns every one of them into a
  `noqa`.
  `pip install ".[dev]"` installs the test runner and the tools CI gates on, and
  `dev` is left out of the set `test_package_dependencies` checks a bare import
  against: it installs tools, and a tool in that set would be licensed as a
  dependency of the package. One finding worth writing down: bandit looks for its
  configuration under the paths it is given, so `bandit -r llm_router_plugins`
  never saw the table at the repository root and reported the three skips the
  project made; the run now names the file.

- **The findings the new selection reports are cleared.** 265 of them, 184 of them
  mechanical: black reflowed 24 files — the drift had accumulated wherever a change
  landed without the formatter, heaviest in the knowledge layer — and ruff's isort
  then ordered 171 files' imports. The rest were taken by hand. Twenty-five `zip()`
  calls now say `strict=True`, which is the difference between a length mismatch
  being reported and being quietly truncated to the shorter input; a
  `try`/`except`/`pass` wrapped around a scoreboard write becomes
  `contextlib.suppress`, so the reason a counter is allowed to fail a turn is
  written once instead of beside `pass`; and the `open()` calls that stayed open for
  the life of the loop they iterate are context managers. Alongside them: a `raise`
  inside an `except` says `from`, a `pytest.raises(Exception)` is narrowed to the
  error the dataclass actually raises, a loop variable nobody reads is named `_`,
  a nested `if` that only ever ran together becomes one condition, and the
  `if`/`else` that returned a boolean is the boolean. Nothing changes behaviour,
  and the suite reads the same before and after: 2520 passed, 10 failed, 20
  skipped, 23 errors, both runs.

- **The vocabulary of a setting is written down once.** A deployment states a
  setting either as a key in a JSON config or as a variable in the process's
  environment, and the two arrive in different shapes — a JSON `true`, an
  environment `"yes"`, a count that is the string `"900"` — so every layer that
  reads settings had to answer the same three questions for itself, and each
  answered them its own way. The boolean word table appeared in five places across
  four modules; "an integer limit" was written twice, once truncating `1.9` to `1`
  and once refusing it; and the two fraction validators disagreed on whether `1.0`
  is allowed, one taking `[0, 1]` and the other `[0, 1)`.
  `llm_router_plugins/utils/config_primitives.py` is the one place the answers are
  written: `parse_boolean`, `boolean`, `number`, `integer`, `positive`,
  `positive_number`, `non_negative` and `fraction`, each taking the dotted path of
  the setting so that the `ValueError` names what an operator has to edit —
  `settings.memory.ttl_seconds`, `LLM_…_MEMORY_TTL_SECONDS` — rather than the
  function that noticed. Three behaviours move with the merge, and each keeps the
  better of the two that existed: only a `bool` and a `str` are booleans, because
  `str(1)` is `"1"` and reading numbers would take `1` for true while refusing `2`;
  a count that is not whole is an error rather than a truncation, since `1.9` read
  as `1` quietly halves the budget it names; and `settings.memory.decision_switch_margin`
  gains the point `1.0` it used to be refused for, a threshold being read against a
  score that reaches its own bound. Two docstrings that lied are corrected:
  `_env_int` claimed to fall back to the default when a variable did not parse — it
  raised, and raising is what an operator who wrote `MEMORY_TTL_SECONDS=90s` asked
  for — and `_env_float` claimed to read a *positive* float, a bound it never
  checked and that `validate_connection` checks one layer down, where the message
  can name the setting instead of the variable. What is deliberately not in the
  module is a decoder that answers a default instead of raising, because a routing
  path must never fail on a malformed Redis reply, and an override lookup that
  answers `None` for an unset variable, because "not stated" and "stated as zero"
  are different answers.

- **The three plugin layers share one registry and one pipeline.** Maskers,
  guardrails and utilities are three kinds of plugin and one shape of discovery: a
  name in a configuration file, a factory class in a mapping the package fills at
  import time, and one instance built on first use and kept for the session. Each
  layer had that shape written out for itself — a `registry.py` holding three
  mappings, a `plugin_registrator.py` holding `register` / `get` / `list_plugins`,
  and a `pipeline.py` resolving the names it was given through them — nine files
  and roughly 780 lines, and the copies had drifted in the places a copy always
  drifts. `llm_router_plugins/plugin_registry.py` now holds the shape once, as
  `PluginRegistry` and `PluginPipeline`, and the nine files keep their public names
  as thin subclasses that supply their two mappings and the word their messages
  use. A base class rather than a factory function, because the call syntax is the
  contract: a deployment registers a masker of its own through
  `MaskerRegistry.register(name=…, logger=…)` without constructing anything first,
  and a class method reads exactly as the static one it replaced did. The sharpest
  drift was `MaskerRegistry.register`, whose `logger` parameter was typed
  `Optional[logging.Logger]`, given no default, and then called unguarded two lines
  later — `register("fast_masker")` raised `TypeError` for the missing argument and
  `register("fast_masker", logger=None)`, the value its own annotation promised was
  allowed, raised `AttributeError: 'NoneType' object has no attribute 'info'`,
  while its two siblings defaulted the parameter and guarded the call. The log line
  loses its memory address on the way: two of the three wrote `f'{instance}'`,
  which prints `<…FastMaskerPlugin object at 0x7f…>`, and all three now name the
  class. Both pipeline docstrings that documented `apply(payload, *args, **kwargs)`
  forwarding to the plugins are corrected — neither accepted `*args` — and none of
  the nine files had a single test, so `tests/test_plugin_registry.py` adds 26: the
  idempotence, the optional logger, the messages, the wiring of all three layers,
  and what each layer's `apply` does with the instances it resolved.

- **Three files named `test_*` held no test.** `tests/test_iban_debug.py`,
  `test_iban_full.py` and `test_iban_masking.py` are development checks for the
  IBAN rule: 413 lines that print a table and assert nothing, and none of them
  defines a test function — so pytest imported and ran all three on every
  collection, a quarter of a second of it warm, and captured the eighteen lines
  each printed. Two of them carried an absolute `sys.path` to a single
  checkout (`/mnt/data2/dev/develop/llm-router-plugins`), and both built
  `FastMasker` instances and poked `_rules_cache = None` at module scope.
  They move to `scripts/maskers/` as `iban_patterns.py`, `iban_masking.py`
  and `iban_separators.py`, each with a `main()` and a `__main__` guard like
  every other entry point in `scripts/`, and each docstring saying what it
  prints and why it is not a test. The bodies come across byte for byte apart from two
  locals a loop computed and never read, and running the first one after the move
  turned up what the pattern had been hiding: its replicated spaced/dashed
  expression carried one parenthesis too many, so it did not compile, and the
  whole spaced/dashed half of its report had been the line
  `Spaced/dashed compile error` for as long as it had been there. The report it
  prints is worth reading — a spaced and a compact Polish IBAN come back
  unmasked, and a dashed one is caught by `TRANSACTION_REF` rather than by
  `BANK_ACCOUNT` — which is the sort of thing a table in captured stdout says and
  an absent assertion never did.

- **The suites stop installing the checkout onto `sys.path`.** Thirty-seven of
  the 47 test modules opened with a `sys.path.insert` that named the checkout
  the package would be imported from: `insert(0, .../parent.parent)` in one,
  the same path three directories up spelled out with nested `os.path.dirname`
  in another, and `/mnt/data2/dev/develop/llm-router-plugins` as a literal
  string in a third. Pytest had nothing left to resolve once the repository
  root went on the path in `[tool.pytest.ini_options]`, so the 39 statements
  were ceremony — and every one of them dragged a `# noqa: E402` behind it to
  keep the linter quiet about the imports that followed. All 39 go, with the 26
  directives beside them: 179 lines removed from the suite against 24 added.
  The two IBAN scripts keep one, correctly — a script run on its own has no
  pytest to put the checkout on the path, and both now spell it `parents[2]`
  from `__file__` instead of the literal the test files carried.

  With the bootstraps gone ruff is finally allowed to say where an import sits,
  so `"tests/*" = ["E402"]` comes out of `per-file-ignores`. That leaves one
  file that had parked a constant between two imports — `DATASET` in
  `test_agentic_knowledge_tune.py` — which moves below them. The two modules
  importing the sibling `agentic_knowledge_support` keep working: pytest
  prepends the test directory when there is no `__init__.py` beside the tests,
  which is the rule those bootstraps were reimplementing by hand.

  The stale directives that the removal makes visible are cleared with it — 21
  across the tree, 15 of them going. Eight are `E501` in the tests, there for
  import lines black has since reflowed; five are in two modules that re-export
  or guard an import. The other eight stay, and the reason is worth writing
  down: `noqa: PLC0415` and `noqa: SLF001` are directives for *pylint's* rules,
  and ruff calls them stale precisely because `PLC` and `SLF` are not in its
  selection. The audit carries a trap of its own — `ruff check --select RUF100`
  replaces `lint.select` rather than adding to it, so every `noqa` in the tree
  reads as non-enabled; `RUF100` has to join the configured selection for the
  run to mean anything.

- **CI runs the tools whose configuration it carries.** The workflow had one
  job and ran one tool: pytest, on 3.12 and 3.14. `pyproject.toml` configures
  six of them and the workflow executed one — ruff, black, pylint, bandit and
  mypy were all configured and none was ever run. `python_requires` declared
  `>=3.10` and no cell had installed a 3.10, and the eighteen Redis
  integration tests in `test_codex_routing_state.py` opt in with
  `CODEX_ROUTING_REDIS_URL` and skipped in every cell they ran in. There are
  four jobs now: `lint` runs ruff and black over the tree and pylint,
  bandit and mypy over the package; `build` builds the archives and checks
  them; `tests` gains 3.10 beside 3.12 and 3.14; `tests-redis` provides the
  server, and sets the variable at job level because the test module reads it
  once at import time. The lint job installs `.[dev]`, so the extra CI needs is
  the extra the repository declares rather than a list in a workflow file.
  Every push to every branch used to start all of it in full; `concurrency`
  now cancels a superseded run on anything but `main`.

- **The two linters that report a backlog are held to a number, not to
  silence.** Pylint scores the package 9.53/10 across 139 modules and exits 30:
  126 broad-exception-caught where a layer catches whatever a request can
  raise, 53 too-few-public-methods on rules that exist to hold one `apply`, 50
  too-many-arguments. Bandit reports 27 findings, 23 of them LOW — twelve
  `random` calls a sampler is meant to make, five "hardcoded password" hits on
  separator strings, and the miner's own `git` calls. A gate that was red on
  the day it was written is a gate nobody reads, so both are held to a floor.
  pylint's `fail-under` moves from 10 to 9.5, and the mechanism behind it
  is worth knowing: `--fail-under` does not add to pylint's exit code, it
  replaces it — `pylint/lint/run.py` exits 0 whenever the score reaches the
  floor, whatever was printed above it — which is why the flag did nothing at
  10, where the exit code could only ever have been the message bitmask.
  Bandit is gated at medium and above, which leaves the four findings worth an
  annotation: the scope digest, a hash of a name rather than of a secret, which
  now says `usedforsecurity=False` — also what lets a FIPS build hash anything
  at all; the docstore pickle the FAISS store reads back; and two
  `from_pretrained` calls on a model path the deployment configures. mypy is
  the third and is not held to a number: the bullet on the type checker
  below takes its 403 errors across 77 of the 139 modules to zero.

- **Building the distribution is checked, and the build stops warning.**
  `python -m build` had never run in CI, and running it turns up three things.
  `twine check --strict` passes on both artifacts — and it reads the metadata,
  never the file list, so `scripts/packaging/check_archive.py` reads the file
  list back out: the five JSONs the package loads its shipped configuration
  from, and the `.version` file `setup.py` reads for its version. Those are what
  `MANIFEST.in` promises, and a distribution can lose either without a test
  noticing, because `test_package_dependencies` walks the checkout and not the
  archive. `setup.py` read `.version` without stripping it, so every build
  printed "Normalizing '0.1.9\n' to '0.1.9'" and the value the metadata was
  built from was not the value in the file. And `resources/knowledge` and
  `resources/routing` hold no `__init__.py`, so `find_packages` never saw them
  and setuptools warned that they were "absent from the packages configuration":
  their JSONs reached the wheel only because `include_package_data` reads
  `MANIFEST.in`. Both are named in `packages` now, and one warning is left —
  setuptools deprecates the `License ::` classifiers in favour of an SPDX
  `license` string, which wants setuptools 77 as the build floor; the entry on
  the license below is where it is cleared. The script sits in
  `scripts/packaging/` rather than `scripts/dist/` because `.gitignore`'s
  `dist/` matches at any depth: under that name it was invisible to git, to
  black's exclude and to ruff at once, and `black --check` went on reporting
  199 files instead of 200.

- **pylint's configuration joins the one file, and the dump it replaces said
  what pylint already said.** `.pylintrc` was a verbatim `pylint --generate-rcfile`
  dump — 639 lines, 122 options across 18 sections — and generating a pristine
  rcfile in a directory with no configuration present, then comparing it option
  by option, leaves exactly one difference: `fail-under`, which was the dump's
  own default and not a number the project chose either. The comparison has a
  trap in it — `--generate-rcfile` run inside the repository reads the existing
  `.pylintrc` first, so a naive diff compares the dump against itself.
  `[tool.pylint]` in `pyproject.toml` holds the three things the project decides
  — `fail-under = 9.5`, `py-version = "3.10"`, `persistent = false` — plus
  `max-line-length = 100`, the number ruff reads. `py-version` is not a no-op:
  pylint infers it from `sys.version_info`, so the same tree analysed under 3.12
  would be held to 3.12's rules and the report would differ per cell for a
  reason nobody reading it can see. `persistent` turns off the write and not the
  read — `pylinter.py` calls `load_results` unconditionally on both paths that
  print a score — so a stats file already on the machine still prints its
  "(previous run: …)" clause, which is what this repository's own run had been
  showing. The report is unchanged: the two runs diff line for line over their
  580 messages, and both land on 9.53/10.

- **The license is declared once, and `dev` says where it stops.** `setup.py`
  declared it twice — `license="Apache-2.0"` and a `License :: OSI Approved ::`
  classifier beside it — and setuptools deprecates the second in favour of the
  first, four times per build. The classifier goes, `[build-system]` goes to
  `setuptools>=77`, the release that reads a license as an SPDX expression, and
  the build ends on the file list and nothing else. `twine check --strict`
  passes either way and the wheel's 148 entries are the same list in both
  builds, so METADATA is the only file whose bytes moved. What the SPDX route
  does not buy here is `License-Expression`, which setuptools sets from the
  `[project]` table in `pyproject.toml` while this package declares its metadata
  in `setup.py`; `setup(license_expression=...)` does emit the field, beside a
  `Dynamic: license-expression` line, and a `[project]` table holding only the
  license would split the metadata across two files. Both belong to moving the
  metadata into `pyproject.toml`, which is a change of ownership and not of
  licence. The version classifiers are corrected on the way: they claimed 3.10,
  3.11 and 3.12 while `python_requires` is >=3.10 and the matrix runs 3.10, 3.12
  and 3.14, so 3.11 was declared and never exercised and 3.14 was exercised and
  never declared. They now enumerate everything `python_requires` permits, which
  is the support claim and not the coverage claim, and `[tool.black]`'s
  `target-version` joins them: the tree said 3.12 in three places and 3.10–3.14
  in one. The `dev` extra becomes ranges rather than floors — the bottom the
  release each configuration was measured against, the top the major above it —
  because the lint job installs the extra with no constraint of its own, so a
  major released the day after a commit would turn that job red on a commit that
  changed no Python.

- **The environment prefix names itself, and a test finally pins it.**
  `llm_router_plugins/constants.py` held two lines: a class named
  `_DontChangeMe` with one string in it, imported by its private name from four
  modules across the package. The name stated the consequence instead of the
  content — what it says is that the value must not move, and what it is, is the
  prefix of every environment variable the plugins read. It becomes
  `MAIN_ENV_PREFIX`, and the reason the value is frozen moves into the comment
  above it: the router's run script exports the variables, so a deployment that
  already sets `LLM_ROUTER_*` would stop being read if the prefix moved, with no
  error, because all eleven reads carry a default. Nothing pinned any of it — no
  test set any of the eleven variables, so the value could have moved and the
  suite would have stayed green, the prefix and the suffix simply having stopped
  meeting — so `tests/test_constants.py` adds five, and two mutations confirm
  the pair is not vacuous.

- **The fix plan for the knowledge layer moves under `docs/`.** `POPRAWA_KB.md`
  sat at the repository root: 335 lines, a completed plan in which every item
  carries its status and its commit, and the only one of the root's three
  markdown files that was not a reference. It was referenced from nowhere. It
  also changes what the knowledge layer makes of it, which is worth more than
  the tidiness: `classify_document` decides on the file name and the top-level
  directory alone, so a file under `docs/` is a `guide` and one at the root is a
  `note`, and the policy's `doc_types` admit a guide in all six modes while a
  note is admitted in two — debug and plan. So a repository whose own guide says
  to write documentation under `docs/` was carrying its one document about the
  knowledge layer where the modes retrieve from least often. It becomes
  `docs/kb-fix-plan.pl.md`, `kb` because that is the abbreviation the layer
  already uses, and the body is untouched.

- **The two fast gates run before the commit, not after the push.** The lint job
  ran five tools and a commit could reach the push having run none of them.
  `.pre-commit-config.yaml` runs ruff and black and only those two: pylint is
  four minutes over 139 modules, bandit re-reads the tree it has just read, and
  mypy is three and a half minutes over the same 139. The hooks are
  `repo: local` rather than the `ruff-pre-commit` and
  `black-pre-commit-mirror` repositories, because each of those builds its own
  environment from a pinned rev and the version of a tool would then be written
  down twice — once in the `dev` extra's range and once as a rev nobody
  revisits. Both mirrors sit exactly on the versions installed today, which is
  what a pin nobody reopens looks like on the day it is written.

- **The README says how to develop the package.** It described the plugins and
  ended on a RAG search example, and said nothing about the tree it lives in, so
  a contributor read the workflow file to find out which commands to run and
  what each one is held to. Section 6 carries the one install, the commands as
  CI runs them — `bandit … -c pyproject.toml` rather than `bandit -r`,
  because `-c` is not optional, and `pylint llm_router_plugins` rather than
  `pylint .`, because pylint cannot be handed `tests/` — the two line-length
  numbers, the four jobs and what each gates on, and the extras. Every number in
  it is one `pyproject.toml` or the workflow already carries; the test count is
  left out, because a number in the README that moves is the one that goes stale
  first.

- **The prefix is composed all the way down, and a test says so.**
  `constants.py` names `MAIN_ENV_PREFIX` and four modules build their variables from it,
  but eight assigned the literal `"LLM_ROUTER_"` themselves: two prefixes and three
  variable names that restated the root by hand. The value was right in all of them and
  no environment variable moves; what was wrong is that the chain `MAIN_ENV_PREFIX ->
  SEMANTIC_ROUTING_PREFIX -> …` stopped being drawn after four, so a deployment that
  renamed the prefix would have followed those and left the rest reading variables
  nothing exports, with no error, because every read carries a default. They are
  f-strings now — `worker.py`'s two reads of the router's own prefix included, which
  become `_IN_DEBUG_ENV` and `_LOG_LEVEL_ENV` — and the two scripts take the prefix from
  the package rather than spelling it a third time. `tests/test_constants.py` grows the
  test that says so: it reads the source of the package and the scripts and asserts that
  exactly one literal assignment remains, which is what the two it already had miss —
  neither notices a layer that went back to typing the eleven characters out. 8 literal
  assignments before, 1 after, and 9 prefix constants byte-identical to what they were.

- **The four simple-semantic overrides are named the way the plugin reads them.**
  Composing the prefix exposed a name that had already drifted. The reader builds its
  variables from `LLM_ROUTER_ROUTING_SEMANTIC_`, so the four overrides carry that
  segment, and three documents named them without it: the top-level README,
  `utils/routing/README.md` in nine places including the sentence that states the
  prefix, and — in code — the two warnings `_load_config` writes when the thresholds are
  malformed. Two documents already had it right, which is what makes this a drift and
  not a difference of opinion. It is not cosmetic: an operator who follows the routing
  README exports `LLM_ROUTER_ROUTING_MODELS`, the plugin reads `…_SEMANTIC_MODELS`,
  finds nothing and falls back to the shipped pool. The warnings were the worse half,
  because they are the one an operator reads *after* setting a variable, and they
  corrected a value they were told about by naming a variable nothing reads.

- **Bandit gates at its default, and the 23 LOW findings are annotated where they are.**
  The lint job ran `bandit … -ll`, and the flag was doing one job: carrying 23 LOW
  findings past the gate so that the four worth an annotation could stay annotated at
  their own sites. But `-ll` is a severity filter applied at the gate, and a filter at
  the gate is not a decision about a finding but about the class — so a 24th LOW finding
  would have been invisible in exactly the way the first 23 were, and a reader of the
  workflow had no way to tell the two kinds apart. The flag is gone and each of the 23
  carries a bare `# nosec` with its reason in a comment above it: twelve
  `random.Random()` exploration draws, three strings bandit read as credentials, two
  `token` defaults of `""`, the miner's five `subprocess` calls and its one bare `git`,
  and the docstore's `import pickle`. What stays in `[tool.bandit]`'s `skips` is the
  other kind — B101's five asserts and the eleven `try`/`except` that passes or
  continues over an optional import — which is a statement about the layer and not about
  a line.

- **mypy is held to strict, less the four rules it names, and the count is zero.**
  `[tool.mypy]` said `strict = true` and nothing else, with a comment above it
  explaining why CI only reported the count — 403 errors across 77 of the 139 modules,
  no breakdown, and no way to tell from the file which of them anyone intended to fix.
  Strict accounts for 250 of the 403, and the three rules behind the other 154 report a
  property the package shares rather than a line: 38 of the 77 files are
  `fast_masker/rules/*`, one `Dict`-typed field and one unannotated `apply` per rule.
  Each of the four is switched off in the table with its count beside it, which is a
  smaller statement than the 250 `# type: ignore` it would otherwise need and one a
  reader can turn back on to see what the tree owes. The remaining 167 are annotations,
  and two of them were declarations the code had outgrown — `is_collection_of` annotated
  `-> bool` while returning `Optional[str]`, and a `snapshot.weights` that is
  `snapshot.ranker.weights`. `continue-on-error` comes off in the same release, and the
  three places that said mypy reports its count now say what it gates on.

- **A `v*` tag builds the release and uploads it.**
  Nine releases were tagged and published by hand and the tag carried no meaning a
  workflow could read: `ci.yml` triggers on `push.branches`, so a tag reaches neither of
  its triggers. `release.yml` is one job — the version step, then the build half
  `ci.yml` already runs and not the test half, because the commit under the tag started
  CI when it was pushed — and then `pypa/gh-action-pypi-publish`, which exchanges the
  runner's id-token for a scoped upload token rather than holding a PyPI API token in
  the repository's secrets. Ahead of the build is the one check none of those can make:
  three files carry the version and none reads another, and they disagreed this cycle. A
  distribution built from a `.version` that reads 0.1.9 under a `v0.1.10` tag passes
  `twine check` and the index refuses it with a conflict long after the run started.

- **The twelve documents under `docs/` are linked from the README.**
  Nine of them are a guide per plugin, and each of those nine has a README of its own
  beside the code, so the operator's set and the maintainer's set sat side by side with
  one of the two reachable from the front door. Each plugin section now links its guide
  beside the README it already linked, and a new section 7 indexes all twelve, because
  `kb-fix-plan.pl.md` is a plan and has no plugin section to hang off. Section 7 also
  answers why the directory is called `docs/`, which turns out to be a decision already
  in code rather than a convention: `classify_document` classifies by path alone,
  `guide` is in the `doc_types` of all six work modes and `note` in two, so a document
  that moves out stops being retrieved by four of the six.

### Fixed

- **A fresh install of the plugins no longer needs the application that ships
  them.** `llm_router_plugins/utils/pipeline.py` imported `ApiModelConfig` from
  `llm_router_api` at module level, and `llm_router_api` is the host: it is not
  declared in `setup.py`, not installable from the package, and no utils plugin
  needs it — the pipeline only forwards the config to each plugin's `apply`. The
  import moves under `if TYPE_CHECKING:`, which is what it had always been for a
  type checker, and the `pytest.skip` that excused `utils/pipeline.py` from
  `test_package_dependencies` goes with it: 140 modules are now checked against
  the declared dependencies instead of 139. The test's own walk already stopped
  at a top-level `if`, so a guarded import was never counted; that is now written
  down where it is relied on. The same docstring is corrected on the way — it
  promised a `(is_successful, result)` tuple copied from the guardrail pipeline
  while the method returns the payload the last plugin produced: a utility plugin
  rewrites a request, none of them approves it.

## 0.1.9

### Added

- **The miner quotes fairly, and says when it cuts.** The diff a document
  carries is spent file by file under a budget: an envelope is split into its
  per-file sections, source files are quoted before generated bookkeeping
  (`dist/`, `build/`, lockfiles, snapshots, the miner's own list), a section
  that fits only partly is cut in front of the next `*** Update File:` header
  rather than in the middle of a hunk, and every file the budget could not
  reach is named in a marker — a partial document that reads as complete
  sends the next session to apply half of a fix. The kinds that carry a whole
  task (`playbook`, `task_solution`) quote under a wider ceiling (8000,
  against the 4000 of a single failure's fix; the read path already holds the
  real ceiling, the assembler quotes 1800–3000 of whatever is retrieved), and
  a ceiling an operator lowered below a kind's own wins for every kind. The
  cut is counted: each mining pass reports a `truncated` diagnostic, the layer
  records `mined_docs` / `mined_truncated` per scope, and `stats` prints them
  as `mined` / `trunc` columns beside the new `truncated_share` rate.
- **The read path asks a better question, and answers it with less.** `_extract_keywords`
  mines the user's own sentence as well as the failure and the command — backticked
  identifiers, `snake_case` and `CamelCase` tokens included — so a `plan` or `implement`
  turn whose query was empty before now asks the text index something, and agent verbs
  stop counting as keywords. `path_scope_for` reads the *module* the paths share instead
  of their common prefix, so `src/auth/jwt.py` and `tests/auth/test_jwt.py` scope the
  search to `auth` instead of zeroing the filter; a scope that would filter everything
  back out is dropped, not applied. `max_results` is derived from the mode's source
  limits as `max(6, min(limits × 2, 12))` — the old floor of 15 made the engine fetch
  150 vectors per query and queue for seconds — and the debug query is built from the
  line that names the failure, not the `Process exited` wrapper or the traceback frames
  around it.
- **The store re-asks a contested result before the block is built.** A `debug` request
  whose top hits sit within `rerank_contested_gap` of each other (default `0.05`) is
  answered by a second pass over the top five with the cross-encoder, under the same
  deadline the first search ran under: the cost is paid only when the engine was not
  confident, and a rerank that cannot finish in time is the first pass's answer, not a
  timeout. `rerank_when_contested`, `rerank_contested_gap` and `rerank_top_k`
  (`…_RERANK_WHEN_CONTESTED`, `…_RERANK_CONTESTED_GAP`, `…_RERANK_TOP_K`) keep it off by
  default until a deployment's CPU can spare it.
- **The assembler ranks by resemblance, not by coincidence.** The signature bonus is
  continuous: a failure apart by one variable name from the document's earns a share of
  the full bonus in proportion to the Jaccard of their tokens instead of nothing. A
  recipe that is superseded — an older document for the same file whose failure the
  newer, better-attested document also names — is damped by half a vote, so a block
  does not carry two fixes for one file when one of them is what the agent stopped
  doing. A single, highly relevant recipe may spend up to 3000 characters instead of the
  shared quote ceiling, because a fix that is cut off is a fix that is not applied. The
  block opens with `> [!IMPORTANT]` and its dead ends under
  `## Known dead ends (DO NOT ATTEMPT)`, which the models that repeat abandoned
  approaches are least likely to ignore.
- **The miner writes less noise, and reads an undo as a verdict.** Patches that change
  nothing but lockfiles or build output no longer quote themselves into a recipe; a
  `git checkout --` / `git restore` / `git revert` of a file the turn just changed is
  mined as `reverted_paths`, the explicit negative signal that the advice was applied
  and rejected; `turn_added_lines` hands the credit assignment the side of the adoption
  comparison that cannot be recomputed later.
- **A repository can bootstrap its knowledge base from its own history.**
  `llm-router-agentic-kb-learner --bootstrap-git REPO_ROOT` (with `--bootstrap-limit`
  and `--bootstrap-since`) reads the commit subjects that say a change repaired
  something — `fix`, `bugfix`, `hotfix`, `repair`, `correct`, `revert` — and publishes
  one recipe per file each touched, with the commit's patch quoted and the subject as
  the signature, through the same publisher the proxy uses, so re-running a bootstrap
  is a no-op. A cold deployment on its first project has no meta-prior to start from and
  no labels of its own yet; the fix commits it already made are the closest thing to
  either, and a commit that only bumped a lockfile is a dependency, not a fix, and is
  skipped. A repository without a git history is nothing, not an error.
- **The verdict is attributed across the turns it actually spans, and checked against
  what the agent did.** A request's documents are kept in a window of
  `_ATTRIBUTION_HORIZON` (3) requests instead of the one turn the layer used to claim,
  so an agent that is shown a fix, edits on the next turn and runs the test that proves
  it on the one after is credited: the verdict walks the window from the newest request
  to the oldest, each injection judged at its own delay, discounted by
  `_ATTRIBUTION_DISCOUNT` (0.85) per turn of it, and a turn that proves nothing keeps
  the window it was given — a no-verdict is not a verdict of zero, and the entries wait
  for one. A document is credited once per verdict, at the nearest injection that
  showed it: three consecutive showings and one green test are one piece of evidence,
  not three, because counting the same evidence three times is the self-reinforcement
  the monitors exist to catch. **The label is now checked against the change itself.**
  A document that shares a file with a resolved turn is credited `1.0` as `adopted` when
  the turn repeated at least 40% of the lines the document's diff adds — shown, adopted,
  green is the only causal chain the layer can observe; it is logged as an exposure with
  no label when it repeated less than 5% of them — same file, none of the change, the
  turn had its own reason to be there, and a credit it did not cause is not a credit.
  A document about a file the agent reverted is labelled `-1.0` as `reverted`, whatever
  else the turn shows: applied and then undone is the strongest negative available
  without waiting for the failure to come back.
- **The ranker fits the ranking, not just the labels.** `learning.loss` gains
  `pairwise` beside the original `pointwise`: the objective is then the
  log-likelihood of the order, one comparison at a time — the probability that the
  document a request credited should have stood above the one it blamed — built only
  from pairs of opposite judgements of the *same* request, capped at 20000 and taken in
  a deterministic order so the same corpus fits to the same weights. The Newton step is
  RankNet's, over the difference of the two feature vectors, with the same ridge prior
  and the same backtracking as the pointwise fit. A corpus whose verdicts never
  contradict a request has an order to learn and nothing to learn it from, and the fit
  falls back to pointwise — and the report names which of the two actually ran, because
  "pairwise was asked" and "pairwise fitted" are two different answers.
- **A cold repository starts from what the others learned.** `compute_meta_prior`
  takes the mean of the weight vectors the scopes this pass *accepted* — a fit the gate
  refused carries the neutral vector, and a neutral vector is not a repository's
  opinion, it is the absence of one — and refuses to write it at all below
  `meta_prior_min_scopes` (3) accepted scopes, because one repository's weights are
  that repository's accidents and a prior of accidents is worse than the policy. The
  learner reads the prior once per pass (`meta_prior_enabled`, off by default), fits
  every touched scope from it as a MAP prior, and rewrites it from what this pass
  accepted; a pass that accepted nothing leaves the prior alone, because a pass that
  saw no evidence is not a reason to forget the evidence an earlier pass saw. The prior
  lives at `{prefix}:meta_prior` under the same schema the snapshots use, and a prior of
  another schema or the wrong length is read as no prior.
- **The candidate carries the state the document sits in.** `CandidateFeatures` grows
  from 15 to 22 features, at the end of the vector so the order of the first fifteen
  is unchanged: `score_x_path` and `sig_x_cmd` (the interactions the plan named),
  `agent_loop_level` (saturating at eight — the first try wants the general and the
  third wants the specific, the verified, the about-this-failure), `is_human_doc`
  (documentation is prose about how the repository does things; a recipe is a record of
  what happened, and a corpus that varies only one of the two cannot identify the
  weight of the other), `patch_sim_prior` (how much of the document's diff the turn's
  own change repeats — the label the credit assignment reads, as the feature the model
  reads it with), `query_intent_align` (a fix in debug, a procedure in implement, a
  page in plan — whether the match is the kind of document the turn is looking for,
  which text matching cannot see) and `error_class_match` (the class of the exception,
  `KeyError` not the message, matched case-folded; both halves of the pair must name
  the class). `SNAPSHOT_SCHEMA` is now 2, and a snapshot of another schema is refused,
  not read under the wrong names.
- **The tune searches the space instead of walking it.** `--search bayesian` replaces
  the grid with a TPE walk on a `--evaluations` budget (default 40): the first eight
  measurements are uniform, each one after that is proposed by the ratio of the
  Parzen-window density of the measurements that earned most to the density of the
  rest, half the candidates drawn from each, and a proposal that repeats a measured
  point is resampled and then given up on in favour of a uniform draw. The search
  ranks on the multi-criteria objective the plan named —
  `hit + 0.3·recall − λ·chars − 1.5·max(0, floor − precision)` — because a point that
  cannot keep the precision floor pays a penalty that grows without bound as it misses
  it, and a very high hit rate cannot buy its way under a constraint the number
  contains. The walk is deterministic under `--seed`: the same dataset, budget and seed
  propose the same points in the same order, which is the only reason a report saying
  "the search found this" can be checked by anyone but the machine that found it.
  `--write-policy` writes the chosen point next to the report as
  `agentic_knowledge.tuned.json`, a proposal with the numbers it claims so the merge
  into the real policy is a diff against the evidence: the layer never reads the file,
  and a tool that edits the policy it measured against has answered its own question.
- **The feature table the fit can move is named in the report.** A corpus that varies
  none of a feature's values cannot identify its weight, and the report of a fit now
  says which features it could move — the varied ones inside the learnable set — so a
  scope that "learned nothing" can be read as "the corpus held no variation to learn
  from" rather than as a failure of the fit.

- **A literal question is asked of the engine's text index alone.** When the tokens of a query
  are mostly identifiers — an exception class, a dotted module path, a `::`-qualified name, an
  underscored function — the request drops the vector leg: no embedding of the query, no round
  trip to the vector store, and no cosine drifting to whatever the code merely resembles. The
  share that decides is `read.fts_only_min_identifier_share` (`…_FTS_ONLY_MIN_IDENTIFIER_SHARE`,
  default `0.5`; `0` keeps every search on both legs), and it counts only tokens that look like
  code — the prose words of a question never count, so a query that merely *mentions* one
  identifier among its words still asks both legs. The engine answers such a search on its own
  scale, `score_scale: "fts"`: a `Postgres` text rank, which `escalation.strong_recipe_scores`
  leaves unnamed and so measures against the fallback `strong_recipe_score`. The fast path asks
  the engine that already supports it (`lexical_only` in the search options, added to the engine
  beside this change) and says so in the read's own log line.
- **The read path stops asking the engine a question a turn cannot have.** A turn
  that named no file, met no failure and ran no command builds its query from its
  own sentence alone, and below a dozen characters that sentence is an
  acknowledgement, not a question; such a turn now makes no search at all instead
  of three. A short turn that carries any of the three structured signals is still
  asked, so the guard is about what a query is built from, not about how briefly
  the operator wrote.
- **An identical question, asked twice in one generation, reaches the engine once.**
  `KnowledgeStore` keeps a short-lived, per-process memo of the answers it has
  already given to a frozen `SearchRequest`, so a read that asks the same question
  of the same collection more than once pays the transport only the first time.
  Only a real answer is remembered — a down engine and a collection not indexed
  yet are states that change, and both are asked again. A memo hit carries
  `reason: "memo"`, and the scoreboard counts it as `memo_hits`, the saving read
  against `searches_per_request`; the `llm-router-agentic-kb-stats` table gains a
  `memo` column.
- **`agentic_knowledge` measures itself, and says so on one line.** `KnowledgeMetrics` counts every read-path
  request onto a per-scope, per-day Redis hash and derives the rates the knowledge layer is judged by:
  `adoption_rate` (of the turns shown knowledge, how many went on to mine a verified fix),
  `knowledge_help_rate` (the same verdict per document), `failure_turn_share` and `loop_turn_share` (meeting a
  failure at all, and meeting it often enough to be stuck — the layer's own threshold decides which is which),
  and `escalation_rate`. Written once per request after the payload is final, in one pipelined `HINCRBY`,
  fire-and-forget: a Redis that cannot be written costs a metric and never a request. Without Redis the
  counters still count, in process only. The new `llm-router-agentic-kb-stats` command reads them back as a
  table or as JSON, for one repository or several, over a window of days; a rate with no measurement behind
  it is `null`, never `0.0`, so a quiet day cannot be read as a bad one.
- **The counterfactual replay scores retrieval, not just recall.** Each reading variant's report gains
  `precision_at_3` and `mrr` against the document that eventually closed the failure, ranked where the search
  returned it and at a document's first appearance. These are measured offline because a live request has no
  ground truth — only the replay knows which document the agent went on to need.
- **The knowledge the layer shows is scored by the engine, not only by one process.** The feedback the read
  path settles — a turn that verified a fix credits the document it was shown, a turn that repeated the same
  failure blames it — now increments a shared Redis hash and, once a policy interval has passed, is handed to
  the engine's `update_knowledge_quality` endpoint as absolute totals: a name the engine does not accept stays
  queued for the next attempt, and a verdict that outlives a restart is the deployment's verdict, not one
  worker's. A document is paired with the collection it was retrieved from while the block is still in hand,
  so the push asks the engine for the right one.
- **A source chooses how its full-text keywords are combined.** The keywords of a turn are a disjunction of
  candidate signals — an exception class, a file stem, an identifier — and the engine's default conjunction
  asked the full-text leg to hold all of them in one chunk, which no recipe does: with fifteen keywords the
  lexical half of a hybrid search retrieved nothing. A source may now say `keywords_match: "any"` or `"and"`,
  the mode sets the default for its sources, and a bucket that mixes sources keeps the strictest, because one
  request cannot hold two match modes at once. The shipped policy asks `any`, where the failure shapes the
  query, so a stack trace retrieves the recipe mined from the same stack trace by literal token again.

### Changed

- **Indexing stops masking by default; the scrubbing is an opt-in.** The worker ran
  every document through `FastMasker` and threw the mappings away, which is the right
  deal for a secret and the wrong one for a sentence: the IBAN anchor reads a
  two-letter word as a country code (`must` is `MU`), consumes the words behind it up
  to that country's account length, and — when an `x` falls inside the run, as the `x`
  of `external` does — skips the checksum that would have refused it. A guide of this
  repository's own came back as ``outbound content {BANK_ACCOUNT_…}nal policy``,
  indexed with a hole in the middle of a sentence and no mapping to put the words
  back, and the hole is what the next agent reads. Masking now hangs off
  `write.index_masking_enabled` / `LLM_ROUTER_KNOWLEDGE_AGENTIC_INDEX_MASKING_ENABLED`,
  default `false`: the body, the header's free-text values and the metadata are
  written as they arrived, the masker is never constructed, and the rule that a value
  the reader filters on is never masked holds for free. A deployment that indexes
  documents it considers sensitive turns it on and pays for the damaged text.

- **The snapshot schema is 2.** Snapshots carry the 22-feature order, and
  `load_snapshot` refuses a snapshot of schema 1 instead of reading fifteen weights
  under the first fifteen of twenty-two names: the order of the weights is the schema,
  and a misread is worse than a refusal, because a refusal is served by the policy
  until the model is republished and a misread is served by a model nobody can
  explain. The learner republishes on the first pass after an upgrade.

- **`agentic_knowledge` reads the escalation threshold on the scale the recipe was scored on.**
  `escalation.strong_recipe_scores` states a bound per retrieval scale (`cosine`, `rrf`,
  `reranker`, or `""` for a hit whose scale the engine did not state); `escalation.strong_recipe_score`
  stays as the fallback for a scale the table leaves unnamed, so a deployment that set only the float
  keeps exactly the behaviour it set. A row may be `null` — "decide by identity, not by score" — which
  is what the shipped policy now says for `reranker`, replacing the special case that was hard-coded
  there: a squashed cross-encoder logit is not a relevance, and one number read on three scales was
  three silent rules. `EscalationPolicy.strong_recipe_reason` asks
  `AgenticKnowledgeConfig.threshold_for_scale(hit.score_scale)` per hit, and the start-up check names
  the label a bound came from instead of assuming one scale for the whole deployment.
  Overridable as JSON with `LLM_ROUTER_KNOWLEDGE_AGENTIC_STRONG_RECIPE_SCORES`.
- **A new recipe retires the older recipe of the same failure.** A recipe is keyed by the failure it
  solves, not by the patch that solved it, so a second recipe for the same signature is a correction:
  the first fix met a wall that is no longer there, and a reader who is shown it walks into the same
  moved wall. The worker keeps the pairing in Redis under the failure's digest, and a recipe older than
  `write.supersede_after_days` — one day by default, zero for off — is deactivated on the indexing of the
  newer one: taken out of the search, not deleted, so the quality the verdicts put on the document
  survives the retirement, and a reader who asks by name still finds it. A same-day refinement retires
  nothing.

### Fixed

- **The attribution window no longer loses a verdict a turn early.** `_settle_feedback`
  popped the whole window on every request, so a turn that neither proved nor
  disproved what the previous one showed dropped the previous entry before the next
  verdict could read it: the multi-turn credit the window exists for never arrived.
  The entries are now walked, and only the ones the verdict of this turn read leave;
  the rest stay, capped at the horizon by the arrival that keeps writing them.
- **`_commit_patch` runs in the repository it shows the patch of.** The `git show`
  that quotes a bootstrap commit's change to a file was run from the process's working
  directory, so on a machine where the layer's own checkout is a different repository
  it resolved the commit — or the path — against the wrong history. The repository the
  bootstrap was asked on is the repository the patch is shown from.
- **`LabelStore` reports a failed write instead of raising.** The store's `merge`
  caught a Redis failure and called a `_warn` helper it did not define, so the first
  write failure of a pass turned the pass into an exception rather than into a logged
  warning and a local copy of the corpus.
- **The tune's `--search`, `--evaluations` and `--write-policy` flags exist.** `main`
  read all three from the parser, and `build_parser` defined none of them, so the
  Bayesian search could only be reached by calling `tune()` directly; a run with
  `--search bayesian` on the command line failed with an unrecognized argument.

- **The knowledge layer can learn from its own traffic (`learning`, opt-in).** The layer has
  always voted on what it injected — a verified fix credits the block, a returning failure
  blames it — but every number that turns those votes into a ranking was chosen by hand.  They
  can be estimated instead, and `learning.py` is the estimation: a document's reputation is a
  Beta posterior with a half-life and Thompson sampling (so a recipe nobody has needed for two
  months drifts back to *unknown* instead of staying famous), a per-scope ridge logistic
  regression over the features a candidate already carries is fitted offline, and a per
  `(mode, kind)` bandit learns what a character of one source's budget is worth.  Nothing
  trains on the request path: the proxy reads a reputation from one hash and a versioned
  snapshot from one key, writes the features it showed to a bounded training stream, and every
  multiplier is clamped to the `0.3 … 1.5` range the static counter already used.  A fit the
  holdout cannot separate, or a scope with too few labels, publishes a *neutral* snapshot —
  which reads as `1.0` and is the layer as it behaves today.  The policy JSON is never
  overwritten by a model; the model multiplies and the policy clamps.
  **The verdict is now graded per document** rather than credited to the whole block:
  `+1.0` names the failure that was fixed, `+0.5` shares a touched file or the command that
  went green, `0.0` proves nothing about that document and trains nothing, `-1.0` was about the
  failure that came back, `-0.3` rode along in a block that did not help; a document whose own
  header names nothing falls back to the block's verdict, marked `coarse` so a fit can tell the
  two kinds of credit apart.  A graded verdict enters the fit as its **direction** with weight
  `|label|` — half an observation of success, a third of an observation against — because the
  likelihood is Bernoulli's; putting the graded number in the target instead makes `+0.5` an
  observation that `p = 0.5`, which teaches nothing while still counting as labelled when the
  fit is gated, so a scope of plausible verdicts would clear the holdout and publish a model
  that had learned nothing.  Off by default (`learning.enabled`,
  `LLM_ROUTER_KNOWLEDGE_AGENTIC_LEARNING_ENABLED`); **the training log is written either way**,
  because a label can only be attached to an exposure that was recorded while it happened, and
  collecting with learning off is the recommended first step.
  `llm-router-agentic-kb-learner` drains the stream, fits every scope and publishes; the
  annotation carries `model_id`, `holdout_auc` and `labelled`, so "why was this recipe first"
  is answered from the response.
- **The injection votes live in Redis, not in one worker.** `FeedbackTracker` was built without
  a client, so a verdict counted in one process was invisible to the others and gone on
  restart — the shared reputation the changelog had promised never existed.  The plugin now
  wires one fork-aware handle through a lazy client to the tracker, the reputation store, the
  bandit, the training stream and the model snapshots; with no Redis each keeps the in-process
  state it had before, and `metrics.feedback.source` says which of the two is answering.
- **The learner keeps a labelled corpus, not just a batch.** The stream is a queue and a queue
  is trimmed, so a model fitted on the newest batch models only what survived ``MAXLEN`` this
  hour.  One hash per scope accumulates every settled judgement, keyed by (session, generation,
  document) so a re-injection of the same document in the same generation corrects one record
  instead of duplicating it, and an unlabelled exposure never overwrites a judgement.  The
  learner resumes from a persisted cursor: a restart reads only what has not been read, and the
  batch decides *which* scopes are worth refitting while the corpus decides what the fit says.
- **The holdout is split by session, not by sample.** A sample-level split puts two injections
  of one session on opposite sides, so the holdout measures how well the model remembers that
  session rather than how well it generalises.  A session now stays whole, and a corpus of a
  single session keeps it in the fit instead of training on nothing and scoring on the data it
  was meant to measure.
- **A label counts for what its evidence is worth.** A counterfactual verdict — the next turn
  mined a fix, and this document could have caused it — is stronger evidence than the coarse
  rule that credits everything that was on screen, and the two are no longer weighed equally:
  a coarse label moves the fit half as far, the direction of a verdict untouched.  A fit is
  gated on the weighted evidence it rests on (`learning.min_evidence`), reported as
  ``evidence``, and refused with `evidence_below_threshold` when a corpus of many weak labels
  has not actually observed much.
- **The learner command bounds its own work.** `--max-records` caps what one pass reads,
  `--window` bounds the corpus per scope, `--reset-cursor` starts at the head of the stream,
  and `--show` prints the weight vector of every touched scope.
- **A disabled learner is absent, not a vote of one.** With `learning.enabled: false` the read
  path no longer asks the learner for a multiplier at all: a `1.0` from a disabled learner
  would have silently overwritten the static feedback counter's `0.3 … 1.5`, so "learning off"
  would still have been steering. The switch is checked first, and a disabled policy is
  treated as absent — no ranking vote, no snapshot read, no `model_id` in the annotation next
  to `enabled: false`. The collection is not off with it: exposures keep landing in the
  training stream, because a label can only attach to an exposure that was written down while
  it happened.
- **The replay measures what the learned path adds.** The counterfactual replay of
  `knowledge/agentic_knowledge/evaluation.py` gains a fourth variant, `read_learned`, beside
  `no_kb`, `read` and `read_escalate`: it walks the sessions in order with a real
  `LearningPolicy` in memory — one per scope, because the holdout split is by session — and
  the anti-leak rule stays a rule about time, the model a request may see having been fitted
  on labels already earned when that request was scored. The report gains
  `model_uplift_vs_read` — the difference of the two hit rates with a bootstrap interval
  resampled by session (200 draws, fixed seed), because the turns of one session are not
  independent evidence; one session reports a point and no interval, and says so — and
  `char_efficiency`, `turns_saved` per `injected_chars_per_turn`, the number the layer is
  actually paid for, because knowledge costs tokens. A per-scope appendix records how often
  the fit ran and which gate refused it, so "the model never fitted" and "the model fitted
  and was refused" stay two different answers.
- **A published fit keeps what it replaced, and can go back.** A publish now retires the
  snapshot it displaces into `{key_prefix}:model_history:{scope}`, newest first, deduplicated
  by `model_id`, capped at `learning.snapshot_history_size` (8; 0 keeps only the live key),
  and `llm-router-agentic-kb-learner --history` prints the model in force and what a rollback
  could reach, with each row's own holdout AUC and sample count. `--rollback <model_id>`
  copies one of them back to the live key and retires what it displaces, so a rollback is
  itself reversible; an id that is not in the history is refused, because a rollback to a
  model nobody fitted is a fresh publish wearing a disguise.
- **The scoreboard reads the learned state of a scope.** `llm-router-agentic-kb-stats
  --learning` prints, per scope: the model in force and the evidence it was fitted on, the
  history a rollback could reach, the label corpus it rests on, the bandit's value per
  `(mode, kind)`, and the self-reinforcement monitors of the training log — the share of
  documents with more than 50 exposures and the heaviest of them, the trend the plan's
  "does it grow monotonically" is about. The scoreboard rows are unchanged; `--json` gains a
  `learning` block for a dashboard to consume.
- **The policy's thresholds can be searched on a replayed dataset.** `llm-router-agentic-kb-tune`
  walks the Cartesian product of the values the operator names — `min_similarity`,
  `strong_recipe_score`, `loop_threshold`, and a factor on each source's shipped weight —
  replays every point, and reports the one maximizing `recipe_hit_rate − λ ·
  injected_chars_per_turn` under the constraint `escalation_precision ≥ --precision-floor`
  (a missing floor is 1.0: only escalate when it is the loop). The report is JSON and
  markdown with the winner and the deltas against the shipped policy on the same sessions, so
  a pull request can quote it; a point below the floor is reported with the reason and not
  selected. It writes nothing to the policy: the file is the operator's to change, and a
  tune that edits the policy it measured against has already answered its own question.
- **The annotation names the multiplier of each candidate.** The read's `learning` block gains
  a `candidates` map, one entry per injected document: the multiplier it got and the three
  factors that made it — the document reputation, the per-scope model (with its exploration
  flag) and the source bandit's value-per-character — so "why was this recipe first" is
  answerable from the response itself, not from a log nobody kept.
- **How the router learns, end to end.** `agentic_routing/README_LEARNING.md` writes down
  every mechanism that adapts behaviour over time or consumes labelled data: the frozen
  index, the calibration loop and its grid, the session memory, and the knowledge learned
  path — features field by field, labels and how traffic becomes a target, the Redis layout,
  the publishing gates, the `read_learned` replay and its uplift interval, the response
  annotation, the threshold grid and its objective, and what is never learned.
- **An exposure remembers whether the ranking explored.** Every training-stream record
  carries `exploration`: `explore` when the model's Laplace spread was drawn for that
  document on that request, `greedy` when its mean was taken.  It is written with the
  exposure and not reconstructed, because the draw belongs to the request — an off-policy
  reading of the corpus (IPS, a doubly-robust estimate, or the plain question of how much
  of what the layer learned was paid for by exploring) needs the policy that produced the
  vote, and that policy is gone by the time a verdict does.  A document ranked twice in a
  generation and explored once counts as explored, and the ledger of draws is bounded to a
  generation's window: a draw older than that is a fact about a ranking nobody is holding.
- **The replay measures the reputation loop on its own.** The counterfactual replay gains
  `read_reputation` beside `read_learned`: the same walker with the learner's other two
  loops held back — the document's Beta posterior, no fitted weights, no source arm, in a
  namespace of its own — and the report gains `reputation_uplift_vs_read`, the same
  session-bootstrapped interval as the model's.  It exists because a learned variant that
  lost ground said nothing about **which** of the three loops lost it: the reputation
  uplift is the phase-2 criterion read on its own, and the difference between the two
  uplifts is what the fitted model and the arms add on top of it.
- **A learner pass holds a lock, and only one pass at a time.** A pass now takes
  `{prefix}:learner:lock` (`SET NX EX learning.lock_ttl_seconds`, four hours by default)
  before it drains anything, and a pass that finds it held logs one line and exits without
  fitting: two overlapping passes read the same cursor, publish over each other, and leave
  two histories with no record of which fit won — which is how a cron whose previous run is
  still going, or a second impatient operator, used to end up deciding what a scope serves.
  Release is a compare-and-delete on the token the pass was given, so a pass that outlived
  its own TTL cannot delete the lock a later pass has since taken.  `--force` writes past a
  held lock when an operator has decided that pass will not finish; `--lock-ttl` moves how
  long a crash is overridable in.
- **The scoreboard reads the shape of the corpus, and how much of the log was paid for
  exploring.** The `--learning` view's corpus block gains a **per-feature mean and standard
  deviation** over the labelled rows: the shape of the input the next fit will read, which is the
  only way "the fit refused because the input moved" becomes a claim anyone can check, and a
  feature whose standard deviation is `0` is a feature the fit prunes before it starts (the
  hand-printed view names how many of the fifteen that is).  A scope with nothing labelled gets
  no distribution at all, because a distribution over unlabelled exposures describes the traffic
  rather than the corpus.  The log's monitors gain the window's **explored share** — the records
  whose ranking drew the model's Laplace spread instead of taking its mean — counted from the
  record's own `exploration` field, because a greedy vote is one the policy already serving would
  have cast anyway, and a corpus of nothing else tells a fit what the current model believes, not
  what is true.  A record written before the field existed counts as greedy, the behaviour it was
  written under.
- **The tune can no longer meet its escalation floor by escalating on nothing.** A precision
  floor is satisfiable by a point whose loop threshold is high enough never to fire: it never
  escalates, it never escalates wrongly, and it reads as flawless on the one number the search
  was constrained by, while catching none of the loops the dataset recorded.  The replay now
  counts the ground-truth loops each variant was shown and reports the variant's
  `escalation_recall` — the share of them it escalated on — and `llm-router-agentic-kb-tune`
  gates a point on `--recall-floor` beside the precision floor, refuses a point that breaks both
  with both reasons, and prints the number in both delta tables and in the objective line, where
  the absence of a floor is said out loud rather than left for a reader to notice.  A dataset
  with no loops meets the floor by definition: nothing to catch is not a recall of zero.
- **The tune selects on calibration and is judged on a holdout.** `--holdout-session`
  names sessions the grid may not select on (the operator's own holdout wins over any
  fraction), `--holdout-fraction` splits the dataset by a hash of `--seed` and the session
  id so two runs split the same way, and a fraction never eats the calibration.  Every grid
  point now carries what it earned on each half and the report holds two delta tables — the
  one the winner was chosen on and the one it was judged on — because a point selected on
  the sessions it reports has been fitted to them, which is the criterion the plan set for
  this command and the tool did not enforce until now.  A run with no holdout named says so
  in the report instead of printing a column of zeros.

- **A learner's reputation now keeps the clock its owner keeps.** `LearningPolicy` built
  its `DocReputation` without the injected clock, so a replay that counts its turns and a
  test that freezes time both decayed reputation against the wall clock instead: a
  posterior half-decayed against its own timestamps, an exposure count that truncated a
  judgement away, and a report that could not be reproduced from its seed.  The policy's
  clock is passed through now, and the replay's counter is the only clock the learned path
  reads.
- **The ranker's feedback is the deployment's, not one process'.** `all_feedback()` answered
  from process memory, so every worker ranked the same recipe by the votes *its* requests had
  cast, and a restart zeroed the whole reputation the static counter had been built to keep
  shared. The shared hashes are now read in one `SCAN` pass over the feedback namespace with a
  pipeline of `HGETALL`s, trusted for 5 s so a keyspace walk is paid at most once per worker
  per generation, and a shared read that fails falls back to the local verdicts rather than to
  an empty answer — the local ones are re-read on every call, because without a shared store
  they are all there is. `metrics.feedback.source` says which of the two answered.
- **The first verdict of a freshly booted process is no longer held back.** The rate-limit
  of the feedback push compared `time.monotonic()` against a "never pushed" sentinel of
  `0.0`, but the clock has no fixed origin: on a machine whose uptime is below the interval
  — a runner, a container, a proxy restarted in the first hour — the sentinel reads as
  "pushed a moment ago", and every settled verdict of that boot was gated away silently.
  "Never" is `None` now, and the interval counts from the push that actually reached the
  engine.
- **A timeout the operator set is the timeout the layer uses.** Both `read.sse_timeout_seconds`
  (`…_SSE_API_TIMEOUT`) and `read.timeout_seconds` (`…_READ_TIMEOUT_SECONDS`) were clamped to a
  hard 10 s, silently: a deployment that set `40` waited 10 and read the failure as a broken
  timeout setting rather than as a ceiling nobody had set. The ceiling is now 60 s — a limit on a
  typo, not a policy — and a clamp that does bite logs a warning naming the setting it clamped
  and the number it settled on.  What bounds a request remains `read.timeout_seconds`, the
  budget.

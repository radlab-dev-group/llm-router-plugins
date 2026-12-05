# Agentic knowledge layer (`agentic_knowledge`)

A knowledge layer for coding agents that lives **in the proxy, with no cooperation from the agent**. It reads the
work state the routing plugin has already derived (work mode, phase evidence, request class), retrieves what this
repository has already learned from the **Semantic Search Engine** (SSE), injects it into the request, and learns from
the traffic itself: verified fixes, dead ends, and the window that a compaction is about to throw away. The retrieval
result becomes a routing signal as well — an agent spinning in a loop with no known fix is moved to a stronger model
(*knowledge-or-escalate*).

- **Plugin name (registry key):** `agentic_knowledge`
- **Class:** `llm_router_plugins.utils.knowledge.agentic_knowledge.plugin.AgenticKnowledgePlugin`
- **Default config:** `llm_router_plugins/resources/knowledge/agentic_knowledge.json`
- **Env prefix:** `LLM_ROUTER_KNOWLEDGE_AGENTIC_`
- **Worker:** `llm-router-agentic-kb-worker`
- **Requires:** the SSE client and Redis — both optional, see [Install](#1-install)

It is designed to stand **behind** `agentic_routing_codex` in the utils pipeline: it reads `payload["routing"]`,
`payload["agent_mode"]` and `payload["model"]` as the router left them, and never touches the classifier.

---

## What the plugin changes

| Key                     | Value                                                                   |
|-------------------------|--------------------------------------------------------------------------|
| `input` / `system`      | one extra context block when knowledge was found (adapter-specific)      |
| `model`                 | the escalation model, only when the escalation policy fired              |
| `routing.knowledge`     | annotation of what this plugin did (see [Annotation](#annotation))        |
| `routing.model_before_knowledge` | previous `model`, only when this plugin replaced it           |

Everything else is forwarded unchanged. The plugin never rejects a request.

**Fail-open everywhere except the config file.** A non-dict payload, an unclaimed payload, a parse error, an SSE
timeout, `SSEAPIError`, a missing `sse_lib`, a Redis outage — all return the payload as it came, with at most one
warning that carries no document content. Malformed Redis connection settings disable the features that need Redis and
keep the policy. A malformed **policy** (unknown key, out-of-range weight, non-positive budget) raises at startup, the
same fail-hard rule the Codex router uses.

---

## Quick start

### 1. Install

```bash
pip install -e ".[agentic-knowledge]"               # sse-lib>=0.1.0 + redis>=5
```

`sse_lib` depends only on `requests`. Without it, and without a configured host, the plugin loads and does nothing.
Documentation uploads require both the client and SSE server to support the `upload_files(file_metadata=...)`
contract; update both together. Older clients cannot preserve documentation metadata through file uploads.

### 2. Load it into the pipeline, after routing

```bash
export LLM_ROUTER_UTILS_PLUGINS_PIPELINE="agentic_routing_codex,agentic_knowledge"
```

Knowledge needs the routing decision, so it must run after the routing plugin. Registered in
`MAIN_UTILS_REGISTRY` under `agentic_knowledge`; instantiated once per process.

### 3. Point it at SSE and Redis

```bash
export LLM_ROUTER_KNOWLEDGE_AGENTIC_SSE_API_HOST="https://sse.internal"
# A pre-issued token, or a login for an engine that authenticates by username and password
# (the client logs in on its first call; a token, when set, wins).
export LLM_ROUTER_KNOWLEDGE_AGENTIC_SSE_API_TOKEN="…"
export LLM_ROUTER_KNOWLEDGE_AGENTIC_SSE_API_USERNAME="…"
export LLM_ROUTER_KNOWLEDGE_AGENTIC_SSE_API_PASSWORD="…"
export LLM_ROUTER_KNOWLEDGE_AGENTIC_REDIS_HOST="redis.internal"
```

No `SSE_API_HOST` ⇒ **no reads** (requests pass through). No `REDIS_HOST` ⇒ **no writes**, and the generation cache
falls back to one that lives in the process only (reads stay stateless across workers, see [Stateless mode](#stateless-mode)).

### 4. Run the indexing worker

```bash
export LLM_ROUTER_KNOWLEDGE_AGENTIC_SSE_EMBEDDER="<embedder served by your SSE>"
export LLM_ROUTER_KNOWLEDGE_AGENTIC_SSE_RERANKER="<reranker served by your SSE>"
llm-router-agentic-kb-worker
```

Without a worker the layer only reads: nothing new is ever learned. The embedder and reranker are required because the
worker creates a collection the first time a scope produces knowledge.

The worker is a second process, started by the operator — the router never spawns it. The `llm-router` checkout
wraps that for a deployment whose configuration lives in the router's own run script:
`scripts/plugins/agentic_knowledge/run-agentic-kb-worker.sh` reads that script's assignments (never executes
it, so no second server starts), exports them, and runs the worker with the rest of its arguments.

```bash
# from the llm-router checkout (sibling of this one)
bash scripts/plugins/agentic_knowledge/run-agentic-kb-worker.sh [ROUTER_SCRIPT] [--once | --no-retain | --log-level …]
```

Run it with `--once` from cron to drain a backlog, or without it as a daemon. `--once` logs what the batch did,
because otherwise a cron run that indexed nothing and a cron run that did nothing are indistinguishable.

### 5. Verify

```bash
python -m pytest tests -q -k agentic_knowledge
bash scripts/agentic-kb-eval.sh --enable-escalation
```

The evaluation script replays recorded sessions offline (no SSE, no Redis) and prints a JSON report; see
[Evaluation](#evaluation).

---

## How it works

```mermaid
graph LR
  P[Payload] --> R[agentic_routing_codex]
  R -->|routing, agent_mode| K[agentic_knowledge]
  K --> A[AgentAdapter Codex / Claude Code]
  A -->|AgentTurn| M[EpisodeMiner]
  A -->|AgentTurn| Q[QueryBuilder per mode]
  Q --> C[ContextAssembler]
  C -->|search| S[SSE]
  C --> RC[Redis generation cache]
  M -->|XADD| ST[Redis Stream]
  ST --> W[Worker CLI]
  W --> FM[FastMasker]
  W -->|index_documents / upload_files| S
  C --> E[EscalationPolicy]
  E --> O[Payload + context + routing.knowledge]
```

One request passes through: **adapter selection → parse → mine once → publish once → read (cache → search → assemble)
→ inject → escalate → annotate**. Mining and publishing happen exactly once per request — the write path never
re-annotates, so an escalation decision cannot be overwritten by it.

An edit made through the shell — a here-document piped to `apply_patch`, a `cat > file` — is
still an edit: the phase evidence records the files it writes and the miner closes a recipe on
them, marked as shell-edited, so a fix the agent applied without the patch tool is not invisible
to the knowledge base.

A request the router classified `aux_title` is returned before any of this — a title generation has no repository
knowledge to use, and none is mined from it, so it carries no annotation.

| Module             | Responsibility                                                              |
|--------------------|------------------------------------------------------------------------------|
| `plugin.py`        | `AgenticKnowledgePlugin` — the whole request path, fail-open, annotation     |
| `config.py`        | policy JSON + ENV, validation, availability properties                       |
| `adapters/base.py` | `AgentAdapter` (ABC), `AgentTurn`, `KnowledgeEvent`, `InjectionSpec`         |
| `adapters/codex.py`| Codex: reuses `codex.payload`, `codex.phase`; full read **and** write        |
| `adapters/claude_code.py` | Claude Code: scope, latest user text, injection into `system`; read-only |
| `scope.py`         | repository scope from the declared working directory; collection names; an explicit `--scope` is normalized the same way before it reaches the engine, and a name outside ASCII is transliterated (falling back to a digest) so it cannot mix two repositories or lose its knowledge |
| `signature.py`     | error/stack trace → stable signature + hash                                  |
| `query.py`         | query and SSE filters per work mode; a `debug` query leads with the failure's readable signature and its test command, and a review/test query names the files the turn touched |
| `assembler.py`     | weighted voting over sources, dedup, character budget, rendering             |
| `cache.py`         | `GenerationContextCache` (Redis) + in-process one when Redis is absent; a switch to a mode that reads the same sources on the same budget serves the cached block instead of re-reading |
| `redisclient.py`   | `RedisClientHandle`: lazy, fork-aware Redis client shared by cache and pub   |
| `miner.py`         | `EpisodeMiner`: recipe / playbook / deadend / loop / compaction → `KnowledgeEvent` |
| `docs_ingestor.py` | scans the repository's markdown into `doc` documents and keeps them current  |
| `doc_context.py`   | the standing map of that documentation a session carries, and where it lives |
| `events.py`        | `KnowledgeEventPublisher`: `SET NX` dedup + `XADD`                           |
| `escalation.py`    | `EscalationPolicy.decide`                                                    |
| `sse.py`           | `KnowledgeStore`: thin fail-open façade over `sse_lib`                       |
| `documents.py`     | document kinds, names, metadata contract                                     |
| `learning.py`      | the learned path: document reputation, the per-scope ranking model, the source bandit and the training log — stdlib only, nothing trains on the request path |
| `evaluation.py`    | counterfactual replay over recorded sessions                                 |

### Scope

Knowledge is only worth retrieving inside the repository that produced it. The CLI announces no repository, so the
identifier is the one the agent itself prints: `<cwd>` in Codex's `<environment_context>`, the `Working directory` line
in Claude Code's `system`. A compaction re-sends the whole conversation, and that block then sits behind the
developer instructions — so the leading messages are searched (a fraction of a millisecond, bounded) rather than the
first item assumed. A directory quoted in a tool output is not a declaration: only what the agent sends as a message
names a repository. That path becomes a path-free **scope key** (`scope.strategy`):

- `repo_basename` (default) — the name of the checked-out directory;
- `parent_directory` — `<parent>/<repo>`, for monorepos under a common parent;
- `scope.overrides` — an explicit `declared path → scope key` table, for checkouts that share a basename.

One collection per scope keeps isolation out of the query: a search of one repository cannot return a document of
another, even if a metadata filter is forgotten. The absolute path itself is never indexed. With no declared directory
the scope is unknown, and both reads and writes are skipped (`scope: ""` in the annotation).

### Collections and documents

| Kind              | Category (engine)  | Produced by                                          |
|-------------------|--------------------|--------------------------------------------------------|
| `recipe`          | `recipe`           | `test_failure → patch → test pass`                      |
| `playbook`        | `playbook`         | `patch → test pass` with no failure in between — the correct steps |
| `deadend`         | `deadend`          | a repeated failure, a dead end                          |
| `doc`             | `doc`              | the repository's markdown — [Documentation](#documentation-doc) |
| `session_archive` | `session_archive`  | a request classified `compaction`                       |

One collection per repository, `<prefix>_<scope>`: every kind above is
written into it, told apart by its engine **category** rather than by the name
of the collection. The separation is as hard as a collection was — a search
names the categories it asks for, and the engine resolves them to a set of
document names *before* the vector leg scores anything
(`semantic.py`: `documents_names_from_categories` → `search_in_documents`), so
a request that did not ask for the documentation never sees it, and its
`max_results` is spent within what survived the cut. One embedder, one
chunking and one `min_similarity` already served all three collections, so the
layout gives up nothing the reader used, and it leaves behind two collections
per repository to create, prune and monitor.

`"collection_layout": "split"` keeps the older three-collections spelling —
`<prefix>_<scope>` for mined knowledge, `<prefix>_<scope>_sessions` for the
archive, `<prefix>_<scope>_docs` for the documentation — for a deployment that
was indexed with it: it changes only the names, and a search restricted to one
collection and a search restricted to the matching categories of one collection
return the same documents. The layout is a property of the data at rest, so a
deployment switching it switches both the reader and the writer at once.

Default `<prefix>` is `agentic_kb`. The engine's character set — letters,
digits, `_`, `.` — is enforced at configuration time, **on both the prefix and
the scope**, because the scope is a checkout's directory name and the engine
refuses a hyphen (a 500) in a collection name: `llm-router` becomes
`<prefix>_llm_router`. A document is named `<kind>:<YYYYMMDD>:<fingerprint>` —
the day bucket is what retention ages on. Every entry is one document with its
metadata in `metadata_json`, filtered by `eq`/`in`.

### Read path: retrieval per work mode

`QueryBuilder` builds a query from what the mode is actually doing:

| Mode              | Query                                                                        |
|-------------------|------------------------------------------------------------------------------|
| `debug`           | signature of the last `test_failure` + the latest user text                   |
| `test`            | the test command + touched paths                                              |
| `implement`       | latest user text + touched paths                                              |
| `plan`            | latest user text                                                              |
| `git_review`, `review` | paths from patches                                                       |
| `*` (fallback)    | the general composition: user text + paths + failure, for a mode routing did not resolve |

Each mode has a policy — the sources it reads, their weights, `max_items`, and a character budget:

```jsonc
"debug": {
  "max_chars": 6000,
  "sources": [
    {"category": "recipe",          "weight": 1.0, "max_items": 3},
    {"category": "deadend",         "weight": 0.9, "max_items": 3},
    {"category": "playbook",        "weight": 0.5, "max_items": 2},
    {"category": "session_archive", "weight": 0.6, "max_items": 3},
    {"category": "doc", "weight": 0.4, "max_items": 2, "doc_types": ["guide", "note"]}
  ],
  "escalation_model_name": "qwen/Qwen3.8-27B"
}
```

A mode with no policy of its own — routing resolved none, or a name this policy
does not know — falls back to the one named `*`, so the request is asked of the
base rather than served empty.  An explicit policy always wins; a configuration
without a `*` entry behaves as before (such a request is mined, but not read).
The shipped policy reads every kind the miner can write — including
`playbook`, where the mode is about doing rather than un-breaking — and reads
documentation in the modes that previously read none of it: `debug` asks for the
guide and the notes about the module the failure sits in, `test` for the guide
and the contributing rules the change has to keep, and `implement` for the
dead ends it would otherwise walk back into.

A source may also restrict the **phases** it is read in — the work the episode was
doing (`test`, `implement`, …), which is *not* the document kind: a `recipe` mined
while `implement`ing is still a recipe — or its **modes**, the routing mode the
router resolved for the request that produced it.  An empty list — the default —
reads the source in every phase or mode.  The restriction becomes engine-side
`metadata_filters` on `phase` (or `mode`), one filter per name, which the engine
unions; it intersects with the source's categories.  Phases and modes share the
single metadata slot the engine allows, so a policy may restrict one dimension
but not both in one request (configuration error), an archived source never
carries either — its `thread_id` filter owns the slot — and one source without a
restriction leaves the whole request unrestricted (sources of one collection are
retrieved by one search).

The `doc` source carries a third dimension of the same kind: **`doc_types`**,
the documentation kinds it reads — `readme`, `guide`, `changelog`,
`contributing`, `security`, `license`, `agent`, `note`.  One `eq` filter per
kind, the engine unions them.  It is the `doc` source's own restriction, in its
own collection and its own request, so it never collides with the phase and
mode dimensions above; a `doc` source that also lists phases or modes is a
configuration error, as is a `doc_types` list on any other source (a mined
episode carries no `doc_type`, and the filter would read as empty).  The
shipped policy is deliberate per work mode: `implement` reads `readme`, `guide`
and `contributing`, `plan` adds `changelog` and `note`, and `review` reads
`guide`, `contributing` and `security`.  `agent` (an `AGENTS.md`) is in no
list: the agent already receives that file in its own context, and retrieving
it again would only spend the mode's budget on words it has been given.

```jsonc
{"category": "recipe", "weight": 1.0, "max_items": 3, "phases": ["test", "debug"]}
{"category": "deadend", "weight": 0.9, "modes": ["debug"]}
{"category": "doc", "weight": 0.8, "max_items": 3, "doc_types": ["guide", "contributing", "security"]}
```

A source — or the mode it belongs to — may also set **`keywords_match`**:
how the engine's full-text leg combines the keywords the query carries,
`"and"` (the engine's default: every keyword must match) or `"any"` (one is
enough).  The keywords of a turn are a disjunction of candidate signals — an
exception class, a file stem, an identifier — so the conjunction asks the
engine for a chunk that holds all fifteen at once, and the lexical half of a
hybrid search returns nothing: the request pays for a leg it never used.  The
shipped policy therefore asks `any` in every mode, and a bucket that mixes
sources keeps the strictest match, because one request cannot carry two.

`ContextAssembler` normalizes SSE's `score_normalized`, multiplies by the source weight, adds a bonus when a document's
error signature or paths match the current turn, and a further documentation bonus when a retrieved guide
**documents a file the turn is touching** — `docs/export.md` for an edited `src/export.py` — a link no retrieval leg
can see, deduplicates by document name, and cuts to the budget. A `doc` hit whose declared kind the mode does not read
is dropped on the client, as the second voice of the engine's own `doc_type` filter. Sections are
rendered in a fixed order inside constant markers:

```
<agentic_knowledge>
## Verified fixes in this repo
## Verified procedures in this repo
## Known dead ends (DO NOT ATTEMPT)
## Exact context from before compaction
## Conventions
</agentic_knowledge>
```

Every entry is cited with the phase it was learned in — `[recipe · in test · 2026-10-12 · src/a.py]`,
`[playbook · in test · 2026-10-12 · src/a.py]` — so the agent can tell a fix it verified in a test run from one it
learned by editing. A procedure is never the "strong recipe" that holds a looping model in place: it carries no
failure signature, and what was never broken is not evidence about what is.

A repository whose first episode has not been indexed yet has no collection at all, and the engine says so with an error code rather than an empty list; the read path answers it as an empty one (nothing known yet, no warning per request) until the worker creates the collection on that first event.

The block is injected as **the last element of `input`** (Codex: a `developer` message) — not into `instructions`, so
the prompt cache prefix of the CLI survives and the block stays removable. The client does not echo our element back,
so the same block is re-injected for the whole command generation from the cache. If `<agentic_knowledge>` is already
in the payload the injection is skipped, which keeps a second pass through the pipeline idempotent. Empty result ⇒ no
element at all.

### Generation cache

`GenerationContextCache` stores the injected set under `<key_prefix>:ctx:<scope>:<generation>` (`generation` =
the Codex `turn_id`, the same identity the Codex memory treats as one command generation; when the CLI sends none,
the adapter falls back to a hash of `thread_id` + input items, then to `root_turn_id`) with `cache_ttl_seconds`
(default 3600). A hit
returns byte-identical text and issues **zero** SSE calls. The entry is refreshed when the mode changes or the phase
evidence fingerprint moved. The escalated model is stored with the entry, so a loop escalated earlier in a generation
stays escalated even when a later request no longer repeats the loop by itself.

### Write path

`EpisodeMiner` reads the turn's phase evidence — `collect_phase_evidence` from the Codex package, no second parser —
and emits `recipe` for a `test_failure → patch → test pass` episode, `playbook` for a `patch → test pass` episode
that no failure opened, and `deadend` for a failure that repeats with an identical signature. A turn that went right
from the first try writes no recipe — there was no failure to file it under — and before the `playbook` kind it
wrote nothing at all: the correct steps of most tasks never reached the base. A playbook is therefore read back
where the question is how this repository does a thing that has not gone wrong yet, not where a failure is the
question: the body leads with what was asked for, then what was changed, then the command that proved the change.
A stretch that a verified recipe already covers (the recipe keeps every patch that followed its failure, so the
last, wider test run is usually inside its diff) is not written twice. A stretch a test run never accepted is not
written either: an intention indexed as a verified procedure is a guess the next session would trust.  Each event carries the **phase** its own evidence names — the mode most of its items are in,
the newest one breaking a tie, the turn's mode when it names none — which the worker writes into the document
header and into `metadata_json.phase`, verbatim (it is a filter key, like `thread_id`). Codex resends the whole history with every request, so episodes are recomputed each time and
deduplicated before publishing: `SET NX <fingerprint> EX <dedup_ttl_seconds>` in front of `XADD`, and `XADD … MAXLEN ~
<max_stream_len>`. If `XADD` fails the dedup key is released, so the episode is retried rather than silently lost.
A request whose repository is unknown publishes nothing: its documents would have no repository's collection to live
in — the reader asks for a scope's collection, never the bare prefix — and every scope-less checkout would archive
into that one prefix, which is the isolation the scope exists to prevent.

**The quote is capped and honest about the cut.** A diff is quoted into a document under a budget:
`write.max_patch_chars` (default 4000, `LLM_ROUTER_KNOWLEDGE_AGENTIC_MAX_PATCH_CHARS`) for a recipe or a dead end —
one failure's fix — and a wider 8000 for a playbook or a task solution, the kinds that carry a whole change rather
than a single fix (the read path already holds the real ceiling: the assembler quotes 1800–3000 of whatever is
retrieved, so a more generous write ceiling loses nothing and hides nothing). When the budget runs out it runs out
on *files*, not on hunks: an envelope is split into its per-file sections, source files are quoted before generated
bookkeeping (`dist/`, `build/`, lockfiles, snapshots — the list the miner keeps), a section that fits only partly is
cut in front of the next `*** Update File:` header rather than in the middle of a hunk, and every file the budget
could not reach is named in a marker — `[... quote ends here; not quoted: dist/bundle.js (+2 more) ...]` for a file
left out, `[... quote ends here; this file is longer than the quote budget and was cut at a file boundary ...]`
for a file that was cut. A partial document that says it is partial is the most a truncation can do; a partial
document that reads as complete sends the next session to apply half of a fix. A ceiling an operator lowered below
the kind's own wins for every kind — the number is the operator's. The cut is counted: each mining pass reports a
`truncated` diagnostic (how many published documents carry a marker), and the layer records it per scope as
`mined_docs` / `mined_truncated`, which `stats` prints as `mined` / `trunc` columns and derives `truncated_share`
from.

A green command verifies a recipe only when its full test scope can be established as equivalent to the failing
command. A subset, selection filter, unknown option, or shell composition is conservatively rejected; command
comparison is not truncated. This may omit valid fixes using unsupported runners/options rather than certify them
without evidence. Each failed attempt owns its patches and resulting failure: in `failure → patch 1 → failure →
patch 2 → pass`, the dead end contains only patch 1, while the recipe retains the cumulative patch history.

The worker (`llm-router-agentic-kb-worker`) consumes the stream with a consumer group, masks every document with
`FastMasker` and **discards the mappings** (no re-identification is possible downstream) — masking is opt-in
(`…_INDEX_MASKING_ENABLED`, off by default, because on prose the masker is not neutral) — the filter keys
(`thread_id`, `scope`, `kind`, `mode`, `phase`, …) are written verbatim so a document can be read back — creates the
collection on first use, then sends mined events through `index_documents` and documentation through `upload_files`,
preserving `category` and `options` metadata in both paths. Logs never contain document text. Retention
deletes only this plugin's own documents older than the configured TTL (`session_archive` on `archive.ttl_seconds`).
A new `recipe` for a failure retires the older `recipe` of the same `signature_hash` that is more than
`write.supersede_after_days` old (one day by default; zero turns the supersession off): the older document is
deactivated, not deleted, so the quality its feedback earned survives the retirement, and the pairing is kept
in Redis under the digest, so a worker that restarts remembers what it retired.
Events with an unknown version are acknowledged and logged; an indexing error is retried up to a bounded number of
attempts and then dropped with a log, so one poison event cannot stall the stream.
Masking is **fail closed for writes**, whenever it runs: an exception or an invalid masker result for the body,
signature, or masked metadata prevents indexing the entire document and follows that same bounded retry path. There
is no raw-text fallback or new quarantine queue; after the retry limit the event is dropped. The user's request is
not blocked. With the switch off there is no masker on the path, so none of those failures can occur.

### Compaction archive

A request classified `compaction` is **written, never read from**: the full window is indexed whole into the repository's collection with category
`session_archive` and the metadata `thread_id` and `window_id` (the engine splits it into chunks using the collection's chunking rules, exactly as it does for documentation). The next `main` request of the same
thread reads that category filtered by `thread_id`, so the exact lines a summary dropped come back as
`## Exact context from before compaction`. The filter is what keeps the archive to one thread: the mined knowledge in
the same collection carries a `thread_id` of its own, so a request that asked for both categories and one thread
would silently narrow the knowledge to that thread — which is why the builder never does.

### Documentation (`doc`)

The `doc` category is the repository's own documentation: `README`, `CONTRIBUTING`, everything under `docs/`. It is the
cheapest project-specific knowledge there is, it is already written, and the miner cannot produce it — so the layer
reads the directory the request declared and publishes it.

```bash
llm-router-agentic-kb-docs --path /repo/webapp --dry-run    # what would be published
llm-router-agentic-kb-docs --path /repo/webapp              # publish it to the stream
```

| Step        | What happens                                                                                          |
|-------------|--------------------------------------------------------------------------------------------------------|
| Scan        | `docs.patterns` below `repo_root`, skipping `docs.excluded_dirs` and never `.git`, symlinks or deep trees |
| Publish     | one `doc` event per whole file, without local splitting, to the same stream the miner uses |
| Upload      | the worker sends the snapshot as a UTF-8 `.txt` attachment through `sse_lib.SSEClient.upload_files`, masked when `…_INDEX_MASKING_ENABLED` is on; files for one collection share a request, including on retry |
| Index       | SSE splits each uploaded document using `indexing_options` identical to collection `chunking`; `file_metadata` carries `category=doc` and `options`, including `source_file`, `doc_type` and `heading` |

A file is republished when its **content** changes, not when it is looked at: the digest of the whole file feeds its
document fingerprint and the scan state (Redis, one key per scope: `<key_prefix>:docs:<scope>`) compares digests, so
`touch` and a branch checkout across ten unchanged files publish nothing. A file whose content changed gets a new
document name — the digest is part of it — and the scan then publishes a `docs_prune` control message asking the worker
to retire the name it superseded, which is also what removes the documents of a file that was deleted. **A scan that
hit `max_files` or `max_total_bytes` publishes no prune at all**: pruning against a partial listing would delete the
documentation the scan never reached, and the outcome says `truncated: true`.

Switching to uploads does not automatically rewrite already-indexed, unchanged files: the scan still compares
content digests. Their existing documents remain searchable; a content change publishes the replacement through
the new upload path and prunes the old names. `docs.max_section_chars` and `DOCS_MAX_SECTION_CHARS` no longer control
indexing — chunk sizes are configured on the worker instead.

The documentation lives apart from mined knowledge, and the state says so: a listing records the collection it was
written for, and a policy that moves the documentation to another collection finds no listing at all and republishes
the repository where it now belongs, instead of believing files are indexed in a collection nobody searches.

The scan runs on the request path and is bounded by `docs.rescan_interval_seconds` per process (a repository is looked
at once per interval, not once per request) and by the byte and file ceilings. It reads the filesystem **as the router
sees it**: where the router does not run next to the agents, `repo_root` is not a directory it can open, the scan
reports `skipped: no-such-directory`, and documentation is published with the command above from a machine that can.

`docs.auto_index: false` keeps the category and the retrieval but takes the filesystem away from the request path: only
`llm-router-agentic-kb-docs` (or the CLI's own `--dry-run`) publishes then.

The documentation request is not the knowledge request.  Mined knowledge is asked with the mode's query — the failure
signature in `debug`, the test command in `test` — because that is what a recipe is filed under; documentation is prose
about the code, filed under the module and the concept, so it is searched with the user's own words plus the touched
paths and their stems.  The failure signature never rides on a documentation search, and the citation says where the
quoted section came from: `[doc · guide · docs/export.md › Export helpers]`.

### Standing documentation context (`doc_context`)

Retrieval answers a question. A **digest** answers the question the agent has before it has one:
what this project is, which documentation it keeps, and what the pages cover. It is injected on
every request a mode reads documentation in, whether or not this turn's query matched anything, so
a long session stops re-learning the same shape of a repository command after command.

```
## Documentation in this repository
This repository documents itself; the map below is what it has written down, and any of it can be
asked for in full.
- README.md (readme): Demo Service; Install; Deploy
- docs/guide.md (guide): Guide; Export helpers; Rollback
```

| Property       | What it means                                                                                          |
|----------------|----------------------------------------------------------------------------------------------------------|
| Structural     | **paths, kinds and headings — no prose.** The write path masks a document before indexing it; a digest of README sentences built on the request path would carry them unmasked to a model. A heading is what the layer already files unmasked, and it is enough to aim a question. |
| Stable         | Kept **per repository**, not per request or generation. It changes when the documentation's outline changes; rewording a paragraph moves its fingerprint, not its text, so the prompt under the provider's cache does not move either. |
| Budgeted first | Charged against `modes.<mode>.max_chars` **before** anything is retrieved; a digest that will not fit the mode is not injected at all rather than squeezing the block. |
| Cheap          | Built from the listing the scan already made, and read from Redis (`<key_prefix>:docs:context:<scope>`, TTL `docs.context_ttl_seconds`) by every other request of the session — one `GET`, no filesystem walk per command. |

Two levels, by design: the **map** (always present, `docs.context_max_chars`) and the **deep
chunks** (what the query matches, in the repository's collection under category `doc`). The annotation reports which was
injected:

```jsonc
"doc_context": {"level": "digest", "chars": 187, "source_files": ["README.md", "docs/guide.md"]}
```

The digest is refreshed by the scan that already runs (`docs.rescan_interval_seconds`) and by
`llm-router-agentic-kb-docs`, so a repository whose router runs on another machine still gets its
map — the command writes it while it publishes. `docs.context_enabled: false` returns the layer to
retrieval alone.

### Linking knowledge to documentation

A mined fix and a written rule about the same module are two halves of one
answer, and neither search connects them: a recipe is filed under the failure it
fixed, a page under the module it explains. The map the request already carries
resolves the link — a recipe that names `src/export.py` is rendered with a
pointer to `docs/export.md`, the page that shares the file's stem:

```
## Verified fixes in this repo
- [recipe · 2026-10-16 · src/export.py] flush the queue before closing the writer. → docs/export.md
```

The pointer is resolved on the **reader** side, against the documentation map of
the scope, so it works whether or not this turn's query retrieved the page — no
extra search, no extra request. A documentation entry points at nothing (it is
the pointed-at), and a mined entry whose files no page documents gets no tail:
a citation is worth its characters only when it leads somewhere. The link
follows the same rule the stem bonus does: a named page (`docs/export.md`)
matches by file stem (`src/export.py`), a generic page (`README.md`,
`AGENTS.md`) documents the directory it sits in and matches only inside it — a
root `README.md` is not documentation of everything, and a page an entry
already cites is not pointed at a second time. The tail is charged against
`modes.<mode>.max_chars` like the rest of the line.

Two deliberate limits. The link is **not** stored in the document's metadata:
the engine does not return document metadata on a search hit, so a stored
`related_docs` would be write-only — resolved where it is read instead of where
nobody can read it. And a documentation page **never counts toward
`best_recipe_score`**: a README is not a verified fix, and documentation must
not push a mode past its escalation threshold.

### Knowledge-or-escalate

`EscalationPolicy.decide(...)` considers escalation only when enabled and **all** of these hold:

1. `routing_source != "explicit"` — the operator who named a model is never overridden;
2. the mode has an `escalation_model_name`;
3. `loop_count >= loop_threshold` (default `3`) — the same error signature failed that many times in the generation;
4. no eligible recipe trial remains for this failure.

Retrieval relevance (`best_recipe_score`) is **not** recipe reliability. To earn a trial, a recipe must actually
be injected, match the current `signature_hash`, and declare a nonempty `test_command` — identity and
verification, not similarity. On top of that, its score must meet the threshold **of the scale it was scored
on**: `escalation.threshold_for_scale(scale)` reads `strong_recipe_scores[scale]` and falls back to
`strong_recipe_score` for a scale the table does not name. A hit's scale is the engine's own
`results.score_scale` — `reranker`, `rrf`, `cosine`, or `""` when the engine did not state one — so one number
is never read on three meanings again. A row may be `null`, meaning "decide by identity, not by score", which
is what the shipped policy does for `reranker`: with `read.rerank_results` on, a hit's score is a squashed
cross-encoder logit and a cosine-tuned threshold cannot be compared with it — measured against the reference
engine, a recipe carrying the very signature asked about scored `0.731` with the reranker on and `1.0` with it
off. Where identity decides, the decision names it (`strong_recipe_identity`). A bound the band in play cannot
express warns at start, naming the label it came from. This is a minimum verification-provenance check, not a
count of independent confirmations; legacy documents lacking these fields remain readable but cannot hold back
escalation.

The generation cache records the failure count at the first qualifying injection, even before the loop threshold.
After the threshold is reached, a higher count means `recipe_did_not_resolve_loop` and permits escalation regardless
of newly retrieved recipes. Replaying the same evidence does not consume the trial. This detects failure after
**exposure**, not proof that the agent applied the advice. Without exposure history (including a cache outage),
a recipe can keep the model only at `loop_threshold`; beyond it, `recipe_trial_limit` prevents indefinite suppression.

Outcomes are `none`, `keep` (a qualifying recipe still has its trial) and `escalate`, with reasons `disabled`,
`explicit_mode`, `no_loop`, `no_escalation_model`, `strong_recipe`, `strong_recipe_identity`, `loop_without_recipe`,
`recipe_did_not_resolve_loop`, `recipe_trial_limit`. On `escalate` the adapter
sets the model and `routing.model_before_knowledge` records the previous one. The policy is **off in the shipped
config** (`escalation.enabled=false`) — enable it only after the replay shows the loop detection is right, because a
flaky test looks exactly like a loop. The "already tried" list comes from the current turn's dead ends plus retrieved
`deadend` hits and lands in `## Known dead ends (DO NOT ATTEMPT)`.

### Annotation

`payload["routing"]["knowledge"]` — safe for logs: no document text, no tokens, no hosts, no full session ids.

```jsonc
{
  "plugin": "agentic_knowledge",
  "adapter": "codex",
  "scope": "webapp",
  "injected": 3,
  "chars": 1180,
  "sources": {"recipe": 2, "deadend": 1},
  "cache": "hit",                  // hit | miss | disabled
  "loop_count": 3,
  "metrics": {"searches_per_request": 3, "read_budget_skips": 0,
              "cache_miss_reason": "cold",   // "" | mode | evidence | cold
              "mined_kinds": ["recipe"],
              "docs_publish_dropped_as_duplicate": 0}
  "escalation": {"action": "escalate", "reason": "loop_without_recipe",
                  "from": "auto_codex", "to": "qwen/Qwen3.8-27B"},
  "write": {"published": 1, "deduplicated": 0, "errors": 0, "status": "ok"},  // ok | partial | unavailable | disabled
  "docs": {"status": "ok", "files": 12, "published": 1, "pruned": 1},
  "doc_context": {"level": "digest", "chars": 187,
                   "source_files": ["README.md", "docs/guide.md"]}
                    // the standing documentation map injected for the session;
                    // absent when docs.context_enabled is off or nothing is scanned
                    // absent when documentation is off or no repository is known;
                    // status ok | skipped | disabled | unavailable, `reason` when it
                    // did not run, `truncated: true` when a ceiling cut the scan
}
```

### Scoreboard and KPIs

The annotation describes one request. `KnowledgeMetrics` counts the same facts per repository and per day, on one
Redis hash (`{key_prefix}:kpi:{scope}:{YYYYMMDD}`), so a period of history is a handful of reads rather than a log
scrape. It is written once per request, after the payload is final, in a single pipelined `HINCRBY`, and it is
fire-and-forget: a Redis that cannot be written costs a metric and never a request.

| Counter | Counted when |
| ------- | ------------ |
| `turns` | the request reached the read path |
| `injected_turns` | a non-empty block was injected |
| `injected_docs` | per document injected |
| `failure_turns` | the turn met a failure at all |
| `loops` | the same failure repeated `loop_threshold` times — the layer's own definition of a loop, kept apart from a single stumble |
| `escalations` | the loop reached a model switch |
| `green_after_injection` | the turn mined a verified fix after being shown knowledge on the previous request |
| `feedback_up` / `feedback_down` | the same verdict, per settled injection |
| `read_failures` | a search came back unreachable |
| `memo_hits` | a search was answered from this process's memo of an identical question instead of from the engine — the saving, counted against the `searches_per_request` that asks whether the engine was |
| `mined_docs` | a document published by the miner in the turn — the denominator of the truncation rate |
| `mined_truncated` | of the published documents, the ones whose quote carries a `[... quote ends here; ...]` marker — the diff did not fit the budget and says so |

`derived()` turns those into the rates the layer is read by. Each is `null` when its denominator is zero — a day
that injected nothing measured nothing, and printing `0.0` would let a quiet day read as a bad one.

- **`adoption_rate`** = `green_after_injection / injected_turns` — of the turns shown knowledge, how many went on to
  mine a verified fix.
- **`knowledge_help_rate`** = `feedback_up / (feedback_up + feedback_down)` — the same judgment per document rather
  than per turn.
- **`failure_turn_share`**, **`loop_turn_share`** — how often a turn met a failure, and how often it met one enough
  times to be stuck. The layer's own target is the second; the first is the weather.
- **`escalation_rate`** = `escalations / turns` — how far the escalation policy actually reaches.
- **`truncated_share`** = `mined_truncated / mined_docs` — of the documents the miner published, how many
  could not hold their whole diff. A share that climbs with the repository's change size says the budget is
  the ceiling, not the quote's; a share that stays at zero says nothing was ever cut.

A deployment without Redis still counts, in process only: the numbers describe a run, not a history.

The same verdicts are also **handed to the engine**, where they outlive the process that formed them:
a turn that verified a fix credits the documents it was shown, a turn that repeated the failure they
were about blames them, the tracker keeps the running totals in a shared Redis hash, and once
`write.feedback_push_interval_seconds` has passed the read path posts them to the engine's
`update_knowledge_quality` endpoint as **absolute totals** (its counters are monotonic, so a re-send is
a no-op and a duplicate is not a second opinion). A document is paired with the collection it was
retrieved from while the block is still in hand, because the turn that settles a verdict does not carry
it. A name the engine did not accept stays queued for the next attempt. The push runs in a daemon
thread the request path never waits on — a verdict is of use to nobody but the engine, and one
HTTP call per document in the path of a live agent is exactly the latency the read path exists to
avoid — so a request decides only whether to push, and one flush runs at a time. What the engine
does with `success_rate` is the engine's business — the plugin's own ranking keeps using the
counters it can see.

---

## Configuration

**Sizing the two timeouts.**  `…_SSE_API_TIMEOUT` is what one call to the engine may take;
`…_READ_TIMEOUT_SECONDS` is what one request may spend on the engine in total, and a search
starts only while a whole call still fits before that budget ends.  Size the budget as a
multiple of the call: a mode that reads three collections and is given `20` and `20` asks one
question and skips two, while `20` and `60` asks all three.  Both are clamped to `0.1…60` s —
a ceiling meant for a typo, not a policy — and a clamp that bites says so at WARNING with the
setting it clamped and the number it settled on, because a silent ceiling reads as "the timeout
setting does not work".


Policy is JSON (reviewable, versionable, no secrets); every connection is ENV only. Precedence: **ENV → JSON →
built-in defaults**. A value present but malformed is an error, except connection settings, where a missing host just
means the feature is unavailable.  `read.timeout_seconds` is the budget a whole request may spend on the engine, and a
search starts only while a whole call — `SSE_API_TIMEOUT` — still fits before it ends.  It is therefore a *sum* of
calls, not a per-call number: the shipped policy asks up to three questions of the repository's collection per mode
and budgets three calls of the
two-second default.  A budget that equals one call is raised at validation by a small margin, because the deadline is
read from the clock a moment before a call is made and a budget with no room over it would start no search of any
request.  When the budget cannot hold every call of a mode, the later ones are not started and the plugin says so once
per repository, naming both numbers.

```jsonc
{
  "adapters": ["codex", "claude_code"],
  "collection_prefix": "agentic_kb",
  "scope": {"strategy": "repo_basename", "overrides": {}, "default": ""},
  "read": {"enabled": true, "timeout_seconds": 1.5, "min_similarity": 0.35,
            "hybrid_search": true, "rerank_results": false,
            "fts_only_min_identifier_share": 0.5,
            "cache_ttl_seconds": 3600, "max_lookups_per_generation": 20},
  "modes": { "debug": {…}, "test": {…}, "implement": {…},
              "plan": {…}, "git_review": {…}, "review": {…} },
  "claude_code": {"mode_map": {}},
  "write": {"enabled": true, "stream_key": "agentic_kb:events",
             "max_stream_len": 100000, "dedup_ttl_seconds": 604800,
             "max_patch_chars": 4000,
             "feedback_push_interval_seconds": 60, "supersede_after_days": 1,
             "archive": {"enabled": true, "max_chunk_chars": 2000,
                          "ttl_seconds": 1209600}},
  "escalation": {"enabled": false, "loop_threshold": 3, "strong_recipe_score": 0.6,
                  "strong_recipe_scores": {"reranker": null}},
  "learning": {"enabled": false, "mult_min": 0.3, "mult_max": 1.5,
                "prior_alpha": 2.0, "prior_beta": 2.0,
                "half_life_seconds": 2592000, "min_observations": 3,
                "l2": 32.0, "weight_clip": 3.0, "newton_steps": 4,
                "loss": "pointwise", "meta_prior_enabled": false,
                "meta_prior_min_scopes": 3,
                "min_samples": 200, "min_evidence": 100.0, "min_holdout_auc": 0.6,
                "explore_coeff": 0.25, "explore_rate": 0.1,
                "model_ttl_seconds": 60, "stream_key": "agentic_kb:training"},
  "docs": {"enabled": true, "auto_index": true,
            "patterns": ["*.md", "*.markdown", "*.mdx"],
            "excluded_dirs": ["node_modules", "dist", "build", "vendor"],
            "max_files": 200, "max_file_bytes": 200000,
            "max_total_bytes": 2000000,
            "rescan_interval_seconds": 21600, "state_ttl_seconds": 7776000,
            "context_enabled": true, "context_max_chars": 700,
            "context_ttl_seconds": 86400}
}
```

The retrieval legs of one search are `read.hybrid_search` and `read.rerank_results`,
switched by `…_HYBRID_SEARCH` and `…_RERANK_RESULTS`.  A third leg is skipped by default: when a
query's tokens are mostly identifiers — `read.fts_only_min_identifier_share`, the share of
tokens that look like code (an exception class, a module path, an underscored name; prose
words never count), default `0.5` — the request is asked of the engine's full-text leg
alone, with no embedding and no vector store, because an exact term is what a text index is
for.  Set the share to `0` to keep every search on both legs.  They also decide the scale
every score comes back on — the engine's `results.score_scale`: a squashed cross-encoder
logit with the reranker on, a Reciprocal Rank Fusion rank in a plain hybrid search, the
full-text rank in a lexical-only search, and a cosine similarity when the legs are off — so a
threshold is a threshold *on one of those scales*, which is what
`escalation.strong_recipe_scores` states per scale (`strong_recipe_score` remains the fallback for
a scale the table leaves unnamed): a reranker logit under `rerank_results: true`, a cosine
similarity with the legs off, and — in the default hybrid search — a fused rank the assembler
remaps onto `0…1` **within the result set that produced it**, the set's best hit being `1.0`.  The weight and the signature/path bonuses are then added
on that same scale, which is what keeps a bonus a *shift* and not an order of magnitude over the
retrieval.  `min_similarity` stays where the engine applies it, on the vector leg before the
fusing; the assembler does not re-apply it to the score it sees.  A threshold the scale cannot
reach warns at start instead of failing silently.

### How one request reads the engine

A mode asks **one question per collection** it reads — mined knowledge, the session archive, the
repository's documentation.  The questions are independent, so they are asked **at once** through
a short pool of workers, against one shared budget: a slow engine costs the per-call timeout once,
not once per source.  Two numbers bound what that costs, and they are not the same number:

| Knob | Means |
|------|-------|
| `…_SSE_API_TIMEOUT` | what **one call** to the engine may take |
| `…_READ_TIMEOUT_SECONDS` | what **one request** may spend on the engine in total |

A search is started only while a whole call still fits before the budget runs out, so
`…_READ_TIMEOUT_SECONDS` is the ceiling a request really waits.  It is never allowed below the
per-call timeout — a budget in which no call fits would read nothing and report an empty
knowledge base.  Because the questions run together, a budget of one call plus its margin holds
the whole read of a mode, which is why the shipped policy budgets 3 s over the 2 s per-call
default.  When a budget is spent mid-request the searches that do not fit are not started and one
warning names the scope and how many were lost; raise the budget or shorten the mode's sources.
Measured against a real engine, a hybrid search takes a median of ~1.7 s (2.9 s at the 95th
percentile), which is why a 1.5 s per-call ceiling lost every search it made — and the same
measurement says the sources' queueing, not their calls, is what a ceiling must cover: the
reference engine serves one search at a time, so the three questions of a mode asked together
took 7.3 s wall while asked in a row they took 5.2 s, and a 2.0 s per-call ceiling cut all
three of the parallel calls, injecting nothing where a serial read of the same request would
have answered with its first source. On an engine that serves one request at a time the
per-call ceiling must therefore be sized to the queue, `sources × the engine's median single
call`, not to the call, or the engine scaled; `metrics.read_budget_skips` in the annotation
says which side of that line a deployment sits on.

The plugin also asks the engine **not to guess the language of the query**
(`…_SSE_IGNORE_LANGUAGE_DETECT`, on by default).  The engine otherwise detects the language of the
question and applies it twice: as a metadata filter on the vector leg (`text_language == <lang>`)
and as the name of the PostgreSQL full-text configuration (`pl` → `polish`).  Neither fits a
knowledge base, which is indexed in the language of the code and asked in the language of the
operator — the first filters the answers away, and a cluster without that configuration answers the
full-text leg with an HTTP 500 rather than with nothing.  With the guess off the engine drops the
filter and uses `simple`, which exists everywhere.

A mode accepts `max_chars`, `sources`, `escalation_model_name` and `cheap_model_name`. The last one is parsed and
kept, but no policy in the code reads it yet — it is the model a strong recipe would recommend — so setting it
changes nothing: routing stays as the router left it.

### Environment variables

All use the prefix `LLM_ROUTER_KNOWLEDGE_AGENTIC_`. Booleans accept `1/0`, `true/false`, `yes/no`, `on/off`.

| Variable                             | Default          | Purpose                                                |
|--------------------------------------|------------------|---------------------------------------------------------|
| `…_ENABLED`                           | `true`           | master switch for the whole plugin                       |
| `…_CONFIG`                            | bundled JSON     | raw JSON string **or** path to a policy file             |
| `…_READ_ENABLED`                      | `true`           | injection on/off (writes may stay on)                    |
| `…_WRITE_ENABLED`                     | `true`           | publishing on/off (reads may stay on)                    |
| `…_ARCHIVE_ENABLED`                   | `true`           | compaction archiving on/off                              |
| `…_ESCALATION_ENABLED`                | **`false`**      | model escalation on/off                                  |
| `…_LEARNING_ENABLED`                  | **`false`**      | the learned path on/off: reputation, the fitted model and the source bandit. The training log is written either way — see [Learning (opt-in)](#learning-opt-in) |
| `…_COLLECTION_PREFIX`                 | `agentic_kb`     | prefix of every SSE collection (letters/digits/`_`/`.` only) |
| `…_KEY_PREFIX`                        | `agentic-kb`     | Redis key namespace                                      |
| `…_SSE_API_HOST`                      | **empty**        | **empty ⇒ no reads**                                     |
| `…_SSE_API_PREFIX`                    | **empty**        | empty ⇒ `sse_lib.endpoints.DEFAULT_API_PREFIX` (`api`); set it only when the engine is mounted elsewhere |
| `…_SSE_API_TOKEN`                     | empty            | SSE token (never logged); when set, it wins over a login |
| `…_SSE_API_USERNAME` / `…_SSE_API_PASSWORD` | empty      | engine login for an engine that authenticates by login rather than by a token; the client logs in on its first call; neither is ever logged |
| `…_SSE_API_TIMEOUT`                   | `2.0`            | ceiling of one call to the engine, clamped to `0.1…60` s (a clamp that bites is logged, never applied in silence) |
| `…_SSE_VERIFY`                        | `true`           | TLS certificate verification                             |
| `…_READ_TIMEOUT_SECONDS`              | `4.0`            | read budget: what one request may spend on the engine **in total**, clamped to `0.1…60` s; never smaller than `…_SSE_API_TIMEOUT`, so one call always fits.  A cold engine that embeds and reranks needs both numbers well above the defaults — see below |
| `…_SSE_IGNORE_LANGUAGE_DETECT`        | `true`           | ask the engine not to guess the language of the query (it would filter the vector leg to it and name the full-text configuration after it) |
| `…_MIN_SIMILARITY`                    | `0.35`           | floor for a hit                                          |
| `…_HYBRID_SEARCH`                     | `true`           | fuse the vector leg with the full-text leg               |
| `…_RERANK_RESULTS`                    | **`false`**      | re-score the hits with the collection's cross-encoder    |
| `…_CACHE_TTL_SECONDS`                 | `3600`           | lifetime of one generation's context                     |
| `…_MAX_LOOKUPS_PER_GENERATION`        | `20`             | per-process ceiling on searches, applied with or without Redis |
| `…_MAX_STREAM_LEN`                    | `100000`         | `XADD MAXLEN ~`                                          |
| `…_DEDUP_TTL_SECONDS`                 | `604800`         | episode dedup window                                     |
| `…_MAX_PATCH_CHARS`                   | `4000`           | patch text admitted into an event                        |
| `…_ARCHIVE_MAX_CHUNK_CHARS`           | `2000`           | archive chunk size                                       |
| `…_ARCHIVE_TTL_SECONDS`               | `1209600`        | archive retention                                        |
| `…_DOCS_ENABLED`                      | `true`           | repository documentation is part of the knowledge base    |
| `…_DOCS_AUTO_INDEX`                   | `true`           | a request may trigger a scan; `false` ⇒ only the CLI publishes |
| `…_DOCS_MAX_FILES`                    | `200`            | files read per scan; a scan that hits it prunes nothing   |
| `…_DOCS_MAX_FILE_BYTES`               | `200000`         | largest documentation file read                           |
| `…_DOCS_MAX_TOTAL_BYTES`              | `2000000`        | bytes read per scan                                       |
| `…_DOCS_RESCAN_INTERVAL_SECONDS`      | `21600`          | per-process interval between scans of one repository      |
| `…_DOCS_STATE_TTL_SECONDS`            | `7776000`        | lifetime of a scope's scan state (90 days)                |
| `…_DOCS_CONTEXT_ENABLED`               | `true`           | the session carries the standing documentation map         |
| `…_DOCS_CONTEXT_MAX_CHARS`             | `700`            | ceiling of the map injected into a request                 |
| `…_DOCS_CONTEXT_TTL_SECONDS`           | `86400`          | how long a scope's map survives without a refresh          |
| `…_LOOP_THRESHOLD`                    | `3`              | repetitions of one signature that make a loop            |
| `…_STRONG_RECIPE_SCORE`               | `0.6`            | a recipe this good keeps the routed model                |
| `…_STRONG_RECIPE_SCORES`              | `{"reranker": null}` | per-scale bound; `null` ⇒ decide by identity, JSON over the shipped table |
| `…_FEEDBACK_PUSH_INTERVAL_SECONDS`    | `60`             | between pushes of settled verdicts to the engine |
| `…_SUPERSEDE_AFTER_DAYS`              | `1`              | a recipe retires the older one of the same failure after this many days; `0` ⇒ off |
| `…_REDIS_HOST`                        | **empty**        | **empty ⇒ no writes, no cache**                          |
| `…_REDIS_PORT` / `…_REDIS_DB` / `…_REDIS_PROTOCOL` | `6379` / `0` / `3` | Redis connection                           |
| `…_REDIS_USERNAME` / `…_REDIS_PASSWORD`  | empty         | optional ACL / AUTH                                      |
| `…_REDIS_SSL`, `…_REDIS_SSL_*`          | off            | TLS and its material (same contract as Codex memory)     |
| `…_REDIS_SOCKET_CONNECT_TIMEOUT` / `…_REDIS_SOCKET_TIMEOUT` | `1.0` | short positive timeouts             |

Redis settings come from these fixed variables only — never from JSON, a Redis URL, `REDIS_*`, `LLM_ROUTER_REDIS_*` or
`AUTH_REDIS_*`. They are read through `connection_from_env(prefix)` reused from `codex/state.py`.

### Worker environment

| Variable                                   | Default        | Purpose                                       |
|--------------------------------------------|----------------|------------------------------------------------|
| `…_WORKER_GROUP`                            | `agentic-kb`   | consumer group name                             |
| `…_WORKER_CONSUMER`                         | `worker-<ts>-<pid>` | this consumer's name in the group          |
| `…_WORKER_BATCH`                            | `32`           | events claimed per read                         |
| `…_WORKER_BLOCK_MS`                         | `5000`         | how long a read waits for work; the worker's own socket timeout is raised above this automatically, so an idle block does not surface as a `TimeoutError` |
| `…_MAX_PENDING`                             | `1000`         | pending length above which the worker warns     |
| `…_SSE_EMBEDDER`                            | empty          | **required** to create a collection             |
| `…_SSE_RERANKER`                            | empty          | **required** to create a collection             |
| `…_SSE_INDEX_TYPE`                          | `HNSW`         | `HNSW` or `IVF_FLAT`                            |
| `…_SSE_CHUNK_TOKENS`                         | `400`          | chunk size sent on collection creation and every indexing request; `0` leaves the engine default (500 tokens, embedded text cut at 508) |
| `…_SSE_CHUNK_OVERLAP`                        | `60`           | chunk overlap in tokens, must be `< SSE_CHUNK_TOKENS` |
| `…_RETENTION_INTERVAL_SECONDS`              | `21600`        | seconds between retention passes; `0` disables  |

The same `max_tokens_in_chunk` and `number_of_overlap_tokens` are sent when a collection is **created** and on every
indexing request. Changing `…_SSE_CHUNK_TOKENS`/`…_SSE_CHUNK_OVERLAP` does not rewrite an existing collection or its
documents: recreate and re-index the affected collection to keep it consistent. The
default 400/60 sits under the 508 tokens the embedder cuts at, which a chunk of the engine's 500 default does not.

CLI (worker): `--config <path>`, `--once` (drain one batch and exit — cron friendly), `--no-retain`, `--clean-redis-memory-cache`, `--log-level`.

`--clean-redis-memory-cache` drops the layer's cached state in Redis before the worker starts: assembled generations, the scan state of the documentation (and its standing digest), and the deduplication claims that say which events were already published. Use it after you delete a collection — the scan state still says the documentation is indexed and the claims still say its events were seen, so nothing is written again until every TTL expires on its own, and the clean turns the next scan into a real re-index. The event stream, its consumer group and the per-entry attempt counters are deliberately left alone: they are a queue and its bookkeeping, and emptying them would lose episodes that were published and not yet indexed. A clean that fails stops the run with a log rather than indexing on a cache that was not cleared.

The worker logs its configuration block (engine, stream, group, consumer, chunking, retention) on start and then:
a per-batch summary with read/indexed/dropped counts and elapsed time, per-event details at `DEBUG`
(kind, scope, thread, fingerprint), collection creation, retention deletions, docs pruning, and an
idle heartbeat every five minutes. The level comes from `--log-level`, else from
`LLM_ROUTER_IN_DEBUG` (on → `DEBUG`), else from `LLM_ROUTER_LOG_LEVEL`, else `INFO` — the last two
being what the router's run script already exports, so a debug deployment gets a debug worker
without repeating the switch. Failures are logged with the engine's own message, not just the
exception class, and credentials are reported by their kind (`auth=token`), never by their value.

### Documentation command

```bash
llm-router-agentic-kb-docs --path /repo/webapp --dry-run   # list, publish nothing
llm-router-agentic-kb-docs --path /repo/webapp --json      # publish, machine-readable outcome
llm-router-agentic-kb-docs --path /repo/webapp --no-prune  # publish, keep superseded documents
llm-router-agentic-kb-docs --path /repo/webapp --force    # replace queued docs and republish all files
```

Same policy, same scan, same stream: the command reads files and publishes events, so the worker indexes what it
indexes for a mined episode and there is no second write path. It therefore needs the stream
(`…_REDIS_HOST`) and never the engine. `--scope` overrides the scope key the proxy would derive from the directory, so
a repository indexed by hand lands in the collection its agents read from.

`--force` is for rebuilding after deleting the SSE database or collection, even when file contents have not changed.
It deletes existing `doc` and `docs_prune` entries for the selected scope from the configured Redis stream,
clears their deduplication claims (including claims for current files whose old entries were already trimmed),
and republishes every scanned file. It refreshes the scan state after successful publication. Other scopes,
recipes and session archives are untouched; it does **not** delete the SSE collection itself. `--no-prune`
still prevents retiring superseded documents in SSE, but does not disable replacement of queued events.

Stop the indexing workers and pause other publishers for this scope before using `--force`, then restart them
afterwards. Stream deletion cannot cancel a batch a worker has already fetched. Replacement is not atomic:
if Redis fails midway, the command exits unsuccessfully; rerun with `--force` to replace the partial attempt.
Forced scans bypass `docs.max_files`, `docs.max_file_bytes` and `docs.max_total_bytes`, so a large changelog
does not block rebuilding. File patterns, excluded directories and symlink restrictions still apply; normal scans
keep their configured limits. Forced scans read all selected files into memory, so preview large repositories first.
Unreadable files/directories or a truncated scan refuse replacement before touching the stream.
`--force --dry-run` previews the same unlimited scan and never accesses Redis.

The CLI reads Redis settings from **exported environment variables**, not from the scan directory or an automatically
loaded `.env` file. `--path .` only chooses what to scan; previous indexing does not persist connection settings.
An error saying `LLM_ROUTER_KNOWLEDGE_AGENTIC_REDIS_HOST is unset` occurs before inspecting any indexed state,
and `--force` cannot fix it. Export the same `LLM_ROUTER_KNOWLEDGE_AGENTIC_REDIS_HOST` (and port, DB and credentials,
if applicable) used by the worker in this shell before rerunning. `--config` selects the knowledge policy,
not Redis connection settings.

### Statistics command

```bash
llm-router-agentic-kb-stats --scope webapp                       # today, one repository
llm-router-agentic-kb-stats --scope webapp --days 7              # a week, oldest day first
llm-router-agentic-kb-stats --path /repo/webapp --json           # scope derived as the proxy derives it
llm-router-agentic-kb-stats --scope webapp --scope other         # several repositories in one pass
llm-router-agentic-kb-stats --scope webapp --learning            # + the learned state of the scope
```

Reads the scoreboard the proxy wrote and prints the counters and the rates
([Scoreboard and KPIs](#scoreboard-and-kpis)). It reads and nothing else: no search, no writes, no policy change, so
it can run against the same Redis from a machine that cannot reach the engine.

`--config` selects the knowledge policy — and with it the `key_prefix` the counters live under — so a reader that
pointed at a different policy would report an empty scoreboard as an unused knowledge base. Like the documentation
command, it reads its Redis connection from **exported environment variables**, not from a `.env` in the scanned
directory; with no Redis configured it refuses rather than printing zeros.

### The learned state of a scope

```bash
llm-router-agentic-kb-stats --scope webapp --learning
```

On top of the scoreboard rows, `--learning` prints the model in force (with its holdout AUC, its
label count and whether it is neutral), what a rollback could reach, the corpus the next fit would
stand on, the bandit's value per source, and the monitors of the training log.  The corpus block
carries a **per-feature mean and standard deviation** over the labelled rows — the drift baseline
of the fit: a model that used to clear its holdout and now refuses it is usually a model whose
input distribution moved, and the shape has to have been written down before that is a claim
anybody can check.  A feature whose standard deviation is `0` is a feature the fit prunes before
it starts, and the hand-printed view names how many of the twenty-two that is.  A scope with nothing
labelled reports no distribution at all, because a distribution over unlabelled exposures
describes the traffic, not the corpus a fit reads.

The log's monitors read the window the stream still holds (it is bounded by design, and the window
is exactly what the next fit would see): the share of documents the layer has shown more than
fifty times, the heaviest of them, and the window's **explored share** — the records whose ranking
drew the model's Laplace spread rather than taking its mean.  A greedy vote is one the policy
already serving would have cast anyway; a log of nothing else tells a fit what the current model
believes, not what is true, and the share says how much of the evidence is a comparison.

### Learner command

```bash
llm-router-agentic-kb-learner                     # drain the training stream, fit every scope, publish
llm-router-agentic-kb-learner --report            # the same, plus one JSON result per scope
llm-router-agentic-kb-learner --scope webapp      # one scope only (warns when the batch held none)
llm-router-agentic-kb-learner --count 2000        # read more of the stream in one pass
llm-router-agentic-kb-learner --holdout 0.3 --seed 7   # a wider holdout, a reproducible split
llm-router-agentic-kb-learner --max-records 50000      # cap one pass's work
llm-router-agentic-kb-learner --window 20000           # keep the last 20k labels per scope
llm-router-agentic-kb-learner --reset-cursor           # ignore the saved cursor, start at the head
llm-router-agentic-kb-learner --show                   # print each touched scope's weight vector
llm-router-agentic-kb-learner --arms                   # the bandit's value per (mode, source kind)
llm-router-agentic-kb-learner --history --scope webapp # the live model and what a rollback could reach
llm-router-agentic-kb-learner --rollback webapp:1763347200:1412:0.710 --scope webapp
llm-router-agentic-kb-learner --lock-ttl 7200      # a pass that crashes is overridable in two hours
llm-router-agentic-kb-learner --force              # take the lock from whatever holds it
llm-router-agentic-kb-learner --bootstrap-git /path/to/repo --scope webapp   # seed from its fix commits
llm-router-agentic-kb-learner --bootstrap-git /path/to/repo --scope webapp --bootstrap-since '6 months ago'
```

The offline half of [Learning (opt-in)](#learning-opt-in): it reads the training stream, fits
one ranking model per repository from the labels that stream carries, and publishes a versioned
snapshot the read path applies.  It writes nothing to the engine and touches no policy: what it
publishes is a Redis key the proxy reads with one `GET`, and a fit it is not confident about
publishes a neutral snapshot instead.  A pass reports, per scope, how much it scanned, how many
labels it had, what the fit separated on the holdout, and whether the snapshot was accepted or
refused — with the reason, so "the learner did not run" and "the learner declined to publish"
are two different sentences an operator can tell apart.  It needs Redis and nothing else: no
engine, no embedder, no reranker, and it can run on a machine that cannot reach either.  It is
not a daemon: a pass is a pass, which is what makes `cron` the natural supervisor, and a scope
is only worth refitting when enough labels have changed to move the fit.

A pass takes a lock before it drains anything: `{prefix}:learner:lock`, a `SET NX EX`
of `learning.lock_ttl_seconds` (default four hours). A pass that finds the lock held
says so in one log line and exits without fitting, because two overlapping passes would
read the same cursor, publish over each other, and leave two histories with no record
of which fit won. Release is a compare-and-delete on the token the pass was given, so a
pass that ran past its own TTL cannot delete the lock a later pass has since taken.
`--force` writes past a held lock — an operator who names it has decided the pass that
holds it will not finish — and `--lock-ttl` moves the window a crash is overridable in.

`--bootstrap-git REPO_ROOT` answers the cold start the meta-prior cannot: a first project has no other
projects to learn from, and its own history is the judgement it has already made.  It reads the commit subjects
that say a change repaired something — `fix`, `bugfix`, `hotfix`, `repair`, `correct`, `revert` — and publishes
one recipe per file each touched, the commit's patch quoted and the subject as the signature, through the same
publisher the proxy uses, so re-running a bootstrap is a no-op.  `--bootstrap-limit` (50) caps the commits read
and `--bootstrap-since` a git date — a repository whose history predates its current architecture should not
teach the layer about the architecture it no longer has.  A commit that only bumped a lockfile is a dependency,
not a fix, and is skipped; a directory without a git repository is nothing, not an error.  The scope is required:
history is knowledge about *a* repository, and there is no defensible default for which one.

`--history` prints the snapshot in force and the ones the last publishes retired, newest first, with
each row's `model_id`, holdout AUC and sample count.  `--rollback` copies one of them back to the
live key and retires what it displaces, so a rollback is itself reversible; an id that is not in that
history is refused, because a rollback to a model nobody fitted is a fresh publish wearing a
disguise.

### Tuning command

```bash
llm-router-agentic-kb-tune --dataset eval.json --lambda 0.001 --precision-floor 0.8
llm-router-agentic-kb-tune --dataset eval.json \
  --min-similarity 0.25 0.35 0.45 --strong-recipe-score 0.5 0.6 0.7 \
  --loop-threshold 2 3 4 --weight-factor 0.8 1.0 1.2 \
  --weight-category recipe --per-category-factors --output tune-report/
llm-router-agentic-kb-tune --dataset eval.json --holdout-fraction 0.3 --seed 11
llm-router-agentic-kb-tune --dataset eval.json --precision-floor 0.8 --recall-floor 0.5
llm-router-agentic-kb-tune --dataset eval.json --search bayesian --evaluations 60 --seed 11
llm-router-agentic-kb-tune --dataset eval.json --search bayesian --write-policy --output tune-report/
```

The search over the policy's own numbers: it replays every point of the grid the operator names and
reports the point maximizing `recipe_hit_rate - lambda * injected_chars_per_turn` under
`escalation_precision >= --precision-floor` and, when `--recall-floor` is named,
`escalation_recall >= --recall-floor`, with the deltas against the shipped policy on the same
sessions.  The recall is the share of the turns the dataset marks as loops that the point
escalated on: a precision floor alone is satisfiable by a point that escalates on nothing —
escalating never is escalating never wrongly — and the recall floor is the half of the
confusion matrix that says a point must still catch the loops it was given a chance to catch.
A dataset with no loops meets the recall floor by definition.  It writes a JSON report and a
markdown justification, and — with `--write-policy` — one proposal file: the chosen point as
`agentic_knowledge.tuned.json` next to the report, a policy-shaped file the layer **never reads**,
whose only job is to make the merge into the real policy a diff against the evidence it reports.
A point below either floor is reported with the reason and not selected.

`--search bayesian` replaces the walk with a Tree-structured Parzen Estimator over the same space
under a `--evaluations` budget (40 by default): the first eight points are drawn uniformly, each one
after that is proposed by the ratio of the Parzen density of the measurements that earned most to the
density of the rest, and the walk ranks on the multi-criteria objective
`hit + 0.3·recall − λ·chars − 1.5·max(0, precision-floor − precision)` — a point that cannot hold
the precision floor pays a penalty that grows the further under it it sits, which no hit rate buys
its way out of.  The search is seeded by `--seed`: the same dataset, budget and seed propose the
same points in the same order, because a report that says "the search found this" has to be checkable
by anyone but the machine that found it.  The grid stays the default: on a three-dimensional space it
is cheap, exhaustive, and needs no argument about whether the search had enough budget.

The selection is made on the calibration half of the dataset; the holdout half is only measured.
`--holdout-session` names the sessions the operator already keeps and they win over a fraction;
`--holdout-fraction` splits the rest by a hash of `--seed` and the session id, so two runs of the
same dataset split the same way, and a fraction never eats the calibration — a grid selected on
nothing is not a grid. Every point carries what it earned on each half and the report holds two
delta tables, the one the grid was chosen on and the one it was judged on: a point selected on the
sessions it reports has been fitted to them. With no holdout named the report says so instead of
printing a column of zeros.

---

## Adapters

### Codex (full)

Claims requests with the Codex Responses shape, reuses `CodexPayloadParser`, `collect_phase_evidence` and
`CodexPhaseConfig` rather than parsing again. Full read **and** write: request class, activity, phase evidence, touched
paths and the compaction window all come from it. Contract tests for `CodexRequest`/`PhaseEvidence` live in
`tests/test_agentic_knowledge_codex_adapter.py` — a change there must keep those contracts.

Tool output is recognized by the Codex envelope (`Process exited with code N`); without it the phase pipeline cannot
see a test failure, so no `test_failure` evidence, no recipe, no loop.

A patch is read out of the **envelope**, never out of the tool name: releases differ in how they carry one, and a
current CLI applies it by piping `*** Begin Patch` … `*** End Patch` to `apply_patch` as a here-document inside
`exec_command`. Both shapes count — the `patch`/`input` argument of an `apply_patch` call and a here-document the
command applies — and a quoted envelope in a command that applies nothing does not. Without this a turn edits files
invisibly, `EpisodeMiner.verified()` stays false, and the collections stay empty however healthy the layer looks.

### Claude Code (basic)

Claims requests whose `routing.plugin` is `agentic_routing_claude_code`, or that carry the Anthropic `messages` +
`system` shape. Scope comes from the `Working directory` line in `system`, `latest_user_text` from the last `user`
message, session identity from `metadata.user_id` when present. The work mode is the tier from `routing.mode` mapped
through `claude_code.mode_map` — empty by default, which means every request is served as `implement`. The block is
appended to `system` (string or list of blocks; `cache_control` is left alone). `set_model` writes `payload["model"]`.

**No miner and no escalation**: the Anthropic payload carries no phase evidence, so nothing can be verified and a loop
cannot be seen. Claude Code requests read the shared knowledge base; they do not add to it.

---

## Privacy, masking, retention

- The worker masks every document with `FastMasker` and drops the mappings, so an indexed document cannot be reversed.
  Masking is **off by default** and turned on with `LLM_ROUTER_KNOWLEDGE_AGENTIC_INDEX_MASKING_ENABLED`: the masker
  is a PII scrubber rather than a text normaliser, and on prose it eats sentences — an IBAN anchor reads a two-letter
  word as a country code and consumes the words behind it, so `must be screened by a specific external policy` is
  indexed as one token with no mapping to put it back. A deployment that indexes documents it considers sensitive
  turns the switch on and accepts the damaged text; one that indexes a repository's own documentation leaves it off.
- Paths outside `repo_root` are dropped from metadata; only paths relative to the repository are stored. Absolute paths
  and the declared working directory are never indexed.
- Annotation and logs carry no document content, no tokens, no hosts, no full session ids.
- The **training stream** of the learned path carries features and document names only: numbers,
  booleans, the kind and mode of a candidate, and the `kind:date:hash` name the engine gives a
  mined document.  No text, no path, no command — a record that carried a path would undo the
  worker's masking from the other side, and a test pins the absence.
- Retention deletes only documents of this plugin's own collections, and only of the kind it names.
  `session_archive` ages on `archive.ttl_seconds`
  (default 14 days), which is the shortest-lived and largest-volume kind.
- Masking is **rule-based, not semantic**. Fixtures with production data are not safe here: do not enable the layer on
  repositories whose test data carries real customer content.

## Stateless mode

With no Redis the plugin still reads: no writes at all, and a cache that lives in **this process only**
(`InMemoryContextCache`, the same contract and the same TTL as the Redis one), so a single-worker deployment loses
nothing but the sharing. `max_lookups_per_generation` is enforced by an in-process `LookupLimiter` in both modes, so
the ceiling on SSE calls is per worker either way and grows with the number of workers — there is no shared
guarantee. The escalated model carries over to the next request of the generation only inside the worker that decided
it. There is deliberately no local file fallback, because a fallback that diverges between workers is worse than no
fallback at all.

## Learning (opt-in)

The layer already measures what happens after an injection — a mined fix, or the same failure coming back — and
turns that into a vote per document.  The vote works, but everything about it was chosen by hand: the prior of a
document nobody has judged, the range a verdict may move a vote through, the constants a matching signature or a
shared file earn, and the weight of a source in a mode.  Those numbers can be *estimated* instead, and the
`learning` section of the policy does the estimating without ever touching a request.

**Off by default, and "off" means off.**  With `learning.enabled: false` — the shipped default — the learner has no
vote at all: it is not consulted for a ranking, its snapshot is not read, and the layer ranks exactly as it did
before this section existed, **static feedback counters included**.  That last part is the whole point of the
switch.  A disabled learner that answered with a multiplier of `1.0` would still be steering, because the vote it
replaces already carries the counter multiplier of `0.3 … 1.5`; so the read path checks the switch first and a
disabled policy is treated as absent, not as neutral.  A snapshot that happens to be sitting in Redis while
learning is off changes nothing either — `annotation()` reports `enabled: false` and no `model_id` next to it.

What is deliberately *not* off is the collection.  Every injection is written to the `learning.stream_key` stream
with its features, and every settled verdict is written with its label, whether or not anything will ever read
them.  A model can be fitted in an afternoon once the records exist; the records only exist if they were written
while the traffic was happening, and that is the part that cannot be recovered afterwards.  Collecting with
learning off is therefore the recommended first step: it costs one bounded stream write per settled turn, changes
no ranking — not the counters, not the order — and is the corpus the next phase trains on.  The collection has no
switch of its own on purpose: `learning.stream_key` must name a stream, and the only way to stop writing it is to
stop running the plugin.

### What is learned, and where

Two loops, deliberately of different speed, and **nothing trains on the request path**:

| Level | Question | Model | Where it runs | How it is used |
|-------|----------|-------|---------------|----------------|
| document | "does this particular advice work" | a Beta posterior with a half-life, sampled by Thompson's rule | online, in the proxy, as counting | a multiplier in `learning.mult_min … learning.mult_max` — the same range the static counter already used |
| candidate features | "which features predict that an advice works" | a logistic ranker over the 22 features a candidate carries — `pointwise`, one judgement at a time, or `pairwise` (RankNet), the order of two judgements of the same request; Newton with a corpus-scaled ridge, a Laplace spread per weight, optionally started from the cross-repository meta-prior | offline, in `llm-router-agentic-kb-learner` | a versioned snapshot the proxy reads with one `GET` and a 60 s local cache; the spread is the exploration term |
| source per mode | "what a character of this source's budget is worth here" | a Beta posterior per `(mode, kind)` with the character cost averaged in | online, as counting | the value-per-character the hand-written `weight` in the policy is a guess at |

The policy's own thresholds — `strong_recipe_score`, `loop_threshold`, the source `weight`s — are **never
overwritten by a model**.  The model multiplies; the policy clamps.  That is the brake an operator can read in a
diff, and a snapshot that could not beat the policy publishes a *neutral* one — weights at zero, which reads as
`1.0` everywhere and behaves exactly like the layer without learning.  A fit the holdout cannot separate better
than `learning.min_holdout_auc`, a scope with fewer than `learning.min_samples` labels, or a fit resting on
less than `learning.min_evidence` weighted evidence, publishes that neutral
snapshot, and the log line says which of the two it was.

### The label is per document, not per block

The static verdict is one bit for the whole block: a turn that mined a fix credits *every* document on screen, and
a turn that proves nothing credits nothing, so the most common consequence of a bad recipe is **no signal at all**.
The learner grades each document against the evidence of the turn that judged it:

| label | when | weight |
|-------|------|--------|
| `+1.0` confirmed | the document names the very failure that was verified fixed on the turn | full |
| `+1.0` adopted | the turn repeated at least 40% of the lines the document's diff adds — shown, applied, green, the only causal chain the layer can observe | full |
| `+0.5` plausible | the turn was resolved and the document shares a touched file or declares the command that just went green | half |
| `0.0` unattributed | the turn was resolved and this document has nothing in common with it — or it shares a file but repeated less than 5% of the change: the turn had its own reason to be there. Logged as an exposure, fitted as nothing | none |
| `-1.0` debunked | the same failure came back and the document was about it | full |
| `-1.0` reverted | the agent reverted a file the document is about: the change went in and came back out, the strongest negative that does not wait for the failure to return | full |
| `-0.3` rejected | the failure came back and the document is unrelated to it | a third |

The verdict is not due the next turn.  A request's documents stay in an attribution window of
three requests, and a settled turn walks the window from the newest request to the oldest, judging
each injection at its own delay and discounting its label by 0.85 per turn of it: a fix that is
shown on one turn, applied on the next and proven green on the one after is credited at 0.72, not
lost because the proof arrived late.  A turn that proves nothing keeps the window it was given —
a no-verdict is not a verdict of zero — and a document is credited once per verdict, at the
nearest injection that showed it, so three showings and one green test are one piece of evidence
rather than three.

`0.0` is not a downvote.  It is "this turn proves nothing about this document", and training it as a failure would
teach the model that being shown is bad — which is the opposite of what a knowledge base is for.

The *weight* column is how the fit reads a graded verdict, and it is the part that matters.  The likelihood is
Bernoulli's, so the verdict's **direction** is the target and its **strength** is the observation's weight: a
plausible fix is half an observation of success, a debunked recipe a whole observation of failure, a document that
merely rode along a third of an observation against it.  Folding the graded number into the target instead —
`+0.5` as "75% useful" or "50% useful" — reads as an observation that `p = 0.5`, the one thing a corpus can state
without teaching anything, while the verdict still counts as labelled when the fit is gated.  That is how a scope
of plausible fixes clears the holdout and publishes a model that had learned nothing, so the direction comes
through with a magnitude that says how sure the verdict was, and a test pins it.

### What the fit climbs, and where a cold scope starts

`learning.loss` chooses the objective.  The default `pointwise` is the layer's original likelihood, one judgement
at a time: the probability that *this* document, shown to *this* turn, was useful.  `pairwise` reads the same
labels as an order: the training set becomes the comparisons implied by a single request — the probability that
the document a turn credited should have stood above the one it blamed — and the Newton step is RankNet's over
the difference of the two feature vectors, under the same ridge prior and backtracking as the pointwise fit.
Only the opposite judgements *of the same request* pair: a fix this session proved and a dead end this session
blamed are a comparison, and two documents from two sessions are not.  A corpus whose verdicts never contradict a
request has an order to learn and nothing to learn it from, and the fit falls back to pointwise — the report
names which of the two actually ran, because "pairwise was asked" and "pairwise fitted" are different answers.

`learning.meta_prior_enabled` (off by default) answers the other half of the cold start.  A scope with few labels
fits toward zero, which is the layer refusing to know that the features that made a verified fix useful
*somewhere* make it useful *here* too.  With the switch on, every learner pass starts each scope's fit from
`{prefix}:meta_prior` — the mean of the weight vectors this pass *accepted* (a refused fit carries the neutral
vector, and a neutral vector is the absence of an opinion, not one repository's opinion) — and rewrites it when
the pass ends, refusing to write it at all below `learning.meta_prior_min_scopes` (3) accepted scopes, because a
prior of one repository's accidents is worse than the policy.  A pass that accepted nothing leaves the prior
alone: seeing no evidence is not a reason to forget the evidence an earlier pass saw.  A prior of another schema
or the wrong length reads as no prior.  The remaining cold start — the deployment with no other scopes at all —
is what `--bootstrap-git` answers from the repository's own history.

### The features, and why they are safe

Every feature is a number the assembler already has when it builds a candidate.  The first fifteen are the
originals: the normalized score and the scale it was normalized on, whether the signature matches, how many
touched files the document names, whether its verification command is the one now failing, its age, its vote
history, its rank in the engine's result set, and its share of the mode's character budget.  Seven were added at
the end of the vector — the order of the first fifteen is unchanged — so a corpus that predates them still fits
the same shape: two interactions (`score_x_path`, `sig_x_cmd`), the agent's loop level, whether the document is
prose a person wrote rather than a record of what happened (`is_human_doc`), how much of the document's diff the
turn's own change repeats (`patch_sim_prior`), whether the document's kind is the kind the turn is looking for
(`query_intent_align`), and whether the two failures name the same exception class (`error_class_match`).  Nothing
here is content — no text, no path, no command, no session id — because the record goes to the training stream, and
the worker masks the documents it is fitted on precisely so the layer never keeps content it cannot re-identify.
A training record that carried a path would undo that masking from the other side, so the stream is numbers and
names by construction, and a test pins it.  The snapshot's schema is 2, and a snapshot of another schema is
refused at the read: the order of the weights is the schema, and a misread is worse than a refusal.

### Redis layout

Next to the rest of the plugin state, under `learning.key_prefix` (the policy's `key_prefix`):

| Key | What |
|-----|------|
| `{prefix}:training` (a stream) | the training log: one record per exposure, one per settled verdict, `MAXLEN ~` bounded |
| `{prefix}:rep:{doc}` | one document's posterior (`a`, `b`, `e`, `t`), TTL of four half-lives |
| `{prefix}:arms` | the per-`(mode, kind)` source posteriors |
| `{prefix}:model:{scope}` | one scope's published snapshot: weights, the Laplace diagonal, `model_id`, `trained_at`, `samples`, `holdout_auc` |
| `{prefix}:model_history:{scope}` | the snapshots that fit retired, newest first, capped at `learning.snapshot_history_size` |
| `{prefix}:meta_prior` | the mean of the weight vectors this deployment's scopes last accepted: the starting point a cold scope's fit begins from, written only when `learning.meta_prior_min_scopes` (3) scopes have accepted, under the same schema the snapshots use |

A document's state is written on every verdict and read on every ranking; a snapshot is written by the learner and
read with one `GET` per scope per `model_ttl_seconds`.  A Redis that is not configured keeps all of it in process
memory — the same degradation the generation cache already accepts — and a Redis that answers with an error is
caught by every one of these reads, which then serve the in-memory state they kept writing.  The learner itself
needs Redis: without it there is no stream to drain, and it says so instead of fitting on nothing.

A publish retires the snapshot it replaces into the history, newest first, capped at
`learning.snapshot_history_size` (8 by default; 0 keeps only the live key).  A rollback is a copy from that
history to the live key with the live model retired in its place, so rolling back is itself reversible, and an id
that is not in the history is refused: a rollback to a model nobody fitted is a fresh publish wearing a disguise.

```bash
llm-router-agentic-kb-learner --history --scope webapp     # the live model and what it could go back to
llm-router-agentic-kb-learner --rollback webapp:1763347200:1412:0.710 --scope webapp
```

### Switching it on

```bash
# the whole learned path, from the environment:
export LLM_ROUTER_KNOWLEDGE_AGENTIC_LEARNING_ENABLED=true

# …or from the policy JSON, where its bounds are:
#   "learning": {"enabled": true, "min_samples": 200, "min_holdout_auc": 0.6}
```

Then run the learner next to the indexing worker — a cron every few hours is plenty, because a snapshot is only
worth re-earning when the labels that changed are many:

```bash
llm-router-agentic-kb-learner            # one pass: drain the stream, fit every scope, publish
llm-router-agentic-kb-learner --report   # one JSON line per scope: samples, holdout AUC, accepted|refused
```

The annotation says which model served a request, with the evidence it was fitted on, so "why was this recipe
first" is answerable from the response itself:

```jsonc
"learning": {"enabled": true, "model_id": "webapp:1763347200:1412:0.710",
              "holdout_auc": 0.71, "labelled": 1412, "range": [0.3, 1.5]}
```

### When to trust it, and when not to

The honest threshold table, because a model that cannot beat the policy is worse than no model — it still reorders
the block and still costs the characters it reorders:

| Layer | Minimum data | Below it |
|-------|--------------|----------|
| document reputation | ~20–30 labels per scope | the multiplier is `1.0` under `min_observations`; the posterior is wide and the clamp holds it |
| the per-scope model | ~1 000 labels per scope | a neutral snapshot is published and the layer is the static one |
| the source bandit | ~100 labels per arm | the arm returns the policy weight, which is what the JSON says |

A scope with a few dozen labels is served mostly by the policy and mostly by the reputation; the model's share
grows with the evidence, through the Laplace spread, rather than with a switch.  The replay in `evaluation.py` is
the place to check whether that share is worth its characters before a deployment takes it on: a variant that
re-ranks with the learned multipliers should beat `read` on `recipe_hit_rate` without raising
`injected_chars_per_turn`, and the snapshot's `holdout_auc` is the number to look at before a request ever sees
one.

## Evaluation

```bash
bash scripts/agentic-kb-eval.sh                 # no KB, read
bash scripts/agentic-kb-eval.sh --enable-escalation
```

`evaluation.py` replays recorded sequences (`tests/data/agentic_knowledge_eval.json`, anonymized prefixes from
`agents-conversation/`) offline. For request *k* the fake store is fed **only** events mined before *k*, so no future
knowledge leaks backwards, and the question is whether retrieval would have returned the fix the session eventually
used. The fake store indexes every mined kind — not only recipes — and honors the request's collection, categories,
phases, doc types and the `min_similarity` floor, and a session may declare the documentation its repository had
written down, whose digest the replay injects as the read path would. Metrics: `recipe_hit_rate`,
`turns_potentially_saved`, `missed_saves`, `loop_detection_precision/recall`, `escalations`, and two injection
numbers — `injected_chars_per_turn`, the block a request is shown, and
`retrieved_chars_per_turn`, the retrieved content in it without the standing map — reported per variant: `no_kb`,
`read`, `read_escalate`. Use it to decide whether escalation is worth enabling;
`tests/test_agentic_knowledge_evaluation.py` keeps the replay deterministic and leak-free, and carries a synthetic
scenario set — a fix, a dead end, a procedure, a fix followed by covered work, a shell edit — with the kinds they
must produce, so the mining shapes a recorded corpus lacks are asserted where they can fail.

## Limitations

- **Learning is a multiplier, not an authority.** The learned path may only reorder within the
  `learning.mult_min … mult_max` clamp, and only where the policy left room; a snapshot that
  cannot beat the policy publishes the neutral one.  It needs labels — dozens per document, a
  thousand per scope before a model earns its keep — and on a corpus with a handful of verified
  fixes per month it will correctly decline to publish anything, forever.  Read the learner's
  report before concluding it is broken: `too_few_labels` and `holdout_auc_below_floor` are the
  honest answers on a young knowledge base, and both leave the layer behaving exactly as it did
  without learning.
- **The training log is bounded and lossy by design.** `learning.stream_key` is capped with
  `MAXLEN ~` like the indexing stream, and a verdict that arrives after its exposure has aged
  out of the window trains nothing.  A learner that runs once a week reads a stream it can hold;
  one that runs once a quarter should expect to fit on less than it collected.
- **A credit is a hypothesis.** The graded label is the strongest attribution the turn's
  evidence supports, not proof that the agent followed the advice: a recipe about the failure
  that got fixed may have been read and ignored while the agent fixed it by hand.  The coarse
  fallback is marked as such, and `labelled` in the annotation is the number to read against
  any claim the model makes.
- **The source bandit is a bandit, not a contextual one.** Its arm is the pair
  `(mode, kind)` and nothing more: what a character of a recipe's budget is worth in `debug` is learned per
  mode, not per repository, per hour, or per how the last dozen reads went.  A LinUCB over the candidate
  context was the plan's ambition and stays out of the shipped layer — it needs an order of magnitude more
  traffic per arm than a knowledge base earns, and a contextual model that never leaves its prior is
  indistinguishable from the Beta posterior that already answers, with fewer numbers to audit.
- **Signature quality decides everything.** Loop detection and recipe relevance both hang on `signature.py`, which
  normalizes paths, line numbers, addresses, hashes and timestamps. Verify on real output before trusting a threshold.
- **Token cost.** Re-injecting every request of a generation costs tokens, bounded per mode by `max_chars`; the
  `chars` field of the annotation is the meter.
- **Document count.** Every knowledge entry is a separate SSE document, so collections grow; hence retention and
  `max_stream_len`.
- **False escalations.** A flaky test looks like a loop. Identical signatures and `loop_threshold` help; keep
  `ESCALATION_ENABLED` off until the replay is convincing.
- **No architectural decisions.** Documentation is copied into the knowledge base, never distilled from a session:
  extracting the decision behind a change would need generation, and a wrong summary indexed as a convention is worse
  than the source file an agent can read itself.
- **Documentation is read where the router runs.** The scan reads `repo_root` from this host; a router that does not
  run next to the agents cannot scan their repositories and its outcomes say `skipped: no-such-directory`. Publish the
  documentation with `llm-router-agentic-kb-docs` from a machine that can see them.
- **A lost scan state republishes a repository's documentation.** `<key_prefix>:docs:<scope>` is what keeps a scan from
  re-publishing unchanged files and what names the documents a change supersedes; flush it and the next scan publishes
  everything again, leaving the previous copies of each file in the collection until they are deleted by hand. The
  listing names the collection it was written for, so changing `collection_prefix` — or moving the documentation into
  `<prefix>_<scope>_docs` — republishes it once where it now belongs and leaves the old collection alone.
- **The standing context is a map, not a summary.** It says which documentation exists and what
  the pages are titled; it does not know what they argue. A repository whose README is one long
  sentence and whose pages are titled `Notes` gets a map that says little — the fix is better
  headings, which helps the retrieval leg too.
- **A `doc_types` list excludes what it does not name.** A guide filed as `note` because its file says nothing else is
  read only by a mode that lists `note` (or lists nothing); a mode that names kinds reads exactly those. When a
  repository's prose stops appearing, read the mode's `doc_types` before suspecting the retrieval.
  The reverse also holds: delete documents out of the engine by hand and the scan will not republish them — their
  content is unchanged and their fingerprints are deduplicated — so delete the scope's state key together with them.
- **Coupling to the `codex` package.** The adapter imports its parser, phase and state modules explicitly; their
  contracts are pinned by tests.

## See also

- `llm_router_plugins/utils/routing/agentic_routing/codex/README.md` — the routing plugin this layer builds on.
- `.plans/in_progress/agentic-knowledge-layer-re.md` — the plan this implementation follows.
- `scripts/agentic-kb-eval.sh` — the offline replay.

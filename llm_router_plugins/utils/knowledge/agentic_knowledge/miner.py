"""
Mining knowledge out of a turn the agent has already performed.

The agent will not say what it learned — it is a CLI, not a knowledge base, and
its next session starts empty.  But it leaves the evidence behind: the command
that failed, the patch it wrote in response, the same command green.  Read
together, those three are a verified fix, and a verified fix is worth more than
anything an offline extractor would dream up, because the agent's own test run
proved it.

Four episodes are recognizable from the phase evidence of one turn:

* **recipe** — a failure, a change, and a test run that passed; recorded once,
  with the failure it fixed, the files it touched and the command that proved
  it;
* **dead end** — the same failure again after a change; recorded so the next
  attempt in this repository does not walk into the same wall;
* **playbook** — a change whose tests passed with no failure in between; the
  correct steps of a task are knowledge too, and a turn that went right from
  the first try would otherwise teach this repository nothing;
* **window archive** — for a compaction request, the conversation that is about
  to be summarized, chunked along message boundaries so an exact error message
  survives the summarization.

A fourth signal is not a document at all: **the loop** — the same failure N
times in one generation.  It is a reason to escalate, not a fact to store, so
it is returned to the caller and never published.

The miner is stateless.  Codex replays the whole turn on every request, so
episodes are recomputed each time and deduplicated downstream, by fingerprint,
which is what makes a retried request harmless.
"""

import datetime
import re
import shlex
from dataclasses import dataclass, field
from typing import (
    Any,
    Dict,
    FrozenSet,
    Iterable,
    List,
    Optional,
    Sequence,
    Tuple,
)

from llm_router_plugins.utils.knowledge.agentic_knowledge.adapters.base import (
    AgentTurn,
    KnowledgeEvent,
)
from llm_router_plugins.utils.knowledge.agentic_knowledge.documents import (
    KIND_DEADEND,
    KIND_PLAYBOOK,
    KIND_RECIPE,
    KIND_SESSION_ARCHIVE,
    KIND_TASK_SOLUTION,
    KIND_TOOL_RECIPE,
    build_document_text,
)
from llm_router_plugins.utils.knowledge.agentic_knowledge.signature import (
    ErrorSignature,
    signature_of,
)
from llm_router_plugins.utils.routing.agentic_routing.codex.payload import (
    REQUEST_CLASS_COMPACTION,
)
from llm_router_plugins.utils.routing.agentic_routing.codex.phase import (
    EVIDENCE_COMMAND,
    EVIDENCE_PATCH,
    EVIDENCE_TEST_FAILURE,
    STRENGTH_WEAK,
    PhaseEvidence,
    patch_envelopes,
)
from llm_router_plugins.utils.routing.agentic_routing.codex.state import fingerprint

__all__ = ["EpisodeMiner", "MiningResult"]

#: Test command of a recipe has to have settled successfully.
_RECIPE_MIN_PATCHES = 1

#: How pytest is launched as a module: the ``-m`` of an invocation does
#: not narrow anything, and must not be read as the ``-m`` that selects markers.
_MODULE_LAUNCHER_RE = re.compile(
    r"^\s*\S*python\d*(?:\.\d*)?\s+-m\s+(?=pytest\b|unittest\b)"
)


@dataclass(frozen=True)
class MiningResult:
    """
    What one turn yielded.

    Parameters
    ----------
    events : Tuple[KnowledgeEvent, ...]
        Documents to publish; empty for a turn that proved nothing.
    loop_count : int
        Times the same failure was seen in this generation.
    signature_hash : str
        Identity of that failure; ``""`` when there was none.
    signature : str
        Human-readable text of the failure :attr:`signature_hash` digests,
        ``""`` when the turn has none.  The reader asks the knowledge base
        with the failure it can show, not with the digest only the writer
        can compare.
    tried : Tuple[str, ...]
        One-line summaries of what this turn already attempted, for the
        "do not repeat this" section of the injection.
    failing_command : str
        Command line of the failure this turn has not closed, when it names one.
        A recipe declares the command that made it green; the two agreeing is
        the strongest evidence that a recipe is about *this* failure rather
        than about text that merely resembles it.
    """

    events: Tuple[KnowledgeEvent, ...] = ()
    loop_count: int = 0
    signature_hash: str = ""
    signature: str = ""
    tried: Tuple[str, ...] = ()
    failing_command: str = ""
    #: Files the agent changed and then undid in this same turn: a
    #: ``git checkout -- file``, a ``git restore``, or a second patch that
    #: removes the lines the first added.  A revert is a judgement stronger
    #: than "the test never went green": the fix was tried, and the agent
    #: decided the repository was better without it.  The reader reads it as
    #: a negative label on the knowledge that described the change, rather
    #: than waiting for the same failure to repeat.
    reverted_paths: Tuple[str, ...] = ()
    #: Why nothing (or less than expected) was written, counted per turn.
    #: ``no_failure`` — a turn with commands but no test failure to key an
    #: episode on; ``no_patch`` — a failure the turn never changed anything for;
    #: ``not_verified`` — a change with no green re-run of the same failure;
    #: ``covered_by_recipe`` — a procedure a recipe already describes;
    #: ``published`` — documents this turn actually emitted.
    diagnostics: Tuple[Tuple[str, int], ...] = ()


@dataclass
class _Failure:
    """One recognized test failure, with what happened after it."""

    evidence: PhaseEvidence
    signature: Optional[ErrorSignature]
    #: The command whose output failed, read back out of the activity; what a
    #: green run has to be compared against to count as a verification.
    command: str = ""
    patches: List[PhaseEvidence] = field(default_factory=list)
    #: Position of each patch in the evidence sequence; a test run verifies a
    #: fix only if it came after the last of them.
    patch_positions: List[int] = field(default_factory=list)
    later_failures: List[PhaseEvidence] = field(default_factory=list)
    resolved_by: Optional[PhaseEvidence] = None
    #: Command line of the green run; "" when there was none.
    green_command: str = ""
    #: Position of the green run, ``-1`` when there was none.
    resolved_at: int = -1
    #: Closed attempts retain only patches preceding their repeated failure.
    failed_attempts: List["_Failure"] = field(default_factory=list)
    attempt_start: int = 0

    @property
    def first_identity(self) -> str:
        """Identity of the first attempted patch; the episode's own fingerprint.

        The *first* patch, not the set of them: Codex replays the whole turn on
        every request, so a set grows as the turn goes on and a fingerprint built
        from it changes mid-episode — which publishes the same episode once per
        attempt and leaves the superseded documents indexed.
        """
        if not self.patches:
            return ""
        first = self.patches[0]
        return first.call_id or first.event_id or ""

    def verified(self) -> bool:
        """Whether a green run after the last patch actually re-ran this failure."""
        if self.resolved_by is None or not self.patch_positions:
            return False
        if self.resolved_at < max(self.patch_positions):
            return False
        return _verifies(self.command, self.green_command)


@dataclass
class _Procedure:
    """One stretch of work between two green runs, with what it contains."""

    patches: List[PhaseEvidence] = field(default_factory=list)
    items: List[PhaseEvidence] = field(default_factory=list)
    failures: int = 0
    verified_by: Optional[PhaseEvidence] = None
    verified_at: int = -1


#: A quote that does not hold everything says so with this prefix, so a
#: partial document never reads as a complete one.
_TRUNCATED_NOTE_PREFIX = "[... quote ends here;"
_TRUNCATED_BODY_NOTE = (
    "[... quote ends here; this file is longer than the quote budget "
    "and was cut at a file boundary ...]"
)

#: The quote budget of the kinds that carry a whole task rather than one
#: failure's fix. A single fix fits in 4000 almost always; a multi-file
#: procedure does not, and the read path already holds the real ceiling —
#: the assembler quotes 1800 to 3000 of whatever is retrieved, so a more
#: generous write ceiling loses nothing and hides nothing.
_MULTIFILE_PATCH_BUDGET = 8000

#: Patch-header line of the apply_patch envelope; the cut may land only in
#: front of one of these, never inside a hunk.
_PATCH_HEADER_RE = re.compile(r"^\*\*\* (?:Add|Update|Delete) File: ", re.MULTILINE)

#: Directory or file-name markers of generated bookkeeping, quoted last.
_BOOKKEEPING_MARKERS = (
    "dist/",
    "/dist/",
    "build/",
    "/build/",
    "/target/",
    "/node_modules/",
    "/.venv/",
    "/venv/",
    "/__pycache__/",
    "/migrations/versions/",
    ".min.",
    ".lock",
    ".svg",
    ".png",
    ".jpg",
    ".ico",
    ".woff",
    ".generated.",
    ".g.dart",
    "_pb2.py",
    ".tfstate",
    "/snapshots/",
    "/coverage/",
)


class EpisodeMiner:
    """
    Turn phase evidence into knowledge events.

    Parameters
    ----------
    max_patch_chars : int
        Ceiling of the diff quoted into a recipe or a dead end.
    multifile_patch_budget : int
        Ceiling of the diff quoted into a playbook or a task solution — the
        kinds that carry a whole change rather than one failure's fix.  A
        ceiling below :attr:`max_patch_chars` is read as that lower number:
        the operator who shrank every quote meant this one too.
    archive_enabled : bool
        Whether compaction windows are archived at all.
    archive_max_chunk_chars : int
        Legacy parameter retained for compatibility; windows are now indexed whole.
    archive_ttl_seconds : int
        Retention of the archive, recorded for the worker.
    test_mode : str
        Name of the work mode the phase rules call a test run.
    """

    def __init__(
        self,
        max_patch_chars: int = 4000,
        archive_enabled: bool = True,
        archive_max_chunk_chars: int = 2000,
        archive_ttl_seconds: int = 1209600,
        test_mode: str = "test",
        task_solutions_enabled: bool = False,
        tool_recipes_enabled: bool = False,
        multifile_patch_budget: int = _MULTIFILE_PATCH_BUDGET,
    ) -> None:
        """Bind the budgets the miner writes into its documents."""
        self._max_patch_chars = max_patch_chars
        self._multifile_patch_budget = multifile_patch_budget
        self._archive_enabled = archive_enabled
        self._archive_max_chunk_chars = archive_max_chunk_chars
        self._archive_ttl_seconds = archive_ttl_seconds
        self._test_mode = test_mode
        self._task_solutions_enabled = task_solutions_enabled
        self._tool_recipes_enabled = tool_recipes_enabled

    def mine(self, turn: AgentTurn) -> MiningResult:
        """
        Return everything worth keeping from *turn*.

        Parameters
        ----------
        turn : AgentTurn
            The request's turn, with its evidence.

        Returns
        -------
        MiningResult
            Events to publish and the loop signal.
        """
        if turn.request_class == REQUEST_CLASS_COMPACTION:
            return MiningResult(events=self._archive(turn))
        if not turn.evidence:
            return MiningResult()
        failures = self._episodes(turn)
        procedures, covered_by_recipe = self._procedures(
            turn, _verified_patches(failures)
        )
        extra_events: List[KnowledgeEvent] = []
        if self._task_solutions_enabled or getattr(turn, "task_complete", False):
            task_sol = self._task_solution(turn, failures, procedures)
            if task_sol is not None:
                extra_events.append(task_sol)
        if self._tool_recipes_enabled or getattr(turn, "mine_tool_recipes", False):
            extra_events.extend(self._tool_recipes(turn))

        events = [
            event
            for event in (
                *(self._recipe(turn, item) for item in failures if item.verified()),
                *(
                    self._deadend(turn, attempt)
                    for item in failures
                    for attempt in item.failed_attempts
                ),
                *(self._playbook(turn, window) for window in procedures),
                *extra_events,
            )
            if event is not None
        ]
        loop = self._loop(turn, failures)
        reverted = _reverted_paths(turn)
        tried = _deduplicated(
            tried
            for tried in (self._summary(turn, item) for item in failures)
            if tried
        )
        return MiningResult(
            events=tuple(events),
            loop_count=loop.loop_count,
            signature_hash=loop.signature_hash,
            signature=loop.signature,
            tried=tried,
            failing_command=_last_failing_command(failures),
            reverted_paths=tuple(reverted),
            diagnostics=self._diagnostics(turn, failures, events, covered_by_recipe),
        )

    def _diagnostics(
        self,
        turn: AgentTurn,
        failures: List["_Failure"],
        events: List[KnowledgeEvent],
        covered_by_recipe: int = 0,
    ) -> Tuple[Tuple[str, int], ...]:
        """
        Count why a turn wrote what it wrote, so an empty knowledge base can
        be read: a turn with commands but no failure is not the same as a
        failure the agent never changed, and neither is the same as a change
        nobody re-ran.  The counts are per turn and never carry content.
        """
        kinds = [item.kind for item in turn.evidence]
        has_failure = EVIDENCE_TEST_FAILURE in kinds
        has_patch = EVIDENCE_PATCH in kinds
        has_command = EVIDENCE_COMMAND in kinds
        no_failure = int(has_command and not has_failure)
        no_patch = int(has_failure and not has_patch)
        not_verified = sum(
            1
            for item in failures
            if item.patches and not item.verified() and not item.failed_attempts
        )
        published = len(events)
        truncated = sum(
            1 for event in events if _TRUNCATED_NOTE_PREFIX in (event.text or "")
        )
        return (
            ("no_failure", no_failure),
            ("no_patch", no_patch),
            ("not_verified", not_verified),
            ("covered_by_recipe", covered_by_recipe),
            ("published", published),
            ("truncated", truncated),
        )

    # ------------------------------------------------------------- episodes -
    def _episodes(self, turn: AgentTurn) -> List[_Failure]:
        """
        Group the turn's evidence into failures and what followed them.

        Episodes are keyed by failure *signature*, not by position: an agent that
        ping-pongs between two errors (`A, patch, B, patch, A`) has two episodes,
        each with its own dead end, and comparing only with the newest one would
        report neither.

        A repeated signature joins the episode it belongs to and takes back any
        green run in between — a test that passed once and then failed again on
        the same signature did not verify anything, and publishing it as a recipe
        would both write a fix that does not work and hand the escalation policy
        a "strong recipe" that keeps the looping model in place.

        Each repeat closes the pending attempt.  Its dead end is a snapshot,
        while the episode keeps the cumulative diff for a later verified recipe.
        """
        texts = _output_texts(turn)
        commands = _call_arguments(turn)
        episodes: List[_Failure] = []
        by_signature: Dict[str, _Failure] = {}
        latest: Optional[_Failure] = None
        for position, evidence in enumerate(turn.evidence):
            if evidence.kind == EVIDENCE_TEST_FAILURE:
                signature = signature_of(texts.get(evidence.call_id, ""))
                known = (
                    by_signature.get(signature.signature_hash)
                    if signature is not None
                    else None
                )
                if known is not None:
                    if len(known.patches) > known.attempt_start:
                        previous = (
                            known.later_failures[-1]
                            if known.later_failures
                            else known.evidence
                        )
                        known.failed_attempts.append(
                            _Failure(
                                evidence=previous,
                                signature=known.signature,
                                command=_command_line(
                                    commands.get(previous.call_id) or ""
                                ),
                                patches=known.patches[known.attempt_start :],
                                patch_positions=known.patch_positions[
                                    known.attempt_start :
                                ],
                                later_failures=[evidence],
                            )
                        )
                    known.attempt_start = len(known.patches)
                    known.later_failures.append(evidence)
                    known.resolved_by = None
                    known.resolved_at = -1
                    known.green_command = ""
                    latest = known
                    continue
                latest = _Failure(
                    evidence=evidence,
                    signature=signature,
                    command=_command_line(commands.get(evidence.call_id) or ""),
                )
                episodes.append(latest)
                if signature is not None:
                    by_signature[signature.signature_hash] = latest
                continue
            if latest is None:
                continue
            if evidence.kind == EVIDENCE_PATCH:
                if evidence.strength == STRENGTH_WEAK:
                    # The episode is closed by envelopes only: a shell write
                    # is a weak signal, and a "verified fix" built on one is a
                    # guess the escalation policy would trust as proof.  The
                    # write still counts for a procedure, which says less.
                    continue
                latest.patches.append(evidence)
                latest.patch_positions.append(position)
            elif self._is_green_test(evidence, turn):
                latest.resolved_by = evidence
                latest.resolved_at = position
                latest.green_command = _command_line(
                    commands.get(evidence.call_id) or ""
                )
        return episodes

    def _procedures(
        self, turn: AgentTurn, covered: Optional[FrozenSet[str]] = None
    ) -> Tuple[List["_Procedure"], int]:
        """
        Split the turn into stretches of work that a green run just accepted.

        A stretch is the evidence between two green runs, so a turn that
        implemented, tested, then extended and tested again yields two
        procedures rather than one document describing the whole turn.  A
        stretch that holds a test failure belongs to a recipe instead — that
        failure and its fix are already recorded, with the failure as the
        entry point — and a stretch without a patch proves nothing a document
        could repeat.

        *covered* names the patches a verified recipe has already published.
        An episode keeps every patch that followed its failure, so the change
        of a last, wider test run is usually inside that recipe's diff
        already; writing a procedure for it too would spend a mode's budget
        saying the same thing twice.

        The green run is the whole epistemics of this kind: a change nobody
        ran is an intention, and an intention indexed as a verified procedure
        is a guess the next session will trust.
        """
        already = covered or frozenset()
        procedures: List[_Procedure] = []
        covered_count = 0
        current = _Procedure()
        for position, evidence in enumerate(turn.evidence):
            if evidence.kind == EVIDENCE_TEST_FAILURE:
                current.failures += 1
                current.items.append(evidence)
                continue
            if evidence.kind == EVIDENCE_PATCH:
                current.patches.append(evidence)
                current.items.append(evidence)
                continue
            if self._is_green_test(evidence, turn):
                recorded = {
                    item.call_id or item.event_id or "" for item in current.patches
                }
                if (
                    current.patches
                    and not current.failures
                    and not recorded <= already
                ):
                    current.verified_by = evidence
                    current.verified_at = position
                    current.items.append(evidence)
                    procedures.append(current)
                elif (
                    current.patches
                    and not current.failures
                    and recorded
                    and recorded <= already
                ):
                    # The recipe that owns these patches already says this;
                    # counted so a silent "no playbook" can be read as "the
                    # recipe covered it" rather than as a mining gap.
                    covered_count += 1
                current = _Procedure()
                continue
            current.items.append(evidence)
        return procedures, covered_count

    def _playbook(
        self, turn: AgentTurn, procedure: "_Procedure"
    ) -> Optional[KnowledgeEvent]:
        """
        Build the document of a change this turn made and its tests accepted.

        A recipe is read back in `debug`, where a failure is the question; a
        procedure is read back in `implement`, where the question is how this
        repository does the thing that has not gone wrong yet.  So the body
        leads with what was asked for, then what was changed, then the command
        that proved the change — the same three facts, in the order a task
        arrives in.
        """
        patches = procedure.patches
        if not patches or procedure.verified_by is None:
            return None
        patch_text = self._patch_text(
            turn,
            patches,
            budget=max(self._max_patch_chars, self._multifile_patch_budget),
        )
        if not patch_text.strip():
            return None
        command = self._command_text(turn, procedure.verified_by)[:200]
        paths = _merge_paths(
            _patched_paths(patch_text),
            _deduplicated(item for patch in patches for item in patch.paths),
        )
        task = (turn.latest_user_text or "").strip().splitlines()
        body = "\n".join(
            part
            for part in (
                f"Task: {task[0][:200]}" if task else "",
                f"Changed: {', '.join(paths) or 'unknown files'}",
                f"Verified by: {command or 'a test run of this turn'}",
                "",
                "Steps that worked:",
                patch_text,
            )
            if part
        )
        vtype = _detect_verification_type(command)
        return self._event(
            turn,
            KIND_PLAYBOOK,
            body,
            signature=None,
            parts=self._procedure_parts(turn, procedure),
            test_command=command,
            paths=paths,
            phase=_phase_of_items(turn, procedure.items),
            edited_by=(
                "exec"
                if any(patch.strength == STRENGTH_WEAK for patch in patches)
                else None
            ),
            verification_type=vtype,
        )

    @staticmethod
    def _procedure_parts(
        turn: AgentTurn, procedure: "_Procedure"
    ) -> Tuple[str, ...]:
        """
        The fingerprint parts of one accepted stretch of work.

        The identity of the first patch names the stretch and never changes
        while Codex replays the turn, which is what keeps one document per
        procedure rather than one per request; the green run is not part of
        it, because the run that closes a procedure is decided by where the
        turn happens to be when it is replayed.
        """
        first = procedure.patches[0] if procedure.patches else None
        identity = (first.call_id or first.event_id or "") if first else ""
        return tuple(part for part in ("playbook", turn.scope, identity) if part)

    def _failure_evidence(self, turn: AgentTurn) -> List[PhaseEvidence]:
        """Every test failure of this turn, including repeats."""
        return [item for item in turn.evidence if item.kind == EVIDENCE_TEST_FAILURE]

    def _is_successful_verification(
        self, evidence: PhaseEvidence, turn: Optional[AgentTurn] = None
    ) -> bool:
        """
        Whether one evidence item is a verification that passed.

        A green run of the formal test command verifies; a green build, lint
        or type check verifies too, and says so by name.  A mode-less command
        — the shape the collector gives a verification executable — verifies
        only when its own command line is one: an empty mode means the command
        was recognized as a tool, not that it proved anything.
        """
        if evidence.kind != EVIDENCE_COMMAND or evidence.succeeded is not True:
            return False
        if evidence.mode == self._test_mode:
            return True
        if turn is None:
            return False
        cmd = _command_line(_call_arguments(turn).get(evidence.call_id) or "")
        return _detect_verification_type(cmd) in (
            "unit_test",
            "compiler",
            "linter",
            "custom_script",
        )

    def _is_green_test(
        self, evidence: PhaseEvidence, turn: Optional[AgentTurn] = None
    ) -> bool:
        """Whether one evidence item is a test command or verification that passed."""
        return self._is_successful_verification(evidence, turn)

    def _loop(self, turn: AgentTurn, failures: List[_Failure]) -> MiningResult:
        """
        Count the repetitions of the failure this turn is stuck on.

        On a tie the *most recently seen* failure wins: a turn that failed A
        twice and then B twice ended on B, and the loop identity is what the
        injected advice and the escalation annotation are about.  Breaking the
        tie by hash would make it arbitrary — same loop, arbitrary identity.
        """
        texts = _output_texts(turn)
        counts: Dict[str, int] = {}
        seen_at: Dict[str, int] = {}
        for position, evidence in enumerate(self._failure_evidence(turn)):
            signature = signature_of(texts.get(evidence.call_id, ""))
            key = signature.signature_hash if signature else ""
            if not key:
                key = evidence.call_id or evidence.event_id or "?"
            counts[key] = counts.get(key, 0) + 1
            seen_at[key] = position
        if not counts:
            return MiningResult()
        key = max(counts, key=lambda name: (counts[name], seen_at[name]))
        matched = None
        for evidence in self._failure_evidence(turn):
            candidate = signature_of(texts.get(evidence.call_id, ""))
            if candidate is not None and candidate.signature_hash == key:
                matched = candidate
                break
        return MiningResult(
            loop_count=counts[key],
            signature_hash=key,
            signature=matched.signature if matched else "",
        )

    def _summary(self, turn: AgentTurn, failure: _Failure) -> str:
        """One line saying what this turn already tried for this failure."""
        if not failure.patches:
            return ""
        paths = ", ".join(turn.touched_paths[:6]) or "unknown files"
        return f"patched {paths}"

    # -------------------------------------------------------------- recipe --
    def _recipe(
        self, turn: AgentTurn, failure: _Failure
    ) -> Optional[KnowledgeEvent]:
        """Build the document of a failure this turn fixed."""
        if len(failure.patches) < _RECIPE_MIN_PATCHES or failure.signature is None:
            return None
        patch_text = self._patch_text(turn, failure.patches)
        command = (
            failure.green_command or self._command_text(turn, failure.resolved_by)
        )[:200]
        body = "\n".join(
            part
            for part in (
                f"Failure: {failure.signature.signature}",
                f"Fixed by: {', '.join(turn.touched_paths[:12]) or 'unknown files'}",
                f"Verified by: {command or 'the test command of the turn'}",
                "",
                "Diff that made it pass:",
                patch_text,
            )
            if part is not None
        )
        vtype = _detect_verification_type(command)
        return self._event(
            turn,
            KIND_RECIPE,
            body,
            signature=failure.signature,
            parts=self._episode_parts(turn, "recipe", failure),
            test_command=command,
            paths=_merge_paths(turn.touched_paths, failure.signature.paths),
            phase=_episode_phase(turn, failure),
            verification_type=vtype,
        )

    # ------------------------------------------------------------- deadend --
    def _deadend(
        self, turn: AgentTurn, failure: _Failure
    ) -> Optional[KnowledgeEvent]:
        """Build the document of a change that did not fix the failure."""
        if not failure.patches or failure.signature is None:
            return None
        patch_text = self._patch_text(turn, failure.patches)
        paths = _patched_paths(patch_text)
        body = "\n".join(
            (
                f"Failure: {failure.signature.signature}",
                f"Attempted: {', '.join(paths[:12]) or 'unknown files'}",
                "Outcome: the same failure was still there afterwards.",
                "",
                "Change that did not fix it:",
                patch_text,
            )
        )
        return self._event(
            turn,
            KIND_DEADEND,
            body,
            signature=failure.signature,
            parts=self._episode_parts(turn, "deadend", failure),
            test_command=(
                failure.command or self._command_text(turn, failure.evidence)
            )[:200],
            paths=_merge_paths(paths, failure.signature.paths),
            phase=_episode_phase(turn, failure),
        )

    def _episode_parts(
        self, turn: AgentTurn, kind: str, failure: _Failure
    ) -> Tuple[str, ...]:
        """
        The fingerprint parts of one episode: what it is, where, of what.

        Scope belongs in the digest because the deduplication key does not carry
        it — without it, two repositories that hit the same normalized failure
        would compute the same fingerprint and the second one's episode would be
        dropped as a duplicate of the first.  The identity of the *first* patch
        belongs in it because it names this episode and never changes while the
        turn replays; the patches and failures that came after it do change, and
        a digest that covered them would publish one document per attempt.
        """
        parts: List[str] = [
            kind,
            failure.signature.signature_hash if failure.signature else "",
            turn.scope,
            failure.first_identity,
        ]
        return tuple(part for part in parts if part)

    # ------------------------------------------------------------ archive ---
    def _archive(self, turn: AgentTurn) -> Tuple[KnowledgeEvent, ...]:
        """Archive a compaction window as a full document for indexing."""
        if not self._archive_enabled or not turn.window_text.strip():
            return ()
        text = turn.window_text.strip()
        metadata = {
            "thread_id": turn.thread_id,
            "window_id": turn.window_id,
            "position": 0,
            "phase": turn.mode,
            "ttl_seconds": self._archive_ttl_seconds,
        }
        body = build_document_text(
            KIND_SESSION_ARCHIVE,
            text,
            date=_today(),
            thread_id=turn.thread_id,
            window_id=turn.window_id,
            position=0,
            agent=turn.agent,
            mode=turn.mode,
            phase=turn.mode,
        )
        return (
            KnowledgeEvent(
                kind=KIND_SESSION_ARCHIVE,
                fingerprint=fingerprint(
                    "session_archive",
                    turn.thread_id,
                    turn.window_id,
                    text[:200],
                ),
                scope=turn.scope,
                agent=turn.agent,
                mode=turn.mode,
                model=turn.model,
                thread_id=turn.thread_id,
                generation=turn.cache_generation,
                created_at=_now(),
                text=body,
                metadata=metadata,
            ),
        )

    # ------------------------------------------------------------- helpers --
    def _event(
        self,
        turn: AgentTurn,
        kind: str,
        body: str,
        *,
        signature: Optional[ErrorSignature],
        parts: Sequence[str],
        test_command: str = "",
        paths: Tuple[str, ...] = (),
        phase: str = "",
        edited_by: Optional[str] = None,
        verification_type: str = "",
        task_summary: str = "",
        modified_modules: Tuple[str, ...] = (),
    ) -> KnowledgeEvent:
        """Assemble one publishable event out of the parts."""
        digest = fingerprint(*parts)
        text = build_document_text(
            kind,
            body,
            date=_today(),
            signature=signature.signature if signature else "",
            signature_hash=signature.signature_hash if signature else "",
            paths=paths,
            thread_id=turn.thread_id,
            agent=turn.agent,
            mode=turn.mode,
            test_command=test_command,
            phase=phase,
            verification_type=verification_type,
            task_summary=task_summary,
            modified_modules=modified_modules,
        )
        metadata: Dict[str, Any] = {
            "paths": list(paths),
            "thread_id": turn.thread_id,
            "mode": turn.mode,
            "agent": turn.agent,
        }
        if phase:
            metadata["phase"] = phase
        if verification_type:
            metadata["verification_type"] = verification_type
        if task_summary:
            metadata["task_summary"] = task_summary
        if modified_modules:
            metadata["modified_modules"] = list(modified_modules)
        # A document built on a weak edit names its source, so a reader — or a
        # policy — can weigh it, or drop it, in one filter: the paths it
        # carries came off a shell command, not off a patch envelope.
        if edited_by:
            metadata["edited_by"] = edited_by
        if test_command:
            metadata["test_command"] = test_command
        return KnowledgeEvent(
            kind=kind,
            fingerprint=digest,
            scope=turn.scope,
            agent=turn.agent,
            mode=turn.mode,
            model=turn.model,
            thread_id=turn.thread_id,
            generation=turn.cache_generation,
            created_at=_now(),
            signature=signature.signature if signature else "",
            signature_hash=signature.signature_hash if signature else "",
            text=text,
            metadata=metadata,
        )

    # -------------------------------------------------------- task solution --
    def _task_solution(
        self,
        turn: AgentTurn,
        failures: List[_Failure],
        procedures: List[_Procedure],
    ) -> Optional[KnowledgeEvent]:
        """Build the document of an end-to-end task completion."""
        task_summary = (
            (turn.latest_user_text or "").strip().splitlines()[0][:200]
            if turn.latest_user_text
            else ""
        )
        if not task_summary:
            return None
        if any(not f.verified() for f in failures):
            return None
        patches = [e for e in turn.evidence if e.kind == EVIDENCE_PATCH]
        if not patches:
            return None
        patch_text = self._patch_text(
            turn,
            patches,
            budget=max(self._max_patch_chars, self._multifile_patch_budget),
        )
        if not patch_text.strip():
            return None
        paths = turn.touched_paths or _patched_paths(patch_text)
        if not paths:
            return None
        cmds = [_command_line(arg) for arg in _call_arguments(turn).values() if arg]
        body = "\n".join(
            part
            for part in (
                f"Task: {task_summary}",
                f"Modified modules: {', '.join(paths)}",
                f"Key commands: {', '.join(cmds[:3]) or 'none'}",
                "",
                "Solution diff:",
                patch_text,
            )
            if part
        )
        first_patch = patches[0]
        ident = first_patch.call_id or first_patch.event_id or ""
        parts = ("task_solution", turn.scope, ident, task_summary[:60])
        return self._event(
            turn,
            KIND_TASK_SOLUTION,
            body,
            signature=None,
            parts=parts,
            paths=paths,
            phase=turn.mode,
            task_summary=task_summary,
            modified_modules=paths,
        )

    # --------------------------------------------------------- tool recipes --
    def _tool_recipes(self, turn: AgentTurn) -> List[KnowledgeEvent]:
        """Build documents for successful non-trivial tool commands."""
        events: List[KnowledgeEvent] = []
        commands = _call_arguments(turn)
        seen_cmds = set()
        for evidence in turn.evidence:
            if evidence.kind != EVIDENCE_COMMAND or evidence.succeeded is not True:
                continue
            cmd = _command_line(commands.get(evidence.call_id) or "")
            if not cmd or cmd in seen_cmds:
                continue
            if not _is_nontrivial_tool_command(cmd):
                continue
            seen_cmds.add(cmd)
            paths = turn.touched_paths
            body = "\n".join(
                part
                for part in (
                    f"Tool command: {cmd}",
                    f"Context files: {', '.join(paths) or 'workspace'}",
                    f"Phase: {evidence.mode or turn.mode}",
                )
                if part
            )
            parts = ("tool_recipe", turn.scope, cmd[:80])
            events.append(
                self._event(
                    turn,
                    KIND_TOOL_RECIPE,
                    body,
                    signature=None,
                    parts=parts,
                    test_command=cmd,
                    paths=paths,
                    phase=evidence.mode or turn.mode,
                )
            )
        return events

    def _patch_text(
        self,
        turn: AgentTurn,
        patches: Sequence[PhaseEvidence],
        budget: Optional[int] = None,
    ) -> str:
        """Quote the patches of an episode, capped and honest about the cut.

        The envelope is what a reader needs, and a CLI release decides how it
        is carried — an ``apply_patch`` argument today, a here-document piped
        through ``exec_command`` yesterday — so the arguments are decoded first
        and quoted raw only when they hold no envelope at all.

        The budget is shared by every file the episode touched, and the cut
        is the part a reader must be able to see: source files are quoted
        before bookkeeping, every file that does not fit is named in a
        marker, and a file that fits only partly is cut at its own
        ``*** Update File`` header rather than in the middle of a hunk.  A
        document that says nothing about what it left out reads as complete,
        and a reader who applies a partial diff is a reader who applies half
        of a fix.

        Parameters
        ----------
        turn : AgentTurn
            The request's turn, with its evidence.
        patches : Sequence[PhaseEvidence]
            The patch evidence to quote.
        budget : int, optional
            The ceiling of the quote in characters; defaults to
            :attr:`self._max_patch_chars`.  A kind that carries more than one
            file names its own, because a whole-task change is not the same
            budget as a single failure's fix.
        """
        ceiling = int(budget) if budget else self._max_patch_chars
        arguments = _call_arguments(turn)
        sections: List[str] = []
        for item in patches:
            raw = arguments.get(item.call_id) or arguments.get(item.event_id) or ""
            if not raw.strip():
                continue
            bodies = patch_envelopes(raw) or [raw]
            for body in bodies:
                if not body.strip():
                    continue
                if _is_noise_patch(body):
                    # A lockfile or a build artifact is not knowledge: it
                    # changes on every dependency bump, quotes the version
                    # numbers of a hundred packages into a recipe, and a
                    # reader applying it applies nothing.  A patch that is
                    # all noise is dropped from the quote, not kept for the
                    # few real lines it may hide among the hashes.
                    continue
                # One envelope may carry several files, and the budget is
                # spent file by file: a section of a file is what is quoted
                # or named, never a mixed bag of half of two.
                sections.extend(_file_sections(body))
        # Source first, bookkeeping last, order of appearance inside each
        # class: when the budget runs out it should run out on the generated
        # file, not on the module the change is actually about.
        ordered = sorted(
            enumerate(sections),
            key=lambda pair: (0 if _is_source_patch(pair[1]) else 1, pair[0]),
        )
        quote: List[str] = []
        omitted: List[str] = []
        used = 0
        cut_note = False
        for _, section in ordered:
            if used + len(section) + 1 <= ceiling:
                quote.append(section)
                used += len(section) + 1
                continue
            if not quote:
                # The only file that got this far is what the document is
                # about: cut it at a file header, never in the middle of a
                # hunk, so the reader still sees whole changes.  Everything
                # behind it stays named in the marker — a file the budget
                # could not reach at all is still a file the document left
                # out.
                quote.append(_cut_patch_at_header(section, ceiling))
                used = ceiling
                cut_note = True
                omitted.extend(
                    _patched_paths(section) or ["(file without a header)"]
                )
                continue
            omitted.extend(_patched_paths(section) or ["(file without a header)"])
        parts = ["\n".join(quote)]
        if cut_note:
            parts.append(_TRUNCATED_BODY_NOTE)
        if omitted:
            omitted = list(_deduplicated(omitted))
            shown = ", ".join(omitted[:8])
            more = f" (+{len(omitted) - 8} more)" if len(omitted) > 8 else ""
            parts.append(f"{_TRUNCATED_NOTE_PREFIX} not quoted: {shown}{more} ...]")
        return "\n".join(parts)

    def _command_text(
        self, turn: AgentTurn, evidence: Optional[PhaseEvidence]
    ) -> str:
        """Return the command line an evidence item stands for."""
        if evidence is None:
            return ""
        arguments = _call_arguments(turn)
        raw = (
            arguments.get(evidence.call_id) or arguments.get(evidence.event_id) or ""
        )
        return _command_line(raw)


def _last_failing_command(failures: List["_Failure"]) -> str:
    """
    The command of the failure this turn has not closed.

    The *last* failure, not the first: a turn that fixed one test and then
    broke another is stuck on the second, and the recipe worth ranking first
    is the one about the command now going red.  A turn whose failures are all
    verified has nothing left to be stuck on and says so with an empty string.
    """
    for failure in reversed(list(failures or [])):
        if failure.verified():
            continue
        if failure.command:
            return str(failure.command)[:200]
    return ""


def _output_texts(turn: AgentTurn) -> Dict[str, str]:
    """Map ``call_id`` to the tool output of that call."""
    texts: Dict[str, str] = {}
    for item in turn.activity:
        if item.kind == "function_call_output" and item.call_id:
            texts[item.call_id] = item.text
    return texts


def _call_arguments(turn: AgentTurn) -> Dict[str, str]:
    """Map ``call_id`` and ``event_id`` to the arguments of that call."""
    arguments: Dict[str, str] = {}
    for item in turn.activity:
        if item.kind != "function_call":
            continue
        if item.call_id:
            arguments[item.call_id] = item.text
        if item.event_id:
            arguments.setdefault(item.event_id, item.text)
    return arguments


def _command_line(raw: str) -> str:
    """Read the command out of a tool call's JSON arguments."""
    if not raw:
        return ""
    text = raw.strip()
    if not text.startswith("{"):
        return text
    import json

    try:
        decoded = json.loads(text)
    except (TypeError, ValueError):
        return text
    if isinstance(decoded, dict):
        for key in ("cmd", "command", "input"):
            value = decoded.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return ""


def _same_failure(previous: _Failure, signature: Optional[ErrorSignature]) -> bool:
    """Whether a new failure is the one :attr:`_Failure` already describes."""
    if signature is None or previous.signature is None:
        return False
    return signature.signature_hash == previous.signature.signature_hash


def _deduplicated(lines: Iterable[str]) -> Tuple[str, ...]:
    """Keep the first of every equal line, in order."""
    seen: set = set()
    kept: List[str] = []
    for line in lines:
        if line in seen:
            continue
        seen.add(line)
        kept.append(line)
    return tuple(kept)


def _verification_scope(command: str) -> Optional[Tuple[str, ...]]:
    """Read an explicit scope, abstaining on shell syntax or unknown options."""
    if not command or re.search(r"[;&|<>$`\n\r*?]", command):
        return None
    try:
        tokens = shlex.split(_MODULE_LAUNCHER_RE.sub("", command))
    except ValueError:
        return None
    if not tokens:
        return None
    if tokens[0] != "pytest":
        # Other runners must match exactly, with no unrecognized options.
        if any(token.startswith("-") for token in tokens[1:]):
            return None
        return tuple(tokens)
    targets: List[str] = []
    for token in tokens[1:]:
        if re.fullmatch(r"-[qv]+", token) or token in (
            "-s",
            "--quiet",
            "--verbose",
            "--disable-warnings",
            "--no-header",
            "--no-summary",
        ):
            continue
        if token.startswith("-") or token.startswith("@"):
            return None
        targets.append(token)
    return ("pytest", *sorted(set(targets)))


def _verifies(failing: str, green: str) -> bool:
    """
    Whether a green run is the failing test, run again.

    A recipe is the strongest claim this layer makes — it says *this* change made
    *this* failure pass — and the escalation policy trusts it: a recipe scoring
    above the strong-recipe threshold is what keeps a looping model in place.  So
    "a command exited 0 afterwards" is not enough.  ``pytest -k 'not test_total'``,
    a different test file, and ``--collect-only`` all go green while proving
    nothing, and a recipe written from one of them is worse than no recipe at all.

    Parameters
    ----------
    failing : str
        Command whose output produced the failure.
    green : str
        Command that exited successfully after the fix.

    Returns
    -------
    bool
        ``True`` for equivalent explicit scopes.  Pytest targets (including node
        IDs and directories) may be reordered and reporting flags may differ.
        Selection flags, unknown options and shell wrappers are not proof, even
        if identical; no coverage of omitted tests is inferred from exit status.
    """
    left = _verification_scope(failing)
    right = _verification_scope(green)
    return left is not None and left == right


def _verified_patches(failures: Sequence[_Failure]) -> FrozenSet[str]:
    """
    Return the patches that a verified recipe already stands for.

    Parameters
    ----------
    failures : Sequence[_Failure]
        The turn's failure episodes, verified or not.

    Returns
    -------
    FrozenSet[str]
        Identities of the patches of every episode that a test run closed.
    """
    return frozenset(
        patch.call_id or patch.event_id or ""
        for failure in failures
        if failure.verified()
        for patch in failure.patches
    )


#: Files whose change is bookkeeping, not code: dependency locks and build
#: output.  They are the bulk of a "fixed the build" diff and none of its
#: meaning — a recipe quoted with them is a wall of hashes, and one quoted
#: without them is the fix.
_NOISE_FILENAMES = frozenset(
    {
        "package-lock.json",
        "poetry.lock",
        "piplock.json",
        "requirements.lock",
        "cargo.lock",
        "yarn.lock",
        "pnpm-lock.yaml",
        "bun.lockb",
        "composer.lock",
        "gemfile.lock",
        "go.sum",
        "pubspec.lock",
        "mix.lock",
        "flake.lock",
        "uv.lock",
    }
)
_NOISE_SUFFIXES = (".pyc", ".pyo", ".map", ".min.js", ".min.css")

#: A command that takes a file back to where it was before the turn: a
#: discard, not an edit.  The paths it names are the ones the agent has
#: decided against.
_REVERT_COMMAND = re.compile(
    r"""\b(?:
        git\s+(?:checkout\s+(?:--\s+)?|restore\s+|revert\s+(-?n)?\s+HEAD~?\d*\s+)
    )""",
    re.VERBOSE,
)


def turn_added_lines(turn: AgentTurn) -> Tuple[str, ...]:
    """
    The lines this turn's patches add, in order, deduplicated.

    The credit assignment asks one question of a document: did the turn do
    what the document says?  The doing is here — the lines the agent put into
    the code — and the document's side is the lines its own diff adds.  The
    two sets meeting is adoption; their not meeting, on a document that named
    the file the turn edited, is a document that was read and ignored.

    Every patch of the turn counts, verified or not: the verdict is read from
    what the agent actually changed, and a patch whose test never went green is
    still a change the agent chose to make.
    """
    arguments = _call_arguments(turn)
    lines: List[str] = []
    seen = set()
    for item in turn.evidence:
        if item.kind != EVIDENCE_PATCH:
            continue
        raw = arguments.get(item.call_id) or arguments.get(item.event_id) or ""
        for body in patch_envelopes(raw) or [raw]:
            for line in str(body).splitlines():
                if not line.startswith("+") or line.startswith("+++"):
                    continue
                text = line[1:].strip()
                if text and text not in seen:
                    seen.add(text)
                    lines.append(text)
    return tuple(lines)


def _is_noise_patch(body: str) -> bool:
    """Whether a patch body changes nothing but bookkeeping files."""
    paths = _patched_paths(body)
    if not paths:
        # No file header at all: a raw hunk.  Keep it — without a name there
        # is nothing to judge, and dropping nameless patches would drop the
        # heredoc edits a CLI without a patch tool is the only writer of.
        return False
    for path in paths:
        name = str(path).rsplit("/", 1)[-1].lower()
        if name not in _NOISE_FILENAMES and not name.endswith(_NOISE_SUFFIXES):
            return False
    return True


def _file_sections(body: str) -> List[str]:
    """Split an envelope into its per-file sections.

    The unit of a quote is a file: a budget that runs out spends what it has
    on whole file sections, and a file that does not fit is named, not half
    of two.  The envelope's own open and close lines ride with the first and
    the last section, so the sections joined back are the envelope, and a
    body that carries no file header at all is one section — a raw hunk has
    no file to split it by.
    """
    body = body.strip()
    headers = [match.start() for match in _PATCH_HEADER_RE.finditer(body)]
    if not headers:
        return [body]
    prefix = body[: headers[0]]
    sections: List[str] = []
    for index, start in enumerate(headers):
        end = headers[index + 1] if index + 1 < len(headers) else len(body)
        section = body[start:end]
        if index == 0:
            section = prefix + section
        if index == len(headers) - 1 and not section.endswith("\n"):
            section += "\n"
        sections.append(section)
    return [section.rstrip("\n") for section in sections if section.rstrip("\n")]


def _is_source_patch(body: str) -> bool:
    """Whether a patch body touches something other than bookkeeping.

    The order a budget is spent in is a quality decision: when not
    everything fits, generated and binary bookkeeping is what should fall
    off the quote, not the module the change is about.  A body whose files
    are all bookkeeping sorts last; anything else — a nameless hunk
    included — is treated as source.
    """
    paths = _patched_paths(body)
    if not paths:
        return True
    for path in paths:
        lowered = path.lower()
        if not any(marker in lowered for marker in _BOOKKEEPING_MARKERS):
            return True
    return False


def _cut_patch_at_header(body: str, ceiling: int) -> str:
    """Cut a patch at a file header, never in the middle of a hunk.

    Whole file sections either fit or are not shown: a reader who applies
    what they see applies a complete change to a complete file.  The two
    cases with no boundary to honour — a body of one file section, and a
    body whose first header does not even open — fall back to a hard cut at
    the ceiling, which is why the caller always appends the note: a partial
    document that says it is partial is the most an honest truncation gets.
    """
    if len(body) <= ceiling:
        return body
    headers = [m.start() for m in _PATCH_HEADER_RE.finditer(body)]
    if not headers or headers[0] > ceiling or len(headers) == 1:
        return body[:ceiling].rstrip("\n")
    cut = headers[0]
    for start in headers[1:]:
        if start <= ceiling:
            cut = start
        else:
            break
    return body[:cut].rstrip("\n")


def _reverted_paths(turn: AgentTurn) -> List[str]:
    """
    Files this turn changed and then took back.

    A revert is read in order, because only order makes it a revert.  A path
    is named by what put it back — a ``git checkout --`` / ``git restore`` /
    ``git revert HEAD`` command, or a later patch that deletes the very lines
    an earlier patch added.  A path touched only by the second kind is the
    agent's own undo, the one a recipe on screen is most likely to have
    caused; a path named by the first kind is a discard of whatever the turn
    did to it.  Both are the same signal to the credit assignment: the change
    was not kept.
    """
    arguments = _call_arguments(turn)
    patched: Dict[str, str] = {}
    reverts: List[str] = []
    for item in turn.activity:
        if item.kind != "function_call":
            continue
        raw = arguments.get(item.call_id) or arguments.get(item.event_id) or ""
        command = _command_line(raw)
        if _REVERT_COMMAND.search(command):
            for path in _paths_of(command):
                if patched.get(path) and path not in reverts:
                    reverts.append(path)
                elif path not in patched and path not in reverts:
                    # A discard of a file the turn never touched is still a
                    # statement about what the repository should look like:
                    # the agent restored it, and a recipe that changed it was
                    # not what it wanted.  Name it, so the label has a path
                    # to attach to.
                    reverts.append(path)
            continue
        for body in patch_envelopes(raw) or []:
            for path in _patched_paths(body):
                if path in patched:
                    # The file was patched again.  A second patch that undoes
                    # the first is a revert; one that extends it is work.
                    # The difference is in the lines: lines the first patch
                    # added and the second removes are an undo, and they are
                    # the only kind that is.
                    if _undoes(patched[path], body) and path not in reverts:
                        reverts.append(path)
                else:
                    patched[path] = body
    return reverts


def _paths_of(command: str) -> List[str]:
    """The paths a shell command names, whatever it is doing to them."""
    return [part for part in command.split() if "/" in part or "." in part]


def _added_lines(body: str) -> set:
    """Lines a patch adds, minus their ``+``."""
    return {
        line[1:].strip()
        for line in body.splitlines()
        if line.startswith("+") and not line.startswith("+++") and line[1:].strip()
    }


def _removed_lines(body: str) -> set:
    """Lines a patch removes, minus their ``-``."""
    return {
        line[1:].strip()
        for line in body.splitlines()
        if line.startswith("-") and not line.startswith("---") and line[1:].strip()
    }


def _undoes(first: str, second: str) -> bool:
    """
    Whether *second* takes back what *first* put in.

    The test is the lines, not the file: a patch that removes a line the
    first one added is undoing it, and a patch that adds a new line next to
    it is continuing it.  Measured against the added lines only, so a second
    patch that merely edits a line the first added is not a revert of it —
    it is the third attempt at the same fix, and the miner already has a
    place for that.
    """
    added = _added_lines(first)
    if not added:
        return False
    removed = _removed_lines(second)
    overlap = added & removed
    return bool(overlap) and len(overlap) >= max(1, len(added) // 2)


def _patched_paths(patch_text: str) -> Tuple[str, ...]:
    """Return the file paths one rendered patch touches, in order."""
    found = re.findall(
        r"^\*\*\* (?:(?:Update|Add|Delete) File|Move to): (.+)$",
        patch_text,
        re.MULTILINE,
    )
    return _deduplicated(found)


def _phase_of_items(turn: AgentTurn, items: Sequence[PhaseEvidence]) -> str:
    """Return the work phase a stretch of evidence happened in."""
    counted: Dict[str, int] = {}
    for item in items:
        if item.mode:
            counted[item.mode] = counted.get(item.mode, 0) + 1
    if not counted:
        return turn.mode
    best = max(counted.values())
    for item in reversed(items):
        if counted.get(item.mode, 0) == best:
            return item.mode
    return turn.mode


def _episode_phase(turn: AgentTurn, failure: _Failure) -> str:
    """
    Return the work phase one episode happened in.

    The mode routing resolved for the whole turn is not it: a turn that started
    by debugging, patched, and ended running tests produced its recipe while
    testing.  The phase is read from the episode's own evidence — the mode that
    names most of its items, the newest one breaking a tie — and falls back to
    the turn's mode when the episode names none, which is what an operator
    filters on when nothing was recorded.
    """
    items = [failure.evidence, *failure.patches, *failure.later_failures]
    if failure.resolved_by is not None:
        items.append(failure.resolved_by)
    return _phase_of_items(turn, items)


def _merge_paths(
    touched: Tuple[str, ...], mentioned: Tuple[str, ...], limit: int = 12
) -> Tuple[str, ...]:
    """
    Join patched paths with the files a failure named, without duplicates.

    A traceback names ``test_a.py`` where a patch names ``tests/test_a.py``;
    the longer form says more, so a bare name already covered by a patched
    path is dropped rather than listed twice.

    Parameters
    ----------
    touched : Tuple[str, ...]
        Paths the turn patched.
    mentioned : Tuple[str, ...]
        Paths the failure report named.
    limit : int
        Most paths to keep.

    Returns
    -------
    Tuple[str, ...]
        The merged paths.
    """
    merged: List[str] = []
    for path in touched:
        if path not in merged:
            merged.append(path)
    for path in mentioned:
        if not path or path in merged:
            continue
        if any(known.endswith(f"/{path}") for known in merged):
            continue
        merged.append(path)
    return tuple(merged[:limit])


def _today() -> datetime.date:
    """Return today, isolated for the tests."""
    return datetime.date.today()


def _now() -> float:
    """Return the current second, isolated for the tests."""
    return datetime.datetime.now(tz=datetime.timezone.utc).timestamp()


def _detect_verification_type(command: str) -> str:
    """Detect a unit test, compiler, linter, or script verification command.

    A command that is none of them answers ``""`` rather than a plausible
    default: the caller decides whether a green run verified a fix, and an
    unknown command classed as a test would credit every successful ``ls``
    with the meaning of a verification.
    """
    cmd = (command or "").strip().lower()
    if not cmd:
        return ""
    # Unit tests
    if any(
        k in cmd
        for k in (
            "pytest",
            "unittest",
            "jest",
            "mocha",
            "go test",
            "cargo test",
            "vitest",
            "npm test",
            "pytest-3",
            "nosetests",
        )
    ):
        return "unit_test"
    # Compilers / build tools
    if any(
        k in cmd
        for k in (
            "tsc",
            "gcc",
            "g++",
            "clang",
            "go build",
            "cargo build",
            "cargo check",
            "javac",
            "mvn compile",
            "make",
        )
    ):
        return "compiler"
    # Linters / type checkers
    if any(
        k in cmd
        for k in (
            "mypy",
            "pyright",
            "eslint",
            "ruff",
            "flake8",
            "pylint",
            "black --check",
            "prettier --check",
        )
    ):
        return "linter"
    # Custom scripts / shell commands
    if any(
        cmd.startswith(k)
        for k in ("python", "python3", "node", "bash", "sh", "curl", "./")
    ):
        return "custom_script"
    return ""


def _is_nontrivial_tool_command(cmd: str) -> bool:
    """Check for a build/test/tool command with arguments or a real CLI.

    A bare ``ls`` proves nothing; ``pytest -q tests/test_x.py`` does.
    """
    c = cmd.strip()
    first = c.split()[0].lower() if c.split() else ""
    if first in (
        "ls",
        "pwd",
        "cd",
        "echo",
        "cat",
        "mkdir",
        "rm",
        "cp",
        "mv",
        "sleep",
        "clear",
    ):
        return False
    if any(
        k in c.lower()
        for k in (
            "docker",
            "pytest",
            "npm",
            "yarn",
            "pnpm",
            "cargo",
            "go",
            "make",
            "tox",
            "ruff",
            "mypy",
            "mvn",
            "gradle",
        )
    ):
        return len(c.split()) > 1
    return bool("-" in c and len(c.split()) > 1)


# ------------------------------------------------------------------ bootstrap --
#: A commit subject that says a change is a repair, not a feature.  A
#: bootstrap that mines every commit mines the feature work too, and a corpus
#: of feature diffs teaches the ranker that adding code is what a fix is,
#: which is the opposite of what a fix is.
_FIX_SUBJECT = re.compile(
    r"""^(?i:
        (?:fix(?:es|ed)?|bugfix|hotfix|repair|correct(?:s|ed)?)\b
        |\bfix(?:es)?\s+for\b
        |\bbug\s*:?
        |\b(?:patch|update)\s+(?:for\s+)?(?:bug|error|issue)\b
        |\brevert\b
    )""",
    re.VERBOSE,
)

#: The most characters of a commit's patch quoted into a bootstrapped recipe.
#: The miner quotes 4000 of a turn's diff; a commit's is usually shorter and
#: sometimes a merge of several, and the ceiling is the same one the reader's
#: budget was tuned against.
_BOOTSTRAP_PATCH_CHARS = 4000


def mine_commit_fixes(
    repo_root: str,
    scope: str,
    limit: int = 50,
    since: Optional[str] = None,
) -> List[KnowledgeEvent]:
    """
    The recipes a repository already earned, mined from its own history.

    A cold deployment on its first project has neither a cross-repository
    prior — there are no other repositories to learn from — nor settled
    judgements of its own, because the proxy has not served the project a
    week.  The history the project already has is its own answer: a commit
    that fixes a named failure is a verified episode of exactly the shape the
    miner writes, and a knowledge base seeded from it is not empty on day one.

    The mining is deliberately narrow.  A commit is a repair only when its
    subject says so, and only the files it touches and the patch it carries
    become a recipe — the commit's body is the author's opinion of the fix,
    and a document that quotes it is quoting an opinion, not a fix.  A commit
    that changes nothing but a lockfile is a dependency bump, and a recipe
    whose diff is a wall of hashes is not a recipe.

    ``git`` must be on the path and *repo_root* must hold a repository;
    anything else returns an empty list, because a bootstrap that raises is a
    CLI that cannot start on a machine without the history it is bootstrapping
    from, and the layer's first rule is that a missing history is nothing, not
    an error.
    """
    if not repo_root or not re.match(r"^\w[\w.\-]*$", scope):
        return []
    command = [
        "git",
        "log",
        "--pretty=format:%H%x00%at%x00%s",
        "-n",
        str(max(1, int(limit))),
        "--name-only",
        "--no-merges",
    ]
    if since:
        command = command[:2] + ["--since", str(since)] + command[2:]
    # A fixed argv list and no shell, and the program is the repository's own
    # history: `git log` over the tree the layer bootstraps from.
    try:
        import subprocess  # nosec B404

        completed = subprocess.run(  # nosec B603
            command,
            cwd=str(repo_root),
            capture_output=True,
            text=True,
            timeout=30,
            check=True,
        )
    except Exception:
        return []

    events: List[KnowledgeEvent] = []
    commit: Optional[Dict[str, Any]] = None
    for line in (completed.stdout or "").splitlines():
        if not line.strip():
            continue
        line = line.strip()
        if "\x00" in line:
            if commit is not None:
                events.extend(_commit_events(commit, scope, repo_root))
            hash_, stamp, subject = line.split("\x00", 2)
            if not _FIX_SUBJECT.search(subject or ""):
                commit = None
                continue
            try:
                created = float(stamp)
            except (TypeError, ValueError):
                created = _now()
            commit = {
                "hash": hash_.strip(),
                "created_at": created,
                "subject": (subject or "")[:200],
                "paths": [],
            }
        elif commit is not None:
            commit["paths"].append(line)
    if commit is not None:
        events.extend(_commit_events(commit, scope, repo_root))
    return events


def _commit_events(
    commit: Dict[str, Any], scope: str, repo_root: str = ""
) -> List[KnowledgeEvent]:
    """The bootstrapped recipes of one fix commit, one per file it fixed."""
    paths = tuple(
        str(path)
        for path in commit.get("paths") or ()
        if str(path).strip() and not _is_noise_path(str(path))
    )
    if not paths:
        # A fix commit whose changes are all lockfiles is a dependency bump,
        # and a recipe is not the document of a dependency bump.
        return []
    subject = str(commit.get("subject") or "")
    signature = signature_of(subject)
    stamp = float(commit.get("created_at") or 0.0)
    date = (
        datetime.datetime.fromtimestamp(stamp, tz=datetime.timezone.utc).date()
        if stamp
        else _today()
    )
    events: List[KnowledgeEvent] = []
    for path in paths[:8]:
        patch = _commit_patch(str(commit.get("hash") or ""), path, repo_root)
        if not patch:
            patch = "(the commit's change to this file)"
        body = "\n".join(
            part
            for part in (
                f"Failure: {subject}",
                f"Fixed in {date.isoformat()} by commit {str(commit.get('hash') or '')[:12]}",
                "",
                "Change that fixed it:",
                patch[:_BOOTSTRAP_PATCH_CHARS],
            )
            if part is not None
        )
        digest = fingerprint("bootstrap", scope, str(commit.get("hash") or ""), path)
        text = build_document_text(
            KIND_RECIPE,
            body,
            date=date,
            signature=signature.signature if signature else "",
            signature_hash=signature.signature_hash if signature else "",
            paths=(path,),
            thread_id="",
            agent="git",
            mode="debug",
            test_command="",
            phase="implement",
            verification_type="",
        )
        events.append(
            KnowledgeEvent(
                kind=KIND_RECIPE,
                fingerprint=digest,
                scope=scope,
                agent="git",
                mode="debug",
                model="",
                thread_id="",
                generation=str(commit.get("hash") or ""),
                created_at=stamp or _now(),
                signature=signature.signature if signature else "",
                signature_hash=signature.signature_hash if signature else "",
                text=text,
                metadata={
                    "paths": [path],
                    "thread_id": "",
                    "mode": "debug",
                    "agent": "git",
                    "phase": "implement",
                    "bootstrap": True,
                },
            )
        )
    return events


def _commit_patch(commit_hash: str, path: str, repo_root: str = "") -> str:
    """The patch of one file in one commit; ``""`` when git will not show it."""
    if not commit_hash or not path:
        return ""
    # The same fixed argv list, for one file's patch.  B607 is the bare `git`:
    # resolved from PATH rather than by absolute path, which is what lets the
    # miner run in whatever checkout the router happens to be in.
    try:
        import subprocess  # nosec B404

        completed = subprocess.run(  # nosec B603 B607
            ["git", "show", "--format=", "-U3", commit_hash, "--", path],
            cwd=str(repo_root) or None,
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
    except Exception:
        return ""
    return str(completed.stdout or "").strip()


def _is_noise_path(path: str) -> bool:
    """Whether a changed file is bookkeeping rather than code."""
    name = str(path).rsplit("/", 1)[-1].lower()
    if name in _NOISE_FILENAMES or name.endswith(_NOISE_SUFFIXES):
        return True
    return bool(name.endswith((".pyc", ".pyo")))

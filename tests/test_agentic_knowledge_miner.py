"""
The episode miner: recipes, procedures, dead ends, loops and the archive.

The miner is stateless — it recomputes episodes from a turn's evidence and
deduplicates downstream — so a recipe is only mined from a failure, a change
and a green test; a dead end from the same failure after a change; a procedure
from a change a green run accepted with no failure in between; and a loop is a
count, not a document.  A compaction turn archives its window instead.
"""

import json
import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from agentic_knowledge_support import (
    FAILING,
    GREEN,
    _command,
    _command_output,
    _patch,
    base_items,
    codex_payload,
    compaction_payload,
    deadend_items,
    fix_then_procedure_items,
    heredoc_recipe_items,
    loop_items,
    procedure_items,
    recipe_items,
)

from llm_router_plugins.utils.knowledge.agentic_knowledge.adapters.codex import (
    CodexAgentAdapter,
)
from llm_router_plugins.utils.knowledge.agentic_knowledge.documents import (
    KIND_DEADEND,
    KIND_PLAYBOOK,
    KIND_RECIPE,
    KIND_SESSION_ARCHIVE,
    KIND_TASK_SOLUTION,
    KIND_TOOL_RECIPE,
    parse_document_text,
)
from llm_router_plugins.utils.knowledge.agentic_knowledge.miner import (
    EpisodeMiner,
    _detect_verification_type,
    _is_nontrivial_tool_command,
)


def mine(payload):
    return EpisodeMiner().mine(CodexAgentAdapter().parse(payload))


def test_recipe_is_mined_from_failure_patch_and_green_test():
    result = mine(codex_payload(recipe_items()))
    assert len(result.events) == 1
    event = result.events[0]
    assert event.kind == KIND_RECIPE
    assert event.fingerprint
    assert event.signature
    # The document carries a header a reader can read back.
    meta, body = parse_document_text(event.text)
    assert meta.kind == KIND_RECIPE
    assert "Diff that made it pass" in body


def test_deadend_is_mined_from_the_same_failure_after_a_patch():
    result = mine(codex_payload(deadend_items()))
    kinds = [event.kind for event in result.events]
    assert KIND_DEADEND in kinds
    deadend = next(event for event in result.events if event.kind == KIND_DEADEND)
    assert deadend.fingerprint


def test_a_loop_is_reported_not_published():
    result = mine(codex_payload(loop_items(failures=4)))
    assert result.loop_count == 4
    assert result.signature_hash
    # A pure loop is a signal, not a document.
    assert result.events == ()


def test_a_clean_turn_mines_nothing():
    payload = codex_payload(
        base_items()
        + [
            {
                "type": "function_call",
                "name": "exec_command",
                "call_id": "c",
                "id": "e",
                "arguments": json.dumps({"cmd": "pytest"}),
            },
            {
                "type": "function_call_output",
                "call_id": "c",
                "id": "o",
                "output": "Process exited with code 0\nOutput:\n1 passed",
            },
        ]
    )
    result = mine(payload)
    assert result.events == ()
    assert result.loop_count == 0


def test_a_change_its_tests_accepted_is_mined_as_a_procedure():
    result = mine(codex_payload(procedure_items(), mode="implement"))
    assert len(result.events) == 1
    event = result.events[0]
    assert event.kind == KIND_PLAYBOOK
    assert event.fingerprint
    # No failure happened, so nothing normalizes into a signature — and the
    # document still says what was changed and what proved it.
    assert event.signature_hash == ""
    assert event.metadata["test_command"] == "pytest tests/test_a.py"
    assert "src/export.py" in event.metadata["paths"]
    meta, body = parse_document_text(event.text)
    assert meta.kind == KIND_PLAYBOOK
    assert "Steps that worked" in body
    assert "fix the failing export test" in body


def test_a_procedure_records_the_phase_it_was_verified_in():
    result = mine(codex_payload(procedure_items(), mode="implement"))
    event = result.events[0]
    # The patch was written while implementing, the run that accepted it was a
    # test run; the episode's own evidence says which one closed it.
    assert event.metadata["phase"] == "test"


def test_a_verified_fix_is_a_recipe_and_not_also_a_procedure():
    kinds = [event.kind for event in mine(codex_payload(recipe_items())).events]
    assert kinds == [KIND_RECIPE]


def test_a_wider_green_run_records_the_change_it_accepted():
    # The second run proved a different scope than the one that failed, so no
    # fix is claimed — but a run accepted the later change, and that is a step
    # worth repeating even though nothing ever broke.
    result = mine(codex_payload(fix_then_procedure_items(), mode="debug"))
    kinds = [event.kind for event in result.events]
    assert kinds == [KIND_PLAYBOOK]
    procedure = result.events[0]
    assert "src/other.py" in procedure.metadata["paths"]
    assert procedure.metadata["test_command"] == "pytest tests/test_b.py"


def test_a_procedure_never_duplicates_the_recipe_that_covers_it():
    # A last, wider test run closes the failure and its later patch together,
    # so the recipe already carries that change; a second document for it
    # would spend the mode's budget saying the same thing twice.
    items = base_items() + [
        _command("c1", "e1", "pytest"),
        _command_output("c1", "o1", FAILING, code=1),
        _patch("p1", "pe1", ("src/a.py",)),
        _command("c2", "e2", "pytest"),
        _command_output("c2", "o2", GREEN, code=0),
        _patch("p3", "pe3", ("src/b.py",)),
        _command("c3", "e3", "pytest"),
        _command_output("c3", "o3", GREEN, code=0),
    ]
    kinds = [event.kind for event in mine(codex_payload(items, mode="debug")).events]
    assert kinds == [KIND_RECIPE]


def test_each_accepted_round_of_a_turn_is_its_own_procedure():
    result = mine(codex_payload(procedure_items(rounds=2), mode="implement"))
    procedures = [e for e in result.events if e.kind == KIND_PLAYBOOK]
    assert len(procedures) == 2
    assert len({event.fingerprint for event in procedures}) == 2


def test_a_procedure_fingerprint_survives_the_turn_replaying():
    first = mine(codex_payload(procedure_items(), mode="implement")).events
    second = mine(codex_payload(procedure_items(), mode="implement")).events
    assert [event.fingerprint for event in first] == [
        event.fingerprint for event in second
    ]


def test_a_change_no_test_run_accepted_is_not_recorded():
    items = base_items() + [_patch("p1", "pe", ("src/a.py",))]
    assert mine(codex_payload(items, mode="implement")).events == ()


def test_a_deadend_turn_records_no_procedure():
    kinds = [event.kind for event in mine(codex_payload(deadend_items())).events]
    assert KIND_PLAYBOOK not in kinds


def test_a_procedure_never_suppresses_an_escalation():
    # A procedure carries no signature, so it cannot be the "strong recipe"
    # that keeps a looping model in place; escalation reads recipes only.
    result = mine(codex_payload(procedure_items(), mode="implement"))
    event = result.events[0]
    meta, _ = parse_document_text(event.text)
    assert meta.signature_hash == ""


def test_repeated_history_yields_a_stable_fingerprint():
    payload = codex_payload(recipe_items())
    first = mine(payload).events
    second = mine(codex_payload(recipe_items())).events
    assert [event.fingerprint for event in first] == [
        event.fingerprint for event in second
    ]


def test_compaction_archives_the_full_window():
    result = mine(compaction_payload())
    assert len(result.events) == 1
    event = result.events[0]
    assert event.kind == KIND_SESSION_ARCHIVE
    assert event.metadata["position"] == 0
    assert event.metadata["thread_id"] == "thread-1"
    # The full conversation window is kept whole, not chunked into fragments.
    assert "fix the failing export test" in event.text
    assert "I refactored export.py and ran the tests." in event.text


def test_archive_can_be_disabled():
    miner = EpisodeMiner(archive_enabled=False)
    result = miner.mine(CodexAgentAdapter().parse(compaction_payload()))
    assert result.events == ()


def test_a_recipe_carries_the_phase_of_its_own_episode():
    """
    Routing decided `debug` for the turn; the recipe was made while testing.

    The phase is what a later request filters on, so it is the phase of the
    episode — the mode its evidence names — not the mode of the whole turn.
    """
    event = mine(codex_payload(recipe_items(), mode="debug")).events[0]
    assert event.mode == "debug"
    assert event.metadata["phase"] == "test"
    assert parse_document_text(event.text)[0].phase == "test"


def test_a_deadend_carries_the_phase_it_was_stuck_in():
    event = mine(codex_payload(deadend_items(), mode="debug")).events[0]
    assert event.metadata["phase"] == "debug"
    assert parse_document_text(event.text)[0].phase == "debug"


def test_an_archived_fragment_carries_the_mode_of_its_turn():
    result = mine(compaction_payload(mode="implement"))
    assert result.events
    for event in result.events:
        assert event.metadata["phase"] == "implement"


def test_recipe_is_mined_from_a_patch_piped_through_the_shell():
    """A current Codex CLI patches through ``exec_command``, naming no tool."""
    result = mine(codex_payload(heredoc_recipe_items()))
    kinds = [event.kind for event in result.events]
    assert kinds == [KIND_RECIPE]


def test_recipe_quotes_the_envelope_not_the_command_that_carried_it():
    result = mine(codex_payload(heredoc_recipe_items()))
    event = result.events[0]
    _, body = parse_document_text(event.text)
    assert "*** Begin Patch" in body
    assert "apply_patch <<'PATCH'" not in body
    assert '"cmd"' not in body


def test_a_python_module_invocation_verifies_the_recipe():
    """`python3 -m pytest` is a launcher; its `-m` does not narrow the suite."""
    command = "python3 -m pytest tests/test_a.py"
    result = mine(
        codex_payload(recipe_items(command=command, green_command=command))
    )
    kinds = [event.kind for event in result.events]
    assert kinds == [KIND_RECIPE]


def test_a_marker_filter_still_voids_the_recipe():
    command = "python3 -m pytest tests/test_a.py"
    result = mine(
        codex_payload(
            recipe_items(command=command, green_command=command + ' -m "not slow"')
        )
    )
    assert result.events == ()


@pytest.mark.parametrize(
    "command, green_command",
    [
        ("pytest tests/test_a.py tests/test_b.py", "pytest tests/test_a.py"),
        ("pytest tests/test_a.py tests/test_b.py", "pytest tests/test_b.py"),
        ("pytest tests/test_a.py", "pytest tests/test_a.py::test_other"),
        ("pytest tests/test_a.py", "pytest tests/test_a.py.bak"),
        ("pytest tests/test_a.py", "pytest other/tests/test_a.py"),
        ("pytest tests/unit tests/integration", "pytest tests/unit"),
        ("pytest tests/test_a.py", "pytest tests/test_a.py -knot_test_x"),
        ("pytest tests/test_a.py", "pytest tests/test_a.py -mfast"),
        (
            "pytest tests/test_a.py",
            "pytest tests/test_a.py --deselect=tests/test_a.py::test_x",
        ),
        (
            "pytest tests/test_a.py",
            "pytest tests/test_a.py --ignore=tests/test_a.py",
        ),
        ("pytest tests/test_a.py", "pytest tests/test_a.py --ignore-glob='*a.py'"),
        ("pytest tests/test_a.py", "pytest tests/test_a.py --lf"),
        ("pytest tests/test_a.py", "pytest tests/test_a.py --collect-only"),
        ("pytest tests/test_a.py", "pytest tests/test_a.py || true"),
        ("pytest tests/test_a.py", "pytest tests/test_a.py --setup-plan"),
        ("pytest tests/test_a.py", "pytest tests/test_a.py --help"),
        ("pytest tests/test_a.py -k test_x", "pytest tests/test_a.py -k test_x"),
        ("pytest tests/test_a.py", "pytest tests/test_a.py --unknown-selection"),
    ],
)
def test_narrowed_or_unproven_green_scope_does_not_verify(command, green_command):
    result = mine(
        codex_payload(recipe_items(command=command, green_command=green_command))
    )
    assert not any(event.kind == KIND_RECIPE for event in result.events)


@pytest.mark.parametrize(
    "green_command",
    [
        "pytest tests/test_a.py tests/test_b.py",
        "pytest -q tests/test_b.py tests/test_a.py",
        "python3 -m pytest tests/test_a.py tests/test_b.py",
    ],
)
def test_equivalent_green_scope_verifies_all_original_files(green_command):
    result = mine(
        codex_payload(
            recipe_items(
                command="pytest tests/test_a.py tests/test_b.py",
                green_command=green_command,
            )
        )
    )
    assert [event.kind for event in result.events] == [KIND_RECIPE]


def test_narrowing_beyond_command_display_limit_does_not_verify():
    command = "pytest " + " ".join(
        f"tests/test_original_{index}.py" for index in range(12)
    )
    result = mine(
        codex_payload(
            recipe_items(command=command, green_command=command + " -knot_test_x")
        )
    )
    assert result.events == ()


@pytest.mark.parametrize("second_path", ["src/a.py", "src/success.py"])
def test_deadend_freezes_failed_attempt_before_successful_patch(second_path):
    items = deadend_items()
    before = mine(codex_payload(items))
    original = next(event for event in before.events if event.kind == KIND_DEADEND)
    second_patch = (
        "*** Begin Patch\n"
        f"*** Update File: {second_path}\n"
        "@@\n-x = 2\n+x = 3\n"
        "*** End Patch"
    )
    items += [
        {
            "type": "function_call",
            "name": "apply_patch",
            "call_id": "p2",
            "id": "pe2",
            "arguments": second_patch,
        },
        {
            "type": "function_call",
            "name": "exec_command",
            "call_id": "c3",
            "id": "e3",
            "arguments": json.dumps({"cmd": "pytest tests/test_a.py"}),
        },
        {
            "type": "function_call_output",
            "call_id": "c3",
            "id": "o3",
            "output": "Process exited with code 0\nOutput:\n1 passed",
        },
    ]
    result = mine(codex_payload(items))
    deadends = [event for event in result.events if event.kind == KIND_DEADEND]
    recipes = [event for event in result.events if event.kind == KIND_RECIPE]
    assert len(deadends) == len(recipes) == 1
    assert "+x = 2" in deadends[0].text
    assert "+x = 3" not in deadends[0].text
    assert deadends[0].fingerprint == original.fingerprint
    assert deadends[0].text == original.text
    assert deadends[0].metadata == original.metadata
    assert "+x = 2" in recipes[0].text
    assert "+x = 3" in recipes[0].text


def test_pending_patch_is_not_part_of_an_earlier_deadend():
    pending_patch = (
        "*** Begin Patch\n"
        "*** Update File: src/a.py\n"
        "@@\n-x = 2\n+x = 3\n"
        "*** End Patch"
    )
    items = deadend_items() + [
        {
            "type": "function_call",
            "name": "apply_patch",
            "call_id": "p2",
            "id": "pe2",
            "arguments": pending_patch,
        }
    ]
    result = mine(codex_payload(items))
    assert [event.kind for event in result.events] == [KIND_DEADEND]
    assert "+x = 2" in result.events[0].text
    assert "+x = 3" not in result.events[0].text


def test_each_failed_attempt_has_its_own_deadend():
    items = deadend_items() + [
        _patch("p2", "pe2", ("src/second.py",)),
        _command("c3", "e3"),
        _command_output("c3", "o3", FAILING),
    ]
    result = mine(codex_payload(items))
    deadends = [event for event in result.events if event.kind == KIND_DEADEND]
    assert len(deadends) == 2
    assert deadends[0].fingerprint != deadends[1].fingerprint
    assert "src/second.py" not in deadends[0].text
    assert "*** Update File: src/a.py" not in deadends[1].text
    assert "*** Update File: src/second.py" in deadends[1].text
    assert result.loop_count == 3


def test_interleaved_failure_keeps_attempts_separate():
    other_failure = "FAILED tests/test_b.py::test_y - ValueError: invalid input"
    items = base_items() + [
        _command("c1", "e1"),
        _command_output("c1", "o1", FAILING),
        _patch("p1", "pe1"),
        _command("cb", "eb", "pytest tests/test_b.py"),
        _command_output("cb", "ob", other_failure),
        _patch("pb", "peb", ("src/b.py",)),
        _command("c2", "e2"),
        _command_output("c2", "o2", FAILING),
    ]
    result = mine(codex_payload(items))
    deadends = [event for event in result.events if event.kind == KIND_DEADEND]
    assert len(deadends) == 1
    assert "*** Update File: src/a.py" in deadends[0].text
    assert "src/b.py" not in deadends[0].text


def test_repeated_failure_revokes_green_without_duplicate_attempts():
    items = recipe_items() + [
        _command("c3", "e3"),
        _command_output("c3", "o3", FAILING),
        _command("c4", "e4"),
        _command_output("c4", "o4", FAILING),
    ]
    result = mine(codex_payload(items))
    assert [event.kind for event in result.events] == [KIND_DEADEND]
    assert result.loop_count == 3


# -------------------------------------------------- 1.2 diagnostics --
def _diag(result, name):
    return dict(result.diagnostics).get(name, 0)


def test_diagnostics_read_an_empty_turn_as_no_failure_not_no_patch():
    """1.2: a turn with commands but no test failure is `no_failure`, not
    `no_patch` — today the two look identical, and an empty knowledge base
    could not say which one it was."""
    result = mine(
        codex_payload(
            loop_items(failures=0)
            if False
            else base_items()
            + [
                __import__("agentic_knowledge_support")._command("c1", "e1"),
                __import__("agentic_knowledge_support")._command_output(
                    "c1", "o1", "ok", code=0
                ),
            ]
        )
    )
    assert _diag(result, "no_failure") == 1
    assert _diag(result, "no_patch") == 0
    assert _diag(result, "published") == 0


def test_diagnostics_read_a_failure_without_a_patch_as_no_patch():
    """1.2: a failure the turn never changed anything for is `no_patch`."""
    items = base_items() + [
        __import__("agentic_knowledge_support")._command("c1", "e1"),
        __import__("agentic_knowledge_support")._command_output(
            "c1", "o1", FAILING, code=1
        ),
    ]
    result = mine(codex_payload(items))
    assert _diag(result, "no_patch") == 1
    assert _diag(result, "no_failure") == 0


def test_diagnostics_count_a_change_that_was_never_rerun():
    """1.2: a failure the agent patched but never re-ran is `not_verified` —
    the change is unproven, and neither a recipe nor a dead end can be read
    from it.  A dead end (the same failure again) is a different outcome and
    is not counted here."""
    items = base_items() + [
        _command("c1", "e1"),
        _command_output("c1", "o1", FAILING, code=1),
        _patch("p1", "pe"),
    ]
    result = mine(codex_payload(items))
    assert _diag(result, "not_verified") == 1
    assert _diag(result, "published") == 0


def test_diagnostics_count_published_documents():
    result = mine(codex_payload(recipe_items()))
    assert _diag(result, "published") == 1


# ------------------------------------------- 1.1 shell edits (weak) --
def test_a_shell_write_that_tests_green_is_a_playbook():
    """1.1: a CLI without a patch tool edits through ``cat >``; with no signal
    for that, a turn that only did that mined nothing at all.  The write is a
    weak edit, and a weak edit may write a playbook."""
    from agentic_knowledge_support import exec_edit_playbook_items

    result = mine(codex_payload(exec_edit_playbook_items(), mode="implement"))
    kinds = [event.kind for event in result.events]
    assert kinds == [KIND_PLAYBOOK], kinds
    event = result.events[0]
    assert "src/export.py" in event.text
    # the reader can tell a weak-sourced document from an envelope one
    assert event.metadata.get("edited_by") == "exec"


def test_a_shell_write_never_closes_a_recipe():
    """1.1: a weak edit is not proof anything was fixed.  A failure, a shell
    write and a green run must not become a recipe — that claim needs an
    envelope — and the stretch is owned by the recipe path, so nothing is
    written."""
    from agentic_knowledge_support import exec_edit_after_failure_items

    result = mine(codex_payload(exec_edit_after_failure_items()))
    kinds = [event.kind for event in result.events]
    assert KIND_RECIPE not in kinds, kinds


def test_a_shell_write_with_no_test_run_writes_nothing():
    """A change nobody ran is an intention; the green run stays the only
    thing that turns one into a document, weak edit or not."""
    from agentic_knowledge_support import _shell_write

    result = mine(
        codex_payload(
            base_items() + [_shell_write("w1", "we1", "src/export.py")],
            mode="implement",
        )
    )
    assert result.events == ()


def test_an_envelope_still_writes_a_recipe_alongside():
    """The strong path is untouched: an envelope over the same shape still
    produces the recipe, with no weak marker on it."""
    result = mine(codex_payload(recipe_items()))
    assert [event.kind for event in result.events] == [KIND_RECIPE]
    assert "edited_by" not in result.events[0].metadata


# ------------------------------------------------------------ verification --


@pytest.mark.parametrize(
    ("command", "expected"),
    [
        ("pytest tests/test_a.py", "unit_test"),
        ("npx jest --ci", "unit_test"),
        ("go test ./pkg/...", "unit_test"),
        ("tsc --noEmit", "compiler"),
        ("cargo check", "compiler"),
        ("gcc -o out main.c", "compiler"),
        ("ruff check src", "linter"),
        ("mypy .", "linter"),
        ("eslint --fix src", "linter"),
        ("python verify.py", "custom_script"),
        ("bash ./deploy.sh", "custom_script"),
        ("curl -sf http://localhost:8000/health", "custom_script"),
        ("./scripts/verify.sh", "custom_script"),
    ],
)
def test_verification_type_is_recognised(command, expected):
    assert _detect_verification_type(command) == expected


@pytest.mark.parametrize(
    "command",
    ["", "   ", "ls -la", "cd src", "echo done", "cat src/a.py"],
)
def test_a_command_that_is_no_verification_is_unrecognised(command):
    """An unknown command is not a test wearing another name."""
    assert _detect_verification_type(command) == ""


def test_a_successful_verification_counts_beyond_the_test_mode():
    """A green compiler, linter or test run verifies; an unknown command does not.

    The old rule credited only a green run of the formal test command, so a fix
    proven by ``tsc`` or ``ruff`` was lost.  A green run of any recognised
    verification closes the episode; a green run of an unrecognised command —
    the same ``command`` evidence shape, an empty mode and all — still does not.
    """
    from dataclasses import replace

    from llm_router_plugins.utils.routing.agentic_routing.codex.phase import (
        EVIDENCE_COMMAND,
        EVIDENCE_PATCH,
        PhaseEvidence,
    )

    miner = EpisodeMiner()
    # The turn supplies the command lines the verifier reads back by call id.
    turn = CodexAgentAdapter().parse(
        codex_payload(
            base_items()
            + [
                _command("build", "eb", "tsc --noEmit"),
                _command("check", "ec", "ruff check src"),
                _command("list", "el", "ls -la"),
            ]
        )
    )

    def green(call_id: str) -> PhaseEvidence:
        return PhaseEvidence(
            mode="",
            kind=EVIDENCE_COMMAND,
            reason="verification command",
            call_id=call_id,
            completed=True,
            succeeded=True,
        )

    assert miner._is_successful_verification(green("build"), turn) is True
    assert miner._is_successful_verification(green("check"), turn) is True
    # A green run of a command that is no verification does not close anything.
    assert miner._is_successful_verification(green("list"), turn) is False
    # The formal test mode verifies whatever its command line says.
    test_green = PhaseEvidence(
        mode="test",
        kind=EVIDENCE_COMMAND,
        reason="pytest",
        call_id="build",
        completed=True,
        succeeded=True,
    )
    assert miner._is_successful_verification(test_green, turn) is True
    # Not succeeded, or not a command at all, is never a verification.
    assert (
        miner._is_successful_verification(replace(test_green, succeeded=False), turn)
        is False
    )
    assert (
        miner._is_successful_verification(
            replace(test_green, kind=EVIDENCE_PATCH), turn
        )
        is False
    )


# ------------------------------------------------- new knowledge kinds ------


def test_task_solution_is_mined_when_enabled_and_the_task_verified():
    """An enabled miner keeps the whole task, not only the one fix."""
    miner = EpisodeMiner(task_solutions_enabled=True)
    result = miner.mine(CodexAgentAdapter().parse(codex_payload(recipe_items())))
    kinds = [event.kind for event in result.events]
    assert KIND_RECIPE in kinds
    task = next(event for event in result.events if event.kind == KIND_TASK_SOLUTION)
    meta, body = parse_document_text(task.text)
    assert meta.kind == KIND_TASK_SOLUTION
    assert "Solution diff:" in body
    assert meta.modified_modules == ("src/export.py",)


def test_task_solution_is_off_by_default_and_needs_a_verified_task():
    """The extra document is opt-in, and an unverified task stays unproven."""
    result = EpisodeMiner().mine(
        CodexAgentAdapter().parse(codex_payload(recipe_items()))
    )
    assert all(event.kind != KIND_TASK_SOLUTION for event in result.events)

    miner = EpisodeMiner(task_solutions_enabled=True)
    # A dead end: the failure never went green, so there is no solution yet.
    result = miner.mine(CodexAgentAdapter().parse(codex_payload(deadend_items())))
    assert all(event.kind != KIND_TASK_SOLUTION for event in result.events)


def _tool_recipe_commands(events):
    import re

    commands = set()
    for event in events:
        match = re.search(r"Tool command: (.+)", event.text)
        if match:
            commands.add(match.group(1).strip())
    return commands


def test_tool_recipe_is_mined_for_nontrivial_commands_when_enabled():
    miner = EpisodeMiner(tool_recipes_enabled=True)
    items = base_items() + [
        _command("c1", "e1", "cargo build --release"),
        _command_output("c1", "o1", "Compiling", code=0),
        _command("c2", "e2", "pytest"),
        _command_output("c2", "o2", "1 passed", code=0),
        _command("c3", "e3", "ls -la"),
        _command_output("c3", "o3", "total 0", code=0),
    ]
    result = miner.mine(CodexAgentAdapter().parse(codex_payload(items)))
    recipes = [e for e in result.events if e.kind == KIND_TOOL_RECIPE]
    commands = _tool_recipe_commands(recipes)
    # A non-trivial verified command is kept.
    assert "cargo build --release" in commands
    # A bare test command and a shell listing are not recipes on their own.
    assert "pytest" not in commands
    assert "ls -la" not in commands


def test_tool_recipes_are_off_by_default():
    miner = EpisodeMiner()
    items = base_items() + [
        _command("c1", "e1", "cargo build --release"),
        _command_output("c1", "o1", "Compiling", code=0),
    ]
    result = miner.mine(CodexAgentAdapter().parse(codex_payload(items)))
    assert all(event.kind != KIND_TOOL_RECIPE for event in result.events)


def test_nontrivial_tool_command_recognition():
    assert _is_nontrivial_tool_command("docker compose run --rm web pytest")
    assert _is_nontrivial_tool_command("cargo build --release")
    assert _is_nontrivial_tool_command("pytest -m 'not integration'")
    # Plain shell noise is not a tool recipe.
    assert not _is_nontrivial_tool_command("ls -la")
    assert not _is_nontrivial_tool_command("echo hi")
    assert not _is_nontrivial_tool_command("sleep 5")


# --------------------------------------------------------------- bootstrap --
def _git(tmp_path, *commands):
    import shlex
    import subprocess

    for command in commands:
        subprocess.run(
            shlex.split(command),
            cwd=str(tmp_path),
            capture_output=True,
            check=True,
        )


def test_turn_added_lines_reads_the_plus_lines_of_the_turns_patches():
    """The side of the adoption comparison that the miner can only read now.

    Every patch of the turn counts, deduplicated, and a patch that removes
    lines changes nothing the document could have said: the ``+`` side of a
    diff is the only side a later turn can be credited with repeating.
    """
    from llm_router_plugins.utils.knowledge.agentic_knowledge.miner import (
        turn_added_lines,
    )

    items = base_items() + [
        _command("c1", "e1"),
        _command_output("c1", "o1", FAILING, code=1),
        _patch("p1", "pe1", paths=("src/a.py",)),
        _command("c2", "e2"),
        _command_output("c2", "o2", GREEN, code=0),
    ]
    lines = turn_added_lines(CodexAgentAdapter().parse(codex_payload(items)))
    assert "x = 2" in lines
    assert lines.index("x = 2") == list(lines).index("x = 2")
    assert len(lines) == len(set(lines))


def test_a_revert_is_a_change_the_turn_took_back():
    """``git checkout --`` after a patch is a negative verdict with a path."""
    from llm_router_plugins.utils.knowledge.agentic_knowledge.miner import (
        _reverted_paths,
    )

    items = base_items() + [
        _command("c1", "e1"),
        _command_output("c1", "o1", FAILING, code=1),
        _patch("p1", "pe1", paths=("src/a.py",)),
        _command("c2", "e2", "git checkout -- src/a.py"),
        _command_output("c2", "o2", "", code=0),
    ]
    turn = CodexAgentAdapter().parse(codex_payload(items))
    assert _reverted_paths(turn) == ["src/a.py"]


def test_a_commit_history_is_bootstrapped_into_recipes_per_fixed_file(tmp_path):
    """A repository's fix commits are verified episodes of the miner's own shape.

    A cold deployment has no labels of its own yet, and the history it
    already has is the closest thing to them: a commit whose subject says it
    fixed something is mined into one recipe per file it touched, with the
    patch quoted and the subject as the signature, and re-running the mining
    is a no-op, because the fingerprint is the commit and the path.
    """
    from llm_router_plugins.utils.knowledge.agentic_knowledge.miner import (
        mine_commit_fixes,
    )

    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "git init -q")
    _git(repo, "git config user.email test@example.com")
    _git(repo, "git config user.name Test")
    (repo / "src").mkdir()
    (repo / "src" / "a.py").write_text("value = 1\n")
    _git(repo, "git add src/a.py")
    _git(repo, "git commit -q -m 'add a'")
    (repo / "package-lock.json").write_text("{}\n")
    _git(repo, "git add package-lock.json")
    _git(repo, "git commit -q -m 'bump deps'")
    (repo / "src" / "a.py").write_text("value = 2\n")
    _git(repo, "git add src/a.py")
    _git(repo, "git commit -q -m 'fix: the crash in a.py'")

    events = mine_commit_fixes(str(repo), "webapp")
    assert len(events) == 1
    event = events[0]
    assert event.kind == "recipe"
    assert event.scope == "webapp"
    assert event.metadata["paths"] == ["src/a.py"]
    assert event.metadata["bootstrap"] is True
    assert "fix: the crash in a.py" in event.text
    assert "value = 2" in event.text
    # A commit that only bumped the lockfile is a dependency, not a fix, and
    # a recipe is not the document of a dependency bump.
    lock_only = [e for e in events if "package-lock.json" in e.metadata["paths"]]
    assert not lock_only
    # The mining is stable: the fingerprint is the commit and the file, so a
    # second run is the same document, not a duplicate of it.
    again = mine_commit_fixes(str(repo), "webapp")
    assert [e.fingerprint for e in again] == [e.fingerprint for e in events]


def test_a_bootstrap_without_a_repository_is_nothing_not_an_error(tmp_path):
    """The first rule of the layer: a missing history is nothing, not a crash."""
    from llm_router_plugins.utils.knowledge.agentic_knowledge.miner import (
        mine_commit_fixes,
    )

    assert mine_commit_fixes(str(tmp_path / "absent"), "webapp") == []
    assert mine_commit_fixes(str(tmp_path), "not a scope!") == []

"""
The vocabulary of a value read from a configuration file or an environment.

A deployment states a setting in one of two places — a key in a JSON config, or
a variable in the process's environment — and the two arrive in different
shapes: a JSON ``true``, an environment ``"yes"``, a count that is the string
``"900"``, a fraction written ``0.008``.  Every layer that reads settings
therefore has to answer the same three questions, and each answered them for
itself:

* what counts as a boolean,
* what counts as a whole number,
* what counts as a fraction.

Written down per layer, the answers drifted.  The boolean word table appeared in
five places across four modules; "an integer limit" was written twice, once
truncating ``1.9`` to ``1`` and once refusing it; and the two ``fraction``
validators disagreed on whether ``1.0`` is allowed, one taking ``[0, 1]`` and the
other ``[0, 1)``.  This module is the one place the answers are written.

Every function takes a *label* — the dotted path of the setting
(``settings.memory.ttl_seconds``) or the name of the variable
(``LLM_ROUTER_ROUTING_SEMANTIC_AGENTIC_CODEX_MEMORY_TTL_SECONDS``) — so that the
``ValueError`` names the setting an operator has to edit rather than the function
that noticed.  Every function raises ``ValueError``, and none of them guesses: a
setting that is silently coerced is a setting the operator wrote as one thing and
the code read as another, with nothing left to compare afterwards.

What is deliberately **not** here:

* a **decoder** — a function that reads a value out of a Redis reply and returns
  a default instead of raising, because a routing path must never fail on a
  malformed reply (:func:`codex.state._whole` and its neighbours);
* an **override lookup** — a function that answers ``None`` for an unset variable
  so the caller can tell "not stated" from "stated as zero"
  (:func:`routing.common.env_int` and its siblings).

Neither is a validator.  One is told that failing is not an option; the other is
asked a question the environment answers with an absence.
"""

import math
from typing import Any, Optional, Tuple

#: The words an operator writes for "on" in a config file or a run script.
BOOLEAN_TRUE_VALUES: Tuple[str, ...] = ("1", "true", "yes", "on")

#: The words an operator writes for "off", the same four turned down.
BOOLEAN_FALSE_VALUES: Tuple[str, ...] = ("0", "false", "no", "off")


def parse_boolean(value: Any) -> Optional[bool]:
    """
    Read a boolean out of *value*, or ``None`` when it is not one.

    Parameters
    ----------
    value : Any
        A ``bool``, or a string in either word table above in any case.

    Returns
    -------
    bool or None
        ``True`` for a member of :data:`BOOLEAN_TRUE_VALUES`, ``False`` for a
        member of :data:`BOOLEAN_FALSE_VALUES`, ``None`` for anything else.

    Notes
    -----
    Only a ``bool`` and a ``str`` are read.  A number is not: ``str(1)`` is
    ``"1"``, so reading numbers here would take ``1`` for ``True`` and refuse
    ``2``, which is a rule about neither of them.
    """
    if isinstance(value, bool):
        return value
    if not isinstance(value, str):
        return None
    lowered = value.strip().lower()
    if lowered in BOOLEAN_TRUE_VALUES:
        return True
    if lowered in BOOLEAN_FALSE_VALUES:
        return False
    return None


def boolean(value: Any, label: str) -> bool:
    """
    Read a boolean setting, refusing a value that is not one.

    An unrecognized word is an error rather than ``False``: an operator who
    writes ``"ture"`` has said the setting is on, and reading it as off turns a
    typo into a feature that silently stops working.
    """
    parsed = parse_boolean(value)
    if parsed is None:
        raise ValueError(f"{label} must be a boolean, got {value!r}")
    return parsed


def number(value: Any, label: str) -> float:
    """
    Coerce *value* to a real number.

    A ``bool`` is refused on its own account.  ``True`` is an ``int`` in Python,
    so without this a config that says ``rerank_results: true`` reads as the
    number ``1`` and every rate derived from it is off by a factor of one.
    """
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a number, got {value!r}")
    try:
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a number, got {value!r}") from exc


def integer(value: Any, label: str) -> int:
    """
    Coerce *value* to a whole number.

    A number arriving from the environment is a string, so a digit string is a
    legitimate value here.  A value that is not whole is an error rather than a
    truncation: ``1.9`` read as ``1`` quietly halves the budget it names, which
    is the one failure a count cannot report afterwards.
    """
    if isinstance(value, bool):
        raise ValueError(f"{label} must be an integer, got {value!r}")
    if isinstance(value, str):
        try:
            value = float(value.strip())
        except ValueError as exc:
            raise ValueError(f"{label} must be an integer, got {value!r}") from exc
    if not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be an integer, got {value!r}")
    whole = float(value)
    if not math.isfinite(whole) or whole != int(whole):
        raise ValueError(f"{label} must be an integer, got {value!r}")
    return int(whole)


def positive(value: Any, label: str) -> int:
    """Read a strictly positive integer — a count of one is the smallest real one."""
    count = integer(value, label)
    if count < 1:
        raise ValueError(f"{label} must be a positive integer, got {value!r}")
    return count


def positive_number(value: Any, label: str) -> float:
    """
    Read a strictly positive real number.

    Separate from :func:`positive` because a duration is not a count: reading
    ``1.5`` seconds as an integer quietly makes it ``1``, and a deliberate
    ``0.5`` makes it ``0`` and then an error, so the sub-second budgets a
    request path actually wants would be the one thing refused.
    """
    parsed = number(value, label)
    if parsed <= 0:
        raise ValueError(f"{label} must be a positive number, got {value!r}")
    return parsed


def non_negative(value: Any, label: str) -> int:
    """
    Read an integer that may be zero.

    Zero is a setting here rather than a missing one: a retry count, a window and
    a history size all mean something when the operator turns them off.
    """
    count = integer(value, label)
    if count < 0:
        raise ValueError(f"{label} must not be negative, got {value!r}")
    return count


def fraction(value: Any, label: str) -> float:
    """
    Read a real number in ``[0, 1]``.

    The interval is closed at both ends because a threshold is read against a
    score that reaches its own bound: ``1.0`` says "always" and ``0.0`` says
    "never", and a deployment that means one of them should say it with a number
    instead of having the validator refuse the honest value.
    """
    parsed = number(value, label)
    if not math.isfinite(parsed) or not 0.0 <= parsed <= 1.0:
        raise ValueError(f"{label} must be in [0, 1], got {value!r}")
    return parsed

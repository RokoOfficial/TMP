"""Minimal OPENROKO V6.1 control-flow compiler for the TMP predictor experiment.

This is an experimental, deliberately small grammar for the symbols defined by
the project owner. It validates and executes one control pass; the infinity
marker declares recurrence but never creates an unbounded loop by itself.
"""
from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Callable, Mapping, MutableMapping, Any


class OpenRokoSyntaxError(ValueError):
    """Raised when an OPENROKO control program is malformed."""


@dataclass(frozen=True)
class Action:
    state_operation: str
    calls: tuple[str, ...]


@dataclass(frozen=True)
class Program:
    actions: tuple[Action, ...]
    result_name: str
    recurrent: bool


@dataclass(frozen=True)
class ExecutionResult:
    value: Any
    trace: tuple[tuple[str, tuple[str, ...]], ...]


_STATE_RE = re.compile(r"^\(([A-Z][A-Z0-9_]*)\)⁰$")
_CALL_RE = re.compile(r"^\^([A-Z][A-Z0-9_]*)$")
_RESULT_RE = re.compile(r"^Ω ([A-Z][A-Z0-9_]*)$")


def compile_program(source: str) -> Program:
    """Compile the supported OPENROKO V6.1 subset into validated actions.

    Grammar (one outer BOX in v0.1):
      ∅ OPENROKO V6.1
      [
        (STATE_NAME)⁰
        ^CALL_NAME
        ≠
        ...
        Ω RESULT_NAME
      ]
      ∞

    Each ≠ closes exactly one action. ∞ marks a recurrent architecture, while
    execution remains one-pass unless a caller explicitly schedules another
    pass. Nested boxes, branches, and implicit loop conditions are not yet
    part of this grammar.
    """
    if not isinstance(source, str):
        raise OpenRokoSyntaxError("program source must be text")

    lines = [line.strip() for line in source.splitlines() if line.strip()]
    if len(lines) < 5 or lines[0] != "∅ OPENROKO V6.1":
        raise OpenRokoSyntaxError("missing OPENROKO V6.1 header")
    if lines[1] != "[":
        raise OpenRokoSyntaxError("program must open one BOX with '['")
    if lines[-2] != "]" or lines[-1] != "∞":
        raise OpenRokoSyntaxError("program must close BOX and declare ∞ recurrence")

    actions: list[Action] = []
    active_state: str | None = None
    active_calls: list[str] = []
    result_name: str | None = None

    for line in lines[2:-2]:
        if result_name is not None:
            raise OpenRokoSyntaxError("Ω must be the final instruction inside BOX")

        state_match = _STATE_RE.fullmatch(line)
        if state_match:
            if active_state is not None:
                raise OpenRokoSyntaxError("previous action must end with ≠")
            active_state = state_match.group(1)
            active_calls = []
            continue

        call_match = _CALL_RE.fullmatch(line)
        if call_match:
            if active_state is None:
                raise OpenRokoSyntaxError("^CALL requires an active state operation")
            active_calls.append(call_match.group(1))
            continue

        if line == "≠":
            if active_state is None or not active_calls:
                raise OpenRokoSyntaxError("≠ must close a state operation with at least one CALL")
            actions.append(Action(active_state, tuple(active_calls)))
            active_state = None
            active_calls = []
            continue

        result_match = _RESULT_RE.fullmatch(line)
        if result_match:
            if active_state is not None:
                raise OpenRokoSyntaxError("finish the active action with ≠ before Ω")
            if not actions:
                raise OpenRokoSyntaxError("Ω requires at least one completed action")
            result_name = result_match.group(1)
            continue

        raise OpenRokoSyntaxError(f"unrecognized instruction: {line}")

    if active_state is not None:
        raise OpenRokoSyntaxError("last action is missing ≠")
    if result_name is None:
        raise OpenRokoSyntaxError("missing final Ω RESULT")

    return Program(tuple(actions), result_name, recurrent=True)


def execute_program(
    program: Program,
    context: MutableMapping[str, Any],
    state_operations: Mapping[str, Callable[[MutableMapping[str, Any]], None]],
    calls: Mapping[str, Callable[[MutableMapping[str, Any]], None]],
) -> ExecutionResult:
    """Execute exactly one validated pass using explicitly registered handlers."""
    trace: list[tuple[str, tuple[str, ...]]] = []

    for action in program.actions:
        if action.state_operation not in state_operations:
            raise KeyError(f"unregistered state operation: {action.state_operation}")
        state_operations[action.state_operation](context)

        for call_name in action.calls:
            if call_name not in calls:
                raise KeyError(f"unregistered CALL: {call_name}")
            calls[call_name](context)

        trace.append((action.state_operation, action.calls))

    if program.result_name not in context:
        raise KeyError(f"Ω result was not produced: {program.result_name}")

    return ExecutionResult(context[program.result_name], tuple(trace))


PREDICTOR_CONTROL_PROGRAM = """∅ OPENROKO V6.1
[
(STATE)⁰
^BIND_STATE
≠
(CANDIDATES)⁰
^BIND_CANDIDATES
^PREDICT
^PLAN
^GATE
≠
(DECISION)⁰
^EMIT
≠
Ω RESULT
]
∞
"""

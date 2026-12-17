"""Paired natural-language vs OPENROKO V6.1 evaluation protocol.

Static profiling is runnable in CI. Model-quality measurements require the
same externally supplied model runner and tokenizer for both prompt variants.
This module intentionally does not invent model results or assume an API.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any, Callable, Iterable, Mapping

from openroko_dsl import compile_program


@dataclass(frozen=True)
class Case:
    case_id: str
    natural_language: str
    state_and_calls: tuple[tuple[str, tuple[str, ...]], ...]
    result_name: str

    def openroko(self) -> str:
        lines = ["∅ OPENROKO V6.1", "["]
        for state, calls in self.state_and_calls:
            lines.append(f"({state})⁰")
            lines.extend(f"^{call}" for call in calls)
            lines.append("≠")
        lines.extend((f"Ω {self.result_name}", "]", "∞"))
        return "\n".join(lines)

    def expected(self) -> dict[str, Any]:
        return {
            "actions": [
                {"state": state, "calls": list(calls)}
                for state, calls in self.state_and_calls
            ],
            "box_count": 1,
            "recurrent": True,
            "result": self.result_name,
        }


CASES = (
    Case("routing_basic",
         "Begin the STATE operation, call BIND_STATE, then close that action. "
         "Begin CANDIDATES, call BIND_CANDIDATES and PLAN, then close it. "
         "Return RESULT as the final result.",
         (("STATE", ("BIND_STATE",)),
          ("CANDIDATES", ("BIND_CANDIDATES", "PLAN"))), "RESULT"),
    Case("predict_and_gate",
         "For STATE, call BIND_STATE followed by PREDICT. End the action. "
         "For DECISION, call GATE and then EMIT. End the action and return RESULT.",
         (("STATE", ("BIND_STATE", "PREDICT")),
          ("DECISION", ("GATE", "EMIT"))), "RESULT"),
    Case("three_stage_plan",
         "In STATE call LOAD_CONTEXT. In CANDIDATES call ENUMERATE then SCORE. "
         "In DECISION call SELECT then EMIT. Each group is a separate completed "
         "action. The final result is PLAN_RESULT.",
         (("STATE", ("LOAD_CONTEXT",)),
          ("CANDIDATES", ("ENUMERATE", "SCORE")),
          ("DECISION", ("SELECT", "EMIT"))), "PLAN_RESULT"),
    Case("fallback_path",
         "Start STATE and call READ_STATE. Then start UNCERTAINTY and call "
         "ESTIMATE_SPREAD followed by CHECK_THRESHOLD. Finally start DECISION "
         "and call PRESERVE_BASELINE then EMIT. Return SAFE_RESULT.",
         (("STATE", ("READ_STATE",)),
          ("UNCERTAINTY", ("ESTIMATE_SPREAD", "CHECK_THRESHOLD")),
          ("DECISION", ("PRESERVE_BASELINE", "EMIT"))), "SAFE_RESULT"),
    Case("feedback_cycle",
         "Start OBSERVATION and call CAPTURE_OUTCOME. Start LEARNING and call "
         "UPDATE_TRANSITIONS then UPDATE_METRICS. Start REPORT and call "
         "EMIT_SUMMARY. Return CYCLE_RESULT.",
         (("OBSERVATION", ("CAPTURE_OUTCOME",)),
          ("LEARNING", ("UPDATE_TRANSITIONS", "UPDATE_METRICS")),
          ("REPORT", ("EMIT_SUMMARY",))), "CYCLE_RESULT"),
    Case("validation_sequence",
         "Start INPUT and call VALIDATE_SCHEMA. Start EXECUTION and call RUN_TASK "
         "then CAPTURE_TRACE. Start VERIFICATION and call CHECK_INVARIANTS. "
         "Return VALIDATION_RESULT.",
         (("INPUT", ("VALIDATE_SCHEMA",)),
          ("EXECUTION", ("RUN_TASK", "CAPTURE_TRACE")),
          ("VERIFICATION", ("CHECK_INVARIANTS",))), "VALIDATION_RESULT"),
    Case("two_candidate_compare",
         "In STATE call READ_LATENT_STATE. In CANDIDATES call PREDICT_A, then "
         "PREDICT_B, then COMPARE_GOAL_DISTANCE. In DECISION call SELECT_MINIMUM. "
         "Return CHOSEN_ACTION.",
         (("STATE", ("READ_LATENT_STATE",)),
          ("CANDIDATES", ("PREDICT_A", "PREDICT_B", "COMPARE_GOAL_DISTANCE")),
          ("DECISION", ("SELECT_MINIMUM",))), "CHOSEN_ACTION"),
    Case("guarded_execution",
         "For INPUT call PARSE_REQUEST. For POLICY call CHECK_PERMISSION and "
         "CHECK_EVIDENCE. For EXECUTION call RUN_IF_AUTHORIZED. For OUTPUT call "
         "VERIFY_RESULT. Return FINAL_OUTPUT.",
         (("INPUT", ("PARSE_REQUEST",)),
          ("POLICY", ("CHECK_PERMISSION", "CHECK_EVIDENCE")),
          ("EXECUTION", ("RUN_IF_AUTHORIZED",)),
          ("OUTPUT", ("VERIFY_RESULT",))), "FINAL_OUTPUT"),
)


SHARED_INSTRUCTION = """You are evaluating a control-flow instruction. Interpret the
provided task and return ONLY valid JSON with this exact schema:
{"actions":[{"state":"UPPERCASE_NAME","calls":["UPPERCASE_CALL"]}],"box_count":1,"recurrent":true,"result":"UPPERCASE_NAME"}.
The task may be natural language or OPENROKO V6.1. Shared OPENROKO legend:
[] encloses a BOX; (NAME)⁰ begins a named state operation; ^NAME invokes a
registered CALL; ≠ ends the current action before the next action begins;
Ω NAME declares the final result; ∅ OPENROKO V6.1 is the language header;
∞ declares a recurrent architecture but does not request unbounded execution.
Preserve action order, CALL order, and action boundaries. Do not invent, omit,
merge, or reorder operations. The result field is the declared final result name.
"""


def make_tiktoken_counter(model_name: str) -> Callable[[str], int]:
    """Return a model-specific token counter; requires the optional tiktoken package."""
    try:
        import tiktoken
    except ImportError as exc:
        raise RuntimeError("install tiktoken to measure model-specific token counts") from exc
    encoding = tiktoken.encoding_for_model(model_name)
    return lambda text: len(encoding.encode(text))


def build_prompt(case: Case, representation: str) -> str:
    if representation == "natural_language":
        payload = "Use exactly one enclosing BOX and declare the architecture recurrent. " + case.natural_language
    elif representation == "openroko":
        payload = case.openroko()
    else:
        raise ValueError(f"unknown representation: {representation}")
    return SHARED_INSTRUCTION + "\nTASK:\n" + payload


def parse_structured_output(output: str) -> dict[str, Any]:
    """Parse strict JSON model output; markdown fences are intentionally rejected."""
    value = json.loads(output)
    if not isinstance(value, dict) or set(value) != {"actions", "box_count", "recurrent", "result"}:
        raise ValueError("output must contain exactly actions, box_count, recurrent, and result")
    if (
        not isinstance(value["actions"], list)
        or not isinstance(value["result"], str)
        or value["box_count"] != 1
        or not isinstance(value["recurrent"], bool)
    ):
        raise ValueError("invalid output field types")
    normalized = []
    for action in value["actions"]:
        if not isinstance(action, dict) or set(action) != {"state", "calls"}:
            raise ValueError("each action must contain exactly state and calls")
        if not isinstance(action["state"], str) or not isinstance(action["calls"], list):
            raise ValueError("invalid action field types")
        if not all(isinstance(call, str) for call in action["calls"]):
            raise ValueError("calls must be a list of strings")
        normalized.append({"state": action["state"], "calls": action["calls"]})
    return {
        "actions": normalized,
        "box_count": value["box_count"],
        "recurrent": value["recurrent"],
        "result": value["result"],
    }


def static_profile(cases: Iterable[Case] = CASES,
                   tokenizer: Callable[[str], int] | None = None) -> dict[str, Any]:
    """Compare prompt size and DSL validity without pretending this is model inference."""
    rows = []
    for case in cases:
        row: dict[str, Any] = {"case_id": case.case_id}
        for mode in ("natural_language", "openroko"):
            prompt = build_prompt(case, mode)
            row[mode] = {
                "characters": len(prompt),
                "utf8_bytes": len(prompt.encode("utf-8")),
                "whitespace_words": len(prompt.split()),
                "token_count": tokenizer(prompt) if tokenizer else None,
            }
        compiled = compile_program(case.openroko())
        compiled_shape = {
            "actions": [
                {"state": action.state_operation, "calls": list(action.calls)}
                for action in compiled.actions
            ],
            "box_count": 1,
            "recurrent": compiled.recurrent,
            "result": compiled.result_name,
        }
        row["dsl_matches_annotation"] = compiled_shape == case.expected()
        rows.append(row)

    totals = {}
    for mode in ("natural_language", "openroko"):
        totals[mode] = {
            metric: sum(row[mode][metric] for row in rows)
            for metric in ("characters", "utf8_bytes", "whitespace_words")
        }
        token_values = [row[mode]["token_count"] for row in rows]
        totals[mode]["token_count"] = (
            sum(token_values) if all(value is not None for value in token_values) else None
        )

    return {
        "benchmark": "paired_natural_language_vs_openroko_static_profile",
        "cases": len(rows),
        "tokenizer_supplied": tokenizer is not None,
        "totals": totals,
        "all_dsl_annotations_valid": all(row["dsl_matches_annotation"] for row in rows),
        "rows": rows,
        "limitations": [
            "Whitespace word counts are not model token counts.",
            "Static size and parser validity do not measure model comprehension.",
            "No model inference, latency, or reasoning-quality claim is made here.",
        ],
    }


def run_model_trials(
    model_runner: Callable[[str], str],
    tokenizer: Callable[[str], int] | None = None,
    cases: Iterable[Case] = CASES,
    repetitions: int = 3,
    model_label: str | None = None,
    decoding_config: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Run paired prompts through one caller-supplied model.

    The caller must bind the same model/version, system settings, decoding
    parameters, and output budget for both variants. Alternate order per
    repetition to reduce simple order effects. model_runner returns raw text.
    """
    if repetitions < 1:
        raise ValueError("repetitions must be >= 1")
    cases = tuple(cases)

    results = []
    for repetition in range(repetitions):
        for case_index, case in enumerate(cases):
            modes = ("natural_language", "openroko")
            if (repetition + case_index) % 2:
                modes = tuple(reversed(modes))
            for mode in modes:
                prompt = build_prompt(case, mode)
                started = time.perf_counter()
                raw = model_runner(prompt)
                elapsed_ms = (time.perf_counter() - started) * 1000.0
                try:
                    parsed = parse_structured_output(raw)
                    valid_json = True
                    exact_match = parsed == case.expected()
                    error = None
                except (ValueError, TypeError, json.JSONDecodeError) as exc:
                    valid_json = False
                    exact_match = False
                    error = str(exc)
                results.append({
                    "case_id": case.case_id,
                    "repetition": repetition,
                    "representation": mode,
                    "latency_ms": elapsed_ms,
                    "prompt_tokens": tokenizer(prompt) if tokenizer else None,
                    "output_tokens": tokenizer(raw) if tokenizer else None,
                    "valid_json": valid_json,
                    "exact_match": exact_match,
                    "error": error,
                    "raw_output": raw,
                })

    summary = {}
    for mode in ("natural_language", "openroko"):
        subset = [row for row in results if row["representation"] == mode]
        summary[mode] = {
            "trials": len(subset),
            "valid_json_rate": sum(row["valid_json"] for row in subset) / len(subset),
            "exact_match_rate": sum(row["exact_match"] for row in subset) / len(subset),
            "mean_latency_ms": sum(row["latency_ms"] for row in subset) / len(subset),
            "mean_prompt_tokens": (
                sum(row["prompt_tokens"] for row in subset) / len(subset)
                if all(row["prompt_tokens"] is not None for row in subset) else None
            ),
        }
    by_key = {
        (row["case_id"], row["repetition"], row["representation"]): row
        for row in results
    }
    paired = []
    for case in cases:
        for repetition in range(repetitions):
            natural = by_key[(case.case_id, repetition, "natural_language")]
            symbolic = by_key[(case.case_id, repetition, "openroko")]
            pair = {
                "case_id": case.case_id,
                "repetition": repetition,
                "openroko_minus_natural_exact_match": (
                    int(symbolic["exact_match"]) - int(natural["exact_match"])
                ),
                "openroko_over_natural_latency_ratio": (
                    symbolic["latency_ms"] / natural["latency_ms"]
                    if natural["latency_ms"] > 0 else None
                ),
            }
            if natural["prompt_tokens"] is not None and symbolic["prompt_tokens"] is not None:
                pair["openroko_minus_natural_prompt_tokens"] = (
                    symbolic["prompt_tokens"] - natural["prompt_tokens"]
                )
            paired.append(pair)

    latency_ratios = [
        pair["openroko_over_natural_latency_ratio"]
        for pair in paired
        if pair["openroko_over_natural_latency_ratio"] is not None
    ]
    token_deltas = [
        pair["openroko_minus_natural_prompt_tokens"]
        for pair in paired
        if "openroko_minus_natural_prompt_tokens" in pair
    ]
    paired_summary = {
        "openroko_exact_match_wins": sum(
            pair["openroko_minus_natural_exact_match"] > 0 for pair in paired
        ),
        "ties": sum(
            pair["openroko_minus_natural_exact_match"] == 0 for pair in paired
        ),
        "natural_language_exact_match_wins": sum(
            pair["openroko_minus_natural_exact_match"] < 0 for pair in paired
        ),
        "mean_openroko_over_natural_latency_ratio": (
            sum(latency_ratios) / len(latency_ratios) if latency_ratios else None
        ),
        "mean_openroko_minus_natural_prompt_tokens": (
            sum(token_deltas) / len(token_deltas) if token_deltas else None
        ),
    }

    return {
        "benchmark": "paired_natural_language_vs_openroko_model_trials",
        "repetitions": repetitions,
        "cases": len(cases),
        "model_label": model_label,
        "decoding_config": dict(decoding_config) if decoding_config is not None else None,
        "tokenizer_supplied": tokenizer is not None,
        "summary": summary,
        "paired_summary": paired_summary,
        "paired_results": paired,
        "results": results,
        "protocol_warning": (
            "Comparability depends on model_runner using the exact same model/version, "
            "system prompt, decoding settings, context budget, and output schema."
        ),
    }


if __name__ == "__main__":
    print(json.dumps(static_profile(), indent=2, ensure_ascii=False))

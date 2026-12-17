"""Deterministic A/B/C/D benchmark for TMP routing, JEPA-inspired prediction, and OPENROKO control.

This isolated harness evaluates the decision boundary, not the full legacy
TMP + Motor11 stack. The original snapshot lacks utils/helpers.py and data
JSON files required by legacy embedding/transformer imports.
"""
from __future__ import annotations

import json
import time
from statistics import mean

from predictor import CandidatePlanner, TransitionPredictor
from tmp_adapter import TMPPredictionAdapter
from openroko_dsl import (
    PREDICTOR_CONTROL_PROGRAM,
    compile_program,
    execute_program,
)

ACTIONS = ("code", "texto", "web")
DELTAS = {"code": (1.0, 0.0), "texto": (0.0, 1.0), "web": (-1.0, 0.0)}


def add(a, b):
    return tuple(x + y for x, y in zip(a, b))


def distance(a, b):
    return sum((x - y) ** 2 for x, y in zip(a, b)) ** 0.5


def make_predictor():
    model = TransitionPredictor()
    # Training transitions are disjoint from benchmark task states.
    for action, delta in DELTAS.items():
        for i in range(5):
            state = (10.0 + i, -10.0 - i)
            model.observe(state, action, add(state, delta))
    return model


def make_tasks(count=60):
    tasks = []
    for i in range(count):
        target = ACTIONS[i % len(ACTIONS)]
        start = (float(i + 1), float((i % 7) - 3))
        goal = add(start, DELTAS[target])
        # Deliberately noisy semantic hint to test whether prediction adds value.
        category = ACTIONS[(i // 2 + 1) % len(ACTIONS)]
        tasks.append({"id": i, "state": start, "goal": goal, "category": category})
    return tasks


def baseline_rank(task):
    # TMP decision shape: semantic signal nudges A_t, G_t normalizes, Top-1 picks.
    attention = {action: 1.0 / len(ACTIONS) for action in ACTIONS}
    attention[task["category"]] += 0.20
    total = sum(attention.values())
    routing = {key: value / total for key, value in attention.items()}
    return sorted(ACTIONS, key=lambda action: (-routing[action], action))[0]


def score_policy(name, tasks, choose):
    successes, correct, regrets, latencies, errors = 0, 0, [], [], []
    for task in tasks:
        started = time.perf_counter()
        selected, predicted = choose(task)
        latencies.append((time.perf_counter() - started) * 1000.0)
        actual = {
            action: distance(add(task["state"], DELTAS[action]), task["goal"])
            for action in ACTIONS
        }
        oracle = min(ACTIONS, key=lambda action: (actual[action], action))
        successes += int(actual[selected] <= 1e-9)
        correct += int(selected == oracle)
        regrets.append(actual[selected] - actual[oracle])
        if predicted is not None:
            errors.extend(
                distance(predicted[action], add(task["state"], DELTAS[action]))
                for action in ACTIONS
            )
    return {
        "policy": name,
        "tasks": len(tasks),
        "success_rate": successes / len(tasks),
        "top1_oracle_accuracy": correct / len(tasks),
        "mean_routing_regret": mean(regrets),
        "mean_decision_latency_ms": mean(latencies),
        "mean_prediction_error_l2": mean(errors) if errors else None,
    }


def run_benchmark():
    tasks = make_tasks()
    model = make_predictor()
    planner = CandidatePlanner(model)
    adapter = TMPPredictionAdapter(model, min_observations=2)

    def choose_a(task):
        return baseline_rank(task), None

    def choose_b(task):
        ranked = planner.rank(task["state"], task["goal"], ACTIONS)
        predictions = {item.action: item.predicted_state for item in ranked}
        return ranked[0].action, predictions

    c_decisions = []
    d_decisions = []

    def choose_c(task):
        original = tuple((action, 1.0 / len(ACTIONS)) for action in ACTIONS)
        result = adapter.rank(task["state"], task["goal"], original)
        if result.applied:
            predictions = {
                item.action: item.predicted_state
                for item in planner.rank(task["state"], task["goal"], ACTIONS)
            }
            selected = result.candidates[0][0]
            c_decisions.append(selected)
            return selected, predictions
        selected = baseline_rank(task)
        c_decisions.append(selected)
        return selected, None

    # Compile once: the same OPENROKO program orchestrates every held-out task.
    openroko_program = compile_program(PREDICTOR_CONTROL_PROGRAM)

    def choose_d(task):
        context = {"task": task}

        def bind_state(ctx):
            ctx["state"] = ctx["task"]["state"]

        def bind_candidates(ctx):
            ctx["candidate_names"] = ACTIONS
            ctx["original_candidates"] = tuple(
                (action, 1.0 / len(ACTIONS)) for action in ACTIONS
            )

        def bind_decision(ctx):
            ctx["decision_phase"] = "ready_to_emit"

        def predict(ctx):
            ctx["predicted_ranking"] = planner.rank(
                ctx["state"], ctx["task"]["goal"], ctx["candidate_names"]
            )

        def plan(ctx):
            ctx["plan"] = tuple(item.action for item in ctx["predicted_ranking"])

        def gate(ctx):
            guarded = adapter.rank(
                ctx["state"], ctx["task"]["goal"], ctx["original_candidates"]
            )
            if guarded.applied:
                ctx["selected"] = guarded.candidates[0][0]
                ctx["predictions"] = {
                    item.action: item.predicted_state
                    for item in ctx["predicted_ranking"]
                }
            else:
                ctx["selected"] = baseline_rank(ctx["task"])
                ctx["predictions"] = None

        def emit(ctx):
            ctx["RESULT"] = (ctx["selected"], ctx["predictions"])

        execution = execute_program(
            openroko_program,
            context,
            state_operations={
                "STATE": bind_state,
                "CANDIDATES": bind_candidates,
                "DECISION": bind_decision,
            },
            calls={
                "BIND_STATE": bind_state,
                "BIND_CANDIDATES": bind_candidates,
                "PREDICT": predict,
                "PLAN": plan,
                "GATE": gate,
                "EMIT": emit,
            },
        )
        selected, predicted = execution.value
        d_decisions.append(selected)
        return selected, predicted

    results = [
        score_policy("A_TMP_baseline", tasks, choose_a),
        score_policy("B_predictor_advisory", tasks, choose_b),
        score_policy("C_predictor_with_fallback", tasks, choose_c),
        score_policy("D_openroko_symbolic_control", tasks, choose_d),
    ]

    # Cold-start gate: no evidence for one authorized candidate -> preserve order.
    cold_model = TransitionPredictor()
    for action, delta in DELTAS.items():
        if action != "web":
            for i in range(2):
                state = (float(i), 0.0)
                cold_model.observe(state, action, add(state, delta))
    cold_adapter = TMPPredictionAdapter(cold_model, min_observations=2)
    cold_original = (("code", 0.5), ("texto", 0.3), ("web", 0.2))
    cold_result = cold_adapter.rank((0.0, 0.0), (1.0, 0.0), cold_original)

    # Stress regime: code's transition depends on state sign. A single global
    # mean delta is misspecified; the training set is balanced across signs.
    stress_model = TransitionPredictor()
    for i in range(5):
        positive = (10.0 + i, -10.0)
        negative = (-10.0 - i, -10.0)
        stress_model.observe(positive, "code", add(positive, (3.0, 0.0)))
        stress_model.observe(negative, "code", add(negative, (-1.0, 0.0)))
        for action, delta in (("texto", (0.0, 1.0)), ("web", (2.0, 0.0))):
            stress_model.observe(positive, action, add(positive, delta))
            stress_model.observe(negative, action, add(negative, delta))
    stress_state = (2.0, 0.0)
    stress_goal = (5.0, 0.0)
    stress_actions = ("code", "texto", "web")
    stress_ranked = CandidatePlanner(stress_model).rank(
        stress_state, stress_goal, stress_actions
    )
    stress_prediction = stress_ranked[0].action
    stress_adapter = TMPPredictionAdapter(stress_model, min_observations=2)
    stress_candidates = tuple((action, 1.0 / len(stress_actions)) for action in stress_actions)
    stress_guarded = stress_adapter.rank(stress_state, stress_goal, stress_candidates)
    stress_baseline = "code"  # semantic category identifies the state-conditioned expert
    stress_c_prediction = (
        stress_guarded.candidates[0][0]
        if stress_guarded.applied
        else stress_baseline
    )
    true_next = {
        "code": add(stress_state, (3.0, 0.0)),
        "texto": add(stress_state, (0.0, 1.0)),
        "web": add(stress_state, (2.0, 0.0)),
    }
    stress_oracle = min(
        stress_actions,
        key=lambda action: (distance(true_next[action], stress_goal), action),
    )
    stress = {
        "scenario": "state_dependent_transition",
        "training": "balanced positive/negative state signs; test state has positive x",
        "baseline_selected": stress_baseline,
        "predictor_selected": stress_prediction,
        "guarded_predictor_selected": stress_c_prediction,
        "fallback_applied": not stress_guarded.applied,
        "oracle_action": stress_oracle,
        "baseline_success": distance(true_next[stress_baseline], stress_goal) <= 1e-9,
        "predictor_success": distance(true_next[stress_prediction], stress_goal) <= 1e-9,
        "guarded_predictor_success": distance(true_next[stress_c_prediction], stress_goal) <= 1e-9,
        "predictor_code_error_l2": distance(
            stress_model.predict(stress_state, "code"), true_next["code"]
        ),
    }

    payload = {
        "benchmark": "TMP deterministic routing A/B/C/D with OPENROKO V6.1",
        "dataset": {
            "held_out_tasks": len(tasks),
            "candidate_actions": list(ACTIONS),
            "training_observations_per_action": 5,
            "task_oracle": "minimum true next-state L2 distance to goal",
            "train_test_overlap": False,
        },
        "results": results,
        "openroko_control": {
            "program": PREDICTOR_CONTROL_PROGRAM,
            "compiled_action_count": len(openroko_program.actions),
            "calls_per_pass": sum(len(action.calls) for action in openroko_program.actions),
            "recurrent_marker_declared": openroko_program.recurrent,
            "execution_passes_per_task": 1,
            "decisions_identical_to_C": c_decisions == d_decisions,
            "decision_count": len(d_decisions),
            "interpretation": "D uses the same predictor and fallback as C; only control-flow orchestration is expressed through OPENROKO.",
        },
        "state_dependent_stress": stress,
        "cold_start": {
            "fallback_applied": not cold_result.applied,
            "reason": cold_result.reason,
            "candidate_order_preserved": cold_result.candidates == cold_original,
        },
        "scope": "Synthetic decision-boundary and symbolic-control benchmark; not full TMP/Motor11 or neural JEPA validation. D measures interpreter overhead, not LLM reasoning speed.",
    }
    print(json.dumps(payload, indent=2, sort_keys=True))
    return payload


if __name__ == "__main__":
    run_benchmark()

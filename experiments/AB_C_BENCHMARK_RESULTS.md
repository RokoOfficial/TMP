# TMP A/B/C benchmark — first deterministic run

Date: 2026-12-17  
Branch: `experiment/jepa-predictive-layer`  
Benchmark source: `experiments/jepa_predictor/benchmark_ab.py`

## Research equations under test

The existing TMP recurrence is:

```text
X_t → M_t → A_t → G_t → S_t → E_t → R_t → A_(t+1)
A_(t+1) = F(A_t, M_t, R_t)
```

The JEPA-inspired scaffold implements an action-conditioned latent transition estimate:

```text
z_hat_(t+1 | a) = z_t + mean_delta(a)
energy(a) = ||z_hat_(t+1 | a) - z_goal||_2
a* = argmin_a energy(a)
```

For research context, the I-JEPA training objective discussed in the design review is a latent prediction loss over masked target blocks:

```text
L_IJEPA = (1 / |M|) Σ[m ∈ M] || y_hat_m - stopgrad(y_m) ||²_2
θ_target ← τ θ_target + (1 - τ) θ_context
```

The V-JEPA 2-AC planning objective is action-conditioned and goal-directed:

```text
z_t = E(x_t),  z_goal = E(x_goal)
z_hat_(t+H) = P(z_t, state_t, actions[t:t+H])
actions* = argmin_actions ||z_hat_(t+H) - z_goal||_1
```

**Important:** the current TMP scaffold does not implement I-JEPA training, EMA target encoders, video encoders, action-conditioned neural predictors, or CEM. It uses a deterministic numeric state adapter and mean action-delta estimates. The equations above describe the research references, not implemented functionality.

## Benchmark design

Three policies were run over the same 60 held-out deterministic tasks:

- **A — TMP baseline:** the original decision shape, semantic hint updates attention, normalization produces routing, and Top-1 selects the highest-ranked candidate.
- **B — Predictor advisory:** the mean-delta predictor estimates the next latent state for each candidate; the planner chooses the lowest predicted L2 goal distance.
- **C — Predictor + fallback:** the same predictive ranking is applied only when every authorized candidate has at least two observations; otherwise the original candidate order is preserved.

The task oracle is independent of the predictor: it computes the true next state from the deterministic environment transition table and selects the candidate with the smallest actual L2 distance to the goal. Training observations and held-out task start states are disjoint.

## First observed results

GitHub Actions run: [#13 — commit 8e99462](https://github.com/RokoOfficial/TMP/actions/runs/50019169686)  
Runtime inspected: Ubuntu hosted runners, CPython 3.11.18 and 3.12.

| Metric | A — Baseline | B — Predictor | C — Predictor + fallback |
|---|---:|---:|---:|
| Held-out tasks | 60 | 60 | 60 |
| Task success | 33.33% | 100% | 100% |
| Top-1 oracle accuracy | 33.33% | 100% | 100% |
| Mean routing regret | 1.1381 | 0.0000 | 0.0000 |
| Mean prediction error (L2) | N/A | 0.0000 | 0.0000 |
| Mean decision latency (ms) | 0.00233 | 0.02013 | 0.05015 |

Latency is measured around the decision function in a hosted CI runner; it is not end-to-end TMP or Motor11 latency and should not be compared across machines as a stable performance claim.

### Cold-start fallback check

A separate cold-start case included an authorized candidate with no transition observations:

- Fallback activated: **yes**
- Reason: `insufficient_evidence`
- Original candidate order preserved: **yes**

### Automated tests

GitHub Actions run #4 completed successfully on Python 3.11 and Python 3.12. The Python 3.11 job log reports **14 tests passed, 0 failed**; the Python 3.12 matrix job also completed successfully. This includes the original 10 Predictor/adapter tests and four benchmark tests. The benchmark is also executed from the test suite, so its deterministic JSON metrics appear in the job log.


## State-dependent stress test and confidence-gate improvement

A stress regime was added to test a known limitation: the predictor initially stored one global mean delta per action and did not condition the transition on the current state.

In this fixture, the true `code` action moves +3 on the positive-x side and -1 on the negative-x side. Training is balanced across both sides, so the global mean delta is +1. At a positive-x held-out state, the unguarded predictor chooses `web` instead of `code`; its predicted `code` next-state error is L2 = **2.0**.

That failure led to a concrete change: `TransitionPredictor` now tracks per-action delta dispersion, and `TMPPredictionAdapter` checks the empirical RMS standard deviation of each candidate's observed deltas. With the default `max_uncertainty=0.5`, the adapter rejects the high-dispersion `code` model and falls back to the original candidate order.

| Policy | Selected action | Actual task success |
|---|---|---:|
| TMP semantic baseline | code | Yes |
| Predictor advisory | web | No |
| Predictor + uncertainty fallback | code (fallback) | Yes |

The updated result is recorded in CI run #13. The stress case now verifies that the adapter detects the high-dispersion transition and safely preserves the baseline order.

**Limit:** empirical dispersion is a useful uncertainty heuristic, not calibrated epistemic confidence. It catches this mixed-transition fixture, but it cannot guarantee detection of systematic model bias, unseen regimes, or distribution shifts that are not represented in the observed transitions.

## Interpretation — what this proves and what it does not

The stationary fixture demonstrates that the mean-delta predictor can improve routing under a fixed transition law. The state-dependent stress fixture then demonstrates both a failure of the unguarded predictor and a successful recovery by the new empirical-dispersion fallback. This validates the adapter's safety behavior on these controlled fixtures, not broad real-world generalization.

It does **not** establish that the Predictor improves real TMP tasks, arbitrary state transitions, generalization, or Motor11 execution. The environment uses fixed action deltas, and the predictor is evaluated on the same stationary transition law from which its action means were estimated. This is a controlled interface/algorithm sanity check, not a broad generalization benchmark.

The original repository snapshot also lacks `utils/helpers.py`, `data/embeddings.json`, and `data/patterns.json`, which the legacy embedding/transformer components import or load. Consequently, the full original `DECEPTRONv2.py` + Motor11 end-to-end A/B comparison could not be run from this repository snapshot. No result in this report should be represented as a full production TMP comparison.

## Next experiments

1. Add a state-dependent and multimodal transition environment where a single mean delta per action is insufficient.
2. Add noisy and partially observed states, varying sample counts, and held-out action/state combinations.
3. Report per-task predictions, confidence/evidence, fallback frequency, and confidence calibration.
4. Restore or supply the missing legacy support files before attempting the full TMP + Motor11 end-to-end benchmark.
5. Only after these gates, consider an optional integration behind a feature flag. Keep `main` unchanged.


## OPENROKO V6.1 symbolic-control experiment (policy D)

A fourth policy was added to test whether the same predictor/fallback decision path can be orchestrated through the owner's OPENROKO V6.1 notation.

Supported notation in the experimental grammar v0.1:

| Symbol | Implemented interpretation |
|---|---|
| `[]` | One enclosing program BOX |
| `()⁰` | Begin a named state-operation block |
| `^` | Invoke a registered CALL |
| `≠` | Close the current action block; the next action may begin |
| `Ω RESULT` | Require and return the final result value |
| `∅ OPENROKO V6.1` | Program/language header |
| `∞` | Declare that the architecture is recurrent |

The interpreter validates action boundaries and registered operations, then executes exactly one pass. The `∞` marker does not create an unbounded loop; an external scheduler must explicitly request another pass. Nested boxes, branches, and loop exit conditions are not implemented in grammar v0.1.

Policy D uses the same predictor, planner, uncertainty gate, fallback, task set, and oracle as policy C. Only the control-flow representation and dispatch mechanism differ. This isolates the effect of symbolic orchestration from the effect of prediction.

### Observed parity

A local Python smoke reproduction, transcribed from the experimental branch implementation, exercised the parser/executor and the 60-task C/D decision path after correcting an ordering defect found in the first smoke test (candidate binding now occurs before prediction). This was not a full checkout-based unittest run.

| Check | Observation |
|---|---|
| Compiled action blocks | 3 |
| Registered CALLs per pass | 6 |
| Passes per task | 1 |
| Held-out tasks | 60 |
| C success rate | 100% |
| D success rate | 100% |
| C/D selected decisions | Identical on all 60 tasks |

The first smoke test caught a real sequencing error: prediction was invoked before candidate names had been bound into the execution context. The program was reordered so candidate binding precedes prediction, and the smoke check then passed.

### Performance interpretation

In one local smoke micro-run, mean decision latency was approximately 0.0348 ms for C and 0.0402 ms for D (about 1.16× for D). This single micro-measurement is not stable evidence and must not be generalized across machines or runs. It indicates that the current Python interpreter adds dispatch overhead rather than accelerating raw execution.

**Conclusion:** policy D preserved C's decisions and made the control sequence explicit and mechanically checkable. It has not demonstrated faster LLM reasoning, lower token consumption, or lower end-to-end TMP latency. Those require separate measurements using actual model prompts/tokenization and, later, the complete TMP/Motor11 execution path.

A dedicated GitHub Actions workflow was added at `.github/workflows/openroko-jepa-validation.yml` for Python 3.11 and 3.12. At the time this report was updated, no new run for the latest experimental commits was visible through the Actions results endpoint; therefore remote CI success for the OPENROKO additions is not claimed.

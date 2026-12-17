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

GitHub Actions run: [#4 — commit 2b289d2](https://github.com/RokoOfficial/TMP/actions/runs/50018672874)  
Runtime inspected: Ubuntu hosted runner, CPython 3.11.18.

| Metric | A — Baseline | B — Predictor | C — Predictor + fallback |
|---|---:|---:|---:|
| Held-out tasks | 60 | 60 | 60 |
| Task success | 33.33% | 100% | 100% |
| Top-1 oracle accuracy | 33.33% | 100% | 100% |
| Mean routing regret | 1.1381 | 0.0000 | 0.0000 |
| Mean prediction error (L2) | N/A | 0.0000 | 0.0000 |
| Mean decision latency (ms) | 0.00185 | 0.01471 | 0.03117 |

Latency is measured around the decision function in a hosted CI runner; it is not end-to-end TMP or Motor11 latency and should not be compared across machines as a stable performance claim.

### Cold-start fallback check

A separate cold-start case included an authorized candidate with no transition observations:

- Fallback activated: **yes**
- Reason: `insufficient_evidence`
- Original candidate order preserved: **yes**

### Automated tests

GitHub Actions run #4 completed successfully on Python 3.11 and Python 3.12. The Python 3.11 job log reports **14 tests passed, 0 failed**; the Python 3.12 matrix job also completed successfully. This includes the original 10 Predictor/adapter tests and four benchmark tests. The benchmark is also executed from the test suite, so its deterministic JSON metrics appear in the job log.


## State-dependent stress test

A second regime was added to test a known limitation of the current predictor: it stores one global mean delta per action and does not condition the transition on the current state.

In this fixture, the true `code` action moves +3 on the positive-x side and -1 on the negative-x side. Training is balanced across both sides, so the learned global mean is +1. At a positive-x held-out state, the baseline semantic hint chooses `code` and reaches the goal; both the unguarded predictor and the current evidence-only fallback adapter choose `web` instead. The predicted `code` next-state error is L2 = **2.0**.

| Policy | Selected action | Actual task success |
|---|---|---:|
| TMP semantic baseline | code | Yes |
| Predictor advisory | web | No |
| Predictor + evidence fallback | web | No |

The adapter does not fall back here because it has enough observations for every candidate. This exposes a gap: **sample count is not confidence**. The current fallback gate checks evidence quantity, but it does not detect state-dependent model error or distribution shift.

This is a useful negative result. The next implementation should add a prediction-error/confidence gate, preferably calibrated on held-out transitions, and should retain baseline routing when the model is uncertain. Merely increasing `min_observations` would not solve a systematically misspecified transition model.

The latest CI run [#7](https://github.com/RokoOfficial/TMP/actions/runs/50018927611) reports **15/15 tests passed on Python 3.11**; the Python 3.12 matrix job is still pending at the time this report was updated.

## Interpretation — what this proves and what it does not

The result demonstrates that the current mean-delta predictor can improve routing on this deliberately bounded stationary synthetic environment. It also confirms that the adapter preserves the authorized candidate set and falls back when one candidate lacks sufficient evidence.

It does **not** establish that the Predictor improves real TMP tasks, arbitrary state transitions, generalization, or Motor11 execution. The environment uses fixed action deltas, and the predictor is evaluated on the same stationary transition law from which its action means were estimated. This is a controlled interface/algorithm sanity check, not a broad generalization benchmark.

The original repository snapshot also lacks `utils/helpers.py`, `data/embeddings.json`, and `data/patterns.json`, which the legacy embedding/transformer components import or load. Consequently, the full original `DECEPTRONv2.py` + Motor11 end-to-end A/B comparison could not be run from this repository snapshot. No result in this report should be represented as a full production TMP comparison.

## Next experiments

1. Add a state-dependent and multimodal transition environment where a single mean delta per action is insufficient.
2. Add noisy and partially observed states, varying sample counts, and held-out action/state combinations.
3. Report per-task predictions, confidence/evidence, fallback frequency, and confidence calibration.
4. Restore or supply the missing legacy support files before attempting the full TMP + Motor11 end-to-end benchmark.
5. Only after these gates, consider an optional integration behind a feature flag. Keep `main` unchanged.

# TMP — validation record and dual-track usage

Date: 2026-12-16

## Branches and preservation

The repository keeps two separate tracks:

- `main`: original project branch; unchanged by the JEPA-inspired experiment.
- `baseline/original-main-2026-12-16`: preservation branch created from the `main` HEAD on 2026-12-16. It is an archival snapshot of the original baseline at that date.
- `experiment/jepa-predictive-layer`: isolated experimental implementation.

The baseline snapshot and the experimental branch are both available in the same repository. No merge into `main` is implied or authorized by this documentation.

## How to use either track

Clone once:

```bash
git clone https://github.com/RokoOfficial/TMP.git
cd TMP
```

Use the original baseline:

```bash
git switch main
# or, for the preserved dated snapshot:
git switch --track origin/baseline/original-main-2026-12-16
```

Use the JEPA-inspired experiment:

```bash
git switch --track origin/experiment/jepa-predictive-layer
```

To compare the two tracks:

```bash
git diff main...experiment/jepa-predictive-layer
```

Keep experiments on the experimental branch. Do not copy the experimental adapter into the baseline or merge it into `main` until the benchmark acceptance gates in `JEPA_INTEGRATION_PLAN.md` have been met and reviewed.

## Unit-test validation

Recorded result for the experimental Predictor and TMP advisory adapter:

- Tests: **10**
- Passed: **10**
- Failed: **0**
- Runtime reported by the isolated test run: **0.001 s**
- Process exit code: **0**

Coverage:
- Predictor: numeric normalization, mean action-delta prediction, goal-directed candidate ranking, unknown-action rejection, and dimension mismatch rejection.
- TMP adapter: authorized-candidate preservation, insufficient-evidence fallback, empty candidate fallback, duplicate candidate fallback, and invalid-dimension fallback.

### Execution provenance and limits

The initial 10/10 test result was obtained in an isolated Python runner using the four source files fetched from the GitHub experimental branch; that particular run was not executed in the user's Termux environment. A subsequent GitHub Actions run (documented below) also passed on Python 3.11 and 3.12.

These are unit tests of the scaffold and adapter mechanics. They do not demonstrate:
- neural JEPA training or learned visual representations;
- V-JEPA 2-AC compatibility;
- improved TMP task success, routing quality, or runtime performance;
- safe production readiness.

## A/B/C benchmark — first result

A deterministic 60-task decision-boundary benchmark and a state-dependent stress case have now been executed in GitHub Actions. Results and equations are recorded in [`AB_C_BENCHMARK_RESULTS.md`](AB_C_BENCHMARK_RESULTS.md): stationary baseline success 33.33%, Predictor advisory 100%, Predictor plus fallback 100%; in the state-dependent stress case the unguarded predictor fails while the uncertainty-gated adapter falls back to the baseline and succeeds. Cold-start fallback also preserves candidate order. The test suite now contains 17 tests. A state-dependent stress test exposed a failure in the unguarded mean-delta predictor; we added per-action transition-dispersion tracking and an uncertainty-triggered fallback. The guarded policy now preserves the baseline candidate order and succeeds in that stress fixture. Latest run #13 passed 17/17 tests on Python 3.11 and 3.12.

This is not yet a full original TMP + Motor11 comparison. The legacy repository snapshot is missing `utils/helpers.py`, `data/embeddings.json`, and `data/patterns.json`, so the original validators cannot currently be executed end-to-end from this checkout. The synthetic benchmark uses stationary fixed action deltas and must not be interpreted as generalization or production performance.

## Continuous validation on GitHub

A GitHub Actions workflow has now been added at `.github/workflows/jepa-predictor-tests.yml` on the experimental branch.

- Runs on pushes to `experiment/jepa-predictive-layer` when predictor code or the workflow changes.
- Runs on pull requests targeting `main` when predictor code or the workflow changes.
- Can also be started manually with `workflow_dispatch`.
- Tests Python 3.11 and 3.12 using the standard-library `unittest` runner.
- First GitHub Actions run: **success** (run `50017871807`), validating the initial 10-test suite on Python 3.11 and 3.12.
- A/B/C benchmark run: **success** (run `50018558850`), 14 tests passed.
- State-dependent stress and uncertainty-gate validation: **success** (run `50019169686`), 17 tests passed on Python 3.11 and Python 3.12.

The workflow validates unit-test mechanics and the deterministic benchmark harness. It does not validate the full legacy TMP/Motor11 execution path, neural JEPA training, V-JEPA 2-AC compatibility, or authorize merging into `main`.

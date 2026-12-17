# TMP × JEPA — experimental integration plan

Status: Phase C / isolated prototype. This branch does not alter production TMP code.

## Research boundary

The prototype in `jepa_predictor/` is **JEPA-inspired only**:
- `LatentStateEncoder` is a deterministic numeric feature adapter, not a trained encoder.
- `TransitionPredictor` estimates mean action-conditioned latent deltas from observed transitions.
- `CandidatePlanner` ranks one-step candidates by L2 distance to a goal state.
- It does not process images/video, train a neural network, implement EMA target encoders, or reproduce V-JEPA 2-AC/CEM.

## Intended TMP boundary

Keep the original TMP cycle intact:

`X_t → M_t → A_t → G_t → S_t → E_t → R_t → A_(t+1)`

Add an optional experimental prediction interface before selection/execution:

`z_t = Encoder(state_t)`
`z_hat_(t+1|a) = Predictor(z_t, a)`
`energy(a) = distance(z_hat_(t+1|a), z_goal)`
`candidate_order = Planner(candidates, energy)`

The planner must return a ranking only. TMP policy/rules retain authority over allowed actions; Motor11 remains the execution boundary. No predicted outcome is treated as observed success.

## First A/B/C benchmark result

The first deterministic 60-task A/B/C run is recorded in [`AB_C_BENCHMARK_RESULTS.md`](AB_C_BENCHMARK_RESULTS.md). The hosted Python 3.11 run reported 33.33% success for the heuristic baseline and 100% for both predictor policies, with zero synthetic prediction error. This is a deliberately stationary toy environment, so it validates the decision interface and mean-delta arithmetic only; it is not evidence of real TMP task improvement or generalization. The legacy end-to-end validators could not be run from this repository snapshot because `utils/helpers.py`, `data/embeddings.json`, and `data/patterns.json` are absent.

## Required benchmark design

Run identical deterministic task sets against:
1. Baseline TMP.
2. TMP + predictor ranking (prediction advisory only).
3. TMP + predictor ranking and confidence threshold / fallback to baseline.

Record task ID, allowed candidates, predicted state, predicted energy, selected candidate, actual outcome, latency, execution count, and prediction error. Use held-out transitions; do not train and evaluate on the same transitions.

Metrics:
- task success measured by an independent task oracle, not non-empty output;
- top-1 action accuracy where a known best action exists;
- latent prediction error (MAE/L1 and L2);
- calibration by confidence/error buckets;
- routing regret versus the best valid candidate;
- latency and memory overhead;
- fallback rate and regression rate versus baseline.

Acceptance gates:
- no production integration until tests pass and baseline comparison shows repeatable improvement;
- no action may bypass TMP authorization or Motor11;
- fallback to baseline when model has no evidence, high empirical transition dispersion, low calibrated confidence, invalid dimensions, or non-finite output;
- preserve deterministic replay and log model/version/data identifiers.

## Phase 1 — current branch

Use only standard-library Python for the scaffold and unit tests. Run:

```bash
python -m unittest discover -s experiments/jepa_predictor -p 'test_*.py' -v
```

This tests software mechanics only; it is not evidence of JEPA learning or world-model capability.

## Phase 2 — official V-JEPA 2-AC adapter

Official source: https://github.com/facebookresearch/vjepa2

The official repository documents V-JEPA 2, V-JEPA 2.1, and V-JEPA 2-AC. The action-conditioned checkpoint is based on the V-JEPA 2 ViT-g encoder; the documented Hub entry point is `torch.hub.load('facebookresearch/vjepa2', 'vjepa2_ac_vit_giant')`.

Integration prerequisites:
- separate supported Python/PyTorch environment and compatible accelerator (official docs strongly recommend CUDA);
- recorded commit, checkpoint checksum, model config, preprocessing and input frame contract;
- action/state schema mapping from TMP task context to robot/action-conditioned inputs;
- explicit hardware/simulator boundary. Do not send TMP software tasks as robot actions without a defined environment and action semantics.

V-JEPA 2.1 is a newer dense visual representation family in the same repository, but it is not automatically a drop-in replacement for the V-JEPA 2-AC action-conditioned checkpoint. Validate encoder/predictor compatibility before attempting substitution.

## Risks / open questions

- TMP tasks are symbolic/software tasks; V-JEPA 2-AC is trained for visual robot manipulation. A direct semantic mapping is not justified.
- A numeric latent toy model is only an interface test.
- Mean-delta dynamics can fail on multimodal or state-dependent transitions.
- Goal distance alone may reward invalid or unsafe candidates; constraints and task oracle remain authoritative.


## OPENROKO V6.1 control-flow layer

The experimental branch now includes `jepa_predictor/openroko_dsl.py`, a minimal compiler/executor for the owner's symbolic control notation. Policy D in the A/B/C/D benchmark uses the same predictor and fallback as policy C, but dispatches the steps through the OPENROKO program.

The current grammar validates one outer BOX, named state-operation blocks, registered CALLs, explicit action terminators (`≠`), a final `Ω RESULT`, and the recurrent marker (`∞`). Execution is deliberately one-pass; loop scheduling and exit conditions remain external and must be specified before enabling repeated execution.

The local smoke reproduction of the branch logic found identical C/D decisions on all 60 held-out tasks and equal 100% success in the stationary synthetic fixture; it was not a full checkout-based unittest run. The symbolic interpreter added a small amount of measured micro-run overhead; it did not demonstrate faster model reasoning or token reduction. See `AB_C_BENCHMARK_RESULTS.md` for the measurement boundary and limitations.

Next validation:
1. Measure parser/dispatch overhead over repeated runs with warm-up and confidence intervals.
2. Compare symbolic program length and actual model-token counts against a fixed natural-language control prompt.
3. Test malformed programs, missing handlers, invalid state transitions, and deterministic replay.
4. Only then evaluate whether the notation reduces LLM ambiguity or improves end-to-end TMP stability.

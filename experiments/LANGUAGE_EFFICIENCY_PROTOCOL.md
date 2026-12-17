# Paired language-efficiency experiment — OPENROKO V6.1

Date: 2026-12-17  
Branch: `experiment/jepa-predictive-layer`  
Harness: `experiments/jepa_predictor/language_efficiency_benchmark.py`

## Research question

For the same control-flow task, does expressing the instruction in OPENROKO V6.1 rather than natural language improve model interpretation accuracy, repeatability, prompt-token cost, or latency?

This is a distinct question from whether the Python OPENROKO interpreter is faster than direct Python calls. The earlier C/D test showed that symbolic dispatch preserved decisions, while adding a small amount of interpreter overhead. It did not measure LLM inference.

## Paired design

The harness defines eight paired tasks covering:
- state and candidate binding;
- prediction and uncertainty gating;
- multi-stage planning;
- fallback behavior;
- observation and feedback;
- validation and execution;
- candidate comparison;
- guarded execution.

Each task has a natural-language description and an OPENROKO program with the same annotated action sequence, one outer BOX, and recurrent marker. Both prompt variants receive the same system instruction, output JSON schema, and OPENROKO legend. The natural-language variant explicitly states the same BOX and recurrence semantics so that the two conditions are semantically aligned.

The expected output is normalized JSON containing:
- ordered state-operation blocks;
- ordered CALL names inside each block;
- one outer BOX;
- recurrent-architecture declaration;
- final Ω result name.

## Two measurement stages

### Stage 1 — static profile (runnable without a model)

The harness reports characters, UTF-8 bytes, whitespace-delimited word counts, and DSL annotation/compilation validity. It can optionally count prompt tokens with `tiktoken.encoding_for_model(model_name)`.

Whitespace word counts are not tokenizer counts. If no model-specific tokenizer is supplied, token counts remain null; the harness does not estimate or fabricate them.

### Stage 2 — paired model trials (requires a model runner)

`run_model_trials(...)` accepts one caller-supplied model function and sends both prompt variants through that same function. It alternates which representation is evaluated first across repetitions to reduce simple order effects.

For a valid comparison, the caller must keep identical:
- exact model identifier/version or snapshot;
- system instructions and conversation isolation (fresh context per trial);
- temperature, top-p, seed if supported, and other decoding parameters;
- maximum output tokens and timeout policy;
- tool availability and response format.

Recommended initial run: 8 tasks × 3 repetitions × 2 representations = 48 model calls.

Metrics recorded:
- valid JSON rate;
- exact semantic match rate;
- mean inference latency;
- prompt and output tokens when a matching tokenizer is supplied;
- raw model outputs and per-trial errors;
- paired per-task/repetition exact-match wins, ties and losses;
- paired OPENROKO/natural-language latency ratios;
- paired prompt-token differences when a tokenizer is supplied.

The harness records a declared model label and decoding configuration, but cannot independently verify the provider's actual model/version. That must be confirmed by the runner.

## Current execution status

The paired corpus, shared prompt protocol, optional model-specific token counter, static profiler, model-runner interface, and unit tests have been added to the experimental branch.

**No real LLM A/B trial is claimed yet.** The current environment did not provide an authorized model-runner binding for invoking the same model twice with controlled decoding settings. A deterministic stub in unit tests checks the harness and scoring path only; it is not evidence of model comprehension.

Likewise, until the new test suite is observed passing in CI or run from a full checkout, the new harness should be treated as committed but not remotely validated.

## Interpretation and acceptance criteria

A result supporting OPENROKO efficiency would require:
1. exact-match accuracy no worse than natural language, with enough repetitions to estimate variability;
2. lower prompt-token use under the exact model tokenizer, or a measurable latency benefit;
3. no increase in invalid output rate;
4. consistent results across tasks, not a gain caused by one unusually short prompt.

If token use falls but accuracy also falls, that is a trade-off, not an unconditional improvement. If prompt tokens fall but latency does not, the conclusion is token efficiency only. If accuracy rises with equal tokens, the evidence supports an interpretation/reliability benefit, not a speed claim.

This experiment measures the model's ability to interpret the two encodings. It does not by itself establish general cognitive improvement, reduced internal reasoning effort, or faster TMP/Motor11 execution.

"""Safe advisory adapter between TMP candidate selection and the predictor.

The adapter never executes work, changes candidate weights, or authorizes an
action. It only reorders an already-authorized candidate list when every candidate
has enough observations and low empirical transition dispersion. Otherwise
it preserves TMP's original ordering.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from typing import Sequence, Tuple

from predictor import CandidatePlanner, TransitionPredictor


Candidate = Tuple[str, float]


@dataclass(frozen=True)
class RankingResult:
    candidates: Tuple[Candidate, ...]
    applied: bool
    reason: str


class TMPPredictionAdapter:
    def __init__(
        self,
        predictor: TransitionPredictor,
        min_observations: int = 2,
        max_uncertainty: float = 0.5,
    ) -> None:
        if min_observations < 1:
            raise ValueError("min_observations must be at least 1")
        if not isinstance(max_uncertainty, (int, float)) or not isfinite(float(max_uncertainty)) or max_uncertainty < 0:
            raise ValueError("max_uncertainty must be finite and non-negative")
        self.predictor = predictor
        self.planner = CandidatePlanner(predictor)
        self.min_observations = min_observations
        self.max_uncertainty = float(max_uncertainty)

    def rank(
        self,
        state: Sequence[float],
        goal: Sequence[float],
        authorized_candidates: Sequence[Candidate],
    ) -> RankingResult:
        original = tuple(authorized_candidates)

        if not original:
            return RankingResult(original, False, "empty_candidate_set")

        # Validate before unpacking, hashing, or sorting untrusted candidates.
        for candidate in original:
            if not isinstance(candidate, (tuple, list)) or len(candidate) != 2:
                return RankingResult(original, False, "invalid_candidate")
            name, weight = candidate
            if (
                not isinstance(name, str)
                or not name
                or not isinstance(weight, (int, float))
                or not isfinite(float(weight))
            ):
                return RankingResult(original, False, "invalid_candidate")

        names = [name for name, _ in original]
        if len(set(names)) != len(names):
            return RankingResult(original, False, "duplicate_candidate")

        if any(
            self.predictor.observations(name) < self.min_observations
            for name in names
        ):
            return RankingResult(original, False, "insufficient_evidence")

        if any(
            self.predictor.uncertainty(name) > self.max_uncertainty
            for name in names
        ):
            return RankingResult(original, False, "high_model_uncertainty")

        try:
            ranked = self.planner.rank(state, goal, names)
        except (KeyError, ValueError, TypeError):
            return RankingResult(original, False, "prediction_unavailable")

        weights = {name: weight for name, weight in original}
        reordered = tuple(
            (item.action, weights[item.action]) for item in ranked
        )

        # Defensive invariant: the adapter may reorder, never add or remove.
        if set(name for name, _ in reordered) != set(names):
            return RankingResult(original, False, "candidate_set_changed")

        return RankingResult(reordered, True, "predicted_goal_distance")

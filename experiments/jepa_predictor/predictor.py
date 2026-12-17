"""JEPA-inspired latent transition prediction scaffold (stdlib only).

The encoder is a deterministic feature mapper, not a learned visual encoder.
The predictor estimates action-conditioned latent deltas from observed
(state, action, next_state) transitions. Planning ranks candidate actions
by predicted distance to a goal latent state.

Keep this module isolated from TMP production routing until benchmarks pass.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import sqrt
from typing import Dict, Iterable, Mapping, Sequence, Tuple


Vector = Tuple[float, ...]


def _validate_vector(vector: Sequence[float], name: str) -> Vector:
    result = tuple(float(value) for value in vector)
    if not result:
        raise ValueError(f"{name} must not be empty")
    if any(value != value or abs(value) == float("inf") for value in result):
        raise ValueError(f"{name} must contain finite values")
    return result


def l2_distance(left: Sequence[float], right: Sequence[float]) -> float:
    a, b = _validate_vector(left, "left"), _validate_vector(right, "right")
    if len(a) != len(b):
        raise ValueError("latent vectors must have equal dimensions")
    return sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


@dataclass(frozen=True)
class LatentState:
    values: Vector


class LatentStateEncoder:
    """Identity/normalizing adapter for already numeric TMP state features.

    A real JEPA encoder will replace this boundary and may produce features
    from images/video. No semantic or visual learning occurs here.
    """

    def encode(self, features: Sequence[float]) -> LatentState:
        values = _validate_vector(features, "features")
        norm = sqrt(sum(value * value for value in values))
        if norm == 0:
            return LatentState(values)
        return LatentState(tuple(value / norm for value in values))


class TransitionPredictor:
    """Online action-conditioned mean-delta predictor.

    Training examples are observed transitions (z_t, action, z_t+1).
    The predictor learns one mean latent delta per action label.
    """

    def __init__(self) -> None:
        self._delta_sums: Dict[str, list[float]] = {}
        self._counts: Dict[str, int] = {}
        self._delta_square_sums: Dict[str, list[float]] = {}
        self.dimension: int | None = None

    def observe(
        self, state: Sequence[float], action: str, next_state: Sequence[float]
    ) -> None:
        current = _validate_vector(state, "state")
        future = _validate_vector(next_state, "next_state")
        if len(current) != len(future):
            raise ValueError("state dimensions must match")
        if not action:
            raise ValueError("action must not be empty")
        if self.dimension is not None and len(current) != self.dimension:
            raise ValueError("all transitions must use the same latent dimension")
        self.dimension = len(current)
        delta = [b - a for a, b in zip(current, future)]
        if action not in self._delta_sums:
            self._delta_sums[action] = [0.0] * len(delta)
            self._counts[action] = 0
            self._delta_square_sums[action] = [0.0] * len(delta)
        self._delta_square_sums[action] = [
            total + change * change
            for total, change in zip(self._delta_square_sums[action], delta)
        ]
        self._delta_sums[action] = [
            total + change
            for total, change in zip(self._delta_sums[action], delta)
        ]
        self._counts[action] += 1

    def predict(self, state: Sequence[float], action: str) -> Vector:
        current = _validate_vector(state, "state")
        if self.dimension is None or action not in self._counts:
            raise KeyError(f"no observed transitions for action: {action}")
        if len(current) != self.dimension:
            raise ValueError("state dimension does not match trained predictor")
        count = self._counts[action]
        mean_delta = [value / count for value in self._delta_sums[action]]
        return tuple(value + delta for value, delta in zip(current, mean_delta))

    def uncertainty(self, action: str) -> float:
        """Return RMS per-dimension standard deviation of observed action deltas."""
        if action not in self._counts:
            raise KeyError(f"no observed transitions for action: {action}")
        count = self._counts[action]
        means = [value / count for value in self._delta_sums[action]]
        variances = [
            max(0.0, square_sum / count - mean * mean)
            for square_sum, mean in zip(self._delta_square_sums[action], means)
        ]
        return sqrt(sum(variances) / len(variances))

    def observations(self, action: str | None = None) -> int:
        if action is None:
            return sum(self._counts.values())
        return self._counts.get(action, 0)


@dataclass(frozen=True)
class CandidateScore:
    action: str
    predicted_state: Vector
    energy: float


class CandidatePlanner:
    """One-step model-predictive ranking; executes nothing."""

    def __init__(self, predictor: TransitionPredictor) -> None:
        self.predictor = predictor

    def rank(
        self, state: Sequence[float], goal: Sequence[float], actions: Iterable[str]
    ) -> Tuple[CandidateScore, ...]:
        candidates = []
        for action in actions:
            predicted = self.predictor.predict(state, action)
            candidates.append(
                CandidateScore(action, predicted, l2_distance(predicted, goal))
            )
        return tuple(sorted(candidates, key=lambda item: (item.energy, item.action)))
